# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Direct-to-LDS dense16 GEMM on gfx950 in the schedule of hipBLASLt's tiles.

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous. Each program
computes one ``BLOCK_M x BLOCK_N`` tile over all of K, the way the tuned
hipBLASLt (Tensile) kernels for these shapes do (``DirectToLds``,
``PrefetchGlobalRead=2``, ``PrefetchLocalRead=1``):

* both operands go global -> LDS with buffer loads that write LDS directly,
  through buffer descriptors whose per-lane offsets are loop invariant: the K
  advance is the instruction's scalar offset, so the loop does no per-lane
  address arithmetic;
* the weight loads are non-temporal. The weight is read once, and without
  the hint its stream evicts the activation, which every column tile
  re-reads, from L2: 28 us instead of 17 us at 128 rows of a 12352 x 2048
  weight;
* ``NUM_STAGES`` LDS buffers; K tile ``t + NUM_STAGES`` refills the buffer of
  tile ``t`` as soon as every wave holds the last 32-deep K step of tile ``t``
  in registers, so ``NUM_STAGES`` tiles are in flight while tile ``t + 1`` is
  waited for;
* the operands of K step ``j + 1`` are read from LDS while the MFMAs of step
  ``j`` run (local prefetch), across K tiles too;
* optionally (``ROTATE_K``) a program starts its K loop at a K offset fixed
  by its column group and wraps around, so that the column tiles which share
  an activation row tile do not all read the same K slice of it at once (all
  programs reading one slice concentrate on a few L2 channels).

Rows past M and columns past N fall outside the descriptors and read zero;
the store masks them. Every output accumulates its K steps in an order fixed
by its column and ``ROTATE_K`` alone, whatever the tile, so with a given
``ROTATE_K`` a row's bits depend only on that row and the weight.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy
buffer = cdna4.buffer

_ALIGN = gl.constexpr(16)
# K depth of one MFMA (v_mfma_f32_16x16x32_bf16): the local-prefetch step.
_K_STEP = gl.constexpr(32)
# K rotation: columns [g * 256, (g + 1) * 256) start their K loop at K offset
# g * 128 (mod K). Both units are multiples of every tile side and K tile, so
# the order of the 32-deep K steps of an output column is the same for every
# tile config.
_ROTATE_COLUMNS = gl.constexpr(256)
_ROTATE_K_UNIT = gl.constexpr(128)


def _direct_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["a_ptr"].element_size()
    column_tiles = triton.cdiv(n, args["BLOCK_N"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # Every column tile reads A; the row tiles of a column tile share its
        # weight tile through their XCD's L2.
        "bytes": (column_tiles * m * k + n * k + m * n) * elem,
    }


@gluon.constexpr_function
def _direct_load_layout(shared_layout, num_warps: int):
    """Register layout whose waves each write one contiguous LDS span.

    The first three offset bases of the padded shared layout are the eight
    elements of a lane's 16-byte load, the next six its lane, so one wave's
    load fills one 512-element padding interval; the following bases pick the
    wave and then the further loads of a lane.
    """
    bases = [list(b) for b in shared_layout.offset_bases]
    warp_bits = num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=bases[0:3] + bases[9 + warp_bits :],
        lane_bases=bases[3:9],
        warp_bases=bases[9 : 9 + warp_bits],
        block_bases=[],
        shape=shared_layout.shape,
    )


@gluon.jit
def _load_k_tile(smem_a, smem_b, a_desc, b_desc, a_offs, b_offs, slot, k0):
    """Request one K tile of both operands into LDS buffer ``slot``."""
    buffer.load_to_shared(smem_a.index(slot), a_desc, a_offs, soffset=k0)
    buffer.load_to_shared(
        smem_b.index(slot),
        b_desc,
        b_offs,
        soffset=k0,
        cache_policy=cdna4.CachePolicy(nontemporal=True),
    )
    async_copy.commit_group()


@gluon.jit(
    launch_metadata=_direct_launch_metadata,
    do_not_specialize=("M", "a_ptr", "b_ptr", "c_ptr"),
)
def gluon_mm_a16w16_direct_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    ACC_AGPR: gl.constexpr,
    ROTATE_K: gl.constexpr,
):
    """One output tile over all of K; see the module docstring.

    Program ``pid`` (after the XCD remap) computes row tile
    ``pid % cdiv(M, BLOCK_M)`` of column tile ``pid // cdiv(M, BLOCK_M)``.
    ``ACC_AGPR`` pins the accumulator to AGPRs. ``ROTATE_K`` starts the K
    loop of columns ``[g * 256, (g + 1) * 256)`` at K offset ``g * 128``
    (mod K).
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(K % BLOCK_K == 0, "direct-to-LDS GEMM needs whole K tiles")
    K_TILES: gl.constexpr = K // BLOCK_K
    K_STEPS: gl.constexpr = BLOCK_K // _K_STEP
    gl.static_assert(BLOCK_K % _K_STEP == 0 and K_TILES > NUM_STAGES)
    gl.static_assert(
        _ROTATE_COLUMNS % BLOCK_N == 0 and _ROTATE_K_UNIT % BLOCK_K == 0,
        "K rotation groups must hold whole column tiles and K tiles",
    )
    # Descriptor bounds and tile offsets are int32 bytes from int64 bases.
    ELEM_BYTES: gl.constexpr = a_ptr.dtype.element_ty.primitive_bitwidth // 8
    gl.static_assert(
        BLOCK_M * K * ELEM_BYTES < 2**31
        and BLOCK_N * K * ELEM_BYTES < 2**31
        and BLOCK_M * N * ELEM_BYTES < 2**31,
        "direct-to-LDS GEMM tile byte offsets must fit int32",
    )
    CD: gl.constexpr = "a" if ACC_AGPR else None

    pid = gl.program_id(axis=0)
    num_m = gl.cdiv(M, BLOCK_M)
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    if NUM_XCDS > 1:
        pid = _remap_xcd(pid, num_m * num_n, NUM_XCDS)
    pid_m = pid % num_m
    pid_n = pid // num_m
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N
    # First K tile of this program's K loop (see ROTATE_K).
    if ROTATE_K:
        k_first = ((col0 // _ROTATE_COLUMNS) * (_ROTATE_K_UNIT // BLOCK_K)) % K_TILES
    else:
        k_first = 0

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, is_k_contig=True
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b, [BLOCK_K, BLOCK_N], b_ptr.dtype.element_ty, is_k_contig=True
    )
    load_a: gl.constexpr = _direct_load_layout(shared_a, NUM_WARPS)
    load_b: gl.constexpr = _direct_load_layout(shared_b, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BLOCK_N], shared_b
    )

    # Descriptors over this program's rows of A and B: rows past M or N are
    # outside their bounds and read zero without touching memory. The bases
    # advance once per program in int64.
    a_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _ALIGN),
        gl.minimum(M - row0, BLOCK_M) * (K * ELEM_BYTES),
    )
    b_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(b_ptr + col0.to(gl.int64) * K, _ALIGN),
        gl.minimum(N - col0, BLOCK_N) * (K * ELEM_BYTES),
    )
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    a_offs = offs_am[:, None] * K + offs_ak[None, :]
    b_offs = offs_bn[None, :] * K + offs_bk[:, None]

    for s in gl.static_range(NUM_STAGES):
        k0 = ((s + k_first) % K_TILES) * BLOCK_K
        _load_k_tile(smem_a, smem_b, a_desc, b_desc, a_offs, b_offs, s, k0)
    async_copy.wait_group(NUM_STAGES - 1)
    gl.barrier()
    a = smem_a.index(0).slice(0, _K_STEP, dim=1).load(dot_a)
    b = smem_b.index(0).slice(0, _K_STEP, dim=0).load(dot_b)

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    for t in range(K_TILES):
        slot = t % NUM_STAGES
        # K steps 0..K_STEPS-2 of tile t, each reading the next one's operands.
        for j in gl.static_range(K_STEPS - 1):
            a_next = smem_a.index(slot).slice((j + 1) * _K_STEP, _K_STEP, dim=1)
            b_next = smem_b.index(slot).slice((j + 1) * _K_STEP, _K_STEP, dim=0)
            a_next = a_next.load(dot_a)
            b_next = b_next.load(dot_b)
            acc = cdna4.mfma(a, b, acc, cd_regclass=CD)
            a = a_next
            b = b_next
        # Every wave holds the last K step of tile t: its buffer takes tile
        # t + NUM_STAGES. Past the last tile the loads repeat it into a buffer
        # nothing reads again, which keeps the wait counts uniform.
        gl.barrier()
        k_refill = (
            (gl.minimum(t + NUM_STAGES, K_TILES - 1) + k_first) % K_TILES
        ) * BLOCK_K
        _load_k_tile(smem_a, smem_b, a_desc, b_desc, a_offs, b_offs, slot, k_refill)
        # Tile t + 1 has landed for every wave; read its first K step while
        # the last MFMAs of tile t run.
        async_copy.wait_group(NUM_STAGES - 1)
        gl.barrier()
        slot_next = (t + 1) % NUM_STAGES
        a_next = smem_a.index(slot_next).slice(0, _K_STEP, dim=1).load(dot_a)
        b_next = smem_b.index(slot_next).slice(0, _K_STEP, dim=0).load(dot_b)
        acc = cdna4.mfma(a, b, acc, cd_regclass=CD)
        a = a_next
        b = b_next
    async_copy.wait_group(0)

    # Rows of 8 contiguous outputs, 16 bytes a lane.
    lanes_n: gl.constexpr = BLOCK_N // 8 if BLOCK_N // 8 < 64 else 64
    store_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // lanes_n, lanes_n], [NUM_WARPS, 1], [1, 0]
    )
    out = gl.convert_layout(acc.to(c_ptr.dtype.element_ty), store_layout)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_layout))
    mask = ((row0 + offs_cm)[:, None] < M) & ((col0 + offs_cn)[None, :] < N)
    cdna4.buffer_store(
        ptr=gl.multiple_of(c_ptr + (row0.to(gl.int64) * N + col0), _ALIGN),
        offsets=offs_cm[:, None] * N + offs_cn[None, :],
        stored_value=out,
        mask=mask,
    )


class _DirectConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    num_stages: int
    acc_agpr: bool
    rotate_k: bool


# Tile sides a program computes, in rows and columns.
_TILE_SIDES = (32, 64, 128, 256)
# Accumulators a lane of the four waves holds at most (tile area / 256).
_MAX_ACC_REGS = 256
# Operand bytes in flight per program, in whole K tiles: two or three
# stages, as many as fit this budget (more measured no faster).
_STAGED_BYTES = 96 * 1024
# A K tile of 128 is used while the tile's two sides sum to at most this;
# wider tiles take K tiles of 64 so that two stages fit the 160 KB LDS.
_WIDE_K_TILE_SIDES = 256
# Accumulators move to AGPRs from this tile area on.
_AGPR_MIN_TILE_AREA = 128 * 128
# A CU's address path takes 64 B/clk of buffer loads whether or not their
# rows exist (rows past M read zero but are still issued), while the rows that
# exist arrive at about 5/6 of that (activation from L2, MI350X): a tile
# costs the larger of its real rows and columns and 5/6 of all of them.
_ADDRESS_COST = (5, 6)


def _tile(M: int, N: int, cus: int) -> tuple[int, int]:
    """Tile that gets the weight and activation through the CUs fastest.

    A program streams both operand tiles over all of K; rows past M cost no
    memory traffic (they are outside the activation's descriptor) but still
    take the CU's load address path (``_ADDRESS_COST``). The tile minimises,
    in order: rounds of programs x the rows and columns a program reads (the
    launch's critical path), the row tiles (each re-reads its weight tile),
    and the accumulator rows past M (wasted MFMAs); then larger and taller
    tiles. It reproduces the tuned hipBLASLt kernels' rule:
    one program per CU at most (``64 x 128`` weight x rows tiles, 193 of them,
    for 128 rows of a 12352-row weight; ``256 x 256`` for 256 rows of the LM
    head).
    """

    def cost(block_m: int, block_n: int) -> tuple[int, ...]:
        row_tiles = triton.cdiv(M, block_m)
        programs = row_tiles * triton.cdiv(N, block_n)
        columns = min(block_n, N)
        num, den = _ADDRESS_COST
        # In units of 1/den row: real rows, or every row at num/den.
        read = max((min(block_m, M) + columns) * den, (block_m + columns) * num)
        return (
            triton.cdiv(programs, cus) * read,
            row_tiles,
            row_tiles * block_m - M,
            -block_m * block_n,
            -block_m,
        )

    return min(
        (
            (block_m, block_n)
            for block_m in _TILE_SIDES
            for block_n in _TILE_SIDES
            if block_m * block_n <= _MAX_ACC_REGS * 256
        ),
        key=lambda tile: cost(*tile),
    )


def _config(M: int, N: int, K: int, cus: int, rotate_k: bool) -> _DirectConfig:
    """Tile, K tile and stages for ``M`` rows of an ``[N, K]`` weight."""
    block_m, block_n = _tile(M, N, cus)
    wide = block_m + block_n <= _WIDE_K_TILE_SIDES and K % 128 == 0 and K >= 512
    block_k = 128 if wide else 64
    stage = (block_m + block_n) * block_k * 2
    # More K tiles than stages: the prologue requests NUM_STAGES of them.
    num_stages = min(3, max(2, _STAGED_BYTES // stage), K // block_k - 1)
    # Four waves, 2 x 2, or along the rows of a tile twice as tall as wide
    # (hipBLASLt's 64 x 128 tile: each wave owns 32 rows of all 64 columns).
    warps_m, warps_n = (4, 1) if block_m >= 2 * block_n else (2, 2)
    return _DirectConfig(
        block_m,
        block_n,
        block_k,
        warps_m,
        warps_n,
        num_stages,
        block_m * block_n >= _AGPR_MIN_TILE_AREA,
        rotate_k,
    )


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


class _RowRange(NamedTuple):
    lo: int
    hi: int
    # Rotate the K order (ROTATE_K). A row's bits depend on this flag, so it
    # holds for a whole range: within one range they depend only on the row.
    rotate_k: bool


# By (N, K): row ranges measured faster than hipBLASLt (torch.mm, default and
# TunableOp-tuned) and the other gemm.mv solutions in cold-cache graph replay
# on MI350X, at every row count timed inside the range (17, 24, 32, 33, 48,
# 64, 65, 72, 80, 96, 104, 112, 120, 128, 129, 136, 144, 160, 176, 184, 192,
# 193, 208, 224, 240, 248, 256; four weight placements, 15 rounds, two or
# three runs). Qwen4-35B-A3B TP1; the ratios are to the solution the rows had
# before (hipBLASLt or regtile).
#
# Audit (scratch/audit; every row of 1-64 and 4-step rows to 256, the range
# edges and prefill rows; weights rotated over >= 2 GB so every launch reads
# cold weights, no cache-clear writes, graph replay, Proton device time,
# interleaved rounds, two placements, ratio CI over the paired rounds; the
# server's eager profiles, two GPUs with roles swapped, agree within a median
# 5% on the ratio): the ratios quoted below were taken with the memset clear
# and hold for most rows (medians 0.89-0.91 at in_proj / QKV / PLE KV 17-128,
# 0.77-0.78 at 129-192 for QKV and PLE KV), but four narrow row bands are
# slower than hipBLASLt (ratio, loss rows): in_proj 164-192 (1.05, all eight
# timed), PLE KV 200-240 (1.09, all eleven), indexer 74-96 (1.17, all eight),
# and the LM head 145-192 (1.04-1.08 in the serving state, all eighteen: the
# back-to-back graph loop gives 1.40 because hipBLASLt runs 17% faster there,
# 231 against 278 us, than behind other kernels). Their rows stay here: every
# other registered launcher, tried on those rows with its table ignored, is
# slower still except the stream GEMM at indexer 74-128 (6.2-6.6 us against
# 6.8-7.0, 5-10% faster than this kernel but 1.05-1.10x hipBLASLt; not moved),
# and hipBLASLt does not ship. Rows 164-192 of in_proj and 200-240 of PLE KV
# lose 4-12%, 1-2 us a call.
#
# K rotation pays where two row tiles of 128 x 128 (193+ rows, or in_proj's
# 129+) read the activation: rotated, the 2 x 72..97 programs no longer read
# one K slice of it at once (all the same few L2 channels). On one-row-tile
# configs it measured within +-4% either way and stays off.
_DIRECT_ROWS: dict[tuple[int, int], tuple[_RowRange, ...]] = {
    # GDN in_proj: 0.93-0.97x at 17-64, 0.90-0.97x at 65-120 (six placements
    # at 80, 112 and 120: 0.96x); 128 rows tie hipBLASLt's same 64 x 128 tile
    # (0.93-1.01x over three runs). 129-256 rotated: 0.92-0.96x of regtile at
    # 176-256 (three runs); at 129-175 hipBLASLt picks 64 x 160..192 tiles and
    # the rotated 128 x 128 tile ties them (1.00-1.03x at 129-160, 0.90-0.92x
    # at 168-175, three placements; the plain K order is 1.08-1.13x there).
    (12352, 2048): (_RowRange(17, 128, False), _RowRange(129, 256, True)),
    # Attention QKV: 0.92-0.98x at 17-64, 0.84-0.90x at 65-128, 0.92-0.97x
    # at 129-192 (regtile); 193-256 rotated: 0.96-0.98x of regtile (three
    # runs) and 0.93-0.99x of hipBLASLt at 249-256 (four placements at every
    # row). 257-441 rows (prefill of a short prompt) rotated, every 8th row,
    # three placements: 0.76-0.83x at 257-313 and 353-377, 0.98-1.02x at
    # 321-345 and 385-433, 0.90x at 441; the plain K order is 1.04-1.07x at
    # 321-345, and from 449 hipBLASLt is 6-11% faster either way.
    (9216, 2048): (_RowRange(17, 192, False), _RowRange(193, 441, True)),
    # PLE KV: 0.94-0.97x at 17-48 (64 ties), 0.86-0.92x at 65-128, 0.94-0.97x
    # at 129-192; 193-256 rotated: 0.95-0.99x of regtile (three runs);
    # 257-377 rotated, every 8th row: 0.77-0.94x of hipBLASLt (from 385
    # hipBLASLt is 7-13% faster).
    (10240, 2048): (_RowRange(17, 192, False), _RowRange(193, 377, True)),
    # GDN out_proj and attention o_proj: 0.88-0.95x at 129-192 and 240-256
    # (regtile), 0.98-0.99x at 208-224 (hipBLASLt); ties regtile at 64-128;
    # 257-1024 rows (every 24th row, three placements): 0.75-0.99x of
    # hipBLASLt (from 1280 it is 3-13% faster).
    (2048, 4096): (_RowRange(129, 1024, False),),
    # MTP fc: 0.87-0.94x at 129-256 (regtile); ties it at 64-128. 257-1024
    # rows (the draft extend's four residual streams of up to 64 requests x 4
    # tokens): 0.54-0.68x of hipBLASLt at 257-512, 0.85-0.94x at 640-1024.
    (2048, 2048): (_RowRange(129, 1024, False),),
    # QSA indexer projection: 0.75-0.77x at 97-128, 0.60-0.85x at 129-256
    # (hipBLASLt; the weight-streaming GEMM takes 17-73 rows); at 74-96 rows,
    # where hipBLASLt took them, this GEMM ties it (1.00-1.03x, four
    # placements at every row).
    # 257-1152 and 1217-1665 rows (every 64th row): 0.59-0.84x of hipBLASLt;
    # it is 8% faster at 1153 and 7-17% at 1729-1857.
    (640, 2048): (_RowRange(74, 1152, False), _RowRange(1217, 1665, False)),
    # MoE router, 1 MB weight: the decode GEMM takes 17-256 rows; 257-1280
    # rows (every 32nd row, three placements): 0.51-0.89x of hipBLASLt (the
    # rotated order ties it, 0.95-1.02x, from 1025).
    (256, 2048): (_RowRange(257, 1280, False),),
    # The BF16 LM head (248320 x 2048) left this table: at 145-192 rows this
    # GEMM was 1.04-1.08x hipBLASLt in the audit; the quadrant GEMM
    # (quad.py) takes them at 0.98-1.00x.
}


def _row_range(M: int, N: int, K: int) -> _RowRange | None:
    return next((r for r in _DIRECT_ROWS.get((N, K), ()) if r.lo <= M <= r.hi), None)


def supports_gluon_mm_a16w16_direct_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the direct-to-LDS GEMM has a measured row range for M.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when ``(N, K)`` has a measured range holding ``M``.
    """
    return _row_range(M, N, K) is not None


def measured_rows_gluon_mm_a16w16_direct_gfx950(
    N: int, K: int, device_index: int
) -> tuple[int, ...]:
    """One row count of each tile config inside a weight's measured ranges.

    Args:
        N: Weight rows.
        K: Inner dimension.
        device_index: GPU whose CU count shapes the tiles.

    Returns:
        Row counts whose binaries cover every measured row count; empty when
        the weight has none.
    """
    cus = _num_cus(device_index)
    rows = {}
    for lo, hi, rotate_k in _DIRECT_ROWS.get((N, K), ()):
        for m in range(lo, hi + 1):
            rows.setdefault(_config(m, N, K, cus, rotate_k), m)
    return tuple(sorted(rows.values()))


def _options(M: int, N: int, K: int, device_index: int) -> dict:
    # Shapes without a measured range (direct calls) keep the plain K order.
    row_range = _row_range(M, N, K)
    rotate_k = row_range is not None and row_range.rotate_k
    config = _config(M, N, K, _num_cus(device_index), rotate_k)
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        WARPS_M=config.warps_m,
        WARPS_N=config.warps_n,
        NUM_STAGES=config.num_stages,
        NUM_XCDS=8,
        ACC_AGPR=config.acc_agpr,
        ROTATE_K=config.rotate_k,
        num_warps=config.warps_m * config.warps_n,
        schedule_hint="mfma-schedule",
    )


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"direct-to-LDS GEMM expects [M, K] x [N, K] -> [M, N], got "
            f"{tuple(A.shape)} {tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"direct-to-LDS GEMM expects BF16 tensors, got {A.dtype} {B.dtype} "
            f"{out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError("direct-to-LDS GEMM expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError("direct-to-LDS GEMM expects contiguous tensors")
    for name, tensor in (("activation", A), ("weight", B), ("output", out)):
        if tensor.data_ptr() % _ALIGN.value:
            raise ValueError(
                f"direct-to-LDS GEMM needs a {_ALIGN.value}-byte aligned {name}"
            )
    # Whole K tiles (64 or 128) and more of them than LDS stages; N % 8 keeps
    # every output row 16-byte aligned.
    if K % 64 or K < 256 or N % 8:
        raise ValueError(
            f"direct-to-LDS GEMM needs K % 64 == 0, K >= 256 and N % 8 == 0, got "
            f"N={N}, K={K}"
        )


def compile_gluon_mm_a16w16_direct_gfx950(B: torch.Tensor, M: int) -> None:
    """Compile, without launching, the binary that serves ``M`` rows.

    One binary per tile config of the weight (see ``_tile``); M is a runtime
    argument.

    Args:
        B: Contiguous ``[N, K]`` BF16 weight on a GPU.
        M: A row count the binary serves.
    """
    N, K = B.shape
    A = torch.empty((M, K), dtype=B.dtype, device=B.device)
    out = torch.empty((M, N), dtype=B.dtype, device=B.device)
    _check_operands(A, B, out)
    compile_ahead(
        gluon_mm_a16w16_direct_gfx950,
        A,
        B,
        out,
        M,
        **_options(M, N, K, B.device.index),
    )


def launch_gluon_mm_a16w16_direct_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute dense ``A @ B.T`` with direct-to-LDS whole-K tiles.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device, 16-byte
            aligned.
        out: Contiguous ``[M, N]`` BF16 destination, 16-byte aligned, or None
            to allocate one.

    Returns:
        ``[M, N]`` BF16 product. A row's bits depend only on that row and the
        weight.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"direct-to-LDS GEMM expects 2-D operands, got {A.shape} {B.shape}"
        )
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    options = _options(M, N, K, A.device.index)
    grid = triton.cdiv(M, options["BLOCK_M"]) * triton.cdiv(N, options["BLOCK_N"])
    gluon_mm_a16w16_direct_gfx950[(grid,)](A, B, out, M, **options)
    return out
