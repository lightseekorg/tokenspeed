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

"""Register-staged dense16 GEMM on gfx950: whole-K tiles, loads through VGPRs.

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous. Each program
computes one ``BLOCK_M x BLOCK_N`` tile over all of K. Unlike the pipelined
GEMM (direct-to-LDS copies), both operands come through registers:
row-contiguous 16-byte buffer loads issued ``DEPTH`` K tiles ahead, written to
a double-buffered padded LDS tile, and read back in the MFMA operand layouts.
A direct-to-LDS copy keeps at most about 32 KB in flight per CU (the L1
holds it until the LDS write), which at the memory latency of a busy GPU caps a
CU near 16-32 GB/s; register loads are not held there, so a CU keeps several
K tiles of both operands in flight. See the kernel's README entry.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd

cdna4 = gl.amd.cdna4

_ALIGN = gl.constexpr(16)


def _regtile_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["a_ptr"].element_size()
    column_tiles = triton.cdiv(n, args["BLOCK_N"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # Every column tile reads A; the row tiles of a column tile share
        # its weight tile through their XCD's L2.
        "bytes": (column_tiles * m * k + n * k + m * n) * elem,
    }


@gluon.constexpr_function
def _k_contiguous_shared(
    dot_layout, operand_index: int, rows: int, block_k: int, dtype
):
    """Padded LDS layout of a ``[rows, BLOCK_K]`` K-contiguous tile.

    The B operand's helper layout is ``[BLOCK_K, BLOCK_N]``; storing the tile
    as ``[BLOCK_N, BLOCK_K]`` swaps each offset basis, and a permuted view
    gives the operand back.
    """
    if operand_index == 0:
        return cdna4.compute_efficient_padded_shared_layout(
            dot_layout, [rows, block_k], dtype, is_k_contig=True
        )
    layout = cdna4.compute_efficient_padded_shared_layout(
        dot_layout, [block_k, rows], dtype, is_k_contig=True
    )
    return gl.PaddedSharedLayout(
        [list(p) for p in layout.interval_padding_pairs],
        [[b[1], b[0]] for b in layout.offset_bases],
        [],
        [rows, block_k],
    )


@gluon.jit
def _load_k_tile(base, offs, t, BLOCK_K: gl.constexpr, CACHE: gl.constexpr):
    return cdna4.buffer_load(
        ptr=gl.multiple_of(base + t * BLOCK_K, _ALIGN), offsets=offs, cache=CACHE
    )


@gluon.jit(
    launch_metadata=_regtile_launch_metadata,
    do_not_specialize=("M", "a_ptr", "b_ptr", "c_ptr"),
)
def gluon_mm_a16w16_regtile_gfx950(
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
    DEPTH: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    ACC_AGPR: gl.constexpr,
):
    """One output tile over all of K; see the module docstring.

    Program ``pid`` (after the XCD remap) computes row tile
    ``pid % cdiv(M, BLOCK_M)`` of column tile ``pid // cdiv(M, BLOCK_M)``.
    ``DEPTH`` K tiles of each operand are in registers ahead of the one in
    LDS; ``ACC_AGPR`` pins the accumulator to AGPRs.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(K % BLOCK_K == 0, "register-staged GEMM needs whole K tiles")
    K_TILES: gl.constexpr = K // BLOCK_K
    gl.static_assert(K_TILES % DEPTH == 0, "DEPTH must divide the K tiles")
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

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = _k_contiguous_shared(
        dot_a, 0, BLOCK_M, BLOCK_K, a_ptr.dtype.element_ty
    )
    shared_b: gl.constexpr = _k_contiguous_shared(
        dot_b, 1, BLOCK_N, BLOCK_K, b_ptr.dtype.element_ty
    )
    # Row-contiguous loads: a lane reads 16 bytes, BLOCK_K // 8 lanes a row.
    load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 * 8 // BLOCK_K, BLOCK_K // 8], [NUM_WARPS, 1], [1, 0]
    )
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [2, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [2, BLOCK_N, BLOCK_K], shared_b
    )

    # Rows past M and columns past N clamp onto the last one, so every load
    # stays in bounds; the store masks their outputs.
    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(1, load_layout))
    offs_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_layout))
    rows = gl.minimum(row0 + offs_m, M - 1) - row0
    cols = gl.minimum(col0 + offs_n, N - 1) - col0
    a_offs = rows[:, None] * K + offs_k[None, :]
    b_offs = cols[:, None] * K + offs_k[None, :]
    # Bases advance once per program in int64; tile offsets stay int32. The
    # kernel does not specialize its pointers (one binary per weight shape
    # and tile config); it states the 16-byte alignment the launcher checks.
    a_base = gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _ALIGN)
    b_base = gl.multiple_of(b_ptr + col0.to(gl.int64) * K, _ALIGN)

    # K tile 0 goes to LDS; tiles 1..DEPTH wait in registers.
    a_regs = ()
    b_regs = ()
    for d in gl.static_range(DEPTH):
        a_regs = a_regs + (_load_k_tile(a_base, a_offs, d + 1, BLOCK_K, ""),)
        b_regs = b_regs + (_load_k_tile(b_base, b_offs, d + 1, BLOCK_K, ".cg"),)
    smem_a.index(0).store(_load_k_tile(a_base, a_offs, 0, BLOCK_K, ""))
    smem_b.index(0).store(_load_k_tile(b_base, b_offs, 0, BLOCK_K, ".cg"))
    gl.barrier()
    a = smem_a.index(0).load(dot_a)
    b = smem_b.index(0).permute([1, 0]).load(dot_b)

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    # K tile t: its MFMAs run from registers while tile t + 1 moves from
    # registers to the other LDS buffer and tile t + 1 + DEPTH is requested
    # into the freed registers; one barrier, then tile t + 1 is read back.
    # Buffer (t + 1) % 2 was last read for tile t - 1, before the previous
    # barrier. Past the last tile the loads repeat it and nothing reads them.
    for t0 in range(0, K_TILES, DEPTH):
        for d in gl.static_range(DEPTH):
            acc = cdna4.mfma(a, b, acc, cd_regclass=CD)
            smem_a.index((d + 1) % 2).store(a_regs[d])
            smem_b.index((d + 1) % 2).store(b_regs[d])
            t_next = gl.minimum(t0 + d + 1 + DEPTH, K_TILES - 1)
            a_regs = (
                a_regs[:d]
                + (_load_k_tile(a_base, a_offs, t_next, BLOCK_K, ""),)
                + a_regs[d + 1 :]
            )
            b_regs = (
                b_regs[:d]
                + (_load_k_tile(b_base, b_offs, t_next, BLOCK_K, ".cg"),)
                + b_regs[d + 1 :]
            )
            gl.barrier()
            a = smem_a.index((d + 1) % 2).load(dot_a)
            b = smem_b.index((d + 1) % 2).permute([1, 0]).load(dot_b)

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


class _RegtileConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    depth: int
    acc_agpr: bool


# Tile sides a program computes, in rows and columns.
_TILE_SIDES = (32, 64, 128)
# Operand bytes a program keeps in registers ahead of the K tile in LDS: more
# than this measured no faster, and less leaves the loads' latency exposed.
_STAGED_BYTES = 64 * 1024
# A K tile of 128 is used while one stage (both operand tiles) stays within
# this many bytes; larger tiles take K tiles of 64.
_WIDE_STAGE_BYTES = 32 * 1024
# Accumulators move to AGPRs from this tile area on (VGPRs a lane: area / 256).
_AGPR_MIN_TILE_AREA = 128 * 128


def _tile(M: int, N: int, cus: int) -> tuple[int, int]:
    """Tile that gets the weight and activation through the CUs fastest.

    A program streams both operand tiles of its whole K range, so a launch
    takes about ``rounds of programs x (BLOCK_M + BLOCK_N)``: the tile is the
    one minimising that, with fewer, larger programs and then the taller tile
    breaking ties. Hence launches of at most one program per CU (a tile of
    32 x 32 for a 2048-wide weight at 128 rows, 256 programs) that are not
    wider than needed.
    """
    best = min(
        (
            (
                triton.cdiv(triton.cdiv(M, block_m) * triton.cdiv(N, block_n), cus)
                * (block_m + block_n),
                -block_m * block_n,
                -block_m,
            ),
            (block_m, block_n),
        )
        for block_m in _TILE_SIDES
        for block_n in _TILE_SIDES
    )
    return best[1]


def _config(M: int, N: int, K: int, cus: int) -> _RegtileConfig:
    """Tile, K tile and prefetch depth for ``M`` rows of an ``[N, K]`` weight."""
    block_m, block_n = _tile(M, N, cus)
    stage_wide = (block_m + block_n) * 128 * 2
    block_k = 128 if stage_wide <= _WIDE_STAGE_BYTES and K % 128 == 0 else 64
    stage = (block_m + block_n) * block_k * 2
    k_tiles = K // block_k
    # The deepest prefetch within the staged bytes that divides the K tiles and
    # leaves one to load after the prologue's (it requests tiles 1 to DEPTH).
    depth = max(
        d
        for d in range(1, max(1, _STAGED_BYTES // stage) + 1)
        if k_tiles % d == 0 and d < k_tiles
    )
    return _RegtileConfig(
        block_m,
        block_n,
        block_k,
        2,
        2,
        depth,
        block_m * block_n >= _AGPR_MIN_TILE_AREA,
    )


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# By (N, K): row ranges measured faster than hipBLASLt (torch.mm) and the
# other gemm.mv solutions in cold-cache graph replay on MI350X, at every row
# count timed inside the range (17, 20, 24, 28, 32, 33, 40, 48, 56, 64, 65,
# 72, 80, 96, 112, 128, 129, 144, 160, 175, 176, 192, 208, 224, 240, 256; four
# weight placements, 20 rounds). hipBLASLt's own pick jumps with M (the
# heuristic changes solution at 33, 65, 129 and 208 rows), so some ranges
# have holes. Qwen4-35B-A3B TP1; the ratios are to torch.mm.
#
# Audit (scratch/audit, unbiased harness: cold weights from a >= 2 GB rotation,
# graph replay, Proton device time, interleaved rounds, two placements): o_proj
# 65-128 rows are 0.58-0.68x as quoted, MTP fc 33-128 0.53-0.92x, but o_proj
# 49-64 rows are 1.07-1.13x hipBLASLt (all 16 timed rows lose, 0.8-1.2 us a
# call; the server's eager profile ties at 64 rows, 0.998x) and 36-48 rows tie
# it (0.73-1.04x). No other registered kernel takes those rows faster
# (direct 11.1-12.1 us, stream 11.8-12.4 us, hipBLASLt 9.5-10.7 us).
_REGTILE_ROWS: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    # GDN in_proj 176-256, attention QKV 193-248 and PLE KV 193-256 moved to
    # the direct-to-LDS GEMM with K rotation (0.92-0.98x of this kernel).
    # GDN out_proj and attention o_proj: 0.64-0.89x at 33-128 (the stream
    # GEMM takes 17-32, the direct-to-LDS GEMM 129-256).
    (2048, 4096): ((33, 128),),
    # MTP fc: 0.51-0.90x at 33-128 (the stream GEMM takes 17-32, the
    # direct-to-LDS GEMM 129-256).
    (2048, 2048): ((33, 128),),
}


def supports_gluon_mm_a16w16_regtile_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the register-staged GEMM has a measured row range for M.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when ``(N, K)`` has a measured range holding ``M``.
    """
    return any(lo <= M <= hi for lo, hi in _REGTILE_ROWS.get((N, K), ()))


def measured_rows_gluon_mm_a16w16_regtile_gfx950(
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
    for lo, hi in _REGTILE_ROWS.get((N, K), ()):
        for m in range(lo, hi + 1):
            rows.setdefault(_config(m, N, K, cus), m)
    return tuple(sorted(rows.values()))


def _options(M: int, N: int, K: int, device_index: int) -> dict:
    config = _config(M, N, K, _num_cus(device_index))
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        WARPS_M=config.warps_m,
        WARPS_N=config.warps_n,
        DEPTH=config.depth,
        NUM_XCDS=8,
        ACC_AGPR=config.acc_agpr,
        num_warps=config.warps_m * config.warps_n,
        schedule_hint="mfma-schedule",
    )


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"register-staged GEMM expects [M, K] x [N, K] -> [M, N], got "
            f"{tuple(A.shape)} {tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"register-staged GEMM expects BF16 tensors, got {A.dtype} {B.dtype} "
            f"{out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError("register-staged GEMM expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError("register-staged GEMM expects contiguous tensors")
    for name, tensor in (("activation", A), ("weight", B), ("output", out)):
        if tensor.data_ptr() % _ALIGN.value:
            raise ValueError(
                f"register-staged GEMM needs a {_ALIGN.value}-byte aligned {name}"
            )
    # Whole K tiles (the tile configs take 64 or 128) and at least two, so that
    # the prefetch depth can stay below the tile count; N % 8 keeps every
    # output row 16-byte aligned.
    if K % 64 or K < 128 or N % 8:
        raise ValueError(
            f"register-staged GEMM needs K % 64 == 0, K >= 128 and N % 8 == 0, got "
            f"N={N}, K={K}"
        )


def compile_gluon_mm_a16w16_regtile_gfx950(B: torch.Tensor, M: int) -> None:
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
        gluon_mm_a16w16_regtile_gfx950,
        A,
        B,
        out,
        M,
        **_options(M, N, K, B.device.index),
    )


def launch_gluon_mm_a16w16_regtile_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute dense ``A @ B.T`` with register-staged whole-K tiles.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device, 16-byte
            aligned.
        out: Contiguous ``[M, N]`` BF16 destination, 16-byte aligned, or None
            to allocate one.

    Returns:
        ``[M, N]`` BF16 product. A row's bits depend only on that row, the
        weight and the tile config.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"register-staged GEMM expects 2-D operands, got {A.shape} {B.shape}"
        )
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    options = _options(M, N, K, A.device.index)
    grid = triton.cdiv(M, options["BLOCK_M"]) * triton.cdiv(N, options["BLOCK_N"])
    gluon_mm_a16w16_regtile_gfx950[(grid,)](A, B, out, M, **options)
    return out
