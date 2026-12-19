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

"""GFX950 Qwen4 gated hyper-connection mix kernels.

Decode batches run the mix as two launches instead of two GEMMs and two
epilogues: a split-K down projection whose last split applies the projection
scale and SiLU (and emits the inject logits), and an up projection whose
epilogue gates and sums the normalized branches. Prefill batches keep the
down projection a GEMM and run the gated up projection as one pipelined
launch, so the ``[rows, 4 * H]`` gate tensor never reaches memory.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

__all__ = [
    "launch_gluon_hyperconnection_mix_gfx950",
    "launch_gluon_hyperconnection_mix_up_prefill_gfx950",
    "pack_gluon_hyperconnection_up_weight_gfx950",
    "supports_gluon_hyperconnection_mix_gfx950",
    "supports_gluon_hyperconnection_mix_up_prefill_gfx950",
]

# Every supported shape runs the split-K pair up to this many rows. A caller
# that selects by row count alone sends each batch of up to ``MAX_ROWS`` rows
# to the launcher, so this bound does not grow.
MAX_ROWS = 192
# Largest decode batch: 256 rows is 64 requests with three speculative tokens.
# Past ``MAX_ROWS``, a shape runs the pair while its down launch stays within
# ``_MAX_DOWN_WORKGROUPS``. The row count is a runtime value inside each tile
# bucket; the split-K workspace is sized from the bucket's largest row count
# (``_workspace``).
MAX_SPLIT_K_ROWS = 256
# Past this many down-projection workgroups (about 2.5 per CU) the split-K pair
# no longer beats a GEMM down projection plus the pipelined up projection: each
# extra 64-row tile adds ``n_tiles * split_k`` workgroups that each stream 128
# KB of activation (the down projection grows by about 0.03 us per row). Cold
# cache sweeps: at HC4/H2048/R256 the pair wins up to 256 rows (544
# workgroups; 193 to 256 rows: 25 to 27 us against 30 to 31 us) and breaks even
# near 400; at HC4/H2560/R320 it wins up to 192 rows (630 workgroups) and loses
# 1 to 2 us at 256 (840).
_MAX_DOWN_WORKGROUPS = 640
_BOUND_BLOCK_M = 64
_BOUND_BLOCK_N = 16
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
# Elements between tile counters: 16 int32 are one 64-byte line.
_COUNTER_STRIDE = 16
# Packed up weight (``pack_gluon_hyperconnection_up_weight_gfx950``): one MFMA
# B operand is 16 weight rows by 32 rank elements, each lane holding 8
# consecutive rank elements of one row. The canonical row-major weight is the
# same layout with blocks of one row.
_PACK_ROWS = 16
_CANONICAL_PACK_ROWS = 1
_PACK_LANE = 8
_workspaces: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _mix_down_launch_metadata(grid, kernel, args):
    """Report the down projection work and traffic, partials included."""
    m = args["M"]
    k = args["K"]
    n = args["NP"]
    elem = args["a_ptr"].element_size()
    partials = grid[0] * args["BLOCK_M"] * args["BLOCK_N"] * 4
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": m * k * elem + n * k * elem + m * n * elem + 2 * partials,
    }


def _mix_up_launch_metadata(grid, kernel, args):
    """Report the up projection plus the gated branch sum."""
    m = args["M"]
    rank = args["R"]
    hidden = args["H"]
    branches = args["HC"]
    elem = args["act_ptr"].element_size()
    return {
        "name": kernel.name,
        "flops16": 2 * m * branches * hidden * rank,
        "flops32": 3 * m * branches * hidden,
        "bytes": (
            m * rank + branches * hidden * rank + m * branches * hidden + m * hidden
        )
        * elem,
    }


@gluon.constexpr_function
def _coalesced_layout(rows, cols, num_warps, k_dim):
    """Blocked layout giving each lane 16 contiguous bytes along ``k_dim``.

    Operands loaded this way are read from memory once per workgroup; the
    conversion to the MFMA operand layout broadcasts them through LDS to
    every wave that needs them.
    """
    if k_dim == 1:
        lanes_k = min(64, cols // 8)
        return gl.BlockedLayout(
            [1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0]
        )
    lanes_k = min(64, rows // 8)
    return gl.BlockedLayout([8, 1], [lanes_k, 64 // lanes_k], [1, num_warps], [0, 1])


@gluon.jit(
    launch_metadata=_mix_down_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_gfx950(
    a_ptr,
    w_ptr,
    act_ptr,
    inject_ptr,
    partial_ptr,
    counter_ptr,
    M,
    stride_am,
    stride_actm,
    stride_injm,
    projection_scale,
    K: gl.constexpr,
    NP: gl.constexpr,
    LOWRANK: gl.constexpr,
    N_TILES: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    COUNTER_STRIDE: gl.constexpr,
):
    """Down projection ``a @ w.T`` with a scale-SiLU epilogue.

    Programs are ``(m_tile, n_tile, split)``. Each split stores its FP32
    partial and bumps the tile counter; the last split sums the partials in
    split order (deterministic), rounds the projection to the input dtype as
    a standalone GEMM would, applies ``projection_scale``, writes
    ``silu(.)`` for the first ``LOWRANK`` columns and the scaled inject logits
    for the rest, and resets the counter. Tile counters sit ``COUNTER_STRIDE``
    elements apart, one cache line each: arrivals on one line serialize in
    the memory-side atomic unit, so packed counters cost about 1 us per
    launch.
    """
    pid = gl.program_id(0)
    split = pid % SPLIT_K
    tile = pid // SPLIT_K
    m_tile = tile // N_TILES
    n_tile = tile % N_TILES

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)

    # One K tile per program, so every load is issued before the first MFMA.
    gl.static_assert(K == SPLIT_K * BLOCK_K, "each split must be one K tile")
    k_base = split * BLOCK_K
    a_layout: gl.constexpr = _coalesced_layout(BLOCK_M, BLOCK_K, gl.num_warps(), 1)
    b_layout: gl.constexpr = _coalesced_layout(BLOCK_K, BLOCK_N, gl.num_warps(), 0)
    # Rows past M and weight rows past NP are clamped instead of masked; the
    # epilogue masks drop them.
    a_rows = gl.minimum(
        m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout)), M - 1
    )
    b_rows = gl.minimum(
        n_tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout)), NP - 1
    )
    a = cdna4.buffer_load(
        a_ptr,
        gl.expand_dims(a_rows * stride_am + k_base, 1)
        + gl.expand_dims(gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0),
    )
    b = cdna4.buffer_load(
        w_ptr,
        gl.expand_dims(gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)) + k_base, 1)
        + gl.expand_dims(b_rows * K, 0),
    )
    acc = cdna4.mfma(
        gl.convert_layout(a, dot_a),
        gl.convert_layout(b, dot_b),
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma),
    )

    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    if SPLIT_K > 1:
        tile_elems: gl.constexpr = BLOCK_M * BLOCK_N
        partial_offsets = gl.expand_dims(offs_cm * BLOCK_N, 1) + gl.expand_dims(
            offs_cn, 0
        )
        cdna4.buffer_store(
            acc,
            partial_ptr + (tile * SPLIT_K + split) * tile_elems,
            partial_offsets,
            cache=".wt",
        )
        # Publish the partial without an acq_rel atomic: ".wt" writes
        # through, each wave waits for its stores (vmcnt), and the barrier
        # orders every wave's stores before the counter bump.
        wait_vmem()
        gl.barrier()
        arrived = gl.atomic_add(
            counter_ptr + tile * COUNTER_STRIDE, 1, sem="relaxed", scope="gpu"
        )
        if arrived != SPLIT_K - 1:
            return
        # Sum in split order; ".cv" bypasses caches holding stale lines from
        # other XCDs.
        acc = cdna4.buffer_load(
            partial_ptr + tile * SPLIT_K * tile_elems, partial_offsets, cache=".cv"
        )
        for s in gl.static_range(1, SPLIT_K):
            acc += cdna4.buffer_load(
                partial_ptr + (tile * SPLIT_K + s) * tile_elems,
                partial_offsets,
                cache=".cv",
            )
        gl.store(counter_ptr + tile * COUNTER_STRIDE, 0)

    cm = m_tile * BLOCK_M + offs_cm
    cn = n_tile * BLOCK_N + offs_cn
    row_ok = gl.expand_dims(cm < M, 1)
    value = acc.to(act_ptr.dtype.element_ty).to(gl.float32) * projection_scale
    is_down = gl.expand_dims(cn < LOWRANK, 0)
    activated = value / (1.0 + gl.exp(-value))
    act_offs = gl.expand_dims(cm * stride_actm, 1) + gl.expand_dims(cn, 0)
    cdna4.buffer_store(
        activated.to(act_ptr.dtype.element_ty),
        act_ptr,
        act_offs,
        mask=row_ok & is_down,
    )
    if NP > LOWRANK:
        is_inject = gl.expand_dims((cn >= LOWRANK) & (cn < NP), 0)
        inj_offs = gl.expand_dims(cm * stride_injm, 1) + gl.expand_dims(cn - LOWRANK, 0)
        cdna4.buffer_store(
            value.to(inject_ptr.dtype.element_ty),
            inject_ptr,
            inj_offs,
            mask=row_ok & is_inject,
        )


@gluon.jit(
    launch_metadata=_mix_up_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_up_gfx950(
    act_ptr,
    up_ptr,
    normalized_ptr,
    out_ptr,
    M,
    stride_actm,
    stride_nm,
    stride_om,
    R: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_R: gl.constexpr,
    WARPS_M: gl.constexpr,
    PACK_ROWS: gl.constexpr,
    PACK_LANE: gl.constexpr,
):
    """Up projection with the gated branch sum as its epilogue.

    Program ``(m_tile, h_tile)`` computes the gate logits of hidden columns
    ``h`` of every branch, ``act @ up[b * H + h].T``, as one MFMA tile whose
    columns are ``(branch, h)`` with one branch per wave column. It rounds
    them to the input dtype as a standalone GEMM would, and writes
    ``mean_b(sigmoid(gate_b) * normalized[:, b * H + h])``.

    ``up_ptr`` is the up weight in blocks of ``PACK_ROWS`` rows. With 16 it is
    in MFMA operand order (``pack_gluon_hyperconnection_up_weight_gfx950``):
    each weight load is one contiguous kilobyte that lands in the operand
    registers, with no LDS pass. With 1 it is the canonical row-major weight.
    """
    pid = gl.program_id(0)
    H_TILES: gl.constexpr = H // BLOCK_H
    m_tile = pid // H_TILES
    h_tile = pid % H_TILES
    BLOCK_N: gl.constexpr = HC * BLOCK_H

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, HC],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)

    # The rank is covered by a power-of-two head and tail so that every load
    # is issued before the first MFMA (one memory round trip). A tail must
    # fill at least one 32-deep MFMA K step.
    R_HEAD: gl.constexpr = BLOCK_R
    R_TAIL: gl.constexpr = R - BLOCK_R
    gl.static_assert(
        R_TAIL == 0 or (R_TAIL >= 32 and (R_TAIL & (R_TAIL - 1)) == 0),
        "rank must be the head tile plus a power-of-two tail of at least 32",
    )
    # Weight offset of element (rank r, row n): block n // PACK_ROWS, then the
    # 8-element lane slice r // 8, then row n % PACK_ROWS, then r % 8, so
    # consecutive lane slices of a row are PACK_ROWS * PACK_LANE elements
    # apart, LANE_SKIP more than in the canonical layout (blocks of one row,
    # where every term below that PACK_ROWS adds is zero). The tile's rows
    # start on a block (H and BLOCK_H are multiples of PACK_ROWS).
    gl.static_assert(
        H % PACK_ROWS == 0 and BLOCK_H % PACK_ROWS == 0 and R % 32 == 0,
        "up weight blocks need whole tiles and a rank of whole MFMA K steps",
    )
    LANE_SKIP: gl.constexpr = (PACK_ROWS - 1) * PACK_LANE
    offs_bc = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    b_rows = (offs_bc // BLOCK_H) * H + h_tile * BLOCK_H + offs_bc % BLOCK_H
    b_cols = b_rows * R - (offs_bc % PACK_ROWS) * (R - PACK_LANE)
    offs_rh = gl.arange(0, R_HEAD, gl.SliceLayout(1, dot_b))
    head_layout: gl.constexpr = _coalesced_layout(BLOCK_M, R_HEAD, gl.num_warps(), 1)
    head_rows = gl.minimum(
        m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, head_layout)), M - 1
    )
    a_head = cdna4.buffer_load(
        act_ptr,
        gl.expand_dims(head_rows * stride_actm, 1)
        + gl.expand_dims(gl.arange(0, R_HEAD, gl.SliceLayout(0, head_layout)), 0),
    )
    b_head = cdna4.buffer_load(
        up_ptr,
        gl.expand_dims(offs_rh + (offs_rh // PACK_LANE) * LANE_SKIP, 1)
        + gl.expand_dims(b_cols, 0),
    )
    if R_TAIL > 0:
        tail_layout: gl.constexpr = _coalesced_layout(
            BLOCK_M, R_TAIL, gl.num_warps(), 1
        )
        tail_rows = gl.minimum(
            m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, tail_layout)),
            M - 1,
        )
        a_tail = cdna4.buffer_load(
            act_ptr,
            gl.expand_dims(tail_rows * stride_actm + R_HEAD, 1)
            + gl.expand_dims(gl.arange(0, R_TAIL, gl.SliceLayout(0, tail_layout)), 0),
        )
        offs_rt = gl.arange(0, R_TAIL, gl.SliceLayout(1, dot_b))
        b_tail = cdna4.buffer_load(
            up_ptr + R_HEAD * PACK_ROWS,
            gl.expand_dims(offs_rt + (offs_rt // PACK_LANE) * LANE_SKIP, 1)
            + gl.expand_dims(b_cols, 0),
        )

    offs_cm = m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cc = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    c_cols = (offs_cc // BLOCK_H) * H + h_tile * BLOCK_H + offs_cc % BLOCK_H
    c_rows = gl.minimum(offs_cm, M - 1)
    normalized = cdna4.buffer_load(
        normalized_ptr,
        gl.expand_dims(c_rows * stride_nm, 1) + gl.expand_dims(c_cols, 0),
    )

    acc = cdna4.mfma(
        gl.convert_layout(a_head, dot_a),
        b_head,
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma),
    )
    if R_TAIL > 0:
        acc = cdna4.mfma(gl.convert_layout(a_tail, dot_a), b_tail, acc)
    gate = acc.to(out_ptr.dtype.element_ty).to(gl.float32)
    gated = normalized.to(gl.float32) / (1.0 + gl.exp(-gate))
    mixed = gl.sum(gl.reshape(gated, [BLOCK_M, HC, BLOCK_H]), axis=1) / HC

    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [64 // BLOCK_H, BLOCK_H], [WARPS_M * HC, 1], [1, 0]
    )
    mixed = gl.convert_layout(mixed, out_layout)
    offs_om = m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    offs_oh = h_tile * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, out_layout))
    cdna4.buffer_store(
        mixed.to(out_ptr.dtype.element_ty),
        out_ptr,
        gl.expand_dims(offs_om * stride_om, 1) + gl.expand_dims(offs_oh, 0),
        mask=gl.expand_dims(offs_om < M, 1),
    )


@gluon.constexpr_function
def _prefill_a_layout(block_k, num_warps):
    """16-byte lanes along K; each warp copies whole contiguous K rows."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _prefill_b_layout(block_k, num_warps):
    """16-byte lanes along K of each weight row."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([8, 1], [lanes_k, 64 // lanes_k], [1, num_warps], [0, 1])


@gluon.constexpr_function
def _prefill_shared_a(block_m, block_k):
    """K-contiguous rows, padded by 16 elements every 512 against bank conflicts."""
    bases = [[0, 1 << i] for i in range(block_k.bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(block_m.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_m, block_k])


@gluon.constexpr_function
def _prefill_shared_b(block_k, block_n):
    bases = [[1 << i, 0] for i in range(block_k.bit_length() - 1)]
    bases += [[0, 1 << i] for i in range(block_n.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_k, block_n])


@gluon.constexpr_function
def _branch_layout(hc, block_h, num_warps):
    """``[rows, branch, hidden]`` with every branch of 8 hidden columns in a lane.

    Loads of the normalized branches are 16 bytes per lane and the branch sum
    stays inside each lane.
    """
    lanes_h = min(64, block_h // 8)
    return gl.BlockedLayout(
        [1, hc, 8], [64 // lanes_h, 1, lanes_h], [num_warps, 1, 1], [2, 1, 0]
    )


@gluon.jit(
    launch_metadata=_mix_up_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_up_prefill_gfx950(
    act_ptr,
    up_ptr,
    normalized_ptr,
    out_ptr,
    M,
    stride_actm,
    stride_nm,
    stride_om,
    R: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Pipelined up projection with the gated branch sum as its epilogue.

    Program ``(m_tile, h_tile)`` computes ``act @ up[b * H + h].T`` for hidden
    columns ``h`` of every branch ``b`` as one ``BLOCK_M x HC * BLOCK_H`` MFMA
    tile, streaming the rank in ``BLOCK_K`` slices through ``STAGES`` LDS
    buffers while the normalized branches load into registers. It rounds the
    gate logits to the input dtype as a standalone GEMM would and writes
    ``mean_b(sigmoid(gate_b) * normalized[:, b * H + h])``.
    """
    pid = gl.program_id(0)
    H_TILES: gl.constexpr = H // BLOCK_H
    gl.static_assert(H_TILES % NUM_XCDS == 0, "hidden tiles must split over XCDs")
    # Hardware places program i on XCD i % NUM_XCDS; give each XCD a
    # contiguous range of hidden tiles so it reads its weight slice once.
    PER_XCD: gl.constexpr = H_TILES // NUM_XCDS
    local = pid // NUM_XCDS
    h_tile = (pid % NUM_XCDS) * PER_XCD + local % PER_XCD
    m_tile = local // PER_XCD
    BLOCK_N: gl.constexpr = HC * BLOCK_H
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_ITERS: gl.constexpr = R // BLOCK_K
    gl.static_assert(K_ITERS * BLOCK_K == R, "rank must be a multiple of BLOCK_K")
    gl.static_assert(K_ITERS >= STAGES, "rank must fill every LDS stage")

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    a_layout: gl.constexpr = _prefill_a_layout(BLOCK_K, NUM_WARPS)
    b_layout: gl.constexpr = _prefill_b_layout(BLOCK_K, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        act_ptr.dtype.element_ty,
        [STAGES, BLOCK_M, BLOCK_K],
        _prefill_shared_a(BLOCK_M, BLOCK_K),
    )
    smem_b = gl.allocate_shared_memory(
        up_ptr.dtype.element_ty,
        [STAGES, BLOCK_K, BLOCK_N],
        _prefill_shared_b(BLOCK_K, BLOCK_N),
    )

    # Row offsets grow with the token count: step the bases in int64 once,
    # then index inside the tile with int32 buffer offsets.
    row_base = m_tile * BLOCK_M
    tile_rows = M - row_base
    act_ptr += row_base.to(gl.int64) * stride_actm
    normalized_ptr += row_base.to(gl.int64) * stride_nm
    out_ptr += row_base.to(gl.int64) * stride_om

    a_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout))
    a_mask = gl.expand_dims(a_r < tile_rows, 1)
    a_offs = gl.expand_dims(a_r * stride_actm, 1) + gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0
    )
    # Tile column c is hidden column h_tile * BLOCK_H + c % BLOCK_H of
    # branch c // BLOCK_H.
    b_c = gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout))
    b_rows = (b_c // BLOCK_H) * H + h_tile * BLOCK_H + b_c % BLOCK_H
    b_offs = gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)), 1
    ) + gl.expand_dims(b_rows * R, 0)
    for t in gl.static_range(STAGES):
        async_copy.buffer_load_to_shared(
            smem_a.index(t), act_ptr, a_offs + t * BLOCK_K, mask=a_mask
        )
        async_copy.buffer_load_to_shared(smem_b.index(t), up_ptr, b_offs + t * BLOCK_K)
        async_copy.commit_group()

    # Issued after the first slices so their waits do not cover it.
    branch: gl.constexpr = _branch_layout(HC, BLOCK_H, NUM_WARPS)
    e_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gl.SliceLayout(2, branch)))
    e_b = gl.arange(0, HC, gl.SliceLayout(0, gl.SliceLayout(2, branch)))
    e_h = h_tile * BLOCK_H + gl.arange(
        0, BLOCK_H, gl.SliceLayout(0, gl.SliceLayout(1, branch))
    )
    rows3 = gl.expand_dims(gl.expand_dims(e_r, 1), 2)
    normalized = cdna4.buffer_load(
        normalized_ptr,
        rows3 * stride_nm
        + gl.expand_dims(gl.expand_dims(e_b * H, 0), 2)
        + gl.expand_dims(gl.expand_dims(e_h, 0), 1),
        mask=rows3 < tile_rows,
        other=0.0,
    )

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma)
    for t in gl.static_range(K_ITERS):
        if K_ITERS - 1 - t < STAGES - 1:
            async_copy.wait_group(K_ITERS - 1 - t)
        else:
            async_copy.wait_group(STAGES - 1)
        a = smem_a.index(t % STAGES).load(dot_a)
        b = smem_b.index(t % STAGES).load(dot_b)
        if t + STAGES < K_ITERS:
            async_copy.buffer_load_to_shared(
                smem_a.index(t % STAGES),
                act_ptr,
                a_offs + (t + STAGES) * BLOCK_K,
                mask=a_mask,
            )
            async_copy.buffer_load_to_shared(
                smem_b.index(t % STAGES), up_ptr, b_offs + (t + STAGES) * BLOCK_K
            )
            async_copy.commit_group()
        acc = cdna4.mfma(a, b, acc)

    gate = gl.convert_layout(
        gl.reshape(acc.to(out_ptr.dtype.element_ty), [BLOCK_M, HC, BLOCK_H]), branch
    ).to(gl.float32)
    gated = normalized.to(gl.float32) / (1.0 + gl.exp(-gate))
    mixed = gl.sum(gated, axis=1) / HC
    out_layout: gl.constexpr = gl.SliceLayout(1, branch)
    o_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    o_h = h_tile * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, out_layout))
    cdna4.buffer_store(
        mixed.to(out_ptr.dtype.element_ty),
        out_ptr,
        gl.expand_dims(o_r * stride_om, 1) + gl.expand_dims(o_h, 0),
        mask=gl.expand_dims(o_r < tile_rows, 1),
    )


def _workspace(
    device: torch.device,
    split_k: int,
    block_m: int,
    block_n: int,
    n_tiles: int,
    max_rows: int,
    workspace_region: Callable[[], contextlib.AbstractContextManager[object]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 split partials and zeroed arrival counters for a tiling.

    Sized for ``max_rows``, the largest row count of the bucket the tiling
    serves, so one buffer serves every row count of the tiling. The last
    split of each tile resets its counter, so the counters are zero again
    whenever a launch completes; launches sharing a workspace (one per device
    and tiling) must therefore be ordered on one stream, as the model's
    hyper-connection layers are.

    The first request for a tiling must run eagerly: under graph capture the
    counter zero fill would only run when that one graph replays, while every
    later launch of the tiling reuses the cached counters. Serving's eager
    warmups before each capture allocate every tiling a graph uses.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    key = (index, split_k, block_m, block_n, n_tiles, max_rows)
    workspace = _workspaces.get(key)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gfx950 hyper-connection mix workspace is not initialized for "
                "graph capture; run this row count eagerly before capture"
            )
        tiles = -(-max_rows // block_m) * n_tiles
        # Persistent: the counters must read zero after a memory release, so
        # both buffers live in the caller's region, which keeps their addresses
        # and contents (a bucket first reached after warmup grows inside it).
        with workspace_region():
            workspace = (
                torch.empty(
                    (tiles * split_k * block_m * block_n,),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.zeros(
                    (tiles * _COUNTER_STRIDE,), dtype=torch.int32, device=device
                ),
            )
        _workspaces[key] = workspace
    return workspace


# Cold-cache rocprofv3 sweeps (48 rotating weight sets, 400 MB, so every call
# reads its weights from HBM) at the HC4/H2048/R256 and HC4/H2560/R320 shapes.
# Down: (largest rows of the tiling, BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M,
# WARPS_N), one K tile per split. Each split's wait for the tile's other
# partials is a store, an acknowledgement, an atomic and a reload, so the best
# tile is the one whose splits arrive together: with the counters on separate
# lines, 512-deep splits of 16 rows (one wave each, 16 splits) beat 1024-deep
# ones at the Qwen4 width up to 128 rows (rows 32 to 128: 0.4 to 1.4 us). At the
# wider Flash-Next width, 20 such splits lose beyond 48 rows, so it keeps the
# 1024-deep tiling.
_DOWN_BLOCK_K = 1024
# Widest hyper-connection width (``hc_count * hidden_size``) given 512-deep splits.
_MAX_WIDE_SHALLOW_SPLITS = 8192


class _DownConfig(NamedTuple):
    """A row bucket's largest row count and its down projection tiling."""

    bucket_rows: int
    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int


def _down_config(rows: int, wide: int) -> _DownConfig:
    """Return the bucket's largest row count and its down projection tiling."""
    if wide <= _MAX_WIDE_SHALLOW_SPLITS:
        if rows <= 128:
            return _DownConfig(128, 16, 16, 512, 1, 1)
        if rows <= 192:
            return _DownConfig(192, 64, 16, _DOWN_BLOCK_K, 4, 1)
        return _DownConfig(MAX_SPLIT_K_ROWS, 32, 16, _DOWN_BLOCK_K, 2, 1)
    if rows <= 32:
        return _DownConfig(32, 16, 16, _DOWN_BLOCK_K, 1, 1)
    return _DownConfig(MAX_SPLIT_K_ROWS, 64, 16, _DOWN_BLOCK_K, 4, 1)


def _up_config(rows: int, lowrank: int, packed: bool) -> tuple[int, int, int]:
    """Return the up projection tiling ``(BLOCK_M, BLOCK_H, WARPS_M)``.

    A workgroup waits for its activation rows and its slice of every branch's
    weight. A rank with a tail (Flash-Next: 256 + 64) holds more data in flight
    per workgroup than a rank that is a single power-of-two head (Qwen4: 256).

    Packed weight (graph-replay sweeps with the weight read from memory, at
    H2048/R256 and H2560/R320): small tiles win while their workgroups still
    start together. A single head keeps 16-row, 16-column tiles to 192 rows
    (within 0.1 us of the best tiling at every row count) and takes 32 by 32
    above (256 rows: 6.2 us against 6.5 to 7.0 us for the other tilings). A
    rank with a tail widens its tiles earlier.

    Canonical weight: a single head wants about 256 workgroups, 16-row tiles
    to 32 rows and then the row tile that keeps that count. A rank with a tail
    does better with fewer, wider tiles.
    """
    single_head = _rank_head(lowrank) == lowrank
    if packed:
        if single_head:
            if rows <= 192:
                return 16, 16, 1
            return 32, 32, 1
        if rows <= 64:
            return 16, 16, 1
        if rows <= 128:
            return 16, 32, 1
        return 32, 32, 1
    if single_head:
        if rows <= 32:
            return 16, 16, 1
        if rows <= 64:
            return 32, 16, 1
        if rows <= 128:
            return 32, 32, 1
        if rows <= 192:
            return 32, 16, 1
        return 64, 32, 1
    if rows <= 16:
        return 16, 16, 1
    if rows <= 32:
        return 32, 16, 1
    if rows <= 48:
        return 16, 32, 1
    if rows <= 96:
        return 32, 32, 1
    if rows <= 128:
        return 32, 16, 1
    if rows <= 192:
        return 64, 32, 1
    return 64, 16, 1


# Largest rank slice the up projection holds in registers at once.
_MAX_RANK_HEAD = 256


def _rank_head(lowrank: int) -> int:
    """Leading power-of-two slice of the rank for the up projection.

    The up projection loads the rank as this head plus the remaining tail, so
    every load is in flight before the first MFMA. The head is the largest
    power of two not above ``lowrank``, capped at ``_MAX_RANK_HEAD``.
    """
    return min(_MAX_RANK_HEAD, 1 << (lowrank.bit_length() - 1))


def _supports_weight_shape(hc_count: int, hidden_size: int, lowrank: int) -> bool:
    """Whether the two-launch mix supports these weights at some row count."""
    if lowrank < 32:
        return False
    tail = lowrank - _rank_head(lowrank)
    return (
        hc_count == 4
        and hidden_size % 16 == 0
        and (hc_count * hidden_size) % _DOWN_BLOCK_K == 0
        and (tail == 0 or (tail >= 32 and tail & (tail - 1) == 0))
    )


def pack_gluon_hyperconnection_up_weight_gfx950(
    up_weight: torch.Tensor, hc_count: int, hidden_size: int, lowrank: int
) -> torch.Tensor | None:
    """Return the up weight in MFMA operand order, or None for other shapes.

    The up projection reads its weight straight into MFMA operand registers:
    lane ``n + 16 * g`` of rank step ``i`` holds elements ``32 * i + 8 * g``
    to ``32 * i + 8 * g + 7`` of weight row ``n`` of a 16-row block. Read from
    the canonical ``[wide, lowrank]`` layout, the four lanes sharing a cache
    line are 16 lanes apart and every load is 64 separate accesses. The packed
    layout stores each ``(16-row block, rank step)`` operand as one contiguous
    kilobyte in lane order, ``[wide / 16, lowrank / 32, 4, 16, 8]``, so a load
    is 16 whole lines (graph replay, weights read from memory, H2048/R256:
    0.3 us less per launch at 8 to 32 rows, 0.9 at 128, 0.7 at 256).

    Args:
        up_weight: Canonical contiguous ``[hc_count * hidden_size, lowrank]``
            FP16/BF16 up weight.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.

    Returns:
        A new tensor of the same shape and dtype, the ``packed_up_weight`` of
        ``launch_gluon_hyperconnection_mix_gfx950``, or None when the
        two-launch mix serves no row count of this shape. The owner refreshes
        it whenever ``up_weight`` changes.
    """
    wide = hc_count * hidden_size
    if up_weight.shape != (wide, lowrank):
        raise ValueError(
            f"up weight must have shape {(wide, lowrank)}, got {tuple(up_weight.shape)}"
        )
    if up_weight.dtype not in _SUPPORTED_DTYPES or not _supports_weight_shape(
        hc_count, hidden_size, lowrank
    ):
        return None
    return (
        up_weight.reshape(
            wide // _PACK_ROWS, _PACK_ROWS, lowrank // 32, 32 // _PACK_LANE, _PACK_LANE
        )
        .permute(0, 2, 3, 1, 4)
        .reshape(wide, lowrank)
        .contiguous()
    )


def supports_gluon_hyperconnection_mix_gfx950(
    rows: int, hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the two-launch mix supports this shape.

    Every row count up to ``MAX_ROWS`` is supported. Batches of more rows, up
    to ``MAX_SPLIT_K_ROWS``, also need a down launch of at most
    ``_MAX_DOWN_WORKGROUPS`` workgroups, the measured bound of the split-K
    pair's advantage over the GEMM path, counted for the tiling it was
    measured with. The down projection gives each split one 512- or
    ``_DOWN_BLOCK_K``-deep slice of ``hc_count * hidden_size``. The up
    projection covers the rank with a power-of-two head of at least one
    32-deep MFMA K step and an optional power-of-two tail that also fills at
    least one K step.
    """
    # The bound is that of the 64-row, 16-column, 1024-deep tiling it was
    # measured with, whatever tiling serves the rows.
    down_workgroups = (
        -(-rows // _BOUND_BLOCK_M)
        * -(-(lowrank + hc_count) // _BOUND_BLOCK_N)
        * (hc_count * hidden_size // _DOWN_BLOCK_K)
    )
    return (
        1 <= rows <= MAX_SPLIT_K_ROWS
        and (rows <= MAX_ROWS or down_workgroups <= _MAX_DOWN_WORKGROUPS)
        and _supports_weight_shape(hc_count, hidden_size, lowrank)
    )


def launch_gluon_hyperconnection_mix_gfx950(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
    workspace_region: Callable[
        [], contextlib.AbstractContextManager[object]
    ] = contextlib.nullcontext,
    *,
    packed_up_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix normalized hyper-connection branches in two launches.

    Args:
        normalized: Contiguous ``[rows, hc_count * hidden_size]`` FP16/BF16
            branches, within the rows ``supports_gluon_hyperconnection_mix_gfx950``
            accepts (every row count up to ``MAX_ROWS``, at most
            ``MAX_SPLIT_K_ROWS``).
        projection_weight: Contiguous ``[stored_rows, wide]`` fused mix-down /
            inject weight; ``stored_rows`` is ``projection_rows`` or that
            rounded up to eight rows by model-loading padding, which is never
            read.
        up_weight: Contiguous ``[wide, lowrank]`` mix-up weight.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.
        projection_rows: Logical weight rows: ``lowrank``, or ``lowrank +
            hc_count`` with inject logits.
        projection_scale: Scale applied to the down and inject projections.
        workspace_region: Factory of the allocation scope entered around each
            new persistent split-K workspace; a runtime that releases memory
            passes a scope that preserves the storage. Optional, so that a
            caller written before this argument still works: without it the
            workspace comes from the ordinary allocator, as it did then.
        packed_up_weight: Optional contiguous copy of ``up_weight`` in MFMA
            operand order (``pack_gluon_hyperconnection_up_weight_gfx950``).
            The up projection reads it in place of ``up_weight``, as whole
            cache lines. Without it the up projection reads ``up_weight``, to
            the same bits.

    Returns:
        The mixed ``[rows, hidden_size]`` tensor and the ``[rows, hc_count]``
        inject logits (``None`` without inject rows), in the input dtype.
    """
    rows, wide = normalized.shape
    padded_rows = -(-projection_rows // 8) * 8
    packed = packed_up_weight is not None
    up_weights = (up_weight, packed_up_weight) if packed else (up_weight,)
    if (
        normalized.dtype not in _SUPPORTED_DTYPES
        or projection_weight.dtype != normalized.dtype
        or any(t.dtype != normalized.dtype for t in up_weights)
        or not all(
            t.is_contiguous() for t in (normalized, projection_weight, *up_weights)
        )
        or wide != hc_count * hidden_size
        or any(t.shape != (wide, lowrank) for t in up_weights)
        or projection_rows not in (lowrank, lowrank + hc_count)
        or projection_weight.shape not in ((projection_rows, wide), (padded_rows, wide))
        or not supports_gluon_hyperconnection_mix_gfx950(
            rows, hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 hyper-connection mix requires contiguous FP16/BF16 tensors, "
            f"up to {MAX_ROWS} rows, or up to {MAX_SPLIT_K_ROWS} rows within the "
            "split-K launch bound, four "
            f"branches, a wide dimension divisible by {_DOWN_BLOCK_K} and a "
            f"rank of a power-of-two head (at most {_MAX_RANK_HEAD}) of at "
            "least 32 plus an optional power-of-two tail of at least 32"
        )
    device = normalized.device
    dtype = normalized.dtype
    activated = torch.empty((rows, lowrank), dtype=dtype, device=device)
    inject = (
        torch.empty((rows, hc_count), dtype=dtype, device=device)
        if projection_rows > lowrank
        else None
    )
    mixed = torch.empty((rows, hidden_size), dtype=dtype, device=device)

    down = _down_config(rows, wide)
    split_k = wide // down.block_k
    n_tiles = -(-projection_rows // down.block_n)
    partial, counters = _workspace(
        device,
        split_k,
        down.block_m,
        down.block_n,
        n_tiles,
        down.bucket_rows,
        workspace_region,
    )
    gluon_hyperconnection_mix_gfx950[(-(-rows // down.block_m) * n_tiles * split_k,)](
        normalized,
        projection_weight,
        activated,
        activated if inject is None else inject,
        partial,
        counters,
        rows,
        normalized.stride(0),
        activated.stride(0),
        0 if inject is None else inject.stride(0),
        float(projection_scale),
        K=wide,
        NP=projection_rows,
        LOWRANK=lowrank,
        N_TILES=n_tiles,
        BLOCK_M=down.block_m,
        BLOCK_N=down.block_n,
        BLOCK_K=down.block_k,
        SPLIT_K=split_k,
        WARPS_M=down.warps_m,
        WARPS_N=down.warps_n,
        COUNTER_STRIDE=_COUNTER_STRIDE,
        num_warps=down.warps_m * down.warps_n,
        **extern_compile_options(),
    )

    block_m, block_h, warps_m = _up_config(rows, lowrank, packed)
    gluon_hyperconnection_mix_up_gfx950[
        (-(-rows // block_m) * (hidden_size // block_h),)
    ](
        activated,
        packed_up_weight if packed else up_weight,
        normalized,
        mixed,
        rows,
        activated.stride(0),
        normalized.stride(0),
        mixed.stride(0),
        R=lowrank,
        H=hidden_size,
        HC=hc_count,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_R=_rank_head(lowrank),
        WARPS_M=warps_m,
        PACK_ROWS=_PACK_ROWS if packed else _CANONICAL_PACK_ROWS,
        PACK_LANE=_PACK_LANE,
        num_warps=warps_m * hc_count,
    )
    return mixed, inject


# Cold-cache sweeps at the Qwen3.8 HC4/H2560/R320 shapes from 193 to 8192
# rows: (BLOCK_M, BLOCK_H, BLOCK_K, STAGES, WARPS_M, WARPS_N). 128-row by
# 4 x 32-column tiles keep three four-wave programs resident per CU, so one
# program's epilogue overlaps the others' weight and activation slices.
_PREFILL_UP_CONFIG = (128, 32, 32, 3, 2, 2)
_NUM_XCDS = 8


def supports_gluon_hyperconnection_mix_up_prefill_gfx950(
    hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the pipelined up projection supports this shape."""
    _, block_h, block_k, stages, _, _ = _PREFILL_UP_CONFIG
    return (
        hc_count == 4
        and hidden_size % (block_h * _NUM_XCDS) == 0
        and lowrank % block_k == 0
        and lowrank // block_k >= stages
    )


def launch_gluon_hyperconnection_mix_up_prefill_gfx950(
    activated: torch.Tensor,
    up_weight: torch.Tensor,
    normalized: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> torch.Tensor:
    """Gate and sum normalized branches with one pipelined up projection.

    Args:
        activated: ``[rows, lowrank]`` mix-down activation, unit inner stride.
        up_weight: Contiguous ``[hc_count * hidden_size, lowrank]`` weight.
        normalized: ``[rows, hc_count * hidden_size]`` branches, unit inner
            stride.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.

    Returns:
        ``mean_b(sigmoid(round(activated @ up_b.T)) * normalized_b)`` shaped
        ``[rows, hidden_size]`` in the input dtype, where ``round`` is the
        rounding to that dtype a standalone GEMM applies.
    """
    rows, wide = normalized.shape
    if (
        normalized.dtype not in _SUPPORTED_DTYPES
        or activated.dtype != normalized.dtype
        or up_weight.dtype != normalized.dtype
        or activated.shape != (rows, lowrank)
        or up_weight.shape != (wide, lowrank)
        or wide != hc_count * hidden_size
        or not up_weight.is_contiguous()
        or activated.stride(1) != 1
        or normalized.stride(1) != 1
        or not supports_gluon_hyperconnection_mix_up_prefill_gfx950(
            hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 prefill hyper-connection up projection requires FP16/BF16 "
            "tensors with unit inner strides, four branches, a branch width "
            "divisible by 256 and a rank divisible by 32 of at least 96"
        )
    mixed = torch.empty(
        (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
    )
    if rows == 0:
        return mixed
    block_m, block_h, block_k, stages, warps_m, warps_n = _PREFILL_UP_CONFIG
    gluon_hyperconnection_mix_up_prefill_gfx950[
        (-(-rows // block_m) * (hidden_size // block_h),)
    ](
        activated,
        up_weight,
        normalized,
        mixed,
        rows,
        activated.stride(0),
        normalized.stride(0),
        mixed.stride(0),
        R=lowrank,
        H=hidden_size,
        HC=hc_count,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        STAGES=stages,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_XCDS=_NUM_XCDS,
        num_warps=warps_m * warps_n,
    )
    return mixed
