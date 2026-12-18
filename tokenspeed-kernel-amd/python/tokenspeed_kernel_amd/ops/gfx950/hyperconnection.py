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
epilogues: a pipelined split-K down projection whose last split applies the projection
scale and SiLU (and emits the inject logits), and an up projection whose
epilogue gates and sums the normalized branches. Prefill batches keep the
down projection a GEMM and run the gated up projection as one pipelined
launch, so the ``[rows, 4 * H]`` gate tensor never reaches memory.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, hw_rcp, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

__all__ = [
    "launch_gluon_hyperconnection_mix_down_gfx950",
    "launch_gluon_hyperconnection_mix_gfx950",
    "launch_gluon_hyperconnection_mix_up_prefill_gfx950",
    "supports_gluon_hyperconnection_mix_gfx950",
    "supports_gluon_hyperconnection_mix_up_prefill_gfx950",
]

# Above this many rows the split-K pair loses to a GEMM down projection plus
# the pipelined up projection.
MAX_ROWS = 512
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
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
):
    """Up projection with the gated branch sum as its epilogue.

    Program ``(m_tile, h_tile)`` computes the gate logits of hidden columns
    ``h`` of every branch, ``act @ up[b * H + h].T``, as one MFMA tile whose
    columns are ``(branch, h)`` with one branch per wave column. It rounds
    them to the input dtype as a standalone GEMM would, and writes
    ``mean_b(sigmoid(gate_b) * normalized[:, b * H + h])``.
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
    offs_bc = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    b_rows = (offs_bc // BLOCK_H) * H + h_tile * BLOCK_H + offs_bc % BLOCK_H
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
        gl.expand_dims(gl.arange(0, R_HEAD, gl.SliceLayout(1, dot_b)), 1)
        + gl.expand_dims(b_rows * R, 0),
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
        b_tail = cdna4.buffer_load(
            up_ptr,
            gl.expand_dims(gl.arange(0, R_TAIL, gl.SliceLayout(1, dot_b)), 1)
            + gl.expand_dims(b_rows * R + R_HEAD, 0),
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
def _prefill_a_layout(block_m, block_k, num_warps):
    """16-byte lanes along K; each warp copies whole contiguous K rows."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _prefill_b_layout(block_k, block_n, num_warps):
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
    launch_metadata=_mix_down_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_down_gfx950(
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
    STAGES: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    COUNTER_STRIDE: gl.constexpr,
):
    """Down projection ``a @ w.T`` with a scale-SiLU epilogue.

    Programs are ``(m_tile, n_tile, split)``. Each split streams its
    ``K // SPLIT_K`` slice of both operands through ``STAGES`` LDS buffers,
    stores its FP32 partial and bumps the tile counter (one cache line per
    counter). The last split loads every partial at once, sums them in split
    order (deterministic), rounds the projection to the input dtype as a
    standalone GEMM would, applies ``projection_scale``, writes ``silu(.)`` for
    the first ``LOWRANK`` columns and the scaled inject logits for the rest, and
    resets the counter. Row offsets are int32: callers pass at most
    ``MAX_ROWS`` rows.
    """
    pid = gl.program_id(0)
    split = pid % SPLIT_K
    tile = pid // SPLIT_K
    m_tile = tile // N_TILES
    n_tile = tile % N_TILES
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    KS: gl.constexpr = K // SPLIT_K
    K_ITERS: gl.constexpr = KS // BLOCK_K
    gl.static_assert(K_ITERS * BLOCK_K * SPLIT_K == K, "K must tile")
    gl.static_assert(K_ITERS >= STAGES, "every LDS stage must be filled")
    gl.static_assert(
        SPLIT_K & (SPLIT_K - 1) == 0, "the partial reduction loads a power of two"
    )

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    a_layout: gl.constexpr = _prefill_a_layout(BLOCK_M, BLOCK_K, NUM_WARPS)
    b_layout: gl.constexpr = _prefill_b_layout(BLOCK_K, BLOCK_N, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [STAGES, BLOCK_M, BLOCK_K],
        _prefill_shared_a(BLOCK_M, BLOCK_K),
    )
    smem_b = gl.allocate_shared_memory(
        w_ptr.dtype.element_ty,
        [STAGES, BLOCK_K, BLOCK_N],
        _prefill_shared_b(BLOCK_K, BLOCK_N),
    )
    # Rows past M and weight rows past NP are clamped instead of masked; the
    # epilogue masks drop them.
    k_base = split * KS
    a_rows = gl.minimum(
        m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout)), M - 1
    )
    a_offs = gl.expand_dims(a_rows * stride_am + k_base, 1) + gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0
    )
    b_rows = gl.minimum(
        n_tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout)), NP - 1
    )
    b_offs = gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)) + k_base, 1
    ) + gl.expand_dims(b_rows * K, 0)
    for t in gl.static_range(STAGES):
        async_copy.buffer_load_to_shared(smem_a.index(t), a_ptr, a_offs + t * BLOCK_K)
        async_copy.buffer_load_to_shared(smem_b.index(t), w_ptr, b_offs + t * BLOCK_K)
        async_copy.commit_group()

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
                smem_a.index(t % STAGES), a_ptr, a_offs + (t + STAGES) * BLOCK_K
            )
            async_copy.buffer_load_to_shared(
                smem_b.index(t % STAGES), w_ptr, b_offs + (t + STAGES) * BLOCK_K
            )
            async_copy.commit_group()
        acc = cdna4.mfma(a, b, acc)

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
        # Load every split in one wide access (the loads are in flight
        # together instead of one memory round trip per split) and sum them in
        # split order; ".cv" bypasses caches holding stale lines from other
        # XCDs.
        lanes_n: gl.constexpr = BLOCK_N // 4 if BLOCK_N // 4 < 64 else 64
        lanes_m: gl.constexpr = 64 // lanes_n
        wide: gl.constexpr = gl.BlockedLayout(
            [SPLIT_K, 1, 4], [1, lanes_m, lanes_n], [1, NUM_WARPS, 1], [2, 1, 0]
        )
        reduced: gl.constexpr = gl.SliceLayout(0, wide)
        offs_s = gl.arange(0, SPLIT_K, gl.SliceLayout(1, gl.SliceLayout(2, wide)))
        offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, wide)))
        offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, wide)))
        partials = cdna4.buffer_load(
            partial_ptr + tile * SPLIT_K * tile_elems,
            gl.expand_dims(gl.expand_dims(offs_s * tile_elems, 1), 2)
            + gl.expand_dims(gl.expand_dims(offs_m * BLOCK_N, 0), 2)
            + gl.expand_dims(gl.expand_dims(offs_n, 0), 1),
            cache=".cv",
        )
        acc = gl.sum(partials, axis=0)
        offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, reduced))
        offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, reduced))
        gl.store(counter_ptr + tile * COUNTER_STRIDE, 0)

    cm = m_tile * BLOCK_M + offs_cm
    cn = n_tile * BLOCK_N + offs_cn
    row_ok = gl.expand_dims(cm < M, 1)
    value = acc.to(act_ptr.dtype.element_ty).to(gl.float32) * projection_scale
    is_down = gl.expand_dims(cn < LOWRANK, 0)
    # silu(v) = v * rcp(1 + 2^(-v log2 e)) with the hardware reciprocal.
    activated = value * hw_rcp(1.0 + gl.exp2(value * -1.4426950408889634))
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
    a_layout: gl.constexpr = _prefill_a_layout(BLOCK_M, BLOCK_K, NUM_WARPS)
    b_layout: gl.constexpr = _prefill_b_layout(BLOCK_K, BLOCK_N, NUM_WARPS)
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


# Arrival counters are padded to one 128-byte cache line each: counters sharing
# a line serialize their atomics.
_COUNTER_STRIDE = 32
# Rows whose gated up projection uses the register-resident decode kernel; more
# rows use the pipelined up kernel.
_DECODE_UP_MAX_ROWS = 16


def _workspace(
    device: torch.device, split_k: int, block_m: int, block_n: int, n_tiles: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 split partials and zeroed arrival counters for a tiling.

    Sized for ``MAX_ROWS`` so one buffer serves every row count of the
    tiling. The last split of each tile resets its counter, so the counters
    are zero again whenever a launch completes; launches sharing a workspace
    (one per device and tiling) must therefore be ordered on one stream, as
    the model's hyper-connection layers are.

    The first request for a tiling must run eagerly: under graph capture the
    counter zero fill would only run when that one graph replays, while every
    later launch of the tiling reuses the cached counters. Serving's eager
    warmups before each capture allocate every tiling a graph uses.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    key = (index, split_k, block_m, block_n, n_tiles)
    workspace = _workspaces.get(key)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gfx950 hyper-connection mix workspace is not initialized for "
                "graph capture; run this row count eagerly before capture"
            )
        tiles = -(-MAX_ROWS // block_m) * n_tiles
        workspace = (
            torch.empty(
                (tiles * split_k * block_m * block_n,),
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros((tiles * _COUNTER_STRIDE,), dtype=torch.int32, device=device),
        )
        _workspaces[key] = workspace
    return workspace


# Cold-cache rocprofv3 sweeps at the Qwen3.8 HC4/H2560/R320 shapes.
# Down: (BLOCK_M, BLOCK_N, BLOCK_K, STAGES, SPLIT_K, WARPS_M, WARPS_N). Few
# rows use small tiles and eight 1280-deep splits so enough workgroups stream
# the weight; four 2560-deep splits start above 192 rows.
def _down_config(rows: int) -> tuple[int, int, int, int, int, int, int]:
    if rows <= 24:
        return 16, 16, 64, 10, 8, 1, 1
    if rows <= 48:
        return 16, 16, 64, 6, 8, 1, 1
    if rows <= 128:
        return 32, 32, 64, 6, 8, 2, 2
    if rows <= 192:
        return 32, 32, 64, 6, 8, 2, 1
    if rows <= 320:
        return 32, 32, 64, 6, 4, 2, 2
    return 64, 32, 64, 4, 4, 2, 2


# Register-resident up projection: (BLOCK_M, BLOCK_H, BLOCK_R, WARPS_M).
_DECODE_UP_CONFIG = (16, 16, 256, 1)


def supports_gluon_hyperconnection_mix_gfx950(
    rows: int, hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the two-launch mix supports (and was tuned for) this shape."""
    wide = hc_count * hidden_size
    if not (1 <= rows <= MAX_ROWS and hc_count == 4 and hidden_size % 16 == 0):
        return False
    _, _, block_k, stages, split_k, _, _ = _down_config(rows)
    if wide % (split_k * block_k) != 0 or wide // (split_k * block_k) < stages:
        return False
    if rows > _DECODE_UP_MAX_ROWS:
        return supports_gluon_hyperconnection_mix_up_prefill_gfx950(
            rows, hc_count, hidden_size, lowrank
        )
    # The decode up kernel splits the rank into a 256 head and an optional
    # power-of-two tail that fills at least one 32-deep MFMA K step.
    tail = lowrank - 256
    return wide % 1024 == 0 and (tail == 0 or (tail >= 32 and tail & (tail - 1) == 0))


def launch_gluon_hyperconnection_mix_down_gfx950(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Down projection with a scale-SiLU epilogue as one split-K launch.

    Args:
        normalized: Contiguous ``[rows, hc_count * hidden_size]`` FP16/BF16
            branches, ``1 <= rows <= MAX_ROWS``.
        projection_weight: Contiguous ``[stored_rows, wide]`` fused mix-down /
            inject weight; ``stored_rows`` is ``projection_rows`` or that
            rounded up to eight rows by model-loading padding, which is never
            read.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.
        projection_rows: Logical weight rows: ``lowrank``, or ``lowrank +
            hc_count`` with inject logits.
        projection_scale: Scale applied to the down and inject projections.

    Returns:
        ``silu(scale * round(normalized @ w[:lowrank].T))`` shaped
        ``[rows, lowrank]`` and the ``[rows, hc_count]`` inject logits
        (``None`` without inject rows), in the input dtype.
    """
    rows, wide = normalized.shape
    padded_rows = -(-projection_rows // 8) * 8
    if (
        normalized.dtype not in _SUPPORTED_DTYPES
        or projection_weight.dtype != normalized.dtype
        or not all(t.is_contiguous() for t in (normalized, projection_weight))
        or wide != hc_count * hidden_size
        or projection_rows not in (lowrank, lowrank + hc_count)
        or projection_weight.shape not in ((projection_rows, wide), (padded_rows, wide))
        or not 1 <= rows <= MAX_ROWS
    ):
        raise ValueError(
            "GFX950 hyper-connection down projection requires contiguous "
            f"FP16/BF16 tensors and 1..{MAX_ROWS} rows"
        )
    block_m, block_n, block_k, stages, split_k, warps_m, warps_n = _down_config(rows)
    if wide % (split_k * block_k) != 0 or wide // (split_k * block_k) < stages:
        raise ValueError(
            f"GFX950 hyper-connection down projection cannot split K = {wide} "
            f"into {split_k} pipelined slices of {block_k}"
        )
    device = normalized.device
    dtype = normalized.dtype
    activated = torch.empty((rows, lowrank), dtype=dtype, device=device)
    inject = (
        torch.empty((rows, hc_count), dtype=dtype, device=device)
        if projection_rows > lowrank
        else None
    )
    n_tiles = -(-projection_rows // block_n)
    partial, counters = _workspace(device, split_k, block_m, block_n, n_tiles)
    gluon_hyperconnection_mix_down_gfx950[(-(-rows // block_m) * n_tiles * split_k,)](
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
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        STAGES=stages,
        SPLIT_K=split_k,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        COUNTER_STRIDE=_COUNTER_STRIDE,
        num_warps=warps_m * warps_n,
        **extern_compile_options(),
    )
    return activated, inject


def launch_gluon_hyperconnection_mix_gfx950(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix normalized hyper-connection branches in two launches.

    Args:
        normalized: Contiguous ``[rows, hc_count * hidden_size]`` FP16/BF16
            branches, ``1 <= rows <= MAX_ROWS``.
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

    Returns:
        The mixed ``[rows, hidden_size]`` tensor and the ``[rows, hc_count]``
        inject logits (``None`` without inject rows), in the input dtype.
    """
    rows, wide = normalized.shape
    if (
        up_weight.dtype != normalized.dtype
        or not up_weight.is_contiguous()
        or up_weight.shape != (wide, lowrank)
        or not supports_gluon_hyperconnection_mix_gfx950(
            rows, hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 hyper-connection mix requires contiguous FP16/BF16 tensors, "
            f"1..{MAX_ROWS} rows, four branches, a wide dimension divisible by "
            "1024 and a rank of 256, or 256 plus a power of two of at least 32 "
            f"(up to {_DECODE_UP_MAX_ROWS} rows), or a multiple of the up tile "
            "depth"
        )
    activated, inject = launch_gluon_hyperconnection_mix_down_gfx950(
        normalized,
        projection_weight,
        hc_count,
        hidden_size,
        lowrank,
        projection_rows,
        projection_scale,
    )
    if rows > _DECODE_UP_MAX_ROWS:
        mixed = launch_gluon_hyperconnection_mix_up_prefill_gfx950(
            activated, up_weight, normalized, hc_count, hidden_size, lowrank
        )
        return mixed, inject
    mixed = torch.empty(
        (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
    )
    block_m, block_h, block_r, warps_m = _DECODE_UP_CONFIG
    gluon_hyperconnection_mix_up_gfx950[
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
        BLOCK_R=block_r,
        WARPS_M=warps_m,
        num_warps=warps_m * hc_count,
    )
    return mixed, inject


# Cold-cache sweeps at the Qwen3.8 HC4/H2560/R320 shapes.
# (BLOCK_M, BLOCK_H, BLOCK_K, STAGES, WARPS_M, WARPS_N). Up to MAX_ROWS rows
# (the decode mix) use small tiles that spread the weight over more
# workgroups. From there on, 128-row by 4 x 32-column tiles keep three
# four-wave programs resident per CU, so one program's epilogue overlaps the
# others' weight and activation slices.
_NUM_XCDS = 8


def _up_prefill_config(rows: int) -> tuple[int, int, int, int, int, int]:
    if rows <= 64:
        return 32, 16, 64, 3, 1, 1
    if rows <= 192:
        return 64, 32, 64, 3, 1, 4
    if rows <= MAX_ROWS:
        return 64, 32, 64, 2, 1, 4
    return 128, 32, 32, 3, 2, 2


def supports_gluon_hyperconnection_mix_up_prefill_gfx950(
    rows: int, hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the pipelined up projection supports this shape."""
    _, block_h, block_k, stages, _, _ = _up_prefill_config(rows)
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
            rows, hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 hyper-connection up projection (pipelined kernel) requires "
            "FP16/BF16 tensors with unit inner strides, four branches, a "
            "branch width divisible by 8 times the row-dependent tile width "
            "(128 up to 64 rows, otherwise 256) and a rank divisible by the "
            "tile depth (64 up to 512 rows, otherwise 32) with at least as "
            "many depth steps as pipeline stages"
        )
    mixed = torch.empty(
        (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
    )
    if rows == 0:
        return mixed
    block_m, block_h, block_k, stages, warps_m, warps_n = _up_prefill_config(rows)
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
