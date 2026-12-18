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


"""Gluon MXFP4 MoE stage 2: down-projection GEMM with reduce-mode epilogue.

For each expert ``e``::

    out_e += topk_w_e * (inter_e @ w2_e.T)

where ``inter_e`` is stage 1's post-SwiGLU output for the rows routed
to expert ``e``, and ``topk_w_e`` is the routing weight for that
``(token, slot)`` pair.

Kernel shape ("1x4"): 4 wave64/CTA with ``warps_per_cta = [1, 4]``
(four waves split the N axis), ``BLOCK_M`` selected by the caller from
``{32, 64, 128}``, ``BLOCK_N = 256``, and ``BLOCK_K = 128``. At
production K = 256 that is 2 K-iters with a 2-buffer LDS ping-pong and
``v_mfma_scale_f32_16x16x128_f8f6f4``.
A data goes HBM -> LDS via the async copy + ping-pong; A scale, B,
B scale are direct-to-VGPR. B is consumed in the (16, 16) MFMA-tile
layout produced by :func:`_b_preshuffle_3d`.

Epilogue:
  acc (fp32) * routed weight -> bf16 -> ``convert_layout`` through
  LDS to ``BlockedLayout([128, 2], [1, 64])`` -> scatter. All 64 lanes
  hit the same output row, so each store is 2 cache-line writes
  instead of 64 scattered ones. The N axis is split into 4 chunks of
  ``BLOCK_N // 4`` columns; each chunk runs the convert_layout +
  store independently so the scheduler can hide a chunk's LDS
  shuffle behind the prior chunk's VMEM in flight.

Reduce mode (``USE_REDUCE=True``):
  the scatter target becomes ``scratch[token, topk_id, n]`` and the
  per-chunk ``atomic_add`` is replaced with a plain ``gl.store``.
  Each ``(token, slot)`` cell is written by exactly one CTA --
  ``sorted_token_ids`` packs ``(topk_id << 24 | token_id)`` and the
  block-M math sends each entry to a single ``pid_m`` -- so the
  no-atomic store is race-free. The host wrapper then launches a
  small reduce kernel (``gluon_mxfp4_moe_stage2_reduce_kernel``)
  that sums ``scratch`` over the topk dim with fp32 accumulation
  into the user-visible bf16 output. This removes the
  ``M * topk``-way contended global ``atomic_add`` on overlapping
  output rows, which dominates large-M cost when the epilogue does
  the cross-slot reduction inline.

Persistent grid (``PERSISTENT=True``): launch one CTA per N tile per
CU and walk a contiguous-M slice of the tile space inside the kernel.
The launcher always selects the non-persistent grid; the persistent
branch is retained only as a kernel-level config.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import _n16_weight_offset

# Both stages' wide tiles run the same 64 x 256 E2M1 GEMM.
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (
    B_LAYOUT_GDOT128,
    B_LAYOUT_MFMA16,
    B_LAYOUT_N16,
    _wide_tile_gemm,
    a_operand_lds_layout,
    lds_copy_layout,
)

_NUM_XCDS = 8


def _b_preshuffle_3d(b: torch.Tensor) -> torch.Tensor:
    """Permute a 3-D MoE weight into the (16, 16) MFMA-tile layout.

    Identical to ``stage1_kernel._b_preshuffle_3d`` but kept local so
    this file doesn't import across stage modules. The MFMA
    instruction wants a tile's 16 rows and 16 K-columns contiguous in
    HBM; this permutation arranges them that way. Numerically a no-op.
    """
    assert b.dtype == torch.uint8, "B must be packed fp4 in uint8"
    assert b.ndim == 3, f"B must be 3-D (E, N, K/2), got {tuple(b.shape)}"
    E, N, K_pk = b.shape
    assert N % 16 == 0, f"N ({N}) must be divisible by 16"
    assert K_pk % 32 == 0, f"K/2 ({K_pk}) must be divisible by 32"
    b_6d = b.view(E, N // 16, 16, K_pk // 32, 2, 16)
    return b_6d.permute(0, 1, 3, 4, 2, 5).contiguous().view(E, N, K_pk)


@gluon.jit
def _gdot128_weight_offset(k_pack, n_col, n_phys: gl.constexpr):
    """Flat byte offset for the 128x128 Gluon-dot weight layout."""
    k_in = k_pack % 128
    n_in = n_col % 128
    in_tile = (
        (n_in // 16) * 2048
        + (k_in // 64) * 1024
        + ((k_in // 16) % 4) * 256
        + (n_in % 16) * 16
        + (k_in % 16)
    )
    n_tiles: gl.constexpr = n_phys // 128
    tile = (k_pack // 128) * n_tiles + (n_col // 128)
    return tile * (128 * 128) + in_tile


@gluon.jit
def _bank_weight_offset(
    k_pack,
    n_col,
    N_PHYS: gl.constexpr,
    K_PACKED_TOTAL: gl.constexpr,
    B_LAYOUT: gl.constexpr,
):
    """Per-expert byte offset of W2 byte ``(n_col, k_pack)`` in a gdot128 or
    N16 bank. Both store the same 16-byte vectors, so the loads fill the same
    registers."""
    if B_LAYOUT == B_LAYOUT_N16:
        offset = _n16_weight_offset(n_col, k_pack, K_PACKED_TOTAL)
    else:
        offset = _gdot128_weight_offset(k_pack, n_col, N_PHYS)
    return offset


@gluon.jit
def _load_a_to_shared(
    destination,
    base,
    offsets,
    mask,
    USE_ASYNC: gl.constexpr,
):
    if USE_ASYNC:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            destination,
            base,
            offsets,
            mask=mask,
        )
    else:
        values = gl.load(base + offsets, mask=mask, other=0)
        # The compiler's LDS dependence analysis orders this store against
        # the previous tile's cross-wave reads and the reads that follow.
        destination.store(values)


@gluon.jit
def _xcd_m_fast_tile(flat_tile, valid_pid_m, num_pid_m, num_pid_n, NUM_XCDS):
    """``(pid_m, pid_n)`` of program ``flat_tile`` when consecutive programs go
    to consecutive XCDs: each XCD walks a contiguous floor/ceil share of the
    ``valid_pid_m x num_pid_n`` tiles, M fastest. Programs past the valid
    tiles get ``pid_m = num_pid_m``."""
    grid_mn = valid_pid_m * num_pid_n
    pids_per_xcd = (grid_mn + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = grid_mn % NUM_XCDS
    tall_xcds = gl.where(tall_xcds == 0, NUM_XCDS, tall_xcds)
    xcd = flat_tile % NUM_XCDS
    local_pid = flat_tile // NUM_XCDS
    logical = gl.where(
        xcd < tall_xcds,
        xcd * pids_per_xcd + local_pid,
        tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid,
    )
    in_valid = flat_tile < grid_mn
    pid_m = gl.where(in_valid, logical % gl.maximum(valid_pid_m, 1), num_pid_m)
    pid_n = gl.where(in_valid, logical // gl.maximum(valid_pid_m, 1), 0)
    return pid_m, pid_n


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


# The token count follows the batch and only bounds the route masks; without
# do_not_specialize, Triton compiles separate binaries for counts that are and
# are not multiples of 16.
@gluon.jit(do_not_specialize=["token_num"])
def gluon_mxfp4_moe_stage2_1x2_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    sorted_token_ids_ptr,
    sorted_expert_ids_ptr,
    num_tokens_post_padded_ptr,
    sorted_weights_ptr,
    N,
    K: gl.constexpr,
    EM,
    token_num,
    top_k,
    stride_am,
    stride_ak,
    stride_be,
    stride_cm,
    stride_cn,
    stride_bse_e,
    stride_bse_n,
    stride_se_n_pad,
    K_PACKED_TOTAL: gl.constexpr,
    N_PHYS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SORT_BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    B_LAYOUT: gl.constexpr,
    USE_REDUCE: gl.constexpr = False,
    MFMA_STORE_LAYOUT: gl.constexpr = False,
    PERSISTENT: gl.constexpr = True,
    COALESCE_SCALES: gl.constexpr = False,
    DIRECT_SCALE_LAYOUT: gl.constexpr = False,
    DEFER_EPILOGUE: gl.constexpr = True,
    APPLY_ROUTED_WEIGHT: gl.constexpr = True,
    INPUT_SORTED: gl.constexpr = False,
    A_FORMAT: gl.constexpr = "e2m1",
    NUM_XCDS: gl.constexpr = 1,
):
    """Stage 2 1x2 kernel: 2 waves/CTA, BLOCK_N=256, 2-stage v3 pipeline.

    When ``USE_REDUCE`` is True, the epilogue writes per-(token, slot)
    partials with plain stores instead of contending atomic_adds; the
    user must separately invoke ``gluon_mxfp4_moe_stage2_reduce_kernel``
    to sum across the topk dim. ``c_ptr`` is then expected to point at
    a ``[token_num * topk, N]`` bf16 scratch buffer; ``stride_cm`` /
    ``stride_cn`` describe that shape (``stride_cm = N``).

    When ``PERSISTENT`` is True, the kernel is launched with
    ``grid = (num_pid_n, workers)``: grid axis 0 owns a fixed N tile and
    each worker on axis 1 walks a contiguous floor/ceil slice of the
    ``num_pid_m`` M tiles, sized from ``gl.num_programs(axis=1)``.
    Iterating M-fast within a fixed N means consecutive iters share the same expert
    (``sorted_expert_ids`` is monotone in M), so that expert's B
    weight stays L2-resident across iters. ``PERSISTENT=False``
    (the default for this wrapper) launches the per-tile grid
    ``(num_pid_m * num_pid_n,)``.
    """

    gl.static_assert(
        BLOCK_M == 32
        or BLOCK_M == 64
        or BLOCK_M == 128
        or (BLOCK_M == 16 and A_FORMAT == "e2m1"),
        "1x2 kernel requires BLOCK_M in {32, 64, 128}, or 16 for E2M1",
    )
    gl.static_assert(
        SORT_BLOCK_M == 16
        or SORT_BLOCK_M == 32
        or SORT_BLOCK_M == 64
        or SORT_BLOCK_M == 128,
        "1x2 kernel requires SORT_BLOCK_M in {16, 32, 64, 128}",
    )
    gl.static_assert(SORT_BLOCK_M % BLOCK_M == 0)
    gl.static_assert(BLOCK_N == 256, "1x2 kernel requires BLOCK_N=256")
    gl.static_assert(BLOCK_K == 128, "1x2 kernel requires BLOCK_K=128")
    gl.static_assert(NUM_WARPS == 4, "1x2 kernel requires NUM_WARPS=4")

    A_DIV: gl.constexpr = 1 if A_FORMAT == "e4m3" else 2
    USE_ASYNC_A: gl.constexpr = A_FORMAT != "e4m3" or INPUT_SORTED
    USE_ASYNC_E4M3: gl.constexpr = A_FORMAT == "e4m3" and INPUT_SORTED
    BLOCK_K_A: gl.constexpr = BLOCK_K // A_DIV
    BLOCK_K_B: gl.constexpr = BLOCK_K // 2
    BLOCK_K_SCALE: gl.constexpr = BLOCK_K // 32  # 4
    NUM_K_ITERS: gl.constexpr = K // BLOCK_K
    gl.static_assert(K % BLOCK_K == 0 and NUM_K_ITERS >= 2)
    gl.static_assert(K <= K_PACKED_TOTAL * 2)
    if B_LAYOUT == B_LAYOUT_N16:
        # N16 rows end after their last real 64-byte K chunk.
        gl.static_assert(K_PACKED_TOTAL % 64 == 0)
    else:
        gl.static_assert(K_PACKED_TOTAL % 128 == 0)
    NUM_BUFFERS: gl.constexpr = 2
    # 4 N-chunks of 64 cols each at BLOCK_N = 256. With warps_per_cta=[1, 4]
    # each wave owns 1/4 of a chunk = 16 cols, so per wave [128, 16] per chunk.
    NUM_N_CHUNKS: gl.constexpr = 4
    BLOCK_N_CHUNK: gl.constexpr = BLOCK_N // NUM_N_CHUNKS  # 64

    # MFMA + dot operand + scale layouts. warps_per_cta=[1, 4] splits the N
    # axis across 4 waves; each wave's portion of acc[BLOCK_M, BLOCK_N=256]
    # is [128, 64], and each per-chunk [BLOCK_M, BLOCK_N_CHUNK=64] tile is
    # [128, 16] per wave. Halves per-wave accumulator and B operand vs the
    # earlier 2-wave layout -- the change targets register pressure to fit
    # more than one wave per SIMD on MI350.
    # COALESCE_SCALES does not change this layout; it only changes how the
    # scale operands are loaded (address-ordered coalesced load + convert to
    # the operand layout). Supported for BLOCK_M == 64, BLOCK_N == 256 only;
    # the caller must gate the flag on that.
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=16
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=16
    )
    a_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_a_layout, [BLOCK_M, BLOCK_K_SCALE]
    )
    BLOCK_K_SCALE_FULL: gl.constexpr = 2 * BLOCK_K_SCALE  # K // 32 = 8
    a_scale_layout_full: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_a_layout, [BLOCK_M, BLOCK_K_SCALE_FULL]
    )
    # Per-chunk B-scale layout. mfma_scaled requires the scale shape to be
    # consistent with the per-chunk B operand [BLOCK_N_CHUNK, K_SCALE].
    b_scale_layout_chunk: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_b_layout, [BLOCK_N_CHUNK, BLOCK_K_SCALE]
    )
    # Full-N, full-K B-scale operand layout (COALESCE_SCALES).
    b_scale_layout_full: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_b_layout, [BLOCK_N, BLOCK_K_SCALE_FULL]
    )

    # A global-load layout for HBM -> LDS async copy.  The CDNA4
    # buffer_load_to_shared verifier accepts BlockedLayout/SliceLayout
    # offsets, not the arbitrary DistributedLinearLayout we use for some
    # direct VGPR loads.  Each thread reads 16 contiguous bytes along K
    # (128-bit load).  BM128 uses the gdot128 K64 split; BM32/BM64 use
    # a [2,2] warp split, which is the verifier-safe layout that preserves
    # identical numerics against BM128 for the package stage2 contract.
    # E2M1 tiles of 64 or more rows instead use the conflict-free operand
    # layout of stage 1, with copies that follow its row order. A 16-row tile
    # is a single 1 KB copy, too few to spread its rows over the banks; 32-row
    # tiles read with 2-way conflicts only and measured 1% slower reordered
    # (DeepSeek-V4.1 TP4 decode).
    E2M1_OPERAND_LDS: gl.constexpr = A_FORMAT == "e2m1" and BLOCK_M >= 64
    if USE_ASYNC_E4M3:
        # Match the direct-copy distribution used by stage 1: every lane
        # contributes one aligned 128-bit segment to each 32-row slice.
        gload_a_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16],
            [8, 8],
            [4, 1],
            [1, 0],
        )
        shared_a_m_bases: gl.constexpr = []
    elif E2M1_OPERAND_LDS:
        gload_a_layout: gl.constexpr = lds_copy_layout(
            a_operand_lds_layout(dot_a_layout, BLOCK_M, BLOCK_K_A), 4
        )
        shared_a_m_bases: gl.constexpr = []
    elif BLOCK_M == 16:
        gload_a_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16],
            [16, 4],
            [1, 4],
            [1, 0],
        )
        shared_a_m_bases: gl.constexpr = [[1, 0], [2, 0], [4, 0], [8, 0]]
    elif BLOCK_M == 32:
        gload_a_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16],
            [16, 4],
            [2, 2],
            [1, 0],
        )
        shared_a_m_bases: gl.constexpr = [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
        ]
    elif BLOCK_M == 64:
        gload_a_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16],
            [16, 4],
            [2, 2],
            [1, 0],
        )
        shared_a_m_bases: gl.constexpr = [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
        ]
    else:
        gload_a_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16],
            [16, 4],
            [4, 1],
            [1, 0],
        )
        shared_a_m_bases: gl.constexpr = [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
        ]

    if A_FORMAT == "e4m3":
        shared_a_k_bases: gl.constexpr = [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
        ]
    else:
        shared_a_k_bases: gl.constexpr = [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
        ]
    shared_a_bases: gl.constexpr = shared_a_k_bases + shared_a_m_bases

    # Padded shared layout for packed FP4 and unsorted E4M3 data. Sorted E4M3
    # uses the verifier-safe CDNA4 direct-copy swizzle.
    if USE_ASYNC_E4M3:
        shared_a: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 16, order=[1, 0])
    elif E2M1_OPERAND_LDS:
        shared_a: gl.constexpr = a_operand_lds_layout(dot_a_layout, BLOCK_M, BLOCK_K_A)
    else:
        shared_a: gl.constexpr = gl.PaddedSharedLayout(
            [[1024, 16]],
            shared_a_bases,
            [],
            [BLOCK_M, BLOCK_K_A],
        )

    cta_id = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(EM, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    num_tokens_post_padded = gl.load(num_tokens_post_padded_ptr)
    if PERSISTENT:
        worker_id = gl.program_id(axis=1)
        worker_count = gl.num_programs(axis=1)
        m_tiles_floor = num_pid_m // worker_count
        m_tiles_rem = num_pid_m - m_tiles_floor * worker_count
        m_tile_extra = gl.where(worker_id < m_tiles_rem, 1, 0)
        start_pid_m = worker_id * m_tiles_floor + gl.minimum(worker_id, m_tiles_rem)
        tiles_per_block = m_tiles_floor + m_tile_extra
    else:
        tiles_per_block = 1
    # Persistent tile loop: grid axis 0 owns a fixed N tile;
    # grid axis 1 owns a contiguous floor/ceil M-tile slice.  This keeps
    # adjacent iterations in the same or adjacent expert ranges so B rows
    # stay L2-resident across the worker's slice.
    for tile_iter in range(0, tiles_per_block):
        if PERSISTENT:
            pid_m = start_pid_m + tile_iter
            pid_n = cta_id
            flat_tile = pid_n * num_pid_m + pid_m
        else:
            flat_tile = cta_id
            if not USE_REDUCE and A_FORMAT == "e2m1":
                # Spread simultaneous atomic updates across output columns,
                # instead of having every expert update the same N tile.
                pid_m = flat_tile // num_pid_n
                pid_n = flat_tile % num_pid_n
            elif NUM_XCDS != 1:
                # Keep an expert's N-tile weights in one XCD's L2; empty tiles exit.
                pid_m, pid_n = _xcd_m_fast_tile(
                    flat_tile,
                    gl.minimum(gl.cdiv(num_tokens_post_padded, BLOCK_M), num_pid_m),
                    num_pid_m,
                    num_pid_n,
                    NUM_XCDS,
                )
            else:
                pid_m = flat_tile % num_pid_m
                pid_n = flat_tile // num_pid_m
        tile_ok = (
            (pid_n < num_pid_n)
            & (pid_m < num_pid_m)
            & (pid_m * BLOCK_M < num_tokens_post_padded)
        )
        if tile_ok:
            # A row gather (topk-aware): sorted_token_ids packs (topk_id << 24 | token_id)
            m_layout: gl.constexpr = gl.SliceLayout(1, gload_a_layout)
            k_layout: gl.constexpr = gl.SliceLayout(0, gload_a_layout)
            offs_sorted_slot = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=m_layout)
            # ``buffer_load`` (SRD-relative addressing) instead of
            # ``gl.load(ptr + offs)`` (absolute 64-bit ``global_load``):
            # the latter cost ~1 M cycles of global_load stall on this
            # gather alone in the previous ATT run.
            # No runtime mask: EM is BLOCK_M-aligned (SORT_BLOCK_M % BLOCK_M == 0,
            # EM % SORT_BLOCK_M == 0), so offs_sorted_slot < EM always holds for
            # valid tiles. The mask/other lower to a v_cmp + 2 v_cndmask per
            # element (x4 per lane); padding slots carry a sentinel token_id >=
            # token_num that token_mask/tok_ok gate downstream.
            offs_token = gl.amd.cdna4.buffer_load(
                ptr=sorted_token_ids_ptr,
                offsets=offs_sorted_slot,
            )
            token_id = offs_token & 0xFFFFFF
            topk_id = offs_token >> 24
            if INPUT_SORTED:
                inter_row = offs_sorted_slot
                # Stage 1 emits E4M3 rows in sorted order. Rebase the scalar
                # pointer per M tile so the buffer-copy offset stays 32-bit
                # even when the full intermediate exceeds 2 GiB.
                a_base_ptr = a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_am
                a_row = inter_row - pid_m * BLOCK_M
            else:
                inter_row = token_id * top_k + topk_id
                a_base_ptr = a_ptr
                a_row = inter_row
            token_mask = token_id < token_num

            offs_ak = gl.arange(0, BLOCK_K_A, layout=k_layout)
            offs_a = (
                a_row[:, None].to(gl.int64) * stride_am + offs_ak[None, :] * stride_ak
            )

            # Expert id is indexed at the sort-block granularity.  FlyDSL
            # uses tile_m=64 with sort_block_m=128 for large Kimi shapes, so
            # two compute M-tiles share one sorted_expert_ids entry.
            sort_pid_m = (pid_m * BLOCK_M) // SORT_BLOCK_M
            off_experts = gl.load(sorted_expert_ids_ptr + sort_pid_m)
            if off_experts != -1:

                # A_scale offsets (direct-to-VGPR). Half-bit ordering
                # matches what the upstream sort kernel writes:
                # m-half at +1, y-half at +2 within a 4-byte panel.
                m_scale_layout: gl.constexpr = gl.SliceLayout(1, a_scale_layout)
                k_scale_layout: gl.constexpr = gl.SliceLayout(0, a_scale_layout)
                a_scale_rows = (
                    pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=m_scale_layout)
                ).to(gl.uint32)
                a_m_part = (
                    (a_scale_rows // 32) * (stride_se_n_pad * 32)
                    + (a_scale_rows % 16) * 4
                    + ((a_scale_rows % 32) // 16)
                )[:, None]
                a_k_lanes = gl.arange(0, BLOCK_K_SCALE, layout=k_scale_layout).to(
                    gl.uint32
                )

                if COALESCE_SCALES:
                    if DIRECT_SCALE_LAYOUT or BLOCK_M == 16:
                        # A 16-row tile covers half of the 32-row scale panel.
                        # Address its half directly in the MFMA layout instead
                        # of reshaping it into a whole-panel coalesced load.
                        m_full_layout: gl.constexpr = gl.SliceLayout(
                            1, a_scale_layout_full
                        )
                        k_full_layout: gl.constexpr = gl.SliceLayout(
                            0, a_scale_layout_full
                        )
                        a_scale_rows_full = (
                            pid_m * BLOCK_M
                            + gl.arange(0, BLOCK_M, layout=m_full_layout)
                        ).to(gl.uint32)
                        a_k_full = gl.arange(
                            0, BLOCK_K_SCALE_FULL, layout=k_full_layout
                        ).to(gl.uint32)
                        a_m_part_full = (
                            (a_scale_rows_full // 32) * (stride_se_n_pad * 32)
                            + (a_scale_rows_full % 16) * 4
                            + ((a_scale_rows_full % 32) // 16)
                        )[:, None]
                        a_k_part_full = ((a_k_full % 4) * 64 + (a_k_full // 4) * 2)[
                            None, :
                        ]
                        a_scale_all = gl.amd.cdna4.buffer_load(
                            ptr=a_scales_ptr,
                            offsets=a_m_part_full + a_k_part_full,
                        )
                    else:
                        # Coalesced full-K A-scale load via a 3D [m_hi=m//32,
                        # m_lo=m%32, k] layout so the coalescer proof gets
                        # clean per-axis atoms. Then convert to the operand
                        # layout and split into the K-iters.
                        if BLOCK_M == 32:
                            gload_a3d: gl.constexpr = gl.DistributedLinearLayout(
                                reg_bases=[[0, 16, 0], [0, 0, 4]],
                                lane_bases=[
                                    [0, 1, 0],
                                    [0, 2, 0],
                                    [0, 4, 0],
                                    [0, 8, 0],
                                    [0, 0, 1],
                                    [0, 0, 2],
                                ],
                                warp_bases=[[0, 0, 0], [0, 0, 0]],
                                block_bases=[],
                                shape=[BLOCK_M // 32, 32, BLOCK_K_SCALE_FULL],
                            )
                        elif BLOCK_M == 64:
                            gload_a3d: gl.constexpr = gl.DistributedLinearLayout(
                                reg_bases=[[0, 16, 0], [0, 0, 4], [0, 1, 0]],
                                lane_bases=[
                                    [1, 0, 0],
                                    [0, 2, 0],
                                    [0, 4, 0],
                                    [0, 8, 0],
                                    [0, 0, 1],
                                    [0, 0, 2],
                                ],
                                warp_bases=[[0, 0, 0], [0, 0, 0]],
                                block_bases=[],
                                shape=[BLOCK_M // 32, 32, BLOCK_K_SCALE_FULL],
                            )
                        else:  # BLOCK_M == 128
                            gload_a3d: gl.constexpr = gl.DistributedLinearLayout(
                                reg_bases=[
                                    [0, 16, 0],
                                    [0, 0, 4],
                                    [0, 1, 0],
                                    [0, 2, 0],
                                ],
                                lane_bases=[
                                    [1, 0, 0],
                                    [2, 0, 0],
                                    [0, 4, 0],
                                    [0, 8, 0],
                                    [0, 0, 1],
                                    [0, 0, 2],
                                ],
                                warp_bases=[[0, 0, 0], [0, 0, 0]],
                                block_bases=[],
                                shape=[BLOCK_M // 32, 32, BLOCK_K_SCALE_FULL],
                            )
                        l_amhi: gl.constexpr = gl.SliceLayout(
                            1, gl.SliceLayout(2, gload_a3d)
                        )
                        l_amlo: gl.constexpr = gl.SliceLayout(
                            0, gl.SliceLayout(2, gload_a3d)
                        )
                        l_ak: gl.constexpr = gl.SliceLayout(
                            0, gl.SliceLayout(1, gload_a3d)
                        )
                        a_mhi = (
                            pid_m * (BLOCK_M // 32)
                            + gl.arange(0, BLOCK_M // 32, layout=l_amhi)
                        ).to(gl.uint32)
                        a_mlo = gl.arange(0, 32, layout=l_amlo).to(gl.uint32)
                        a_kax = gl.arange(0, BLOCK_K_SCALE_FULL, layout=l_ak).to(
                            gl.uint32
                        )
                        a_off3d = (
                            a_mhi[:, None, None] * (stride_se_n_pad * 32)
                            + ((a_mlo % 16) * 4 + (a_mlo // 16))[None, :, None]
                            + ((a_kax % 4) * 64 + (a_kax // 4) * 2)[None, None, :]
                        )
                        a_scale_all = gl.amd.cdna4.buffer_load(
                            ptr=a_scales_ptr, offsets=a_off3d
                        )
                        a_scale_all = gl.reshape(
                            a_scale_all, [BLOCK_M, BLOCK_K_SCALE_FULL]
                        )
                        a_scale_all = gl.convert_layout(
                            a_scale_all, a_scale_layout_full
                        )
                    a_scale_all = gl.reshape(a_scale_all, [BLOCK_M, 2, BLOCK_K_SCALE])
                    a_scale_all = gl.permute(a_scale_all, [0, 2, 1])
                    a_scale0_raw, a_scale1_raw = gl.split(a_scale_all)
                    a_scale0 = gl.convert_layout(a_scale0_raw, a_scale_layout)
                    a_scale1 = gl.convert_layout(a_scale1_raw, a_scale_layout)

                # B data offsets (preshuffled B, direct-to-VGPR).
                # NOTE: dot_b_layout is shape-agnostic, so we reuse it for the [K, 32]
                # per-chunk tile. SliceLayout(0,dot_b_layout) over arange(0,32) yields the
                # natural N-axis sublayout for each 32-col chunk.
                offs_bk = gl.arange(
                    0, BLOCK_K_B, layout=gl.SliceLayout(1, dot_b_layout)
                )
                b_k_part = (
                    (offs_bk // 32) * 512 + ((offs_bk // 16) % 2) * 256 + (offs_bk % 16)
                )[:, None]

                bn_slice: gl.constexpr = gl.SliceLayout(0, dot_b_layout)
                # Kimi/DSv3 stage2 only dispatches this 1x2 kernel for N
                # divisible by BLOCK_N=256, so every pid_n chunk is in-bounds.
                # Avoid dynamic modulo in the B address arithmetic; the
                # stage2 kernels rely on full-N tiles for these shapes.
                offs_bn_c0 = (
                    pid_n * BLOCK_N
                    + 0 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=bn_slice)
                )
                offs_bn_c1 = (
                    pid_n * BLOCK_N
                    + 1 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=bn_slice)
                )
                offs_bn_c2 = (
                    pid_n * BLOCK_N
                    + 2 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=bn_slice)
                )
                offs_bn_c3 = (
                    pid_n * BLOCK_N
                    + 3 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=bn_slice)
                )
                if B_LAYOUT != B_LAYOUT_MFMA16:
                    offs_b_c0 = _bank_weight_offset(
                        offs_bk[:, None],
                        offs_bn_c0[None, :],
                        N_PHYS,
                        K_PACKED_TOTAL,
                        B_LAYOUT,
                    )
                    offs_b_c1 = _bank_weight_offset(
                        offs_bk[:, None],
                        offs_bn_c1[None, :],
                        N_PHYS,
                        K_PACKED_TOTAL,
                        B_LAYOUT,
                    )
                    offs_b_c2 = _bank_weight_offset(
                        offs_bk[:, None],
                        offs_bn_c2[None, :],
                        N_PHYS,
                        K_PACKED_TOTAL,
                        B_LAYOUT,
                    )
                    offs_b_c3 = _bank_weight_offset(
                        offs_bk[:, None],
                        offs_bn_c3[None, :],
                        N_PHYS,
                        K_PACKED_TOTAL,
                        B_LAYOUT,
                    )
                else:
                    offs_b_c0 = (
                        b_k_part
                        + (
                            (offs_bn_c0 // 16) * (16 * K_PACKED_TOTAL)
                            + (offs_bn_c0 % 16) * 16
                        )[None, :]
                    )
                    offs_b_c1 = (
                        b_k_part
                        + (
                            (offs_bn_c1 // 16) * (16 * K_PACKED_TOTAL)
                            + (offs_bn_c1 % 16) * 16
                        )[None, :]
                    )
                    offs_b_c2 = (
                        b_k_part
                        + (
                            (offs_bn_c2 // 16) * (16 * K_PACKED_TOTAL)
                            + (offs_bn_c2 % 16) * 16
                        )[None, :]
                    )
                    offs_b_c3 = (
                        b_k_part
                        + (
                            (offs_bn_c3 // 16) * (16 * K_PACKED_TOTAL)
                            + (offs_bn_c3 % 16) * 16
                        )[None, :]
                    )

                # B_scale offsets (direct-to-VGPR), per-chunk along N.
                b_n_layout: gl.constexpr = gl.SliceLayout(1, b_scale_layout_chunk)
                b_k_layout: gl.constexpr = gl.SliceLayout(0, b_scale_layout_chunk)
                b_rows_c0 = (
                    pid_n * BLOCK_N
                    + 0 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=b_n_layout)
                ).to(gl.uint32)
                b_rows_c1 = (
                    pid_n * BLOCK_N
                    + 1 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=b_n_layout)
                ).to(gl.uint32)
                b_rows_c2 = (
                    pid_n * BLOCK_N
                    + 2 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=b_n_layout)
                ).to(gl.uint32)
                b_rows_c3 = (
                    pid_n * BLOCK_N
                    + 3 * BLOCK_N_CHUNK
                    + gl.arange(0, BLOCK_N_CHUNK, layout=b_n_layout)
                ).to(gl.uint32)
                b_n_scale_part_c0 = (
                    (b_rows_c0 // 32) * (stride_bse_n * 32)
                    + (b_rows_c0 % 16) * 4
                    + ((b_rows_c0 % 32) // 16)
                )[:, None]
                b_n_scale_part_c1 = (
                    (b_rows_c1 // 32) * (stride_bse_n * 32)
                    + (b_rows_c1 % 16) * 4
                    + ((b_rows_c1 % 32) // 16)
                )[:, None]
                b_n_scale_part_c2 = (
                    (b_rows_c2 // 32) * (stride_bse_n * 32)
                    + (b_rows_c2 % 16) * 4
                    + ((b_rows_c2 % 32) // 16)
                )[:, None]
                b_n_scale_part_c3 = (
                    (b_rows_c3 // 32) * (stride_bse_n * 32)
                    + (b_rows_c3 % 16) * 4
                    + ((b_rows_c3 % 32) // 16)
                )[:, None]

                b_k_lanes = gl.arange(0, BLOCK_K_SCALE, layout=b_k_layout).to(gl.uint32)

                # LDS holds A data only; 2 ping-pong buffers
                smem_a = gl.allocate_shared_memory(
                    a_ptr.type.element_ty,
                    [NUM_BUFFERS, BLOCK_M, BLOCK_K_A],
                    shared_a,
                )

                b_base_ptr = b_ptr + off_experts.to(gl.int64) * stride_be
                b_scale_base = b_scales_ptr + off_experts.to(gl.uint32) * stride_bse_e
                if USE_ASYNC_A:
                    a_copy_offsets = offs_a.to(gl.int32)
                else:
                    a_copy_offsets = offs_a

                A_DATA_K_STEP: gl.constexpr = BLOCK_K_A
                if B_LAYOUT != B_LAYOUT_MFMA16:
                    B_DATA_K_STEP1: gl.constexpr = 1024
                else:
                    B_DATA_K_STEP1: gl.constexpr = (BLOCK_K_B // 32) * 512

                # 4 independent accumulators of shape [BLOCK_M, BLOCK_N_CHUNK=32].
                # mfma_layout is shape-agnostic; each acc covers 8 (M) x 2 (N) x 2 (K) =
                # 32 v_mfma_scale_f32_16x16x128_f8f6f4 instructions total, summing to 128.
                acc0 = gl.zeros(
                    (BLOCK_M, BLOCK_N_CHUNK), dtype=gl.float32, layout=mfma_layout
                )
                acc1 = gl.zeros(
                    (BLOCK_M, BLOCK_N_CHUNK), dtype=gl.float32, layout=mfma_layout
                )
                acc2 = gl.zeros(
                    (BLOCK_M, BLOCK_N_CHUNK), dtype=gl.float32, layout=mfma_layout
                )
                acc3 = gl.zeros(
                    (BLOCK_M, BLOCK_N_CHUNK), dtype=gl.float32, layout=mfma_layout
                )

                # ---- paired K=128 subtiles (production K=256) -------------------
                # Issue both K-subtiles' B/B_scale/A_scale loads before the first
                # MFMA block so tile-1 global-load latency overlaps tile-0 compute.
                _load_a_to_shared(
                    smem_a.index(0),
                    a_base_ptr,
                    a_copy_offsets,
                    token_mask[:, None],
                    USE_ASYNC=USE_ASYNC_A,
                )
                gl.amd.cdna4.async_copy.commit_group()
                _load_a_to_shared(
                    smem_a.index(1),
                    a_base_ptr,
                    a_copy_offsets + A_DATA_K_STEP,
                    token_mask[:, None],
                    USE_ASYNC=USE_ASYNC_A,
                )
                gl.amd.cdna4.async_copy.commit_group()

                if not COALESCE_SCALES:
                    a_k_iter0 = a_k_lanes
                    a_k_part0 = (
                        (a_k_iter0 // 8) * 256
                        + (a_k_iter0 % 4) * 64
                        + ((a_k_iter0 % 8) // 4) * 2
                    )[None, :]
                    a_scale0 = gl.amd.cdna4.buffer_load(
                        ptr=a_scales_ptr, offsets=a_m_part + a_k_part0
                    )
                b0_c0 = gl.amd.cdna4.buffer_load(ptr=b_base_ptr, offsets=offs_b_c0)
                b0_c1 = gl.amd.cdna4.buffer_load(ptr=b_base_ptr, offsets=offs_b_c1)
                b0_c2 = gl.amd.cdna4.buffer_load(ptr=b_base_ptr, offsets=offs_b_c2)
                b0_c3 = gl.amd.cdna4.buffer_load(ptr=b_base_ptr, offsets=offs_b_c3)
                if not COALESCE_SCALES:
                    bsc_k_iter0 = b_k_lanes
                    bsc_k_off0 = (
                        (bsc_k_iter0 // 8) * 256
                        + (bsc_k_iter0 % 4) * 64
                        + ((bsc_k_iter0 % 8) // 4) * 2
                    )[None, :]
                    b_scale0_c0 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c0 + bsc_k_off0
                    )
                    b_scale0_c1 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c1 + bsc_k_off0
                    )
                    b_scale0_c2 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c2 + bsc_k_off0
                    )
                    b_scale0_c3 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c3 + bsc_k_off0
                    )

                if not COALESCE_SCALES:
                    a_k_iter1 = BLOCK_K_SCALE + a_k_lanes
                    a_k_part1 = (
                        (a_k_iter1 // 8) * 256
                        + (a_k_iter1 % 4) * 64
                        + ((a_k_iter1 % 8) // 4) * 2
                    )[None, :]
                    a_scale1 = gl.amd.cdna4.buffer_load(
                        ptr=a_scales_ptr, offsets=a_m_part + a_k_part1
                    )
                b1_c0 = gl.amd.cdna4.buffer_load(
                    ptr=b_base_ptr, offsets=offs_b_c0 + B_DATA_K_STEP1
                )
                b1_c1 = gl.amd.cdna4.buffer_load(
                    ptr=b_base_ptr, offsets=offs_b_c1 + B_DATA_K_STEP1
                )
                b1_c2 = gl.amd.cdna4.buffer_load(
                    ptr=b_base_ptr, offsets=offs_b_c2 + B_DATA_K_STEP1
                )
                b1_c3 = gl.amd.cdna4.buffer_load(
                    ptr=b_base_ptr, offsets=offs_b_c3 + B_DATA_K_STEP1
                )
                if not COALESCE_SCALES:
                    bsc_k_iter1 = BLOCK_K_SCALE + b_k_lanes
                    bsc_k_off1 = (
                        (bsc_k_iter1 // 8) * 256
                        + (bsc_k_iter1 % 4) * 64
                        + ((bsc_k_iter1 % 8) // 4) * 2
                    )[None, :]
                    b_scale1_c0 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c0 + bsc_k_off1
                    )
                    b_scale1_c1 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c1 + bsc_k_off1
                    )
                    b_scale1_c2 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c2 + bsc_k_off1
                    )
                    b_scale1_c3 = gl.amd.cdna4.buffer_load(
                        ptr=b_scale_base, offsets=b_n_scale_part_c3 + bsc_k_off1
                    )

                if COALESCE_SCALES:
                    # One coalesced full-N, full-K B-scale load via a 4D
                    # [n7, n6, n_lo=n%64, k] layout (clean per-axis atoms; the
                    # contiguous byte pair straddles two N-chunks so this must be
                    # a single full-N load), then convert to the full operand
                    # layout and slice into the 4 chunks x 2 K-iters. Registers =
                    # {n6->+1, k2->+2, n0->+4} (address order) -> dwordx2; n4,n5
                    # map to the N warps. Requires BLOCK_N == 256 (caller-gated).
                    gload_b4d: gl.constexpr = gl.DistributedLinearLayout(
                        reg_bases=[[0, 1, 0, 0], [0, 0, 0, 4], [0, 0, 1, 0]],
                        lane_bases=[
                            [1, 0, 0, 0],
                            [0, 0, 2, 0],
                            [0, 0, 4, 0],
                            [0, 0, 8, 0],
                            [0, 0, 0, 1],
                            [0, 0, 0, 2],
                        ],
                        warp_bases=[[0, 0, 16, 0], [0, 0, 32, 0]],
                        block_bases=[],
                        shape=[BLOCK_N // 128, 2, 64, BLOCK_K_SCALE_FULL],
                    )
                    l_bn7: gl.constexpr = gl.SliceLayout(
                        1, gl.SliceLayout(2, gl.SliceLayout(3, gload_b4d))
                    )
                    l_bn6: gl.constexpr = gl.SliceLayout(
                        0, gl.SliceLayout(2, gl.SliceLayout(3, gload_b4d))
                    )
                    l_bnlo: gl.constexpr = gl.SliceLayout(
                        0, gl.SliceLayout(1, gl.SliceLayout(3, gload_b4d))
                    )
                    l_bk: gl.constexpr = gl.SliceLayout(
                        0, gl.SliceLayout(1, gl.SliceLayout(2, gload_b4d))
                    )
                    bn7 = gl.arange(0, BLOCK_N // 128, layout=l_bn7).to(gl.uint32)
                    bn6 = gl.arange(0, 2, layout=l_bn6).to(gl.uint32)
                    bnlo = gl.arange(0, 64, layout=l_bnlo).to(gl.uint32)
                    bk = gl.arange(0, BLOCK_K_SCALE_FULL, layout=l_bk).to(gl.uint32)
                    n7abs = pid_n * (BLOCK_N // 128) + bn7
                    boff4d = (
                        n7abs[:, None, None, None] * (stride_se_n_pad * 128)
                        + bn6[None, :, None, None]
                        + (bnlo * 4)[None, None, :, None]
                        + ((bk % 4) * 256 + (bk // 4) * 2)[None, None, None, :]
                    )
                    b_all = gl.amd.cdna4.buffer_load(ptr=b_scale_base, offsets=boff4d)
                    b_all = gl.reshape(b_all, [BLOCK_N, BLOCK_K_SCALE_FULL])
                    b_all = gl.convert_layout(b_all, b_scale_layout_full)
                    b_all = gl.reshape(b_all, [BLOCK_N, 2, BLOCK_K_SCALE])
                    b_all = gl.permute(b_all, [0, 2, 1])
                    b_it0, b_it1 = gl.split(b_all)
                    t0 = gl.permute(
                        gl.reshape(b_it0, [BLOCK_N // 128, 2, 64, BLOCK_K_SCALE]),
                        [2, 3, 0, 1],
                    )
                    t0a, t0b = gl.split(t0)
                    b_scale0_c0, b_scale0_c2 = gl.split(t0a)
                    b_scale0_c1, b_scale0_c3 = gl.split(t0b)
                    t1 = gl.permute(
                        gl.reshape(b_it1, [BLOCK_N // 128, 2, 64, BLOCK_K_SCALE]),
                        [2, 3, 0, 1],
                    )
                    t1a, t1b = gl.split(t1)
                    b_scale1_c0, b_scale1_c2 = gl.split(t1a)
                    b_scale1_c1, b_scale1_c3 = gl.split(t1b)
                    b_scale0_c0 = gl.convert_layout(b_scale0_c0, b_scale_layout_chunk)
                    b_scale0_c1 = gl.convert_layout(b_scale0_c1, b_scale_layout_chunk)
                    b_scale0_c2 = gl.convert_layout(b_scale0_c2, b_scale_layout_chunk)
                    b_scale0_c3 = gl.convert_layout(b_scale0_c3, b_scale_layout_chunk)
                    b_scale1_c0 = gl.convert_layout(b_scale1_c0, b_scale_layout_chunk)
                    b_scale1_c1 = gl.convert_layout(b_scale1_c1, b_scale_layout_chunk)
                    b_scale1_c2 = gl.convert_layout(b_scale1_c2, b_scale_layout_chunk)
                    b_scale1_c3 = gl.convert_layout(b_scale1_c3, b_scale_layout_chunk)

                gl.amd.cdna4.async_copy.wait_group(1)
                # The copy wait is wave-local; the compiler emits the CTA
                # barrier that publishes the LDS writes right after the wait.
                a0 = gl.amd.cdna4.async_copy.load_shared_relaxed(
                    smem_a.index(0), dot_a_layout
                )
                acc0 = gl.amd.cdna4.mfma_scaled(
                    a=a0,
                    a_scale=a_scale0,
                    a_format=A_FORMAT,
                    b=b0_c0,
                    b_scale=b_scale0_c0,
                    b_format="e2m1",
                    acc=acc0,
                )
                acc1 = gl.amd.cdna4.mfma_scaled(
                    a=a0,
                    a_scale=a_scale0,
                    a_format=A_FORMAT,
                    b=b0_c1,
                    b_scale=b_scale0_c1,
                    b_format="e2m1",
                    acc=acc1,
                )
                acc2 = gl.amd.cdna4.mfma_scaled(
                    a=a0,
                    a_scale=a_scale0,
                    a_format=A_FORMAT,
                    b=b0_c2,
                    b_scale=b_scale0_c2,
                    b_format="e2m1",
                    acc=acc2,
                )
                acc3 = gl.amd.cdna4.mfma_scaled(
                    a=a0,
                    a_scale=a_scale0,
                    a_format=A_FORMAT,
                    b=b0_c3,
                    b_scale=b_scale0_c3,
                    b_format="e2m1",
                    acc=acc3,
                )

                # Hoist routed-weight load while tile-1 A/MFMA work is still pending.
                # The value is consumed after the second MFMA, but issuing the HBM load
                # here gives it the A1 wait and second MFMA block to arrive.
                cm_layout: gl.constexpr = gl.SliceLayout(1, mfma_layout)
                offs_cm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=cm_layout)
                # buffer_load (SRD) -- see prologue comment. offs_cm < EM always
                # (BLOCK_M-aligned EM); padding-row weights are gated by tok_ok in
                # the store, so no runtime mask/other is needed.
                moe_weight = gl.amd.cdna4.buffer_load(
                    ptr=sorted_weights_ptr,
                    offsets=offs_cm,
                )

                # Set up the epilogue layout + per-chunk pointer arithmetic
                # BEFORE the K-iter 1 MFMAs so the ``sorted_token_ids`` reload
                # and column-offset compute land in flight while the second
                # MFMA tile runs. Per-chunk epilogue work is then emitted
                # IMMEDIATELY after each chunk's final MFMA below, so the
                # convert + LDS-shuffle + store of chunk i hides behind the
                # MFMA of chunk i+1.
                #
                # Split M across the four waves while keeping each
                # wave's N axis contiguous. Scaling the rows per thread
                # with BLOCK_M makes the four waves cover exactly the
                # compute tile: [32, 64] per wave at BM128, [16, 64] at
                # BM64, and [8, 64] at BM32. A fixed four-row ownership
                # would alias rows for the smaller tiles.
                if MFMA_STORE_LAYOUT:
                    # Keep the existing E4M3 atomic epilogue in MFMA layout.
                    store_layout: gl.constexpr = mfma_layout
                elif not USE_REDUCE:
                    # Packed BF16 atomics update two adjacent columns per lane.
                    # Unlike the eight-value plain-store layout below, a half
                    # wave issues one contiguous 128-byte span per instruction.
                    store_layout: gl.constexpr = gl.BlockedLayout(
                        size_per_thread=[1, 2],
                        threads_per_warp=[2, 32],
                        warps_per_cta=[4, 1],
                        order=[1, 0],
                    )
                elif BLOCK_M == 16:
                    store_layout: gl.constexpr = gl.BlockedLayout(
                        size_per_thread=[1, 8],
                        threads_per_warp=[4, 16],
                        warps_per_cta=[4, 1],
                        order=[1, 0],
                    )
                else:
                    store_layout: gl.constexpr = gl.BlockedLayout(
                        size_per_thread=[BLOCK_M // 32, 8],
                        threads_per_warp=[8, 8],
                        warps_per_cta=[4, 1],
                        order=[1, 0],
                    )
                sm_layout: gl.constexpr = gl.SliceLayout(1, store_layout)
                sn_layout: gl.constexpr = gl.SliceLayout(0, store_layout)
                offs_sorted_slot_s = pid_m * BLOCK_M + gl.arange(
                    0, BLOCK_M, layout=sm_layout
                )
                # buffer_load (SRD) for the store-layout reload. Same invariant as
                # the prologue gather: offs < EM always, sentinel + tok_ok handle
                # padding, so no runtime mask/other.
                offs_token_s = gl.amd.cdna4.buffer_load(
                    ptr=sorted_token_ids_ptr,
                    offsets=offs_sorted_slot_s,
                )
                token_id_s = offs_token_s & 0xFFFFFF
                topk_id_s = offs_token_s >> 24
                if USE_REDUCE:
                    dst_row_s = token_id_s * top_k + topk_id_s
                else:
                    dst_row_s = token_id_s
                offs_cn_chunk = pid_n * BLOCK_N + gl.arange(
                    0, BLOCK_N_CHUNK, layout=sn_layout
                )
                cn0 = offs_cn_chunk + 0 * BLOCK_N_CHUNK
                cn1 = offs_cn_chunk + 1 * BLOCK_N_CHUNK
                cn2 = offs_cn_chunk + 2 * BLOCK_N_CHUNK
                cn3 = offs_cn_chunk + 3 * BLOCK_N_CHUNK
                p0 = (
                    c_ptr
                    + dst_row_s[:, None].to(gl.int64) * stride_cm
                    + cn0[None, :].to(gl.int64) * stride_cn
                )
                p1 = (
                    c_ptr
                    + dst_row_s[:, None].to(gl.int64) * stride_cm
                    + cn1[None, :].to(gl.int64) * stride_cn
                )
                p2 = (
                    c_ptr
                    + dst_row_s[:, None].to(gl.int64) * stride_cm
                    + cn2[None, :].to(gl.int64) * stride_cn
                )
                p3 = (
                    c_ptr
                    + dst_row_s[:, None].to(gl.int64) * stride_cm
                    + cn3[None, :].to(gl.int64) * stride_cn
                )
                # N-mask (cn_i < N) elided: the partials buffer is exactly
                # [token_num, topk, N] and BLOCK_N divides N for our DSv3 /
                # Kimi shapes, so every chunk column is in-bounds. Keeping
                # the per-element N check would block dword->dwordx4 store
                # vectorisation because the compiler can't prove uniformity.
                # Token-row validity is kept -- padded rows have
                # token_id == num_valid_tokens >= token_num.
                tok_ok = token_id_s[:, None] < token_num
                m0 = tok_ok
                m1 = tok_ok
                m2 = tok_ok
                m3 = tok_ok

                gl.amd.cdna4.async_copy.wait_group(0)
                a1 = gl.amd.cdna4.async_copy.load_shared_relaxed(
                    smem_a.index(1), dot_a_layout
                )

                if DEFER_EPILOGUE:
                    # FlyDSL-like: run the K-iter-1 MFMAs as one uninterrupted
                    # cluster, then do the whole epilogue in a single phase. The
                    # unbroken MFMA cluster keeps the matrix pipe fed (~3.6%
                    # faster than the per-chunk interleave; bit-exact).
                    acc0 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c0,
                        b_scale=b_scale1_c0,
                        b_format="e2m1",
                        acc=acc0,
                    )
                    acc1 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c1,
                        b_scale=b_scale1_c1,
                        b_format="e2m1",
                        acc=acc1,
                    )
                    acc2 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c2,
                        b_scale=b_scale1_c2,
                        b_format="e2m1",
                        acc=acc2,
                    )
                    acc3 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c3,
                        b_scale=b_scale1_c3,
                        b_format="e2m1",
                        acc=acc3,
                    )
                    # The prologue above covers the first K=256. Accumulate
                    # every remaining pair so EP can consume the full expert
                    # intermediate (K=3072 for Kimi-K3), while retaining the
                    # same two-buffer schedule used by the short TP shard.
                    for pair_k in range(2, NUM_K_ITERS - NUM_K_ITERS % 2, 2):
                        _load_a_to_shared(
                            smem_a.index(0),
                            a_base_ptr,
                            a_copy_offsets + pair_k * A_DATA_K_STEP,
                            token_mask[:, None],
                            USE_ASYNC=USE_ASYNC_A,
                        )
                        gl.amd.cdna4.async_copy.commit_group()
                        _load_a_to_shared(
                            smem_a.index(1),
                            a_base_ptr,
                            a_copy_offsets + (pair_k + 1) * A_DATA_K_STEP,
                            token_mask[:, None],
                            USE_ASYNC=USE_ASYNC_A,
                        )
                        gl.amd.cdna4.async_copy.commit_group()

                        a_k_even = pair_k * BLOCK_K_SCALE + a_k_lanes
                        a_k_part_even = (
                            (a_k_even // 8) * 256
                            + (a_k_even % 4) * 64
                            + ((a_k_even % 8) // 4) * 2
                        )[None, :]
                        a_scale_even = gl.amd.cdna4.buffer_load(
                            ptr=a_scales_ptr, offsets=a_m_part + a_k_part_even
                        )
                        a_k_odd = (pair_k + 1) * BLOCK_K_SCALE + a_k_lanes
                        a_k_part_odd = (
                            (a_k_odd // 8) * 256
                            + (a_k_odd % 4) * 64
                            + ((a_k_odd % 8) // 4) * 2
                        )[None, :]
                        a_scale_odd = gl.amd.cdna4.buffer_load(
                            ptr=a_scales_ptr, offsets=a_m_part + a_k_part_odd
                        )

                        if B_LAYOUT != B_LAYOUT_MFMA16:
                            b_even_k = pair_k * BLOCK_K_B + offs_bk
                            b_odd_k = (pair_k + 1) * BLOCK_K_B + offs_bk
                            b_even_c0_off = _bank_weight_offset(
                                b_even_k[:, None],
                                offs_bn_c0[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_even_c1_off = _bank_weight_offset(
                                b_even_k[:, None],
                                offs_bn_c1[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_even_c2_off = _bank_weight_offset(
                                b_even_k[:, None],
                                offs_bn_c2[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_even_c3_off = _bank_weight_offset(
                                b_even_k[:, None],
                                offs_bn_c3[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_odd_c0_off = _bank_weight_offset(
                                b_odd_k[:, None],
                                offs_bn_c0[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_odd_c1_off = _bank_weight_offset(
                                b_odd_k[:, None],
                                offs_bn_c1[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_odd_c2_off = _bank_weight_offset(
                                b_odd_k[:, None],
                                offs_bn_c2[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_odd_c3_off = _bank_weight_offset(
                                b_odd_k[:, None],
                                offs_bn_c3[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                        else:
                            b_even_c0_off = offs_b_c0 + pair_k * B_DATA_K_STEP1
                            b_even_c1_off = offs_b_c1 + pair_k * B_DATA_K_STEP1
                            b_even_c2_off = offs_b_c2 + pair_k * B_DATA_K_STEP1
                            b_even_c3_off = offs_b_c3 + pair_k * B_DATA_K_STEP1
                            b_odd_c0_off = offs_b_c0 + (pair_k + 1) * B_DATA_K_STEP1
                            b_odd_c1_off = offs_b_c1 + (pair_k + 1) * B_DATA_K_STEP1
                            b_odd_c2_off = offs_b_c2 + (pair_k + 1) * B_DATA_K_STEP1
                            b_odd_c3_off = offs_b_c3 + (pair_k + 1) * B_DATA_K_STEP1

                        b_even_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_even_c0_off
                        )
                        b_even_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_even_c1_off
                        )
                        b_even_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_even_c2_off
                        )
                        b_even_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_even_c3_off
                        )
                        b_odd_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_odd_c0_off
                        )
                        b_odd_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_odd_c1_off
                        )
                        b_odd_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_odd_c2_off
                        )
                        b_odd_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_odd_c3_off
                        )

                        bsc_k_even = pair_k * BLOCK_K_SCALE + b_k_lanes
                        bsc_k_off_even = (
                            (bsc_k_even // 8) * 256
                            + (bsc_k_even % 4) * 64
                            + ((bsc_k_even % 8) // 4) * 2
                        )[None, :]
                        b_scale_even_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c0 + bsc_k_off_even,
                        )
                        b_scale_even_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c1 + bsc_k_off_even,
                        )
                        b_scale_even_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c2 + bsc_k_off_even,
                        )
                        b_scale_even_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c3 + bsc_k_off_even,
                        )
                        bsc_k_odd = (pair_k + 1) * BLOCK_K_SCALE + b_k_lanes
                        bsc_k_off_odd = (
                            (bsc_k_odd // 8) * 256
                            + (bsc_k_odd % 4) * 64
                            + ((bsc_k_odd % 8) // 4) * 2
                        )[None, :]
                        b_scale_odd_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c0 + bsc_k_off_odd,
                        )
                        b_scale_odd_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c1 + bsc_k_off_odd,
                        )
                        b_scale_odd_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c2 + bsc_k_off_odd,
                        )
                        b_scale_odd_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c3 + bsc_k_off_odd,
                        )

                        gl.amd.cdna4.async_copy.wait_group(1)
                        a_even = gl.amd.cdna4.async_copy.load_shared_relaxed(
                            smem_a.index(0), dot_a_layout
                        )
                        acc0 = gl.amd.cdna4.mfma_scaled(
                            a=a_even,
                            a_scale=a_scale_even,
                            a_format=A_FORMAT,
                            b=b_even_c0,
                            b_scale=b_scale_even_c0,
                            b_format="e2m1",
                            acc=acc0,
                        )
                        acc1 = gl.amd.cdna4.mfma_scaled(
                            a=a_even,
                            a_scale=a_scale_even,
                            a_format=A_FORMAT,
                            b=b_even_c1,
                            b_scale=b_scale_even_c1,
                            b_format="e2m1",
                            acc=acc1,
                        )
                        acc2 = gl.amd.cdna4.mfma_scaled(
                            a=a_even,
                            a_scale=a_scale_even,
                            a_format=A_FORMAT,
                            b=b_even_c2,
                            b_scale=b_scale_even_c2,
                            b_format="e2m1",
                            acc=acc2,
                        )
                        acc3 = gl.amd.cdna4.mfma_scaled(
                            a=a_even,
                            a_scale=a_scale_even,
                            a_format=A_FORMAT,
                            b=b_even_c3,
                            b_scale=b_scale_even_c3,
                            b_format="e2m1",
                            acc=acc3,
                        )
                        gl.amd.cdna4.async_copy.wait_group(0)
                        a_odd = gl.amd.cdna4.async_copy.load_shared_relaxed(
                            smem_a.index(1), dot_a_layout
                        )
                        acc0 = gl.amd.cdna4.mfma_scaled(
                            a=a_odd,
                            a_scale=a_scale_odd,
                            a_format=A_FORMAT,
                            b=b_odd_c0,
                            b_scale=b_scale_odd_c0,
                            b_format="e2m1",
                            acc=acc0,
                        )
                        acc1 = gl.amd.cdna4.mfma_scaled(
                            a=a_odd,
                            a_scale=a_scale_odd,
                            a_format=A_FORMAT,
                            b=b_odd_c1,
                            b_scale=b_scale_odd_c1,
                            b_format="e2m1",
                            acc=acc1,
                        )
                        acc2 = gl.amd.cdna4.mfma_scaled(
                            a=a_odd,
                            a_scale=a_scale_odd,
                            a_format=A_FORMAT,
                            b=b_odd_c2,
                            b_scale=b_scale_odd_c2,
                            b_format="e2m1",
                            acc=acc2,
                        )
                        acc3 = gl.amd.cdna4.mfma_scaled(
                            a=a_odd,
                            a_scale=a_scale_odd,
                            a_format=A_FORMAT,
                            b=b_odd_c3,
                            b_scale=b_scale_odd_c3,
                            b_format="e2m1",
                            acc=acc3,
                        )
                    if NUM_K_ITERS % 2:
                        # The pipeline consumes BK128 tiles in pairs. For odd
                        # multiples of 128, handle the final tile alone instead
                        # of computing a padding tile. This branch is compile-time;
                        # even tile counts omit it. Keep physical storage padded.
                        tail_k: gl.constexpr = NUM_K_ITERS - 1
                        _load_a_to_shared(
                            smem_a.index(0),
                            a_base_ptr,
                            a_copy_offsets + tail_k * A_DATA_K_STEP,
                            token_mask[:, None],
                            USE_ASYNC=USE_ASYNC_A,
                        )
                        gl.amd.cdna4.async_copy.commit_group()
                        a_k_tail = tail_k * BLOCK_K_SCALE + a_k_lanes
                        a_k_part_tail = (
                            (a_k_tail // 8) * 256
                            + (a_k_tail % 4) * 64
                            + ((a_k_tail % 8) // 4) * 2
                        )[None, :]
                        a_scale_tail = gl.amd.cdna4.buffer_load(
                            ptr=a_scales_ptr, offsets=a_m_part + a_k_part_tail
                        )
                        if B_LAYOUT != B_LAYOUT_MFMA16:
                            b_tail_k = tail_k * BLOCK_K_B + offs_bk
                            b_tail_c0_off = _bank_weight_offset(
                                b_tail_k[:, None],
                                offs_bn_c0[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_tail_c1_off = _bank_weight_offset(
                                b_tail_k[:, None],
                                offs_bn_c1[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_tail_c2_off = _bank_weight_offset(
                                b_tail_k[:, None],
                                offs_bn_c2[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                            b_tail_c3_off = _bank_weight_offset(
                                b_tail_k[:, None],
                                offs_bn_c3[None, :],
                                N_PHYS,
                                K_PACKED_TOTAL,
                                B_LAYOUT,
                            )
                        else:
                            b_tail_c0_off = offs_b_c0 + tail_k * B_DATA_K_STEP1
                            b_tail_c1_off = offs_b_c1 + tail_k * B_DATA_K_STEP1
                            b_tail_c2_off = offs_b_c2 + tail_k * B_DATA_K_STEP1
                            b_tail_c3_off = offs_b_c3 + tail_k * B_DATA_K_STEP1
                        b_tail_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_tail_c0_off
                        )
                        b_tail_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_tail_c1_off
                        )
                        b_tail_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_tail_c2_off
                        )
                        b_tail_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_base_ptr, offsets=b_tail_c3_off
                        )
                        bsc_k_tail = tail_k * BLOCK_K_SCALE + b_k_lanes
                        bsc_k_off_tail = (
                            (bsc_k_tail // 8) * 256
                            + (bsc_k_tail % 4) * 64
                            + ((bsc_k_tail % 8) // 4) * 2
                        )[None, :]
                        b_scale_tail_c0 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c0 + bsc_k_off_tail,
                        )
                        b_scale_tail_c1 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c1 + bsc_k_off_tail,
                        )
                        b_scale_tail_c2 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c2 + bsc_k_off_tail,
                        )
                        b_scale_tail_c3 = gl.amd.cdna4.buffer_load(
                            ptr=b_scale_base,
                            offsets=b_n_scale_part_c3 + bsc_k_off_tail,
                        )
                        gl.amd.cdna4.async_copy.wait_group(0)
                        a_tail = gl.amd.cdna4.async_copy.load_shared_relaxed(
                            smem_a.index(0), dot_a_layout
                        )
                        acc0 = gl.amd.cdna4.mfma_scaled(
                            a=a_tail,
                            a_scale=a_scale_tail,
                            a_format=A_FORMAT,
                            b=b_tail_c0,
                            b_scale=b_scale_tail_c0,
                            b_format="e2m1",
                            acc=acc0,
                        )
                        acc1 = gl.amd.cdna4.mfma_scaled(
                            a=a_tail,
                            a_scale=a_scale_tail,
                            a_format=A_FORMAT,
                            b=b_tail_c1,
                            b_scale=b_scale_tail_c1,
                            b_format="e2m1",
                            acc=acc1,
                        )
                        acc2 = gl.amd.cdna4.mfma_scaled(
                            a=a_tail,
                            a_scale=a_scale_tail,
                            a_format=A_FORMAT,
                            b=b_tail_c2,
                            b_scale=b_scale_tail_c2,
                            b_format="e2m1",
                            acc=acc2,
                        )
                        acc3 = gl.amd.cdna4.mfma_scaled(
                            a=a_tail,
                            a_scale=a_scale_tail,
                            a_format=A_FORMAT,
                            b=b_tail_c3,
                            b_scale=b_scale_tail_c3,
                            b_format="e2m1",
                            acc=acc3,
                        )
                    # Match the reference combine epilogue ordering: round the GEMM
                    # accumulator to bf16 first, then multiply by the bf16
                    # routed weight. Multiplying in fp32 and rounding once at
                    # the end changes near-zero values by one or two bf16 ULPs.
                    c0 = acc0.to(c_ptr.type.element_ty)
                    c1 = acc1.to(c_ptr.type.element_ty)
                    c2 = acc2.to(c_ptr.type.element_ty)
                    c3 = acc3.to(c_ptr.type.element_ty)
                    routed_weight = moe_weight[:, None].to(c0.dtype)
                    if APPLY_ROUTED_WEIGHT:
                        c0 = c0 * routed_weight
                        c1 = c1 * routed_weight
                        c2 = c2 * routed_weight
                        c3 = c3 * routed_weight
                    c0_co = gl.convert_layout(c0, store_layout)
                    c1_co = gl.convert_layout(c1, store_layout)
                    c2_co = gl.convert_layout(c2, store_layout)
                    c3_co = gl.convert_layout(c3, store_layout)
                    if USE_REDUCE:
                        # ``.cs`` (cache-streaming) on the partials write: the
                        # reduce kernel reads each cell exactly once.
                        gl.store(p0, c0_co, mask=m0, cache_modifier=".cs")
                        gl.store(p1, c1_co, mask=m1, cache_modifier=".cs")
                        gl.store(p2, c2_co, mask=m2, cache_modifier=".cs")
                        gl.store(p3, c3_co, mask=m3, cache_modifier=".cs")
                    else:
                        gl.atomic_add(p0, c0_co, mask=m0, sem="relaxed")
                        gl.atomic_add(p1, c1_co, mask=m1, sem="relaxed")
                        gl.atomic_add(p2, c2_co, mask=m2, sem="relaxed")
                        gl.atomic_add(p3, c3_co, mask=m3, sem="relaxed")
                else:
                    # K-iter 1 MFMAs and the chunked epilogue interleaved per
                    # chunk: ``mfma(chunk_i)`` -> ``cvt + store(chunk_i)`` -> ...
                    acc0 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c0,
                        b_scale=b_scale1_c0,
                        b_format="e2m1",
                        acc=acc0,
                    )
                    c0 = acc0.to(c_ptr.type.element_ty)
                    if APPLY_ROUTED_WEIGHT:
                        c0 = c0 * moe_weight[:, None].to(c0.dtype)
                    c0_co = gl.convert_layout(c0, store_layout)
                    if USE_REDUCE:
                        gl.store(p0, c0_co, mask=m0, cache_modifier=".cs")
                    else:
                        gl.atomic_add(p0, c0_co, mask=m0, sem="relaxed")

                    acc1 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c1,
                        b_scale=b_scale1_c1,
                        b_format="e2m1",
                        acc=acc1,
                    )
                    c1 = acc1.to(c_ptr.type.element_ty)
                    if APPLY_ROUTED_WEIGHT:
                        c1 = c1 * moe_weight[:, None].to(c1.dtype)
                    c1_co = gl.convert_layout(c1, store_layout)
                    if USE_REDUCE:
                        gl.store(p1, c1_co, mask=m1, cache_modifier=".cs")
                    else:
                        gl.atomic_add(p1, c1_co, mask=m1, sem="relaxed")

                    acc2 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c2,
                        b_scale=b_scale1_c2,
                        b_format="e2m1",
                        acc=acc2,
                    )
                    c2 = acc2.to(c_ptr.type.element_ty)
                    if APPLY_ROUTED_WEIGHT:
                        c2 = c2 * moe_weight[:, None].to(c2.dtype)
                    c2_co = gl.convert_layout(c2, store_layout)
                    if USE_REDUCE:
                        gl.store(p2, c2_co, mask=m2, cache_modifier=".cs")
                    else:
                        gl.atomic_add(p2, c2_co, mask=m2, sem="relaxed")

                    acc3 = gl.amd.cdna4.mfma_scaled(
                        a=a1,
                        a_scale=a_scale1,
                        a_format=A_FORMAT,
                        b=b1_c3,
                        b_scale=b_scale1_c3,
                        b_format="e2m1",
                        acc=acc3,
                    )
                    c3 = acc3.to(c_ptr.type.element_ty)
                    if APPLY_ROUTED_WEIGHT:
                        c3 = c3 * moe_weight[:, None].to(c3.dtype)
                    c3_co = gl.convert_layout(c3, store_layout)
                    if USE_REDUCE:
                        gl.store(p3, c3_co, mask=m3, cache_modifier=".cs")
                    else:
                        gl.atomic_add(p3, c3_co, mask=m3, sem="relaxed")


# Token and route counts follow the batch and only bound masks; neither may
# select a binary.
def _stage2_wide_launch_metadata(grid, kernel, args):
    """Report the sorted-route count and padded W2 work of the wide tile."""
    return {
        "name": f"{kernel.name} (EM={args['EM']})",
        "flops8": 2 * args["EM"] * args["K"] * args["N"],
    }


@gluon.jit(
    launch_metadata=_stage2_wide_launch_metadata,
    do_not_specialize=["EM", "token_num"],
)
def gluon_mxfp4_moe_stage2_e2m1_wide_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    sorted_token_ids_ptr,
    sorted_expert_ids_ptr,
    num_tokens_post_padded_ptr,
    sorted_weights_ptr,
    EM,
    token_num,
    top_k,
    stride_am,
    stride_be,
    stride_cm,
    stride_bse_e,
    stride_bse_n,
    stride_se_n_pad,
    K: gl.constexpr,
    N: gl.constexpr,
    SORT_BLOCK_M: gl.constexpr,
    APPLY_ROUTED_WEIGHT: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Reduce-mode E2M1 stage 2 on 64-row x 256-column tiles, 4 waves.

    Writes each route's row of ``inter @ w2_e.T`` (times its routed weight
    when ``APPLY_ROUTED_WEIGHT``) as BF16 to ``c[token * top_k + slot]``,
    bit for bit as ``gluon_mxfp4_moe_stage2_1x2_kernel`` does in reduce mode:
    the same ``v_mfma_scale_f32_16x16x128_f8f6f4`` products accumulate over
    128-wide K steps in ascending order from zero, then round once to BF16.
    Its 128-wide K tiles become ``_wide_tile_gemm``'s 256-wide ones (two MFMA
    steps each), with activations two K tiles ahead and weights one ahead, so
    a 64-row tile keeps the MFMAs fed where the general tile drains its loads
    every second K step.

    Rows arrive in sorted order (stage 1's output). ``SORT_BLOCK_M`` is the
    sort's block height (64 or 128), shared with stage 1; a 128-row block is
    two of these tiles with the block's expert. The epilogue redistributes
    the whole 64 x 256 BF16 tile once and stores each row as one contiguous
    span.
    """
    BLOCK_M: gl.constexpr = 64
    BLOCK_N: gl.constexpr = 256
    NUM_K_TILES: gl.constexpr = K // 256
    gl.static_assert(K % 256 == 0, "the wide stage-2 tile takes 256-wide K tiles")
    gl.static_assert(N % BLOCK_N == 0)
    gl.static_assert(SORT_BLOCK_M % BLOCK_M == 0)

    flat_tile = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(EM, BLOCK_M)
    num_pid_n: gl.constexpr = N // BLOCK_N
    num_tokens_post_padded = gl.load(num_tokens_post_padded_ptr)
    if NUM_XCDS != 1:
        # As the general reduce-mode tile: each XCD takes a contiguous run of
        # M-fast tiles, so consecutive tiles share an expert's weight columns
        # in its L2; tiles past the valid rows exit.
        pid_m, pid_n = _xcd_m_fast_tile(
            flat_tile,
            gl.minimum(gl.cdiv(num_tokens_post_padded, BLOCK_M), num_pid_m),
            num_pid_m,
            num_pid_n,
            NUM_XCDS,
        )
    else:
        pid_m = flat_tile % num_pid_m
        pid_n = flat_tile // num_pid_m
    if pid_m * BLOCK_M >= num_tokens_post_padded:
        return
    off_experts = gl.load(sorted_expert_ids_ptr + pid_m // (SORT_BLOCK_M // BLOCK_M))
    # Blocks of experts outside this rank's range carry -1 and write nothing.
    if off_experts == -1:
        return

    acc_group0, acc_group1 = _wide_tile_gemm(
        a_ptr,
        stride_am,
        a_scales_ptr,
        stride_se_n_pad,
        b_ptr,
        stride_be,
        b_scales_ptr,
        stride_bse_e,
        # Dwords per 32-row panel of the weight scales.
        stride_bse_n * 8,
        sorted_token_ids_ptr,
        EM,
        token_num,
        off_experts,
        pid_m,
        pid_n,
        N,
        NUM_K_TILES,
        INPUT_SORTED=True,
    )

    # ---- epilogue: one pass over the 64 x 256 BF16 tile ---------------------
    # Round the accumulator to BF16, then multiply by the BF16 routed weight,
    # in the general tile's order.
    c_group0 = acc_group0.to(c_ptr.type.element_ty)
    c_group1 = acc_group1.to(c_ptr.type.element_ty)
    if APPLY_ROUTED_WEIGHT:
        # Rows of valid tiles are below EM, so the weights need no mask.
        group_m: gl.constexpr = BLOCK_M // 2
        weight_rows = pid_m * BLOCK_M + gl.arange(
            0, group_m, layout=gl.SliceLayout(1, acc_group0.type.layout)
        )
        weight0 = gl.load(sorted_weights_ptr + weight_rows)
        weight1 = gl.load(sorted_weights_ptr + weight_rows + group_m)
        c_group0 = c_group0 * weight0[:, None].to(c_group0.dtype)
        c_group1 = c_group1 * weight1[:, None].to(c_group1.dtype)
    # [32, 256] x 2 -> [64, 256], rows 32-63 below rows 0-31.
    c_tile = gl.join(c_group0, c_group1).permute((2, 0, 1)).reshape((BLOCK_M, BLOCK_N))
    # A half wave stores one row's 256 columns (512 bytes) per instruction.
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 32], [4, 1], [1, 0])
    c_tile = gl.convert_layout(c_tile, store_layout)
    offs_route = pid_m * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, store_layout)
    )
    packed_route = gl.load(
        sorted_token_ids_ptr + offs_route, mask=offs_route < EM, other=token_num
    )
    token_id = packed_route & 0xFFFFFF
    dst_row = token_id * top_k + (packed_route >> 24)
    offs_cn = pid_n * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, store_layout)
    )
    # ``.cs`` (streaming): the reduction or the deferred consumer reads each
    # partial once.
    gl.store(
        c_ptr + dst_row[:, None].to(gl.int64) * stride_cm + offs_cn[None, :],
        c_tile,
        mask=(token_id < token_num)[:, None],
        cache_modifier=".cs",
    )


# ---------------------------------------------------------------------------
# Reduce kernel (sums [token, topk, N] -> [token, N], fp32 accumulate)
# ---------------------------------------------------------------------------


@gluon.jit
def gluon_mxfp4_moe_stage2_reduce_kernel(
    partials_ptr,  # shape [token_num, topk, N]
    out_ptr,  # shape [token_num, N]
    token_num,
    N,
    stride_pt,  # partials: stride for token dim
    stride_ps,  # partials: stride for slot dim
    stride_pn,  # partials: stride for col dim
    stride_ot,
    stride_on,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    TOP_K: gl.constexpr,
    MASK_INVALID_ROUTES: gl.constexpr,
    route_ids_ptr=None,  # [token_num, topk] expert IDs, read when masking
    stride_rt=0,
    stride_rs=0,
    expert_start=0,
    num_experts=0,
):
    """Sum per-(token, slot) partials over the topk dim.

    Grid: ``(cdiv(token_num, BLOCK_M) * cdiv(N, BLOCK_N),)``. Each CTA
    owns a ``[BLOCK_M, BLOCK_N]`` tile of the output and reads
    ``TOP_K`` slices from the partial buffer, accumulating in fp32 and
    casting to the output dtype at the end. ``TOP_K`` is a constexpr so the
    accumulation loop unrolls.

    With ``MASK_INVALID_ROUTES``, a slot whose route ID lies outside
    ``[expert_start, expert_start + num_experts)`` contributes zero instead of
    reading its partial row, which a producer that drops such routes (the
    expert-sorted decode tiles) never writes.
    """
    pid = gl.program_id(axis=0)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    # Plain blocked layout for the tile. 1 wave / CTA, NUM_WARPS=1.
    blk: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 4],
        threads_per_warp=[1, 64],
        warps_per_cta=[1, 1],
        order=[1, 0],
    )
    rm_layout: gl.constexpr = gl.SliceLayout(1, blk)
    cn_layout: gl.constexpr = gl.SliceLayout(0, blk)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=rm_layout)
    offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=cn_layout)
    m_mask = (offs_m[:, None] < token_num) & (offs_n[None, :] < N)

    acc = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=blk)
    base = (
        partials_ptr
        + offs_m[:, None].to(gl.int64) * stride_pt
        + offs_n[None, :].to(gl.int64) * stride_pn
    )
    for s in gl.static_range(0, TOP_K):
        p = base + s * stride_ps
        mask = m_mask
        if MASK_INVALID_ROUTES:
            ids = gl.load(
                route_ids_ptr + offs_m.to(gl.int64) * stride_rt + s * stride_rs,
                mask=offs_m < token_num,
                other=-1,
            )
            valid = (ids >= expert_start) & (ids < expert_start + num_experts)
            mask = mask & valid[:, None]
        v = gl.load(p, mask=mask, other=0.0)
        acc += v.to(gl.float32)

    out_ptrs = (
        out_ptr
        + offs_m[:, None].to(gl.int64) * stride_ot
        + offs_n[None, :].to(gl.int64) * stride_on
    )
    gl.store(out_ptrs, acc.to(out_ptr.type.element_ty), mask=m_mask)


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


def invoke_gluon_mxfp4_moe_stage2_1x2(
    inter_states,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    do_finalize: bool,
    initialize_unowned_routes: bool,
    kernelName="",
    w2_scale=None,
    a2_scale=None,
    block_m=None,
    sort_block_m=None,
    sorted_weights=None,
    quant_type=None,
    activation=None,
    splitk=1,
    use_non_temporal_load=False,
    dst_type=None,
    b_preshuffled: bool = False,
    force_reduce: bool | None = None,
    input_sorted: bool = False,
    a_format: str = "e2m1",
    deferred_out: torch.Tensor | None = None,
    *,
    b_layout: int,
    wide_tile: bool,
    out_initialized: bool,
):
    """Host-side launcher for Gluon MXFP4 MoE stage 2.

    ``out_initialized`` says ``out`` already holds its base rows (zeros or
    rows to add onto), so the atomic epilogue skips zeroing it and accumulates
    onto them.

    ``b_layout`` names the W2 bank layout (``B_LAYOUT_*`` of
    ``prefill_stage1``): the MFMA16 shuffle, which this function applies
    unless ``b_preshuffled``, or a gdot128 or N16 bank, which must be passed
    preshuffled. An N16 bank stores only the real K bytes of each row; its
    scales still fill whole 8-group panels, as gdot128's do.

    Computes, for each expert ``e``::

        out_e += topk_w_e * (inter_e @ w2_e.T)

    by launching the GEMM kernel followed, in reduce mode, by a small
    reduce that sums each token's ``topk`` partial contributions into
    ``out``. The direct-atomic path instead combines in BF16 inside GEMM2,
    avoiding the partials buffer and reduction launch. Atomic accumulation
    order is not deterministic and differs from the FP32 reduction.

    Steps below correspond to the ``# Step N:`` comments in the body:
      1. Validate inputs; reject unsupported modes.
      2. Permute ``w2`` to the (16, 16) MFMA-tile layout (see
         :func:`_b_preshuffle_3d`), or skip if the caller already did.
      3. Flatten ``inter_states`` ``(token_num, topk, K_packed)`` to
         ``(token_num * topk, K_packed)`` -- one row per (token, slot).
      4. Allocate a ``(token_num, topk, N)`` bf16 ``partials`` scratch
         only when reduce mode is selected.
      5. Launch the GEMM. The per-CTA epilogue either writes
         ``partials[token, slot]`` with plain stores or atomically adds
         into ``out[token]``.
      6. In reduce mode, launch the reduce kernel: sum over the
         ``topk`` dim with fp32 accumulation, cast back to bf16 into
         ``out``.

    Layout contract:
        initialize_unowned_routes: Zero deferred rows outside the local expert
            range. If false, consumers must mask those rows with the route map.
        inter_states : E2M1-packed uint8 or E4M3 activation rows, optionally
                       already flattened and sorted. A 2D view can expose
                       logical K while keeping its physical row pitch.
                       K must be a multiple of 128 and at least 256.
        w2           : (E, D, K_physical // 2) uint8 in MFMA-tile layout;
                       K_physical >= K, with unchanged expert strides
        a2_scale     : (M_padded_aligned, K_physical // 32) uint8 e8m0
        w2_scale     : (E, D, K_physical // 32) uint8 e8m0; both scale
                       tensors retain physical CDNA4 panel pitches
        out          : (token_num, D) bf16 -- final per-token output
        deferred_out : optional (token_num * topk, D) bf16 route destination
                       for do_finalize=False
        sorted_*     : generated with ``sort_block_m`` when it differs
                       from compute ``block_m``; use 16/32/64/128 to mirror
                       FlyDSL sort_block_m

    ``wide_tile`` selects ``gluon_mxfp4_moe_stage2_e2m1_wide_gfx950`` (64-row
    x 256-column tiles, 256-wide K tiles, activations two K tiles ahead) for
    reduce mode over sorted E2M1 rows, GDOT128 weights and 64- or 128-row sort
    blocks; ``block_m`` must be 64. Each route's row is bitwise the same as
    the general tile's; other configurations raise ``ValueError``.

    Unsupported: ``quant_type`` and ``activation`` are signature
    stubs (kernel does the down-projection with no activation);
    ``splitk not in {0, 1, None}``; ``sorted_weights=None``.
    """
    # Step 1: validate inputs and reject unsupported modes.
    del quant_type, activation  # signature stubs (no activation in stage 2)
    if splitk not in (0, 1, None):
        raise NotImplementedError(f"splitk in {{0, 1}} expected, got {splitk!r}")
    if sorted_weights is None or sorted_weights.numel() == 0:
        raise NotImplementedError("sorted_weights is REQUIRED for stage 2")
    if dst_type is not None and dst_type != torch.bfloat16:
        raise NotImplementedError(f"only dst_type=bfloat16 supported, got {dst_type!r}")
    del kernelName, use_non_temporal_load, w1

    if a_format not in ("e2m1", "e4m3"):
        raise ValueError(f"stage2 a_format must be e2m1 or e4m3, got {a_format}")
    expected_a_dtype = torch.float8_e4m3fn if a_format == "e4m3" else torch.uint8
    if inter_states.dtype != expected_a_dtype:
        raise TypeError(
            f"{a_format} stage2 input must use {expected_a_dtype}, "
            f"got {inter_states.dtype}"
        )
    assert w2.dtype == torch.uint8
    if deferred_out is not None:
        # The public entry checks overlap; keep this per-launch check cheap.
        if (
            do_finalize
            or deferred_out.dtype != torch.bfloat16
            or deferred_out.shape != (out.shape[0] * topk, w2.shape[1])
            or not deferred_out.is_contiguous()
        ):
            raise ValueError(
                "stage2 deferred_out must be contiguous BF16 routes with "
                "do_finalize=False"
            )
    # Step 2: shuffle w2 to MFMA-tile layout if the caller didn't.
    if not b_preshuffled:
        w2 = _b_preshuffle_3d(w2)
    if b_layout not in (
        B_LAYOUT_MFMA16.value,
        B_LAYOUT_GDOT128.value,
        B_LAYOUT_N16.value,
    ):
        raise ValueError(f"unknown stage2 W2 layout {b_layout}")
    if b_layout != B_LAYOUT_MFMA16.value and not b_preshuffled:
        raise ValueError("gdot128 and N16 W2 banks must be passed preshuffled")
    assert w2_scale is not None and w2_scale.dtype == torch.uint8
    assert a2_scale is not None and a2_scale.dtype == torch.uint8
    assert out.dtype == torch.bfloat16
    assert sorted_token_ids.dtype == torch.int32
    assert sorted_expert_ids.dtype == torch.int32
    assert sorted_weights.dtype == torch.float32

    # Step 3: flatten the (token, slot) axes so each row is one routed
    # token-slot. Zero-copy via .view when inter_states is contiguous.
    if inter_states.dim() == 3:
        token_num_dim, top_k_dim, K_packed_3d = inter_states.shape
        assert top_k_dim == topk
        assert inter_states.is_contiguous()
        inter_2d = inter_states.view(token_num_dim * topk, K_packed_3d)
    elif inter_states.dim() == 2:
        inter_2d = inter_states
    else:
        raise NotImplementedError(
            f"inter_states must be 2-D or 3-D, got {tuple(inter_states.shape)}"
        )
    if out.dim() != 2:
        raise NotImplementedError(f"stage 2 out must be 2-D, got {tuple(out.shape)}")
    token_num = out.shape[0]
    M_padded, I_r_stored = inter_2d.shape
    a_div = 1 if a_format == "e4m3" else 2
    K = I_r_stored * a_div

    assert w2.dim() == 3
    E_w, D, I_r_packed_w = w2.shape
    N = D
    K_physical = I_r_packed_w * 2
    assert K <= K_physical, "logical K exceeds physical W2 capacity"
    EM = sorted_token_ids.shape[0]
    if input_sorted and M_padded < EM:
        raise ValueError(
            f"sorted stage2 input has {M_padded} rows but routing requires {EM}"
        )
    K_scale = int(w2_scale.shape[2])
    if b_layout == B_LAYOUT_N16.value:
        # N16 rows keep whole 64-byte K chunks; the scale panels stay whole.
        assert K_physical % 128 == 0, "N16 rows hold whole 64-byte K chunks"
        assert K_scale % 8 == 0 and K_physical <= 32 * K_scale
    else:
        assert K_physical % 256 == 0, "physical K needs complete scale panels"
        assert K_scale == K_physical // 32
    assert a2_scale.dim() == 2 and a2_scale.shape[1] == K_scale
    assert w2_scale.shape == (E_w, N, K_scale)
    assert sorted_weights.shape[0] == EM
    if K < K_physical:
        # The scale swizzle is a physical 32-row x 8-column panel layout,
        # not a row-major logical-K view. Only the A reduction width shrinks.
        assert inter_2d.stride(1) == 1
        assert inter_2d.stride(0) >= I_r_stored
        assert w2.stride(2) == 1 and w2.stride(0) >= N * I_r_packed_w
        assert a2_scale.is_contiguous()
        assert a2_scale.shape[0] >= triton.cdiv(EM, 32) * 32
        assert w2_scale.stride(1) == K_scale and w2_scale.stride(2) == 1
        assert w2_scale.stride(0) >= N * K_scale

    # The kernel reads the valid extent from ``num_valid_ids_ptr`` on-device
    # (``num_tokens_post_padded = gl.load(...)``); the device pointer is the
    # single source of truth, so a tensor input needs no host sync.
    if torch.is_tensor(num_valid_ids):
        num_valid_ids_ptr = num_valid_ids
    else:
        num_valid_ids_ptr = torch.tensor(
            [int(num_valid_ids)], dtype=torch.int32, device=inter_states.device
        )

    BLOCK_M = 128 if block_m is None else int(block_m)
    if BLOCK_M not in (16, 32, 64, 128) or (BLOCK_M == 16 and a_format != "e2m1"):
        raise NotImplementedError(
            f"stage2 1x2 block_m must be 32, 64, 128, or 16 for E2M1; got {BLOCK_M}"
        )
    SORT_BLOCK_M = BLOCK_M if sort_block_m is None else int(sort_block_m)
    if SORT_BLOCK_M not in (16, 32, 64, 128) or SORT_BLOCK_M % BLOCK_M != 0:
        raise NotImplementedError(
            "stage2 1x2 sort_block_m must be one of 16, 32, 64, 128 "
            f"and divisible by block_m; got {SORT_BLOCK_M} for block_m={BLOCK_M}"
        )
    BLOCK_N = 256
    BLOCK_K = 128
    NUM_WARPS = 4
    assert K >= 256, "stage2 requires at least two BK128 tiles"
    assert K % BLOCK_K == 0, f"K ({K}) must be divisible by BLOCK_K ({BLOCK_K})"

    num_pid_m = triton.cdiv(EM, BLOCK_M)
    num_pid_n = triton.cdiv(N, BLOCK_N)
    # Grid sizing. Persistent grid is off by default -- the persistent
    # loop structure alone (without true cross-tile prefetch) doesn't
    # win: at large M it shaves only ~3 % off stage 2 because L2 reuse
    # benefits only kick in within one CTA's iterations and the first
    # iter of each CTA is still cold; at small M it wastes most CTAs
    # on no-op iterations. Re-enabled when a follow-up adds actual
    # next-tile load overlap inside the per-tile body.
    PERSISTENT_BLOCKS = 256
    total_tiles_host = num_pid_m * num_pid_n
    PERSISTENT = False
    grid = (num_pid_n, PERSISTENT_BLOCKS) if PERSISTENT else (total_tiles_host,)

    # The coalesced B-scale loader and the direct-scale layout still encode the
    # legacy stage2-specific half-bit scale layout, so they stay off for the
    # generic CDNA4/e8m0 scale contract used by the package/decode kernels.
    COALESCE_SCALES = False
    DIRECT_SCALE_LAYOUT = False
    # Deferred epilogue (run the K-iter MFMAs as one cluster then a single
    # epilogue phase) is ~3.6% faster and bit-exact, so it is always on.
    DEFER_EPILOGUE = True

    # Preserve the standalone launcher's default; the package dispatcher
    # explicitly selects combine mode using the local/global expert range.
    if not do_finalize:
        _use_reduce = True
    elif force_reduce is not None:
        _use_reduce = bool(force_reduce)
    else:
        _use_reduce = token_num >= 512
    _mfma_store_layout = not _use_reduce and a_format == "e4m3"

    # See stage 1: the async-copy path uses raw bytes in LDS and the scaled
    # MFMA interprets them as E4M3 according to ``A_FORMAT``.
    kernel_inter = inter_2d.view(torch.uint8) if a_format == "e4m3" else inter_2d
    stride_am = kernel_inter.stride(0)
    stride_ak = kernel_inter.stride(1)
    stride_be = w2.stride(0)
    stride_bse_e = w2_scale.stride(0)
    stride_bse_n = w2_scale.stride(1)
    stride_se_n_pad = a2_scale.shape[1]
    K_packed_total = I_r_packed_w

    if _use_reduce:
        # Reduce path (large M): GEMM writes per-(token, slot) cells of
        # a scratch tensor with plain stores (race-free, each cell has
        # exactly one writer CTA), then a small reduce kernel sums the
        # topk dim into `out` with fp32 accumulation.
        partials = (
            torch.empty(
                (token_num, topk, N), dtype=torch.bfloat16, device=inter_states.device
            )
            if deferred_out is None
            else deferred_out.view(token_num, topk, N)
        )
        if not do_finalize and initialize_unowned_routes:
            partials.zero_()
        c_ptr = partials
        # M-row index into `partials` is the flattened (token, slot) row;
        # row stride = topk * N // topk = N elements (one slot row).
        c_stride_m = partials.stride(1)
        c_stride_n = partials.stride(2)  # = 1
    else:
        # Atomic path (small M): GEMM atomic_add_pk_bf16's directly into
        # `out`. Caller's `out` must be zero-initialised so the first
        # accumulator lands on a clean slate. We zero it here -- one
        # bf16 fill is cheap relative to skipping the scratch + reduce.
        if not out_initialized:
            out.zero_()
        c_ptr = out
        c_stride_m = out.stride(0)
        c_stride_n = out.stride(1)

    if wide_tile:
        if not (
            _use_reduce
            and a_format == "e2m1"
            and b_layout == B_LAYOUT_GDOT128.value
            and input_sorted
            and BLOCK_M == 64
            and SORT_BLOCK_M in (64, 128)
            and EM % 64 == 0
            and K % 256 == 0
            and K >= 512
            and N % 256 == 0
            and stride_ak == 1
            and c_stride_n == 1
        ):
            raise ValueError(
                "the wide stage-2 tile serves reduce mode over sorted E2M1 rows "
                "with GDOT128 weights, block_m 64 over 64- or 128-row sort "
                "blocks (EM a multiple of 64), K and N multiples of 256 with K at "
                "least 512, and unit column strides; got "
                f"reduce={_use_reduce}, a_format={a_format}, "
                f"b_layout={b_layout}, input_sorted={input_sorted}, "
                f"block_m={BLOCK_M}, sort_block_m={SORT_BLOCK_M}, EM={EM}, "
                f"K={K}, N={N}, "
                f"strides ({stride_ak}, {c_stride_n})"
            )
        gluon_mxfp4_moe_stage2_e2m1_wide_gfx950[(triton.cdiv(EM, 64) * (N // 256),)](
            kernel_inter,
            w2,
            c_ptr,
            a2_scale,
            w2_scale,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids_ptr,
            sorted_weights,
            EM,
            token_num,
            topk,
            stride_am,
            stride_be,
            c_stride_m,
            stride_bse_e,
            stride_bse_n,
            stride_se_n_pad,
            K=K,
            N=N,
            SORT_BLOCK_M=SORT_BLOCK_M,
            APPLY_ROUTED_WEIGHT=do_finalize,
            NUM_XCDS=_NUM_XCDS,
            num_warps=4,
        )
    else:
        # Step 5: GEMM. Writes either to `partials` (reduce mode) or directly
        # to `out` (atomic mode), selected by ``USE_REDUCE``.
        gluon_mxfp4_moe_stage2_1x2_kernel[grid](
            kernel_inter,
            w2,
            c_ptr,
            a2_scale,
            w2_scale,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids_ptr,
            sorted_weights,
            N,
            K,
            EM,
            token_num,
            topk,
            stride_am,
            stride_ak,
            stride_be,
            c_stride_m,
            c_stride_n,
            stride_bse_e,
            stride_bse_n,
            stride_se_n_pad,
            K_PACKED_TOTAL=K_packed_total,
            N_PHYS=N,
            BLOCK_M=BLOCK_M,
            SORT_BLOCK_M=SORT_BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_WARPS=NUM_WARPS,
            B_LAYOUT=int(b_layout),
            USE_REDUCE=_use_reduce,
            MFMA_STORE_LAYOUT=_mfma_store_layout,
            PERSISTENT=PERSISTENT,
            COALESCE_SCALES=COALESCE_SCALES,
            DIRECT_SCALE_LAYOUT=DIRECT_SCALE_LAYOUT,
            DEFER_EPILOGUE=DEFER_EPILOGUE,
            APPLY_ROUTED_WEIGHT=do_finalize,
            INPUT_SORTED=bool(input_sorted),
            A_FORMAT=a_format,
            NUM_XCDS=_NUM_XCDS if _use_reduce else 1,
            num_warps=NUM_WARPS,
            # Each tile sits just above a register occupancy step, which only
            # one scheduler meets. The default scheduler grows the 64-row
            # tile (Kimi K3 prefill) past 168 VGPRs, to two waves per SIMD,
            # where iterative-ilp keeps three. For the 128-row tile (DeepSeek
            # V4.1 Flash prefill) iterative-ilp needs 264 registers, one wave,
            # where the default scheduler fits 256 for two. Neither spills any
            # variant, unlike forcing the occupancy with waves_per_eu.
            llvm_fn_attrs=(
                "" if BLOCK_M == 128 else "amdgpu-sched-strategy=iterative-ilp"
            ),
        )

    if _use_reduce and do_finalize:
        # Step 6: reduce. Sum partials[token, :, n] over the topk dim
        # (fp32 accumulate, bf16 output) into `out`. Tile (1, 256),
        # 1 wave/CTA.
        BLOCK_M_R = 1
        BLOCK_N_R = 256
        NUM_WARPS_R = 1
        rgrid = (triton.cdiv(token_num, BLOCK_M_R) * triton.cdiv(N, BLOCK_N_R),)
        gluon_mxfp4_moe_stage2_reduce_kernel[rgrid](
            partials,
            out,
            token_num,
            N,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M_R,
            BLOCK_N=BLOCK_N_R,
            TOP_K=topk,
            MASK_INVALID_ROUTES=False,
            num_warps=NUM_WARPS_R,
        )
    if not do_finalize:
        return partials.view(token_num * topk, N)
    return out
