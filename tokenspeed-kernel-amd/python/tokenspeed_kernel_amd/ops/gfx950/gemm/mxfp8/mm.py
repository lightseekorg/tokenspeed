# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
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

"""Large-prefill MXFP8 GEMM for gfx950.

This is adapted from the ROCm/gfx950-gluon-tutorials 8-wave ``inter_wave/a8w8``
and ``inter_wave/a4w4/v0_sliceMN`` kernels. Eight waves form two phase-shifted
waves per SIMD: one issues scaled MFMAs while the other advances LDS reads and
asynchronous global-to-LDS copies. The value and row-major E8M0 scale tiles use
separately allocated LDS storage. B scales combine both N quadrants and two K
steps per async copy. Strided scale views retain a direct-load fallback.

The kernel computes ``A @ B.T`` for E4M3 values with one uint8 E8M0 scale per
32 values and FP32 accumulation. Ragged M and N shift their last tile back
inside the matrix, a K tail shifts the K walk so only the prologue tiles are
masked, and under-filled long-K launches split K with an FP32 partial reduce.
See the ops README for the contract and routing.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from tokenspeed_kernel_amd._scratch import growing_stream_scratch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
    gluon_mm_fp8_blockscale_decode_num_counters_gfx950,
    gluon_mm_fp8_blockscale_decode_quantizes_gfx950,
    launch_gluon_mm_fp8_blockscale_decode_gfx950,
    prefers_gluon_mm_fp8_blockscale_decode_gfx950,
    warm_gluon_mm_fp8_blockscale_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_midm import (
    gluon_mm_fp8_blockscale_midm_num_counters_gfx950,
    launch_gluon_mm_fp8_blockscale_midm_gfx950,
    prefers_gluon_mm_fp8_blockscale_midm_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    DECODE_M_BUCKETS,
    _choose_config,
    _choose_preshuffled_config,
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
    supports_gluon_mm_mxfp8_decode_gfx950,
)

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

MXFP8_BLOCK_M = 256
MXFP8_BLOCK_N = 256
MXFP8_BLOCK_K = 128
MXFP8_SCALE_GROUP = 32
MXFP8_NUM_WARPS = 8
MXFP8_WAVES_PER_EU = 2
MXFP8_WARPS_M = 2
MXFP8_WARPS_N = 4
MXFP8_NUM_XCDS = 8
MXFP8_GROUP_SIZE_M = 4
MXFP8_N_ALIGN = 16
# Scale staging: direct register loads, dword async copies alongside the
# values, or a one-time preload of the whole (short) K walk into LDS.
MXFP8_SCALES_DIRECT = gl.constexpr(0)
MXFP8_SCALES_ASYNC = gl.constexpr(1)
MXFP8_SCALES_PRELOAD = gl.constexpr(2)
MXFP8_PRELOAD_TILES = 8
MXFP8_NUM_CUS = 256
MXFP8_MIN_SPLIT_PAIRS = 2
MXFP8_MAX_SPLITS = 8
# Split-K cost model (microseconds), measured on MI355X: one 256x256x128 tile
# step of a workgroup, the FP32 partial write plus reduce read per byte, and
# the reduce launch.
MXFP8_TILE_US = 1.3
MXFP8_PARTIAL_US_PER_BYTE = 1 / 1.6e6
MXFP8_REDUCE_US = 5.0
MXFP8_REDUCE_BLOCK_M = 16
MXFP8_REDUCE_BLOCK_N = 256
MXFP8_K_UNROLL = 2 * MXFP8_BLOCK_K

_SUPPORTED_OUTPUT_DTYPES = {torch.float16, torch.bfloat16}


def _mxfp8_launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    if args["CHANNEL_SCALES"]:
        scale_values = 4 * (m + n)
    elif args["FP32_SCALES"]:
        scale_values = 4 * (m + triton.cdiv(n, 128)) * triton.cdiv(k, 128)
    else:
        scale_values = (m + n) * (k // MXFP8_SCALE_GROUP)
    return {
        "name": kernel.name,
        "flops8": 2 * m * n * k,
        # Split-K writes one FP32 partial copy of the output per split.
        "bytes": m * k
        + n * k
        + scale_values
        + m * n * args["SPLITS"] * args["c_ptr"].element_size(),
    }


@tl.core.extern
def _pipeline_stage(label, pipelined, priority, _semantic=None):
    """``gl.amd.warp_pipeline_stage(label, priority=priority)`` when the
    compile-time ``pipelined`` holds, else a plain block with no stage border."""
    return gl.amd.warp_pipeline_stage(
        label,
        priority=priority,
        _semantic=_semantic if tl.core._unwrap_if_constexpr(pipelined) else None,
    )


@gluon.jit
def _mxfp8_get_pids(
    pid,
    M,
    N,
    BM: gl.constexpr,
    BN: gl.constexpr,
    GRID_MN,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
    """Distribute adjacent grouped tiles across gfx950's eight XCDs."""
    num_pid_m = gl.cdiv(M, BM)
    num_pid_n = gl.cdiv(N, BN)

    if NUM_XCDS != 1:
        pids_per_xcd = gl.cdiv(GRID_MN, NUM_XCDS)
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = (
                tall_xcds * pids_per_xcd
                + (xcd - tall_xcds) * (pids_per_xcd - 1)
                + local_pid
            )

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@gluon.jit
def _load_scale_pair(
    smem_scale,
    combined_layout: gl.constexpr,
    half_layout: gl.constexpr,
    half_rows: gl.constexpr,
    scale_groups: gl.constexpr,
):
    """Load two K tiles of B scales and split their N and K halves."""
    combined = smem_scale.load(combined_layout)
    left_pair, right_pair = gl.split(
        gl.permute(combined.reshape([2, half_rows, 2 * scale_groups]), [1, 2, 0])
    )
    left, left_next = gl.split(
        gl.permute(left_pair.reshape([half_rows, 2, scale_groups]), [0, 2, 1])
    )
    right, right_next = gl.split(
        gl.permute(right_pair.reshape([half_rows, 2, scale_groups]), [0, 2, 1])
    )
    return (
        gl.convert_layout(left, half_layout),
        gl.convert_layout(right, half_layout),
        gl.convert_layout(left_next, half_layout),
        gl.convert_layout(right_next, half_layout),
    )


@gluon.jit
def _copy_k_tile(
    dest,
    base,
    offsets,
    offs_k,
    K_AXIS: gl.constexpr,
    k_start,
    shift,
    EVEN_K: gl.constexpr,
    K: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    FULL_K_TILES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
):
    """Copy one value tile, zero-filling elements below the shifted K origin."""
    if FP32_SCALES and not ALIGNED_VALUES:
        in_k = (offs_k + k_start >= shift) & (offs_k + k_start - shift < K)
        mask = in_k[:, None] if K_AXIS == 0 else in_k[None, :]
        dest.store(cdna4.buffer_load(base, offsets, mask=mask, other=0.0))
    elif EVEN_K and (not FP32_SCALES or FULL_K_TILES):
        async_copy.buffer_load_to_shared(dest, base, offsets)
    else:
        in_k = offs_k + k_start >= shift
        if FP32_SCALES:
            in_k = in_k & (offs_k + k_start - shift < K)
        if K_AXIS == 0:
            mask = in_k[:, None]
        else:
            mask = in_k[None, :]
        async_copy.buffer_load_to_shared(dest, base, offsets, mask=mask)


@gluon.jit
def _load_scales(
    base,
    offsets,
    offs_k,
    k_group,
    shift_groups,
    EVEN_K: gl.constexpr,
    CHANNEL_SCALES: gl.constexpr,
):
    """Directly load a scale fragment, using 2^0 below the shifted K origin.

    The matching values are zero-filled; the fill only keeps a stray E8M0 NaN
    (0xFF) from turning those zero products into NaN. With ``CHANNEL_SCALES``
    the K loop has no scales: constant zero operands make the compiler emit
    the unscaled FP8 MFMA, and the epilogue applies the row and column scales.
    """
    if CHANNEL_SCALES:
        return gl.full(offsets.shape, 0, gl.uint8, offsets.type.layout)
    elif EVEN_K:
        return gl.load(base + offsets)
    elif base.dtype.element_ty == gl.float32:
        # One exact K128 scale per accumulator row/column, already in its
        # broadcast layout. The first shifted tile may be entirely padding.
        return gl.load(base + offsets, mask=k_group >= shift_groups, other=1)
    else:
        mask = (offs_k + k_group >= shift_groups)[None, :]
        return gl.load(
            base + offsets,
            mask=mask,
            other=1 if base.dtype.element_ty == gl.float32 else 127,
        )


@gluon.jit
def _load_weight_scales(
    table,
    base,
    offsets,
    offs_k,
    k_group,
    shift_groups,
    EVEN_K: gl.constexpr,
    CHANNEL_SCALES: gl.constexpr,
):
    """Read exact K128 coefficients from a bounded table or the original path."""
    if table is not None:
        singleton: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
        # The existing walk counts K32 groups, while FP32 coefficients use K128.
        index = gl.full([1], k_group // 4, gl.int32, singleton)
        return gl.sum(table.gather(index, 0), 0)
    return _load_scales(
        base, offsets, offs_k, k_group, shift_groups, EVEN_K, CHANNEL_SCALES
    )


@gluon.jit
def _mfma_with_scales(a, a_scales, b, b_scales, acc, layout: gl.constexpr):
    """Apply arbitrary K128 scales after the unscaled FP8 partial.

    In 256-row tiles a weight scale shared by the whole quadrant
    (``b_scales.numel == 1``) is first multiplied into the per-row activation
    scales, so each output takes one FMA instead of a multiply and an FMA
    (measured faster there); see the ops README for how this differs from
    applying the two scales in turn, which smaller tiles keep.
    """
    if a_scales.dtype == gl.float32:
        if acc.shape[0] >= 128:
            # Register-only half-quadrants reduce the unscaled producer size;
            # the complete output and the operand reuse remain unchanged.
            HALF_M: gl.constexpr = acc.shape[0] // 2
            acc_top = gl.amd.slice(acc, [HALF_M, acc.shape[1]], [0, 0])
            acc_bot = gl.amd.slice(acc, [HALF_M, acc.shape[1]], [HALF_M, 0])
            for half in gl.static_range(2):
                if half == 0:
                    a_half = gl.amd.slice(a, [HALF_M, a.shape[1]], [0, 0])
                    scale_half = gl.amd.slice(a_scales, [HALF_M], [0])
                    partial = cdna4.mfma_scaled(
                        a_half,
                        None,
                        "e4m3",
                        b,
                        None,
                        "e4m3",
                        gl.zeros(acc_top.shape, gl.float32, layout),
                    )
                    if b_scales.numel == 1:
                        acc_top = gl.fma(
                            partial, (scale_half * b_scales)[:, None], acc_top
                        )
                    else:
                        acc_top = gl.fma(
                            partial * scale_half[:, None], b_scales[None, :], acc_top
                        )
                else:
                    a_half = gl.amd.slice(a, [HALF_M, a.shape[1]], [HALF_M, 0])
                    scale_half = gl.amd.slice(a_scales, [HALF_M], [HALF_M])
                    partial = cdna4.mfma_scaled(
                        a_half,
                        None,
                        "e4m3",
                        b,
                        None,
                        "e4m3",
                        gl.zeros(acc_bot.shape, gl.float32, layout),
                    )
                    if b_scales.numel == 1:
                        acc_bot = gl.fma(
                            partial, (scale_half * b_scales)[:, None], acc_bot
                        )
                    else:
                        acc_bot = gl.fma(
                            partial * scale_half[:, None], b_scales[None, :], acc_bot
                        )
            joined = gl.join(acc_top, acc_bot).permute(2, 0, 1)
            return gl.convert_layout(
                joined.reshape(acc.shape), layout, assert_trivial=True
            )
        partial = cdna4.mfma_scaled(
            a,
            None,
            "e4m3",
            b,
            None,
            "e4m3",
            gl.zeros(acc.shape, gl.float32, layout),
        )
        if b_scales.numel == 1:
            return gl.fma(partial * a_scales[:, None], b_scales, acc)
        else:
            return gl.fma(partial * a_scales[:, None], b_scales[None, :], acc)
    else:
        return cdna4.mfma_scaled(a, a_scales, "e4m3", b, b_scales, "e4m3", acc)


@gluon.jit
def _store_fp32_quadrant(
    acc,
    base,
    offsets,
    row_indices,
    col_indices,
    m_rem,
    n_rem,
    ROW_HALF: gl.constexpr,
    COL_HALF: gl.constexpr,
    SMALL_M: gl.constexpr,
    SMALL_N: gl.constexpr,
    owned_row_lower,
    owned_col_lower,
):
    # Shifted edge tiles compute overlaps, but only their logical tile writes.
    mask = (row_indices[:, None] + ROW_HALF >= owned_row_lower) & (
        col_indices[None, :] + COL_HALF >= owned_col_lower
    )
    if SMALL_M or SMALL_N:
        mask = (
            mask
            & (row_indices[:, None] + ROW_HALF < m_rem)
            & (col_indices[None, :] + COL_HALF < n_rem)
        )
    cdna4.buffer_store(acc.to(base.dtype.element_ty), base, offsets, mask=mask)


@gluon.jit
def _scale_tile(
    ring, ring_index, full, tile, layout: gl.constexpr, SCALE_MODE: gl.constexpr
):
    """Read one K tile of scales from the async ring or the preloaded K walk."""
    if SCALE_MODE == MXFP8_SCALES_PRELOAD:
        return full.index(tile).load(layout)
    else:
        return ring.index(ring_index).load(layout)


@gluon.jit
def _scale_pair_buffer(ring, full, pair, SCALE_MODE: gl.constexpr):
    """Return the LDS tile holding two K tiles of B scales."""
    if SCALE_MODE == MXFP8_SCALES_PRELOAD:
        return full.index(pair)
    else:
        return ring


@gluon.jit
def _preload_scales(
    dest,
    base,
    row_start,
    row_last,
    stride_row,
    stride_k,
    groups,
    shift_groups,
    TILES: gl.constexpr,
    ROWS: gl.constexpr,
    TILE_GROUPS: gl.constexpr,
    layout: gl.constexpr,
):
    """Stage the scales of a whole shifted K walk as ``TILES x [ROWS, TILE_GROUPS]``.

    Rows are clamped to ``row_last``; groups outside ``[0, groups)`` of the
    unshifted K range read 2^0 and meet zero-filled values.
    """
    offs_r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    offs_g = gl.arange(0, TILE_GROUPS, gl.SliceLayout(0, layout))
    rows = gl.minimum(offs_r + row_start, row_last)
    for t in gl.static_range(TILES):
        group = offs_g + (t * TILE_GROUPS - shift_groups)
        offsets = rows[:, None] * stride_row + group[None, :] * stride_k
        mask = ((group >= 0) & (group < groups))[None, :]
        dest.index(t).store(gl.load(base + offsets, mask=mask, other=127))


# Row-count-derived scalars skip Triton's divisibility specialization so every
# batch shares one binary per scale/output class. The split stride stays
# specialized: it is 0 or M * N with N % 16 == 0, and its alignment keeps the
# output stores vectorized.
@cached_launch
@gluon.jit(
    launch_metadata=_mxfp8_launch_metadata,
    do_not_specialize=("M", "GRID_MN", "SPLITS"),
)
def gluon_mm_mxfp8_gfx950(
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    # Follows M (the token count); runtime so every batch shape shares one binary.
    GRID_MN,
    # Split-K partitions; follows M through the tile count, so it is runtime.
    SPLITS,
    stride_cs,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    SCALE_MODE: gl.constexpr,
    PRELOAD_TILES: gl.constexpr,
    EVEN_K: gl.constexpr,
    SMALL_M: gl.constexpr,
    SMALL_N: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    FULL_K_TILES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    UNIFORM_FP32_B_SCALE: gl.constexpr,
    FP32_B_PRELOAD_GROUPS: gl.constexpr,
    # Per-token x per-channel FP8: FP32 a_scales [M] and b_scales [N] apply to
    # the FP32 accumulator in the epilogue; the K loop runs unscaled MFMAs.
    CHANNEL_SCALES: gl.constexpr,
    # E8M0 weight scales in the shuffle_mxfp8_weight_scales order.
    SHUFFLED_B_SCALES: gl.constexpr,
):
    """Four/eight-wave, double-buffered E4M3xE4M3 scaled-MFMA GEMM."""
    gl.static_assert(
        not CHANNEL_SCALES or (not FP32_SCALES and SCALE_MODE == MXFP8_SCALES_DIRECT),
        "channel scales use the native-scale walk without scale staging",
    )
    gl.static_assert(
        not SHUFFLED_B_SCALES or (SCALE_MODE == MXFP8_SCALES_ASYNC and not FP32_SCALES),
        "shuffled weight scales use the native async walk",
    )
    SMALL_PIPELINE: gl.constexpr = FP32_SCALES and BLOCK_M == 64 and BLOCK_N == 64
    # With FP32 scales only the 256x256 tile warp-pipelines its K loop, in the
    # snake quadrant order that keeps it within its registers (see the loop).
    # Unaligned values, which copy through registers, spill regardless and
    # measured faster without it. The 128x128 tile instead fences instruction
    # scheduling between stages, which keeps each stage's MFMAs between its own
    # barriers. Each choice is measured per tile; the 64x64 tile is fastest
    # with none.
    FP32_WARP_PIPELINE: gl.constexpr = (
        FP32_SCALES and BLOCK_M == 256 and BLOCK_N == 256 and ALIGNED_VALUES
    )
    FP32_SNAKE: gl.constexpr = FP32_WARP_PIPELINE
    FP32_STAGE_FENCE: gl.constexpr = FP32_SCALES and BLOCK_M == 128 and BLOCK_N == 128
    WAVES: gl.constexpr = WARPS_M * WARPS_N
    SCALE_GROUP: gl.constexpr = 32
    ASYNC_SCALES: gl.constexpr = SCALE_MODE == MXFP8_SCALES_ASYNC
    PRELOAD_SCALES: gl.constexpr = SCALE_MODE == MXFP8_SCALES_PRELOAD
    LDS_SCALES: gl.constexpr = ASYNC_SCALES or PRELOAD_SCALES
    # FP32 activation scales are dwords even with arbitrary row strides.
    # Shifted K walks retain the existing direct-load fallback.
    # Direct-to-LDS lowering rejects this 32-row shared-scale encoding.
    # Reuse the exact direct scale loads already used by shifted K partitions.
    FP32_A_STAGING: gl.constexpr = (
        FP32_SCALES
        and ALIGNED_VALUES
        and EVEN_K
        and FULL_K_TILES
        and not SMALL_PIPELINE
    )
    ASYNC_A_SCALES: gl.constexpr = ASYNC_SCALES or FP32_A_STAGING
    A_LDS_SCALES: gl.constexpr = LDS_SCALES or FP32_A_STAGING
    FP32_B_PRELOAD: gl.constexpr = (
        FP32_SCALES
        and ALIGNED_VALUES
        and UNIFORM_FP32_B_SCALE
        and EVEN_K
        and FULL_K_TILES
        and FP32_B_PRELOAD_GROUPS != 0
    )
    # Split-major launch order: every split covers all output tiles.
    pid = gl.program_id(axis=0)
    split = pid // GRID_MN
    pid_m, pid_n = _mxfp8_get_pids(
        pid - split * GRID_MN, M, N, BLOCK_M, BLOCK_N, GRID_MN, NUM_XCDS, GROUP_SIZE_M
    )

    # Every active value-loading lane transfers 16 aligned bytes. Promoting one
    # register basis to a warp basis expands the tutorial's four-wave layout to
    # eight waves without changing the physical transaction geometry.
    gload_a: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8]]
        + ([[16, 0]] if BLOCK_M == 256 else []),
        lane_bases=[
            [0, 16],
            [0, 32],
            [0, 64],
            [1, 0],
            [8, 0] if SMALL_PIPELINE else [32, 0],
            [64, 0] if BLOCK_M == 256 else [16, 0],
        ],
        warp_bases=[[2, 0], [4, 0]] + ([] if SMALL_PIPELINE else [[8, 0]]),
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_K],
    )
    gload_b: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0]]
        + ([[0, 8]] if BLOCK_N == 256 else []),
        lane_bases=[
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 16],
            [0, 4] if SMALL_PIPELINE else [0, 32],
            [0, 64] if BLOCK_N == 256 else [0, 8],
        ],
        warp_bases=[[0, 1], [0, 2]] + ([] if SMALL_PIPELINE else [[0, 4]]),
        block_bases=[],
        shape=[BLOCK_K, BLOCK_N // 2],
    )

    # Direct-to-LDS loads on gfx950 have a 32-bit minimum transaction width.
    # A scales are row-major, so each active lane owns the four adjacent
    # K-group bytes in one row. Only two waves are needed for a [128, 4] tile;
    # redundant waves are predicated by the lowering.
    gload_scale: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [WAVES, 1], [1, 0])
    # Pairing two K steps makes all eight scale bytes for one row contiguous.
    # Adjacent lane pairs own the two four-byte K halves of one row, so each
    # wave's 32 rows form one contiguous 256-byte LDS destination run.
    gload_scale_pair: gl.constexpr = gl.BlockedLayout(
        [1, 4], [32, 2], [WAVES, 1], [1, 0]
    )

    # Padding breaks the stride aliases that otherwise make MFMA operand LDS
    # reads collide. The layouts are independent of the number of waves.
    shared_a: gl.constexpr = gl.PaddedSharedLayout(
        [[1024, 16]],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [1, 0],
            [8, 0] if SMALL_PIPELINE else [32, 0],
        ]
        + ([[64, 0]] if BLOCK_M == 256 else [[16, 0]])
        + [
            [2, 0],
            [4, 0],
        ]
        + ([] if SMALL_PIPELINE else [[8, 0]])
        + ([[16, 0]] if BLOCK_M == 256 else []),
        [],
        [BLOCK_M // 2, BLOCK_K],
    )
    shared_b: gl.constexpr = gl.PaddedSharedLayout(
        [[1024, 16]],
        [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 16],
            [0, 4] if SMALL_PIPELINE else [0, 32],
        ]
        + ([[0, 64]] if BLOCK_N == 256 else [[0, 8]])
        + [
            [0, 1],
            [0, 2],
        ]
        + ([] if SMALL_PIPELINE else [[0, 4]])
        + ([[0, 8]] if BLOCK_N == 256 else []),
        [],
        [BLOCK_K, BLOCK_N // 2],
    )
    shared_scale: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128] if FP32_SCALES else [32, 32, 64],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32 if FP32_SCALES else 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32 if FP32_SCALES else 16)
    scale_a: gl.constexpr = cdna4.get_mfma_scale_layout(
        dot_a, [BLOCK_M // 2, BLOCK_K // SCALE_GROUP]
    )
    a_scale_read_layout: gl.constexpr = (
        gl.SliceLayout(1, mfma) if FP32_SCALES else scale_a
    )
    scale_b: gl.constexpr = cdna4.get_mfma_scale_layout(
        dot_b, [BLOCK_N // 2, BLOCK_K // SCALE_GROUP]
    )
    scale_b_combined: gl.constexpr = cdna4.get_mfma_scale_layout(
        dot_b, [BLOCK_N, 2 * BLOCK_K // SCALE_GROUP]
    )

    buffers: gl.constexpr = 2
    smem_a_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, BLOCK_M // 2, BLOCK_K], shared_a
    )
    smem_a_bot = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, BLOCK_M // 2, BLOCK_K], shared_a
    )
    smem_b_left = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [buffers, BLOCK_K, BLOCK_N // 2], shared_b
    )
    smem_b_right = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [buffers, BLOCK_K, BLOCK_N // 2], shared_b
    )
    if FP32_B_PRELOAD:
        weight_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
        weight_table_left = gl.allocate_shared_memory(
            gl.float32, [FP32_B_PRELOAD_GROUPS], weight_shared
        )
        weight_table_right = gl.allocate_shared_memory(
            gl.float32, [FP32_B_PRELOAD_GROUPS], weight_shared
        )
    else:
        weight_table_left = None
        weight_table_right = None
    if PRELOAD_SCALES:
        smem_as_top_all = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty,
            [PRELOAD_TILES, BLOCK_M // 2, BLOCK_K // SCALE_GROUP],
            shared_scale,
        )
        smem_as_bot_all = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty,
            [PRELOAD_TILES, BLOCK_M // 2, BLOCK_K // SCALE_GROUP],
            shared_scale,
        )
        smem_bs_all = gl.allocate_shared_memory(
            b_scales_ptr.dtype.element_ty,
            [PRELOAD_TILES // 2, BLOCK_N, 2 * BLOCK_K // SCALE_GROUP],
            shared_scale,
        )
        # The ring buffers are unused; alias them to keep one code path.
        smem_as_top = smem_as_top_all
        smem_as_bot = smem_as_bot_all
        smem_bs = smem_bs_all
    else:
        a_scale_shape: gl.constexpr = (
            [buffers, BLOCK_M // 2]
            if FP32_A_STAGING
            else [buffers, BLOCK_M // 2, BLOCK_K // SCALE_GROUP]
        )
        a_scale_shared: gl.constexpr = (
            gl.SwizzledSharedLayout(1, 1, 1, order=[0])
            if FP32_A_STAGING
            else shared_scale
        )
        smem_as_top = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty, a_scale_shape, a_scale_shared
        )
        smem_as_bot = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty, a_scale_shape, a_scale_shared
        )
        smem_bs = gl.allocate_shared_memory(
            b_scales_ptr.dtype.element_ty,
            [BLOCK_N, 2 * BLOCK_K // SCALE_GROUP],
            shared_scale,
        )
        smem_as_top_all = smem_as_top
        smem_as_bot_all = smem_as_bot
        smem_bs_all = smem_bs
    smem_bs_read = smem_bs
    if SHUFFLED_B_SCALES:
        gl.static_assert(
            BLOCK_N == 256 and 2 * BLOCK_K // SCALE_GROUP == 8,
            "the shuffled-scale LDS view hardcodes the 256x8 native scale tile",
        )
        # Each row stores a K-tile pair's eight scales as [t0g0, t0g2, t1g0,
        # t1g2, t0g1, t0g3, t1g1, t1g3]: a lane's MFMA scale bytes of one row
        # are one dword. This view reads the logical [BLOCK_N, 8] tile.
        shuffled_b: gl.constexpr = gl.SharedLinearLayout(
            [[0, 2], [0, 4], [0, 1], [1, 0], [2, 0], [4, 0], [8, 0]]
            + [[16, 0], [32, 0], [64, 0], [128, 0]]
        )
        smem_bs_read = smem_bs.reinterpret(
            b_scales_ptr.dtype.element_ty,
            [BLOCK_N, 2 * BLOCK_K // SCALE_GROUP],
            shuffled_b,
        )

    # A ragged last tile is shifted back to end at row M (column N), so it
    # overlaps its neighbor and both write identical values; the hot loop and
    # store need no masks and no extra VGPRs. Below one tile, SMALL_M/SMALL_N
    # instead clamp each half's load rows to the last valid row and mask the
    # store. A K that is not a multiple of two K tiles shifts the K walk down by
    # `shift` elements, so only the two prologue tiles see a K boundary.
    if SMALL_M:
        m_start = 0
    else:
        m_start = gl.minimum(pid_m * BLOCK_M, M - BLOCK_M)
    if SMALL_N:
        n_start = 0
    else:
        n_start = gl.minimum(pid_n * BLOCK_N, N - BLOCK_N)
    m_rem = M - m_start
    n_rem = N - n_start
    # Each split walks a contiguous run of K-tile pairs.
    k_pairs = gl.cdiv(K, 2 * BLOCK_K)
    pair_lo = split * k_pairs // SPLITS
    pair_hi = (split + 1) * k_pairs // SPLITS
    iterations = 2 * (pair_hi - pair_lo)
    k_tile0 = 2 * pair_lo
    if EVEN_K:
        # Keeps the base pointers' alignment provable for dword scale copies.
        shift = 0
    else:
        shift = 2 * k_pairs * BLOCK_K - (
            gl.cdiv(K, BLOCK_K) * BLOCK_K if FP32_SCALES else K
        )
    shift_groups = shift // SCALE_GROUP

    offs_am = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gload_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gload_a))
    offs_as_k = gl.arange(0, BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, scale_a))
    offs_scale_m = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, scale_a))
    if FP32_SCALES:
        offs_scale_m = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, mfma))
    offs_copy_scale_k = gl.arange(
        0, BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, gload_scale)
    )
    offs_copy_scale_row = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gload_scale))
    if SMALL_M:
        a_rows_top = gl.minimum(offs_am, m_rem - 1)
        a_rows_bot = gl.minimum(offs_am + BLOCK_M // 2, m_rem - 1)
        as_rows_top = gl.minimum(offs_scale_m, m_rem - 1)
        as_rows_bot = gl.minimum(offs_scale_m + BLOCK_M // 2, m_rem - 1)
        as_copy_rows_top = gl.minimum(offs_copy_scale_row, m_rem - 1)
        as_copy_rows_bot = gl.minimum(offs_copy_scale_row + BLOCK_M // 2, m_rem - 1)
        a_bot_delta = 0
        as_bot_delta = 0
    else:
        a_rows_top = offs_am
        a_rows_bot = offs_am
        as_rows_top = offs_scale_m
        as_rows_bot = offs_scale_m
        as_copy_rows_top = offs_copy_scale_row
        as_copy_rows_bot = offs_copy_scale_row
        a_bot_delta = (BLOCK_M // 2) * stride_am
        as_bot_delta = (BLOCK_M // 2) * stride_asm
    a_off_top = a_rows_top[:, None] * stride_am + offs_ak[None, :] * stride_ak
    a_off_bot = a_rows_bot[:, None] * stride_am + offs_ak[None, :] * stride_ak
    a_base = a_ptr + m_start * stride_am + (k_tile0 * BLOCK_K - shift) * stride_ak
    if FP32_SCALES:
        as_off_top = as_rows_top * stride_asm
        as_off_bot = as_rows_bot * stride_asm
    else:
        as_off_top = as_rows_top[:, None] * stride_asm + offs_as_k[None, :] * stride_ask
        as_off_bot = as_rows_bot[:, None] * stride_asm + offs_as_k[None, :] * stride_ask
    as_row_start = m_start * stride_asm
    if ASYNC_SCALES:
        # The launcher checks dword-aligned scale rows for this path.
        as_row_start = gl.multiple_of(as_row_start, 4)
    as_base = (
        a_scales_ptr
        + as_row_start
        + (
            (k_tile0 * (BLOCK_K // SCALE_GROUP) - shift_groups) // 4
            if FP32_SCALES
            else k_tile0 * (BLOCK_K // SCALE_GROUP) - shift_groups
        )
        * stride_ask
    )
    as_copy_top = (
        as_copy_rows_top[:, None] * stride_asm + offs_copy_scale_k[None, :] * stride_ask
    )
    as_copy_top = gl.multiple_of(as_copy_top, [1, 4])
    as_copy_bot = (
        as_copy_rows_bot[:, None] * stride_asm + offs_copy_scale_k[None, :] * stride_ask
    )
    as_copy_bot = gl.multiple_of(as_copy_bot, [1, 4])

    if FP32_A_STAGING:
        a_scale_copy: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
        copy_rows = gl.arange(0, BLOCK_M // 2, a_scale_copy)
        as_copy_top = (
            gl.minimum(copy_rows, m_rem - 1) if SMALL_M else copy_rows
        ) * stride_asm
        as_copy_bot = (
            gl.minimum(copy_rows + BLOCK_M // 2, m_rem - 1) if SMALL_M else copy_rows
        ) * stride_asm

    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gload_b))
    offs_bn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gload_b))
    offs_bs_k = gl.arange(0, BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, scale_b))
    offs_scale_n = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, scale_b))
    if FP32_SCALES:
        offs_scale_n = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, mfma))
    offs_copy_scale_pair_k = gl.arange(
        0, 2 * BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, gload_scale_pair)
    )
    offs_copy_scale_pair_row = gl.arange(
        0, BLOCK_N, gl.SliceLayout(1, gload_scale_pair)
    )
    if SMALL_N:
        b_cols_left = gl.minimum(offs_bn, n_rem - 1)
        b_cols_right = gl.minimum(offs_bn + BLOCK_N // 2, n_rem - 1)
        bs_rows_left = gl.minimum(offs_scale_n, n_rem - 1)
        bs_rows_right = gl.minimum(offs_scale_n + BLOCK_N // 2, n_rem - 1)
        bs_pair_rows = gl.minimum(offs_copy_scale_pair_row, n_rem - 1)
        b_right_delta = 0
        bs_right_delta = 0
    else:
        b_cols_left = offs_bn
        b_cols_right = offs_bn
        bs_rows_left = offs_scale_n
        bs_rows_right = offs_scale_n
        bs_pair_rows = offs_copy_scale_pair_row
        b_right_delta = (BLOCK_N // 2) * stride_bn
        bs_right_delta = (BLOCK_N // 2) * stride_bsn
    b_off_left = offs_bk[:, None] * stride_bk + b_cols_left[None, :] * stride_bn
    b_off_right = offs_bk[:, None] * stride_bk + b_cols_right[None, :] * stride_bn
    b_base = b_ptr + n_start * stride_bn + (k_tile0 * BLOCK_K - shift) * stride_bk
    if FP32_SCALES:
        if UNIFORM_FP32_B_SCALE:
            # An aligned half-tile contains exactly one weight-scale block.
            bs_off_left = (n_start // 128) * stride_bsn
            bs_off_right = (
                (n_start + (0 if SMALL_N else BLOCK_N // 2)) // 128
            ) * stride_bsn
        else:
            bs_off_left = ((n_start + bs_rows_left) // 128) * stride_bsn
            bs_off_right = (
                (n_start + bs_rows_right + (0 if SMALL_N else BLOCK_N // 2)) // 128
            ) * stride_bsn
        bs_right_delta = 0
    else:
        bs_off_left = (
            bs_rows_left[:, None] * stride_bsn + offs_bs_k[None, :] * stride_bsk
        )
        bs_off_right = (
            bs_rows_right[:, None] * stride_bsn + offs_bs_k[None, :] * stride_bsk
        )
    bs_row_start = 0 if FP32_SCALES else n_start * stride_bsn
    if ASYNC_SCALES:
        bs_row_start = gl.multiple_of(bs_row_start, 4)
    bs_base = (
        b_scales_ptr
        + bs_row_start
        + (
            (k_tile0 * (BLOCK_K // SCALE_GROUP) - shift_groups) // 4
            if FP32_SCALES
            else k_tile0 * (BLOCK_K // SCALE_GROUP) - shift_groups
        )
        * stride_bsk
    )
    bs_pair_copy_offsets = (
        bs_pair_rows[:, None] * stride_bsn
        + offs_copy_scale_pair_k[None, :] * stride_bsk
    )
    bs_pair_copy_offsets = gl.multiple_of(bs_pair_copy_offsets, [1, 4])
    k_group = k_tile0 * (BLOCK_K // SCALE_GROUP)

    if PRELOAD_SCALES:
        # Scale rows that are not dword aligned cannot use async copies; for a
        # short K walk, stage all of its scales once so the hot loop still
        # reads them from LDS and issues no register loads.
        preload_a: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [2, 4], [1, 0])
        preload_b: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [4, 2], [1, 0])
        k_groups = K // SCALE_GROUP
        as_rows = a_scales_ptr + m_start * stride_asm
        bs_rows = b_scales_ptr + n_start * stride_bsn
        _preload_scales(
            smem_as_top_all,
            as_rows,
            0,
            m_rem - 1,
            stride_asm,
            stride_ask,
            k_groups,
            shift_groups,
            PRELOAD_TILES,
            BLOCK_M // 2,
            BLOCK_K // SCALE_GROUP,
            preload_a,
        )
        _preload_scales(
            smem_as_bot_all,
            as_rows,
            BLOCK_M // 2,
            m_rem - 1,
            stride_asm,
            stride_ask,
            k_groups,
            shift_groups,
            PRELOAD_TILES,
            BLOCK_M // 2,
            BLOCK_K // SCALE_GROUP,
            preload_a,
        )
        _preload_scales(
            smem_bs_all,
            bs_rows,
            0,
            n_rem - 1,
            stride_bsn,
            stride_bsk,
            k_groups,
            shift_groups,
            PRELOAD_TILES // 2,
            BLOCK_N,
            2 * BLOCK_K // SCALE_GROUP,
            preload_b,
        )

    a_next_k = BLOCK_K * stride_ak
    b_next_k = BLOCK_K * stride_bk
    as_next_k = (1 if FP32_SCALES else BLOCK_K // SCALE_GROUP) * stride_ask
    bs_next_k = (1 if FP32_SCALES else BLOCK_K // SCALE_GROUP) * stride_bsk

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)

    if FP32_SCALES:
        gl.static_assert(
            not LDS_SCALES, "FP32 scales load directly or with their value tile"
        )
        # One K tile runs its quadrants tl, tr, bl, br and reads one new
        # operand per stage: B-right, A-bottom, then the next tile's B-left
        # and A-top. Each tile commits B-left, A-top, B-right and A-bottom (the
        # order the walk first reads them) as four groups, and a stage copies
        # the tile two ahead into the buffer read two stages earlier.
        #
        # FP32_SNAKE runs bl and br the other way round (tl, tr, br, bl), so
        # consecutive quadrants share an operand, and reads B-left a second
        # time for bl instead of keeping it live through tr and br: 48 operand
        # VGPRs stay live between stages instead of 64, which the 256x256 tile
        # needs to fit its registers. A stage then copies into the buffer read
        # one stage earlier, so each tile commits A-top, B-right, A-bottom,
        # then B-left. B-left is then four stages from its copy to its first
        # read instead of six, and the stage that first reads it waits for all
        # but the last three groups.
        #
        # Every wait covers what its stage's memory phase reads, also for the
        # warps that run one pipeline stage behind.
        if FP32_B_PRELOAD:
            weight_copy_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
            weight_groups = gl.arange(0, FP32_B_PRELOAD_GROUPS, weight_copy_layout)
        for t in gl.static_range(2):
            if not FP32_SNAKE:
                _copy_k_tile(
                    smem_b_left.index(t),
                    b_base + t * b_next_k,
                    b_off_left,
                    offs_bk,
                    0,
                    k_tile0 * BLOCK_K + t * BLOCK_K,
                    shift,
                    EVEN_K,
                    K,
                    FP32_SCALES,
                    FULL_K_TILES,
                    ALIGNED_VALUES,
                )
                async_copy.commit_group()
            _copy_k_tile(
                smem_a_top.index(t),
                a_base + t * a_next_k,
                a_off_top,
                offs_ak,
                1,
                k_tile0 * BLOCK_K + t * BLOCK_K,
                shift,
                EVEN_K,
                K,
                FP32_SCALES,
                FULL_K_TILES,
                ALIGNED_VALUES,
            )
            if FP32_A_STAGING:
                async_copy.buffer_load_to_shared(
                    smem_as_top.index(t), as_base + t * as_next_k, as_copy_top
                )
            if FP32_B_PRELOAD and t == 0:
                # Each slot is a distinct coefficient. Masked padding is never
                # consumed.
                async_copy.buffer_load_to_shared(
                    weight_table_left,
                    b_scales_ptr,
                    bs_off_left + weight_groups * stride_bsk,
                    mask=weight_groups < K // 128,
                )
                async_copy.buffer_load_to_shared(
                    weight_table_right,
                    b_scales_ptr,
                    bs_off_right + weight_groups * stride_bsk,
                    mask=weight_groups < K // 128,
                )
            async_copy.commit_group()
            _copy_k_tile(
                smem_b_right.index(t),
                b_base + b_right_delta + t * b_next_k,
                b_off_right,
                offs_bk,
                0,
                k_tile0 * BLOCK_K + t * BLOCK_K,
                shift,
                EVEN_K,
                K,
                FP32_SCALES,
                FULL_K_TILES,
                ALIGNED_VALUES,
            )
            async_copy.commit_group()
            _copy_k_tile(
                smem_a_bot.index(t),
                a_base + a_bot_delta + t * a_next_k,
                a_off_bot,
                offs_ak,
                1,
                k_tile0 * BLOCK_K + t * BLOCK_K,
                shift,
                EVEN_K,
                K,
                FP32_SCALES,
                FULL_K_TILES,
                ALIGNED_VALUES,
            )
            if FP32_A_STAGING:
                async_copy.buffer_load_to_shared(
                    smem_as_bot.index(t),
                    as_base + as_bot_delta + t * as_next_k,
                    as_copy_bot,
                )
            async_copy.commit_group()
            if FP32_SNAKE:
                _copy_k_tile(
                    smem_b_left.index(t),
                    b_base + t * b_next_k,
                    b_off_left,
                    offs_bk,
                    0,
                    k_tile0 * BLOCK_K + t * BLOCK_K,
                    shift,
                    EVEN_K,
                    K,
                    FP32_SCALES,
                    FULL_K_TILES,
                    ALIGNED_VALUES,
                )
                async_copy.commit_group()
        a_base += 2 * a_next_k
        b_base += 2 * b_next_k

        # The first tile's A-top and B-left groups.
        async_copy.wait_group(4 if FP32_SNAKE else 6)
        b_left = smem_b_left.index(0).load(dot_b)
        bs_left = _load_weight_scales(
            weight_table_left,
            bs_base,
            bs_off_left,
            offs_bs_k,
            k_group,
            shift_groups,
            EVEN_K,
            CHANNEL_SCALES,
        )
        a_top = smem_a_top.index(0).load(dot_a)
        if FP32_A_STAGING:
            as_top = smem_as_top.index(0).load(a_scale_read_layout)
        else:
            as_top = _load_scales(
                as_base,
                as_off_top,
                offs_as_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        gl.assume(iterations > 3)

        STAGE_WAIT: gl.constexpr = 6 if FP32_SNAKE else 5
        for _ in tl.range(0, iterations - 2, 2):
            for t in gl.static_range(2):
                if FP32_STAGE_FENCE:
                    gl.amd.hint.sched_barrier()
                async_copy.wait_group(STAGE_WAIT)
                with _pipeline_stage("mfma", FP32_WARP_PIPELINE, 0):
                    acc_tl = _mfma_with_scales(
                        a_top, as_top, b_left, bs_left, acc_tl, mfma
                    )
                with _pipeline_stage("mem", FP32_WARP_PIPELINE, 1):
                    b_right = smem_b_right.index(t).load(dot_b)
                    bs_right = _load_weight_scales(
                        weight_table_right,
                        bs_base + bs_right_delta + t * bs_next_k,
                        bs_off_right,
                        offs_bs_k,
                        k_group + 4 * t,
                        shift_groups,
                        EVEN_K,
                        CHANNEL_SCALES,
                    )
                    if FP32_SNAKE:
                        _copy_k_tile(
                            smem_a_top.index(t),
                            a_base + t * a_next_k,
                            a_off_top,
                            offs_ak,
                            1,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                        if FP32_A_STAGING:
                            async_copy.buffer_load_to_shared(
                                smem_as_top.index(t),
                                as_base + (2 + t) * as_next_k,
                                as_copy_top,
                            )
                    else:
                        _copy_k_tile(
                            smem_b_left.index(t),
                            b_base + t * b_next_k,
                            b_off_left,
                            offs_bk,
                            0,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                    async_copy.commit_group()

                if FP32_STAGE_FENCE:
                    gl.amd.hint.sched_barrier()
                async_copy.wait_group(STAGE_WAIT)
                with _pipeline_stage("mfma", FP32_WARP_PIPELINE, 0):
                    acc_tr = _mfma_with_scales(
                        a_top, as_top, b_right, bs_right, acc_tr, mfma
                    )
                with _pipeline_stage("mem", FP32_WARP_PIPELINE, 1):
                    a_bot = smem_a_bot.index(t).load(dot_a)
                    if FP32_A_STAGING:
                        as_bot = smem_as_bot.index(t).load(a_scale_read_layout)
                    else:
                        as_bot = _load_scales(
                            as_base + as_bot_delta + t * as_next_k,
                            as_off_bot,
                            offs_as_k,
                            k_group + 4 * t,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    if FP32_SNAKE:
                        _copy_k_tile(
                            smem_b_right.index(t),
                            b_base + b_right_delta + t * b_next_k,
                            b_off_right,
                            offs_bk,
                            0,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                    else:
                        _copy_k_tile(
                            smem_a_top.index(t),
                            a_base + t * a_next_k,
                            a_off_top,
                            offs_ak,
                            1,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                        if FP32_A_STAGING:
                            async_copy.buffer_load_to_shared(
                                smem_as_top.index(t),
                                as_base + (2 + t) * as_next_k,
                                as_copy_top,
                            )
                    async_copy.commit_group()

                if FP32_STAGE_FENCE:
                    gl.amd.hint.sched_barrier()
                async_copy.wait_group(STAGE_WAIT)
                with _pipeline_stage("mfma", FP32_WARP_PIPELINE, 0):
                    if FP32_SNAKE:
                        acc_br = _mfma_with_scales(
                            a_bot, as_bot, b_right, bs_right, acc_br, mfma
                        )
                    else:
                        acc_bl = _mfma_with_scales(
                            a_bot, as_bot, b_left, bs_left, acc_bl, mfma
                        )
                with _pipeline_stage("mem", FP32_WARP_PIPELINE, 1):
                    if FP32_SNAKE:
                        b_left = smem_b_left.index(t).load(dot_b)
                        _copy_k_tile(
                            smem_a_bot.index(t),
                            a_base + a_bot_delta + t * a_next_k,
                            a_off_bot,
                            offs_ak,
                            1,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                        if FP32_A_STAGING:
                            async_copy.buffer_load_to_shared(
                                smem_as_bot.index(t),
                                as_base + as_bot_delta + (2 + t) * as_next_k,
                                as_copy_bot,
                            )
                    else:
                        b_left = smem_b_left.index(1 - t).load(dot_b)
                        bs_left = _load_weight_scales(
                            weight_table_left,
                            bs_base + (1 + t) * bs_next_k,
                            bs_off_left,
                            offs_bs_k,
                            k_group + 4 * (1 + t),
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                        _copy_k_tile(
                            smem_b_right.index(t),
                            b_base + b_right_delta + t * b_next_k,
                            b_off_right,
                            offs_bk,
                            0,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                    async_copy.commit_group()

                if FP32_STAGE_FENCE:
                    gl.amd.hint.sched_barrier()
                async_copy.wait_group(3 if FP32_SNAKE else STAGE_WAIT)
                with _pipeline_stage("mfma", FP32_WARP_PIPELINE, 0):
                    if FP32_SNAKE:
                        acc_bl = _mfma_with_scales(
                            a_bot, as_bot, b_left, bs_left, acc_bl, mfma
                        )
                    else:
                        acc_br = _mfma_with_scales(
                            a_bot, as_bot, b_right, bs_right, acc_br, mfma
                        )
                with _pipeline_stage("mem", FP32_WARP_PIPELINE, 1):
                    a_top = smem_a_top.index(1 - t).load(dot_a)
                    if FP32_A_STAGING:
                        as_top = smem_as_top.index(1 - t).load(a_scale_read_layout)
                    else:
                        as_top = _load_scales(
                            as_base + (1 + t) * as_next_k,
                            as_off_top,
                            offs_as_k,
                            k_group + 4 * (1 + t),
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    if FP32_SNAKE:
                        b_left = smem_b_left.index(1 - t).load(dot_b)
                        bs_left = _load_weight_scales(
                            weight_table_left,
                            bs_base + (1 + t) * bs_next_k,
                            bs_off_left,
                            offs_bs_k,
                            k_group + 4 * (1 + t),
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                        _copy_k_tile(
                            smem_b_left.index(t),
                            b_base + t * b_next_k,
                            b_off_left,
                            offs_bk,
                            0,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                    else:
                        _copy_k_tile(
                            smem_a_bot.index(t),
                            a_base + a_bot_delta + t * a_next_k,
                            a_off_bot,
                            offs_ak,
                            1,
                            k_group * SCALE_GROUP + (2 + t) * BLOCK_K,
                            shift,
                            True,
                            K,
                            FP32_SCALES,
                            FULL_K_TILES,
                            ALIGNED_VALUES,
                        )
                        if FP32_A_STAGING:
                            async_copy.buffer_load_to_shared(
                                smem_as_bot.index(t),
                                as_base + as_bot_delta + (2 + t) * as_next_k,
                                as_copy_bot,
                            )
                    async_copy.commit_group()
                    if t == 1:
                        a_base += 2 * a_next_k
                        b_base += 2 * b_next_k
                        as_base += 2 * as_next_k
                        bs_base += 2 * bs_next_k
                        k_group += 2 * (BLOCK_K // SCALE_GROUP)
    else:
        # A value tile and its scale tile share a commit group, so the eight-group
        # ping-pong schedule and wait distances are unchanged. Only these first two
        # K tiles can start below the shifted K origin; asynchronous scale copies
        # are limited to EVEN_K, where no shift exists.
        _copy_k_tile(
            smem_b_left.index(0),
            b_base,
            b_off_left,
            offs_bk,
            0,
            k_tile0 * BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        if ASYNC_SCALES:
            async_copy.buffer_load_to_shared(smem_bs, bs_base, bs_pair_copy_offsets)
        async_copy.commit_group()
        _copy_k_tile(
            smem_a_top.index(0),
            a_base,
            a_off_top,
            offs_ak,
            1,
            k_tile0 * BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        if ASYNC_A_SCALES:
            async_copy.buffer_load_to_shared(smem_as_top.index(0), as_base, as_copy_top)
        async_copy.commit_group()
        _copy_k_tile(
            smem_a_bot.index(0),
            a_base + a_bot_delta,
            a_off_bot,
            offs_ak,
            1,
            k_tile0 * BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        if ASYNC_A_SCALES:
            async_copy.buffer_load_to_shared(
                smem_as_bot.index(0), as_base + as_bot_delta, as_copy_bot
            )
        async_copy.commit_group()
        _copy_k_tile(
            smem_b_right.index(0),
            b_base + b_right_delta,
            b_off_right,
            offs_bk,
            0,
            k_tile0 * BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        async_copy.commit_group()

        _copy_k_tile(
            smem_b_left.index(1),
            b_base + b_next_k,
            b_off_left,
            offs_bk,
            0,
            k_tile0 * BLOCK_K + BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        async_copy.commit_group()
        _copy_k_tile(
            smem_a_top.index(1),
            a_base + a_next_k,
            a_off_top,
            offs_ak,
            1,
            k_tile0 * BLOCK_K + BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        if ASYNC_A_SCALES:
            async_copy.buffer_load_to_shared(
                smem_as_top.index(1), as_base + as_next_k, as_copy_top
            )
        async_copy.commit_group()
        _copy_k_tile(
            smem_a_bot.index(1),
            a_base + a_bot_delta + a_next_k,
            a_off_bot,
            offs_ak,
            1,
            k_tile0 * BLOCK_K + BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        if ASYNC_A_SCALES:
            async_copy.buffer_load_to_shared(
                smem_as_bot.index(1), as_base + as_bot_delta + as_next_k, as_copy_bot
            )
        async_copy.commit_group()
        _copy_k_tile(
            smem_b_right.index(1),
            b_base + b_right_delta + b_next_k,
            b_off_right,
            offs_bk,
            0,
            k_tile0 * BLOCK_K + BLOCK_K,
            shift,
            EVEN_K,
            K,
            FP32_SCALES,
            FULL_K_TILES,
            ALIGNED_VALUES,
        )
        async_copy.commit_group()

        a_base += 2 * a_next_k
        b_base += 2 * b_next_k

        async_copy.wait_group(6)
        b_left = smem_b_left.index(0).load(dot_b)
        if LDS_SCALES:
            bs_left, bs_right, bs_left_next, bs_right_next = _load_scale_pair(
                _scale_pair_buffer(smem_bs_read, smem_bs_all, k_group // 8, SCALE_MODE),
                scale_b_combined,
                scale_b,
                BLOCK_N // 2,
                BLOCK_K // SCALE_GROUP,
            )
        else:
            bs_left = _load_weight_scales(
                weight_table_left,
                bs_base,
                bs_off_left,
                offs_bs_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        a_top = smem_a_top.index(0).load(dot_a)
        if A_LDS_SCALES:
            as_top = _scale_tile(
                smem_as_top,
                0,
                smem_as_top_all,
                k_group // 4,
                a_scale_read_layout,
                SCALE_MODE,
            )
        else:
            as_top = _load_scales(
                as_base,
                as_off_top,
                offs_as_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        gl.assume(iterations > 3)

        for _ in tl.range(0, iterations - 2, 2):
            for phase in tl.range(0, 1, loop_unroll_factor=1):
                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_tl = _mfma_with_scales(
                        a_top, as_top, b_left, bs_left, acc_tl, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    a_bot = smem_a_bot.index(0).load(dot_a)
                    if A_LDS_SCALES:
                        as_bot = _scale_tile(
                            smem_as_bot,
                            0,
                            smem_as_bot_all,
                            k_group // 4,
                            a_scale_read_layout,
                            SCALE_MODE,
                        )
                    else:
                        as_bot = _load_scales(
                            as_base + as_bot_delta,
                            as_off_bot,
                            offs_as_k,
                            k_group,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_b_left.index(0),
                        b_base,
                        b_off_left,
                        offs_bk,
                        0,
                        k_group * SCALE_GROUP + 2 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    if ASYNC_SCALES:
                        async_copy.buffer_load_to_shared(
                            smem_bs,
                            bs_base + 2 * bs_next_k,
                            bs_pair_copy_offsets,
                        )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_bl = _mfma_with_scales(
                        a_bot, as_bot, b_left, bs_left, acc_bl, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    b_right = smem_b_right.index(0).load(dot_b)
                    if not LDS_SCALES:
                        bs_right = _load_weight_scales(
                            weight_table_right,
                            bs_base + bs_right_delta,
                            bs_off_right,
                            offs_bs_k,
                            k_group,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_a_top.index(0),
                        a_base,
                        a_off_top,
                        offs_ak,
                        1,
                        k_group * SCALE_GROUP + 2 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    if ASYNC_A_SCALES:
                        async_copy.buffer_load_to_shared(
                            smem_as_top.index(0),
                            as_base + 2 * as_next_k,
                            as_copy_top,
                        )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_tr = _mfma_with_scales(
                        a_top, as_top, b_right, bs_right, acc_tr, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    b_left = smem_b_left.index(1).load(dot_b)
                    if not LDS_SCALES:
                        bs_left = _load_weight_scales(
                            weight_table_left,
                            bs_base + 1 * bs_next_k,
                            bs_off_left,
                            offs_bs_k,
                            k_group + 4,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_a_bot.index(0),
                        a_base + a_bot_delta,
                        a_off_bot,
                        offs_ak,
                        1,
                        k_group * SCALE_GROUP + 2 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    if ASYNC_SCALES:
                        async_copy.buffer_load_to_shared(
                            smem_as_bot.index(0),
                            as_base + as_bot_delta + 2 * as_next_k,
                            as_copy_bot,
                        )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_br = _mfma_with_scales(
                        a_bot, as_bot, b_right, bs_right, acc_br, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    a_top = smem_a_top.index(1).load(dot_a)
                    if A_LDS_SCALES:
                        as_top = _scale_tile(
                            smem_as_top,
                            1,
                            smem_as_top_all,
                            k_group // 4 + 1,
                            a_scale_read_layout,
                            SCALE_MODE,
                        )
                        if LDS_SCALES:
                            bs_left = bs_left_next
                            bs_right = bs_right_next
                    else:
                        as_top = _load_scales(
                            as_base + 1 * as_next_k,
                            as_off_top,
                            offs_as_k,
                            k_group + 4,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_b_right.index(0),
                        b_base + b_right_delta,
                        b_off_right,
                        offs_bk,
                        0,
                        k_group * SCALE_GROUP + 2 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    async_copy.commit_group()

            for phase in tl.range(0, 1, loop_unroll_factor=1):
                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_tl = _mfma_with_scales(
                        a_top, as_top, b_left, bs_left, acc_tl, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    a_bot = smem_a_bot.index(1).load(dot_a)
                    if A_LDS_SCALES:
                        as_bot = _scale_tile(
                            smem_as_bot,
                            1,
                            smem_as_bot_all,
                            k_group // 4 + 1,
                            a_scale_read_layout,
                            SCALE_MODE,
                        )
                    else:
                        as_bot = _load_scales(
                            as_base + as_bot_delta + 1 * as_next_k,
                            as_off_bot,
                            offs_as_k,
                            k_group + 4,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_b_left.index(1),
                        b_base + b_next_k,
                        b_off_left,
                        offs_bk,
                        0,
                        k_group * SCALE_GROUP + 3 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_bl = _mfma_with_scales(
                        a_bot, as_bot, b_left, bs_left, acc_bl, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    b_right = smem_b_right.index(1).load(dot_b)
                    if not LDS_SCALES:
                        bs_right = _load_weight_scales(
                            weight_table_right,
                            bs_base + bs_right_delta + 1 * bs_next_k,
                            bs_off_right,
                            offs_bs_k,
                            k_group + 4,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_a_top.index(1),
                        a_base + a_next_k,
                        a_off_top,
                        offs_ak,
                        1,
                        k_group * SCALE_GROUP + 3 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    if ASYNC_A_SCALES:
                        async_copy.buffer_load_to_shared(
                            smem_as_top.index(1),
                            as_base + 3 * as_next_k,
                            as_copy_top,
                        )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_tr = _mfma_with_scales(
                        a_top, as_top, b_right, bs_right, acc_tr, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    b_left = smem_b_left.index(0).load(dot_b)
                    if not LDS_SCALES:
                        bs_left = _load_weight_scales(
                            weight_table_left,
                            bs_base + 2 * bs_next_k,
                            bs_off_left,
                            offs_bs_k,
                            k_group + 8,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_a_bot.index(1),
                        a_base + a_bot_delta + a_next_k,
                        a_off_bot,
                        offs_ak,
                        1,
                        k_group * SCALE_GROUP + 3 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    if ASYNC_SCALES:
                        async_copy.buffer_load_to_shared(
                            smem_as_bot.index(1),
                            as_base + as_bot_delta + 3 * as_next_k,
                            as_copy_bot,
                        )
                    async_copy.commit_group()

                async_copy.wait_group(5)
                with gl.amd.warp_pipeline_stage("mfma", priority=0):
                    acc_br = _mfma_with_scales(
                        a_bot, as_bot, b_right, bs_right, acc_br, mfma
                    )
                with gl.amd.warp_pipeline_stage("mem", priority=1):
                    a_top = smem_a_top.index(0).load(dot_a)
                    if A_LDS_SCALES:
                        as_top = _scale_tile(
                            smem_as_top,
                            0,
                            smem_as_top_all,
                            k_group // 4 + 2,
                            a_scale_read_layout,
                            SCALE_MODE,
                        )
                        if LDS_SCALES:
                            bs_left, bs_right, bs_left_next, bs_right_next = (
                                _load_scale_pair(
                                    _scale_pair_buffer(
                                        smem_bs_read,
                                        smem_bs_all,
                                        k_group // 8 + 1,
                                        SCALE_MODE,
                                    ),
                                    scale_b_combined,
                                    scale_b,
                                    BLOCK_N // 2,
                                    BLOCK_K // SCALE_GROUP,
                                )
                            )
                    else:
                        as_top = _load_scales(
                            as_base + 2 * as_next_k,
                            as_off_top,
                            offs_as_k,
                            k_group + 8,
                            shift_groups,
                            EVEN_K,
                            CHANNEL_SCALES,
                        )
                    _copy_k_tile(
                        smem_b_right.index(1),
                        b_base + b_right_delta + b_next_k,
                        b_off_right,
                        offs_bk,
                        0,
                        k_group * SCALE_GROUP + 3 * BLOCK_K,
                        shift,
                        True,
                        K,
                        FP32_SCALES,
                        FULL_K_TILES,
                        ALIGNED_VALUES,
                    )
                    async_copy.commit_group()
                    a_base += 2 * a_next_k
                    b_base += 2 * b_next_k
                    as_base += 2 * as_next_k
                    bs_base += 2 * bs_next_k
                    k_group += 2 * (BLOCK_K // SCALE_GROUP)

    store_layout: gl.constexpr = gl.BlockedLayout(
        [4, 8], [4, 16], [WARPS_M, WARPS_N], [1, 0]
    )
    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, store_layout))
    c_offsets = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_tl_base = c_ptr + split * stride_cs + m_start * stride_cm + n_start * stride_cn
    c_bl_base = c_tl_base + (BLOCK_M // 2) * stride_cm
    c_tr_base = c_tl_base + (BLOCK_N // 2) * stride_cn
    c_br_base = c_bl_base + (BLOCK_N // 2) * stride_cn
    # Retire complete quadrants after their final two K128 contributions.
    # Re-read only B-left of the first drain tile; global value traffic and
    # the 256x256 output tile are unchanged.
    if FP32_SCALES:
        async_copy.wait_group(0)
        owned_row_lower = pid_m * BLOCK_M - m_start
        owned_col_lower = pid_n * BLOCK_N - n_start
        local_index = (iterations - 2) % 2
        global_index = 1 - local_index
        store_rows = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, mfma))
        store_cols = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, mfma))
        store_offsets = (
            stride_cm * store_rows[:, None] + stride_cn * store_cols[None, :]
        )

        a_top_first = a_top
        as_top_first = as_top
        acc_tl = _mfma_with_scales(
            a_top_first, as_top_first, b_left, bs_left, acc_tl, mfma
        )
        a_top_second = smem_a_top.index(global_index).load(dot_a)
        if FP32_A_STAGING:
            as_top_second = smem_as_top.index(global_index).load(a_scale_read_layout)
        else:
            as_top_second = _load_scales(
                as_base + as_next_k,
                as_off_top,
                offs_as_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        b_left_second = smem_b_left.index(global_index).load(dot_b)
        bs_left_second = _load_weight_scales(
            weight_table_left,
            bs_base + bs_next_k,
            bs_off_left,
            offs_bs_k,
            k_group + 4,
            shift_groups,
            EVEN_K,
            CHANNEL_SCALES,
        )
        acc_tl = _mfma_with_scales(
            a_top_second, as_top_second, b_left_second, bs_left_second, acc_tl, mfma
        )
        _store_fp32_quadrant(
            acc_tl,
            c_tl_base,
            store_offsets,
            store_rows,
            store_cols,
            m_rem,
            n_rem,
            0,
            0,
            SMALL_M,
            SMALL_N,
            owned_row_lower,
            owned_col_lower,
        )

        b_right_first = smem_b_right.index(local_index).load(dot_b)
        bs_right_first = _load_weight_scales(
            weight_table_right,
            bs_base + bs_right_delta,
            bs_off_right,
            offs_bs_k,
            k_group,
            shift_groups,
            EVEN_K,
            CHANNEL_SCALES,
        )
        acc_tr = _mfma_with_scales(
            a_top_first, as_top_first, b_right_first, bs_right_first, acc_tr, mfma
        )
        b_right_second = smem_b_right.index(global_index).load(dot_b)
        bs_right_second = _load_weight_scales(
            weight_table_right,
            bs_base + bs_right_delta + bs_next_k,
            bs_off_right,
            offs_bs_k,
            k_group + 4,
            shift_groups,
            EVEN_K,
            CHANNEL_SCALES,
        )
        acc_tr = _mfma_with_scales(
            a_top_second, as_top_second, b_right_second, bs_right_second, acc_tr, mfma
        )
        _store_fp32_quadrant(
            acc_tr,
            c_tr_base,
            store_offsets,
            store_rows,
            store_cols,
            m_rem,
            n_rem,
            0,
            BLOCK_N // 2,
            SMALL_M,
            SMALL_N,
            owned_row_lower,
            owned_col_lower,
        )

        a_bot_first = smem_a_bot.index(local_index).load(dot_a)
        if FP32_A_STAGING:
            as_bot_first = smem_as_bot.index(local_index).load(a_scale_read_layout)
        else:
            as_bot_first = _load_scales(
                as_base + as_bot_delta,
                as_off_bot,
                offs_as_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        b_left_first = smem_b_left.index(local_index).load(dot_b)
        bs_left_first = _load_weight_scales(
            weight_table_left,
            bs_base,
            bs_off_left,
            offs_bs_k,
            k_group,
            shift_groups,
            EVEN_K,
            CHANNEL_SCALES,
        )
        acc_bl = _mfma_with_scales(
            a_bot_first, as_bot_first, b_left_first, bs_left_first, acc_bl, mfma
        )
        a_bot_second = smem_a_bot.index(global_index).load(dot_a)
        if FP32_A_STAGING:
            as_bot_second = smem_as_bot.index(global_index).load(a_scale_read_layout)
        else:
            as_bot_second = _load_scales(
                as_base + as_bot_delta + as_next_k,
                as_off_bot,
                offs_as_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )
        acc_bl = _mfma_with_scales(
            a_bot_second, as_bot_second, b_left_second, bs_left_second, acc_bl, mfma
        )
        _store_fp32_quadrant(
            acc_bl,
            c_bl_base,
            store_offsets,
            store_rows,
            store_cols,
            m_rem,
            n_rem,
            BLOCK_M // 2,
            0,
            SMALL_M,
            SMALL_N,
            owned_row_lower,
            owned_col_lower,
        )

        acc_br = _mfma_with_scales(
            a_bot_first, as_bot_first, b_right_first, bs_right_first, acc_br, mfma
        )
        acc_br = _mfma_with_scales(
            a_bot_second, as_bot_second, b_right_second, bs_right_second, acc_br, mfma
        )
        _store_fp32_quadrant(
            acc_br,
            c_br_base,
            store_offsets,
            store_rows,
            store_cols,
            m_rem,
            n_rem,
            BLOCK_M // 2,
            BLOCK_N // 2,
            SMALL_M,
            SMALL_N,
            owned_row_lower,
            owned_col_lower,
        )
    else:
        # Drain the final two K tiles. Dot/scale fragments retire before conversion
        # and the four stores, keeping the hot loop within the VGPR budget.
        acc_tl = _mfma_with_scales(a_top, as_top, b_left, bs_left, acc_tl, mfma)
        async_copy.wait_group(5)
        local_index = (iterations - 2) % 2
        a_bot = smem_a_bot.index(local_index).load(dot_a)
        if A_LDS_SCALES:
            as_bot = _scale_tile(
                smem_as_bot,
                local_index,
                smem_as_bot_all,
                k_group // 4,
                a_scale_read_layout,
                SCALE_MODE,
            )
        else:
            as_bot = _load_scales(
                as_base + as_bot_delta,
                as_off_bot,
                offs_as_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_bl = _mfma_with_scales(a_bot, as_bot, b_left, bs_left, acc_bl, mfma)
        async_copy.wait_group(4)
        b_right = smem_b_right.index(local_index).load(dot_b)
        if not LDS_SCALES:
            bs_right = _load_weight_scales(
                weight_table_right,
                bs_base + bs_right_delta,
                bs_off_right,
                offs_bs_k,
                k_group,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_tr = _mfma_with_scales(a_top, as_top, b_right, bs_right, acc_tr, mfma)
        async_copy.wait_group(3)
        global_index = 1 - local_index
        b_left = smem_b_left.index(global_index).load(dot_b)
        if not LDS_SCALES:
            bs_left = _load_weight_scales(
                weight_table_left,
                bs_base + 1 * bs_next_k,
                bs_off_left,
                offs_bs_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_br = _mfma_with_scales(a_bot, as_bot, b_right, bs_right, acc_br, mfma)
        if LDS_SCALES:
            bs_left = bs_left_next
            bs_right = bs_right_next
        async_copy.wait_group(2)
        a_top = smem_a_top.index(global_index).load(dot_a)
        if A_LDS_SCALES:
            as_top = _scale_tile(
                smem_as_top,
                global_index,
                smem_as_top_all,
                k_group // 4 + 1,
                a_scale_read_layout,
                SCALE_MODE,
            )
        else:
            as_top = _load_scales(
                as_base + 1 * as_next_k,
                as_off_top,
                offs_as_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_tl = _mfma_with_scales(a_top, as_top, b_left, bs_left, acc_tl, mfma)
        async_copy.wait_group(1)
        a_bot = smem_a_bot.index(global_index).load(dot_a)
        if A_LDS_SCALES:
            as_bot = _scale_tile(
                smem_as_bot,
                global_index,
                smem_as_bot_all,
                k_group // 4 + 1,
                a_scale_read_layout,
                SCALE_MODE,
            )
        else:
            as_bot = _load_scales(
                as_base + as_bot_delta + 1 * as_next_k,
                as_off_bot,
                offs_as_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_bl = _mfma_with_scales(a_bot, as_bot, b_left, bs_left, acc_bl, mfma)
        async_copy.wait_group(0)
        b_right = smem_b_right.index(global_index).load(dot_b)
        if not LDS_SCALES:
            bs_right = _load_weight_scales(
                weight_table_right,
                bs_base + bs_right_delta + 1 * bs_next_k,
                bs_off_right,
                offs_bs_k,
                k_group + 4,
                shift_groups,
                EVEN_K,
                CHANNEL_SCALES,
            )

        acc_tr = _mfma_with_scales(a_top, as_top, b_right, bs_right, acc_tr, mfma)
        acc_br = _mfma_with_scales(a_bot, as_bot, b_right, bs_right, acc_br, mfma)

        if CHANNEL_SCALES:
            # Token scale first, then channel scale, on the FP32 sums (split-K
            # partials are scaled the same way before the reduce adds them).
            scale_rows = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, mfma))
            scale_cols = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, mfma))
            if SMALL_M:
                rows_top = gl.minimum(scale_rows, m_rem - 1)
                rows_bot = gl.minimum(scale_rows + BLOCK_M // 2, m_rem - 1)
            else:
                rows_top = scale_rows
                rows_bot = scale_rows + BLOCK_M // 2
            if SMALL_N:
                cols_left = gl.minimum(scale_cols, n_rem - 1)
                cols_right = gl.minimum(scale_cols + BLOCK_N // 2, n_rem - 1)
            else:
                cols_left = scale_cols
                cols_right = scale_cols + BLOCK_N // 2
            a_scale_base = a_scales_ptr + m_start * stride_asm
            b_scale_base = b_scales_ptr + n_start * stride_bsn
            sa_top = cdna4.buffer_load(a_scale_base, rows_top * stride_asm)
            sa_bot = cdna4.buffer_load(a_scale_base, rows_bot * stride_asm)
            sb_left = cdna4.buffer_load(b_scale_base, cols_left * stride_bsn)
            sb_right = cdna4.buffer_load(b_scale_base, cols_right * stride_bsn)
            acc_tl = acc_tl * sa_top[:, None] * sb_left[None, :]
            acc_bl = acc_bl * sa_bot[:, None] * sb_left[None, :]
            acc_tr = acc_tr * sa_top[:, None] * sb_right[None, :]
            acc_br = acc_br * sa_bot[:, None] * sb_right[None, :]

        if SMALL_M or SMALL_N:
            top_mask = offs_cm[:, None] < m_rem
            bot_mask = offs_cm[:, None] + BLOCK_M // 2 < m_rem
            left_mask = offs_cn[None, :] < n_rem
            right_mask = offs_cn[None, :] + BLOCK_N // 2 < n_rem
            c_tl = gl.convert_layout(acc_tl.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_tl, c_tl_base, c_offsets, mask=top_mask & left_mask)
            c_bl = gl.convert_layout(acc_bl.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_bl, c_bl_base, c_offsets, mask=bot_mask & left_mask)
            c_tr = gl.convert_layout(acc_tr.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_tr, c_tr_base, c_offsets, mask=top_mask & right_mask)
            c_br = gl.convert_layout(acc_br.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_br, c_br_base, c_offsets, mask=bot_mask & right_mask)
        else:
            c_tl = gl.convert_layout(acc_tl.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_tl, c_tl_base, c_offsets)
            c_bl = gl.convert_layout(acc_bl.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_bl, c_bl_base, c_offsets)
            c_tr = gl.convert_layout(acc_tr.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_tr, c_tr_base, c_offsets)
            c_br = gl.convert_layout(acc_br.to(c_ptr.dtype.element_ty), store_layout)
            cdna4.buffer_store(c_br, c_br_base, c_offsets)


def _mxfp8_reduce_launch_metadata(grid, kernel, args):
    """Expose split-K partial traffic to Proton."""
    m, n, splits = args["M"], args["N"], args["SPLITS"]
    return {
        "name": kernel.name,
        "bytes": m * n * (4 * splits + args["c_ptr"].element_size()),
    }


# The partial stride (M * N with N % 16 == 0) stays specialized for vector loads.
@cached_launch
@gluon.jit(
    launch_metadata=_mxfp8_reduce_launch_metadata,
    do_not_specialize=("M", "SPLITS"),
)
def gluon_mm_mxfp8_reduce_gfx950(
    partials_ptr,
    c_ptr,
    M,
    N,
    SPLITS,
    stride_ps,
    stride_pm,
    stride_cm,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Sum FP32 split-K partials in split order and write the output dtype."""
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [BLOCK_M // 4, 1], [1, 0])
    pid_n = gl.program_id(axis=0)
    pid_m = gl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    p_offsets = offs_m[:, None] * stride_pm + offs_n[None, :]
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, layout)
    for split in range(SPLITS):
        acc += cdna4.buffer_load(partials_ptr + split * stride_ps, p_offsets, mask=mask)
    c_offsets = offs_m[:, None] * stride_cm + offs_n[None, :]
    cdna4.buffer_store(acc.to(c_ptr.dtype.element_ty), c_ptr, c_offsets, mask=mask)


def supports_mxfp8_gemm_shape(m: int, n: int, k: int) -> bool:
    """Return whether the kernel covers the shape.

    M is arbitrary. N must keep 16-byte output rows aligned, and K must hold
    whole scale groups and at least three K tiles (the K walk is rounded up to
    an even number of at least four tiles).
    """
    return (
        m >= 1
        and n >= 1
        and n % MXFP8_N_ALIGN == 0
        and k > MXFP8_K_UNROLL
        and k % MXFP8_SCALE_GROUP == 0
    )


def _num_splits_for_tile(m: int, n: int, k: int, block_m: int, block_n: int) -> int:
    """Pick the split-K partition count for a shape.

    Splitting shortens each workgroup's K walk but adds an FP32 partial round
    trip through memory. The measured cost model below picks the cheapest
    count that keeps every split within one wave of workgroups and at least
    MXFP8_MIN_SPLIT_PAIRS K-tile pairs long.
    """
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    pairs = triton.cdiv(k, MXFP8_K_UNROLL)
    best, best_us = 1, 2 * pairs * MXFP8_TILE_US
    for splits in range(2, MXFP8_MAX_SPLITS + 1):
        if tiles * splits > MXFP8_NUM_CUS or pairs < splits * MXFP8_MIN_SPLIT_PAIRS:
            break
        estimate_us = (
            2 * triton.cdiv(pairs, splits) * MXFP8_TILE_US
            + splits * m * n * 4 * MXFP8_PARTIAL_US_PER_BYTE
            + MXFP8_REDUCE_US
        )
        if estimate_us < best_us:
            best, best_us = splits, estimate_us
    return best


def _mxfp8_num_splits(m: int, n: int, k: int) -> int:
    return _num_splits_for_tile(m, n, k, MXFP8_BLOCK_M, MXFP8_BLOCK_N)


def _validate_scale(name: str, scale: torch.Tensor, rows: int, k: int) -> None:
    expected = (rows, k // MXFP8_SCALE_GROUP)
    if scale.dtype != torch.uint8 or tuple(scale.shape) != expected:
        raise ValueError(
            f"{name} must be row-major uint8 E8M0 with shape {expected}, "
            f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
        )


def _validate_fp32_scale(name: str, scale: torch.Tensor, rows: int, k: int) -> None:
    expected = (rows, triton.cdiv(k, 128))
    if scale.dtype != torch.float32 or tuple(scale.shape) != expected:
        raise ValueError(
            f"{name} must be FP32 with shape {expected}, "
            f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
        )


def _uniform_fp32_weight_block(n: int, block_n: int) -> bool:
    """Whether shifted/clamped N half-tiles each share one exact scale.

    With N a multiple of 128, every 128- or 256-column tile, including the
    shifted last one, starts on a 128-row weight-scale block, so each of its
    column halves lies inside one block. (64-column tiles would as well, but
    their four-wave pipeline has no shared-scale path.)
    """
    return n % 128 == 0 and block_n // 2 in (64, 128)


def _fp32_weight_scale_table_groups(n: int, k: int, block_n: int) -> int:
    """Fixed model dimensions select bounded, aligned coefficient-table preload."""
    return (
        64
        if (
            n >= block_n
            and _uniform_fp32_weight_block(n, block_n)
            and k % 256 == 0
            and 512 <= k <= 8192
        )
        else 0
    )


class _FP32LaunchConfig(NamedTuple):
    block_m: int
    block_n: int
    waves: int
    splits: int


def _small_fp32_family(m: int, n: int, k: int) -> bool:
    return m <= 128 and n > 256 and k % 256 == 0


def _small_fp32_long_k_family(m: int, n: int, k: int) -> bool:
    return _small_fp32_family(m, n, k) and m < 64 and k >= 4096


def _fp32_pipeline_waves_per_eu(
    m: int, n: int, k: int, config: _FP32LaunchConfig
) -> int:
    if (config.block_m, config.block_n) == (64, 64) and _small_fp32_long_k_family(
        m, n, k
    ):
        return 0
    return MXFP8_WAVES_PER_EU


def _fp32_reducer_tile(m: int, n: int, k: int):
    return (
        (4, 64)
        if _small_fp32_family(m, n, k)
        else (MXFP8_REDUCE_BLOCK_M, MXFP8_REDUCE_BLOCK_N)
    )


# Measured overrides of the shape-derived FP32 policy below, keyed by (N, K)
# with inclusive row ranges: GLM-5.3 projections on MI355X under HIP graph
# replay with cold weights. Row counts outside every range keep the derived
# policy. (Aligned operands of these shapes take the moderate-M kernel up to
# its last tuned bucket, 1024 to 2048 rows.)
_FP32_TUNED_CONFIGS: dict[
    tuple[int, int], tuple[tuple[int, int, _FP32LaunchConfig], ...]
] = {
    # Fused q_a/kv_a: replicated 2688 x 6144.
    (2688, 6144): (
        (1, 64, _FP32LaunchConfig(64, 64, 4, 8)),
        (65, 128, _FP32LaunchConfig(128, 128, 8, 8)),
        (129, 256, _FP32LaunchConfig(128, 128, 8, 6)),
        # Past one wave of the moderate-M kernel's tiles: at most 77 (121)
        # large tiles, so three (two) K splits fill the GPU.
        (1537, 1792, _FP32LaunchConfig(256, 256, 8, 3)),
        (1793, 2816, _FP32LaunchConfig(256, 256, 8, 2)),
        # Two whole waves of 128x128 tiles.
        (2817, 3072, _FP32LaunchConfig(128, 128, 8, 1)),
    ),
    # o_proj at TP4. Below 64 rows the derived eight-way K split is faster.
    (6144, 4096): (
        (64, 64, _FP32LaunchConfig(64, 64, 4, 4)),
        (65, 128, _FP32LaunchConfig(128, 128, 8, 4)),
        (129, 256, _FP32LaunchConfig(128, 128, 8, 2)),
    ),
    # q_b at TP4 and the indexer wq_b.
    (4096, 2048): ((1, 512, _FP32LaunchConfig(64, 64, 4, 1)),),
    # q_b at TP8: the derived policy would split K across 128x128 tiles
    # from 1025 rows and switch to 256x256 tiles from 3841.
    (2048, 2048): ((1025, 4096, _FP32LaunchConfig(128, 128, 8, 1)),),
}


def _fp32_launch_config(m: int, n: int, k: int) -> _FP32LaunchConfig:
    for first_m, last_m, config in _FP32_TUNED_CONFIGS.get((n, k), ()):
        if first_m <= m <= last_m:
            return config
    return _fp32_derived_launch_config(m, n, k)


def _fp32_derived_launch_config(m: int, n: int, k: int) -> _FP32LaunchConfig:
    if m <= 256 or n <= 256:
        block_m = 16 if m <= 16 else 32
        if n > 256 and k > 512 and triton.cdiv(m, 64) * 64 == triton.cdiv(m, 32) * 32:
            block_m = 64
        block_n = 16 if n <= 16 else (32 if n <= 256 or k <= 512 else 64)
        groups = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
        # Narrow and short projections avoid the second launch. Eight is a
        # conservative reduction-cost choice, not a legal limit.
        splits = (
            1
            if n <= 256 or k <= 512
            else min(8, triton.cdiv(256, groups), max(1, triton.cdiv(k, 128) // 2))
        )
        # Below one physical row tile, distribute long K over at least eight
        # partitions without reducing an existing larger choice.
        if _small_fp32_long_k_family(m, n, k):
            splits = max(splits, min(8, triton.cdiv(k, 256) // 2))
        # The pipeline walks pairs of K128 tiles, including masked padding.
        # Every partition needs at least two pairs for its prologue and drain.
        splits = min(splits, max(1, triton.cdiv(k, 256) // 2))
        return _FP32LaunchConfig(64, 64, 4, splits)
    if triton.cdiv(m, 256) * triton.cdiv(n, 256) < 128 or k % 256 != 0:
        groups = triton.cdiv(m, 128) * triton.cdiv(n, 128)
        # Choose the nearest workgroup count, allowing grids above 256.
        splits = min(
            8, max(1, (256 + groups // 2) // groups), max(1, triton.cdiv(k, 256) // 2)
        )
        return _FP32LaunchConfig(128, 128, 8, splits)
    # Filled, aligned grids retain the large tile and its split cost model.
    return _FP32LaunchConfig(256, 256, 8, _num_splits_for_tile(m, n, k, 256, 256))


_FP32_LARGE_TILE = _FP32LaunchConfig(256, 256, 8, 1)


def _fp32_full_wave_rows(m: int, n: int, k: int) -> int:
    """Leading rows to launch on their own as whole waves of 256x256 tiles.

    A launch whose last wave of 256x256 workgroups is mostly idle still pays
    about one full tile time for that wave. When the rows past the last whole
    wave need at most half a wave of tiles, launching the whole-wave rows
    first and dispatching the remaining rows as a separate, smaller problem
    measured faster (see the ops README). Returns 0 otherwise.
    """
    tiles_n = triton.cdiv(n, 256)
    if tiles_n > MXFP8_NUM_CUS:
        return 0
    rows_per_wave = MXFP8_NUM_CUS // tiles_n * 256
    waves = m // rows_per_wave
    rows = waves * rows_per_wave
    remainder_tiles = triton.cdiv(m - rows, 256) * tiles_n
    single_launch_waves = triton.cdiv(triton.cdiv(m, 256) * tiles_n, MXFP8_NUM_CUS)
    if (
        waves == 0
        or remainder_tiles == 0
        or remainder_tiles > MXFP8_NUM_CUS // 2
        # The remainder fits in the single launch's last whole wave.
        or single_launch_waves == waves
        or _fp32_launch_config(m, n, k) != _FP32_LARGE_TILE
        or _fp32_launch_config(rows, n, k) != _FP32_LARGE_TILE
    ):
        return 0
    return rows


def shuffle_mxfp8_weight_scales(scales: torch.Tensor) -> torch.Tensor:
    """Reorder E8M0 [N, K / 32] scales so the GEMM reads one dword per row.

    Every eight K32 groups c = 4 * t + g of a K-tile pair t become
    [t0g0, t0g2, t1g0, t1g2, t0g1, t0g3, t1g1, t1g3]. The result is the
    shuffled_B_scales operand of launch_gluon_mm_mxfp8_gfx950.

    Args:
        scales: uint8 E8M0 [N, K / 32] scales with K divisible by 256.

    Returns:
        A new contiguous [N, K / 32] tensor in the shuffled order.
    """
    rows, groups = scales.shape
    if groups % 8:
        raise ValueError("shuffled MXFP8 weight scales require K divisible by 256")
    return (
        scales.reshape(rows, groups // 8, 2, 2, 2)
        .permute(0, 1, 4, 2, 3)
        .reshape(rows, groups)
        .contiguous()
    )


def supports_shuffled_mxfp8_weight_scales(weight_scales: torch.Tensor) -> bool:
    """Return whether the native GEMM can read a shuffled copy of the scales.

    The dword scale walk needs contiguous uint8 E8M0 [N, K / 32] scales on a
    GPU with K divisible by 256.
    """
    return (
        weight_scales.is_cuda
        and weight_scales.dtype == torch.uint8
        and weight_scales.ndim == 2
        and weight_scales.is_contiguous()
        and (weight_scales.shape[1] * MXFP8_SCALE_GROUP) % MXFP8_K_UNROLL == 0
    )


def launch_gluon_mm_mxfp8_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    block_size: list[int],
    out: torch.Tensor | None,
    shuffled_B_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute an E4M3 ``A @ B.T`` projection with either scale contract.

    Args:
        A: K-contiguous E4M3 activation matrix shaped ``[M, K]``.
        B: K-contiguous E4M3 weight matrix shaped ``[N, K]``.
        A_scales: uint8 E8M0 ``[M, K/32]`` or FP32 ``[M, ceil(K/128)]``.
        B_scales: uint8 E8M0 ``[N, K/32]`` or FP32
            ``[ceil(N/128), ceil(K/128)]``.
        out_dtype: FP16 or BF16 output element type.
        alpha: Optional output multiplier applied after GEMM.
        block_size: Explicit scale block: ``[1, 32]`` for E8M0 or
            ``[128, 128]`` for FP32 (BF16 output only).
        out: Optional row-contiguous output buffer shaped ``[M, N]``.
        shuffled_B_scales: Optional shuffle_mxfp8_weight_scales(B_scales)
            for E8M0 scales; read instead of B_scales when K is divisible by
            256 and the scales allow dword copies.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 MXFP8 GEMM requires rank-2 A and B")
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
        raise TypeError("gfx950 MXFP8 GEMM requires E4M3 A and B")
    if not A.is_cuda or not B.is_cuda or A.device != B.device:
        raise ValueError("gfx950 MXFP8 GEMM requires colocated GPU operands")
    if A.stride(-1) != 1 or B.stride(-1) != 1:
        raise ValueError("gfx950 MXFP8 GEMM requires K-contiguous A and B")
    fp32_scales = block_size == [128, 128]
    if block_size not in ([1, MXFP8_SCALE_GROUP], [128, 128]):
        raise ValueError("gfx950 FP8 GEMM requires block_size=[1, 32] or [128, 128]")
    if out_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise TypeError(f"gfx950 MXFP8 GEMM does not support output {out_dtype}")

    m, k = A.shape
    n, b_k = B.shape
    if b_k != k:
        raise ValueError(f"gfx950 MXFP8 GEMM K mismatch: A={k}, B={b_k}")
    if not supports_mxfp8_gemm_shape(m, n, k):
        raise ValueError(
            "gfx950 MXFP8 GEMM requires N divisible by 16 and K > 256 "
            "divisible by 32"
        )
    if A_scales.device != A.device or B_scales.device != A.device:
        raise ValueError("gfx950 MXFP8 scales must share the operand device")
    if fp32_scales:
        if out_dtype != torch.bfloat16:
            raise TypeError("FP32 block-scale GEMM requires BF16 output")
        _validate_fp32_scale("A_scales", A_scales, m, k)
        _validate_fp32_scale("B_scales", B_scales, triton.cdiv(n, 128), k)
    else:
        _validate_scale("A_scales", A_scales, m, k)
        _validate_scale("B_scales", B_scales, n, k)
    if shuffled_B_scales is not None and fp32_scales:
        raise ValueError(
            "gfx950 MXFP8 shuffled_B_scales is supported only with "
            "block_size=[1, 32]"
        )
    if shuffled_B_scales is not None and (
        shuffled_B_scales.shape != B_scales.shape
        or shuffled_B_scales.dtype != B_scales.dtype
        or shuffled_B_scales.device != B_scales.device
        or not shuffled_B_scales.is_contiguous()
        or shuffled_B_scales.data_ptr() % 4
    ):
        raise ValueError(
            "gfx950 MXFP8 shuffled_B_scales must be contiguous, dword-aligned "
            "E8M0 scales shaped like and colocated with B_scales"
        )

    if out is None:
        output = torch.empty((m, n), device=A.device, dtype=out_dtype)
    else:
        output = out
        if (
            tuple(output.shape) != (m, n)
            or output.dtype != out_dtype
            or output.device != A.device
            or output.stride(1) != 1
        ):
            raise ValueError(
                "gfx950 MXFP8 out must have matching shape/device/dtype and "
                "unit inner stride"
            )

    config = _fp32_launch_config(m, n, k) if fp32_scales else None
    block_m = config.block_m if fp32_scales else MXFP8_BLOCK_M
    block_n = config.block_n if fp32_scales else MXFP8_BLOCK_N
    grid_mn = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    even_k = k % MXFP8_K_UNROLL == 0
    shuffled_b_scales = False
    if fp32_scales:
        scale_mode = MXFP8_SCALES_DIRECT
    else:
        # Native dword scale copies need aligned rows and whole scale words.
        async_scales = even_k and all(
            scale.stride(1) == 1
            and scale.stride(0) % 4 == 0
            and scale.data_ptr() % 4 == 0
            for scale in (A_scales, B_scales)
        )
        if async_scales:
            scale_mode = MXFP8_SCALES_ASYNC
            if shuffled_B_scales is not None:
                B_scales = shuffled_B_scales
                shuffled_b_scales = True
        elif triton.cdiv(k, MXFP8_K_UNROLL) * 2 <= MXFP8_PRELOAD_TILES:
            scale_mode = MXFP8_SCALES_PRELOAD
        else:
            scale_mode = MXFP8_SCALES_DIRECT
    splits = (
        config.splits
        if fp32_scales
        else _num_splits_for_tile(m, n, k, block_m, block_n)
    )
    if splits > 1:
        # Per-stream partials (``_scratch``): one buffer that grows to the
        # largest launch, in the region that survives a memory release.
        target = growing_stream_scratch(
            ("mxfp8_split_k_partials",), splits * m * n, torch.float32, A.device
        ).view(splits, m, n)
    else:
        target = output
    _launch_pipeline_fp32_or_native(
        A,
        B,
        A_scales,
        B_scales,
        target,
        m,
        n,
        k,
        block_m,
        block_n,
        grid_mn,
        splits,
        scale_mode,
        even_k,
        fp32_scales,
        config.waves if fp32_scales else MXFP8_NUM_WARPS,
        (
            _fp32_pipeline_waves_per_eu(m, n, k, config)
            if fp32_scales
            else MXFP8_WAVES_PER_EU
        ),
        channel_scales=False,
        shuffled_b_scales=shuffled_b_scales,
    )
    if splits > 1:
        reduce_m, reduce_n = (
            _fp32_reducer_tile(m, n, k)
            if fp32_scales
            else (MXFP8_REDUCE_BLOCK_M, MXFP8_REDUCE_BLOCK_N)
        )
        gluon_mm_mxfp8_reduce_gfx950[
            (triton.cdiv(n, reduce_n), triton.cdiv(m, reduce_m))
        ](
            target,
            output,
            m,
            n,
            splits,
            target.stride(0),
            target.stride(1),
            output.stride(0),
            BLOCK_M=reduce_m,
            BLOCK_N=reduce_n,
            num_warps=reduce_m // 4,
        )
    if alpha is not None:
        output.mul_(alpha.to(device=output.device, dtype=output.dtype))
    return output


def _launch_pipeline_fp32_or_native(
    A,
    B,
    A_scales,
    B_scales,
    target,
    m,
    n,
    k,
    block_m,
    block_n,
    grid_mn,
    splits,
    scale_mode,
    even_k,
    fp32_scales,
    waves,
    waves_per_eu,
    *,
    channel_scales: bool,
    shuffled_b_scales: bool,
):
    warps_m, warps_n = (
        (2, 2) if fp32_scales and block_m == 64 else (MXFP8_WARPS_M, MXFP8_WARPS_N)
    )
    gluon_mm_mxfp8_gfx950[(grid_mn * splits,)](
        A,
        B,
        A_scales,
        B_scales,
        target,
        m,
        n,
        k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        A_scales.stride(0),
        A_scales.stride(1),
        B_scales.stride(0),
        B_scales.stride(1),
        target.stride(-2),
        target.stride(-1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=MXFP8_BLOCK_K,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        GRID_MN=grid_mn,
        SPLITS=splits,
        stride_cs=target.stride(0) if splits > 1 else 0,
        NUM_XCDS=MXFP8_NUM_XCDS,
        GROUP_SIZE_M=MXFP8_GROUP_SIZE_M,
        SCALE_MODE=scale_mode,
        PRELOAD_TILES=MXFP8_PRELOAD_TILES,
        EVEN_K=even_k,
        # Two classes per dimension: below one tile, or tiles shifted to fit.
        SMALL_M=m < block_m,
        SMALL_N=n < block_n,
        FP32_SCALES=fp32_scales,
        # Model K is fixed; avoid a runtime full-tile branch on every copy.
        # This does not specialize the runtime token count or split count.
        FULL_K_TILES=k % MXFP8_BLOCK_K == 0,
        ALIGNED_VALUES=not fp32_scales
        or all(
            value.data_ptr() % 16 == 0 and value.stride(0) % 16 == 0 for value in (A, B)
        ),
        UNIFORM_FP32_B_SCALE=fp32_scales and _uniform_fp32_weight_block(n, block_n),
        FP32_B_PRELOAD_GROUPS=(
            _fp32_weight_scale_table_groups(n, k, block_n) if fp32_scales else 0
        ),
        CHANNEL_SCALES=channel_scales,
        SHUFFLED_B_SCALES=shuffled_b_scales,
        num_warps=waves,
        waves_per_eu=waves_per_eu,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
        # The FP32-scale 256x256 tile runs at the register limit: unbounded
        # SLP vectorizer scheduling lengthens live ranges and spills over 200
        # VGPRs there. The bound slows the smaller tiles and no longer helps
        # the native-scale tile.
        **(
            {"llvm_cl_opts": "slp-schedule-budget=100"}
            if fp32_scales and (block_m, block_n) == (256, 256)
            else {}
        ),
    )


# Fewest rows the per-channel GEMM takes: with fewer, 256-row tiles leave most
# CUs idle and the decode kernels are faster.
FP8_CHANNEL_MIN_M = 256
# (N, K) -> fewest rows from which the per-channel GEMM measured faster than
# the Triton row-wise GEMM (MI355X graph replay, cold weights; both after the
# same token quantizer), the Qwen3.8-Flash-Next TP1 projections. Below each
# bound the Triton GEMM is faster: the narrower the output, the more rows the
# 256-row tiles need before they keep the CUs busy.
FP8_CHANNEL_PREFERRED_MIN_M: dict[tuple[int, int], int] = {
    (16480, 2560): 512,
    (13312, 2560): 1024,
    (2560, 6144): 4096,
    (640, 2560): 16384,
}


def supports_gluon_mm_fp8_channel_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the per-token x per-channel FP8 GEMM covers ``[m, k] x [n, k]``:
    at least ``FP8_CHANNEL_MIN_M`` rows, 16-byte output rows and K holding
    at least three whole 128-wide K tiles (the native walk's contract)."""
    return m >= FP8_CHANNEL_MIN_M and supports_mxfp8_gemm_shape(m, n, k)


def prefers_gluon_mm_fp8_channel_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the per-channel GEMM measured faster than the Triton row-wise
    GEMM for this problem (``FP8_CHANNEL_PREFERRED_MIN_M``)."""
    min_m = FP8_CHANNEL_PREFERRED_MIN_M.get((n, k))
    return (
        min_m is not None
        and m >= min_m
        and supports_gluon_mm_fp8_channel_gfx950(m, n, k)
    )


def launch_gluon_mm_fp8_channel_gfx950(
    A: torch.Tensor,
    A_scales: torch.Tensor,
    B: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``(A * A_scales) @ (B * B_scales).T`` with E4M3 codes and FP32
    per-row and per-output-channel scales.

    It is the MXFP8 GEMM's native-scale walk with unscaled MFMAs; both scales
    multiply the FP32 accumulator once, token scale first, before the output
    rounding (split-K partials are scaled before they are summed).

    Args:
        A: K-contiguous ``[M, K]`` E4M3 activation codes.
        A_scales: FP32 per-row scales, ``M`` contiguous values.
        B: K-contiguous ``[N, K]`` E4M3 weight codes.
        B_scales: FP32 per-output-channel scales, ``N`` contiguous values.
        out_dtype: BF16 or FP16 output dtype.
        out: Optional ``[M, N]`` output with a unit inner stride.

    Returns:
        ``out`` or a new ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(
            f"FP8 channel GEMM expects [M, K] x [N, K], got {A.shape} {B.shape}"
        )
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 channel GEMM requires E4M3 A and B")
    if not A.is_cuda or B.device != A.device:
        raise ValueError("FP8 channel GEMM requires colocated GPU operands")
    if A.stride(-1) != 1 or B.stride(-1) != 1:
        raise ValueError("FP8 channel GEMM requires K-contiguous A and B")
    if out_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise TypeError(f"FP8 channel GEMM does not support output {out_dtype}")
    m, k = A.shape
    n = B.shape[0]
    if not supports_gluon_mm_fp8_channel_gfx950(m, n, k):
        raise ValueError(f"FP8 channel GEMM does not cover M={m}, N={n}, K={k}")
    for name, scale, rows in (("A_scales", A_scales, m), ("B_scales", B_scales, n)):
        if (
            scale.dtype != torch.float32
            or scale.numel() != rows
            or not scale.is_contiguous()
            or scale.device != A.device
        ):
            raise ValueError(f"{name} must be {rows} contiguous FP32 values")
    if out is None:
        output = torch.empty((m, n), device=A.device, dtype=out_dtype)
    else:
        output = out
        if (
            tuple(output.shape) != (m, n)
            or output.dtype != out_dtype
            or output.device != A.device
            or output.stride(1) != 1
        ):
            raise ValueError(
                "FP8 channel GEMM out must have matching shape/device/dtype and "
                "unit inner stride"
            )
    block_m, block_n = MXFP8_BLOCK_M, MXFP8_BLOCK_N
    grid_mn = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    splits = _num_splits_for_tile(m, n, k, block_m, block_n)
    target = (
        torch.empty((splits, m, n), device=A.device, dtype=torch.float32)
        if splits > 1
        else output
    )
    # One scale per row: unit strides along M and N, none along K.
    _launch_pipeline_fp32_or_native(
        A,
        B,
        A_scales.view(m, 1).expand(m, 1),
        B_scales.view(n, 1).expand(n, 1),
        target,
        m,
        n,
        k,
        block_m,
        block_n,
        grid_mn,
        splits,
        MXFP8_SCALES_DIRECT,
        k % MXFP8_K_UNROLL == 0,
        False,
        MXFP8_NUM_WARPS,
        MXFP8_WAVES_PER_EU,
        channel_scales=True,
        shuffled_b_scales=False,
    )
    if splits > 1:
        gluon_mm_mxfp8_reduce_gfx950[
            (triton.cdiv(n, MXFP8_REDUCE_BLOCK_N), triton.cdiv(m, MXFP8_REDUCE_BLOCK_M))
        ](
            target,
            output,
            m,
            n,
            splits,
            target.stride(0),
            target.stride(1),
            output.stride(0),
            BLOCK_M=MXFP8_REDUCE_BLOCK_M,
            BLOCK_N=MXFP8_REDUCE_BLOCK_N,
            num_warps=MXFP8_REDUCE_BLOCK_M // 4,
        )
    return output


def is_fp32_blockscale_decode_problem(m: int, n: int, k: int) -> bool:
    """Return whether an M-row, N-output, K-reduction GEMM selects FP32 decode."""
    # Measured FP32 decode wins cover short/moderate reductions; longer
    # reductions retain existing GEMM selection, not a decoder limitation.
    # Decode configs above 256 rows were swept with UE8M0 scales only.
    return (
        m <= 256
        and k <= 3072
        and supports_gluon_mm_mxfp8_decode_gfx950(m, n, k)
        and not (m >= 64 and n * k >= 1 << 26)
    )


def is_mxfp8_prefill_problem(m: int, n: int, k: int) -> bool:
    """Return whether a UE8M0 MXFP8 GEMM selects this large-tile kernel."""
    # Large weights favor the matrix path from 64 rows onward; past 256
    # rows only the shapes the decode kernel was tuned for stay on it.
    return supports_mxfp8_gemm_shape(m, n, k) and (
        (m > 256 and not supports_gluon_mm_mxfp8_decode_gfx950(m, n, k))
        or (m >= 64 and n * k >= 1 << 26)
    )


def is_mxfp8_decode_problem(m: int, n: int, k: int) -> bool:
    """Return whether a UE8M0 MXFP8 GEMM selects the decode kernel: every
    problem it covers that this large-tile kernel does not take."""
    return supports_gluon_mm_mxfp8_decode_gfx950(
        m, n, k
    ) and not is_mxfp8_prefill_problem(m, n, k)


def mxfp8_decode_warmup_rows_gfx950(n: int, k: int) -> tuple[int, ...]:
    """Return launch rows for each decode config of an [N, K] weight."""
    rows = []
    first = 1
    for bound in DECODE_M_BUCKETS:
        configs = set()
        for m in range(first, bound + 1):
            if not is_mxfp8_decode_problem(m, n, k):
                continue
            # The heuristic can change split-K at a tile boundary within a bucket,
            # and the preshuffled configs can split one.
            config = (
                _choose_config(m, n, k, fp32_scales=False),
                _choose_preshuffled_config(m, n, k),
            )
            if config not in configs:
                rows.append(m)
                configs.add(config)
        first = bound + 1
    return tuple(rows)


def _blockscale_decode_rows_aligned(value: torch.Tensor) -> bool:
    # The decode GEMM loads 16-byte vectors from every row of A and B.
    return (
        value.stride(1) == 1
        and value.stride(0) * value.element_size() % 16 == 0
        and value.data_ptr() % 16 == 0
    )


def _blockscale_decode_operands_aligned(A: torch.Tensor, B: torch.Tensor) -> bool:
    return _blockscale_decode_rows_aligned(A) and _blockscale_decode_rows_aligned(B)


def quantizes_gluon_mm_fp8_blockscale_gfx950(A: torch.Tensor, B: torch.Tensor) -> bool:
    """Whether the FP32 block-scale GEMM should take BF16 ``A`` unquantized
    for ``A @ B.T``: its decode kernel then quantizes the activations while it
    streams the weight. Otherwise quantize ``A`` first."""
    return gluon_mm_fp8_blockscale_decode_quantizes_gfx950(
        A.shape[0], B.shape[0], A.shape[1]
    ) and _blockscale_decode_operands_aligned(A, B)


def launch_gluon_mm_fp8_blockscale_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    block_size: list[int] | None,
    out: torch.Tensor | None,
    allocate_zeroed: Callable[..., torch.Tensor],
    warm_variants: bool = False,
) -> torch.Tensor:
    """Multiply canonical E4M3 matrices with exact FP32 K128 block scales.

    Activation scales have shape ``[M, ceil(K/128)]`` and weight scales
    ``[ceil(N/128), ceil(K/128)]``. Scale strides are unrestricted; values
    and the optional BF16 output require unit inner stride. Shape-based
    dispatch selects the block-scale decode kernel, the streaming MXFP8
    decode kernel or the general matrix launcher; native E8M0 registration
    remains separate. BF16 ``A`` without ``A_scales`` is accepted where
    ``quantizes_gluon_mm_fp8_blockscale_gfx950`` holds: the decode kernel
    quantizes it per row and 128-column group itself. Tuned moderate-M
    shapes (up to 1024-2048 rows) select the moderate-M block-scale kernel.
    Large-M launches whose last wave of 256x256 tiles would be mostly idle
    run the whole-wave rows first and dispatch the remaining rows
    separately (``_fp32_full_wave_rows``). ``allocate_zeroed`` supplies
    stream/capture-owned split-K counter workspace for the decode and
    moderate-M kernels. ``warm_variants`` also compiles, without launching,
    every row bucket's decode GEMM for ``B``
    (``warm_gluon_mm_fp8_blockscale_decode_gfx950``), for startup warmup.
    """
    quantize = A_scales is None and A.dtype == torch.bfloat16
    if (
        (A_scales is None and not quantize)
        or B_scales is None
        or block_size is None
        or list(block_size) != [128, 128]
    ):
        raise ValueError(
            "gfx950 FP32 block-scale GEMM requires both scales and block_size=[128, 128]"
        )
    m, k = A.shape
    n = B.shape[0]
    if not quantize:
        _validate_fp32_scale("A_scales", A_scales, m, k)
    _validate_fp32_scale("B_scales", B_scales, triton.cdiv(n, 128), k)
    if quantize and not quantizes_gluon_mm_fp8_blockscale_gfx950(A, B):
        raise ValueError(
            "gfx950 FP32 block-scale GEMM takes BF16 activations only where "
            f"its decode kernel quantizes them, not for M={m}, N={n}, K={k}"
        )
    if warm_variants and _blockscale_decode_rows_aligned(B):
        warm_gluon_mm_fp8_blockscale_decode_gfx950(B, B_scales)
    if quantize or (
        prefers_gluon_mm_fp8_blockscale_decode_gfx950(m, n, k)
        and _blockscale_decode_operands_aligned(A, B)
    ):
        counters = allocate_zeroed(
            gluon_mm_fp8_blockscale_decode_num_counters_gfx950(
                m, n, k, quantize=quantize
            ),
            dtype=torch.int32,
            device=A.device,
        )
        return launch_gluon_mm_fp8_blockscale_decode_gfx950(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            counters=counters,
            out=out,
        )
    if prefers_gluon_mm_fp8_blockscale_midm_gfx950(
        m, n, k
    ) and _blockscale_decode_operands_aligned(A, B):
        counters = allocate_zeroed(
            gluon_mm_fp8_blockscale_midm_num_counters_gfx950(m, n, k),
            dtype=torch.int32,
            device=A.device,
        )
        return launch_gluon_mm_fp8_blockscale_midm_gfx950(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            counters=counters,
            out=out,
        )
    if is_fp32_blockscale_decode_problem(m, n, k):
        counters = allocate_zeroed(
            gluon_mm_mxfp8_decode_num_counters_gfx950(
                m, n, k, fp32_scales=True, preshuffled=False
            ),
            dtype=torch.int32,
            device=A.device,
        )
        return launch_gluon_mm_mxfp8_decode_gfx950(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            counters=counters,
            out=out,
            B_preshuffled=None,
            allocate_partials=gluon_mm_mxfp8_decode_partial_scratch_gfx950,
        )
    rows = _fp32_full_wave_rows(m, n, k)
    if rows:
        # Whole waves of 256x256 tiles first, then the remaining rows through
        # this same selection (usually a smaller, better-filled launch).
        if out is None:
            out = torch.empty((m, n), device=A.device, dtype=out_dtype)
        elif tuple(out.shape) != (m, n):
            raise ValueError(
                f"gfx950 FP32 block-scale GEMM out must be [{m}, {n}], "
                f"got {tuple(out.shape)}"
            )
        launch_gluon_mm_mxfp8_gfx950(
            A[:rows],
            B,
            A_scales[:rows],
            B_scales,
            out_dtype,
            alpha=None,
            block_size=block_size,
            out=out[:rows],
        )
        launch_gluon_mm_fp8_blockscale_gfx950(
            A[rows:],
            B,
            A_scales[rows:],
            B_scales,
            out_dtype,
            alpha=None,
            block_size=block_size,
            out=out[rows:],
            allocate_zeroed=allocate_zeroed,
        )
        if alpha is not None:
            out.mul_(alpha.to(device=out.device, dtype=out.dtype))
        return out
    return launch_gluon_mm_mxfp8_gfx950(
        A,
        B,
        A_scales,
        B_scales,
        out_dtype,
        alpha=alpha,
        block_size=block_size,
        out=out,
    )


__all__ = [
    "FP8_CHANNEL_MIN_M",
    "shuffle_mxfp8_weight_scales",
    "supports_shuffled_mxfp8_weight_scales",
    "is_fp32_blockscale_decode_problem",
    "is_mxfp8_decode_problem",
    "is_mxfp8_prefill_problem",
    "launch_gluon_mm_fp8_blockscale_gfx950",
    "launch_gluon_mm_fp8_channel_gfx950",
    "launch_gluon_mm_mxfp8_gfx950",
    "prefers_gluon_mm_fp8_channel_gfx950",
    "quantizes_gluon_mm_fp8_blockscale_gfx950",
    "supports_gluon_mm_fp8_channel_gfx950",
    "supports_mxfp8_gemm_shape",
]
