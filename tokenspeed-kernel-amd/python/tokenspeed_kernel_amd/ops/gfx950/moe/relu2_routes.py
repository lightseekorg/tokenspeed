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

"""Squared-ReLU expert routes with MXFP4 weights and BF16 inputs, for gfx950.

A program projects one row tile of an expert's routes onto one block of
output columns. Each packed weight tile is upcast to BF16 with its E8M0 scales
by the gfx950 scaled conversion and multiplied with the BF16 input tile by a
BF16 MFMA, accumulating in FP32 in K order as the portable Triton kernel
(``tokenspeed_kernel/ops/moe/_triton/relu2.py``) does, so the projections match
it bit for bit. Weight, scale and input tiles stream into LDS with
direct-to-LDS loads, ``STAGES`` K blocks in flight. The up projection stores
its activations in plan order, so the down projection reads a tile's rows
from one int64 base.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (
    launch_gluon_relu2_moe_routes_plan_gfx950,
)

__all__ = ["launch_gluon_relu2_moe_routes_gfx950"]

_MX_BLOCK = gl.constexpr(32)


def _launch_metadata(grid, kernel, args):
    """Expose the weight bytes of the projection to Proton, as an upper
    bound: every program of the static grid streams its weight tile."""
    k = args["K"]
    return {
        "name": kernel.name,
        "bytes": grid[0] * args["BLOCK_N"] * (k // 2 + k // 32),
    }


@gluon.constexpr_function
def _log2(n):
    return int(math.log2(n))


@gluon.constexpr_function
def _packed_layouts(block_n, block_bytes, num_warps):
    """Return the direct-to-LDS load layout and the LDS layout of a
    [block_n, block_bytes] packed weight tile.

    A lane copies 16 bytes; the lanes of a wave cover whole rows and the rows
    one copy writes sit next to each other in LDS, so every copy lands as one
    1 KiB run. The low row bits go to the waves and then to the copies, and
    8 bytes of padding a KiB spread the operand reads over the banks.
    """
    byte_bits = _log2(block_bytes)
    warp_bits = _log2(num_warps)
    lane_byte_bits = byte_bits - 4
    lane_row_bits = 6 - lane_byte_bits
    reg_row_bits = _log2(block_n) - warp_bits - lane_row_bits
    reg_rows = [[1 << (warp_bits + i), 0] for i in range(reg_row_bits)]
    lane_rows = [[1 << (warp_bits + reg_row_bits + i), 0] for i in range(lane_row_bits)]
    warps = [[1 << i, 0] for i in range(warp_bits)]
    load = gl.DistributedLinearLayout(
        [[0, 1 << i] for i in range(4)] + reg_rows,
        [[0, 16 << i] for i in range(lane_byte_bits)] + lane_rows,
        warps,
        [],
        [block_n, block_bytes],
    )
    shared = gl.PaddedSharedLayout(
        [[1024, 8]],
        [[0, 1 << i] for i in range(byte_bits)] + lane_rows + warps + reg_rows,
        [],
        [block_n, block_bytes],
    )
    return load, shared


@gluon.constexpr_function
def _input_layouts(block_k, block_m, num_warps):
    """Return the direct-to-LDS load layout and the LDS layout of a
    [block_k, block_m] BF16 input tile (column m is one route's input row).

    A lane copies 8 consecutive K elements; a copy writes 512 contiguous
    elements of one or two routes, padded after every 512.
    """
    k_bits = _log2(block_k)
    warp_bits = _log2(num_warps)
    lane_k_bits = min(k_bits - 3, 6)
    lane_m_bits = 6 - lane_k_bits
    reg_m_bits = _log2(block_m) - warp_bits - lane_m_bits
    reg_m = [[0, 1 << (warp_bits + i)] for i in range(reg_m_bits)]
    lane_m = [[0, 1 << (warp_bits + reg_m_bits + i)] for i in range(lane_m_bits)]
    warps = [[0, 1 << i] for i in range(warp_bits)]
    load = gl.DistributedLinearLayout(
        [[1 << i, 0] for i in range(3)] + reg_m,
        [[8 << i, 0] for i in range(lane_k_bits)] + lane_m,
        warps,
        [],
        [block_k, block_m],
    )
    shared = gl.PaddedSharedLayout(
        [[512, 16 if block_m == 16 else 8]],
        [[1 << i, 0] for i in range(k_bits)] + lane_m + warps + reg_m,
        [],
        [block_k, block_m],
    )
    return load, shared


@gluon.constexpr_function
def _scale_layout(block_n, groups, instr_m, num_warps):
    """Return the register layout a [block_n, groups] E8M0 scale tile is read
    from LDS in.

    It is the scaled upcast's operand layout for one scale per 32 elements:
    a lane holds every scale of the weight row whose MFMA operand it holds.
    """
    warp_bits = _log2(num_warps)
    lane_bits = _log2(instr_m)
    reg_row_bits = _log2(block_n) - lane_bits - warp_bits
    return gl.DistributedLinearLayout(
        [[0, 1 << i] for i in range(_log2(groups))]
        + [[instr_m * num_warps << i, 0] for i in range(reg_row_bits)],
        [[1 << i, 0] for i in range(lane_bits)] + [[0, 0]] * (6 - lane_bits),
        [[instr_m << i, 0] for i in range(warp_bits)],
        [],
        [block_n, groups],
    )


@gluon.jit
def _copy_block(
    w_ptr,
    w_offsets,
    w_bytes,
    s_ptr,
    s_offsets,
    s_groups,
    x_ptr,
    x_offsets,
    x_cols_ok,
    x_k,
    w_slot,
    s_slot,
    x_slot,
    block,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Start the direct-to-LDS copies of K block ``block``'s weight, scale
    and input tiles into one stage.

    Masked lanes read out of bounds, which the buffer loads turn into zeros
    in LDS, so a K tail stays zero in every operand; only a partial last
    block masks K. Input columns of absent routes feed only accumulator
    columns that are never stored.
    """
    byte0 = block * (BLOCK_K // 2)
    group0 = block * (BLOCK_K // _MX_BLOCK)
    k0 = block * BLOCK_K
    if K % BLOCK_K == 0:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w_slot, w_ptr, w_offsets + byte0)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_slot, s_ptr, s_offsets + group0)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            x_slot, x_ptr, x_offsets + k0, mask=x_cols_ok[None, :]
        )
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            w_slot, w_ptr, w_offsets + byte0, mask=(w_bytes < K // 2 - byte0)[None, :]
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            s_slot,
            s_ptr,
            s_offsets + group0,
            mask=(s_groups < K // _MX_BLOCK - group0)[None, :],
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            x_slot,
            x_ptr,
            x_offsets + k0,
            mask=(x_k < K - k0)[:, None] & x_cols_ok[None, :],
        )


@gluon.jit
def _read_stage(
    w_slot,
    s_slot,
    x_slot,
    DOT_PACKED: gl.constexpr,
    SCALES: gl.constexpr,
    DOT_X: gl.constexpr,
):
    """Read one stage's packed weights, scales and inputs from LDS."""
    return w_slot.load(DOT_PACKED), s_slot.load(SCALES), x_slot.load(DOT_X)


@gluon.jit
def _accumulate(acc, packed, scales, x):
    """Upcast the packed weights with their scales and accumulate one block."""
    weight = gl.amd.cdna4.scaled_upcast(packed, scales, gl.bfloat16, axis=1)
    return gl.amd.cdna4.mfma(weight, x, acc)


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_relu2_moe_routes_gfx950(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: gl.constexpr,
    K: gl.constexpr,
    EXPERTS: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    UP: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    INSTR_M: gl.constexpr,
    COPY_FIRST: gl.constexpr,
):
    """Project one row tile of a local expert's routes onto BLOCK_N columns.

    SortedRoutes lists flattened route indices in order of local expert (the
    plan order). ExpertStarts[e] and ExpertStarts[e + 1] delimit local expert
    e's slice, and TileEnds[e] is its exclusive end in the grid of
    BLOCK_M-row tiles. W holds packed MXFP4 weights [EXPERTS, N, K / 2] and S
    their E8M0 scales [EXPERTS, N, K / 32]; N is a multiple of BLOCK_N and K
    of 128. The up projection (UP) reads route r's input row
    X[r // ROUTES_PER_INPUT], squares the BF16-rounded projection's positive
    part and stores the rows in plan order; the down projection reads X's
    rows in plan order and stores route r's row at Out[r]. Out rows are
    written in Out's dtype. COPY_FIRST starts each step's copies before
    reading its stage from LDS, instead of after.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    N_BLOCKS: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    K_BLOCKS: gl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // _MX_BLOCK
    # Programs run tile-major so the active tiles, which come first, are
    # dispatched before the trailing programs of the static grid bound exit.
    tile = gl.program_id(0) // N_BLOCKS
    lookup: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    experts = gl.arange(0, BLOCK_E, layout=lookup)
    tile_ends = gl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    # The expert and the first row set buffer bases, which must be provably
    # wave-uniform, or every buffer load runs in a readfirstlane loop.
    expert = wave_uniform_i32(
        gl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(gl.int32), 0)
    )
    if expert < EXPERTS:
        first_tile = gl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        first_row = wave_uniform_i32(
            gl.load(ExpertStarts + expert) + (tile - first_tile) * BLOCK_M
        )
        end_row = gl.load(ExpertStarts + expert + 1)
        col0 = gl.program_id(0) % N_BLOCKS * BLOCK_N

        # Transposed MFMA: weight columns are the accumulator's rows, split
        # across the warps.
        mfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[INSTR_M, INSTR_M, 512 // INSTR_M],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1],
        )
        dot_packed: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=mfma, k_width=4
        )
        dot_x: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=mfma, k_width=8
        )
        packed_layouts: gl.constexpr = _packed_layouts(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
        input_layouts: gl.constexpr = _input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
        scale_layout: gl.constexpr = _scale_layout(BLOCK_N, GROUPS, INSTR_M, NUM_WARPS)
        w_load: gl.constexpr = packed_layouts[0]
        x_load: gl.constexpr = input_layouts[0]
        # 4 scale bytes a lane: K % 128 == 0 keeps each scale row 4-byte aligned.
        s_load: gl.constexpr = gl.BlockedLayout(
            [1, 4], [64 // (GROUPS // 4), GROUPS // 4], [NUM_WARPS, 1], [1, 0]
        )

        # Offsets inside one expert's weights fit int32; the expert-major
        # bank can exceed 2^31 bytes, so its base moves in int64.
        w_ptr = W + expert.to(gl.int64) * (N * (K // 2))
        s_ptr = S + expert.to(gl.int64) * (N * (K // _MX_BLOCK))
        w_cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, w_load))
        w_bytes = gl.arange(0, BLOCK_BYTES, layout=gl.SliceLayout(0, w_load))
        w_offsets = w_cols[:, None] * (K // 2) + w_bytes[None, :]
        s_cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
        s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
        s_offsets = s_cols[:, None] * (K // _MX_BLOCK) + s_groups[None, :]

        x_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
        x_cols_ok = first_row + x_m < end_row
        x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
        if UP:
            # The launcher keeps X below 2 GiB, the buffer loads' range.
            x_ptr = X
            x_route = gl.load(SortedRoutes + first_row + x_m, mask=x_cols_ok, other=0)
            x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * K + x_k[:, None]
        else:
            x_ptr = X + first_row.to(gl.int64) * K
            x_offsets = x_m[None, :] * K + x_k[:, None]

        w_smem = gl.allocate_shared_memory(
            W.dtype.element_ty, [STAGES, BLOCK_N, BLOCK_BYTES], packed_layouts[1]
        )
        s_smem = gl.allocate_shared_memory(
            S.dtype.element_ty,
            [STAGES, BLOCK_N, GROUPS],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        )
        x_smem = gl.allocate_shared_memory(
            X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
        )
        for stage in gl.static_range(STAGES - 1):
            if stage < K_BLOCKS:
                _copy_block(
                    w_ptr,
                    w_offsets,
                    w_bytes,
                    s_ptr,
                    s_offsets,
                    s_groups,
                    x_ptr,
                    x_offsets,
                    x_cols_ok,
                    x_k,
                    w_smem.index(stage),
                    s_smem.index(stage),
                    x_smem.index(stage),
                    stage,
                    K,
                    BLOCK_K,
                )
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.zeros([BLOCK_N, BLOCK_M], gl.float32, mfma)
        # Each iteration starts one block's copies and the last STAGES - 1
        # blocks run after the loop, so every wait counts a fixed number.
        for block in range(K_BLOCKS - (STAGES - 1)):
            # The compiler's barrier after the wait also guards the stage that
            # the next copies overwrite.
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
            ahead = block + STAGES - 1
            if COPY_FIRST:
                _copy_block(
                    w_ptr,
                    w_offsets,
                    w_bytes,
                    s_ptr,
                    s_offsets,
                    s_groups,
                    x_ptr,
                    x_offsets,
                    x_cols_ok,
                    x_k,
                    w_smem.index(ahead % STAGES),
                    s_smem.index(ahead % STAGES),
                    x_smem.index(ahead % STAGES),
                    ahead,
                    K,
                    BLOCK_K,
                )
                gl.amd.cdna4.async_copy.commit_group()
            packed, scales, x = _read_stage(
                w_smem.index(block % STAGES),
                s_smem.index(block % STAGES),
                x_smem.index(block % STAGES),
                dot_packed,
                scale_layout,
                dot_x,
            )
            if not COPY_FIRST:
                _copy_block(
                    w_ptr,
                    w_offsets,
                    w_bytes,
                    s_ptr,
                    s_offsets,
                    s_groups,
                    x_ptr,
                    x_offsets,
                    x_cols_ok,
                    x_k,
                    w_smem.index(ahead % STAGES),
                    s_smem.index(ahead % STAGES),
                    x_smem.index(ahead % STAGES),
                    ahead,
                    K,
                    BLOCK_K,
                )
                gl.amd.cdna4.async_copy.commit_group()
            acc = _accumulate(acc, packed, scales, x)
        for tail in gl.static_range(STAGES - 1):
            if K_BLOCKS - (STAGES - 1) + tail >= 0:
                gl.amd.cdna4.async_copy.wait_group(STAGES - 2 - tail)
                packed, scales, x = _read_stage(
                    w_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                    s_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                    x_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                    dot_packed,
                    scale_layout,
                    dot_x,
                )
                acc = _accumulate(acc, packed, scales, x)

        if UP:
            positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
            acc = positive * positive
        # Store four consecutive columns of one route a lane.
        store: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [1, NUM_WARPS], [0, 1])
        result = gl.convert_layout(acc.to(Out.dtype.element_ty), store)
        rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, store))
        rows_ok = rows < end_row
        if UP:
            out_rows = rows.to(gl.int64)
        else:
            out_rows = gl.load(SortedRoutes + rows, mask=rows_ok, other=0).to(gl.int64)
        cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, store))
        gl.store(
            Out + out_rows[None, :] * N + cols[:, None],
            result,
            mask=rows_ok[None, :] & (cols < N)[:, None],
        )


def launch_gluon_relu2_moe_routes_gfx950(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute unweighted squared-ReLU projections of MXFP4 expert routes.

    E is the number of experts owned by this rank, H the hidden width, and I
    the intermediate width of its tensor-parallel shard; H and I are
    multiples of 128, so each weight row's scales start 4-byte aligned for
    the direct-to-LDS copies.

    Args:
        x: Contiguous BF16 input [tokens, H], smaller than 2 GiB.
        topk_ids: Global expert IDs [tokens, top_k], in route order.
        expert_start: Global ID of the first of the E consecutive local experts.
        up: Packed MXFP4 bytes [E, I, H / 2].
        down: Packed MXFP4 bytes [E, H, I / 2].
        up_scale: E8M0 scale bytes [E, I, H / 32].
        down_scale: E8M0 scale bytes [E, H, I / 32].
        output_dtype: BF16 for complete projections or FP32 for TP partials.

    Returns:
        Contiguous [tokens * top_k, H] projections in flattened route order,
        bit for bit the Triton kernel's. Rows for experts owned by another
        rank are zero-filled.
    """
    routes = topk_ids.numel()
    hidden = x.size(1)
    local_experts, intermediate = up.size(0), up.size(1)
    # 128-aligned widths also make every output width a multiple of the
    # tiles' BLOCK_N, so only K tails are masked.
    if hidden % 128 or intermediate % 128:
        raise ValueError(
            "Gluon relu2 routes need hidden and intermediate widths divisible by 128"
        )
    # The up projection gathers rows of x with 32-bit buffer offsets.
    if x.numel() * x.element_size() >= 2**31:
        raise ValueError("Gluon relu2 routes need an input x smaller than 2 GiB")
    if routes == 0:
        return torch.empty((0, hidden), dtype=output_dtype, device=x.device)
    # Taller row tiles once an expert's routes span several 16-row tiles, each
    # streaming its weights: past 3072 routes over 256 experts.
    block_rows = 16 if routes <= 3072 else 32 if routes <= 4096 else 64
    outputs, sorted_routes, starts, tile_ends = (
        launch_gluon_relu2_moe_routes_plan_gfx950(
            topk_ids, expert_start, local_experts, block_rows, hidden, output_dtype
        )
    )
    # The activations in plan order, at most one row a route.
    activated = torch.empty((routes, intermediate), device=x.device, dtype=x.dtype)
    # Each nonempty expert has at most one partial tile. A static upper bound
    # keeps the launch graph-capturable even when routes change every step.
    tile_bound = min(routes, routes // block_rows + local_experts)
    # (BLOCK_N, BLOCK_K, STAGES, COPY_FIRST) of the up and down projections.
    up_tile, down_tile = {
        16: ((64, 512, 2, True), (128, 256, 3, False)),
        32: ((128, 256, 2, False), (128, 256, 2, False)),
        64: ((128, 128, 2, False), (128, 128, 2, False)),
    }[block_rows]
    for inp, w, scale, dst, up_projection, tiles in (
        (x, up, up_scale, activated, True, up_tile),
        (activated, down, down_scale, outputs, False, down_tile),
    ):
        block_n, block_k, stages, copy_first = tiles
        gluon_relu2_moe_routes_gfx950[
            (tile_bound * triton.cdiv(dst.size(1), block_n),)
        ](
            inp,
            w,
            scale,
            sorted_routes,
            starts,
            tile_ends,
            dst,
            N=dst.size(1),
            K=inp.size(1),
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=topk_ids.size(1),
            UP=up_projection,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            STAGES=stages,
            # 16x16x32 MFMAs for 16- and 32-row tiles, 32x32x16 for 64-row tiles.
            INSTR_M=32 if block_rows == 64 else 16,
            COPY_FIRST=copy_first,
            num_warps=4,
            **extern_compile_options(),
        )
    return outputs
