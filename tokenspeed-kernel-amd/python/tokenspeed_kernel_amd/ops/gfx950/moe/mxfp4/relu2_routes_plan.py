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

"""Grouping of local expert routes for ``relu2_moe_routes``, for gfx950."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = ["launch_gluon_relu2_moe_routes_plan_gfx950"]


def _launch_metadata(grid, kernel, args):
    """Expose the bytes a launch moves to Proton (an upper bound: every route
    nonlocal, and every placing program counts all routes)."""
    routes = args["routes"]
    ids_bytes = args["Ids"].element_size()
    return {
        "name": kernel.name,
        "bytes": routes * args["H"] * args["Out"].element_size()
        + grid[0] * routes * ids_bytes
        + routes * 4,
    }


# `routes` follows the batch, so it must not key a compiled variant.
@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=["routes"])
def gluon_relu2_moe_routes_plan_gfx950(
    Ids,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    routes,
    expert_start,
    routes_per_program,
    H: gl.constexpr,
    EXPERTS: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_R: gl.constexpr,
    COUNT_BLOCK: gl.constexpr,
    BLOCK_H: gl.constexpr,
    VEC: gl.constexpr,
):
    """Group the local routes by expert and zero the other routes' output rows.

    Ids holds the flattened global expert ID of each route; route r is local
    when e = Ids[r] - expert_start lies in [0, EXPERTS). Program (b, c) owns
    routes R = [b * routes_per_program, (b + 1) * routes_per_program) and
    output columns C = [c * BLOCK_H, (c + 1) * BLOCK_H)::

        for r in R:                           # BLOCK_R routes a step
            if r is not local: Out[r, C] = 0
        if c == 0:
            counts[e] = local routes of expert e     # COUNT_BLOCK a step
            earlier[e] = those of them before R
            starts = exclusive_cumsum(counts)
            for r in R, in order, with local expert e:
                SortedRoutes[starts[e] + earlier[e]] = r
                earlier[e] += 1
            if b == 0:
                ExpertStarts = starts, then sum(counts)
                TileEnds = cumsum(cdiv(counts, BLOCK_M))

    Every placing program counts all the routes itself, so the order needs no
    communication between programs.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    # The [BLOCK_R, BLOCK_H] output block a step clears: a 16-byte vector a lane
    # along the columns, the waves spread over the columns first.
    COLUMN_WARPS: gl.constexpr = max(1, min(BLOCK_H // (64 * VEC), NUM_WARPS))
    clear_layout: gl.constexpr = gl.BlockedLayout(
        [1, VEC], [1, 64], [NUM_WARPS // COLUMN_WARPS, COLUMN_WARPS], [1, 0]
    )
    block = gl.program_id(0)
    first_route = block * routes_per_program
    end_route = gl.minimum(first_route + routes_per_program, routes)
    col = gl.program_id(1) * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(0, clear_layout)
    )
    step = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, clear_layout))
    zeros = gl.zeros([BLOCK_R, BLOCK_H], Out.dtype.element_ty, clear_layout)
    # Row offsets inside a BLOCK_R-route step stay below BLOCK_R * H; the
    # step's first row advances the base in int64.
    clear_offsets = step[:, None] * H + col[None, :]
    for first in range(first_route, end_route, BLOCK_R):
        route = first + step
        # No `other`: a masked-off route reads 0 and `route < end_route` drops
        # it; an `other` select after each load serializes the loads.
        expert = (
            gl.amd.cdna4.buffer_load(Ids, route, mask=route < end_route) - expert_start
        )
        nonlocal_route = (route < end_route) & ((expert < 0) | (expert >= EXPERTS))
        gl.amd.cdna4.buffer_store(
            zeros,
            Out + first.to(gl.int64) * H,
            clear_offsets,
            mask=nonlocal_route[:, None] & (col < H)[None, :],
        )
    if gl.program_id(1) == 0:
        # Vectors over every lane of the program, consecutive entries in a lane.
        expert_layout: gl.constexpr = gl.BlockedLayout(
            [max(1, BLOCK_E // (64 * NUM_WARPS))], [64], [NUM_WARPS], [0]
        )
        count_layout: gl.constexpr = gl.BlockedLayout(
            [max(1, COUNT_BLOCK // (64 * NUM_WARPS))], [64], [NUM_WARPS], [0]
        )
        # The [routes, experts] hit matrix: experts along the lanes, routes
        # along the remaining lanes and the waves.
        LANES_E: gl.constexpr = min(BLOCK_E, 64)
        rank_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1], [64 // LANES_E, LANES_E], [NUM_WARPS, 1], [1, 0]
        )
        # Every local route by expert, and those before this program's slice.
        counts = gl.zeros([BLOCK_E], gl.int32, expert_layout)
        earlier = gl.zeros([BLOCK_E], gl.int32, expert_layout)
        for first in range(0, routes, COUNT_BLOCK):
            counted = first + gl.arange(0, COUNT_BLOCK, layout=count_layout)
            counted_expert = (
                gl.amd.cdna4.buffer_load(Ids, counted, mask=counted < routes, other=-1)
                - expert_start
            )
            counted_local = (counted_expert >= 0) & (counted_expert < EXPERTS)
            binned = gl.where(counted_local, counted_expert, 0).to(gl.int32)
            counts += gl.histogram(
                binned, BLOCK_E, mask=counted_local, layout=expert_layout
            )
            earlier += gl.histogram(
                binned,
                BLOCK_E,
                mask=counted_local & (counted < first_route),
                layout=expert_layout,
            )
        experts = gl.arange(0, BLOCK_E, layout=expert_layout)
        starts = gl.cumsum(counts, 0) - counts
        if block == 0:
            gl.store(ExpertStarts + experts, starts, mask=experts < EXPERTS)
            gl.store(ExpertStarts + EXPERTS, gl.sum(counts, 0))
            tiles = (counts + BLOCK_M - 1) // BLOCK_M
            gl.store(TileEnds + experts, gl.cumsum(tiles, 0), mask=experts < EXPERTS)
        # A route's slot is its expert's start, the expert's routes before this
        # BLOCK_R-route step, and those before it within the step.
        offsets = starts + earlier
        hit_layout: gl.constexpr = gl.SliceLayout(0, rank_layout)
        hit_experts = gl.arange(0, BLOCK_E, layout=hit_layout)
        hit_local = hit_experts < EXPERTS
        for first in range(first_route, end_route, BLOCK_R):
            route = first + gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, rank_layout))
            expert = (
                gl.amd.cdna4.buffer_load(Ids, route, mask=route < end_route, other=-1)
                - expert_start
            )
            hits = ((expert[:, None] == hit_experts[None, :]) & hit_local[None, :]).to(
                gl.int32
            )
            rank = (
                gl.cumsum(hits, 0)
                - hits
                + gl.convert_layout(offsets, hit_layout)[None, :]
            )
            gl.amd.cdna4.buffer_store(
                route, SortedRoutes, gl.sum(rank * hits, 1), mask=gl.sum(hits, 1) > 0
            )
            offsets += gl.convert_layout(gl.sum(hits, 0), expert_layout)


def launch_gluon_relu2_moe_routes_plan_gfx950(
    topk_ids: torch.Tensor,
    expert_start: int,
    local_experts: int,
    block_rows: int,
    hidden: int,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group the local routes by expert in one launch.

    Args:
        topk_ids: Global int32 or int64 expert IDs [tokens, top_k], at least
            one route.
        expert_start: Global ID of the first of the local experts.
        local_experts: Number of consecutive experts owned by this rank.
        block_rows: Rows of the projection's row tiles.
        hidden: Width of the output rows.
        output_dtype: Dtype of the output rows (BF16 or FP32).

    Returns:
        The [routes, hidden] output with zeroed nonlocal rows (local rows are
        left for the down projection), int32 sorted routes [routes] (local
        routes first), expert starts [local_experts + 1], and the exclusive
        tile end [local_experts] of each expert in the grid of block_rows-row
        tiles.
    """
    routes = topk_ids.numel()
    if routes == 0:
        raise ValueError("planning expert routes needs at least one route")
    # The kernel reads the IDs through 32-bit buffer byte offsets.
    if routes * topk_ids.element_size() >= 2**31:
        raise ValueError("expert IDs exceed the 2 GiB a buffer offset reaches")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert IDs must be int32 or int64")
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expert route outputs must be BF16 or FP32")
    device = topk_ids.device
    outputs = torch.empty((routes, hidden), dtype=output_dtype, device=device)
    sorted_routes = torch.empty(routes, dtype=torch.int32, device=device)
    starts = torch.empty(local_experts + 1, dtype=torch.int32, device=device)
    tile_ends = torch.empty(local_experts, dtype=torch.int32, device=device)
    # Every program counts all routes, so capping them at 256 keeps the plan
    # linear in the route count; prefill-size batches count on more warps.
    count_block, num_warps = (512, 4) if routes <= 4096 else (2048, 8)
    # Routes a program places per step, and output columns a program zeroes.
    block_routes, block_hidden = 32, 1024
    steps = triton.cdiv(routes, block_routes)
    routes_per_program = triton.cdiv(steps, min(steps, 256)) * block_routes
    grid = (triton.cdiv(routes, routes_per_program), triton.cdiv(hidden, block_hidden))
    gluon_relu2_moe_routes_plan_gfx950[grid](
        topk_ids.reshape(-1).contiguous(),
        sorted_routes,
        starts,
        tile_ends,
        outputs,
        routes,
        expert_start,
        routes_per_program,
        H=hidden,
        EXPERTS=local_experts,
        BLOCK_E=triton.next_power_of_2(local_experts),
        BLOCK_M=block_rows,
        BLOCK_R=block_routes,
        COUNT_BLOCK=count_block,
        BLOCK_H=block_hidden,
        # A 16-byte vector of output columns a lane.
        VEC=16 // outputs.element_size(),
        num_warps=num_warps,
    )
    return outputs, sorted_routes, starts, tile_ends
