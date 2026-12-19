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

"""Grouping of local expert routes for ``relu2_moe_routes``, for gfx950.

One launch produces the routes of the local experts sorted by expert and then
by route index, each expert's start in that order and its exclusive end in the
grid of row tiles, and zeroed output rows for the routes of other ranks'
experts.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = ["plan_relu2_routes_gfx950"]

_WAVE = 64
# Routes a program places per step, the program cap, and the output columns
# a program zeroes.
_BLOCK_ROUTES = 32
_MAX_PROGRAMS = 256
_BLOCK_HIDDEN = 1024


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


@gluon.constexpr_function
def _zero_layout(vec, block_h, num_warps):
    """``[routes, columns]`` zero tile: a 16-byte vector a lane along the
    columns, the waves spread over the columns first."""
    column_warps = max(1, min(block_h // (_WAVE * vec), num_warps))
    return gl.BlockedLayout(
        [1, vec], [1, _WAVE], [num_warps // column_warps, column_warps], [1, 0]
    )


@gluon.constexpr_function
def _vector_layout(block, num_warps):
    """A ``[block]`` tensor over every lane of the program, consecutive
    entries in a lane (one a lane when ``block`` is smaller)."""
    return gl.BlockedLayout(
        [max(1, block // (_WAVE * num_warps))], [_WAVE], [num_warps], [0]
    )


@gluon.constexpr_function
def _rank_layout(block_e, num_warps):
    """``[routes, experts]`` hit matrix: experts along the lanes, routes along
    lanes and waves."""
    lanes_e = min(block_e, _WAVE)
    return gl.BlockedLayout([1, 1], [_WAVE // lanes_e, lanes_e], [num_warps, 1], [1, 0])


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

    Ids holds the flattened global expert ID of each of the routes. Program b
    owns routes [b * routes_per_program, (b + 1) * routes_per_program).
    Program (b, c) zeroes columns [c * BLOCK_H, (c + 1) * BLOCK_H) of the H-wide
    Out rows of its nonlocal routes. Program (b, 0) also places its local routes
    into SortedRoutes, ordered by local expert and then by route index. It
    counts all routes, COUNT_BLOCK at a time, to find the expert boundaries, so
    the order needs no communication between programs. Program (0, 0) also
    writes ExpertStarts (EXPERTS + 1 entries) and TileEnds, each expert's
    exclusive end in the grid of BLOCK_M-row tiles.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    zero_layout: gl.constexpr = _zero_layout(VEC, BLOCK_H, NUM_WARPS)
    block = gl.program_id(0)
    first_route = block * routes_per_program
    end_route = gl.minimum(first_route + routes_per_program, routes)
    col = gl.program_id(1) * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(0, zero_layout)
    )
    step = gl.arange(0, BLOCK_R, layout=gl.SliceLayout(1, zero_layout))
    zeros = gl.zeros([BLOCK_R, BLOCK_H], Out.dtype.element_ty, zero_layout)
    # Row offsets inside a BLOCK_R-route step stay below BLOCK_R * H; the
    # step's first row advances the base in int64.
    tile = step[:, None] * H + col[None, :]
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
            tile,
            mask=nonlocal_route[:, None] & (col < H)[None, :],
        )
    if gl.program_id(1) == 0:
        expert_layout: gl.constexpr = _vector_layout(BLOCK_E, NUM_WARPS)
        count_layout: gl.constexpr = _vector_layout(COUNT_BLOCK, NUM_WARPS)
        rank_layout: gl.constexpr = _rank_layout(BLOCK_E, NUM_WARPS)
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


def plan_relu2_routes_gfx950(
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
    # Every program counts all routes, so the program cap keeps the plan
    # linear in the route count; prefill-size batches count on more warps.
    count_block, num_warps = (512, 4) if routes <= 4096 else (2048, 8)
    steps = triton.cdiv(routes, _BLOCK_ROUTES)
    routes_per_program = triton.cdiv(steps, min(steps, _MAX_PROGRAMS)) * _BLOCK_ROUTES
    grid = (triton.cdiv(routes, routes_per_program), triton.cdiv(hidden, _BLOCK_HIDDEN))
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
        BLOCK_R=_BLOCK_ROUTES,
        COUNT_BLOCK=count_block,
        BLOCK_H=_BLOCK_HIDDEN,
        # A 16-byte vector of output columns a lane.
        VEC=16 // outputs.element_size(),
        num_warps=num_warps,
    )
    return outputs, sorted_routes, starts, tile_ends
