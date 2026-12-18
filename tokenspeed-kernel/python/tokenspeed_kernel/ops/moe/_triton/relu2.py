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

"""Squared-ReLU expert routes, with BF16 inputs and BF16 or MXFP4 weights."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.moe._triton.mxfp4 import _upcast_mxfp4_tile
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _route_projection(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    EXPERTS: tl.constexpr,
    ROUTES_PER_INPUT: tl.constexpr,
    APPLY_RELU2: tl.constexpr,
    MXFP4: tl.constexpr,
    DOT_SCALED: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Project local expert routes into their original output rows.

    SortedRoutes lists flattened route indices in order of global expert ID.
    ExpertStarts[e] and ExpertStarts[e + 1] delimit local expert e's slice.
    TileEnds[e] is its exclusive end in the grid of BLOCK_M-row tiles.
    Route r reads X[r // ROUTES_PER_INPUT]. The up projection shares each input
    row across top_k routes and applies squared ReLU after BF16 rounding.
    The down projection reads one activation row per route.
    DOT_SCALED multiplies BF16 inputs by the packed MXFP4 tile directly; the
    hardware upcast gives the same BF16 weights as _upcast_mxfp4_tile.
    """
    tile = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, BLOCK_E)
    tile_ends = tl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    expert = tl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(tl.int32), 0)
    if expert < EXPERTS:
        first_tile = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        row = (
            tl.load(ExpertStarts + expert)
            + (tile - first_tile) * BLOCK_M
            + tl.arange(0, BLOCK_M)
        )
        row_mask = row < tl.load(ExpertStarts + expert + 1)
        route = tl.load(SortedRoutes + row, mask=row_mask, other=0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        x_base = X + (route // ROUTES_PER_INPUT)[:, None] * K
        # An expert-major weight can span more than 2^31 elements.
        weight_row = expert.to(tl.int64) * N + col
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for block in range(tl.cdiv(K, BLOCK_K)):
            k = block * BLOCK_K + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_base + k[None, :], mask=row_mask[:, None] & (k < K)[None, :], other=0
            )
            if MXFP4:
                byte = block * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
                group = block * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
                packed = tl.load(
                    W + weight_row[:, None] * (K // 2) + byte[None, :],
                    mask=(col < N)[:, None] & (byte < K // 2)[None, :],
                    other=0,
                )
                scales = tl.load(
                    S + weight_row[:, None] * (K // 32) + group[None, :],
                    mask=(col < N)[:, None] & (group < K // 32)[None, :],
                    other=0,
                )
                if DOT_SCALED:
                    acc = tl.dot_scaled(
                        x, None, "bf16", tl.trans(packed), scales, "e2m1", acc
                    )
                else:
                    weight = tl.trans(
                        _upcast_mxfp4_tile(packed, scales).to(tl.bfloat16)
                    )
                    acc = tl.dot(x, weight, acc)
            else:
                weight = tl.load(
                    W
                    + expert.to(tl.int64) * (K * N)
                    + k[:, None].to(tl.int64) * N
                    + col[None, :],
                    mask=(k < K)[:, None] & (col < N)[None, :],
                    other=0,
                )
                acc = tl.dot(x, weight, acc)
        if APPLY_RELU2:
            positive = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
            acc = positive * positive
        tl.store(
            Out + route[:, None] * N + col[None, :],
            acc,
            mask=row_mask[:, None] & (col < N)[None, :],
        )


def _launch_config(routes: int, mxfp4: bool) -> tuple[int, int, int, dict]:
    """BLOCK_M, BLOCK_N, BLOCK_K and launch options for ``routes`` total routes."""
    if mxfp4 and current_platform().is_cdna4:
        # Measured on MI355X for Ergo's EP8 shard (32 of 256 experts, H=8192,
        # I=4096, top-8) with the scaled MFMA path.
        options = {"DOT_SCALED": True, "num_warps": 4, "matrix_instr_nonkdim": 16}
        if routes <= 1024:
            return 16, 64, 256, options
        if routes <= 8192:
            return 32, 128, 256, options
        return 128, 256, 128, options
    return 16, 64, 64, {"DOT_SCALED": False}


@register_kernel(
    "moe",
    "relu2_routes",
    name="triton_relu2_moe_routes",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    priority=Priority.PORTABLE,
)
def triton_relu2_moe_routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute unweighted squared-ReLU projections for selected routes.

    E is the number of experts owned by this rank, H the hidden width, and I
    the intermediate width of its tensor-parallel shard.

    Args:
        x: Contiguous BF16 input of shape [tokens, H].
        topk_ids: Global expert IDs of shape [tokens, top_k], in route order.
        expert_start: Global ID of the first of the E consecutive local experts.
        up: BF16 weights [E, H, I] or packed MXFP4 bytes [E, I, H / 2].
        down: BF16 weights [E, I, H] or packed MXFP4 bytes [E, H, I / 2].
        up_scale: E8M0 scale bytes [E, I, H / 32] for MXFP4, or None for BF16.
        down_scale: E8M0 scale bytes [E, H, I / 32] for MXFP4, or None for BF16.
        output_dtype: BF16 for complete projections or FP32 for TP partials.

    Returns:
        Contiguous [tokens * top_k, H] projections in flattened route order.
        Rows for experts owned by another rank are zero-filled.
    """
    routes = topk_ids.numel()
    hidden = x.size(1)
    local_experts = up.size(0)
    intermediate = up.size(1) if up_scale is not None else up.size(2)
    # Nonlocal routes have zero contribution on this EP rank.
    outputs = torch.zeros((routes, hidden), dtype=output_dtype, device=x.device)
    if routes == 0:
        return outputs
    block_rows, block_n, block_k, options = _launch_config(routes, up_scale is not None)
    ids, sorted_routes = topk_ids.flatten().sort()
    experts = torch.arange(
        expert_start, expert_start + local_experts + 1, device=x.device, dtype=ids.dtype
    )
    starts = torch.searchsorted(ids, experts)
    counts = starts.diff()
    tile_ends = ((counts + block_rows - 1) // block_rows).cumsum(0)
    # Each nonempty expert has at most one partial tile. A static upper bound
    # keeps the launch graph-capturable even when routes change every step.
    tile_bound = min(routes, routes // block_rows + local_experts)
    activated = torch.empty((routes, intermediate), device=x.device, dtype=x.dtype)
    for inp, w, scale, out, routes_per_input, relu2 in (
        (x, up, up_scale, activated, topk_ids.size(1), True),
        (activated, down, down_scale, outputs, 1, False),
    ):
        _route_projection[(tile_bound, triton.cdiv(out.size(1), block_n))](
            inp,
            w,
            scale,
            sorted_routes,
            starts,
            tile_ends,
            out,
            N=out.size(1),
            K=inp.size(1),
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=routes_per_input,
            APPLY_RELU2=relu2,
            MXFP4=scale is not None,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            **options,
        )
    return outputs


@triton.jit
def _expert_norm_combine(
    Routes,
    Ids,
    Weights,
    Scales,
    Out,
    EPS: tl.constexpr,
    START: tl.constexpr,
    EXPERTS: tl.constexpr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normalize expert routes and sum their weighted outputs per token.

    Route r = token * TOP_K + slot indexes a row of Routes and the matching
    entries in flattened Ids and Weights. Only experts in the local range
    [START, START + EXPERTS) contribute. Each row rounds to BF16 before RMS
    normalization across H channels in FP32. Apply the per-channel gain at
    Scales[expert_id - START] and round to BF16 before weighting. Accumulate
    the weighted rows in slot order into the FP32 output Out[token].
    """
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in range(TOP_K):
        route = token * TOP_K + slot
        expert = tl.load(Ids + route) - START
        if (expert >= 0) & (expert < EXPERTS):
            # A TP reduction can supply FP32 partial projections; the full
            # down projection rounds to BF16 before the per-expert RMSNorm.
            row = (
                tl.load(Routes + route * H + col, mask=col < H, other=0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            gamma = tl.load(
                Scales + expert.to(tl.int64) * H + col, mask=col < H, other=0
            )
            normalized = (row * tl.rsqrt(tl.sum(row * row, 0) / H + EPS) * gamma).to(
                tl.bfloat16
            )
            total += normalized.to(tl.float32) * tl.load(Weights + route)
    tl.store(Out + token * H + col, total, mask=col < H)


@register_kernel(
    "moe",
    "expert_norm_combine",
    name="triton_expert_norm_combine",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_expert_norm_combine(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    expert_start: int,
    eps: float,
) -> torch.Tensor:
    """Normalize complete expert outputs and sum their weighted contributions.

    Args:
        routes: Contiguous BF16 or FP32 down projections [tokens * top_k, hidden].
            Completed FP32 TP sums round to BF16 before normalization.
        ids: Global int32 or int64 expert IDs [tokens, top_k].
        weights: BF16 or FP32 routing coefficients [tokens, top_k].
        scale: FP32 RMSNorm gains [experts, hidden]. Row zero corresponds to
            expert_start; IDs outside this table contribute zero.
        expert_start: First global expert ID represented in scale.
        eps: Term added to each route's mean square before normalization.

    Returns:
        FP32 [tokens, hidden] weighted sum over the experts represented on this rank.
    """
    hidden = scale.size(1)
    outputs = torch.empty(
        (ids.size(0), hidden), dtype=torch.float32, device=routes.device
    )
    if ids.size(0):
        _expert_norm_combine[(ids.size(0),)](
            routes,
            ids,
            weights,
            scale,
            outputs,
            EPS=eps,
            START=expert_start,
            EXPERTS=scale.size(0),
            H=hidden,
            TOP_K=ids.size(1),
            BLOCK=triton.next_power_of_2(hidden),
            enable_fp_fusion=False,
        )
    return outputs
