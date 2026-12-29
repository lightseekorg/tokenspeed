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

"""Squared-ReLU and tanh-clamped squared-ReLU expert routes and MoE apply.

Supports BF16 inputs with BF16 or packed MXFP4 weights. The portable Triton
``clamped_relu2`` ``moe.apply`` kernel serves SM90 (Hopper), AMD, and serves as
the GPU reference for Blackwell's FlashInfer CuTe-DSL W4A8 kernel.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.ops.activation.triton import tanh_softcap_scalars
from tokenspeed_kernel.ops.moe._triton.common import _validate_topk
from tokenspeed_kernel.ops.moe._triton.mxfp4 import _upcast_mxfp4_tile
from tokenspeed_kernel.platform import CapabilityRequirement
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
    clamp_scale,
    inv_clamp_scale,
    N: tl.constexpr,
    K: tl.constexpr,
    EXPERTS: tl.constexpr,
    ROUTES_PER_INPUT: tl.constexpr,
    APPLY_RELU2: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    MXFP4: tl.constexpr,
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
    row across top_k routes and applies (optionally tanh-clamped) squared ReLU
    after BF16 rounding. The down projection reads one activation row per route.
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
                weight = tl.trans(_upcast_mxfp4_tile(packed, scales).to(tl.bfloat16))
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
            val = acc.to(tl.bfloat16).to(tl.float32)
            if HAS_CLAMP:
                # NemoChonk's MoE rounds the clamped activation to BF16
                # before relu and squaring.
                val = (
                    (clamp_scale * libdevice.tanh(val * inv_clamp_scale))
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
            positive = tl.maximum(val, 0.0)
            acc = positive * positive
        tl.store(
            Out + route[:, None] * N + col[None, :],
            acc,
            mask=row_mask[:, None] & (col < N)[None, :],
        )


def _relu2_routes_impl(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    output_dtype: torch.dtype,
    *,
    clamp_scale: float | None,
) -> torch.Tensor:
    routes = topk_ids.numel()
    hidden = x.size(1)
    local_experts = up.size(0)
    intermediate = up.size(1) if up_scale is not None else up.size(2)
    # Nonlocal routes have zero contribution on this EP rank.
    outputs = torch.zeros((routes, hidden), dtype=output_dtype, device=x.device)
    if routes == 0:
        return outputs
    if clamp_scale is None:
        cap32, inv_cap = 1.0, 1.0
    else:
        inv_cap, cap32 = tanh_softcap_scalars(float(clamp_scale))
    block_rows = 16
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
        _route_projection[(tile_bound, triton.cdiv(out.size(1), 64))](
            inp,
            w,
            scale,
            sorted_routes,
            starts,
            tile_ends,
            out,
            cap32,
            inv_cap,
            N=out.size(1),
            K=inp.size(1),
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=routes_per_input,
            APPLY_RELU2=relu2,
            HAS_CLAMP=relu2 and clamp_scale is not None,
            MXFP4=scale is not None,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            BLOCK_N=64,
            BLOCK_K=64,
        )
    return outputs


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
    return _relu2_routes_impl(
        x,
        topk_ids,
        expert_start,
        up,
        down,
        up_scale,
        down_scale,
        output_dtype,
        clamp_scale=None,
    )


@triton.jit(do_not_specialize=["expert_start", "local_experts"])
def _weighted_route_combine(
    Routes,
    Ids,
    Weights,
    Out,
    expert_start,
    local_experts,
    N: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Weighted FP32 sum of local route rows in slot order, rounded once on store."""
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        route = token * TOP_K + slot
        expert = tl.load(Ids + route) - expert_start
        if (expert >= 0) & (expert < local_experts):
            row = tl.load(Routes + route * N + col, mask=mask, other=0.0).to(tl.float32)
            weight = tl.load(Weights + route).to(tl.float32)
            acc += row * weight
    tl.store(Out + token * N + col, acc.to(Out.dtype.element_ty), mask=mask)


def _positive_clamped_relu2_limit(w: torch.nn.Module) -> float:
    limit = w.activation_clamped_relu2_limit
    if (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or limit <= 0.0
    ):
        raise ValueError(
            f"clamped_relu2 MoE requires a positive finite limit, got {limit!r}"
        )
    return float(limit)


def triton_mxfp4_clamped_relu2_moe_weights(plan: dict, w: torch.nn.Module) -> None:
    """Validate non-gated linear OCP MXFP4 weights for Triton ClampedRelu2 MoE."""
    del plan
    _positive_clamped_relu2_limit(w)
    tensors = (w.w13_weight, w.w13_weight_scale, w.w2_weight, w.w2_weight_scale)
    if any(t.dtype != torch.uint8 for t in tensors):
        raise TypeError("MXFP4 packed values and scales must use torch.uint8")
    if any(not t.is_cuda or not t.is_contiguous() for t in tensors):
        raise ValueError("linear MXFP4 weights must be contiguous GPU tensors")
    if any(t.ndim != 3 for t in tensors):
        raise ValueError("linear MXFP4 weights must be rank-3")
    experts, intermediate, half_hidden = w.w13_weight.shape
    hidden = half_hidden * 2
    if hidden % 32 or intermediate % 32:
        raise ValueError(
            "MXFP4 ClampedRelu2 requires hidden and intermediate divisible by 32"
        )
    expected = (
        (w.w13_weight_scale, (experts, intermediate, hidden // 32)),
        (w.w2_weight, (experts, hidden, intermediate // 2)),
        (w.w2_weight_scale, (experts, hidden, intermediate // 32)),
    )
    for tensor, shape in expected:
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"expected non-gated MXFP4 tensor of shape {shape}, "
                f"got {tuple(tensor.shape)}"
            )


@register_kernel(
    "moe",
    "apply",
    name="triton_mxfp4_clamped_relu2_moe_apply",
    solution="triton",
    weight_preprocessor=triton_mxfp4_clamped_relu2_moe_weights,
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        "weight_dtype": frozenset({"mxfp4"}),
        "activation": frozenset({"clamped_relu2"}),
        "activation_clamped": frozenset({True}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "topk_weights_dtype": frozenset({torch.float32}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({False, True}),
        "supports_all_to_all_ep": frozenset({False}),
        "supports_mixed_tp_ep": frozenset({True}),
        "ispp_alignment": frozenset({32, 128}),
        "hidden_alignment": frozenset({32}),
        "internal_activation_dtype": frozenset({"input"}),
        "supports_bias": frozenset({False}),
    },
    priority=Priority.PORTABLE,
)
def triton_mxfp4_clamped_relu2_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    num_tokens_global: int | None = None,
    max_num_tokens_per_gpu: int | None = None,
    do_finalize: bool = True,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Apply non-gated MXFP4 ClampedRelu2 experts in Triton (SM90 / reference).

    Args:
        plan: Selected MoE plan.
        x: Contiguous BF16 ``[tokens, hidden]`` latent activations.
        w: Expert module with linear non-gated MXFP4 ``w13_weight``,
            ``w13_weight_scale``, ``w2_weight``, ``w2_weight_scale``,
            ``activation_clamped_relu2_limit``, and ``_spec``.
        router_logits: Unused; routing is precomputed.
        topk_weights: ``[tokens, top_k]`` routing weights.
        topk_ids: ``[tokens, top_k]`` global expert ids (``-1`` masks a slot).
        num_tokens_global: Unused.
        max_num_tokens_per_gpu: Unused.
        do_finalize: Must be True.
        enable_pdl: Unused.

    Returns:
        BF16 ``[tokens, hidden]`` weighted sum over this rank's local experts.
    """
    del plan, router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
    if not do_finalize:
        raise ValueError("Triton MXFP4 ClampedRelu2 MoE always finalizes")
    if topk_weights is None or topk_ids is None:
        raise ValueError("Triton MXFP4 ClampedRelu2 MoE requires precomputed top-k")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError(
            "Triton MXFP4 ClampedRelu2 MoE requires contiguous BF16 [T, H]"
        )
    _validate_topk(x, topk_weights, topk_ids)
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return x.new_empty((0, hidden), dtype=torch.bfloat16)
    local_experts = w.w13_weight.shape[0]
    expert_start = w._spec.ep_rank * local_experts
    limit = _positive_clamped_relu2_limit(w)
    ids = topk_ids.contiguous()
    weights = topk_weights.contiguous()
    routes = _relu2_routes_impl(
        x,
        ids,
        expert_start,
        w.w13_weight,
        w.w2_weight,
        w.w13_weight_scale,
        w.w2_weight_scale,
        torch.bfloat16,
        clamp_scale=limit,
    )
    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=x.device)
    block_n = 1024
    _weighted_route_combine[(num_tokens, triton.cdiv(hidden, block_n))](
        routes,
        ids,
        weights,
        out,
        expert_start,
        local_experts,
        N=hidden,
        TOP_K=ids.shape[1],
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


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
