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

"""PPU local expert routing, graph padding masks and route finalization."""

from __future__ import annotations

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit(do_not_specialize=["count", "stride_row", "stride_col"])
def _local_route_ids_kernel(
    global_ids,
    local_ids,
    count,
    stride_row,
    stride_col,
    TOPK: tl.constexpr,
    OFFSET: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = (index // TOPK) * stride_row + (index % TOPK) * stride_col
    value = tl.load(global_ids + source, index < count, other=-1).to(tl.int32) - OFFSET
    value = tl.where((value >= 0) & (value < EXPERTS), value, -1)
    tl.store(local_ids + index, value, index < count)


def local_route_ids(
    global_ids: torch.Tensor, expert_offset: int, local_experts: int
) -> torch.Tensor:
    """Return contiguous int32 local expert IDs, with off-shard routes set to -1.

    ``global_ids`` is a strided [tokens, top_k] int32 or int64 tensor.
    ``expert_offset`` is the first global ID owned by this EP rank, and
    ``local_experts`` is its expert count. Inputs and routes are not modified.
    """
    if global_ids.ndim != 2 or global_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("local expert routing requires a 2D integer tensor")
    if not 0 <= expert_offset < 2**31 or not 0 < local_experts <= 2**31 - expert_offset:
        raise ValueError("local expert range must fit nonnegative int32")
    output = torch.empty(global_ids.shape, dtype=torch.int32, device=global_ids.device)
    count = global_ids.numel()
    if count:
        _local_route_ids_kernel[(triton.cdiv(count, 256),)](
            global_ids,
            output,
            count,
            *global_ids.stride(),
            TOPK=global_ids.shape[1],
            OFFSET=expert_offset,
            EXPERTS=local_experts,
            BLOCK=256,
            num_warps=4,
        )
    return output


@triton.jit
def _finalize_kernel(
    routes,
    inverse,
    ids,
    weights,
    output,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    FINALIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for slot in range(TOP_K if FINALIZE else 1):
        route = row * TOP_K + slot if FINALIZE else row
        expert = tl.load(ids + route)
        source = tl.load(inverse + route).to(tl.int64)
        valid = (expert >= 0) & (expert < EXPERTS)
        value = tl.load(
            routes + source * HIDDEN + columns,
            valid & (columns < HIDDEN),
            other=0,
        ).to(tl.float32)
        if FINALIZE:
            # Match the deferred finalize's single FP32 rounding per slot.
            weight = tl.load(weights + route, mask=valid, other=0.0).to(tl.float32)
            result = tl.fma(weight, value, result)
        else:
            result = value
    tl.store(output + row * HIDDEN + columns, result, columns < HIDDEN)


def finalize_routes(
    routes: torch.Tensor,
    inverse: torch.Tensor,
    local_ids: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    *,
    finalize: bool,
) -> torch.Tensor:
    """Restore canonical route order, optionally reducing weighted routes in FP32."""
    count = local_ids.shape[0] if finalize else local_ids.numel()
    output = routes.new_empty((count, routes.shape[1]))
    if count:
        _finalize_kernel[(count, triton.cdiv(routes.shape[1], 256))](
            routes,
            inverse,
            local_ids,
            weights,
            output,
            HIDDEN=routes.shape[1],
            TOP_K=local_ids.shape[1],
            EXPERTS=num_experts,
            FINALIZE=finalize,
            BLOCK=256,
            num_warps=4,
        )
    return output


@triton.jit(
    do_not_specialize=["rows"],
    do_not_specialize_on_alignment=["rows"],
)
def _mask_routes_kernel(ids, output, live_requests, rows, TOPK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * 256 + tl.arange(0, 256)
    rows = rows.to(tl.int64)
    live = tl.load(live_requests).to(tl.int64)
    padded = tl.load(live_requests + 1).to(tl.int64)
    mask = offsets < rows * TOPK
    valid = (offsets // TOPK + 1) * padded <= rows * live
    value = tl.load(ids + offsets, mask=mask, other=-1)
    tl.store(output + offsets, tl.where(valid, value, -1), mask=mask)


def mask_routes(ids: torch.Tensor, live_requests: torch.Tensor) -> torch.Tensor:
    """Return int64 expert IDs with graph padding rows masked to -1."""
    rows, topk = ids.shape
    output = torch.empty(ids.shape, device=ids.device, dtype=torch.int64)
    if rows:
        _mask_routes_kernel[(triton.cdiv(ids.numel(), 256),)](
            ids.contiguous(), output, live_requests, rows, topk
        )
    return output


def apply_bf16(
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
    *,
    validate_topk,
    check_route_tensors,
    triton_bf16_routes,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    """Run portable BF16 expert stages on PPU, with caller-owned EP reduction."""
    del router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
    if plan.get("precision_policy", "default") != "default":
        raise ValueError("PPU BF16 MoE supports the default precision policy")
    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU MoE requires precomputed expert IDs and weights")
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU BF16 MoE requires concatenated gate/up weights")
    check_route_tensors(x, w.w13_weight, w.w2_weight, topk_ids)
    validate_topk(x, topk_weights, topk_ids)
    experts = w.w13_weight.shape[0]
    offset = w.ep_rank * experts
    routes, canonical = triton_bf16_routes(x, w, topk_ids, expert_offset=offset)
    ids = (topk_ids.to(torch.int32) - offset).contiguous()
    output = finalize_routes(
        routes, canonical, ids, topk_weights.contiguous(), experts, finalize=do_finalize
    )
    if do_finalize:
        return output
    return (
        output,
        None,
        torch.where((ids.flatten() >= 0) & (ids.flatten() < experts), canonical, -1),
    )


def warmup_bf16(plan: dict, w: torch.nn.Module, apply) -> None:
    """Warm the portable stages' scalar classes and their two tile switches."""
    seen = set()
    # Beyond 128 tokens both tile switches are fixed. One further group of
    # 16 covers every alignment class of tokens and tokens * top_k.
    for rows in range(1, min(plan["warmup_max_num_tokens"], 144) + 1):
        routes = rows * w.top_k
        key = (
            rows == 1,
            rows % 16 == 0,
            routes == 1,
            routes % 16 == 0,
            rows <= 16,
            routes <= 128,
        )
        if key in seen:
            continue
        seen.add(key)
        x = torch.zeros(
            (rows, w.w13_weight.shape[2]),
            device=w.w13_weight.device,
            dtype=torch.bfloat16,
        )
        ids = torch.full(
            (rows, w.top_k),
            w.ep_rank * w.w13_weight.shape[0],
            device=x.device,
            dtype=torch.int32,
        )
        weights = torch.ones((rows, w.top_k), device=x.device, dtype=torch.float32)
        for finalize in (True, False):
            apply(plan, x, w, None, weights, ids, do_finalize=finalize)
