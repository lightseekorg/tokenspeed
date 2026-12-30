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

"""MXFP8 quantize of routed activations that also fills a trtllm-gen routing slot."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.moe._triton.block_scaled import _trigger_after_stores
from tokenspeed_kernel.platform import current_platform

# Routes one launch plans, at int32 offsets; larger calls keep FlashInfer's routing.
MAX_ROUTES = 32768
# Routes a plan program counts per histogram pass.
_ROUTE_PASS = 8192
# Past two passes, a count launch histograms the routes once for every plan program.
_COUNT_LAUNCH_ROUTES = 2 * _ROUTE_PASS
# Routes per program of the count launch.
_ROUTE_SLICE = 2048
_BLOCK_ROWS = 8
# Quantized columns per program, whole 32-element scale groups.
_BLOCK_COLS = 512
# Experts whose counts, padding rows and CTA maps each plan program writes.
_EXPERTS_PER_PROGRAM = 16


@triton.jit
def _mxfp8_quantize_block(
    x,
    x_stride,
    x_fp8,
    x_scale,
    rows,
    block,
    HIDDEN: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Quantize the rows and columns of ``block`` with flashinfer's MXFP8 rounding.

    Per 32-element group: ``e8m0 = clamp(ceil(log2(amax / 448)), -127, 127)
    + 127`` and ``fp8 = rn(x * 2^-exp)``; an all-zero group takes -127.
    """
    column_blocks: tl.constexpr = (HIDDEN + BLOCK_COLS - 1) // BLOCK_COLS
    groups: tl.constexpr = HIDDEN // 32
    first_row = (block // column_blocks).to(tl.int64) * BLOCK_ROWS
    row = tl.arange(0, BLOCK_ROWS)
    column = (block % column_blocks) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_valid = (first_row + row < rows)[:, None]
    mask = row_valid & (column < HIDDEN)[None, :]
    values = tl.load(
        x + first_row * x_stride + row[:, None] * x_stride + column[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    grouped = tl.reshape(values, (BLOCK_ROWS, BLOCK_COLS // 32, 32))
    amax = tl.max(tl.abs(grouped), axis=2)
    exponent = tl.clamp(tl.ceil(tl.log2(amax / 448.0)), -127.0, 127.0)
    exponent = tl.where(amax > 0, exponent, -127.0)
    scaled = tl.reshape(
        grouped * tl.exp2(-exponent)[:, :, None], (BLOCK_ROWS, BLOCK_COLS)
    )
    tl.store(
        x_fp8 + first_row * HIDDEN + row[:, None] * HIDDEN + column[None, :],
        scaled.to(tl.float8e4nv),
        mask=mask,
    )
    group = (block % column_blocks) * (BLOCK_COLS // 32) + tl.arange(
        0, BLOCK_COLS // 32
    )
    tl.store(
        x_scale + first_row * groups + row[:, None] * groups + group[None, :],
        (exponent + 127.0).to(tl.uint8),
        mask=row_valid & (group < groups)[None, :],
    )


@triton.jit(do_not_specialize=["routes"])
def _route_count_kernel(
    topk_ids,
    routes,
    slice_counts,
    LOCAL_OFFSET: tl.constexpr,
    NUM_LOCAL: tl.constexpr,
    BLOCK_LOCAL: tl.constexpr,
    SLICE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Count slice ``program_id`` of the routes per local expert into its row of ``slice_counts``."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    route = pid * SLICE + tl.arange(0, SLICE)
    expert = tl.load(topk_ids + route, mask=route < routes, other=-1) - LOCAL_OFFSET
    local = (route < routes) & (expert >= 0) & (expert < NUM_LOCAL)
    tl.store(
        slice_counts + pid * BLOCK_LOCAL + tl.arange(0, BLOCK_LOCAL),
        tl.histogram(expert, BLOCK_LOCAL, mask=local),
    )
    if ENABLE_PDL:
        _trigger_after_stores()


@triton.jit
def _route_plan_block(
    topk_ids,
    rows,
    block,
    slice_counts,
    num_slices,
    total_padded,
    expanded_to_permuted,
    permuted_to_token,
    tokens_per_expert,
    cta_to_expert,
    cta_row_limit,
    live_ctas,
    weights_in,
    weights_out,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOCAL_OFFSET: tl.constexpr,
    NUM_LOCAL: tl.constexpr,
    BLOCK_LOCAL: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    COUNTED: tl.constexpr,
    SLICE: tl.constexpr,
    OWN_ROUTES: tl.constexpr,
    EXPERTS_PER_PROGRAM: tl.constexpr,
    MAX_EXPERT_CTAS: tl.constexpr,
    CONVERT_WEIGHTS: tl.constexpr,
):
    """Write plan program ``block``'s share of the trtllm-gen routing slot.

    Every program finds the routes per local expert, so each derives the
    tile-padded expert offsets without waiting for another: it counts all
    routes itself or, when ``COUNTED``, sums the count launch's
    ``slice_counts`` and counts only its own slice's routes before its tokens.
    Program ``block`` places the routes of its ``BLOCK_TOKENS`` tokens, each
    after the earlier routes of its expert, and writes the counts, padding
    rows and CTA maps of its ``EXPERTS_PER_PROGRAM`` experts.
    """
    routes = rows * TOP_K
    first_route = block * (BLOCK_TOKENS * TOP_K)
    if COUNTED:
        own_slice = first_route // SLICE
        lanes = tl.arange(0, BLOCK_LOCAL)
        count = tl.zeros([BLOCK_LOCAL], dtype=tl.int32)
        earlier = tl.zeros([BLOCK_LOCAL], dtype=tl.int32)
        for index in range(0, num_slices):
            counts = tl.load(slice_counts + index * BLOCK_LOCAL + lanes)
            count += counts
            earlier += tl.where(index < own_slice, counts, 0)
        route = own_slice * SLICE + tl.arange(0, SLICE)
        before = (route < first_route) & (route < routes)
        expert = tl.load(topk_ids + route, mask=before, other=-1) - LOCAL_OFFSET
        earlier += tl.histogram(
            expert, BLOCK_LOCAL, mask=before & (expert >= 0) & (expert < NUM_LOCAL)
        )
    else:
        # Each pass counts its routes before this program's tokens and those after.
        halves = tl.zeros([2 * BLOCK_LOCAL], dtype=tl.int32)
        for start in range(0, routes, BLOCK_ROUTES):
            route = start + tl.arange(0, BLOCK_ROUTES)
            expert = (
                tl.load(topk_ids + route, mask=route < routes, other=-1) - LOCAL_OFFSET
            )
            local = (route < routes) & (expert >= 0) & (expert < NUM_LOCAL)
            halves += tl.histogram(
                expert + tl.where(route < first_route, 0, BLOCK_LOCAL),
                2 * BLOCK_LOCAL,
                mask=local,
            )
        halves = tl.reshape(halves, [2, BLOCK_LOCAL])
        earlier = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, halves, 0), axis=0)
        count = tl.sum(halves, axis=0)
    ctas = (count + TILE - 1) // TILE
    first_cta = tl.cumsum(ctas, 0) - ctas

    own = first_route + tl.arange(0, OWN_ROUTES)
    own_valid = (own < routes) & (own < first_route + BLOCK_TOKENS * TOP_K)
    own_expert = tl.load(topk_ids + own, mask=own_valid, other=-1) - LOCAL_OFFSET
    own_local = own_valid & (own_expert >= 0) & (own_expert < NUM_LOCAL)
    token = own // TOP_K
    # Route order, not token order: a row can repeat an expert (an all-NaN row's argmax passes do).
    same_before = (
        (own_expert[:, None] == own_expert[None, :])
        & own_local[None, :]
        & (own[None, :] < own[:, None])
    )
    permuted = tl.gather(
        first_cta * TILE + earlier, tl.where(own_local, own_expert, 0), 0
    ) + tl.sum(same_before.to(tl.int32), axis=1)
    tl.store(
        expanded_to_permuted + own, tl.where(own_local, permuted, -1), mask=own_valid
    )
    tl.store(permuted_to_token + permuted, token, mask=own_local)
    if CONVERT_WEIGHTS:
        # Every route's weight, local or not, as the experts read them: rounded to nearest even.
        weight = tl.load(weights_in + own, mask=own_valid)
        tl.store(weights_out + own, weight.to(tl.bfloat16), mask=own_valid)

    global_expert = block * EXPERTS_PER_PROGRAM + tl.arange(0, EXPERTS_PER_PROGRAM)
    local_expert = global_expert - LOCAL_OFFSET
    is_local = (local_expert >= 0) & (local_expert < NUM_LOCAL)
    index = tl.where(is_local, local_expert, 0)
    expert_count = tl.where(is_local, tl.gather(count, index, 0), 0)
    tl.store(
        tokens_per_expert + global_expert,
        expert_count,
        mask=global_expert < NUM_EXPERTS,
    )
    expert_ctas = (expert_count + TILE - 1) // TILE
    expert_first_cta = tl.gather(first_cta, index, 0)
    # The padding rows of each live tile read -1, as flashinfer's routing writes them.
    pad = tl.arange(0, BLOCK_TILE)
    tl.store(
        permuted_to_token
        + (expert_first_cta * TILE + expert_count)[:, None]
        + pad[None, :],
        tl.full([EXPERTS_PER_PROGRAM, BLOCK_TILE], -1, tl.int32),
        mask=is_local[:, None]
        & (pad[None, :] < (expert_ctas * TILE - expert_count)[:, None]),
    )
    # One chunk unless a row repeats an expert, which can give it more routes than rows.
    for chunk in range(0, tl.max(expert_ctas, axis=0), MAX_EXPERT_CTAS):
        cta = expert_first_cta[:, None] + chunk + tl.arange(0, MAX_EXPERT_CTAS)[None, :]
        live = is_local[:, None] & (cta < (expert_first_cta + expert_ctas)[:, None])
        tl.store(
            cta_to_expert + cta,
            tl.broadcast_to(
                local_expert[:, None], [EXPERTS_PER_PROGRAM, MAX_EXPERT_CTAS]
            ),
            mask=live,
        )
        tl.store(
            cta_row_limit + cta,
            tl.minimum(
                (cta + 1) * TILE, (expert_first_cta * TILE + expert_count)[:, None]
            ),
            mask=live,
        )
    if block == 0:
        total_ctas = tl.sum(ctas, axis=0)
        tl.store(total_padded, total_ctas * TILE)
        tl.store(live_ctas, total_ctas)
        # The expert GEMMs read one entry past the padded routes.
        tl.store(permuted_to_token + total_ctas * TILE, -1)


# The row stride keeps its alignment specialization, so the BF16 row loads vectorize.
@triton.jit(do_not_specialize=["rows", "plan_programs", "num_slices"])
def _mxfp8_quantize_routing_kernel(
    x,
    x_stride,
    x_fp8,
    x_scale,
    topk_ids,
    rows,
    plan_programs,
    slice_counts,
    num_slices,
    total_padded,
    expanded_to_permuted,
    permuted_to_token,
    tokens_per_expert,
    cta_to_expert,
    cta_row_limit,
    live_ctas,
    weights_in,
    weights_out,
    HIDDEN: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOCAL_OFFSET: tl.constexpr,
    NUM_LOCAL: tl.constexpr,
    BLOCK_LOCAL: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    COUNTED: tl.constexpr,
    SLICE: tl.constexpr,
    OWN_ROUTES: tl.constexpr,
    EXPERTS_PER_PROGRAM: tl.constexpr,
    MAX_EXPERT_CTAS: tl.constexpr,
    CONVERT_WEIGHTS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    # Plan programs come first, so they run beside the quantize instead of after it.
    if pid >= plan_programs:
        _mxfp8_quantize_block(
            x,
            x_stride,
            x_fp8,
            x_scale,
            rows,
            pid - plan_programs,
            HIDDEN,
            BLOCK_ROWS,
            BLOCK_COLS,
        )
    else:
        _route_plan_block(
            topk_ids,
            rows,
            pid,
            slice_counts,
            num_slices,
            total_padded,
            expanded_to_permuted,
            permuted_to_token,
            tokens_per_expert,
            cta_to_expert,
            cta_row_limit,
            live_ctas,
            weights_in,
            weights_out,
            TOP_K,
            NUM_EXPERTS,
            LOCAL_OFFSET,
            NUM_LOCAL,
            BLOCK_LOCAL,
            TILE,
            BLOCK_TILE,
            BLOCK_TOKENS,
            BLOCK_ROUTES,
            COUNTED,
            SLICE,
            OWN_ROUTES,
            EXPERTS_PER_PROGRAM,
            MAX_EXPERT_CTAS,
            CONVERT_WEIGHTS,
        )
    if ENABLE_PDL:
        # Every program, quantize or plan, reaches here after its stores; none returns early.
        _trigger_after_stores()


def triton_mxfp8_quantize_routing(
    x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    local_expert_offset: int,
    num_local_experts: int,
    routing: object,
    enable_pdl: bool,
    route_weights: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` to MXFP8 and fill one trtllm-gen routing slot, in one launch.

    Past ``_COUNT_LAUNCH_ROUTES`` routes, a count launch first histograms
    each ``_ROUTE_SLICE`` of them once, which the plan programs then sum.

    The quantization is flashinfer ``mxfp8_quantize``'s with linear scales;
    the slot holds what flashinfer's routing of the same precomputed routes
    writes, except that routes within an expert keep token order.

    Args:
        x: BF16 or FP16 activations ``[rows, hidden]`` with unit inner stride
            and ``hidden`` a multiple of 32, or their quantization: contiguous
            E4M3 rows and E8M0 scale bytes ``[rows, hidden // 32]``, whose
            routes alone the launch then plans.
        topk_ids: Contiguous INT32 global expert ids ``[rows, top_k]``, with
            ``rows * top_k`` at most ``MAX_ROUTES``; ids off this rank's
            experts are not routed here.
        num_experts: Global expert count.
        local_expert_offset: First expert this rank serves.
        num_local_experts: Number of experts this rank serves.
        routing: A flashinfer routing metadata slot sized for these routes and
            its ``tile_n``, written in place: ``total_num_padded_tokens``,
            ``expanded_idx_to_permuted_idx``, ``permuted_idx_to_token_idx``,
            ``num_tokens_per_expert``, ``cta_idx_xy_to_batch_idx``,
            ``cta_idx_xy_to_mn_limit`` and ``num_non_exiting_ctas``.
        enable_pdl: Launch with programmatic dependent launch (NVIDIA only):
            the launch waits for its predecessor first and releases the expert
            GEMM only once every program's stores are visible, since the GEMM
            reads the tile metadata before its own wait.
        route_weights: ``(weights, out)``: contiguous FP32 route weights
            ``[rows, top_k]``, which the plan programs round to nearest even
            into the contiguous BF16 ``out`` of the same shape for the experts;
            or None when the slot already holds the experts' weights.

    Returns:
        ``(x_fp8, x_scale)``: FP8 E4M3 ``[rows, hidden]`` and E8M0 scale bytes
        ``[rows, hidden // 32]``; for a quantized ``x``, its own tensors.
    """
    prequantized = isinstance(x, tuple)
    source = x[0] if prequantized else x
    rows, hidden = source.shape
    top_k = topk_ids.shape[1]
    if prequantized and (
        source.dtype != torch.float8_e4m3fn
        or not source.is_contiguous()
        or x[1].shape != (rows, hidden // 32)
        or x[1].dtype not in (torch.uint8, torch.float8_e4m3fn)
        or not x[1].is_contiguous()
    ):
        raise ValueError(
            "quantized MXFP8 routing input takes contiguous E4M3 rows and "
            "E8M0 scale bytes [rows, hidden // 32]"
        )
    if (
        (not prequantized and source.dtype not in (torch.bfloat16, torch.float16))
        or source.stride(1) != 1
        or hidden % 32
        or topk_ids.shape[0] != rows
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
        or not 0 < rows * top_k <= MAX_ROUTES
    ):
        raise ValueError(
            f"MXFP8 routing takes [rows, 32k] BF16/FP16 activations and contiguous "
            f"INT32 ids [rows, top_k] with at most {MAX_ROUTES} routes"
        )
    if (
        num_local_experts <= 0
        or local_expert_offset < 0
        or local_expert_offset + num_local_experts > num_experts
        or routing.num_tokens_per_expert.numel() != num_experts
        or routing.expanded_idx_to_permuted_idx.numel() < rows * top_k
    ):
        raise ValueError("the routing slot must hold these routes and every expert")
    if route_weights is not None and any(
        w.shape != topk_ids.shape or not w.is_contiguous() or w.dtype != dtype
        for w, dtype in zip(route_weights, (torch.float32, torch.bfloat16))
    ):
        raise ValueError(
            "route weights take contiguous FP32 weights and a BF16 output shaped like the ids"
        )
    # Without CONVERT_WEIGHTS the kernel never reads these, so the ids stand in.
    weights_in, weights_out = (
        route_weights if route_weights is not None else (topk_ids, topk_ids)
    )
    tile = routing.tile_n
    if prequantized:
        x_fp8, x_scale = source, x[1].view(torch.uint8)
        # No program quantizes, so none reads ``source`` as activations.
        quant_programs = 0
    else:
        x_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
        x_scale = torch.empty((rows, hidden // 32), dtype=torch.uint8, device=x.device)
        quant_programs = triton.cdiv(rows, _BLOCK_ROWS) * triton.cdiv(
            hidden, _BLOCK_COLS
        )
    # Route counts in power-of-two buckets; past 256 rows larger token blocks win.
    route_bucket = triton.next_power_of_2(rows * top_k)
    block_tokens = 2 if rows <= 256 else 4
    plan_programs = max(
        triton.cdiv(rows, block_tokens), triton.cdiv(num_experts, _EXPERTS_PER_PROGRAM)
    )
    use_pdl = enable_pdl and current_platform().is_nvidia
    launch = {"launch_pdl": True} if use_pdl else {}
    block_local = triton.next_power_of_2(num_local_experts)
    counted = route_bucket > _COUNT_LAUNCH_ROUTES
    num_slices = triton.cdiv(rows * top_k, _ROUTE_SLICE)
    slice_counts = None
    if counted:
        slice_counts = torch.empty(
            (num_slices, block_local), dtype=torch.int32, device=topk_ids.device
        )
        _route_count_kernel[(num_slices,)](
            topk_ids,
            rows * top_k,
            slice_counts,
            LOCAL_OFFSET=local_expert_offset,
            NUM_LOCAL=num_local_experts,
            BLOCK_LOCAL=block_local,
            SLICE=_ROUTE_SLICE,
            ENABLE_PDL=use_pdl,
            num_warps=4,
            num_stages=1,
            **launch,
        )
    _mxfp8_quantize_routing_kernel[(quant_programs + plan_programs,)](
        source,
        source.stride(0),
        x_fp8,
        x_scale,
        topk_ids,
        rows,
        plan_programs,
        slice_counts,
        num_slices,
        routing.total_num_padded_tokens,
        routing.expanded_idx_to_permuted_idx,
        routing.permuted_idx_to_token_idx,
        routing.num_tokens_per_expert,
        routing.cta_idx_xy_to_batch_idx,
        routing.cta_idx_xy_to_mn_limit,
        routing.num_non_exiting_ctas,
        weights_in,
        weights_out,
        HIDDEN=hidden,
        BLOCK_ROWS=_BLOCK_ROWS,
        BLOCK_COLS=_BLOCK_COLS,
        TOP_K=top_k,
        NUM_EXPERTS=num_experts,
        LOCAL_OFFSET=local_expert_offset,
        NUM_LOCAL=num_local_experts,
        BLOCK_LOCAL=block_local,
        TILE=tile,
        # Route tiles need not be powers of two (FlashInfer tunes 192-row ones).
        BLOCK_TILE=triton.next_power_of_2(tile),
        BLOCK_TOKENS=block_tokens,
        BLOCK_ROUTES=min(route_bucket, _ROUTE_PASS),
        COUNTED=counted,
        SLICE=_ROUTE_SLICE,
        OWN_ROUTES=triton.next_power_of_2(block_tokens * top_k),
        EXPERTS_PER_PROGRAM=_EXPERTS_PER_PROGRAM,
        # CTAs per expert at one route per row; the kernel loops for experts a row repeats.
        MAX_EXPERT_CTAS=triton.next_power_of_2(
            triton.cdiv(route_bucket // top_k, tile)
        ),
        CONVERT_WEIGHTS=route_weights is not None,
        ENABLE_PDL=use_pdl,
        num_warps=8,
        num_stages=1,
        **launch,
    )
    return x_fp8, x_scale
