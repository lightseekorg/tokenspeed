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

"""Local and DeepEP experts for T-HEAD DeepGEMM."""

from __future__ import annotations

from collections.abc import Callable

import torch
from tokenspeed_kernel_ppu.thirdparty import sail


def process_weights(plan, w, *, get_broker) -> None:
    """Pack scales once through the shared weight broker."""
    validate_mxfp4_weights(plan, w)
    get_broker().preprocess(
        (("w13_weight_scale", "w2_weight_scale"), sail.prepare_mxfp4_scales), w
    )


def validate_mxfp4_weights(plan: dict, w: torch.nn.Module) -> None:
    """Check the packed expert and E8M0 scale layouts before conversion."""
    if plan["activation_scale_calculation_mode"] != "ceil":
        raise ValueError("PPU W4A4 MoE requires round-up MXFP4 activation scales")
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU W4A4 MoE requires concatenated gate/up weights")
    tensors = (w.w13_weight, w.w13_weight_scale, w.w2_weight, w.w2_weight_scale)
    if any(
        t.dtype != torch.uint8 or t.ndim != 3 or not t.is_contiguous() for t in tensors
    ):
        raise ValueError(
            "PPU MXFP4 weights require contiguous uint8 [expert,N,K] storage"
        )
    experts, twice_intermediate, packed_hidden = w.w13_weight.shape
    hidden, intermediate = packed_hidden * 2, twice_intermediate // 2
    if hidden % 32 or intermediate % 32 or twice_intermediate % 2:
        raise ValueError("PPU MXFP4 expert dimensions must be aligned to group32")
    if (
        w.w13_weight_scale.shape != (experts, twice_intermediate, hidden // 32)
        or w.w2_weight.shape != (experts, hidden, intermediate // 2)
        or w.w2_weight_scale.shape != (experts, hidden, intermediate // 32)
    ):
        raise ValueError("PPU MXFP4 expert weights and group32 scales disagree")


def grouped_routes(x, w, ids, *, mxfp4: bool, deep_gemm):
    """Return expert-sorted BF16 rows and their inverse map (-1 off shard)."""
    if mxfp4:
        from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
            mxfp4_expert_weights,
            quantize_mxfp4,
            use_m16_tiles,
        )

        activations = quantize_mxfp4(x)
        w13, w2 = mxfp4_expert_weights(w)
        small_tiles = use_m16_tiles(x.shape[0], w2[0])
        config = (
            (deep_gemm.get_num_sms(), 16, 64, 256, 16, 32, 2) if small_tiles else None
        )
        aligned = deep_gemm.moe_align_block_size(
            activations[0], w13[0], ids, perchannel_quant=False, config=config
        )
        gate_up = deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused
        mode = deep_gemm.QuantMode.MXFP4
    else:
        activations = x
        w13, w2 = w.w13_weight, w.w2_weight
        aligned = deep_gemm.moe_align_block_size(x, w13, ids)
        gate_up = deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_fused
        mode = deep_gemm.QuantMode.BF16

    config, counts, blocks, token_ids, num_blocks, inverse, experts = aligned
    intermediate = x.new_empty((ids.numel(), w.w13_weight.shape[1]))
    gate_up(
        activations, w13, intermediate, counts, blocks, token_ids, num_blocks, config
    )
    activated = deep_gemm.activation_and_mul(
        deep_gemm.ActivationMode.SILU, mode, intermediate, route_ids=experts
    )
    output = intermediate.new_empty((ids.numel(), w.w2_weight.shape[1]))
    if mxfp4:
        down_config = (
            (*config, deep_gemm.utils.SMEM_CONFIG_UNUSED) if small_tiles else None
        )
        deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad(
            activated, w2, None, output, experts, counts, configs=down_config
        )
    else:
        deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_nopad(
            activated, w2, output, experts, counts
        )
    return output, inverse


def local_experts(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    num_tokens_global: int | None,
    max_num_tokens_per_gpu: int | None,
    do_finalize: bool,
    enable_pdl: bool,
    *,
    validate_topk,
    check_route_tensors,
    workspace_region,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    """Run local BF16 or W4A4 experts and leave the EP reduction to the caller.

    Return the weighted token rows or the expert-sorted rows and their inverse
    map. Both native alignments write -1 for every off-shard route.
    """
    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU MoE requires precomputed expert IDs and weights")
    validate_topk(x, topk_weights, topk_ids)
    mxfp4 = plan["weight_dtype"] == "mxfp4"
    if mxfp4:
        if plan["activation_scale_calculation_mode"] != "ceil":
            raise ValueError("PPU W4A4 MoE requires round-up MXFP4 activation scales")
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("PPU MoE input must be contiguous BF16")
    else:
        if w.w13_input_layout != "concatenated":
            raise ValueError("PPU BF16 MoE requires concatenated gate/up weights")
        check_route_tensors(x, w.w13_weight, w.w2_weight, topk_ids)
    if not x.shape[0]:
        output = torch.empty_like(x)
        if do_finalize:
            return output
        return output, None, x.new_empty((0,), dtype=torch.int32)

    from tokenspeed_kernel_ppu.ops.moe.routing import finalize_routes, local_route_ids

    experts = w.w13_weight.shape[0]
    ids = local_route_ids(topk_ids, w.ep_rank * experts, experts)
    routes, inverse = grouped_routes(
        x,
        w,
        ids,
        mxfp4=mxfp4,
        deep_gemm=sail.get_deep_gemm(x.device.index, workspace_region=workspace_region),
    )
    if not do_finalize:
        return routes, None, inverse.flatten()
    return finalize_routes(
        routes, inverse, ids, topk_weights.contiguous(), experts, finalize=True
    )


def deepep_experts(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    num_tokens_global: int | None,
    max_num_tokens_per_gpu: int | None,
    do_finalize: bool,
    enable_pdl: bool,
    low_latency: bool | None,
    overlap_fn: Callable[[], None] | None,
    *,
    validate_topk,
    get_dispatcher,
    workspace_region,
    triton_bf16_routes,
) -> torch.Tensor:
    """Dispatch BF16 tokens and combine the contributions of BF16 or W4A4 experts.

    Normal dispatch returns flat rows and local IDs. Low-latency dispatch
    returns masked expert rows and applies the original weights during combine.
    """
    mxfp4 = plan["weight_dtype"] == "mxfp4"
    if not do_finalize:
        raise ValueError("PPU DeepEP combine owns route finalization")
    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU DeepEP MoE requires precomputed expert IDs and weights")
    validate_topk(x, topk_weights, topk_ids)
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU DeepEP MoE requires concatenated gate/up weights")
    if mxfp4 and plan["activation_scale_calculation_mode"] != "ceil":
        raise ValueError("PPU W4A4 MoE requires round-up activation scales")
    dispatcher = get_dispatcher(plan, w, x)
    low_latency = dispatcher.deepep_mode.resolve(low_latency).enable_low_latency()
    dispatcher.dispatch_a(x, topk_ids, topk_weights, low_latency=low_latency)
    if overlap_fn is not None:
        overlap_fn()
    recv, ids, weights, _, _, _, counts = dispatcher.dispatch_b()
    if low_latency:
        bound = num_tokens_global
        if bound is None:
            bound = plan["deepep_low_latency_max_num_tokens_per_gpu"] * w.ep_size
        output = masked_experts(
            recv,
            w,
            counts,
            bound,
            mxfp4=mxfp4,
            deep_gemm=sail.get_deep_gemm(
                recv.device.index, workspace_region=workspace_region
            ),
        )
        return dispatcher.combine(output, topk_ids, topk_weights, low_latency=True)
    output = normal_experts(
        recv,
        w,
        ids,
        weights,
        mxfp4=mxfp4,
        workspace_region=workspace_region,
        triton_bf16_routes=triton_bf16_routes,
    )
    return dispatcher.combine(output, ids, weights, low_latency=False)


def normal_experts(
    x, w, ids, weights, *, mxfp4: bool, workspace_region, triton_bf16_routes
):
    """Reduce the flat batch received from normal DeepEP dispatch."""
    if not x.shape[0]:
        return torch.empty_like(x)
    from tokenspeed_kernel_ppu.ops.moe.routing import finalize_routes

    ids = ids.to(torch.int32).contiguous()
    if mxfp4:
        routes, inverse = grouped_routes(
            x,
            w,
            ids,
            mxfp4=True,
            deep_gemm=sail.get_deep_gemm(
                x.device.index, workspace_region=workspace_region
            ),
        )
    else:
        routes, inverse = triton_bf16_routes(x, w, ids, expert_offset=0)
    return finalize_routes(
        routes, inverse, ids, weights.contiguous(), w.w13_weight.shape[0], finalize=True
    )


def masked_experts(x, w, counts, token_bound, *, mxfp4: bool, deep_gemm):
    """Compute unweighted rows in DeepEP's fixed-capacity expert layout."""
    experts, capacity = x.shape[:2]
    expected_m = max(1, (token_bound * w.top_k + w.num_experts - 1) // w.num_experts)
    if mxfp4:
        from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
            mxfp4_expert_weights,
            quantize_mxfp4,
        )

        w13, w2 = mxfp4_expert_weights(w)
        codes, scales = quantize_mxfp4(x.flatten(0, 1))
        activations = (
            codes.unflatten(0, x.shape[:2]),
            scales.unflatten(0, x.shape[:2]),
        )
    else:
        w13, w2 = w.w13_weight, w.w2_weight
        activations = x

    def project(activations, weight):
        width = weight[0].shape[1] if mxfp4 else weight.shape[1]
        output = torch.empty(
            (experts, capacity, width), device=x.device, dtype=torch.bfloat16
        )
        if mxfp4:
            deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
                activations, weight, None, output, counts, expected_m
            )
        else:
            deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_masked(
                activations, weight, output, counts, expected_m
            )
        return output

    activated = deep_gemm.activation_and_mul_masked(
        deep_gemm.ActivationMode.SILU,
        deep_gemm.QuantMode.MXFP4 if mxfp4 else deep_gemm.QuantMode.BF16,
        project(activations, w13),
        counts,
        expected_m=expected_m,
    )
    return project(activated, w2)
