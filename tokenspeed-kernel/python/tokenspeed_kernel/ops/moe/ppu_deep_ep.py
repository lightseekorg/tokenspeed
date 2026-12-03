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

"""PPU W4A4 and BF16 experts over TokenSpeed's DeepEP dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.deep_ep import DeepEPDispatcher, DeepEPMode
from tokenspeed_kernel.ops.moe._triton.common import _validate_topk
from tokenspeed_kernel.ops.moe.ppu import ppu_mxfp4_moe_weights, triton_bf16_routes
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.sail import mxfp4_moe
from tokenspeed_kernel.thirdparty.sail_deep_ep import available, masked_moe


@dataclass
class _Geometry:
    group: dist.ProcessGroup
    world_size: int
    hidden_size: int
    num_experts: int
    top_k: int
    low_latency_max_num_tokens_per_gpu: int | None
    params_dtype: torch.dtype


def _dispatcher(plan: dict, w: torch.nn.Module) -> DeepEPDispatcher:
    cached = plan.get("_deepep_dispatcher")
    if cached is not None:
        return cached
    config = _Geometry(
        plan["process_group"],
        w.ep_size,
        w.hidden_size,
        w.num_experts,
        w.top_k,
        plan["deepep_low_latency_max_num_tokens_per_gpu"],
        torch.bfloat16,
    )
    dispatcher = DeepEPDispatcher(
        config,
        deepep_mode=DeepEPMode(plan["deepep_mode"]),
        async_finish=False,
        return_recv_hook=True,
        use_fp8=False,
    )
    plan["_deepep_dispatcher"] = dispatcher
    return dispatcher


def _normal_experts(x, w, ids, weights, *, mxfp4: bool):
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import mxfp4_expert_weights, quantize_mxfp4
    from tokenspeed_kernel_ppu.ops.moe.routing import finalize_routes

    if not x.shape[0]:
        return torch.empty_like(x)
    ids = ids.to(torch.int32).contiguous()
    if mxfp4:
        w13, w2 = mxfp4_expert_weights(w)
        routes, inverse = mxfp4_moe(quantize_mxfp4(x), w13, w2, ids)
    else:
        routes, inverse = triton_bf16_routes(x, w, ids, expert_offset=0)
    return finalize_routes(
        routes, inverse, ids, weights.contiguous(), w.w13_weight.shape[0], finalize=True
    )


def _masked_experts(x, w, counts, expected_m, *, mxfp4: bool):
    if not mxfp4:
        return masked_moe(x, w.w13_weight, w.w2_weight, counts, expected_m, mxfp4=False)
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
        mxfp4_expert_weights,
        quantize_masked_mxfp4,
    )

    w13, w2 = mxfp4_expert_weights(w)
    return masked_moe(quantize_masked_mxfp4(x), w13, w2, counts, expected_m, mxfp4=True)


_COMMON_TRAITS = {
    "activation": frozenset({"silu", "swiglu"}),
    "swiglu_form": frozenset({"standard"}),
    "activation_clamped": frozenset({False}),
    "routing_mode": frozenset({"precomputed_topk"}),
    "supports_ep": frozenset({True}),
    "supports_all_to_all_ep": frozenset({True}),
    "a2a_backend": frozenset({"deepep"}),
    "deepep_modes": frozenset({"normal", "low_latency"}),
    "supports_deferred_finalize": frozenset({False}),
    "combine_order": frozenset({"rank"}),
    "expert_id_repeats": frozenset({False}),
    "supports_bias": frozenset({False}),
    "hidden_alignment": frozenset({128}),
    "ispp_alignment": frozenset({32}),
    "precision_policy": frozenset({"default"}),
}


@register_kernel(
    "moe",
    "apply",
    name="deep_gemm_ppu_mxfp4_deepep_moe_apply",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        **_COMMON_TRAITS,
        "weight_dtype": frozenset({"mxfp4"}),
        "internal_activation_dtype": frozenset({"mxfp4"}),
        "activation_scale_calculation_mode": frozenset({"ceil"}),
    },
    availability=available,
    weight_preprocessor=ppu_mxfp4_moe_weights,
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "moe",
    "apply",
    name="deep_gemm_ppu_bf16_deepep_moe_apply",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        **_COMMON_TRAITS,
        "weight_dtype": frozenset({"unquant"}),
        "internal_activation_dtype": frozenset({"input"}),
    },
    availability=available,
    priority=Priority.PERFORMANT,
)
def deep_gemm_ppu_deepep_moe_apply(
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
    _validate_topk(x, topk_weights, topk_ids)
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU DeepEP MoE requires concatenated gate/up weights")
    if mxfp4 and plan["activation_scale_calculation_mode"] != "ceil":
        raise ValueError("PPU W4A4 MoE requires round-up activation scales")
    dispatcher = _dispatcher(plan, w)
    low_latency = dispatcher.deepep_mode.resolve(low_latency) == DeepEPMode.low_latency
    dispatcher.dispatch_a(x, topk_ids, topk_weights, low_latency=low_latency)
    if overlap_fn is not None:
        overlap_fn()
    recv, ids, weights, _, _, _, counts = dispatcher.dispatch_b()
    if low_latency:
        bound = num_tokens_global
        if bound is None:
            bound = plan["deepep_low_latency_max_num_tokens_per_gpu"] * w.ep_size
        expected_m = max(1, (bound * w.top_k + w.num_experts - 1) // w.num_experts)
        output = _masked_experts(recv, w, counts, expected_m, mxfp4=mxfp4)
        return dispatcher.combine(output, topk_ids, topk_weights, low_latency=True)
    output = _normal_experts(recv, w, ids, weights, mxfp4=mxfp4)
    return dispatcher.combine(output, ids, weights, low_latency=False)
