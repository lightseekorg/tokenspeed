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

"""PPU MXFP4 and BF16 experts with caller-owned EP reductions."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.moe._triton.bf16 import _check_route_tensors, _route_outputs
from tokenspeed_kernel.ops.moe._triton.common import _validate_topk
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.sail import (
    available,
    bf16_moe,
    mxfp4_moe,
    prepare_mxfp4_scales,
)
from tokenspeed_kernel.weights import get_weight_broker


def _prepare_scales(w13_weight_scale, w2_weight_scale):
    return {
        "w13_weight_scale": prepare_mxfp4_scales(w13_weight_scale),
        "w2_weight_scale": prepare_mxfp4_scales(w2_weight_scale),
    }


def ppu_mxfp4_moe_weights(plan: dict, w: torch.nn.Module) -> None:
    """Convert linear E8M0 scales to the PPU uint16 MN-major representation."""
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
    get_weight_broker().preprocess(
        (("w13_weight_scale", "w2_weight_scale"), _prepare_scales), w
    )


def _mxfp4_routes(x, w, topk_ids, offset, experts):
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
        mxfp4_expert_weights,
        quantize_mxfp4,
    )
    from tokenspeed_kernel_ppu.ops.moe.routing import local_route_ids

    w13, w2 = mxfp4_expert_weights(w)
    ids = local_route_ids(topk_ids, offset, experts)
    routes, inverse = mxfp4_moe(quantize_mxfp4(x), w13, w2, ids)
    return routes, inverse, ids


_LOCAL_TRAITS = {
    "activation": frozenset({"silu", "swiglu"}),
    "swiglu_form": frozenset({"standard"}),
    "activation_clamped": frozenset({False}),
    "routing_mode": frozenset({"precomputed_topk"}),
    "supports_ep": frozenset({True, False}),
    "supports_all_to_all_ep": frozenset({False}),
    "supports_deferred_finalize": frozenset({True, False}),
    "deferred_finalize_is_slot_sum": frozenset({True}),
    "combine_order": frozenset({"rank"}),
    "supports_bias": frozenset({False}),
    "ispp_alignment": frozenset({32}),
}
_BF16_TRAITS = {
    **_LOCAL_TRAITS,
    "weight_dtype": frozenset({"unquant"}),
    "internal_activation_dtype": frozenset({"input"}),
    "hidden_alignment": frozenset({128}),
    "precision_policy": frozenset({"default"}),
}


@register_kernel(
    "moe",
    "apply",
    name="deep_gemm_ppu_bf16_precomputed_moe_apply",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits=_BF16_TRAITS,
    features={"cuda_graph"},
    availability=available,
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "moe",
    "apply",
    name="ppu_mxfp4_precomputed_moe_apply",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        **_LOCAL_TRAITS,
        "weight_dtype": frozenset({"mxfp4"}),
        "activation_scale_calculation_mode": frozenset({"ceil"}),
        "internal_activation_dtype": frozenset({"mxfp4"}),
        "expert_id_repeats": frozenset({False}),
        "hidden_alignment": frozenset({32}),
    },
    features={"cuda_graph"},
    availability=available,
    weight_preprocessor=ppu_mxfp4_moe_weights,
    priority=Priority.PERFORMANT,
)
def deep_gemm_ppu_local_moe_apply(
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
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    """Run local BF16 or W4A4 experts and leave the EP reduction to the caller.

    Return the weighted token rows or the expert-sorted rows and their inverse
    map. Both native alignments write -1 for every off-shard route.
    """
    from tokenspeed_kernel_ppu.ops.moe.routing import finalize_routes, local_route_ids

    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU MoE requires precomputed expert IDs and weights")
    _validate_topk(x, topk_weights, topk_ids)
    mxfp4 = plan["weight_dtype"] == "mxfp4"
    if mxfp4:
        if plan["activation_scale_calculation_mode"] != "ceil":
            raise ValueError("PPU W4A4 MoE requires round-up MXFP4 activation scales")
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("PPU MoE input must be contiguous BF16")
    else:
        if w.w13_input_layout != "concatenated":
            raise ValueError("PPU BF16 MoE requires concatenated gate/up weights")
        _check_route_tensors(x, w.w13_weight, w.w2_weight, topk_ids)
    if not x.shape[0]:
        output = torch.empty_like(x)
        if do_finalize:
            return output
        return output, None, x.new_empty((0,), dtype=torch.int32)

    experts = w.w13_weight.shape[0]
    offset = w.ep_rank * experts
    if mxfp4:
        routes, inverse, ids = _mxfp4_routes(x, w, topk_ids, offset, experts)
    else:
        ids = local_route_ids(topk_ids, offset, experts)
        routes, inverse = bf16_moe(x, w.w13_weight, w.w2_weight, ids)
    if not do_finalize:
        return routes, None, inverse.flatten()
    return finalize_routes(
        routes, inverse, ids, topk_weights.contiguous(), experts, finalize=True
    )


def triton_bf16_routes(x, w, ids, *, expert_offset: int):
    """Return the portable BF16 expert results in canonical top-k order."""
    routes = _route_outputs(
        x, w.w13_weight, w.w2_weight, ids, "silu", 1.0, None, expert_offset, False
    ).view(-1, x.shape[1])
    return routes, torch.arange(ids.numel(), dtype=torch.int32, device=x.device)


@register_kernel(
    "moe",
    "apply",
    name="ppu_bf16_precomputed_moe_apply",
    solution="triton",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits=_BF16_TRAITS,
    features={"cuda_graph"},
    priority=Priority.PORTABLE,
)
def ppu_bf16_precomputed_moe_apply(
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
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    """Run portable BF16 expert stages on PPU, with caller-owned EP reduction."""
    from tokenspeed_kernel_ppu.ops.moe.routing import finalize_routes

    del router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
    if plan.get("precision_policy", "default") != "default":
        raise ValueError("PPU BF16 MoE supports the default precision policy")
    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU MoE requires precomputed expert IDs and weights")
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU BF16 MoE requires concatenated gate/up weights")
    _check_route_tensors(x, w.w13_weight, w.w2_weight, topk_ids)
    _validate_topk(x, topk_weights, topk_ids)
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


def _ppu_bf16_moe_warmup(plan: dict, w: torch.nn.Module) -> None:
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
            ppu_bf16_precomputed_moe_apply(
                plan, x, w, None, weights, ids, do_finalize=finalize
            )


ppu_bf16_precomputed_moe_apply._tokenspeed_warmup = _ppu_bf16_moe_warmup
