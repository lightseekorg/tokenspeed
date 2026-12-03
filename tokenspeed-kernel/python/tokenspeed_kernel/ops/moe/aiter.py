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

"""Explicit AMD NVFP4-storage / MXFP8-execution MoE provider."""

from __future__ import annotations

import importlib.util
import math

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.aiter.mxfp8 import (
    AiterMxfp8Weights,
    apply_mxfp8_experts,
    prepare_mxfp8_weights,
)


def _aiter_available() -> bool:
    return importlib.util.find_spec("aiter") is not None


def aiter_mxfp8_process_weights(plan: dict, w: torch.nn.Module) -> AiterMxfp8Weights:
    """Convert in the caller's CPU-backed weights region, then install the bank."""
    if w.ep_size != 1 or w.w13_input_layout != "concatenated":
        raise ValueError("AITER MXFP8 requires EP=1 and concatenated gate/up weights")
    if (
        plan["activation"] != "swiglu"
        or w.swiglu_arg is None
        or w.swiglu_arg.alpha is None
        or not math.isclose(w.swiglu_arg.alpha, 1.702, abs_tol=1e-6)
        or w.swiglu_beta != 1.0
        or w.swiglu_arg.limit is None
        or not math.isfinite(w.swiglu_arg.limit)
        or w.swiglu_arg.limit <= 0
    ):
        raise ValueError(
            "AITER MXFP8 requires SwiGLU alpha=1.702, beta=1, and a positive limit"
        )
    if w.w13_weight.shape[-1] * 2 % 64 or w.w2_weight.shape[-1] * 2 % 64:
        raise ValueError("AITER's interleaved weight tiles require K divisible by 64")
    if w.w13_weight.shape[1] % 32 or w.w2_weight.shape[1] % 16:
        raise ValueError(
            "AITER's weight tiles require each projection's rows divisible by 16"
        )
    prepared = prepare_mxfp8_weights(
        w.w13_weight,
        w.w13_weight_scale,
        w.w13_weight_scale_2,
        w.w2_weight,
        w.w2_weight_scale,
        w.w2_weight_scale_2,
        swiglu_limit=float(w.swiglu_arg.limit),
    )
    w.w13_weight.data = prepared.w13
    w.w2_weight.data = prepared.w2
    w.w13_weight_scale.data = prepared.s13
    w.w2_weight_scale.data = prepared.s2
    w._moe_backend_state = prepared
    return prepared


@register_kernel(
    "moe",
    "apply",
    name="aiter_mxfp8_precomputed_moe_apply",
    solution="aiter_mxfp8",
    weight_preprocessor=aiter_mxfp8_process_weights,
    availability=_aiter_available,
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        "weight_dtype": frozenset({"nvfp4"}),
        "activation": frozenset({"swiglu"}),
        "swiglu_form": frozenset({"generalized"}),
        "activation_clamped": frozenset({True}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "topk_weights_dtype": frozenset({torch.float32}),
        "supports_finalize": frozenset({True}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({False}),
        "ep_size": frozenset({1}),
        "supports_all_to_all_ep": frozenset({False}),
        "ispp_alignment": frozenset({64}),
        "hidden_alignment": frozenset({64}),
        "internal_activation_dtype": frozenset({"input"}),
        "supports_bias": frozenset({False}),
        "combine_order": frozenset({"rank"}),
    },
    priority=Priority.PORTABLE,
)
def aiter_mxfp8_precomputed_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens_global: int | None,
    max_num_tokens_per_gpu: int | None,
    do_finalize: bool,
    enable_pdl: bool,
) -> torch.Tensor:
    """Apply prepared TP-local experts; routing is supplied by the caller.

    Global token counts and router logits are unused for this EP=1 provider.
    The runtime owns TP output reduction. Deferred outputs and PDL are unsupported.
    """
    if not do_finalize or enable_pdl:
        raise ValueError("AITER MXFP8 requires finalized output without PDL")
    if not isinstance(w._moe_backend_state, AiterMxfp8Weights):
        raise RuntimeError("AITER MXFP8 expert weights have not been prepared")
    if x.dtype != torch.bfloat16 or topk_weights.shape != topk_ids.shape:
        raise ValueError("Expected BF16 input and matching route weights/indices")
    if x.shape[0] != topk_ids.shape[0]:
        raise ValueError("Each input row requires a row of routes")
    if x.shape[0] == 0:
        return torch.empty_like(x)
    return apply_mxfp8_experts(x, w._moe_backend_state, topk_weights, topk_ids)
