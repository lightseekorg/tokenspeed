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

"""In-tree gfx950 experts: NVFP4 checkpoint storage, MXFP8 compute."""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel.ops.quantization import nvfp4_to_mxfp8, quantize_mxfp8
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


def gluon_mxfp8_moe_weights_gfx950(plan: dict, w: torch.nn.Module) -> None:
    """Convert canonical experts inside the caller's CPU-backed weights region.

    Keeps gate/up decode scales separate and the existing BF16 rounding before
    MXFP8 conversion. The resulting codes and scales remain row-major; no
    external shuffles, runtime libraries, or auxiliary device bank are needed.
    """
    if w.ep_size != 1 or w.w13_input_layout != "concatenated":
        raise ValueError("Gluon MXFP8 requires EP1 and concatenated gate/up weights")
    if plan["activation"] != "swiglu" or w.swiglu_arg is None:
        raise ValueError("Gluon MXFP8 requires an explicit SwiGLU configuration")
    alpha, beta, limit = w.swiglu_arg.alpha, w.swiglu_beta, w.swiglu_arg.limit
    if (
        alpha is None
        or beta is None
        or limit is None
        or not all(math.isfinite(v) for v in (alpha, beta, limit))
        or limit <= 0
    ):
        raise ValueError("SwiGLU requires finite alpha/beta and a positive limit")
    experts, twice_intermediate, packed_hidden = w.w13_weight.shape
    hidden, intermediate = packed_hidden * 2, twice_intermediate // 2
    if twice_intermediate % 2 or hidden % 32 or intermediate % 32:
        raise ValueError("MXFP8 expert dimensions must contain whole 32-value groups")
    if w.w2_weight.shape != (experts, hidden, intermediate // 2):
        raise ValueError("Gate/up and down expert shapes do not agree")
    q13, s13 = nvfp4_to_mxfp8(
        w.w13_weight, w.w13_weight_scale, w.w13_weight_scale_2, solution="triton"
    )
    q2, s2 = nvfp4_to_mxfp8(
        w.w2_weight,
        w.w2_weight_scale,
        w.w2_weight_scale_2.reshape(experts, 1),
        solution="triton",
    )
    w.w13_weight.data = q13
    w.w2_weight.data = q2
    w.w13_weight_scale.data = s13
    w.w2_weight_scale.data = s2


@register_kernel(
    "moe",
    "apply",
    name="gluon_mxfp8_precomputed_moe_apply_gfx950",
    solution="gluon",
    weight_preprocessor=gluon_mxfp8_moe_weights_gfx950,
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
        "expert_id_repeats": frozenset({False, True}),
        "topk_weights_dtype": frozenset({torch.float32}),
        "supports_finalize": frozenset({True}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({False}),
        "ep_size": frozenset({1}),
        "supports_all_to_all_ep": frozenset({False}),
        "ispp_alignment": frozenset({32}),
        "hidden_alignment": frozenset({32}),
        "internal_activation_dtype": frozenset({"input"}),
        "supports_bias": frozenset({False}),
        "combine_order": frozenset({"rank"}),
    },
    priority=Priority.SPECIALIZED,
)
def gluon_mxfp8_precomputed_moe_apply_gfx950(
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
    """Apply TP-local MXFP8 experts and return finalized BF16 token states.

    Routing is provided by the caller; TP reduction remains owned by the
    runtime. IDs outside the expert bank contribute zero. Repeated IDs retain
    distinct route slots. EP, deferred output and PDL are unsupported.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.moe_align_device import (
        moe_align_block_size_device,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp8 import (
        launch_gluon_mxfp8_precomputed_moe_apply_combine_gfx950,
        launch_gluon_mxfp8_precomputed_moe_apply_gfx950,
    )

    if not do_finalize or enable_pdl:
        raise ValueError("Gluon MXFP8 requires finalized output without PDL")
    if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("Gluon MXFP8 requires contiguous BF16 token rows")
    if (
        topk_ids.ndim != 2
        or topk_weights.shape != topk_ids.shape
        or x.shape[0] != topk_ids.shape[0]
    ):
        raise ValueError("Each input row requires matching route IDs and weights")
    tokens, top_k = topk_ids.shape
    if tokens >= 1 << 24 or not 0 < top_k <= 256:
        raise ValueError("The aligner packs 24 token bits and 8 route-slot bits")
    experts, twice_intermediate, hidden = w.w13_weight.shape
    # The reused sorter stores padded row counts as int32.
    route_bucket = 1 << (max(1, tokens * top_k) - 1).bit_length()
    if route_bucket + experts * 16 >= 1 << 31:
        raise ValueError("Padded route count exceeds the aligner int32 range")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Route IDs must be int32 or int64")
    if topk_weights.dtype != torch.float32:
        raise ValueError("Route weights must be FP32")
    if hidden != x.shape[1] or w.w13_weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected prepared MXFP8 weights matching the input width")
    if tokens == 0:
        return torch.empty_like(x)
    # Preserve the invalid-ID contract before narrowing: an int64 ID such
    # as 2**32 + 1 must not wrap into local expert 1.
    if topk_ids.dtype == torch.int64:
        topk_ids = torch.where((topk_ids >= 0) & (topk_ids < experts), topk_ids, -1)
    ids = topk_ids.to(torch.int32).contiguous()
    routes = topk_weights.to(torch.float32).contiguous()
    # A fixed tile improves both decode and prefill without batch-size specialization.
    sorted_ids, sorted_experts, _, num_valid = moe_align_block_size_device(
        ids, routes, experts, 16
    )
    xq, xs = quantize_mxfp8(x, solution="triton")
    intermediate = launch_gluon_mxfp8_precomputed_moe_apply_gfx950(
        xq,
        xs,
        w.w13_weight,
        w.w13_weight_scale,
        sorted_ids,
        sorted_experts,
        num_valid,
        tokens=tokens,
        top_k=top_k,
        gate_up=True,
        alpha=w.swiglu_arg.alpha,
        beta=w.swiglu_beta,
        limit=w.swiglu_arg.limit,
        block_m=16,
        block_n=64,
        block_k=512,
    )
    iq, scales = quantize_mxfp8(intermediate, solution="triton")
    down = launch_gluon_mxfp8_precomputed_moe_apply_gfx950(
        iq,
        scales,
        w.w2_weight,
        w.w2_weight_scale,
        sorted_ids,
        sorted_experts,
        num_valid,
        tokens=tokens,
        top_k=top_k,
        gate_up=False,
        alpha=w.swiglu_arg.alpha,
        beta=w.swiglu_beta,
        limit=w.swiglu_arg.limit,
        block_m=16,
        block_n=64,
        block_k=512,
    )
    return launch_gluon_mxfp8_precomputed_moe_apply_combine_gfx950(
        down, ids, routes, experts=experts
    )
