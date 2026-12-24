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

"""Sparse block FP8 and dynamic MXFP4 experts on RDNA 3.5."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_GFX1151 = CapabilityRequirement(
    vendors=frozenset({"amd"}),
    min_arch_version=ArchVersion(11, 5),
    max_arch_version=ArchVersion(11, 5),
)
_TRAITS = {
    "num_experts_min": frozenset({32}),
    "num_experts_max": frozenset({512}),
    "activation": frozenset({"silu", "swiglu"}),
    "routing_mode": frozenset({"precomputed_topk"}),
    "supports_deferred_finalize": frozenset({False}),
    "supports_ep": frozenset({False}),
    "supports_all_to_all_ep": frozenset({False}),
    "supports_bias": frozenset({False}),
    "hidden_alignment": frozenset({128}),
}


def _check_plan(plan: dict, weight_dtype: str) -> None:
    # An exact override can bypass registry constraints.
    if not _GFX1151.satisfied_by(current_platform()):
        raise ValueError("Sparse Gluon MoE requires AMD gfx1151")
    if plan["weight_dtype"] != weight_dtype:
        raise ValueError(f"Expected {weight_dtype} expert weights")
    if (
        plan.get("precision_policy", "default") != "default"
        or plan.get("output_scale", 1.0) != 1.0
    ):
        raise ValueError(
            "Sparse Gluon MoE requires default precision and unit output scale"
        )


def _portable_ids(ids: torch.Tensor, experts: int) -> torch.Tensor:
    # The portable routing table uses int32. Do not let invalid int64 ids
    # wrap to real experts when a batch crosses the workspace limit.
    return ids.clamp(-1, experts) if ids.dtype == torch.int64 else ids


def _gluon_rows(x: torch.Tensor, w: torch.nn.Module, ids: torch.Tensor) -> int:
    """Return the full row count, zero for fallback, or a startup-only prefix."""
    from tokenspeed_kernel_amd.ops.gfx1151.moe import route_limit

    experts, width, _ = w.w13_weight.shape
    rows, top = ids.shape
    limit = route_limit(experts, width, x.shape[1])
    if not limit or not top:
        return 0
    if rows * top <= limit:
        return rows
    if not is_warming_up():
        return 0
    # An oversized prefill uses Triton. Also warm bounded Gluon schedules
    # on its prefix. More than 128 routes always covers the non-split path.
    return min(limit // top, 128 // top + 1)


@register_kernel(
    "moe",
    "apply",
    name="gluon_fp8_moe_apply_gfx1151",
    solution="gluon",
    capability=_GFX1151,
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        **_TRAITS,
        "weight_dtype": frozenset({"fp8"}),
        "ispp_alignment": frozenset({128}),
        "internal_activation_dtype": frozenset({"input"}),
        "fp8_scale_block_shape": frozenset({(128, 128)}),
    },
    priority=Priority.SPECIALIZED,
)
def gluon_fp8_moe_apply_gfx1151(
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
) -> torch.Tensor:
    """Apply block FP8 experts with the original BF16 and scale boundaries."""
    _check_plan(plan, "fp8")
    if plan.get("internal_activation_dtype") not in (None, "input"):
        raise ValueError("gfx1151 block FP8 requires BF16 activations")
    from tokenspeed_kernel.ops.moe._triton.common import _swiglu_params
    from tokenspeed_kernel.ops.moe._triton.fp8 import (
        _triton_fp8_moe_impl,
        _validate_fp8_moe,
    )

    topk_weights, topk_ids = _validate_fp8_moe(
        plan, x, w, topk_weights, topk_ids, do_finalize
    )
    rows = _gluon_rows(x, w, topk_ids)
    if rows:
        full = rows == x.shape[0]
        from tokenspeed_kernel_amd.ops.gfx1151.moe import (
            launch_gluon_fp8_moe_apply_gfx1151,
        )

        output = launch_gluon_fp8_moe_apply_gfx1151(
            x if full else x[:rows],
            w.w13_weight,
            w.w13_weight_scale_inv,
            w.w2_weight,
            w.w2_weight_scale_inv,
            topk_weights if full else topk_weights[:rows],
            topk_ids if full else topk_ids[:rows],
            *_swiglu_params(w),
            warm_variants=is_warming_up(),
        )
        if full:
            return output
    topk_ids = _portable_ids(topk_ids, w.w13_weight.shape[0])
    return _triton_fp8_moe_impl(x, w, topk_weights, topk_ids)


def gluon_mxfp4_moe_weights_gfx1151(plan: dict, w: torch.nn.Module) -> None:
    """Validate the shared, unmodified linear checkpoint layout."""
    from tokenspeed_kernel.ops.moe.triton import triton_mxfp4_moe_weights

    triton_mxfp4_moe_weights(plan, w)


@register_kernel(
    "moe",
    "apply",
    name="gluon_mxfp4_moe_apply_gfx1151",
    solution="gluon",
    weight_preprocessor=gluon_mxfp4_moe_weights_gfx1151,
    capability=_GFX1151,
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        **_TRAITS,
        "weight_dtype": frozenset({"mxfp4"}),
        "swiglu_form": frozenset({"standard"}),
        "activation_clamped": frozenset({False}),
        "ispp_alignment": frozenset({64}),
        "internal_activation_dtype": frozenset({"mxfp4"}),
    },
    priority=Priority.SPECIALIZED,
)
def gluon_mxfp4_moe_apply_gfx1151(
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
) -> torch.Tensor:
    """Apply dynamic MXFP4 experts on the linear Quark layout."""
    _check_plan(plan, "mxfp4")
    from tokenspeed_kernel.ops.moe._triton.mxfp4 import _moe, _validate

    if (
        plan["internal_activation_dtype"] != "mxfp4"
        or x.dtype != torch.bfloat16
        or do_finalize is not True
    ):
        raise ValueError(
            "gfx1151 requires dynamic MXFP4, BF16 input and finalized routing"
        )
    topk_weights, topk_ids, activation, _ = _validate(
        plan, x, w, topk_weights, topk_ids, do_finalize, upcast_weights=False
    )
    # Activation and EP degree are optional at plan time. The linear
    # layout also serves SiTU and sharded experts through portable Triton.
    ep_size = int(getattr(w, "ep_size", 1))
    rows = (
        _gluon_rows(x, w, topk_ids)
        if ep_size == 1 and activation in {"silu", "swiglu"}
        else 0
    )
    if rows:
        full = rows == x.shape[0]
        from tokenspeed_kernel_amd.ops.gfx1151.moe import (
            launch_gluon_mxfp4_moe_apply_gfx1151,
        )

        output = launch_gluon_mxfp4_moe_apply_gfx1151(
            x if full else x[:rows],
            w.w13_weight,
            w.w13_weight_scale,
            w.w2_weight,
            w.w2_weight_scale,
            topk_weights if full else topk_weights[:rows],
            topk_ids if full else topk_ids[:rows],
        )
        if full:
            return output
    topk_ids = _portable_ids(topk_ids, w.w13_weight.shape[0] * ep_size)
    return _moe(plan, x, w, topk_weights, topk_ids, do_finalize)
