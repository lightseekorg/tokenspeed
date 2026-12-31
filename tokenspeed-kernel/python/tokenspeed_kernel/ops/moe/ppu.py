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

"""Bind PPU experts to the MoE registry, weight broker and communication plans."""

from __future__ import annotations

from functools import partial

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.moe._triton.bf16 import _check_route_tensors, _route_outputs
from tokenspeed_kernel.ops.moe._triton.common import _validate_topk
from tokenspeed_kernel.ops.moe.deep_ep import _marlin_mxfp4_get_dispatcher
from tokenspeed_kernel.ops.moe.deep_gemm import _warmup_m_values, mega_moe_live_requests
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.weights import get_weight_broker
from tokenspeed_kernel.workspace import persistent_workspace_region

_register = partial(
    register_kernel,
    "moe",
    "apply",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    priority=Priority.PERFORMANT,
)
_deep_gemm_available = partial(has_optional_package, "deep_gemm")
_deepep_available = partial(has_optional_package, "deep_ep", "deep_gemm")

_COMMON_TRAITS = {
    "activation": frozenset({"silu", "swiglu"}),
    "swiglu_form": frozenset({"standard"}),
    "activation_clamped": frozenset({False}),
    "routing_mode": frozenset({"precomputed_topk"}),
    "supports_ep": frozenset({True, False}),
    "supports_all_to_all_ep": frozenset({False}),
    "combine_order": frozenset({"rank"}),
    "supports_bias": frozenset({False}),
}
_MXFP4_TRAITS = {
    **_COMMON_TRAITS,
    "weight_dtype": frozenset({"mxfp4"}),
    "activation_scale_calculation_mode": frozenset({"ceil"}),
    "internal_activation_dtype": frozenset({"mxfp4"}),
    "expert_id_repeats": frozenset({False}),
}
_LOCAL_TRAITS = {
    "supports_deferred_finalize": frozenset({True, False}),
    "deferred_finalize_is_slot_sum": frozenset({True}),
    "ispp_alignment": frozenset({32}),
}
_BF16_TRAITS = {
    **_COMMON_TRAITS,
    **_LOCAL_TRAITS,
    "weight_dtype": frozenset({"unquant"}),
    "internal_activation_dtype": frozenset({"input"}),
    "hidden_alignment": frozenset({128}),
    "precision_policy": frozenset({"default"}),
}


_DEEPEP_TRAITS = {
    "supports_ep": frozenset({True}),
    "supports_all_to_all_ep": frozenset({True}),
    "a2a_backend": frozenset({"deepep"}),
    "deepep_modes": frozenset({"normal", "low_latency"}),
    "supports_deferred_finalize": frozenset({False}),
    "expert_id_repeats": frozenset({False}),
    "hidden_alignment": frozenset({128}),
    "ispp_alignment": frozenset({32}),
    "precision_policy": frozenset({"default"}),
}


_mxfp4_weights = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.moe.deep_gemm", "process_weights"),
    get_broker=get_weight_broker,
)
_local_experts = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.moe.deep_gemm", "local_experts"),
    validate_topk=_validate_topk,
    check_route_tensors=_check_route_tensors,
    workspace_region=persistent_workspace_region,
)

_register(
    name="ppu_mxfp4_precomputed_moe_apply",
    solution="deep_gemm",
    traits={
        **_MXFP4_TRAITS,
        **_LOCAL_TRAITS,
        "hidden_alignment": frozenset({32}),
    },
    features={"cuda_graph"},
    availability=_deep_gemm_available,
    weight_preprocessor=_mxfp4_weights,
)(_local_experts)
_register(
    name="deep_gemm_ppu_bf16_precomputed_moe_apply",
    solution="deep_gemm",
    traits=_BF16_TRAITS,
    features={"cuda_graph"},
    availability=_deep_gemm_available,
)(_local_experts)


def triton_bf16_routes(x, w, ids, *, expert_offset: int):
    """Return the portable BF16 expert results in canonical top-k order."""
    routes = _route_outputs(
        x, w.w13_weight, w.w2_weight, ids, "silu", 1.0, None, expert_offset, False
    ).view(-1, x.shape[1])
    return routes, torch.arange(ids.numel(), dtype=torch.int32, device=x.device)


@_register(
    name="ppu_bf16_precomputed_moe_apply",
    solution="triton",
    traits=_BF16_TRAITS,
    features={"cuda_graph"},
    priority=Priority.PORTABLE,
)
def ppu_bf16_precomputed_moe_apply(*args, **kwargs):
    from tokenspeed_kernel_ppu.ops.moe.routing import apply_bf16

    return apply_bf16(
        *args,
        validate_topk=_validate_topk,
        check_route_tensors=_check_route_tensors,
        triton_bf16_routes=triton_bf16_routes,
        **kwargs,
    )


ppu_bf16_precomputed_moe_apply._tokenspeed_warmup = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.moe.routing", "warmup_bf16"),
    apply=ppu_bf16_precomputed_moe_apply,
)

# Both Marlin and PPU experts exchange unquantized BF16 rows.
_deepep_experts = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.moe.deep_gemm", "deepep_experts"),
    validate_topk=_validate_topk,
    get_dispatcher=_marlin_mxfp4_get_dispatcher,
    workspace_region=persistent_workspace_region,
    triton_bf16_routes=triton_bf16_routes,
)
_register(
    name="deep_gemm_ppu_bf16_deepep_moe_apply",
    solution="deep_gemm",
    traits={
        **_COMMON_TRAITS,
        **_DEEPEP_TRAITS,
        "weight_dtype": frozenset({"unquant"}),
        "internal_activation_dtype": frozenset({"input"}),
    },
    availability=_deepep_available,
)(_deepep_experts)
_register(
    name="deep_gemm_ppu_mxfp4_deepep_moe_apply",
    solution="deep_gemm",
    traits={**_MXFP4_TRAITS, **_DEEPEP_TRAITS},
    availability=_deepep_available,
    weight_preprocessor=_mxfp4_weights,
)(_deepep_experts)


@_register(
    name="ppu_mxfp4_mega_moe_apply",
    solution="mega_moe",
    traits={
        **_MXFP4_TRAITS,
        "supports_deferred_finalize": frozenset({False}),
        "persistent_workspace": frozenset({True}),
        "hidden_alignment": frozenset({512}),
        "ispp_alignment": frozenset({64}),
    },
    features={"cuda_graph"},
    availability=_deep_gemm_available,
    priority=Priority.SPECIALIZED,
    weight_preprocessor=partial(
        ImportRef("tokenspeed_kernel_ppu.ops.moe.mega_moe", "process_weights"),
        get_broker=get_weight_broker,
        workspace_region=persistent_workspace_region,
        live_requests=mega_moe_live_requests,
    ),
)
def ppu_mxfp4_mega_moe_apply(*args, **kwargs):
    from tokenspeed_kernel_ppu.ops.moe.mega_moe import apply

    return apply(
        *args,
        workspace_region=persistent_workspace_region,
        live_requests=mega_moe_live_requests,
        **kwargs,
    )


ppu_mxfp4_mega_moe_apply._tokenspeed_warmup = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.moe.mega_moe", "warmup"),
    workspace_region=persistent_workspace_region,
    warmup_m_values=_warmup_m_values,
    apply=ppu_mxfp4_mega_moe_apply,
)
