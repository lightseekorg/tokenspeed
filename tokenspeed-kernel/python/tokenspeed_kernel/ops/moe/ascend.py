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

"""Ascend MoE kernel registrations."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_precomputed_moe_apply as _moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_process_moe_weights as _process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_precomputed_moe_apply as _int8_moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_process_moe_weights as _int8_process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_softmax_bias_topk as _softmax_bias_topk,
    )

    _CAPABILITY = CapabilityRequirement(vendors=frozenset({"ascend"}))

    if current_platform().is_ascend_950 and has_optional_package("deep_gemm"):
        module = "tokenspeed_kernel_npu.ops.mega_moe"
        register_kernel(
            "moe",
            "router_topk",
            name="ascend_bf16_mega_gate",
            features={"routing_out", "random_routing", "masked_routing"},
            solution="deepgemm",
            capability=_CAPABILITY,
            signatures=format_signatures(
                ("hidden_states", "gate_weight"), "dense", {torch.bfloat16}
            ),
            traits={
                "score_function": frozenset({"sqrt_softplus"}),
                "routing_kind": frozenset({"plain", "bias"}),
                "renormalize": frozenset({True}),
                "mega_gate_geometry": frozenset({True}),
                "supports_image_bias": frozenset({False}),
                "supports_out": frozenset({False, True}),
            },
            priority=Priority.PERFORMANT,
        )(ImportRef(module, "ascend_bf16_mega_gate"))

        register_kernel(
            "moe",
            "apply",
            name="ascend_deep_gemm_mxfp4_mega_moe_apply",
            features={"routed_fp8_input_buffers", "decode_low_latency"},
            solution="mega_moe",
            capability=_CAPABILITY,
            signatures=format_signatures("x", "dense", {torch.bfloat16}),
            traits={
                "weight_dtype": frozenset({"mxfp4"}),
                "activation": frozenset({"silu", "swiglu"}),
                "routing_mode": frozenset({"precomputed_topk"}),
                "supports_deferred_finalize": frozenset({False}),
                "supports_ep": frozenset({True}),
                "supports_all_to_all_ep": frozenset({False}),
                "persistent_workspace": frozenset({True}),
                "swiglu_form": frozenset({"standard"}),
                "activation_clamped": frozenset({False, True}),
                "internal_activation_dtype": frozenset({"input"}),
                "ispp_alignment": frozenset({256}),
                "ispp_min": frozenset({512}),
                "hidden_alignment": frozenset({512}),
                "supports_bias": frozenset({False}),
                "combine_order": frozenset({"rank"}),
            },
            priority=Priority.SPECIALIZED,
            weight_preprocessor=ImportRef(module, "process_weights"),
        )(ImportRef(module, "ascend_deep_gemm_mxfp4_mega_moe_apply"))

    if current_platform().is_ascend_950:
        from tokenspeed_kernel_npu.ops.mxfp8 import (
            ascend_mxfp8_precomputed_moe_apply as _mxfp8_moe_apply,
        )
        from tokenspeed_kernel_npu.ops.mxfp8 import (
            ascend_mxfp8_process_moe_weights as _mxfp8_process_weights,
        )

        @register_kernel(
            "moe",
            "apply",
            name="ascend_mxfp8_precomputed_moe_apply",
            solution="torch_npu",
            capability=_CAPABILITY,
            signatures=format_signatures("x", "dense", {torch.bfloat16}),
            traits={
                "weight_dtype": frozenset({"mxfp8"}),
                "activation": frozenset({"silu", "swiglu"}),
                "routing_mode": frozenset({"precomputed_topk"}),
                "supports_deferred_finalize": frozenset({False}),
                "supports_ep": frozenset({True}),
                "supports_all_to_all_ep": frozenset({False}),
                "ispp_alignment": frozenset({64}),
                "internal_activation_dtype": frozenset({"mxfp8"}),
                "supports_bias": frozenset({False}),
            },
            priority=Priority.SPECIALIZED,
            features={"ascend", "npu_graph", "mxfp8"},
            weight_preprocessor=_mxfp8_process_weights,
        )
        def mxfp8_moe_apply(**kwargs):
            return _mxfp8_moe_apply(**kwargs)

    @register_kernel(
        "moe",
        "softmax_bias_topk",
        name="ascend_softmax_bias_topk",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures(
            "router_logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
        features={"ascend", "latency"},
    )
    def softmax_bias_topk(**kwargs):
        return _softmax_bias_topk(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_bf16_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"unquant"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "cuda_graph"},
        weight_preprocessor=_process_weights,
    )
    def moe_apply(**kwargs):
        return _moe_apply(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_int8_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"int8"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"int8"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "npu_graph", "w8a8", "nz"},
        weight_preprocessor=_int8_process_weights,
    )
    def int8_moe_apply(**kwargs):
        return _int8_moe_apply(**kwargs)


__all__ = ["moe_apply", "softmax_bias_topk"]
