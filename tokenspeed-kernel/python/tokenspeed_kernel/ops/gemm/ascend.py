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

"""Native packed-scale projections on Ascend 950."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_ascend_950 and has_optional_package("deep_gemm"):
    _module = "tokenspeed_kernel_npu.ops.fp8_projection"
    _ascend = CapabilityRequirement(vendors=frozenset({"ascend"}))
    register_kernel(
        "gemm",
        "dsv4_linear_fp32",
        name="ascend_deepgemm_bf16_linear_fp32",
        solution="deepgemm",
        capability=_ascend,
        signatures=format_signatures(
            ("hidden_states", "weight"), "dense", {torch.bfloat16}
        ),
        traits={
            "hidden_rank": frozenset({2}),
            "weight_contiguous": frozenset({True}),
            "bf16_gemm_aligned": frozenset({True}),
        },
        priority=Priority.PERFORMANT,
    )(ImportRef(_module, "ascend_deepgemm_bf16_linear_fp32"))
    register_kernel(
        "gemm",
        "dsv4_linear_fp32",
        name="ascend_deepgemm_bf16_head_kn_fp32",
        solution="deepgemm",
        capability=_ascend,
        signatures=format_signatures(
            ("hidden_states", "weight"), "dense", {torch.bfloat16}
        ),
        traits={"head_kn": frozenset({True})},
        priority=Priority.SPECIALIZED,
    )(ImportRef(_module, "ascend_deepgemm_bf16_head_kn_fp32"))
    _operands = format_signatures(("x", "weight"), "dense", {torch.float8_e4m3fn})

    register_kernel(
        "gemm",
        "grouped_fp8_output_projection",
        name="deepgemm_ascend_grouped_fp8_output_projection",
        solution="deepgemm",
        capability=_ascend,
        signatures=_operands,
        traits={
            "groups": frozenset({8}),
            "rank": frozenset({1024}),
            "width": frozenset({4096}),
            "hidden": frozenset({5120}),
        },
        priority=Priority.SPECIALIZED,
    )(ImportRef(_module, "deepgemm_ascend_grouped_fp8_output_projection"))

    for mode, preprocessor in (
        ("grouped_fp8_projection", "grouped_weight_scales"),
        ("grouped_fp8_projection_fp8", "grouped_weight_scales"),
        ("fp8_projection", "weight_scales"),
    ):
        name = f"deepgemm_ascend_{mode}"
        traits = {"aligned": frozenset({True}), "is_npu": frozenset({True})}
        if mode == "fp8_projection":
            traits["scale_dtype"] = frozenset({None, torch.int16})
        register_kernel(
            "gemm",
            mode,
            name=name,
            solution="deepgemm",
            capability=_ascend,
            signatures=_operands,
            traits=traits,
            priority=Priority.PERFORMANT,
            weight_preprocessor=ImportRef(_module, preprocessor),
        )(ImportRef(_module, name))

    register_kernel(
        "gemm",
        "quantize_grouped_fp8_projection_input",
        name="ascend_quantize_grouped_fp8_projection_input",
        solution="torch_npu",
        capability=_ascend,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        priority=Priority.PERFORMANT,
    )(ImportRef(_module, "ascend_quantize_grouped_fp8_projection_input"))
