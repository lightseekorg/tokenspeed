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


"""Ascend TileKernels for unjoined hyper-connection stages."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

if current_platform().is_ascend_950 and all(
    has_optional_package(lib) for lib in ("tile_kernels", "deep_gemm")
):
    bf16 = dense_tensor_format(torch.bfloat16)
    fp32 = dense_tensor_format(torch.float32)
    for mode, signature, traits in (
        (
            "mhc_post",
            format_signature(hidden_states=bf16, residual=bf16, post=fp32, comb=fp32),
            {"hc_mult": frozenset({4})},
        ),
        (
            "mhc_apply_pre",
            format_signature(residual=bf16, pre=fp32),
            {"hc_mult": frozenset({4})},
        ),
        (
            "mhc_apply_pre_fp8_group32",
            format_signature(residual=bf16, pre=fp32),
            {"hc_mult": frozenset({4})},
        ),
        (
            "mhc_mixes",
            format_signature(residual=bf16),
            # Prenorm projects four streams in whole 256-element K blocks.
            {"hidden_size_align": frozenset({64})},
        ),
    ):
        name = f"ascend_tile_{mode}"
        register_kernel(
            "residual",
            mode,
            name=name,
            solution="tile_kernels",
            signatures=frozenset({signature}),
            traits=traits,
            capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
            priority=Priority.PERFORMANT,
        )(ImportRef("tokenspeed_kernel.thirdparty.ascend.mhc", name))
