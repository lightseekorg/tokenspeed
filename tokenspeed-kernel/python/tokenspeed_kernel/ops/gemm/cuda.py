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

"""CUDA GEMM kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.cuda.dsv3_gemm import dsv3_router_gemm


@register_kernel(
    "gemm",
    "dsv4_linear_fp32",
    name="cuda_dsv3_dsv4_linear_fp32",
    solution="cuda",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(10, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset(
        format_signature(
            hidden_states=dense_tensor_format(torch.bfloat16),
            weight=dense_tensor_format(weight_dtype),
        )
        for weight_dtype in (torch.bfloat16, torch.float32)
    ),
    traits={
        "has_tokens": frozenset({True}),
        "hidden_rank": frozenset({2}),
    },
    priority=Priority.SPECIALIZED,
)
def cuda_dsv3_dsv4_linear_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Run the DSV3 router GEMM specialization."""
    return dsv3_router_gemm(
        hidden_states,
        weight,
        out_dtype=torch.float32,
        enable_pdl=enable_pdl,
    )


__all__ = ["cuda_dsv3_dsv4_linear_fp32", "dsv3_router_gemm"]
