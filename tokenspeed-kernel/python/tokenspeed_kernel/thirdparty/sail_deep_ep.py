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

"""T-HEAD DeepEP and masked expert GEMMs."""

from __future__ import annotations

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.thirdparty.sail import _initialize_runtime


def get_buffer_class():
    """Load the optional PPU DeepEP buffer class."""
    from deep_ep import Buffer

    return Buffer


def available() -> bool:
    return has_optional_package("deep_ep", "deep_gemm")


def masked_moe(x, w13, w2, counts, expected_m, *, mxfp4: bool):
    """Compute unweighted expert rows in DeepEP's fixed-capacity layout."""
    import deep_gemm

    values = x[0] if mxfp4 else x
    _initialize_runtime(values.device.index)
    experts, capacity = values.shape[:2]
    gate_up = torch.empty(
        (experts, capacity, w13[0].shape[1] if mxfp4 else w13.shape[1]),
        device=values.device,
        dtype=torch.bfloat16,
    )
    if mxfp4:
        deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
            x, w13, None, gate_up, counts, expected_m
        )
    else:
        deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_masked(
            x, w13, gate_up, counts, expected_m
        )
    activated = deep_gemm.activation_and_mul_masked(
        deep_gemm.ActivationMode.SILU,
        deep_gemm.QuantMode.MXFP4 if mxfp4 else deep_gemm.QuantMode.BF16,
        gate_up,
        counts,
        expected_m=expected_m,
    )
    output = torch.empty(
        (experts, capacity, w2[0].shape[1] if mxfp4 else w2.shape[1]),
        device=values.device,
        dtype=torch.bfloat16,
    )
    if mxfp4:
        deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
            activated, w2, None, output, counts, expected_m
        )
    else:
        deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_masked(
            activated, w2, output, counts, expected_m
        )
    return output
