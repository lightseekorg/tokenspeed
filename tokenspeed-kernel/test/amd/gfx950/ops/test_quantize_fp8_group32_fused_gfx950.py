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

"""The gfx950 Gluon SwiGLU and RMSNorm group-32 UE8M0 quantizers match the
Triton kernels."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.quantization.triton import (
    triton_rmsnorm_fp8_group32_ue8m0,
    triton_silu_and_mul_fp8_group32_ue8m0,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.quantization import (  # noqa: E402
    gluon_rmsnorm_fp8_group32_ue8m0_gfx950,
    gluon_silu_and_mul_fp8_group32_ue8m0_gfx950,
    launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950,
    launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950,
)

DEVICE = "cuda"


def _check(rows):
    torch.manual_seed(rows)
    x = (torch.randn(rows, 2 * 2304, device=DEVICE) * 3).to(torch.bfloat16)
    x[0, :32] = 0  # The 1e-4 amax floor.
    # DeepSeek V4.1 serves without a SwiGLU clamp.
    for limit in (None, 10.0):
        expected = triton_silu_and_mul_fp8_group32_ue8m0(x, limit)
        actual = launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(x, limit)
        assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
        assert torch.equal(actual[1], expected[1])

    # Strided rows; 1536 is not a power of two, so the kernel masks lanes.
    for k in (1024, 1536):
        rows_k = x[:, :k]
        weight = torch.randn(k, device=DEVICE).to(torch.bfloat16)
        expected = triton_rmsnorm_fp8_group32_ue8m0(
            rows_k, weight, 1e-6, scale_layout="canonical", return_normalized=True
        )
        actual = launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
            rows_k, weight, 1e-6, True
        )
        codes_only = launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
            rows_k, weight, 1e-6, False
        )
        assert codes_only[0] is None
        assert torch.equal(codes_only[1].view(torch.uint8), actual[1].view(torch.uint8))
        assert torch.equal(codes_only[2], actual[2])
        # The row sum runs in another order: a normalized value may differ by
        # one BF16 ulp, and its E4M3 code by one step.
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=2**-7)
        torch.testing.assert_close(
            actual[1].float(), expected[1].float(), atol=2**-9, rtol=2**-3
        )
        assert torch.equal(actual[2], expected[2])


def test_fused_quantizers_match_triton():
    _check(7)
    with assert_no_triton_compile(
        gluon_silu_and_mul_fp8_group32_ue8m0_gfx950,
        gluon_rmsnorm_fp8_group32_ue8m0_gfx950,
    ):
        _check(8192)
