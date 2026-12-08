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


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize(
    "rows,inner", [(1, 2304), (7, 2304), (64, 2304), (8192, 2304), (3, 576), (5, 96)]
)
def test_silu_and_mul_matches_triton(rows, inner, limit):
    generator = torch.Generator(device=DEVICE).manual_seed(rows * inner)
    x = torch.randn(rows, 2 * inner, device=DEVICE, generator=generator) * 3
    x = x.to(torch.bfloat16)
    x[0, :32] = 0  # The 1e-4 amax floor.
    expected = triton_silu_and_mul_fp8_group32_ue8m0(x, limit)
    actual = launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(x, limit)
    assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(actual[1], expected[1])


@pytest.mark.parametrize(
    "rows,k",
    [(1, 1024), (5, 1024), (64, 1024), (8192, 1024), (3, 1536), (2, 96), (4, 7168)],
)
@pytest.mark.parametrize("padding", [0, 512])
def test_rmsnorm_matches_triton(rows, k, padding):
    generator = torch.Generator(device=DEVICE).manual_seed(rows * k + padding)
    x = torch.randn(rows, k + padding, device=DEVICE, generator=generator) * 2
    x = x.to(torch.bfloat16)[:, :k]
    weight = torch.randn(k, device=DEVICE, generator=generator).to(torch.bfloat16)
    expected = triton_rmsnorm_fp8_group32_ue8m0(
        x, weight, 1e-6, scale_layout="canonical"
    )
    actual = launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(x, weight, 1e-6)
    # The row sum runs in another order: a normalized value may differ by one
    # BF16 ulp, and its code and scale with it.
    for got, want in zip(actual, expected):
        got, want = got.view(torch.uint8), want.view(torch.uint8)
        assert (got != want).float().mean().item() < 1e-4
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-2, atol=0)


def test_row_counts_do_not_recompile():
    weight = torch.randn(1024, device=DEVICE).to(torch.bfloat16)

    def run(rows):
        x = torch.randn(rows, 4608, device=DEVICE).to(torch.bfloat16)
        launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(x, 10.0)
        launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(x[:, :1024], weight, 1e-6)

    run(16)
    run(3)
    with assert_no_triton_compile(
        gluon_silu_and_mul_fp8_group32_ue8m0_gfx950,
        gluon_rmsnorm_fp8_group32_ue8m0_gfx950,
    ):
        for rows in (1, 5, 16, 33, 64, 257, 8192):
            run(rows)
