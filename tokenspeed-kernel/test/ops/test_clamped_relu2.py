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

"""Tests for the tanh-clamped squared-ReLU activation kernel."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.activation import (
    torch_clamped_relu2,
    torch_clamped_relu2_round_before_square,
)
from tokenspeed_kernel.ops.activation import clamped_relu2
from tokenspeed_kernel.ops.activation.triton import _clamped_relu2_kernel
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize("shape", [(1, 7168), (17, 4096), (33, 22528), (7, 100)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("pdl", [False, True])
def test_clamped_relu2_matches_fp32_square_reference(
    shape: tuple[int, int], dtype: torch.dtype, pdl: bool
) -> None:
    if pdl and not current_platform().is_hopper_plus:
        pytest.skip("PDL requires NVIDIA SM90+")
    pdl_enabled(overwrite=pdl)
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=dtype) * 12.0
    actual = clamped_relu2(x, clamp_scale=16.0)
    expected = torch_clamped_relu2(x, 16.0)
    torch.cuda.synchronize()
    atol = 1e-5 if dtype == torch.float32 else 0.0
    rtol = 1e-5 if dtype == torch.float32 else 0.0
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_clamped_relu2_keeps_fp32_through_square() -> None:
    """Verify mlp.py rounding (FP32 through square) differs from moe.py rounding."""
    # Choose values where BF16 rounding before squaring shifts the output.
    vals = torch.linspace(0.5, 18.0, 2048, device="cuda", dtype=torch.bfloat16)
    actual = clamped_relu2(vals, clamp_scale=16.0)
    mlp_ref = torch_clamped_relu2(vals, 16.0)
    moe_ref = torch_clamped_relu2_round_before_square(vals, 16.0)
    assert torch.equal(actual, mlp_ref)
    assert not torch.equal(mlp_ref, moe_ref)


def test_clamped_relu2_propagates_nan_and_handles_negatives() -> None:
    x = torch.tensor(
        [[-100.0, -0.5, 0.0, 1.0, 16.0, 1000.0, float("nan")]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    actual = clamped_relu2(x, clamp_scale=16.0)
    assert torch.equal(
        actual[0, :3], torch.zeros(3, device="cuda", dtype=torch.bfloat16)
    )
    assert actual[0, 5].item() == pytest.approx(256.0, rel=1e-2)
    assert torch.isnan(actual[0, 6]).item()


def test_clamped_relu2_in_place_and_strided_rows() -> None:
    wide = torch.randn(5, 2048, device="cuda", dtype=torch.bfloat16) * 8.0
    x = wide[:, :1500]
    expected = torch_clamped_relu2(x, 16.0)
    untouched = wide[:, 1500:].clone()
    out = clamped_relu2(x, clamp_scale=16.0, out=x)
    assert out is x
    assert torch.equal(x, expected)
    assert torch.equal(wide[:, 1500:], untouched)


def test_clamped_relu2_compiles_once_across_shapes_and_scales() -> None:
    x = torch.randn(300, 4096, device="cuda", dtype=torch.bfloat16)
    clamped_relu2(x[:3, :1000], clamp_scale=16.0)
    with assert_no_triton_compile(_clamped_relu2_kernel):
        for rows, cols, scale in (
            (1, 768, 16.0),
            (16, 1536, 16.0),
            (37, 2048, 8.0),
            (300, 4096, 12.0),
            (5, 137, 16.0),
        ):
            clamped_relu2(x[:rows, :cols], clamp_scale=scale)


def test_clamped_relu2_contract() -> None:
    x_gpu = torch.randn(0, 64, device="cuda", dtype=torch.bfloat16)
    assert clamped_relu2(x_gpu, clamp_scale=16.0).shape == (0, 64)

    # The numerical reference is torch_clamped_relu2; this op is GPU-only.
    with pytest.raises(ValueError, match="GPU"):
        clamped_relu2(torch.randn(4, 64, dtype=torch.bfloat16), clamp_scale=16.0)

    x = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive"):
        clamped_relu2(x, clamp_scale=0.0)
    with pytest.raises(ValueError, match="positive"):
        clamped_relu2(x, clamp_scale=-16.0)
    with pytest.raises(ValueError, match="stride"):
        clamped_relu2(x.t(), clamp_scale=16.0)
