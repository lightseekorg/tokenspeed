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


"""Verify shifted HC and the FP8 handoff used by the next projection."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("deep_gemm")
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.numerics.torch.residual import torch_mhc_mixes, torch_mhc_post
from tokenspeed_kernel.ops.residual import (
    try_mhc_shifted_post_pre_norm,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("rows", [1, 37, 512])
def test_shifted_mhc(rows):
    gen = torch.Generator(device="cpu").manual_seed(41)

    def rand(*shape):
        return torch.randn(shape, generator=gen)

    hidden = 5120
    x, r = rand(rows, hidden).bfloat16(), rand(rows, 4, hidden).bfloat16()
    pre, post, comb = (
        rand(rows, 4).sigmoid(),
        rand(rows, 4).sigmoid() * 2,
        rand(rows, 4, 4).softmax(-2),
    )
    w, s, b = rand(24, 4 * hidden) * 0.02, torch.tensor([0.7, 1.1, 0.5]), rand(24) * 0.1
    norm = (1 + rand(hidden) * 0.1).bfloat16()
    new_r = torch_mhc_post(x, r, post, comb)
    y = (new_r.float() * pre.unsqueeze(-1)).sum(1).bfloat16().float()
    y = (
        y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * norm.float()
    ).bfloat16()
    ref = (new_r, y, *torch_mhc_mixes(new_r, w, s, b, 1e-20, 1e-6, 20))
    args = [v.npu() for v in (x, r, pre, post, comb, w, s, b)] + [
        1e-20,
        1e-6,
        20,
        norm.npu(),
        1e-5,
    ]
    for func in (
        try_mhc_shifted_post_pre_norm,
        try_mhc_shifted_post_pre_norm_quantize_fp8,
    ):
        out = func(*args)
        assert out is not None
        for actual, expected in zip(out[:5], ref, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.01)
        if len(out) == 7:
            codes, exponents = quantize_fp8_ue8m0_groups(
                out[1].cpu(), 32, min_amax=1e-4
            )
            torch.testing.assert_close(
                out[5].view(torch.uint8).cpu(), codes.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(
                out[6].cpu().contiguous().view(torch.uint8),
                exponents.to(torch.uint8),
                rtol=0,
                atol=0,
            )
