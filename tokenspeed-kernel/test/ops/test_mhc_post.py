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

import pytest
import torch
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_post_hc4_triton_kernel,
    _mhc_pre_layer_norm_hc4_kernel,
    mhc_pre_layer_norm_hc4,
    triton_mhc_post,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _ref_mhc_pre_layer_norm_hc4(
    pre_mix: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Returns the unfused BF16-rounded mHC pre-mix followed by RMSNorm."""
    mixed = (
        (pre_mix.float().unsqueeze(-1) * residual.float())
        .sum(dim=-2)
        .to(torch.bfloat16)
        .float()
    )
    scale = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (mixed * scale * weight.float()).to(torch.bfloat16)


@pytest.mark.parametrize("hidden", [257, 5120])
def test_hc4_post_preserves_fma_rounding(hidden):
    """Verify hc=4 post preserves FMA rounding across partial and wide tiles."""
    # This cancellation crosses a BF16 rounding boundary if the compiler
    # splits or rearranges the FP32 multiply-add chain. Include a partial
    # block and later blocks so all positions obey the same contract.
    x = torch.full((1, hidden), 5.875, dtype=torch.bfloat16, device="cuda")
    residual = (
        torch.tensor(
            [0.2353515625, -1.9140625, -0.89453125, -1.2734375],
            dtype=torch.bfloat16,
            device="cuda",
        )
        .view(1, 4, 1)
        .expand(1, 4, hidden)
        .contiguous()
    )
    post = torch.zeros((1, 4), dtype=torch.float32, device="cuda")
    post[0, 2] = 0.5795707106590271
    comb = torch.zeros((1, 4, 4), dtype=torch.float32, device="cuda")
    comb[0, :, 2] = torch.tensor(
        [
            0.048366911709308624,
            0.5316871404647827,
            0.8416003584861755,
            0.06851339340209961,
        ],
        dtype=torch.float32,
        device="cuda",
    )
    actual = triton_mhc_post(x, residual, post, comb)
    expected = torch.zeros_like(residual)
    expected[:, 2, :] = 1.5625
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hc4_post_and_pre_layer_norm_no_recompile_across_token_counts():
    """Verify hc=4 post and pre-norm match reference and never recompile."""
    torch.manual_seed(0)
    hidden = 5120
    eps = 1e-6
    weight = torch.randn((hidden,), dtype=torch.bfloat16, device="cuda")

    def run_pair(tokens: int) -> None:
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device="cuda")
        post = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
        comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device="cuda")
        pre = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")

        post_out = triton_mhc_post(x, residual, post, comb)
        ref_post = (
            post.unsqueeze(-1) * x.float().unsqueeze(1)
            + torch.einsum("tik,tih->tkh", comb, residual.float())
        ).to(torch.bfloat16)
        torch.testing.assert_close(post_out, ref_post, rtol=2**-7, atol=1e-5)

        ln_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        mhc_pre_layer_norm_hc4(pre, residual, weight, ln_out, eps=eps)
        ref_ln = _ref_mhc_pre_layer_norm_hc4(pre, residual, weight, eps)
        torch.testing.assert_close(ln_out, ref_ln, rtol=2**-6, atol=1e-4)

    run_pair(8)
    with assert_no_triton_compile(
        _mhc_post_hc4_triton_kernel, _mhc_pre_layer_norm_hc4_kernel
    ):
        for tokens in (1, 17, 129, 1152):
            run_pair(tokens)


def test_hc4_post_and_pre_layer_norm_int64_offsets_past_2gb():
    """Verify hc=4 post and pre-norm address tokens past 2**31 elements."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 12 * (1 << 30):
        pytest.skip("requires at least 12 GiB free GPU memory for >2**31 offset test")

    hidden = 5120
    tokens = (1 << 31) // (4 * hidden) + 2
    assert (tokens - 1) * 4 * hidden >= (1 << 31)

    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device="cuda")
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    post = torch.zeros((tokens, 4), dtype=torch.float32, device="cuda")
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32, device="cuda")

    last = tokens - 1
    residual[last, 0].fill_(2.0)
    x[last].fill_(3.0)
    post[last] = torch.tensor([0.5, 1.0, 1.5, 2.0], device="cuda")
    comb[last, 0, :] = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")

    post_out = triton_mhc_post(x, residual, post, comb)
    expected_last = torch.tensor(
        [3.5, 7.0, 10.5, 14.0], dtype=torch.bfloat16, device="cuda"
    )
    torch.testing.assert_close(
        post_out[last], expected_last[:, None].expand(4, hidden), rtol=0, atol=0
    )
    del residual, x, post, comb

    pre = torch.zeros((tokens, 4), dtype=torch.float32, device="cuda")
    pre[last] = torch.tensor([0.25, 0.25, 0.25, 0.25], device="cuda")
    weight = torch.ones((hidden,), dtype=torch.bfloat16, device="cuda")
    ln_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    mhc_pre_layer_norm_hc4(pre, post_out, weight, ln_out, eps=1e-6)
    torch.testing.assert_close(
        ln_out[last],
        torch.ones((hidden,), dtype=torch.bfloat16, device="cuda"),
        rtol=2**-7,
        atol=1e-4,
    )
