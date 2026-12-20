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

"""Tests for fused mHC post+pre-norm kernels and mhc_stream_mean."""

from __future__ import annotations

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.quantization.triton import _quantize_fp8_group32_swizzled
from tokenspeed_kernel.ops.residual import (
    mhc_apply_pre,
    mhc_post,
    mhc_post_pre_norm,
    mhc_post_pre_norm_fp8_swizzled,
    mhc_stream_mean,
)
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_post_pre_norm_hc4_kernel,
    _mhc_post_pre_norm_hc4_reg_kernel,
    _mhc_stream_mean_kernel,
    triton_mhc_stream_mean,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 7, 133, 256, 640, 800])
@pytest.mark.parametrize("hidden", [384, 512, 2048, 4608, 5120, 6144])
def test_mhc_post_pre_norm_matches_unfused(tokens: int, hidden: int) -> None:
    """Verify fused mhc_post_pre_norm matches unfused mhc_post + pre-norm."""
    torch.manual_seed(tokens * 10007 + hidden)
    device = torch.device("cuda")
    hidden_states = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post = torch.randn((tokens, 4), dtype=torch.float32, device=device)
    comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device=device)
    pre = torch.randn((tokens, 4), dtype=torch.float32, device=device)
    weight = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    eps = 1e-6

    ref_res = mhc_post(hidden_states, residual, post, comb)
    ref_x = mhc_apply_pre(ref_res, pre, norm_weight=weight, norm_eps=eps)

    got_res, got_x = mhc_post_pre_norm(
        hidden_states, residual, post, comb, pre, weight, eps
    )

    assert torch.equal(got_res, ref_res)
    torch.testing.assert_close(got_x, ref_x, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 7, 133, 256, 640, 800])
@pytest.mark.parametrize("hidden", [384, 512, 5120, 6144])
def test_mhc_post_pre_norm_fp8_swizzled_matches_unfused(
    tokens: int, hidden: int
) -> None:
    """Verify fused swizzled FP8 post+pre-norm matches unfused F8_128x4."""
    torch.manual_seed(tokens * 10009 + hidden)
    device = torch.device("cuda")
    hidden_states = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post = torch.randn((tokens, 4), dtype=torch.float32, device=device)
    comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device=device)
    pre = torch.randn((tokens, 4), dtype=torch.float32, device=device)
    weight = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    eps = 1e-6

    ref_res = mhc_post(hidden_states, residual, post, comb)
    ref_x = mhc_apply_pre(ref_res, pre, norm_weight=weight, norm_eps=eps)

    got_res, got_x, got_codes, got_scales = mhc_post_pre_norm_fp8_swizzled(
        hidden_states, residual, post, comb, pre, weight, eps
    )
    # Quantize got_x with the reference swizzled quantizer for exact parity.
    ref_codes, ref_scales = _quantize_fp8_group32_swizzled(got_x)

    assert torch.equal(got_res, ref_res)
    torch.testing.assert_close(got_x, ref_x, atol=2e-2, rtol=2e-2)
    assert got_codes.shape == ref_codes.shape
    assert got_scales.shape == ref_scales.shape
    assert got_scales.dtype == torch.uint8
    assert torch.equal(got_scales, ref_scales)
    assert torch.equal(got_codes.view(torch.uint8), ref_codes.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hidden", [5120, 6144])
def test_mhc_post_pre_norm_no_recompile_across_tokens(hidden: int) -> None:
    """Verify warmup compiles all register-cap variants across token counts."""
    device = torch.device("cuda")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    weight = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    h4 = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    r4 = torch.randn((4, 4, hidden), dtype=torch.bfloat16, device=device)
    p4 = torch.ones((4, 4), dtype=torch.float32, device=device)
    c4 = torch.eye(4, dtype=torch.float32, device=device).expand(4, 4, 4).contiguous()
    torch.cuda.synchronize()
    _mhc_post_pre_norm_hc4_reg_kernel.device_caches.clear()
    _mhc_post_pre_norm_hc4_kernel.device_caches.clear()
    with kernel_warmup(enabled=True):
        mhc_post_pre_norm(h4, r4, p4, c4, p4, weight, 1e-6)
        mhc_post_pre_norm_fp8_swizzled(h4, r4, p4, c4, p4, weight, 1e-6)

    sweep = (1, 17, 133, 256, 512, 5 * sm_count, 5 * sm_count + 1, 6 * sm_count + 1)
    with assert_no_triton_compile(
        _mhc_post_pre_norm_hc4_reg_kernel, _mhc_post_pre_norm_hc4_kernel
    ):
        for tokens in sweep:
            h = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
            r = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
            p = torch.ones((tokens, 4), dtype=torch.float32, device=device)
            c = (
                torch.eye(4, dtype=torch.float32, device=device)
                .expand(tokens, 4, 4)
                .contiguous()
            )
            mhc_post_pre_norm(h, r, p, c, p, weight, 1e-6)
            mhc_post_pre_norm_fp8_swizzled(h, r, p, c, p, weight, 1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 7, 160, 640])
@pytest.mark.parametrize("hidden", [512, 5120])
def test_mhc_stream_mean_matches_torch(tokens: int, hidden: int) -> None:
    """Verify Triton stream mean matches torch.mean bit-for-bit."""
    torch.manual_seed(tokens * 31 + hidden)
    device = torch.device("cuda")
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    got = mhc_stream_mean(residual)
    ref = residual.mean(dim=1)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mhc_stream_mean_no_recompile_across_tokens() -> None:
    """Verify varying token counts reuse one compiled stream-mean kernel."""
    device = torch.device("cuda")
    hidden = 5120
    mhc_stream_mean(torch.randn((4, 4, hidden), dtype=torch.bfloat16, device=device))
    with assert_no_triton_compile(_mhc_stream_mean_kernel):
        for tokens in (1, 13, 64, 640):
            mhc_stream_mean(
                torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mhc_stream_mean_int64_offset_above_int32() -> None:
    """Verify int64 row indexing for inputs exceeding 2^31 BF16 elements."""
    free_bytes, _ = torch.cuda.mem_get_info()
    # Residual [1_050_000, 4, 512] in BF16 is ~4.3 GB (~2.15B > 2^31 elements).
    if free_bytes < 8 * (1024**3):
        pytest.skip("requires at least 8 GiB free GPU memory")
    device = torch.device("cuda")
    tokens = 1_050_000
    hidden = 512
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    tail = torch.randn((8, 4, hidden), dtype=torch.bfloat16, device=device)
    residual[-8:] = tail
    got = mhc_stream_mean(residual)
    assert torch.equal(got[-8:], tail.mean(dim=1))
    assert torch.equal(
        got[:4], torch.zeros((4, hidden), dtype=torch.bfloat16, device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mhc_post_pre_norm_int64_offset_above_int32() -> None:
    """Verify int64 row indexing for post+pre-norm above 2^31 BF16 elements."""
    free_bytes, _ = torch.cuda.mem_get_info()
    # Residual [1_050_000, 4, 512] in BF16 exceeds 2^31 elements (~11 GB total).
    if free_bytes < 16 * (1024**3):
        pytest.skip("requires at least 16 GiB free GPU memory")
    device = torch.device("cuda")
    tokens = 1_050_000
    hidden = 512
    hidden_states = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32, device=device)
    pre = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
    weight = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    tail_h = torch.randn((8, hidden), dtype=torch.bfloat16, device=device)
    tail_r = torch.randn((8, 4, hidden), dtype=torch.bfloat16, device=device)
    tail_p = torch.randn((8, 4), dtype=torch.float32, device=device)
    tail_c = torch.randn((8, 4, 4), dtype=torch.float32, device=device)
    tail_pre = torch.randn((8, 4), dtype=torch.float32, device=device)
    hidden_states[-8:] = tail_h
    residual[-8:] = tail_r
    post[-8:] = tail_p
    comb[-8:] = tail_c
    pre[-8:] = tail_pre

    got_res, got_x = mhc_post_pre_norm(
        hidden_states, residual, post, comb, pre, weight, 1e-6
    )
    ref_res = mhc_post(tail_h, tail_r, tail_p, tail_c)
    ref_x = mhc_apply_pre(ref_res, tail_pre, norm_weight=weight, norm_eps=1e-6)
    assert torch.equal(got_res[-8:], ref_res)
    torch.testing.assert_close(got_x[-8:], ref_x, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_mhc_stream_mean_rejects_non_contiguous() -> None:
    """Verify triton_mhc_stream_mean rejects non-contiguous residual views."""
    device = torch.device("cuda")
    strided = torch.randn((8, 4, 256), dtype=torch.bfloat16, device=device)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        triton_mhc_stream_mean(strided)
