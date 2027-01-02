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

import gc

import pytest
import torch
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.residual import (
    mhc_apply_pre_quantize_fp8,
    mhc_post_normalized_dot_gate,
    normalized_dot_gate,
)
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_post_engram_split_max_tokens,
    _mhc_post_engram_stage1_hc4_kernel,
    _mhc_post_engram_stage2_hc4_kernel,
    _mhc_post_hc4_triton_kernel,
    _mhc_post_normalized_dot_gate_hc4_kernel,
    _mhc_pre_layer_norm_fp8_group32_hc4_kernel,
    _mhc_pre_layer_norm_hc4_kernel,
    mhc_pre_layer_norm_hc4,
    triton_mhc_post,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_triton_compile

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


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


@_requires_cuda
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


@_requires_cuda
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


@_requires_cuda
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


@_requires_cuda
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_mhc_apply_pre_quantize_fp8_matches_reference_and_no_recompile(
    scale_layout: str,
    weight_dtype: torch.dtype,
) -> None:
    """Verify mhc_apply_pre_quantize_fp8 parity and zero recompilations."""
    if not current_platform().is_nvidia:
        pytest.skip("requires NVIDIA Triton mhc_apply_pre_fp8_group32")
    torch.manual_seed(7)
    hidden = 5120
    eps = 1e-6
    weight = torch.randn((hidden,), dtype=weight_dtype, device="cuda")

    def run(tokens: int) -> None:
        residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device="cuda")
        pre = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
        out, codes, scales = mhc_apply_pre_quantize_fp8(
            residual, pre, weight, eps, scale_layout=scale_layout
        )
        ref_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        mhc_pre_layer_norm_hc4(pre, residual, weight, ref_out, eps=eps)
        torch.testing.assert_close(out, ref_out, rtol=2**-7, atol=1e-3)
        ref_codes, ref_scales = quantize_fp8(
            out,
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
            override=None,
            solution=None,
        )
        torch.testing.assert_close(
            codes.view(torch.uint8), ref_codes.view(torch.uint8), rtol=0, atol=0
        )
        if scale_layout == "canonical":
            torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0)
            def_out, def_codes, def_scales = mhc_apply_pre_quantize_fp8(
                residual, pre, weight, eps
            )
            torch.testing.assert_close(def_out, out, rtol=0, atol=0)
            torch.testing.assert_close(
                def_codes.view(torch.uint8), codes.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(def_scales, scales, rtol=0, atol=0)
        else:
            aligned = (tokens + 3) // 4 * 4
            assert scales.dtype == torch.int32
            assert scales.shape == (tokens, hidden // 128)
            assert scales.stride() == (1, aligned)
            unpacked = scales.contiguous().view(torch.uint8).view(tokens, hidden // 32)
            torch.testing.assert_close(unpacked, ref_scales, rtol=0, atol=0)

    run(8)
    with assert_no_triton_compile(_mhc_pre_layer_norm_fp8_group32_hc4_kernel):
        for tokens in (1, 17, 129, 1152):
            run(tokens)


@_requires_cuda
def test_mhc_post_normalized_dot_gate_matches_unfused_and_no_recompile() -> None:
    """Verify fused Engram mHC-post parity and zero recompilations."""
    torch.manual_seed(13)
    hidden = 5120
    eps = 1e-6
    qw = torch.randn((4, hidden), dtype=torch.bfloat16, device="cuda")
    kw = torch.randn((4, hidden), dtype=torch.bfloat16, device="cuda")

    def run(tokens: int) -> None:
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device="cuda")
        post = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
        comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device="cuda")
        kv = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16, device="cuda")
        mask = torch.arange(tokens, device="cuda") % 3 != 0

        got = mhc_post_normalized_dot_gate(
            x, residual, post, comb, kv, qw, kw, mask, eps
        )
        ref_post = triton_mhc_post(x, residual, post, comb)
        ref = normalized_dot_gate(ref_post, kv, qw, kw, mask, eps)
        torch.testing.assert_close(got, ref, rtol=2**-7, atol=1e-3)
        # Masked rows must match triton_mhc_post bit-for-bit.
        if (~mask).any():
            torch.testing.assert_close(got[~mask], ref_post[~mask], rtol=0, atol=0)

    split_max = _mhc_post_engram_split_max_tokens(qw.device)
    with kernel_warmup(enabled=True):
        run(8)
    with assert_no_triton_compile(
        _mhc_post_normalized_dot_gate_hc4_kernel,
        _mhc_post_engram_stage1_hc4_kernel,
        _mhc_post_engram_stage2_hc4_kernel,
    ):
        for tokens in (
            1,
            17,
            48,
            128,
            split_max - 1,
            split_max,
            split_max + 1,
            max(1152, split_max + 64),
        ):
            run(tokens)

        # Verify bit-exact parity between 2-stage low-M and single-CTA kernel
        # across both low-M and mid-M (< split_max) decode token counts.
        for tokens in (48, min(304, split_max - 1)):
            x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
            residual = torch.randn(
                (tokens, 4, hidden), dtype=torch.bfloat16, device="cuda"
            )
            post = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
            comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device="cuda")
            kv = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16, device="cuda")
            mask = torch.arange(tokens, device="cuda") % 3 != 0
            got_split = mhc_post_normalized_dot_gate(
                x, residual, post, comb, kv, qw, kw, mask, eps
            )
            ref_single = torch.empty_like(residual)
            enable_pdl = pdl_enabled()
            _mhc_post_normalized_dot_gate_hc4_kernel[(tokens,)](
                x,
                residual,
                post,
                comb,
                kv,
                qw,
                kw,
                mask,
                ref_single,
                float(eps),
                dim=hidden,
                block_d=1024,
                enable_pdl=enable_pdl,
                num_warps=2,
                num_stages=2,
                enable_fp_fusion=False,
                **({"launch_pdl": True} if enable_pdl else {}),
            )
            torch.testing.assert_close(got_split, ref_single, rtol=0, atol=0)

    # Also verify warming from the single-CTA regime (>= split_max) compiles
    # the 2-stage kernels so subsequent low-M calls never recompile.
    hidden_alt = 2560
    qw_alt = torch.randn((4, hidden_alt), dtype=torch.bfloat16, device="cuda")
    kw_alt = torch.randn((4, hidden_alt), dtype=torch.bfloat16, device="cuda")

    def run_alt(tokens: int) -> None:
        x = torch.randn((tokens, hidden_alt), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn(
            (tokens, 4, hidden_alt), dtype=torch.bfloat16, device="cuda"
        )
        post = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
        comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device="cuda")
        kv = torch.randn((tokens, 5 * hidden_alt), dtype=torch.bfloat16, device="cuda")
        mask = torch.arange(tokens, device="cuda") % 2 == 0
        got = mhc_post_normalized_dot_gate(
            x, residual, post, comb, kv, qw_alt, kw_alt, mask, eps
        )
        ref = normalized_dot_gate(
            triton_mhc_post(x, residual, post, comb), kv, qw_alt, kw_alt, mask, eps
        )
        torch.testing.assert_close(got, ref, rtol=2**-7, atol=1e-3)

    with kernel_warmup(enabled=True):
        run_alt(split_max)
    with assert_no_triton_compile(
        _mhc_post_normalized_dot_gate_hc4_kernel,
        _mhc_post_engram_stage1_hc4_kernel,
        _mhc_post_engram_stage2_hc4_kernel,
    ):
        for tokens in (1, 17, 48):
            run_alt(tokens)


@_requires_cuda
def test_mhc_post_normalized_dot_gate_graph_replay_and_zero_occupancy() -> None:
    """Verify 2-stage graph replay across masks and zero retained memory."""
    torch.manual_seed(29)
    tokens, hidden, eps = 48, 5120, 1e-6

    def ordinary_bytes() -> int:
        dev = torch.cuda.current_device()
        return sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == dev and tuple(seg["segment_pool_id"]) == (0, 0)
        )

    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    baseline = ordinary_bytes()

    for _cycle in range(2):
        qw = torch.randn((4, hidden), dtype=torch.bfloat16, device="cuda")
        kw = torch.randn((4, hidden), dtype=torch.bfloat16, device="cuda")
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device="cuda")
        post = torch.randn((tokens, 4), dtype=torch.float32, device="cuda")
        comb = torch.randn((tokens, 4, 4), dtype=torch.float32, device="cuda")
        kv = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16, device="cuda")
        mask = torch.ones((tokens,), dtype=torch.bool, device="cuda")

        # Eager warmup before CUDA graph capture.
        mhc_post_normalized_dot_gate(x, residual, post, comb, kv, qw, kw, mask, eps)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = mhc_post_normalized_dot_gate(
                x, residual, post, comb, kv, qw, kw, mask, eps
            )

        for pattern in (
            torch.zeros((tokens,), dtype=torch.bool, device="cuda"),
            torch.arange(tokens, device="cuda") % 3 != 0,
            torch.ones((tokens,), dtype=torch.bool, device="cuda"),
        ):
            x.normal_()
            residual.normal_()
            post.normal_()
            comb.normal_()
            kv.normal_()
            mask.copy_(pattern)
            graph.replay()
            ref_post = triton_mhc_post(x, residual, post, comb)
            ref = normalized_dot_gate(ref_post, kv, qw, kw, mask, eps)
            torch.testing.assert_close(g_out, ref, rtol=2**-7, atol=1e-3)
            if (~mask).any():
                torch.testing.assert_close(
                    g_out[~mask], ref_post[~mask], rtol=0, atol=0
                )

        graph.reset()
        del graph, g_out, ref_post, ref, pattern
        del qw, kw, x, residual, post, comb, kv, mask
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        assert ordinary_bytes() == baseline


def test_mhc_apply_pre_fp8_and_engram_post_cpu_validation() -> None:
    """Verify CPU validation for pre-norm FP8 and fused Engram post."""
    res = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    pre = torch.zeros((2, 4), dtype=torch.float32)
    weight = torch.ones((128,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsupported group-32 scale layout"):
        mhc_apply_pre_quantize_fp8(res, pre, weight, 1e-6, scale_layout="swizzled")
    with pytest.raises(ValueError, match="divisible by 128"):
        mhc_apply_pre_quantize_fp8(
            torch.zeros((2, 4, 64), dtype=torch.bfloat16),
            pre,
            torch.ones((64,), dtype=torch.bfloat16),
            1e-6,
            scale_layout="packed",
        )
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    post = torch.zeros((2, 4), dtype=torch.float32)
    comb = torch.zeros((2, 4, 4), dtype=torch.float32)
    kv = torch.zeros((2, 5 * 128), dtype=torch.bfloat16)
    qw = torch.ones((4, 128), dtype=torch.bfloat16)
    kw = torch.ones((4, 128), dtype=torch.bfloat16)
    mask = torch.ones((2,), dtype=torch.bool)
    with pytest.raises(ValueError, match="CUDA"):
        mhc_post_normalized_dot_gate(x, res, post, comb, kv, qw, kw, mask, 1e-6)
    with pytest.raises(ValueError, match="shapes, mask or epsilon"):
        mhc_post_normalized_dot_gate(
            x, res, post, comb, kv[:, :128], qw, kw, mask, 1e-6
        )
    with pytest.raises(ValueError, match="shapes, mask or epsilon"):
        mhc_post_normalized_dot_gate(x, res, post, comb, kv, qw, kw, mask, 0.0)
