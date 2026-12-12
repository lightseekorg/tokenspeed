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

"""Shifted MegaMHC arithmetic, fallback contracts and graph input refresh."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops.residual import (
    prepare_mhc_decode_weight,
    try_mhc_decode_boundary,
    try_mhc_shifted_post_pre_norm,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10,
    reason="requires an SM100-family GPU",
)


def _inputs(tokens, hidden, iters):
    torch.manual_seed(41)

    def rand(*shape, dtype):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    return {
        "x": rand(tokens, hidden, dtype=torch.bfloat16),
        "residual": rand(tokens, 4, hidden, dtype=torch.bfloat16),
        "pre": torch.rand(tokens, 4, device="cuda"),
        "post": torch.rand(tokens, 4, device="cuda") * 2,
        "comb": torch.rand(tokens, 4, 4, device="cuda").softmax(-2),
        "weight": rand(24, 4 * hidden, dtype=torch.float32) * 0.03,
        "scale": torch.tensor([0.7, 1.1, 0.5], device="cuda"),
        "base": rand(24, dtype=torch.float32) * 0.1,
        "rms_eps": 1e-20,
        "hc_eps": 1e-6,
        "sinkhorn_iters": iters,
        "norm_weight": rand(hidden, dtype=torch.bfloat16) * 0.1 + 1,
        "norm_eps": 1e-5,
    }


def _reference(a):
    # Preserve both BF16 rounding boundaries before RMSNorm.
    r = (
        (a["comb"][..., None] * a["residual"].float()[:, :, None, :]).sum(1)
        + a["post"][..., None] * a["x"].float()[:, None, :]
    ).bfloat16()
    y = (r.float() * a["pre"][..., None]).sum(1).bfloat16().float()
    y = (
        y
        * torch.rsqrt(y.square().mean(-1, keepdim=True) + a["norm_eps"])
        * a["norm_weight"].float()
    ).bfloat16()
    flat = r.float().flatten(1)
    logits = F.linear(flat, a["weight"]) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + a["rms_eps"]
    )
    scale, base, eps = a["scale"], a["base"], a["hc_eps"]
    pre = (logits[:, :4] * scale[0] + base[:4]).sigmoid() + eps
    post = (logits[:, 4:8] * scale[1] + base[4:8]).sigmoid() * 2
    comb = (logits[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(a["sinkhorn_iters"] - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return r, y, pre, post, comb


@pytest.mark.parametrize(
    "tokens,hidden,iters",
    [
        (1, 1024, 1),
        (16, 5120, 20),
        (17, 5120, 20),
        (64, 1024, 3),
        (257, 5120, 20),
        (2048, 5120, 20),
    ],
)
def test_shifted_mhc_matches_reference(tokens, hidden, iters):
    args = _inputs(tokens, hidden, iters)
    before = {k: v.clone() for k, v in args.items() if isinstance(v, torch.Tensor)}
    actual = try_mhc_shifted_post_pre_norm(**args)
    assert actual is not None
    for got, ref in zip(actual, _reference(args), strict=True):
        torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
    for name, original in before.items():
        torch.testing.assert_close(args[name], original, atol=0, rtol=0)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_packed_decode_mhc_replays_new_inputs_and_weights(enable_pdl, request):
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(enable_pdl)
    args = _inputs(16, 5120, 20)
    packed = prepare_mhc_decode_weight(args.pop("weight"), 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    with assert_no_cute_compile():
        args["pre"] = args["pre"].t().contiguous().t()
        assert try_mhc_decode_boundary(**args, packed_weight=packed) is None
        for rows in (0, 1, 15, 126, 224, 230, 336, 337):
            args = _inputs(rows, 5120, 20)
            weight = args.pop("weight")
            if rows in (0, 337):
                assert try_mhc_decode_boundary(**args, packed_weight=packed) is None
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = try_mhc_decode_boundary(**args, packed_weight=packed)
            assert outputs is not None
            for _ in range(2):
                args["residual"].normal_()
                weight.neg_()
                assert prepare_mhc_decode_weight(weight, 20, out=packed) is packed
                graph.replay()
                expected = _reference(dict(args, weight=weight))
                for got, ref in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)


@pytest.mark.parametrize(
    "tokens,hidden", [(1, 1024), (17, 5120), (257, 5120), (2048, 5120)]
)
def test_shifted_mhc_quantize_fp8_matches_group32_reference(tokens, hidden):
    args = _inputs(tokens, hidden, 20)
    plain = try_mhc_shifted_post_pre_norm(**args)
    actual = try_mhc_shifted_post_pre_norm_quantize_fp8(**args)
    assert plain is not None and actual is not None
    for got, ref in zip(actual[:5], plain, strict=True):
        torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
    y, codes, packed = actual[1], actual[5], actual[6]
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (tokens, hidden)
    assert packed.dtype == torch.int32 and packed.shape == (tokens, hidden // 128)
    # MN-major words, the token count padded to four for TMA.
    assert packed.stride() == (1, (tokens + 3) // 4 * 4)
    shifts = torch.arange(4, device=packed.device) * 8
    exponent = ((packed[..., None] >> shifts) & 255).flatten(-2).to(torch.int32)
    expected_codes, expected_exponent = quantize_fp8_ue8m0_groups(y, 32, min_amax=1e-4)
    torch.testing.assert_close(exponent, expected_exponent, atol=0, rtol=0)
    torch.testing.assert_close(
        codes.view(torch.uint8), expected_codes.view(torch.uint8), atol=0, rtol=0
    )


@pytest.mark.parametrize("tokens", [33, 512, 8192])
def test_shifted_mhc_refresh_on_two_streams(tokens):
    args = _inputs(tokens, 5120, 20)
    # A fresh stream needs its own native barrier initialization.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                args["x"].normal_()
                args["residual"].normal_()
                args["pre"].uniform_()
                actual = try_mhc_shifted_post_pre_norm(**args)
                for got, ref in zip(actual, _reference(args), strict=True):
                    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
        stream.synchronize()


@pytest.mark.parametrize("quantize_fp8", [False, True], ids=["bf16", "fp8"])
def test_shifted_mhc_consecutive_graph_replays(quantize_fp8):
    args = _inputs(33, 5120, 20)
    join = (
        try_mhc_shifted_post_pre_norm_quantize_fp8
        if quantize_fp8
        else try_mhc_shifted_post_pre_norm
    )
    residual = args["residual"]
    inputs = (residual.clone(), -residual)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Compute both references during stream warmup. Interleaved eager
        # MegaMHC calls would overwrite the barrier state we want to exercise.
        expected = [join(**{**args, "residual": value}) for value in inputs]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = join(**args)
        assert outputs is not None
        for i in range(32):
            residual.copy_(inputs[i % 2])
            graph.replay()
            for actual, ref in zip(outputs, expected[i % 2], strict=True):
                if actual.dtype == torch.float8_e4m3fn:
                    actual, ref = actual.view(torch.uint8), ref.view(torch.uint8)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "empty",
        "hidden",
        "residual_dtype",
        "norm_dtype",
        "strided",
        "mix_shape",
        "iterations",
        "dependency",
        "architecture",
    ],
)
def test_shifted_mhc_unsupported_returns_none(monkeypatch, case):
    from tokenspeed_kernel.ops.residual import deep_gemm as impl
    from tokenspeed_kernel.thirdparty.cuda import mega_mhc as native

    args = _inputs(17, 1024, 20)
    if case == "cpu":
        args = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in args.items()
        }
    elif case in ("empty", "hidden"):
        args = _inputs(
            0 if case == "empty" else 17, 128 if case == "hidden" else 1024, 20
        )
    elif case == "residual_dtype":
        args["residual"] = args["residual"].float()
    elif case == "norm_dtype":
        args["norm_weight"] = args["norm_weight"].float()
    elif case == "strided":
        args["residual"] = args["residual"].transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "mix_shape":
        args["pre"] = args["pre"].unsqueeze(-1)
    elif case == "iterations":
        args["sinkhorn_iters"] = 0
    elif case == "dependency":
        monkeypatch.setattr(native, "is_mega_mhc_available", lambda: False)
    elif case == "architecture":
        monkeypatch.setattr(
            impl,
            "platform",
            SimpleNamespace(
                is_nvidia=True,
                is_ascend_950=False,
                arch_version=SimpleNamespace(major=9),
            ),
        )
    assert try_mhc_shifted_post_pre_norm(**args) is None


def test_shifted_mhc_direct_staging_needs_a_capable_mega_mhc(monkeypatch):
    """Verify direct staging requires capable mega_mhc signatures or docs.

    A mega_mhc without the MegaMoE staging keywords keeps its other joins and
    declines direct staging; bindings that list the keywords only in their
    docstring take it.
    """
    from tokenspeed_kernel.thirdparty.cuda import mega_mhc as native

    real_api = native._api()
    real_fn = real_api.mega_mhc
    calls = []

    def legacy_mega_mhc(
        *,
        x,
        residual,
        shifted_prev_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        hc_mult,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        num_sinkhorn_iters,
        rmsnorm_weight,
        rmsnorm_eps,
        rmsnorm_scale,
        new_residual,
        new_prev_mix,
        new_post_mix,
        new_comb_res_mix,
        y_bf16,
        y_fp8=None,
        y_gemm_sf=None,
    ):
        calls.append(y_fp8 is not None)
        return real_fn(
            x=x,
            residual=residual,
            shifted_prev_mix=shifted_prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=mix_scales,
            mix_bases=mix_bases,
            hc_mult=hc_mult,
            hc_norm_eps=hc_norm_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_scale,
            sinkhorn_eps=sinkhorn_eps,
            num_sinkhorn_iters=num_sinkhorn_iters,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=rmsnorm_eps,
            rmsnorm_scale=rmsnorm_scale,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
            y_fp8=y_fp8,
            y_gemm_sf=y_gemm_sf,
        )

    class DocumentedBinding:
        """A native binding whose signature inspect cannot read."""

        def __init__(self, doc):
            self.__doc__ = doc

        def __call__(self, *args, **kwargs):
            return real_fn(*args, **kwargs)

    tokens, hidden = 8, 1024
    args = _inputs(tokens, hidden, 20)
    staging = {
        "y_fp8_out": torch.empty(
            tokens, hidden, device="cuda", dtype=torch.float8_e4m3fn
        ),
        "y_routed_sf_out": torch.empty(
            tokens, hidden // 128, device="cuda", dtype=torch.int32
        ),
        "y_shared_sf_out": torch.empty(
            hidden // 128, 128, device="cuda", dtype=torch.int32
        ).mT[:tokens],
        "shared_sf_block_m": 64,
    }
    monkeypatch.setattr(real_api, "mega_mhc", legacy_mega_mhc)
    native.is_mega_mhc_direct_staging_available.cache_clear()
    try:
        assert not native.is_mega_mhc_direct_staging_available()
        assert try_mhc_shifted_post_pre_norm(**args) is not None
        assert try_mhc_shifted_post_pre_norm_quantize_fp8(**args) is not None
        assert calls == [False, True]
        assert try_mhc_shifted_post_pre_norm_quantize_fp8(**args, **staging) is None
        assert calls == [False, True]
        with pytest.raises(ValueError, match="together"):
            try_mhc_shifted_post_pre_norm_quantize_fp8(
                **args, y_fp8_out=staging["y_fp8_out"]
            )
        with pytest.raises(ValueError, match="together"):
            native.shifted_post_pre_norm_quantize_fp8(
                **args, y_fp8_out=staging["y_fp8_out"]
            )
        with pytest.raises(ValueError, match="together"):
            native.shifted_post_pre_norm_quantize_fp8(
                **args, shared_sf_block_m=staging["shared_sf_block_m"]
            )

        for doc, available in (
            (
                "mega_mhc(..., y_routed_sf: Tensor, y_shared_sf: Tensor, "
                "shared_sf_block_m: int)",
                True,
            ),
            ("mega_mhc(...)", False),
        ):
            monkeypatch.setattr(real_api, "mega_mhc", DocumentedBinding(doc))
            native.is_mega_mhc_direct_staging_available.cache_clear()
            assert native.is_mega_mhc_direct_staging_available() is available
    finally:
        native.is_mega_mhc_direct_staging_available.cache_clear()
