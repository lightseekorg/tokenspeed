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

from __future__ import annotations

import importlib
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.ops.gemm import bmm as kernel_bmm
from tokenspeed_kernel.ops.gemm import (
    linear_attnres_partials,
    linear_attnres_partials_available,
)
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.platform import Platform, current_platform
from tokenspeed_kernel.registry import KernelRegistry
from utils import kernel_supported, make_fp8_per_channel_gemm_operands


def test_gluon_fp32_blockscale_import_on_non_amd(h100_platform):
    gluon = importlib.import_module("tokenspeed_kernel.ops.gemm.gluon")
    host_platform = Platform.get()
    host_registry = KernelRegistry.get()
    try:
        Platform.override(h100_platform)
        KernelRegistry.reset()
        importlib.reload(gluon)
        exports = {}
        exec("from tokenspeed_kernel.ops.gemm.gluon import *", exports)
        with pytest.raises(ImportError, match="requires tokenspeed-kernel-amd"):
            exports["gluon_mm_fp8_blockscale_gfx950"]()
    finally:
        Platform.override(host_platform)
        KernelRegistry._instance = host_registry
        importlib.reload(gluon)


def test_mm_rejects_bad_out_layout() -> None:
    a = torch.empty((4, 8), dtype=torch.bfloat16)
    b = torch.empty((16, 8), dtype=torch.bfloat16)
    out = torch.empty((16, 4), dtype=torch.bfloat16).transpose(0, 1)

    with pytest.raises(ValueError, match=r"stride\(-1\) == 1"):
        kernel_mm(a, b, out=out)


def test_mm_reference_rejects_out_dtype_mismatch() -> None:
    a = torch.empty((4, 8), dtype=torch.float32)
    b = torch.empty((16, 8), dtype=torch.float32)
    out = torch.empty((4, 16), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="torch_mm out= requires out_dtype"):
        kernel_mm(a, b, out=out, override="torch_mm")


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("input_dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("use_out", (False, True))
@pytest.mark.parametrize("use_epilogue", (False, True))
def test_mm_fp32_output_preserves_accumulator(
    device: str, input_dtype: torch.dtype, use_out: bool, use_epilogue: bool
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU required")
    # Exact inputs whose sum needs FP32: a 16-bit store before widening loses it.
    increment = 2.0**-12
    a = torch.zeros((3, 64), device=device, dtype=input_dtype)
    b = torch.zeros((17, 64), device=device, dtype=input_dtype)
    a[:, :2] = 1.0
    b[:, 0] = 1.0
    b[:, 1] = increment
    out = torch.empty((3, 19), device=device, dtype=torch.float32)[:, :17]
    alpha = torch.tensor(2.0, device=device) if use_epilogue else None
    bias = torch.full((17,), 0.25, device=device) if use_epilogue else None
    result = kernel_mm(
        a,
        b,
        out=out if use_out else None,
        out_dtype=torch.float32,
        alpha=alpha,
        bias=bias,
    )
    expected = (1.0 + increment) * (2.0 if use_epilogue else 1.0)
    expected += 0.25 if use_epilogue else 0.0
    assert result.dtype == torch.float32
    if use_out:
        assert result is out
    torch.testing.assert_close(
        result, torch.full_like(result, expected), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("n", "k"),
    (
        (6144, 4096),
        (4096, 3072),
        (2048, 4096),
        (4096, 1536),
        (4096, 4096),
        (1024, 4096),
        (4096, 512),
    ),
)
def test_mi350_glm53_dense_fp8_decode_config(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int
) -> None:
    triton_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm._triton.fp8")
    monkeypatch.setattr(
        triton_gemm.Platform, "get", Mock(return_value=Mock(is_cdna4=True))
    )

    small = triton_gemm.get_w8a8_block_fp8_config(64, n, k, 128, 128)
    medium = triton_gemm.get_w8a8_block_fp8_config(65, n, k, 128, 128)
    large = triton_gemm.get_w8a8_block_fp8_config(129, n, k, 128, 128)

    assert small is not None
    assert medium is not None
    assert large is not None
    assert small["BLOCK_SIZE_N"] == 32
    assert small["num_warps"] == 2
    assert medium["BLOCK_SIZE_N"] == 64
    assert large["BLOCK_SIZE_M"] == 32


@pytest.mark.parametrize(
    ("m", "expected_group_size"),
    ((1, 1), (16, 1), (24, 1), (25, 8), (64, 8)),
)
def test_mi350_narrow_dense_fp8_group_boundary(
    monkeypatch: pytest.MonkeyPatch, m: int, expected_group_size: int
) -> None:
    triton_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm._triton.fp8")
    monkeypatch.setattr(
        triton_gemm.Platform, "get", Mock(return_value=Mock(is_cdna4=True))
    )

    config = triton_gemm.get_w8a8_block_fp8_config(m, 1024, 4096, 128, 128)

    assert config is not None
    assert config["GROUP_SIZE_M"] == expected_group_size


def test_mi350_short_k_dense_fp8_group_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm._triton.fp8")
    monkeypatch.setattr(
        triton_gemm.Platform, "get", Mock(return_value=Mock(is_cdna4=True))
    )

    small = triton_gemm.get_w8a8_block_fp8_config(64, 4096, 512, 128, 128)
    medium = triton_gemm.get_w8a8_block_fp8_config(65, 4096, 512, 128, 128)

    assert small is not None
    assert medium is not None
    assert small["GROUP_SIZE_M"] == 4
    assert medium["GROUP_SIZE_M"] == 8


@pytest.mark.parametrize(
    ("is_cdna4", "n", "k", "block_n", "block_k"),
    (
        (False, 4096, 4096, 128, 128),
        (True, 4096, 2048, 128, 128),
        (True, 4096, 4096, 64, 128),
        (True, 4096, 4096, 128, 64),
    ),
)
def test_dense_fp8_tuning_falls_back_outside_gfx950_sweep(
    monkeypatch: pytest.MonkeyPatch,
    is_cdna4: bool,
    n: int,
    k: int,
    block_n: int,
    block_k: int,
) -> None:
    triton_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm._triton.fp8")
    monkeypatch.setattr(
        triton_gemm.Platform, "get", Mock(return_value=Mock(is_cdna4=is_cdna4))
    )

    assert triton_gemm.get_w8a8_block_fp8_config(64, n, k, block_n, block_k) is None


def test_bmm_rejects_batch_mismatch() -> None:
    a = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    b = torch.empty((3, 16, 8), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="batch mismatch"):
        kernel_bmm(a, b)


def test_bmm_rejects_rank2_weights() -> None:
    a = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    b = torch.empty((16, 8), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=r"B with shape \[B, N, K\]"):
        kernel_bmm(a, b)


def test_bmm_rejects_bad_out_layout() -> None:
    a = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    b = torch.empty((2, 16, 8), dtype=torch.bfloat16)
    out = torch.empty((2, 16, 4), dtype=torch.bfloat16).transpose(1, 2)

    with pytest.raises(ValueError, match=r"stride\(-1\) == 1"):
        kernel_bmm(a, b, out=out)


def test_bmm_reference_rejects_out_dtype_mismatch() -> None:
    a = torch.empty((2, 4, 8), dtype=torch.float32)
    b = torch.empty((2, 16, 8), dtype=torch.float32)
    out = torch.empty((2, 4, 16), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="torch_bmm out= requires out_dtype"):
        kernel_bmm(a, b, out=out, override="torch_bmm")


def test_bmm_writes_head_major_strided_output(device: str) -> None:
    heads, tokens, k, n = 3, 1, 8, 16
    a = torch.randn(heads, tokens, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(heads, k, n, device=device, dtype=torch.bfloat16)
    backing = torch.empty(tokens, heads, n + 4, device=device, dtype=torch.bfloat16)
    out = backing[..., :n].transpose(0, 1)

    returned = kernel_bmm(
        a,
        weight.transpose(1, 2),
        out=out,
        override="torch_bmm",
    )

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, torch.bmm(a, weight), atol=0, rtol=0)


def _gluon_bmm_override() -> str:
    if current_platform().is_cdna5:
        return "gluon_bmm_a16w16_k128_gfx1250"
    return "gluon_bmm_a16w16_gfx950"


def test_gluon_bmm_writes_head_major_strided_output(device: str, require) -> None:
    require("gemm", "bmm", "gluon", torch.bfloat16, "a")
    heads, tokens, k, n = 12, 1, 128, 512
    a_backing = torch.randn(tokens, heads, k, device=device, dtype=torch.bfloat16)
    a = a_backing.transpose(0, 1)
    weight = torch.randn(heads, k, n, device=device, dtype=torch.bfloat16)
    backing = torch.empty(tokens, heads, n + 64, device=device, dtype=torch.bfloat16)
    out = backing[..., :n].transpose(0, 1)

    returned = kernel_bmm(
        a,
        weight.transpose(1, 2),
        out=out,
        override=_gluon_bmm_override(),
    )

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, torch.bmm(a, weight), atol=6e-2, rtol=1e-2)


def test_gluon_bmm_allocates_output(device: str, require) -> None:
    require("gemm", "bmm", "gluon", torch.bfloat16, "a")
    a = torch.randn(12, 1, 128, device=device, dtype=torch.bfloat16)
    weight = torch.randn(12, 128, 512, device=device, dtype=torch.bfloat16)

    output = kernel_bmm(
        a,
        weight.transpose(1, 2),
        override=_gluon_bmm_override(),
    )

    torch.testing.assert_close(output, torch.bmm(a, weight), atol=6e-2, rtol=1e-2)


def test_gluon_bmm_falls_back_for_fp32_output(device: str, require) -> None:
    require("gemm", "bmm", "gluon", torch.bfloat16, "a")
    a = torch.randn(12, 1, 128, device=device, dtype=torch.bfloat16)
    weight = torch.randn(12, 128, 512, device=device, dtype=torch.bfloat16)

    output = kernel_bmm(a, weight.transpose(1, 2), out_dtype=torch.float32)

    assert output.dtype == torch.float32


def test_decode_gemv_writes_preallocated_output() -> None:
    from tokenspeed_kernel.ops.gemm import mv

    x = torch.randn(2, 8)
    weight = torch.randn(4, 8)
    out = torch.empty(2, 4)

    returned = mv(x, weight, out=out)

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, x @ weight.t())


def test_linear_attnres_partials_portable_composition() -> None:
    torch.manual_seed(13)
    hidden = torch.randn(2, 6, dtype=torch.bfloat16)
    weight = torch.randn(9, 6, dtype=torch.bfloat16)
    blocks = torch.randn(4, 2, 6, dtype=torch.bfloat16)
    scores = (
        torch.randn(6, dtype=torch.bfloat16),
        torch.randn(6, dtype=torch.bfloat16),
    )
    scratch = tuple(
        (
            torch.empty(2, dtype=torch.float32),
            torch.empty(2, dtype=torch.float32),
            torch.empty(2, 6, dtype=torch.float32),
        )
        for _ in range(2)
    )

    actual = linear_attnres_partials(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-5,
    )

    torch.testing.assert_close(actual, torch.nn.functional.linear(hidden, weight))
    values = blocks.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-5)
    for score, outputs in zip(scores, scratch, strict=True):
        logits = torch.einsum("bth,h->bt", values, score.float()) * inverse_rms
        maxima = logits.max(dim=0).values
        unnormalized = torch.exp(logits - maxima)
        torch.testing.assert_close(outputs[0], maxima)
        torch.testing.assert_close(outputs[1], unnormalized.sum(dim=0))
        torch.testing.assert_close(
            outputs[2],
            torch.einsum("bt,bth->th", unnormalized, values),
        )


def test_linear_attnres_partials_decode_fallback_uses_gemv(monkeypatch) -> None:
    import tokenspeed_kernel.ops.gemm as gemm_api

    hidden = torch.randn(1, 6, dtype=torch.bfloat16)
    weight = torch.randn(9, 6, dtype=torch.bfloat16)
    blocks = torch.randn(2, 1, 6, dtype=torch.bfloat16)
    scores = tuple(torch.randn(6, dtype=torch.bfloat16) for _ in range(2))
    scratch = tuple(
        (
            torch.empty(1, dtype=torch.float32),
            torch.empty(1, dtype=torch.float32),
            torch.empty(1, 6, dtype=torch.float32),
        )
        for _ in range(2)
    )
    expected = torch.empty(1, 9, dtype=torch.bfloat16)
    gemv = Mock(return_value=expected)
    monkeypatch.setattr(gemm_api, "mv", gemv)

    assert not linear_attnres_partials_available(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-5,
    )

    actual = linear_attnres_partials(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-5,
    )

    assert actual is expected
    gemv.assert_called_once_with(hidden, weight)


def test_linear_attnres_partials_cpu_skips_device_kernel_selection(
    monkeypatch,
) -> None:
    module = importlib.import_module("tokenspeed_kernel.ops.gemm")
    selector = Mock()
    monkeypatch.setattr(module, "select_kernel", selector)
    hidden = torch.randn(1, 6, dtype=torch.bfloat16)
    weight = torch.randn(9, 6, dtype=torch.bfloat16)
    blocks = torch.randn(2, 1, 6, dtype=torch.bfloat16)
    scores = tuple(torch.randn(6, dtype=torch.bfloat16) for _ in range(2))
    scratch = tuple(
        (
            torch.empty(1, dtype=torch.float32),
            torch.empty(1, dtype=torch.float32),
            torch.empty(1, 6, dtype=torch.float32),
        )
        for _ in range(2)
    )

    assert not linear_attnres_partials_available(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-5,
    )
    selector.assert_not_called()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx950 is required",
)
@pytest.mark.parametrize("tokens", [1, 2, 4, 8])
@pytest.mark.parametrize("output_size", [3648, 6288])
def test_linear_attnres_partials_gfx950_matches_composition(
    tokens: int, output_size: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(29)
    hidden = (torch.randn(tokens, 7168, device="cuda", generator=generator) * 0.1).to(
        torch.bfloat16
    )
    weight = (
        torch.randn(output_size, 7168, device="cuda", generator=generator) * 0.01
    ).to(torch.bfloat16)
    blocks = (
        torch.randn(4, tokens, 7168, device="cuda", generator=generator) * 0.1
    ).to(torch.bfloat16)
    scores = tuple(
        (torch.randn(7168, device="cuda", generator=generator) * 0.02).to(
            torch.bfloat16
        )
        for _ in range(2)
    )
    scratch = tuple(
        (
            torch.empty(tokens, device="cuda", dtype=torch.float32),
            torch.empty(tokens, device="cuda", dtype=torch.float32),
            torch.empty(tokens, 7168, device="cuda", dtype=torch.float32),
        )
        for _ in range(2)
    )

    assert linear_attnres_partials_available(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-6,
    )

    actual = linear_attnres_partials(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-6,
        override=(
            "gluon_linear_attnres_partials_gemv_gfx950"
            if tokens > 4
            else "gluon_linear_attnres_partials_gfx950"
        ),
    )

    torch.testing.assert_close(
        actual,
        torch.nn.functional.linear(hidden, weight),
        atol=1e-3,
        rtol=1e-2,
    )
    values = blocks.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-6)
    for score, outputs in zip(scores, scratch, strict=True):
        logits = torch.einsum("bth,h->bt", values, score.float()) * inverse_rms
        maxima = logits.max(dim=0).values
        unnormalized = torch.exp(logits - maxima)
        torch.testing.assert_close(outputs[0], maxima, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(
            outputs[1], unnormalized.sum(dim=0), atol=2e-4, rtol=2e-4
        )
        torch.testing.assert_close(
            outputs[2],
            torch.einsum("bt,bth->th", unnormalized, values),
            atol=2e-4,
            rtol=2e-4,
        )

    with pytest.raises(
        ValueError,
        match="output size in" if tokens > 4 else "output size must be divisible by 16",
    ):
        linear_attnres_partials(
            hidden,
            weight[:17],
            blocks,
            *scores,
            *scratch,
            eps=1e-6,
            override="gluon_linear_attnres_partials_gfx950",
        )


def _kimi3_linear_attnres_inputs(
    tokens: int,
    output_size: int,
    *,
    seed: int = 29,
) -> tuple:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn(tokens, 7168, device="cuda", generator=generator) * 0.1).to(
        torch.bfloat16
    )
    weight = (
        torch.randn(output_size, 7168, device="cuda", generator=generator) * 0.01
    ).to(torch.bfloat16)
    blocks = (
        torch.randn(4, tokens, 7168, device="cuda", generator=generator) * 0.1
    ).to(torch.bfloat16)
    scores = tuple(
        (torch.randn(7168, device="cuda", generator=generator) * 0.02).to(
            torch.bfloat16
        )
        for _ in range(2)
    )
    scratch = tuple(
        (
            torch.empty(tokens, device="cuda", dtype=torch.float32),
            torch.empty(tokens, device="cuda", dtype=torch.float32),
            torch.empty(tokens, 7168, device="cuda", dtype=torch.float32),
        )
        for _ in range(2)
    )
    return hidden, weight, blocks, scores, scratch


def _assert_linear_attnres_matches_composition(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    blocks: torch.Tensor,
    scores: tuple[torch.Tensor, torch.Tensor],
    scratch: tuple,
    actual: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    torch.testing.assert_close(
        actual,
        torch.nn.functional.linear(hidden, weight),
        atol=1e-3,
        rtol=1e-2,
    )
    values = blocks.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1) + eps)
    for score, outputs in zip(scores, scratch, strict=True):
        logits = torch.einsum("bth,h->bt", values, score.float()) * inverse_rms
        maxima = logits.max(dim=0).values
        unnormalized = torch.exp(logits - maxima)
        torch.testing.assert_close(outputs[0], maxima, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(
            outputs[1], unnormalized.sum(dim=0), atol=2e-4, rtol=2e-4
        )
        torch.testing.assert_close(
            outputs[2],
            torch.einsum("bt,bth->th", unnormalized, values),
            atol=2e-4,
            rtol=2e-4,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 is required",
)
@pytest.mark.parametrize("output_size", [3648, 6288])
def test_linear_attnres_partials_gfx1250_matches_composition(output_size: int) -> None:
    hidden, weight, blocks, scores, scratch = _kimi3_linear_attnres_inputs(
        1, output_size
    )
    assert linear_attnres_partials_available(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-6,
    )
    actual = linear_attnres_partials(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-6,
        override="gluon_linear_attnres_partials_gfx1250",
    )
    _assert_linear_attnres_matches_composition(
        hidden, weight, blocks, scores, scratch, actual
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 is required",
)
@pytest.mark.parametrize("output_size", [3648, 6288])
def test_linear_attnres_partials_gfx1250_cuda_graph_replay(output_size: int) -> None:
    hidden, weight, blocks, scores, scratch = _kimi3_linear_attnres_inputs(
        1, output_size, seed=31
    )
    out = torch.empty(1, output_size, device="cuda", dtype=torch.bfloat16)

    def run() -> torch.Tensor:
        for outputs in scratch:
            outputs[0].zero_()
            outputs[1].zero_()
            outputs[2].zero_()
        return linear_attnres_partials(
            hidden,
            weight,
            blocks,
            *scores,
            *scratch,
            eps=1e-6,
            out=out,
            override="gluon_linear_attnres_partials_gfx1250",
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    hidden.copy_(torch.randn_like(hidden))
    blocks.copy_(torch.randn_like(blocks))
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    expected = run()
    torch.testing.assert_close(replayed, expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 is required",
)
def test_linear_attnres_partials_gfx1250_rejects_unsupported_tokens() -> None:
    hidden, weight, blocks, scores, scratch = _kimi3_linear_attnres_inputs(2, 6288)
    with pytest.raises(ValueError, match="tokens must be 1"):
        linear_attnres_partials(
            hidden,
            weight,
            blocks,
            *scores,
            *scratch,
            eps=1e-6,
            override="gluon_linear_attnres_partials_gfx1250",
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx1250" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="gfx1250 is required",
)
@pytest.mark.parametrize("tokens", [16, 48, 192, 511, 512, 1024])
@pytest.mark.parametrize("output_size", [3648, 3808, 6288])
def test_linear_attnres_partials_gfx1250_multitoken_fallback_uses_gluon(
    monkeypatch, tokens: int, output_size: int
) -> None:
    import tokenspeed_kernel.ops.gemm as gemm_api
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        _LARGEM_MIN_M,
        _LARGEM_SHAPES,
        use_gluon_largem_gfx1250,
        use_gluon_mm_a16w16_gfx1250,
        use_gluon_wmma_dense_gfx1250,
    )

    hidden, weight, blocks, scores, scratch = _kimi3_linear_attnres_inputs(
        tokens, output_size
    )
    projection = Mock(wraps=gemm_api.mm)
    monkeypatch.setattr(gemm_api, "mm", projection)
    out = torch.empty(tokens, output_size, device="cuda", dtype=torch.bfloat16)

    actual = linear_attnres_partials(
        hidden, weight, blocks, *scores, *scratch, eps=1e-6, out=out
    )

    assert actual is out
    # Off mm(): the large-M shapes, and rows no Gluon decode/mid-M tile
    # takes (past a large-M shape's own limit the vendor GEMM stays).
    gluon_general = (
        tokens > gemm_api._GLUON_MM_MIN_M_GFX1250
        and not use_gluon_wmma_dense_gfx1250(tokens, 7168, output_size)
        and use_gluon_mm_a16w16_gfx1250(tokens, 7168, output_size)
        and not (tokens >= _LARGEM_MIN_M and (7168, output_size) in _LARGEM_SHAPES)
    )
    if use_gluon_largem_gfx1250(tokens, 7168, output_size) or gluon_general:
        projection.assert_not_called()
    else:
        projection.assert_called_once_with(hidden, weight, out=out)
    _assert_linear_attnres_matches_composition(
        hidden, weight, blocks, scores, scratch, actual
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm is required")
def test_linear_attnres_partials_cuda_portable_strided_inputs() -> None:
    generator = torch.Generator(device="cuda").manual_seed(37)
    hidden = torch.randn(
        1, 64, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weight = torch.randn(
        32, 65, device="cuda", dtype=torch.bfloat16, generator=generator
    )[:, :64]
    blocks = torch.randn(
        3, 1, 128, device="cuda", dtype=torch.bfloat16, generator=generator
    )[..., ::2]
    scores = tuple(
        torch.randn(128, device="cuda", dtype=torch.bfloat16, generator=generator)[::2]
        for _ in range(2)
    )
    scratch = tuple(
        (
            torch.empty(1, device="cuda", dtype=torch.float32),
            torch.empty(1, device="cuda", dtype=torch.float32),
            torch.empty(1, 64, device="cuda", dtype=torch.float32),
        )
        for _ in range(2)
    )

    actual = linear_attnres_partials(
        hidden,
        weight,
        blocks,
        *scores,
        *scratch,
        eps=1e-5,
    )

    torch.testing.assert_close(actual, torch.nn.functional.linear(hidden, weight))
    values = blocks.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-5)
    for score, outputs in zip(scores, scratch, strict=True):
        logits = torch.einsum("bth,h->bt", values, score.float()) * inverse_rms
        maxima = logits.max(dim=0).values
        unnormalized = torch.exp(logits - maxima)
        torch.testing.assert_close(outputs[0], maxima)
        torch.testing.assert_close(outputs[1], unnormalized.sum(dim=0))
        torch.testing.assert_close(
            outputs[2],
            torch.einsum("bt,bth->th", unnormalized, values),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("scale_shape", [(), (1,), (1, 1)])
def test_mm_fp8_per_tensor_scale_any_rank(scale_shape) -> None:
    """Checkpoints store per-tensor FP8 scales as 0-dim or [1]; mm takes any rank."""
    fp8 = torch.float8_e4m3fn
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(16, 256, generator=gen).cuda()
    b = torch.randn(256, 128, generator=gen).cuda()
    a_scale = (a.abs().max() / 448.0).float()
    b_scale = (b.abs().max() / 448.0).float()
    a_q = (a / a_scale).to(fp8)
    b_q = (b / b_scale).to(fp8)
    out = kernel_mm(
        a_q,
        b_q,
        A_scales=a_scale.reshape(scale_shape),
        B_scales=b_scale.reshape(scale_shape),
        out_dtype=torch.bfloat16,
        quant="fp8",
    )
    ref = (a_q.float() * a_scale) @ (b_q.float() * b_scale)
    torch.testing.assert_close(out.float(), ref, atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize(
    ("m", "n", "k"), [(1, 6272, 7168), (64, 7168, 1536), (300, 512, 256)]
)
def test_triton_fp8_scaled_mm_per_channel_matches_reference(
    m: int, n: int, k: int
) -> None:
    if not kernel_supported("triton_mm_fp8_scaled"):
        pytest.skip("triton_mm_fp8_scaled is not supported on this device")
    a, a_scales, b, b_scales = make_fp8_per_channel_gemm_operands(m, n, k, seed=m)

    out = kernel_mm(
        a,
        b.t(),
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="fp8",
        override="triton_mm_fp8_scaled",
    )

    expected = (a.float() * a_scales) @ (b.float() * b_scales).t()
    # FP32 accumulation, then BF16 output rounding.
    torch.testing.assert_close(out.float(), expected, rtol=2**-8, atol=5e-4)
