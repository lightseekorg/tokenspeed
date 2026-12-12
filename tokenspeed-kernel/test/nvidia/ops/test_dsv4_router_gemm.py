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

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
from tokenspeed_kernel.ops.gemm.cute_dsl import ll_bf16_router_supported
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import ll_bf16_router

if not (torch.cuda.is_available() and current_platform().is_nvidia):
    pytest.skip("requires NVIDIA GPU", allow_module_level=True)


@pytest.mark.parametrize(
    "tokens,hidden,experts",
    [
        (1, 3072, 256),
        (4, 5120, 384),
        (5, 5120, 384),
        (16, 5120, 384),
        (17, 5120, 384),
        (32, 7168, 896),
    ],
)
@pytest.mark.parametrize("pdl", [False, True])
def test_shared_router_accuracy_and_graph(tokens, hidden, experts, pdl):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires SM90 or newer")
    if not ll_bf16_router.is_available():
        pytest.skip("requires CuTe DSL")
    original_pdl = pdl_enabled()
    pdl_enabled(pdl)
    try:
        torch.manual_seed(31)
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        w = (torch.randn(experts, hidden, device="cuda") / hidden**0.5).bfloat16()
        kwargs = {"override": "cute_dsl_dsv4_linear_fp32", "solution": None}
        actual = dsv4_linear_fp32(x, w, **kwargs)
        expected = (x.double() @ w.double().T).float()
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
        # Ordinary dispatch must reach the same implementation.
        torch.testing.assert_close(
            dsv4_linear_fp32(x, w, override=None, solution=None), actual, rtol=0, atol=0
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = dsv4_linear_fp32(x, w, **kwargs)
        x.normal_()
        g.replay()
        expected = (x.double() @ w.double().T).float()
        torch.testing.assert_close(captured, expected, rtol=3e-5, atol=3e-5)
    finally:
        pdl_enabled(original_pdl)


@pytest.mark.parametrize(
    "tokens,weight_dtype", [(33, torch.bfloat16), (8, torch.float32)]
)
def test_unsupported_inputs_keep_cuda_dispatch(tokens, weight_dtype):
    x = torch.randn(tokens, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 5120, device="cuda", dtype=weight_dtype)
    expected = dsv4_linear_fp32(
        x, w, override="cuda_dsv3_dsv4_linear_fp32", solution=None
    )
    actual = dsv4_linear_fp32(x, w, override=None, solution=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_missing_cute_dependency_keeps_cuda_fallback(monkeypatch):
    x = torch.randn(16, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(ll_bf16_router, "is_available", lambda: False)
    expected = dsv4_linear_fp32(
        x, w, override="cuda_dsv3_dsv4_linear_fp32", solution=None
    )
    actual = dsv4_linear_fp32(x, w, override=None, solution=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_serving_fallback_preserves_captured_router(monkeypatch):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires SM90 or newer")
    if not ll_bf16_router.is_available():
        pytest.skip("requires CuTe DSL")
    monkeypatch.setattr(compile_monitor, "_hooks", None)
    monkeypatch.setattr(compile_monitor, "_serving", False)
    torch.manual_seed(41)
    x = torch.randn(3, 5120, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(384, 5120, device="cuda") / 5120**0.5).bfloat16()
    dsv4_linear_fp32(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dsv4_linear_fp32(x, w)
    compiled = set(ll_bf16_router._dotprod)

    compile_monitor.mark_serving()
    assert not ll_bf16_router_supported(x[:2], w, 2)
    # A new eager row count must use the serving-safe CUDA fallback, without
    # compiling another exact-M CuTe kernel. Startup graphs keep their kernel.
    actual = dsv4_linear_fp32(x[:2], w)
    expected = dsv4_linear_fp32(x[:2], w, override="cuda_dsv3_dsv4_linear_fp32")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert set(ll_bf16_router._dotprod) == compiled

    x.normal_()
    graph.replay()
    reference = (x.double() @ w.double().T).float()
    torch.testing.assert_close(captured, reference, rtol=3e-5, atol=3e-5)
