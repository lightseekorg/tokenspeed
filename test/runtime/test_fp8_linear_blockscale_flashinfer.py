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

"""Dense FP8 (128,128) dispatch for selectable backends."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm.flashinfer import has_flashinfer_fp8_blockscale
from torch.nn.parameter import Parameter

from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.utils.env import global_server_args_dict

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or has_flashinfer_fp8_blockscale is None
    or not has_flashinfer_fp8_blockscale(),
    reason="requires SM100 CUDA and FlashInfer FP8 block-scale GEMM",
)


def _make_layer(n: int, k: int) -> torch.nn.Module:
    torch.manual_seed(0)
    layer = torch.nn.Module()
    weight = (torch.randn(n, k, device="cuda") * 0.02).to(torch.float8_e4m3fn)
    scales = (
        torch.rand(n // 128, k // 128, device="cuda", dtype=torch.float32) * 0.02
        + 0.001
    )
    layer.weight = Parameter(weight, requires_grad=False)
    layer.weight_scale_inv = Parameter(scales, requires_grad=False)
    return layer


def _method() -> Fp8LinearMethod:
    return Fp8LinearMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
    )


@pytest.mark.parametrize("m", [1, 3, 4, 5])
@pytest.mark.parametrize("backend", ["auto", "trtllm_cutedsl"])
def test_process_weights_preserves_canonical_scales(
    m: int, backend: str, monkeypatch
) -> None:
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", backend)
    n, k = 256, 512
    layer = _make_layer(n, k)
    canonical_scales = layer.weight_scale_inv.data.clone()
    method = _method()

    original_weight = layer.weight
    original_scales = layer.weight_scale_inv
    method.process_weights_after_loading(layer)

    assert layer.weight is original_weight
    assert layer.weight_scale_inv is original_scales
    # Ordinary canonical weights still follow the current backend setting.
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    assert torch.equal(layer.weight_scale_inv, canonical_scales)

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    prepared = method.apply(layer, x)
    dequant = layer.weight.float() * canonical_scales.repeat_interleave(
        128, dim=0
    ).repeat_interleave(128, dim=1)
    reference = x.float() @ dequant.t()
    torch.testing.assert_close(prepared.float(), reference, atol=2e-1, rtol=5e-2)


@pytest.mark.parametrize("m", [1, 65, 129])
def test_cutedsl_eager_warmup_then_graph_capture(m: int, monkeypatch) -> None:
    from flashinfer.autotuner import AutoTuner
    from tokenspeed_kernel.thirdparty.trtllm_blockwise import _launch as launcher

    AutoTuner.get().clear_cache()
    monkeypatch.setattr(launcher, "_compiled", {})
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "trtllm_cutedsl")
    layer = _make_layer(256, 512)
    method = _method()
    method.process_weights_after_loading(layer)
    warmup = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
    method.apply(layer, warmup)
    torch.cuda.synchronize()

    x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = method.apply(layer, x)
    x.normal_()
    graph.replay()
    expected = method.apply(layer, x)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
