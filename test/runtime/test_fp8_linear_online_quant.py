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

"""Block-FP8 linears hand BF16 activations to a GEMM that quantizes them."""

import os
import sys

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, current_platform
from torch.nn.parameter import Parameter
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")


@pytest.fixture(scope="module", autouse=True)
def gfx950():
    platform = current_platform()
    if not platform.is_amd or platform.arch_version != ArchVersion(9, 5):
        pytest.skip("the in-kernel block-FP8 activation quantization needs gfx950")


# The GLM-5.3 fused q_a/kv_a and TP8 o_proj projections.
SHAPES = [(2688, 6144), (6144, 2048)]


def _linear(monkeypatch, n: int, k: int):
    from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
    from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    torch.manual_seed(0)
    layer = torch.nn.Module()
    weight = (torch.randn(n, k, device="cuda") * 0.02).to(torch.float8_e4m3fn)
    scales = torch.rand(n // 128 + (n % 128 != 0), k // 128, device="cuda") * 0.02
    layer.weight = Parameter(weight, requires_grad=False)
    layer.weight_scale_inv = Parameter(scales + 0.001, requires_grad=False)
    method = Fp8LinearMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
    )
    method.process_weights_after_loading(layer)
    return method, layer


def _launched(fn) -> list[str]:
    """The kernel launch calls ``fn`` makes, as host runtime API events.

    The profiler records a launch call when it returns. A kernel's GPU record
    is less reliable: on ROCm, rocprofiler-sdk writes it from the HSA
    completion handler, which can run after ``torch.cuda.synchronize()``
    returns, so a short session can stop before it arrives and list no kernel.
    """
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [
        event.name
        for event in prof.events()
        if event.device_type.name == "CPU"
        and "Launch" in event.name
        and "Kernel" in event.name
    ]


def _token_group_codes(x: torch.Tensor, reciprocal: bool):
    """Per-row, 128-column-group E4M3 codes and FP32 scales: the token-group
    quantizer multiplies by the reciprocal scale or divides by the scale."""
    groups = x.float().view(x.shape[0], -1, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    # Tensor divisors: PyTorch multiplies by the reciprocal of a scalar one.
    scales = amax / torch.full_like(amax, 448.0)
    if reciprocal:
        scaled = groups * (torch.ones_like(scales) / scales)[..., None]
    else:
        scaled = groups / scales[..., None]
    codes = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.view_as(x), scales


def _within_block_fp8_error(actual, x, layer, reciprocal: bool) -> bool:
    codes, scales = _token_group_codes(x, reciprocal)
    a = codes.double() * scales.double().repeat_interleave(128, 1)
    n = layer.weight.shape[0]
    block_scales = layer.weight_scale_inv.double().repeat_interleave(128, 0)[:n]
    b = layer.weight.double() * block_scales.repeat_interleave(128, 1)
    exact, magnitude = a @ b.T, a.abs() @ b.abs().T
    # BF16 output rounding plus FP32 accumulation relative to the terms.
    bound = 2.0**-8 * exact.abs() + 2.0**-16 * magnitude
    return bool(((actual.double() - exact).abs() <= bound).all())


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 300])
def test_linear_passes_bf16_to_the_gemm(monkeypatch, n, k, m):
    from tokenspeed_kernel.ops.gemm import mm, mm_activation_scale_layout

    method, layer = _linear(monkeypatch, n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    kwargs = {"B_scales": layer.weight_scale_inv, "block_size": [128, 128]}
    # The gfx950 block-FP8 GEMM takes BF16 activations at every row count:
    # its decode kernel quantizes them itself where that measured faster, and
    # its wrapper quantizes the others first.
    assert mm_activation_scale_layout(x, layer.weight, **kwargs) == "online"
    expected = mm(
        x,
        layer.weight,
        A_scales=None,
        out_dtype=torch.bfloat16,
        quant="mxfp8",
        **kwargs
    )
    actual = method.apply(layer, x)
    assert torch.equal(actual, expected)
    # The result is the block-FP8 product of token-group codes in one of the
    # quantizer's two forms (in-kernel quantization takes the reciprocal one).
    assert _within_block_fp8_error(
        actual, x, layer, reciprocal=True
    ) or _within_block_fp8_error(actual, x, layer, reciprocal=False)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 4, 8])
def test_decode_linear_launches_no_standalone_quantizer(monkeypatch, n, k, m):
    method, layer = _linear(monkeypatch, n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    method.apply(layer, x)
    launched = _launched(lambda: method.apply(layer, x))
    assert len(launched) == 1, launched


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
