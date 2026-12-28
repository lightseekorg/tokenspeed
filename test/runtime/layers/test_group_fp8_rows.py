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

"""Producers hand block-FP8 linears rows they quantized (``GroupFp8Rows``)."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, current_platform

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

_KERNEL_TEST_UTILS = (
    Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
)
_spec = importlib.util.spec_from_file_location("kernel_test_utils", _KERNEL_TEST_UTILS)
_kernel_test_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kernel_test_utils)


@pytest.fixture(scope="module", autouse=True)
def gfx950():
    platform = current_platform()
    if not platform.is_amd or platform.arch_version != ArchVersion(9, 5):
        pytest.skip("producer-quantized block-FP8 rows are selected on gfx950")


def _linear(monkeypatch, n: int, k: int, ue8m0: bool = False):
    from tokenspeed.runtime.layers.linear import ReplicatedLinear
    from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config, Mxfp8Config
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    torch.manual_seed(0)
    config = (Mxfp8Config if ue8m0 else Fp8Config)(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[1, 32] if ue8m0 else [128, 128],
    )
    layer = ReplicatedLinear(k, n, bias=False, quant_config=config).cuda()
    layer.weight.data.copy_(
        (torch.randn(n, k, device="cuda") * 0.02).to(torch.float8_e4m3fn)
    )
    scales = layer.weight_scale_inv.data
    if ue8m0:
        scales.random_(118, 124)
    else:
        scales.copy_(torch.rand(scales.shape, device="cuda") * 0.02 + 0.001)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _reference(rows, layer):
    """The exact product of the reciprocal-form codes and the block weight,
    and the sum of its terms' magnitudes."""
    groups = rows.float().view(rows.shape[0], -1, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    # Tensor divisors: PyTorch multiplies by the reciprocal of a scalar one.
    scales = amax / torch.full_like(amax, 448.0)
    inverse = torch.ones_like(scales) / scales
    codes = (groups * inverse[..., None]).clamp(-448.0, 448.0)
    a = codes.to(torch.float8_e4m3fn).double().view(rows.shape[0], -1)
    a = a * scales.double().repeat_interleave(128, 1)
    n = layer.weight.shape[0]
    block = layer.weight_scale_inv.double().repeat_interleave(128, 0)[:n]
    b = layer.weight.double() * block.repeat_interleave(128, 1)
    return a @ b.T, a.abs() @ b.abs().T


@pytest.mark.parametrize("m", [1, 4, 32, 300])
def test_norm_output_rows_feed_the_gemm_without_a_quantize_launch(monkeypatch, m):
    from tokenspeed.runtime.layers.dense.fp8 import (
        GroupFp8Rows,
        apply_on_rows,
        takes_group_fp8_rows,
    )
    from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, RMSNorm

    # GLM's q latent (2048) beside the kv latent, into q_b at TP4.
    layer = _linear(monkeypatch, 4096, 2048)
    assert takes_group_fp8_rows(layer, max(m, 8))
    q_norm, kv_norm = RMSNorm(2048).cuda(), RMSNorm(512).cuda()
    q_norm.weight.data.copy_(torch.linspace(0.5, 1.5, 2048, device="cuda"))
    norm = FusedRMSNorm(q_norm, kv_norm)
    q_a = torch.randn(m, 2048, device="cuda").bfloat16()
    kv_a = torch.randn(m, 512, device="cuda").bfloat16()
    rows = torch.empty_like(q_a)
    fp8 = GroupFp8Rows.empty(m, 2048, q_a.device)
    norm(
        input_q_a=q_a,
        input_kv_a=kv_a,
        output_q_a=rows,
        group_fp8_out_q_a=(fp8.codes, fp8.scales),
    )
    apply_on_rows(layer, rows, fp8)
    with _kernel_test_utils.recorded_triton_launches() as launched:
        actual = apply_on_rows(layer, rows, fp8)
    assert launched
    assert not any("quantize" in name for name in launched), launched
    exact, magnitude = _reference(rows, layer)
    bound = 2.0**-8 * exact.abs() + 2.0**-16 * magnitude
    assert bool(((actual.double() - exact).abs() <= bound).all())
    # Without producer rows the linear quantizes BF16 rows itself.
    torch.testing.assert_close(
        apply_on_rows(layer, rows, None), actual, rtol=2.0**-7, atol=1e-2
    )


@pytest.mark.parametrize("m", [1, 4, 64, 128])
def test_norm_group32_rows_equal_the_two_launches(monkeypatch, m):
    from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows, apply_on_rows
    from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, RMSNorm

    # GLM-5.4's q latent feeds q_b and the indexer's wq_b from one quantization.
    layer = _linear(monkeypatch, 2048, 2048, ue8m0=True)
    float32_layer = _linear(monkeypatch, 256, 2048)
    norm = FusedRMSNorm(RMSNorm(2048).cuda(), RMSNorm(512).cuda())
    q_a = torch.randn(m, 2048, device="cuda").bfloat16()
    kv_a = torch.randn(m, 512, device="cuda").bfloat16()
    rows = torch.empty_like(q_a)
    fp8 = GroupFp8Rows.for_layer(layer, m)
    assert fp8.feeds(layer) and not fp8.feeds(float32_layer)
    norm(
        input_q_a=q_a,
        input_kv_a=kv_a,
        output_q_a=rows,
        group_fp8_out_q_a=(fp8.codes, fp8.scales),
    )
    assert torch.equal(apply_on_rows(layer, rows, fp8), layer(rows)[0])


def _group_rows(rows: torch.Tensor):
    """``rows``' reciprocal-form group-128 codes and scales (``GroupFp8Rows``)."""
    from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows

    groups = rows.float().view(rows.shape[0], -1, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    # Tensor divisors: PyTorch multiplies by the reciprocal of a scalar one.
    scales = amax / torch.full_like(amax, 448.0)
    inverse = torch.ones_like(scales) / scales
    codes = (groups * inverse[..., None]).clamp(-448.0, 448.0)
    return GroupFp8Rows(
        codes.to(torch.float8_e4m3fn).view(rows.shape), scales.contiguous()
    )


@pytest.mark.parametrize("m", [1, 4, 8, 16, 96])
def test_swiglu_rows_feed_the_down_projection_in_one_launch(monkeypatch, m):
    from tokenspeed_kernel.ops.activation import silu_and_mul

    from tokenspeed.runtime.layers.activation import SiluAndMul
    from tokenspeed.runtime.layers.dense.fp8 import apply_on_rows

    # GLM-5.3-Flash's shared expert down projection at TP4, clamped SwiGLU.
    layer = _linear(monkeypatch, 4096, 512)
    activation = SiluAndMul(10.0)
    gate_up = (torch.randn(m, 1024, device="cuda") * 3).bfloat16()
    layer.forward_with_activation(gate_up, activation)
    with _kernel_test_utils.recorded_triton_launches() as launched:
        actual, _ = layer.forward_with_activation(gate_up, activation)
    assert launched
    # Where the decode GEMM quantizes BF16 rows itself it also computes their
    # SwiGLU; from there on one kernel computes the SwiGLU and its codes.
    in_gemm = m <= 16
    assert any("silu_and_mul" in name for name in launched) != in_gemm, launched
    assert any("silu_and_mul_fp8_group128" in name for name in launched) != in_gemm
    assert not any("quantize" in name for name in launched), launched
    activated = silu_and_mul(gate_up, None, limit=10.0)
    if in_gemm:
        # The bits of the separate SwiGLU and the GEMM on its BF16 rows.
        assert torch.equal(actual, apply_on_rows(layer, activated, None))
    expected = apply_on_rows(layer, activated, _group_rows(activated))
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("m", [1, 4, 64, 128])
def test_swiglu_group32_rows_equal_the_two_launches(monkeypatch, m):
    from tokenspeed.runtime.layers.activation import SiluAndMul

    # GLM-5.4's shared expert down projection at TP8.
    layer = _linear(monkeypatch, 6144, 256, ue8m0=True)
    activation = SiluAndMul(None)
    gate_up = (torch.randn(m, 512, device="cuda") * 3).bfloat16()
    gate_up[0, :32] = 0
    layer.forward_with_activation(gate_up, activation)
    with _kernel_test_utils.recorded_triton_launches() as launched:
        actual, _ = layer.forward_with_activation(gate_up, activation)
    assert launched
    assert any("silu_and_mul_fp8_group32" in name for name in launched), launched
    assert not any("quantize" in name for name in launched), launched
    assert torch.equal(actual, layer(activation(gate_up))[0])


def test_only_float32_block_scaled_linears_take_producer_rows(monkeypatch):
    from tokenspeed.runtime.layers.dense.fp8 import takes_group_fp8_rows
    from tokenspeed.runtime.layers.linear import ReplicatedLinear

    layer = _linear(monkeypatch, 256, 256)
    assert takes_group_fp8_rows(layer, 8) and takes_group_fp8_rows(layer, 300)
    # Up to 7 rows the decode GEMMs' own prologue quantization is cheaper.
    assert not takes_group_fp8_rows(layer, 7)
    assert not takes_group_fp8_rows(ReplicatedLinear(256, 256, bias=False).cuda(), 8)


def test_one_rank_input_norm_leaves_the_quantization_to_the_projection():
    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.layernorm import RMSNorm

    norm = RMSNorm(6144).cuda()
    norm.weight.data.copy_(torch.linspace(0.5, 1.5, 6144, device="cuda"))
    manager = CommManager(
        mapping=Mapping(rank=0, world_size=1),
        layer_id=1,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        input_layernorm=norm,
        post_attn_layernorm=norm,
        query_sharded=False,
    )
    x = torch.randn(32, 6144, device="cuda").bfloat16()
    residual = torch.randn(32, 6144, device="cuda").bfloat16()
    # No fused all-reduce on one rank: the same rows and no quantized copy.
    hidden, new_residual, fp8 = manager.input_reduce_norm_group_fp8(
        x, residual.clone(), ctx=None
    )
    want = manager.input_reduce_norm(x, residual.clone(), ctx=None)
    assert fp8 is None
    torch.testing.assert_close(hidden, want[0], rtol=0, atol=0)
    torch.testing.assert_close(new_residual, want[1], rtol=0, atol=0)
    # The first layer has no residual to add.
    hidden, new_residual, fp8 = manager.input_reduce_norm_group_fp8(x, None, ctx=None)
    assert fp8 is None and new_residual is x
