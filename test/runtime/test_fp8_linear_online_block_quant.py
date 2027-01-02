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

"""Fp8LinearMethod online (bf16 checkpoint) block-scaled quantization path."""

from __future__ import annotations

import pytest
import torch

from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _load_bf16_weight(
    method: Fp8LinearMethod, n: int, k: int, device: str = "cuda"
) -> tuple[torch.nn.Module, torch.Tensor]:
    """Run create_weights, fill the weight as a loader would, then finalize."""
    layer = torch.nn.Module()
    method.create_weights(layer, k, [n], k, n, torch.bfloat16, weight_loader=None)
    layer = layer.to(device)

    torch.manual_seed(0)
    reference = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
    layer.weight.data = reference.clone()
    method.process_weights_after_loading(layer)
    return layer, reference


def test_online_quantization_defaults_to_block_scales() -> None:
    config = Fp8Config()
    assert not config.is_checkpoint_fp8_serialized
    assert config.weight_block_size == [128, 128]


def test_serialized_checkpoint_keeps_per_tensor_default() -> None:
    """A per-tensor FP8 checkpoint must not be reinterpreted as block-scaled."""
    config = Fp8Config(is_checkpoint_fp8_serialized=True)
    assert config.weight_block_size is None


def test_serialized_checkpoint_honors_modules_to_not_convert() -> None:
    config = Fp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "lm_head",
                "model.layers.0.mlp.shared_expert.down_proj",
            ],
        }
    )

    assert config.ignored_layers == [
        "lm_head",
        "model.layers.0.mlp.shared_expert.down_proj",
    ]


def test_serialized_checkpoint_excludes_fused_projection_members() -> None:
    config = Fp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.layers.1.ple.key_proj",
                "model.layers.1.ple.value_proj",
            ],
        }
    )

    layer = ReplicatedLinear(
        128,
        128,
        quant_config=config,
        prefix="model.layers.1.ple.kv_proj",
    )

    assert isinstance(layer.quant_method, UnquantizedLinearMethod)


def test_block_quant_rejects_static_activation() -> None:
    with pytest.raises(ValueError, match="dynamic activation scheme"):
        Fp8Config(activation_scheme="static")


def test_process_weights_quantizes_bf16_checkpoint() -> None:
    n, k = 512, 2048
    method = Fp8LinearMethod(Fp8Config())
    layer, reference = _load_bf16_weight(method, n, k)

    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight.shape == (n, k)
    assert layer.weight_scale_inv.dtype == torch.float32
    assert layer.weight_scale_inv.shape == (n // 128, k // 128)
    assert layer.input_scale is None
    del reference


@pytest.mark.parametrize("n, k", [(512, 2048), (2048, 512)])
def test_apply_matches_bf16_reference(n: int, k: int) -> None:
    method = Fp8LinearMethod(Fp8Config())
    layer, reference = _load_bf16_weight(method, n, k)

    x = torch.randn(32, k, device="cuda", dtype=torch.bfloat16) * 0.1
    out = method.apply(layer, x)

    expected = x.float() @ reference.float().t()
    assert out.shape == (32, n)
    cosine = torch.nn.functional.cosine_similarity(
        out.float().flatten(), expected.flatten(), dim=0
    )
    assert cosine > 0.99


def test_online_partitions_need_no_block_alignment() -> None:
    """Online quantization blocks each shard after sharding, so a partition
    that is not a multiple of the block shape must still be accepted."""
    method = Fp8LinearMethod(Fp8Config())
    layer = torch.nn.Module()
    # 200 is not a multiple of block_n=128, and 300 not of block_k=128.
    method.create_weights(
        layer, 300, [200], 600, 400, torch.bfloat16, weight_loader=None
    )
    layer = layer.to("cuda")
    layer.weight.data = (
        torch.randn(200, 300, device="cuda", dtype=torch.bfloat16) * 0.05
    )
    method.process_weights_after_loading(layer)

    assert layer.weight_scale_inv.shape == (2, 3)


@pytest.mark.parametrize(
    "prefix, quantized",
    [
        ("model.layers.0.linear_attn.in_proj_qkvz", True),
        ("model.layers.0.linear_attn.in_proj_qkv", True),
        ("model.layers.0.linear_attn.in_proj_z", True),
        ("model.layers.0.linear_attn.out_proj", True),
        ("language_model.model.layers.0.linear_attn.in_proj_qkvz", True),
        ("linear_attn.out_proj", True),
        ("model.layers.0.self_attn.qkv_proj", True),
        ("model.layers.0.linear_attn.in_proj_ba", False),
        ("model.layers.0.linear_attn.in_proj_b", False),
        ("model.layers.0.linear_attn.in_proj_a", False),
        ("model.layers.0.linear_attn.in_proj_qkvzba", False),
        ("model.layers.0.linear_attn.conv1d", False),
        ("model.layers.0.mixer.in_proj", False),
        ("model.layers.0.mixer.out_proj", False),
        ("model.layers.0.mixer.in_proj_qkvz", False),
    ],
)
def test_online_quantization_gdn_projection_methods(
    prefix: str, quantized: bool
) -> None:
    layer = ReplicatedLinear(128, 128, quant_config=Fp8Config(), prefix=prefix)
    expected_method = Fp8LinearMethod if quantized else UnquantizedLinearMethod
    assert isinstance(layer.quant_method, expected_method)


def test_online_quantization_honors_explicit_gdn_exclusion() -> None:
    layer = ReplicatedLinear(
        128,
        128,
        quant_config=Fp8Config(ignored_layers=["re:.*linear_attn.*"]),
        prefix="model.layers.0.linear_attn.out_proj",
    )
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)

    serialized = Fp8Config(is_checkpoint_fp8_serialized=True)
    assert not serialized.ignored_layers
