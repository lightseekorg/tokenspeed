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

"""CPU-only coverage for MXFP4 quantization metadata."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import tokenspeed.runtime.layers.quantization.mxfp4 as mxfp4_module
from tokenspeed.runtime.layers.dense import (
    Fp8LinearMethod,
    Mxfp4LinearMethod,
    UnquantizedLinearMethod,
    W8A8Fp8LinearMethod,
)
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.moe.expert import moe_expert_weight_dtype
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    Mxfp4Config,
    dequantize_mxfp4_to_bf16,
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.quantization.utils import should_ignore_quant_layer


def _fp4_e8m0_per_group(*, is_dynamic: bool) -> dict:
    return {
        "dtype": "fp4",
        "is_dynamic": is_dynamic,
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
    }


def _amd_quark_mxfp4_config(
    input_tensors: dict,
    *,
    exclude: list[str] | None = None,
) -> dict:
    return {
        "global_quant_config": {
            "input_tensors": input_tensors,
            "output_tensors": None,
            "weight": _fp4_e8m0_per_group(is_dynamic=False),
        },
        "quant_method": "quark",
        "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
        "exclude": exclude or [],
    }


def _mock_platform(monkeypatch, *, is_amd: bool) -> None:
    monkeypatch.setattr(
        mxfp4_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=is_amd),
    )


def test_amd_quark_dynamic_mxfp4_metadata_selects_mxfp4(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(_fp4_e8m0_per_group(is_dynamic=True))

    assert Mxfp4Config.override_quantization_method(config, None) == "mxfp4"
    assert Mxfp4Config.override_quantization_method(config, "mxfp4") == "mxfp4"
    assert Mxfp4Config.override_quantization_method(config, "nvfp4") is None

    quant_config = Mxfp4Config.from_config(config)
    assert quant_config.is_checkpoint_mxfp4_serialized is True
    assert quant_config.use_dynamic_mxfp4_activations is True
    assert quant_config.is_w4a8_fp8 is False
    assert quant_config.group_size == 32


def test_amd_quark_dynamic_mxfp4_requires_even_activation_scales(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    even = _fp4_e8m0_per_group(is_dynamic=True) | {"scale_calculation_mode": "even"}
    quant_config = Mxfp4Config.from_config(_amd_quark_mxfp4_config(even))
    assert quant_config.use_dynamic_mxfp4_activations is True

    ceil = even | {"scale_calculation_mode": "ceil"}
    with pytest.raises(ValueError, match="scale_calculation_mode"):
        Mxfp4Config.from_config(_amd_quark_mxfp4_config(ceil))


def test_amd_quark_metadata_is_not_promoted_on_non_amd(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=False)
    config = _amd_quark_mxfp4_config(_fp4_e8m0_per_group(is_dynamic=True))

    assert Mxfp4Config.override_quantization_method(config, None) is None

    quant_config = Mxfp4Config.from_config(config)
    assert quant_config.is_checkpoint_mxfp4_serialized is False
    assert quant_config.use_dynamic_mxfp4_activations is False
    assert quant_config.is_w4a8_fp8 is False


def test_amd_quark_w4a8_fp8_metadata_selects_mxfp4(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config({"dtype": "fp8_e4m3"})

    assert Mxfp4Config.override_quantization_method(config, None) == "mxfp4"

    quant_config = Mxfp4Config.from_config(config)
    assert quant_config.is_checkpoint_mxfp4_serialized is True
    assert quant_config.use_dynamic_mxfp4_activations is False
    assert quant_config.is_w4a8_fp8 is True


def test_amd_quark_excludes_match_runtime_layer_names(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        _fp4_e8m0_per_group(is_dynamic=True),
        exclude=[
            "*lm_head",
            "language_model.model.layers.0.self_attn.*",
            "re:language_model\\.model\\.layers\\.0\\.mlp\\.gate$",
        ],
    )

    ignored_layers = Mxfp4Config.from_config(config).ignored_layers
    assert should_ignore_quant_layer("lm_head", ignored_layers)
    assert should_ignore_quant_layer(
        "model.layers.0.self_attn.q_proj",
        ignored_layers,
    )
    assert should_ignore_quant_layer(
        "model.layers.0.mlp.gate",
        ignored_layers,
    )
    assert not should_ignore_quant_layer(
        "model.layers.0.mlp.experts.0.gate_proj",
        ignored_layers,
    )


def test_amd_quark_excludes_match_fused_qwen4_exp_ple_kv_proj(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        _fp4_e8m0_per_group(is_dynamic=True),
        exclude=[
            "model.language_model.layers.2.ple.key_proj",
            "model.language_model.layers.2.ple.value_proj",
        ],
    )

    ignored_layers = Mxfp4Config.from_config(config).ignored_layers
    assert should_ignore_quant_layer("model.layers.2.ple.kv_proj", ignored_layers)
    assert not should_ignore_quant_layer("model.layers.5.ple.kv_proj", ignored_layers)


def test_incomplete_amd_quark_metadata_is_not_promoted(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        {
            "dtype": "fp4",
            "is_dynamic": False,
            "qscheme": "per_group",
            "group_size": 32,
            "scale_format": "e8m0",
        }
    )
    config["export"] = {"pack_method": "reorder", "weight_format": "real_quantized"}

    assert Mxfp4Config.override_quantization_method(config, None) is None

    quant_config = Mxfp4Config.from_config(config)
    assert quant_config.is_checkpoint_mxfp4_serialized is False
    assert quant_config.use_dynamic_mxfp4_activations is False
    assert quant_config.is_w4a8_fp8 is False


def _fp8_per_channel_w8a8() -> dict:
    """Per-layer FP8 attention override (static per-channel W, per-token A)."""
    return {
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_channel",
            "ch_axis": 1,
        },
        "output_tensors": None,
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_channel",
            "ch_axis": 0,
        },
    }


def _fp8_attention_override_config(monkeypatch) -> Mxfp4Config:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        _fp4_e8m0_per_group(is_dynamic=True),
        exclude=["language_model.model.layers.0.self_attn.q_conv1d"],
    )
    config["layer_quant_config"] = {"*self_attn*": _fp8_per_channel_w8a8()}
    return Mxfp4Config.from_config(config)


def test_layer_quant_config_routes_fp8_attention(monkeypatch) -> None:
    quant_config = _fp8_attention_override_config(monkeypatch)

    assert quant_config.fp8_config.is_checkpoint_fp8_serialized is True
    route = quant_config.fp8_override_route
    assert route("model.layers.0.self_attn.qkvgb_proj") == "w8a8"
    assert route("language_model.model.layers.3.self_attn.o_proj") == "w8a8"
    # Raw-consumed weights dequantize at load.
    assert route("model.layers.0.self_attn.f_b_proj") == "dequant"
    assert route("model.layers.3.self_attn.kv_b_proj") == "dequant"
    # Excluded and non-attention modules keep the global scheme.
    assert route("model.layers.0.self_attn.q_conv1d") is None
    assert route("model.layers.1.block_sparse_moe.shared_experts.gate_up_proj") is None


@pytest.mark.parametrize("projection", ["qkv_proj", "gate_up_proj", "in_proj_qkvzba"])
def test_fp8_override_glob_matches_fused_projection(monkeypatch, projection) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(_fp4_e8m0_per_group(is_dynamic=True))
    config["layer_quant_config"] = {f"*.{projection}": _fp8_per_channel_w8a8()}

    layer = _linear(Mxfp4Config.from_config(config), f"model.layers.0.{projection}")

    assert isinstance(layer.quant_method, W8A8Fp8LinearMethod)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (384, 1)


def test_rejects_unsupported_layer_quant_config(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(_fp4_e8m0_per_group(is_dynamic=True))
    per_tensor = _fp8_per_channel_w8a8()
    per_tensor["weight"]["qscheme"] = "per_tensor"
    config["layer_quant_config"] = {"*self_attn*": per_tensor}

    with pytest.raises(ValueError, match="Unsupported per-layer quantization scheme"):
        Mxfp4Config.from_config(config)


def _fp8_per_tensor_table() -> dict:
    """Per-layer FP8 embedding-table override (static per-tensor weight)."""
    per_tensor = {
        "dtype": "fp8_e4m3",
        "is_dynamic": False,
        "qscheme": "per_tensor",
        "ch_axis": None,
    }
    return {
        "input_tensors": dict(per_tensor),
        "output_tensors": None,
        "weight": per_tensor,
    }


def _fp8_attention_and_table_config(monkeypatch) -> Mxfp4Config:
    # The layout of amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8: FP8
    # attention and linear attention, a per-tensor FP8 PLE n-gram table.
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        _fp4_e8m0_per_group(is_dynamic=True),
        exclude=["model.language_model.layers.0.linear_attn.conv1d"],
    )
    config["layer_quant_config"] = {
        "*ple.ple_embedding.ngram_embedding*": _fp8_per_tensor_table(),
        "*linear_attn.*": _fp8_per_channel_w8a8(),
        "*self_attn.*": _fp8_per_channel_w8a8(),
    }
    return Mxfp4Config.from_config(config)


def test_layer_quant_config_stores_per_tensor_fp8_tables(monkeypatch) -> None:
    quant_config = _fp8_attention_and_table_config(monkeypatch)

    table = "model.layers.1.ple.ple_embedding.ngram_embedding"
    assert quant_config.stores_fp8_embedding(table)
    assert not quant_config.stores_fp8_embedding("model.embed_tokens")
    route = quant_config.fp8_override_route
    assert route("model.layers.0.linear_attn.in_proj_qkvzba") == "w8a8"
    assert route("model.layers.3.self_attn.indexer.index_qk_proj") == "w8a8"
    assert route("mtp.layers.0.self_attn.o_proj") == "w8a8"
    assert route("model.layers.0.linear_attn.conv1d") is None
    # A linear under the table-only scheme fails instead of loading as MXFP4.
    with pytest.raises(ValueError, match="embedding tables only"):
        route(table)


def test_rejects_dynamic_per_tensor_layer_quant_config(monkeypatch) -> None:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(_fp4_e8m0_per_group(is_dynamic=True))
    dynamic_inputs = _fp8_per_tensor_table()
    dynamic_inputs["input_tensors"]["is_dynamic"] = True
    config["layer_quant_config"] = {"*ngram_embedding*": dynamic_inputs}

    with pytest.raises(ValueError, match="Unsupported per-layer quantization scheme"):
        Mxfp4Config.from_config(config)


def test_preprocess_passes_per_tensor_fp8_tables_through(monkeypatch) -> None:
    quant_config = _fp8_attention_and_table_config(monkeypatch)
    rows = torch.ones(4, 2).to(torch.float8_e4m3fn)
    table_scale = torch.tensor([0.5], dtype=torch.bfloat16)
    codes = torch.ones(3, 2).to(torch.float8_e4m3fn)
    channel_scale = torch.tensor([1.0, 2.0, 3.0])
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    stream = [
        (f"{prefix}.shard_0.weight", rows),
        (f"{prefix}.weight_scale", table_scale),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", codes),
        (
            "model.language_model.layers.0.linear_attn.out_proj.weight_scale",
            channel_scale,
        ),
    ]

    out = dict(
        preprocess_mxfp4_checkpoint_weights(
            stream, quant_config, dequantize_mxfp4_module=lambda module: False
        )
    )

    assert out[f"{prefix}.shard_0.weight"] is rows
    assert out[f"{prefix}.weight_scale"] is table_scale
    assert out["model.language_model.layers.0.linear_attn.out_proj.weight"] is codes
    scale = out["model.language_model.layers.0.linear_attn.out_proj.weight_scale"]
    assert scale.shape == (3, 1)


def test_dequantize_mxfp4_uses_low_nibble_first_and_e8m0_scale() -> None:
    # Codes 1 (0.5) in the low nibble and 0xA (-1.0) in the high nibble,
    # repeated over one 32-element group; scale 2^(128 - 127) = 2.
    packed = torch.full((1, 16), 0xA1, dtype=torch.uint8)
    scales = torch.full((1, 1), 128, dtype=torch.uint8)

    values = dequantize_mxfp4_to_bf16(packed, scales)

    expected = torch.tensor([1.0, -2.0] * 16, dtype=torch.bfloat16).view(1, 32)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)


def test_preprocess_mxfp4_checkpoint_weights_adapts_fp8_and_mxfp4_modules(
    monkeypatch,
) -> None:
    quant_config = _fp8_attention_override_config(monkeypatch)
    fp8 = torch.tensor([[1.0, -2.0], [0.5, 4.0]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([2.0, 0.5])
    mxfp4 = torch.full((2, 16), 0x22, dtype=torch.uint8)  # 1.0 everywhere
    e8m0 = torch.full((2, 1), 127, dtype=torch.uint8)
    stream = [
        ("model.layers.0.self_attn.q_proj.weight", fp8),
        ("model.layers.0.self_attn.q_proj.weight_scale", scale),
        ("model.layers.0.self_attn.f_b_proj.weight_scale", scale),
        ("model.layers.0.self_attn.f_b_proj.weight", fp8),
        ("model.layers.1.block_sparse_moe.shared_experts.up_proj.weight", mxfp4),
        ("model.layers.1.block_sparse_moe.shared_experts.up_proj.weight_scale", e8m0),
        ("model.layers.1.block_sparse_moe.experts.0.w1.weight", mxfp4),
        ("model.layers.0.self_attn.A_log", scale),
    ]

    out = dict(
        preprocess_mxfp4_checkpoint_weights(
            stream,
            quant_config,
            dequantize_mxfp4_module=lambda module: ".shared_experts." in module,
        )
    )

    assert out["model.layers.0.self_attn.q_proj.weight"] is fp8
    assert out["model.layers.0.self_attn.q_proj.weight_scale"].shape == (2, 1)
    torch.testing.assert_close(
        out["model.layers.0.self_attn.f_b_proj.weight"],
        torch.tensor([[2.0, -4.0], [0.25, 2.0]], dtype=torch.bfloat16),
    )
    assert "model.layers.0.self_attn.f_b_proj.weight_scale" not in out
    shared = out["model.layers.1.block_sparse_moe.shared_experts.up_proj.weight"]
    torch.testing.assert_close(shared, torch.ones(2, 32, dtype=torch.bfloat16))
    # Routed experts and unrelated tensors pass through unchanged.
    assert out["model.layers.1.block_sparse_moe.experts.0.w1.weight"] is mxfp4
    assert out["model.layers.0.self_attn.A_log"] is scale


def test_preprocess_mxfp4_checkpoint_weights_without_overrides(monkeypatch) -> None:
    # W4A8 metadata: no per-layer overrides and no dynamic MXFP4 activations.
    _mock_platform(monkeypatch, is_amd=True)
    quant_config = Mxfp4Config.from_config(
        _amd_quark_mxfp4_config({"dtype": "fp8_e4m3"})
    )
    mxfp4 = torch.full((2, 16), 0x22, dtype=torch.uint8)  # 1.0 everywhere
    e8m0 = torch.full((2, 1), 127, dtype=torch.uint8)
    bf16 = torch.ones(2, 32, dtype=torch.bfloat16)
    stream = [
        ("model.layers.1.block_sparse_moe.shared_experts.up_proj.weight", mxfp4),
        ("model.layers.1.block_sparse_moe.shared_experts.up_proj.weight_scale", e8m0),
        ("model.layers.0.mlp.down_proj.weight", bf16),
    ]

    out = dict(
        preprocess_mxfp4_checkpoint_weights(
            stream,
            quant_config,
            dequantize_mxfp4_module=lambda module: ".shared_experts." in module
            or ".mlp." in module,
        )
    )

    shared = out["model.layers.1.block_sparse_moe.shared_experts.up_proj.weight"]
    torch.testing.assert_close(shared, torch.ones(2, 32, dtype=torch.bfloat16))
    # An MLP the checkpoint keeps in BF16 loads as-is.
    assert out["model.layers.0.mlp.down_proj.weight"] is bf16


def test_preprocess_mxfp4_checkpoint_weights_copies_the_tensor_that_waits(
    monkeypatch,
) -> None:
    """A stream owns each tensor only until the next one is requested."""
    _mock_platform(monkeypatch, is_amd=True)
    quant_config = Mxfp4Config.from_config(
        _amd_quark_mxfp4_config({"dtype": "fp8_e4m3"})
    )
    module = "model.layers.1.block_sparse_moe.shared_experts.up_proj"

    def stream():
        for name, tensor in (
            (f"{module}.weight_scale", torch.full((2, 1), 127, dtype=torch.uint8)),
            (f"{module}.weight", torch.full((2, 16), 0x22, dtype=torch.uint8)),
        ):
            yield name, tensor
            tensor.zero_()  # The stream reuses the memory.

    out = dict(
        preprocess_mxfp4_checkpoint_weights(
            stream(),
            quant_config,
            dequantize_mxfp4_module=lambda module: ".shared_experts." in module,
        )
    )

    torch.testing.assert_close(
        out[f"{module}.weight"], torch.ones(2, 32, dtype=torch.bfloat16)
    )


def test_preprocess_mxfp4_checkpoint_weights_reports_unpaired_dequant_modules(
    monkeypatch,
) -> None:
    quant_config = _fp8_attention_override_config(monkeypatch)
    fp8 = torch.ones(2, 2).to(torch.float8_e4m3fn)
    stream = [("model.layers.0.self_attn.f_b_proj.weight", fp8)]

    with pytest.raises(RuntimeError, match="missing their weight/weight_scale"):
        list(
            preprocess_mxfp4_checkpoint_weights(
                stream, quant_config, dequantize_mxfp4_module=lambda module: False
            )
        )


def _fp8_block_w8a8() -> dict:
    """Per-layer block-FP8 override: 128x128 weight blocks, activations
    quantized per token per 128 channels."""
    return {
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_group",
            "ch_axis": -1,
            "group_size": 128,
            "symmetric": True,
        },
        "output_tensors": None,
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_block",
            "block_size": [128, 128],
            "symmetric": True,
        },
        "bias": None,
    }


def _fp8_block_override_config(
    monkeypatch, modules: list[str], *, exclude: list[str] | None = None
) -> Mxfp4Config:
    _mock_platform(monkeypatch, is_amd=True)
    config = _amd_quark_mxfp4_config(
        _fp4_e8m0_per_group(is_dynamic=True), exclude=exclude
    )
    config["layer_quant_config"] = {module: _fp8_block_w8a8() for module in modules}
    return Mxfp4Config.from_config(config)


def _linear(quant_config: Mxfp4Config, prefix: str) -> ReplicatedLinear:
    return ReplicatedLinear(
        256,
        384,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=prefix,
    )


def _thead_mixed_config(mtp_experts: str = "mtp.layers.0.mlp.experts") -> dict:
    root = "model.language_model.layers.0"
    return {
        "quant_method": "mxfp4",
        "ignore": [
            f"{root}.linear_attn.in_proj_a",
            f"{root}.linear_attn.in_proj_b",
            f"{root}.mlp.gate",
            mtp_experts,
            "mtp.fc_embedding",
            "mtp.fc_hidden",
            "model.language_model.embed_tokens",
        ],
        "fp8_channelwise_layers": [
            f"{root}.{name}"
            for name in (
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
            )
        ],
    }


@pytest.mark.parametrize(
    "root,mtp_experts",
    [
        ("model", "mtp.layers.0.mlp.experts"),
        ("model.language_model", "mtp.*.mlp.experts"),
    ],
)
def test_thead_mixed_checkpoint_preserves_layer_precision(root, mtp_experts) -> None:
    quant_config = Mxfp4Config.from_config(_thead_mixed_config(mtp_experts))
    assert quant_config.use_dynamic_mxfp4_activations
    assert quant_config.activation_scale_calculation_mode == "ceil"
    assert not quant_config.is_w4a8_fp8
    assert moe_expert_weight_dtype(quant_config, f"{root}.layers.0.mlp") == "mxfp4"
    assert moe_expert_weight_dtype(quant_config, "mtp.layers.0.mlp") == "unquant"

    for name in (
        "linear_attn.in_proj_qkvz",
        "linear_attn.out_proj",
        "self_attn.qkv_proj",
        "mlp.shared_expert.gate_up_proj",
        "mlp.shared_expert.down_proj",
    ):
        layer = _linear(quant_config, f"{root}.layers.0.{name}")
        assert isinstance(layer.quant_method, W8A8Fp8LinearMethod)
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight_scale.shape == (384, 1)
        assert layer.weight_scale.dtype == torch.float32
    for name in ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "mlp.gate"):
        layer = _linear(quant_config, f"{root}.layers.0.{name}")
        assert isinstance(layer.quant_method, UnquantizedLinearMethod)
        assert layer.weight.dtype == torch.bfloat16
    for name in ("mtp.fc_embedding", "mtp.fc_hidden"):
        assert isinstance(
            _linear(quant_config, name).quant_method, UnquantizedLinearMethod
        )


def test_thead_fp8_fusion_rejects_mixed_component_precision() -> None:
    config = _thead_mixed_config()
    config["fp8_channelwise_layers"].remove(
        "model.language_model.layers.0.linear_attn.in_proj_z"
    )
    with pytest.raises(ValueError, match="different quantization schemes"):
        _linear(
            Mxfp4Config.from_config(config), "model.layers.0.linear_attn.in_proj_qkvz"
        )


@pytest.mark.parametrize("flat_scale", [False, True])
def test_thead_checkpoint_stream_loads_fp8_scales_and_preserves_other_weights(
    flat_scale: bool,
) -> None:
    config = Mxfp4Config.from_config(_thead_mixed_config())
    prefix = "model.language_model.layers.0.linear_attn.out_proj"
    fp8 = (
        torch.arange(384 * 256).remainder(16).reshape(384, 256).to(torch.float8_e4m3fn)
    )
    scales = torch.arange(1, 385, dtype=torch.float32).reshape(-1, 1) / 128
    packed = torch.full((128, 128), 0x22, dtype=torch.uint8)
    e8m0 = torch.full((128, 8), 127, dtype=torch.uint8)
    bf16 = torch.ones((2, 256), dtype=torch.bfloat16)
    stream = [
        (f"{prefix}.weight", fp8),
        (f"{prefix}.weight_scale", scales.flatten() if flat_scale else scales),
        ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", packed),
        ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", e8m0),
        ("mtp.fc_embedding.weight", bf16),
    ]
    loaded = dict(
        preprocess_mxfp4_checkpoint_weights(
            stream, config, dequantize_mxfp4_module=lambda module: False
        )
    )
    layer = _linear(config, "model.layers.0.linear_attn.out_proj")
    layer.weight.weight_loader(layer.weight, loaded[f"{prefix}.weight"])
    layer.weight_scale.weight_loader(
        layer.weight_scale, loaded[f"{prefix}.weight_scale"]
    )
    layer.quant_method.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.weight.float(), fp8.t().float(), rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale, scales, rtol=0, atol=0)
    for name, tensor in stream[2:]:
        assert loaded[name] is tensor


# GLM-5.3 names its modules "model.layers.N"; GLM-5.3-Flash nests them under
# "model.language_model" while the runtime builds "model.layers.N".
@pytest.mark.parametrize("root", ["model", "model.language_model"])
def test_block_fp8_overrides_build_block_fp8_linears(monkeypatch, root: str) -> None:
    attn = f"{root}.layers.3.self_attn"
    quant_config = _fp8_block_override_config(
        monkeypatch,
        [f"{attn}.o_proj", f"{attn}.q_a_proj", f"{attn}.kv_a_proj_with_mqa"],
    )

    assert quant_config.fp8_config is None
    assert isinstance(quant_config.fp8_block_config, Fp8Config)
    assert quant_config.weight_block_size == [128, 128]
    route = quant_config.fp8_override_route
    assert route("model.layers.3.self_attn.o_proj") == "block"
    # A fused module follows its checkpoint components.
    assert route("model.layers.3.self_attn.fused_qkv_a_proj_with_mqa") == "block"
    assert route("model.layers.3.self_attn.q_b_proj") is None
    assert route("model.layers.4.self_attn.o_proj") is None

    block_fp8 = _linear(quant_config, "model.layers.3.self_attn.o_proj")
    assert isinstance(block_fp8.quant_method, Fp8LinearMethod)
    assert block_fp8.weight.dtype == torch.float8_e4m3fn
    # One FP32 scale per 128x128 block of the [384, 256] weight.
    assert block_fp8.weight_scale_inv.shape == (3, 2)
    mxfp4 = _linear(quant_config, "model.layers.4.self_attn.o_proj")
    assert isinstance(mxfp4.quant_method, Mxfp4LinearMethod)


def test_fused_module_rejects_partial_block_fp8_components(monkeypatch) -> None:
    quant_config = _fp8_block_override_config(
        monkeypatch, ["model.layers.3.self_attn.q_a_proj"]
    )

    with pytest.raises(ValueError, match="mix block FP8 with another scheme"):
        quant_config.fp8_override_route(
            "model.layers.3.self_attn.fused_qkv_a_proj_with_mqa"
        )


@pytest.mark.parametrize(
    "module, error",
    [
        ("*self_attn*", "must name each module exactly"),
        ("model.layers.0.self_attn.f_b_proj", "consumed as a raw BF16 weight"),
    ],
)
def test_rejects_block_fp8_overrides_it_cannot_place(
    monkeypatch, module: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        _fp8_block_override_config(monkeypatch, [module])


def test_block_fp8_routed_experts_select_the_block_fp8_moe_config(monkeypatch) -> None:
    experts = "model.language_model.layers.5.mlp.experts"
    modules = [
        f"{experts}.{expert}.{projection}"
        for expert in range(2)
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]
    quant_config = _fp8_block_override_config(monkeypatch, modules)

    moe_config = quant_config.get_moe_quant_config("model.layers.5.mlp")
    assert moe_config is quant_config.fp8_block_config
    assert moe_config.moe_weight_dtype("model.layers.5.mlp") == "fp8"
    assert moe_config.weight_block_size == [128, 128]
    # Layers without overrides keep MXFP4 experts.
    other = quant_config.get_moe_quant_config("model.layers.4.mlp")
    assert other is quant_config
    assert other.moe_weight_dtype("model.layers.4.mlp") == "mxfp4"

    uneven = _fp8_block_override_config(monkeypatch, modules[:-1])
    with pytest.raises(ValueError, match="unevenly"):
        uneven.get_moe_quant_config("model.layers.5.mlp")


@pytest.mark.parametrize("suffix", ["", ".weight"])
def test_excluded_kda_projections_exclude_their_fused_projection(
    monkeypatch, suffix: str
) -> None:
    attn = "model.language_model.layers.0.self_attn"
    components = ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
    _mock_platform(monkeypatch, is_amd=True)

    def linear(excluded: list[str]) -> ReplicatedLinear:
        config = _amd_quark_mxfp4_config(
            _fp4_e8m0_per_group(is_dynamic=True),
            exclude=[f"{attn}.{component}{suffix}" for component in excluded],
        )
        return _linear(
            Mxfp4Config.from_config(config),
            "model.layers.0.self_attn.fused_qkvbfg_a_proj",
        )

    assert isinstance(linear(components).quant_method, UnquantizedLinearMethod)
    # One quantized component keeps the fused projection quantized.
    assert isinstance(linear(components[:-1]).quant_method, Mxfp4LinearMethod)


def test_preprocess_renames_only_block_fp8_scales(monkeypatch) -> None:
    block = "model.language_model.layers.3.self_attn.o_proj"
    quant_config = _fp8_block_override_config(monkeypatch, [block])
    codes = torch.zeros(384, 256).to(torch.float8_e4m3fn)
    block_scale = torch.rand(3, 2)
    mxfp4 = torch.zeros(384, 128, dtype=torch.uint8)
    e8m0 = torch.full((384, 8), 127, dtype=torch.uint8)
    stream = [
        (f"{block}.weight", codes),
        (f"{block}.weight_scale", block_scale),
        ("model.language_model.layers.3.mlp.down_proj.weight", mxfp4),
        ("model.language_model.layers.3.mlp.down_proj.weight_scale", e8m0),
    ]

    def preprocess(weights, dequantize_mxfp4: bool):
        return list(
            preprocess_mxfp4_checkpoint_weights(
                weights,
                quant_config,
                dequantize_mxfp4_module=lambda module: dequantize_mxfp4,
            )
        )

    renamed = preprocess(stream, False)

    # Quark's ``weight_scale`` of a block-FP8 module is the runtime's
    # ``weight_scale_inv``; the MXFP4 E8M0 scales keep their name.
    assert [name for name, _ in renamed] == [
        f"{block}.weight",
        f"{block}.weight_scale_inv",
        "model.language_model.layers.3.mlp.down_proj.weight",
        "model.language_model.layers.3.mlp.down_proj.weight_scale",
    ]
    assert all(out is tensor for (_, out), (_, tensor) in zip(renamed, stream))
    # The block scale loads into the linear layer under the runtime's name.
    layer = _linear(quant_config, "model.layers.3.self_attn.o_proj")
    layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, renamed[1][1])
    torch.testing.assert_close(layer.weight_scale_inv, block_scale, rtol=0, atol=0)

    # Block-FP8 modules stay FP8 where a model dequantizes its MXFP4 modules.
    kept = dict(preprocess(stream[:2], True))
    assert kept[f"{block}.weight"] is codes
    assert kept[f"{block}.weight_scale_inv"] is block_scale

    with pytest.raises(ValueError, match="2D float"):
        preprocess([(f"{block}.weight_scale", torch.rand(3))], False)
