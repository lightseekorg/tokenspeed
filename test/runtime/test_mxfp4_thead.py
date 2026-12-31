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

"""Precision routing and fused projection loading for T-HEAD MXFP4 checkpoints."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_mxfp4_config import _linear

import pytest
import torch

from tokenspeed.runtime.layers.moe.expert import moe_expert_weight_dtype
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config

register_cuda_ci(est_time=5, suite="runtime-1gpu")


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
    config = Mxfp4Config.from_config(_thead_mixed_config(mtp_experts))
    assert config.moe_activation() == ("mxfp4", "ceil")
    assert moe_expert_weight_dtype(config, f"{root}.layers.0.mlp") == "mxfp4"
    assert moe_expert_weight_dtype(config, "mtp.layers.0.mlp") == "unquant"
    for name in (
        "self_attn.qkv_proj",
        "mlp.shared_expert.gate_up_proj",
        "mlp.shared_expert.down_proj",
    ):
        layer = _linear(config, f"{root}.layers.0.{name}")
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight_scale.shape == (384, 1)
        assert layer.weight_scale.dtype == torch.float32
    for name in (f"{root}.layers.0.mlp.gate", "mtp.fc_embedding", "mtp.fc_hidden"):
        assert _linear(config, name).weight.dtype == torch.bfloat16


def test_thead_fp8_fusion_rejects_mixed_component_precision() -> None:
    config = _thead_mixed_config()
    config["fp8_channelwise_layers"].remove(
        "model.language_model.layers.0.linear_attn.in_proj_z"
    )
    with pytest.raises(ValueError, match="different quantization schemes"):
        _linear(
            Mxfp4Config.from_config(config), "model.layers.0.linear_attn.in_proj_qkvz"
        )


def test_thead_checkpoint_loads_split_and_fused_gdn_layers() -> None:
    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from tokenspeed.runtime.models.qwen4_exp import load_qwen4_exp_weights

    config = Qwen4ExpTextConfig(
        hidden_size=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    config.dtype = torch.bfloat16
    spec = _thead_mixed_config()
    spec["ignore"].extend(
        f"model.layers.1.linear_attn.{name}"
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
    )
    quant = Mxfp4Config.from_config(spec)
    mapping = Mapping(rank=0, world_size=1)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    with set_default_torch_dtype(config.dtype):
        for i in range(2):
            layer = torch.nn.Module()
            layer.linear_attn = Qwen3_5GatedDeltaNet(
                config,
                mapping,
                i,
                quant_config=quant,
                enable_fp8_attn_proj=False,
                prefix=f"model.layers.{i}.linear_attn",
            )
            model.model.layers.append(layer)
    gdn = model.model.layers[0].linear_attn
    assert gdn.out_proj.weight.dtype == torch.float8_e4m3fn
    prefix = "model.language_model.layers.0.linear_attn"
    codes = torch.arange(768 * 64).remainder(13).view(768, 64).to(torch.float8_e4m3fn)
    scales = torch.arange(1, 769, dtype=torch.float32).reshape(-1, 1) / 128
    gates = torch.arange(4, dtype=config.dtype)[:, None].expand(4, 64)
    # Exercise flat and column scales in the same fused projection.
    stream = [
        (f"{prefix}.in_proj_qkv.weight", codes[:512]),
        (f"{prefix}.in_proj_qkv.weight_scale", scales[:512, 0]),
        (f"{prefix}.in_proj_z.weight", codes[512:]),
        (f"{prefix}.in_proj_z.weight_scale", scales[512:]),
        (f"{prefix}.in_proj_b.weight", gates[:2]),
        (f"{prefix}.in_proj_a.weight", gates[2:]),
    ]
    fused = torch.arange(772 * 64).remainder(17).view(772, 64).to(config.dtype)
    for name, weight in zip(("qkv", "z", "b", "a"), fused.split([512, 256, 2, 2])):
        stream.append((f"model.layers.1.linear_attn.in_proj_{name}.weight", weight))

    load_qwen4_exp_weights(
        model, config, mapping, stream, quant_config=quant, include_visual=False
    )
    torch.testing.assert_close(
        model.model.layers[1].linear_attn.in_proj_qkvzba.weight, fused
    )
    torch.testing.assert_close(gdn.in_proj_ba.weight, gates)
    proj = gdn.in_proj_qkvz
    proj.quant_method.process_weights_after_loading(proj)
    assert proj.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(proj.weight.float(), codes.t().float(), rtol=0, atol=0)
    torch.testing.assert_close(proj.weight_scale, scales, rtol=0, atol=0)
