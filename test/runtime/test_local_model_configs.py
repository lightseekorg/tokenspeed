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

"""Behavior of in-tree model configurations replacing specific Transformers classes."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs import KimiK2Config, KimiK25Config
from tokenspeed.runtime.configs.deepseek_v3_config import DeepseekV3Config
from tokenspeed.runtime.configs.minimax_m3_config import (
    MiniMaxM3VLTextConfig,
)
from tokenspeed.runtime.configs.nemotron_h_config import NemotronHConfig


def test_deepseek_v3_config_defaults_and_attribute_aliases():
    config = DeepseekV3Config()
    assert config.qk_head_dim == 192
    assert config.head_dim == 64
    assert config.num_key_value_heads == 128
    assert config.n_routed_experts == 256
    assert config.rope_parameters == {"rope_theta": 10000.0, "rope_type": "default"}

    custom = DeepseekV3Config(num_local_experts=8, num_mtp_layers=3)
    assert custom.n_routed_experts == 8
    assert custom.num_local_experts == 8
    assert custom.num_nextn_predict_layers == 3
    assert custom.num_mtp_layers == 3


def test_kimi_configs_use_local_deepseek_v3_text_config():
    k2 = KimiK2Config()
    assert isinstance(k2, DeepseekV3Config)
    assert k2.model_type == "kimi_k2"
    assert k2.head_dim == 64

    k25 = KimiK25Config()
    assert isinstance(k25.text_config, DeepseekV3Config)
    assert k25.hidden_size == 7168
    assert k25.vocab_size == 129280

    nested = KimiK25Config(
        text_config={
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        }
    )
    assert isinstance(nested.text_config, DeepseekV3Config)
    assert nested.hidden_size == 128


def test_nemotron_config_accepts_legacy_and_current_layer_names(tmp_path):
    legacy = NemotronHConfig(hybrid_override_pattern="M*E")
    assert legacy.block_types == ["mamba", "attention", "moe"]
    assert legacy.layer_types == ["mamba", "attention", "moe"]
    assert legacy.hybrid_override_pattern == "M*E"
    assert legacy.num_hidden_layers == 3

    current = NemotronHConfig(
        layers_block_type=["linear_attention", "full_attention", "mlp"],
        layer_types=["mamba"],
    )
    assert current.block_types == ["mamba", "attention", "mlp"]
    assert current.layer_types == ["linear_attention", "full_attention", "mlp"]
    assert "layer_types" not in current.__dict__
    assert current.cache_layer_ids == [0, 1, None]

    current.save_pretrained(tmp_path)

    current.update({"layer_types": ["attention", "mlp"]})
    assert current.layers_block_type == ["attention", "mlp"]
    assert current.block_types == ["attention", "mlp"]
    assert current.num_hidden_layers == 2
    assert current.cache_layer_ids == [0, None]


def test_nemotron_config_rejects_invalid_layer_types():
    with pytest.raises(ValueError, match="invalid types"):
        NemotronHConfig(layers_block_type=["mamba", "bogus"])

    with pytest.raises(ValueError, match="invalid types"):
        NemotronHConfig(
            num_nextn_predict_layers=1,
            mtp_layers_block_type=["attention", "bogus"],
        )

    with pytest.raises(ValueError, match="must be a list"):
        NemotronHConfig(layers_block_type="M*")

    with pytest.raises(ValueError, match="must be a list"):
        NemotronHConfig(
            num_nextn_predict_layers=1,
            mtp_layers_block_type="*E",
        )


def test_minimax_text_config_maps_legacy_sparse_fields():
    config = MiniMaxM3VLTextConfig(
        num_hidden_layers=3,
        sparse_attention_config={
            "sparse_num_index_heads": 8,
            "sparse_index_dim": 64,
            "sparse_attention_freq": [1, 0, 1],
        },
        moe_layer_freq=[0, 1, 0],
    )
    assert config.hidden_act == "silu"
    assert config.index_n_heads == 8
    assert config.index_head_dim == 64
    assert config.layer_types[1] == "full_attention"
    assert config.layer_types[0] in ("minimax_m3_sparse", "indexed_attention")
    assert config.layer_types[2] in ("minimax_m3_sparse", "indexed_attention")
    assert config.mlp_layer_types == ["dense", "sparse", "dense"]
    assert config.rope_parameters["rope_theta"] == 5000000.0
