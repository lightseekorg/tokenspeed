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

"""Regression tests for ModelOpt NVFP4 VLM exclude_modules prefix normalization."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.layers.quantization.nvfp4 import Nvfp4Config
from tokenspeed.runtime.layers.quantization.utils import should_exclude_quant_module

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def test_nvfp4_from_config_normalizes_vlm_language_model_ignore_prefixes() -> None:
    """Flat config.json ignore entries with VLM prefixes match model.* layers."""
    cfg = Nvfp4Config.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "ignore": [
                "lm_head",
                "model.language_model.embed_tokens",
                "model.language_model.layers.0.self_attn*",
                "model.language_model.layers.3.mlp.gate",
                "model.language_model.layers.3.mlp.shared_experts*",
                "model.language_model.layers.45*",
                "language_model.layers.1.self_attn.o_proj.weight",
            ],
        }
    )

    for excluded in (
        "lm_head",
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "model.layers.0.self_attn.fused_qkvbfg_a_proj",
        "model.language_model.layers.0.self_attn.fused_qkvbfg_a_proj",
        "model.layers.3.mlp.gate",
        "model.layers.3.mlp.shared_experts.gate_up_proj",
        "model.layers.3.mlp.shared_experts.down_proj",
        "model.layers.45.mlp.experts",
        "layers.1.self_attn.o_proj",
    ):
        assert should_exclude_quant_module(excluded, cfg.exclude_modules), excluded

    for quantized in (
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.3.mlp.experts",
    ):
        assert not should_exclude_quant_module(
            quantized, cfg.exclude_modules
        ), quantized


def test_nvfp4_from_config_nested_hf_quant_config_normalizes_prefixes() -> None:
    """Nested hf_quant_config.json also normalizes model.language_model.*."""
    cfg = Nvfp4Config.from_config(
        {
            "quantization": {
                "quant_algo": "NVFP4",
                "exclude_modules": ["model.language_model.layers.0.self_attn*"],
            }
        }
    )
    assert should_exclude_quant_module(
        "model.layers.0.self_attn.o_proj", cfg.exclude_modules
    )
    assert should_exclude_quant_module(
        "model.language_model.layers.0.self_attn.o_proj", cfg.exclude_modules
    )
