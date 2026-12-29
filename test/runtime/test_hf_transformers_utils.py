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

import json
import os
import sys
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from tokenspeed.runtime.configs.qwen4_exp_config import (
    Qwen4ExpTextConfig,
    ple_offload_enabled,
    qwen4_moe_runtime_config,
)
from tokenspeed.runtime.utils.hf_transformers_utils import (
    get_config,
    get_hf_text_config,
    reconcile_special_tokens,
)
from tokenspeed.runtime.utils.server_args import prepare_server_args

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.parametrize("metadata", ["missing", "null", "fp8"])
def test_optional_quantization_metadata_on_wrapped_text_config(metadata):
    quant = {"quant_method": "fp8", "ignore": ["language_model.lm_head"]}
    fields = (
        {}
        if metadata == "missing"
        else {"quantization_config": quant if metadata == "fp8" else None}
    )
    config = PretrainedConfig(
        architectures=["Qwen2ForCausalLM"],
        text_config=PretrainedConfig(num_attention_heads=2),
        **fields,
    )
    text = get_hf_text_config(config)
    assert text.to_dict().get("quantization_config") == (
        {"quant_method": "fp8", "ignore": ["lm_head"]} if metadata == "fp8" else None
    )


@pytest.mark.parametrize("text_quant", [None, {"quant_method": "awq"}])
def test_outer_quantization_only_fills_missing_text_policy(text_quant):
    text = PretrainedConfig(num_attention_heads=2, quantization_config=text_quant)
    wrapper = PretrainedConfig(
        architectures=["Qwen2ForCausalLM"],
        text_config=text,
        quantization_config={"quant_method": "fp8"},
    )
    resolved = get_hf_text_config(wrapper)
    assert resolved.quantization_config == (
        {"quant_method": "fp8"} if text_quant is None else text_quant
    )


def test_qwen4_moe_text_config_defaults_and_layer_override(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe_text",
                "architectures": ["Qwen4MoeForCausalLM"],
                "num_hidden_layers": 4,
            }
        )
    )
    config = get_config(str(tmp_path), trust_remote_code=False)

    assert config.model_type == "qwen4_moe_text"
    assert config.architectures == ["Qwen4MoeForCausalLM"]
    assert config.num_experts == 512
    assert config.num_experts_per_tok == 10
    assert config.rope_parameters["partial_rotary_factor"] == 1.0
    assert config.seed == 1234
    assert config.split_ngram_parts == 512
    assert config.indexer_n_heads is None
    assert config.full_attention_layer_ids == [3]
    assert config.linear_layer_ids == [0, 1, 2]

    override = get_config(
        str(tmp_path),
        trust_remote_code=False,
        model_override_args={
            "layer_types": ["indexed_attention", "linear_attention"] * 2
        },
    )
    assert override.layer_types == ["full_attention", "linear_attention"] * 2
    assert override.full_attention_layer_ids == [0, 2]


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_qwen4_moe_loads_config_by_architecture(tmp_path, multimodal):
    text = {
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
        "ple_layer_ids": [3, 1, 3],
        "seed": 42,
        "eos_token_id": 2,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    if multimodal:
        architecture = "Qwen4MoeForConditionalGeneration"
        raw = {
            "text_config": text,
            "vision_config": {"model_type": "qwen4_moe", "depth": 2, "num_heads": 4},
            "split_ngram_parts": 8,
        }
    else:
        architecture = "Qwen4MoeForCausalLM"
        raw = text
    raw["architectures"] = [architecture]
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    config = get_config(str(tmp_path), trust_remote_code=False)

    assert config.architectures == [architecture]
    text_config = get_hf_text_config(config)
    assert text_config.model_type == "qwen4_moe_text"
    assert text_config.rope_parameters == text["rope_parameters"]
    assert text_config.ple_layer_ids == [1, 3]
    assert text_config.short_conv_layer_ids == [0, 2]
    assert text_config.seed == 42
    assert text_config.full_attention_layer_ids == [3]
    if multimodal:
        assert config.model_type == "qwen4_moe"
        assert config.image_token_id == 248056
        assert config.vision_config.model_type == "qwen4_moe_vision"
        assert config.vision_config.num_hidden_layers == 2
        assert config.vision_config.num_attention_heads == 4
        assert config.vision_config.rope_parameters["rope_type"] == "axial"
        assert text_config.split_ngram_parts == 8
    else:
        assert config is text_config

    draft = get_config(
        str(tmp_path),
        trust_remote_code=False,
        is_draft_worker=True,
        speculative_algorithm="MTP",
    )
    assert draft.architectures == ["Qwen4ExpForCausalLMNextN"]
    draft_text = get_hf_text_config(draft)
    assert draft_text.num_hidden_layers == 1
    assert draft_text.layer_types == ["full_attention"]
    assert draft_text.ple_layer_ids == []


def test_qwen4_moe_loads_legacy_rope_scaling(tmp_path):
    raw = {
        "model_type": "qwen4_moe_text",
        "architectures": ["Qwen4MoeForCausalLM"],
        "rope_scaling": {"type": "linear", "factor": 4.0},
        "rope_theta": 1_000_000.0,
        "partial_rotary_factor": 0.5,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    config = get_config(str(tmp_path), trust_remote_code=False)

    assert config.rope_parameters["rope_type"] == "linear"
    assert config.rope_parameters["factor"] == 4.0
    assert config.rope_parameters["rope_theta"] == 1_000_000.0
    assert config.rope_parameters["partial_rotary_factor"] == 0.5


def test_qwen4_moe_respects_trusted_auto_config(tmp_path):
    raw = {
        "model_type": "qwen4_moe_text",
        "architectures": ["Qwen4MoeForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_fixture.CustomConfig"},
        "num_hidden_layers": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "configuration_fixture.py").write_text(
        "from transformers import PretrainedConfig\n"
        "\n"
        "class CustomConfig(PretrainedConfig):\n"
        "    model_type = 'qwen4_moe_text'\n"
        "\n"
        "    def __init__(self, num_hidden_layers=4, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.num_hidden_layers = num_hidden_layers * 2\n",
        encoding="utf-8",
    )

    local = get_config(str(tmp_path), trust_remote_code=False)
    trusted = get_config(str(tmp_path), trust_remote_code=True)

    assert local.full_attention_layer_ids == [3]
    assert trusted.full_attention_layer_ids == [3, 7]


@pytest.mark.parametrize("nested_split", [None, 4])
def test_qwen4_moe_runtime_config_preserves_hf_values(nested_split):
    class ParsedQwen4MoeConfig(PretrainedConfig):
        model_type = "qwen4_moe"

    parsed = ParsedQwen4MoeConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config={
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "ple_layer_ids": [1],
            "split_ngram_parts": 512 if nested_split is None else nested_split,
        },
        vision_config={"model_type": "qwen4_exp", "out_hidden_size": 2048},
        quantization_config={"quant_method": "fp8"},
    )
    raw = {"split_ngram_parts": 2, "text_config": {"ple_offload_embedding": False}}
    if nested_split is not None:
        raw["text_config"]["split_ngram_parts"] = nested_split
    config = qwen4_moe_runtime_config(parsed, raw)

    assert config.model_type == "qwen4_moe"
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert config.text_config.model_type == "qwen4_moe_text"
    assert config.text_config.num_experts == 32
    assert config.text_config.num_experts_per_tok == 4
    assert config.text_config.full_attention_layer_ids == [1]
    assert config.text_config.short_conv_layer_ids == [0]
    assert config.text_config.ple_offload_embedding is False
    assert config.text_config.split_ngram_parts == (nested_split or 2)
    assert config.vision_config.out_hidden_size == 2048
    assert config.vision_config.model_type == "qwen4_moe_vision"
    assert config.vision_config.deepstack_visual_indexes == []
    assert config.quantization_config == {"quant_method": "fp8"}


@pytest.mark.parametrize(
    "checkpoint, hf_overrides, expected",
    [
        (True, None, True),
        (False, None, False),
        (True, '{"ple_offload_embedding": false}', False),
        (False, '{"ple_offload_embedding": true}', True),
        # null overrides nothing, as for the ranks.
        (True, "null", True),
        # Only a model with PLE tables offloads them.
        ("llama", '{"ple_offload_embedding": true}', False),
    ],
    ids=[
        "checkpoint-on",
        "checkpoint-off",
        "override-off",
        "override-on",
        "null-overrides",
        "no-ple-model",
    ],
)
def test_ple_offload_enabled_reads_the_checkpoint_with_its_overrides(
    tmp_path, checkpoint, hf_overrides, expected
):
    # The ROCm launcher reads it to choose how to pin Host memory; the ranks
    # offload the PLE tables from the same resolved config.
    if checkpoint == "llama":
        from transformers import LlamaConfig

        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    else:
        Qwen4ExpTextConfig(
            architectures=["Qwen4ExpForCausalLM"],
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            ple_layer_ids=[2],
            hc_count=2,
            num_experts=None,
            ple_offload_embedding=checkpoint,
        ).save_pretrained(tmp_path)
    argv = ["--model", str(tmp_path)]
    if hf_overrides is not None:
        argv += ["--hf-overrides", hf_overrides]
    assert ple_offload_enabled(prepare_server_args(argv)) is expected


def test_reconcile_registers_missing_specials_without_replacing_tokens():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<existing>"]})
    tokenizer.backend_tokenizer.add_special_tokens(["<missing>"])
    existing = tokenizer.convert_tokens_to_ids("<existing>")
    missing = tokenizer.convert_tokens_to_ids("<missing>")
    before = tokenizer.get_vocab()
    assert missing not in tokenizer.all_special_ids

    reconcile_special_tokens(tokenizer)
    reconcile_special_tokens(tokenizer)

    assert {existing, missing} <= set(tokenizer.all_special_ids)
    assert tokenizer.get_vocab() == before
    assert tokenizer.decode([existing, 1, missing], skip_special_tokens=True) == "hello"


@pytest.mark.parametrize(
    "added_vocab,stop_ids",
    [
        (
            {"<|eom_id|>": 128_009, "<|eom|>": 200_007, "<|eot|>": 200_008},
            {128_009, 200_008},
        ),
        ({"<|eom|>": 200_007}, None),
    ],
)
def test_reconcile_special_tokens_stops_on_eot_but_not_eom(
    added_vocab, stop_ids
) -> None:
    """<|eom|> ends a channel, not the turn, so only turn-final markers stop."""
    tokenizer = SimpleNamespace(
        added_tokens_decoder=None,
        additional_stop_token_ids=None,
        get_added_vocab=lambda: added_vocab,
    )
    reconcile_special_tokens(tokenizer)
    assert tokenizer.additional_stop_token_ids == stop_ids


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
