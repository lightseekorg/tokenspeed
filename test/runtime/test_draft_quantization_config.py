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

"""Independent draft precision and shared-checkpoint MTP override ownership."""

import json
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.engine.rank_setup import load_model_config
from tokenspeed.runtime.utils.server_args import prepare_server_args

register_cuda_ci(est_time=5, suite="runtime-1gpu")

FP8_BLOCK = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}


def checkpoint(path, *, draft, metadata):
    path.mkdir()
    config = {
        "model_type": "qwen3" if draft else "llama",
        "architectures": ["DFlashDraftModel" if draft else "LlamaForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 256,
        "max_position_embeddings": 1024,
        "torch_dtype": "bfloat16",
        "block_size": 8,
        "dflash_config": {"target_layer_ids": [0]},
    }
    config.update(metadata)
    (path / "config.json").write_text(json.dumps(config))
    return path


@pytest.mark.parametrize("target_source", ["checkpoint", "override", "null-overrides"])
def test_independent_bf16_draft_does_not_inherit_target_quantization(
    tmp_path, target_source
):
    target_path = checkpoint(
        tmp_path / "target",
        draft=False,
        metadata=(
            {"quantization_config": FP8_BLOCK} if target_source != "override" else {}
        ),
    )
    draft_path = checkpoint(tmp_path / "draft", draft=True, metadata={})
    overrides = {"rms_norm_eps": 1e-5}
    if target_source == "override":
        overrides["quantization_config"] = FP8_BLOCK
    elif target_source == "null-overrides":
        overrides = None
    args = prepare_server_args(
        [
            "--model",
            str(target_path),
            "--quantization",
            "w8a16_fp8_block",
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft_path),
            "--hf-overrides",
            json.dumps(overrides),
        ]
    )
    original = args.hf_overrides
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, str(draft_path), draft_of=target)
    assert target.quantization == "w8a16_fp8_block"
    assert draft.quantization is None
    assert getattr(draft.hf_text_config, "quantization_config", None) is None
    assert draft.dtype == target.dtype == torch.bfloat16
    if overrides is not None:
        assert draft.hf_text_config.rms_norm_eps == 1e-5
        assert target.hf_text_config.rms_norm_eps == 1e-5
    assert args.hf_overrides == original
    assert (
        load_model_config(args, args.model, draft_of=None).quantization
        == target.quantization
    )


@pytest.mark.parametrize("target_override", [None, FP8_BLOCK])
def test_independent_draft_keeps_own_quantization_metadata(tmp_path, target_override):
    own_quantization = {"quant_method": "fp8", "activation_scheme": "static"}
    target_path = checkpoint(tmp_path / "target", draft=False, metadata={})
    draft_path = checkpoint(
        tmp_path / "draft",
        draft=True,
        metadata={"quantization_config": own_quantization},
    )
    args = prepare_server_args(
        [
            "--model",
            str(target_path),
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft_path),
            "--hf-overrides",
            json.dumps({"quantization_config": target_override}),
        ]
    )
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, str(draft_path), draft_of=target)
    assert draft.quantization == "fp8"
    assert draft.hf_text_config.quantization_config == own_quantization


def test_independent_draft_keeps_explicit_quantization(tmp_path):
    target_path = checkpoint(tmp_path / "target", draft=False, metadata={})
    draft_path = checkpoint(tmp_path / "draft", draft=True, metadata={})
    args = prepare_server_args(
        [
            "--model",
            str(target_path),
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft_path),
            "--speculative-draft-model-quantization",
            "fp8",
            "--hf-overrides",
            json.dumps({"quantization_config": FP8_BLOCK}),
        ]
    )
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, str(draft_path), draft_of=target)
    assert draft.quantization == "fp8"
    assert getattr(draft.hf_text_config, "quantization_config", None) is None


def test_shared_checkpoint_mtp_keeps_target_quantization_override(tmp_path):
    path = checkpoint(tmp_path / "target", draft=False, metadata={})
    args = prepare_server_args(
        [
            "--model",
            str(path),
            "--speculative-algorithm",
            "MTP",
            "--hf-overrides",
            json.dumps({"quantization_config": FP8_BLOCK}),
        ]
    )
    assert args.draft_model_path_use_base
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, args.speculative_draft_model_path, draft_of=target)
    assert draft.quantization == target.quantization == "fp8"
    assert (
        draft.hf_text_config.quantization_config
        == target.hf_text_config.quantization_config
    )
