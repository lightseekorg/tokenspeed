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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    qsa_compressed_field,
    qsa_raw_key_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
    prepare_cache_setup,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
)
from tokenspeed.runtime.layers.attention.registry import (
    _create_attn_config,
    _resolve_attn_side,
    _resolve_cache_family,
    _resolve_full_attn_backend_name,
)
from tokenspeed.runtime.model_loader.loader import _initialize_model
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models.registry import ModelRegistry
from tokenspeed.runtime.utils.hf_transformers_utils import get_config
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=8, suite="runtime-1gpu")


def _load_config(path, *, multimodal: bool, ple: bool, device: str):
    text_config = {
        "model_type": "qwen4_moe_text",
        "vocab_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "max_position_embeddings": 1024,
        "layer_types": ["linear_attention", "indexed_attention"],
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "hc_count": 2,
        "hc_lowrank": 8,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "ple_layer_ids": [1] if ple else [],
        "eos_token_id": 2,
    }
    if multimodal:
        config = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": text_config,
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_heads": 2,
                "num_position_embeddings": 16,
                "out_hidden_size": 64,
            },
        }
    else:
        config = {**text_config, "architectures": ["Qwen4MoeForCausalLM"]}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    args = ServerArgs(
        model=str(path),
        device=device,
        world_size=1,
        trust_remote_code=False,
        dtype="bfloat16",
        max_num_seqs=2,
        chunked_prefill_size=128,
        enforce_eager=True,
        disable_prefill_graph=True,
    )
    args.mapping.rank = 0
    return args, ModelConfig(
        model_path=args.model,
        trust_remote_code=args.trust_remote_code,
        model_override_args="{}",
        server_args=args,
        dtype=args.dtype,
    )


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
@pytest.mark.parametrize(
    ("flat_kv_env", "flat_kv"),
    [(None, True), ("0", False), ("1", True)],
    ids=["default", "legacy", "enabled"],
)
def test_qwen4_moe_routes_gdn_qsa_and_ple_cache(
    tmp_path, multimodal, monkeypatch, flat_kv_env, flat_kv
):
    # Load the server config with the opposite setting. The recipe should
    # use the value set below.
    monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "0" if flat_kv else "1")
    args, model_config = _load_config(
        tmp_path, multimodal=multimodal, ple=True, device="cpu"
    )
    if flat_kv_env is None:
        monkeypatch.delenv("TOKENSPEED_QWEN_FLAT_KV", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", flat_kv_env)
    attn_config = _create_attn_config(args, model_config)
    profile = _resolve_attn_side(model_config, requested_backend=args.attention_backend)
    softmax = attn_config.component(SoftmaxAttnConfig)
    linear = attn_config.component(LinearAttnConfig)
    assert linear is not None and linear.layer_ids == (0,)
    assert (
        _resolve_full_attn_backend_name(profile, softmax, profile.requested_backend)
        == "qsa"
    )
    setup = prepare_cache_setup(
        family=_resolve_cache_family(profile, attn_config),
        server_args=args,
        model_config=model_config,
        attn_config=attn_config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=8 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    assert setup.spec.layer_types == (LINEAR_ATTENTION, FULL_ATTENTION)
    plan = setup.spec.memory_plan
    assert (len(plan.planes) == 1) == flat_kv
    fields = {field.field_id for field in plan.fields}
    assert {
        qwen4_exp_ple_conv_field(0),
        qsa_compressed_field(1),
        qsa_raw_key_field(1),
    } <= fields


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_qwen4_moe_loads_exp_checkpoint_weight_layout(tmp_path, multimodal):
    _, model_config = _load_config(
        tmp_path, multimodal=multimodal, ple=False, device="cuda"
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        model = _initialize_model(model_config, LoadConfig())

    layer = "model.language_model.layers.1" if multimodal else "model.layers.1"
    # Use distinct values for the two routed experts and for each SwiGLU half.
    routed_gate = torch.stack(
        [torch.full((128, 64), value, dtype=torch.bfloat16) for value in (1, 2)]
    )
    routed_up = torch.stack(
        [torch.full((128, 64), value, dtype=torch.bfloat16) for value in (3, 4)]
    )
    routed_gate_up = torch.cat((routed_gate, routed_up), dim=1)
    shared_gate = torch.full((128, 64), 5, dtype=torch.bfloat16)
    shared_up = torch.full((128, 64), 6, dtype=torch.bfloat16)
    router = torch.arange(128, dtype=torch.bfloat16).reshape(2, 64)
    weights = [
        (f"{layer}.mlp.experts.gate_up_proj", routed_gate_up),
        (f"{layer}.mlp.shared_expert.gate_proj.weight", shared_gate),
        (f"{layer}.mlp.shared_expert.up_proj.weight", shared_up),
        (f"{layer}.mlp.gate.weight", router),
    ]
    prefix = "model.layers.1.mlp"
    expected = {
        f"{prefix}.experts.w13_weight": routed_gate_up,
        f"{prefix}.shared_expert.gate_up_proj.weight": torch.cat(
            (shared_gate, shared_up)
        ),
        f"{prefix}.gate.weight": router,
    }
    if multimodal:
        vision_qkv = torch.full((192, 64), 7, dtype=torch.bfloat16)
        weights.append(("model.visual.blocks.0.attn.qkv.weight", vision_qkv))
        expected["visual.blocks.0.attn.qkv_proj.weight"] = vision_qkv

    assert model.load_weights(weights) == expected.keys()
    actual = dict(model.named_parameters())
    for name, value in expected.items():
        torch.testing.assert_close(actual[name].cpu(), value.to(actual[name].dtype))


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_qwen4_moe_mtp_draft_uses_qwen4_exp_nextn(tmp_path, multimodal):
    _load_config(tmp_path, multimodal=multimodal, ple=True, device="cpu")

    draft = get_config(
        str(tmp_path),
        trust_remote_code=False,
        is_draft_worker=True,
        speculative_algorithm="MTP",
    )

    assert draft.architectures == ["Qwen4ExpForCausalLMNextN"]
    text_config = draft.text_config if multimodal else draft
    assert text_config.num_hidden_layers == 1
    assert text_config.layer_types == ["full_attention"]
    assert text_config.ple_layer_ids == []
    model_class, _ = ModelRegistry.resolve_model_cls(draft.architectures)
    assert model_class.__name__ == "Qwen4ExpForCausalLMNextN"


@pytest.mark.parametrize(
    "architecture", ["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"]
)
def test_qwen4_moe_architectures_resolve_model_classes(architecture):
    model_class, resolved = ModelRegistry.resolve_model_cls([architecture])

    assert resolved == architecture
    assert model_class.__name__ == architecture
