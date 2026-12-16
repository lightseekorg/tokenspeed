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

"""DFlash table sizing and the executor's raw-position bound."""

import functools
import json
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.models.dflash import (
    DFlashDraftModel,
    _draft_rope_cache_positions,
)

register_cuda_ci(est_time=5, suite="runtime-1gpu")

_YARN = {"original_max_position_embeddings": 8192, "factor": 128.0}


@pytest.mark.parametrize(
    ("scaling", "context", "width", "expected"),
    [
        ({"rope_type": "deepseek_yarn", **_YARN}, 512000, 8, 512032),
        ({"type": "deepseek_yarn", **_YARN}, 1048576, 8, 1048608),
        ({"rope_type": "deepseek_yarn", **_YARN, "factor": 120}, 1048576, 8, None),
        ({"rope_type": "deepseek_yarn", **_YARN}, 1048544, 8, None),
        ({"rope_type": "default", "type": "deepseek_yarn"}, 512000, 8, None),
        ({"rope_type": "yarn", **_YARN}, 512000, 8, 512032),
        ({"type": "yarn", **_YARN}, 1048576, 8, 1048608),
        ({"rope_type": "yarn", **_YARN, "factor": 120}, 1048576, 8, None),
        ({"rope_type": "yarn", **_YARN}, 1048544, 8, None),
        ({"rope_type": "default", "type": "yarn"}, 512000, 8, None),
        (None, 512000, 8, None),
        ({"type": "deepseek_yarn"}, None, 8, None),
        ({"type": "deepseek_yarn"}, 512000, None, None),
        ({"type": "yarn"}, None, 8, None),
        ({"type": "yarn"}, 512000, None, None),
    ],
)
def test_draft_rope_cache_positions(monkeypatch, scaling, context, width, expected):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "max_model_len", context)
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", width)
    assert _draft_rope_cache_positions(scaling) == expected


@pytest.mark.parametrize("rope_type", ["deepseek_yarn", "yarn"])
@pytest.mark.parametrize(
    ("target_positions", "draft_positions", "flags", "factor", "expected"),
    [
        (1048576, 1048576, [], 128.0, 1048608),
        (
            524288,
            1048576,
            ["--hf-overrides", '{"max_position_embeddings": 1048576}'],
            128.0,
            1048608,
        ),
        (524288, 1048576, [], 128.0, 524320),
        (1048576, 524288, ["--max-model-len", "524288"], 128.0, 524320),
        (1048576, 1048576, [], 120.0, "covers 983040 positions.*1048576 tokens"),
        (
            524288,
            983040,
            ["--hf-overrides", '{"max_position_embeddings": 1048576}'],
            120.0,
            "covers 983040 positions.*1048576 tokens",
        ),
        (1048576, 524288, [], 128.0, 1048608),
        (1048576, 524288, ["--max-model-len", "1048576"], 128.0, 1048608),
        (
            524288,
            524288,
            ["--hf-overrides", '{"max_position_embeddings": 1048576}'],
            128.0,
            1048608,
        ),
        (1048576, 524288, [], None, "covers 524288 positions.*1048576 tokens"),
    ],
    ids=[
        "checkpoint",
        "hf-override",
        "shorter-target",
        "service-cap",
        "short-yarn-table",
        "hf-override-short-yarn-table",
        "short-yarn-draft-declaration",
        "explicit-length-short-yarn-draft-declaration",
        "target-override-short-yarn-draft-declaration",
        "short-non-yarn-draft-declaration",
    ],
)
def test_yarn_table_uses_resolved_target_context(
    tmp_path,
    monkeypatch,
    rope_type,
    target_positions,
    draft_positions,
    flags,
    factor,
    expected,
):
    import tokenspeed.runtime.layers.rotary_embedding as rotary
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    # Keep the synthetic checkpoints small while exercising the 1M boundary.
    model_fields = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        vocab_size=128,
    )
    target_path = tmp_path / "target"
    target_path.mkdir()
    (target_path / "config.json").write_text(
        json.dumps(
            dict(
                model_fields,
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                max_position_embeddings=target_positions,
            )
        )
    )
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    (draft_path / "config.json").write_text(
        json.dumps(
            dict(
                model_fields,
                model_type="qwen3",
                architectures=["DFlashDraftModel"],
                max_position_embeddings=draft_positions,
                block_size=8,
                dflash_config={"target_layer_ids": [0]},
                rope_parameters=(
                    {"rope_theta": 10000.0, "rope_type": "default"}
                    if factor is None
                    else {
                        "rope_theta": 10000.0,
                        "rope_type": rope_type,
                        "original_max_position_embeddings": 8192,
                        "factor": factor,
                    }
                ),
            )
        )
    )
    args = prepare_server_args(
        [
            "--model",
            str(target_path),
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft_path),
            *flags,
        ]
    )
    args.mapping.rank = 0
    target = load_model_config(args, args.model, draft_of=None)

    monkeypatch.setattr(rotary, "_ROPE_DICT", {})
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            rotary,
            "DeepseekScalingRotaryEmbedding",
            functools.partial(rotary.DeepseekScalingRotaryEmbedding, device="cpu"),
        )
    monkeypatch.setitem(global_server_args_dict, "yarn_ramp_mask_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "yarn_frequency_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "max_model_len", args.max_model_len)

    def build_draft():
        draft = load_model_config(
            args, args.speculative_draft_model_path, draft_of=target
        )
        monkeypatch.setitem(
            global_server_args_dict,
            "speculative_num_draft_tokens",
            args.speculative_num_draft_tokens,
        )
        return DFlashDraftModel(draft.hf_config, args.mapping)

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            build_draft()
    else:
        assert build_draft().rope_positions == expected


def _draft(layers: int, rope_parameters: dict | None = None) -> DFlashDraftModel:
    config = PretrainedConfig(
        hidden_size=256,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=512,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        dflash_config={"target_layer_ids": [0], "block_size": 8},
    )
    if rope_parameters is not None:
        config.rope_parameters = rope_parameters
    return DFlashDraftModel(config, Mapping(rank=0, world_size=1, attn_tp_size=1))


def test_layerless_draft_reports_no_rope_table():
    from tokenspeed.runtime.execution.model_executor import RopeTableModel

    model = _draft(layers=0)
    assert isinstance(model, RopeTableModel)
    assert model.rope_positions is None


@pytest.mark.parametrize("service_limit", [4096, 1048576])
def test_dspark_default_rope_covers_speculation_at_context_limit(
    tmp_path, monkeypatch, service_limit
):
    from transformers import Qwen3Config

    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.models.dspark import DSparkDraftModel
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.server_args import ServerArgs, spec_rope_positions

    native_limit = 1048576
    checkpoint = Qwen3Config(
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=64,
        max_position_embeddings=native_limit,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        architectures=["Qwen3ForCausalLM"],
    )
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    checkpoint.save_pretrained(target_path)
    checkpoint.update(
        dict(
            architectures=["DSparkDraftModel"],
            block_size=8,
            markov_rank=4,
            dflash_config={"target_layer_ids": [0], "mask_token_id": 4},
        )
    )
    checkpoint.save_pretrained(draft_path)
    args = ServerArgs(
        model=str(target_path),
        speculative_algorithm="DSPARK",
        speculative_draft_model_path=str(draft_path),
        max_model_len=service_limit,
    )
    args.mapping.rank = 0
    target = load_model_config(args, str(target_path), draft_of=None)
    config = load_model_config(args, str(draft_path), draft_of=target)
    monkeypatch.setitem(
        global_server_args_dict,
        "speculative_num_draft_tokens",
        args.speculative_num_draft_tokens,
    )
    model = DSparkDraftModel(config.hf_config, args.mapping)
    table = model.layers[0].self_attn.rotary_emb.cos_sin_cache
    last = spec_rope_positions(service_limit, args.speculative_num_draft_tokens) - 1
    positions = torch.tensor([service_limit - 1, last])
    frequencies = 1.0 / (1e6 ** (torch.arange(0, 8, 2).float() / 8))
    angles = positions.float()[:, None] * frequencies
    torch.testing.assert_close(
        table.cpu()[positions], torch.cat([angles.cos(), angles.sin()], -1)
    )
    # A shorter service keeps the ordinary checkpoint table, which can be shared.
    assert table.size(0) == max(native_limit, last + 1)


@pytest.mark.parametrize("rope_type", ["deepseek_yarn", "yarn"])
@pytest.mark.parametrize(
    ("context", "rows"), [(32, 64), (128, 160), (129, 128), (None, 128)]
)
def test_draft_reports_its_yarn_table_to_the_executor(
    monkeypatch, caplog, rope_type, context, rows
):
    import tokenspeed.runtime.execution.model_executor as executor
    import tokenspeed.runtime.layers.rotary_embedding as rotary
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setattr(rotary, "_ROPE_DICT", {})
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            rotary,
            "DeepseekScalingRotaryEmbedding",
            functools.partial(rotary.DeepseekScalingRotaryEmbedding, device="cpu"),
        )
    monkeypatch.setitem(global_server_args_dict, "yarn_ramp_mask_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "yarn_frequency_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "max_model_len", context)
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", 8)
    model = _draft(
        layers=2,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": rope_type,
            "original_max_position_embeddings": 64,
            "factor": 2.0,
        },
    )
    assert isinstance(model, executor.RopeTableModel)
    for layer in model.layers:
        assert layer.self_attn.rotary_emb.cos_sin_cache.shape[0] == rows
    assert model.rope_positions == rows

    monkeypatch.setattr(executor.logger, "propagate", True)
    config = SimpleNamespace(hf_text_config=model.config, is_draft_worker=True)
    caplog.clear()
    with caplog.at_level("WARNING"):
        for physical in (rows - 1, rows):
            executor.warn_past_rope_table(model, config, 32, physical)
        assert caplog.text == ""
        executor.warn_past_rope_table(model, config, 32, rows + 1)
    assert f"{rows} positions of the draft model's rope tables" in caplog.text


def test_draft_reports_addressable_longrope_positions(monkeypatch):
    import tokenspeed.runtime.layers.rotary_embedding as rotary

    monkeypatch.setattr(rotary, "_ROPE_DICT", {})
    model = _draft(
        layers=1,
        rope_parameters={
            "rope_type": "longrope",
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 64,
            "short_factor": [1.0] * 64,
            "long_factor": [2.0] * 64,
        },
    )
    assert model.rope_positions == model.config.max_position_embeddings


def test_dflash2_mla_yarn_table_covers_speculative_tail(tmp_path, monkeypatch):
    import tokenspeed.runtime.layers.rotary_embedding as rotary
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.server_args import (
        prepare_server_args,
        spec_rope_positions,
    )

    target_positions = 1_048_576
    target_path = tmp_path / "target"
    target_path.mkdir()
    (target_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                intermediate_size=64,
                vocab_size=128,
                max_position_embeddings=target_positions,
            )
        )
    )
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    (draft_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="qwen3",
                architectures=["DFlash2DraftModel"],
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                q_lora_rank=16,
                kv_lora_rank=16,
                qk_nope_head_dim=8,
                qk_rope_head_dim=8,
                v_head_dim=8,
                vocab_size=128,
                rms_norm_eps=1e-6,
                max_position_embeddings=524_288,
                layer_types=["full_attention"],
                rope_parameters={
                    "rope_type": "yarn",
                    "rope_theta": 50_000.0,
                    "original_max_position_embeddings": 32_768,
                    "factor": 32.0,
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                },
                dflash_config={
                    "attention_mode": "mla",
                    "block_size": 8,
                    "conv_group_size": 8,
                    "conv_kernel_size": 2,
                    "selector_rank": 4,
                    "selector_top_k": 2,
                    "target_layer_ids": [0],
                },
            )
        )
    )

    args = prepare_server_args(
        [
            "--model",
            str(target_path),
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft_path),
        ]
    )
    args.mapping.rank = 0
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, args.speculative_draft_model_path, draft_of=target)

    monkeypatch.setattr(rotary, "_ROPE_DICT", {})
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            rotary,
            "DeepseekScalingRotaryEmbedding",
            functools.partial(rotary.DeepseekScalingRotaryEmbedding, device="cpu"),
        )
    monkeypatch.setitem(global_server_args_dict, "yarn_ramp_mask_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "yarn_frequency_device", "cpu")
    monkeypatch.setitem(global_server_args_dict, "max_model_len", args.max_model_len)
    monkeypatch.setitem(
        global_server_args_dict,
        "speculative_num_draft_tokens",
        args.speculative_num_draft_tokens,
    )

    model = DFlash2DraftModel(draft.hf_config, args.mapping)
    expected_rows = spec_rope_positions(
        target_positions, args.speculative_num_draft_tokens
    )
    rotary_emb = model.layers[0].self_attn.rotary_emb
    assert model.rope_positions == expected_rows
    assert rotary_emb.cos_sin_cache.shape[0] == expected_rows
    assert rotary_emb.max_position_embeddings == 32_768
    assert rotary_emb.scaling_factor == 32.0

    # Preserves original YaRN frequencies and extends cleanly through the last
    # speculative position (e.g. a width-8 block starting at 1,048,575).
    check_positions = torch.tensor(
        [0, 32_767, target_positions - 1, expected_rows - 1], dtype=torch.float32
    )
    inv_freq = rotary_emb._compute_inv_freq(32.0).cpu()
    freqs = torch.einsum("i,j->ij", check_positions, inv_freq)
    expected = torch.cat(
        [freqs.cos() * rotary_emb.mscale, freqs.sin() * rotary_emb.mscale], dim=-1
    ).to(rotary_emb.cos_sin_cache.dtype)
    torch.testing.assert_close(
        rotary_emb.cos_sin_cache.cpu()[check_positions.long()], expected
    )
