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

"""``--decode-monokernel`` at launch: a model without decode monokernels fails
startup instead of serving without them, and a model with them reads the
switch from its config; GLM-5.3-Flash's launches also learn from it how many
tokens a request each decode step carries. CPU only."""

from __future__ import annotations

import inspect
import json
import os
import sys
from types import SimpleNamespace

import pytest

# The CI runner executes each registered test file as a standalone script.
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from test.runtime.models.conftest import model_config, server_args  # noqa: E402

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.utils import server_args as server_args_module  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def test_the_switch_fails_a_model_without_monokernels(checkpoints) -> None:
    with pytest.raises(ValueError, match="no decode monokernel for.*Qwen3ForCausalLM"):
        server_args(checkpoints["other"], decode_monokernel=True)


def test_without_the_switch_the_model_launches(checkpoints) -> None:
    assert not server_args(checkpoints["other"]).decode_monokernel


def test_a_stuck_record_dir_without_the_switch_fails(checkpoints) -> None:
    """Only the monokernel launches write stuck-poll records: the directory
    without the switch is refused, not silently ignored."""
    if server_args_module._filesystem_type("/dev/shm") != "tmpfs":
        pytest.skip("no tmpfs at /dev/shm here")
    with pytest.raises(ValueError, match="needs --decode-monokernel"):
        server_args(checkpoints["other"], monokernel_stuck_record_dir="/dev/shm/x")


def test_a_stuck_record_dir_off_tmpfs_fails(checkpoints) -> None:
    """The record file is GPU-registered host memory: on a disk filesystem
    its dirty-page writeback stalls decode every few seconds, so only tmpfs
    is accepted."""
    disk_dir = os.path.dirname(os.path.abspath(__file__))
    if server_args_module._filesystem_type(disk_dir) == "tmpfs":
        pytest.skip("the test tree itself is on tmpfs here")
    with pytest.raises(ValueError, match="must be on tmpfs"):
        server_args(checkpoints["other"], monokernel_stuck_record_dir=disk_dir)


@pytest.mark.parametrize("switch", [False, True])
def test_the_switch_reaches_the_model_config(tmp_path, switch) -> None:
    """A Qwen4-Exp model builds its monokernel layers when its text config
    says so: ModelConfig sets it from the switch."""
    config = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4_exp_text",
        "vocab_size": 128,
        "hidden_size": 128,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 2048,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = server_args(tmp_path, decode_monokernel=switch)
    assert model_config(args).hf_text_config.decode_monokernel is switch


@pytest.mark.parametrize("switch", [False, True])
def test_the_switch_reaches_the_muse_spark_config(tmp_path, switch) -> None:
    """Muse Spark's config is its own text config (no nested text config
    object), and ModelConfig sets the switch on it."""
    layer_types = ["sliding_attention", "full_attention"]
    config = {
        "architectures": ["MuseSparkForConditionalGeneration"],
        "model_type": "muse_spark",
        "torch_dtype": "bfloat16",
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": len(layer_types),
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "residual_gate_temperature": 0.3,
            "sliding_window": 64,
            "layer_types": layer_types,
            "layer_rope_theta": [500000.0, 0.0],
            "mlp_layer_types": ["sparse", "sparse"],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "moe_hidden_size": 128,
            "moe_intermediate_size": 128,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "num_shared_experts": 0,
            "routed_scaling_factor": 1.0,
        },
        "vision_config": {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "layer_types": ["full_attention"],
            "layer_norm_eps": 1e-5,
            "merge_size": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
            "max_position_embeddings": 4,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
            "hidden_act": "gelu",
        },
        "audio_config": {},
        "image_token_id": 120,
        "video_token_id": 121,
        "audio_token_id": 122,
        "out_hidden_size": 128,
        "projector_hidden_size": 64,
        "projector_hidden_act": "gelu",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = server_args(tmp_path, decode_monokernel=switch)
    assert model_config(args).hf_text_config.decode_monokernel is switch


def _glm53_flash_checkpoint(path):
    """The ``config.json`` of a GLM-5.3-Flash checkpoint (the released
    geometry; ModelConfig reads no weights)."""
    config = {
        "architectures": ["Glm53FlashForConditionalGeneration"],
        "model_type": "glm53_flash",
        "torch_dtype": "bfloat16",
        "text_config": {"model_type": "glm53_flash_text"},
        "vision_config": {"model_type": "glm53_flash_vision"},
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_glm53_flash_plain_decode_launches_one_token_requests(tmp_path) -> None:
    """Without speculative decoding a GLM-5.3-Flash decode step carries one
    token a request, though ``--speculative-num-draft-tokens`` still holds a
    count: ModelConfig hands the launches 1, so a step of up to MAX_ROWS
    requests launches with every row its own request."""
    from tokenspeed.runtime.models.glm53_flash_monokernel import (
        MAX_ROWS,
        served_rows,
    )

    args = server_args(_glm53_flash_checkpoint(tmp_path), decode_monokernel=True)
    assert args.speculative_algorithm is None
    assert args.speculative_num_draft_tokens > 1
    tokens = model_config(args).hf_text_config.decode_tokens_per_request
    assert tokens == 1
    assert served_rows(tokens) == tuple(range(1, MAX_ROWS + 1))


def test_glm53_flash_verify_launches_take_the_draft_tokens(tmp_path) -> None:
    """With MTP a decode step is each request's verify of its draft tokens:
    the launches serve steps of whole verifies."""
    from tokenspeed.runtime.models.glm53_flash_monokernel import served_rows

    args = server_args(
        _glm53_flash_checkpoint(tmp_path),
        decode_monokernel=True,
        speculative_algorithm="MTP",
        draft_model_path_use_base=True,
        speculative_num_steps=5,
        speculative_num_draft_tokens=6,
        speculative_eagle_topk=1,
    )
    tokens = model_config(args).hf_text_config.decode_tokens_per_request
    assert tokens == 6
    assert served_rows(tokens) == (6, 12)


def _dsv41_default(monkeypatch, checkpoints, cdna4=True, dsv41=True, **changes):
    """The switch that resolve_decode_monokernel picks when neither flag is
    given, for a DeepSeek V4.1 checkpoint on gfx950 at TP4 (the layout its
    monokernel serves), with ``changes`` to the layout (Mapping arguments)
    or to the launch's fields. Only the platform is stubbed."""
    args = server_args(checkpoints["other"])
    layout = dict(world_size=4, attn_tp_size=4)
    mapping_args = set(inspect.signature(Mapping).parameters)
    layout.update({k: v for k, v in changes.items() if k in mapping_args})
    monkeypatch.setattr(
        server_args_module,
        "current_platform",
        lambda: SimpleNamespace(is_cdna4=cdna4),
    )
    args.mapping = Mapping(rank=0, **layout)
    args._dsv41_checkpoint = dsv41
    args.decode_monokernel = None
    for key, value in changes.items():
        if key not in mapping_args:
            setattr(args, key, value)
    args.resolve_decode_monokernel()
    return args.decode_monokernel


@pytest.mark.parametrize("tp", [2, 4])
def test_dsv41_default_is_on_for_a_served_layout(monkeypatch, checkpoints, tp):
    assert (
        _dsv41_default(monkeypatch, checkpoints, world_size=tp, attn_tp_size=tp) is True
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(cdna4=False),
        dict(dsv41=False),
        dict(world_size=8, attn_tp_size=8),
        dict(world_size=1, attn_tp_size=1),
        dict(moe_tp_size=2, moe_ep_size=2),
        dict(attn_tp_size=1, attn_dp_size=4),
        dict(world_size=8, pp_size=2),
        dict(nprocs_per_node=2),
        dict(emulate_rank_zero=True),
        dict(force_deterministic_rsag=True),
        dict(batch_invariant_collectives=True),
        dict(numerics="rl-bitwise"),
        dict(speculative_draft_moe_quantization="mxfp4"),
    ],
)
def test_dsv41_default_is_off_elsewhere(monkeypatch, checkpoints, changes):
    assert _dsv41_default(monkeypatch, checkpoints, **changes) is False


def test_dsv41_default_waits_for_the_architectures(monkeypatch, checkpoints):
    """A hub id the cache does not hold yet: engine setup resolves the
    switch after it downloads the config."""
    assert _dsv41_default(monkeypatch, checkpoints, dsv41=None) is None


@pytest.mark.parametrize("switch", [False, True])
def test_an_explicit_switch_decides(monkeypatch, checkpoints, switch):
    args = server_args(checkpoints["other"])
    monkeypatch.setattr(
        server_args_module, "current_platform", lambda: SimpleNamespace(is_cdna4=True)
    )
    args.mapping = Mapping(rank=0, world_size=4, attn_tp_size=4)
    args._dsv41_checkpoint = True
    args.decode_monokernel = switch
    args.resolve_decode_monokernel()
    assert args.decode_monokernel is switch
