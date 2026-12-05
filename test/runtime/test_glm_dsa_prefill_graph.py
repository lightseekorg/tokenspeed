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


"""GLM-MoE-DSA's padded prefill replay contract.

The target declares it (``GlmMoeDsaAttention._sparse_attention`` keeps every
DSA operation in one eager break that narrows a padded replay to its live
rows), so its DSA leaf admits prefill graphs on the aggregated and prefill
roles. Its MTP draft admits the target's prefill graphs only where the
drafter runs it eagerly in extend rounds: a checkpoint that carries the
draft's top-k across MTP steps, which Eagle never records.
"""

from __future__ import annotations

import json
from test.ci_system.ci_register import register_cuda_ci

import pytest

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_padded_prefill_replay,
)
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=5, suite="runtime-1gpu")

# GLM-5.3's geometry over four layers.
_GLM_CONFIG = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "model_type": "glm_moe_dsa",
    "dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 4,
    "first_k_dense_replace": 1,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 192,
    "q_lora_rank": 256,
    "kv_lora_rank": 512,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 2048,
    "index_topk_freq": 4,
    "index_skip_topk_offset": 3,
    "indexer_rope_interleave": True,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "max_position_embeddings": 4096,
    "num_nextn_predict_layers": 1,
    "rms_norm_eps": 1e-05,
    "rope_interleave": True,
    "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
}


def _model_config(path, config: dict, *, is_draft_worker: bool) -> ModelConfig:
    (path / "config.json").write_text(json.dumps(config))
    return ModelConfig(
        str(path),
        trust_remote_code=False,
        model_override_args="{}",
        dtype="bfloat16",
        is_draft_worker=is_draft_worker,
        server_args=ServerArgs(model=str(path)),
    )


@pytest.mark.parametrize("shares_mtp_topk", [True, False])
def test_glm_dsa_target_declares_the_contract_and_its_draft_follows_mtp_topk(
    tmp_path, shares_mtp_topk: bool
) -> None:
    config = {**_GLM_CONFIG, "index_share_for_mtp_iteration": shares_mtp_topk}
    target = _model_config(tmp_path, config, is_draft_worker=False)
    draft = _model_config(tmp_path, config, is_draft_worker=True)
    assert target.dsa_padded_prefill_replay is True
    assert target.dsa_draft_extend_eager is False
    # The draft replays no padded prefill graph of its own.
    assert draft.dsa_padded_prefill_replay is False
    assert draft.dsa_draft_extend_eager is shares_mtp_topk

    server_args = ServerArgs(model=str(tmp_path))
    assert server_args.disaggregation_mode == "null"
    assert DSAConfig._spec_kwargs(server_args, target, False)["padded_prefill_replay"]
    assert (
        DSAConfig._spec_kwargs(server_args, draft, True)["padded_prefill_replay"]
        is shares_mtp_topk
    )
    # --disable-prefill-graph turns both off.
    server_args.disable_prefill_graph = True
    assert not dsa_padded_prefill_replay(server_args, target, False)
    assert not dsa_padded_prefill_replay(server_args, draft, True)


@pytest.mark.parametrize(
    ("launch", "admitted"),
    [
        (
            {"disaggregation_mode": "prefill", "disaggregation_layerwise_interval": 0},
            True,
        ),
        (
            {"disaggregation_mode": "prefill", "disaggregation_layerwise_interval": 1},
            False,
        ),
        ({"disaggregation_mode": "decode"}, False),
        ({"disaggregation_mode": "null", "pipeline_parallel_size": 2}, False),
        # The breakable graphs' pool is no memory-saver region.
        ({"disaggregation_mode": "null", "enable_memory_saver": True}, False),
    ],
)
def test_glm_dsa_padded_replay_follows_the_role(
    tmp_path, launch: dict, admitted: bool
) -> None:
    config = {**_GLM_CONFIG, "index_share_for_mtp_iteration": True}
    target = _model_config(tmp_path, config, is_draft_worker=False)
    draft = _model_config(tmp_path, config, is_draft_worker=True)
    server_args = ServerArgs(model=str(tmp_path))
    for name, value in launch.items():
        setattr(server_args, name, value)
    assert dsa_padded_prefill_replay(server_args, target, False) is admitted
    assert dsa_padded_prefill_replay(server_args, draft, True) is admitted
