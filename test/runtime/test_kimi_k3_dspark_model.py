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

"""Config validation and weight-contract coverage for the K3 DSpark draft.

The weight manifest below is the real one from `Inferact/Kimi-K3-DSpark
<https://huggingface.co/Inferact/Kimi-K3-DSpark>`_ (68 tensors, 3.56B
parameters). Most tests check what needs no GPU: the config contract and the
exact set of checkpoint keys the loader must route, skip, or reject; the
context-write tests build a small draft on the GPU.
"""

from __future__ import annotations

import copy
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.configs.kimi_k3_dspark_config import (
    K3_DSPARK_SKIPPED_WEIGHT_PREFIXES,
    KimiK3DSparkConfig,
    k3_dspark_inactive_features,
    validate_k3_dspark_config,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.configs.base import block_draft_is_causal
from tokenspeed.runtime.layers.rotary_embedding import yarn_get_mscale
from tokenspeed.runtime.models import dflash as dflash_module
from tokenspeed.runtime.models import kimi_k3_dspark as dspark_model_module
from tokenspeed.runtime.models.kimi_k3_dspark import (
    K3DSparkDecoderLayer,
    K3DSparkModel,
)

# The published Inferact/Kimi-K3-DSpark config.json.
INFERACT_CONFIG = dict(
    hidden_size=7168,
    intermediate_size=14336,
    num_hidden_layers=5,
    num_attention_heads=64,
    num_key_value_heads=64,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    mla_use_nope=False,
    mla_use_output_gate=False,
    vocab_size=163840,
    draft_vocab_size=163840,
    rms_norm_eps=1e-5,
    max_position_embeddings=1048576,
    rope_theta=50000.0,
    rope_parameters={
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "rope_theta": 50000.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    },
    num_target_layers=5,
    target_hidden_size=7168,
    target_num_hidden_layers=93,
    target_layer_ids=[2, 23, 47, 71, 89],
    mask_token_id=163837,
    markov_rank=256,
    markov_head_type="vanilla",
    enable_confidence_head=True,
    confidence_head_with_markov=True,
)


def _per_layer_keys(layer: int) -> list[str]:
    return [
        f"layers.{layer}.input_layernorm.weight",
        f"layers.{layer}.post_attention_layernorm.weight",
        f"layers.{layer}.mlp.gate_proj.weight",
        f"layers.{layer}.mlp.up_proj.weight",
        f"layers.{layer}.mlp.down_proj.weight",
        f"layers.{layer}.self_attn.q_a_proj.weight",
        f"layers.{layer}.self_attn.q_a_layernorm.weight",
        f"layers.{layer}.self_attn.q_b_proj.weight",
        f"layers.{layer}.self_attn.kv_a_proj_with_mqa.weight",
        f"layers.{layer}.self_attn.kv_a_layernorm.weight",
        f"layers.{layer}.self_attn.kv_b_proj.weight",
        f"layers.{layer}.self_attn.o_proj.weight",
    ]


CHECKPOINT_KEYS = sorted(
    [
        "confidence_head.proj.bias",
        "confidence_head.proj.weight",
        "context_norm.weight",
        "context_proj.weight",
        "embed_tokens.weight",
        "final_norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
    ]
    + [key for layer in range(5) for key in _per_layer_keys(layer)]
)


def make_config(**overrides) -> KimiK3DSparkConfig:
    fields = copy.deepcopy(INFERACT_CONFIG)
    fields.update(overrides)
    return KimiK3DSparkConfig(**fields)


# --------------------------------------------------------------------------
# The published checkpoint must validate as-is
# --------------------------------------------------------------------------


def test_published_checkpoint_config_validates() -> None:
    validate_k3_dspark_config(make_config())


def test_manifest_has_the_published_tensor_count() -> None:
    assert len(CHECKPOINT_KEYS) == 68


def test_model_type_and_latent_geometry() -> None:
    config = make_config()
    assert config.model_type == "k3_dspark"
    # One cached row is [c_KV_norm:512 | k_PE_RoPE:64].
    assert config.kv_latent_dim == 576
    assert config.qk_head_dim == 192


def test_yarn_scaling_is_translated_for_get_rope() -> None:
    config = make_config()
    scaling = config.rope_scaling_dict()
    assert scaling["rope_type"] == "deepseek_yarn"
    assert scaling["factor"] == 32.0
    assert scaling["original_max_position_embeddings"] == 32768
    # rope_parameters.rope_theta is what the draft trained with.
    assert config.resolved_rope_theta() == 50000.0


def test_non_yarn_rope_yields_no_scaling() -> None:
    config = make_config(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0}
    )
    assert config.rope_scaling_dict() is None
    assert config.resolved_rope_theta() == 10000.0


# The published Inferact/Kimi-K3.1-Pro-DSpark-preview config.json.
INFERACT_K31_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 163584,
    "eos_token_id": 163586,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 7168,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "kv_lora_rank": 512,
    "layer_types": [
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
    ],
    "num_attention_heads": 96,
    "num_hidden_layers": 5,
    "num_key_value_heads": 96,
    "pad_token_id": 163839,
    "q_lora_rank": 1536,
    "qk_head_dim": 192,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-05,
    "rope_interleave": True,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 0.0,
        "attn_factor": 0.7426255848312643,
    },
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_sliding_window": False,
    "v_head_dim": 128,
    "vocab_size": 163840,
    "architectures": ["K3DSparkModel"],
    "model_type": "k3_dspark",
    "max_position_embeddings": 1048576,
    "rope_theta": 1000000.0,
    "num_target_layers": 5,
    "target_hidden_size": 7168,
    "target_num_hidden_layers": 93,
    "target_layer_ids": [75, 79, 83, 87, 91],
    "mask_token_id": 163839,
    "markov_rank": 512,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "sample_from_anchor": True,
    "block_size": 7,
    "sliding_window_non_causal": False,
    "full_attention_causal": True,
    "dflash_config": {"causal": True},
    "draft_vocab_size": 163840,
    "torch_dtype": "bfloat16",
}


def test_k31_published_config_validates() -> None:
    config = KimiK3DSparkConfig(**INFERACT_K31_CONFIG)
    validate_k3_dspark_config(config)
    assert config.qk_head_dim == 192
    assert config.kv_latent_dim == 576


def test_k31_block_attends_causally_and_k3_block_does_not() -> None:
    assert block_draft_is_causal(KimiK3DSparkConfig(**INFERACT_K31_CONFIG))
    assert not block_draft_is_causal(make_config())


def test_block_causality_is_declared_by_is_causal_then_dflash_config() -> None:
    config = SimpleNamespace(is_causal=False, dflash_config={"causal": True})
    assert not block_draft_is_causal(config)
    assert block_draft_is_causal(SimpleNamespace(dflash_config={"causal": True}))
    # Sliding layers bound the window, not the block's causality (DFlash2).
    sliding = SimpleNamespace(layer_types=["sliding_attention"] * 2)
    assert not block_draft_is_causal(sliding)


def test_k31_yarn_attn_factor_keeps_unit_rope_magnitude() -> None:
    """K3.1 pairs mscale_all_dim 0 with attn_factor 0.743, so the cos/sin cache
    is unscaled; dropping attn_factor would scale it by yarn_get_mscale(32)."""
    scaling = KimiK3DSparkConfig(**INFERACT_K31_CONFIG).rope_scaling_dict()
    assert scaling["attn_factor"] == pytest.approx(0.7426255848312643)
    magnitude = (
        yarn_get_mscale(scaling["factor"], scaling["mscale"])
        / yarn_get_mscale(scaling["factor"], scaling["mscale_all_dim"])
        * scaling["attn_factor"]
    )
    assert magnitude == pytest.approx(1.0, abs=1e-6)


def test_k31_qk_head_dim_must_be_the_sum_of_its_parts() -> None:
    with pytest.raises(ValueError, match="qk_head_dim=191"):
        KimiK3DSparkConfig(**{**INFERACT_K31_CONFIG, "qk_head_dim": 191})


def test_a_draft_rotating_half_split_rope_is_rejected() -> None:
    with pytest.raises(ValueError, match="rope_interleave"):
        KimiK3DSparkConfig(**{**INFERACT_K31_CONFIG, "rope_interleave": False})


def test_a_draft_not_sampling_from_its_anchor_is_rejected() -> None:
    with pytest.raises(ValueError, match="sample_from_anchor"):
        KimiK3DSparkConfig(**{**INFERACT_K31_CONFIG, "sample_from_anchor": False})


# --------------------------------------------------------------------------
# Validation rejects the corruptions that would otherwise be silent
# --------------------------------------------------------------------------


def test_tap_count_must_match_num_target_layers() -> None:
    with pytest.raises(
        ValueError, match="target_layer_ids has 3 entries but num_target_layers=5"
    ):
        validate_k3_dspark_config(
            make_config(target_layer_ids=[2, 23, 47]), target_config=None
        )


def test_taps_must_be_ascending() -> None:
    """Concat order is positional, so a permuted tap list is silent corruption."""
    with pytest.raises(ValueError, match="ascending"):
        validate_k3_dspark_config(make_config(target_layer_ids=[2, 47, 23, 71, 89]))


def test_nope_attention_is_rejected() -> None:
    """K3's target is NoPE MLA; this draft is not, and running it NoPE is wrong."""
    with pytest.raises(ValueError, match="RoPE MLA"):
        validate_k3_dspark_config(make_config(mla_use_nope=True))


# --------------------------------------------------------------------------
# Cross-checks against the loaded target
# --------------------------------------------------------------------------


class _Target:
    def __init__(self, hidden_size=7168, num_hidden_layers=93, vocab_size=163840):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size


def test_matching_target_passes() -> None:
    validate_k3_dspark_config(make_config(), target_config=_Target())


def test_vocab_mismatch_is_rejected() -> None:
    """The draft samples through the target's lm_head; vocabularies must agree."""
    with pytest.raises(ValueError, match="vocab_size"):
        validate_k3_dspark_config(
            make_config(), target_config=_Target(vocab_size=152064)
        )


# --------------------------------------------------------------------------
# Weight contract
# --------------------------------------------------------------------------


def test_skipped_prefixes_cover_exactly_the_shared_and_training_only_weights() -> None:
    skipped = [
        k for k in CHECKPOINT_KEYS if k.startswith(K3_DSPARK_SKIPPED_WEIGHT_PREFIXES)
    ]
    assert sorted(skipped) == [
        "confidence_head.proj.bias",
        "confidence_head.proj.weight",
        "embed_tokens.weight",
    ]
    # No lm_head ships at all; the draft borrows the target's.
    assert not any(k.startswith("lm_head") for k in CHECKPOINT_KEYS)


def test_confidence_head_is_reported_inactive_rather_than_dropped() -> None:
    """Issue #879: unsupported optional scheduling must be stated, not silent."""
    notes = k3_dspark_inactive_features(make_config())
    assert len(notes) == 1
    note = notes[0]
    assert "confidence_head" in note
    # It names both what is ignored and what runs instead.
    assert "static" in note


def test_no_inactive_features_reported_without_a_confidence_head() -> None:
    assert k3_dspark_inactive_features(make_config(enable_confidence_head=False)) == []


def test_idle_forward_with_no_rows_skips_dense_draft_layers() -> None:
    model = K3DSparkModel.__new__(K3DSparkModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4)
    model.context_norm = SimpleNamespace(weight=torch.empty(4))
    model.layers = [mock.Mock()]
    model.final_norm = mock.Mock()
    ctx = SimpleNamespace(forward_mode=ForwardMode.IDLE)
    empty = torch.empty((0,), dtype=torch.int32)

    output = model(ctx, input_ids=empty, positions=empty, out_cache_loc=empty)

    assert output.next_token_logits is None
    assert output.hidden_states.shape == (0, 4)
    model.layers[0].assert_not_called()
    model.final_norm.assert_not_called()


_GROUP = tuple(range(8))


def _tp(group: tuple[int, ...] = _GROUP) -> SimpleNamespace:
    return SimpleNamespace(tp_group=group, tp_rank=3, tp_size=len(group))


class _Norm(torch.nn.Module):
    """Doubles the residual sum; its fused form sums the 8 ranks' rows."""

    def __init__(self) -> None:
        super().__init__()
        self.fused: list[tuple] = []

    def forward(self, hidden_states, residual):
        total = hidden_states + residual
        return total * 2, total

    def forward_with_allreduce_fusion(self, rank, group, hidden_states, residual):
        self.fused.append((rank, group))
        total = hidden_states * 8 + residual
        return total * 2, total, None


def _fusion_patches(rows_cap: int):
    return (
        mock.patch.dict(
            dflash_module.global_server_args_dict,
            {"comm_fusion_max_num_tokens": rows_cap},
        ),
        mock.patch.object(
            dflash_module,
            "draft_all_reduce",
            side_effect=lambda hidden, group: hidden * 8,
        ),
    )


@pytest.mark.parametrize(
    "armed,rows,fused", [(False, 2, False), (True, 2, True), (True, 5, False)]
)
def test_final_norm_reduces_the_last_row_parallel_mlp_output(armed, rows, fused):
    """An armed draft fuses the reduce into the final norm up to the cap."""
    model = K3DSparkModel.__new__(K3DSparkModel)
    torch.nn.Module.__init__(model)
    model.mapping = SimpleNamespace(dense=_tp())
    model.allreduce_fusion = armed
    model.final_norm = _Norm()
    hidden = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2)
    residual = torch.full((rows, 2), 10.0)
    cap, reduce = _fusion_patches(4)

    with cap, reduce as all_reduce:
        out = model._finalize_hidden(
            hidden, residual, SimpleNamespace(input_num_tokens=rows)
        )

    torch.testing.assert_close(out, (hidden * 8 + residual) * 2)
    assert model.final_norm.fused == ([(3, _GROUP)] if fused else [])
    assert all_reduce.call_count == (0 if fused else 1)


@pytest.mark.parametrize(
    "armed,rows,fused", [(False, 2, False), (True, 2, True), (True, 5, False)]
)
def test_both_layer_boundaries_fuse_the_reduce_into_the_norm(armed, rows, fused):
    """A layer's input and post-attention norms take the fusion together."""
    layer = K3DSparkDecoderLayer.__new__(K3DSparkDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.mapping = SimpleNamespace(dense=_tp(), attn=_tp())
    layer.input_layernorm = _Norm()
    layer.post_attention_layernorm = _Norm()
    layer.self_attn = lambda positions, hidden_states, ctx, comm_manager: (
        hidden_states + 1
    )
    layer.comm_manager = None
    layer.mlp = lambda hidden_states: hidden_states * 3
    layer.fused_reduce_norm = None
    layer.allreduce_fusion = armed
    hidden = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2)
    residual = torch.full((rows, 2), 10.0)
    cap, reduce = _fusion_patches(4)

    with cap, reduce as all_reduce:
        out, out_residual = layer(
            positions=None,
            hidden_states=hidden,
            ctx=SimpleNamespace(input_num_tokens=rows),
            residual=residual,
        )

    first = hidden * 8 + residual
    second = (first * 2 + 1) * 8 + first
    torch.testing.assert_close(out_residual, second)
    torch.testing.assert_close(out, second * 2 * 3)
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        assert norm.fused == ([(3, _GROUP)] if fused else [])
    assert all_reduce.call_count == (0 if fused else 2)


@pytest.mark.parametrize(
    "ranks,prepared,layers", [(8, True, 2), (8, False, 2), (1, True, 2), (8, True, 0)]
)
def test_the_draft_arms_the_fused_all_reduce_norm_once_per_group(
    ranks, prepared, layers
):
    """The shared dense and attention group arms once; one rank never does.

    Nor does a pipeline stage without draft layers: it has no norms to fuse.
    """
    model = K3DSparkModel.__new__(K3DSparkModel)
    torch.nn.Module.__init__(model)
    group = tuple(range(ranks))
    model.mapping = SimpleNamespace(dense=_tp(group), attn=_tp(group))
    model.config = SimpleNamespace(hidden_size=7168)
    model.layers = [SimpleNamespace(allreduce_fusion=False) for _ in range(layers)]
    model.allreduce_fusion = False
    armed = ranks > 1 and prepared and layers > 0

    with (
        mock.patch.dict(
            dflash_module.global_server_args_dict,
            {"comm_fusion_max_num_tokens": 2048},
        ),
        mock.patch.object(
            dflash_module, "prepare_all_reduce_fusion", return_value=prepared
        ) as prepare,
    ):
        assert model.prepare_communication_runtime(512) is armed

    assert prepare.call_args_list == (
        [mock.call(group, 7168, 2048)] if ranks > 1 and layers > 0 else []
    )
    assert model.allreduce_fusion is armed
    assert [layer.allreduce_fusion for layer in model.layers] == [armed] * layers


def test_every_remaining_checkpoint_key_has_a_destination() -> None:
    """After skips and stacking, no checkpoint key is left unrouted.

    This mirrors the loader's routing table without constructing the model, so
    a renamed submodule shows up here rather than as a 7 GB load failure.
    """
    stacked = {".gate_proj.": ".gate_up_proj.", ".up_proj.": ".gate_up_proj."}
    fused = {".q_a_proj.", ".kv_a_proj_with_mqa."}
    expected_params = {
        "context_proj.weight",
        "context_norm.weight",
        "final_norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
    }
    for layer in range(5):
        expected_params.update(
            {
                f"layers.{layer}.input_layernorm.weight",
                f"layers.{layer}.post_attention_layernorm.weight",
                f"layers.{layer}.mlp.gate_up_proj.weight",
                f"layers.{layer}.mlp.down_proj.weight",
                f"layers.{layer}.self_attn.fused_qkv_a_proj_with_mqa.weight",
                f"layers.{layer}.self_attn.q_a_layernorm.weight",
                f"layers.{layer}.self_attn.q_b_proj.weight",
                f"layers.{layer}.self_attn.kv_a_layernorm.weight",
                f"layers.{layer}.self_attn.kv_b_proj.weight",
                f"layers.{layer}.self_attn.o_proj.weight",
            }
        )

    routed = set()
    for key in CHECKPOINT_KEYS:
        if key.startswith(K3_DSPARK_SKIPPED_WEIGHT_PREFIXES):
            continue
        target = key
        for src, dst in stacked.items():
            if src in key:
                target = key.replace(src, dst)
                break
        else:
            for src in fused:
                if src in key:
                    target = key.replace(src, ".fused_qkv_a_proj_with_mqa.")
                    break
        routed.add(target)

    assert routed == expected_params


@pytest.mark.parametrize(
    "stream,layer,expected",
    [
        ("prefix", 2, 2),
        ("prefix", 7, 7),
        ("attn_res", 2, 3),
        ("attn_res", 7, 7),
    ],
)
def test_k3_tap_ownership_matches_the_stream_producer(stream, layer, expected):
    assert dspark_model_module._context_tap_owner_layer(layer, 8, stream) == expected


@pytest.mark.parametrize("capture_idx", [0, 2])
@pytest.mark.parametrize("with_norm", [False, True])
def test_k3_per_tap_projection_uses_local_checkpoint_columns(capture_idx, with_norm):
    model = K3DSparkModel.__new__(K3DSparkModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(target_hidden_size=3)
    model.local_tap_indices = (0, 2)
    model.context_proj = torch.nn.Linear(6, 4, bias=False)
    model.context_proj.weight.data.copy_(torch.arange(24).reshape(4, 6) / 24)
    model.fc_norm = (
        torch.nn.ModuleList([torch.nn.RMSNorm(3, eps=1e-5) for _ in range(2)])
        if with_norm
        else None
    )
    hidden = torch.tensor([[1.0, 2.0, 4.0], [3.0, -1.0, 2.0]])
    local_idx = (0, 2).index(capture_idx)
    reference = hidden
    if with_norm:
        for index, norm in enumerate(model.fc_norm):
            norm.weight.data.copy_(torch.arange(3) + index + 1)
        reference = torch.nn.functional.rms_norm(
            hidden, (3,), model.fc_norm[local_idx].weight, 1e-5
        )
    expected = torch.nn.functional.linear(
        reference, model.context_proj.weight[:, local_idx * 3 : (local_idx + 1) * 3]
    )
    torch.testing.assert_close(model.project_target_tap(capture_idx, hidden), expected)
    with pytest.raises(ValueError):
        model.project_target_tap(1, hidden)


def _tiny_draft(mapping, **overrides) -> K3DSparkModel:
    """A small real draft in bf16 on the GPU, with K3's 512 + 64 latent rows."""
    config = make_config(
        **overrides,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=128,
        qk_nope_head_dim=64,
        v_head_dim=64,
        vocab_size=1024,
        draft_vocab_size=1024,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        rope_parameters=None,
        num_target_layers=3,
        target_hidden_size=256,
        target_num_hidden_layers=8,
        target_layer_ids=[1, 4, 6],
        mask_token_id=1023,
        markov_rank=16,
    )
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            model = K3DSparkModel(config, mapping)
    finally:
        torch.set_default_dtype(default_dtype)
    # A cached RoPE table may predate the device scope.
    model.cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    for param in model.parameters():
        param.data.normal_(0.0, 0.05, generator=generator)
    for layer in model.layers:
        layer.self_attn.kv_a_layernorm.weight.data.add_(1.0)
    model.post_load_weights()
    return model


class _LatentPool:
    """The MLA pool's write target over plain latent planes."""

    def __init__(self, planes: list[torch.Tensor], sanitize: bool) -> None:
        self.planes = planes
        self.sanitize = sanitize

    def kv_write_target(self, layer_id, slots, write_mask):
        from tokenspeed_kernel.ops.attention.prologue import LatentKVCache

        return LatentKVCache(self.planes[layer_id], self.sanitize, slots, write_mask)


def _chain_write(model, rows, positions, slots, planes, placement, sanitize):
    """The per-layer context write the fused one replaced.

    It projects the KV rows the way the fused write does (one GEMM over the
    stacked rows, else F.linear per layer), then runs kv_a_layernorm, RoPE and
    the latent store layer by layer.
    """
    from tokenspeed_kernel.ops.gemm import mm as kernel_mm
    from tokenspeed_kernel.ops.kvcache.triton import set_mla_kv_buffer_triton

    from tokenspeed.runtime.layers.attention.dcp.placement import resolve_cache_slots

    if model._kv_a_weight is not None:
        projected = kernel_mm(rows, model._kv_a_weight)
        projected = projected.view(rows.shape[0], len(model.layers), -1).unbind(1)
    else:
        projected = [
            torch.nn.functional.linear(
                rows,
                layer.self_attn.fused_qkv_a_proj_with_mqa.weight[
                    layer.self_attn.q_lora_rank :
                ],
            )
            for layer in model.layers
        ]
    for layer, plane, latent in zip(model.layers, planes, projected, strict=True):
        attn = layer.self_attn
        rank = attn.kv_lora_rank
        latent = torch.cat(
            (attn.kv_a_layernorm(latent[:, :rank].contiguous()), latent[:, rank:]),
            dim=-1,
        )
        latent = attn.apply_latent_rope(positions, latent)
        local, owned = resolve_cache_slots(slots, placement)
        set_mla_kv_buffer_triton(
            plane,
            local,
            latent[:, :rank].contiguous(),
            latent[:, rank:].contiguous(),
            sanitize=sanitize,
            write_mask=owned,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("sanitize", [False, True])
# Seed 61 reproduced the MI355 rounding difference across an FP8 boundary.
# Weights that don't stack keep the per-layer projections.
@pytest.mark.parametrize(
    ("rows", "seed", "stacked"),
    [(1, 1, True), (8, 8, True), (40, 40, True), (40, 61, True), (8, 8, False)],
)
def test_the_one_launch_context_write_stores_the_per_layer_chains_bytes(
    dtype, sanitize, rows, seed, stacked
):
    from tokenspeed.runtime.distributed.mapping import Mapping

    model = _tiny_draft(Mapping(rank=0, world_size=1))
    if not stacked:
        model._kv_a_weight = None
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn(rows, 256, device="cuda", generator=generator)).bfloat16()
    positions = torch.randint(4096, (rows,), device="cuda", generator=generator)
    slots = torch.randperm(127, device="cuda", generator=generator)[:rows] + 1

    def planes(cache_dtype):
        return [
            torch.full((128, 1, 576), 3.0, device="cuda").to(cache_dtype)
            for _ in model.layers
        ]

    expected, actual = planes(dtype), planes(dtype)
    _chain_write(model, hidden, positions, slots, expected, None, sanitize)
    backend = SimpleNamespace(cache_placement=lambda layer: None)
    model.write_context_kv(
        hidden, positions, slots, _LatentPool(actual, sanitize), attn_backend=backend
    )
    if torch.version.hip is None:
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
            assert not torch.equal(got.float(), torch.full_like(got.float(), 3.0))
        return

    # Compare only the written RMSNorm values with tolerance. FP8 must
    # still exactly encode the fused path's BF16 values.
    bf16_expected, bf16_actual = expected, actual
    if dtype != torch.bfloat16:
        bf16_expected, bf16_actual = planes(torch.bfloat16), planes(torch.bfloat16)
        _chain_write(model, hidden, positions, slots, bf16_expected, None, sanitize)
        model.write_context_kv(
            hidden,
            positions,
            slots,
            _LatentPool(bf16_actual, sanitize),
            attn_backend=backend,
        )
    written = torch.zeros(128, device=slots.device, dtype=torch.bool)
    written[slots] = True
    rank_width = model.layers[0].self_attn.kv_lora_rank
    norm_bytes = rank_width * actual[0].element_size()
    for got, want, got_bf16, want_bf16 in zip(
        actual, expected, bf16_actual, bf16_expected, strict=True
    ):
        got_bytes = got.view(torch.uint8)
        want_bytes = want.view(torch.uint8)
        assert torch.equal(got_bytes[~written], want_bytes[~written])
        assert torch.equal(got_bytes[..., norm_bytes:], want_bytes[..., norm_bytes:])
        got_norm = got_bf16[slots, :, :rank_width].contiguous()
        want_norm = want_bf16[slots, :, :rank_width].contiguous()
        assert (
            (got_norm.view(torch.int16).int() - want_norm.view(torch.int16).int()).abs()
            <= 1
        ).all()
        if dtype != torch.bfloat16:
            assert torch.equal(
                got_bytes[slots, :, :norm_bytes], got_norm.to(dtype).view(torch.uint8)
            )
        assert not torch.equal(got.float(), torch.full_like(got.float(), 3.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
# Seed 35 reproduced the one-ULP BF16 RMSNorm difference on MI355.
@pytest.mark.parametrize("seed", [0, 35])
def test_context_kv_write_respects_dcp_ownership(seed):
    """Under KV parallelism each rank stores only the rows it owns.

    A rank writes the rows whose pages it owns, at its local slots; padding
    rows (slot -1) are stored nowhere.
    """
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement

    model = _tiny_draft(Mapping(rank=0, world_size=1))
    slots = torch.tensor([0, 128, 129, 256, 384, 512, 896, 1024, -1], device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(
        slots.numel(), 256, device="cuda", generator=generator
    ).bfloat16()
    positions = torch.arange(slots.numel(), device="cuda")
    owned_rows = 0
    for rank in range(4):
        placement = CachePlacement(128, 8, (0, 1, 2, 3), rank)
        expected = [
            torch.zeros((512, 1, 576), device="cuda").bfloat16() for _ in range(2)
        ]
        actual = [torch.zeros_like(plane) for plane in expected]
        _chain_write(model, hidden, positions, slots, expected, placement, True)
        model.write_context_kv(
            hidden,
            positions,
            slots,
            _LatentPool(actual, True),
            attn_backend=SimpleNamespace(cache_placement=lambda layer: placement),
        )
        for got, want in zip(actual, expected, strict=True):
            got_bits = got.view(torch.int16)
            want_bits = want.view(torch.int16)
            if torch.version.hip is None:
                assert torch.equal(got_bits, want_bits)
                continue
            written = (want != 0).any(dim=(1, 2))
            assert torch.equal((got != 0).any(dim=(1, 2)), written)
            assert torch.equal(got_bits[~written], want_bits[~written])
            rank_width = model.layers[0].self_attn.kv_lora_rank
            assert torch.equal(got_bits[..., rank_width:], want_bits[..., rank_width:])
            # The fused RMSNorm uses FlashInfer's reduction order, which can
            # round one BF16 value away from the AMD Triton reference.
            got_norm = got_bits[written, :, :rank_width].int()
            want_norm = want_bits[written, :, :rank_width].int()
            assert ((got_norm - want_norm).abs() <= 1).all()
        owned_rows += int(actual[0].abs().sum(dim=(1, 2)).gt(0).sum())
    # Rows 128..896 are owned by exactly one rank each; 0, 1024 and -1 by none.
    assert owned_rows == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_stacked_fc_norm_weights_follow_each_weight_load():
    """The stacked fc_norm weights the context projection reads are refreshed
    in place on reload, so captured graphs read the new weights."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    model = _tiny_draft(Mapping(rank=0, world_size=1), fc_norm=True)
    stacked = model._fc_norm_weight
    for norm in model.fc_norm:
        norm.weight.data.mul_(2.0)
    model.post_load_weights()
    assert model._fc_norm_weight is stacked
    assert torch.equal(stacked, torch.stack([norm.weight for norm in model.fc_norm]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_stacked_kv_rows_follow_each_weight_load():
    """The context write's stacked KV rows are every layer's, refreshed in
    place on reload so captured graphs read the new weights."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    model = _tiny_draft(Mapping(rank=0, world_size=1))

    def kv_rows():
        return torch.cat(
            [
                layer.self_attn.fused_qkv_a_proj_with_mqa.weight[
                    layer.self_attn.q_lora_rank :
                ]
                for layer in model.layers
            ]
        )

    stacked = model._kv_a_weight
    assert torch.equal(stacked, kv_rows())
    for layer in model.layers:
        layer.self_attn.fused_qkv_a_proj_with_mqa.weight.data.mul_(2.0)
    model.post_load_weights()
    assert model._kv_a_weight is stacked
    assert torch.equal(stacked, kv_rows())
