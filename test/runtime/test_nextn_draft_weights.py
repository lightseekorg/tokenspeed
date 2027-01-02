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

"""The DeepSeek-layout NextN loader the DeepSeek and GLM-MoE-DSA drafts share."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HIDDEN, Q_LORA, KV_A = 256, 128, 128 + 64
# The NextN layer sits right after the two target layers.
PREFIX = "model.layers.2"


def draft_config(kind: str, **overrides):
    """The tiny config of a DeepSeek or GLM-MoE-DSA model with one NextN layer."""
    from transformers import DeepseekV3Config, GlmMoeDsaConfig

    shape = dict(
        vocab_size=512,
        hidden_size=HIDDEN,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=Q_LORA,
        kv_lora_rank=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=0,
        n_group=1,
        topk_group=1,
        max_position_embeddings=256,
    )
    shape.update(overrides)
    if kind == "deepseek_v3":
        config = DeepseekV3Config(**shape)
    else:
        config = GlmMoeDsaConfig(
            **shape, index_topk=8, index_head_dim=128, index_n_heads=4
        )
    # Fields the runtime reads that these config classes lack or default otherwise.
    config.topk_method = "noaux_tc"
    config.scoring_func = "sigmoid"
    config.rope_scaling = None
    config.moe_layer_freq = 1
    config.decode_monokernel = False
    return config


@pytest.fixture
def make_draft(monkeypatch):
    from tokenspeed.runtime.distributed import Mapping
    from tokenspeed.runtime.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
    from tokenspeed.runtime.models.glm5 import GlmMoeDsaForCausalLM
    from tokenspeed.runtime.models.glm_moe_dsa_nextn import GlmMoeDsaForCausalLMNextN
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "tp_batch_invariant", "none")
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

    def make(kind: str, quant_config=None, mapping=None):
        cls = {
            "deepseek_v3": DeepseekV3ForCausalLMNextN,
            "glm_moe_dsa": GlmMoeDsaForCausalLMNextN,
            "glm_moe_dsa_target": GlmMoeDsaForCausalLM,
        }[kind]
        if mapping is None:
            mapping = Mapping(rank=0, world_size=1)
        with torch.device("cuda"):
            return cls(draft_config(kind), mapping, quant_config)

    return make


def _weight(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).cuda()


@pytest.mark.parametrize("kind", ["deepseek_v3", "glm_moe_dsa"])
def test_nextn_layer_loads_onto_the_draft_and_its_decoder(make_draft, kind):
    draft = make_draft(kind)
    norm = draft.model.decoder.input_layernorm.weight.clone()
    eh_proj = _weight(HIDDEN, 2 * HIDDEN, seed=0)
    q_a, kv_a = _weight(Q_LORA, HIDDEN, seed=1), _weight(KV_A, HIDDEN, seed=2)
    draft.load_weights(
        [
            (f"{PREFIX}.self_attn.q_a_proj.weight", q_a),
            (f"{PREFIX}.eh_proj.weight", eh_proj),
            # A target layer's tensor is not the draft's.
            ("model.layers.1.input_layernorm.weight", _weight(HIDDEN, seed=3)),
            (f"{PREFIX}.self_attn.kv_a_proj_with_mqa.weight", kv_a),
        ]
    )
    attn = draft.model.decoder.self_attn
    assert torch.equal(draft.model.eh_proj.weight, eh_proj)
    assert torch.equal(attn.fused_qkv_a_proj_with_mqa.weight, torch.cat([q_a, kv_a]))
    assert torch.equal(draft.model.decoder.input_layernorm.weight, norm)


def test_glm_indexer_weights_fill_the_fused_projection_mid_stream(make_draft):
    draft = make_draft("glm_moe_dsa")
    wk, weights_proj = _weight(128, HIDDEN, seed=4), _weight(4, HIDDEN, seed=5)
    eh_proj = _weight(HIDDEN, 2 * HIDDEN, seed=6)
    draft.load_weights(
        [
            (f"{PREFIX}.self_attn.indexer.wk.weight", wk),
            (f"{PREFIX}.eh_proj.weight", eh_proj),
            (f"{PREFIX}.self_attn.indexer.weights_proj.weight", weights_proj),
        ]
    )
    indexer = draft.model.decoder.self_attn.indexer
    assert torch.equal(indexer.wk_weights_proj.weight, torch.cat([wk, weights_proj]))
    assert torch.equal(draft.model.eh_proj.weight, eh_proj)


def test_glm_pairs_q_a_and_kv_a_across_update_chunks(make_draft):
    from tokenspeed.runtime.models.base.weight_update import weight_update_session

    draft = make_draft("glm_moe_dsa")
    q_a, kv_a = _weight(Q_LORA, HIDDEN, seed=7), _weight(KV_A, HIDDEN, seed=8)
    with weight_update_session([draft], require_complete=False, cpu_group=None):
        draft.load_weights([(f"{PREFIX}.self_attn.q_a_proj.weight", q_a)])
        draft.load_weights([(f"{PREFIX}.self_attn.kv_a_proj_with_mqa.weight", kv_a)])
    fused = draft.model.decoder.self_attn.fused_qkv_a_proj_with_mqa.weight
    assert torch.equal(fused, torch.cat([q_a, kv_a]))


def _quark_mxfp4_config(block_fp8_modules: list[str]):
    """AMD Quark MXFP4 metadata with per-layer block-FP8 overrides."""
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config

    mxfp4 = {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
    }
    block_fp8 = {
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_group",
            "ch_axis": -1,
            "group_size": 128,
        },
        "output_tensors": None,
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_block",
            "block_size": [128, 128],
        },
    }
    return Mxfp4Config.from_config(
        {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": mxfp4 | {"is_dynamic": True},
                "output_tensors": None,
                "weight": mxfp4 | {"is_dynamic": False},
            },
            "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
            "exclude": [],
            "layer_quant_config": {module: block_fp8 for module in block_fp8_modules},
        }
    )


def test_deepseek_draft_keeps_unprefixed_module_names(make_draft):
    draft = make_draft("deepseek_v3")
    assert draft.model.decoder.self_attn.o_proj.prefix == "self_attn.o_proj"


# The draft layer follows the two target layers; layer 1 is a target layer.
@pytest.mark.parametrize("kind, layer", [("glm_moe_dsa", 2), ("glm_moe_dsa_target", 1)])
def test_glm_loads_quark_block_fp8_attention(make_draft, kind, layer):
    """A Quark MXFP4 checkpoint lists block-FP8 modules by checkpoint name,
    the draft layer's too, and stores their block scales as ``weight_scale``."""
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.layers.dense import Fp8LinearMethod, Mxfp4LinearMethod

    if not current_platform().is_amd:
        pytest.skip("Quark MXFP4 checkpoints load on AMD platforms only")
    o_proj = f"model.layers.{layer}.self_attn.o_proj"
    model = make_draft(kind, _quark_mxfp4_config([o_proj]))
    decoder = (
        model.model.layers[layer]
        if kind == "glm_moe_dsa_target"
        else model.model.decoder
    )
    attn = decoder.self_attn
    assert attn.o_proj.prefix == o_proj
    assert isinstance(attn.o_proj.quant_method, Fp8LinearMethod)
    assert isinstance(attn.q_b_proj.quant_method, Mxfp4LinearMethod)

    codes = _weight(*attn.o_proj.weight.shape, seed=9).to(torch.float8_e4m3fn)
    block_scales = _weight(*attn.o_proj.weight_scale_inv.shape, seed=10).abs()
    model.load_weights(
        [(f"{o_proj}.weight", codes), (f"{o_proj}.weight_scale", block_scales)]
    )
    assert torch.equal(attn.o_proj.weight.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(attn.o_proj.weight_scale_inv, block_scales)


def _eager_eh_proj(draft, table, ids, positions, hidden, weight):
    """The statements the row-parallel projection replaces: the lookup, the
    position-0 mask, both norms, their concatenation and the whole weight."""
    model = draft.model
    embeds = table[ids]
    if positions is not None:
        embeds = torch.where(positions.unsqueeze(-1) == 0, 0, embeds)
    fused = torch.cat((model.enorm(embeds), model.hnorm(hidden)), dim=-1)
    return fused @ weight.T


@pytest.mark.parametrize("kind", ["deepseek_v3", "glm_moe_dsa"])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_eh_proj_shards_its_input_columns_over_attention_tp(make_draft, kind, tp_size):
    """Each attention-TP rank loads its slice of eh_proj's input columns and
    builds only that window of the input; the ranks' partial products sum
    (the all-reduce) to the replicated projection."""
    from tokenspeed.runtime.distributed import Mapping

    table, eh_proj = _weight(512, HIDDEN, seed=9), _weight(HIDDEN, 2 * HIDDEN, seed=10)
    hidden = _weight(6, HIDDEN, seed=11)
    ids = torch.tensor([3, 0, 511, 260, 77, 128], device="cuda")
    # GLM zeroes the embedding at position 0; DeepSeek feeds it as is.
    positions = (
        torch.tensor([0, 5, 1, 0, 9, 2], device="cuda")
        if kind == "glm_moe_dsa"
        else None
    )
    width = 2 * HIDDEN // tp_size
    total = None
    for rank in range(tp_size):
        draft = make_draft(
            kind, mapping=Mapping(rank=rank, world_size=tp_size, attn_tp_size=tp_size)
        )
        draft.load_weights([(f"{PREFIX}.eh_proj.weight", eh_proj)])
        shard = eh_proj[:, rank * width : (rank + 1) * width]
        assert torch.equal(draft.model.eh_proj.weight, shard)
        draft.model.embed_tokens.alias_weight(table)
        window = draft.model.eh_proj_input(ids, positions, hidden)
        partial = window @ draft.model.eh_proj.weight.T
        total = partial if total is None else total + partial
    expected = _eager_eh_proj(draft, table, ids, positions, hidden, eh_proj)
    torch.testing.assert_close(total, expected, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("kind", ["deepseek_v3", "glm_moe_dsa"])
def test_draft_embeds_through_the_whole_target_table(make_draft, kind):
    """Under attention TP the draft aliases the target's whole embedding
    table and looks every token up in it, without a collective."""
    from tokenspeed.runtime.distributed import Mapping

    draft = make_draft(kind, mapping=Mapping(rank=2, world_size=4, attn_tp_size=4))
    table = _weight(512, HIDDEN, seed=12)
    head = draft.lm_head.weight.detach().clone()
    draft.set_embed_and_head(table, head)
    ids = torch.tensor([0, 130, 300, 511], device="cuda")
    assert draft.model.embed_tokens.weight is table
    assert torch.equal(draft.model.embed_tokens(ids), table[ids])


@pytest.mark.parametrize("kind", ["deepseek_v3", "glm_moe_dsa"])
def test_draft_refuses_a_vocab_sharded_target_table(make_draft, kind):
    """The draft's whole-vocab lookup would read another token's row from one
    rank's vocab shard, so sharing a sharded target table fails at startup."""
    from tokenspeed.runtime.distributed import Mapping

    draft = make_draft(kind, mapping=Mapping(rank=2, world_size=4, attn_tp_size=4))
    shard = _weight(512 // 4, HIDDEN, seed=13)
    head = draft.lm_head.weight.detach().clone()
    with pytest.raises(ValueError, match="other tokens' rows"):
        draft.set_embed_and_head(shard, head)
    assert draft.model.embed_tokens.weight is not shard


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
