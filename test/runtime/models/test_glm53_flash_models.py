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

"""GLM-5.3-Flash model smoke tests using dummy configs and weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.configs.glm53_flash_config import (
    Glm53FlashConfig,
    Glm53FlashTextConfig,
    Glm53FlashVisionConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.eagle import Eagle
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention import kpool as kpool_runtime
from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.layers.attention.dsa.utils import DsaPrefillTopK
from tokenspeed.runtime.layers.attention.kpool import KPoolRuntime
from tokenspeed.runtime.layers.dense import unquant
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.models import glm53_flash
from tokenspeed.runtime.models.glm5 import GlmDsaDecodeTopK
from tokenspeed.runtime.models.glm53_flash import (
    Glm53FlashAttention,
    Glm53FlashForCausalLM,
    Glm53FlashForConditionalGeneration,
    Glm53FlashIndexerOutput,
    Glm53FlashKDA,
    Glm53FlashMoE,
)
from tokenspeed.runtime.models.glm53_flash_nextn import (
    Glm53FlashForConditionalGenerationNextN,
)
from tokenspeed.runtime.multimodal.inputs import Modality
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import (
    DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES,
    DRAFT_MOE_QUANTIZATION_ARCHITECTURES,
    draft_quantization_refusal,
)


class _FakeBackbone(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, hidden_size)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens


class _FakeLanguageModel(nn.Module):
    def __init__(self, config, **_kwargs) -> None:
        super().__init__()
        self.model = _FakeBackbone(config.hidden_size)
        self.lm_head = nn.Identity()
        self.logits_processor = object()
        self.forward_kwargs = None
        self.loaded_weights = None

    def forward(self, _ctx, _input_ids, _positions, **kwargs):
        self.forward_kwargs = kwargs
        return kwargs.get("input_embeds")

    def load_weights(self, weights) -> None:
        self.loaded_weights = list(weights)


def _tiny_text_config() -> Glm53FlashTextConfig:
    return Glm53FlashTextConfig(
        vocab_size=32,
        pad_token_id=0,
        hidden_size=16,
        intermediate_size=32,
        # Registered portable and gfx950 MoE kernels require a tile-aligned
        # intermediate dimension; the hierarchy test does not depend on size.
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=4,
        q_lora_rank=8,
        qk_head_dim=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        index_topk=8,
        index_head_dim=8,
        index_n_heads=2,
        index_kpool=4,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 8,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0, 1, 2],
            "full_attn_layers": [3],
        },
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "deepseek_sparse_attention",
        ],
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
        indexer_types=["full", "full", "full", "full"],
    )


def _tiny_config() -> Glm53FlashConfig:
    return Glm53FlashConfig(
        text_config=_tiny_text_config(),
        vision_config=Glm53FlashVisionConfig(
            depth=1,
            hidden_size=16,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=2,
            out_hidden_size=16,
            intermediate_size=32,
            projection_intermediate_size=32,
        ),
    )


def test_kpool_decode_forwards_configured_context_bound(monkeypatch) -> None:
    captured = {}

    def fake_kpool_decode_topk(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return kwargs["out"], kwargs["lens_out"]

    monkeypatch.setattr(kpool_runtime, "kpool_decode_topk", fake_kpool_decode_topk)
    index_cache = torch.empty((4, 16, 132), dtype=torch.uint8)
    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(max_context_len=131072),
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(kv_page_size=64),
            get_kpool_buffers=lambda _layer_id: (index_cache, None, None),
        ),
    )
    query = torch.zeros((5, 2, 128), dtype=torch.bfloat16)
    weights = torch.zeros((5, 2), dtype=torch.float32)
    seq_lens = torch.tensor([1024, 2048], dtype=torch.int32)
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    out = torch.empty((4, 2051), dtype=torch.int32)
    lens_out = torch.empty(4, dtype=torch.int32)

    KPoolRuntime(pool_size=4, index_topk=2048, tp_group=(0,), tp_rank=0).select_decode(
        query=query,
        weights=weights,
        softmax_scale=0.125,
        ctx=ctx,
        layer_id=3,
        seq_lens=seq_lens,
        page_table=page_table,
        q_len_per_req=2,
        decode_start=1,
        num_decode_tokens=4,
        out=out,
        lens_out=lens_out,
    )

    assert captured["args"][0].shape == (4, 2, 128)
    assert captured["kwargs"]["max_seq_len"] == 131072
    assert captured["kwargs"]["page_size"] == 16
    assert captured["kwargs"]["kv_page_size"] == 64
    assert captured["kwargs"]["out"] is out
    assert captured["kwargs"]["lens_out"] is lens_out


@pytest.mark.parametrize(
    ("decode_start", "num_decode_tokens"),
    [
        pytest.param(0, 4, id="full-decode"),
        pytest.param(1, 2, id="mixed-prefill"),
    ],
)
def test_glm53_flash_decode_topk_selects_into_the_reserved_decode_rows(
    decode_start: int,
    num_decode_tokens: int,
) -> None:
    attention = Glm53FlashAttention.__new__(Glm53FlashAttention)
    attention.index_topk = 12
    attention.index_kpool = 4
    attention.indexer = SimpleNamespace(weights_softmax_scale=0.25)
    attention.attn_mqa = SimpleNamespace(layer_id=3)
    attention._decode_topk_indices_buffer = None
    attention._decode_topk_lens_buffer = None
    attention.reserve_decode_topk_workspace(4, torch.device("cpu"))
    captured = {}

    def select_decode(**kwargs):
        captured.update(kwargs)

    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(
            require_kpool_runtime=lambda: SimpleNamespace(
                select_decode=select_decode,
            )
        )
    )
    indexer_output = Glm53FlashIndexerOutput(
        query=torch.zeros((4, 1, 128), dtype=torch.bfloat16),
        key=torch.empty(0),
        weights=torch.zeros((4, 1), dtype=torch.bfloat16),
        gate=torch.empty(0),
    )

    result = attention._compute_decode_topk_indices_portable(
        indexer_output=indexer_output,
        ctx=ctx,
        seq_lens=torch.tensor([8], dtype=torch.int32),
        page_table=torch.zeros((1, 1), dtype=torch.int32),
        q_len_per_req=1,
        decode_start=decode_start,
        num_decode_tokens=num_decode_tokens,
        topk=12,
        query_rider=None,
    )

    # The KPool selection fills the decode rows' prefix of the reservation.
    reserved = attention._decode_topk_indices_buffer
    assert captured["out"] is result.topk_indices
    assert captured["lens_out"] is result.topk_lens
    assert captured["decode_start"] == decode_start
    assert result.topk_indices.shape == (num_decode_tokens, 15)
    assert result.topk_indices.data_ptr() == reserved.data_ptr()
    assert result.row_start == decode_start


def _build_model(monkeypatch) -> Glm53FlashForConditionalGeneration:
    monkeypatch.setattr(glm53_flash, "Glm53FlashForCausalLM", _FakeLanguageModel)
    return Glm53FlashForConditionalGeneration(
        _tiny_config(),
        mapping=Mapping(rank=0, world_size=1),
    )


def test_glm53_flash_vision_applies_clamped_swiglu() -> None:
    config = Glm53FlashVisionConfig(
        hidden_size=2,
        intermediate_size=2,
        out_hidden_size=2,
        projection_intermediate_size=2,
        swiglu_limit=1.0,
    )
    mlp = glm53_flash.Glm53FlashVisionMLP(config)
    mlp.gate_proj = nn.Identity()
    mlp.up_proj = nn.Identity()
    mlp.down_proj = nn.Identity()

    hidden_states = torch.tensor([[2.0, -2.0]])
    expected_gate = torch.tensor([[1.0, -2.0]])
    expected_up = torch.tensor([[1.0, -1.0]])

    torch.testing.assert_close(
        mlp(hidden_states),
        torch.nn.functional.silu(expected_gate) * expected_up,
    )

    merger = glm53_flash.Glm53FlashVisionPatchMerger(config)
    merger.proj = nn.Identity()
    merger.post_projection_norm = nn.Identity()
    merger.gate_proj = nn.Identity()
    merger.up_proj = nn.Identity()
    merger.down_proj = nn.Identity()
    projected = torch.nn.functional.gelu(hidden_states)
    expected_gate = projected.clamp(max=1.0)
    expected_up = projected.clamp(min=-1.0, max=1.0)

    torch.testing.assert_close(
        merger(hidden_states),
        torch.nn.functional.silu(expected_gate) * expected_up,
    )


def test_glm53_flash_forward_splices_prefill_and_skips_decode(monkeypatch) -> None:
    model = _build_model(monkeypatch)
    merged = torch.randn(3, 16)
    apply_calls = []

    class FakeEmbedder:
        def apply(self, **kwargs):
            apply_calls.append(kwargs)
            return merged, {}

    model.vision_embedder = FakeEmbedder()
    multimodal_context = SimpleNamespace(has_extend_inputs=lambda: True)
    prefill_ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False)
    )
    args = (
        torch.tensor([1, 2, 3]),
        torch.arange(3),
    )

    output = model.forward(
        prefill_ctx,
        *args,
        multimodal_context=multimodal_context,
    )

    assert output is merged
    assert model.language_model.forward_kwargs["input_embeds"] is merged
    assert len(apply_calls) == 1
    assert apply_calls[0]["encoders"][Modality.IMAGE].fn is model.image_encoder
    assert apply_calls[0]["encoders"][Modality.VIDEO].fn is model.video_encoder

    decode_ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True)
    )
    output = model.forward(
        decode_ctx,
        *args,
        multimodal_context=multimodal_context,
    )

    assert output is None
    assert len(apply_calls) == 1
    assert "input_embeds" not in model.language_model.forward_kwargs


def test_glm53_flash_vision_loader_routes_checkpoint_weights(monkeypatch) -> None:
    model = _build_model(monkeypatch)
    checkpoint = []
    expected = {}
    for index, (name, param) in enumerate(
        model.vision.named_parameters(remove_duplicate=False), start=1
    ):
        value = torch.full_like(param, index / 100)
        checkpoint_name = name.replace(".attn.qkv_proj.", ".attn.qkv.")
        checkpoint.append((f"model.visual.{checkpoint_name}", value))
        expected[name] = value
    checkpoint.append(("language_model.probe", torch.tensor([1.0])))

    model.load_weights(iter(checkpoint))

    for name, param in model.vision.named_parameters(remove_duplicate=False):
        torch.testing.assert_close(param, expected[name])
    assert len(model.language_model.loaded_weights) == 1
    assert model.language_model.loaded_weights[0][0] == "probe"


def test_quark_block_fp8_scales_reach_the_text_loader_renamed(monkeypatch) -> None:
    """Quark stores block-FP8 scales as ``weight_scale``; the text loader
    reads ``weight_scale_inv``."""
    o_proj = "model.language_model.layers.3.self_attn.o_proj"
    model = _build_model(monkeypatch)
    model.quant_config = Mxfp4Config(ignored_layers=[], fp8_block_layer_names=[o_proj])
    block_scale, e8m0 = torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.uint8)

    model.load_weights(
        [
            (f"{o_proj}.weight_scale", block_scale),
            # An MXFP4 module's E8M0 scales keep their name.
            ("model.language_model.layers.3.mlp.down_proj.weight_scale", e8m0),
        ]
    )

    assert model.language_model.loaded_weights == [
        ("model.layers.3.self_attn.o_proj.weight_scale_inv", block_scale),
        ("model.layers.3.mlp.down_proj.weight_scale", e8m0),
    ]


def test_kda_checkpoint_input_weights_load_into_one_projection(monkeypatch) -> None:
    config = _tiny_text_config()
    mapping = Mapping(
        rank=1,
        world_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        linear_attn_tp_size=2,
        dense_tp_size=2,
        moe_tp_size=2,
    )
    attention = Glm53FlashKDA(config, mapping, layer_id=0)

    model = Glm53FlashForCausalLM.__new__(Glm53FlashForCausalLM)
    nn.Module.__init__(model)
    model.config = config
    model.mapping = mapping
    model.quant_config = None
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    model.model.layers[0].self_attn = attention

    class _NoMoeWeights:
        @staticmethod
        def matches(_name) -> bool:
            return False

    monkeypatch.setattr(
        glm53_flash,
        "build_moe_checkpoint_loader",
        lambda **_kwargs: _NoMoeWeights(),
    )
    monkeypatch.setattr(Glm53FlashForCausalLM, "post_load_weights", lambda _self: None)

    projection_size = (
        config.linear_attn_config["num_heads"] * config.linear_attn_config["head_dim"]
    )
    shard_sizes = (
        projection_size,
        projection_size,
        projection_size,
        config.linear_attn_config["num_heads"],
        config.linear_attn_config["head_dim"],
        config.linear_attn_config["head_dim"],
    )
    shards = [
        torch.arange(size * config.hidden_size, dtype=torch.float32).view(
            size, config.hidden_size
        )
        + index * 1000
        for index, size in enumerate(shard_sizes)
    ]
    names = ("q", "k", "v", "b", "f_a", "g_a")
    model.load_weights(
        iter(
            (
                f"model.layers.0.self_attn.{name}_proj.weight",
                shard,
            )
            for name, shard in zip(names, shards, strict=True)
        )
    )

    expected = torch.cat(
        [
            *[shard[projection_size // 2 :] for shard in shards[:3]],
            shards[3][1:],
            shards[4],
            shards[5],
        ],
        dim=0,
    )
    torch.testing.assert_close(attention.fused_qkvbfg_a_proj.weight, expected)


class _FixedCoreBackend:
    """Stands in for the KDA attention backend, whose caches are model-sized:
    returns the given core rows."""

    def __init__(self, core: torch.Tensor) -> None:
        self.core = core

    def forward(self, **_kwargs) -> torch.Tensor:
        return self.core


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="the one-launch gate projection serves gfx950",
)
@pytest.mark.parametrize("rows", [1, 2, 6, 12, 16, 48])
def test_kda_output_gate_projection_inside_the_gated_norm_keeps_the_bits(rows):
    """Decode rows (2-16) project the output gate inside the gated norm's
    launch; every row count gives the bits of ``g_b_proj`` followed by
    ``rmsnorm_gated_sigmoid``, the output projection after both."""
    # GLM-5.3-Flash's KDA at TP4: 16 local heads of 128.
    config = _tiny_text_config()
    config.hidden_size = 512
    config.linear_attn_config = dict(
        config.linear_attn_config, num_heads=16, head_dim=128
    )
    attention = Glm53FlashKDA(config, Mapping(rank=0, world_size=1), layer_id=0)
    attention = attention.to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(rows)
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, device="cuda", generator=generator).to(
                    parameter.dtype
                )
                * 0.05
            )
        attention.o_norm.weight.add_(1)
    for module in (
        attention.fused_qkvbfg_a_proj,
        attention.g_b_proj,
        attention.o_proj,
        attention.o_norm,
    ):
        module.to(torch.bfloat16)
    hidden = torch.randn(
        (rows, config.hidden_size), device="cuda", generator=generator
    ).to(torch.bfloat16)
    core = torch.randn((rows, 16 * 128), device="cuda", generator=generator)
    core = core.to(torch.bfloat16)
    ctx = ForwardContext(
        attn_backend=_FixedCoreBackend(core),
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=rows,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, rows),
    )
    positions = torch.zeros(rows, dtype=torch.int64, device="cuda")

    actual = attention(positions, hidden, ctx, comm_manager=None, out=None)

    g_a = attention.fused_qkvbfg_a_proj(hidden)[0].split(
        attention.fused_qkvbfg_a_split_sizes, dim=-1
    )[3]
    assert attention._output_norm_projects_gate(g_a) == (2 <= rows <= 16)
    gated = rmsnorm_gated_sigmoid(
        core,
        attention.g_b_proj(g_a)[0],
        attention.o_norm.weight,
        attention.o_norm.variance_epsilon,
        16,
        128,
        enable_pdl=False,
    )
    assert torch.equal(actual, attention.o_proj(gated)[0])


def test_text_and_nextn_model_hierarchies(monkeypatch) -> None:
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "attention_backend", "dsa")
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)

    causal = Glm53FlashForCausalLM(_tiny_text_config(), mapping)
    nextn = Glm53FlashForConditionalGenerationNextN(_tiny_config(), mapping)

    assert causal.model.layers[0].is_kda_layer
    assert not causal.model.layers[3].is_kda_layer
    assert isinstance(nextn.model.decoder.self_attn, Glm53FlashAttention)
    # The DSA mixin's host contract: a decode top-k fork, here on one stream.
    fork = nextn.model.decoder.self_attn.decode_topk_fork
    assert isinstance(fork, StreamFork) and fork.aux_stream is None
    assert isinstance(nextn.model.decoder.mlp, Glm53FlashMoE)
    assert not nextn.model.decoder.mhc
    assert (
        nextn.model.decoder.self_attn.kv_b_proj.prefix
        == "model.layers.4.self_attn.kv_b_proj"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [0, 1, 3])
def test_nextn_projects_normed_embedding_and_hidden(monkeypatch, rows) -> None:
    """eh_proj of the concatenated enorm(embed(ids)), hnorm(hidden), the
    draft's own whole token table gathered in the norm's launch (one rank:
    the whole window)."""
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "attention_backend", "dsa")
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    model = Glm53FlashForConditionalGenerationNextN(_tiny_config(), mapping).model
    generator = torch.Generator().manual_seed(rows)
    for module in (model.embed_tokens, model.enorm, model.hnorm, model.eh_proj):
        module.to(device="cuda", dtype=torch.bfloat16)
        for param in module.parameters():
            param.data.copy_(torch.randn(param.shape, generator=generator) / 4 + 1)
    vocab, hidden = model.embed_tokens.weight.shape
    ids = torch.randint(0, vocab, (rows,), generator=generator).cuda()
    # The captured hidden states as a row-strided view.
    captured = torch.randn(rows, 3 * hidden, generator=generator).bfloat16().cuda()
    captured = captured[:, hidden : 2 * hidden]

    got, residual = model.project_embedding_and_hidden(ids, captured, ctx=None)
    assert residual is None

    embeds = model.embed_tokens.weight[ids]
    normed = torch.cat((model.enorm(embeds), model.hnorm(captured)), dim=-1)
    want = torch.nn.functional.linear(normed, model.eh_proj.weight)
    assert got.shape == (rows, hidden) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=2**-6, atol=2**-9)


def test_nextn_keeps_its_whole_token_table_and_shares_the_head(monkeypatch) -> None:
    """The draft loads the checkpoint's token table whole and shares only the
    target's head."""
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "attention_backend", "dsa")
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    draft = Glm53FlashForConditionalGenerationNextN(_tiny_config(), mapping)
    assert draft.checkpoint_weight_name_filter(
        "model.language_model.embed_tokens.weight"
    )
    assert draft.checkpoint_weight_name_filter(
        "model.language_model.layers.4.eh_proj.weight"
    )
    assert not draft.checkpoint_weight_name_filter(
        "model.language_model.layers.3.mlp.gate.weight"
    )
    own_embed = draft.model.embed_tokens.weight
    vocab = draft.config.vocab_size
    table = torch.randn(
        vocab, own_embed.shape[1], generator=torch.Generator().manual_seed(0)
    )
    draft.load_weights([("model.language_model.embed_tokens.weight", table)])
    assert torch.equal(own_embed[:vocab], table.to(own_embed.dtype))
    target_embed = torch.zeros(2, own_embed.shape[1])
    target_head = torch.nn.Parameter(torch.zeros_like(draft.lm_head.weight))
    draft.set_embed_and_head(target_embed, target_head)
    assert draft.model.embed_tokens.weight is own_embed
    assert draft.lm_head.weight is target_head


@pytest.mark.parametrize(
    "share_indices", [None, False, True], ids=["absent", "off", "on"]
)
def test_nextn_reuses_first_draft_selection_only_when_configured(
    monkeypatch, share_indices: bool | None
) -> None:
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "attention_backend", "dsa")
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    checkpoint_config = _tiny_config().to_dict()
    if share_indices is None:
        del checkpoint_config["text_config"]["index_share_for_mtp_iteration"]
    else:
        checkpoint_config["text_config"][
            "index_share_for_mtp_iteration"
        ] = share_indices
    config = Glm53FlashConfig.from_dict(checkpoint_config)
    assert config.text_config.index_share_for_mtp_iteration is bool(share_indices)
    model = Glm53FlashForConditionalGenerationNextN(config, mapping)
    target = Glm53FlashForCausalLM(config.text_config, mapping)
    assert model.index_share_for_mtp_iteration is bool(share_indices)
    assert not target.model.layers[3].self_attn.skip_indexer_topk

    attention = model.model.decoder.self_attn
    assert attention.skip_indexer_topk is bool(share_indices)
    runtime = KPoolRuntime(pool_size=4, index_topk=8, tp_group=(0,), tp_rank=0)
    backend = SimpleNamespace(
        sparse_topk=SparseTopKShare(),
        require_kpool_runtime=lambda: runtime,
        forward_decode_metadata=None,
        write_locations=lambda *_args: torch.zeros(1, dtype=torch.int64),
    )
    drafter = Eagle.__new__(Eagle)
    drafter.draft_model_runner = SimpleNamespace(model=model)
    drafter.attn_backend = backend
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=1,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, 1),
    )

    # Keep the real projection layers, using PyTorch for their GPU GEMM leaf.
    monkeypatch.setattr(unquant, "kernel_mm", nn.functional.linear)
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.fill_(0.25)
        attention.o_proj.weight.copy_(torch.eye(16))

    # The remaining substitutions are GPU-only normalization, indexer and cache
    # kernels. Sparse attention exposes the selected slots in the output.
    monkeypatch.setattr(
        attention.fused_qk_layernorm,
        "forward",
        lambda **kwargs: kwargs["output_q_a"].zero_(),
    )
    monkeypatch.setattr(
        attention.indexer,
        "forward",
        lambda *_args: Glm53FlashIndexerOutput(
            query=torch.zeros((1, 2, 8)),
            key=torch.zeros((1, 8)),
            weights=torch.zeros((1, 2)),
            gate=torch.zeros(1),
        ),
    )
    monkeypatch.setattr(runtime, "write_decode", lambda **_kwargs: None)
    selections = []

    def select_topk(*_args, **_kwargs):
        selections.append(step)
        return GlmDsaDecodeTopK(
            topk_indices=torch.tensor([[10 * (step + 1)]], dtype=torch.int32),
            topk_lens=torch.ones(1, dtype=torch.int32),
            row_start=0,
        )

    def sparse_attention(_positions, _q, _latent, _ctx, _slots, out, **kwargs):
        out.copy_(kwargs["topk_indices"].to(out.dtype).expand_as(out))

    monkeypatch.setattr(attention, "_compute_decode_topk_indices", select_topk)
    monkeypatch.setattr(attention, "forward_absorb", sparse_attention)
    state = (None, None)
    for step in range(5):
        drafter._attach_dsa_topk(state)
        output = attention(
            torch.tensor([step]),
            torch.zeros((1, 16)),
            ctx,
            model.model.decoder.comm_manager,
            hidden_fp8=None,
            out=None,
        )
        state = drafter._extract_dsa_topk(state)
        expected_selection = 10 if share_indices else 10 * (step + 1)
        torch.testing.assert_close(
            output, torch.full((1, 16), expected_selection * 1.0)
        )
    assert selections == ([0] if share_indices else list(range(5)))


def test_decode_topk_workspace_is_reserved_once_and_never_grows() -> None:
    with torch.device("meta"):
        attention = Glm53FlashAttention(
            _tiny_text_config(),
            Mapping(rank=0, world_size=1),
            layer_id=3,
            quant_config=None,
            prefix="model.layers.3.self_attn",
        )
    device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="did not run"):
        attention._decode_topk_workspace(1)
    columns = attention.index_topk + attention.index_kpool - 1
    nbytes = attention.reserve_decode_topk_workspace(4, device)
    assert nbytes == 4 * columns * 4 + 4 * 4
    indices, lengths = attention._decode_topk_workspace(4)
    assert indices.shape == (4, columns) and lengths.shape == (4,)

    smaller, smaller_lengths = attention._decode_topk_workspace(1)
    assert smaller.data_ptr() == indices.data_ptr()
    assert smaller_lengths.data_ptr() == lengths.data_ptr()
    with pytest.raises(RuntimeError, match="exceeds the 4 rows reserved"):
        attention._decode_topk_workspace(5)
    with pytest.raises(RuntimeError, match="already reserved"):
        attention.reserve_decode_topk_workspace(8, device)


def test_nextn_checkpoint_prefix_preserves_bf16_kv_b_projection() -> None:
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        ignored_layers=["model.layers.4.self_attn.kv_b_proj"],
        weight_block_size=[128, 128],
    )
    with torch.device("meta"):
        attention = Glm53FlashAttention(
            _tiny_text_config(),
            Mapping(rank=0, world_size=1),
            layer_id=0,
            quant_config=quant_config,
            prefix="model.layers.4.self_attn",
        )

    assert isinstance(attention.kv_b_proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(attention.q_b_proj.quant_method, Fp8LinearMethod)


def test_quark_block_fp8_overrides_build_block_fp8_attention() -> None:
    attn = "model.language_model.layers.4.self_attn"
    quant_config = Mxfp4Config(
        ignored_layers=[],
        is_checkpoint_mxfp4_serialized=True,
        fp8_block_layer_names=[
            f"{attn}.{leaf}"
            for leaf in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")
        ],
    )
    with torch.device("meta"):
        attention = Glm53FlashAttention(
            _tiny_text_config(),
            Mapping(rank=0, world_size=1),
            layer_id=0,
            quant_config=quant_config,
            prefix="model.layers.4.self_attn",
        )

    for projection in (
        attention.fused_qkv_a_proj_with_mqa,
        attention.q_b_proj,
        attention.o_proj,
    ):
        assert isinstance(projection.quant_method, Fp8LinearMethod)
        assert projection.quant_method.block_quant
    # A projection without an override keeps the checkpoint's global scheme.
    assert not isinstance(attention.kv_b_proj.quant_method, Fp8LinearMethod)


def test_nextn_keeps_flat_kv_prefill_slots_when_compacting_topk() -> None:
    prefill = DsaPrefillTopK(
        topk_lens=torch.tensor([2, 3, 3], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1, 2, 3], dtype=torch.int32),
        max_seq_len=0,
        topk_slots=torch.tensor(
            [[10, 11, -1], [20, 21, 22], [30, 31, 32]], dtype=torch.int32
        ),
    )
    decode = GlmDsaDecodeTopK(
        topk_indices=torch.tensor(
            [[40, 41, 42], [50, 51, 52], [60, 61, 62]], dtype=torch.int32
        ),
        topk_lens=torch.tensor([3, 3, 3], dtype=torch.int32),
        row_start=0,
    )

    _, selected = (
        Glm53FlashForConditionalGenerationNextN.prepare_dsa_topk_for_mtp_decode(
            (prefill, decode),
            torch.tensor([2, 0, 1], dtype=torch.int64),
            num_prefill_rows=2,
        )
    )

    torch.testing.assert_close(
        selected.topk_indices,
        torch.tensor([[30, 31, 32], [10, 11, -1], [50, 51, 52]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        selected.topk_lens,
        torch.tensor([3, 2, 3], dtype=torch.int32),
    )
    assert selected.row_start == 0


def test_nextn_gathers_decode_rows_past_a_mixed_rounds_extend_rows() -> None:
    """A mixed round's decode top-k holds its decode rows only, from forward
    row ``row_start``: the gather maps forward rows past the extend rows."""
    prefill = DsaPrefillTopK(
        topk_lens=torch.tensor([2, 3], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1, 2], dtype=torch.int32),
        max_seq_len=0,
        topk_slots=torch.tensor([[10, 11, -1], [20, 21, 22]], dtype=torch.int32),
    )
    # Forward rows 0-1 extend; decode rows 2-4 select [40..], [50..], [60..].
    decode = GlmDsaDecodeTopK(
        topk_indices=torch.tensor(
            [[40, 41, 42], [50, 51, 52], [60, 61, 62]], dtype=torch.int32
        ),
        topk_lens=torch.tensor([1, 2, 3], dtype=torch.int32),
        row_start=2,
    )
    gather = Glm53FlashForConditionalGenerationNextN.prepare_dsa_topk_for_mtp_decode

    _, selected = gather(
        (prefill, decode),
        torch.tensor([1, 0, 4, 2], dtype=torch.int64),
        num_prefill_rows=2,
    )

    torch.testing.assert_close(
        selected.topk_indices,
        torch.tensor(
            [[20, 21, 22], [10, 11, -1], [60, 61, 62], [40, 41, 42]],
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(
        selected.topk_lens, torch.tensor([3, 2, 3, 1], dtype=torch.int32)
    )
    assert selected.row_start == 0


def test_nextn_fused_qkv_fp8_scale_uses_block_row_offset() -> None:
    model = Glm53FlashForConditionalGenerationNextN.__new__(
        Glm53FlashForConditionalGenerationNextN
    )
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        num_hidden_layers=45,
        num_nextn_predict_layers=1,
        n_routed_experts=1,
        q_lora_rank=1536,
    )
    model.quant_config = SimpleNamespace(weight_block_size=[128, 128])
    model.mapping = SimpleNamespace(moe=SimpleNamespace(ep_rank=0, ep_size=1))

    scale = nn.Parameter(torch.zeros(16, 4), requires_grad=False)
    calls = []

    def weight_loader(param, loaded_weight, *, begin_size):
        calls.append((param, loaded_weight, begin_size))

    scale.weight_loader = weight_loader
    scale_name = "model.decoder.self_attn." "fused_qkv_a_proj_with_mqa.weight_scale_inv"
    model.named_parameters = lambda: [(scale_name, scale)]
    model.named_modules = lambda: []
    model.post_load_weights = lambda: None

    loaded_scale = torch.ones(4, 4)
    model.load_weights(
        [
            (
                "model.language_model.layers.45.self_attn."
                "kv_a_proj_with_mqa.weight_scale_inv",
                loaded_scale,
            )
        ]
    )

    assert calls == [(scale, loaded_scale, 12)]

    # A Quark MXFP4 checkpoint names the same block scales ``weight_scale``.
    kv_a = "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa"
    model.quant_config = Mxfp4Config(ignored_layers=[], fp8_block_layer_names=[kv_a])
    calls.clear()
    model.load_weights([(f"{kv_a}.weight_scale", loaded_scale)])

    assert calls == [(scale, loaded_scale, 12)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_nextn_drafts_through_an_fp8_copy_of_the_shared_head(monkeypatch) -> None:
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "attention_backend", "dsa")
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    checkpoint_config = _tiny_config().to_dict()
    # A head wide enough for the registered FP8-weight GEMV (K >= 64).
    vocab, hidden = 1024, 256
    checkpoint_config["text_config"].update(vocab_size=vocab, hidden_size=hidden)
    draft = Glm53FlashForConditionalGenerationNextN(
        Glm53FlashConfig.from_dict(checkpoint_config), mapping
    )
    torch.manual_seed(7)
    target = ParallelLMHead(
        vocab, hidden, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1, tp_group=(0,)
    ).cuda()
    with torch.no_grad():
        target.weight.copy_(torch.randn_like(target.weight) * 0.05)
    source = target.weight.detach().clone()
    embed = torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16)
    draft.set_embed_and_head(embed, target.weight)
    draft.quantize_lm_head("fp8_weight_only")

    head = draft.lm_head
    assert isinstance(head, Fp8WeightOnlyLMHead)
    hidden_states = torch.randn(6, hidden, device="cuda", dtype=torch.bfloat16)
    metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
    logits = draft.logits_processor._get_logits(
        hidden_states, head, metadata, require_full_vocab=False
    )
    exact = (
        hidden_states.double()
        @ (head.weight.double() * head.weight_scale.double()[:, None]).T
    )
    torch.testing.assert_close(logits, exact.bfloat16(), rtol=2**-7, atol=1e-3)
    # The copy dequantizes to the shared rows within E4M3's half-ULP, and the
    # target's verify keeps its BF16 head, untouched.
    dequantized = head.weight.float() * head.weight_scale[:, None]
    torch.testing.assert_close(dequantized, source.float(), rtol=2**-4, atol=1e-6)
    assert target.weight.dtype == torch.bfloat16 and torch.equal(target.weight, source)
    with pytest.raises(ValueError, match="unknown draft LM head quantization"):
        draft.quantize_lm_head("fp4")


def test_glm53_flash_mtp_takes_only_the_draft_head_quantization() -> None:
    for arch in (
        "Glm53FlashForConditionalGeneration",
        "Glm5NextForConditionalGeneration",
    ):
        assert (
            draft_quantization_refusal(
                [arch], "MTP", DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES
            )
            is None
        )
        # The draft's experts are not re-quantized: the MoE flag stays refused
        # rather than silently ignored.
        assert "MTP drafts of" in draft_quantization_refusal(
            [arch], "MTP", DRAFT_MOE_QUANTIZATION_ARCHITECTURES
        )
