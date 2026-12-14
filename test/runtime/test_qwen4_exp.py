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

from __future__ import annotations

import gc
import json
import logging
import weakref
from dataclasses import replace
from test.runtime.cache_pool_test_utils import (
    make_mha_pool_for_groups,
    make_qsa_pool_for_layers,
    make_qwen4_exp_recipe,
)
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    qwen4_exp_mtp_fuse_inputs,
    select_qwen4_exp_mtp_fuse_inputs_kernel,
)
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.triton import (
    MTP_FUSE_INPUTS_MAX_ROWS,
)
from tokenspeed_kernel.ops.ple import (
    ple_host_gather,
    ple_page_gather_pair,
    prepare_ngram_reciprocals,
)
from tokenspeed_kernel.profiling import ShapeCapture
from transformers import PretrainedConfig

import tokenspeed.runtime.distributed.comm_manager as comm_module
import tokenspeed.runtime.layers.attention.backends.paged.qsa as qsa_backend_module
import tokenspeed.runtime.layers.attention.qsa.indexer as qsa_indexer_module
import tokenspeed.runtime.layers.attention.qsa.metadata as qsa_metadata_module
import tokenspeed.runtime.layers.logits_processor as logits_module
from tokenspeed.runtime.cache.transfer.layout import select_layer_fields
from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.configs.model_config import (
    AttentionArch,
    ModelConfig,
    is_qwen4_exp,
)
from tokenspeed.runtime.configs.qwen4_exp_config import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    active_forward,
    eager_padded_forward,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.factory import _check_shared_head_layout
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention import registry as attention_registry
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.qsa import QSAAttnBackend
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer import (
    QSAIndexerBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple import (
    PLEForwardMetadata,
)
from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
    InForwardStateCheckpoints,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
    SchedulerLimits,
    capacity_model,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    CacheGroupSpec,
)
from tokenspeed.runtime.layers.attention.qsa import (
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    QSAIndexer,
    qsa_compressed_field,
    qsa_raw_key_field,
    qsa_rope_position_field,
)
from tokenspeed.runtime.layers.attention.qsa.metadata import (
    QSALayout,
    QSASelection,
    qsa_forward_layout,
)
from tokenspeed.runtime.layers.attention.qsa.slot_expansion import physical_slots
from tokenspeed.runtime.layers.hyperconnection import (
    GatedResidualSimple,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.ple_lookup import PLELookup
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.modelopt_mixed import ModelOptMixedConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.quantization.utils import should_exclude_quant_module
from tokenspeed.runtime.layers.qwen4_exp_ple import (
    QWEN4_EXP_PLE_CACHE_GROUP,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
    _nth_prime_after,
    qwen4_exp_ple_context_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.model_loader.loader import DefaultModelLoader
from tokenspeed.runtime.models import qwen4_exp_nextn
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
from tokenspeed.runtime.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpForCausalLM,
    _prescan_ple_scale,
    _qwen4_exp_uses_sigmoid_output_gate,
    _qwen4_exp_uses_sparse_moe,
    _Qwen4ExpDecoderMixin,
    _Qwen4ExpRMSNormGated,
    load_qwen4_exp_weights,
)
from tokenspeed.runtime.utils.server_args import prepare_server_args

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForCausalLMNextN",
    ],
)
def test_is_qwen4_exp_uses_resolved_architecture(architecture: str) -> None:
    assert is_qwen4_exp(SimpleNamespace(architectures=[architecture]))
    assert not is_qwen4_exp(SimpleNamespace(architectures=["Qwen3_5ForCausalLM"]))


def test_qwen4_exp_modelopt_exclusions_match_shared_expert_fusion() -> None:
    exclusions = [
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.0.mlp.shared_expert.up_proj",
    ]

    assert should_exclude_quant_module(
        "model.layers.0.mlp.shared_expert.gate_up_proj", exclusions
    )


def test_qwen4_exp_nextn_preserves_quantized_mtp_config() -> None:
    quant_config = ModelOptMixedConfig(
        quantized_layers={
            "mtp.layers.0.mlp.experts": "FP8_BLOCK_SCALES",
        }
    )

    assert qwen4_exp_nextn._resolve_mtp_quant_config(quant_config) is quant_config

    excluded = ModelOptMixedConfig(
        quantized_layers={
            "mtp.layers.0.mlp.experts": "FP8_BLOCK_SCALES",
        },
        exclude_modules=["mtp.layers.0"],
    )
    assert qwen4_exp_nextn._resolve_mtp_quant_config(excluded) is None


def test_qwen4_exp_nextn_resolves_mtp_linear_exclusions() -> None:
    mtp_linear_modules = [
        f"mtp.layers.0.{module}"
        for module in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        )
    ]
    # Quark lists linear modules only; the fused MTP experts are never named.
    excluded = Mxfp4Config(
        quant_method="quark", ignored_layers=["lm_head", *mtp_linear_modules]
    )
    assert qwen4_exp_nextn._resolve_mtp_quant_config(excluded) is None

    # An MXFP4 export can keep the linears BF16 and pack only routed experts.
    quantized = Mxfp4Config.from_config(
        {"quant_method": "mxfp4", "ignored_layers": ["lm_head", *mtp_linear_modules]}
    )
    assert qwen4_exp_nextn._resolve_mtp_quant_config(quantized) is quantized


def test_qwen4_exp_nextn_keeps_quark_fc_embedding_bf16() -> None:
    # Quark's FP8-attention export quantizes the MTP layer (FP8 attention,
    # MXFP4 experts) and lists fc_hidden but not fc_embedding as excluded.
    target = Mxfp4Config(
        quant_method="quark",
        ignored_layers=["lm_head", "mtp.fc_hidden"],
        fp8_layer_patterns=["re:.*self_attn\\..*"],
    )

    draft = qwen4_exp_nextn._resolve_mtp_quant_config(target)

    assert draft is not target
    assert draft.ignored_layers == ["lm_head", "mtp.fc_hidden", "mtp.fc_embedding"]
    assert target.ignored_layers == ["lm_head", "mtp.fc_hidden"]
    assert draft.fp8_override_route("mtp.layers.0.self_attn.qkv_proj") == "w8a8"
    assert draft.fp8_override_route("mtp.fc_embedding") is None
    # A config that already excludes it is used as is.
    listed = Mxfp4Config(
        quant_method="quark", ignored_layers=["mtp.fc_embedding", "mtp.fc_hidden"]
    )
    assert qwen4_exp_nextn._resolve_mtp_quant_config(listed) is listed


def test_qwen4_exp_gdn_norm_uses_sigmoid_output_gate() -> None:
    norm = _Qwen4ExpRMSNormGated(hidden_size=2, eps=1e-6)
    value = torch.tensor([[3.0, 4.0]])

    torch.testing.assert_close(norm(value, torch.zeros_like(value)), norm(value) * 0.5)


@_requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen4_exp_gdn_norm_fused_matches_eager(dtype: torch.dtype) -> None:
    torch.manual_seed(73)
    head_v_dim, eps, rows = 128, 1e-6, 257
    norm = _Qwen4ExpRMSNormGated(head_v_dim, eps).cuda()
    with torch.no_grad():
        norm.weight.copy_(torch.rand(head_v_dim, device="cuda") + 0.5)
    x = torch.randn(rows, head_v_dim, device="cuda", dtype=dtype)
    z = torch.randn(rows, head_v_dim, device="cuda", dtype=dtype)

    def reference(value, gate):
        out = value.float()
        variance = out.square().mean(dim=-1, keepdim=True)
        out = out * torch.rsqrt(variance + eps)
        if gate is not None:
            out = out * torch.sigmoid(gate.float())
        return (out * norm.weight.float()).to(dtype)

    torch.testing.assert_close(norm(x, z), reference(x, z), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(norm(x), reference(x, None), rtol=2e-2, atol=2e-2)
    # Strided z views (the reshape chain in the linear-attn path) stay exact.
    z_wide = torch.randn(rows, 2, head_v_dim, device="cuda", dtype=dtype)
    torch.testing.assert_close(
        norm(x, z_wide[:, 1]), reference(x, z_wide[:, 1]), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_requires_cuda)])
def test_qwen4_exp_gdn_norm_normalizes_each_head_of_a_row(device: str) -> None:
    torch.manual_seed(5)
    heads, head_v_dim = 3, 128
    norm = _Qwen4ExpRMSNormGated(head_v_dim, 1e-6).to(device)
    x = torch.randn(9, heads * head_v_dim, device=device)
    z = torch.randn_like(x)
    per_head = norm(x.view(-1, head_v_dim), z.view(-1, head_v_dim)).view_as(x)

    torch.testing.assert_close(norm(x, z), per_head, rtol=0, atol=0)


def test_qwen4_exp_selects_checkpoint_output_gate_type() -> None:
    assert _qwen4_exp_uses_sigmoid_output_gate(
        SimpleNamespace(output_gate_type="sigmoid")
    )
    assert not _qwen4_exp_uses_sigmoid_output_gate(
        SimpleNamespace(output_gate_type=None)
    )
    assert not _qwen4_exp_uses_sigmoid_output_gate(
        SimpleNamespace(output_gate_type="silu")
    )


def test_qwen4_exp_decoder_policies_are_model_local() -> None:
    dense_qwen38 = SimpleNamespace(num_experts=None)
    moe_qwen38 = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_experts=8,
        attn_output_gate=False,
    )

    assert not _qwen4_exp_uses_sparse_moe(dense_qwen38)
    assert _qwen4_exp_uses_sparse_moe(moe_qwen38)
    assert Qwen4ExpAttentionDecoderLayer._uses_sparse_moe(moe_qwen38)
    assert Qwen4ExpAttentionDecoderLayer._uses_attention_output_gate(moe_qwen38)
    assert moe_qwen38.model_type == "qwen4_exp_text"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qwen4_exp_attention_layer_gates_its_output_whatever_the_config_says() -> None:
    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        hc_count=2,
        hc_lowrank=8,
        num_experts=None,
        attn_output_gate=False,
    )
    with torch.device("cuda"):
        layer = Qwen4ExpAttentionDecoderLayer(
            config,
            Mapping(rank=0, world_size=1),
            1,
            prefix="model.layers.1.self_attn",
            enable_fp8_attn_proj=False,
        )

    # The query projection carries a gate per head on top of q, k and v.
    assert layer.attn_output_gate
    assert layer.qkv_proj.weight.shape[0] == (2 * 2 + 1 + 1) * 32


def test_qwen4_exp_config_normalizes_layer_and_ple_geometry() -> None:
    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        ple_layer_ids=[3, 1, 3],
        ple_conv_kernel_size=4,
        ngram_size=3,
        hc_count=4,
        num_experts=None,
    )

    assert config.layers_block_type == [
        "linear_attention",
        "attention",
        "linear_attention",
        "attention",
    ]
    assert config.layer_types == [
        LINEAR_ATTENTION,
        FULL_ATTENTION,
        LINEAR_ATTENTION,
        FULL_ATTENTION,
    ]
    assert config.short_conv_layer_ids == [0, 2]
    assert config.short_conv_state_shape == (64, 9)
    assert config.ngram_context_len == 2
    assert config.ple_offload_embedding == (
        torch.cuda.is_available() and torch.version.cuda is not None
    )
    assert not Qwen4ExpTextConfig(ple_offload_embedding=False).ple_offload_embedding


@pytest.mark.parametrize(
    ("cuda_available", "cuda_version", "expected"),
    [
        (True, "13.0", True),
        (True, None, False),
        (False, "13.0", False),
    ],
)
def test_qwen4_exp_ple_offload_default(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    cuda_version: str | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    assert Qwen4ExpTextConfig().ple_offload_embedding is expected
    assert Qwen4ExpTextConfig(ple_offload_embedding=True).ple_offload_embedding
    assert not Qwen4ExpTextConfig(ple_offload_embedding=False).ple_offload_embedding


def test_qwen4_exp_flat_config_preserves_text_rope_parameters() -> None:
    config = Qwen4ExpConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=None,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )

    assert config.text_config.rope_parameters["rope_theta"] == 1_000_000.0
    assert config.text_config.tie_word_embeddings
    assert config.text_config.model_type == "qwen4_exp_text"


@_requires_cuda
def test_hyperconnection_mix_and_combine_shapes() -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(
            hc_count=4,
            hidden_size=8,
            hc_lowrank=4,
            params_dtype=torch.float32,
        )
    ).cuda()
    hyper_input = torch.randn(5, 32, device="cuda")
    mixed, residuals = mixer.mix(hyper_input, normalized=None)
    combined = mixer.combine(torch.randn(5, 8, device="cuda"), residuals)

    assert mixed.shape == (5, 8)
    assert combined.shape == hyper_input.shape
    assert torch.isfinite(mixed).all()
    assert torch.isfinite(combined).all()


@_requires_cuda
def test_hyperconnection_norm_for_reuses_the_mix_time_norm() -> None:
    mixer = GatedResidualSimple(
        HyperConnectionConfig(
            hc_count=4,
            hidden_size=8,
            hc_lowrank=4,
            params_dtype=torch.float32,
        )
    ).cuda()
    hyper_input = torch.randn(6, 32, device="cuda")
    _, residuals = mixer.mix(hyper_input, normalized=None)
    sliced = hyper_input[2:5]
    unrelated = torch.randn(3, 32, device="cuda")
    sliced_reference = mixer.hc_norm(sliced)
    unrelated_reference = mixer.hc_norm(unrelated)

    recomputes = []
    mixer.hc_norm.register_forward_hook(
        lambda module, args, output: recomputes.append(args[0].shape)
    )

    # All-reduce hands the residual back untouched: borrow the tensor as-is.
    value, normalized, inject = mixer.norm_for(hyper_input, residuals)
    assert value is hyper_input
    assert normalized is residuals[1]
    assert inject is residuals[2]

    # Reduce-scatter slices rows off it: the same rows of the norm still apply.
    value, normalized, inject = mixer.norm_for(sliced, residuals)
    assert value is sliced
    assert torch.equal(normalized, sliced_reference)
    assert torch.equal(inject, residuals[2][2:5])
    assert recomputes == []

    # An unrelated residual has to be normalized again.
    _, normalized, _ = mixer.norm_for(unrelated, residuals)
    assert torch.equal(normalized, unrelated_reference)
    assert recomputes == [unrelated.shape]


@_requires_cuda
# 6 is a small probe; 320 is the config default (Flash-Next) and 256 is
# Qwen4-35B-A3B's width, which the fused projection must also split correctly.
@pytest.mark.parametrize("lowrank", [6, 256, 320])
def test_hyperconnection_fused_projection_matches_split_checkpoint_weights(
    lowrank: int,
) -> None:
    hc_count, hidden_size = 4, 8
    mixer = GatedResidualSimple(
        HyperConnectionConfig(
            hc_count=hc_count,
            hidden_size=hidden_size,
            hc_lowrank=lowrank,
            params_dtype=torch.float32,
        )
    ).cuda()
    down_weight = torch.randn(lowrank, hc_count * hidden_size, device="cuda")
    inject_weight = torch.randn(hc_count, hc_count * hidden_size, device="cuda")
    param = mixer.mix_inject_proj.weight
    loader = param.weight_loader
    loader(param, down_weight, "mix")
    loader(param, inject_weight, "inject")

    # The shared 1 / hc_count scale is exactly folded for power-of-two HC.
    torch.testing.assert_close(param[:lowrank], down_weight / hc_count)
    torch.testing.assert_close(param[lowrank:], inject_weight / hc_count)

    hyper_input = torch.randn(5, hc_count * hidden_size, device="cuda")
    block_output = torch.randn(5, hidden_size, device="cuda")
    mixed, residuals = mixer.mix(hyper_input, normalized=None)
    combined = mixer.combine(block_output, residuals)

    normalized = residuals[1]
    branches = normalized.unflatten(-1, (hc_count, hidden_size))
    gate = torch.nn.functional.silu(
        torch.nn.functional.linear(normalized, down_weight) / hc_count
    )
    weights = torch.sigmoid(mixer.input_mix_weight_up(gate)).unflatten(
        -1, (hc_count, hidden_size)
    )
    torch.testing.assert_close(mixed, (weights * branches).mean(dim=-2))

    inject = 2 * torch.sigmoid(
        torch.nn.functional.linear(normalized, inject_weight) / hc_count
    )
    expected = hyper_input.unflatten(
        -1, (hc_count, hidden_size)
    ) + block_output.unsqueeze(-2) * inject.unsqueeze(-1)
    torch.testing.assert_close(combined, expected.flatten(-2))


def test_qwen4_exp_qsa_rejects_invalid_kernel_page_size() -> None:
    with pytest.raises(ValueError, match="not divisible by kernel page size"):
        _qsa_router(kernel_page_size=96, max_bs=4, spec=1)


def test_qwen4_exp_qsa_backend_resolution_pins_sparse_dispatch() -> None:
    resolve = attention_registry._resolve_hybrid_full_backend_name

    assert (
        attention_registry._get_backend_cls("qsa", AttentionArch.MHA) is QSAAttnBackend
    )
    assert (
        resolve(
            None,
            is_kda=False,
            is_dsa=False,
            is_qsa=True,
        )
        == "qsa"
    )
    assert (
        resolve(
            "fa3",
            is_kda=False,
            is_dsa=False,
            is_qsa=True,
        )
        == "qsa"
    )


# Qwen4-Exp's three history groups as the recipe declares them: the
# full-attention KV at P, the compressed QSA keys (64 rows x ratio 4) and the
# recent raw-key window (64 rows x 1).
_QSA_GROUP_GRANULARITIES = {
    FULL_ATTENTION: 256,
    QWEN4_EXP_QSA_CACHE_GROUP: 256,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP: 64,
}


def _qsa_config(*, kernel_page_size: int | None, max_bs: int, spec: int) -> AttnConfig:
    component = MHAConfig(
        backend_name="mha",
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=8,
        attn_tp_size=1,
    )
    return AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=kernel_page_size,
        context_len=1024,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        pd_disaggregation_enabled=False,
        speculative_num_steps=0,
        speculative_num_draft_tokens=spec,
        is_draft=False,
        draft_block_decode=False,
        components=(component,),
    )


def _qsa_router(
    *, kernel_page_size: int | None, max_bs: int, spec: int
) -> CacheGroupRouter:
    config = _qsa_config(kernel_page_size=kernel_page_size, max_bs=max_bs, spec=spec)
    router = attention_registry.create_paged_router(
        config, AttentionArch.MHA, backend_name="qsa"
    )
    router.set_cache_pool(
        make_mha_pool_for_groups(
            (CacheGroupSpec(FULL_ATTENTION, "full_history", 256, 1, replayable=False),),
            device="cpu",
        )
    )
    router.init_cuda_graph_state(max_bs)
    return router


def _qsa_root(
    *, kernel_page_size: int | None, max_bs: int, spec: int, is_draft: bool
) -> Qwen4ExpBackend:
    config = _qsa_config(kernel_page_size=kernel_page_size, max_bs=max_bs, spec=spec)
    config.is_draft = is_draft
    router = attention_registry.create_paged_router(
        config, AttentionArch.MHA, backend_name="qsa"
    )
    pool = make_qsa_pool_for_layers(
        device="cpu",
        layer_ids=(3,),
        field_layer_offset=0,
        num_layers=4,
        num_lcm_blocks=7,
        kv_head_dim=8,
        enable_memory_saver=False,
    )
    backend = Qwen4ExpBackend(config, router, None, QSAIndexerBackend(config, router))
    backend.set_cache_pool(pool)
    backend.init_cuda_graph_state(max_bs)
    return backend


def _qsa_extend_round(
    router: CacheGroupRouter,
    block_tables: dict,
    seq_lens: list[int],
    *,
    query_lengths: list[int],
) -> None:
    bs = len(seq_lens)
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    lengths = torch.tensor(query_lengths, dtype=torch.int32)
    router.init_forward_metadata(
        bs,
        bs,
        torch.arange(1, bs + 1, dtype=torch.int32),
        seq_lens,
        ForwardMode.EXTEND,
        block_tables=block_tables,
        extend_seq_lens=lengths,
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens=seq_lens - lengths,
        extend_prefix_lens_cpu=seq_lens - lengths,
        extend_replay_lens_cpu=torch.zeros_like(seq_lens),
        extend_prompt_lens_cpu=seq_lens,
        extend_with_prefix=True,
        query_shard=None,
        block_tables_cpu={},
    )


class _LinearStateChild:
    """Stands in for the GDN child (GPU kernels), which this test never calls."""

    def register_step_counter(self, step_counter) -> None:
        # The hybrid wrapper records the PD step; the child must not record again.
        self.step_counter = step_counter


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize(
    ("mode", "query_width"),
    [
        (ForwardMode.EXTEND, 1),
        (ForwardMode.DECODE, 4),
        (ForwardMode.DECODE, 1),
    ],
)
def test_qsa_dispatch_uses_router_slots_and_records_one_pd_step(
    monkeypatch: pytest.MonkeyPatch,
    hybrid: bool,
    mode: ForwardMode,
    query_width: int,
) -> None:
    router = _qsa_router(kernel_page_size=64, max_bs=4, spec=4)
    raw = torch.tensor([[3], [5]], dtype=torch.int32)
    tables = {gid: raw for gid in _QSA_GROUP_GRANULARITIES}
    lengths = [5, 9]
    if mode.is_decode():
        router.refresh_decode_metadata(
            2,
            2,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.int32),
            forward_mode=mode,
            block_tables=tables,
            num_extends=0,
            for_graph_replay=False,
        )
        kv_width = 4
    else:
        _qsa_extend_round(
            router,
            tables,
            seq_lens=lengths,
            query_lengths=[query_width] * len(lengths),
        )
        kv_width = 1
    attention = (
        HybridLinearAttnBackend(router, _LinearStateChild(), [3]) if hybrid else router
    )
    backend = Qwen4ExpBackend(
        _qsa_config(kernel_page_size=64, max_bs=4, spec=4), attention, None, None
    )
    events = []
    backend.register_step_counter(
        SimpleNamespace(record_cache=lambda: events.append("cache_step"))
    )
    layer = PagedAttention(
        num_heads=2,
        head_dim=8,
        scaling=0.5,
        num_kv_heads=1,
        layer_id=3,
        logit_cap=0.0,
        v_head_dim=8,
        sliding_window_size=-1,
        rotary_emb=None,
        qk_norm=None,
    )
    layer.bind_cache_group(FULL_ATTENTION)
    pool = SimpleNamespace()
    ctx = SimpleNamespace(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=2,
        forward_mode=mode,
        draft_narrowing=object() if query_width < kv_width else None,
    )
    queries = torch.zeros((2 * query_width, 16))
    topk = torch.zeros((2 * query_width, 4), dtype=torch.int32)

    def sparse(q, actual_layer, actual_pool, indices, actual_ctx, gate):
        events.append("attention")
        assert gate is None
        assert actual_layer is layer
        assert actual_pool is pool
        assert actual_ctx is ctx
        assert indices is topk
        assert q.shape[0] == 2 * query_width
        return q.clone()

    expected = [
        block * 256 + position
        for block, length in zip((3, 5), lengths, strict=True)
        for position in range(length - kv_width, length)
    ]
    assert backend.forward_write_locations(layer, mode).tolist() == expected
    monkeypatch.setattr(router.leaves[FULL_ATTENTION], "_sparse_attention", sparse)
    output = layer(
        queries,
        None,
        None,
        None,
        ctx,
        record_kv_cache=None,
        topk_indices=topk,
    )
    assert output.shape == queries.shape
    # The prologue wrote the KV before attention, so the cache step records first.
    assert events == (
        ["cache_step", "attention"] if mode.is_extend() else ["attention"]
    )


@pytest.mark.parametrize(
    ("path", "budget_mb"), [("auto", 256), ("stream", 1), ("logits", 0)]
)
def test_qwen4_exp_qsa_forwards_topk_policy(monkeypatch, path, budget_mb) -> None:
    indexer, _, _, compressed, _ = _qsa_cache_test_indexer("cpu")
    query = torch.empty(8, 4, indexer.index_head_dim)
    positions = torch.arange(8)
    requests = torch.zeros(8, dtype=torch.int32)
    complete = torch.ones(8, dtype=torch.int32)
    table = torch.ones(1, 1, dtype=torch.int32)
    output = torch.empty(8, indexer.token_topk + indexer.compress_ratio - 1)
    calls = []

    def select_blocks(*args, **kwargs):
        calls.append(kwargs)
        return torch.zeros(8, indexer.block_topk, dtype=torch.int32)

    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", path)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", str(budget_mb))
    backend = _qsa_root(
        kernel_page_size=64, max_bs=4, spec=4, is_draft=False
    ).indexer_backend
    monkeypatch.setattr(qsa_indexer_module, "qwen4_exp_qsa_block_topk", select_blocks)
    monkeypatch.setattr(
        qsa_indexer_module,
        "qwen4_exp_qsa_selected_slots",
        lambda *args, **kwargs: output,
    )
    selection = indexer._select(
        query,
        positions,
        requests,
        table,
        table,
        compressed,
        full_page_size=64,
        complete_blocks=complete,
        queries_per_request=8,
        defer_slots=False,
        live_page_counts=None,
        backend=backend,
    )
    assert selection.selected_slots is output
    assert selection.selected_blocks.shape == (8, indexer.block_topk)
    assert selection.block_size == indexer.compress_ratio
    assert len(calls) == 1
    assert calls[0]["path"] == path
    # The backend's budget: the env value, raised to one decode step's scores.
    assert calls[0]["max_logits_bytes"] == backend.scores_budget_bytes()
    assert backend.scores_budget_bytes() >= budget_mb << 20
    assert calls[0]["queries_per_request"] == 8
    assert calls[0]["live_page_counts"] is None


def test_qsa_deferred_slots_stay_with_the_eager_target_forward() -> None:
    # An exact-size graph break has an active forward but no padding.
    # A padded eager break has real rows without a captured graph.
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=2,
        output_layout=ForwardOutputLayout(2, 2, 0, 1),
        input_num_tokens=7,
        forward_mode=ForwardMode.EXTEND,
    )
    query = torch.empty(7, 2, 8)

    def can_defer(*, draft, share):
        return qsa_indexer_module._can_defer_slots(
            ctx, query, is_draft=draft, share_topk=share
        )

    assert can_defer(draft=False, share=False)
    with active_forward(ctx):
        assert not can_defer(draft=False, share=False)
    with eager_padded_forward(7, 8):
        assert not can_defer(draft=False, share=False)
    assert not can_defer(draft=True, share=False)
    assert not can_defer(draft=False, share=True)
    assert can_defer(draft=False, share=False)


def test_qwen4_exp_qsa_publishes_and_reuses_backend_topk(monkeypatch) -> None:
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.layer_id = 3
    indexer.share_topk_for_mtp_iteration = True
    indexer.compressed_token_page_size = 256
    indexer.recent_page_size = 64
    indexer.compress_ratio = 4

    backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=1, is_draft=False)
    router = backend.attention_backend
    raw = torch.tensor([[3], [5]], dtype=torch.int32)
    _qsa_extend_round(
        backend,
        {gid: raw for gid in _QSA_GROUP_GRANULARITIES},
        seq_lens=[8, 9],
        query_lengths=[1, 1],
    )
    logical = torch.tensor([7, 8])
    requests = torch.tensor([0, 1])
    cache_locs = torch.tensor([1, 2], dtype=torch.int32)
    updates = []
    cache_accesses = []
    prepare_calls = []
    pool = SimpleNamespace(
        layerwise_load_tracker=SimpleNamespace(
            wait_for_layer=lambda layer_id: cache_accesses.append(("wait", layer_id))
        )
    )

    indexer._project_qk_raw = lambda hidden: (
        torch.zeros((2, 1)),
        torch.ones((2, 1, 1)),
    )

    def fields(actual_pool):
        assert actual_pool is pool
        cache_accesses.append(("fields", indexer.layer_id))
        return None, torch.empty(0), None

    indexer.cache_fields = fields
    stacks = router.stacks
    metadata = backend.indexer_backend.metadata_for(ForwardMode.EXTEND)
    qsa_table = metadata.qsa_block_table
    recent_table = metadata.recent_block_table
    prepared = QSALayout(
        seq_lens=torch.tensor([8, 9], dtype=torch.int32),
        logical_positions=logical,
        request_indices=requests,
        qsa_locs=cache_locs,
        recent_locs=cache_locs,
        complete_blocks=torch.ones(2, dtype=torch.int32),
        queries_per_request=1,
        qsa_page_table=qsa_table,
        full_page_table=stacks.table(FULL_ATTENTION, 2),
        full_kernel_page_size=64,
        reset_draft_tags=None,
        accepted_write_mask=None,
    )

    def prepare(*args, **kwargs):
        prepare_calls.append((args, kwargs))
        return prepared

    monkeypatch.setattr(qsa_indexer_module, "qsa_forward_layout", prepare)

    def write_and_compress(*args, **kwargs):
        updates.append((args, kwargs))
        return torch.zeros((2, 1, 1)) if kwargs["query"] is not None else None

    indexer._write_and_compress = write_and_compress

    selections = []
    blocks = torch.zeros((2, 1), dtype=torch.int32)
    indexer._select = lambda *args, **kwargs: (
        selections.append((args, kwargs)) or QSASelection(rows, blocks, 4)
    )
    ctx = SimpleNamespace(
        bs=2,
        num_extends=2,
        forward_mode=ForwardMode.EXTEND,
        draft_narrowing=None,
        attn_backend=backend,
        token_to_kv_pool=pool,
    )

    actual = indexer(torch.zeros((2, 4)), torch.tensor([7, 8]), ctx)

    torch.testing.assert_close(actual, rows)
    # The MTP-shared selection is published on the router, not the context.
    torch.testing.assert_close(router.sparse_topk.decode, rows)
    assert router.sparse_topk.qsa_selection.selected_blocks is blocks
    assert cache_accesses == [("wait", 3), ("fields", 3)]
    assert len(updates) == 1
    assert updates[0][1]["query"] is not None
    assert len(selections) == 1
    # QSA uses its own normalized block IDs without attention-page expansion.
    assert qsa_table[:, :1].tolist() == [[3], [5]]
    assert recent_table[:, :1].tolist() == [[3], [5]]
    assert selections[0][0][3] is qsa_table
    assert selections[0][1]["queries_per_request"] == 1
    assert torch.equal(selections[0][0][4], stacks.table(FULL_ATTENTION, 2))
    assert prepare_calls[0][1] == {
        "compressed_token_page_size": 256,
        "recent_page_size": 64,
        "compress_ratio": 4,
        "reset_draft_tags": None,
        "accepted_seq_lens": None,
    }

    def fail_selection(*args, **kwargs):
        raise AssertionError("top-k selection must be skipped")

    indexer._select = fail_selection
    actual = indexer(torch.zeros((2, 4)), torch.tensor([9, 10]), ctx)

    torch.testing.assert_close(actual, rows)
    assert cache_accesses == [
        ("wait", 3),
        ("fields", 3),
        ("wait", 3),
        ("fields", 3),
    ]
    assert len(updates) == 2
    assert updates[1][1]["query"] is None


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("projected", [False, True])
def test_qsa_forward_uses_indexer_verify_state_without_model_binding(
    monkeypatch,
    hybrid,
    projected,
) -> None:
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.layer_id = 3
    indexer.share_topk_for_mtp_iteration = False
    indexer.compressed_token_page_size = 256
    indexer.recent_page_size = 64
    indexer.compress_ratio = 4
    pool = SimpleNamespace(layerwise_load_tracker=None)
    indexer.cache_fields = lambda pool: (None, torch.empty(0), None)
    indexer._project_qk_raw = lambda hidden: (hidden, hidden[:, None, :])
    selection_widths = []

    def select(q, *args, **kwargs):
        selection_widths.append(kwargs["queries_per_request"])
        selected = torch.zeros((q.shape[0], 1), dtype=torch.int32)
        return QSASelection(selected, selected, 4)

    indexer._select = select
    draft_scratch = tuple(torch.empty(2) for _ in range(3))
    indexer.draft_scratch = lambda *args: draft_scratch
    prepared = SimpleNamespace(
        logical_positions=torch.arange(8),
        request_indices=torch.zeros(8, dtype=torch.int64),
        qsa_locs=torch.ones(8, dtype=torch.int32),
        recent_locs=torch.ones(8, dtype=torch.int32),
        complete_blocks=torch.ones(8, dtype=torch.int32),
        queries_per_request=None,
        qsa_page_table=torch.ones((2, 1), dtype=torch.int32),
        full_page_table=torch.ones((2, 1), dtype=torch.int32),
        full_kernel_page_size=64,
        accepted_write_mask=None,
    )
    monkeypatch.setattr(
        qsa_indexer_module, "qsa_forward_layout", lambda *args, **kwargs: prepared
    )
    verify_scratch = tuple(torch.empty(8) for _ in range(4))
    verify_calls = []

    def staging(layer_id, bs):
        verify_calls.append((layer_id, bs))
        return verify_scratch

    target_backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=4, is_draft=False)
    if hybrid:
        target_backend.attention_backend = HybridLinearAttnBackend(
            target_backend.attention_backend, SimpleNamespace(), [3]
        )
    target_backend.indexer_backend.verify_staging_buffers = staging
    draft_backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=1, is_draft=True)
    ordinary_backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=1, is_draft=False)
    writes = []

    def write(*args, **kwargs):
        writes.append(kwargs)
        return kwargs["query"]

    indexer._write_and_compress = write
    for backend, rows, mode, num_extends in (
        (target_backend, 8, ForwardMode.DECODE, 0),
        (draft_backend, 2, ForwardMode.DECODE, 0),
        (target_backend, 8, ForwardMode.DECODE, 0),
        (target_backend, 5, ForwardMode.MIXED, 1),
        (ordinary_backend, 2, ForwardMode.DECODE, 0),
    ):
        prepared.queries_per_request = rows // 2 if mode.is_decode() else None
        ctx = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=pool,
            bs=2,
            num_extends=num_extends,
            output_layout=ForwardOutputLayout(
                num_extends, num_extends, 2 - num_extends, 1
            ),
            input_num_tokens=rows,
            forward_mode=mode,
        )
        hidden = torch.ones((rows, 4))
        assert indexer.can_overlap(ctx, num_rows=rows) == (
            backend is target_backend and mode.is_decode()
        )
        assert not indexer.can_overlap(ctx, num_rows=rows + 1)
        if projected:
            raw_q, token_k = indexer._project_qk_raw(hidden)
            result = indexer.forward_projected(raw_q, token_k, torch.arange(rows), ctx)
        else:
            result = indexer(hidden, torch.arange(rows), ctx)
        assert result.shape == (rows, 1)

    single_request_ctx = ForwardContext(
        attn_backend=ordinary_backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        input_num_tokens=8,
        forward_mode=ForwardMode.EXTEND,
    )
    prepared.queries_per_request = 8
    result = indexer(torch.ones((8, 4)), torch.arange(8), single_request_ctx)
    assert result.shape == (8, 1)

    assert verify_calls == [(3, 2), (3, 2), (3, 1)]
    assert selection_widths == [4, 1, 4, None, 1, 8]
    assert writes[0]["stage_verify_buffers"] is verify_scratch
    assert writes[1]["stage_verify_buffers"] is None
    assert writes[1]["draft_scratch"] is draft_scratch
    assert writes[1]["stage_draft"]
    assert writes[2]["stage_verify_buffers"] is verify_scratch
    assert writes[3]["stage_verify_buffers"] is verify_scratch
    assert writes[3]["recent_request_limit"] == 1
    assert writes[4]["stage_verify_buffers"] is None
    assert not writes[4]["stage_draft"]
    assert draft_backend.indexer_backend._verify_state is None
    ctx.attn_backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=4, is_draft=False)
    with pytest.raises(RuntimeError, match="must be preallocated"):
        indexer(torch.ones((8, 4)), torch.arange(8), ctx)
    ctx.forward_mode = ForwardMode.EXTEND
    ctx.num_extends = ctx.bs
    ctx.output_layout = ForwardOutputLayout(ctx.bs, ctx.bs, 0, 1)
    indexer(torch.ones((2, 4)), torch.arange(2), ctx)
    assert writes[-1]["stage_verify_buffers"] is None


def test_qwen4_exp_qsa_reuses_per_forward_metadata_across_layers(monkeypatch) -> None:
    backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=1, is_draft=False)
    raw = torch.tensor([[3], [5]], dtype=torch.int32)
    _qsa_extend_round(
        backend,
        {gid: raw for gid in _QSA_GROUP_GRANULARITIES},
        seq_lens=[8, 12],
        query_lengths=[4, 4],
    )
    ctx = SimpleNamespace(
        bs=2,
        forward_mode=ForwardMode.EXTEND,
        attn_backend=backend,
    )
    outputs = (
        torch.tensor([4, 5, 6, 7, 8, 9, 10, 11]),
        torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.tensor([1, 1, 1, 2, 2, 2, 2, 3], dtype=torch.int32),
    )
    launches = []

    def prepare(*args, **kwargs):
        launches.append((args, kwargs))
        kwargs["draft_logical_positions"].fill_(torch.iinfo(torch.int64).min)
        return outputs

    monkeypatch.setattr(qsa_metadata_module, "qwen4_exp_qsa_prepare_metadata", prepare)
    first_tags = torch.zeros((2, 4), dtype=torch.int64)
    second_tags = torch.zeros_like(first_tags)

    first = qsa_forward_layout(
        ctx,
        8,
        compressed_token_page_size=256,
        recent_page_size=64,
        compress_ratio=4,
        reset_draft_tags=first_tags,
        accepted_seq_lens=None,
    )
    second = qsa_forward_layout(
        ctx,
        8,
        compressed_token_page_size=256,
        recent_page_size=64,
        compress_ratio=4,
        reset_draft_tags=second_tags,
        accepted_seq_lens=None,
    )

    assert second is first
    assert backend.sparse_topk.qsa_metadata is first
    assert len(launches) == 1
    assert torch.all(first_tags == torch.iinfo(torch.int64).min)
    assert torch.all(second_tags == torch.iinfo(torch.int64).min)


def test_qwen4_exp_qsa_pure_verify_skips_recent_write(monkeypatch) -> None:
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.recent_page_size = 64
    indexer.compress_ratio = 4
    indexer.compressed_token_page_size = 256
    indexer.k_layernorm = SimpleNamespace(
        gemma_weight=torch.ones(8), variance_epsilon=1e-6
    )
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.ones((32, 8)),
        is_neox_style=True,
        mrope_section=None,
        mrope_interleaved=False,
    )
    indexer.cache_fields = lambda pool: (
        torch.empty((2, 4, 1, 8)),
        torch.empty((2, 64, 1, 8)),
        torch.empty((2, 3), dtype=torch.int64),
    )
    compression_calls = []
    monkeypatch.setattr(
        qsa_indexer_module,
        "qwen4_exp_qsa_compress_and_store",
        lambda *args, **kwargs: compression_calls.append((args, kwargs)),
    )

    def fail_recent_write(*args, **kwargs):
        raise AssertionError("pure target verification must not launch recent-write")

    monkeypatch.setattr(
        qsa_indexer_module,
        "qwen4_exp_qsa_recent_write",
        fail_recent_write,
    )
    logical = torch.arange(4, dtype=torch.int64)
    indexer._write_and_compress(
        torch.randn(4, 1, 8),
        logical,
        logical,
        torch.zeros(4, dtype=torch.int64),
        (256 + logical).to(torch.int32),
        (64 + logical).to(torch.int32),
        object(),
        recent_request_limit=0,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    assert len(compression_calls) == 1


class _IdentityProjection(torch.nn.Module):
    def forward(self, hidden):
        return hidden, None


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.DECODE]
)
def test_qwen4_exp_draft_attention_preserves_rows_and_cache_context(
    sparse, narrow, mode
) -> None:
    # The real layer is built on CPU; its projections, indexer and attention are
    # replaced below so the test sees only the row selection in self_attention.
    layer = qwen4_exp_nextn.Qwen4ExpDraftAttentionDecoderLayer(
        _tiny_ple_config(
            num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[]
        ),
        Mapping(rank=0, world_size=1),
        0,
        None,
        "mtp.layers.0.self_attn",
        None,
        enable_fp8_attn_proj=False,
    )
    q = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    k, v = q + 100, q + 200
    topk = torch.arange(12, dtype=torch.int32).reshape(6, 2)
    events = []
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=2 if mode.is_extend() else (1 if mode.is_mixed() else 0),
        output_layout=ForwardOutputLayout(
            2 if mode.is_extend() else 1 if mode.is_mixed() else 0,
            2 if mode.is_extend() else 1 if mode.is_mixed() else 0,
            0 if mode.is_extend() else 1 if mode.is_mixed() else 2,
            1,
        ),
        input_num_tokens=6,
        forward_mode=mode,
        capture_hidden_mode=None,
        decode_input_ids=None,
        global_num_tokens=None,
        global_bs=None,
        all_decode_or_idle=mode.is_decode(),
        all_extend=mode.is_extend(),
        collective_num_tokens=None,
        collective_global_num_tokens=None,
        gather_ids=torch.tensor([1, 4]),
        draft_narrowing=(
            SimpleNamespace(publish_accepted_prefix=lambda: events.append("publish"))
            if narrow
            else None
        ),
        target_capture_sink=None,
    )
    layer._project_qkv = lambda hidden: (q, k, v, None)
    layer.indexer = (lambda hidden, positions, context: topk) if sparse else None
    layer.o_proj = _IdentityProjection()
    attn_mode = ForwardMode.DECODE if narrow and not sparse else mode
    round_ctx = ctx

    class _Attention(torch.nn.Module):
        attend_live_rows = PagedAttention.attend_live_rows

        def prologue(self, query, keys, values, positions, context):
            events.append("prologue")
            # Narrowing discards only queries: the whole catch-up KV window is written.
            assert keys is k and values is v
            assert context.forward_mode == attn_mode
            return SimpleNamespace(q=query, k=None, v=None)

        def forward(self, q, k, v, positions, ctx, **kwargs):
            events.append("attention")
            assert (k is None) == narrow and (v is None) == narrow
            assert ctx.forward_mode == attn_mode
            if narrow and not sparse:
                assert kwargs == {"record_kv_cache": not mode.is_decode_or_idle()}
            else:
                assert ctx is round_ctx
                indices = kwargs["topk_indices"]
                if sparse:
                    torch.testing.assert_close(
                        indices, topk[[1, 4]] if narrow else topk
                    )
                else:
                    assert indices is None
            return q

    layer.attn = _Attention()
    output = layer.self_attention(torch.arange(6), q, ctx)
    torch.testing.assert_close(output, q[[1, 4]] if narrow else q)
    assert ctx.forward_mode == mode
    assert events == (["publish", "prologue", "attention"] if narrow else ["attention"])


def test_qwen4_exp_nextn_compacts_context_topk_for_mtp_decode() -> None:
    rows = torch.arange(6 * 4, dtype=torch.int32).reshape(6, 4)

    prefill_topk, decode_topk = (
        qwen4_exp_nextn.Qwen4ExpForCausalLMNextN.prepare_dsa_topk_for_mtp_decode(
            (None, rows),
            torch.tensor([2, 5], dtype=torch.int32),
            num_prefill_rows=1,
        )
    )

    assert prefill_topk is None
    torch.testing.assert_close(decode_topk, rows[[2, 5]])


def _qsa_cache_test_indexer(device: str = "cuda"):
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_head_dim = 2
    indexer.compress_ratio = 4
    indexer.compressed_token_page_size = 256
    indexer.recent_page_size = 64
    indexer.token_topk = 8
    indexer.block_topk = 2
    indexer.k_layernorm = SimpleNamespace(
        gemma_weight=torch.ones(2, device=device),
        variance_epsilon=0.0,
    )
    # Identity neox RoPE table: cos == 1, sin == 0 for every position.
    # Sized to cover the 1000 sentinel used by the request-isolation test.
    identity_cache = torch.zeros(1024, 2, device=device)
    identity_cache[:, 0] = 1.0
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=identity_cache,
        is_neox_style=True,
        rotary_dim=2,
        mrope_section=None,
    )
    raw = torch.zeros((3, 4, 1, 2), dtype=torch.float32, device=device)
    compressed = torch.zeros((3, 64, 1, 2), dtype=torch.float32, device=device)
    rope_positions = torch.zeros((3, 3), dtype=torch.int64, device=device)
    indexer.cache_fields = lambda pool: (raw, compressed, rope_positions)
    indexer._draft_scratch = {}
    return indexer, SimpleNamespace(), raw, compressed, rope_positions


def _qsa_norm(values: torch.Tensor) -> torch.Tensor:
    """Reference Gemma RMSNorm with unit weight and zero epsilon."""

    return values * torch.rsqrt((values * values).mean())


def test_qsa_project_keeps_queries_and_keys_raw() -> None:
    class Projection(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states, None

    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = 2
    indexer.index_kv_heads = 1
    indexer.index_head_dim = 2
    indexer.index_qk_proj = Projection()
    projected = torch.arange(12, dtype=torch.float32).reshape(2, 6)

    query, raw_key = indexer._project_qk_raw(projected)

    torch.testing.assert_close(query, projected[:, :4])
    torch.testing.assert_close(raw_key, projected[:, 4:].reshape(2, 1, 2))


@_requires_cuda
def test_qwen4_exp_qsa_compresses_across_chunks_with_recent_raw_keys() -> None:
    device = "cuda"
    indexer, pool, raw, compressed, rope_cache = _qsa_cache_test_indexer(device)

    first_positions = torch.tensor([0, 1], dtype=torch.long, device=device)
    first_keys = torch.stack((first_positions, first_positions * 2), dim=1).view(
        -1, 1, 2
    )
    indexer._write_and_compress(
        first_keys,
        first_positions,
        first_positions,
        torch.zeros(2, dtype=torch.long, device=device),
        256 + first_positions.to(torch.int32),
        64 + first_positions.to(torch.int32),
        pool,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    second_positions = torch.arange(2, 8, dtype=torch.long, device=device)
    second_keys = torch.stack((second_positions, second_positions * 2), dim=1).view(
        -1, 1, 2
    )
    indexer._write_and_compress(
        second_keys,
        second_positions,
        second_positions,
        torch.zeros(6, dtype=torch.long, device=device),
        256 + second_positions.to(torch.int32),
        64 + second_positions.to(torch.int32),
        pool,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    expected_recent = torch.tensor([[4.0, 8.0], [5.0, 10.0], [6.0, 12.0], [7.0, 14.0]])
    torch.testing.assert_close(raw[1, :, 0].cpu(), expected_recent)
    torch.testing.assert_close(
        compressed[1, 0, 0].cpu(), _qsa_norm(torch.tensor([1.5, 3.0]))
    )
    torch.testing.assert_close(
        compressed[1, 1, 0].cpu(), _qsa_norm(torch.tensor([5.5, 11.0]))
    )
    torch.testing.assert_close(rope_cache[1].cpu(), torch.full((3,), 4))


@_requires_cuda
def test_qwen4_exp_qsa_draft_scratch_spans_compression_boundaries() -> None:
    device = "cuda"
    indexer, pool, raw, compressed, _ = _qsa_cache_test_indexer(device)

    committed_positions = torch.arange(3, dtype=torch.long, device=device)
    committed_keys = torch.stack(
        (
            committed_positions.to(torch.float32) + 1,
            (committed_positions.to(torch.float32) + 1).square(),
        ),
        dim=1,
    ).view(-1, 1, 2)
    indexer._write_and_compress(
        committed_keys,
        committed_positions,
        committed_positions,
        torch.zeros(3, dtype=torch.long, device=device),
        256 + committed_positions.to(torch.int32),
        64 + committed_positions.to(torch.int32),
        pool,
        stage_verify_buffers=None,
        stage_draft=False,
    )
    raw[1, 3, 0] = -99
    scratch = indexer.draft_scratch(1, committed_keys.dtype, committed_keys.device)

    for value in range(3, 8):
        logical = torch.tensor([value], dtype=torch.long, device=device)
        scalar = logical.to(torch.float32) + 1
        token_k = torch.stack((scalar, scalar.square()), dim=1).view(1, 1, 2)
        indexer._write_and_compress(
            token_k,
            logical,
            logical,
            torch.zeros(1, dtype=torch.long, device=device),
            256 + logical.to(torch.int32),
            64 + logical.to(torch.int32),
            pool,
            draft_scratch=scratch,
            stage_draft=True,
            stage_verify_buffers=None,
        )

    torch.testing.assert_close(
        raw[1, :, 0].float().cpu(),
        torch.tensor([[1.0, 1.0], [2.0, 4.0], [3.0, 9.0], [-99.0, -99.0]]),
    )
    first_group = torch.tensor([[1.0, 1.0], [2.0, 4.0], [3.0, 9.0], [4.0, 16.0]])
    second_group = torch.tensor([[5.0, 25.0], [6.0, 36.0], [7.0, 49.0], [8.0, 64.0]])
    torch.testing.assert_close(
        compressed[1, 0, 0].cpu(), _qsa_norm(first_group.mean(dim=0))
    )
    torch.testing.assert_close(
        compressed[1, 1, 0].cpu(), _qsa_norm(second_group.mean(dim=0))
    )


@_requires_cuda
def test_qwen4_exp_qsa_draft_mask_blocks_rejected_cache_writes() -> None:
    device = "cuda"
    indexer, pool, raw, compressed, _ = _qsa_cache_test_indexer(device)
    committed_positions = torch.arange(4, dtype=torch.long, device=device)
    committed_keys = (
        torch.stack(
            (committed_positions + 1, (committed_positions + 1).square()), dim=1
        )
        .to(torch.float32)
        .view(-1, 1, 2)
    )
    indexer._write_and_compress(
        committed_keys,
        committed_positions,
        committed_positions,
        torch.zeros(4, dtype=torch.long, device=device),
        256 + committed_positions.to(torch.int32),
        64 + committed_positions.to(torch.int32),
        pool,
        stage_verify_buffers=None,
        stage_draft=False,
    )
    compressed[1, 1, 0] = -77

    candidates = torch.arange(4, 8, dtype=torch.long, device=device)
    candidate_keys = (
        torch.stack((candidates + 1, (candidates + 1).square()), dim=1)
        .to(torch.float32)
        .view(-1, 1, 2)
    )
    indexer._write_and_compress(
        candidate_keys,
        candidates,
        candidates,
        torch.zeros(4, dtype=torch.long, device=device),
        256 + candidates.to(torch.int32),
        64 + candidates.to(torch.int32),
        pool,
        write_mask=torch.tensor([True, False, False, False], device=device),
        stage_verify_buffers=None,
        stage_draft=False,
    )

    torch.testing.assert_close(
        raw[1, :, 0].float().cpu(),
        torch.tensor([[5.0, 25.0], [2.0, 4.0], [3.0, 9.0], [4.0, 16.0]]),
    )
    torch.testing.assert_close(compressed[1, 1, 0].cpu(), torch.full((2,), -77.0))


@_requires_cuda
def test_qwen4_exp_qsa_does_not_mix_adjacent_requests() -> None:
    device = "cuda"
    indexer, pool, raw, compressed, rope_cache = _qsa_cache_test_indexer(device)
    raw[2, 0, 0] = 100
    raw[2, 1, 0] = 101
    rope_cache[2] = 1000
    logical = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device)
    requests = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=device)
    keys = logical.to(torch.float32).view(-1, 1, 1).expand(-1, 1, 2).clone()
    qsa_locs = torch.tensor([256, 257, 514, 515], dtype=torch.int32, device=device)
    recent_locs = torch.tensor([64, 65, 130, 131], dtype=torch.int32, device=device)

    indexer._write_and_compress(
        keys,
        logical,
        logical,
        requests,
        qsa_locs,
        recent_locs,
        pool,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    torch.testing.assert_close(
        compressed[2, 0, 0].cpu(), _qsa_norm(torch.tensor([51.5, 51.5]))
    )


@_requires_cuda
@pytest.mark.parametrize("defer_slots", [False, True])
def test_qwen4_exp_qsa_select_slots_matches_reference(defer_slots) -> None:
    device = "cuda"
    indexer, pool, _, _, _ = _qsa_cache_test_indexer(device)
    # The scoring dot product needs head_dim >= 8, and the streaming block
    # top-k needs a power-of-two block_topk of at least 64.
    indexer.index_head_dim = 16
    indexer.block_topk = 64
    indexer.token_topk = 256
    compressed = torch.zeros((3, 64, 1, 16), dtype=torch.float32, device=device)
    torch.manual_seed(31)
    q = torch.randn(2, 3, 16, device=device)
    logical = torch.tensor([21, 10], dtype=torch.long, device=device)
    requests = torch.tensor([0, 1], dtype=torch.long, device=device)
    qsa_page_table = torch.tensor([[1], [2]], dtype=torch.int32, device=device)
    full_page_size = 8
    full_page_table = torch.tensor(
        [[3, 7, 11], [13, 17, 19]], dtype=torch.int32, device=device
    )
    ratio = indexer.compress_ratio
    complete = (logical + 1) // ratio

    selection = indexer._select(
        q,
        logical,
        requests,
        qsa_page_table,
        full_page_table,
        compressed,
        full_page_size=full_page_size,
        complete_blocks=complete.to(torch.int32),
        queries_per_request=1,
        defer_slots=defer_slots,
        live_page_counts=None,
        backend=_qsa_root(
            kernel_page_size=64, max_bs=4, spec=4, is_draft=False
        ).indexer_backend,
    )
    selected = physical_slots(selection.selected_slots)
    for row in range(2):
        count = int(complete[row])
        assert set(selection.selected_blocks[row, :count].tolist()) == set(range(count))

    # Only blocks before ``complete_blocks`` hold valid compressed keys, so
    # the selection is deterministic; compare selected token sets per row
    # because the streaming top-k does not preserve score order.
    assert selected.dtype == torch.int32
    assert selected.shape == (2, indexer.token_topk + ratio - 1)
    for row in range(2):
        blocks = torch.arange(int(complete[row]), device=device)
        block_tokens = (
            blocks.unsqueeze(-1) * ratio + torch.arange(ratio, device=device)
        ).reshape(-1)
        suffix_values = complete[row] * ratio + torch.arange(ratio - 1, device=device)
        suffix_values = suffix_values[suffix_values <= logical[row]]
        logical_tokens = torch.cat((block_tokens, suffix_values))
        pages = full_page_table[row].index_select(0, logical_tokens // full_page_size)
        expected = (
            (pages * full_page_size + logical_tokens % full_page_size)
            .sort()
            .values.to(torch.int32)
        )
        got = selected[row][selected[row] >= 0].sort().values
        torch.testing.assert_close(got, expected)


class _EmbeddingOnlyDraft(torch.nn.Module):
    """CPU stand-in for transformer weights; real heads handle the logits."""

    def __init__(self, config, mapping, quant_config, prefix):
        super().__init__()
        self.qsa_indexers = []
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)


class _HeadOnlyTarget(BaseCausalLM):
    model_cls = _EmbeddingOnlyDraft


def test_mtp_fc_hidden_reaches_the_gemm_registry_as_rows_of_streams(
    monkeypatch, tmp_path
):
    """The draft's fc_hidden projects every residual stream of every token:
    ``gemm.mm`` must see ``[tokens * hc_count, hidden]``, a 2-D activation, since
    only 2-D rows select the decode kernels (a 3-D one ends on hipBLASLt with
    the batch as its row count)."""
    mapping = Mapping(rank=0, world_size=1)
    config = PretrainedConfig(
        hc_count=4,
        hidden_size=4,
        vocab_size=8,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        draft_moe_quantization="none",
    )
    monkeypatch.setattr(qwen4_exp_nextn, "Qwen4ExpDraftModel", _EmbeddingOnlyDraft)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    draft = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(config, mapping).to(
        device="cuda", dtype=torch.bfloat16
    )
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(
            *shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    with torch.no_grad():
        for layer in (draft.fc_embedding, draft.fc_hidden):
            layer.weight.copy_(randn(*layer.weight.shape))
    tokens = 3
    embedded = randn(tokens, 4)
    captured = randn(tokens, 4 * 4)

    capture = ShapeCapture.get()
    capture.clear()
    capture.enabled = True
    try:
        fused = draft._fuse_inputs(embedded, captured)
    finally:
        capture.enabled = False
    path = tmp_path / "shapes.json"
    capture.dump(path)
    capture.clear()
    rows = sorted(
        record["shape_params"]["M"] for record in json.loads(path.read_text())
    )
    assert rows == [tokens, tokens * 4]

    streams = draft.pre_fc_norm_hidden(captured).unflatten(-1, (4, 4))
    expected = torch.nn.functional.linear(
        streams, draft.fc_hidden.weight
    ) + torch.nn.functional.linear(
        draft.pre_fc_norm_embedding(embedded), draft.fc_embedding.weight
    ).unsqueeze(
        -2
    )
    torch.testing.assert_close(fused, expected.flatten(-2), atol=2**-6, rtol=2**-7)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused kernel is GPU-only"
)
@pytest.mark.parametrize("rows", [4, 16, 17])
def test_mtp_decode_step_fuses_its_inputs_up_to_the_kernel_rows(monkeypatch, rows):
    """A decode step of at most ``MTP_FUSE_INPUTS_MAX_ROWS`` rows (the first
    step of 4 requests has 16) gets its fused input from the one-launch
    kernel, a larger one from the layer chain. The transformer is a stand-in
    that returns its input; the draft head, norms and linears are real."""
    hidden_size, vocab = 512, 64
    mapping = Mapping(rank=0, world_size=1)
    config = PretrainedConfig(
        hc_count=4,
        hidden_size=hidden_size,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        draft_moe_quantization="none",
    )
    monkeypatch.setattr(qwen4_exp_nextn, "Qwen4ExpDraftModel", _EmbeddingOnlyDraft)
    draft = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(config, mapping).to(
        device="cuda", dtype=torch.bfloat16
    )
    generator = torch.Generator(device="cuda").manual_seed(rows)

    def randn(*shape, scale=1.0):
        values = torch.randn(*shape, generator=generator, device="cuda") * scale
        return values.to(torch.bfloat16)

    with torch.no_grad():
        for layer in (draft.fc_embedding, draft.fc_hidden):
            layer.weight.copy_(randn(*layer.weight.shape, scale=0.05))
        for norm in (draft.pre_fc_norm_embedding, draft.pre_fc_norm_hidden):
            norm.weight.copy_(randn(*norm.weight.shape, scale=0.1))
    draft.fuse_inputs_kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(
        MTP_FUSE_INPUTS_MAX_ROWS
    )
    assert draft.fuse_inputs_kernel is not None
    ids = torch.randint(0, vocab, (rows,), generator=generator, device="cuda")
    ids = ids.to(torch.int32)
    captured = randn(rows, 4 * hidden_size, scale=3.0)
    seen = []

    def transformer_forward(input_ids, positions, ctx, *, input_embeds):
        seen.append(input_embeds)
        return input_embeds[:, :hidden_size], None

    monkeypatch.setattr(draft.model, "forward", transformer_forward)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=rows,
        num_extends=0,
        input_num_tokens=rows,
        output_layout=None,
        forward_mode=ForwardMode.DECODE,
        all_decode_or_idle=True,
        global_num_tokens=[rows],
        global_bs=[rows],
    )
    draft(ctx, ids, torch.arange(rows, device="cuda"), captured_hidden_states=captured)

    (fused,) = seen
    chain = draft._fuse_inputs(draft.model.embed_tokens(ids), captured)
    if rows > MTP_FUSE_INPUTS_MAX_ROWS:
        assert torch.equal(fused, chain)
        return
    kernel_out = torch.empty_like(captured)
    qwen4_exp_mtp_fuse_inputs(
        draft.fuse_inputs_kernel,
        ids,
        draft.model.embed_tokens.weight,
        captured,
        draft.pre_fc_norm_embedding.weight,
        draft.pre_fc_norm_hidden.weight,
        draft.fc_embedding.weight,
        draft.fc_hidden.weight,
        draft.pre_fc_norm_embedding.variance_epsilon,
        kernel_out,
    )
    assert torch.equal(fused, kernel_out)
    # The kernel and the chain differ only in the linears' FP32 summation
    # order: at most one BF16 step of the largest output.
    step = 2**-8 * chain.float().abs().max().item()
    torch.testing.assert_close(fused.float(), chain.float(), rtol=0, atol=step)


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("attn_tp", [1, 2, 4])
def test_attention_dp_mtp_shares_target_head_layout(monkeypatch, rank, attn_tp):
    mapping = Mapping(
        rank=rank, world_size=8, attn_tp_size=attn_tp, attn_dp_size=8 // attn_tp
    )
    config = PretrainedConfig(
        hc_count=4,
        hidden_size=4,
        vocab_size=8,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        draft_moe_quantization="none",
    )
    # The GPU transformer and CUDA cache management are outside this test;
    # the head, logits processors and factory layout check are real classes.
    monkeypatch.setattr(qwen4_exp_nextn, "Qwen4ExpDraftModel", _EmbeddingOnlyDraft)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = _HeadOnlyTarget(config, mapping)
    with torch.no_grad():
        target.lm_head.weight.copy_(
            torch.arange(target.lm_head.weight.numel()).reshape_as(
                target.lm_head.weight
            )
            / 100
            - 0.16
        )
    draft = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(config, mapping)
    _check_shared_head_layout(target, draft)
    draft.set_embed_and_head(target.model.embed_tokens.weight, target.lm_head.weight)

    hidden = (
        torch.arange(3 * config.hidden_size, dtype=torch.float32).reshape(3, -1) / 7
    )
    metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
    actual = draft.logits_processor._get_logits(
        hidden, draft.lm_head, metadata, require_full_vocab=False
    )
    expected = torch.nn.functional.linear(hidden, target.lm_head.weight)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("attn_tp,head_tp", [(1, 2), (2, 8)])
def test_attention_dp_mtp_shares_vocab_sharded_head(
    monkeypatch, rank, attn_tp, head_tp
):
    mapping = Mapping(
        rank=rank,
        world_size=8,
        attn_tp_size=attn_tp,
        attn_dp_size=8 // attn_tp,
        lm_head_tp_size=head_tp,
    )
    config = PretrainedConfig(
        hc_count=4,
        hidden_size=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        draft_moe_quantization="none",
    )
    monkeypatch.setattr(qwen4_exp_nextn, "Qwen4ExpDraftModel", _EmbeddingOnlyDraft)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = _HeadOnlyTarget(config, mapping)
    draft = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(config, mapping)
    _check_shared_head_layout(target, draft)
    full_weight = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4) / 100
    width = target.lm_head.weight.shape[0]
    start = mapping.lm_head.tp_rank * width
    with torch.no_grad():
        target.lm_head.weight.copy_(full_weight[start : start + width])
    draft.set_embed_and_head_module(target.model.embed_tokens.weight, target.lm_head)
    assert draft.lm_head is target.lm_head
    rows = [1 + (r // attn_tp) % 3 for r in range(8)]
    hidden = [
        torch.arange(n * 4, dtype=torch.float32).reshape(n, 4) / 7 + r // attn_tp
        for r, n in enumerate(rows)
    ]

    # Only the distributed transport is simulated on CPU. The real target and
    # draft heads, layout validation, and logits GEMM handle distinct DP rows
    # and vocabulary shards; the peer contributes its independently computed shard.
    def gather(local, group, counts):
        return torch.cat(
            [
                (local if r == rank else hidden[r])[:count]
                for r, count in zip(group, counts)
            ]
        )

    def transpose(local_logits, group, *, input_split_sizes):
        offset = sum(input_split_sizes[: group.index(rank)])
        return torch.cat(
            [
                (
                    local_logits[offset : offset + rows[rank]]
                    if r == rank
                    else torch.nn.functional.linear(
                        hidden[rank], full_weight[i * width : (i + 1) * width]
                    )
                )
                for i, r in enumerate(group)
            ],
            dim=1,
        )

    def reduce_hidden(local, group):
        assert group == mapping.lm_head.tp_group
        distinct = torch.cat(hidden[::attn_tp])
        expected = torch.zeros_like(distinct)
        if rank % attn_tp == 0:
            start = sum(rows[:rank:attn_tp])
            expected[start : start + rows[rank]] = hidden[rank]
        torch.testing.assert_close(local, expected)
        return distinct

    def gather_vocab(output, local, group):
        assert group == mapping.lm_head.tp_group
        all_hidden = torch.cat(hidden[::attn_tp])
        torch.testing.assert_close(
            local, torch.nn.functional.linear(all_hidden, draft.lm_head.weight)
        )
        output.copy_(
            torch.cat(
                [
                    torch.nn.functional.linear(all_hidden, shard)
                    for shard in full_weight.split(width, dim=0)
                ],
                dim=0,
            )
        )

    monkeypatch.setattr(logits_module, "all_reduce", reduce_hidden)
    monkeypatch.setattr(logits_module, "all_gather_single", gather_vocab)
    monkeypatch.setattr(logits_module, "token_all_gather", gather)
    monkeypatch.setattr(logits_module, "all_to_all_transpose", transpose)
    metadata = LogitsMetadata(
        forward_mode=ForwardMode.DECODE,
        query_shard=None,
        global_num_tokens=rows,
        all_decode_or_idle=True,
    )
    actual = draft.logits_processor._get_logits(
        hidden[rank], draft.lm_head, metadata, require_full_vocab=False
    )
    torch.testing.assert_close(
        actual, torch.nn.functional.linear(hidden[rank], full_weight)
    )

    # Exercise the model wrapper too: MTP step zero receives four verify rows
    # per request but the transformer narrows them before the LM head. Only
    # transformer weights/GPU input fusion and collective transport are mocked.
    def transformer_forward(input_ids, positions, ctx, *, input_embeds):
        return input_embeds[::4], None

    monkeypatch.setattr(draft.model, "forward", transformer_forward)
    expanded = hidden[rank].repeat_interleave(4, dim=0)
    monkeypatch.setattr(draft, "_fuse_inputs", lambda embedding, captured: expanded)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=rows[rank],
        num_extends=0,
        input_num_tokens=4 * rows[rank],
        output_layout=None,
        forward_mode=ForwardMode.DECODE,
        all_decode_or_idle=True,
        global_num_tokens=[4 * n for n in rows],
        global_bs=rows,
        gather_ids=4 * torch.arange(rows[rank]) + 3,
    )
    ids = torch.zeros(4 * rows[rank], dtype=torch.int64)
    result = draft(ctx, ids, torch.arange(ids.numel()), captured_hidden_states=expanded)
    torch.testing.assert_close(
        result.next_token_logits, torch.nn.functional.linear(hidden[rank], full_weight)
    )
    assert ctx.collective_global_num_tokens is None


def test_qwen4_exp_nextn_reads_nested_mtp_index_sharing_config() -> None:
    nested = SimpleNamespace(index_share_for_mtp_iteration=True)

    assert qwen4_exp_nextn._mtp_index_sharing_enabled(
        SimpleNamespace(text_config=nested)
    )
    assert qwen4_exp_nextn._mtp_index_sharing_enabled(nested)
    assert not qwen4_exp_nextn._mtp_index_sharing_enabled(
        SimpleNamespace(
            index_share_for_mtp_iteration=True,
            text_config=SimpleNamespace(),
        )
    )


def _ple_layer_stub(hc_count: int = 1, hidden_size: int = 2, pages: int = 5):
    """A CPU-only PLE layer with the GEMMs / embedding stubbed out.

    Returns the layer, the arena fields keyed by name, and a dict the stubbed
    conv records its inputs into.
    """

    class ContextEmbedding(torch.nn.Module):
        eos_token_id = 0
        ngram_heads = 2
        lookup = SimpleNamespace(
            make_layout=lambda *args: None,
            start=lambda ids, layout: ids.float(),
            finish=lambda pending: pending,
        )

        def _ngram_ids_torch(self, contexts):
            return contexts

        def forward(self, contexts):
            return contexts.to(torch.float32)

    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.context_field_id = qwen4_exp_ple_context_field(0)
    layer.hidden_size = hidden_size
    layer.hc_count = hc_count
    layer.hc_hidden_size = hidden_size * hc_count
    layer.ngram_size = 2
    layer.context_len = 1
    layer.ple_embedding = ContextEmbedding()
    layer._prefetched = None

    class KVProjection(torch.nn.Module):
        """Stand-in for the fused kv_proj GEMM (hc_hidden + hidden columns)."""

        def forward(self, values):
            kv = values.new_zeros(
                (*values.shape[:-1], layer.hc_hidden_size + layer.hidden_size)
            )
            return kv, None

    layer.kv_proj = KVProjection()
    layer.norm_key = torch.nn.Identity()
    layer.norm_query = torch.nn.Identity()
    layer.norm_conv = torch.nn.Identity()

    recorded = {}

    def conv_sequences(values, initial, lengths, index, *, add_terms=(), **kwargs):
        recorded["add_terms"] = add_terms
        recorded["lengths"] = lengths
        recorded["index"] = index
        output = torch.zeros_like(values)
        for term in add_terms:
            output = output + term
        return output, initial.clone(), initial.new_empty((0, *initial.shape[1:]))

    layer._conv_sequences = conv_sequences
    fields = {
        layer.context_field_id: torch.zeros((pages, 1), dtype=torch.int64),
        qwen4_exp_ple_conv_field(0): torch.zeros(
            (pages, layer.hc_hidden_size, 1), dtype=torch.bfloat16
        ),
    }
    return layer, fields, recorded


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_qwen4_exp_ple_idle_dp_participates_in_lookup(offload, prefetch) -> None:
    layer, _, _ = _ple_layer_stub()
    calls = []
    values = torch.empty((0, 4))

    def start(ids, layout):
        assert ids.shape == (0, 2)
        assert ids.dtype == torch.int64
        calls.append("start")
        return values

    def finish(pending):
        assert pending is values
        calls.append("finish")
        return pending

    layer.ple_embedding.lookup = SimpleNamespace(
        make_layout=lambda *args: None, start=start, finish=finish
    )
    ctx = SimpleNamespace(forward_mode=ForwardMode.IDLE, global_num_tokens=[0, 2])
    ids = torch.empty(0, dtype=torch.int32)
    hidden = torch.empty((0, 2))
    if prefetch:
        layer.start_prefetch(ids, ctx)
        layer.start_prefetch(ids, ctx)
        assert calls == ["start"]
    assert layer(hidden, ids, ctx) is hidden
    assert calls == ["start", "finish"]
    assert layer._prefetched is None


def test_qwen4_exp_ple_reads_state_block_metadata() -> None:
    layer, fields, folded = _ple_layer_stub(pages=3)
    context = fields[layer.context_field_id]
    context[1] = 5
    metadata = PLEForwardMetadata(
        input_blocks=torch.tensor([1], dtype=torch.int32),
        output_blocks=torch.tensor([2], dtype=torch.int32),
        query_lengths=[1],
        verify_width=None,
    )
    layer._metadata = lambda ctx: metadata
    layer._ple_backend = lambda ctx: SimpleNamespace(
        prefill_metadata_is_capture_ready=False, prefill_index=lambda: None
    )
    waited_layers = []
    pool = SimpleNamespace(
        arena=SimpleNamespace(field=fields.__getitem__),
        layerwise_load_tracker=SimpleNamespace(wait_for_layer=waited_layers.append),
    )
    ctx = SimpleNamespace(
        bs=1,
        forward_mode=ForwardMode.DECODE,
        token_to_kv_pool=pool,
        global_num_tokens=None,
    )
    hidden_states = torch.tensor([[1.0, 2.0]])

    output = layer(
        hidden_states,
        torch.tensor([7], dtype=torch.int64),
        ctx,
    )

    assert output.shape == (1, 2)
    assert waited_layers == [0]
    # The layer folds the residual into the conv itself, so it hands the conv
    # the incoming hidden states and returns updated states, not a delta.
    assert folded["add_terms"][1] is hidden_states
    torch.testing.assert_close(output, folded["add_terms"][0] + hidden_states)
    torch.testing.assert_close(context[2], torch.tensor([7], dtype=torch.int64))


@pytest.mark.parametrize(
    "cache_dtype,mxfp8",
    [
        (torch.float8_e4m3fn, False),
        (torch.bfloat16, False),
        (torch.float8_e4m3fn, True),
    ],
)
def test_qwen4_exp_qsa_sparse_attention_reads_the_cache(
    monkeypatch: pytest.MonkeyPatch, cache_dtype: torch.dtype, mxfp8: bool
) -> None:
    backend = object.__new__(QSAAttnBackend)
    backend._metadata_capacity_rows = 32
    backend.is_mxfp8 = mxfp8
    k_cache = torch.empty((32, 1, 8), dtype=cache_dtype)
    v_cache = torch.empty_like(k_cache)
    pool = SimpleNamespace(get_kv_buffer=lambda layer_id: (k_cache, v_cache))
    ctx = SimpleNamespace(
        attn_backend=_qsa_router(kernel_page_size=64, max_bs=1, spec=1),
        bs=1,
        forward_mode=ForwardMode.DECODE,
        draft_narrowing=None,
    )
    layer = SimpleNamespace(layer_id=3, tp_q_head_num=1, head_dim=8, scaling=0.5)
    calls = []

    def sparse_attention(query, key_cache, value_cache, selected_slots, **kwargs):
        calls.append((key_cache, value_cache, kwargs))
        return torch.ones_like(query)

    monkeypatch.setattr(qsa_backend_module, "qsa_sparse_attention", sparse_attention)
    args = (
        torch.zeros((1, 8), dtype=torch.bfloat16),
        layer,
        pool,
        torch.tensor([[5, 9]], dtype=torch.int32),
        ctx,
        None,
    )
    if mxfp8:
        with pytest.raises(NotImplementedError, match="MXFP8"):
            backend._sparse_attention(*args)
        assert not calls
        return
    assert backend._sparse_attention(*args).shape == (1, 8)
    ((key_cache, value_cache, kwargs),) = calls
    assert key_cache is k_cache and value_cache is v_cache
    assert kwargs["metadata_capacity_rows"] == 32
    unit = 1.0 if cache_dtype == torch.float8_e4m3fn else None
    assert kwargs["k_scale"] == unit and kwargs["v_scale"] == unit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("query_width", [None, 1, 4])
@pytest.mark.parametrize("fp8_query", [False, True], ids=["bf16", "fp8"])
def test_qsa_passes_logical_selection_to_kernel(
    query_width: int | None, fp8_query: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test.runtime.cache_pool_test_utils import make_mha_memory_plan, make_pool

    from tokenspeed_kernel.numerics.torch.attention.qsa import (
        torch_qsa_fp8_single_tile,
        torch_qsa_selected_attention,
    )
    from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_selected_slots
    from tokenspeed_kernel.platform import ArchVersion, current_platform
    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool

    if current_platform().arch_version not in (ArchVersion(10, 0), ArchVersion(10, 3)):
        pytest.skip("PrimTS QSA requires SM100 or SM103")
    cache_dtype = torch.float8_e4m3fn if fp8_query else torch.bfloat16
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_FP8_QUERY", "1" if fp8_query else "0")
    plan = make_mha_memory_plan(
        size=512,
        prefix_granularity=64,
        layer_num=1,
        kv_heads=1,
        head_dim=256,
        dtype=cache_dtype,
    )
    _, pool = make_pool(
        MHATokenToKVPool,
        plan,
        device="cuda",
        dtype=cache_dtype,
        head_num=1,
        head_dim=256,
        layer_num=1,
        rank=0,
    )
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=8,
        num_kv_heads=1,
        head_dim=256,
        attn_tp_size=1,
    )
    config = replace(
        _qsa_config(kernel_page_size=64, max_bs=2, spec=query_width or 4),
        device="cuda",
        kv_cache_dtype=cache_dtype,
        context_len=512,
        components=(spec,),
    )
    router = attention_registry.create_paged_router(
        config, AttentionArch.MHA, backend_name="qsa"
    )
    root = Qwen4ExpBackend(config, router, None, None)
    root.set_cache_pool(pool)
    root.init_cuda_graph_state(2)
    backend = router.leaves[FULL_ATTENTION]
    lengths = (3, 2) if query_width is None else (query_width, query_width)
    rows = sum(lengths)
    mode = ForwardMode.EXTEND if query_width is None else ForwardMode.DECODE
    seq_lens = torch.tensor(
        [16 + lengths[0], 32 + lengths[1]], device="cuda", dtype=torch.int32
    )
    table = torch.tensor([[1], [2]], dtype=torch.int32, device="cuda")
    requests = torch.arange(1, 3, dtype=torch.int32, device="cuda")
    if query_width is None:
        prefix = torch.tensor([16, 32], dtype=torch.int32)
        cpu_lengths = torch.tensor(lengths, dtype=torch.int32)
        router.init_forward_metadata(
            2,
            2,
            requests,
            seq_lens,
            mode,
            block_tables={FULL_ATTENTION: table},
            extend_seq_lens=cpu_lengths.cuda(),
            extend_seq_lens_cpu=cpu_lengths,
            extend_prefix_lens=prefix.cuda(),
            extend_prefix_lens_cpu=prefix,
            extend_replay_lens_cpu=torch.zeros(2, dtype=torch.int32),
            extend_prompt_lens_cpu=prefix + cpu_lengths,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
    else:
        router.refresh_decode_metadata(
            2,
            2,
            requests,
            seq_lens,
            forward_mode=mode,
            block_tables={FULL_ATTENTION: table},
            num_extends=0,
            for_graph_replay=False,
        )
    positions = [
        position
        for prefix, length in zip((16, 32), lengths)
        for position in range(prefix, prefix + length)
    ]
    logical = torch.tensor(positions, device="cuda")
    owners = torch.repeat_interleave(
        torch.arange(2, device="cuda", dtype=torch.int32),
        torch.tensor(lengths, device="cuda"),
    )
    complete = ((logical + 1) // 4).to(torch.int32)
    blocks = torch.full((rows, 512), -1, dtype=torch.int32, device="cuda")
    for row, position in enumerate(positions):
        count = (position + 1) // 4
        blocks[row, :count] = torch.arange(count, device="cuda")
    slots = qwen4_exp_qsa_selected_slots(
        blocks, complete, logical, owners, table, 64, 4, 2048, enable_pdl=False
    )
    router.sparse_topk.qsa_selection = QSASelection(slots, blocks, 4)
    router.sparse_topk.qsa_metadata = QSALayout(
        seq_lens=seq_lens,
        logical_positions=logical,
        request_indices=owners,
        qsa_locs=torch.empty_like(logical),
        recent_locs=torch.empty_like(logical),
        complete_blocks=complete,
        queries_per_request=query_width,
        qsa_page_table=table,
        full_page_table=table,
        full_kernel_page_size=64,
        reset_draft_tags=None,
        accepted_write_mask=None,
    )
    ctx = ForwardContext(
        attn_backend=root,
        token_to_kv_pool=pool,
        bs=2,
        num_extends=2 if query_width is None else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=(
            ForwardOutputLayout(2, 2, 0, 1)
            if query_width is None
            else ForwardOutputLayout(0, 0, 2, query_width)
        ),
    )
    layer = PagedAttention(
        num_heads=8,
        head_dim=256,
        scaling=1 / 16,
        num_kv_heads=1,
        layer_id=0,
        rotary_emb=None,
        qk_norm=None,
    )
    layer.bind_cache_group(FULL_ATTENTION)
    k, v = pool.get_kv_buffer(0)
    torch.manual_seed(91)
    k.copy_(torch.randn(k.shape, dtype=torch.bfloat16, device=k.device) * 0.25)
    v.copy_(torch.randn(v.shape, dtype=torch.bfloat16, device=v.device) * 0.25)
    q = torch.randn(rows, 8, 256, dtype=torch.bfloat16, device="cuda")
    if fp8_query:
        k_rows = torch.randn(rows, 256, dtype=torch.bfloat16, device=k.device) * 0.25
        v_rows = torch.randn_like(k_rows) * 0.25
        prepared = layer.prologue(q, k_rows, v_rows, logical, ctx).q.view_as(q)
        assert prepared.dtype is torch.bfloat16
        q = prepared
        expected = torch_qsa_fp8_single_tile(
            q.to(torch.float8_e4m3fn),
            k.to(torch.bfloat16),
            v.to(torch.bfloat16),
            slots,
            1 / 16,
            1.0,
        ).flatten(1)
    else:
        expected = torch_qsa_selected_attention(
            q, k, v, slots, 1 / 16, 1.0, 1.0
        ).flatten(1)
    with kernel_override(
        "attention", "qsa_sparse_attention", "flashinfer_prims_qsa_sparse_attention"
    ):
        for physical_slots in (slots, slots.clone()):
            actual = backend._sparse_attention(
                q.flatten(1), layer, pool, physical_slots, ctx, None
            )
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)

    old_storage = weakref.ref(k if k._base is None else k._base)
    _, replacement = make_pool(
        MHATokenToKVPool,
        plan,
        device="cuda",
        dtype=cache_dtype,
        head_num=1,
        head_dim=256,
        layer_num=1,
        rank=0,
    )
    root.set_cache_pool(replacement)
    ctx.token_to_kv_pool = replacement
    del k, v, pool
    gc.collect()
    assert old_storage() is None


def test_qwen4_exp_ple_lengths_accept_a_padded_row_count() -> None:
    layer, _, _ = _ple_layer_stub()
    metadata = SimpleNamespace(query_lengths=[3, 2])

    # A padded-bucket replay passes the bucket size, not the real token count.
    assert layer._lengths(metadata, 8, 2) == [3, 2]
    assert layer._lengths(metadata, 5, 2) == [3, 2]

    uninferable = SimpleNamespace(query_lengths=[])
    with pytest.raises(RuntimeError, match="query lengths exceed the supplied batch"):
        layer._lengths(uninferable, 8, 3)


def test_qwen4_exp_ple_handles_a_ragged_padded_batch() -> None:
    layer, fields, recorded = _ple_layer_stub()
    metadata = PLEForwardMetadata(
        input_blocks=torch.tensor([1, 2], dtype=torch.int32),
        output_blocks=torch.tensor([3, 4], dtype=torch.int32),
        query_lengths=[3, 2],
        verify_width=None,
    )
    layer._metadata = lambda ctx: metadata
    layer._ple_backend = lambda ctx: SimpleNamespace(
        prefill_metadata_is_capture_ready=False, prefill_index=lambda: None
    )
    pool = SimpleNamespace(arena=SimpleNamespace(field=fields.__getitem__))
    ctx = SimpleNamespace(
        bs=2,
        forward_mode=ForwardMode.EXTEND,
        token_to_kv_pool=pool,
        global_num_tokens=None,
    )
    # Eight rows for five real tokens: the tail is the padded bucket's filler.
    input_ids = torch.tensor([10, 11, 12, 20, 21, 1, 1, 1], dtype=torch.int64)
    hidden_states = torch.arange(16, dtype=torch.float32).reshape(8, 2)

    output = layer(hidden_states, input_ids, ctx)

    assert output.shape == (5, 2)
    assert recorded["lengths"] == [3, 2]
    # Ragged lengths must take the general path, not the uniform arange one.
    req, _, _, starts, _, total, bs = recorded["index"]
    assert (bs, total) == (2, 5)
    torch.testing.assert_close(req, torch.tensor([0, 0, 0, 1, 1]))
    torch.testing.assert_close(starts, torch.tensor([0, 3]))
    # Each request carries its own last token into its own output page.
    context = fields[layer.context_field_id]
    torch.testing.assert_close(context[3], torch.tensor([12]))
    torch.testing.assert_close(context[4], torch.tensor([21]))


def test_qwen4_exp_ple_in_forward_checkpoint_matches_a_forward_ending_there() -> None:
    # The PLE state an in-forward State checkpoint stores 8 tokens into a
    # 12-token chunk -- the token context and the short-conv window before
    # position 8 -- is, bit for bit, what a forward over those 8 tokens
    # leaves in its live block.
    torch.manual_seed(0)
    layer, fields, _ = _ple_layer_stub(pages=6)
    del layer._conv_sequences  # the real short conv, not the recording stub
    layer.conv_state_len = (2 - 1) * layer.ngram_size
    layer.conv1d = torch.nn.Conv1d(2, 2, kernel_size=2, groups=2, bias=False)
    fields[qwen4_exp_ple_conv_field(0)] = torch.zeros(
        (6, layer.hc_hidden_size, layer.conv_state_len), dtype=torch.bfloat16
    )

    class KVProjection(torch.nn.Module):
        """Per-token values, so a window taken at the wrong rows differs."""

        def forward(self, values):
            values = values.to(torch.float32)
            return torch.cat((values.sin(), values.cos()), dim=-1), None

    layer.kv_proj = KVProjection()
    layer._ple_backend = lambda ctx: SimpleNamespace(
        prefill_metadata_is_capture_ready=False, prefill_index=lambda: None
    )
    pool = SimpleNamespace(arena=SimpleNamespace(field=fields.__getitem__))
    tokens = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]
    hidden = torch.linspace(-1.0, 1.0, 2 * len(tokens)).reshape(len(tokens), 2)

    def forward(length: int, live_block: int, checkpoints) -> None:
        metadata = PLEForwardMetadata(
            input_blocks=torch.tensor([0], dtype=torch.int32),
            output_blocks=torch.tensor([live_block], dtype=torch.int32),
            query_lengths=[length],
            verify_width=None,
            state_checkpoints=checkpoints,
        )
        layer._metadata = lambda ctx: metadata
        ctx = SimpleNamespace(
            bs=1,
            forward_mode=ForwardMode.EXTEND,
            token_to_kv_pool=pool,
            global_num_tokens=None,
        )
        layer(hidden[:length], torch.tensor(tokens[:length]), ctx)

    forward(
        12,
        live_block=1,
        checkpoints=InForwardStateCheckpoints(
            rows=torch.tensor([0]),
            offsets=torch.tensor([8]),
            device_rows=torch.tensor([0]),
            device_offsets=torch.tensor([8]),
            token_index=torch.tensor([8]),
            blocks_by_group={
                QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor([2], dtype=torch.int32)
            },
        ),
    )
    forward(8, live_block=3, checkpoints=None)

    context = fields[layer.context_field_id]
    conv = fields[qwen4_exp_ple_conv_field(0)]
    assert torch.equal(context[2], context[3])
    assert torch.equal(conv[2], conv[3])
    assert conv[3].abs().sum() > 0, "the window holds real inputs"
    assert not torch.equal(conv[1], conv[3]), "the live block holds the chunk end"


def test_qwen4_exp_cache_recipe_adds_ple_and_qsa_groups() -> None:
    text_config = SimpleNamespace(
        model_type="qwen4_exp_text",
        mamba2_cache_params=(
            (8, 3),
            (2, 4, 4),
            torch.bfloat16,
            torch.float32,
            (0,),
        ),
        ple_layer_ids=[1],
        ngram_context_len=2,
        short_conv_state_shape=(16, 9),
        short_conv_layer_ids=[0],
        indexer_n_heads=4,
        indexer_compress_ratio=4,
        indexer_head_dim=8,
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text_config),
        hf_text_config=text_config,
        num_attention_layers=2,
    )
    softmax = MHAConfig(
        backend_name="fa2",
        num_attention_heads=2,
        cache_layer_types=(LINEAR_ATTENTION, FULL_ATTENTION),
        num_kv_heads=1,
        attn_tp_size=1,
        head_dim=32,
    )
    linear = LinearAttnConfig(
        num_k_heads=1,
        num_v_heads=2,
        head_k_dim=4,
        head_v_dim=4,
        conv_kernel_size=4,
        layer_ids=(0,),
        tp_size=1,
    )
    attn_config = AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_mxfp8=False,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
        kernel_page_size=64,
        kv_cache_quant_method="none",
        components=(softmax, linear),
    )
    server_args = SimpleNamespace(
        block_size=64,
        max_total_tokens=None,
        speculative_num_draft_tokens=0,
        kv_offload_config=None,
        mamba_ssm_dtype="float32",
        enable_qsa_prefill_bf16_scratch=False,
    )

    setup = make_qwen4_exp_recipe(
        flat_kv=False,
        server_args=server_args,
        model_config=model_config,
        attn_config=attn_config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=8 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    ).setup()
    fields = {field.field_id: field for field in setup.spec.memory_plan.fields}
    groups = {group.group_id: group for group in setup.spec.cache_group_specs}

    assert setup.spec.family == "qwen4_exp"
    context_field = qwen4_exp_ple_context_field(0)
    assert fields[context_field].shape == (2,)
    assert fields[qwen4_exp_ple_conv_field(0)].shape == (16, 9)
    assert fields[qsa_raw_key_field(1)].shape == (4, 1, 8)
    assert fields[qsa_compressed_field(1)].shape == (64, 1, 8)
    assert fields[qsa_rope_position_field(1)].shape == (3,)
    assert (
        fields[qsa_raw_key_field(1)].plane_id
        == fields[qsa_rope_position_field(1)].plane_id
    )
    assert groups[QWEN4_EXP_PLE_CACHE_GROUP].attn_kind == "state"
    assert groups[QWEN4_EXP_QSA_CACHE_GROUP].attn_kind != "state"
    assert fields[qsa_compressed_field(1)].group_id == QWEN4_EXP_QSA_CACHE_GROUP
    assert fields[qsa_raw_key_field(1)].group_id == QWEN4_EXP_QSA_RECENT_CACHE_GROUP
    assert (
        fields[qsa_rope_position_field(1)].group_id == QWEN4_EXP_QSA_RECENT_CACHE_GROUP
    )
    assert groups[QWEN4_EXP_QSA_CACHE_GROUP].attn_kind == "full_history"
    assert groups[QWEN4_EXP_QSA_CACHE_GROUP].rows_per_page == 64
    assert groups[QWEN4_EXP_QSA_CACHE_GROUP].entry_stride_tokens == 4
    assert groups[QWEN4_EXP_QSA_CACHE_GROUP].block_granularity == 256
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].attn_kind != "state"
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].attn_kind == "sliding_window"
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].sliding_window_tokens == 4
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].rows_per_page == 64
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].entry_stride_tokens == 1
    assert groups[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].block_granularity == 64
    assert setup.spec.memory_plan.prefix_granularity == 256
    # A State group's blocks are its two state slots and span no tokens.
    assert all(
        setup.spec.memory_plan.prefix_granularity % group.block_granularity == 0
        for group in groups.values()
        if group.attn_kind != "state"
    )
    assert fields[context_field].dtype == "int64"
    selected, consumers = select_layer_fields(
        setup.spec.memory_plan.fields,
        first_layer=0,
        num_layers=2,
    )
    assert selected == frozenset(fields)
    assert context_field in consumers[0]
    assert fields[qsa_raw_key_field(1)].dtype == "bfloat16"
    assert fields[qsa_compressed_field(1)].dtype == "bfloat16"
    assert fields[qsa_rope_position_field(1)].dtype == "int64"

    def group_pages(max_tokens: int) -> dict[str, int]:
        from tokenspeed_engine.scheduler import SchedulerConfig

        specs = setup.spec.cache_group_specs
        model = capacity_model(
            specs,
            prefix_granularity=setup.spec.memory_plan.prefix_granularity,
            virtual_packing={
                spec.group_id: setup.spec.memory_plan.group(
                    spec.group_id
                ).cache_blocks_per_lcm_block
                for spec in specs
            },
            limits=SchedulerLimits(
                role=SchedulerConfig.Role.Fused,
                max_batch_size=2,
                max_resident_requests=2,
                # A chunk must cover one PLE state checkpoint (256 tokens).
                max_scheduled_tokens=256,
                max_context_len=max_tokens,
                decode_input_tokens=1,
                overlap_schedule_depth=0,
                disable_prefix_cache=False,
            ),
        )
        pages = model.concurrent_group_pages(
            max_total_tokens=max_tokens, max_context_len=max_tokens
        )
        return dict(zip((spec.group_id for spec in specs), pages))

    short_counts = group_pages(1024)
    long_counts = group_pages(8192)
    assert (
        short_counts[QWEN4_EXP_QSA_RECENT_CACHE_GROUP]
        == long_counts[QWEN4_EXP_QSA_RECENT_CACHE_GROUP]
    )
    assert (
        short_counts[QWEN4_EXP_QSA_CACHE_GROUP] < long_counts[QWEN4_EXP_QSA_CACHE_GROUP]
    )


def _fp8_kv_qwen4_exp_cache_setup(*, with_ple: bool):
    """A Qwen4-Exp cache plan whose PLE state outgrows one FP8 K page.

    The recurrent state (8 x 32 x 32 fp32, 32 KiB) is far wider than an FP8 K
    page (the recipe's 128-token grain x 1 head x 32 dims, 4 KiB), and the PLE
    state (512 x 9 bf16 plus its context, about 9 KiB) falls between them, as
    on the real model with FP8 KV.
    """
    text_config = SimpleNamespace(
        model_type="qwen4_exp_text",
        mamba2_cache_params=(
            (64, 3),
            (8, 32, 32),
            torch.bfloat16,
            torch.float32,
            (0,),
        ),
        ple_layer_ids=[1] if with_ple else [],
        ngram_context_len=2,
        short_conv_state_shape=(512, 9),
        short_conv_layer_ids=[0],
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text_config),
        hf_text_config=text_config,
        num_attention_layers=2,
    )
    softmax = MHAConfig(
        backend_name="fa2",
        num_attention_heads=2,
        cache_layer_types=(LINEAR_ATTENTION, FULL_ATTENTION),
        num_kv_heads=1,
        attn_tp_size=1,
        head_dim=32,
    )
    linear = LinearAttnConfig(
        num_k_heads=1,
        num_v_heads=8,
        head_k_dim=32,
        head_v_dim=32,
        conv_kernel_size=4,
        layer_ids=(0,),
        tp_size=1,
    )
    attn_config = AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_mxfp8=False,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
        kernel_page_size=64,
        kv_cache_quant_method="none",
        components=(softmax, linear),
    )
    server_args = SimpleNamespace(
        block_size=64,
        max_total_tokens=None,
        speculative_num_draft_tokens=0,
        kv_offload_config=None,
        mamba_ssm_dtype="float32",
        mapping=Mapping(rank=0, world_size=1),
        enable_qsa_prefill_bf16_scratch=False,
    )
    return make_qwen4_exp_recipe(
        flat_kv=False,
        server_args=server_args,
        model_config=model_config,
        attn_config=attn_config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=8 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    ).setup()


def test_qwen4_exp_ple_state_wider_than_an_fp8_k_page_adds_no_parent_bytes() -> None:
    with_ple = _fp8_kv_qwen4_exp_cache_setup(with_ple=True).spec.memory_plan
    without_ple = _fp8_kv_qwen4_exp_cache_setup(with_ple=False).spec.memory_plan

    assert with_ple.group(QWEN4_EXP_PLE_CACHE_GROUP).cache_blocks_per_lcm_block >= 1
    # A parent belongs to one group at a time: the PLE state fits the planes
    # the recurrent state already reserves, so every K and state parent keeps
    # its size instead of carrying a PLE-only plane.
    assert with_ple.lcm_block_bytes == without_ple.lcm_block_bytes


# ---------------------------------------------------------------------------
# PLE batched-rewrite numerical-equivalence tests
# ---------------------------------------------------------------------------

_PLE_LENGTH_CASES = [
    [1, 1, 1, 1],  # decode
    [3, 1, 5],  # mixed prefill
    [0, 4, 2],  # request with no scheduled tokens
    [7],  # single long request
]

# The per-request reference conv cannot run on empty requests (its conv_input is
# narrower than the dilated receptive field), so the conv comparison skips those
# cases; _batch_indices bound checks still cover them.
_PLE_CONV_LENGTH_CASES = [
    [1, 1, 1, 1],
    [3, 1, 5],
    [7],
    [3, 3, 3],
]


def _ple_stub(ngram_size: int, conv_kernel_size: int, channels: int, eos: int = 0):
    """Bind the batched PLE methods to a lightweight attribute bag so they can
    be exercised without building the full VocabParallelEmbedding stack."""

    conv = torch.nn.Conv1d(
        channels,
        channels,
        conv_kernel_size,
        dilation=ngram_size,
        groups=channels,
        bias=False,
    )
    torch.nn.init.normal_(conv.weight)
    stub = SimpleNamespace(
        ngram_size=ngram_size,
        context_len=ngram_size - 1,
        hc_hidden_size=channels,
        conv_state_len=(conv_kernel_size - 1) * ngram_size,
        conv_kernel_size=conv_kernel_size,
        ple_embedding=SimpleNamespace(eos_token_id=eos),
        conv1d=conv,
    )
    stub._conv_sequences_torch = Qwen4ExpPLELayer._conv_sequences_torch.__get__(stub)
    stub._conv_sequences_cuda = Qwen4ExpPLELayer._conv_sequences_cuda.__get__(stub)
    token_contexts = Qwen4ExpPLELayer._token_contexts.__get__(stub)
    conv_sequences = Qwen4ExpPLELayer._conv_sequences.__get__(stub)
    return stub, token_contexts, conv_sequences


def _ref_token_contexts(input_ids, initial, lengths, ngram_size, context_len):
    contexts = []
    finals = []
    offset = 0
    for request, length in enumerate(lengths):
        tokens = input_ids[offset : offset + length].to(torch.long)
        prefix = initial[request].to(torch.long)
        sequence = torch.cat([prefix, tokens])
        for token_index in range(length):
            contexts.append(sequence[token_index : token_index + ngram_size])
        finals.append(sequence[-context_len:])
        offset += length
    if contexts:
        return torch.stack(contexts), torch.stack(finals)
    return (
        input_ids.new_empty((0, ngram_size), dtype=torch.long),
        initial.clone(),
    )


def _ref_conv_sequences(
    values, initial, lengths, weight, ngram_size, state_len, channels
):
    import torch.nn.functional as F

    outputs = []
    finals = []
    intermediate = []
    offset = 0
    for request, length in enumerate(lengths):
        sequence = values[offset : offset + length].transpose(0, 1).unsqueeze(0)
        conv_input = torch.cat([initial[request : request + 1], sequence], dim=-1)
        conv = (
            F.conv1d(conv_input, weight, dilation=ngram_size, groups=channels)
            .squeeze(0)
            .transpose(0, 1)
        )
        outputs.append(F.silu(conv))
        if state_len:
            windows = (
                conv_input.unfold(2, state_len, 1)[:, :, 1 : length + 1]
                .squeeze(0)
                .permute(1, 0, 2)
                .contiguous()
            )
            intermediate.append(windows)
            finals.append(windows[-1] if length else initial[request])
        else:
            empty = values.new_empty((length, channels, 0))
            intermediate.append(empty)
            finals.append(empty.new_empty((channels, 0)))
        offset += length
    if not outputs:
        return values, initial.clone(), initial.new_empty((0, *initial.shape[1:]))
    return torch.cat(outputs), torch.stack(finals), torch.cat(intermediate)


@pytest.mark.parametrize("lengths", _PLE_LENGTH_CASES)
def test_ple_batch_indices_stay_in_bounds(lengths) -> None:
    device = torch.device("cpu")
    req, col, lengths_t, starts, max_len, total, bs = Qwen4ExpPLELayer._batch_indices(
        lengths, device
    )

    assert bs == len(lengths)
    assert total == sum(lengths)
    assert max_len == (max(lengths) if lengths else 0)
    assert torch.equal(lengths_t, torch.tensor(lengths, dtype=torch.long))
    # Indices must never escape the packed [bs, max_len] grid; a stale index
    # bundle previously let req reach bs and tripped a device-side assert.
    if total:
        assert int(req.min()) >= 0 and int(req.max()) < bs
        assert int(col.min()) >= 0 and int(col.max()) < max_len
    # (req, col) must be a bijection onto the flat token order.
    expected_req = torch.repeat_interleave(
        torch.arange(bs), torch.tensor(lengths, dtype=torch.long)
    )
    assert torch.equal(req, expected_req)
    expected_col = torch.cat(
        [torch.arange(length) for length in lengths] or [torch.empty(0)]
    ).to(torch.long)
    assert torch.equal(col, expected_col)
    # starts rides along in the bundle so no consumer recomputes the scan; it
    # must be the exclusive prefix sum on both the uniform and ragged paths.
    expected_starts = torch.tensor(
        [sum(lengths[:i]) for i in range(bs)], dtype=torch.long
    )
    assert torch.equal(starts, expected_starts)
    if total:
        assert torch.equal(starts[req] + col, torch.arange(total))


def test_ple_batch_indices_uniform_matches_general_path() -> None:
    device = torch.device("cpu")
    lengths = [3, 3, 3]  # uniform -> arange fast path
    fast = Qwen4ExpPLELayer._batch_indices(lengths, device)
    # Same layout expressed non-uniformly so the searchsorted path is taken.
    general = Qwen4ExpPLELayer._batch_indices([3, 3, 3, 0], device)

    assert torch.equal(fast[0], general[0][: fast[5]])
    assert torch.equal(fast[1], general[1][: fast[5]])
    assert torch.equal(fast[3], general[3][: len(lengths)])


@_requires_cuda
def test_ple_ragged_batch_indices_do_not_synchronize() -> None:
    # Prefill builds them on the forward thread, behind the step in flight.
    lengths = [3, 1, 4]
    device = torch.device("cuda")
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        req, col, lengths_t, starts, *_ = Qwen4ExpPLELayer._batch_indices(
            lengths, device
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    assert req.tolist() == [0, 0, 0, 1, 2, 2, 2, 2]
    assert col.tolist() == [0, 1, 2, 0, 0, 1, 2, 3]
    assert lengths_t.tolist() == lengths
    assert starts.tolist() == [0, 3, 4]


@_requires_cuda
@pytest.mark.parametrize("batch_size", [1, 4])
def test_ple_eager_indices_after_shared_pool_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.qwen4_exp_ple._UNIFORM_INDEX_CACHE", {}
    )
    device = torch.device("cuda")
    pool = torch.cuda.graph_pool_handle()
    overwrite = torch.cuda.CUDAGraph()
    with torch.cuda.graph(overwrite, pool=pool):
        scratch = torch.full((4096,), 37, dtype=torch.long, device=device)
    del scratch

    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, pool=pool):
        captured = Qwen4ExpPLELayer._batch_indices([1] * batch_size, device)
        captured_output = tuple(value.clone() for value in captured[:4])

    # An earlier graph can reuse these addresses for its transient tensors.
    # Eager prefill must derive its indices without replaying the later graph.
    overwrite.replay()
    torch.cuda.synchronize()
    eager = Qwen4ExpPLELayer._batch_indices([1] * batch_size, device)
    expected = (
        torch.arange(batch_size, dtype=torch.long),
        torch.zeros(batch_size, dtype=torch.long),
        torch.ones(batch_size, dtype=torch.long),
        torch.arange(batch_size, dtype=torch.long),
    )
    for actual, reference in zip(eager[:4], expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)

    capture.replay()
    torch.cuda.synchronize()
    for actual, reference in zip(captured_output, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("lengths", _PLE_LENGTH_CASES)
def test_ple_token_contexts_matches_reference(lengths) -> None:
    ngram_size = 3
    context_len = ngram_size - 1
    _, token_contexts, _ = _ple_stub(ngram_size, conv_kernel_size=4, channels=4)
    bs = len(lengths)
    total = sum(lengths)
    torch.manual_seed(0)
    input_ids = torch.randint(1, 50, (total,), dtype=torch.long)
    initial = torch.randint(1, 50, (bs, context_len), dtype=torch.long)
    index = Qwen4ExpPLELayer._batch_indices(lengths, input_ids.device)

    contexts, finals = token_contexts(input_ids, initial, lengths, index)
    ref_contexts, ref_finals = _ref_token_contexts(
        input_ids, initial, lengths, ngram_size, context_len
    )

    assert torch.equal(contexts, ref_contexts)
    assert torch.equal(finals, ref_finals)


@pytest.mark.parametrize("lengths", _PLE_CONV_LENGTH_CASES)
def test_ple_conv_sequences_matches_reference(lengths) -> None:
    ngram_size = 3
    conv_kernel_size = 4
    channels = 4
    stub, _, conv_sequences = _ple_stub(ngram_size, conv_kernel_size, channels)
    state_len = stub.conv_state_len
    bs = len(lengths)
    total = sum(lengths)
    torch.manual_seed(1)
    values = torch.randn(total, channels, dtype=torch.float32)
    initial = torch.randn(bs, channels, state_len, dtype=torch.float32)
    weight = stub.conv1d.weight.to(values.dtype)
    index = Qwen4ExpPLELayer._batch_indices(lengths, values.device)

    conv_output, final_conv, intermediate = conv_sequences(
        values, initial, lengths, index
    )
    ref_output, ref_final, ref_intermediate = _ref_conv_sequences(
        values, initial, lengths, weight, ngram_size, state_len, channels
    )

    torch.testing.assert_close(conv_output, ref_output)
    torch.testing.assert_close(final_conv, ref_final)
    torch.testing.assert_close(intermediate, ref_intermediate)


@_requires_cuda
@pytest.mark.parametrize("group_size", [None, 4])
def test_grouped_gemma_rmsnorm_cuda_matches_reference(group_size) -> None:
    hidden = 12
    norm = GroupedGemmaRMSNorm(hidden, eps=1e-6, group_size=group_size).cuda()
    with torch.no_grad():
        norm.weight.normal_()
    x = torch.randn(5, hidden, device="cuda", dtype=torch.float32)
    effective_group_size = hidden if group_size is None else group_size
    grouped = x.float().unflatten(-1, (-1, effective_group_size))
    expected = (
        grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + 1e-6)
    ).flatten(-2) * (1.0 + norm.weight.float())

    torch.testing.assert_close(norm(x), expected, atol=1e-2, rtol=1e-2)


def _ngram_stub(ngram_size: int, heads_per_ngram: int = 4, eos: int = 7):
    """Attribute bag exposing the hash-id methods without building the full
    VocabParallelEmbedding stack."""

    cls = Qwen4ExpNGramEmbedding
    stub = SimpleNamespace(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_heads=(ngram_size - 1) * heads_per_ngram,
        ple_layer_index=2,
        unigram_vocab_size=50_000,
        eos_token_id=eos,
        _PRIME_1=cls._PRIME_1,
        _MASK64=cls._MASK64,
        _SPLITMIX_GAMMA=cls._SPLITMIX_GAMMA,
        _SPLITMIX_M1=cls._SPLITMIX_M1,
        _SPLITMIX_M2=cls._SPLITMIX_M2,
        _splitmix64=cls._splitmix64,
    )
    stub.layer_multipliers = cls._build_layer_multipliers.__get__(stub)(
        ngram_size, 1234
    )
    sizes = [
        _nth_prime_after(19_999, 2 * stub.ngram_heads + i + 1)
        for i in range(stub.ngram_heads)
    ]
    offsets, running = [], 0
    for size in sizes:
        offsets.append(running)
        running += size
    stub.ngram_heads_vocab_sizes = torch.tensor(sizes, dtype=torch.long)
    stub.ngram_mod_reciprocals = prepare_ngram_reciprocals(
        sizes, device=stub.ngram_heads_vocab_sizes.device
    )
    stub.ngram_heads_offsets = torch.tensor(offsets, dtype=torch.long)
    return stub


def _legacy_ngram_ids(stub, contexts: torch.Tensor) -> torch.Tensor:
    """Reference: the original full-window shift/hash algorithm."""

    eos = stub.eos_token_id

    def shift_right(values, shift):
        if shift == 0:
            return values
        bsz, seq = values.shape
        idx = torch.arange(seq, dtype=torch.long)
        eos_pos = torch.where(values == eos, idx, torch.tensor(-1))
        prev = torch.cat(
            [
                torch.full((bsz, 1), -1, dtype=torch.long),
                torch.cummax(eos_pos, dim=1).values[:, :-1],
            ],
            dim=1,
        )
        src = idx - shift
        gathered = values.gather(1, src.clamp_min(0).unsqueeze(0).expand(bsz, -1))
        valid = (idx.unsqueeze(0) - prev - 1 >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, gathered, values.new_full((), eos))

    shifted = [shift_right(contexts, s) for s in range(stub.ngram_size)]
    rows = torch.arange(contexts.shape[0])
    column = torch.full_like(rows, contexts.shape[1] - 1)
    blocks = []
    for gram in range(2, stub.ngram_size + 1):
        head_start = (gram - 2) * stub.heads_per_ngram
        head_end = head_start + stub.heads_per_ngram
        mixed = shifted[0] * stub.layer_multipliers[0]
        for position in range(1, gram):
            mixed = torch.bitwise_xor(
                mixed, shifted[position] * stub.layer_multipliers[position]
            )
        ids = torch.remainder(
            mixed.unsqueeze(-1),
            stub.ngram_heads_vocab_sizes[head_start:head_end].view(1, 1, -1),
        ) + stub.ngram_heads_offsets[head_start:head_end].view(1, 1, -1)
        blocks.append(ids[rows, column])
    return torch.cat(blocks, dim=-1)


@pytest.mark.parametrize("ngram_size", [2, 3, 4])
def test_ngram_ids_anchor_rewrite_matches_legacy(ngram_size) -> None:
    stub = _ngram_stub(ngram_size)
    torch.manual_seed(0)
    total = 512
    contexts = torch.randint(1, 50_000, (total, ngram_size), dtype=torch.long)
    contexts[torch.rand(total, ngram_size) < 0.25] = stub.eos_token_id

    got = Qwen4ExpNGramEmbedding._ngram_ids_torch.__get__(stub)(contexts)

    assert torch.equal(got, _legacy_ngram_ids(stub, contexts))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="triton n-gram kernel requires CUDA"
)
@pytest.mark.parametrize("ngram_size", [2, 3, 4])
@pytest.mark.parametrize("heads_per_ngram", [1, 3, 8])
@pytest.mark.parametrize(
    "lengths", [[1, 1, 1, 1], [3, 1, 5], [0, 4, 2], [0, 0], [1476], [1620]]
)
def test_ngram_ids_flat_kernel_matches_legacy(
    ngram_size, heads_per_ngram, lengths
) -> None:
    stub = _ngram_stub(ngram_size, heads_per_ngram)
    context_len = ngram_size - 1
    bs, total = len(lengths), sum(lengths)
    torch.manual_seed(1)
    flat_ids = torch.randint(1, 50_000, (total,), dtype=torch.long)
    flat_ids[torch.rand(total) < 0.25] = stub.eos_token_id
    initial = torch.randint(1, 50_000, (bs, context_len), dtype=torch.long)
    initial[torch.rand(bs, context_len) < 0.25] = stub.eos_token_id

    # Ground-truth window matrix: per request [prefix | tokens] slices.
    contexts, offset = [], 0
    for request, length in enumerate(lengths):
        seq = torch.cat([initial[request], flat_ids[offset : offset + length]])
        for k in range(length):
            contexts.append(seq[k : k + ngram_size])
        offset += length
    contexts = (
        torch.stack(contexts)
        if contexts
        else torch.empty((0, ngram_size), dtype=torch.long)
    )
    reference = _legacy_ngram_ids(stub, contexts)

    # The bundle's starts feed the hash kernel's addressing, so a wrong scan
    # here would show up as mismatched ids rather than passing silently.
    req, col, lengths_t, starts, _, tot, _ = Qwen4ExpPLELayer._batch_indices(
        lengths, torch.device("cuda")
    )
    stub.layer_multipliers = stub.layer_multipliers.cuda()
    stub.ngram_heads_vocab_sizes = stub.ngram_heads_vocab_sizes.cuda()
    stub.ngram_mod_reciprocals = stub.ngram_mod_reciprocals.cuda()
    stub.ngram_heads_offsets = stub.ngram_heads_offsets.cuda()
    flat = Qwen4ExpNGramEmbedding._ngram_ids_flat_cuda.__get__(stub)

    ids, tail = flat(
        flat_ids.cuda(), initial.cuda(), req, col, lengths_t, starts, True, 0
    )
    assert torch.equal(ids.cpu(), reference)
    assert torch.equal(tail.cpu(), contexts[:, 1:])

    ids_only, no_tail = flat(
        flat_ids.cuda(), initial.cuda(), req, col, lengths_t, starts, False, 0
    )
    assert torch.equal(ids_only.cpu(), reference)
    assert no_tail is None

    stride = max(lengths, default=0) + 1
    scratch = torch.full(
        ((bs + 1) * stride, context_len), -1, dtype=torch.long, device="cuda"
    )
    direct_ids, direct_tail = flat(
        flat_ids.cuda(),
        initial.cuda(),
        req,
        col,
        lengths_t,
        starts,
        False,
        0,
        tail_out=scratch,
        tail_block_rows=stride,
    )
    assert torch.equal(direct_ids.cpu(), reference)
    assert direct_tail is None
    initial_rows = torch.arange(bs, device="cuda") * stride
    assert torch.equal(scratch[initial_rows].cpu(), initial)
    token_rows = req * stride + 1 + col
    assert torch.equal(scratch[token_rows].cpu(), contexts[:, 1:])
    untouched = torch.ones(scratch.shape[0], dtype=torch.bool, device="cuda")
    untouched[initial_rows] = False
    untouched[token_rows] = False
    assert torch.all(scratch[untouched] == -1)

    if total and len(set(lengths)) == 1:
        uniform_index, uniform_length = Qwen4ExpPLELayer._prefetch_indices(
            lengths, torch.device("cuda")
        )
        fast_req, fast_col, fast_lengths, fast_starts, _, _, _ = uniform_index
        fast_ids, fast_tail = flat(
            flat_ids.cuda(),
            initial.cuda(),
            fast_req,
            fast_col,
            fast_lengths,
            fast_starts,
            True,
            uniform_length,
        )
        assert torch.equal(fast_ids.cpu(), reference)
        assert torch.equal(fast_tail.cpu(), contexts[:, 1:])
        torch.testing.assert_close(fast_req, req)
        torch.testing.assert_close(fast_col, col)
        torch.testing.assert_close(fast_lengths, lengths_t)
        torch.testing.assert_close(fast_starts, starts)

        fast_scratch = torch.full_like(scratch, -1)
        fast_ids, fast_tail = flat(
            flat_ids.cuda(),
            initial.cuda(),
            fast_req,
            fast_col,
            fast_lengths,
            fast_starts,
            False,
            uniform_length,
            tail_out=fast_scratch,
            tail_block_rows=stride,
        )
        assert torch.equal(fast_ids.cpu(), reference)
        assert fast_tail is None
        torch.testing.assert_close(fast_scratch, scratch)


@_requires_cuda
def test_ple_page_gather_pair_matches_cpu_reads() -> None:
    context = torch.empty((3, 4), dtype=torch.long, device="cuda")[:, :2]
    conv_storage = torch.empty((3, 32), dtype=torch.bfloat16, device="cuda")
    conv = conv_storage.as_strided((3, 4, 6), (32, 6, 1))
    context[1:] = torch.tensor([[11, 12], [21, 22]], device="cuda")
    conv[1:] = torch.arange(48, device="cuda").reshape(2, 4, 6)
    pages = torch.tensor([0, 2, 1, 0], dtype=torch.int32, device="cuda")

    actual_context, actual_conv = ple_page_gather_pair(
        context, conv, pages, context.stride(0), conv.stride(0), 99
    )
    cpu_pages = pages.cpu()
    expected_context = Qwen4ExpPLELayer._read_pages(context.cpu(), cpu_pages, 99)
    expected_conv = Qwen4ExpPLELayer._read_pages(conv.cpu(), cpu_pages)
    torch.testing.assert_close(actual_context.cpu(), expected_context, atol=0, rtol=0)
    torch.testing.assert_close(actual_conv.cpu(), expected_conv, atol=0, rtol=0)


@pytest.mark.parametrize("lengths", _PLE_LENGTH_CASES)
def test_ple_final_context_matches_token_contexts(lengths) -> None:
    ngram_size = 3
    context_len = ngram_size - 1
    stub, token_contexts, _ = _ple_stub(ngram_size, conv_kernel_size=4, channels=4)
    stub.context_len = context_len
    bs, total = len(lengths), sum(lengths)
    torch.manual_seed(4)
    flat_ids = torch.randint(1, 50, (total,), dtype=torch.long)
    initial = torch.randint(1, 50, (bs, context_len), dtype=torch.long)
    index = Qwen4ExpPLELayer._batch_indices(lengths, flat_ids.device)
    _, _, lengths_t, starts, _, _, _ = index

    _, ref_final = token_contexts(flat_ids, initial, lengths, index)
    got_final = Qwen4ExpPLELayer._final_context.__get__(stub)(
        flat_ids, initial, lengths_t, starts
    )

    assert torch.equal(got_final, ref_final)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE conv requires CUDA"
)
@pytest.mark.parametrize("lengths", [[1, 1, 1, 1], [3, 1, 5], [0, 4, 2], [7]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ple_conv_fused_matches_torch(lengths, dtype) -> None:
    stub, _, _ = _ple_stub(ngram_size=3, conv_kernel_size=4, channels=8)
    stub.conv1d = stub.conv1d.to("cuda", dtype)
    state_len = stub.conv_state_len
    bs, total = len(lengths), sum(lengths)
    torch.manual_seed(3)
    values = torch.randn(total, 8, dtype=dtype, device="cuda")
    initial = torch.randn(bs, 8, state_len, dtype=dtype, device="cuda")
    req, col, lengths_t, _, max_len, tot, _ = Qwen4ExpPLELayer._batch_indices(
        lengths, torch.device("cuda")
    )

    ref = stub._conv_sequences_torch(
        values, initial, req, col, lengths_t, max_len, tot, bs
    )
    got = stub._conv_sequences_cuda(values, initial, req, col, lengths_t, tot, bs, True)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(got[0], ref[0], rtol=tol, atol=tol)
    assert torch.equal(got[1], ref[1])  # final windows are pure copies
    assert torch.equal(got[2], ref[2])  # intermediate windows likewise

    # need_intermediate=False keeps output/final and skips the big windows
    # materialization entirely.
    skipped = stub._conv_sequences_cuda(
        values, initial, req, col, lengths_t, tot, bs, False
    )
    torch.testing.assert_close(skipped[0], ref[0], rtol=tol, atol=tol)
    assert torch.equal(skipped[1], ref[1])
    assert skipped[2].shape[0] == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE conv requires CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ple_conv_epilogue_folds_full_width_adds(dtype) -> None:
    lengths = [3, 1, 5]
    channels = 8
    stub, _, _ = _ple_stub(ngram_size=3, conv_kernel_size=4, channels=channels)
    stub.conv1d = stub.conv1d.to("cuda", dtype)
    state_len = stub.conv_state_len
    bs, total = len(lengths), sum(lengths)
    torch.manual_seed(4)
    values = torch.randn(total, channels, dtype=dtype, device="cuda")
    initial = torch.randn(bs, channels, state_len, dtype=dtype, device="cuda")
    gated = torch.randn(total, channels, dtype=dtype, device="cuda")
    # A row slice of a wider buffer: strided rows must feed the kernel directly.
    residual = torch.randn(total, 2 * channels, dtype=dtype, device="cuda")[
        :, :channels
    ]
    req, col, lengths_t, _, _, tot, _ = Qwen4ExpPLELayer._batch_indices(
        lengths, torch.device("cuda")
    )

    plain = stub._conv_sequences_cuda(
        values, initial, req, col, lengths_t, tot, bs, True
    )
    fused = stub._conv_sequences_cuda(
        values,
        initial,
        req,
        col,
        lengths_t,
        tot,
        bs,
        True,
        add_terms=(gated, residual),
    )

    # The epilogue stands in for separate tensor adds. Rounding each fold to a
    # store dtype narrower than the fp32 accumulator reproduces them exactly; a
    # pure fp32 stream has no such barrier after the SiLU, so it keeps one more
    # bit of the product and may land an ulp away (the more accurate way).
    def matches(got, want):
        if dtype == torch.float32:
            torch.testing.assert_close(got, want)
        else:
            assert torch.equal(got, want)

    # Folding addends must leave the carried state outputs untouched.
    assert torch.equal(fused[1], plain[1])
    assert torch.equal(fused[2], plain[2])
    matches(fused[0], residual + (gated + plain[0]))

    # One addend folds too, and the unused slot stays unread.
    single = stub._conv_sequences_cuda(
        values, initial, req, col, lengths_t, tot, bs, False, add_terms=(gated,)
    )
    matches(single[0], gated + plain[0])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE conv requires CUDA"
)
@pytest.mark.parametrize("width,channels", [(4, 10240), (8, 32768)])
def test_ple_conv_commits_compact_verify_scratch(width, channels) -> None:
    from tokenspeed_kernel.ops.kvcache.triton import copy_state_rows_compact

    batch, state = 8, 9
    stub, _, _ = _ple_stub(ngram_size=3, conv_kernel_size=4, channels=channels)
    stub.conv1d = stub.conv1d.to("cuda", torch.bfloat16)
    lengths = [width] * batch
    req, col, lengths_t, starts, _, total, _ = Qwen4ExpPLELayer._batch_indices(
        lengths, torch.device("cuda")
    )
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    values = torch.randn(total, channels, **opts)
    initial = torch.randn(batch, channels, state, **opts)
    args = (values, initial, req, col, lengths_t, total, batch, True)
    add_terms = (torch.randn_like(values), torch.randn_like(values))
    reference, _, windows = stub._conv_sequences_cuda(
        *args, starts=starts, add_terms=add_terms
    )
    windows = torch.cat(
        (initial[:, None], windows.view(batch, width, channels, state)), dim=1
    )
    scratch = torch.empty_like(windows).flatten(0, 1)
    output = torch.empty_like(initial)
    requests = torch.arange(batch, device="cuda")
    src_rows = requests * (width + 1)
    src, dst = [
        torch.tensor([t.data_ptr()], device="cuda", dtype=torch.uint64)
        for t in (scratch, output)
    ]
    strides = torch.tensor([output.stride(0)], device="cuda", dtype=torch.int64)

    def run():
        conv, _, _ = stub._conv_sequences_cuda(
            *args,
            starts=starts,
            add_terms=add_terms,
            windows_out=scratch,
            windows_block_rows=width + 1,
        )
        copy_state_rows_compact(
            src,
            dst,
            src_rows,
            requests,
            row_bytes=output.stride(0) * output.element_size(),
            dst_row_strides=strides,
            scratch=scratch,
            verify_width=width,
        )
        return conv

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        conv = run()
    for offset in range(width + 1):
        accepted = (requests + offset) % (width + 1)
        src_rows.copy_(requests * (width + 1) + accepted)
        graph.replay()
        torch.testing.assert_close(conv, reference, atol=0, rtol=0)
        torch.testing.assert_close(output, windows[requests, accepted], atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE conv requires CUDA"
)
def test_ple_conv_accepts_precomputed_starts() -> None:
    """A handed-down scan must address exactly what the internal one did."""
    lengths = [3, 1, 5]  # ragged, so starts is not a plain multiple of anything
    channels = 8
    dtype = torch.bfloat16
    stub, _, _ = _ple_stub(ngram_size=3, conv_kernel_size=4, channels=channels)
    stub.conv1d = stub.conv1d.to("cuda", dtype)
    bs, total = len(lengths), sum(lengths)
    torch.manual_seed(7)
    values = torch.randn(total, channels, dtype=dtype, device="cuda")
    initial = torch.randn(bs, channels, stub.conv_state_len, dtype=dtype, device="cuda")
    req, col, lengths_t, starts, _, tot, _ = Qwen4ExpPLELayer._batch_indices(
        lengths, torch.device("cuda")
    )

    rescanned = stub._conv_sequences_cuda(
        values, initial, req, col, lengths_t, tot, bs, True
    )
    reused = stub._conv_sequences_cuda(
        values, initial, req, col, lengths_t, tot, bs, True, starts=starts
    )

    for handed, internal in zip(reused, rescanned):
        assert torch.equal(handed, internal)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE page access requires CUDA"
)
def test_ple_page_scatter_skips_null_pages_and_page_padding() -> None:
    pages, channels, state = 6, 4, 3
    row_numel = channels * state
    # The plan may pad a page past the row it holds, so the field view is
    # strided rather than contiguous; a kernel assuming dense pages would read
    # and write the wrong rows here.
    pad = 7
    torch.manual_seed(6)
    base = torch.randn(pages * (row_numel + pad), dtype=torch.bfloat16, device="cuda")
    field = base.as_strided((pages, channels, state), (row_numel + pad, state, 1))
    page_ids = torch.tensor([2, 0, 4], dtype=torch.int32, device="cuda")

    values = torch.randn(3, channels, state, dtype=torch.bfloat16, device="cuda")
    before = base.clone()
    Qwen4ExpPLELayer._write_pages(field, page_ids, values)

    assert torch.equal(field[2], values[0])
    assert torch.equal(field[4], values[2])
    # The null page's row, the untargeted pages and every pad element are left
    # exactly as they were.
    touched = torch.zeros_like(base, dtype=torch.bool)
    for page in (2, 4):
        start = page * (row_numel + pad)
        touched[start : start + row_numel] = True
    assert torch.equal(base[~touched], before[~touched])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE page access requires CUDA"
)
def test_ple_page_gather_pair_keeps_int64_default_exact() -> None:
    context = torch.zeros(4, 2, dtype=torch.int64, device="cuda")
    context[3] = torch.tensor([11, 12], device="cuda")
    conv = torch.zeros(4, 2, 4, dtype=torch.bfloat16, device="cuda")
    page_ids = torch.tensor([3, 0], dtype=torch.int32, device="cuda")
    # Past fp32's exactly-representable range: the fill must stay integral.
    eos = 2**33 + 1

    read, _ = ple_page_gather_pair(
        context, conv, page_ids, context.stride(0), conv.stride(0), eos
    )

    assert read.dtype == torch.int64
    assert torch.equal(read[0], context[3])
    assert torch.equal(read[1], torch.full_like(read[1], eos))


def test_ple_kv_proj_shard_loader_routes_rows() -> None:
    stub = SimpleNamespace(hc_hidden_size=8, hidden_size=4)
    load = Qwen4ExpPLELayer._load_kv_proj_shard.__get__(stub)
    param = torch.zeros(12, 6)
    key_w = torch.randn(8, 6)
    value_w = torch.randn(4, 6)

    load(param, key_w, "key")
    load(param, value_w, "value")

    assert torch.equal(param[:8], key_w)
    assert torch.equal(param[8:], value_w)
    with pytest.raises(ValueError):
        load(param, torch.randn(5, 6), "key")


def _gate_norm_stub(hc_count: int, hidden_size: int, dtype, device):
    """PLE-layer attribute bag with real grouped norms for the gating chain."""

    stub = SimpleNamespace(
        hc_count=hc_count,
        hidden_size=hidden_size,
        hc_hidden_size=hc_count * hidden_size,
    )
    torch.manual_seed(42)
    for name in ("norm_key", "norm_query", "norm_conv"):
        norm = GroupedGemmaRMSNorm(
            hc_count * hidden_size, 1e-6, group_size=hidden_size
        ).to(device)
        with torch.no_grad():
            norm.weight.normal_(std=0.5)
        norm.gemma_weight = (norm.weight.data + 1.0).to(dtype)
        norm.weight.data = norm.weight.data.to(dtype)
        setattr(stub, name, norm)
    return stub


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused PLE gating requires CUDA"
)
@pytest.mark.parametrize(
    "dtype,hc_count,hidden_size,total",
    [
        (torch.float32, 4, 512, 333),
        (torch.bfloat16, 4, 2048, 257),
        (torch.bfloat16, 2, 1024, 1),
    ],
)
def test_ple_gate_norm_fused_matches_unfused(
    dtype, hc_count, hidden_size, total
) -> None:
    stub = _gate_norm_stub(hc_count, hidden_size, dtype, "cuda")
    torch.manual_seed(0)
    # Build key/value as kv_proj-style split views so the kernel's strided
    # addressing is exercised.
    kv = torch.randn(
        total, hc_count * hidden_size + hidden_size, dtype=dtype, device="cuda"
    )
    key, value = kv.split([hc_count * hidden_size, hidden_size], dim=-1)
    query = torch.randn(total, hc_count * hidden_size, dtype=dtype, device="cuda")

    ref_gated, ref_norm = Qwen4ExpPLELayer._gate_and_norm_torch.__get__(stub)(
        key, query, value
    )
    got_gated, got_norm = Qwen4ExpPLELayer._gate_and_norm_cuda.__get__(stub)(
        key, query, value
    )

    if dtype == torch.bfloat16:
        # The fused reduction can round one BF16 ULP away from the eager
        # reduction at this width (0.0625 for the observed output range).
        rtol, atol = 5e-2, 6.25e-2
    else:
        rtol, atol = 2e-5, 2e-5
    torch.testing.assert_close(got_gated, ref_gated, rtol=rtol, atol=atol)
    torch.testing.assert_close(got_norm, ref_norm, rtol=rtol, atol=atol)

    empty_gated, empty_norm = Qwen4ExpPLELayer._gate_and_norm_cuda.__get__(stub)(
        key[:0], query[:0], value[:0]
    )
    assert empty_gated.shape == (0, hc_count * hidden_size)
    assert empty_norm.shape == (0, hc_count * hidden_size)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="host n-gram gather requires CUDA"
)
@pytest.mark.parametrize("store_fp8", [False, True])
def test_ple_host_prefetch_matches_inline_gather(store_fp8: bool) -> None:
    """The side-stream prefetch must land the same rows as the inline gather.

    ``start_flat_gather`` issues the copy on a private stream and returns before
    it lands; ``finish_flat_gather`` is the join. A missing barrier would read
    the destination early and diverge nondeterministically, so equality here is
    what proves the cross-stream handoff is ordered.
    """

    _, host = _ngram_embedding_pair(store_fp8)

    lengths = [5, 1, 9]
    tokens = sum(lengths)
    torch.manual_seed(4)
    input_ids = torch.randint(0, 128, (tokens,), device="cuda")
    initial = torch.full((len(lengths), 2), 7, dtype=torch.long, device="cuda")
    req = torch.repeat_interleave(
        torch.arange(len(lengths), device="cuda"),
        torch.tensor(lengths, device="cuda"),
    )
    col = torch.cat([torch.arange(length, device="cuda") for length in lengths])
    lengths_t = torch.tensor(lengths, device="cuda", dtype=torch.long)
    starts = torch.cumsum(torch.tensor([0] + lengths[:-1], device="cuda"), dim=0)

    inline, _ = _lookup_flat(host, input_ids, initial, req, col, starts)
    ids, _ = host._ngram_ids_flat_cuda(
        input_ids, initial, req, col, lengths_t, starts, False, 0
    )
    pending = host.lookup.start(ids, host.lookup.make_layout(None, ids.shape[0]))
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.ones(1024, device="cuda").square_()
        prefetched = host.lookup.finish(pending)
        torch.cuda.current_stream().synchronize()

    assert host.lookup._gather_stream is not None
    torch.testing.assert_close(prefetched, inline, rtol=0, atol=0)


def _ple_checkpoint_loader_stub(
    store_dtype: torch.dtype,
    offload: bool = False,
) -> tuple[torch.nn.Module, Qwen4ExpNGramEmbedding]:
    root = torch.nn.Module()
    ple = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
    torch.nn.Module.__init__(ple)
    ple.lookup = PLELookup.__new__(PLELookup)
    torch.nn.Module.__init__(ple.lookup)
    ple.lookup.shared_table = None
    ple.lookup.peer_ptrs = None
    ple.lookup.table_group = (0,)
    ple.lookup.head_dim = 4
    ple.lookup.embed_store_dtype = (
        torch.float8_e4m3fn if store_dtype == torch.float8_e4m3fn else None
    )
    ple.lookup._checkpoint_weight_scale = 1.0
    ple.lookup._host_cache = None
    ple.lookup.offload_embedding = offload
    ple.lookup._compute_device = torch.device("cpu")

    embedding = torch.nn.Module()
    embedding.org_vocab_size = 8
    embedding.num_embeddings_per_partition = 8
    embedding.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=8,
    )
    embedding.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(8, 4, dtype=store_dtype), requires_grad=False),
    )
    ple.lookup.ngram_embedding = embedding
    root.ple = ple
    return root, ple


def test_ple_offload_loader_records_scalar_scale_without_row_buffer() -> None:
    """A pre-quantized checkpoint into an offloaded table keeps a scalar scale.

    Offloading exists to keep the table off the device, so the loader must not
    fall back to a per-row scale buffer; it records the single checkpoint scale
    and leaves the FP8 payload untouched for the gather kernel to dequant.
    """

    root, ple = _ple_checkpoint_loader_stub(torch.float8_e4m3fn, offload=True)
    source = torch.tensor(
        [
            [-48.0, 72.0, -80.0, 64.0],
            [10.0, 20.0, 144.0, -88.0],
            [1.0, -2.0, 3.0, -4.0],
            [32.0, 40.0, -56.0, 8.0],
            [0.5, -0.5, 0.25, -0.25],
            [96.0, -112.0, 128.0, -144.0],
            [6.0, 7.0, 8.0, 9.0],
            [-16.0, -24.0, 48.0, 80.0],
        ],
        dtype=torch.float8_e4m3fn,
    )
    checkpoint_scale = torch.tensor([2.0e-4], dtype=torch.bfloat16)
    weights = [
        ("ple.ngram_embedding.weight_scale", checkpoint_scale),
        ("ple.ngram_embedding.shard_0.weight", source),
    ]

    loaded = load_qwen4_exp_weights(
        root,
        SimpleNamespace(num_experts=None, split_ngram_parts=1),
        SimpleNamespace(),
        weights,
        quant_config=None,
        include_visual=False,
    )

    assert ple.lookup._checkpoint_weight_scale == pytest.approx(
        checkpoint_scale.float().item()
    )
    # The FP8 payload is preserved verbatim; the scale is applied only at gather.
    assert torch.equal(ple.lookup.ngram_embedding.weight, source)
    assert loaded == {"ple.lookup.ngram_embedding.weight"}


@pytest.mark.parametrize(
    "indexed, error",
    [
        (False, "needs a standard safetensors checkpoint"),
        (True, "No matching PLE table"),
    ],
)
def test_ple_prescan_rejects_invalid_checkpoint(tmp_path, indexed, error):
    _, embedding = _ple_checkpoint_loader_stub(torch.float8_e4m3fn)
    filename = "weights.safetensors"
    save_file({"other.weight": torch.ones(1)}, str(tmp_path / filename))
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"other.weight": filename}})
        )
    with pytest.raises(ValueError, match=error):
        _prescan_ple_scale(embedding.lookup, tmp_path, lambda name: None)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("offload", [False, True])
def test_ple_online_fp8_checkpoint_prescan(monkeypatch, tmp_path, draft, offload):
    _, ple = _ple_checkpoint_loader_stub(torch.float8_e4m3fn, offload=offload)
    if draft:
        # The draft head is built by its real constructor; only the transformer
        # (GPU kernels) is substituted, and it carries the PLE under test.
        monkeypatch.setattr(
            qwen4_exp_nextn, "Qwen4ExpDraftModel", _SharedHeadDraftTransformer
        )
        model = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(
            PretrainedConfig(
                hidden_size=128,
                vocab_size=128,
                hc_count=4,
                rms_norm_eps=1e-6,
                num_hidden_layers=1,
                tie_word_embeddings=False,
                draft_moe_quantization="none",
                num_experts=None,
                split_ngram_parts=2,
            ),
            Mapping(rank=0, world_size=1),
        )
        checkpoint_prefix = "mtp."
    else:
        model = Qwen4ExpForCausalLM.__new__(Qwen4ExpForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_experts=None, split_ngram_parts=2)
        model.mapping = Mapping(rank=0, world_size=1)
        model.quant_config = None
        model.model = torch.nn.Module()
        checkpoint_prefix = "model."
    model.model.ple = ple

    source = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    for indexed, peak in ((False, -121), (True, -248), (True, 0)):
        if peak:
            source[-1, -1] = peak
        else:
            source.zero_()
        tensors = {
            f"{checkpoint_prefix}ple.ngram_embedding.shard_{i}.weight": rows
            for i, rows in enumerate(source.chunk(2))
        }
        if not indexed:
            save_file(tensors, str(tmp_path / "model.safetensors"))
        else:
            weight_map = {}
            for i, (name, rows) in enumerate(tensors.items(), 1):
                filename = f"model-{i:05}-of-00002.safetensors"
                save_file({name: rows}, str(tmp_path / filename))
                weight_map[name] = filename
            (tmp_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
        weights = loader.get_checkpoint_weights(
            str(tmp_path), None, model, model.mapping
        )
        assert model.load_weights(weights) == {
            "model.ple.lookup.ngram_embedding.weight"
        }
        scale = (source.float().abs().max() / 448).bfloat16().item()
        expected = (source.float() / scale).clamp(-448, 448) if scale else source
        assert ple.lookup._checkpoint_weight_scale == scale
        assert torch.equal(
            ple.lookup.ngram_embedding.weight.view(torch.uint8),
            expected.to(torch.float8_e4m3fn).view(torch.uint8),
        )


@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("store_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_ple_prequantized_checkpoint_scale_is_applied(
    scale_first: bool,
    store_dtype: torch.dtype,
) -> None:
    root, ple = _ple_checkpoint_loader_stub(store_dtype)
    source = torch.tensor(
        [
            [-48.0, 72.0, -80.0, 64.0],
            [10.0, 20.0, 144.0, -88.0],
            [1.0, -2.0, 3.0, -4.0],
            [32.0, 40.0, -56.0, 8.0],
            [0.5, -0.5, 0.25, -0.25],
            [96.0, -112.0, 128.0, -144.0],
            [6.0, 7.0, 8.0, 9.0],
            [-16.0, -24.0, 48.0, 80.0],
        ],
        dtype=torch.float8_e4m3fn,
    )
    checkpoint_scale = torch.tensor([2.0e-4], dtype=torch.bfloat16)
    shard = ("ple.ngram_embedding.shard_0.weight", source)
    scale_weight = ("ple.ngram_embedding.weight_scale", checkpoint_scale)
    weights = [scale_weight, shard] if scale_first else [shard, scale_weight]

    loaded = load_qwen4_exp_weights(
        root,
        SimpleNamespace(num_experts=None, split_ngram_parts=1),
        SimpleNamespace(),
        weights,
        quant_config=None,
        include_visual=False,
    )

    expected_scale = checkpoint_scale.float().item()
    restored = ple.lookup.ngram_embedding.weight.float()
    if store_dtype == torch.float8_e4m3fn:
        assert torch.equal(ple.lookup.ngram_embedding.weight, source)
        assert ple.lookup._checkpoint_weight_scale == expected_scale
        restored = restored * expected_scale
    torch.testing.assert_close(
        restored,
        source.float() * expected_scale,
        rtol=1e-2,
        atol=1e-5,
    )
    assert loaded == {"ple.lookup.ngram_embedding.weight"}


_PLE_LAYER_PREFIX = "model.language_model.layers.1.ple"
_PLE_TABLE_PREFIX = f"{_PLE_LAYER_PREFIX}.ple_embedding.ngram_embedding"


def _checkpoint_quant_config(kind: str):
    """The quantization config each checkpoint format declares, if any."""

    if kind == "none":
        return None
    if kind.startswith("modelopt"):
        layers = {"model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}}
        if kind == "modelopt_fp8_table":
            layers[_PLE_TABLE_PREFIX] = {"quant_algo": "FP8"}
        return ModelOptMixedConfig.from_config(
            {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        )
    fp8 = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        # As in Qwen/Qwen3.8-Flash-Next-FP8, the PLE projections stay BF16.
        "modules_to_not_convert": [
            f"{_PLE_LAYER_PREFIX}.key_proj",
            f"{_PLE_LAYER_PREFIX}.value_proj",
        ],
    }
    if kind == "hf_fp8_table":
        fp8["modules_to_convert"] = ["ple.ple_embedding.ngram_embedding"]
    return Fp8Config.from_config(fp8)


def _tiny_ple_config(**overrides) -> Qwen4ExpTextConfig:
    """A two-layer Qwen4-Exp text config whose second layer has PLE.

    ``ngram_vocab_size_base`` is tiny so the n-gram table is small; the hash
    geometry that decides which rows are read is unaffected by it.
    """

    kwargs = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[2],
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=257,
        make_ngram_vocab_size_divisible_by=8,
        hc_count=2,
        num_experts=None,
        eos_token_id=7,
    )
    kwargs.update(overrides)
    return Qwen4ExpTextConfig(**kwargs)


@pytest.mark.parametrize("enabled", [False, True])
def test_ple_hot_cache_cli_reaches_model_config(tmp_path, enabled):
    from tokenspeed.runtime.engine.rank_setup import load_model_config

    _tiny_ple_config(
        architectures=["Qwen4ExpForCausalLM"], ple_offload_embedding=True
    ).save_pretrained(tmp_path)
    argv = ["--model", str(tmp_path)]
    if enabled:
        argv.append("--enable-ple-hot-cache")
    args = prepare_server_args(argv)
    config = load_model_config(args, args.model, draft_of=None)

    assert config.hf_text_config.enable_ple_hot_cache is enabled
    assert config.hf_text_config.ple_offload_embedding is True
    if enabled:
        draft_path = tmp_path / "draft"
        _tiny_ple_config(
            architectures=["Qwen4ExpForCausalLM"],
            ple_layer_ids=[],
        ).save_pretrained(draft_path)
        draft_config = load_model_config(args, str(draft_path), draft_of=config)
        assert draft_config.hf_text_config.enable_ple_hot_cache is False


@pytest.mark.parametrize("qwen4_exp", [False, True], ids=["llama", "qwen4-without-ple"])
def test_ple_hot_cache_cli_rejects_targets_without_ple(tmp_path, qwen4_exp):
    from transformers import LlamaConfig

    from tokenspeed.runtime.engine.rank_setup import load_model_config

    config = (
        _tiny_ple_config(architectures=["Qwen4ExpForCausalLM"], ple_layer_ids=[])
        if qwen4_exp
        else LlamaConfig(architectures=["LlamaForCausalLM"])
    )
    config.save_pretrained(tmp_path)
    args = prepare_server_args(["--model", str(tmp_path), "--enable-ple-hot-cache"])
    with pytest.raises(ValueError, match="requires a Qwen4 target model with PLE"):
        load_model_config(args, args.model, draft_of=None)


@pytest.mark.parametrize(
    ("checkpoint", "ple_embed_dtype", "expect_fp8"),
    [
        ("none", None, False),
        ("none", "float8_e4m3fn", True),
        ("modelopt", None, False),
        ("modelopt_fp8_table", None, True),
        ("hf_fp8", None, False),
        ("hf_fp8_table", None, True),
    ],
)
def test_ple_table_storage_follows_checkpoint(
    checkpoint: str, ple_embed_dtype: str | None, expect_fp8: bool
) -> None:
    """Without ``ple_embed_dtype`` the n-gram table keeps the checkpoint's format.

    ModelOpt mixed-precision exports list an FP8 table in ``quantized_layers``
    and Hugging Face fp8 exports in ``modules_to_convert``; either keeps the
    table in FP8, and a checkpoint that declares neither stores the compute
    dtype. An explicit ``float8_e4m3fn`` stores FP8 regardless.
    """

    layer = Qwen4ExpPLELayer(
        _tiny_ple_config(ple_embed_dtype=ple_embed_dtype, ple_offload_embedding=False),
        Mapping(rank=0, world_size=1),
        layer_id=1,
        ple_layer_index=0,
        quant_config=_checkpoint_quant_config(checkpoint),
        prefix=_PLE_LAYER_PREFIX,
    )

    expected = torch.float8_e4m3fn if expect_fp8 else torch.get_default_dtype()
    assert layer.ple_embedding.lookup.ngram_embedding.weight.dtype == expected


def test_full_replica_dp_ranks_need_the_ple_table_on_every_rank(tmp_path):
    """Attention-DP ranks that hold every other layer whole do not keep their
    forwards in step, which a table sharded across them would need."""
    Qwen4ExpConfig(
        architectures=["Qwen4ExpForCausalLM"],
        text_config=_tiny_ple_config(ple_offload_embedding=False).to_dict(),
    ).save_pretrained(tmp_path)
    argv = [
        "--model",
        str(tmp_path),
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "2",
        "--moe-tp-size",
        "1",
    ]

    def build(extra):
        args = prepare_server_args([*argv, *extra])
        assert not args.mapping.requires_forward_coordination
        args.mapping.rank = 1
        return ModelConfig(
            str(tmp_path),
            trust_remote_code=False,
            model_override_args="{}",
            server_args=args,
            dtype="float32",
        )

    with pytest.raises(ValueError, match="--ple-table-layout attn_tp_sharded"):
        build([])
    model = build(["--ple-table-layout", "attn_tp_sharded"])
    assert model.hf_text_config.ple_table_layout == "attn_tp_sharded"


@pytest.mark.parametrize("layout", [None, "attn_tp_sharded", "shared", "peer_sharded"])
def test_ple_sharding_from_server_args(tmp_path, layout):

    Qwen4ExpConfig(
        architectures=["Qwen4ExpForCausalLM"],
        text_config=_tiny_ple_config(ple_offload_embedding=False).to_dict(),
    ).save_pretrained(tmp_path)
    argv = [
        "--model",
        str(tmp_path),
        "--world-size",
        "8",
        "--attn-tp-size",
        "2",
        "--data-parallel-size",
        "4",
    ]
    if layout:
        argv.extend(["--ple-table-layout", layout])
    args = prepare_server_args(argv)
    args.mapping.rank = 5
    model = ModelConfig(
        str(tmp_path),
        trust_remote_code=False,
        model_override_args="{}",
        server_args=args,
        dtype="float32",
    )
    assert model.hf_text_config.ple_table_layout == (layout or "global_sharded")

    def build():
        return Qwen4ExpNGramEmbedding(
            model.hf_text_config, args.mapping, 64, 0, None, "ple_embedding"
        ).lookup

    if layout in ("shared", "peer_sharded"):
        with pytest.raises(ValueError, match="requires host offloading"):
            build()
    else:
        assert build().table_group == (
            (4, 5) if layout == "attn_tp_sharded" else tuple(range(8))
        )


def test_ple_table_rejects_unsupported_storage_dtype() -> None:
    config = _tiny_ple_config(ple_embed_dtype="bfloat16", ple_offload_embedding=False)

    with pytest.raises(ValueError, match="ple_embed_dtype"):
        Qwen4ExpNGramEmbedding(
            config, Mapping(rank=0, world_size=1), 64, 0, None, "ple_embedding"
        )


def test_fp8_config_matches_modules_to_convert_on_module_boundaries() -> None:
    quant_config = _checkpoint_quant_config("hf_fp8_table")

    assert quant_config.stores_fp8_embedding(_PLE_TABLE_PREFIX)
    assert quant_config.stores_fp8_embedding("ple.ple_embedding.ngram_embedding")
    assert not quant_config.stores_fp8_embedding(
        "model.language_model.layers.1.xple.ple_embedding.ngram_embedding"
    )


@_requires_cuda
@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("offload", [False, True])
def test_ple_fp8_checkpoint_table_reads_like_dequantized_table(
    offload: bool, scale_first: bool
) -> None:
    """Keeping an FP8 checkpoint table in FP8 returns the dequantized rows.

    The kept table holds the checkpoint payload verbatim and applies the
    per-tensor scale at lookup; a table stored in the compute dtype applies the
    same scale at load. Lookups through both must match exactly.
    """

    config = _tiny_ple_config(ple_offload_embedding=offload, split_ngram_parts=1)
    mapping = Mapping(rank=0, world_size=1)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            kept, dequantized = [
                Qwen4ExpNGramEmbedding(
                    config,
                    mapping,
                    64,
                    0,
                    _checkpoint_quant_config(checkpoint),
                    f"{_PLE_LAYER_PREFIX}.ple_embedding",
                )
                for checkpoint in ("modelopt_fp8_table", "modelopt")
            ]
    finally:
        torch.set_default_dtype(previous_dtype)
    assert kept.lookup.embed_store_dtype == torch.float8_e4m3fn
    assert dequantized.lookup.embed_store_dtype is None

    torch.manual_seed(6)
    rows = kept.lookup.ngram_embedding.org_vocab_size
    payload = (
        (torch.randn(rows, kept.head_dim) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    shard = ("ple.ngram_embedding.shard_0.weight", payload)
    # The scale of the released checkpoints' table.
    scale = (
        "ple.ngram_embedding.weight_scale",
        torch.tensor([1.9931793212890625e-4], dtype=torch.bfloat16),
    )
    for embedding in (kept, dequantized):
        root = torch.nn.Module()
        root.ple = embedding
        load_qwen4_exp_weights(
            root,
            config,
            mapping,
            [scale, shard] if scale_first else [shard, scale],
            quant_config=None,
            include_visual=False,
        )

    assert torch.equal(kept.lookup.ngram_embedding.weight[:rows].cpu(), payload)
    contexts = torch.randint(0, 128, (96, 3), device="cuda")
    torch.testing.assert_close(kept(contexts), dequantized(contexts), rtol=0, atol=0)


def test_should_exclude_quant_module_expands_fused_members() -> None:
    from tokenspeed.runtime.layers.quantization.utils import (
        should_exclude_quant_module,
    )

    ple = "model.language_model.layers.1.ple"
    both_members = [f"{ple}.key_proj", f"{ple}.value_proj"]

    # Both member projections excluded -> the fused kv_proj is excluded.
    assert should_exclude_quant_module(f"{ple}.kv_proj", both_members)
    # A single excluded member leaves the fused module quantized.
    assert not should_exclude_quant_module(f"{ple}.kv_proj", [f"{ple}.key_proj"])
    # An explicit fused-name entry still matches directly.
    assert should_exclude_quant_module(f"{ple}.kv_proj", [f"{ple}.kv_proj"])
    # Unrelated sibling modules stay quantized.
    assert not should_exclude_quant_module(f"{ple}.conv1d", both_members)

    # The gate_up_proj member expansion keeps its behavior.
    mlp = "model.language_model.layers.0.mlp"
    assert should_exclude_quant_module(
        f"{mlp}.gate_up_proj", [f"{mlp}.gate_proj", f"{mlp}.up_proj"]
    )
    assert not should_exclude_quant_module(f"{mlp}.gate_up_proj", [f"{mlp}.up_proj"])


def test_ple_unsplit_checkpoint_key_maps_to_lookup():
    root, ple = _ple_checkpoint_loader_stub(torch.bfloat16)
    source = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    loaded = load_qwen4_exp_weights(
        root,
        SimpleNamespace(num_experts=None, split_ngram_parts=1),
        SimpleNamespace(),
        [("ple.ngram_embedding.weight", source)],
        quant_config=None,
        include_visual=False,
    )
    assert loaded == {"ple.lookup.ngram_embedding.weight"}
    assert list(dict(root.named_parameters())) == ["ple.lookup.ngram_embedding.weight"]
    assert torch.equal(ple.lookup.ngram_embedding.weight, source)


@_requires_cuda
def test_ple_ngram_reciprocals_are_derived_buffer() -> None:
    embedding, _ = _ngram_embedding_pair(False)
    sizes = embedding.ngram_heads_vocab_sizes
    reciprocal = embedding.ngram_mod_reciprocals
    expected = prepare_ngram_reciprocals(sizes.cpu().tolist(), device=sizes.device)
    assert torch.equal(reciprocal, expected)
    assert reciprocal.dtype == torch.uint64
    assert reciprocal.device == sizes.device
    assert "ngram_mod_reciprocals" in dict(embedding.named_buffers())
    assert "ngram_mod_reciprocals" not in embedding.state_dict()
    embedding = embedding.cpu().to(dtype=torch.float32).cuda()
    assert embedding.ngram_mod_reciprocals.dtype == torch.uint64
    assert torch.equal(embedding.ngram_mod_reciprocals, expected)
    replacement = sizes + 2
    embedding.load_state_dict({"ngram_heads_vocab_sizes": replacement}, strict=False)
    expected = prepare_ngram_reciprocals(
        replacement.cpu().tolist(), device=replacement.device
    )
    assert torch.equal(embedding.ngram_mod_reciprocals, expected)
    # The streaming model loader writes buffers directly, bypassing load_state_dict.
    load_qwen4_exp_weights(
        embedding,
        SimpleNamespace(num_experts=None, split_ngram_parts=1),
        SimpleNamespace(),
        [("ngram_heads_vocab_sizes", sizes)],
        quant_config=None,
        include_visual=False,
    )
    expected = prepare_ngram_reciprocals(sizes.cpu().tolist(), device=sizes.device)
    assert torch.equal(embedding.ngram_mod_reciprocals, expected)


@_requires_cuda
def test_ple_online_fp8_host_lookup_matches_device():
    device, host = _ngram_embedding_pair(True)
    rows = torch.randn_like(device.lookup.ngram_embedding.weight, dtype=torch.bfloat16)
    device.lookup.load_shard(rows, 0, 1, prescanned=False)
    host.lookup.load_shard(rows.cpu(), 0, 1, prescanned=False)
    ids = torch.randint(
        0,
        device.lookup.ngram_embedding.org_vocab_size,
        (7, device.ngram_heads),
        device="cuda",
    )
    layout = device.lookup.make_layout(None, 7)
    expected = device.lookup.finish(device.lookup.start(ids, layout))
    actual = host.lookup.finish(host.lookup.start(ids, layout))
    torch.testing.assert_close(actual, expected)


@_requires_cuda
def test_ple_device_lookup_cross_stream(monkeypatch):
    embedding, _ = _ngram_embedding_pair(False)
    lookup = embedding.lookup
    ids = torch.ones((4, embedding.ngram_heads), dtype=torch.int64, device="cuda")
    layout = lookup.make_layout(None, 4)
    expected = lookup.finish(lookup.start(ids, layout))
    pending = lookup.start(ids, layout)
    execution_stream = torch.cuda.current_stream()
    reduction = lookup.reduce_lookup

    def reduce_on_execution_stream(values):
        assert torch.cuda.current_stream() == execution_stream
        return reduction(values)

    monkeypatch.setattr(lookup, "reduce_lookup", reduce_on_execution_stream)
    with torch.cuda.stream(torch.cuda.Stream()):
        actual = lookup.finish(pending)
        actual = actual.clone()
        torch.cuda.current_stream().synchronize()
    torch.testing.assert_close(actual, expected)


def _lookup_flat(embedding, input_ids, initial, req, col, starts):
    lengths_t = torch.empty(initial.shape[0], device=input_ids.device, dtype=torch.long)
    ids, tail = embedding._ngram_ids_flat_cuda(
        input_ids, initial, req, col, lengths_t, starts, False, 0
    )
    lookup = embedding.lookup
    return (
        lookup.finish(lookup.start(ids, lookup.make_layout(None, ids.shape[0]))),
        tail,
    )


def _ngram_embedding_pair(
    store_fp8: bool,
    embedding_dim: int = 64,
    heads_per_ngram: int = 4,
) -> tuple[Qwen4ExpNGramEmbedding, Qwen4ExpNGramEmbedding]:
    """A device-resident and a host-offloaded n-gram table holding equal rows."""

    mapping = Mapping(rank=0, world_size=1)
    built = []
    for offload in (False, True):
        config = _tiny_ple_config(
            ple_embed_dtype="float8_e4m3fn" if store_fp8 else None,
            ple_offload_embedding=offload,
            heads_per_ngram=heads_per_ngram,
        )
        with torch.device("cuda"):
            built.append(
                Qwen4ExpNGramEmbedding(
                    config, mapping, embedding_dim, 0, None, "ple_embedding"
                )
            )
    device, host = built

    torch.manual_seed(3)
    rows = torch.randn(
        device.lookup.ngram_embedding.weight.shape, dtype=torch.bfloat16, device="cuda"
    )
    if store_fp8:
        values = rows.to(torch.float32)
        scale = (values.abs().amax() / 448.0).clamp_min(1e-12)
        payload = (values / scale).to(torch.float8_e4m3fn)
        scale = float(scale)
        device.lookup._checkpoint_weight_scale = scale
        host.lookup._checkpoint_weight_scale = scale
    else:
        payload = rows
    device.lookup.ngram_embedding.weight.data.copy_(payload)
    host.lookup.ngram_embedding.weight.data.copy_(payload.cpu())
    return device, host


@_requires_cuda
@pytest.mark.parametrize("store_fp8", [False, True])
@pytest.mark.parametrize("scale_mode", ["none", "scalar", "row"])
def test_ple_host_gather_shard_mask(store_fp8, scale_mode) -> None:
    payload = torch.arange(4 * 37, dtype=torch.float32).reshape(4, 37) / 16
    dtype = torch.float8_e4m3fn if store_fp8 else torch.bfloat16
    table = payload.to(dtype).pin_memory()
    ids = torch.tensor([9, 10, 13, 14, -1, 100], device="cuda")
    out = torch.full((6, 37), float("nan"), device="cuda", dtype=torch.bfloat16)
    scales = (
        torch.tensor([2.0, 3.0, 4.0, 5.0], device="cuda")
        if scale_mode == "row"
        else None
    )
    scalar = 0.5 if scale_mode == "scalar" else None
    ple_host_gather(table, ids, out, 10, 14, scalar, scales, table_shards=4)
    expected = torch.zeros_like(out)
    for output_row, local_row in [(1, 0), (2, 3)]:
        scale = (
            scales[local_row]
            if scales is not None
            else scalar if scalar is not None else 1.0
        )
        expected[output_row] = table[local_row].float().cuda() * scale
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="host n-gram gather requires CUDA"
)
@pytest.mark.parametrize("store_fp8", [False, True])
# The second shape is Qwen4-35B-A3B's: 16 n-gram heads (8 per n-gram) of width
# 128, so the gather reads 2048-wide rows.
@pytest.mark.parametrize(("embedding_dim", "heads_per_ngram"), [(64, 4), (2048, 8)])
def test_ple_host_gather_matches_device_lookup(
    store_fp8: bool, embedding_dim: int, heads_per_ngram: int
) -> None:
    device, host = _ngram_embedding_pair(store_fp8, embedding_dim, heads_per_ngram)
    assert device.ngram_heads == 2 * heads_per_ngram
    assert device.head_dim == embedding_dim // device.ngram_heads

    assert not host.lookup.ngram_embedding.weight.is_cuda
    # Pageable host storage has no device-visible address; the gather kernel
    # would fault on it rather than fall back.
    assert host.lookup.ngram_embedding.weight.is_pinned()

    lengths = [5, 1, 9]
    tokens = sum(lengths)
    torch.manual_seed(4)
    input_ids = torch.randint(0, 128, (tokens,), device="cuda")
    initial = torch.full((len(lengths), 2), 7, dtype=torch.long, device="cuda")
    req = torch.repeat_interleave(
        torch.arange(len(lengths), device="cuda"),
        torch.tensor(lengths, device="cuda"),
    )
    col = torch.cat([torch.arange(length, device="cuda") for length in lengths])
    starts = torch.cumsum(torch.tensor([0] + lengths[:-1], device="cuda"), dim=0)

    expected, _ = _lookup_flat(device, input_ids, initial, req, col, starts)
    got, _ = _lookup_flat(host, input_ids, initial, req, col, starts)

    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    # Both paths read the same stored payload and apply the same per-row scale,
    # so the only permitted difference is the order of the fp8 -> compute cast.
    torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="host n-gram gather requires CUDA"
)
def test_ple_host_table_skips_device_allocation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The table must never be materialized on the device, not even briefly.

    A production table is tens of gigabytes, so a construct-then-move
    implementation would OOM before it ever reached the host.
    """

    caplog.set_level(logging.INFO, logger="tokenspeed.runtime.layers.qwen4_exp_ple")
    # Offloading defaults to on only for CUDA builds, so request it explicitly.
    config = _tiny_ple_config(
        ngram_vocab_size_base=1_000_003, ple_offload_embedding=True
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.max_memory_allocated()
    with torch.device("cuda"):
        embedding = Qwen4ExpNGramEmbedding(
            config, Mapping(rank=0, world_size=1), 64, 0, None, "ple_embedding"
        )
    growth = torch.cuda.max_memory_allocated() - before

    table_bytes = embedding.lookup.ngram_embedding.weight.numel() * 2
    assert growth < table_bytes // 4


class _SharedHeadDraftTransformer(torch.nn.Module):
    """CPU substitute for the GPU transformer; head construction remains real."""

    def __init__(self, config, mapping, quant_config, prefix):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.qsa_indexers = []


@pytest.mark.parametrize("attention_dp", [False, True])
def test_qwen4_exp_nextn_shares_unquantized_target_head(monkeypatch, attention_dp):
    from tokenspeed.runtime.layers.linear import ReplicatedLinear
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
    from tokenspeed.runtime.layers.quantization.nvfp4 import Nvfp4Config

    monkeypatch.setattr(
        qwen4_exp_nextn, "Qwen4ExpDraftModel", _SharedHeadDraftTransformer
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    config = PretrainedConfig(
        hidden_size=128,
        vocab_size=128,
        hc_count=4,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        draft_moe_quantization="none",
    )
    mapping = Mapping(
        rank=0,
        world_size=2 if attention_dp else 1,
        attn_tp_size=1,
        attn_dp_size=2 if attention_dp else 1,
    )
    quant = Nvfp4Config(
        exclude_modules=["lm_head", "mtp.fc_embedding", "mtp.fc_hidden"]
    )
    draft = qwen4_exp_nextn.Qwen4ExpForCausalLMNextN(config, mapping, quant)
    target_head = ReplicatedLinear(
        128,
        128,
        bias=False,
        quant_config=quant,
        prefix="lm_head",
        params_dtype=torch.bfloat16,
    )
    with torch.no_grad():
        target_head.weight.copy_(torch.randn_like(target_head.weight))
    embed = torch.nn.Embedding(128, 128, dtype=torch.bfloat16).weight
    draft.set_embed_and_head_module(embed, target_head)
    hidden = torch.randn(3, 128, dtype=torch.bfloat16)
    metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
    actual = draft.logits_processor._get_logits(
        hidden,
        draft.lm_head,
        metadata,
        require_full_vocab=False,
    )
    torch.testing.assert_close(
        actual, torch.nn.functional.linear(hidden, target_head.weight)
    )
    assert draft.lm_head is target_head
    assert draft.model.embed_tokens.weight is embed


class _HyperConnectionAttentionTail(_Qwen4ExpDecoderMixin, torch.nn.Module):
    def __init__(self, mapping, layer_id, is_moe, prev_is_moe):
        super().__init__()
        self.comm_manager = CommManager(
            mapping,
            layer_id,
            is_moe,
            prev_is_moe,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        config = HyperConnectionConfig(
            hc_count=4,
            hidden_size=8,
            hc_lowrank=4,
            params_dtype=torch.float32,
        )
        self.attn_hyper_connection = GatedResidualSimple(config).cuda()
        self.mlp_hyper_connection = GatedResidualSimple(config).cuda()


@_requires_cuda
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rows", [1, 7, 8])
@pytest.mark.parametrize(
    "layer_id,is_moe,prev_is_moe",
    [
        (0, True, True),
        (1, True, True),
        (1, True, False),
        (1, False, True),
        (1, False, False),
    ],
)
def test_hyperconnection_attention_residual_rows(
    monkeypatch,
    rank,
    rows,
    layer_id,
    is_moe,
    prev_is_moe,
):
    mapping = Mapping(
        rank=rank,
        world_size=8,
        attn_tp_size=2,
        attn_dp_size=4,
        dense_tp_size=2,
        moe_tp_size=1,
        moe_ep_size=8,
        lm_head_tp_size=1,
    )
    layer = _HyperConnectionAttentionTail(mapping, layer_id, is_moe, prev_is_moe)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        global_num_tokens=[rows] * 8,
    )
    hyper_input = torch.randn(rows, 32, device="cuda")
    output = torch.randn(rows, 8, device="cuda")
    _, residuals = layer.attn_hyper_connection.mix(hyper_input, normalized=None)
    counts = layer.comm_manager.attn_tp_group_scattered_num_tokens(ctx)
    start = sum(counts[:rank])
    selected = slice(start, start + counts[rank])

    # Emulate only the absent TP peers; HC and communication layout logic are real.
    def reduce_scatter(value, *, group, scattered_num_tokens):
        assert group == mapping.attn.tp_group
        assert scattered_num_tokens == counts
        return (value * 2)[selected]

    def reduce(value, group):
        assert group == mapping.attn.tp_group
        return value * 2

    monkeypatch.setattr(comm_module, "token_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(comm_module, "all_reduce", reduce)

    def gather(value, *, group, scattered_num_tokens):
        assert group == mapping.attn.tp_group
        assert scattered_num_tokens == counts
        torch.testing.assert_close(value, hyper_input[selected])
        # A real collective allocates new storage, requiring fresh HC normalization.
        return hyper_input.clone()

    monkeypatch.setattr(comm_module, "token_all_gather", gather)

    expected_rows = selected if is_moe else slice(None)
    reference_residuals = tuple(value[expected_rows] for value in residuals)
    combined, normalized = layer.mlp_hyper_connection.combine_norm(
        (output * 2)[expected_rows],
        reference_residuals,
    )
    expected, expected_residuals = layer.mlp_hyper_connection.mix(
        combined,
        normalized=normalized,
    )
    actual, actual_residuals = layer._finish_attention(output, residuals, ctx)
    torch.testing.assert_close(actual, expected)
    for actual_value, expected_value in zip(
        actual_residuals, expected_residuals, strict=True
    ):
        torch.testing.assert_close(actual_value, expected_value)


@_requires_cuda
@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA graph ordering check")
@pytest.mark.parametrize(
    "hidden_size,num_heads,num_kv_heads,head_dim,index_heads,index_dim,bs",
    [
        (64, 2, 1, 32, 1, 32, 1),
        (2560, 24, 4, 256, 4, 128, 1),
        (2560, 24, 4, 256, 4, 128, 128),
    ],
    ids=["small", "tp1-full-width", "tp1-bs128"],
)
@torch.inference_mode()
def test_qsa_front_overlap_preserves_outputs_cache_and_graph_replay(
    monkeypatch,
    hidden_size,
    num_heads,
    num_kv_heads,
    head_dim,
    index_heads,
    index_dim,
    bs,
):
    """Exercise the real layer and stream fork with tensor-only GPU kernels.

    Index/cache kernels are replaced by deterministic tensor operations to
    isolate stream ordering from the sparse-attention implementation. Model
    projections, gating and output projection remain the real layer's path.
    The full-width case keeps TP1 QKV/O and replicated index projection sizes;
    this is an ordering regression, not a sparse-attention performance test.
    """
    from tokenspeed_kernel.ops.attention.prologue import GQAPrologueOutput

    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        layer_types=["linear_attention", "full_attention"],
        hc_count=2,
        hc_lowrank=8,
        num_experts=None,
        indexer_n_heads=index_heads,
        indexer_kv_heads=1,
        indexer_head_dim=index_dim,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    with torch.device("cuda"):
        layer = Qwen4ExpAttentionDecoderLayer(
            config,
            Mapping(rank=0, world_size=1),
            1,
            enable_fp8_attn_proj=False,
        ).to(dtype=torch.bfloat16)
    for parameter in layer.parameters():
        parameter.normal_(std=0.05)
    rows = bs * 4
    backend = _qsa_root(kernel_page_size=64, max_bs=bs, spec=4, is_draft=False)

    class Pool:
        def __init__(self):
            self.layerwise_load_tracker = None

    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=Pool(),
        bs=bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, bs, 4),
        input_num_tokens=rows,
        forward_mode=ForwardMode.DECODE,
    )
    hidden = torch.randn(rows, hidden_size, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(rows, device="cuda")
    cache = torch.empty(
        (rows, num_kv_heads, head_dim), device="cuda", dtype=hidden.dtype
    )

    def select(raw_q, token_k, positions, ctx):
        # A slow branch makes a missing join observable in the attention output.
        torch.cuda._sleep(100_000)
        scores = raw_q.reshape(rows, index_heads, index_dim).sum(1) + token_k[:, 0, :]
        slots = (scores.argmax(-1) + positions).int().view(-1, 1)
        ctx.attn_backend.sparse_topk.qsa_selection = QSASelection(slots, slots, 4)
        return slots

    def prologue(q, k, v, positions, ctx):
        cache.copy_((k + v).reshape_as(cache))
        return GQAPrologueOutput(q=q * 2, k=None, v=None)

    def attention(q, k, v, positions, ctx, *, topk_indices):
        if k is not None:
            q = prologue(q, k, v, positions, ctx).q
        keys = cache.repeat_interleave(num_heads // num_kv_heads, dim=1)
        return (
            q.reshape(rows, -1) + keys.reshape(rows, -1) + topk_indices
        ).contiguous()

    monkeypatch.setattr(layer.indexer, "forward_projected", select)
    monkeypatch.setattr(layer.attn, "prologue", prologue)
    monkeypatch.setattr(layer.attn, "forward", attention)
    serial = layer.qsa_fork
    parallel = StreamFork(torch.cuda.Stream())
    layer.qsa_fork = parallel
    assert layer._can_overlap_qsa(hidden, ctx)
    oversized_ctx = replace(
        ctx,
        bs=129,
        input_num_tokens=129 * 4,
        output_layout=ForwardOutputLayout(0, 0, 129, 4),
    )
    oversized = hidden.new_empty((129 * 4, hidden_size))
    assert not layer._can_overlap_qsa(oversized, oversized_ctx)
    for _ in range(3):
        layer.self_attention(positions, hidden, ctx)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=capture_stream):
        captured = layer.self_attention(positions, hidden, ctx)
    torch.cuda.current_stream().wait_stream(capture_stream)
    for delta in (0.1, -0.3, 0.7):
        hidden.add_(delta)
        positions.add_(1)
        layer.qsa_fork = serial
        expected = layer.self_attention(positions, hidden, ctx).clone()
        expected_cache = cache.clone()
        cache.fill_(-100)
        layer.qsa_fork = parallel
        eager = layer.self_attention(positions, hidden, ctx)
        torch.testing.assert_close(eager, expected, atol=0, rtol=0)
        torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)
        cache.fill_(-100)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
        torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)
