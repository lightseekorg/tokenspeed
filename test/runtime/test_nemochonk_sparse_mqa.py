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

"""NemoChonk runtime tests: hybrid cache recipe, Sparse-MQA mixer, and memory release."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

register_cuda_ci(est_time=120, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    SparseTopKShare,
)
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (  # noqa: E402
    DSABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import (  # noqa: E402
    CacheGroupRouter,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.linear_attn import (  # noqa: E402
    LinearAttnConfig,
)
from tokenspeed.runtime.layers.attention.dcp.indexer import (  # noqa: E402
    DCPIndexMetadata,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (  # noqa: E402
    CachePlacement,
)
from tokenspeed.runtime.layers.attention.kv_cache.factory import (  # noqa: E402
    create_cache_arena,
    create_cache_pool,
)
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_nemochonk import (  # noqa: E402
    HybridNemoChonkTokenToKVPool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.nemochonk import (  # noqa: E402
    NEMOCHONK_PREFIX_GRANULARITY,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (  # noqa: E402
    prepare_cache_setup,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    FULL_ATTENTION,
    LINEAR_ATTENTION,
)
from tokenspeed.runtime.layers.attention.sparse_mqa import (  # noqa: E402
    Mistral5SparseMQAAttention,
    SparseMQADecodeIndex,
    SparseMQAPrefillGeometry,
    _reusable_decode_index,
)
from tokenspeed.runtime.layers.layernorm import LayerNorm  # noqa: E402
from tokenspeed.runtime.layers.paged_attention import bind_cache_groups  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402


def _parse_mixers(pattern: str) -> tuple[str, ...]:
    return tuple(
        LINEAR_ATTENTION if ch == "M" else FULL_ATTENTION
        for ch in pattern
        if ch in ("M", "*")
    )


_NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
_FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*"
    "EMEMEM*EMEMEM*EMEM-M-"
)


def _nemochonk_configs(
    *,
    pattern: str,
    num_heads: int,
    gdp_heads: int,
    tp_size: int,
    index_n_heads: int,
    decay_lower_bound: float | None,
    device: str = "cpu",
    draft_layers: int = 1,
    max_bs: int = 8,
    context_len: int = 4096,
    spec_tokens: int = 4,
):
    layer_types = _parse_mixers(pattern)
    linear_ids = tuple(
        i for i, label in enumerate(layer_types) if label == LINEAR_ATTENTION
    )
    target_dsa = DSAConfig(
        backend_name="dsa",
        num_attention_heads=num_heads,
        num_kv_heads=1,
        head_dim=256,
        attn_tp_size=tp_size,
        cache_layer_types=layer_types,
        kv_lora_rank=512,
        qk_nope_head_dim=512,
        qk_rope_head_dim=0,
        v_head_dim=512,
        scaling=256**-0.5,
        kv_cache_dim=512,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=index_n_heads,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
        sparse_mqa=True,
        fp8_kv_cache_scale_floor=0.0,
        # The mixers under test quantize their index queries (fp8_indexer=True).
        index_query_fp8=True,
    )
    linear = LinearAttnConfig(
        num_k_heads=gdp_heads,
        num_v_heads=gdp_heads,
        head_k_dim=128,
        head_v_dim=64,
        conv_kernel_size=4,
        layer_ids=linear_ids,
        tp_size=tp_size,
        num_householder=3,
        decay_lower_bound=decay_lower_bound,
    )
    attn_config = AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.uint8,
        kv_cache_quant_method="fp8_packed",
        context_len=context_len,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        speculative_num_steps=3 if draft_layers else 0,
        speculative_num_draft_tokens=spec_tokens if draft_layers else 1,
        components=(target_dsa, linear),
    )
    draft_dsa = DSAConfig(
        backend_name="dsa",
        num_attention_heads=num_heads,
        num_kv_heads=1,
        head_dim=256,
        attn_tp_size=tp_size,
        cache_layer_types=(FULL_ATTENTION,) * draft_layers,
        kv_lora_rank=512,
        qk_nope_head_dim=512,
        qk_rope_head_dim=0,
        v_head_dim=512,
        scaling=256**-0.5,
        kv_cache_dim=512,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=index_n_heads,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
        sparse_mqa=True,
        fp8_kv_cache_scale_floor=0.0,
        # The mixers under test quantize their index queries (fp8_indexer=True).
        index_query_fp8=True,
    )
    draft_attn_config = (
        AttnConfig(
            device=device,
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_quant_method="none",
            context_len=context_len,
            max_bs=max_bs,
            max_resident_requests=max_bs,
            is_draft=True,
            speculative_num_steps=3,
            speculative_num_draft_tokens=spec_tokens,
            components=(draft_dsa,),
        )
        if draft_layers
        else None
    )
    server_args = SimpleNamespace(
        kv_offload_config=None,
        max_total_tokens=None,
        chunked_prefill_size=8192,
        disaggregation_mode="null",
        enable_prefix_caching=True,
        speculative_algorithm="MTP" if draft_layers else None,
        speculative_num_draft_tokens=spec_tokens if draft_layers else 1,
        mamba_ssm_dtype="float32",
    )
    model_config = SimpleNamespace(num_attention_layers=len(layer_types))
    draft_model_config = (
        SimpleNamespace(num_attention_layers=draft_layers) if draft_layers else None
    )
    return (
        server_args,
        model_config,
        attn_config,
        draft_model_config,
        draft_attn_config,
        layer_types,
    )


# ---------------------------------------------------------------------------
# 1. NemoChonk hybrid cache recipe (Nano TP1 + Flash TP4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fp8_checkpoint,requested,expected",
    [
        (True, "auto", (torch.uint8, "fp8_packed")),
        (True, "fp8", (torch.uint8, "fp8_packed")),
        (True, "fp8_e4m3", (torch.uint8, "fp8_packed")),
        (True, "bfloat16", (torch.bfloat16, "none")),
        (False, "auto", (torch.bfloat16, "none")),
        (False, "fp8", (torch.bfloat16, "none")),
        (True, "mxfp8", ValueError),
        (False, "nvfp4", ValueError),
    ],
)
@pytest.mark.parametrize("quant_method", ["none", "per_token_head"])
@pytest.mark.parametrize("qcp_size", [1, 2])
def test_sparse_mqa_kv_cache_dtype_resolves_to_packed_rows_or_bf16(
    monkeypatch, fp8_checkpoint, requested, expected, quant_method, qcp_size
) -> None:
    """Sparse MQA stores FP8 KV only as packed rows: auto and explicit FP8 E4M3
    requests on a checkpoint declaring FP8 KV get them, a BF16 checkpoint
    (the MTP draft) keeps BF16 rows, and other cache formats and scale
    layouts are refused."""
    from dataclasses import dataclass, replace

    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

    @dataclass(frozen=True)
    class _Generated:
        """The fields DSAConfig.generate reads off MLAConfig.generate's config."""

        dtype: torch.dtype
        kv_cache_dtype: torch.dtype
        kv_cache_quant_method: str
        qcp_size: int

    base = _Generated(
        dtype=torch.bfloat16,
        kv_cache_dtype=(
            torch.float8_e4m3fn if requested in ("fp8", "fp8_e4m3") else torch.bfloat16
        ),
        kv_cache_quant_method=quant_method,
        qcp_size=qcp_size,
    )
    monkeypatch.setattr(
        MLAConfig, "generate", classmethod(lambda cls, *args, **kwargs: replace(base))
    )
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(dsa_fp8_kv_cache=fp8_checkpoint)
    )
    server_args = SimpleNamespace(kv_cache_dtype=requested)
    if expected is ValueError or quant_method != "none" or qcp_size > 1:
        with pytest.raises(ValueError, match="sparse MQA (supports|does not support)"):
            DSAConfig.generate(server_args, model_config)
        return
    config = DSAConfig.generate(server_args, model_config)
    assert (config.kv_cache_dtype, config.kv_cache_quant_method) == expected


@pytest.mark.parametrize("fp8_indexer", [True, False])
@pytest.mark.parametrize("logits_dtype", ["float32", "bfloat16"])
def test_sparse_mqa_fp8_indexer_requires_fp32_logits(
    monkeypatch, fp8_indexer, logits_dtype
) -> None:
    """An FP8 indexer folds its query scales into FP32 weights, which the
    decode plan accepts only with FP32 logits: BF16 logits are refused at
    setup instead of at the first decode, and the spec records that decode
    plans for folded E4M3 queries."""
    from dataclasses import dataclass, replace

    from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

    @dataclass(frozen=True)
    class _Generated:
        dtype: torch.dtype
        kv_cache_dtype: torch.dtype
        kv_cache_quant_method: str
        qcp_size: int

    base = _Generated(
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        qcp_size=1,
    )
    monkeypatch.setattr(
        MLAConfig, "generate", classmethod(lambda cls, *args, **kwargs: replace(base))
    )
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            dsa_fp8_kv_cache=True, dsa_fp8_indexer=fp8_indexer
        )
    )
    server_args = SimpleNamespace(
        kv_cache_dtype="auto", indexer_logits_dtype=logits_dtype
    )
    if fp8_indexer and logits_dtype != "float32":
        with pytest.raises(ValueError, match="--indexer-logits-dtype float32"):
            DSAConfig.generate(server_args, model_config)
        return
    config = DSAConfig.generate(server_args, model_config)
    assert config.kv_cache_quant_method == "fp8_packed"

    # The spec the DSA backend plans decode from carries the checkpoint's flag.
    monkeypatch.setattr(
        MLAConfig, "_spec_kwargs", classmethod(lambda cls, *args, **kwargs: {})
    )
    monkeypatch.setattr(
        dsa_configs, "dsa_padded_prefill_replay", lambda *args, **kwargs: False
    )
    model_config.index_topk = 2048
    model_config.index_head_dim = 128
    model_config.index_n_heads = 4
    model_config.index_k_format = "fp8_scaled"
    spec = DSAConfig._spec_kwargs(server_args, model_config, False)
    assert spec["index_query_fp8"] is fp8_indexer
    assert spec["sparse_mqa"] is True


def test_sparse_mqa_kvp_decode_index_is_reused_only_for_the_same_rows() -> None:
    """A later layer of the forward reuses the KVP decode index the first one
    built; a draft backend, another forward's metadata, a capture after an
    eager build, other rows or another page table rebuild it."""
    placement = CachePlacement(
        block_granularity=64, virtual_block_count=8, group=(0, 1), rank=0
    )
    page_table = torch.arange(8, dtype=torch.int32).view(2, 4)
    rows = 4
    index = DCPIndexMetadata(
        page_table=page_table,
        local_page_table=page_table,
        query_requests=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        causal_lens=torch.tensor([9, 10, 5, 6], dtype=torch.int32),
        pages=None,
        placement=placement,
        logits_dtype=torch.float32,
    )
    metadata = object()
    record = SparseMQADecodeIndex(
        dcp_index=index, source=metadata, q_len_per_req=2, capturing=False
    )
    same = dict(
        is_draft=False,
        metadata=metadata,
        placement=placement,
        page_table=page_table,
        rows=rows,
        q_len_per_req=2,
        capturing=False,
    )
    assert _reusable_decode_index(record, **same) is index
    other_rank = CachePlacement(
        block_granularity=64, virtual_block_count=8, group=(0, 1), rank=1
    )
    for change in (
        {"is_draft": True},
        {"metadata": object()},
        {"capturing": True},
        {"q_len_per_req": 1},
        {"rows": 2},
        {"page_table": page_table.clone()},
        {"placement": other_rank},
    ):
        assert _reusable_decode_index(record, **{**same, **change}) is None
    assert _reusable_decode_index(None, **same) is None


_KVP_TOPK = 16
_KVP_PLACEMENT = CachePlacement(
    block_granularity=64, virtual_block_count=8, group=(0, 1), rank=0
)


@pytest.fixture
def kvp_recorded(monkeypatch):
    """Count KVP index builds and record what every select receives; the
    kernels the GPU-less host lacks return fixed shapes."""
    import tokenspeed.runtime.layers.attention.sparse_mqa as sparse_mqa_module

    builds, selects = [], []

    def build(q, weights, index_k_cache, page_table, requests, causal, **kwargs):
        metadata = DCPIndexMetadata(
            page_table=page_table,
            local_page_table=page_table.clone(),
            query_requests=requests.contiguous(),
            causal_lens=causal.contiguous(),
            pages=None,
            placement=kwargs["placement"],
            logits_dtype=kwargs["logits_dtype"],
        )
        builds.append(metadata)
        return metadata

    def select(q, weights, index_k_cache, metadata, **kwargs):
        selects.append(metadata)
        rows = q.shape[0]
        return (
            torch.zeros((rows, _KVP_TOPK), dtype=torch.int32, device=q.device),
            torch.zeros(rows, dtype=torch.int32, device=q.device),
        )

    def expand(seq_lens, *, k, requests_out, ends_out):
        requests_out.copy_(
            torch.arange(seq_lens.numel(), device=seq_lens.device).repeat_interleave(k)
        )
        ends_out.copy_(seq_lens.repeat_interleave(k))

    def to_global(**kwargs):
        positions = kwargs.get("positions", kwargs.get("local_topk_offsets"))
        lens = torch.zeros(positions.shape[0], dtype=torch.int32)
        return positions if "positions" in kwargs else (positions, lens)

    monkeypatch.setattr(sparse_mqa_module, "build_dcp_index_metadata", build)
    monkeypatch.setattr(sparse_mqa_module, "select_dsa_topk", select)
    monkeypatch.setattr(sparse_mqa_module, "expand_k_row_requests", expand)
    monkeypatch.setattr(sparse_mqa_module, "local_topk_to_global_slots", to_global)
    monkeypatch.setattr(sparse_mqa_module, "prefill_topk_to_global_slots", to_global)
    return builds, selects


def _kvp_layer(layer_id: int) -> Mistral5SparseMQAAttention:
    """A sparse MQA layer with the fields its top-k reads, without weights."""
    layer = object.__new__(Mistral5SparseMQAAttention)
    nn.Module.__init__(layer)
    layer.attn = SimpleNamespace(layer_id=layer_id)
    layer.index_topk = _KVP_TOPK
    layer.indexer_logits_dtype = torch.float32
    layer.num_local_heads = 2
    layer.head_dim = 8
    return layer


def _kvp_ctx(
    share: SparseTopKShare,
    *,
    num_extends: int,
    decode_metadata=None,
    chunk_meta=None,
):
    """The routed backend surface sparse MQA reads, for one forward under a
    two-rank placement, over the backend's ``share``; its sparse attention
    returns the queries."""
    backend = SimpleNamespace(
        forward_decode_metadata=decode_metadata,
        chunked_prefill_metadata=chunk_meta,
        cache_placement=lambda layer: _KVP_PLACEMENT,
        sparse_topk=share,
        is_draft=False,
        history_prefill_plan=lambda: None,
        forward_sparse_decode=lambda **kw: kw["q"].flatten(1),
        forward_sparse_prefill=lambda **kw: kw["q"].flatten(1),
    )
    pool = SimpleNamespace(
        get_index_k_buffer=lambda layer_id: torch.zeros(1, dtype=torch.uint8),
        index_k_page_size=64,
        index_k_format="fp8_scaled",
    )
    return SimpleNamespace(
        attn_backend=backend, token_to_kv_pool=pool, num_extends=num_extends
    )


def _kvp_inputs(rows: int, device: str):
    q = torch.zeros(rows, 2, 8, device=device)
    q_idx = torch.zeros(rows, 4, 128, device=device)
    w_idx = torch.zeros(rows, 4, device=device)
    return {"q": q, "q_idx": q_idx, "w_idx": w_idx, "idx_scale": 1.0}


def test_sparse_mqa_kvp_decode_builds_its_index_once_per_forward(kvp_recorded):
    """Two sparse MQA layers of one KVP decode share the first one's index
    metadata; the next forward's metadata, on the same backend share and page
    table, builds its own."""
    builds, selects = kvp_recorded
    seq_lens = torch.tensor([9, 300], dtype=torch.int32)
    page_table = torch.arange(2, 12, dtype=torch.int32).view(2, 5)
    share = SparseTopKShare()

    def forward():
        metadata = SimpleNamespace(
            page_table=page_table, seq_lens_k=seq_lens, num_extends=0
        )
        ctx = _kvp_ctx(share, num_extends=0, decode_metadata=metadata)
        ctx.bs = 2
        for layer_id in (1, 3):
            _kvp_layer(layer_id)._forward_decode(ctx=ctx, **_kvp_inputs(4, "cpu"))

    forward()
    assert len(builds) == 1
    assert selects == [builds[0], builds[0]]
    assert share.decode.dcp_index is builds[0]
    forward()
    assert len(builds) == 2
    assert selects[2:] == [builds[1], builds[1]]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="uploads through pinned memory"
)
def test_sparse_mqa_kvp_prefill_builds_its_index_once_per_forward(kvp_recorded):
    """Two sparse MQA layers of one KVP prefill share the first one's row
    geometry and index metadata, and score no workspace."""
    builds, selects = kvp_recorded
    chunk_meta = SimpleNamespace(
        page_table=torch.arange(2, 12, dtype=torch.int32, device="cuda").view(2, 5),
        extend_prefix_lens_cpu=[0, 4],
        extend_prefix_lens=None,
        extend_seq_lens_cpu=[3, 5],
    )
    ctx = _kvp_ctx(SparseTopKShare(), num_extends=2, chunk_meta=chunk_meta)
    for layer_id in (1, 3):
        _kvp_layer(layer_id)._forward_prefill(ctx=ctx, **_kvp_inputs(8, "cuda"))
    geometry = ctx.attn_backend.sparse_topk.prefill
    assert len(builds) == 1
    assert selects == [builds[0], builds[0]]
    assert geometry.dcp_index is builds[0]
    assert geometry.kv_workspace_slots is None and geometry.selection is None


def test_nemochonk_cache_refuses_a_bf16_gdp_state() -> None:
    """GDP state is verified in FP32 only; --mamba-ssm-dtype bfloat16 is
    refused at setup rather than ignored."""
    (
        server_args,
        model_config,
        attn_config,
        draft_model_config,
        draft_attn_config,
        _,
    ) = _nemochonk_configs(
        pattern=_NANO_PATTERN,
        num_heads=16,
        gdp_heads=24,
        tp_size=1,
        index_n_heads=4,
        decay_lower_bound=None,
        device="cpu",
        draft_layers=0,
    )
    server_args.mamba_ssm_dtype = "bfloat16"
    with pytest.raises(ValueError, match="mamba-ssm-dtype bfloat16 is unsupported"):
        prepare_cache_setup(
            family="nemochonk",
            server_args=server_args,
            model_config=model_config,
            attn_config=attn_config,
            draft_model_config=draft_model_config,
            draft_attn_config=draft_attn_config,
            cache_budget_bytes=2 << 30,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            probe_batch_rows=None,
        )


@pytest.mark.parametrize("draft_layers", [0, 1])
@pytest.mark.parametrize(
    "name,pattern,num_heads,gdp_heads,tp_size,index_n_heads,decay_lb,expected_attn,expected_gdp,expected_conv_ch,expected_packing",
    [
        ("nano-tp1", _NANO_PATTERN, 16, 24, 1, 4, None, 8, 32, 16896, 27),
        ("flash-tp4", _FLASH_PATTERN, 32, 40, 4, 8, -20.0, 12, 40, 7040, 11),
    ],
)
def test_nemochonk_cache_recipe_geometry_and_pool_binding(
    name: str,
    pattern: str,
    num_heads: int,
    gdp_heads: int,
    tp_size: int,
    index_n_heads: int,
    decay_lb: float | None,
    expected_attn: int,
    expected_gdp: int,
    expected_conv_ch: int,
    expected_packing: int,
    draft_layers: int,
) -> None:
    (
        server_args,
        model_config,
        attn_config,
        draft_model_config,
        draft_attn_config,
        layer_types,
    ) = _nemochonk_configs(
        pattern=pattern,
        num_heads=num_heads,
        gdp_heads=gdp_heads,
        tp_size=tp_size,
        index_n_heads=index_n_heads,
        decay_lower_bound=decay_lb,
        device="cpu",
        draft_layers=draft_layers,
    )
    assert sum(t == FULL_ATTENTION for t in layer_types) == expected_attn
    assert sum(t == LINEAR_ATTENTION for t in layer_types) == expected_gdp

    setup = prepare_cache_setup(
        family="nemochonk",
        server_args=server_args,
        model_config=model_config,
        attn_config=attn_config,
        draft_model_config=draft_model_config,
        draft_attn_config=draft_attn_config,
        cache_budget_bytes=2 << 30,
        decode_input_tokens=4 if draft_layers else 1,
        overlap_schedule_depth=0,
        probe_batch_rows=None,
    )
    plan = setup.spec.memory_plan
    assert plan.prefix_granularity == NEMOCHONK_PREFIX_GRANULARITY
    # Zero wasted planes for GDP state: exactly 2 planes per attention layer (target + MTP).
    assert len(plan.planes) == 2 * (expected_attn + draft_layers)
    target_slot_planes = {f"slot.{i}" for i in range(expected_attn)}
    # Every GDP state field must alias an existing target attention slot.* plane
    # (never creating slot.{expected_attn} and never aliasing draft.slot.*).
    state_groups_seen: dict[str, set[str]] = {}
    for field in plan.fields:
        if field.group_id != FULL_ATTENTION:
            assert field.plane_id in target_slot_planes, (
                f"{name} (draft={draft_layers}): state field {field.field_id} "
                f"landed on {field.plane_id!r}, outside {sorted(target_slot_planes)}"
            )
            state_groups_seen.setdefault(field.group_id, set()).add(field.plane_id)
    assert len(state_groups_seen) == math.ceil(expected_gdp / expected_attn)
    for gid, planes in state_groups_seen.items():
        assert len(planes) <= expected_attn, f"{gid} exceeded {expected_attn} slots"
    packing = {g.group_id: g.cache_blocks_per_lcm_block for g in plan.groups}
    assert packing[FULL_ATTENTION] == expected_packing

    # Bind real CacheArena and target (plus optional MTP draft) HybridNemoChonkTokenToKVPool views.
    arena = create_cache_arena(setup.spec, device="cpu", enable_memory_saver=False)
    target_spec = setup.spec.layer_view(
        first_layer=0, num_layers=setup.num_target_layers
    )
    target_pool = create_cache_pool(
        target_spec,
        attn_config,
        arena,
        num_layers=setup.num_target_layers,
        rank=0,
        field_layer_offset=0,
    )
    assert isinstance(target_pool, HybridNemoChonkTokenToKVPool)

    first_attn = layer_types.index(FULL_ATTENTION)
    first_gdp = layer_types.index(LINEAR_ATTENTION)
    # Target attention layer: 528-byte uint8 packed FP8 KV + 132-byte uint8 index-K.
    assert target_pool.get_key_buffer(first_attn).dtype == torch.uint8
    assert target_pool.get_key_buffer(first_attn).shape[-1] == 528
    assert target_pool.get_index_k_buffer(first_attn).dtype == torch.uint8
    assert target_pool.get_index_k_buffer(first_attn).shape[-1] == 132
    assert target_pool.index_k_page_size == 64

    # Target GDP layer: BF16 conv_state [(1+3)*H*128 + 3*H*64, 3] + FP32 recurrent [H, 64, 128].
    conv = target_pool.get_component(first_gdp, "conv_state")
    rec = target_pool.get_component(first_gdp, "recurrent_state")
    assert conv.dtype == torch.bfloat16
    assert conv.shape[1:] == (expected_conv_ch, 3)
    assert rec.dtype == torch.float32
    assert rec.shape[1:] == (gdp_heads // tp_size, 64, 128)
    assert len(target_pool.state_group_by_layer) == expected_gdp

    if draft_layers:
        # Draft MTP view over the SAME shared arena: 1024-byte BF16 [K | V] + 132-byte index-K.
        draft_spec = setup.spec.layer_view(
            first_layer=setup.num_target_layers, num_layers=1
        )
        draft_pool = create_cache_pool(
            draft_spec,
            draft_attn_config,
            arena,
            num_layers=1,
            rank=0,
            field_layer_offset=setup.num_target_layers,
        )
        assert isinstance(draft_pool, HybridNemoChonkTokenToKVPool)
        assert draft_pool.get_key_buffer(0).dtype == torch.bfloat16
        assert draft_pool.get_key_buffer(0).shape[-1] == 512
        assert draft_pool.get_index_k_buffer(0).dtype == torch.uint8
        assert draft_pool.get_index_k_buffer(0).shape[-1] == 132


# ---------------------------------------------------------------------------
# 2. End-to-end Mistral5SparseMQAAttention vs plain PyTorch reference on GPU
# ---------------------------------------------------------------------------


def _ceil_pow2_f32(scale: torch.Tensor) -> torch.Tensor:
    bits = scale.to(torch.float32).view(torch.int32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def _reference_fp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Reference group-128 FP8 E4M3 quantize + dequantize with ceil-pow2 scales."""
    rows, width = x.shape
    groups = x.float().reshape(rows, width // 128, 128)
    amax = groups.abs().amax(dim=-1)
    scale = _ceil_pow2_f32(amax / 448.0)
    q_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    codes = (
        (groups * q_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    return (codes.float() * scale.unsqueeze(-1)).reshape(rows, width)


def _reference_sparse_mqa_layer(
    mixer: Mistral5SparseMQAAttention,
    x_seq: torch.Tensor,
    *,
    fp8_kv_cache: bool,
) -> torch.Tensor:
    """Plain-PyTorch reference for a single sequence through Sparse MQA + indexer."""
    seq_len = x_seq.shape[0]
    heads = mixer.num_local_heads
    head_dim = mixer.head_dim
    topk = mixer.index_topk

    qkv, _ = mixer.qkv_proj(x_seq)
    q = qkv[:, : mixer.q_size].view(seq_len, heads, head_dim).float()
    k_raw = qkv[:, mixer.q_size : mixer.q_size + head_dim]
    v_raw = qkv[:, mixer.q_size + head_dim :]

    if fp8_kv_cache:
        k_use = _reference_fp8_quant_dequant(k_raw)
        v_use = _reference_fp8_quant_dequant(v_raw)
    else:
        k_use = k_raw.float()
        v_use = v_raw.float()

    # Indexer scores: sum_h w_h * relu(q_h . k)
    idx = mixer.indexer
    q_in = idx.q_input_norm(x_seq)
    q_idx, _ = idx.wq_b(q_in)
    q_idx = q_idx.view(seq_len, idx.index_n_heads, idx.index_head_dim)
    kw, _ = idx.wk_weights_proj(x_seq)
    k_idx_raw, w_idx = kw.split([idx.index_head_dim, idx.index_n_heads], dim=-1)
    k_idx_normed = idx.k_norm(k_idx_raw)

    # Ceil-pow2 FP8 quant for q and k.
    q_amax = q_idx.float().abs().amax(dim=-1)
    q_scale = _ceil_pow2_f32(q_amax / 448.0)
    q_inv = torch.where(q_scale == 0.0, torch.zeros_like(q_scale), 1.0 / q_scale)
    q_fp8 = (
        (q_idx.float() * q_inv.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    w_scaled = w_idx.float() * q_scale * idx.weights_softmax_scale

    k_amax = k_idx_normed.float().abs().amax(dim=-1).clamp_min(1e-10)
    k_scale = _ceil_pow2_f32(k_amax / 448.0)
    k_fp8 = (
        (k_idx_normed.float() / k_scale.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    k_deq = k_fp8.float() * k_scale.unsqueeze(-1)

    dots = torch.einsum("thd,kd->thk", q_fp8.float(), k_deq)
    scores = torch.einsum("th,thk->tk", w_scaled, F.relu(dots))
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=x_seq.device), diagonal=1
    )
    scores = scores.masked_fill(causal_mask, -float("inf"))

    attn_out = torch.zeros(
        (seq_len, heads, head_dim), dtype=torch.float32, device=x_seq.device
    )
    for t in range(seq_len):
        visible = t + 1
        if visible <= topk:
            sel = torch.arange(visible, device=x_seq.device)
        else:
            sel = scores[t, :visible].topk(topk).indices
        logits = torch.matmul(q[t], k_use[sel].T) * mixer.scaling
        probs = torch.softmax(logits, dim=-1)
        attn_out[t] = torch.matmul(probs, v_use[sel])

    out, _ = mixer.o_proj(attn_out.to(x_seq.dtype).reshape(seq_len, heads * head_dim))
    return out


def _build_gpu_harness(
    *,
    num_heads: int,
    index_n_heads: int,
    fp8_kv_cache: bool,
    spec_tokens: int = 4,
    enable_memory_saver: bool = False,
    max_bs: int = 4,
    context_len: int = 4096,
):
    device = "cuda"
    global_server_args_dict["chunked_prefill_size"] = 8192
    pattern = "M*M*"
    (
        server_args,
        model_config,
        attn_config,
        draft_model_config,
        draft_attn_config,
        layer_types,
    ) = _nemochonk_configs(
        pattern=pattern,
        num_heads=num_heads,
        gdp_heads=8,
        tp_size=1,
        index_n_heads=index_n_heads,
        decay_lower_bound=None,
        device=device,
        draft_layers=1,
        max_bs=max_bs,
        context_len=context_len,
        spec_tokens=spec_tokens,
    )
    setup = prepare_cache_setup(
        family="nemochonk",
        server_args=server_args,
        model_config=model_config,
        attn_config=attn_config,
        draft_model_config=draft_model_config,
        draft_attn_config=draft_attn_config,
        cache_budget_bytes=256 << 20,
        decode_input_tokens=spec_tokens,
        overlap_schedule_depth=0,
        probe_batch_rows=None,
    )
    arena = create_cache_arena(
        setup.spec,
        device=device,
        enable_memory_saver=enable_memory_saver,
    )
    if fp8_kv_cache:
        view_spec = setup.spec.layer_view(
            first_layer=0, num_layers=setup.num_target_layers
        )
        cfg = attn_config
        layer_id = layer_types.index(FULL_ATTENTION)
        offset = 0
        num_layers = setup.num_target_layers
    else:
        view_spec = setup.spec.layer_view(
            first_layer=setup.num_target_layers, num_layers=1
        )
        cfg = draft_attn_config
        layer_id = 0
        offset = setup.num_target_layers
        num_layers = 1

    pool = create_cache_pool(
        view_spec,
        cfg,
        arena,
        num_layers=num_layers,
        rank=0,
        field_layer_offset=offset,
    )
    dsa_spec = cfg.component(DSAConfig)
    router = CacheGroupRouter(
        lambda _gid, _gran: DSABackend(
            cfg, dsa_spec, kernel_page_size=NEMOCHONK_PREFIX_GRANULARITY
        ),
        consumed_group_ids=frozenset({FULL_ATTENTION}),
        is_draft=not fp8_kv_cache,
        spec_num_tokens=spec_tokens,
        device=device,
    )
    router.set_cache_pool(pool)
    router.configure_runtime(
        group_specs=arena.cache_group_specs,
        group_page_counts=arena.cache_group_page_counts,
        max_resident_requests=cfg.max_resident_requests,
    )
    router.init_cuda_graph_state(max_bs=cfg.max_bs)

    mapping = Mapping(rank=0, world_size=1)
    mixer = Mistral5SparseMQAAttention(
        hidden_size=512,
        num_heads=num_heads,
        num_kv_heads=1,
        head_dim=256,
        index_topk=2048,
        index_n_heads=index_n_heads,
        index_head_dim=128,
        indexer_norm_eps=1e-6,
        fp8_indexer=True,
        fp8_kv_cache=fp8_kv_cache,
        has_indexer=True,
        layer_id=layer_id,
        mapping=mapping,
        quant_config=None,
        prefix="layers.1.self_attn",
        params_dtype=torch.bfloat16,
    ).to(device=device, dtype=torch.bfloat16)
    # The indexer's LayerNorms keep FP32 weights, as the model holds them;
    # the non-NVIDIA layer_norm path requires that.
    for module in mixer.modules():
        if isinstance(module, LayerNorm):
            module.float()
    with torch.no_grad():
        for p in mixer.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                torch.nn.init.ones_(p)
    bind_cache_groups(mixer, pool)
    return arena, pool, router, mixer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(
    "num_heads,index_n_heads,fp8_kv_cache,spec_tokens",
    [
        (16, 4, True, 1),  # Nano target FP8 packed, plain decode
        (16, 4, True, 4),  # Nano target FP8 packed, 4-token verify decode
        (32, 8, True, 1),  # Flash target FP8 packed, plain decode
        (16, 4, False, 1),  # MTP BF16, plain decode
    ],
)
def test_sparse_mqa_mixer_prefill_decode_and_verify_vs_reference(
    num_heads: int, index_n_heads: int, fp8_kv_cache: bool, spec_tokens: int
) -> None:
    torch.manual_seed(101 + num_heads + int(fp8_kv_cache) + spec_tokens)
    device = "cuda"
    _, pool, router, mixer = _build_gpu_harness(
        num_heads=num_heads,
        index_n_heads=index_n_heads,
        fp8_kv_cache=fp8_kv_cache,
        spec_tokens=spec_tokens,
    )

    # Total sequence length > topk=2048 split into prefill (2095) + decode/verify (spec_tokens).
    prefill_len = 2095
    total_len = prefill_len + spec_tokens
    page_size = NEMOCHONK_PREFIX_GRANULARITY
    num_pages = math.ceil(total_len / page_size)
    pages_cpu = torch.arange(1, num_pages + 1, dtype=torch.int32).unsqueeze(0)
    pages = pages_cpu.to(device)

    x_all = torch.randn(total_len, 512, dtype=torch.bfloat16, device=device)
    ref_all = _reference_sparse_mqa_layer(mixer, x_all, fp8_kv_cache=fp8_kv_cache)

    # 1. Prefill (EXTEND) over [0, prefill_len).
    req_pool_idx = torch.tensor([1], dtype=torch.int64, device=device)
    seq_lens_pre = torch.tensor([prefill_len], dtype=torch.int32, device=device)
    extend_seq = torch.tensor([prefill_len], dtype=torch.int64, device=device)
    extend_seq_cpu = extend_seq.cpu()
    extend_prefix = torch.tensor([0], dtype=torch.int64, device=device)
    extend_prefix_cpu = extend_prefix.cpu()
    router.init_forward_metadata(
        1,
        1,
        req_pool_idx,
        seq_lens_pre,
        ForwardMode.EXTEND,
        block_tables={FULL_ATTENTION: pages},
        block_tables_cpu={FULL_ATTENTION: pages_cpu},
        extend_seq_lens=extend_seq,
        extend_seq_lens_cpu=extend_seq_cpu,
        extend_prefix_lens=extend_prefix,
        extend_prefix_lens_cpu=extend_prefix_cpu,
        extend_with_prefix=False,
        extend_replay_lens_cpu=torch.zeros(1, dtype=torch.int64),
        extend_prompt_lens_cpu=extend_seq_cpu,
        query_shard=None,
    )
    ctx_pre = ForwardContext(
        forward_mode=ForwardMode.EXTEND,
        bs=1,
        num_extends=1,
        input_num_tokens=prefill_len,
        output_layout=None,
        token_to_kv_pool=pool,
        attn_backend=router,
    )
    pos_pre = torch.arange(prefill_len, dtype=torch.int64, device=device)
    out_pre = mixer(x_all[:prefill_len], pos_pre, ctx_pre)
    torch.testing.assert_close(out_pre, ref_all[:prefill_len], rtol=2e-2, atol=2e-2)

    # 2. Decode or speculative verify over [prefill_len, total_len) (both use ForwardMode.DECODE).
    seq_lens_dec = torch.tensor([total_len], dtype=torch.int32, device=device)
    router.refresh_decode_metadata(
        1,
        1,
        req_pool_idx,
        seq_lens_dec,
        forward_mode=ForwardMode.DECODE,
        block_tables={FULL_ATTENTION: pages},
        num_extends=0,
        for_graph_replay=False,
    )
    ctx_dec = ForwardContext(
        forward_mode=ForwardMode.DECODE,
        bs=1,
        num_extends=0,
        input_num_tokens=spec_tokens,
        output_layout=None,
        token_to_kv_pool=pool,
        attn_backend=router,
    )
    pos_dec = torch.arange(prefill_len, total_len, dtype=torch.int64, device=device)
    out_dec = mixer(x_all[prefill_len:total_len], pos_dec, ctx_dec)
    torch.testing.assert_close(
        out_dec, ref_all[prefill_len:total_len], rtol=2e-2, atol=2e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(
    "lens",
    [
        (2095, 300),  # first request past topk=2048: scored top-k
        (130, 70),  # every row within topk: all candidates by position
    ],
)
def test_sparse_mqa_batched_prefill_vs_reference(
    monkeypatch, lens: tuple[int, int]
) -> None:
    """Two requests in one prefill, the second on reversed, non-contiguous pages,
    so request-relative top-k positions must map through each request's own
    page-table row. The scored top-k tiles its rows under the prefill logits
    budget (1 MiB here, against about 20 MiB for the whole batch); unscored
    rows build no history workspace."""
    import tokenspeed.runtime.layers.attention.sparse_mqa as sparse_mqa_module

    monkeypatch.setitem(
        global_server_args_dict, "deepseek_v4_indexer_prefill_max_logits_mb", 1
    )
    budgets = []
    scored_topk = sparse_mqa_module.dsa_prefill_topk

    def recording_topk(*args, **kwargs):
        budgets.append(kwargs.get("max_logits_bytes"))
        return scored_topk(*args, **kwargs)

    monkeypatch.setattr(sparse_mqa_module, "dsa_prefill_topk", recording_topk)
    workspaces = []
    build_workspace = sparse_mqa_module.build_prefill_kv_workspace_slots

    def recording_workspace(**kwargs):
        workspaces.append(kwargs["num_tokens"])
        return build_workspace(**kwargs)

    monkeypatch.setattr(
        sparse_mqa_module, "build_prefill_kv_workspace_slots", recording_workspace
    )
    torch.manual_seed(211 + lens[0])
    device = "cuda"
    _, pool, router, mixer = _build_gpu_harness(
        num_heads=16, index_n_heads=4, fp8_kv_cache=True
    )
    page_size = NEMOCHONK_PREFIX_GRANULARITY
    num_pages = [math.ceil(n / page_size) for n in lens]
    first = list(range(1, num_pages[0] + 1))
    second = list(range(num_pages[0] + num_pages[1] + 1, num_pages[0] + 1, -1))
    width = max(num_pages)
    pages_cpu = torch.zeros((2, width), dtype=torch.int32)
    pages_cpu[0, : num_pages[0]] = torch.tensor(first, dtype=torch.int32)
    pages_cpu[1, : num_pages[1]] = torch.tensor(second, dtype=torch.int32)
    pages = pages_cpu.to(device)

    xs = [torch.randn(n, 512, dtype=torch.bfloat16, device=device) for n in lens]
    refs = [_reference_sparse_mqa_layer(mixer, x, fp8_kv_cache=True) for x in xs]

    req_pool_idx = torch.tensor([1, 2], dtype=torch.int64, device=device)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    extend_seq = torch.tensor(lens, dtype=torch.int64, device=device)
    extend_seq_cpu = extend_seq.cpu()
    extend_prefix = torch.zeros(2, dtype=torch.int64, device=device)
    router.init_forward_metadata(
        2,
        2,
        req_pool_idx,
        seq_lens,
        ForwardMode.EXTEND,
        block_tables={FULL_ATTENTION: pages},
        block_tables_cpu={FULL_ATTENTION: pages_cpu},
        extend_seq_lens=extend_seq,
        extend_seq_lens_cpu=extend_seq_cpu,
        extend_prefix_lens=extend_prefix,
        extend_prefix_lens_cpu=extend_prefix.cpu(),
        extend_with_prefix=False,
        extend_replay_lens_cpu=torch.zeros(2, dtype=torch.int64),
        extend_prompt_lens_cpu=extend_seq_cpu,
        query_shard=None,
    )
    ctx = ForwardContext(
        forward_mode=ForwardMode.EXTEND,
        bs=2,
        num_extends=2,
        input_num_tokens=sum(lens),
        output_layout=None,
        token_to_kv_pool=pool,
        attn_backend=router,
    )
    positions = torch.cat(
        [torch.arange(n, dtype=torch.int64, device=device) for n in lens]
    )
    out = mixer(torch.cat(xs), positions, ctx)
    torch.testing.assert_close(out[: lens[0]], refs[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out[lens[0] :], refs[1], rtol=2e-2, atol=2e-2)
    scored = max(lens) > mixer.index_topk
    assert budgets == ([1024 * 1024] if scored else [])
    # Rows that keep every candidate map through the page table: no workspace.
    assert workspaces == ([sum(lens)] if scored else [])

    # A later layer of the same forward reads the rows the first one built:
    # it scores its own top-k (or takes the shared selection) but builds no
    # second geometry or workspace.
    geometry = router.sparse_topk.prefill
    assert isinstance(geometry, SparseMQAPrefillGeometry)
    # Rows that keep every candidate share one selection across layers.
    assert (geometry.selection is None) is scored
    assert (geometry.kv_workspace_slots is not None) is scored
    out_later = mixer(torch.cat(xs), positions, ctx)
    assert router.sparse_topk.prefill is geometry
    torch.testing.assert_close(out_later[: lens[0]], refs[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_later[lens[0] :], refs[1], rtol=2e-2, atol=2e-2)
    assert budgets == ([1024 * 1024] * 2 if scored else [])
    assert workspaces == ([sum(lens)] if scored else [])

    # The next forward's metadata drops it; its first layer builds its own.
    router.init_forward_metadata(
        2,
        2,
        req_pool_idx,
        seq_lens,
        ForwardMode.EXTEND,
        block_tables={FULL_ATTENTION: pages},
        block_tables_cpu={FULL_ATTENTION: pages_cpu},
        extend_seq_lens=extend_seq,
        extend_seq_lens_cpu=extend_seq_cpu,
        extend_prefix_lens=extend_prefix,
        extend_prefix_lens_cpu=extend_prefix.cpu(),
        extend_with_prefix=False,
        extend_replay_lens_cpu=torch.zeros(2, dtype=torch.int64),
        extend_prompt_lens_cpu=extend_seq_cpu,
        query_shard=None,
    )
    assert router.sparse_topk.prefill is None
    mixer(torch.cat(xs), positions, ctx)
    assert router.sparse_topk.prefill is not geometry
    assert workspaces == ([sum(lens)] * 2 if scored else [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_sparse_mqa_decode_table_covers_topk_below_context() -> None:
    """With a 1024-token context, the decode page table still spans the
    2048-key top-k the 4/8-head DeepGEMM scorer requires."""
    _, _, router, _ = _build_gpu_harness(
        num_heads=16, index_n_heads=4, fp8_kv_cache=True, context_len=1024
    )
    for leaf in router.leaves.values():
        if isinstance(leaf, DSABackend):
            assert leaf.max_num_pages * leaf.kernel_page_size >= leaf.index_topk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_initialized_sparse_mqa_dsa_backend_has_no_undeclared_slot_state() -> None:
    """The DSA leaf as its constructor and graph-state init build it (with the
    NemoChonk recipe's real slot count) keeps no per-request tensor outside
    the cache blocks."""
    from test.runtime.test_slot_state import _assert_slot_state_complete

    # Nine resident requests: no head count or head dim of the harness is 9 or 10.
    _, _, router, _ = _build_gpu_harness(
        num_heads=16, index_n_heads=4, fp8_kv_cache=True, max_bs=9
    )
    leaves = [leaf for leaf in router.leaves.values() if isinstance(leaf, DSABackend)]
    assert leaves and all(leaf.sparse_mqa for leaf in leaves)
    for leaf in leaves:
        assert leaf.slot_state_bytes() == 0
        _assert_slot_state_complete(leaf, exporter=leaf, slot_domains={9, 10})


# ---------------------------------------------------------------------------
# 3. Memory release / resume: 0 ordinary CUDA bytes after pause, bit-exact resume
# ---------------------------------------------------------------------------


def _kernel_test_utils():
    """tokenspeed-kernel's test helpers, for ``assert_no_cute_compile``."""
    path = (
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location("nemochonk_kernel_test_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _wrap_into(calls, original, record):
    """``original``, appending ``record(*args, **kwargs)`` to ``calls`` on each call."""

    def recorded(*args, **kwargs):
        calls.append(record(*args, **kwargs))
        return original(*args, **kwargs)

    return recorded


def _record_calls(monkeypatch, owner, name, record):
    """Wrap ``owner.name`` so each call appends ``record(*args, **kwargs)``."""
    calls = []
    monkeypatch.setattr(owner, name, _wrap_into(calls, getattr(owner, name), record))
    return calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("index_n_heads", [4, 8])
@pytest.mark.parametrize("kvp", [False, True])
def test_sparse_mqa_prefill_index_topk_warmup_covers_a_long_prefill(
    index_n_heads: int, kvp: bool
) -> None:
    """The executor's startup warmup finds the sparse MQA layer and prepares
    the GVR prefill plans and, under KVP, the paged candidate scoring that a
    prefill over a long cached prefix runs."""
    from tokenspeed_kernel.ops.attention.dsa import deep_gemm as dsa_deep_gemm
    from tokenspeed_kernel.ops.attention.dsa import gvr_topk
    from tokenspeed_kernel.ops.attention.dsa._triton import candidate_exchange
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import pdl_enabled

    import tokenspeed.runtime.layers.attention.dcp.indexer as dcp_indexer
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    if not gvr_topk.has_gvr_topk():
        pytest.skip("GVR top-k runs on SM 10.0, 10.3 and 10.7")
    _, pool, router, mixer = _build_gpu_harness(
        num_heads=16,
        index_n_heads=index_n_heads,
        fp8_kv_cache=True,
        context_len=8192,
    )
    layer_id = mixer.attn.layer_id
    plane = pool.get_index_k_buffer(layer_id)
    page = pool.index_k_page_size
    slots = 2 * mixer.index_topk
    assert plane.numel() // 132 >= page + slots
    kv_slots = torch.arange(page, page + slots, device="cuda", dtype=torch.int64)
    # One index page per cache block; rank 0 of two owns every other page.
    placement = CachePlacement(page, slots // page + 2, (0, 1), 0) if kvp else None
    backend = router
    if kvp:
        # A two-rank placement needs a second rank; only the layer's
        # placement lookup is replaced.
        backend = SimpleNamespace(
            cache_placement=lambda layer: placement if layer is mixer.attn else None
        )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.model_runner = SimpleNamespace(
        model=nn.ModuleList([mixer]),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    executor.token_to_kv_pool = pool
    executor.attn_backend = backend

    def query_signature(kind):
        def record(q, kv, weights, *args, **kwargs):
            q = q[0] if isinstance(q, tuple) else q
            return kind, q.dtype, tuple(q.shape[1:]), weights.dtype, "indices" in kwargs

        return record

    def plans(monkeypatch):
        host = gvr_topk._gvr_host
        scoring = _record_calls(
            monkeypatch,
            dsa_deep_gemm.deep_gemm,
            "fp8_fp4_paged_mqa_logits",
            query_signature("paged"),
        )
        monkeypatch.setattr(
            dsa_deep_gemm.deep_gemm,
            "fp8_fp4_mqa_logits",
            _wrap_into(
                scoring,
                dsa_deep_gemm.deep_gemm.fp8_fp4_mqa_logits,
                query_signature("ragged"),
            ),
        )
        merges = _record_calls(
            monkeypatch,
            dcp_indexer,
            "dsa_merge_candidates",
            lambda records, *a, topk, **k: (
                records.shape[0],
                tuple(records.shape[2:]),
                records.dtype,
                topk,
            ),
        )
        return (
            _record_calls(
                monkeypatch,
                host,
                "warmup_prefill",
                lambda top_k, cols, *a, dtype=torch.float32, pdl, **k: (
                    dtype,
                    top_k,
                    pdl,
                ),
            ),
            _record_calls(
                monkeypatch,
                host,
                "run_prefill",
                lambda logits, starts, ends, out, *a, pdl, **k: (
                    logits.dtype,
                    out.shape[1],
                    pdl,
                ),
            ),
            scoring,
            merges,
        )

    with pytest.MonkeyPatch.context() as monkeypatch:
        warmed_plans, _, warmed_scoring, warmed_merges = plans(monkeypatch)
        with kernel_warmup(enabled=True), torch.no_grad():
            executor._warmup_prefill_index_topk()
    with pytest.MonkeyPatch.context() as monkeypatch:
        _, served_plans, served_scoring, served_merges = plans(monkeypatch)
        # 128 new rows over a cached prefix that fills the workspace.
        rows = 128
        ends_cpu = slots - rows + torch.arange(1, rows + 1, dtype=torch.int32)
        hidden = torch.randn(rows, mixer.hidden_size, device="cuda").bfloat16()
        with torch.no_grad():
            q_idx, w_idx, _, idx_scale = mixer.indexer.project(hidden)
            if kvp:
                # The forward's KVP selection; only the all-gather is replaced,
                # landing this rank's records as every rank of the group.
                monkeypatch.setattr(
                    dcp_indexer, "lends_exchange_input", lambda *a, **k: False
                )
                monkeypatch.setattr(
                    dcp_indexer,
                    "all_gather_single",
                    lambda out, inp, group: out.view(len(group), -1).copy_(
                        inp.view(1, -1).expand(len(group), -1)
                    ),
                )
                metadata = dcp_indexer.build_dcp_index_metadata(
                    q_idx,
                    w_idx,
                    plane,
                    (kv_slots[::page] // page).to(torch.int32).view(1, -1),
                    torch.zeros(rows, device="cuda", dtype=torch.int32),
                    ends_cpu.cuda(),
                    query_group_size=None,
                    logits_dtype=mixer.indexer_logits_dtype,
                    placement=placement,
                    page_size=page,
                    index_k_format=pool.index_k_format,
                )
        utils = _kernel_test_utils()
        no_triton = utils.assert_no_triton_compile(
            candidate_exchange._extract_rank_major_scores,
            candidate_exchange._select_through_threshold,
        )
        with torch.no_grad(), utils.assert_no_cute_compile(), no_triton:
            if kvp:
                dcp_indexer.select_dsa_topk(
                    q_idx,
                    w_idx,
                    plane,
                    metadata,
                    page_size=page,
                    topk=mixer.index_topk,
                    softmax_scale=idx_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    max_logits_bytes=1 << 30,
                    row_owner=False,
                )
            else:
                mixer._score_prefill_topk_rows(
                    q_idx,
                    w_idx,
                    idx_scale,
                    kv_workspace_slots=kv_slots,
                    row_starts=torch.zeros(rows, device="cuda", dtype=torch.int32),
                    row_ends=ends_cpu.cuda(),
                    candidate_lens_cpu=ends_cpu,
                    index_k_cache=plane,
                    page_size=page,
                    max_logits_bytes=1 << 30,
                    index_k_format=pool.index_k_format,
                )
    # DeepGEMM's JIT is not traced by the CuTe check: its signatures must match.
    assert served_scoring and set(served_scoring) <= set(warmed_scoring)
    if kvp:
        assert served_merges and set(served_merges) <= set(warmed_merges)
    else:
        assert served_plans and set(served_plans) <= set(warmed_plans)
        assert all(pdl == pdl_enabled() for _, _, pdl in warmed_plans)


def _ordinary_cuda_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_nemochonk_memory_release_resume() -> None:
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    workspace.set_zeroed_state_region(partial(saver.named_region, "workspace"))
    workspace.register_workspace_region(partial(saver.named_region, "workspace"))

    try:
        with saver.named_region("runtime_states"):
            arena, pool, router, mixer = _build_gpu_harness(
                num_heads=16,
                index_n_heads=4,
                fp8_kv_cache=True,
                spec_tokens=1,
                enable_memory_saver=True,
            )
            device = "cuda"
            prefill_len = 130
            pages_cpu = torch.tensor([[1, 2, 3]], dtype=torch.int32)
            pages = pages_cpu.to(device)
            req_pool_idx = torch.tensor([1], dtype=torch.int64, device=device)
            x_pre = torch.randn(prefill_len, 512, dtype=torch.bfloat16, device=device)
            x_dec = torch.randn(1, 512, dtype=torch.bfloat16, device=device)
            seq_pre = torch.tensor([prefill_len], dtype=torch.int32, device=device)
            seq_dec = torch.tensor([prefill_len + 1], dtype=torch.int32, device=device)
            ext_len = torch.tensor([prefill_len], dtype=torch.int64, device=device)
            ext_pre = torch.tensor([0], dtype=torch.int64, device=device)
            pos_pre = torch.arange(prefill_len, dtype=torch.int64, device=device)
            pos_dec = torch.tensor([prefill_len], dtype=torch.int64, device=device)
            # A second request past the top-k width, on its own pages: its
            # layers score, so the forward's prefill geometry holds a workspace.
            scored_len = 2095
            scored_pages_cpu = torch.arange(
                4,
                4 + math.ceil(scored_len / NEMOCHONK_PREFIX_GRANULARITY),
                dtype=torch.int32,
            ).unsqueeze(0)
            scored_pages = scored_pages_cpu.to(device)
            scored_req = torch.tensor([2], dtype=torch.int64, device=device)
            x_scored = torch.randn(scored_len, 512, dtype=torch.bfloat16, device=device)
            seq_scored = torch.tensor([scored_len], dtype=torch.int32, device=device)
            ext_scored = torch.tensor([scored_len], dtype=torch.int64, device=device)
            pos_scored = torch.arange(scored_len, dtype=torch.int64, device=device)

        kv_ptr = pool.get_key_buffer(1).data_ptr()
        idx_ptr = pool.get_index_k_buffer(1).data_ptr()
        conv_ptr = pool.get_component(0, "conv_state").data_ptr()
        rec_ptr = pool.get_component(0, "recurrent_state").data_ptr()
        weight_ptr = mixer.qkv_proj.weight.data_ptr()
        weight_snapshot = mixer.qkv_proj.weight.detach().cpu().clone()

        def run_prefill_and_decode() -> torch.Tensor:
            router.init_forward_metadata(
                1,
                1,
                req_pool_idx,
                seq_pre,
                ForwardMode.EXTEND,
                block_tables={FULL_ATTENTION: pages},
                block_tables_cpu={FULL_ATTENTION: pages_cpu},
                extend_seq_lens=ext_len,
                extend_seq_lens_cpu=ext_len.cpu(),
                extend_prefix_lens=ext_pre,
                extend_prefix_lens_cpu=ext_pre.cpu(),
                extend_with_prefix=False,
                extend_replay_lens_cpu=torch.zeros(1, dtype=torch.int64),
                extend_prompt_lens_cpu=ext_len.cpu(),
                query_shard=None,
            )
            ctx_pre = ForwardContext(
                forward_mode=ForwardMode.EXTEND,
                bs=1,
                num_extends=1,
                input_num_tokens=prefill_len,
                output_layout=None,
                token_to_kv_pool=pool,
                attn_backend=router,
            )
            out_pre = mixer(x_pre, pos_pre, ctx_pre)
            del out_pre
            router.refresh_decode_metadata(
                1,
                1,
                req_pool_idx,
                seq_dec,
                forward_mode=ForwardMode.DECODE,
                block_tables={FULL_ATTENTION: pages},
                num_extends=0,
                for_graph_replay=False,
            )
            ctx_dec = ForwardContext(
                forward_mode=ForwardMode.DECODE,
                bs=1,
                num_extends=0,
                input_num_tokens=1,
                output_layout=None,
                token_to_kv_pool=pool,
                attn_backend=router,
            )
            out = mixer(x_dec, pos_dec, ctx_dec)
            result = out.cpu()
            del out
            return result

        def run_scored_prefill() -> None:
            """A prefill that leaves its geometry, with a workspace, on the
            share when it ends, as a forward before a release does."""
            router.init_forward_metadata(
                1,
                1,
                scored_req,
                seq_scored,
                ForwardMode.EXTEND,
                block_tables={FULL_ATTENTION: scored_pages},
                block_tables_cpu={FULL_ATTENTION: scored_pages_cpu},
                extend_seq_lens=ext_scored,
                extend_seq_lens_cpu=ext_scored.cpu(),
                extend_prefix_lens=ext_pre,
                extend_prefix_lens_cpu=ext_pre.cpu(),
                extend_with_prefix=False,
                extend_replay_lens_cpu=torch.zeros(1, dtype=torch.int64),
                extend_prompt_lens_cpu=ext_scored.cpu(),
                query_shard=None,
            )
            ctx_scored = ForwardContext(
                forward_mode=ForwardMode.EXTEND,
                bs=1,
                num_extends=1,
                input_num_tokens=scored_len,
                output_layout=None,
                token_to_kv_pool=pool,
                attn_backend=router,
            )
            out = mixer(x_scored, pos_scored, ctx_scored)
            del out
            assert router.sparse_topk.prefill.kv_workspace_slots is not None

        with kernel_warmup(enabled=True):
            expected_dec = run_prefill_and_decode()
            run_scored_prefill()

        for cycle in range(3):
            run_scored_prefill()
            router.prepare_kv_release()
            assert router.sparse_topk.prefill is None
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary = _ordinary_cuda_bytes()
            assert ordinary == 0, f"cycle {cycle}: ordinary CUDA bytes={ordinary}"
            saver.resume()
            # Virtual addresses survive across release/resume; CPU-backed
            # weights/runtime_states keep exact contents while discardable
            # kv_cache pages re-back the same VAs cleanly.
            assert pool.get_key_buffer(1).data_ptr() == kv_ptr
            assert pool.get_index_k_buffer(1).data_ptr() == idx_ptr
            assert pool.get_component(0, "conv_state").data_ptr() == conv_ptr
            assert pool.get_component(0, "recurrent_state").data_ptr() == rec_ptr
            assert mixer.qkv_proj.weight.data_ptr() == weight_ptr
            assert torch.equal(mixer.qkv_proj.weight.detach().cpu(), weight_snapshot)
            resumed_dec = run_prefill_and_decode()
            assert torch.equal(resumed_dec, expected_dec)
    finally:
        workspace.register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_nemochonk_memory_release_resume() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_nemochonk_sparse_mqa import "
                "_check_nemochonk_memory_release_resume; "
                "_check_nemochonk_memory_release_resume()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )
