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

"""DCP top-k builds its index metadata once per forward, with fakes on CPU.

The first indexer layer of a forward builds the local page table, the row
geometry and the compact owned pages; later layers of the same forward reuse
them through the shared decode top-k record. Drafts, other tables, other
verify widths, other row counts and other logits budgets rebuild. The decode
top-k scores in one tile; a mixed round's decode rows tile by the extend
top-k's logits budget.

A KVP prefill does the same through the shared prefill record, at the owned width the DSA leaf plans from the
host page table; the owned-width pages are planned once per forward only
within the memory cap (otherwise every tile plans its own).
"""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    DSAIndexCandidatePages,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.paged import dsa  # noqa: E402
from tokenspeed.runtime.layers.attention.dcp import indexer  # noqa: E402
from tokenspeed.runtime.layers.attention.dcp.indexer import (  # noqa: E402
    DCPIndexMetadata,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (  # noqa: E402
    CachePlacement,
)
from tokenspeed.runtime.models import glm5  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

_TOPK = 16
_PLACEMENT = CachePlacement(128, 64, (0, 1, 2, 3), 2)


@pytest.fixture
def recorded(monkeypatch):
    """Count metadata builds; record what every select receives."""
    builds, selects = [], []

    def build(
        q, weights, index_k_cache, page_table, requests, causal, *, placement, **kw
    ):
        metadata = DCPIndexMetadata(
            page_table,
            page_table.clone(),
            requests.contiguous(),
            causal.contiguous(),
            None,
            placement,
            logits_dtype=torch.float32,
        )
        builds.append(metadata)
        return metadata

    def select(q, weights, index_k_cache, metadata, **kw):
        selects.append((metadata, kw["max_logits_bytes"]))
        rows = q.shape[0]
        return (
            torch.zeros((rows, _TOPK), dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
        )

    monkeypatch.setattr(glm5, "build_dcp_index_metadata", build)
    monkeypatch.setattr(glm5, "select_dsa_topk", select)
    monkeypatch.setattr(glm5, "local_topk_to_global_slots", lambda **kw: None)
    return builds, selects


# Decode rows every test layer reserves its top-k selections for, as startup
# does for the scheduler's batch bound times the decode input tokens.
_RESERVED_DECODE_ROWS = 288


def _layer():
    layer = object.__new__(glm5.GlmDsaSparseAttentionMixin)
    layer.index_topk = _TOPK
    layer.indexer_logits_dtype = torch.float32
    layer.attn_mqa = SimpleNamespace(layer_id=3)
    layer.indexer = SimpleNamespace(weights_softmax_scale=0.25)
    layer._decode_topk_indices_buffer = None
    layer._decode_topk_lens_buffer = None
    layer.reserve_decode_topk_workspace(_RESERVED_DECODE_ROWS, torch.device("cpu"))
    return layer


def _ctx(seq_lens, q_len, *, is_draft=False, placement=_PLACEMENT):
    """The router surface the decode top-k reads, for one forward."""
    metadata = SimpleNamespace(
        _dsa_seq_lens_2d=seq_lens.repeat_interleave(q_len).unsqueeze(1)
    )
    backend = SimpleNamespace(
        forward_decode_metadata=metadata,
        cache_placement=lambda layer: placement,
        sparse_topk=SimpleNamespace(prefill=None, decode=None),
        is_draft=is_draft,
    )
    pool = SimpleNamespace(
        get_index_k_buffer=lambda layer_id: torch.zeros(128, 132, dtype=torch.uint8),
        index_k_page_size=64,
        index_k_format="fp8_scaled",
    )
    return SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool, num_extends=0)


def _decode_layer(layer, ctx, page_table, seq_lens, q_len, *, output=None):
    """One indexer layer: compute the decode top-k and publish it, as
    ``forward_dsa_core`` does."""
    rows = seq_lens.numel() * q_len
    if output is None:
        output = glm5.GlmDsaIndexerOutput(
            query=torch.zeros(rows, 4, 128, dtype=torch.bfloat16),
            key=torch.empty(0),
            weights=torch.zeros(rows, 4),
        )
    record = layer._compute_decode_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        seq_lens=seq_lens,
        page_table=page_table,
        q_len_per_req=q_len,
        decode_start=0,
        num_decode_tokens=rows,
        topk=_TOPK,
    )
    ctx.attn_backend.sparse_topk.decode = record
    return record


def _batch(requests=3, q_len=8):
    seq_lens = torch.tensor([9, 300, 1100][:requests], dtype=torch.int32)
    page_table = torch.arange(2, 2 + requests * 20, dtype=torch.int32).reshape(
        requests, 20
    )
    return seq_lens, page_table, q_len


@pytest.mark.parametrize("fmt", ["fp8_scaled", "mxfp4"])
def test_kvp_decode_reuses_local_schedule_without_deep_gemm(fmt):
    """Two layers share a schedule and independently score the same owned keys."""
    from tokenspeed_kernel.ops.attention.dsa import dsa_quantize_index_query_mxfp4
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry

    if (
        not torch.cuda.is_available()
        or not current_platform().is_blackwell
        or current_platform().arch_version.minor not in (0, 3, 7)
    ):
        pytest.skip("requires the TRT-LLM paged scorer")
    # Rank zero owns alternating logical pages. Every local key is all ones.
    page_size, topk, width = 64, 512, 6
    placement = CachePlacement(page_size, 33, (0, 1), 0)
    table = torch.arange(1, 33, dtype=torch.int32, device="cuda")[None, :]
    requests = torch.zeros(width, dtype=torch.int32, device="cuda")
    lengths = torch.arange(1295, 1301, dtype=torch.int32, device="cuda")
    q = torch.ones((width, 32, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones(q.shape[:2], dtype=torch.bfloat16, device="cuda")
    scales = None
    if fmt == "mxfp4":
        q, scales = dsa_quantize_index_query_mxfp4(q)
    key_bytes, code = (64, 0x22) if fmt == "mxfp4" else (128, 0x38)
    cache = torch.full(
        (17 * page_size, key_bytes + 4), code, dtype=torch.uint8, device="cuda"
    )
    cache.view(17, -1)[:, page_size * key_bytes :] = 127

    def score(meta, w):
        parts = [
            indexer._score_rows(
                q,
                w,
                cache,
                meta,
                start,
                min(start + meta.tile_rows, width),
                page_size=page_size,
                topk=topk,
                softmax_scale=1.0,
                initial_tokens=0,
                local_tokens=0,
                q_scales=scales,
            )
            for start in range(0, width, meta.tile_rows)
        ]
        return tuple(torch.cat(rows) for rows in zip(*parts, strict=True))

    def prepare(tile_rows):
        return indexer.build_dcp_index_metadata(
            q,
            weights,
            cache,
            table,
            requests,
            lengths,
            placement=placement,
            page_size=page_size,
            topk=topk,
            query_group_size=width,
            index_k_format=fmt,
            logits_dtype=torch.bfloat16,
            max_logits_bytes=tile_rows
            * table.shape[1]
            * page_size
            * torch.bfloat16.itemsize,
        )

    registry = KernelRegistry.get()
    saved = registry.snapshot()
    try:
        for name in (
            "deep_gemm_dsa_index_candidates",
            "deep_gemm_dsa_index_candidates_mxfp4",
        ):
            if registry.get_by_name(name) is not None:
                registry._unregister(name)
        # The last two layouts split the verify group, including a 4+2 tail.
        batches = [prepare(n) for n in (6, 3, 4)]
        # Execution must rely on the prepared plans even after the scorer is gone.
        suffix = "mxfp4" if fmt == "mxfp4" else "fp8"
        registry._unregister(f"trtllm_cutedsl_dsa_decode_index_candidates_{suffix}")
        reference = None
        for meta, sizes in zip(batches, ((6,), (3, 3), (4, 2)), strict=True):
            assert meta.tile_rows == sizes[0]
            assert len(meta.candidate_plans) == len(sizes)
            ids, scores = score(meta, weights)
            ids2, scores2 = score(meta, -weights)
            if reference is None:
                reference = scores
            torch.testing.assert_close(scores, reference, rtol=0, atol=0)
            assert (scores > 0).all()
            torch.testing.assert_close(scores2, -scores, rtol=0, atol=0)
            for positions in (ids, ids2):
                assert ((positions >= 0) & (positions < lengths[:, None])).all()
                assert (positions // page_size % 2 == 0).all()
                assert (positions.sort(dim=1).values.diff(dim=1) > 0).all()
        # The owned top-k scores every prepared tile, so tiling does not decide it.
        fits = [
            indexer.owned_dsa_topk_fits(
                width, meta, page_size=page_size, topk=topk, rider_bytes=0
            )
            for meta in batches
        ]
        assert fits == [fits[0]] * len(batches)
    finally:
        registry.restore(saved)


def test_consecutive_indexer_layers_build_once(recorded):
    builds, selects = recorded
    seq_lens, page_table, q_len = _batch()
    ctx = _ctx(seq_lens, q_len)
    first = _decode_layer(_layer(), ctx, page_table, seq_lens, q_len)
    # The next layer slices the same decode table again: a new view object.
    second = _decode_layer(_layer(), ctx, page_table[:], seq_lens, q_len)
    third = _decode_layer(_layer(), ctx, page_table[:3], seq_lens, q_len)

    assert len(builds) == 1
    assert all(metadata is builds[0] for metadata, _ in selects)
    assert first.dcp_index is second.dcp_index is third.dcp_index is builds[0]
    assert first.dcp_source is ctx.attn_backend.forward_decode_metadata
    assert first.dcp_q_len == q_len
    assert first.dcp_capturing is False
    # Verify row j of a request sees its history up to its own position.
    requests = torch.arange(3 * q_len, dtype=torch.int32) // q_len
    causal = seq_lens[requests.long()] - (q_len - 1) + torch.arange(3 * q_len) % q_len
    causal = causal.to(torch.int32)
    torch.testing.assert_close(builds[0].query_requests, requests)
    torch.testing.assert_close(builds[0].causal_lens, causal)
    assert builds[0].page_table is page_table


@pytest.mark.parametrize(
    "change",
    [
        "draft",
        "table_values",
        "table_rows",
        "decode_metadata",
        "q_len",
        "rows",
        "logits_budget",
        "placement",
        "no_placement_record",
        "capture_state",
    ],
)
def test_other_forward_inputs_rebuild(recorded, change):
    builds, _ = recorded
    seq_lens, page_table, q_len = _batch()
    ctx = _ctx(seq_lens, q_len)
    record = _decode_layer(_layer(), ctx, page_table, seq_lens, q_len)
    share = ctx.attn_backend.sparse_topk
    if change == "draft":
        # A drafter's lengths advance in place, so its record cannot be tied to them.
        ctx.attn_backend.is_draft = True
    elif change == "table_values":
        page_table = page_table.clone()
    elif change == "table_rows":
        seq_lens, page_table = seq_lens[:2], page_table[:2]
    elif change == "decode_metadata":
        ctx.attn_backend.forward_decode_metadata = SimpleNamespace(
            **vars(ctx.attn_backend.forward_decode_metadata)
        )
    elif change == "q_len":
        share.decode = replace(record, dcp_q_len=q_len - 1)
    elif change == "rows":
        index = record.dcp_index
        share.decode = replace(
            record,
            dcp_index=replace(
                index,
                query_requests=index.query_requests[:-1],
                causal_lens=index.causal_lens[:-1],
            ),
        )
    elif change == "logits_budget":
        # A mixed round's decode tiles take a logits budget; a decode round's do not.
        share.decode = replace(
            record, dcp_index=replace(record.dcp_index, max_logits_bytes=1 << 20)
        )
    elif change == "placement":
        ctx.attn_backend.cache_placement = lambda layer: replace(_PLACEMENT, rank=1)
    elif change == "no_placement_record":
        share.decode = replace(record, dcp_index=None, dcp_source=None)
    elif change == "capture_state":
        # A record from the other capture state (eager warm-up) is not reused.
        share.decode = replace(record, dcp_capturing=True)
    second = _decode_layer(_layer(), ctx, page_table, seq_lens, q_len)

    assert len(builds) == 2
    assert second.dcp_index is builds[1]


def test_decode_scores_every_row_in_one_tile(recorded):
    _, selects = recorded
    seq_lens, page_table, q_len = _batch(requests=1, q_len=1)
    _decode_layer(_layer(), _ctx(seq_lens, q_len), page_table, seq_lens, q_len)

    [(_, max_logits_bytes)] = selects
    assert max_logits_bytes is None


# Kimi K3.1's c48 point: 48 requests verifying 6 rows each over a page table
# as wide as a 1048560-token context plus the speculative pad, 64-token pages.
_C48_REQUESTS, _C48_Q_LEN, _C48_TABLE_PAGES = 48, 6, 16385
_LOGITS_BUDGET_MB = 512


@pytest.fixture
def host_decode_planning(monkeypatch):
    """The real KVP decode planning on the host. Page compaction and the
    scorer's plan are GPU kernels, so they return zero pages; the candidate
    selection needs the KVP group, so it returns empty rows."""

    def for_decode(cls, local_page_table, requests, causal_lens, **kw):
        pages = torch.zeros(
            (requests.numel(), local_page_table.shape[1]), dtype=torch.int32
        )
        return cls(
            None, pages, pages.clone(), causal_lens.view(-1, 1), kw["query_group_size"]
        )

    def select(q, weights, index_k_cache, metadata, **kw):
        rows = q.shape[0]
        return (
            torch.zeros((rows, _TOPK), dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
        )

    monkeypatch.setattr(DSAIndexCandidatePages, "for_decode", classmethod(for_decode))
    monkeypatch.setattr(
        indexer, "plan_dsa_decode_index_candidates", lambda *a, **kw: a[3]
    )
    monkeypatch.setattr(glm5, "select_dsa_topk", select)
    monkeypatch.setattr(glm5, "local_topk_to_global_slots", lambda **kw: None)
    monkeypatch.setitem(
        global_server_args_dict,
        "deepseek_v4_indexer_prefill_max_logits_mb",
        _LOGITS_BUDGET_MB,
    )


@pytest.mark.parametrize("extend_rows", [0, 40])
def test_mixed_round_decode_tiles_fit_the_extend_logits_budget(
    host_decode_planning, extend_rows
):
    """A tile's FP32 logits span the whole page table. A decode round scores
    its rows in one tile, which its graph's pool holds; a mixed round's
    decode rows score eagerly beside its extend rows, so each of their tiles
    fits the extend top-k's logits budget, in whole verify windows."""
    q_len, decode_rows = _C48_Q_LEN, _C48_REQUESTS * _C48_Q_LEN
    seq_lens = torch.full((_C48_REQUESTS,), 100_000, dtype=torch.int32)
    page_table = torch.zeros((_C48_REQUESTS, _C48_TABLE_PAGES), dtype=torch.int32)
    ctx = _ctx(seq_lens, q_len, placement=CachePlacement(128, 64, tuple(range(8)), 0))
    ctx.num_extends = 1 if extend_rows else 0
    rows = extend_rows + decode_rows
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 4, 128, dtype=torch.bfloat16),
        key=torch.empty(0),
        weights=torch.zeros(rows, 4),
    )
    record = _layer()._compute_decode_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        seq_lens=seq_lens,
        page_table=page_table,
        q_len_per_req=q_len,
        decode_start=extend_rows,
        num_decode_tokens=decode_rows,
        topk=_TOPK,
    )

    index = record.dcp_index
    tile_rows = index.tile_rows
    assert len(index.candidate_plans) == -(-decode_rows // tile_rows)
    if not extend_rows:
        assert tile_rows == decode_rows
        return
    page_size = ctx.token_to_kv_pool.index_k_page_size
    tile_logits_bytes = tile_rows * _C48_TABLE_PAGES * page_size * 4
    assert tile_logits_bytes <= _LOGITS_BUDGET_MB << 20
    assert tile_rows % q_len == 0


def _mixed_round(layer, extend_rows, requests, q_len):
    """One mixed round's decode top-k: ``extend_rows`` extend rows, then
    ``requests`` decode requests of ``q_len`` rows."""
    seq_lens = torch.full((requests,), 1000, dtype=torch.int32)
    page_table = torch.zeros((requests, 20), dtype=torch.int32)
    ctx = _ctx(seq_lens, q_len)
    ctx.num_extends = 1 if extend_rows else 0
    rows = extend_rows + requests * q_len
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 4, 128, dtype=torch.bfloat16),
        key=torch.empty(0),
        weights=torch.zeros(rows, 4),
    )
    return layer._compute_decode_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        seq_lens=seq_lens,
        page_table=page_table,
        q_len_per_req=q_len,
        decode_start=extend_rows,
        num_decode_tokens=requests * q_len,
        topk=_TOPK,
    )


def test_every_round_selects_into_the_reserved_decode_rows(host_decode_planning):
    """The decode top-k's selections cover a round's decode rows only, in the
    rows reserved at startup: a mixed round's chunk of extend rows takes
    none, so no round allocates or grows them, and forward rows address them
    past the extend rows."""
    layer = _layer()
    reserved = layer._decode_topk_indices_buffer
    q_len = 6
    for extend_rows, requests in ((0, 48), (8192, 2), (40, 47), (8192, 47)):
        record = _mixed_round(layer, extend_rows, requests, q_len)
        rows = requests * q_len
        assert record.row_start == extend_rows
        assert record.topk_indices.shape == (rows, _TOPK)
        assert record.topk_indices.data_ptr() == reserved.data_ptr()
        assert layer._decode_topk_indices_buffer is reserved
        indices, lens = glm5.GlmDsaSparseAttentionMixin._slice_decode_topk(
            record, extend_rows + q_len, extend_rows + rows
        )
        assert indices.data_ptr() == reserved[q_len].data_ptr()
        assert lens.shape == (rows - q_len,)
        if extend_rows:
            with pytest.raises(RuntimeError, match="outside the decode top-k"):
                glm5.GlmDsaSparseAttentionMixin._slice_decode_topk(
                    record, extend_rows - 1, extend_rows + rows
                )
    # More decode rows than the scheduler admits is a broken contract.
    with pytest.raises(RuntimeError, match="exceeds the 288 rows reserved"):
        _mixed_round(layer, 64, 49, q_len)


def test_a_layer_without_an_indexer_reserves_nothing():
    layer = _layer()
    layer.indexer = None
    layer._decode_topk_indices_buffer = None
    layer._decode_topk_lens_buffer = None
    assert layer.reserve_decode_topk_workspace(64, torch.device("cpu")) == 0
    assert layer._decode_topk_indices_buffer is None


def _replicated_decode_plan(monkeypatch, ctx, score, *, invariant, fmt):
    from tokenspeed_kernel.ops.attention.dsa import (
        MXFP4_INDEX_QUERY_FORMAT,
        DSADecodeTopKConfig,
        dsa_plan,
    )
    from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    registry = KernelRegistry()
    monkeypatch.setattr(KernelRegistry, "_instance", registry)
    fp4 = fmt == "mxfp4"
    registry.register(
        KernelSpec(
            name="cpu_topk",
            family="attention",
            mode="dsa_decode_topk",
            solution="cpu",
            format_signatures=frozenset(
                format_signature(q=query, weights=dense_tensor_format(torch.float32))
                for query in (
                    dense_tensor_format(torch.bfloat16),
                    dense_tensor_format(torch.float8_e4m3fn),
                    MXFP4_INDEX_QUERY_FORMAT,
                )
            ),
            features=frozenset({"batch_invariant", "folded_query_weights"}),
            traits={"logits_dtype": frozenset({torch.float32})},
        ),
        score,
    )
    config = DSADecodeTopKConfig(
        page_size=64,
        index_heads=4,
        head_dim=128,
        topk=_TOPK,
        index_k_format=fmt,
        index_k_layout="packed",
        q_dtype=torch.uint8 if fp4 else torch.bfloat16,
        weights_dtype=torch.float32,
        logits_dtype=torch.float32,
        slot_order="selection",
        batch_invariant=invariant,
        forced_initial_local=False,
        topk_layout="global_slots",
    )
    metadata = ctx.attn_backend.forward_decode_metadata
    metadata._dsa_plan = dsa_plan(
        config=config, seq_lens_2d=metadata._dsa_seq_lens_2d.view(1, -1)
    )


@pytest.mark.parametrize("invariant", [False, True])
def test_unsharded_decode_uses_the_indexer_numerics(monkeypatch, invariant):
    seq_lens, page_table, q_len = _batch(requests=1, q_len=4)
    ctx = _ctx(seq_lens, q_len, placement=None)

    def score(*, out, lens_out, q_len_per_req, **kwargs):
        length = q_len_per_req if kwargs.get("batch_invariant", False) else 1
        return out, lens_out.fill_(length)

    _replicated_decode_plan(
        monkeypatch, ctx, score, invariant=invariant, fmt="fp8_scaled"
    )
    layer = _layer()
    layer._scorer_index_query = lambda q, cache: (q, None)
    # Changing global settings after planning must not alter any layer's policy.
    monkeypatch.setitem(
        glm5.global_server_args_dict, "numerics", "auto" if invariant else "rl-bitwise"
    )
    record = _decode_layer(layer, ctx, page_table, seq_lens, q_len)
    assert record.topk_lens.tolist() == [q_len if invariant else 1] * q_len
    assert record.dcp_index is None and record.dcp_source is None


@pytest.mark.parametrize("fmt", ["fp8_scaled", "mxfp4"])
def test_decode_topk_reuses_the_written_query_without_projecting_again(
    monkeypatch, fmt
):
    seq_lens, table, width = _batch(requests=1, q_len=4)
    ctx = _ctx(seq_lens, width, placement=None)
    ctx.token_to_kv_pool.index_k_format = fmt
    layer = _layer()
    layer.index_query_mxfp4 = fmt == "mxfp4"
    if layer.index_query_mxfp4:
        ctx.token_to_kv_pool.get_index_k_buffer = lambda layer_id: torch.zeros(
            128, 68, dtype=torch.uint8
        )
        codes = torch.zeros(width, 4, 64, dtype=torch.uint8)
        scales = torch.ones(width, 4, dtype=torch.int32)
    else:
        codes = torch.zeros(width, 4, 128, dtype=torch.float8_e4m3fn)
        scales = None
    folded = torch.ones(width, 4)
    output = glm5.GlmDsaIndexerOutput(
        query=torch.empty(width, 16),
        query_proj=lambda rows: pytest.fail("repeated index query projection"),
        key=torch.empty(0),
        weights=torch.zeros(width, 4),
        decode_topk_inputs=glm5.GlmDsaTopKInputs(
            q=codes, q_scales=scales, weights=folded, softmax_scale=1.0
        ),
    )

    def score(*, q, weights, **kwargs):
        assert q is codes and kwargs.get("q_scales") is scales
        assert weights is folded and kwargs["softmax_scale"] == 1.0
        kwargs["lens_out"].fill_(1)
        return kwargs["out"], kwargs["lens_out"]

    _replicated_decode_plan(monkeypatch, ctx, score, invariant=False, fmt=fmt)
    record = _decode_layer(layer, ctx, table, seq_lens, width, output=output)
    assert record.topk_lens.tolist() == [1] * width


def _written_fp8_output(rows):
    """An indexer output whose index-K write left E4M3 queries, scales folded."""
    return glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 4, 128, dtype=torch.bfloat16),
        key=torch.empty(0),
        weights=torch.zeros(rows, 4),
        decode_topk_inputs=glm5.GlmDsaTopKInputs(
            q=torch.zeros(rows, 4, 128, dtype=torch.float8_e4m3fn),
            q_scales=None,
            weights=torch.ones(rows, 4),
            softmax_scale=1.0,
        ),
    )


def _fp8_indexer_layer(monkeypatch, *, candidates_fold):
    layer = _layer()
    layer.indexer = SimpleNamespace(
        weights_softmax_scale=0.25, index_n_heads=4, index_head_dim=128
    )
    monkeypatch.setattr(
        glm5,
        "dsa_decode_index_candidates_take_folded_fp8",
        lambda index_k_cache, **kw: candidates_fold,
    )
    return layer


@pytest.mark.parametrize("candidates_fold", [True, False])
def test_kvp_decode_takes_the_written_fp8_query_only_where_candidates_fold_it(
    monkeypatch, recorded, candidates_fold
):
    seq_lens, page_table, q_len = _batch()
    ctx = _ctx(seq_lens, q_len)
    layer = _fp8_indexer_layer(monkeypatch, candidates_fold=candidates_fold)
    output = _written_fp8_output(seq_lens.numel() * q_len)
    scored = []

    def select(q, weights, index_k_cache, metadata, **kw):
        scored.append((q, weights, kw["q_scales"], kw["softmax_scale"]))
        return torch.zeros((q.shape[0], _TOPK), dtype=torch.int32), None

    monkeypatch.setattr(glm5, "select_dsa_topk", select)
    _decode_layer(layer, ctx, page_table, seq_lens, q_len, output=output)

    [(q, weights, q_scales, softmax_scale)] = scored
    written = output.decode_topk_inputs
    if candidates_fold:
        assert q is written.q and weights is written.weights
        assert q_scales is None and softmax_scale == 1.0
    else:
        # The BF16 query and the raw head weights, as without a written query.
        assert q.dtype == torch.bfloat16 and torch.equal(weights, output.weights)
        assert q_scales is None and softmax_scale == 0.25


def test_layers_with_and_without_a_written_query_build_their_own_dcp_index(
    monkeypatch, recorded
):
    builds, _ = recorded
    seq_lens, page_table, q_len = _batch()
    ctx = _ctx(seq_lens, q_len)
    layer = _fp8_indexer_layer(monkeypatch, candidates_fold=True)
    rows = seq_lens.numel() * q_len
    bf16 = _decode_layer(layer, ctx, page_table, seq_lens, q_len)
    fp8 = _decode_layer(
        layer, ctx, page_table, seq_lens, q_len, output=_written_fp8_output(rows)
    )
    again = _decode_layer(
        layer, ctx, page_table, seq_lens, q_len, output=_written_fp8_output(rows)
    )

    # Candidate plans bind the query dtype: each dtype gets its own index.
    assert len(builds) == 2
    assert bf16.dcp_index is builds[0] and fp8.dcp_index is builds[1]
    assert again.dcp_index is fp8.dcp_index
    assert bf16.dcp_q_dtype == torch.bfloat16
    assert fp8.dcp_q_dtype == torch.float8_e4m3fn


# --- KVP decode: each rank's share as its local slots -------------------------


def test_an_owned_decode_topk_refuses_readers_of_another_placement():
    record = glm5.GlmDsaDecodeTopK(
        topk_indices=torch.arange(8, dtype=torch.int32).view(4, 2),
        topk_lens=torch.arange(4, dtype=torch.int32),
        row_start=0,
        owned_placement=_PLACEMENT,
    )
    for other in (None, replace(_PLACEMENT, rank=1)):
        with pytest.raises(RuntimeError, match="another placement"):
            glm5.GlmDsaSparseAttentionMixin._slice_decode_topk(
                record, 1, 3, owned_placement=other
            )


# --- KVP prefill: owned-width index metadata ----------------------------------


def _prefill_slots_on_host(
    *,
    positions,
    kv_workspace_slots,
    row_starts,
    page_table=None,
    page_size=0,
    row_requests=None,
    out=None,
):
    """Map request-relative positions to slots for the CPU-only tests."""
    if positions.dtype == torch.int16:
        positions = torch.where(positions == -1, -1, positions.int() & 0xFFFF)
    valid = positions >= 0
    offsets = positions.clamp_min(0)
    if page_table is None:
        slots = kv_workspace_slots[row_starts[:, None] + offsets]
    else:
        pages = page_table[row_requests[:, None], offsets // page_size]
        slots = pages * page_size + offsets % page_size
    result = torch.where(valid, slots, -1).to(torch.int32)
    return result if out is None else out.copy_(result)


_PREFIX = 100


@pytest.fixture
def owned_prefill(monkeypatch):
    """Run the real metadata builder with the kernel package's leaf choice
    and page planning stood in for (no GPU); record the plans and what every
    select receives."""
    plans, selects = [], []

    def plan(q, weights, index_k_cache, local_table, requests, causal, **kw):
        assert local_table.shape[1] >= kw["columns"]
        plans.append((q.shape[0], kw["columns"]))
        empty = torch.zeros((0, 0), dtype=torch.int32)
        return DSAIndexCandidatePages("fake", empty, empty, empty, 1, empty)

    monkeypatch.setattr(
        indexer, "dsa_index_candidates_accepts_pages", lambda *a, **kw: True
    )
    monkeypatch.setattr(indexer, "plan_dsa_index_candidates", plan)

    def select(q, weights, index_k_cache, metadata, **kw):
        selects.append((metadata, metadata.query_requests, metadata.causal_lens))
        return torch.zeros((len(q), _TOPK), dtype=torch.int32), torch.zeros(
            len(q), dtype=torch.int32
        )

    monkeypatch.setattr(glm5, "select_dsa_topk", select)
    monkeypatch.setattr(glm5, "prefill_topk_to_global_slots", _prefill_slots_on_host)
    return plans, selects


def _prefill_ctx(columns):
    """The router surface the KVP prefill top-k reads, for one forward."""
    backend = SimpleNamespace(
        cache_placement=lambda layer: _PLACEMENT,
        sparse_topk=SimpleNamespace(prefill=None, decode=None),
        prefill_index_columns=lambda: columns,
        history_prefill_plan=lambda: None,
    )
    pool = SimpleNamespace(
        get_index_k_buffer=lambda layer_id: torch.zeros(128, 132, dtype=torch.uint8),
        index_k_page_size=64,
        index_k_format="fp8_scaled",
    )
    return SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool, num_extends=1)


def _prefill_table(columns):
    return torch.arange(2, 2 + columns, dtype=torch.int32).unsqueeze(0)


def _first_prefill_layer(ctx, page_table, rows):
    """The forward's first indexer layer: one request continuing a cached
    prefix, chunk row ``j`` seeing ``_PREFIX + j + 1`` positions. Publishes
    its record, as ``forward_dsa_core`` does."""
    layer = _layer()
    layer.index_topk = _TOPK
    seq_len = _PREFIX + rows
    row_starts = torch.zeros(rows, dtype=torch.int32)
    row_ends = torch.arange(_PREFIX + 1, seq_len + 1, dtype=torch.int32)
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 1, 8, dtype=torch.bfloat16),
        key=torch.zeros(rows, 8, dtype=torch.bfloat16),
        weights=torch.zeros(rows, 1),
    )
    record = layer._compute_prefill_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        placement=_PLACEMENT,
        history=None,
        page_table=page_table,
        kv_workspace_slots=torch.arange(seq_len),
        row_starts=row_starts,
        row_ends=row_ends,
        candidate_lens_cpu=(row_ends - row_starts).long(),
        kv_seq_lens=row_ends - row_starts,
        max_seq_len=seq_len,
        num_prefill_tokens=rows,
        topk=_TOPK,
        dcp_index=None,
        row_requests=torch.zeros(rows, dtype=torch.int32),
    )
    ctx.attn_backend.sparse_topk.prefill = record
    return layer, output, record


def test_prefill_owned_width_pages_built_once_per_forward(owned_prefill):
    plans, selects = owned_prefill
    rows = 28
    ctx = _prefill_ctx(32)
    page_table = _prefill_table(64)
    layer, output, first = _first_prefill_layer(ctx, page_table, rows)
    # Later indexer layers of the forward take the cached prefill path.
    records = [first]
    for _ in range(2):
        record = layer._compute_prefill_topk_indices(output, ctx, rows)
        ctx.attn_backend.sparse_topk.prefill = record
        records.append(record)

    metadata = first.dcp_index
    assert plans == [(rows, 32)]
    assert metadata.columns == 32 and metadata.pages is not None
    assert all(record.dcp_index is metadata for record in records)
    for selected, requests, causal in selects:
        assert selected is metadata
        assert requests is metadata.query_requests
        assert causal is metadata.causal_lens
    torch.testing.assert_close(
        metadata.query_requests, torch.zeros(rows, dtype=torch.int32)
    )
    torch.testing.assert_close(
        metadata.causal_lens,
        torch.arange(_PREFIX + 1, _PREFIX + rows + 1, dtype=torch.int32),
    )
    assert metadata.page_table is page_table

    # A bound wider than the table clamps to its width; another forward's table replans.
    ctx = _prefill_ctx(96)
    _, _, record = _first_prefill_layer(ctx, _prefill_table(64), rows)
    assert record.dcp_index.columns == 64
    assert plans == [(rows, 32), (rows, 64)]


@pytest.mark.parametrize("columns,planned", [(2048, True), (2064, False)])
def test_prefill_owned_width_cache_respects_memory_cap(owned_prefill, columns, planned):
    plans, selects = owned_prefill
    rows = 16384
    # Pages and positions take 8 bytes per row and column, so this is the 256 MiB cap.
    assert rows * 2048 * 8 == 256 << 20
    ctx = _prefill_ctx(columns)
    _, _, record = _first_prefill_layer(ctx, _prefill_table(4096), rows)

    metadata = record.dcp_index
    # Past the cap the table and row geometry stay shared; each tile plans its pages.
    assert metadata.columns == columns
    assert (metadata.pages is not None) == planned
    assert plans == ([(rows, columns)] if planned else [])
    [(selected, _, _)] = selects
    assert selected is metadata


def test_prefill_keeps_the_table_width_without_owned_columns(owned_prefill):
    plans, selects = owned_prefill
    rows = 28
    ctx = _prefill_ctx(None)
    layer, output, first = _first_prefill_layer(ctx, _prefill_table(64), rows)
    second = layer._compute_prefill_topk_indices(output, ctx, rows)

    assert first.dcp_index is None and second.dcp_index is None
    assert not plans
    assert len(selects) == 2
    for selected, requests, causal in selects:
        assert selected.columns is None and selected.pages is None
        torch.testing.assert_close(requests, torch.zeros(rows, dtype=torch.int32))
        torch.testing.assert_close(
            causal, torch.arange(_PREFIX + 1, _PREFIX + rows + 1, dtype=torch.int32)
        )


# --- the DSA leaf's owned width ----------------------------------------------


def _kvp_leaf(rank, *, degree=4):
    """A GPU DSA leaf over KVP pages, as far as its extend metadata reads."""
    backend = object.__new__(dsa.DSABackend)
    backend.kernel_page_size = 64
    backend.index_topk = 2048
    backend.is_draft = False
    backend.kvp_group = tuple(range(degree))
    backend.kvp_rank = rank
    backend.kvp_block_granularity = 128
    backend.kvp_virtual_block_count = 1 + 64 * degree
    backend.query_shard_metadata = None
    backend._history_prefill = False
    backend.history_prefill = None
    backend._prefill_page_table = None
    backend._prefill_index_columns = None
    backend._dense_backend = SimpleNamespace(
        init_forward_metadata_without_prefix_loops=lambda *args, **kwargs: None,
        chunked_prefill_metadata=None,
    )
    return backend


def _owned_width_table():
    """Two requests of 128-token blocks (two 64-token pages each): 6400
    positions whose first 40 blocks are rank 0's and next 10 rank 1's, and a
    cold 300-position chunk on rank 2's blocks."""
    long = [1 + 4 * i for i in range(40)] + [2 + 4 * i for i in range(10)]
    cold = [3 + 4 * i for i in range(3)]
    table = torch.zeros((2, 104), dtype=torch.int32)
    for row, blocks in enumerate((long, cold)):
        pages = [2 * block + sub for block in blocks for sub in range(2)]
        table[row, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
    return table, [6000, 0], [400, 300]


def _init_extend(backend, table, prefix, extend, *, forward_mode, page_table_cpu):
    bs = len(prefix)
    lengths = torch.tensor([p + e for p, e in zip(prefix, extend)], dtype=torch.int32)
    backend.init_forward_metadata(
        bs,
        bs,
        lengths,
        table,
        forward_mode,
        extend_seq_lens=torch.tensor(extend, dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor(extend, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(prefix, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.tensor(prefix, dtype=torch.int32),
        extend_with_prefix=any(prefix),
        query_shard=None,
        page_table_cpu=page_table_cpu,
    )


@pytest.mark.parametrize("rank", range(4))
def test_owned_index_columns_follow_the_host_table(rank):
    table, prefix, extend = _owned_width_table()
    backend = _kvp_leaf(rank)
    _init_extend(
        backend,
        table,
        prefix,
        extend,
        forward_mode=ForwardMode.EXTEND,
        page_table_cpu=table,
    )
    # Rank 0 owns 80 pages of the long request: every rank tiles by that.
    assert backend.prefill_index_columns() == 80

    # A short forward still spans topk positions (32 pages of 64).
    _init_extend(
        backend,
        table[1:],
        [0],
        [300],
        forward_mode=ForwardMode.EXTEND,
        page_table_cpu=table[1:],
    )
    assert backend.prefill_index_columns() == 32

    # The width is per forward: an idle forward clears it.
    empty = torch.zeros((0, 104), dtype=torch.int32)
    _init_extend(
        backend, empty, [], [], forward_mode=ForwardMode.IDLE, page_table_cpu=None
    )
    assert backend.prefill_index_columns() is None


@pytest.mark.parametrize("case", ["no_host_table", "unsharded"])
def test_owned_index_columns_need_kvp_and_the_host_table(case):
    table, prefix, extend = _owned_width_table()
    backend = _kvp_leaf(0, degree=1 if case == "unsharded" else 4)
    _init_extend(
        backend,
        table,
        prefix,
        extend,
        forward_mode=ForwardMode.EXTEND,
        page_table_cpu=None if case == "no_host_table" else table,
    )
    assert backend.prefill_index_columns() is None


# --- KVP prefill over gathered histories --------------------------------------


def test_a_history_prefill_selects_each_group_over_its_gathered_pages(monkeypatch):
    """Over gathered histories (AMD) the KVP prefill top-k selects
    as an unsharded cache does, per request group over the index-K pages
    gathered for it, with the forward's rows unchanged and no KVP candidate
    merge or owned index. The record carries the selection as global slots
    through the plan's slot map."""
    monkeypatch.setattr(glm5, "prefill_topk_to_global_slots", _prefill_slots_on_host)
    # Requests of histories [6, 5, 5] continuing [2, 4, 0] cached rows with
    # chunks of [4, 1, 5]: the first two share a group.
    plan = dsa.HistoryPrefillPlan(
        groups=(
            dsa.HistoryPrefillGroup(
                requests=slice(0, 2),
                keys=slice(0, 11),
                query=slice(0, 5),
                rows=slice(0, 5),
                row_width=5,
                fetch_pages=torch.arange(6),
            ),
            dsa.HistoryPrefillGroup(
                requests=slice(2, 3),
                keys=slice(11, 16),
                query=slice(5, 10),
                rows=slice(5, 10),
                row_width=5,
                fetch_pages=torch.arange(3),
            ),
        ),
        rows_sharded=False,
        rows=torch.arange(10),
        slots=torch.tensor([*range(11), *range(5)]),
        page_table=torch.tensor(
            [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 0], [0, 1, 2, 3, 4, 0]],
            dtype=torch.int32,
        ),
        page_size=1,
    )
    planes = []

    def gather_pages(layer_id, pool, group):
        planes.append((layer_id, group))
        return torch.full((2 * group.send_pages, 132), len(planes), dtype=torch.uint8)

    backend = SimpleNamespace(
        cache_placement=lambda layer: _PLACEMENT,
        sparse_topk=SimpleNamespace(prefill=None, decode=None),
        history_prefill_plan=lambda: plan,
        gather_history_index_k_pages=gather_pages,
    )
    pool = SimpleNamespace(
        get_index_k_buffer=lambda layer_id: torch.zeros(128, 132, dtype=torch.uint8),
        index_k_page_size=64,
        index_k_format="fp8_scaled",
    )
    ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool, num_extends=3)
    calls = []
    layer = _layer()
    layer.index_topk = _TOPK

    def select_rows(**kw):
        calls.append(kw)
        rows = kw["q"].shape[0]
        selected = torch.full((rows, _TOPK), -1, dtype=torch.int16)
        selected[:, 0] = kw["row_ends"] - kw["row_starts"] - 1
        return selected, torch.ones(rows, dtype=torch.int32)

    layer._select_prefill_topk_rows = select_rows
    row_starts = torch.tensor([0, 0, 0, 0, 6] + [11] * 5, dtype=torch.int32)
    row_ends = torch.tensor([3, 4, 5, 6, 11, 12, 13, 14, 15, 16], dtype=torch.int32)
    row_requests = torch.tensor([0, 0, 0, 0, 1] + [2] * 5, dtype=torch.int32)
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(10, 1, 8, dtype=torch.bfloat16),
        key=torch.zeros(10, 8, dtype=torch.bfloat16),
        weights=torch.zeros(10, 1),
    )
    record = layer._compute_prefill_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        placement=_PLACEMENT,
        history=plan,
        page_table=torch.zeros((3, 4), dtype=torch.int32),
        kv_workspace_slots=plan.slots,
        row_starts=row_starts,
        row_ends=row_ends,
        candidate_lens_cpu=(row_ends - row_starts).long(),
        kv_seq_lens=row_ends - row_starts,
        max_seq_len=6,
        num_prefill_tokens=10,
        topk=_TOPK,
        dcp_index=None,
        row_requests=row_requests,
    )

    assert planes == [(3, plan.groups[0]), (3, plan.groups[1])]
    assert [call["q"].shape[0] for call in calls] == [5, 5]
    for call, group, plane_id in zip(calls, plan.groups, (1, 2)):
        rows = group.query
        assert torch.equal(call["kv_workspace_slots"], plan.slots[group.keys])
        assert torch.equal(call["row_starts"], row_starts[rows] - group.keys.start)
        assert torch.equal(call["row_ends"], row_ends[rows] - group.keys.start)
        assert torch.equal(
            call["candidate_lens_cpu"], (row_ends - row_starts).long()[rows]
        )
        assert int(call["index_k_cache"][0, 0]) == plane_id
    # The last visible position of each row, in the gathered pages of its group.
    assert record.topk_slots[:, 0].tolist() == [2, 3, 4, 5, 10, 0, 1, 2, 3, 4]
    assert (record.topk_slots[:, 1:] == -1).all()


@pytest.mark.parametrize("share", [slice(0, 4), slice(4, 7)])
@pytest.mark.parametrize("first_end", [14, 4])
def test_a_row_sharded_history_plan_projects_the_widest_share_on_every_rank(
    monkeypatch, share, first_end
):
    """With the rows split over the KVP group, 7 rows over two ranks give
    shares of 4 and 3: both ranks project 4 rows, so the projection GEMM has
    one shape across the tuning group, and each scores only its own rows on
    its own, with no TP row split or gather. A group no row of which has more
    than top-k candidates skips the projection on every rank."""
    monkeypatch.setattr(glm5, "prefill_topk_to_global_slots", _prefill_slots_on_host)
    plan = dsa.HistoryPrefillPlan(
        groups=(
            dsa.HistoryPrefillGroup(
                requests=slice(0, 1),
                keys=slice(0, 20),
                query=slice(0, 7),
                rows=share,
                row_width=4,
                fetch_pages=torch.arange(10),
            ),
        ),
        rows_sharded=True,
        rows=torch.arange(share.start, share.stop),
        slots=torch.arange(19, -1, -1),
        page_table=torch.arange(19, -1, -1, dtype=torch.int32).unsqueeze(0),
        page_size=1,
    )
    backend = SimpleNamespace(
        cache_placement=lambda layer: _PLACEMENT,
        sparse_topk=SimpleNamespace(prefill=None, decode=None),
        history_prefill_plan=lambda: plan,
        gather_history_index_k_pages=lambda layer_id, pool, group: torch.zeros(
            (20, 132), dtype=torch.uint8
        ),
    )
    pool = SimpleNamespace(
        get_index_k_buffer=lambda layer_id: torch.zeros(128, 132, dtype=torch.uint8),
        index_k_page_size=64,
        index_k_format="fp8_scaled",
    )
    ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool, num_extends=1)
    layer = _layer()
    layer.index_topk = _TOPK
    layer.mapping = SimpleNamespace(attn=SimpleNamespace(tp_size=2, tp_rank=0))
    projected, scored = [], []

    def project(rows):
        projected.append(rows.shape[0])
        return rows

    def score(**kw):
        scored.append(kw["query"])
        lens = kw["row_ends"].clamp_max(_TOPK)
        offsets = torch.arange(_TOPK, dtype=torch.int32)
        return torch.where(offsets < lens[:, None], offsets, -1), lens

    def gather(*args):
        raise AssertionError("a row share is selected on its rank alone")

    layer._score_prefill_topk_rows = score
    layer._gather_prefill_topk_rows = gather
    q = torch.arange(7 * 8, dtype=torch.bfloat16).view(7, 1, 8)
    row_ends = torch.arange(first_end, first_end + 7, dtype=torch.int32)
    output = glm5.GlmDsaIndexerOutput(
        query=q,
        key=torch.zeros(7, 8, dtype=torch.bfloat16),
        weights=torch.zeros(7, 1),
        query_proj=project,
    )
    record = layer._compute_prefill_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        placement=_PLACEMENT,
        history=plan,
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        kv_workspace_slots=plan.slots,
        row_starts=torch.zeros(7, dtype=torch.int32),
        row_ends=row_ends,
        candidate_lens_cpu=row_ends.long(),
        kv_seq_lens=row_ends,
        max_seq_len=20,
        num_prefill_tokens=7,
        topk=_TOPK,
        dcp_index=None,
        row_requests=torch.zeros(7, dtype=torch.int32),
    )

    expected_lens = row_ends[share].clamp_max(_TOPK)
    assert torch.equal(record.topk_lens, expected_lens)
    valid = torch.arange(_TOPK) < expected_lens[:, None]
    assert torch.equal(record.topk_slots, torch.where(valid, plan.slots[:_TOPK], -1))
    if first_end + 6 <= _TOPK:
        assert projected == [] and scored == []
        return
    assert projected == [4]
    (query,) = scored
    assert torch.equal(query, q[share])
