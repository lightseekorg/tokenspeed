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
verify widths and other row counts rebuild. The decode top-k scores in one
tile.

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

    def select(q, weights, index_k_cache, page_table, requests, causal, **kw):
        metadata = kw["metadata"]
        assert requests is metadata.query_requests
        assert causal is metadata.causal_lens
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


def _layer():
    layer = object.__new__(glm5.GlmDsaSparseAttentionMixin)
    layer.indexer_logits_dtype = torch.float32
    layer.attn_mqa = SimpleNamespace(layer_id=3)
    layer.indexer = SimpleNamespace(weights_softmax_scale=0.25)
    layer._decode_topk_indices_buffer = None
    layer._decode_topk_lens_buffer = None
    layer._retired_decode_workspaces = []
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


def _decode_layer(layer, ctx, page_table, seq_lens, q_len):
    """One indexer layer: compute the decode top-k and publish it, as
    ``forward_dsa_core`` does."""
    rows = seq_lens.numel() * q_len
    query = torch.zeros(rows, 4, 128, dtype=torch.bfloat16)
    output = SimpleNamespace(
        query_rows=lambda start, end: query[start:end],
        weights=torch.zeros(rows, 4),
        quantized_query=None,
        scaled_query=None,
        mla_prologue=None,
    )
    record = layer._compute_decode_topk_indices_portable(
        indexer_output=output,
        ctx=ctx,
        seq_lens=seq_lens,
        page_table=page_table,
        q_len_per_req=q_len,
        decode_start=0,
        num_tokens=rows,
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


def test_unsharded_decode_keeps_no_dcp_record(monkeypatch):
    seq_lens, page_table, q_len = _batch(requests=1, q_len=1)
    ctx = _ctx(seq_lens, q_len, placement=None)
    calls = []

    def decode_topk(q, weights, seq_lens, page_table, **kw):
        calls.append(kw["q_len_per_req"])
        return kw["out"], kw["lens_out"]

    monkeypatch.setattr(glm5, "dsa_decode_topk", decode_topk)
    monkeypatch.setattr(
        glm5, "build_dcp_index_metadata", lambda *a, **kw: pytest.fail("built")
    )
    layer = _layer()
    layer._scorer_index_query = lambda q, cache: (q, None)
    ctx.attn_backend.forward_decode_metadata._dsa_plan = None
    monkeypatch.setitem(glm5.global_server_args_dict, "dsa_slot_order", "selection")
    record = _decode_layer(layer, ctx, page_table, seq_lens, q_len)

    assert calls == [q_len]
    assert record.dcp_index is None and record.dcp_source is None


# --- KVP decode: each rank's share as its local slots -------------------------


def test_an_owned_decode_topk_refuses_readers_of_another_placement():
    record = glm5.GlmDsaDecodeTopK(
        topk_indices=torch.arange(8, dtype=torch.int32).view(4, 2),
        topk_lens=torch.arange(4, dtype=torch.int32),
        owned_placement=_PLACEMENT,
    )
    for other in (None, replace(_PLACEMENT, rank=1)):
        with pytest.raises(RuntimeError, match="another placement"):
            glm5.GlmDsaSparseAttentionMixin._slice_decode_topk(
                record, 1, 3, owned_placement=other
            )


# --- KVP prefill: owned-width index metadata ----------------------------------


def _workspace_slots_on_host(
    *,
    workspace_indices,
    kv_workspace_slots,
    page_table=None,
    page_size=0,
    row_starts=None,
    row_requests=None,
):
    """``workspace_topk_to_global_slots``' contract for these host tensors (its
    kernel needs a GPU): global slots of the selected workspace rows, ``-1``
    where empty; int16 indices are unsigned, ``-1`` (0xFFFF) empty. The slot
    map holds the same mapping as the page table the kernel may read instead."""
    del page_table, page_size, row_starts, row_requests
    indices = workspace_indices.to(torch.int32)
    if workspace_indices.dtype == torch.int16:
        indices = indices & 0xFFFF
        empty = indices == 0xFFFF
    else:
        empty = indices < 0
    slots = kv_workspace_slots[torch.where(empty, 0, indices).long()]
    return torch.where(empty, -1, slots).to(torch.int32)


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

    def select(q, weights, index_k_cache, page_table, requests, causal, **kw):
        selects.append((kw["metadata"], requests, causal))
        rows = q.shape[0]
        return (
            torch.zeros((rows, _TOPK), dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
        )

    monkeypatch.setattr(
        indexer, "dsa_index_candidates_accepts_pages", lambda *a, **kw: True
    )
    monkeypatch.setattr(indexer, "plan_dsa_index_candidates", plan)
    monkeypatch.setattr(glm5, "select_dsa_topk", select)
    monkeypatch.setattr(
        glm5, "workspace_topk_to_global_slots", _workspace_slots_on_host
    )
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
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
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
        row_requests=None,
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
    _, _, record = _first_prefill_layer(ctx, _prefill_table(64), rows)

    assert record.dcp_index is None and not plans
    [(selected, requests, causal)] = selects
    assert selected is None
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
        init_forward_metadata=lambda *args, **kwargs: None,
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


@pytest.mark.parametrize("joined", [False, True])
def test_a_history_prefill_selects_each_group_over_its_gathered_pages(
    monkeypatch, joined
):
    """Over gathered histories (AMD) the KVP prefill top-k selects
    as an unsharded cache does, per index group over the index-K pages
    gathered for it -- each request group's own, or (``joined``) one gather
    of both groups' pages, selected in one call that takes each request
    group's rows as a row group -- through the plan's index slot map, with
    the forward's rows unchanged and no KVP candidate merge or owned index.
    Each call gets the rows at which another request's rows begin among its
    own. The record carries the selection as global slots through the plan's
    (latent) slot map."""
    monkeypatch.setattr(
        glm5, "workspace_topk_to_global_slots", _workspace_slots_on_host
    )
    # Requests of histories [6, 5, 5] continuing [2, 4, 0] cached rows with
    # chunks of [4, 1, 5]: the first two share a group.
    groups = (
        SimpleNamespace(
            requests=slice(0, 2), query=slice(0, 5), rows=slice(0, 5), row_width=5
        ),
        SimpleNamespace(
            requests=slice(2, 3), query=slice(5, 10), rows=slice(5, 10), row_width=5
        ),
    )
    slots = torch.tensor([*range(11), *range(5)])
    plan = SimpleNamespace(
        groups=groups,
        rows_sharded=False,
        rows=torch.arange(10),
        slots=slots,
        page_table=torch.tensor(
            [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 0], [0, 1, 2, 3, 4, 0]],
            dtype=torch.int32,
        ),
        page_size=1,
        index_groups=(
            (
                SimpleNamespace(
                    requests=slice(0, 3),
                    query=slice(0, 10),
                    rows=slice(0, 10),
                    row_width=10,
                ),
            )
            if joined
            else groups
        ),
        index_slots=torch.arange(16) if joined else slots,
    )
    planes = []

    def gather_pages(layer_id, pool, group):
        planes.append((layer_id, group))
        return torch.full((12, 132), len(planes), dtype=torch.uint8)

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
    layer.prefill_topk_tp_split = True
    layer.mapping = SimpleNamespace(attn=SimpleNamespace(tp_size=4, tp_rank=1))

    def select_rows(**kw):
        calls.append(kw)
        rows = kw["q"].shape[0]
        selected = torch.full((rows, _TOPK), -1, dtype=torch.int16)
        selected[:, 0] = kw["row_starts"].to(torch.int16)
        return selected, torch.full((rows,), 2, dtype=torch.int32)

    layer._select_prefill_topk_rows = select_rows
    row_starts = torch.tensor([0, 0, 0, 0, 6] + [11] * 5, dtype=torch.int32)
    row_ends = torch.tensor([3, 4, 5, 6, 11, 12, 13, 14, 15, 16], dtype=torch.int32)
    row_requests = torch.tensor([0, 0, 0, 0, 1] + [2] * 5, dtype=torch.int32)
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(10, 1, 8, dtype=torch.bfloat16),
        key=torch.zeros(10, 8, dtype=torch.bfloat16),
        weights=torch.zeros(10, 1),
    )
    args = dict(
        indexer_output=output,
        ctx=ctx,
        seq_lens=torch.tensor([6, 5, 5], dtype=torch.int32),
        page_table=torch.zeros((3, 4), dtype=torch.int32),
        kv_workspace_slots=torch.arange(16),
        row_starts=row_starts,
        row_ends=row_ends,
        candidate_lens_cpu=(row_ends - row_starts).long(),
        kv_seq_lens=row_ends - row_starts,
        max_seq_len=6,
        num_prefill_tokens=10,
        topk=_TOPK,
        dcp_index=None,
        row_requests=row_requests,
        request_first_rows=(4, 5),
    )
    record = layer._compute_prefill_topk_indices_portable(**args)

    assert planes == [(3, group) for group in plan.index_groups]
    assert [call["q"].shape[0] for call in calls] == ([10] if joined else [5, 5])
    assert [call["request_first_rows"] for call in calls] == (
        [(4, 5)] if joined else [(4,), None]
    )
    assert record.request_first_rows == (4, 5)
    for call, group, plane_id in zip(calls, plan.index_groups, (1, 2)):
        rows = group.query
        assert call["kv_workspace_slots"] is plan.index_slots
        assert torch.equal(call["row_starts"], row_starts[rows])
        assert torch.equal(call["row_ends"], row_ends[rows])
        assert torch.equal(
            call["candidate_lens_cpu"], (row_ends - row_starts).long()[rows]
        )
        assert int(call["index_k_cache"][0, 0]) == plane_id
    # A joined call selects each request group's rows as the group's own
    # call would: here every candidate, the ten rows in one run.
    if joined:
        [call] = calls
        assert call["row_groups"].runs == (("every", slice(0, 10)),)
        assert call["row_groups"].mine is None
    else:
        assert [call["row_groups"] for call in calls] == [None, None]
    assert record.history_row_groups == (
        plan,
        tuple(call["row_groups"] for call in calls),
    )
    # A later layer of the forward reuses them; another forward's plan replans.
    first = [call["row_groups"] for call in calls]
    calls.clear()
    layer._compute_prefill_topk_indices_portable(
        **args, history_row_groups=record.history_row_groups
    )
    assert all(a is b for a, b in zip(first, (c["row_groups"] for c in calls)))
    if joined:
        calls.clear()
        layer._compute_prefill_topk_indices_portable(
            **args, history_row_groups=(SimpleNamespace(), record.history_row_groups[1])
        )
        assert calls[0]["row_groups"] is not first[0]
    # The groups' selections in row order, over the plan's slot map.
    assert record.workspace_indices[:, 0].tolist() == row_starts.tolist()
    assert record.kv_workspace_slots is plan.slots and record.dcp_index is None
    # The slot conversion reads the gathered pages' table, not the chunk's.
    assert record.slot_page_table is plan.page_table and record.slot_page_size == 1
    assert record.row_requests is row_requests
    assert record.topk_slots[:, 0].tolist() == plan.slots[row_starts.long()].tolist()
    assert (record.topk_slots[:, 1:] == -1).all()


@pytest.mark.parametrize("planned_bounds", [False, True])
@pytest.mark.parametrize("first_rows", [None, (200, 400, 450, 500, 550, 700)])
def test_row_groups_select_each_group_as_its_own_call(
    monkeypatch, first_rows, planned_bounds
):
    """``_select_prefill_topk_rows`` with ``row_groups`` selects every row as
    one call per group would, in fewer launches: a group with more than
    ``topk`` candidates and at least 384 rows is shared out over TP (rank k
    its 16-row-aligned share), a smaller one is selected whole by every
    rank, and one without more than ``topk`` candidates takes every
    candidate; every rank selects its shares of all shared groups at once
    and all-gathers them once. Four TP ranks in one process: a first pass
    records each rank's local rows, which the second pass's all-gather
    returns. Each call gets the rows at which another request's rows begin
    among its own (``first_rows``, given): every share after a rank's first,
    and the requests' first rows inside its rows. A plan given the rows'
    bounds (``planned_bounds``) hands the shared rows' bounds and lengths it
    gathered once, and the every-candidate runs it selected once, to every
    call instead."""
    topk, tp = 8, 4
    # Shared (400 rows), whole (100), every candidate (50), shared (384).
    bounds = [0, 400, 500, 550, 934]
    row_groups = [slice(a, b) for a, b in zip(bounds, bounds[1:])]
    rows = bounds[-1]
    lens = 20 + torch.arange(rows, dtype=torch.int64) % 7
    lens[500:550] = 5
    row_starts = torch.arange(rows, dtype=torch.int32) * 100
    row_ends = row_starts + lens.to(torch.int32)
    calls = []

    def prefill_topk(query, weights, slots, starts, ends, *, topk, **kw):
        calls.append((starts.numel(), kw["request_first_rows"]))
        out, lens_out = kw["out"], kw["lens_out"]
        if out is None:
            out = torch.empty((starts.numel(), topk), dtype=torch.int32)
            lens_out = torch.empty((starts.numel(),), dtype=torch.int32)
        out.fill_(-1)
        out[:, 0] = starts
        out[:, 1] = kw["candidate_lens_cpu"].to(torch.int32)
        lens_out.copy_(ends - starts)
        return out, lens_out

    monkeypatch.setattr(glm5, "dsa_prefill_topk", prefill_topk)

    def select(rank, gathered=None):
        layer = _layer()
        layer.prefill_topk_tp_split = True
        layer.mapping = SimpleNamespace(attn=SimpleNamespace(tp_size=tp, tp_rank=rank))
        bounds = (
            dict(row_starts=row_starts, row_ends=row_ends) if planned_bounds else {}
        )
        groups = layer._plan_prefill_topk_row_groups(
            row_groups,
            lens,
            topk,
            torch.device("cpu"),
            request_first_rows=first_rows,
            **bounds,
        )
        if planned_bounds:
            assert torch.equal(groups.mine_starts, row_starts[groups.mine])
            assert torch.equal(groups.mine_ends, row_ends[groups.mine])
            assert torch.equal(groups.mine_lens_cpu, lens[groups.mine])
            [(every, every_lens)] = groups.every
            assert torch.equal(every_lens, lens[500:550].to(torch.int32))
        else:
            assert groups.mine_starts is None and groups.mine_lens_cpu is None
            assert groups.every is None
        assert groups.runs == (
            ("shared", slice(0, 400)),
            ("whole", slice(400, 500)),
            ("every", slice(500, 550)),
            ("shared", slice(550, 934)),
        )
        assert groups.per_rank == 112 + 96
        layer._scorer_index_query = lambda q, cache: (q, None)
        sent = []

        def gather(local, local_lens, gather_dtype):
            sent.append((local.to(gather_dtype), local_lens))
            if gathered is not None:
                return gathered
            return (
                torch.zeros((tp * local.shape[0], topk), dtype=gather_dtype),
                torch.zeros((tp * local.shape[0],), dtype=torch.int32),
            )

        layer._gather_prefill_topk_rows = gather
        selected = layer._select_prefill_topk_rows(
            q=torch.zeros(rows, 2, 4),
            weights=torch.zeros(rows, 2),
            kv_workspace_slots=torch.arange(0x10000),
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=lens,
            index_k_cache=torch.zeros(1),
            page_size=64,
            max_logits_bytes=1 << 20,
            topk=topk,
            row_groups=groups,
            request_first_rows=first_rows,
        )
        return selected, sent

    locals_ = []
    for rank in range(tp):
        _, sent = select(rank)
        [local] = sent
        locals_.append(local)
    gathered = (
        torch.cat([local for local, _ in locals_]),
        torch.cat([local_lens for _, local_lens in locals_]),
    )
    calls.clear()
    expected = torch.full((rows, topk), -1, dtype=torch.int32)
    expected[:, 0] = row_starts
    expected[:, 1] = lens.to(torch.int32)
    expected[500:550] = torch.where(
        torch.arange(topk) < 5, row_starts[500:550, None] + torch.arange(topk), -1
    )
    for rank in range(tp):
        (indices, selected_lens), _ = select(rank, gathered)
        assert torch.equal(indices.to(torch.int32), expected)
        assert torch.equal(selected_lens, row_ends - row_starts)
    # Per rank: its shares of both shared groups (112 + 96 rows, the last
    # rank's 64 + 96) in one call, then the whole group, whose request
    # begins at its row 50.
    assert [rows for rows, _ in calls] == [208, 100, 208, 100, 208, 100, 160, 100]
    hints = [hint for _, hint in calls]
    if first_rows is None:
        assert hints == [None] * 8
    else:
        # Rank 1's shares: rows 112-223 (a request from 200) and 646-741 (one
        # from 700).
        assert hints[1::2] == [(50,)] * 4
        assert hints[::2] == [(112,), (88, 112, 166), (112,), (64,)]


@pytest.mark.parametrize(
    ("prefixes", "first_rows"),
    [([0, 0, 0], None), ([0, 5, 0], (3, 7))],
)
def test_the_first_layer_records_where_requests_begin(
    monkeypatch, prefixes, first_rows
):
    """The forward's first indexer layer finds the rows at which another
    request's rows begin once, and only where a request after the first
    reads a history, the case a scorer tile over two requests' rows walks
    both ranges (first turns: None);
    later layers take them from its record."""
    extends = [3, 4, 2][: len(prefixes)]
    rows = sum(extends)
    hints = []

    def score(**kw):
        hints.append(kw["request_first_rows"])
        return glm5.GlmDsaPrefillTopK(
            workspace_indices=torch.zeros((rows, 1), dtype=torch.int32),
            topk_lens=torch.zeros(rows, dtype=torch.int32),
            page_table=kw["page_table"],
            seq_lens=kw["seq_lens"],
            kv_seq_lens=kw["kv_seq_lens"],
            max_seq_len=kw["max_seq_len"],
            kv_workspace_slots=kw["kv_workspace_slots"],
            topk_slots=torch.zeros((rows, 1), dtype=torch.int32),
            row_starts=kw["row_starts"],
            row_ends=kw["row_ends"],
            candidate_lens_cpu=kw["candidate_lens_cpu"],
            request_first_rows=kw["request_first_rows"],
        )

    monkeypatch.setattr(
        glm5,
        "build_prefill_kv_workspace_slots",
        lambda **kw: torch.arange(kw["num_tokens"]),
    )
    layer = _layer()
    layer.index_topk = _TOPK
    layer._compute_prefill_topk_indices_portable = score
    backend = SimpleNamespace(
        sparse_topk=SimpleNamespace(prefill=None),
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=prefixes,
            extend_seq_lens_cpu=extends,
            page_table=torch.zeros((len(prefixes), 4), dtype=torch.int32),
        ),
        cache_placement=lambda layer: None,
    )
    ctx = SimpleNamespace(
        attn_backend=backend,
        token_to_kv_pool=SimpleNamespace(index_k_page_size=64),
        num_extends=len(prefixes),
    )
    output = glm5.GlmDsaIndexerOutput(
        query=torch.zeros(rows, 1, 8, dtype=torch.bfloat16),
        key=torch.zeros(rows, 8, dtype=torch.bfloat16),
        weights=torch.zeros(rows, 1),
    )
    backend.sparse_topk.prefill = layer._compute_prefill_topk_indices(output, ctx, rows)
    # A KV-placed cache scores every layer, from the record's first rows.
    backend.cache_placement = lambda layer: object()
    layer._compute_prefill_topk_indices(output, ctx, rows)
    assert hints == [first_rows, first_rows]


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
    monkeypatch.setattr(
        glm5, "workspace_topk_to_global_slots", _workspace_slots_on_host
    )
    groups = (SimpleNamespace(query=slice(0, 7), rows=share, row_width=4),)
    slots = torch.arange(20)
    plan = SimpleNamespace(
        groups=groups,
        rows_sharded=True,
        rows=torch.arange(share.start, share.stop),
        slots=slots,
        page_table=torch.arange(20, dtype=torch.int32).unsqueeze(0),
        page_size=1,
        # A row-sharded plan joins no request groups.
        index_groups=groups,
        index_slots=slots,
        kv_groups=groups,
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
        rows = kw["query"].shape[0]
        return torch.zeros((rows, _TOPK), dtype=torch.int32), kw["row_ends"].clone()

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
        seq_lens=torch.tensor([20], dtype=torch.int32),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        kv_workspace_slots=torch.arange(20),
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

    assert record.workspace_indices.shape[0] == share.stop - share.start
    if first_end + 6 <= _TOPK:
        assert projected == [] and scored == []
        return
    assert projected == [4]
    (query,) = scored
    assert torch.equal(query, q[share])
