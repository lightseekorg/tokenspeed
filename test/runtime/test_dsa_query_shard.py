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

"""The GPU DSA leaf's sharded extend arm, with fakes on CPU.

Covers the per-forward plan (request groups against the gather workspace,
this rank's query slice of each group, the gather split), the gathered-buffer
attention call shape (``return_lse=False``, group-relative top-k rows, every
group's gather run even without local rows), the index-K history gather in
either plane format (FP8 bytes with scales, bf16 keys), the dense delegate's
view of the forward, the decode arm's head-replicated combine, and the
workspace reservation agreeing with the recipe's plan in either format.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from test.runtime.dsa_index_k_test_utils import (
    expected_index_k_rows,
    index_k_pool,
    write_index_k_plane,
)
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.paged import dsa
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    INDEX_K_FORMATS,
    DSAConfig,
    dsa_history_gather_workspace_bytes,
    dsa_index_k_row_bytes,
    index_k_row_bytes,
)
from tokenspeed.runtime.layers.attention.dcp import cache as history_cache
from tokenspeed.runtime.layers.attention.dcp.comm import ValueProjection
from tokenspeed.runtime.layers.attention.kv_cache.dsa import split_index_k_rows
from tokenspeed.runtime.layers.attention.kv_cache.mla import MLATokenToKVPool
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")


PAGE = 2
KV_DIM = 8
INDEX_HEAD_DIM = 128
WORLD = 4
# Three requests: prefix + chunk rows. The chunk rows (extend lengths) make a
# 10-row span sharded [3, 2, 2, 3] over four ranks.
EXTEND = [4, 1, 5]
PREFIX = [2, 4, 0]
HISTORY = [p + e for p, e in zip(PREFIX, EXTEND)]  # [6, 5, 5]
# The formats query context parallelism hands the top-k as workspace rows;
# no top-k leaf takes mxfp4 rows.
ROW_INDEX_K_FORMATS = ("fp8_scaled", "bf16")


def _attn_config(index_k_format: str, *, qcp: bool, context_len: int) -> AttnConfig:
    spec = DSAConfig(
        backend_name="dsa",
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=KV_DIM,
        attn_tp_size=WORLD,
        kv_lora_rank=KV_DIM - 2,
        qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        kv_cache_dim=KV_DIM,
        index_topk=4,
        index_head_dim=INDEX_HEAD_DIM,
        index_n_heads=2,
        index_k_format=index_k_format,
        indexer_logits_dtype=torch.float32,
    )
    return AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        qcp_size=WORLD if qcp else 1,
        qcp_group=tuple(range(WORLD)) if qcp else (0,),
        kvp_size=WORLD,
        kvp_group=tuple(range(WORLD)),
        context_len=context_len,
        max_bs=4,
        max_resident_requests=4,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kernel_page_size=PAGE,
        components=(spec,),
    )


def _backend(
    rank: int,
    *,
    workspace_rows: int,
    index_k_format: str,
    qcp: bool = True,
) -> dsa.DSABackend:
    backend = object.__new__(dsa.DSABackend)
    backend.kernel_page_size = PAGE
    backend.kernel_solution = None
    backend.prefill_kernel_plan = None
    backend.decode_kernel_plan = None
    backend.slot_order = "selection"
    backend.data_type = torch.bfloat16
    backend.q_data_type = torch.bfloat16
    backend.kv_lora_rank = KV_DIM - 2
    backend.qk_nope_head_dim = 4
    backend.qk_rope_head_dim = 2
    backend.kv_row_elements = KV_DIM
    backend.index_head_dim = INDEX_HEAD_DIM
    backend.index_k_format = index_k_format
    backend.indexer_logits_dtype = torch.float32
    backend.index_topk = 4
    backend.max_context_len = 64
    # Two heads in the model, one per attention-TP slice: a query of two
    # heads carries every head, of one head the slice.
    backend.num_attention_heads = 2
    backend.num_local_heads = 1
    backend.device = "cpu"
    backend.is_draft = False
    backend.spec_num_tokens = 1
    backend.step_counter = None
    backend.kpool_runtime = None
    backend.kvp_group = (rank,)
    backend.kvp_rank = 0
    backend.kvp_block_granularity = None
    backend.kvp_virtual_block_count = None
    backend.qcp_group = tuple(range(WORLD)) if qcp else (0,)
    backend.qcp_rank = rank if qcp else 0
    backend._row_shard_prefill = False
    backend.query_shard_metadata = None
    backend._history_prefill = False
    backend.history_prefill = None
    backend._prefill_page_table = None
    backend._history_workspace = None
    backend._dense_backend = SimpleNamespace(
        preallocate_prefill_workspace=lambda pool_options=None: 0,
        init_forward_metadata_without_prefix_loops=lambda *args, **kwargs: None,
        chunked_prefill_metadata=None,
        forward_decode_metadata=None,
    )
    if workspace_rows:
        backend.preallocate_history_gather_workspace(workspace_rows)
    return backend


def _page_table() -> torch.Tensor:
    """Kernel pages per request (page 0 is the hole); history lengths [6, 5, 5]."""
    return torch.tensor([[1, 2, 3, 0], [4, 5, 6, 0], [7, 8, 9, 0]], dtype=torch.int32)


def _plan(rank: int, extend: tuple[int, ...] = tuple(EXTEND)) -> QueryShardPlan:
    return QueryShardPlan.from_forward(
        total_tokens=sum(extend),
        input_lengths=extend,
        size=WORLD,
        rank=rank,
        device="cpu",
    )


def _init(
    backend: dsa.DSABackend,
    plan: QueryShardPlan,
    extend: tuple[int, ...] = tuple(EXTEND),
) -> None:
    table = _page_table()
    backend.init_forward_metadata(
        3,
        3,
        torch.tensor([p + e for p, e in zip(PREFIX, extend)], dtype=torch.int32),
        table,
        ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(extend, dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor(extend, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(PREFIX, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.tensor(PREFIX, dtype=torch.int32),
        extend_with_prefix=True,
        query_shard=plan,
        page_table_cpu=table,
    )


@pytest.mark.parametrize("rank", range(WORLD))
def test_the_plan_groups_requests_and_slices_this_ranks_queries(rank):
    backend = _backend(
        rank, workspace_rows=11, index_k_format="fp8_scaled"
    )  # two groups: balance 6 + 5, 5 into 6, 5 + 5
    plan = _plan(rank)
    delegate_calls = []
    backend._dense_backend.init_forward_metadata_without_prefix_loops = (
        lambda *a, **kw: delegate_calls.append(kw)
    )
    _init(backend, plan)
    # The dense delegate sees the whole span and no shard.
    assert delegate_calls and delegate_calls[0]["query_shard"] is None
    assert delegate_calls[0]["page_table_cpu"] is None
    meta = backend.require_query_shard_metadata()
    assert meta.plan is plan
    assert [g.requests for g in meta.groups] == [slice(0, 1), slice(1, 3)]
    assert [g.rows for g in meta.groups] == [6, 10]
    assert [g.row_base for g in meta.groups] == [0, 6]
    # Balanced history groups contain span rows 0-3 and 4-9; each rank's
    # zigzag rows remain ascending within their request groups.
    local = plan.local_row_ids.tolist()
    for group, (lo, hi) in zip(meta.groups, ((0, 4), (4, 10))):
        expected = slice(sum(r < lo for r in local), sum(r < hi for r in local))
        assert group.local_query == expected
    # One owner (no KVP): the gather is local and holds every history row.
    for group in meta.groups:
        assert group.gather.group == (0,)
        assert group.gather.owned_rows_per_rank == (group.rows,)
        assert group.gather.virtual_slots.numel() == group.rows


@pytest.mark.parametrize(
    "lengths,cap,expected",
    [
        ([], 11, 11),
        ([], 0, 0),
        ([0, 0], 0, 0),
        ([0, 0], 11, 0),
        ([0, 6, 5, 5], 11, 10),
        ([6, 0, 5, 5, 0], 11, 10),
        ([5], 11, 5),
        ([5, 6], 11, 11),
        ([11, 11], 11, 11),
        ([3] * 5, 8, 6),
        ([10, 1, 1, 1], 11, 10),
        ([200000] * 8, 1048576, 800000),
    ],
)
def test_balanced_group_bound(lengths, cap, expected):
    assert dsa.balanced_group_rows(lengths, cap) == expected


@pytest.mark.parametrize(
    "lengths,cap,error,match",
    [
        ([], -1, ValueError, "capacity must be nonnegative"),
        ([-1], 11, ValueError, "length must be nonnegative"),
        ([6, -1, 5], 11, ValueError, "length must be nonnegative"),
        ([12], 11, RuntimeError, "exceeds"),
        ([0, 12], 11, RuntimeError, "exceeds"),
        ([1], 0, RuntimeError, "exceeds"),
    ],
)
def test_balanced_group_bound_rejects_invalid_lengths(lengths, cap, error, match):
    with pytest.raises(error, match=match):
        dsa.balanced_group_rows(lengths, cap)


def test_balanced_group_bound_matches_all_contiguous_partitions():
    # Independent oracle: enumerate every cut pattern, minimizing first the
    # group count allowed by cap and then the largest group's row count.
    for size in range(1, 6):
        for lengths in product(range(3), repeat=size):
            partitions = []
            for cuts in product((False, True), repeat=size - 1):
                sums = [lengths[0]]
                for cut, length in zip(cuts, lengths[1:]):
                    if cut:
                        sums.append(length)
                    else:
                        sums[-1] += length
                partitions.append((len(sums), max(sums)))
            for cap in range(max(lengths), sum(lengths) + 2):
                expected_count, expected_bound = min(
                    (count, bound) for count, bound in partitions if bound <= cap
                )
                bound = dsa.balanced_group_rows(list(lengths), cap)
                assert bound == expected_bound
                # Build groups by consuming requests, including leading zeros.
                remaining = list(lengths)
                groups = []
                while remaining:
                    rows = remaining.pop(0)
                    while remaining and rows + remaining[0] <= bound:
                        rows += remaining.pop(0)
                    groups.append(rows)
                assert len(groups) == expected_count
                assert sum(groups) == sum(lengths)
                assert max(groups) <= cap


def test_a_history_over_the_workspace_is_refused_and_an_unsharded_init_clears():
    backend = _backend(
        0, workspace_rows=3, index_k_format="fp8_scaled"
    )  # four rows once padded to pages
    with pytest.raises(RuntimeError, match="exceeds"):
        _init(backend, _plan(0))
    backend = _backend(0, workspace_rows=11, index_k_format="fp8_scaled")
    _init(backend, _plan(0))
    assert backend.query_shard_metadata is not None
    backend.init_forward_metadata(
        3,
        3,
        torch.tensor(HISTORY, dtype=torch.int32),
        _page_table(),
        ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(EXTEND, dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor(EXTEND, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(PREFIX, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.tensor(PREFIX, dtype=torch.int32),
        extend_with_prefix=True,
        query_shard=None,
        page_table_cpu=None,
    )
    assert backend.query_shard_metadata is None
    with pytest.raises(RuntimeError, match="not a sharded"):
        backend.require_query_shard_metadata()


def test_a_sharded_init_needs_the_host_table_and_the_workspace():
    backend = _backend(0, workspace_rows=11, index_k_format="fp8_scaled")
    with pytest.raises(RuntimeError, match="host page table"):
        backend.init_forward_metadata(
            3,
            3,
            torch.tensor(HISTORY, dtype=torch.int32),
            _page_table(),
            ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor(EXTEND, dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor(EXTEND, dtype=torch.int32),
            extend_prefix_lens=torch.tensor(PREFIX, dtype=torch.int32),
            extend_prefix_lens_cpu=torch.tensor(PREFIX, dtype=torch.int32),
            extend_with_prefix=True,
            query_shard=_plan(0),
            page_table_cpu=None,
        )
    backend = _backend(0, workspace_rows=0, index_k_format="fp8_scaled")
    with pytest.raises(RuntimeError, match="workspace"):
        _init(backend, _plan(0))


@pytest.mark.parametrize("rank", range(WORLD))
@pytest.mark.parametrize("slot_order", ["selection", "sorted"])
@pytest.mark.parametrize("tail_slot", [-1, 1_000_000])
def test_the_sharded_arm_attends_gathered_groups_with_full_heads(
    monkeypatch, rank, slot_order, tail_slot
):
    backend = _backend(rank, workspace_rows=11, index_k_format="fp8_scaled")
    backend.slot_order = slot_order
    plan = _plan(rank)
    _init(backend, plan)
    meta = backend.require_query_shard_metadata()

    # The pool: a flat latent plane whose row v is v (position-identifying).
    plane = torch.arange(40, dtype=torch.float32).unsqueeze(1).expand(40, KV_DIM)
    plane = plane.to(torch.bfloat16).unsqueeze(1).contiguous()  # [slots, 1, dim]
    pool = SimpleNamespace(quant_method=None, get_key_buffer=lambda layer_id: plane)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        head_dim=KV_DIM,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        logit_cap=0.0,
    )
    local_rows = plan.local_rows
    q = torch.randn(local_rows, 2 * KV_DIM, dtype=torch.bfloat16)
    # Workspace rows: history rows numbered request-major over all requests;
    # each row selects several positions, including a repeat and an invalid tail.
    topk = torch.full((local_rows, 4), tail_slot, dtype=torch.int32)
    for group in meta.groups:
        for j in range(group.local_query.start, group.local_query.stop):
            first = int(plan.local_row_ids[j]) % group.rows
            selected = [first, group.rows - 1, first]
            if slot_order == "sorted":
                selected.sort()
            topk[j, :3] = torch.tensor(selected) + group.row_base
    topk_lens = torch.full((local_rows,), 3, dtype=torch.int32)
    kv_seq_lens = torch.full((local_rows,), 3, dtype=torch.int32)

    calls = []

    def fake_prefill(**kwargs):
        # The buffer is a workspace view the next group's gather overwrites.
        calls.append({**kwargs, "kv_cache": kwargs["kv_cache"].clone()})
        rows = kwargs["q"].shape[0]
        return torch.full(
            (rows, 2, KV_DIM - 2), float(len(calls)), dtype=torch.bfloat16
        )

    gathers = []
    real_gather = backend.gather_history_kv

    def counting_gather(layer, pool, group):
        gathers.append(group)
        return real_gather(layer, pool, group)

    monkeypatch.setattr(dsa, "dsa_prefill", fake_prefill)
    monkeypatch.setattr(backend, "gather_history_kv", counting_gather)
    out = backend.forward_sparse_prefill(
        q=q,
        layer=layer,
        token_to_kv_pool=pool,
        kv_seq_lens=kv_seq_lens,
        topk_slots=topk,
        topk_lens=topk_lens,
        max_seq_len=6,
    )
    # Every group's gather ran on every rank, attention only where rows exist.
    assert gathers == list(meta.groups)
    attended = [g for g in meta.groups if g.local_query.stop > g.local_query.start]
    assert len(calls) == len(attended)
    assert out.shape == (local_rows, 2 * (KV_DIM - 2))
    for call, group in zip(calls, attended):
        rows = group.local_query
        assert call["return_lse"] is False
        assert call["slot_order"] == slot_order
        # The buffer is a whole number of kernel pages (every dsa_prefill
        # solution's flat view holds) holding the group's history where the
        # all-gather put it: history position i at row gathered_index[i].
        gathered = len(group.gather.group) * group.gather.send_rows
        padded = -(-gathered // PAGE) * PAGE
        assert call["kv_cache"].shape == (padded, KV_DIM)
        expected = plane[group.gather.virtual_slots, 0]
        kv_rows = group.gather.gathered_index.to(torch.int64)
        torch.testing.assert_close(call["kv_cache"][kv_rows], expected, rtol=0, atol=0)
        # Top-k positions are re-based to the group and mapped to the
        # buffer's rows, in their order; -1 stays -1.
        positions = topk[rows].to(torch.int64) - group.row_base
        expected_slots = torch.full_like(topk[rows], -1)
        expected_slots[:, :3] = group.gather.gathered_index[positions[:, :3]]
        assert torch.equal(call["topk_slots"], expected_slots)
        # The selected row holds the selected position's latent.
        torch.testing.assert_close(
            call["kv_cache"][call["topk_slots"][:, :3].to(torch.int64)],
            expected[positions[:, :3]],
            rtol=0,
            atol=0,
        )
        assert torch.equal(call["topk_lens"], topk_lens[rows])
        assert torch.equal(call["kv_seq_lens"], kv_seq_lens[rows])
        assert call["q"].shape[0] == rows.stop - rows.start
    if local_rows == 0:
        assert not calls


@pytest.mark.parametrize("rank", range(3))
@pytest.mark.parametrize("workspace_rows", [6, 16])
def test_rank_major_kv_handles_owner_padding_and_workspace_overflow(
    monkeypatch, rank, workspace_rows
):
    backend = _backend(rank, workspace_rows=workspace_rows, index_k_format="bf16")
    # Six logical rows: rank 0 owns A,C,D,F; rank 1 owns B,E; rank 2 is empty.
    logical = torch.arange(10, 16, dtype=torch.bfloat16)[:, None].repeat(1, KV_DIM)
    owned_positions = ([0, 2, 3, 5], [1, 4], [])
    plane = torch.zeros((5, 1, KV_DIM), dtype=torch.bfloat16)
    mine = owned_positions[rank]
    plane[1 : 1 + len(mine), 0] = logical[mine]
    send_slots = torch.zeros(4, dtype=torch.int64)
    send_slots[: len(mine)] = torch.arange(1, 1 + len(mine))
    mapping = torch.tensor([0, 4, 1, 2, 5, 3], dtype=torch.int32)
    plan = history_cache.HistoryGatherPlan(
        virtual_slots=torch.arange(6),
        send_slots=send_slots,
        gathered_index=mapping,
        owned_rows_per_rank=(4, 2, 0),
        group=(0, 1, 2),
        rank=rank,
    )
    group = dsa.QueryShardHistoryGroup(
        requests=slice(0, 1),
        row_base=9,
        rows=6,
        local_query=slice(0, 0),
        gather=plan,
    )
    pool = object.__new__(MLATokenToKVPool)
    pool.layerwise_load_tracker = None
    pool.kv_buffer = [plane]
    pool.quant_method = "none"
    pool.dtype = pool.store_dtype = torch.bfloat16
    layer = object.__new__(PagedAttention)
    layer.layer_id = 0
    gathered = torch.zeros((12, KV_DIM), dtype=torch.bfloat16)
    for owner, positions in enumerate(owned_positions):
        gathered[owner * 4 : owner * 4 + len(positions)] = logical[positions]

    def collective(output, payload, ranks):
        # Only the unavailable process group is replaced. Production gather,
        # byte transport views, buffer sizing and pool reads still execute.
        assert ranks == (0, 1, 2)
        assert torch.equal(payload, plane[send_slots, 0].view(torch.uint8))
        output.copy_(gathered.view(torch.uint8))

    monkeypatch.setattr(history_cache, "all_gather_single", collective)
    result, rows = backend.gather_history_kv(layer, pool, group)
    assert result.shape == (12, KV_DIM)
    assert torch.equal(result[rows.long()].view(torch.uint8), logical.view(torch.uint8))
    assert (result.data_ptr() == backend._history_workspace.kv.data_ptr()) == (
        workspace_rows >= 12
    )


def test_the_sharded_arm_refuses_a_query_carrying_the_tp_slice():
    """The gathered history is attended with every head: a query carrying the
    attention-TP slice (the head-sharded form without the exchange in front
    of it) is a layout bug, refused before any gather -- whatever head count
    the layer declares. A local partial is refused too: this arm merges none."""
    backend = _backend(1, workspace_rows=11, index_k_format="fp8_scaled")
    plan = _plan(1)
    _init(backend, plan)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        head_dim=KV_DIM,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        logit_cap=0.0,
    )
    rows = plan.local_rows
    run = dict(
        q=torch.randn(rows, KV_DIM, dtype=torch.bfloat16),
        layer=layer,
        token_to_kv_pool=SimpleNamespace(quant_method=None),
        kv_seq_lens=None,
        topk_slots=torch.full((rows, 4), -1, dtype=torch.int32),
        topk_lens=torch.ones(rows, dtype=torch.int32),
        max_seq_len=6,
    )
    with pytest.raises(RuntimeError, match="every head"):
        backend.forward_sparse_prefill(**run)
    partial = (torch.zeros(rows, 1, KV_DIM - 2), torch.zeros(rows, 1))
    with pytest.raises(ValueError, match="local partial"):
        backend.forward_sparse_prefill(**run, local_partial=partial)


@pytest.mark.parametrize("sharded", [True, False])
def test_a_query_without_rows_returns_the_value_projections_output(
    monkeypatch, sharded
):
    """A rank without local rows under a query shard (it still joins every
    group's gather) and an empty query otherwise return
    ``value_projection.out``: the projection kernels take at least one row."""
    extend = (1, 1, 1)
    # Three one-row requests leave a rank of the shard group without rows.
    rank = _plan(0, extend=extend).row_counts.index(0)
    backend = _backend(
        rank, workspace_rows=11, index_k_format="fp8_scaled", qcp=sharded
    )
    if sharded:
        plan = _plan(rank, extend=extend)
        assert plan.local_rows == 0
        _init(backend, plan, extend=extend)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        head_dim=KV_DIM,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        logit_cap=0.0,
    )
    plane = torch.zeros((40, 1, KV_DIM), dtype=torch.bfloat16)
    pool = SimpleNamespace(quant_method=None, get_key_buffer=lambda layer_id: plane)

    def unreachable(*args, **kwargs):
        raise AssertionError("an empty query reached a kernel")

    monkeypatch.setattr(dsa, "dsa_prefill", unreachable)
    monkeypatch.setattr(dsa, "project_values", unreachable)
    projection = ValueProjection(
        weight=torch.zeros((2, 4, KV_DIM - 2), dtype=torch.bfloat16),
        gate=None,
        out=torch.empty((0, 2 * 4), dtype=torch.bfloat16),
        group_weight=None,
    )
    out = backend.forward_sparse_prefill(
        q=torch.empty((0, 2 * KV_DIM), dtype=torch.bfloat16),
        layer=layer,
        token_to_kv_pool=pool,
        kv_seq_lens=torch.empty((0,), dtype=torch.int32),
        topk_slots=torch.empty((0, 4), dtype=torch.int32),
        topk_lens=torch.empty((0,), dtype=torch.int32),
        max_seq_len=6,
        value_projection=projection,
    )
    assert out is projection.out


def _history_backend(
    workspace_rows: int, *, index_k_format: str = "fp8_scaled"
) -> dsa.DSABackend:
    """A leaf over gathered histories (AMD KVP): no query shard, the
    gathered-history arm on (the gate ``dsa_kvp_history_prefill`` reads off
    the attention config at construction)."""
    backend = _backend(
        0, workspace_rows=workspace_rows, qcp=False, index_k_format=index_k_format
    )
    backend._history_prefill = True
    backend._history_rows_sharded = False
    return backend


def _init_history(backend: dsa.DSABackend, *, host_table: bool = True) -> None:
    table = _page_table()
    backend.init_forward_metadata(
        3,
        3,
        torch.tensor(HISTORY, dtype=torch.int32),
        table,
        ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(EXTEND, dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor(EXTEND, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(PREFIX, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.tensor(PREFIX, dtype=torch.int32),
        extend_with_prefix=True,
        query_shard=None,
        page_table_cpu=table if host_table else None,
    )


def _gather_one_owner(monkeypatch) -> None:
    """Stand in for the page all-gather of a one-owner group: the rank's
    pages are the gathered pages."""

    def gather(out, send, group):
        assert group == (0,) and out.dtype == send.dtype == torch.uint8
        out.copy_(send)

    monkeypatch.setattr(dsa, "all_gather_single", gather)


def _history_rows(requests: slice) -> torch.Tensor:
    """Virtual slots of the history rows of ``requests``, request-major."""
    return build_prefill_kv_workspace_slots(
        page_table=_page_table()[requests],
        seq_lens=torch.tensor(HISTORY[requests]),
        max_seq_len=max(HISTORY[requests]),
        page_size=PAGE,
        device=torch.device("cpu"),
        num_tokens=sum(HISTORY[requests]),
    )


def test_the_history_prefill_plans_every_extend_row_where_it_can():
    """Under the gate (``dsa_kvp_history_prefill``) with the host page table
    every extend row is planned local. Outside the gate or without the host
    page table the forward keeps the slot top-k and the sharded core; the
    next forward with both replans."""
    backend = _history_backend(11)  # 6 pages: 3 + 3 fit, 3 + 3 + 3 do not
    _init_history(backend)
    plan = backend.history_prefill_plan()
    assert backend.query_shard_metadata is None
    assert [g.requests for g in plan.groups] == [slice(0, 2), slice(2, 3)]
    # Every extend row is attended here: rows 0-4 are the first group's
    # chunks, 5-9 the second's.
    assert [g.query for g in plan.groups] == [slice(0, 5), slice(5, 10)]
    # An unsharded extend clears the plan.
    backend._history_prefill = False
    _init_history(backend)
    assert backend.history_prefill_plan() is None

    backend = _history_backend(11)
    _init_history(backend, host_table=False)
    assert backend.history_prefill_plan() is None
    _init_history(backend)
    assert backend.history_prefill_plan() is not None
    with pytest.raises(RuntimeError, match="workspace"):
        _init_history(_history_backend(0))


def test_a_row_sharded_history_plan_splits_each_groups_rows_over_the_ranks():
    """Under the row-sharded arm (``dsa_kvp_history_rows_sharded``) every
    rank of a three-rank KVP group plans the same groups, scores and attends
    an even share of each group's rows in rank order, and lists them group
    after group; the shares cover every row once, and every rank records the
    widest share."""
    shares = []
    for rank in range(3):
        backend = _history_backend(64)
        backend._history_rows_sharded = True
        backend.kvp_group = (0, 1, 2)
        backend.kvp_rank = rank
        backend.kvp_block_granularity = PAGE
        backend.kvp_virtual_block_count = 64
        _init_history(backend)
        plan = backend.history_prefill_plan()
        assert plan.rows_sharded
        assert [(g.query, g.row_width) for g in plan.groups] == [(slice(0, 10), 4)]
        shares.append([g.rows for g in plan.groups])
        assert plan.rows.tolist() == [
            row for g in plan.groups for row in range(g.rows.start, g.rows.stop)
        ]
    assert shares == [[slice(0, 4)], [slice(4, 7)], [slice(7, 10)]]


def test_a_row_sharded_history_plan_splits_every_groups_rows_when_requests_need_several_gathers():
    """A batch whose histories need more than one gather (a 6-page
    workspace) plans the same groups on both ranks of a KVP pair, and each
    group's rows split over the pair on their own; the shares of every group
    cover its rows once."""
    plans = []
    for rank in range(2):
        backend = _history_backend(12)
        backend._history_rows_sharded = True
        backend.kvp_group = (0, 1)
        backend.kvp_rank = rank
        backend.kvp_block_granularity = PAGE
        backend.kvp_virtual_block_count = 64
        _init_history(backend)
        plans.append(backend.history_prefill_plan())
    groups = [[(g.requests, g.query, g.row_width) for g in p.groups] for p in plans]
    assert groups[0] == groups[1] and len(groups[0]) >= 2
    for first, second in zip(plans[0].groups, plans[1].groups, strict=True):
        assert first.rows.start == first.query.start
        assert first.rows.stop == second.rows.start
        assert second.rows.stop == first.query.stop
        assert first.row_width == max(
            first.rows.stop - first.rows.start, second.rows.stop - second.rows.start
        )
    for plan in plans:
        assert plan.rows.tolist() == [
            row for g in plan.groups for row in range(g.rows.start, g.rows.stop)
        ]


def _row_sharded_pair(rank: int, workspace_rows: int) -> dsa.DSABackend:
    backend = _history_backend(workspace_rows)
    backend._history_rows_sharded = True
    backend.kvp_group = (0, 1)
    backend.kvp_rank = rank
    backend.kvp_block_granularity = PAGE
    backend.kvp_virtual_block_count = 64
    return backend


def test_a_batch_whose_gathers_overflow_the_workspace_keeps_the_sharded_arm():
    """With a one-page workspace no request's owner-padded gather fits, so on
    every rank the extend plans no history prefill and tiles its KVP index at
    the owned width, as the sharded arm does."""
    for rank in range(2):
        backend = _row_sharded_pair(rank, 2)
        _init_history(backend)
        assert backend.history_prefill_plan() is None
        assert backend.prefill_index_columns() is not None


def test_the_row_sharded_arm_keeps_its_rows_of_a_selection_over_every_row(
    monkeypatch,
):
    """An indexer that reads no history plan selects for every row; the
    row-sharded arm attends this rank's rows of each group with their
    selections, and refuses a selection of any other size, or a query of
    every head rather than the attention-TP slice, before any exchange."""
    backend = _row_sharded_pair(1, 64)
    _init_history(backend)
    plan = backend.history_prefill_plan()
    rows = sum(EXTEND)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=1,
        head_dim=KV_DIM,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        logit_cap=0.0,
    )
    pool = SimpleNamespace(quant_method=None)
    topk = torch.arange(rows * 4, dtype=torch.int32).view(rows, 4)
    lens = torch.arange(rows, dtype=torch.int32)
    calls = []

    def attend(self, groups, **kwargs):
        calls.append(kwargs)
        return torch.zeros(rows, 1, KV_DIM - 2, dtype=torch.bfloat16)

    monkeypatch.setattr(dsa.DSABackend, "_attend_history_rows", attend)
    run = dict(
        q=torch.randn(rows, KV_DIM, dtype=torch.bfloat16),
        layer=layer,
        token_to_kv_pool=pool,
        kv_seq_lens=None,
        max_seq_len=6,
    )
    backend.forward_sparse_prefill(**run, topk_slots=topk, topk_lens=lens)
    (call,) = calls
    assert torch.equal(call["topk_slots"], topk[plan.rows])
    assert torch.equal(call["topk_lens"], lens[plan.rows])
    with pytest.raises(RuntimeError, match="selected rows"):
        backend.forward_sparse_prefill(**run, topk_slots=topk[:1], topk_lens=lens[:1])
    every_head = {**run, "q": torch.randn(rows, 2 * KV_DIM, dtype=torch.bfloat16)}
    with pytest.raises(RuntimeError, match="attention-TP head slice"):
        backend.forward_sparse_prefill(**every_head, topk_slots=topk, topk_lens=lens)
    partial = (torch.zeros(rows, 1, KV_DIM - 2), torch.zeros(rows, 1))
    with pytest.raises(ValueError, match="local partial"):
        backend.forward_sparse_prefill(
            **run, topk_slots=topk, topk_lens=lens, local_partial=partial
        )
    assert len(calls) == 1


def _owners(*counts: list[int]) -> dsa.HistoryPageOwners:
    """Histories whose owners hold ``counts`` pages each (only the counts and
    the group size matter to the fit)."""
    return dsa.HistoryPageOwners(
        extend_lens=[1] * len(counts),
        history_lens=[1] * len(counts),
        pages=[torch.zeros(0, dtype=torch.int64)] * len(counts),
        owners=[torch.zeros(0, dtype=torch.int64)] * len(counts),
        counts=[torch.tensor(c) for c in counts],
        degree=len(counts[0]),
    )


def test_the_row_sharded_arm_takes_every_extend_whose_gathers_fit_the_workspace():
    """However short the extend, the row-sharded arm takes it while every
    request's gather fits the workspace, counted as the planner sizes it:
    the group size times the busiest owner's pages. Without a workspace the
    arm refuses to plan rather than fall back."""
    backend = _history_backend(256)
    backend._history_rows_sharded = True
    backend.preallocate_history_gather_workspace(256)
    capacity = backend.history_gather_workspace().rows // backend.kernel_page_size
    assert backend._history_fits_workspace(_owners([capacity]))
    assert backend._history_fits_workspace(_owners([capacity - 1], [capacity]))
    assert not backend._history_fits_workspace(_owners([capacity + 1]))
    assert not backend._history_fits_workspace(_owners([1], [capacity + 1]))
    # Two owners: an even split of the capacity fits; one more page on the
    # busiest owner pads every owner's share past it, though the history
    # itself still holds only capacity pages.
    half = capacity // 2
    assert backend._history_fits_workspace(_owners([half, half]))
    assert not backend._history_fits_workspace(_owners([half + 1, half - 1]))
    backend._history_workspace = None
    with pytest.raises(RuntimeError, match="workspace"):
        backend._history_fits_workspace(_owners([1]))


def test_index_k_gathers_fill_the_whole_workspace_the_latent_rows_share():
    """Where latent rows are the wider, an index-K gather lands in the whole
    buffer the two share, so the row-sharded arm takes a history past the
    workspace's latent rows (their gather runs in segments of its pages):
    the fit counts index-K rows of the buffer's bytes."""
    from tokenspeed.runtime.layers.attention.configs.dsa import index_k_row_bytes

    backend = _history_backend(0)
    backend._history_rows_sharded = True
    backend.kv_row_elements = 256
    backend.preallocate_history_gather_workspace(64)
    workspace = backend.history_gather_workspace()
    assert workspace.kv.data_ptr() == workspace.index_k.data_ptr()
    row_bytes = index_k_row_bytes(INDEX_HEAD_DIM, "fp8_scaled")
    capacity = workspace.kv.nbytes // (PAGE * row_bytes)
    assert capacity > workspace.rows // PAGE
    assert backend._history_fits_workspace(_owners([capacity]))
    assert not backend._history_fits_workspace(_owners([capacity + 1]))
    assert backend._history_kv_segment_pages() == workspace.rows // PAGE
    # Each of three owners sends a third of the workspace's 32 pages per segment.
    backend.kvp_group = (0, 1, 2)
    assert backend._history_kv_segment_pages() == 10
    # Fewer pages than owners hold no segment: every history keeps the sharded arm.
    backend.preallocate_history_gather_workspace(4)
    assert backend._history_kv_segment_pages() == 0
    assert not backend._history_fits_workspace(_owners([1, 1, 1]))


def _reference_sparse_core(
    *, q, kv_cache, topk_slots, topk_lens, softmax_scale, kv_lora_rank, return_lse, **_
):
    """FP32 sparse attention over each row's first ``topk_lens`` slots; a row
    without a slot outputs NaN, which no sparse core promises to avoid."""
    live = torch.arange(topk_slots.shape[1], device=q.device) < topk_lens[:, None]
    keys = kv_cache.float()[topk_slots.clamp_min(0).long()]
    logits = torch.einsum("rhd,rkd->rhk", q.float(), keys) * softmax_scale
    logits = logits.masked_fill(~live[:, None], float("-inf"))
    out = torch.einsum("rhk,rkd->rhd", logits.softmax(-1), keys[..., :kv_lora_rank])
    out = out.bfloat16()
    return (out, logits.logsumexp(-1)) if return_lse else out


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the segment compaction and the partials' merge run on CUDA",
)
def test_a_history_past_the_workspace_attends_in_segments_like_one_gather(
    monkeypatch,
):
    """A one-owner history of ten pages past a four-page workspace attends
    in three segments and merges their partials as one gather of it does:
    a row selecting only the last segment's keys (its first two partials
    are empty and merge to NaN before the repair), a row without a
    selection (zero output), and a rank holding no rows of the group still
    joins every segment's gather."""
    backend = _history_backend(0)
    backend._history_rows_sharded = True
    backend.device = "cuda"
    backend.kv_lora_rank, backend.kv_row_elements = 64, 80
    backend.preallocate_history_gather_workspace(4 * PAGE)
    assert backend._history_kv_segment_pages() == 4
    gathers = []

    def gather(out, send, group):
        assert group == (0,)
        gathers.append(send.numel())
        out.copy_(send)

    monkeypatch.setattr(dsa, "all_gather_single", gather)
    monkeypatch.setattr(dsa, "dsa_prefill", _reference_sparse_core)
    generator = torch.Generator(device="cuda").manual_seed(3)
    cache = torch.randn(24 * PAGE, 80, device="cuda", generator=generator)
    cache = cache.bfloat16()
    fetch = torch.randperm(23, device="cuda", generator=generator)[:10] + 1
    group = dsa.HistoryPrefillGroup(
        requests=slice(0, 1),
        keys=slice(0, 10 * PAGE),
        query=slice(0, 4),
        rows=slice(0, 4),
        row_width=4,
        fetch_pages=fetch,
    )
    query = torch.randn(4, 3, 80, device="cuda", generator=generator).bfloat16()
    # Gathered slots: spread over every segment, the last segment's only, none, the first's only.
    slots = torch.tensor(
        [
            [0, 19, 9, 3, 12, 17],
            [19, 16, 18, 17, -1, -1],
            [5, -1, -1, -1, -1, -1],
            [1, 6, 2, 7, 0, 4],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    lens = torch.tensor([6, 4, 0, 6], dtype=torch.int32, device="cuda")
    layer = SimpleNamespace(layer_id=0, scaling=0.25, logit_cap=0.0)
    pool = SimpleNamespace(get_key_buffer=lambda layer_id: cache)
    out = backend._attend_history_segments(
        layer, query, pool, group, slots, lens, None, 16
    )
    assert len(gathers) == 3
    whole = cache.view(-1, PAGE, 80)[fetch].view(-1, 80)
    expected = _reference_sparse_core(
        q=query,
        kv_cache=whole,
        topk_slots=slots,
        topk_lens=lens,
        softmax_scale=layer.scaling,
        kv_lora_rank=64,
        return_lse=False,
    )
    live = lens > 0
    torch.testing.assert_close(
        out[live].float(), expected[live].float(), rtol=2e-2, atol=1e-2
    )
    assert torch.equal(out[~live], torch.zeros_like(out[~live]))
    assert not out.isnan().any()
    assert (
        backend._attend_history_segments(
            layer, query[:0], pool, group, slots[:0], lens[:0], None, 16
        )
        is None
    )
    assert len(gathers) == 6


def test_a_short_extend_on_a_long_prefix_keeps_the_sharded_arm():
    """The row-sharded arm takes an extend while its rows pay for gathering
    the history: at most ``_ROW_SHARD_HISTORY_TOKENS_PER_ROW`` history tokens
    per extend row, summed over the batch."""
    backend = _history_backend(256)
    backend._history_rows_sharded = True
    per_row = dsa._ROW_SHARD_HISTORY_TOKENS_PER_ROW
    assert backend._row_shards_kvp_extend(rows=10, history_tokens=10 * per_row)
    assert backend._row_shards_kvp_extend(rows=10, history_tokens=10 * per_row - 1)
    assert not backend._row_shards_kvp_extend(rows=10, history_tokens=10 * per_row + 1)


def test_a_failing_rows_term_skips_the_page_owner_count(monkeypatch):
    """A batch whose rows do not pay for its histories keeps the sharded arm
    on the host sums alone: the page owners are never counted, and the
    extend tiles its KVP index at the owned width as the sharded arm does.
    When the rows term holds, the owners are counted and the plan made."""
    counted = []
    owners = dsa.DSABackend._history_page_owners

    def count(self, **kwargs):
        counted.append(kwargs["num_extends"])
        return owners(self, **kwargs)

    monkeypatch.setattr(dsa.DSABackend, "_history_page_owners", count)
    # The batch has 10 rows over 16 history tokens.
    monkeypatch.setattr(dsa, "_ROW_SHARD_HISTORY_TOKENS_PER_ROW", 1)
    backend = _row_sharded_pair(0, 64)
    _init_history(backend)
    assert counted == []
    assert backend.history_prefill_plan() is None
    assert backend.prefill_index_columns() is not None
    monkeypatch.setattr(dsa, "_ROW_SHARD_HISTORY_TOKENS_PER_ROW", 2)
    _init_history(backend)
    assert counted == [3]
    assert backend.history_prefill_plan() is not None


def test_the_history_arm_attends_gathered_groups_with_the_querys_heads(monkeypatch):
    backend = _history_backend(11)
    _init_history(backend)
    plan = backend.history_prefill_plan()
    groups = plan.groups
    plane = torch.arange(40, dtype=torch.float32).unsqueeze(1).expand(40, KV_DIM)
    plane = plane.to(torch.bfloat16).unsqueeze(1).contiguous()
    pool = SimpleNamespace(quant_method=None, get_key_buffer=lambda layer_id: plane)
    # The attention-TP slice: one of the model's two heads.
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=1,
        head_dim=KV_DIM,
        v_head_dim=KV_DIM - 2,
        scaling=0.5,
        logit_cap=0.0,
    )
    rows = sum(EXTEND)
    q = torch.randn(rows, KV_DIM, dtype=torch.bfloat16)
    # Gathered slots (the model maps its top-k through plan.slots): each
    # row's last history row of its request.
    topk = torch.full((rows, 4), -1, dtype=torch.int32)
    topk[:, 0] = plan.slots[torch.tensor([5, 5, 5, 5, 10, 15, 15, 15, 15, 15])]
    topk_lens = torch.ones(rows, dtype=torch.int32)
    calls = []

    def fake_prefill(**kwargs):
        calls.append({**kwargs, "kv_cache": kwargs["kv_cache"].clone()})
        return torch.full(
            (kwargs["q"].shape[0], 1, KV_DIM - 2),
            float(len(calls)),
            dtype=torch.bfloat16,
        )

    _gather_one_owner(monkeypatch)
    monkeypatch.setattr(dsa, "dsa_prefill", fake_prefill)
    out = backend.forward_sparse_prefill(
        q=q,
        layer=layer,
        token_to_kv_pool=pool,
        kv_seq_lens=None,
        topk_slots=topk,
        topk_lens=topk_lens,
        max_seq_len=6,
    )
    assert out.shape == (rows, KV_DIM - 2)
    assert len(calls) == len(groups) == 2
    for index, (call, group) in enumerate(zip(calls, groups), start=1):
        local = group.query
        assert call["q"].shape == (local.stop - local.start, 1, KV_DIM)
        # Every history row of the group sits at its slot in the gathered
        # pages.
        history = _history_rows(group.requests)
        first = sum(HISTORY[: group.requests.start])
        slots = plan.slots[first : first + history.numel()]
        torch.testing.assert_close(
            call["kv_cache"][slots], plane[history], rtol=0, atol=0
        )
        assert torch.equal(call["topk_slots"], topk[local])
        assert torch.all(out[local] == index)


def test_the_dense_delegate_is_refused_under_a_shard():
    backend = _backend(0, workspace_rows=11, index_k_format="fp8_scaled")
    _init(backend, _plan(0))
    with pytest.raises(RuntimeError, match="forward_sparse_prefill"):
        backend.forward_extend_chunked(
            None,
            None,
            None,
            0.5,
            0.0,
            cum_seq_lens_q=None,
            cum_seq_lens_kv=None,
            max_q_len=1,
            max_kv_len=1,
            seq_lens=None,
            batch_size=1,
            causal=True,
        )


def _written_index_k_pool(index_k_format: str, page_size: int, pages: int):
    """A pool over a plane of ``pages`` pages written through the production
    write path, slot ``v`` holding the key ``v + i / 4`` (``i`` the element),
    with the rows the read side must hand back for every slot."""
    slots = pages * page_size
    keys = (
        torch.arange(slots, dtype=torch.float32).unsqueeze(1)
        + torch.arange(INDEX_HEAD_DIM, dtype=torch.float32) / 4
    ).to(torch.bfloat16)
    plane = write_index_k_plane(
        index_k_format,
        head_dim=INDEX_HEAD_DIM,
        page_size=page_size,
        slots=slots,
        loc=torch.arange(slots, dtype=torch.int64),
        keys=keys,
    )
    pool = index_k_pool(plane, head_dim=INDEX_HEAD_DIM, page_size=page_size)
    return pool, expected_index_k_rows(index_k_format, keys)


def _paged_index_k_pool(index_k_format: str, page_size: int, pages: int):
    """A pool over a plane of ``pages`` pages for a gather that moves whole
    pages as bytes: written keys, or random codes for ``mxfp4``."""
    if index_k_format != "mxfp4":
        return _written_index_k_pool(index_k_format, page_size, pages)[0]
    row_bytes = index_k_row_bytes(INDEX_HEAD_DIM, index_k_format)
    plane = torch.randint(0, 256, (pages * page_size, row_bytes), dtype=torch.uint8)
    return index_k_pool(plane, head_dim=INDEX_HEAD_DIM, page_size=page_size)


@pytest.mark.parametrize("index_k_format", ROW_INDEX_K_FORMATS)
def test_the_index_k_gather_reads_back_what_the_pool_wrote(index_k_format):
    """``gather_index_k_rows`` is the read side of ``set_index_k_buffer``: the
    packed row of a slot is the bytes the write stored for it (FP8 bytes then
    the scale, or the bf16 key), and ``split_index_k_rows`` views them back
    as the rows ``dsa_prefill_topk`` takes."""
    head_dim, page_size, pages = INDEX_HEAD_DIM, 4, 3
    pool, (expected_keys, expected_scale) = _written_index_k_pool(
        index_k_format, page_size, pages
    )
    slots = torch.tensor([0, 5, 11, 6], dtype=torch.int64)
    packed = pool.gather_index_k_rows(0, slots, index_k_format=index_k_format)
    row_bytes = index_k_row_bytes(head_dim, index_k_format)
    assert packed.shape == (4, row_bytes) and packed.dtype == torch.uint8
    keys, scale = split_index_k_rows(
        packed, index_head_dim=head_dim, index_k_format=index_k_format
    )
    assert keys.shape == (4, head_dim)
    assert torch.equal(keys, expected_keys[slots])
    if index_k_format == "fp8_scaled":
        assert row_bytes == dsa_index_k_row_bytes(head_dim)
        assert keys.dtype == torch.uint8 and scale.shape == (4, 1)
        assert torch.equal(scale, expected_scale[slots])
    else:
        assert row_bytes == 2 * head_dim
        assert keys.dtype == torch.bfloat16 and scale is None
        assert keys.data_ptr() == packed.data_ptr()
    # The format is explicit, never guessed from the bytes: the other
    # format's width is refused on the split, and the other format's plane
    # on the read.
    other = "bf16" if index_k_format == "fp8_scaled" else "fp8_scaled"
    with pytest.raises(ValueError, match="bytes wide"):
        split_index_k_rows(packed, index_head_dim=head_dim, index_k_format=other)
    with pytest.raises(ValueError, match="bytes wide"):
        split_index_k_rows(
            packed[:, :-1], index_head_dim=head_dim, index_k_format=index_k_format
        )
    with pytest.raises(ValueError, match=f"not the .* of index_k_format={other!r}"):
        pool.gather_index_k_rows(0, slots, index_k_format=other)


@pytest.mark.parametrize("index_k_format", ROW_INDEX_K_FORMATS)
def test_the_index_k_history_is_one_gather_per_group(monkeypatch, index_k_format):
    """``gather_history_index_k`` moves the packed rows in one collective and
    hands the indexer views of the workspace in the plane's format: FP8 bytes
    and fp32 scales, or bf16 keys and no scale."""
    backend = _backend(0, workspace_rows=11, index_k_format=index_k_format)
    plan = _plan(0)
    _init(backend, plan)
    group = backend.require_query_shard_metadata().groups[0]
    pool, (expected_keys, expected_scale) = _written_index_k_pool(
        index_k_format, PAGE, 8
    )
    gathers = []
    real = dsa.gather_history_rows

    def counting(plan_, local, *, out):
        gathers.append((local.dtype, tuple(local.shape), out))
        return real(plan_, local, out=out)

    monkeypatch.setattr(dsa, "gather_history_rows", counting)
    keys, scale = backend.gather_history_index_k(0, pool, group)
    assert len(gathers) == 1
    dtype, shape, out = gathers[0]
    row_bytes = index_k_row_bytes(INDEX_HEAD_DIM, index_k_format)
    assert dtype == torch.uint8 and shape == (group.rows, row_bytes)
    assert out is backend._history_workspace.index_k
    # Views of the workspace in position order.
    slots = group.gather.virtual_slots
    assert keys.shape == (group.rows, INDEX_HEAD_DIM)
    assert keys.data_ptr() == backend._history_workspace.index_k.data_ptr()
    assert torch.equal(keys, expected_keys[slots])
    if index_k_format == "fp8_scaled":
        assert keys.dtype == torch.uint8 and scale.shape == (group.rows, 1)
        assert torch.equal(scale, expected_scale[slots])
    else:
        assert keys.dtype == torch.bfloat16 and scale is None


@pytest.mark.parametrize("index_k_format", INDEX_K_FORMATS)
def test_the_history_index_k_pages_read_like_the_pools_plane(
    monkeypatch, index_k_format
):
    """``gather_history_index_k_pages`` hands the scorer the group's pages in
    the pool's own layout and shape: the pool's reader over them at the
    plan's slots returns each group's history rows in position order, even
    from the transient buffer a request's pages land in when they alone
    exceed the workspace (3 pages against a 2-page workspace)."""
    backend = _history_backend(4, index_k_format=index_k_format)
    _init_history(backend)
    plan = backend.history_prefill_plan()
    _gather_one_owner(monkeypatch)
    pool = _paged_index_k_pool(index_k_format, PAGE, 10)
    workspace = backend._history_workspace.index_k
    first = 0
    for group in plan.groups:
        plane = backend.gather_history_index_k_pages(0, pool, group)
        buffer = pool.get_index_k_buffer(0)
        assert plane.dtype == buffer.dtype and plane.shape[1:] == buffer.shape[1:]
        assert plane.data_ptr() != workspace.data_ptr()
        history = _history_rows(group.requests)
        slots = plan.slots[first : first + history.numel()]
        first += history.numel()
        as_pool = index_k_pool(plane, head_dim=INDEX_HEAD_DIM, page_size=PAGE)
        got = as_pool.gather_index_k_rows(0, slots, index_k_format=index_k_format)
        want = pool.gather_index_k_rows(0, history, index_k_format=index_k_format)
        assert torch.equal(got, want)
    # The gather moves kernel pages: a plane paged otherwise is refused.
    wide_pool = _paged_index_k_pool(index_k_format, 8, 3)
    with pytest.raises(RuntimeError, match="index-K plane pages 8"):
        backend.gather_history_index_k_pages(0, wide_pool, plan.groups[0])


def _decode_arm_backend(*, num_attention_heads: int, attn_tp_size: int):
    backend = _backend(1, workspace_rows=0, index_k_format="fp8_scaled")
    backend.kernel_page_size = 64
    backend.kvp_group = (0, 1, 2, 3)
    backend.kvp_rank = 1
    backend.kvp_block_granularity = 64
    backend.kvp_virtual_block_count = 5
    backend.kv_lora_rank = 128
    backend.qk_nope_head_dim = 128
    backend.qk_rope_head_dim = 0
    backend.index_topk = 512
    backend.max_context_len = 512
    backend.num_attention_heads = num_attention_heads
    backend.num_local_heads = num_attention_heads // attn_tp_size
    # configure_runtime's probe verdicts on a BF16 cache.
    backend._dcp_decode_records_core = False
    backend._owned_decode_topk = False
    backend._dcp_padded_decode_query = False
    backend._dense_backend = SimpleNamespace(
        forward_decode_metadata=SimpleNamespace(
            num_extends=0, seq_lens_k=torch.tensor([128]), max_seq_len_k=128
        )
    )
    return backend


def _decode_layer(heads: int):
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        head_dim=128,
        v_head_dim=128,
        scaling=0.1,
        logit_cap=0.0,
    )


@pytest.mark.parametrize("layer_heads,keep_all_heads", [(8, True), (2, False)])
def test_the_dcp_combine_form_follows_the_querys_heads(
    monkeypatch, layer_heads, keep_all_heads
):
    """The decode arm's combine is decided by the heads the query carries,
    not by the layer's declared count or the mapping: every head
    (head-replicated weights, the drafter's steps on a query-sharding engine
    without head TP) keeps all heads -- no query-head gather, an all-reduce
    combine; the attention-TP slice (plain attention TP, or the drafter's
    steps under head TP over the query shards, which exchange nothing and
    hand the one core layer the slice) gathers the group's heads in and
    reduce-scatters its own back -- the DCP arm as it stands. The layer here
    declares every head either way, as a head-TP layer does."""
    backend = _decode_arm_backend(num_attention_heads=8, attn_tp_size=4)
    query = torch.zeros(1, layer_heads, 128, dtype=torch.bfloat16)
    slots = torch.full((1, 512), -1, dtype=torch.int32)
    slots[0, :4] = torch.tensor([64, 128, 192, 256])
    pool = SimpleNamespace(
        quant_method=None, get_key_buffer=lambda layer_id: torch.empty(320, 128)
    )
    gathered = []

    def gather(q, group):
        gathered.append(q.shape)
        return q.repeat(1, len(group), 1)

    def decode(**kwargs):
        assert kwargs["return_lse"] is True
        heads = kwargs["q"].shape[1]
        assert heads == (layer_heads if keep_all_heads else layer_heads * 4)
        return torch.full((1, heads, 128), 7.0), torch.zeros(1, heads)

    def combine(
        out, lse, *, group, rank, sink, keep_all_heads=None, local_partial=None
    ):
        assert keep_all_heads is keep_all_heads_expected and sink is None
        assert local_partial is None
        assert group == backend.kvp_group and rank == 1
        return out if keep_all_heads else out[:, :layer_heads]

    keep_all_heads_expected = keep_all_heads
    monkeypatch.setattr(dsa, "gather_query_heads", gather)
    monkeypatch.setattr(dsa, "dsa_decode", decode)
    monkeypatch.setattr(dsa, "combine_attention_partials", combine)
    out = backend.forward_sparse_decode(
        q=query,
        layer=_decode_layer(8),
        token_to_kv_pool=pool,
        bs=1,
        topk_indices=slots,
        topk_lens=None,
    )
    assert out.shape == (1, layer_heads * 128) and (out == 7).all()
    assert gathered == ([] if keep_all_heads else [(1, layer_heads, 128)])


def test_a_query_with_neither_head_layout_is_refused():
    backend = _decode_arm_backend(num_attention_heads=8, attn_tp_size=4)
    layer = _decode_layer(8)
    with pytest.raises(ValueError, match="neither the attention-TP slice"):
        backend._query_heads(torch.zeros(1, 3, 128), layer)
    # A flat query splits by the layer's head_dim; a ragged one is refused.
    assert backend._query_heads(torch.zeros(1, 2 * 128), layer) == 2
    assert backend._query_heads(torch.zeros(0, 8, 128), layer) == 8
    with pytest.raises(ValueError, match="does not split"):
        backend._query_heads(torch.zeros(1, 2 * 128 + 1), layer)
    with pytest.raises(ValueError, match="does not split"):
        backend._query_heads(torch.zeros(1, 2, 64), layer)
    assert backend._query_holds_every_head(8) and not backend._query_holds_every_head(2)
    # Without DCP the form is moot and the arm never asks.
    backend.kvp_group = (1,)
    backend.kvp_rank = 0
    assert not (len(backend.kvp_group) > 1)


# Query context parallelism refuses an mxfp4 plane, so mxfp4 rows are only
# gathered for the KVP history prefill.
@pytest.mark.parametrize(
    "index_k_format,history_prefill",
    [
        *((fmt, prefill) for fmt in ROW_INDEX_K_FORMATS for prefill in (False, True)),
        ("mxfp4", True),
    ],
)
def test_the_workspace_reservation_matches_the_recipe_plan(
    monkeypatch, index_k_format, history_prefill
):
    """The recipe's plan (``dsa_history_gather_workspace_bytes``) and the
    leaf's allocation are the same bytes in every index-K format: the
    index-K rows are packed in the plane's own row width, beside the latent
    rows or, under a KVP prefill over gathered histories, in their buffer."""
    from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs

    monkeypatch.setattr(
        dsa_configs, "dsa_kvp_history_prefill", lambda config: history_prefill
    )
    backend = _backend(0, workspace_rows=0, index_k_format=index_k_format)
    backend._history_prefill = history_prefill
    max_model_len = 37
    allocated = backend.preallocate_history_gather_workspace(max_model_len)
    config = _attn_config(
        index_k_format, qcp=not history_prefill, context_len=max_model_len
    )
    assert allocated == dsa_history_gather_workspace_bytes(
        config, max_model_len=max_model_len
    )
    # One whole history, padded to kernel pages.
    rows = 38
    row_bytes = index_k_row_bytes(INDEX_HEAD_DIM, index_k_format)

    def planned(rows):
        if history_prefill:
            return rows * max(KV_DIM * 2, row_bytes)
        return rows * (KV_DIM * 2 + row_bytes)

    assert allocated == planned(rows)
    workspace = backend.history_gather_workspace()
    assert workspace.rows == rows and workspace.nbytes == allocated
    assert workspace.kv.shape == (rows, KV_DIM)
    assert workspace.index_k.shape == (rows, row_bytes)
    shared = workspace.kv.data_ptr() == workspace.index_k.data_ptr()
    assert shared == history_prefill
    assert workspace.index_k.dtype == torch.uint8
    assert workspace.index_k_format == index_k_format
    # Without an override the plan follows the sparse kernels' fixed page.
    config = replace(config, kernel_page_size=None)
    assert dsa_history_gather_workspace_bytes(
        config, max_model_len=max_model_len
    ) == planned(64)


def test_build_prefill_slots_match_the_group_history():
    table = _page_table()
    slots = build_prefill_kv_workspace_slots(
        page_table=table[0:2],
        seq_lens=torch.tensor(HISTORY[:2]),
        max_seq_len=6,
        page_size=PAGE,
        device=torch.device("cpu"),
        num_tokens=11,
    )
    assert slots.tolist() == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def _router(leaf: dsa.DSABackend, *, is_draft: bool):
    """A CacheGroupRouter over one DSA leaf, the shape the registry builds."""
    from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
        CacheGroupGeometry,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )

    router = CacheGroupRouter(
        None,
        is_draft=is_draft,
        spec_num_tokens=1,
        device="cpu",
        consumed_group_ids=None,
    )
    router.bind(
        CacheGroupGeometry(
            granularities={"full": PAGE},
            attn_kinds={"full": "full_history"},
            full_history_group_id="full",
            row_geometry={"full": (PAGE, 1)},
            windows={"full": None},
        ),
        {"full": leaf},
    )
    return router


def test_the_registry_allocates_the_workspace_once_and_the_draft_shares_it():
    """The serve path: ``_prepare_fixed_workspaces`` allocates the history
    gather workspace on the target tree against the recipe's plan and the
    draft tree gathers into the same buffers, so a sharded draft extend finds
    its workspace without a second reservation."""
    from tokenspeed.runtime.layers.attention.registry import _prepare_fixed_workspaces

    target = _backend(0, workspace_rows=0, index_k_format="fp8_scaled")
    draft = _backend(0, workspace_rows=0, index_k_format="fp8_scaled")
    draft.is_draft = True
    target_router = _router(target, is_draft=False)
    draft_router = _router(draft, is_draft=True)
    max_model_len = 37
    config = _attn_config("fp8_scaled", qcp=True, context_len=max_model_len)
    planned = dsa_history_gather_workspace_bytes(config, max_model_len=max_model_len)
    kwargs = dict(
        verify_width=2,
        config=config,
        backend=target_router,
        draft_backend=draft_router,
        uses_paged_state_verify=False,
        is_inkling=False,
        qsa_bf16_scratch=None,
    )
    _prepare_fixed_workspaces(**kwargs, expected_bytes=planned)
    workspace = target_router.history_gather_workspace()
    assert workspace is not None and workspace.nbytes == planned
    assert workspace.rows == 38 and workspace.rows % PAGE == 0
    assert draft.history_gather_workspace() is workspace
    assert draft_router.history_gather_workspace() is workspace
    # Both leaves plan a sharded extend against it.
    for leaf in (target, draft):
        _init(leaf, _plan(0))
        assert leaf.require_query_shard_metadata().groups
    with pytest.raises(RuntimeError, match="does not match allocated"):
        _prepare_fixed_workspaces(**kwargs, expected_bytes=planned + 1)
    # Off: nothing is allocated and nothing is checked.
    fresh = _backend(0, workspace_rows=0, qcp=False, index_k_format="fp8_scaled")
    config.qcp_size = config.kvp_size = 1
    _prepare_fixed_workspaces(
        **{**kwargs, "backend": _router(fresh, is_draft=False), "draft_backend": None},
        expected_bytes=0,
    )
    assert fresh.history_gather_workspace() is None


def test_the_registry_allocates_the_history_workspace_for_the_target(monkeypatch):
    """For a KVP prefill over gathered histories (AMD) the target tree
    allocates the planned workspace without query context parallelism."""
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs
    from tokenspeed.runtime.layers.attention.registry import _prepare_fixed_workspaces
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setattr(
        dsa_configs,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True, is_nvidia=False),
    )
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    config = _attn_config("fp8_scaled", qcp=False, context_len=37)
    planned = dsa_history_gather_workspace_bytes(config, max_model_len=37)
    # Kimi-K3.1: the hybrid wrapper hands the workspace to its DSA child,
    # beside the KDA verify staging of its linear child.
    target = _history_backend(0)
    staged = []
    linear = SimpleNamespace(
        preallocate_prefill_workspace=lambda pool_options=None: 0,
        preallocate_verify_workspace=lambda max_bs, width: staged.append(
            (max_bs, width)
        )
        or 64,
    )
    _prepare_fixed_workspaces(
        verify_width=2,
        config=config,
        backend=HybridLinearAttnBackend(_router(target, is_draft=False), linear, [0]),
        draft_backend=None,
        uses_paged_state_verify=True,
        is_inkling=False,
        qsa_bf16_scratch=None,
        expected_bytes=planned + 64,
    )
    assert target.history_gather_workspace().nbytes == planned
    assert staged == [(4, 2)]


# NVIDIA sparse prefill cores the registry stand-in selects, and the core its
# row_shard query selects: a selected core without the feature beside a
# lower-priority one declaring it (SM100-SM103), a core without it and none
# declaring it (GLM-5.3-Flash's nope core, SM90), and a selected core
# declaring it.
_NVIDIA_PREFILL_CORES = {
    "flashinfer_prims_dsa_prefill": "flashinfer_trtllm_dsa_prefill",
    "flashinfer_trtllm_nope_dsa_prefill": None,
    "flashinfer_trtllm_dsa_prefill": "flashinfer_trtllm_dsa_prefill",
}


@pytest.mark.parametrize("core", sorted(_NVIDIA_PREFILL_CORES))
def test_an_nvidia_kvp_leaf_gathers_histories_only_where_its_core_shards_rows(
    monkeypatch, core
):
    """On NVIDIA a KVP prefill over gathered histories needs the selected
    sparse prefill core to declare ``row_shard``. Without it the leaf keeps
    the sharded arm, as before the row-sharded arm: no gate, no history
    workspace, and a pure KVP extend plans no history prefill but its
    owned-width index tiles."""
    from tokenspeed_kernel.selection import NoKernelFoundError

    from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs
    from tokenspeed.runtime.layers.attention.registry import _prepare_fixed_workspaces
    from tokenspeed.runtime.utils.env import global_server_args_dict

    def select(family, mode, signature, *, traits, features=None):
        assert (family, mode, traits["return_lse"]) == (
            "attention",
            "dsa_prefill",
            False,
        )
        if not features:
            return SimpleNamespace(name=core)
        if _NVIDIA_PREFILL_CORES[core] is None:
            raise NoKernelFoundError("no core declares row_shard")
        return SimpleNamespace(name=_NVIDIA_PREFILL_CORES[core])

    monkeypatch.setattr(dsa_configs, "select_kernel", select)
    monkeypatch.setattr(
        dsa_configs,
        "current_platform",
        lambda: SimpleNamespace(is_amd=False, is_nvidia=True),
    )
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    row_shard = _NVIDIA_PREFILL_CORES[core] == core
    config = _attn_config("fp8_scaled", qcp=False, context_len=37)
    assert dsa_configs.dsa_kvp_history_prefill(config) is row_shard
    assert dsa_configs.dsa_kvp_history_rows_sharded(config) is row_shard

    # As DSABackend.__init__ reads the gates.
    backend = _backend(0, workspace_rows=0, qcp=False, index_k_format="fp8_scaled")
    backend._history_prefill = dsa_configs.dsa_kvp_history_prefill(config)
    backend._history_rows_sharded = dsa_configs.dsa_kvp_history_rows_sharded(config)
    backend.kvp_group = config.kvp_group
    backend.kvp_block_granularity = PAGE
    backend.kvp_virtual_block_count = 64
    planned = dsa_history_gather_workspace_bytes(config, max_model_len=37)
    _prepare_fixed_workspaces(
        verify_width=2,
        config=config,
        backend=_router(backend, is_draft=False),
        draft_backend=None,
        uses_paged_state_verify=False,
        is_inkling=False,
        qsa_bf16_scratch=None,
        expected_bytes=planned if row_shard else 0,
    )
    workspace = backend.history_gather_workspace()
    assert (workspace is not None) is row_shard
    _init_history(backend)
    plan = backend.history_prefill_plan()
    assert (plan is not None) is row_shard
    assert (backend.prefill_index_columns() is None) is row_shard
    if row_shard:
        assert plan.rows_sharded


def test_the_draft_refuses_a_workspace_of_another_geometry():
    target = _backend(0, workspace_rows=11, index_k_format="fp8_scaled")
    workspace = target.history_gather_workspace()
    draft = _backend(0, workspace_rows=0, index_k_format="fp8_scaled")
    draft.kv_row_elements = KV_DIM + 2
    with pytest.raises(ValueError, match="geometry mismatch"):
        draft.adopt_history_gather_workspace(workspace)
    draft.kv_row_elements = KV_DIM
    draft.kernel_page_size = 5  # 12 rows are not whole pages of five
    with pytest.raises(ValueError, match="geometry mismatch"):
        draft.adopt_history_gather_workspace(workspace)
    draft.kernel_page_size = PAGE
    # The index-K format is part of the geometry too (the recipe refuses a
    # draft of another format before any leaf exists; this is the leaf's own
    # invariant over the buffer it gathers into).
    draft.index_k_format = "bf16"
    with pytest.raises(ValueError, match="geometry mismatch"):
        draft.adopt_history_gather_workspace(workspace)
    draft.index_k_format = "fp8_scaled"
    draft.adopt_history_gather_workspace(workspace)
    assert draft.history_gather_workspace() is workspace


def _register_rows_leaf(name: str, *, index_k_format: str, takes_rows: bool):
    """A ``dsa_prefill_topk`` leaf of solution ``name`` for the format, with
    or without the workspace-rows feature; registered on any platform."""
    from tokenspeed_kernel.ops.attention.dsa import INDEX_K_WORKSPACE_ROWS_FEATURE
    from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, Priority
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    features = {"batch_invariant"}
    if takes_rows:
        features.add(INDEX_K_WORKSPACE_ROWS_FEATURE)
    spec = KernelSpec(
        name=name,
        family="attention",
        mode="dsa_prefill_topk",
        solution=name,
        format_signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_k_format": frozenset({index_k_format}),
            "index_k_layout": frozenset({"packed"}),
            "page_size": frozenset({PAGE}),
        },
        features=frozenset(features),
        priority=Priority.PORTABLE,
    )
    KernelRegistry.get().register(spec, lambda **kwargs: None)
    return spec.name


@pytest.mark.parametrize("index_k_format", ROW_INDEX_K_FORMATS)
def test_construction_probes_the_rows_leaf_the_sharded_prefill_will_need(
    index_k_format,
):
    """Under query context parallelism the leaf selects, at construction, the
    ``dsa_prefill_topk`` leaf that scores gathered index-K rows of its format
    (the ``index_k_workspace_rows`` feature): a platform without one fails at
    startup with the format named, not in the first sharded prefill."""
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import NoKernelFoundError

    other = "bf16" if index_k_format == "fp8_scaled" else "fp8_scaled"
    rows = _register_rows_leaf(
        "unit_rows", index_k_format=index_k_format, takes_rows=True
    )
    plane = _register_rows_leaf(
        "unit_plane", index_k_format=index_k_format, takes_rows=False
    )
    foreign = _register_rows_leaf("unit_foreign", index_k_format=other, takes_rows=True)
    try:
        backend = _backend(0, workspace_rows=0, index_k_format=index_k_format)
        backend.batch_invariant = True
        spec = SimpleNamespace(index_n_heads=16)
        backend.kernel_solution = "unit_rows"
        backend._probe_history_gather_topk_leaf(spec)
        # A leaf of the format that reads planes only, or a rows leaf of the
        # other format, is no leaf for these rows.
        for solution in ("unit_plane", "unit_foreign"):
            backend.kernel_solution = solution
            with pytest.raises(
                NoKernelFoundError, match=f"index_k_format={index_k_format!r}"
            ):
                backend._probe_history_gather_topk_leaf(spec)
    finally:
        for name in (rows, plane, foreign):
            KernelRegistry.get()._unregister(name)


def test_construction_refuses_mxfp4_under_query_context_parallelism():
    backend = _backend(0, workspace_rows=0, index_k_format="mxfp4")
    backend.batch_invariant = True
    with pytest.raises(ValueError, match="workspace-row order .* 'mxfp4'"):
        backend._probe_history_gather_topk_leaf(SimpleNamespace(index_n_heads=16))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the prefix loops index pages on the GPU"
)
def test_a_dsa_delegate_publishes_lengths_without_prefix_loops(monkeypatch):
    """The DSA leaf's delegate entry publishes the extend lengths and page
    table, the prefix-chunk loops as not planned, which the dense
    chunked-prefix path refuses; the full entry plans them."""
    from tokenspeed.runtime.layers.attention.backends.paged.trtllm_mla import (
        TRTLLMMLABackend,
    )
    from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3AttentionMLA
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # The prefix-chunk capacity a server sets (chunked prefill size x multiplier).
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 32)
    monkeypatch.setitem(global_server_args_dict, "mla_chunk_multiplier", 1)

    delegate = object.__new__(TRTLLMMLABackend)
    delegate.max_context_len = 256
    delegate.device = torch.device("cuda")
    delegate.kernel_page_size = 32
    delegate.is_draft = False

    def lens(values):
        return torch.tensor(values, dtype=torch.int32)

    seq_lens = lens([70, 5]).cuda()
    page_table = torch.arange(16, dtype=torch.int32, device="cuda").view(2, 8)
    extend = dict(
        extend_seq_lens=lens([3, 5]).cuda(),
        extend_seq_lens_cpu=lens([3, 5]),
        extend_prefix_lens=lens([67, 0]).cuda(),
        extend_prefix_lens_cpu=lens([67, 0]),
        extend_with_prefix=True,
        query_shard=None,
        page_table_cpu=None,
    )
    delegate.init_forward_metadata(
        2, 2, seq_lens, page_table, ForwardMode.EXTEND, **extend
    )
    assert delegate.chunked_prefill_metadata.chunked_loop_num > 0

    delegate.init_forward_metadata_without_prefix_loops(
        2, 2, seq_lens, page_table, ForwardMode.EXTEND, **extend
    )
    metadata = delegate.chunked_prefill_metadata
    assert metadata.chunked_loop_num is None
    assert metadata.chunk_kv_indices_list is None
    assert metadata.chunked_seq_len is None
    assert metadata.cu_chunked_seq_len is None
    assert metadata.max_chunk_len_per_loop is None
    assert metadata.extend_prefix_lens_cpu.tolist() == [67, 0]
    assert metadata.extend_seq_lens_cpu.tolist() == [3, 5]
    assert metadata.cum_extend_seq_lens.tolist() == [0, 3, 8]
    assert torch.equal(metadata.page_table, page_table)

    # A real attention module needs weights; its core reads only the backend.
    attention = object.__new__(DeepseekV3AttentionMLA)
    torch.nn.Module.__init__(attention)
    rows = torch.zeros((8, 2, KV_DIM), dtype=torch.bfloat16, device="cuda")
    ctx = SimpleNamespace(attn_backend=delegate)
    with pytest.raises(RuntimeError, match="planned no prefix-chunk loops"):
        attention.forward_normal_chunked_kv_core(rows, rows, rows, ctx, rows)
