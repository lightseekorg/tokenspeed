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

"""Prefill page staging preserves virtual-slot identity and causal endpoints."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.ascend_qcp_prefill_workspace import (
    AscendQCPPrefillWorkspaceLayout,
)

from tokenspeed.runtime.layers.attention.ascend_qcp_prefill import (
    AscendQCPPrefill,
    prepare_qcp_prefill_gather_metadata,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement


def prepare_prefill(
    metadata,
    placement,
    *,
    degree,
    rank,
    page_size,
    topk,
    local_cache_pages,
    options,
    page_table_cpu=None,
    query_partition=None
):
    prefill = AscendQCPPrefill(
        layout=options,
        page_size=page_size,
        topk=topk,
        runtime=SimpleNamespace(
            degree=degree, rank=rank, local_rows=local_cache_pages * page_size
        ),
    )
    prefill.prepare_batch_metadata(
        metadata,
        placement,
        page_table_cpu=page_table_cpu,
        query_partition=query_partition,
    )
    return prefill


@dataclass
class PrefillMetadata:
    extend_seq_lens_cpu: torch.Tensor
    extend_prefix_lens_cpu: torch.Tensor
    page_table: torch.Tensor

    @property
    def cum_extend_seq_lens(self):
        return torch.cat(
            (
                torch.zeros(1, dtype=torch.int32),
                self.extend_seq_lens_cpu.int().cumsum(0).int(),
            )
        )

    @property
    def extend_prefix_lens(self):
        return self.extend_prefix_lens_cpu


@pytest.mark.parametrize("degree", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("granularity", [128, 512])
@pytest.mark.parametrize(
    "extends,prefixes",
    [
        ([3, 2], [127, 255]),
        ([129, 0, 257], [0, 260, 127]),
        ([1], [0]),
        ([17, 23], [0, 0]),
        ([16384], [0]),
        ([129, 0, 257], [16384, 260, 127]),
    ],
)
def test_request_pages_and_query_causal_spans(degree, granularity, extends, prefixes):
    page = 128
    per_block = granularity // page
    lengths = [p + n for p, n in zip(prefixes, extends)]
    columns = max((n + page - 1) // page for n in lengths) + 2
    table = torch.full((len(extends), columns), 10000, dtype=torch.int32)
    # Requests share/reorder physical pages; invalid padding must be ignored.
    for request, length in enumerate(lengths):
        count = (length + page - 1) // page
        table[request, :count] = torch.arange(per_block, per_block + count).flip(0)
    metadata = PrefillMetadata(torch.tensor(extends), torch.tensor(prefixes), table)
    last_page = max(
        int(table[i, : (length + page - 1) // page].max())
        for i, length in enumerate(lengths)
        if length
    )
    virtual_blocks = last_page // per_block + 1
    local_capacity = ((virtual_blocks - 2) // degree + 2) * per_block
    plans = [
        prepare_prefill(
            metadata,
            CachePlacement(granularity, virtual_blocks, tuple(range(degree)), rank),
            degree=degree,
            rank=rank,
            page_size=page,
            topk=2048,
            local_cache_pages=local_capacity,
            options=AscendQCPPrefillWorkspaceLayout(
                current_capacity=max(sum(extends), 1),
                null_rows=page,
                history_capacity=sum(
                    (length + page - 1) // page * page for length in lengths
                ),
                degree=1,
                has_index=True,
            ),
        )
        for rank in range(degree)
    ]
    global_pages = {0}
    for plan in plans:
        assert plan.key_row_count == int(plan.key_cu[-1])
        assert plan.key_lengths == tuple(plan.key_cu.diff().tolist())
    for request, length in enumerate(lengths):
        global_pages.update(table[request, : (length + page - 1) // page].tolist())
    caches = [{} for _ in range(degree)]
    for virtual in global_pages:
        block, subpage = divmod(virtual, per_block)
        owner = (block - 1) % degree if block else 0
        physical = ((block - 1) // degree + 1) * per_block + subpage if block else 0
        caches[owner][physical] = torch.arange(page, dtype=torch.int64) + virtual * page
    current_rank_stride = -(-sum(extends) // (degree * page)) * page
    history_rows = page + sum(plans[0].history_counts)
    gathered = torch.zeros(
        (history_rows // page + degree * current_rank_stride // page, page),
        dtype=torch.int64,
    )
    offset = page
    for rank, plan in enumerate(plans):
        slots = plan.history_slots.tolist()
        for local in slots:
            physical, lane = divmod(local, page)
            gathered.view(-1)[offset] = caches[rank][physical][lane]
            offset += 1
    current_values = []
    for request, (prefix, count) in enumerate(zip(prefixes, extends)):
        positions = torch.arange(prefix, prefix + count)
        current_values.extend(
            (
                table[request, positions // page].long() * page + positions % page
            ).tolist()
        )
    for owner, count in enumerate(plans[0].row_counts):
        start = sum(plans[0].row_counts[:owner])
        target = history_rows + owner * current_rank_stride
        gathered.view(-1)[target : target + count] = torch.tensor(
            current_values[start : start + count]
        )
    assert sum(plans[0].row_counts) == sum(extends)
    assert max(plans[0].row_counts) - min(plans[0].row_counts) <= 1
    global_sequence = [
        request for request, count in enumerate(extends) for _ in range(count)
    ]
    global_ends = [
        prefix + i + 1 for prefix, count in zip(prefixes, extends) for i in range(count)
    ]
    for plan in plans:
        active_requests = [
            request
            for request, count in enumerate(extends)
            if sum(extends[:request]) < plan.row_end
            and sum(extends[: request + 1]) > plan.row_start
            and count
        ]
        expected_sequence = [
            active_requests.index(request)
            for request in global_sequence[plan.row_start : plan.row_end]
        ]
        assert plan.query_seq.tolist() == expected_sequence
        assert plan.scan_count.tolist() == [
            min(end, 2048) for end in global_ends[plan.row_start : plan.row_end]
        ]
        assert plan.query_cu[-1] == plan.row_end - plan.row_start
        for compact, request in enumerate(active_requests):
            length = lengths[request]
            positions = torch.arange(length)
            actual = gathered[
                plan.page_table[compact, positions // page].long(), positions % page
            ]
            expected = (
                table[request, positions // page].long() * page + positions % page
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        q_lens = torch.diff(plan.query_cu).tolist()
        k_lens = torch.diff(plan.key_cu).tolist()
        active_requests = [
            request
            for request, count in enumerate(extends)
            if sum(extends[:request]) < plan.row_end
            and sum(extends[: request + 1]) > plan.row_start
            and count
        ]
        for request, qlen, klen in zip(active_requests, q_lens, k_lens):
            offset = sum(extends[:request])
            start = min(max(plan.row_start - offset, 0), extends[request])
            end = min(max(plan.row_end - offset, 0), extends[request])
            assert qlen == end - start
            assert klen == prefixes[request] + end


def test_prefill_rejects_mismatched_request_lengths():
    metadata = PrefillMetadata(
        torch.tensor([2, 3]), torch.tensor([0]), torch.ones(2, 1, dtype=torch.int32)
    )
    with pytest.raises(ValueError, match="request page-table"):
        prepare_prefill(
            metadata,
            None,
            degree=1,
            rank=0,
            page_size=128,
            topk=2048,
            local_cache_pages=8,
            options=AscendQCPPrefillWorkspaceLayout(
                current_capacity=5,
                null_rows=128,
                history_capacity=8192,
                degree=1,
                has_index=True,
            ),
        )


def test_prefill_skips_direct_current_pages_in_history_gather():
    # 4 requests sharing 8 prefix pages (1024 tokens) + 4 distinct current pages each (512 tokens).
    page_size, degree = 128, 8
    prefix_pages = list(range(1, 9))
    table_rows = []
    next_page = 9
    for _ in range(4):
        cur_pages = list(range(next_page, next_page + 4))
        next_page += 4
        table_rows.append(prefix_pages + cur_pages)
    table = torch.tensor(table_rows, dtype=torch.int32)
    metadata = PrefillMetadata(
        torch.tensor([512, 512, 512, 512], dtype=torch.int32),
        torch.tensor([1024, 1024, 1024, 1024], dtype=torch.int32),
        table,
    )
    layout = AscendQCPPrefillWorkspaceLayout(
        current_capacity=2048,
        null_rows=128,
        history_capacity=8192,
        degree=degree,
        has_index=True,
    )
    placement = CachePlacement(128, 64, tuple(range(degree)), 0)
    plan = prepare_prefill(
        metadata,
        placement,
        degree=degree,
        rank=0,
        page_size=page_size,
        topk=2048,
        local_cache_pages=64,
        options=layout,
    )
    # Only the 8 shared prefix pages are gathered; all 16 direct current pages are skipped.
    assert sum(plan.history_counts) == 8 * page_size
    assert plan.current_direct.all()
    assert (plan.patch_slots == -1).all()

    # Default prepare_qcp_prefill_gather_metadata retains current pages for post-write callers.
    _, _, full_counts = prepare_qcp_prefill_gather_metadata(
        table,
        [512, 512, 512, 512],
        [1024, 1024, 1024, 1024],
        placement=placement,
        page_size=page_size,
        local_pages=64,
        degree=degree,
        rank=0,
        layout=layout,
        device="cpu",
        columns=table.shape[1],
    )
    assert sum(full_counts) == (8 + 16) * page_size

    # Mixed aligned + trailing partial page: keep col 0 (prefix) and col 3 (partial), skip cols 1-2.
    partial_table = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    partial_meta = PrefillMetadata(
        torch.tensor([300], dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
        partial_table,
    )
    partial_plan = prepare_prefill(
        partial_meta,
        None,
        degree=1,
        rank=0,
        page_size=128,
        topk=2048,
        local_cache_pages=16,
        options=AscendQCPPrefillWorkspaceLayout(
            current_capacity=512,
            null_rows=128,
            history_capacity=2048,
            degree=1,
            has_index=True,
        ),
    )
    assert sum(partial_plan.history_counts) == 2 * 128
    assert partial_plan.current_direct[:256].all()
    assert not partial_plan.current_direct[256:].any()
    assert (partial_plan.patch_slots[256:] >= 128).all()


def test_prefill_rejects_unsupported_degree_and_page_size_at_init():
    layout = AscendQCPPrefillWorkspaceLayout(
        current_capacity=128,
        null_rows=128,
        history_capacity=1024,
        degree=1,
        has_index=True,
    )
    for bad_degree in (0, 17):
        with pytest.raises(ValueError, match="degree"):
            AscendQCPPrefill(
                layout=layout,
                page_size=128,
                topk=2048,
                runtime=SimpleNamespace(degree=bad_degree, rank=0, local_rows=1024),
            )
    for bad_page in (32, 256):
        with pytest.raises(ValueError, match="page_size"):
            AscendQCPPrefill(
                layout=layout,
                page_size=bad_page,
                topk=2048,
                runtime=SimpleNamespace(degree=8, rank=0, local_rows=1024),
            )
