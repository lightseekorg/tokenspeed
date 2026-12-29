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

"""KPool prefill plans: what a CUDA build produces, that building one on the
forward thread does not wait for the step in flight, and how a plan's rows
and a decode round's pages are split over attention-TP ranks."""

from __future__ import annotations

import os
import sys
from dataclasses import fields

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.layers.attention.kpool import (  # noqa: E402
    _DECODE_SPLIT_MIN_ROWS,
    _PREFILL_SPLIT_MIN_ROW_POOLS,
    _warm_prefill_tail_write,
    build_kpool_prefill_plan,
    build_kpool_row_share,
    splits_decode_pages,
    splits_prefill_rows,
)

_KPOOL = 4
_ROWS_PER_PAGE = 8


def _inputs(device: str) -> dict:
    # Three requests: a prefix that ends mid-pool, a fresh prompt, and a
    # prefix on a pool boundary, so the plan has completed pools and tails.
    return dict(
        prefix_lens_cpu=torch.tensor([6, 0, 8]),
        extend_lens_cpu=torch.tensor([11, 5, 9]),
        index_block_table=torch.arange(3 * 4, dtype=torch.int32).view(3, 4).to(device),
        request_slots=torch.tensor([2, 0, 1], dtype=torch.int32).to(device),
        kpool=_KPOOL,
        index_rows_per_page=_ROWS_PER_PAGE,
        token_capacity=32,
    )


def _host(value):
    return value.cpu() if isinstance(value, torch.Tensor) else value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_cuda_build_matches_the_host_build_without_waiting():
    expected = build_kpool_prefill_plan(**_inputs("cpu"))
    inputs = _inputs("cuda")
    # The first pinned buffer of a size comes from cudaHostAlloc, which waits.
    build_kpool_prefill_plan(**inputs)
    torch.cuda.synchronize()
    # Hold the stream behind a long kernel: an upload that waits for it
    # returns only after the kernel finished.
    torch.cuda._sleep(1 << 30)
    in_flight = torch.cuda.Event()
    in_flight.record()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        plan = build_kpool_prefill_plan(**inputs)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    assert not in_flight.query()
    torch.cuda.synchronize()
    for field in fields(plan.write):
        got = _host(getattr(plan.write, field.name))
        want = getattr(expected.write, field.name)
        assert torch.equal(got, want), field.name
    for field in fields(plan):
        if field.name == "write":
            continue
        got = _host(getattr(plan, field.name))
        want = getattr(expected, field.name)
        if isinstance(want, torch.Tensor):
            assert torch.equal(got, want), field.name
        else:
            assert got == want, field.name


@pytest.mark.parametrize("tp_size", [2, 3, 4])
def test_row_shares_hand_each_live_row_to_one_rank(tp_size: int):
    plan = build_kpool_prefill_plan(**_inputs("cpu"))
    live = plan.num_prefill_tokens
    owners = {}
    for rank in range(tp_size):
        share = build_kpool_row_share(plan, tp_size=tp_size, tp_rank=rank)
        assert share.rows_per_rank == -(-live // tp_size)
        for index in range(share.rows_per_rank):
            row = index * tp_size + rank
            if row >= live:
                # A padding share row has nothing to select.
                assert share.causal_lens[index] == 0
                assert share.row_starts[index] == share.row_ends[index]
                continue
            owners[row] = rank
            assert share.rows[index] == row
            for name in ("req_ids", "causal_lens", "row_starts", "row_ends"):
                assert getattr(share, name)[index] == getattr(plan, name)[row], name
    assert sorted(owners) == list(range(live))


def test_only_a_long_scored_prefill_splits_its_rows():
    def splits(num_rows: int, max_num_pools: int, tp_size: int = 4) -> bool:
        return splits_prefill_rows(
            num_rows=num_rows,
            max_num_pools=max_num_pools,
            topk_pools=512,
            tp_size=tp_size,
        )

    assert splits(8192, 75_000)
    # The gate weighs rows against the pools each scores: a short chunk over
    # a long prefix splits, as does a long chunk over a short one.
    pools = 75_000
    rows = -(-_PREFILL_SPLIT_MIN_ROW_POOLS // pools)
    assert splits(rows, pools)
    assert not splits(rows - 1, pools)
    assert splits(_PREFILL_SPLIT_MIN_ROW_POOLS // 2048, 2048)
    assert not splits(_PREFILL_SPLIT_MIN_ROW_POOLS // 2048 - 1, 2048)
    # One rank or rows that take every pool keep one selection.
    assert not splits(8192, 75_000, tp_size=1)
    assert not splits(1 << 20, 512)


def test_only_a_wide_enough_decode_round_splits_its_pages():
    rows = _DECODE_SPLIT_MIN_ROWS
    assert splits_decode_pages(num_rows=rows, tp_size=4)
    assert not splits_decode_pages(num_rows=rows - 1, tp_size=4)
    assert not splits_decode_pages(num_rows=96, tp_size=1)


def _reference_plan(starts, lengths, table, slots, kpool, rows_per_page, capacity):
    """The plan written out token by token and pool by pool."""
    token = dict(positions=[], req_ids=[], causal_lens=[], row_starts=[], row_ends=[])
    write = dict(
        pool_req_ids=[],
        pool_n_from_tail=[],
        pool_chunk_src=[],
        pool_tail_logical_base=[],
        pool_write_slots=[],
        tail_req_ids=[],
        tail_chunk_src=[],
        tail_dst_positions=[],
        tail_write_counts=[],
    )
    workspace_slots = []
    chunk_begin = workspace_start = 0
    for req, (start, length) in enumerate(zip(starts, lengths)):
        history_pools = (start + length) // kpool
        for pool in range(history_pools):
            page = int(table[req, pool // rows_per_page])
            workspace_slots.append(page * rows_per_page + pool % rows_per_page)
        for offset in range(length):
            causal = start + offset + 1
            token["positions"].append(causal - 1)
            token["req_ids"].append(req)
            token["causal_lens"].append(causal)
            token["row_starts"].append(workspace_start)
            token["row_ends"].append(workspace_start + causal // kpool)
        # The pools this chunk completes; the first may take tail keys.
        position = start
        while length and (position // kpool + 1) * kpool <= start + length:
            pool = position // kpool
            from_tail = position % kpool if position == start else 0
            page = int(table[req, pool // rows_per_page])
            write["pool_req_ids"].append(req)
            write["pool_n_from_tail"].append(from_tail)
            write["pool_chunk_src"].append(chunk_begin + position - start)
            write["pool_tail_logical_base"].append(pool * kpool)
            write["pool_write_slots"].append(
                page * rows_per_page + pool % rows_per_page
            )
            position = (pool + 1) * kpool
        if length and position < start + length:
            write["tail_req_ids"].append(req)
            write["tail_chunk_src"].append(chunk_begin + position - start)
            write["tail_dst_positions"].append(position)
            write["tail_write_counts"].append(start + length - position)
        chunk_begin += length
        workspace_start += history_pools
    for values in token.values():
        values.extend([0] * (capacity - len(values)))
    return token, write, workspace_slots


@pytest.mark.parametrize("seed", range(6))
def test_plan_matches_the_token_by_token_reference(seed):
    generator = torch.Generator().manual_seed(seed)
    count = int(torch.randint(1, 6, (), generator=generator))
    kpool, rows_per_page = 4, 8
    # Prefixes on and off pool boundaries, empty and pool-spanning extends.
    starts = torch.randint(0, 300, (count,), generator=generator)
    starts[0] = 0
    lengths = torch.randint(0, 70, (count,), generator=generator)
    lengths[-1] = 0 if count > 1 else lengths[-1]
    capacity = int(lengths.sum()) + int(torch.randint(0, 9, (), generator=generator))
    columns = (300 + 70) // kpool // rows_per_page + 1
    table = torch.randperm(count * columns, generator=generator).view(count, columns)
    slots = torch.randperm(8, generator=generator)[:count].to(torch.int32)
    plan = build_kpool_prefill_plan(
        prefix_lens_cpu=starts,
        extend_lens_cpu=lengths,
        index_block_table=table.to(torch.int32),
        request_slots=slots,
        kpool=kpool,
        index_rows_per_page=rows_per_page,
        token_capacity=capacity,
    )
    token, write, workspace = _reference_plan(
        starts.tolist(),
        lengths.tolist(),
        table,
        slots,
        kpool,
        rows_per_page,
        capacity,
    )
    assert plan.num_prefill_tokens == int(lengths.sum())
    assert plan.max_num_pools == int(((starts + lengths) // kpool).max())
    assert plan.query_start_loc.tolist() == [0, *lengths.cumsum(0).tolist()]
    for name, values in token.items():
        assert getattr(plan, name).tolist() == values, name
    for name, values in write.items():
        assert getattr(plan.write, name).tolist() == values, name
    assert plan.pool_workspace_slots.tolist() == workspace
    assert plan.write.request_slots.tolist() == slots.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tail_write_warmup_compiles_the_served_binary_and_writes_nothing():
    """The startup's extends fill whole pools, so warmup writes the tail over
    one inactive row: it must leave every tail as it was and compile the
    binary a plan with tails launches."""
    from unittest.mock import patch

    from tokenspeed_kernel.ops.attention.kpool import kpool_prefill_tail_write
    from tokenspeed_kernel.ops.attention.kpool._triton.cache import (
        _kpool_prefill_tail_write_kernel,
    )

    generator = torch.Generator(device="cuda").manual_seed(3)
    tokens, slots, tail_size = 25, 4, 7
    key = torch.randn((tokens, 128), device="cuda", generator=generator).bfloat16()
    gate = torch.randn((tokens, 128), device="cuda", generator=generator).bfloat16()
    tail_k = torch.randn(
        (slots, tail_size, 128), device="cuda", generator=generator
    ).bfloat16()
    tail_gate = torch.randn_like(tail_k)
    before = (tail_k.clone(), tail_gate.clone())

    _kpool_prefill_tail_write_kernel.device_caches.clear()
    _warm_prefill_tail_write(key, gate, tail_k, tail_gate, _KPOOL)
    torch.cuda.synchronize()
    assert torch.equal(tail_k, before[0]) and torch.equal(tail_gate, before[1])

    write = build_kpool_prefill_plan(**_inputs("cuda")).write
    assert write.tail_write_counts.numel() > 0
    with patch.object(
        _kpool_prefill_tail_write_kernel,
        "_do_compile",
        wraps=_kpool_prefill_tail_write_kernel._do_compile,
    ) as compiles:
        kpool_prefill_tail_write(
            key,
            gate,
            tail_k,
            tail_gate,
            write.tail_chunk_src,
            write.request_slots.index_select(0, write.tail_req_ids.to(torch.int64)),
            write.tail_dst_positions,
            write.tail_write_counts,
            pool_size=_KPOOL,
        )
    assert compiles.call_count == 0
