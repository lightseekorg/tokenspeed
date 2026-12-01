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

"""Row layout behavior, independent of distributed execution."""

import sys
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.execution.query_shard import QueryShardInputs, QueryShardPlan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("lengths", [[], [1], [2, 1, 3], [17, 9, 31], [32, 48]])
def test_row_payloads_survive_sharding_and_selected_row_gathers(size, lengths):
    total = sum(lengths)
    plans = [
        QueryShardInputs.from_plan(
            plan=QueryShardPlan.from_forward(
                total_tokens=total, input_lengths=lengths, size=size, rank=rank
            ),
            input_lengths=lengths,
            device="cpu",
        )
        for rank in range(size)
    ]
    # Unique payloads expose a wrong row even when request lengths coincide.
    span = torch.arange(total * 3, dtype=torch.int64).reshape(total, 3)
    local = [span[p.local_row_ids] for p in plans]
    gathered = torch.cat(local)
    assert sorted(torch.cat([p.local_row_ids for p in plans]).tolist()) == list(
        range(total)
    )
    # Select a noncontiguous, reversed subset, as consumers need not request
    # rows in rank order or span order.
    selected = torch.arange(total, dtype=torch.int64)[::2].flip(0)
    splits = [p.split_rows(selected) for p in plans]
    selected_gather = torch.cat([x[s.local_ids] for x, s in zip(local, splits)])
    sampled = torch.cumsum(torch.tensor(lengths, dtype=torch.int64), 0) - 1
    sampled_gather = torch.cat([x[p.local_sampled_index] for x, p in zip(local, plans)])
    for p, split in zip(plans, splits):
        assert torch.equal(p.to_span_order(gathered), span)
        assert torch.equal(p.to_gather_order(span), gathered)
        assert torch.equal(selected_gather[split.to_rows_order], span[selected])
        assert torch.equal(sampled_gather[p.sampled_to_request], span[sampled])
        assert split.rows_per_rank == splits[0].rows_per_rank


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_successive_row_selections_keep_their_gather_order(size, device):
    lengths = [5, 1, 9]
    plans = [
        QueryShardInputs.from_plan(
            plan=QueryShardPlan.from_forward(
                total_tokens=sum(lengths), input_lengths=lengths, size=size, rank=rank
            ),
            input_lengths=lengths,
            device=device,
        )
        for rank in range(size)
    ]
    span = torch.arange(sum(lengths) * 3, device=device).reshape(-1, 3)
    local = [span[p.local_row_ids] for p in plans]
    selections = [
        torch.tensor(rows, dtype=torch.int64)
        for rows in ([14, 0, 6, 2], [], [1, 8, 13])
    ]
    # Keep the earlier results alive while the same plans split other rows.
    splits = [[p.split_rows(rows) for p in plans] for rows in selections]
    for rows, selection_splits in zip(selections, splits):
        gathered = torch.cat(
            [shard[s.local_ids.to(device)] for shard, s in zip(local, selection_splits)]
        )
        for split in selection_splits:
            assert torch.equal(
                gathered[split.to_rows_order.to(device)], span[rows.to(device)]
            )


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_equal_segments_balance_causal_visible_key_work_per_request(size):
    # A row at position i sees prefix + i + 1 keys. Each rank's early/late
    # pair has equal total work when the request divides into equal segments.
    lengths = [4 * size, 6 * size]
    prefix_lengths = [0, 101]
    costs = torch.cat(
        [torch.arange(p + 1, p + n + 1) for p, n in zip(prefix_lengths, lengths)]
    )
    per_rank = []
    for rank in range(size):
        plan = QueryShardInputs.from_plan(
            plan=QueryShardPlan.from_forward(
                total_tokens=sum(lengths), input_lengths=lengths, size=size, rank=rank
            ),
            input_lengths=lengths,
            device="cpu",
        )
        per_rank.append(costs[plan.local_row_ids].sum().item())
    assert len(set(per_rank)) == 1


@pytest.mark.parametrize("size", [1, 2, 4, 8])
@pytest.mark.parametrize("kept", [[0, 2, 5, 6, 10, 11, 14], [], [14]])
def test_retained_rows_keep_their_original_owner(size, kept):
    lengths = [6, 9]
    kept = torch.tensor(kept, dtype=torch.int64)
    retained_lengths = [int((kept < 6).sum()), int((kept >= 6).sum())]
    samples = torch.arange(kept.numel(), dtype=torch.int64)[::2]
    span = torch.arange(45).reshape(15, 3)
    pieces, outputs = [], []
    for rank in range(size):
        parent = QueryShardInputs.from_plan(
            plan=QueryShardPlan.from_forward(
                total_tokens=15, input_lengths=lengths, size=size, rank=rank
            ),
            input_lengths=lengths,
            device="cpu",
        )
        child = parent.select_rows(
            kept, input_lengths=retained_lengths, sampled_rows=samples
        )
        local = span[parent.local_row_ids][parent.split_rows(kept).local_ids]
        assert torch.equal(local, span[kept][child.local_row_ids])
        pieces.append(local)
        outputs.append(local[child.local_sampled_index])
        for start, stop in ((0, 6), (6, 15), (2, 11), (0, 0)):
            lo, hi = parent.local_bounds(start, stop)
            wanted = parent.local_row_ids[
                (parent.local_row_ids >= start) & (parent.local_row_ids < stop)
            ]
            assert torch.equal(parent.local_row_ids[lo:hi], wanted)
    assert torch.equal(child.to_span_order(torch.cat(pieces)), span[kept])
    assert torch.equal(
        torch.cat(outputs)[child.sampled_to_request], span[kept][samples]
    )


@pytest.mark.parametrize("size", [1, 2, 8])
@pytest.mark.parametrize("lengths", [[], [1], [2, 1, 3], [17, 9, 31]])
def test_host_layout_contains_only_counts(size, lengths):
    from dataclasses import fields

    for rank in range(size):
        plan = QueryShardPlan.from_forward(
            total_tokens=sum(lengths), input_lengths=lengths, size=size, rank=rank
        )
        for field in fields(plan):
            value = getattr(plan, field.name)
            assert type(value) is int or (
                type(value) is tuple and all(type(count) is int for count in value)
            )
        inputs = QueryShardInputs.from_plan(
            plan=plan, input_lengths=lengths, device="cpu"
        )
        assert inputs.plan is plan
        assert plan.total_rows == sum(lengths)
        assert plan.max_rows == max(plan.row_counts)
        assert plan.all_equal == (len(set(plan.row_counts)) == 1)
        assert plan.sampled_rows_total == len(lengths)
        assert plan.local_sampled_rows == inputs.local_sampled_index.numel()
        # The six device views share one transfer/allocation, even on empty ranks.
        storage = inputs.span_to_gather.untyped_storage()
        for tensor in (
            inputs.local_row_ids,
            inputs.gather_to_span,
            inputs.local_index_of_row,
            inputs.local_sampled_index,
            inputs.sampled_to_request,
        ):
            assert tensor.untyped_storage().data_ptr() == storage.data_ptr()


def test_input_lengths_must_describe_the_supplied_plan():
    plan = QueryShardPlan.from_forward(
        total_tokens=9, input_lengths=[4, 5], size=2, rank=0
    )
    with pytest.raises(ValueError, match="does not match input lengths"):
        QueryShardInputs.from_plan(plan=plan, input_lengths=[5, 4], device="cpu")


@pytest.mark.parametrize(
    "counts",
    [
        {"row_counts": (4, 5), "local_rows_per_request": (2, 2)},
        {"local_rows_per_request": (3, 2)},
        {"sampled_rows_per_rank": (1, 1)},
    ],
)
def test_supplied_plan_counts_are_validated(counts):
    from dataclasses import replace

    plan = QueryShardPlan.from_forward(
        total_tokens=9, input_lengths=[4, 5], size=2, rank=0
    )
    with pytest.raises(
        ValueError, match="query shard plan does not match input lengths"
    ):
        QueryShardInputs.from_plan(
            plan=replace(plan, **counts), input_lengths=[4, 5], device="cpu"
        )


def test_empty_sampled_counts_rejected():
    with pytest.raises(ValueError, match="sampled_rows_per_rank must name every rank"):
        QueryShardPlan(
            size=1,
            rank=0,
            row_counts=(0,),
            local_rows_per_request=(),
            sampled_rows_per_rank=(),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"size": True},
        {"rank": torch.tensor(0)},
        {"row_counts": (torch.tensor(2),)},
        {"local_rows_per_request": [2]},
        {"sampled_rows_per_rank": (True,)},
    ],
)
def test_plan_rejects_non_integer_or_mutable_counts(changes):
    from dataclasses import replace

    plan = QueryShardPlan.from_forward(
        total_tokens=2, input_lengths=[2], size=1, rank=0
    )
    with pytest.raises(TypeError):
        replace(plan, **changes)


def test_sampled_rows_cannot_exceed_owned_rows():
    with pytest.raises(ValueError, match="sampled rows cannot exceed"):
        QueryShardPlan(2, 0, (1, 0), (1,), (0, 1))


def test_staging_reuses_storage_for_different_zigzag_layouts():
    out = torch.empty(40, dtype=torch.int64)
    for lengths in ([8], [3, 2], [1]):
        inputs = QueryShardInputs.from_forward(
            total_tokens=sum(lengths),
            input_lengths=lengths,
            size=2,
            rank=1,
            device="cpu",
            out=out,
        )
        expected = QueryShardInputs.from_plan(
            plan=QueryShardPlan.from_forward(
                total_tokens=sum(lengths), input_lengths=lengths, size=2, rank=1
            ),
            input_lengths=lengths,
            device="cpu",
        )
        for name in (
            "local_row_ids",
            "gather_to_span",
            "span_to_gather",
            "local_index_of_row",
            "local_sampled_index",
            "sampled_to_request",
        ):
            view = getattr(inputs, name)
            assert view.untyped_storage().data_ptr() == out.data_ptr()
            assert torch.equal(view, getattr(expected, name))


@pytest.mark.parametrize("factory", [QueryShardPlan, QueryShardInputs])
@pytest.mark.parametrize("field", ["total_tokens", "input_lengths", "size", "rank"])
@pytest.mark.parametrize("invalid", [1.9, True, 1.0, torch.tensor(1)])
def test_forward_factories_require_integer_dimensions(factory, field, invalid):
    kwargs = {"total_tokens": 1, "input_lengths": [1], "size": 2, "rank": 1}
    kwargs[field] = [invalid] if field == "input_lengths" else invalid
    if factory is QueryShardInputs:
        kwargs["device"] = "cpu"
    with pytest.raises(TypeError, match="must be integers"):
        factory.from_forward(**kwargs)


@pytest.mark.parametrize("factory", [QueryShardPlan, QueryShardInputs])
def test_forward_factories_accept_integer_scalars(factory):
    import numpy as np

    kwargs = {
        "total_tokens": np.int32(1),
        "input_lengths": [np.int64(1)],
        "size": np.int64(2),
        "rank": np.int32(0),
    }
    if factory is QueryShardInputs:
        kwargs["device"] = "cpu"
    result = factory.from_forward(**kwargs)
    assert result.row_counts == (1, 0)


def test_nonempty_span_requires_a_request_even_on_an_empty_rank():
    with pytest.raises(ValueError, match="per-request row counts"):
        QueryShardPlan(2, 1, (7, 0), (), (0, 0))
    assert QueryShardPlan(2, 1, (0, 0), (), (0, 0)).total_rows == 0
    assert QueryShardPlan(2, 1, (0, 0), (0,), (0, 0)).total_rows == 0


def test_indexed_cpu_output_uses_the_same_device_as_its_allocation():
    out = torch.empty(6, dtype=torch.int64, device="cpu:0")
    args = {
        "total_tokens": 1,
        "input_lengths": [1],
        "size": 1,
        "rank": 0,
        "device": "cpu:0",
    }
    shard = QueryShardInputs.from_forward(**args, out=out)
    assert shard.local_row_ids.data_ptr() == out.data_ptr()
    with pytest.raises(ValueError, match="wrong device"):
        QueryShardInputs.from_forward(**args, out=torch.empty_like(out, device="meta"))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_unindexed_cuda_rejects_an_output_on_another_device():
    with torch.cuda.device(0):
        out = torch.empty(6, dtype=torch.int64, device="cuda:1")
        for device in ("cuda", "cuda:0"):
            with pytest.raises(ValueError, match="wrong device"):
                QueryShardInputs.from_forward(
                    total_tokens=1,
                    input_lengths=[1],
                    size=1,
                    rank=0,
                    device=device,
                    out=out,
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA streams")
def test_growing_packed_indices_preserves_outstanding_reads_on_another_stream():
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    lengths = [64, 1]  # Rank zero owns rows and sampled rows.
    args = {
        "total_tokens": sum(lengths),
        "input_lengths": lengths,
        "size": 2,
        "rank": 0,
    }
    names = (
        "local_row_ids",
        "gather_to_span",
        "span_to_gather",
        "local_index_of_row",
        "local_sampled_index",
        "sampled_to_request",
    )
    expected = QueryShardInputs.from_forward(**args, device="cpu")
    saver = TorchMemorySaverAdapter.create(False, device="cuda")
    warmup, serving = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(warmup):
        buffers = InputBuffers(2, 130, 0, device="cuda")
        old = buffers.prepare_query_shard(**args, memory_saver_adapter=saver)
        capacity = (
            old.local_row_ids.untyped_storage().nbytes()
            // old.local_row_ids.element_size()
        )
    with torch.cuda.stream(serving):
        serving.wait_stream(warmup)
        observed = [torch.empty_like(getattr(old, name)) for name in names]
        # Prime device and pinned-host allocations so first-use allocation
        # during growth cannot synchronize away the pending read.
        scratch = torch.empty(4 * 130 + 2, dtype=torch.int64, device="cuda")
        growth = {"total_tokens": 130, "input_lengths": [130], "size": 2, "rank": 0}
        QueryShardInputs.from_forward(**growth, device="cuda", out=scratch)
        serving.synchronize()
        del scratch
        torch.cuda._sleep(200_000_000)
        for dest, name in zip(observed, names):
            dest.copy_(getattr(old, name))
        buffers.prepare_query_shard(**growth, memory_saver_adapter=saver)
        del old
    with torch.cuda.stream(warmup):
        pressure = [
            torch.full((capacity,), -1, device="cuda", dtype=torch.int64)
            for _ in range(16)
        ]
    serving.synchronize()
    warmup.synchronize()
    for actual, name in zip(observed, names):
        assert torch.equal(actual.cpu(), getattr(expected, name))
    del pressure


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
