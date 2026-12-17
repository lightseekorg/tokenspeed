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

import pytest
import torch
from tokenspeed_kernel.ops.communication._cuda.peer_copy import (
    SPREAD_BYTES,
    CopyEngineWorker,
    SequenceFlags,
    build_copy_schedule,
    load_peer_copy_module,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import is_nvidia

needs_gpu = pytest.mark.skipif(
    not is_nvidia() or current_platform().arch_version < ArchVersion(9, 0),
    reason="The CUDA peer weight store requires Hopper or newer",
)


def _copies():
    # Peer -> (destination, source, bytes): uneven sizes so peers run out of
    # chunks in different rounds.
    return {
        3: [(1_000_000, 50_000_000, 700_000), (9_000_000, 60_000_000, 5)],
        5: [(20_000_000, 70_000_000, 2_100_000)],
        6: [(30_000_000, 80_000_000, 524_288)],
    }


def test_schedule_covers_every_range_in_chunked_peer_rounds():
    ranks = 16
    chunk = SPREAD_BYTES // ranks
    dst, src, size = build_copy_schedule(_copies(), ranks=ranks, rank=2)
    entries = list(zip(dst.tolist(), src.tolist(), size.tolist()))
    assert all(0 < n <= chunk for _, _, n in entries)
    owner = {}
    for peer, items in _copies().items():
        for d, s, n in items:
            owner.update({(d + o, s + o): peer for o in range(0, n, chunk)})
    covered = {}
    for d, s, n in entries:
        covered.setdefault(owner[d, s], []).append((d, s, n))
    for peer, items in _copies().items():
        expected = sorted(
            (d + o, s + o, min(chunk, n - o))
            for d, s, n in items
            for o in range(0, n, chunk)
        )
        assert sorted(covered[peer]) == expected
    # Each round takes one chunk from every peer that still has one, in one fixed order.
    peers = [owner[d, s] for d, s, _ in entries]
    first_round = peers[:3]
    assert sorted(first_round) == [3, 5, 6]
    later = [p for p in peers[3:] if p != 6]
    assert later == [p for p in first_round if p != 6] * 2 + [5, 5]


def test_schedule_order_is_fixed_per_rank_and_differs_across_ranks():
    copies = {
        peer: [(peer << 32, (peer << 32) + (1 << 31), 1 << 20)] for peer in range(1, 16)
    }

    def order(rank):
        dst, _, _ = build_copy_schedule(copies, ranks=16, rank=rank)
        return [d >> 32 for d in dst.tolist()[:15]]

    assert order(0) == order(0)
    assert sorted(order(0)) == list(range(1, 16))
    assert len({tuple(order(rank)) for rank in range(16)}) > 1


@pytest.fixture(params=["auto", "mapped_host"])
def flags(request):
    device = torch.device("cuda", torch.cuda.current_device())
    if request.param == "auto":
        return SequenceFlags.for_device(4, device)
    counters = SequenceFlags(4, device, host_mapped=True)
    assert counters.values.is_pinned()
    return counters


@needs_gpu
def test_sequence_flags_preserve_64_bit_values_across_resets(flags):
    device = torch.device("cuda", torch.cuda.current_device())
    writer, reader = (torch.cuda.Stream(device=device) for _ in range(2))
    assert flags.values.tolist() == [0] * 4
    for cycle in range(2):
        # A resumed store reuses its counters after quiescing both streams.
        flags.values.zero_()
        torch.cuda.synchronize()
        value = (1 << 40) + cycle
        flags.write(3, value, writer)
        flags.wait(3, value, reader)
        flags.write(1, value + 1, reader)
        reader.synchronize()
        assert flags.values.tolist() == [0, value + 1, 0, value]


@needs_gpu
@pytest.mark.parametrize("batch_copies", [1, 5, 4096])
@pytest.mark.parametrize("batch_copy", [False, True])
def test_worker_copies_after_release_and_before_ready_readers(
    flags, batch_copies, batch_copy
):
    if batch_copy and not load_peer_copy_module().supports_batch_copy():
        pytest.skip("Batched copies require driver API 12.8")
    device = torch.device("cuda", torch.cuda.current_device())
    copy_stream, writer, reader = (torch.cuda.Stream(device=device) for _ in range(3))
    src = torch.zeros(3 << 20, dtype=torch.uint8, device=device)
    dst = torch.zeros_like(src)
    seen = torch.empty_like(src)
    pattern = (torch.arange(src.numel(), device=device) % 251).to(torch.uint8)
    worker = CopyEngineWorker(device, copy_stream, batch_copies, batch_copy=batch_copy)
    try:
        schedule = build_copy_schedule(
            {1: [(dst.data_ptr(), src.data_ptr(), src.numel())]}, ranks=64, rank=0
        )
        # 24 chunks: one batch, several full batches plus a short one, or one each.
        assert schedule[2].numel() == 24
        worker.set_layer(7, schedule)
        torch.cuda.synchronize()
        # Every flag wait is enqueued after its write, as the store does.
        with torch.cuda.stream(writer):
            torch.cuda._sleep(200_000_000)
            src.copy_(pattern)
            flags.write(1, 1, writer)
        job = worker.fetch(
            7, flags, wait_index=1, wait_value=1, ready_index=0, ready_value=1
        )
        worker.wait_submitted(job)
        with torch.cuda.stream(reader):
            flags.wait(0, 1, reader)
            seen.copy_(dst)
        torch.cuda.synchronize()
        torch.testing.assert_close(seen, pattern, rtol=0, atol=0)
    finally:
        worker.close()


@needs_gpu
@pytest.mark.parametrize("close_parent_first", [False, True])
def test_shared_stream_endpoints_order_jobs_and_keep_separate_layers(
    close_parent_first,
):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    reader = torch.cuda.Stream(device=device)
    writer = torch.cuda.Stream(device=device)
    source = torch.empty(3 << 20, dtype=torch.uint8, device=device)
    middle = torch.zeros_like(source)
    output = torch.zeros_like(source)
    seen = torch.empty_like(source)
    flags_a = SequenceFlags.for_device(2, device)
    flags_b = SequenceFlags(2, device, host_mapped=True)
    parent = CopyEngineWorker(
        device, stream, 1, batch_copy=load_peer_copy_module().supports_batch_copy()
    )
    child = CopyEngineWorker(device, stream, 5, batch_copy=False)
    parent.set_layer(
        7,
        build_copy_schedule(
            {1: [(middle.data_ptr(), source.data_ptr(), source.numel())]},
            ranks=64,
            rank=0,
        ),
    )
    child.set_layer(
        7,
        build_copy_schedule(
            {1: [(output.data_ptr(), middle.data_ptr(), middle.numel())]},
            ranks=64,
            rank=0,
        ),
    )
    torch.cuda.synchronize()
    try:
        for cycle in range(1, 11):
            with torch.cuda.stream(writer):
                source.fill_(cycle)
                flags_a.write(1, cycle, writer)
            parent.fetch(
                7,
                flags_a,
                wait_index=1,
                wait_value=cycle,
                ready_index=0,
                ready_value=cycle,
            )
            job = child.fetch(
                7, flags_b, wait_index=1, wait_value=0, ready_index=0, ready_value=cycle
            )
            child.wait_submitted(job)
            with torch.cuda.stream(reader):
                flags_b.wait(0, cycle, reader)
                seen.copy_(output)
            torch.cuda.synchronize()
            assert torch.all(seen == cycle).item()
        if close_parent_first:
            parent.close()
            output.zero_()
            torch.cuda.synchronize()
            child.fetch(
                7, flags_b, wait_index=1, wait_value=0, ready_index=0, ready_value=11
            )
            child.close()
            torch.cuda.synchronize()
            assert torch.all(output == 10).item()
        else:
            child.close()
            middle.zero_()
            torch.cuda.synchronize()
            parent.fetch(
                7, flags_a, wait_index=1, wait_value=10, ready_index=0, ready_value=11
            )
            parent.close()
            torch.cuda.synchronize()
            assert torch.all(middle == 10).item()
    finally:
        child.close()
        parent.close()
