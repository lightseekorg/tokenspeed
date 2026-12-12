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

"""Check the one-hop LL broadcast against NCCL's.

Every bit at payload sizes from one word to the capacity, through the multicast
and the unicast kernels and from any root; thousands of back-to-back calls of
changing sizes, which the root must not run ahead of its peers through; CUDA
graphs replayed in alternating order with fresh inputs and eager calls between
them; calls past the point a 32-bit epoch would wrap to the zeroed workspace's;
ranks that start late; a missing rank, which traps instead of hanging; and the
refusal vote. Runs on node-local GPUs, or as one rank of ``torchrun``
across nodes (e.g. ``torchrun --nnodes 2 --nproc-per-node 4 -m pytest``).
"""

import os
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.communication.cute_dsl import (
    create_ll_broadcast_state,
    cute_dsl_ll_broadcast,
)
from utils import assert_no_cute_compile, kernel_supported

CAP_BYTES = 64 << 10
TIMEOUT_NS = 60_000_000_000
# Whole units, partial final units, a sampler pack (1088 words) and the capacity.
WORDS = (1, 2, 3, 4, 5, 7, 8, 13, 1088, 1091, 4096, CAP_BYTES // 4)
TORCHRUN = "LOCAL_RANK" in os.environ


def _state(gloo, device, *, root=0, multicast=True):
    """A broadcast state over ``gloo``.

    ``multicast=False`` forces the unicast kernel.
    """
    if multicast:
        return create_ll_broadcast_state(
            gloo,
            device,
            root=root,
            cap_bytes=CAP_BYTES,
            timeout_ns=TIMEOUT_NS,
            eligible=True,
        )
    from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import (
        LLBroadcastState,
    )

    return LLBroadcastState(
        gloo,
        device,
        root=root,
        cap_bytes=CAP_BYTES,
        multicast=False,
        timeout_ns=TIMEOUT_NS,
    )


def _calls(state) -> int:
    """The state's device call count."""
    torch.cuda.synchronize()
    return int(state.workspace[:8].view(torch.int64))


def _words(count, seed, device):
    """``count`` int32 words every rank derives alike from ``seed``."""
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(-(2**31), 2**31 - 1, (count,), dtype=torch.int32, device=device, generator=generator)  # fmt: skip


def _matches_nccl(rank, size, device, gloo):
    for root, multicast in ((0, True), (size - 1, True), (0, False)):
        state = _state(gloo, device, root=root, multicast=multicast)
        assert state is not None
        assert multicast or state.multicast_ptr == 0
        generator = torch.Generator(device=device).manual_seed(1000 + rank)
        # The state compiled its call: no payload size compiles another.
        with assert_no_cute_compile():
            for words in WORDS:
                for _ in range(3):
                    payload = torch.randint(-(2**31), 2**31 - 1, (words,), dtype=torch.int32, device=device, generator=generator)  # fmt: skip
                    expected = payload.clone()
                    dist.broadcast(expected, src=root)
                    assert cute_dsl_ll_broadcast(state, payload) is payload
                    assert torch.equal(payload, expected), (root, multicast, words)
        # Other dtypes travel as their bytes, NaN payloads included.
        for dtype, count in ((torch.bfloat16, 4098), (torch.int64, 515), (torch.uint8, 12)):  # fmt: skip
            bits = torch.randint(0, 256, (count * dtype.itemsize,), dtype=torch.uint8, device=device, generator=generator)  # fmt: skip
            payload = bits.view(dtype)
            expected = payload.clone()
            dist.broadcast(expected, src=root)
            cute_dsl_ll_broadcast(state, payload)
            assert torch.equal(payload.view(torch.uint8), expected.view(torch.uint8))
        assert _calls(state) == 3 * len(WORDS) + 3


def _many_calls(rank, size, device, gloo):
    # No collective between calls: a root running ahead would overwrite read slots.
    state = _state(gloo, device)
    sizes = (1088, 3, 16, 4096, 5, 1091, 64, 2048)
    bases = [_words(words, 5000 + i, device) for i, words in enumerate(sizes)]
    buffers = [torch.empty_like(base) for base in bases]
    mismatches = torch.zeros((), dtype=torch.int64, device=device)
    calls = 3000
    for call in range(calls):
        slot = call % len(sizes)
        buffer, expected = buffers[slot], bases[slot] + call
        if rank == state.root:
            buffer.copy_(expected)
        else:
            buffer.fill_(-1)
        cute_dsl_ll_broadcast(state, buffer)
        mismatches += (buffer != expected).sum()
    assert int(mismatches) == 0
    assert _calls(state) == calls


def _alternating_graphs(rank, size, device, gloo):
    # Graphs of several batch sizes share one state, replayed in any order.
    state = _state(gloo, device)
    one = torch.empty(1088, dtype=torch.int32, device=device)
    two = (torch.empty(17, dtype=torch.int32, device=device), torch.empty(545, dtype=torch.int32, device=device))  # fmt: skip
    eager = torch.empty(4096, dtype=torch.int32, device=device)
    graphs = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
    buffers = ((one,), two)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for graph, captured in zip(graphs, buffers, strict=True):
            with torch.cuda.graph(graph, stream=stream):
                for buffer in captured:
                    cute_dsl_ll_broadcast(state, buffer)
    torch.cuda.synchronize()
    generator = torch.Generator().manual_seed(7)
    calls = 0
    with assert_no_cute_compile():
        for replay in range(300):
            which = int(torch.randint(0, 2, (1,), generator=generator))
            expected = [_words(b.numel(), 100 * replay + i, device) for i, b in enumerate(buffers[which])]  # fmt: skip
            for buffer, values in zip(buffers[which], expected, strict=True):
                buffer.copy_(
                    values if rank == state.root else torch.full_like(values, -1)
                )
            graphs[which].replay()
            calls += len(buffers[which])
            for buffer, values in zip(buffers[which], expected, strict=True):
                assert torch.equal(buffer, values), replay
            if replay % 7 == 0:
                values = _words(eager.numel(), 7 + replay, device)
                eager.copy_(values if rank == state.root else -values)
                cute_dsl_ll_broadcast(state, eager)
                calls += 1
                assert torch.equal(eager, values), replay
    assert _calls(state) == calls
    for graph in graphs:
        graph.reset()


def _late_ranks(rank, size, device, gloo):
    # A peer, the root, then a random rank per round starts late; the others wait in the kernel.
    state = _state(gloo, device)
    buffer = torch.empty(1088, dtype=torch.int32, device=device)
    mismatches = torch.zeros((), dtype=torch.int64, device=device)
    generator = torch.Generator().manual_seed(11)
    rounds = [(size - 1, 1_000_000_000), (state.root, 1_000_000_000)]
    for _ in range(48):
        late = int(torch.randint(0, size, (1,), generator=generator))
        rounds.append((late, int(torch.randint(0, 100_000_000, (1,), generator=generator))))  # fmt: skip
    calls = 0
    for index, (late, cycles) in enumerate(rounds):
        dist.barrier()
        if rank == late:
            torch.cuda._sleep(cycles)
        for call in range(32):
            expected = _words(buffer.numel(), 9000 + 100 * index + call, device)
            buffer.copy_(expected if rank == state.root else ~expected)
            cute_dsl_ll_broadcast(state, buffer)
            mismatches += (buffer != expected).sum()
            calls += 1
    assert int(mismatches) == 0
    assert _calls(state) == calls


def _epochs_skip_zero(rank, size, device, gloo):
    # Three calls before the 32-bit epoch wraps: later calls must still wait for the root.
    from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import (
        _broadcast_acks,
    )

    state = _state(gloo, device)
    start = 2**32 - 4
    state.workspace[:8].view(torch.int64).fill_(start)
    acks = _broadcast_acks(size)
    state.workspace[acks : acks + 8 * size].view(torch.int64).fill_(start)
    torch.cuda.synchronize()
    dist.barrier()
    for call, words in enumerate((1088, 5, 4096, 3, 1088, 16)):
        expected = _words(words, 4000 + call, device) | 1
        buffer = expected.clone() if rank == state.root else torch.zeros_like(expected)
        cute_dsl_ll_broadcast(state, buffer)
        assert torch.equal(buffer, expected), call
    assert _calls(state) == start + 6


def _refusals(rank, size, device, gloo):
    # An ineligible rank, a partial-unit capacity or a bad root refuses on every rank.
    for kwargs in (
        {"cap_bytes": CAP_BYTES, "root": 0, "eligible": rank != size - 1},
        {"cap_bytes": CAP_BYTES + 8, "root": 0, "eligible": True},
        {"cap_bytes": CAP_BYTES, "root": size, "eligible": True},
    ):
        assert create_ll_broadcast_state(gloo, device, timeout_ns=TIMEOUT_NS, **kwargs) is None  # fmt: skip
    for name, kwargs in (
        ("cap_bytes", {"cap_bytes": 4096 * (1 + rank % 2), "root": 0}),
        ("root", {"cap_bytes": 4096, "root": rank % 2}),
    ):
        with pytest.raises(ValueError, match=f"{name} differs"):
            create_ll_broadcast_state(gloo, device, timeout_ns=TIMEOUT_NS, eligible=True, **kwargs)  # fmt: skip
    state = create_ll_broadcast_state(
        gloo, device, root=0, cap_bytes=4096, timeout_ns=TIMEOUT_NS, eligible=True
    )
    assert state.serves(4) and state.serves(4096) and state.serves(12)
    assert not state.serves(0) and not state.serves(6) and not state.serves(4100)
    for bad in (
        torch.zeros(4100, dtype=torch.uint8, device=device),
        torch.zeros(6, dtype=torch.uint8, device=device),
        torch.zeros(9, dtype=torch.int32, device=device)[1:],
        torch.zeros(16, 2, dtype=torch.int32, device=device)[:, 0],
    ):
        with pytest.raises(ValueError, match="does not serve"):
            cute_dsl_ll_broadcast(state, bad)
    assert _calls(state) == 0


def _init_spawned(rank, size, rendezvous):
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=300),
        device_id=device,
    )
    gather_fabric_map()
    return device


def _spawned(rank, size, rendezvous, body):
    device = _init_spawned(rank, size, rendezvous)
    body(rank, size, device, dist.new_group(backend="gloo"))
    dist.barrier()
    dist.destroy_process_group()


def _run(body, tmp_path):
    """Run ``body`` on every rank: this torchrun rank, or spawned local GPUs."""
    if TORCHRUN:
        from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group("nccl", device_id=device)
            gather_fabric_map()
        body(dist.get_rank(), dist.get_world_size(), device, dist.new_group(backend="gloo"))  # fmt: skip
        dist.barrier()
        return
    size = min(torch.cuda.device_count(), 8)
    rendezvous = f"file://{tmp_path}/rendezvous"
    mp.spawn(_spawned, args=(size, rendezvous, body), nprocs=size, join=True)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or (not TORCHRUN and torch.cuda.device_count() < 2)
    or not kernel_supported("cute_dsl_ll_broadcast"),
    reason="requires two GPUs that run the LL broadcast kernel",
)


def test_broadcast_matches_nccl(tmp_path):
    _run(_matches_nccl, tmp_path)


def test_back_to_back_calls_never_overwrite_a_slot_being_read(tmp_path):
    _run(_many_calls, tmp_path)


def test_alternating_graph_replays_with_fresh_inputs(tmp_path):
    _run(_alternating_graphs, tmp_path)


def test_late_ranks_are_waited_for(tmp_path):
    _run(_late_ranks, tmp_path)


def test_epochs_skip_the_zeroed_workspace_past_32_bits(tmp_path):
    _run(_epochs_skip_zero, tmp_path)


def test_refusals_and_argument_errors(tmp_path):
    _run(_refusals, tmp_path)


def _missing_rank(rank, size, rendezvous, missing, result_dir):
    # The missing rank never calls after setup: the other's wait must trap, not hang.
    device = _init_spawned(rank, size, rendezvous)
    state = create_ll_broadcast_state(
        dist.new_group(backend="gloo"),
        device,
        root=0,
        cap_bytes=4096,
        timeout_ns=2_000_000_000,
        eligible=True,
    )
    outcome = "idle"
    if rank != missing:
        buffer = torch.zeros(64, dtype=torch.int32, device=device)
        start = time.monotonic()
        # The root's first call ends at once; its second waits for the ack of the first.
        for _ in range(2 if rank == state.root else 1):
            cute_dsl_ll_broadcast(state, buffer)
        try:
            torch.cuda.synchronize()
            outcome = "returned"
        except RuntimeError:
            outcome = f"trapped {time.monotonic() - start:.1f}"
    with open(os.path.join(result_dir, f"rank{rank}"), "w") as f:
        f.write(outcome)
    # A trapped context cannot tear down its communicators.
    os._exit(0)


@pytest.mark.skipif(TORCHRUN, reason="traps end the process: spawned ranks only")
@pytest.mark.parametrize("missing", [0, 1])
def test_a_missing_rank_traps_instead_of_hanging(tmp_path, missing):
    rendezvous = f"file://{tmp_path}/rendezvous"
    mp.spawn(_missing_rank, args=(2, rendezvous, missing, str(tmp_path)), nprocs=2, join=True)  # fmt: skip
    waiting = 1 - missing
    outcome = (tmp_path / f"rank{waiting}").read_text()
    assert (tmp_path / f"rank{missing}").read_text() == "idle"
    assert outcome.startswith("trapped"), outcome
    assert float(outcome.split()[1]) < 30
