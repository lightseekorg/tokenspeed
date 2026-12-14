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

"""Check the one-hop LL all-gather and all-to-all against NCCL.

On node-local GPUs that run the LL exchange kernels: every byte value at sizes
from one unit to the capacity, many calls through both parity slots, calls past
the point a 32-bit epoch would wrap to the zeroed workspace's, graph replays
with fresh inputs, the refusal vote and argument errors, and the owned-score
region every rank reads in place.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.communication.cute_dsl import (
    create_ll_exchange_state,
    cute_dsl_ll_all_gather,
    cute_dsl_ll_all_gather_floats,
    cute_dsl_ll_all_gather_floats_rider,
    cute_dsl_ll_all_to_all,
)
from utils import assert_no_cute_compile, kernel_supported

CAP_BYTES = 1 << 20
TIMEOUT_NS = 60_000_000_000
SIZES = (16, 48, 4096, 65536, 393232, CAP_BYTES)


def _init(rank, size, rendezvous):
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
    return device, dist.new_group(backend="gloo")


def _bytes(count, generator, device):
    return torch.randint(0, 256, (count,), dtype=torch.uint8, device=device, generator=generator)  # fmt: skip


def _exchange_matches_nccl(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert state is not None
    generator = torch.Generator(device=device).manual_seed(1000 + rank)
    # The state compiled every call: no payload size compiles another.
    with assert_no_cute_compile():
        for payload in SIZES:
            for _ in range(3):
                gather_in = _bytes(payload, generator, device)
                a2a_in = _bytes(size * payload, generator, device)
                expected_gather = torch.empty(size * payload, dtype=torch.uint8, device=device)  # fmt: skip
                expected_a2a = torch.empty_like(expected_gather)
                dist.all_gather_into_tensor(expected_gather, gather_in)
                dist.all_to_all_single(expected_a2a, a2a_in)
                got_gather = cute_dsl_ll_all_gather(
                    state, gather_in, torch.empty_like(expected_gather)
                )
                got_a2a = cute_dsl_ll_all_to_all(
                    state, a2a_in, torch.empty_like(expected_a2a)
                )
                assert torch.equal(got_gather, expected_gather), payload
                assert torch.equal(got_a2a, expected_a2a), payload
        # Float words travel as themselves; only the sentinel word changes, to
        # another NaN.
        for payload in SIZES:
            words = torch.randint(
                -(2**31),
                2**31 - 1,
                (payload // 4,),
                dtype=torch.int32,
                device=device,
                generator=generator,
            )
            words[::97] = -1
            expected = torch.empty(
                size * words.numel(), dtype=torch.int32, device=device
            )
            dist.all_gather_into_tensor(expected, words)
            expected[expected == -1] = 0x7FFFFFFF
            got = cute_dsl_ll_all_gather_floats(
                state, words, torch.empty_like(expected)
            )
            assert torch.equal(got, expected), payload
    # Other dtypes travel as their bytes.
    words = torch.randn(size * 1024, device=device).view(torch.int32)
    got = cute_dsl_ll_all_to_all(state, words, torch.empty_like(words))
    expected = torch.empty_like(words)
    dist.all_to_all_single(expected, words)
    assert torch.equal(got, expected)
    dist.destroy_process_group()


def _graph_replays_fresh_inputs(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    generator = torch.Generator(device=device).manual_seed(2000 + rank)
    payloads = (4096, 65536, 16, 262144)
    gather_in = [_bytes(p, generator, device) for p in payloads]
    a2a_in = [_bytes(size * p, generator, device) for p in payloads]
    gather_out = [torch.empty(size * p, dtype=torch.uint8, device=device) for p in payloads]  # fmt: skip
    a2a_out = [torch.empty(size * p, dtype=torch.uint8, device=device) for p in payloads]  # fmt: skip
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    float_out = [torch.empty(size * p, dtype=torch.uint8, device=device) for p in payloads]  # fmt: skip
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for i in range(len(payloads)):
            cute_dsl_ll_all_gather(state, gather_in[i], gather_out[i])
            cute_dsl_ll_all_to_all(state, a2a_in[i], a2a_out[i])
            cute_dsl_ll_all_gather_floats(state, gather_in[i], float_out[i])
    for _ in range(3):
        for tensor in gather_in + a2a_in:
            tensor.random_(0, 256, generator=generator)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        for i in range(len(payloads)):
            expected = torch.empty_like(gather_out[i])
            dist.all_gather_into_tensor(expected, gather_in[i])
            assert torch.equal(gather_out[i], expected)
            dist.all_to_all_single(expected, a2a_in[i])
            assert torch.equal(a2a_out[i], expected)
            dist.all_gather_into_tensor(expected, gather_in[i])
            words = expected.view(torch.int32)
            words[words == -1] = 0x7FFFFFFF
            assert torch.equal(float_out[i], expected)
    dist.destroy_process_group()


def _epochs_skip_zero(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    # Three calls before a 32-bit epoch would wrap to the zeroed slots' 0: the
    # calls past it must still wait for their peers' stores.
    start = 2**32 - 4
    state.ctrl[0] = start
    generator = torch.Generator(device=device).manual_seed(3000 + rank)
    payloads = (4096, 65536, 16, 4096, 262144, 48)
    for payload in payloads:
        gather_in = _bytes(payload, generator, device) | 1
        a2a_in = _bytes(size * payload, generator, device) | 1
        expected = torch.empty(size * payload, dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(expected, gather_in)
        got = cute_dsl_ll_all_gather(state, gather_in, torch.empty_like(expected))
        assert torch.equal(got, expected), payload
        dist.all_to_all_single(expected, a2a_in)
        got = cute_dsl_ll_all_to_all(state, a2a_in, torch.empty_like(expected))
        assert torch.equal(got, expected), payload
    assert int(state.ctrl[0]) == start + 2 * len(payloads)
    dist.destroy_process_group()


def _refusals(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    # One ineligible rank keeps every rank on its collectives.
    refused = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=rank != 1,
    )
    assert refused is None
    unaligned = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES + 8,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert unaligned is None
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=4096,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert state.serves(4096, floats=False) and not state.serves(4112, floats=False)
    assert not state.serves(24, floats=False) and state.serves(4112, floats=True)
    payload = torch.zeros(4096, dtype=torch.uint8, device=device)
    out = torch.empty(size * 4096, dtype=torch.uint8, device=device)
    for bad_in, bad_out in (
        (torch.zeros(4112, dtype=torch.uint8, device=device), out),
        (payload, out[:-16]),
        (torch.zeros(4097, dtype=torch.uint8, device=device)[1:], out),
    ):
        with pytest.raises(ValueError, match="does not serve"):
            cute_dsl_ll_all_gather(state, bad_in, bad_out)
    with pytest.raises(ValueError, match="does not serve"):
        cute_dsl_ll_all_to_all(state, torch.zeros(size * 4096 + 16, dtype=torch.uint8, device=device), out)  # fmt: skip
    # A zero float cap allocates no float workspace and serves no float words.
    bytes_only = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=0,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert bytes_only.float_workspace is None and bytes_only.float_ctrl is None
    assert bytes_only.serves(16, floats=False)
    assert not bytes_only.serves(16, floats=True)
    with pytest.raises(ValueError, match="does not serve"):
        cute_dsl_ll_all_gather_floats(bytes_only, torch.zeros(4, dtype=torch.int32, device=device), torch.empty(4 * size, dtype=torch.int32, device=device))  # fmt: skip
    # Caps differing across ranks name the one that differs.
    with pytest.raises(ValueError, match="float_cap_bytes differs"):
        create_ll_exchange_state(
            group,
            device,
            cap_bytes=CAP_BYTES,
            float_cap_bytes=CAP_BYTES * (1 + rank % 2),
            score_cap_bytes=0,
            timeout_ns=TIMEOUT_NS,
            eligible=True,
        )
    dist.destroy_process_group()


def _spawn(target, tmp_path):
    size = min(torch.cuda.device_count(), 8)
    size = 8 if size >= 8 else 4 if size >= 4 else 2
    mp.spawn(target, args=(size, f"file://{tmp_path}/rendezvous"), nprocs=size, join=True)  # fmt: skip


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not kernel_supported("cute_dsl_ll_all_gather"),
    reason="requires two GPUs that run the LL exchange kernels",
)


def test_exchange_matches_nccl(tmp_path):
    _spawn(_exchange_matches_nccl, tmp_path)


def test_graph_replays_fresh_inputs(tmp_path):
    _spawn(_graph_replays_fresh_inputs, tmp_path)


def test_epochs_skip_the_zeroed_workspace_past_32_bits(tmp_path):
    _spawn(_epochs_skip_zero, tmp_path)


def _rider_rows_land_token_major(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=8 * CAP_BYTES,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
        score_cap_bytes=0,
    )
    generator = torch.Generator(device=device).manual_seed(5000 + rank)
    # Sizes alone decide, so every rank declines alike and the caller gathers instead.
    assert state.serves_rider(
        8 * 8192 + 8 * 6912, rows=8, row_bytes=6912, pitch_bytes=128 * 576
    )
    for payload, rows, row_bytes, pitch in (
        (16 + 2 * 8, 2, 8, size * 16),  # rows of 8 bytes
        (48 + 5 * 64, 5, 64, size * 64 + 8),  # a pitch that is not whole units
        (48 + 5 * 64, 5, 64, size * 64 - 16),  # a pitch short of every rank's row
        (80, 1 << 20, 0, 1 << 16),  # empty rows
        (16 + (1 << 16) * 16, 1 << 16, 16, 1 << 19),  # past the 32-bit zeroing bound
    ):
        assert not state.serves_rider(
            payload, rows=rows, row_bytes=row_bytes, pitch_bytes=pitch
        )
    with pytest.raises(ValueError):
        cute_dsl_ll_all_gather_floats_rider(
            state,
            _bytes(64, generator, device),
            torch.empty(size * 48, dtype=torch.uint8, device=device),
            torch.empty((), dtype=torch.uint8, device=device),
            16,
        )
    # (rows, head bytes, row bytes, pitch): K3.1 at 8 and 512 rows, and an unpadded pitch.
    cases = (
        (8, 8 * 8192, 6912, 128 * 576),
        (512, 512 * 8192, 6912, 128 * 576),
        (5, 48, 64, size * 64),
    )
    inputs, outs, rows_outs = [], [], []
    for rows, head, row_bytes, pitch in cases:
        inputs.append(_bytes(head + rows * row_bytes, generator, device))
        outs.append(torch.empty(size * head, dtype=torch.uint8, device=device))
        rows_outs.append(torch.full((rows, pitch), 7, dtype=torch.uint8, device=device))
    small = _bytes(4096, generator, device)
    small_out = torch.empty(size * 4096, dtype=torch.uint8, device=device)

    def calls():
        for (rows, head, row_bytes, pitch), x, out, rows_out in zip(cases, inputs, outs, rows_outs):  # fmt: skip
            cute_dsl_ll_all_gather_floats_rider(state, x, out, rows_out, row_bytes)
            cute_dsl_ll_all_gather_floats(state, small, small_out)

    def check():
        for (rows, head, row_bytes, pitch), x, out, rows_out in zip(cases, inputs, outs, rows_outs):  # fmt: skip
            gathered = torch.empty(size * x.numel(), dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(gathered, x)
            words = gathered.view(torch.int32)
            words[words == -1] = 0x7FFFFFFF
            gathered = gathered.view(size, -1)
            assert torch.equal(out.view(size, head), gathered[:, :head]), rows
            expected = torch.zeros(rows, pitch, dtype=torch.uint8, device=device)
            ranks_rows = gathered[:, head:].view(size, rows, row_bytes).transpose(0, 1)
            expected[:, : size * row_bytes] = ranks_rows.reshape(rows, -1)
            assert torch.equal(rows_out, expected), rows

    with assert_no_cute_compile():
        for _ in range(2):
            for x in inputs:
                x.random_(0, 256, generator=generator)
            calls()
            torch.cuda.synchronize()
            check()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            calls()
        for _ in range(3):
            for x in inputs:
                x.random_(0, 256, generator=generator)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            check()
    del graph
    dist.destroy_process_group()


def test_rider_rows_land_token_major(tmp_path):
    _spawn(_rider_rows_land_token_major, tmp_path)


def _exchange_without_multicast(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        score_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert state is not None
    assert state.multicast_ptr == 0
    assert state.float_multicast_ptr == 0
    generator = torch.Generator(device=device).manual_seed(2000 + rank)
    # Unicast variants must be precompiled at init even when multicast was
    # requested and rendezvous returned a null multicast_ptr.
    with assert_no_cute_compile():
        for payload in (16, 4096, 65536):
            gather_in = _bytes(payload, generator, device)
            a2a_in = _bytes(size * payload, generator, device)
            expected_gather = torch.empty(
                size * payload, dtype=torch.uint8, device=device
            )
            expected_a2a = torch.empty_like(expected_gather)
            dist.all_gather_into_tensor(expected_gather, gather_in)
            dist.all_to_all_single(expected_a2a, a2a_in)
            got_gather = cute_dsl_ll_all_gather(
                state, gather_in, torch.empty_like(expected_gather)
            )
            got_a2a = cute_dsl_ll_all_to_all(
                state, a2a_in, torch.empty_like(expected_a2a)
            )
            assert torch.equal(got_gather, expected_gather), payload
            assert torch.equal(got_a2a, expected_a2a), payload

            words = torch.randint(
                -(2**31),
                2**31 - 1,
                (payload // 4,),
                dtype=torch.int32,
                device=device,
                generator=generator,
            )
            words[::97] = -1
            expected_floats = torch.empty(
                size * words.numel(), dtype=torch.int32, device=device
            )
            dist.all_gather_into_tensor(expected_floats, words)
            expected_floats[expected_floats == -1] = 0x7FFFFFFF
            got_floats = cute_dsl_ll_all_gather_floats(
                state, words, torch.empty_like(expected_floats)
            )
            assert torch.equal(got_floats, expected_floats), payload
    dist.destroy_process_group()


def test_refusals_and_argument_errors(tmp_path):
    _spawn(_refusals, tmp_path)


def test_exchange_without_multicast_matches_nccl(tmp_path, monkeypatch):
    """Real rendezvous with multicast disabled falls back cleanly to unicast."""
    monkeypatch.setenv("TORCH_SYMM_MEM_DISABLE_MULTICAST", "1")
    _spawn(_exchange_without_multicast, tmp_path)


def _ordinary_allocated(device) -> int:
    """Bytes of live blocks in ordinary Torch CUDA allocator segments."""
    return sum(
        block["size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    )


def _owned_score_region(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    states = {}
    allocated = {}
    # The first state also compiles; the next two differ only in the region.
    for score_cap in (-1, 0, 4096):
        before = _ordinary_allocated(device)
        states[score_cap] = create_ll_exchange_state(
            group,
            device,
            cap_bytes=CAP_BYTES,
            float_cap_bytes=CAP_BYTES,
            score_cap_bytes=max(score_cap, 0),
            timeout_ns=TIMEOUT_NS,
            eligible=True,
        )
        allocated[score_cap] = _ordinary_allocated(device) - before
    # The region and its address table take no ordinary allocator storage.
    assert allocated[4096] == allocated[0], allocated
    assert states[0].scores(16) is None
    state = states[4096]
    assert state.scores(4096 + 16) is None
    local, peers = state.scores(4096)
    local.copy_(torch.full((4096,), rank + 1, dtype=torch.uint8, device=device))
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    # Every rank's address names that rank's scores: read through the peer's
    # mapping at the same place, they hold the peer's bytes.
    assert peers.shape == (size,) and peers.dtype == torch.int64
    offset = local.data_ptr() - state.float_workspace.data_ptr()
    for peer, (address, base) in enumerate(
        zip(peers, state.float_handle.buffer_ptrs, strict=True)
    ):
        assert int(address) == base + offset
        mapped = state.float_handle.get_buffer(peer, (4096,), torch.uint8, offset)
        assert bool((mapped == peer + 1).all()), peer
    dist.barrier(group=group)
    dist.destroy_process_group()


def test_owned_score_region_names_every_ranks_scores(tmp_path):
    _spawn(_owned_score_region, tmp_path)
