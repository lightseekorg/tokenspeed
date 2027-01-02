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
    cute_dsl_ll_all_gather_with_query,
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


def _check_score_query_gather(state, generator):
    for rows, width, dtype in ((3, 48, torch.bfloat16), (37, 576, torch.float32)):
        scores = torch.randn(
            (rows, 512), dtype=dtype, device=state.device, generator=generator
        )
        query = (
            torch.randn((rows, width), device=state.device, generator=generator)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        expected = scores.new_empty((state.ranks, *scores.shape))
        heads = query.new_empty((state.ranks, *query.shape))
        dist.all_gather_into_tensor(expected, scores)
        dist.all_gather_into_tensor(heads, query)
        got = torch.empty_like(expected)
        by_token = query.new_empty((rows, state.ranks, width))
        cute_dsl_ll_all_gather_with_query(state, scores, query, got, by_token)
        assert torch.equal(got, expected)
        assert torch.equal(by_token, heads.transpose(0, 1))
        # A row range of a larger gather: the rows land in place, nothing else changes.
        wider = scores.new_zeros((state.ranks, rows + 5, 512))
        rows_in = wider[:, 2 : 2 + rows]
        cute_dsl_ll_all_gather_with_query(state, scores, query, rows_in, by_token)
        assert torch.equal(rows_in, expected)
        assert not wider[:, :2].any() and not wider[:, 2 + rows :].any()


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
        _check_score_query_gather(state, generator)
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
    # The decode top-k's score gather carries the query rider in its graphs.
    scores = torch.empty((37, 512), device=device)
    query = torch.empty((37, 576), dtype=torch.uint8, device=device)
    scores_out = scores.new_empty((size, *scores.shape))
    query_out = query.new_empty((37, size, 576))
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for i in range(len(payloads)):
            cute_dsl_ll_all_gather(state, gather_in[i], gather_out[i])
            cute_dsl_ll_all_to_all(state, a2a_in[i], a2a_out[i])
            cute_dsl_ll_all_gather_floats(state, gather_in[i], float_out[i])
        cute_dsl_ll_all_gather_with_query(state, scores, query, scores_out, query_out)
    for _ in range(3):
        for tensor in gather_in + a2a_in:
            tensor.random_(0, 256, generator=generator)
        # No rider word is the float gather's sentinel (0xFFFFFFFF).
        query.random_(0, 255, generator=generator)
        scores.normal_(generator=generator)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        expected = scores.new_empty((size, *scores.shape))
        dist.all_gather_into_tensor(expected, scores)
        assert torch.equal(scores_out, expected)
        heads = query.new_empty((size, *query.shape))
        dist.all_gather_into_tensor(heads, query)
        assert torch.equal(query_out, heads.transpose(0, 1))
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
    # Score blocks overlapping across ranks or not contiguous within one are refused.
    scores = torch.zeros((4, 512), device=device)
    query = torch.zeros((4, 16), dtype=torch.uint8, device=device)
    by_token = query.new_empty((4, size, 16))
    overlapping = scores.new_empty((1, 4, 512)).expand(size, 4, 512)
    strided_rows = scores.new_empty((size, 4, 1024))[..., :512]
    for bad in (overlapping, strided_rows):
        with pytest.raises(ValueError, match="does not serve"):
            cute_dsl_ll_all_gather_with_query(state, scores, query, bad, by_token)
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
        _check_score_query_gather(state, generator)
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
