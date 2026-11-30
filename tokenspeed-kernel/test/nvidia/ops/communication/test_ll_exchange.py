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

On node-local SM100 or SM103 GPUs: every byte value at sizes from one unit to
the capacity, many calls through both parity slots, calls past the point a
32-bit epoch would wrap to the zeroed workspace's, a float gather whose rows
land token-major, ragged float rows whose uncounted units neither travel nor
land, graph replays with fresh inputs and counts, the refusal vote and
argument errors.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.communication.cute_dsl import (
    create_ll_exchange_state,
    cute_dsl_ll_all_gather,
    cute_dsl_ll_all_gather_float_rows,
    cute_dsl_ll_all_gather_floats,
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
                state, words, torch.empty_like(expected), None
            )
            assert torch.equal(got, expected), payload
        # Words then rows, read where they lie: the rows land token-major and
        # each chunk past the words keeps its bytes.
        for lead, tokens, width in (
            (16, 1, 16),
            (4096, 8, 6912),
            (65536, 64, 1152),
            (262144, 64, 6912),
        ):
            words = _bytes(lead, generator, device).view(torch.int32)
            rows = _bytes(tokens * width, generator, device)
            words[::97] = -1
            rows.view(torch.int32)[::89] = -1
            expected = _gathered_float_words(torch.cat((words.view(torch.uint8), rows)))
            out = torch.full_like(expected, 7)
            rows_out = torch.empty(
                (tokens, size, width), dtype=torch.uint8, device=device
            )
            cute_dsl_ll_all_gather_float_rows(
                state, words, rows.view(tokens, width), out, rows_out, None
            )
            assert torch.equal(out[:, :lead], expected[:, :lead]), lead
            assert torch.all(out[:, lead:] == 7), lead
            landed = expected[:, lead:].view(size, tokens, width).transpose(0, 1)
            assert torch.equal(rows_out, landed), lead
        # Ragged rows: only the units holding a rank's counted words travel,
        # with counts that change every call, through both parities.
        shared = torch.Generator(device=device).manual_seed(4000)
        for tokens, rider in ((8, 0), (64, 1152), (8, 6912), (64, 0)):
            for _ in range(5):
                _check_ragged(state, size, generator, shared, tokens, rider)
    # Other dtypes travel as their bytes.
    words = torch.randn(size * 1024, device=device).view(torch.int32)
    got = cute_dsl_ll_all_to_all(state, words, torch.empty_like(words))
    expected = torch.empty_like(words)
    dist.all_to_all_single(expected, words)
    assert torch.equal(got, expected)
    dist.destroy_process_group()


def _ragged_counts(size, tokens, shared, device):
    """Counts every rank draws alike for rows of 2048 words.

    They cover empty, partial, whole and past-whole rows."""
    counts = torch.randint(0, 2200, (size, tokens), device=device, generator=shared)
    counts[:, 0] = 0
    counts[0, -1] = 2048
    return counts.to(torch.int32)


def _sent_words(counts, words):
    """Mark which of every rank's ragged rows' ``words`` words travel.

    Those in the units holding a row's counted words do, and so does every
    rank's first unit."""
    units = (counts.clamp(max=words) + 3) // 4
    sent = torch.arange(words, device=counts.device) // 4 < units[..., None]
    sent[:, 0, :4] = True
    return sent


def _check_ragged(state, size, generator, shared, tokens, rider):
    """Check one ragged gather of ``tokens`` rows of 2048 words.

    ``rider`` bytes of rows ride along. Sent units match NCCL's, and the rest
    keep 7."""
    device = state.device
    counts = _ragged_counts(size, tokens, shared, device)
    words = _bytes(tokens * 8192, generator, device).view(torch.int32)
    words[::97] = -1
    rows = _bytes(tokens * rider, generator, device)
    expected = _gathered_float_words(torch.cat((words.view(torch.uint8), rows)))
    out = torch.full_like(expected, 7)
    if rider:
        rows_out = torch.empty((tokens, size, rider), dtype=torch.uint8, device=device)
        cute_dsl_ll_all_gather_float_rows(
            state, words, rows.view(tokens, rider), out, rows_out, counts
        )
        landed = expected[:, words.numel() * 4 :].view(size, tokens, rider)
        assert torch.equal(rows_out, landed.transpose(0, 1))
    else:
        cute_dsl_ll_all_gather_floats(state, words, out.view(-1), counts)
    got = out[:, : words.numel() * 4].view(torch.int32).view(size, tokens, 2048)
    want = expected[:, : words.numel() * 4].view(torch.int32).view(size, tokens, 2048)
    sent = _sent_words(counts, 2048)
    assert torch.equal(got[sent], want[sent])
    assert torch.all(got[~sent] == 0x07070707)


def _gathered_float_words(payload):
    """NCCL's gather of every rank's ``payload``, as a float gather lands it.

    Returns ``[ranks, bytes]`` with the sentinel word as ``0x7FFFFFFF``.
    """
    expected = torch.empty(
        (dist.get_world_size(), payload.numel()),
        dtype=torch.uint8,
        device=payload.device,
    )
    dist.all_gather_into_tensor(expected, payload)
    words = expected.view(torch.int32)
    words[words == -1] = 0x7FFFFFFF
    return expected


def _graph_replays_fresh_inputs(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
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
    rows_words = _bytes(4096, generator, device)
    rows_in = _bytes(8 * 1152, generator, device)
    words_out = torch.empty(
        (size, rows_words.numel() + rows_in.numel()), dtype=torch.uint8, device=device
    )
    rows_out = torch.empty((8, size, 1152), dtype=torch.uint8, device=device)
    # Ragged rows whose counts change between replays.
    shared = torch.Generator(device=device).manual_seed(5000)
    counts = _ragged_counts(size, 8, shared, device)
    ragged_words = _bytes(8 * 8192, generator, device)
    ragged_out = torch.empty(
        (size, ragged_words.numel() + rows_in.numel()), dtype=torch.uint8, device=device
    )
    ragged_rows = torch.empty_like(rows_out)
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for i in range(len(payloads)):
            cute_dsl_ll_all_gather(state, gather_in[i], gather_out[i])
            cute_dsl_ll_all_to_all(state, a2a_in[i], a2a_out[i])
            cute_dsl_ll_all_gather_floats(state, gather_in[i], float_out[i], None)
        cute_dsl_ll_all_gather_float_rows(
            state, rows_words, rows_in.view(8, 1152), words_out, rows_out, None
        )
        ragged_out.fill_(7)
        cute_dsl_ll_all_gather_float_rows(
            state, ragged_words, rows_in.view(8, 1152), ragged_out, ragged_rows, counts
        )
    for _ in range(3):
        for tensor in gather_in + a2a_in + [rows_words, rows_in, ragged_words]:
            tensor.random_(0, 256, generator=generator)
        counts.copy_(_ragged_counts(size, 8, shared, device))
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
        expected = _gathered_float_words(torch.cat((rows_words, rows_in)))
        assert torch.equal(words_out[:, :4096], expected[:, :4096])
        landed = expected[:, 4096:].view(size, 8, 1152).transpose(0, 1)
        assert torch.equal(rows_out, landed)
        expected = _gathered_float_words(torch.cat((ragged_words, rows_in)))
        lead = ragged_words.numel()
        got = ragged_out[:, :lead].view(torch.int32).view(size, 8, 2048)
        want = expected[:, :lead].view(torch.int32).view(size, 8, 2048)
        sent = _sent_words(counts, 2048)
        assert torch.equal(got[sent], want[sent])
        assert torch.all(got[~sent] == 0x07070707)
        assert torch.equal(ragged_rows, expected[:, lead:].view(size, 8, 1152).transpose(0, 1))  # fmt: skip
    dist.destroy_process_group()


def _lagging_empty_rank(rank, size, rendezvous):
    """A rank whose ragged rows are all empty still holds its peers back.

    Rank 0 starts its calls late and counts no words: its peers must not run
    two calls ahead and overwrite the parity slots it has yet to read."""
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
        timeout_ns=5_000_000_000,
        eligible=True,
    )
    generator = torch.Generator(device=device).manual_seed(6000 + rank)
    shared = torch.Generator(device=device).manual_seed(6000)
    tokens = 8
    counts = torch.randint(1, 2049, (size, tokens), device=device, generator=shared)
    counts = counts.to(torch.int32)
    counts[0] = 0
    calls = [_bytes(tokens * 8192, generator, device) for _ in range(4)]
    expected = [_gathered_float_words(words) for words in calls]
    outs = [torch.full_like(want, 7) for want in expected]
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        torch.cuda._sleep(200_000_000)
    for words, out in zip(calls, outs):
        cute_dsl_ll_all_gather_floats(
            state, words.view(torch.int32), out.view(-1), counts
        )
    torch.cuda.synchronize()
    sent = _sent_words(counts, 2048)
    for out, want in zip(outs, expected):
        got = out.view(torch.int32).view(size, tokens, 2048)
        want = want.view(torch.int32).view(size, tokens, 2048)
        assert torch.equal(got[sent], want[sent])
    dist.destroy_process_group()


def _epochs_skip_zero(rank, size, rendezvous):
    device, group = _init(rank, size, rendezvous)
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=CAP_BYTES,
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
        timeout_ns=TIMEOUT_NS,
        eligible=rank != 1,
    )
    assert refused is None
    unaligned = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES + 8,
        float_cap_bytes=CAP_BYTES,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert unaligned is None
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=4096,
        float_cap_bytes=CAP_BYTES,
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
    # Rows must be 16-byte multiples landing [rows, ranks, width].
    rows = torch.zeros((2, 32), dtype=torch.uint8, device=device)
    words_out = torch.empty((size, 4096 + 64), dtype=torch.uint8, device=device)
    landed = torch.empty((2, size, 32), dtype=torch.uint8, device=device)
    for bad_rows, bad_landed in (
        (rows.view(4, 16)[:, :8], landed),
        (rows, landed.transpose(0, 1)),
        (rows, landed[:, :, :16]),
    ):
        with pytest.raises(ValueError, match="does not serve"):
            cute_dsl_ll_all_gather_float_rows(state, payload, bad_rows, words_out, bad_landed, None)  # fmt: skip
    # Ragged counts are int32 [ranks, rows] that cut the words into whole units.
    counts = torch.zeros((size, 4), dtype=torch.int32, device=device)
    for bad_counts in (
        counts.long(),
        counts[:1],
        torch.zeros((size, 3), dtype=torch.int32, device=device),
        torch.zeros((4, size), dtype=torch.int32, device=device).t(),
    ):
        with pytest.raises(ValueError, match="ragged counts"):
            cute_dsl_ll_all_gather_float_rows(state, payload, rows, words_out, landed, bad_counts)  # fmt: skip
    # A zero float cap allocates no float workspace and serves no float words.
    bytes_only = create_ll_exchange_state(
        group,
        device,
        cap_bytes=CAP_BYTES,
        float_cap_bytes=0,
        timeout_ns=TIMEOUT_NS,
        eligible=True,
    )
    assert bytes_only.float_workspace is None and bytes_only.float_ctrl is None
    assert bytes_only.serves(16, floats=False)
    assert not bytes_only.serves(16, floats=True)
    with pytest.raises(ValueError, match="does not serve"):
        cute_dsl_ll_all_gather_floats(bytes_only, torch.zeros(4, dtype=torch.int32, device=device), torch.empty(4 * size, dtype=torch.int32, device=device), None)  # fmt: skip
    # Caps differing across ranks name the one that differs.
    with pytest.raises(ValueError, match="float_cap_bytes differs"):
        create_ll_exchange_state(
            group,
            device,
            cap_bytes=CAP_BYTES,
            float_cap_bytes=CAP_BYTES * (1 + rank % 2),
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
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
    or not kernel_supported("cute_dsl_ll_all_gather"),
    reason="requires two SM100 or SM103 GPUs",
)


def test_exchange_matches_nccl(tmp_path):
    _spawn(_exchange_matches_nccl, tmp_path)


def test_graph_replays_fresh_inputs(tmp_path):
    _spawn(_graph_replays_fresh_inputs, tmp_path)


def test_a_lagging_rank_with_empty_rows_holds_its_peers(tmp_path):
    _spawn(_lagging_empty_rank, tmp_path)


def test_epochs_skip_the_zeroed_workspace_past_32_bits(tmp_path):
    _spawn(_epochs_skip_zero, tmp_path)


def test_refusals_and_argument_errors(tmp_path):
    _spawn(_refusals, tmp_path)
