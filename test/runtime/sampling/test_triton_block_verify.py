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

"""Block verification on the triton sampler.

Under ``--speculative-rejection-sample-method block`` the triton verifier
gathers each request's recorded draft q by pool slot, builds the target law
from the request's temperature / top-k / top-p, draws the prefix and residual
coins from the request's seed and position, and runs the block verifier.
CPU: the coin kernel is replaced by a stand-in keyed the same way and the
block verifier runs its torch oracle; the GPU tests run the same verify on
device, eagerly and from a captured graph.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# Mostly CPU; the device tests need a GPU.
register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.numerics.torch.sampling import (  # noqa: E402
    torch_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.block_verify import (  # noqa: E402
    torch_block_verify,
)
from tokenspeed_kernel.ops.sampling.triton import TOP_K_DISABLED  # noqa: E402

from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends import triton as tb  # noqa: E402
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

POOL, VOCAB, MAX_BS, N = 8, 64, 4, 4
THRESHOLD = 1.5
SENTINEL = THRESHOLD + 1.0
SLOTS = [2, 5, 7]

ROUTES = {
    "no_filter": tb._SAMPLE_ROUTE_GUMBEL_NO_FILTER,
    "top_k": tb._SAMPLE_ROUTE_GUMBEL_TOP_K,
    "top_k_top_p": tb._SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
    "top_p": tb._SAMPLE_ROUTE_GUMBEL_TOP_P,
    "generic": tb._SAMPLE_ROUTE_GUMBEL_GENERIC,
}


@pytest.mark.parametrize(
    "route, top_k, top_p",
    [
        ("no_filter", [TOP_K_DISABLED] * 3, [1.0] * 3),
        ("top_k", [5, 1, 20], [1.0] * 3),
        ("top_k_top_p", [5, 1, 20], [0.9, 1.0, 0.5]),
        ("top_p", [TOP_K_DISABLED] * 3, [0.9, 1.0, 0.3]),
        ("generic", [TOP_K_DISABLED, 1, 7], [0.95, 1.0, 0.6]),
    ],
)
def test_target_law_is_the_filtered_softmax(route, top_k, top_p):
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(3, VOCAB, generator=gen) * 2
    temperature = torch.tensor([0.7, 1.0, 1.3])
    top_k = torch.tensor(top_k, dtype=torch.int32)
    top_p = torch.tensor(top_p)
    got = tb.block_target_probs(
        logits, temperature, top_k, top_p, sample_route=ROUTES[route], top_k_pad=32
    )
    expected = torch_topk_topp_renorm(
        torch.softmax(logits / temperature[:, None], dim=-1), top_k, top_p
    )
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("route", ["top_k", "generic"])
def test_greedy_rows_are_one_hot_at_the_lowest_index_argmax(route):
    # The token a greedy draft proposes, so exact greedy verify survives ties.
    logits = torch.zeros(2, VOCAB)
    logits[:, [9, 3]] = 5.0
    got = tb.block_target_probs(
        logits,
        torch.ones(2),
        torch.tensor([1, 1], dtype=torch.int32),
        torch.ones(2),
        sample_route=ROUTES[route],
        top_k_pad=32,
    )
    expected = torch.zeros(2, VOCAB)
    expected[:, 3] = 1.0
    assert torch.equal(got, expected)


@requires_gpu
def test_whole_row_routes_capture_past_the_segmented_sort_threshold():
    # rocPRIM's segmented sort synchronizes with the host from 3000 segments on,
    # so one sort over 3072 rows (192 requests at verify window 16) would not
    # capture; the row passes keep each sort below it. The vocabulary must
    # exceed 4096, or torch sorts the rows in place and never reaches that sort.
    rows, vocab = 3072, 8192
    assert tb._TARGET_PROBS_CHUNK_ROWS < 3000 < rows
    logits = torch.randn(rows, vocab, device="cuda")
    temperature = torch.ones(rows, device="cuda")
    top_k = torch.full((rows,), TOP_K_DISABLED, dtype=torch.int32, device="cuda")
    top_p = torch.full((rows,), 0.9, device="cuda")

    def law():
        return tb.block_target_probs(
            logits,
            temperature,
            top_k,
            top_p,
            sample_route=ROUTES["generic"],
            top_k_pad=32,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        want = law()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = law()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def _law_inputs(route: str, rows: int, vocab: int, device: str = "cpu"):
    """Logits and per-row temperature / top-k / top-p that ``route`` admits,
    greedy rows (top_k 1) included on the routes that filter by top-k."""
    gen = torch.Generator().manual_seed(rows)
    logits = torch.randn(rows, vocab, generator=gen) * 3
    temperature = torch.rand(rows, generator=gen) + 0.5
    top_k = torch.full((rows,), TOP_K_DISABLED, dtype=torch.int32)
    top_p = torch.ones(rows)
    if route in ("top_k", "top_k_top_p", "generic"):
        top_k = torch.randint(1, 33, (rows,), generator=gen, dtype=torch.int32)
        top_k[::5] = 1
    if route == "generic":
        top_k[1::3] = TOP_K_DISABLED
    if route in ("top_k_top_p", "top_p", "generic"):
        top_p = torch.rand(rows, generator=gen) * 0.7 + 0.3
        top_p[::4] = 1.0
    return tuple(t.to(device) for t in (logits, temperature, top_k, top_p))


def _assert_passes_build_the_law(route, rows, vocab, device, ref_rows):
    """block_target_probs, into a new tensor and into a caller's buffer, equals
    ``_target_probs_pass`` run over consecutive ``ref_rows``-row slices."""
    logits, temperature, top_k, top_p = _law_inputs(route, rows, vocab, device)
    kwargs = dict(sample_route=ROUTES[route], top_k_pad=32)
    want = torch.cat(
        [
            tb._target_probs_pass(
                logits[start : start + ref_rows],
                temperature[start : start + ref_rows],
                top_k[start : start + ref_rows],
                top_p[start : start + ref_rows],
                **kwargs,
            )
            for start in range(0, rows, ref_rows)
        ]
    )
    got = tb.block_target_probs(logits, temperature, top_k, top_p, **kwargs)
    assert torch.equal(got, want)
    # Into a caller's buffer: written in place, the rows past it untouched.
    buf = torch.full((rows + 3, vocab), SENTINEL, device=device)
    got = tb.block_target_probs(
        logits, temperature, top_k, top_p, out=buf[:rows], **kwargs
    )
    assert got.data_ptr() == buf.data_ptr()
    assert torch.equal(buf[:rows], want)
    assert bool((buf[rows:] == SENTINEL).all())


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("rows", [3, 5, 12])
def test_row_passes_build_the_single_pass_law(monkeypatch, route, rows):
    # Rows are independent: under one pass, exactly one, and three passes
    # whose last one is short build the law one pass over all rows builds.
    monkeypatch.setattr(tb, "_TARGET_PROBS_CHUNK_ROWS", 5)
    _assert_passes_build_the_law(route, rows, VOCAB, "cpu", ref_rows=rows)


@pytest.mark.parametrize(
    "out",
    [
        torch.empty(7, VOCAB),
        torch.empty(6, VOCAB + 1),
        torch.empty(6, VOCAB, dtype=torch.float64),
        torch.empty(VOCAB, 6).t(),
    ],
    ids=["rows", "vocab", "dtype", "strided"],
)
def test_out_must_be_a_contiguous_fp32_buffer_of_the_logits_shape(out):
    logits, temperature, top_k, top_p = _law_inputs("generic", 6, VOCAB)
    with pytest.raises(ValueError, match="out must be contiguous fp32"):
        tb.block_target_probs(
            logits,
            temperature,
            top_k,
            top_p,
            sample_route=ROUTES["generic"],
            top_k_pad=32,
            out=out,
        )


@requires_gpu
@pytest.mark.parametrize("route", ["no_filter", "top_k_top_p"])
def test_device_row_passes_build_the_single_pass_law(route):
    _assert_passes_build_the_law(route, 600, 32768, "cuda", ref_rows=600)


@requires_gpu
def test_device_whole_row_passes_build_each_pass_law():
    # On the GPU, torch.cumsum picks its thread layout from the row count, so
    # the generic route's whole-row top-p cut can move at fp32 rounding between
    # one 600-row pass and 256-row passes, as it does between batch sizes. Each
    # pass's rows, written in place, are still that pass's law bit for bit.
    rows = 600
    assert rows > 2 * tb._TARGET_PROBS_CHUNK_ROWS
    _assert_passes_build_the_law(
        "generic", rows, 32768, "cuda", ref_rows=tb._TARGET_PROBS_CHUNK_ROWS
    )


@requires_gpu
@pytest.mark.parametrize("route", ["no_filter", "generic"])
def test_row_passes_bound_the_temporaries(route):
    # The temporaries are one pass's: four passes take about a quarter of the
    # memory one pass over the same rows takes.
    rows, vocab = 4 * tb._TARGET_PROBS_CHUNK_ROWS, 16384
    logits, temperature, top_k, top_p = _law_inputs(route, rows, vocab, "cuda")
    out = torch.empty(rows, vocab, device="cuda")
    kwargs = dict(sample_route=ROUTES[route], top_k_pad=32, out=out)

    def peak(law) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        law(logits, temperature, top_k, top_p, **kwargs)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    one_pass = peak(tb._target_probs_pass)
    chunked = peak(tb.block_target_probs)
    assert chunked < one_pass / 2
    if route == "no_filter":
        # Only a pass's scaled logits: the softmax goes straight into out.
        assert chunked < 2 * tb._TARGET_PROBS_CHUNK_ROWS * vocab * 4


def _config(device: str) -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device=device,
        enable_packed_verify=False,
    )


def _backend(
    monkeypatch, device: str = "cpu", method: str = "block"
) -> tb.TritonSamplingBackend:
    # The rejection method is read from the server args, like ``numerics``.
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    if device != "cpu":
        return tb.TritonSamplingBackend(_config(device))
    # The backend sizes a scratch buffer by the SM count; there is no GPU here.
    with patch.object(
        torch.cuda,
        "get_device_properties",
        return_value=SimpleNamespace(multi_processor_count=4),
    ):
        return tb.TritonSamplingBackend(_config(device))


def _keyed_coins(req_pool_indices, seed_pool, offsets_pool, coins, final_coins):
    """CPU stand-in for the coin kernel, keyed by seed and position alone."""
    for row, slot in enumerate(req_pool_indices.tolist()):
        key = int(seed_pool[slot]) * 1_000_003 + int(offsets_pool[slot])
        gen = torch.Generator().manual_seed(key)
        coins[row] = torch.rand(coins.shape[1], generator=gen)
        final_coins[row] = torch.rand((), generator=gen)


def _prepare(backend: tb.TritonSamplingBackend, device: str) -> torch.Tensor:
    """A sampled request (top-p), a greedy one and a temperature-only one."""
    params = [
        SamplingParams(temperature=0.8, top_p=0.9),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.2),
    ]
    rids = [f"r{i}" for i in range(len(params))]
    for rid, sp in zip(rids, params):
        sp.resolve_seed(rid)
        sp.normalize(None)
    backend.prepare_step(
        admission_ids=list(range(len(params))),
        request_pool_indices=SLOTS,
        sampling_params_list=params,
        num_tokens_per_req=N,
    )
    return torch.tensor(SLOTS, dtype=torch.int64, device=device)


def _inputs(device: str):
    """Target logits, recorded draft q and candidates drawn from that q."""
    gen = torch.Generator().manual_seed(11)
    bs = len(SLOTS)
    logits = torch.randn(bs * N, VOCAB, generator=gen) * 2
    draft_probs = torch.full((POOL + 1, N, VOCAB), SENTINEL)
    draft_probs[:, -1] = 0.0
    candidates = torch.zeros(bs, N, dtype=torch.int64)
    candidates[:, 0] = torch.randint(VOCAB, (bs,), generator=gen)
    for row, slot in enumerate(SLOTS):
        # Draft logits near the target's, so long prefixes get accepted.
        draft_logits = logits[row * N : row * N + N - 1] + 0.5 * torch.randn(
            N - 1, VOCAB, generator=gen
        )
        q = torch.softmax(draft_logits, dim=-1)
        if row == 1:
            # The greedy request records one-hot q at its argmax drafts.
            q = torch.nn.functional.one_hot(q.argmax(-1), VOCAB).float()
        draft_probs[slot, :-1] = q
        candidates[row, 1:] = torch.multinomial(q, 1, generator=gen).view(-1)
    valid_cache_lengths = torch.arange(100, 100 + POOL + 1, dtype=torch.int32)
    return (
        logits.to(device),
        draft_probs.to(device),
        candidates.to(device),
        valid_cache_lengths.to(device),
    )


def _info(req_pool_indices, valid_cache_lengths, draft_probs) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        draft_probs=draft_probs,
        vocab_size=VOCAB,
        device=req_pool_indices.device,
    )


def _expected(backend, logits, draft_probs, candidates, coins, final_coins):
    """The block verifier's oracle over the backend's pools, on the host."""
    bs = candidates.shape[0]
    rows = torch.tensor(SLOTS).repeat_interleave(N)
    pools = (backend._temperature_pool, backend._top_k_pool, backend._top_p_pool)
    target = tb.block_target_probs(
        logits,
        *(pool[rows.to(pool.device)] for pool in pools),
        sample_route=backend._sample_route,
        top_k_pad=backend._top_k_top_p_pad,
    )
    predicts = torch.full((bs * N,), -1, dtype=torch.int32)
    accept_index = torch.empty((bs, N), dtype=torch.int32)
    accept_length = torch.empty((bs,), dtype=torch.int32)
    torch_block_verify(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_length,
        candidates=candidates.cpu(),
        uniform_samples=coins.cpu(),
        uniform_samples_for_final_sampling=final_coins.cpu(),
        target_probs=target.cpu().view(bs, N, VOCAB).contiguous(),
        draft_probs=draft_probs.cpu()[SLOTS].contiguous(),
        draft_pool_indices=torch.arange(bs, dtype=torch.int32),
        reject_draft_prob_threshold=THRESHOLD,
    )
    return predicts, accept_index, accept_length + 1


def test_verify_runs_the_block_verifier_over_the_recorded_q(monkeypatch):
    monkeypatch.setattr(tb, "block_verify_coins_from_pools", _keyed_coins)
    backend = _backend(monkeypatch)
    req_pool_indices = _prepare(backend, "cpu")
    assert backend._sample_route == tb._SAMPLE_ROUTE_GUMBEL_GENERIC
    logits, draft_probs, candidates, valid_cache_lengths = _inputs("cpu")

    predict, accept_length = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits.clone()),
        _info(req_pool_indices, valid_cache_lengths, draft_probs),
        candidates,
        tree=None,
    )

    bs = len(SLOTS)
    # Coins keyed by each request's seed and first verify position.
    offsets = torch.zeros(POOL + 1, dtype=torch.int64)
    offsets[SLOTS] = valid_cache_lengths[SLOTS].long() + 1
    coins, final_coins = torch.empty(bs, N), torch.empty(bs)
    _keyed_coins(req_pool_indices, backend._seed_pool, offsets, coins, final_coins)
    assert torch.equal(backend._block_coins[:bs], coins)
    assert torch.equal(backend._block_final_coins[:bs], final_coins)

    want_predict, want_index, want_length = _expected(
        backend, logits, draft_probs, candidates, coins, final_coins
    )
    accept_index = backend._accept_index_buf[: bs * N].view(bs, N)
    assert torch.equal(accept_length, want_length)
    assert torch.equal(accept_index, want_index)
    live = want_index >= 0
    assert torch.equal(predict.view(bs, N)[live], want_predict.view(bs, N)[live])
    # The greedy request keeps every draft that matches the target's argmax.
    greedy_drafts = candidates[1, 1:]
    target_argmax = logits[N : 2 * N - 1].argmax(-1)
    matched = int((greedy_drafts == target_argmax).long().cumprod(0).sum())
    assert int(accept_length[1]) == matched + 1


def test_without_recorded_q_verify_refuses_block_verification(monkeypatch):
    backend = _backend(monkeypatch)
    req_pool_indices = _prepare(backend, "cpu")
    logits, _, candidates, valid_cache_lengths = _inputs("cpu")

    with pytest.raises(RuntimeError, match="recorded draft probabilities"):
        backend.verify(
            LogitsProcessorOutput(next_token_logits=logits),
            _info(req_pool_indices, valid_cache_lengths, None),
            candidates,
            tree=None,
        )


@requires_gpu
@pytest.mark.parametrize("method", ["block", "standard"])
def test_shard_warmup_reads_the_recorded_distribution(monkeypatch, method):
    from test.runtime.sampling.test_vocab_shard_sampling import POOL as pool
    from test.runtime.sampling.test_vocab_shard_sampling import VOCAB as vocab
    from test.runtime.sampling.test_vocab_shard_sampling import N as width
    from test.runtime.sampling.test_vocab_shard_sampling import _config as shard_config
    from test.runtime.sampling.test_vocab_shard_sampling import (
        _Group,
        shard_module,
    )

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    group = _Group(width, 17, False)
    monkeypatch.setattr(shard_module, "all_gather_single", group.all_gather_single)
    backend = tb.TritonSamplingBackend(shard_config())
    candidates = torch.zeros(1, width, dtype=torch.int32, device="cuda")
    candidates[0, 1:] = group.whole[:-1].argmax(-1)
    q = torch.zeros(pool + 1, width, vocab, device="cuda")
    q[0, :-1].scatter_(1, candidates[0, 1:, None].long(), 1.0)
    for expected in (width, 1):
        backend.warmup_vocab_shard_sampling(
            group.shard(1),
            candidates,
            draft_q=None,
            with_vocab_mask=True,
            draft_probs=q,
        )
        assert backend._accept_length_buf[0].item() == expected
        q[0, :-1].fill_(3.0)


def test_standard_rejection_allocates_no_block_buffers(monkeypatch):
    backend = _backend(monkeypatch, method="standard")
    assert not backend._block_verify
    assert backend._block_coins is None and backend._block_final_coins is None
    # Standard rejection reads the chain's p' from its own buffer instead.
    assert backend._target_probs is not None


def test_block_verification_allocates_no_standard_target_buffer(monkeypatch):
    backend = _backend(monkeypatch)
    assert backend._block_verify and backend._target_probs is None


def test_standard_rejection_builds_the_whole_row_law_in_its_buffer(monkeypatch):
    # The whole-row route writes p' into the buffer the pool routes write,
    # a pass at a time (12 rows in passes of 5 here).
    monkeypatch.setattr(tb, "_TARGET_PROBS_CHUNK_ROWS", 5)
    backend = _backend(monkeypatch, method="standard")
    req_pool_indices = _prepare(backend, "cpu")
    assert backend._sample_route == tb._SAMPLE_ROUTE_GUMBEL_GENERIC
    logits = _inputs("cpu")[0]

    got = backend._verify_target_probs(logits, req_pool_indices, N)

    assert got.data_ptr() == backend._target_probs.data_ptr()
    rows = torch.tensor(SLOTS).repeat_interleave(N)
    pools = (backend._temperature_pool, backend._top_k_pool, backend._top_p_pool)
    want = tb._target_probs_pass(
        logits,
        *(pool[rows] for pool in pools),
        sample_route=backend._sample_route,
        top_k_pad=backend._top_k_top_p_pad,
    )
    assert torch.equal(got, want)


@requires_gpu
def test_coins_are_keyed_by_seed_and_position():
    seed_pool = torch.tensor([0, 11, 22, 33, 11], dtype=torch.int64, device="cuda")
    offsets_pool = torch.tensor(
        [0, 500, 600, 500, 501], dtype=torch.int64, device="cuda"
    )

    def coins_of(slots):
        slots = torch.tensor(slots, dtype=torch.int32, device="cuda")
        coins = torch.empty(len(slots), N, device="cuda")
        final = torch.empty(len(slots), device="cuda")
        tb.block_verify_coins_from_pools(slots, seed_pool, offsets_pool, coins, final)
        return coins.cpu(), final.cpu()

    coins, final = coins_of([1, 2, 3])
    assert ((coins >= 0) & (coins < 1)).all() and ((final >= 0) & (final < 1)).all()
    # A request's coins do not depend on its batch row or its co-batch.
    alone, alone_final = coins_of([2])
    assert torch.equal(alone[0], coins[1]) and torch.equal(alone_final[0], final[1])
    # Another seed at the same position draws other coins.
    assert not torch.equal(coins[0], coins[2])
    # The residual coin is its own stream, not prefix coin 0.
    assert not torch.equal(final, coins[:, 0])
    # The next step of slot 1's request, one position on, re-verifies rows the
    # step at 500 verified; the verdict at 500 conditioned those rows' coins,
    # so the later step must not read any of them.
    this_step, this_final = coins_of([1])
    next_step, next_final = coins_of([4])
    drawn = torch.cat([this_step[0], this_final])
    assert not torch.isin(torch.cat([next_step[0], next_final]), drawn).any()


@requires_gpu
def test_device_verify_matches_the_host_oracle(monkeypatch):
    backend = _backend(monkeypatch, device="cuda")
    req_pool_indices = _prepare(backend, "cuda")
    logits, draft_probs, candidates, valid_cache_lengths = _inputs("cuda")

    predict, accept_length = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits.clone()),
        _info(req_pool_indices, valid_cache_lengths, draft_probs),
        candidates,
        tree=None,
    )

    bs = len(SLOTS)
    want_predict, want_index, want_length = _expected(
        backend,
        logits,
        draft_probs,
        candidates,
        backend._block_coins[:bs].clone(),
        backend._block_final_coins[:bs].clone(),
    )
    accept_index = backend._accept_index_buf[: bs * N].view(bs, N).cpu()
    assert torch.equal(accept_length.cpu(), want_length)
    assert torch.equal(accept_index, want_index)
    live = want_index >= 0
    assert torch.equal(predict.view(bs, N).cpu()[live], want_predict.view(bs, N)[live])


@requires_gpu
def test_graph_replay_matches_eager(monkeypatch):
    backend = _backend(monkeypatch, device="cuda")
    req_pool_indices = _prepare(backend, "cuda")
    logits, draft_probs, candidates, valid_cache_lengths = _inputs("cuda")
    static_logits = logits.clone()
    info = _info(req_pool_indices, valid_cache_lengths, draft_probs)

    def step():
        return backend.verify(
            LogitsProcessorOutput(next_token_logits=static_logits),
            info,
            candidates,
            tree=None,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        predict, accept_length = step()

    bs = len(SLOTS)
    for scale in (1.0, 0.5):
        fresh = logits * scale
        static_logits.copy_(fresh)
        graph.replay()
        got = (predict.clone(), accept_length.clone())
        static_logits.copy_(fresh)
        want = step()
        assert torch.equal(got[1], want[1])
        live = backend._accept_index_buf[: bs * N].view(bs, N) >= 0
        assert torch.equal(got[0].view(bs, N)[live], want[0].view(bs, N)[live])
