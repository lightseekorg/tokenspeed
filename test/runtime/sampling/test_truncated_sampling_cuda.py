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


"""Exercise the real executor boundary with live pool rows and fixed-width chains."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.backends.flashinfer_full import (
    FlashInferFullSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
from tokenspeed.runtime.sampling.backends.triton_full import TritonFullSamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.truncated import TruncatedTopK

register_cuda_ci(est_time=35, suite="runtime-1gpu")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires an NVIDIA CUDA GPU",
)

BACKENDS = [
    TritonSamplingBackend,
    TritonFullSamplingBackend,
    FlashInferSamplingBackend,
    FlashInferFullSamplingBackend,
]
VOCAB, POOL, K = 16384, 8, 128


def _sp(k=128, p=0.97, *, mode="truncated"):
    sp = SamplingParams(logprob_mode=mode, top_k=k, top_p=p, seed=42)
    sp.normalize(None)
    sp.verify(VOCAB)
    return sp


def _executor(backend, slots, n=1, stream="per-request"):
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.full_vocab_topk = TruncatedTopK(K)
    executor.sampling_backend = backend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=n > 1,
            sampling_stream=stream,
            logprob_order="blockwise-direct-16384",
            enable_output_logprobs=True,
            enable_truncated_logprobs=True,
            max_bs=POOL,
            max_draft_tokens_per_req=n,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
            enable_packed_verify=False,
        )
    )
    executor.tree_spec = executor.drafter = executor._simulated_accept_length = None
    executor.runtime_states = RuntimeStates(POOL, VOCAB, VOCAB, n, device="cuda")
    executor.request_ends = torch.zeros(POOL, dtype=torch.int32, device="cuda")
    lengths = torch.full((POOL,), 4, dtype=torch.int32, device="cuda")
    executor.input_buffers = SimpleNamespace(
        state_write_req_pool_indices_buf=torch.tensor(slots, device="cuda"),
        input_lengths_buf=lengths,
        extend_prompt_lens_buf=lengths,
        state_write_padding_pool_index=POOL,
        force_single_token_verify_buf=torch.zeros(
            POOL, dtype=torch.bool, device="cuda"
        ),
    )
    return executor


def _inputs(executor, layout, *, draft_probs=None):
    info = SamplingBatchInfo(
        device="cuda",
        vocab_size=VOCAB,
        req_pool_indices=executor.input_buffers.state_write_req_pool_indices_buf,
        valid_cache_lengths=torch.full(
            (POOL + 1,), 11, dtype=torch.int32, device="cuda"
        ),
        draft_probs=draft_probs,
    )
    ctx = SimpleNamespace(
        bs=layout.num_extends + layout.num_decodes,
        num_extends=layout.num_extends,
        output_layout=layout,
        sampled_top_k=0,
        decode_query_indptr=None,
        decode_input_ids=None,
    )
    return info, ctx


def _run(executor, logits, info, ctx, candidates=None):
    output = LogitsProcessorOutput(next_token_logits=logits.clone())
    tokens, lengths = executor._run_sampling(output, info, ctx, candidates)
    return (
        tokens,
        lengths,
        output.full_vocab_topk,
        output.full_vocab_logprobs,
        output.next_token_logprobs,
    )


def _check_emitted(result, i, ids):
    tokens, _, wire, scalar, sampled = result
    row = wire[i]
    assert int(row[0]) == int(tokens[i]) in ids
    assert row[1].view(torch.float32).isneginf()
    assert row[2 : 2 + K].tolist() == ids + [-1] * (K - len(ids))
    logs = row[2 + K :].view(torch.float32)
    assert logs[len(ids) :].isneginf().all()
    assert abs(logs.exp().sum().item() - 1) < 1e-5
    slot = ids.index(int(tokens[i]))
    assert (
        logs[slot].view(torch.int32)
        == scalar[i].view(torch.int32)
        == sampled[i].view(torch.int32)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("prefill", [False, True])
def test_mixed_ordinary_and_truncated(backend, prefill):
    slots = [3, 5, 2]
    executor = _executor(backend, slots)
    executor.sampling_backend.prepare_step(
        [1, 2, 3], slots, [_sp(), _sp(1, 1, mode="full_vocab"), _sp(127, 0.97)]
    )
    logits = torch.zeros((3, VOCAB), device="cuda")
    logits[1, 400] = 2
    logits[2, 7] = 50
    layout = (
        ForwardOutputLayout(3, 3, 0, 1) if prefill else ForwardOutputLayout(0, 0, 3, 1)
    )
    info, ctx = _inputs(executor, layout)
    candidates = (
        None if prefill else torch.zeros((3, 1), dtype=torch.int32, device="cuda")
    )
    result = _run(executor, logits, info, ctx, candidates)
    _check_emitted(result, 0, list(range(125)))
    _check_emitted(result, 2, [7])
    assert result[0][1].item() == 400
    assert result[4][1].item() == pytest.approx(
        2 - math.log(VOCAB - 1 + math.exp(2)), abs=2e-6
    )


@pytest.mark.parametrize(
    "backend", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
def test_chain_rejection_and_bonus(backend):
    n = 3
    slots = [3, 5]
    executor = _executor(backend, slots, n)
    executor.sampling_backend.prepare_step([1, 2], slots, [_sp(), _sp(127, 0.97)], n)
    candidates = torch.tensor([[0, 7, 8], [0, 7, 8]], dtype=torch.int32, device="cuda")
    q = torch.zeros(POOL + 1, n, VOCAB, device="cuda")
    q[:, 0, 7] = 1
    q[:, 1, 8] = 1
    info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, 2, n), draft_probs=q)
    logits = torch.zeros((6, VOCAB), device="cuda")
    for i, token in enumerate([7, 8, 9, 7, 42, 51]):
        logits[i, token] = 50
    result = _run(executor, logits, info, ctx, candidates)
    assert result[1].tolist() == [3, 2]
    for i, token in enumerate([7, 8, 9, 7, 42]):
        _check_emitted(result, i, [token])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ordinary_k,ordinary_p", [(1, 1), (-1, 0.97)])
def test_mixed_batch_preserves_small_gumbel_winner(backend, ordinary_k, ordinary_p):
    # exp(-17) is positive but adding it to 1 rounds back to 1 in FP32.
    def draw(mixed):
        slots = [2, 3] if mixed else [2]
        executor = _executor(backend, slots)
        sp = _sp(2, 1)
        sp.seed = 31103077
        params = [sp]
        if mixed:
            params.append(_sp(ordinary_k, ordinary_p, mode="full_vocab"))
        n = len(slots)
        executor.sampling_backend.prepare_step(list(range(1, n + 1)), slots, params)
        info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, n, 1))
        info.valid_cache_lengths.fill_(10)
        logits = torch.full((n, VOCAB), -1000.0, device="cuda")
        logits[:, 0], logits[:, 1] = 0, -17
        candidates = torch.zeros((n, 1), dtype=torch.int32, device="cuda")
        return _run(executor, logits, info, ctx, candidates)[2][0].clone()

    alone = draw(False)
    assert alone[0].item() == 1
    assert torch.equal(alone, draw(True))


@pytest.mark.parametrize(
    "backend", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
def test_sparse_chain_high_coin_stays_on_support(backend):
    executor = _executor(backend, [2], 2)
    sp = _sp()
    sp.seed = 37055648  # At position 10 the final coin is 1 - 2**-24.
    executor.sampling_backend.prepare_step([1], [2], [sp], 2)
    q = torch.zeros(POOL + 1, 2, VOCAB, device="cuda")
    q[:, 0, -1] = 1
    info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, 1, 2), draft_probs=q)
    info.valid_cache_lengths.fill_(10)
    generator = torch.Generator(device="cuda").manual_seed(425)
    logits = torch.randn((512, VOCAB), device="cuda", generator=generator)[:2]
    logits[:, -1] = -1000
    candidates = torch.tensor([[0, VOCAB - 1]], device="cuda", dtype=torch.int32)
    result = _run(executor, logits, info, ctx, candidates)
    assert result[1].item() == 1
    head = result[2][0, 2 : 2 + K]
    _check_emitted(result, 0, head[head >= 0].tolist())


@pytest.mark.parametrize(
    "backend", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
def test_sparse_chain_empty_residual_draws_from_target(backend):
    executor = _executor(backend, [2], 2)
    sp = _sp(k=8, p=1.0)
    sp.seed = 23803013  # At position 10 the accept coin is 1 - 2**-24.
    executor.sampling_backend.prepare_step([1], [2], [sp], 2)
    # The exact draft mass times the coin equals exp(logq), so rejection
    # leaves no positive residual even though both heads are uniform.
    draft = torch.zeros(POOL + 1, 2, VOCAB, device="cuda")
    draft[:, 0, :8] = 0.125
    info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, 1, 2), draft_probs=draft)
    info.valid_cache_lengths.fill_(10)
    logits = torch.full((2, VOCAB), -1000.0, device="cuda")
    logits[:, :8] = 0
    candidates = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    result = _run(executor, logits, info, ctx, candidates)
    assert result[1].item() == 1
    _check_emitted(result, 0, list(range(8)))


def test_mixed_open_prefill_and_decode_layout():
    slots = [5, 2, 3]
    executor = _executor(FlashInferSamplingBackend, slots, 3)
    executor.sampling_backend.prepare_step(
        [1, 2, 3], slots, [_sp(7, 1), _sp(2, 1), _sp(4, 0.5)], 3
    )
    q = torch.zeros(POOL + 1, 3, VOCAB, device="cuda")
    q[:, :2, 12] = 1
    info, ctx = _inputs(executor, ForwardOutputLayout(2, 1, 1, 3), draft_probs=q)
    candidates = torch.tensor([[0, 12, 12]], device="cuda", dtype=torch.int32)
    result = _run(
        executor, torch.zeros((4, VOCAB), device="cuda"), info, ctx, candidates
    )
    _check_emitted(result, 0, list(range(7)))
    _check_emitted(result, 1, [0, 1])
    assert result[1].tolist() == [1, 0, 1]


@pytest.mark.parametrize("backend", [TritonSamplingBackend, TritonFullSamplingBackend])
def test_graph_replay_reuse_and_slot_restore(backend):
    slots = [2, 4]
    executor = _executor(backend, slots)
    sampler = executor.sampling_backend
    sampler.prepare_step([1, 2], slots, [_sp(4, 0.5), _sp(127, 1)])
    info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, 2, 1))
    candidates = torch.zeros((2, 1), device="cuda", dtype=torch.int32)
    logits = torch.zeros((2, VOCAB), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args = (executor, logits, info, ctx, candidates)
        _run(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = _run(*args)
        graph.replay()
        _check_emitted(result, 0, [0, 1])
        _check_emitted(result, 1, list(range(127)))
        image = torch.empty(
            sampler.slot_state_bytes(), dtype=torch.uint8, pin_memory=True
        )
        sampler.export_slot_state(2, image, stream, admission_id=1)
        stream.synchronize()
        sampler.prepare_step(
            [3, 4], slots, [_sp(128, 0.97), _sp(-1, 1, mode="full_vocab")]
        )
        graph.replay()
        _check_emitted(result, 0, list(range(125)))
        assert result[4][1].item() == pytest.approx(-math.log(VOCAB), abs=2e-6)
        sampler.import_slot_state(6, image, stream, admission_id=1)
        info.req_pool_indices.copy_(torch.tensor([6, 2], device="cuda"))
        logits[0, 15:19] = 4
        graph.replay()
        _check_emitted(result, 0, [15, 16])
        _check_emitted(result, 1, list(range(125)))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "backend", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
@pytest.mark.parametrize("n", [1, 3])
def test_flashinfer_graph_selection_and_identical_draws(backend, n):
    slots = [2, 4]
    executor = _executor(backend, slots, n)
    sampler = executor.sampling_backend
    variants = sampler.cuda_graph_capture_variants(n)
    assert variants == ("default", "truncated")
    candidates = torch.tensor(
        [[0, 7, 8], [0, 7, 207]], device="cuda", dtype=torch.int32
    )[:, :n].contiguous()
    q = torch.zeros(POOL + 1, n, VOCAB, device="cuda")
    if n > 1:
        q[:, 0, 7] = 1
        q[slots[0], 1, 8] = 1
        q[slots[1], 1, 207] = 1
    info, ctx = _inputs(executor, ForwardOutputLayout(0, 0, 2, n), draft_probs=q)
    logits = torch.zeros((2 * n, VOCAB), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(stream):
        # Capture with no admitted requests and no masks. Live cutoffs, seeds,
        # draft acceptance and stream offsets must come from the replay.
        args = (executor, logits, info, ctx, candidates)
        for variant in variants:
            sampler.prepare_capture_variant(len(slots), n, variant)
            _run(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = _run(*args)
            graphs[variant] = graph, output

        if n > 1:
            logits[0, 7] = logits[1, 8] = logits[3, 7] = 50
        logits[n - 1, 32:40] = 5
        sampler.prepare_step([1, 2], slots, [_sp(4, 0.5), _sp(127, 1)], n)
        assert sampler.cuda_graph_replay_variant(n) == "truncated"
        for pos in (11, 37, 98):
            info.valid_cache_lengths.fill_(pos)
            fast, general = graphs["truncated"], graphs["default"]
            fast[0].replay()
            _check_emitted(fast[1], n - 1, [32, 33])
            _check_emitted(fast[1], n + min(1, n - 1), list(range(127)))
            expected = [n, n if n == 1 else n - 1]
            assert fast[1][1].tolist() == expected
            wire = fast[1][2][: sum(expected)].clone()
            general[0].replay()
            assert general[1][1].tolist() == expected
            assert torch.equal(general[1][2][: sum(expected)], wire)

        sampler.prepare_step(
            [3, 4], slots, [_sp(1, 1), _sp(1, 1, mode="full_vocab")], n
        )
        assert sampler.cuda_graph_replay_variant(n) == "default"
        graphs["default"][0].replay()
        _check_emitted(graphs["default"][1], 0, [7 if n > 1 else 32])
        sampler.prepare_step([5, 6], slots, [_sp(7, 1), _sp(9, 0.5)], n)
        assert sampler.cuda_graph_replay_variant(n) == "truncated"
        graphs["truncated"][0].replay()
        _check_emitted(graphs["truncated"][1], n - 1, list(range(32, 39)))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "backend", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
def test_batch_stream_keeps_ordinary_graph_and_truncated_support(backend):
    slots = [2, 4]
    executor = _executor(backend, slots, stream="batch")
    sampler = executor.sampling_backend
    assert sampler.cuda_graph_capture_variants(1) == ("default",)
    sampler.prepare_step([1, 2], slots, [_sp(4, 0.5), _sp(127, 1)])
    assert sampler.cuda_graph_replay_variant(1) == "default"
    info, ctx = _inputs(executor, ForwardOutputLayout(2, 2, 0, 1))
    output = _run(executor, torch.zeros(2, VOCAB, device="cuda"), info, ctx)
    _check_emitted(output, 0, [0, 1])
    _check_emitted(output, 1, list(range(127)))
