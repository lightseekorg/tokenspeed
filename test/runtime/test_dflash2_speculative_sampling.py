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

"""DFLASH + DFlash2 under ``--enable-speculative-sampling``: the sparse draft q
the walk records in ``RuntimeStates.future_draft_q``, its reset on admission,
and the drafter's binding to the triton verifier. DSpark, the other block
drafter, keeps the step drafters' dense q and shared sampler."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# Mostly CPU; the walk tests need a GPU.
register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.ops.sampling.triton import dflash2_sample_path  # noqa: E402

from tokenspeed.runtime.execution.drafter.base import BaseDrafter  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash import DFlash  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2  # noqa: E402
from tokenspeed.runtime.execution.drafter.dspark import DSpark  # noqa: E402
from tokenspeed.runtime.execution.drafter.speculative_sampling import (  # noqa: E402
    DraftProposalSampler,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    ModelExecutor,
    ModelExecutorConfig,
)
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessor,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

N = 4  # verify width: anchor + 3 drafts
STEPS = N - 1
K = 3  # selector candidates per step
POOL = 6
VOCAB = 32
MAX_BS = 4


def _states() -> RuntimeStates:
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    states.init_draft_tree_q(num_nodes=N, num_slots=STEPS, num_candidates=K)
    return states


def _triton_backend(
    *, enable_speculative_sampling: bool, device: str = "cpu"
) -> TritonSamplingBackend:
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=enable_speculative_sampling,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device=device,
        enable_packed_verify=False,
    )
    if device != "cpu":
        return TritonSamplingBackend(config)
    # The backend sizes a scratch buffer by the SM count; there is no GPU here.
    with patch.object(
        torch.cuda,
        "get_device_properties",
        return_value=SimpleNamespace(multi_processor_count=4),
    ):
        return TritonSamplingBackend(config)


def _params(rid: str, *, temperature: float, top_k: int, top_p: float):
    """One request's sampling parameters, as the engine admits them."""
    params = SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p)
    params.resolve_seed(rid)
    params.normalize(None)
    return params


def _publish(states: RuntimeStates, slots: list[int], has_proposal: list[int]):
    """Record chains for ``slots`` as the walk kernel writes them; returns
    ``(q, q_ids, lane)``."""
    bs = len(slots)
    q = torch.softmax(torch.randn(bs, STEPS, K), dim=-1)
    q_ids = torch.randint(VOCAB, (bs, STEPS, K), dtype=torch.int32)
    lane = torch.randint(K, (bs, STEPS), dtype=torch.int32)
    pos = torch.nn.functional.pad(lane, (1, 0))
    chain = torch.arange(-1, STEPS, dtype=torch.int32)
    proposes = torch.tensor(has_proposal, dtype=torch.bool)[:, None]
    slot = torch.where(proposes, chain[None, :], -1).to(torch.int32)
    rows = torch.tensor(slots, dtype=torch.int64)
    draft_q = states.future_draft_q
    draft_q.q[rows], draft_q.q_ids[rows] = q, q_ids
    draft_q.pos[rows], draft_q.slot[rows] = pos, slot
    return q, q_ids, lane


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_sampled_walk_records_each_chain_at_its_state_write_slot():
    """With the flag on, the walk reads each request's sampling parameters and
    cache length at its pool slot and records its chain at its state-write
    slot (the reserved slot for a graph padding row); no other slot changes."""
    torch.manual_seed(0)
    device = "cuda"
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device=device,
    )
    drafter = _dflash2(states)
    backend = _triton_backend(enable_speculative_sampling=True, device=device)
    drafter.bind_sampling_backend(backend)
    drafter.draft_vocab_size = VOCAB
    drafter.input_buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_BS * N,
        state_write_padding_pool_index=POOL,
        device=device,
    )
    # Request 0 samples (top-k 8); request 1 is greedy; row 2 is padding. Both
    # requests carry a finite top-k, so the batch takes the top-k route, whose
    # verify reads the recorded q.
    pool_slots, write_slots = [2, 5, 0], [2, 5, POOL]
    backend.prepare_step(
        [1, 2],
        pool_slots[:2],
        [
            _params("a", temperature=0.7, top_k=8, top_p=1.0),
            _params("b", temperature=0.0, top_k=-1, top_p=1.0),
        ],
    )
    pools = drafter._walk_pools
    assert pools.verify_reads_draft_q.tolist() == [1]
    pools.temperature[2], pools.top_k[2] = 0.7, 8
    pools.temperature[5], pools.top_k[5] = 1.0, 1
    pools.seed[2], pools.seed[5] = 123, 456
    states.valid_cache_lengths[2], states.valid_cache_lengths[5] = 40, 90
    bs = len(pool_slots)
    drafter.input_buffers.req_pool_indices_buf[:bs] = torch.tensor(pool_slots)
    drafter.input_buffers.state_write_req_pool_indices_buf[:bs] = torch.tensor(
        write_slots
    )
    candidate_ids = torch.randint(VOCAB, (bs, STEPS, K), device=device)
    scores = torch.randn(bs, STEPS, K, K, device=device)
    anchors = torch.randint(VOCAB, (bs,), device=device)
    draft_q = states.future_draft_q
    before = DraftTreeQ(
        q=draft_q.q.clone(),
        q_ids=draft_q.q_ids.clone(),
        slot=draft_q.slot.clone(),
        pos=draft_q.pos.clone(),
    )

    out = torch.empty(bs, N, dtype=torch.int32, device=device)
    drafter._walk(candidate_ids, scores, anchors, out)

    # The same walk on explicit arguments, into tables of its own.
    expected = DraftTreeQ.zeros(bs, STEPS, K, N, device)
    expected_out = torch.empty_like(out)
    dflash2_sample_path(
        candidate_ids,
        scores,
        anchors,
        torch.tensor(pool_slots, device=device),
        pools.temperature,
        pools.top_k,
        pools.top_p,
        pools.seed,
        states.valid_cache_lengths,
        N,
        VOCAB,
        expected_out,
        torch.arange(bs, device=device),
        expected.q,
        expected.q_ids,
        expected.pos,
        expected.slot,
        pools.verify_reads_draft_q,
    )
    assert torch.equal(out, expected_out)
    for name in ("q", "q_ids", "pos", "slot"):
        table, want, old = (
            getattr(draft_q, name),
            getattr(expected, name),
            getattr(before, name),
        )
        assert torch.equal(table[write_slots], want), name
        untouched = [row for row in range(POOL + 1) if row not in write_slots]
        assert torch.equal(table[untouched], old[untouched]), name
    # The sampled request proposes; the greedy one does not.
    assert draft_q.slot[2].tolist() == [-1, *range(STEPS)]
    assert draft_q.slot[5].tolist() == [-1] * N


def test_a_reset_slot_verifies_by_the_target_only_rule():
    """After reset_states a slot reads exactly like one no drafter ever wrote:
    every node at slot -1, which verify checks against the target's own draw
    instead of a previous occupant's q."""
    torch.manual_seed(1)
    states = _states()
    _publish(states, [1, 3], [1, 1])
    never_drafted = DraftTreeQ.zeros(POOL + 1, STEPS, K, N, "cpu")
    kept = states.future_draft_q.slot[3].clone()

    states.reset_states(
        torch.tensor([1], dtype=torch.int64), torch.tensor([5], dtype=torch.int32)
    )

    assert torch.equal(states.future_draft_q.slot[1], never_drafted.slot[1])
    # The reset is per slot: a live neighbour keeps its proposal.
    assert torch.equal(states.future_draft_q.slot[3], kept)
    assert states.future_draft_q.slot[3].tolist() == [-1, 0, 1, 2]
    # The sparse path never needs the dense per-vocab rows.
    assert states.draft_probs is None


def test_a_landed_or_readmitted_slot_takes_a_new_chain_after_the_reset():
    torch.manual_seed(2)
    states = _states()
    _publish(states, [1], [1])
    states.reset_states(
        torch.tensor([1], dtype=torch.int64), torch.tensor([0], dtype=torch.int32)
    )
    _, _, lane = _publish(states, [1], [1])
    assert states.future_draft_q.slot[1].tolist() == [-1, 0, 1, 2]
    assert states.future_draft_q.pos[1].tolist() == [0, *lane[0].tolist()]


def test_base_dflash_refuses_a_verifier_that_reads_no_dense_q():
    # Base DFLASH (no candidate selector) records the dense q; the triton
    # verifier reads only DFlash2's sparse q, so only the loaded checkpoint
    # (hence the drafter) can tell this pairing is wrong.
    drafter = DFlash.__new__(DFlash)
    drafter.runtime_states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    with pytest.raises(ValueError, match="records a dense draft q"):
        drafter.bind_sampling_backend(_triton_backend(enable_speculative_sampling=True))
    # Off, nothing is checked.
    drafter.bind_sampling_backend(_triton_backend(enable_speculative_sampling=False))


@pytest.mark.parametrize(
    ("rejection_method", "reads_sparse"), [("standard", True), ("block", False)]
)
def test_triton_reads_the_sparse_q_except_under_block_verification(
    monkeypatch, rejection_method, reads_sparse
):
    # Block verification reads the dense q the chain drafters record; the
    # DFlash2 chain verify reads the sparse one. The drafter's pairing check
    # asks the backend, so the answer has to follow the verify rule.
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", rejection_method
    )
    backend = _triton_backend(enable_speculative_sampling=True)
    assert backend.reads_sparse_draft_q() is reads_sparse
    # Without the flag block verification never runs, so the sparse q stays.
    off = _triton_backend(enable_speculative_sampling=False)
    assert off.reads_sparse_draft_q() is True


def test_dflash2_refuses_a_verifier_that_reads_no_sparse_q():
    # FlashInfer reads the dense rows only; DFlash2 records the sparse q.
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=True,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cpu",
        enable_packed_verify=False,
    )
    with pytest.raises(ValueError, match="records a sparse draft q"):
        _dflash2(_states()).bind_sampling_backend(FlashInferSamplingBackend(config))


def _dense_dflash2(monkeypatch, device: str) -> tuple[DFlash2, RuntimeStates]:
    """A DFlash2 bound to a Triton block verifier, whose dense q the walk
    then records through the shared proposal sampler."""
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device=device,
    )
    states.init_draft_probs(spec_num_tokens=N, reject_threshold=2.0)
    drafter = _dflash2(states)
    drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, device)
    drafter.device, drafter.draft_vocab_size = device, VOCAB
    drafter.draft_sampler, drafter._pick_logits = None, None
    drafter._shares_dp_head = False
    drafter.logits_processor = SimpleNamespace(require_full_vocab_logits=lambda: None)
    return drafter, states


def test_the_executor_allocates_dense_rows_for_dflash2_under_block_verification(
    monkeypatch,
):
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = DFlash2.__new__(DFlash2)
    executor.runtime_states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    executor._samples_from_vocab_shard = False

    executor._init_draft_probs(_executor_config("DFLASH"), N)

    assert executor.runtime_states.draft_probs.shape == (POOL + 1, N, VOCAB)


def _bound_dense_dflash2(monkeypatch) -> tuple[DFlash2, RuntimeStates]:
    """``_dense_dflash2`` on the GPU, bound for two requests: pool slot 2
    samples at temperature 0.7 under top-p 0.9 alone, slot 1 is greedy."""
    drafter, states = _dense_dflash2(monkeypatch, "cuda")
    slots = torch.tensor([2, 1], device="cuda")
    drafter.input_buffers.req_pool_indices_buf[:2] = slots
    drafter.input_buffers.state_write_req_pool_indices_buf[:2] = slots
    backend = _triton_backend(enable_speculative_sampling=True, device="cuda")
    params = [SamplingParams(temperature=0.7, top_p=0.9, seed=7)]
    params.append(SamplingParams(temperature=0))
    for p in params:
        p.normalize(None)
    backend.prepare_step([2, 1], [2, 1], params, N)
    drafter.bind_sampling_backend(backend)
    return drafter, states


def _lattice(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two requests' candidates (distinct within a step), edge scores and
    anchors; step 0's predecessor is the anchor, so its rows are equal."""
    gen = torch.Generator().manual_seed(seed)
    candidate_ids = torch.stack(
        [torch.randperm(VOCAB, generator=gen)[:K] for _ in range(2 * STEPS)]
    ).view(2, STEPS, K)
    scores = torch.randn(2, STEPS, K, K, generator=gen)
    scores[:, 0] = scores[:, 0, :1]
    anchors = torch.tensor([5, 9])
    return candidate_ids.cuda(), scores.cuda(), anchors.cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_dense_walk_draws_each_step_from_the_edges_it_follows(monkeypatch):
    drafter, states = _bound_dense_dflash2(monkeypatch)
    candidate_ids, scores, anchors = _lattice()
    drawn = []
    propose = drafter.draft_sampler.propose

    def recording(logits, *, step):
        tokens = propose(logits, step=step)
        drawn.append((logits.clone(), tokens.clone()))
        return tokens

    drafter.draft_sampler.propose = recording
    out = torch.zeros(2, N, dtype=torch.int32, device="cuda")
    drafter._sample_dense(candidate_ids, scores, anchors, out)

    assert out[:, 0].tolist() == anchors.tolist()
    assert len(drawn) == STEPS
    rows = torch.arange(2, device="cuda")
    lanes = torch.zeros(2, dtype=torch.int64, device="cuda")
    for step, (logits, tokens) in enumerate(drawn):
        ids = candidate_ids[:, step]
        # The edges out of the previous step's lane, at this step's candidates.
        edges = torch.full_like(logits, float("-inf"))
        edges.scatter_(1, ids, scores[rows, step, lanes])
        assert torch.equal(logits, edges)
        assert torch.equal(out[:, step + 1], tokens.to(torch.int32))
        q = states.draft_probs[:, step]
        # Slot 2 samples under top-p alone: q is softmax(edges / T) over all
        # K candidates, where the sparse walk would take the best one.
        torch.testing.assert_close(q[2], torch.softmax(edges[0] / 0.7, dim=-1))
        assert int((q[2] > 0).sum()) == K
        # Slot 1 is greedy: its best edge, a point mass.
        assert tokens[1] == edges[1].argmax()
        assert torch.equal(q[1], F.one_hot(edges[1].argmax(), VOCAB).float())
        lanes = (ids == tokens.view(-1, 1)).int().argmax(dim=1)
        assert torch.equal(ids[rows, lanes], tokens.long())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_dense_walk_replays_in_a_cuda_graph(monkeypatch):
    drafter, states = _bound_dense_dflash2(monkeypatch)
    candidate_ids, scores, anchors = _lattice()
    out = torch.zeros(2, N, dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        drafter._sample_dense(candidate_ids, scores, anchors, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        drafter._sample_dense(candidate_ids, scores, anchors, out)

    fresh_ids, fresh_scores, _ = _lattice(seed=1)
    candidate_ids.copy_(fresh_ids)
    scores.copy_(fresh_scores)
    graph.replay()
    replayed = states.draft_probs.clone()
    expected = torch.zeros_like(out)
    drafter._sample_dense(candidate_ids.clone(), scores.clone(), anchors, expected)
    assert torch.equal(out, expected)
    assert torch.equal(states.draft_probs, replayed)


def _dflash2(states: RuntimeStates) -> DFlash2:
    """A DFlash2 with the fields bind_sampling_backend reads, as its
    constructor leaves them (no draft model here)."""
    drafter = DFlash2.__new__(DFlash2)
    drafter.runtime_states = states
    drafter.spec_num_tokens = N
    drafter.selector_top_k = K
    drafter._walk_pools = SpeculativeSamplingPools(
        temperature=torch.ones(1),
        top_k=torch.ones(1, dtype=torch.int32),
        top_p=torch.ones(1),
        seed=torch.zeros(1, dtype=torch.int64),
        verify_reads_draft_q=torch.zeros(1, dtype=torch.int32),
    )
    drafter._draft_q = None
    return drafter


def test_dflash2_binds_a_sparse_q_and_the_verifiers_pools():
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    drafter = _dflash2(states)
    backend = _triton_backend(enable_speculative_sampling=True)

    drafter.bind_sampling_backend(backend)

    draft_q = states.future_draft_q
    assert drafter._draft_q is draft_q
    assert draft_q.q.shape == (POOL + 1, STEPS, K)
    assert draft_q.slot.shape == (POOL + 1, N)
    assert (draft_q.slot == -1).all()
    # No dense per-vocab rows for this drafter.
    assert states.draft_probs is None
    # The walk samples with the request's own parameters: the verifier's
    # pool rows, scattered on admission.
    pools = backend.speculative_sampling_pools()
    assert drafter._walk_pools.temperature is pools.temperature
    assert drafter._walk_pools.top_k is pools.top_k
    assert drafter._walk_pools.top_p is pools.top_p
    assert drafter._walk_pools.seed is pools.seed


def test_dflash2_without_the_flag_keeps_the_greedy_walk():
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    drafter = _dflash2(states)

    drafter.bind_sampling_backend(_triton_backend(enable_speculative_sampling=False))

    assert states.future_draft_q is None
    assert drafter._draft_q is None
    assert drafter._walk_pools.top_k.tolist() == [1]


def _executor_config(spec_algo: str) -> ModelExecutorConfig:
    """Build a chain-drafting executor config with speculative sampling on."""
    return ModelExecutorConfig(
        max_req_pool_size=POOL,
        output_length=N,
        enforce_eager=True,
        prefix_granularity=1,
        max_num_seqs=MAX_BS,
        chunked_prefill_size=MAX_BS * N,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        context_len=N,
        physical_context_len=N,
        device="cpu",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=None,
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=MAX_BS,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=N,
        enable_speculative_sampling=True,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        spec_algo=spec_algo,
        spec_num_tokens=N,
        acl_graph_memory_policy="discard",
    )


def test_dspark_keeps_the_dense_q_and_the_shared_sampler():
    # DSpark samples its Markov steps from full-vocab logits through the
    # shared draft sampler; only DFLASH (DFlash2) records a sparse q instead.
    executor = ModelExecutor.__new__(ModelExecutor)
    # No drafter keeps its draft head sharded, so q stays over whole rows.
    executor.drafter = None
    # With no drafter to ask (a pipeline stage before the last), DFLASH keeps
    # the old rule: it allocates no dense rows.
    for spec_algo, dense in (("DFLASH", False), ("DSPARK", True)):
        executor.runtime_states = RuntimeStates(
            req_pool_size=POOL,
            input_vocab_size=VOCAB,
            vocab_size=VOCAB,
            output_length=N,
            device="cpu",
        )
        config = _executor_config(spec_algo)
        executor._init_draft_probs(config, N)
        assert (executor.runtime_states.draft_probs is not None) == dense

    # With a drafter, the q it records decides: DFlash2 records the sparse q,
    # base DFLASH the dense rows.
    for drafter_cls, dense in ((DFlash2, False), (DFlash, True)):
        executor.drafter = drafter_cls.__new__(drafter_cls)
        executor.runtime_states = RuntimeStates(
            req_pool_size=POOL,
            input_vocab_size=VOCAB,
            vocab_size=VOCAB,
            output_length=N,
            device="cpu",
        )
        executor._samples_from_vocab_shard = False
        executor._init_draft_probs(_executor_config("DFLASH"), N)
        assert (executor.runtime_states.draft_probs is not None) == dense
    executor.drafter = None

    drafter = DSpark.__new__(DSpark)
    drafter._shares_dp_head = False
    drafter._head_max_bs = MAX_BS
    BaseDrafter.__init__(
        drafter,
        spec_num_tokens=N,
        runtime_states=executor.runtime_states,
        input_buffers=InputBuffers(
            max_bs=MAX_BS,
            max_num_tokens=MAX_BS * N,
            state_write_padding_pool_index=POOL,
            device="cpu",
        ),
    )
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=VOCAB),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )

    drafter.bind_sampling_backend(_triton_backend(enable_speculative_sampling=True))

    # Without the sampler the Markov steps would propose argmax blocks and
    # record no q, so verify would reject every draft.
    assert isinstance(drafter.draft_sampler, DraftProposalSampler)
    assert not drafter.logits_processor.do_argmax


@pytest.mark.parametrize(
    ("batch", "reads_q"),
    [
        ([dict(temperature=1.0, top_k=-1, top_p=1.0)] * 2, 1),  # no filter
        ([dict(temperature=0.8, top_k=20, top_p=1.0)] * 2, 1),  # top-k
        ([dict(temperature=0.8, top_k=20, top_p=0.9)] * 2, 1),  # top-k and top-p
        (  # greedy beside top-k: still the top-k route
            [
                dict(temperature=0.0, top_k=-1, top_p=1.0),
                dict(temperature=0.8, top_k=20, top_p=1.0),
            ],
            1,
        ),
        ([dict(temperature=0.8, top_k=-1, top_p=0.9)] * 2, 0),  # top-p only
        (  # top-k beside no filter: a mixed batch
            [
                dict(temperature=0.8, top_k=20, top_p=1.0),
                dict(temperature=1.0, top_k=-1, top_p=1.0),
            ],
            0,
        ),
        (  # greedy beside no filter: a mixed batch
            [
                dict(temperature=0.0, top_k=-1, top_p=1.0),
                dict(temperature=1.0, top_k=-1, top_p=1.0),
            ],
            0,
        ),
    ],
)
def test_the_backend_tells_the_walk_whether_verify_reads_its_q(batch, reads_q):
    """The flag follows the batch's sampling route: only the routes whose
    verify runs rejection sampling against the recorded q read it."""
    backend = _triton_backend(enable_speculative_sampling=True)
    pools = backend.speculative_sampling_pools()
    params = [_params(f"r{i}", **kwargs) for i, kwargs in enumerate(batch)]

    backend.prepare_step(list(range(1, len(params) + 1)), [1, 2], params)

    assert pools.verify_reads_draft_q.tolist() == [reads_q]


def test_the_flag_stays_off_without_speculative_sampling():
    backend = _triton_backend(enable_speculative_sampling=False)
    params = [_params(f"r{i}", temperature=1.0, top_k=-1, top_p=1.0) for i in (0, 1)]

    backend.prepare_step([1, 2], [1, 2], params)

    assert backend.speculative_sampling_pools().verify_reads_draft_q.tolist() == [0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_a_mixed_batch_walks_the_best_lane_and_records_no_proposal():
    """Greedy beside an unfiltered sampling request verifies by exact match,
    so the walk proposes the best lane for both and records slot -1 at both
    state-write slots, instead of drawing a token verify would not weigh."""
    torch.manual_seed(2)
    device = "cuda"
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device=device,
    )
    drafter = _dflash2(states)
    backend = _triton_backend(enable_speculative_sampling=True, device=device)
    drafter.bind_sampling_backend(backend)
    drafter.draft_vocab_size = VOCAB
    drafter.input_buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_BS * N,
        state_write_padding_pool_index=POOL,
        device=device,
    )
    pool_slots = [2, 5]
    backend.prepare_step(
        [1, 2],
        pool_slots,
        [
            _params("a", temperature=1.0, top_k=-1, top_p=1.0),
            _params("b", temperature=0.0, top_k=-1, top_p=1.0),
        ],
    )
    assert drafter._walk_pools.verify_reads_draft_q.tolist() == [0]
    drafter.input_buffers.req_pool_indices_buf[:2] = torch.tensor(pool_slots)
    drafter.input_buffers.state_write_req_pool_indices_buf[:2] = torch.tensor(
        pool_slots
    )
    candidate_ids = torch.randint(VOCAB, (2, STEPS, K), device=device)
    scores = torch.randn(2, STEPS, K, K, device=device)
    anchors = torch.randint(VOCAB, (2,), device=device)

    out = torch.empty(2, N, dtype=torch.int32, device=device)
    drafter._walk(candidate_ids, scores, anchors, out)

    best = []
    for row in range(2):
        lane, tokens = 0, [int(anchors[row])]
        for step in range(STEPS):
            lane = int(torch.argmax(scores[row, step, lane]))
            tokens.append(int(candidate_ids[row, step, lane]))
        best.append(tokens)
    assert out.tolist() == best
    for slot in pool_slots:
        assert states.future_draft_q.slot[slot].tolist() == [-1] * N


def _cuda_walker() -> tuple[RuntimeStates, DFlash2, TritonSamplingBackend]:
    """A DFlash2 bound to a triton verifier with speculative sampling, both on
    the GPU over one RuntimeStates."""
    device = "cuda"
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device=device,
    )
    drafter = _dflash2(states)
    backend = _triton_backend(enable_speculative_sampling=True, device=device)
    drafter.bind_sampling_backend(backend)
    drafter.draft_vocab_size = VOCAB
    drafter.input_buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_BS * N,
        state_write_padding_pool_index=POOL,
        device=device,
    )
    states.valid_cache_lengths[: POOL + 1] = torch.arange(
        30, 30 + 7 * (POOL + 1), 7, dtype=states.valid_cache_lengths.dtype
    )
    return states, drafter, backend


def _step(
    backend: TritonSamplingBackend, batch: dict[int, tuple[int, SamplingParams]]
) -> list[int]:
    """Prepare a step for ``batch`` (pool slot -> (admission id, params));
    returns its pool slots in batch order."""
    slots = list(batch)
    backend.prepare_step(
        [batch[slot][0] for slot in slots], slots, [batch[slot][1] for slot in slots]
    )
    return slots


def _walk_batch(drafter: DFlash2, slots: list[int]) -> torch.Tensor:
    """One walk over random selector scores for the prepared batch at
    ``slots``; returns its ``[bs, N]`` chains (anchor first)."""
    bs, device = len(slots), "cuda"
    drafter.input_buffers.req_pool_indices_buf[:bs] = torch.tensor(slots)
    drafter.input_buffers.state_write_req_pool_indices_buf[:bs] = torch.tensor(slots)
    candidate_ids = torch.randint(VOCAB, (bs, STEPS, K), device=device)
    scores = torch.randn(bs, STEPS, K, K, device=device)
    anchors = torch.randint(VOCAB, (bs,), device=device)
    out = torch.empty(bs, N, dtype=torch.int32, device=device)
    drafter._walk(candidate_ids, scores, anchors, out)
    return out


def _verify_chains(
    backend: TritonSamplingBackend,
    states: RuntimeStates,
    slots: list[int],
    candidates: torch.Tensor,
    draft_q: DraftTreeQ | None,
) -> tuple[list[int], list[int]]:
    """Verify ``candidates`` against target logits that favour each next
    draft; returns the emitted tokens and the accepted lengths."""
    bs = len(slots)
    gen = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(bs, N, VOCAB, device="cuda", generator=gen)
    favoured = torch.roll(candidates.long(), -1, dims=1)
    logits.scatter_add_(2, favoured[:, :, None], torch.full_like(logits[..., :1], 5.0))
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor(slots, dtype=torch.int64, device="cuda"),
        valid_cache_lengths=states.valid_cache_lengths,
        vocab_size=VOCAB,
        device="cuda",
        draft_q=draft_q,
    )
    predict, accept = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits.view(bs * N, VOCAB)),
        info,
        candidates,
        tree=None,
    )
    return predict.tolist(), accept.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_best_lane_chains_meet_a_q_reading_verify_by_the_target_only_rule():
    """The flag lags the route by one step. Three no-filter requests walk with
    a greedy one beside them (a mixed batch: best lane, slot -1); the greedy
    one then leaves, and the next verify takes the no-filter route, which
    reads the recorded q. Their slot -1 rows must verify by exact match, as
    if no q were recorded, not by stale q from an earlier sampled walk."""
    torch.manual_seed(3)
    states, drafter, backend = _cuda_walker()
    sampled = {
        slot: (1 + i, _params(f"a{i}", temperature=1.0, top_k=-1, top_p=1.0))
        for i, slot in enumerate([2, 5, 1])
    }
    greedy = {4: (4, _params("b", temperature=0.0, top_k=-1, top_p=1.0))}
    # Alone, the sampled requests record their q (left stale below).
    slots = _step(backend, sampled)
    assert drafter._walk_pools.verify_reads_draft_q.tolist() == [1]
    _walk_batch(drafter, slots)
    assert all(
        states.future_draft_q.slot[s].tolist()[1:] != [-1] * STEPS for s in slots
    )
    # Beside the greedy request they walk the best lane.
    slots = _step(backend, {**sampled, **greedy})
    assert drafter._walk_pools.verify_reads_draft_q.tolist() == [0]
    chains = _walk_batch(drafter, slots)[:3]
    assert all(
        states.future_draft_q.slot[s].tolist()[1:] == [-1] * STEPS for s in slots[:3]
    )
    # The greedy request leaves: the next verify reads the recorded q.
    slots = _step(backend, sampled)
    assert drafter._walk_pools.verify_reads_draft_q.tolist() == [1]

    exact = _verify_chains(backend, states, slots, chains, None)
    lagged = _verify_chains(backend, states, slots, chains, states.future_draft_q)

    assert lagged == exact
    assert max(exact[1]) > 1  # some drafts accepted, so the rule is exercised


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sampled_chains_meet_a_mixed_verify_by_the_target_only_rule():
    """The reverse lag: three no-filter requests alone walk with sampled
    proposals and record their q; a greedy request then joins, so the next
    verify takes the mixed batch's generic route, which ignores the recorded
    q and keeps each draft iff it equals the target's own draw. Handing that
    verify the recorded q must change nothing: this pins the route gate that
    keeps the generic route off the q."""
    torch.manual_seed(4)
    states, drafter, backend = _cuda_walker()
    sampled = {
        slot: (1 + i, _params(f"a{i}", temperature=1.0, top_k=-1, top_p=1.0))
        for i, slot in enumerate([2, 5, 1])
    }
    slots = _step(backend, sampled)
    chains = _walk_batch(drafter, slots)
    assert all(
        states.future_draft_q.slot[s].tolist()[1:] != [-1] * STEPS for s in slots
    )
    greedy = {4: (4, _params("b", temperature=0.0, top_k=-1, top_p=1.0))}
    slots = _step(backend, {**sampled, **greedy})
    assert drafter._walk_pools.verify_reads_draft_q.tolist() == [0]
    chains = torch.cat(
        (chains, torch.randint(VOCAB, (1, N), dtype=torch.int32, device="cuda"))
    )

    exact = _verify_chains(backend, states, slots, chains, None)
    lagged = _verify_chains(backend, states, slots, chains, states.future_draft_q)

    assert lagged == exact
    assert max(exact[1][:3]) > 1  # some sampled drafts accepted


class _HeadlessDraftModel(torch.nn.Module):
    """A DFLASH draft model: no ``lm_head``, it projects through the target's."""

    def __init__(self):
        super().__init__()
        self.logits_processor = SimpleNamespace()


@pytest.mark.parametrize("drafter_cls", [DFlash, DFlash2])
@pytest.mark.parametrize(
    "draft_model_runner",
    [SimpleNamespace(model=_HeadlessDraftModel()), None],
    ids=["headless-draft-model", "no-draft-model-runner"],
)
def test_block_drafters_never_keep_their_logits_on_a_vocab_shard(
    drafter_cls, draft_model_runner
):
    # With a target head sharded over TP and a verifier that reads q per shard
    # (sonic), the executor asks the drafter whether its steps stay sharded.
    # A block drafter has no per-step shard, so it answers before reading the
    # draft model at all: it has no ``lm_head`` of its own to inspect (it
    # projects through the target's), and the base method's old order read
    # ``model.lm_head`` first and raised AttributeError at startup.
    drafter = drafter_cls.__new__(drafter_cls)
    BaseDrafter.__init__(
        drafter,
        spec_num_tokens=N,
        draft_model_runner=draft_model_runner,
    )
    assert drafter.keep_draft_logits_vocab_sharded(lambda *args: True, 0) is False


def test_executor_records_a_base_dflash_q_over_whole_rows_under_a_sharded_target():
    # The same pairing through the executor's own decision: the target's sampled
    # rows stay vocab-sharded and the verifier takes q per shard, yet base DFLASH
    # (whose block is projected whole) records whole rows instead of a shard.
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(
        drafter,
        spec_num_tokens=N,
        draft_model_runner=SimpleNamespace(model=_HeadlessDraftModel()),
    )
    executor.drafter = drafter
    executor._samples_from_vocab_shard = True
    executor.sampling_backend = SimpleNamespace(
        verifies_vocab_shard_draft_probs=lambda: True,
        supports_vocab_shard=lambda *args: True,
    )
    executor.model_runner = SimpleNamespace(
        model=SimpleNamespace(
            lm_head=SimpleNamespace(
                shard_indices=SimpleNamespace(
                    org_vocab_start_index=0, num_org_elements=VOCAB // 2
                )
            )
        )
    )

    executor._init_draft_probs(_executor_config("DFLASH"), N)

    # One row per pool slot plus the reserved padding slot, over every column.
    assert executor.runtime_states.draft_probs.shape == (POOL + 1, N, VOCAB)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
