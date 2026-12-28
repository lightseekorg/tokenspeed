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
from tokenspeed_kernel.ops.sampling.triton.common import (  # noqa: E402
    TOP_K_DISABLED,
)
from tokenspeed_kernel.platform import current_platform  # noqa: E402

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
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor  # noqa: E402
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
    # Request 0 samples (top-k off); request 1 is greedy; row 2 is padding.
    pool_slots, write_slots = [2, 5, 0], [2, 5, POOL]
    pools = drafter._walk_pools
    pools.temperature[2], pools.top_k[2] = 0.7, TOP_K_DISABLED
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


def test_dflash2_refuses_a_dense_verifier_without_dense_rows(monkeypatch):
    # Triton block verification reads dense rows only; binding without allocated
    # draft_probs fails.
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    with pytest.raises(ValueError, match="dense proposal table"):
        _dflash2(_states()).bind_sampling_backend(
            _triton_backend(enable_speculative_sampling=True)
        )


@pytest.mark.parametrize(
    ("rejection_method", "drafter_cls", "allocates_dense"),
    [
        ("standard", DFlash2, False),
        ("block", DFlash2, False),
        ("standard", DFlash, True),
        ("block", DFlash, True),
    ],
)
def test_the_executor_draft_prob_allocation_with_flashinfer(
    monkeypatch, rejection_method, drafter_cls, allocates_dense
):
    if not current_platform().is_nvidia:
        allocates_dense = True
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", rejection_method
    )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = drafter_cls.__new__(drafter_cls)
    executor.runtime_states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    executor._samples_from_vocab_shard = False
    executor.sampling_backend = FlashInferSamplingBackend(
        _triton_backend(enable_speculative_sampling=True).config
    )

    executor._init_draft_probs(_executor_config("DFLASH"), N)

    if allocates_dense:
        assert executor.runtime_states.draft_probs.shape == (POOL + 1, N, VOCAB)
    else:
        assert executor.runtime_states.draft_probs is None


def test_flashinfer_block_falls_back_to_dense_above_width_32(monkeypatch):
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    wide_n = 33
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = DFlash2.__new__(DFlash2)
    executor.runtime_states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=wide_n,
        device="cpu",
    )
    executor._samples_from_vocab_shard = False
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=True,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=wide_n,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cpu",
        enable_packed_verify=False,
    )
    backend = FlashInferSamplingBackend(config)
    assert backend.reads_sparse_draft_q() is False
    executor.sampling_backend = backend
    executor._init_draft_probs(_executor_config("DFLASH"), wide_n)
    assert executor.runtime_states.draft_probs is not None
    assert executor.runtime_states.draft_probs.shape == (POOL + 1, wide_n, VOCAB)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="NVIDIA CUDA is required",
)
def test_dflash2_standard_flashinfer_uses_canonical_sparse_proposals(monkeypatch):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")

    def _build_drafter(*, force_dense: bool):
        executor = ModelExecutor.__new__(ModelExecutor)
        states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cuda")
        executor.runtime_states = states
        executor._samples_from_vocab_shard = False
        drafter = executor.drafter = _dflash2(states)
        drafter.device, drafter.draft_vocab_size = "cuda", VOCAB
        drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
        drafter._shares_dp_head = False
        drafter.logits_processor = LogitsProcessor(
            SimpleNamespace(vocab_size=VOCAB),
            do_argmax=True,
            dp_lm_head_tp=False,
            attn_tp_size=1,
        )
        config = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=True,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=MAX_BS,
            max_draft_tokens_per_req=N,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
            enable_packed_verify=False,
        )
        backend = executor.sampling_backend = FlashInferSamplingBackend(config)
        if force_dense:
            states.init_draft_probs(spec_num_tokens=N, reject_threshold=2.0)
        else:
            executor._init_draft_probs(_executor_config("DFLASH"), N)
        drafter.bind_sampling_backend(backend)
        return drafter, states, backend

    drafter, states, backend = _build_drafter(force_dense=False)
    assert states.draft_probs is None
    assert states.future_draft_q is not None
    assert drafter.draft_sampler is None
    assert drafter._canonical_sparse_q is True

    ref_drafter, ref_states, ref_backend = _build_drafter(force_dense=True)
    assert ref_states.draft_probs is not None
    assert isinstance(ref_drafter.draft_sampler, DraftProposalSampler)

    slots = torch.tensor([2, 1], device="cuda")
    params = [
        SamplingParams(temperature=0.7, top_p=0.9, seed=7),
        SamplingParams(temperature=0),
    ]
    for p in params:
        p.normalize(None)
    accept_lengths = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    for d, st, b in (
        (drafter, states, backend),
        (ref_drafter, ref_states, ref_backend),
    ):
        d.input_buffers.req_pool_indices_buf[:2] = slots
        d.input_buffers.state_write_req_pool_indices_buf[:2] = slots
        d.input_buffers.seq_lens_buf[:2] = torch.tensor([16, 20], device="cuda")
        st.valid_cache_lengths[2] = 10
        st.valid_cache_lengths[1] = 14
        b.prepare_step([2, 1], [2, 1], params, N)
        d._prepare_proposal_sampling(accept_lengths, num_extends=0)

    candidate_ids, scores, anchors = _lattice()
    out = torch.zeros(2, N, dtype=torch.int32, device="cuda")
    rows = torch.arange(2, device="cuda")
    lanes = torch.zeros(2, dtype=torch.int64, device="cuda")
    for step in range(STEPS):
        tokens = drafter._sample_candidate_step(
            candidate_ids, scores[rows, step, lanes], anchors, out, step=step
        )
        lanes = (candidate_ids[:, step] == tokens.view(-1, 1)).int().argmax(dim=1)

    dq = states.future_draft_q
    step_q = dq.q.clone()
    step_q_ids = dq.q_ids.clone()
    step_slot = dq.slot.clone()
    step_pos = dq.pos.clone()

    # Full single-launch walk must match incremental _sample_candidate_step bit-for-bit.
    walk_out = torch.zeros_like(out)
    drafter._walk(candidate_ids, scores, anchors, walk_out)
    assert torch.equal(walk_out, out)
    assert torch.equal(dq.q, step_q)
    assert torch.equal(dq.q_ids, step_q_ids)
    assert torch.equal(dq.slot, step_slot)
    assert torch.equal(dq.pos, step_pos)
    assert dq.slot[2].tolist() == [-1, 0, 1, 2]
    assert dq.slot[1].tolist() == [-1, 0, 1, 2]

    # Dense DraftProposalSampler reference must match sparse canonical walk bit-for-bit.
    ref_out = torch.zeros_like(out)
    ref_drafter._sample_dense(candidate_ids, scores, anchors, ref_out)
    assert torch.equal(out, ref_out)

    scattered = torch.zeros((2, STEPS, VOCAB), dtype=torch.float32, device="cuda")
    scattered.scatter_(2, dq.q_ids[slots].long(), dq.q[slots])
    assert torch.equal(
        scattered.view(torch.int32),
        ref_states.draft_probs[slots, :-1].view(torch.int32),
    )

    # Verify with FlashInfer must match bit-for-bit between sparse and dense q.
    gen = torch.Generator(device="cuda").manual_seed(99)
    target_logits = torch.randn(2 * N, VOCAB, generator=gen, device="cuda") * 2.0
    info_sparse = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=states.valid_cache_lengths,
        draft_q=dq,
    )
    info_dense = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=ref_states.valid_cache_lengths,
        draft_probs=ref_states.draft_probs,
    )
    pred_sp, acc_sp = backend.verify(
        LogitsProcessorOutput(next_token_logits=target_logits.clone()),
        info_sparse,
        out,
        tree=None,
    )
    pred_ref, acc_ref = ref_backend.verify(
        LogitsProcessorOutput(next_token_logits=target_logits.clone()),
        info_dense,
        ref_out,
        tree=None,
    )
    assert torch.equal(pred_sp, pred_ref)
    assert torch.equal(acc_sp, acc_ref)


@pytest.mark.skipif(
    not current_platform().is_nvidia, reason="NVIDIA FlashInfer sparse path"
)
def test_dflash2_canonical_sparse_rejects_wider_draft_vocab(monkeypatch):
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    states = _states()
    drafter = _dflash2(states)
    drafter.draft_vocab_size = VOCAB + 8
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
    with pytest.raises(ValueError, match="draft_vocab_size"):
        drafter.bind_sampling_backend(FlashInferSamplingBackend(config))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("sampled", [True, False])
def test_incremental_candidate_step_matches_sparse_walk(sampled):
    torch.manual_seed(0)
    device = "cuda"
    states = RuntimeStates(POOL, VOCAB, VOCAB, N, device)
    drafter = _dflash2(states)
    drafter.device = device
    drafter.draft_vocab_size = VOCAB
    drafter.input_buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_BS * N,
        state_write_padding_pool_index=POOL,
        device=device,
    )
    if sampled:
        backend = _triton_backend(enable_speculative_sampling=True, device=device)
        drafter.bind_sampling_backend(backend)
        pools = drafter._walk_pools
        pools.temperature[2], pools.top_k[2] = 0.7, TOP_K_DISABLED
        pools.temperature[5], pools.top_k[5] = 1.0, 1
        pools.seed[2], pools.seed[5] = 123, 456
        states.valid_cache_lengths[2], states.valid_cache_lengths[5] = 40, 90
    else:
        drafter._walk_pools = SpeculativeSamplingPools(
            temperature=torch.ones((1,), dtype=torch.float32, device=device),
            top_k=torch.ones((1,), dtype=torch.int32, device=device),
            top_p=torch.ones((1,), dtype=torch.float32, device=device),
            seed=torch.zeros((1,), dtype=torch.int64, device=device),
        )
        drafter._greedy_pool_indices = torch.zeros(
            (MAX_BS,), dtype=torch.int64, device=device
        )
        drafter._greedy_table_rows = torch.arange(
            MAX_BS, dtype=torch.int64, device=device
        )
        drafter._greedy_q = DraftTreeQ.zeros(MAX_BS, STEPS, K, N, device)
    slots = torch.tensor([2, 5], device=device)
    drafter.input_buffers.req_pool_indices_buf[:2] = slots
    drafter.input_buffers.state_write_req_pool_indices_buf[:2] = slots
    ids, scores, anchors = _lattice()
    full_out = torch.empty(2, N, dtype=torch.int32, device=device)
    drafter._walk(ids, scores, anchors, full_out)
    tables = states.future_draft_q if sampled else drafter._greedy_q
    expected_tables = {
        name: getattr(tables, name).clone() for name in ("q", "q_ids", "pos", "slot")
    }
    step_out = torch.empty_like(full_out)
    rows = torch.arange(2, device=device)
    lanes = torch.zeros(2, dtype=torch.int64, device=device)
    for step in range(STEPS):
        tokens = drafter._sample_candidate_step(
            ids, scores[rows, step, lanes], anchors, step_out, step=step
        )
        lanes = (ids[:, step] == tokens[:, None]).int().argmax(dim=1)
    assert torch.equal(step_out, full_out)
    for name, want in expected_tables.items():
        assert torch.equal(getattr(tables, name), want), name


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
    executor.sampling_backend = _triton_backend(enable_speculative_sampling=True)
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
    drafter.device = states.device
    drafter.draft_vocab_size = states.vocab_size
    drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, states.device)
    drafter.draft_sampler = None
    drafter.spec_num_tokens = N
    drafter.selector_top_k = K
    drafter._walk_pools = SpeculativeSamplingPools(
        temperature=torch.ones(1),
        top_k=torch.ones(1, dtype=torch.int32),
        top_p=torch.ones(1),
        seed=torch.zeros(1, dtype=torch.int64),
    )
    drafter._draft_q = None
    drafter._canonical_sparse_q = False
    drafter._round_offsets = None
    drafter._canonical_workspace = None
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

    # With a drafter, the q it records decides: DFlash2 records the sparse q
    # for a verifier that reads it, base DFLASH the dense rows.
    executor.sampling_backend = _triton_backend(enable_speculative_sampling=True)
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
