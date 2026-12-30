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

"""DFLASH with a DFlash2 selector: the sparse draft q
the walk records in ``RuntimeStates.future_draft_q``, its reset on admission,
and the drafter's binding to the triton verifier. DSpark, the other block
drafter, keeps the step drafters' dense q and shared sampler."""

from __future__ import annotations

import dataclasses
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
from transformers import PretrainedConfig  # noqa: E402

from tokenspeed.runtime.execution.drafter.base import BaseDrafter  # noqa: E402
from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (  # noqa: E402
    DeepseekV41DSpark,
)
from tokenspeed.runtime.execution.drafter.dflash import DFlash  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2  # noqa: E402
from tokenspeed.runtime.execution.drafter.dspark import DSpark  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle import Eagle  # noqa: E402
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
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.models import muse_spark_dflash2_monokernel  # noqa: E402
from tokenspeed.runtime.models.muse_spark_dflash2_monokernel import (  # noqa: E402
    DFlash2MonokernelState,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    GreedySamplingBackend,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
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


def _sampling_config(device: str) -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device=device,
        enable_packed_verify=False,
    )


def _triton_backend(*, device: str = "cpu") -> TritonSamplingBackend:
    config = _sampling_config(device)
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
    backend = _triton_backend(device=device)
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
    drafter._walk(candidate_ids, scores, anchors, out, step=None)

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
        point_ids=False,
    )
    assert torch.equal(out, expected_out)
    # The greedy row has an explicit point distribution in every step.
    expected.slot[1:, 1:] = torch.arange(STEPS, device=device)
    for name in ("q", "q_ids", "pos", "slot"):
        table, want, old = (
            getattr(draft_q, name),
            getattr(expected, name),
            getattr(before, name),
        )
        assert torch.equal(table[write_slots], want), name
        untouched = [row for row in range(POOL + 1) if row not in write_slots]
        assert torch.equal(table[untouched], old[untouched]), name
    # Both the sampled and greedy draws have a recorded proposal.
    assert draft_q.slot[2].tolist() == [-1, *range(STEPS)]
    assert draft_q.slot[5].tolist() == [-1, *range(STEPS)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("filters", ["top_p", "mixed", "none", "top_k"])
@pytest.mark.parametrize("incremental", [False, True])
def test_sparse_pd_round_trip_preserves_verify(filters, incremental):
    states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cuda")
    drafter = _dflash2(states)
    drafter.draft_vocab_size = VOCAB
    drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
    backend = _triton_backend(device="cuda")
    drafter.bind_sampling_backend(backend)
    params = [
        SamplingParams(
            temperature=0.7,
            seed=7 + i,
            top_k=8 if filters == "top_k" else -1,
            top_p=1.0 if filters == "none" else 0.8,
        )
        for i in range(2)
    ]
    if filters == "mixed":
        params[1] = SamplingParams(temperature=0, seed=8)
    for sp in params:
        sp.normalize(None)
    source, dest = [2, 1], [3, 5]
    backend.prepare_step([11, 12], source, params, N)
    slots = torch.tensor(source, device="cuda")
    drafter.input_buffers.req_pool_indices_buf[:2].copy_(slots)
    drafter.input_buffers.state_write_req_pool_indices_buf[:2].copy_(slots)
    out = torch.empty(2, N, device="cuda", dtype=torch.int32)
    ids, scores, anchors = _lattice()
    if incremental:
        batch = torch.arange(2, device="cuda")
        lane = torch.zeros_like(batch)
        for step in range(STEPS):
            token = drafter._sample_candidate_step(
                ids, scores[batch, step, lane], anchors, out, step=step
            )
            lane = (ids[:, step] == token[:, None]).int().argmax(dim=1)
    else:
        drafter._walk(ids, scores, anchors, out, step=None)
    assert torch.equal(states.draft_sample_ids[slots], out[:, 1:])
    states.future_input_map[slots] = out
    states.mark_spec_candidates_drafted(slots)
    rows = states.bootstrap_draft_probs(slots)
    assert (rows[0].count_nonzero(dim=-1) == K).all()
    if filters == "mixed":
        assert (rows[1].count_nonzero(dim=-1) == 1).all()
    for dst, window, frame in zip(dest, out.tolist(), rows.cpu(), strict=True):
        states.write_remote_spec_candidate_ids(dst, window, frame.numpy().tobytes())
    landed = torch.tensor(dest, device="cuda")
    assert torch.equal(
        rows.view(torch.int32), states.bootstrap_draft_probs(landed).view(torch.int32)
    )
    logits = torch.randn(
        2 * N, VOCAB, generator=torch.Generator().manual_seed(3)
    ).cuda()

    def verify(indices):
        info = SamplingBatchInfo(
            req_pool_indices=indices,
            valid_cache_lengths=states.valid_cache_lengths,
            draft_q=states.future_draft_q,
            vocab_size=VOCAB,
        )
        tokens, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            states.future_input_map[indices],
            tree=None,
        )
        return [
            row[:length]
            for row, length in zip(
                tokens.view(2, N).tolist(), lengths.tolist(), strict=True
            )
        ]

    expected = verify(slots)
    backend.prepare_step([13, 14], dest, params, N)
    assert verify(landed) == expected
    overflow = torch.full((STEPS, VOCAB), 1.0 / VOCAB)
    states.write_remote_spec_candidate_ids(
        dest[0], out[0].tolist(), overflow.numpy().tobytes()
    )
    assert states.invalid_draft_rows(landed, out[:, 1:]).tolist() == [True, False]


@pytest.mark.parametrize("bad", [1.1, float("inf"), float("nan"), -0.1, 0.1])
def test_sparse_landing_rejects_invalid_unselected_mass(bad):
    table = DraftTreeQ.zeros(2, 2, 3, 3, "cpu")
    rows = torch.tensor([[0.75, 0.0, 0.25, bad], [0.0, 0.0, 1.0, 0.0]])
    table.load_chain(1, rows, torch.tensor([0, 2]))
    assert table.slot[1].tolist() == [-1, -1, 1]


def test_sparse_zero_fill_and_selector_width():
    table = DraftTreeQ.zeros(2, 2, 3, 3, "cpu")
    rows = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
    table.load_chain(1, rows, torch.tensor([0, 1]))
    assert torch.equal(table.dense_chain(torch.tensor([1]), 3)[0], rows)
    table.load_chain(1, rows, torch.tensor([1, 1]))
    assert table.slot[1].tolist() == [-1, -1, 1]
    with pytest.raises(ValueError, match="selector width"):
        table.load_chain(1, rows[:, :2], torch.tensor([0, 1]))


def test_a_reset_slot_invalidates_its_sparse_steps():
    """A new owner cannot inherit a previous occupant's proposal slots."""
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


def test_base_dflash_binds_triton_dense_proposals():
    states = _states()
    states.init_draft_probs(spec_num_tokens=N, reject_threshold=2.0)
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(
        drafter,
        spec_num_tokens=N,
        runtime_states=states,
        input_buffers=InputBuffers(MAX_BS, MAX_BS * N, POOL, "cpu"),
    )
    drafter._shares_dp_head = False
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=VOCAB),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    drafter.bind_sampling_backend(_triton_backend())
    assert drafter.draft_sampler is not None
    assert not drafter.logits_processor.do_argmax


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
    backend = _triton_backend()
    assert backend.reads_sparse_draft_q() is reads_sparse


@pytest.mark.parametrize(
    ("rejection_method", "width", "adaptive", "expected_fi", "expected_full"),
    [
        ("standard", 8, False, True, True),
        ("block", 8, False, True, False),
        ("block", 32, False, True, False),
        ("block", 33, False, False, False),
        ("standard", 8, True, False, True),
    ],
)
def test_flashinfer_reads_sparse_q_capability(
    monkeypatch,
    rejection_method: str,
    width: int,
    adaptive: bool,
    expected_fi: bool,
    expected_full: bool,
):
    from tokenspeed_kernel.ops.sampling.cuda import (
        sparse_speculative_sampling_available,
    )

    from tokenspeed.runtime.sampling.backends.flashinfer_full import (
        FlashInferFullSamplingBackend,
    )

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", rejection_method
    )
    monkeypatch.setitem(global_server_args_dict, "enable_adaptive_verify", adaptive)
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=width,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cpu",
        enable_packed_verify=False,
    )
    fi = FlashInferSamplingBackend(cfg)
    fi_full = FlashInferFullSamplingBackend(cfg)
    want_fi = expected_fi and sparse_speculative_sampling_available
    want_full = expected_full and sparse_speculative_sampling_available
    assert fi.reads_sparse_draft_q() is want_fi
    assert fi.uses_canonical_sparse_draft_q() is want_fi
    assert fi_full.reads_sparse_draft_q() is want_full
    assert fi_full.uses_canonical_sparse_draft_q() is want_full


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="FlashInfer canonical sparse verification requires an NVIDIA GPU",
)
@pytest.mark.parametrize("vocab", [256, 32768])
@pytest.mark.parametrize(
    ("backend_kind", "rejection_method"),
    [
        ("flashinfer", "standard"),
        ("flashinfer", "block"),
        ("flashinfer_full", "standard"),
    ],
)
def test_dflash2_flashinfer_canonical_sparse_matches_dense_rl_bitwise(
    monkeypatch, vocab: int, backend_kind: str, rejection_method: str
):
    from tokenspeed.runtime.sampling.backends.flashinfer_full import (
        FlashInferFullSamplingBackend,
    )

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", rejection_method
    )
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    monkeypatch.setitem(global_server_args_dict, "enable_adaptive_verify", False)
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)

    backend_cls = (
        FlashInferFullSamplingBackend
        if backend_kind == "flashinfer_full"
        else FlashInferSamplingBackend
    )
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=vocab,
        device="cuda",
        enable_packed_verify=False,
    )

    # 1. Sparse canonical path via ModelExecutor allocation.
    executor = ModelExecutor.__new__(ModelExecutor)
    states_sp = RuntimeStates(POOL, vocab, vocab, N, "cuda")
    executor.runtime_states = states_sp
    executor._samples_from_vocab_shard = False
    drafter_sp = executor.drafter = _dflash2(states_sp)
    drafter_sp.device, drafter_sp.draft_vocab_size = "cuda", vocab
    drafter_sp.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
    drafter_sp._shares_dp_head = False
    drafter_sp.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=vocab),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    backend_sp = executor.sampling_backend = backend_cls(cfg)
    executor._init_draft_probs(_executor_config("DFLASH"), N)
    drafter_sp.bind_sampling_backend(backend_sp)
    assert states_sp.draft_probs is None
    assert states_sp.future_draft_q is not None
    assert states_sp.draft_sample_ids is not None
    assert drafter_sp._canonical_sparse_q is True

    # Reject draft_vocab_size > target vocab_size on canonical sparse bind.
    bad_states = RuntimeStates(POOL, vocab, vocab, N, "cuda")
    bad_drafter = _dflash2(bad_states)
    bad_drafter.device, bad_drafter.draft_vocab_size = "cuda", vocab + 8
    bad_drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
    with pytest.raises(ValueError, match="draft_vocab_size"):
        bad_drafter.bind_sampling_backend(backend_sp)

    # 2. Dense canonical reference path (explicitly allocate draft_probs).
    states_dn = RuntimeStates(POOL, vocab, vocab, N, "cuda")
    states_dn.init_draft_probs(spec_num_tokens=N, reject_threshold=2.0)
    drafter_dn = _dflash2(states_dn)
    drafter_dn.device, drafter_dn.draft_vocab_size = "cuda", vocab
    drafter_dn.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
    drafter_dn._shares_dp_head = False
    drafter_dn.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=vocab),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    backend_dn = backend_cls(cfg)
    drafter_dn.bind_sampling_backend(backend_dn)
    assert states_dn.future_draft_q is None

    slots = torch.tensor([2, 1], dtype=torch.int64, device="cuda")
    for dr, st in ((drafter_sp, states_sp), (drafter_dn, states_dn)):
        dr.input_buffers.req_pool_indices_buf[:2] = slots
        dr.input_buffers.state_write_req_pool_indices_buf[:2] = slots
        dr.input_buffers.seq_lens_buf[:2] = torch.tensor(
            [16, 24], dtype=torch.int32, device="cuda"
        )
        st.valid_cache_lengths[slots] = torch.tensor(
            [10, 20], dtype=torch.int32, device="cuda"
        )
    params = [
        SamplingParams(temperature=0.7, top_p=0.9, seed=7),
        SamplingParams(temperature=0.0, seed=11),
    ]
    for sp in params:
        sp.normalize(None)
    backend_sp.prepare_step([2, 1], [2, 1], params, N)
    backend_dn.prepare_step([2, 1], [2, 1], params, N)
    accept_in = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    drafter_sp._prepare_proposal_sampling(accept_in, num_extends=0)
    drafter_dn._prepare_proposal_sampling(accept_in, num_extends=0)

    gen = torch.Generator().manual_seed(vocab + 13)
    ids = (
        torch.stack(
            [torch.randperm(vocab, generator=gen)[:K] for _ in range(2 * STEPS)]
        )
        .view(2, STEPS, K)
        .cuda()
    )
    scores = (torch.randn(2, STEPS, K, K, generator=gen) * 2.0).cuda()
    scores[:, 0] = scores[:, 0, :1]
    anchors = torch.tensor([5, 9], dtype=torch.int64, device="cuda")

    out_sp = torch.empty((2, N), dtype=torch.int32, device="cuda")
    out_dn = torch.empty((2, N), dtype=torch.int32, device="cuda")
    drafter_sp._walk(ids, scores, anchors, out_sp, step=None)
    drafter_dn._sample_dense(ids, scores, anchors, out_dn)

    assert torch.equal(out_sp, out_dn)
    assert not states_sp.invalid_draft_rows(slots, out_sp[:, 1:]).any()
    assert not states_dn.invalid_draft_rows(slots, out_dn[:, 1:]).any()
    dq = states_sp.future_draft_q
    expected_q = states_dn.draft_probs[slots, :-1].gather(2, dq.q_ids[slots].long())
    assert torch.equal(dq.q[slots].view(torch.int32), expected_q.view(torch.int32))

    # Batch invariance (bs=1 vs bs=2) on the canonical sparse walk.
    out_solo = torch.empty((1, N), dtype=torch.int32, device="cuda")
    drafter_sp.input_buffers.req_pool_indices_buf[:1] = slots[:1]
    drafter_sp.input_buffers.state_write_req_pool_indices_buf[:1] = torch.tensor(
        [3], dtype=torch.int64, device="cuda"
    )
    drafter_sp._prepare_proposal_sampling(accept_in[:1], num_extends=0)
    drafter_sp._walk(ids[:1], scores[:1], anchors[:1], out_solo, step=None)
    assert torch.equal(out_solo[0], out_sp[0])
    assert torch.equal(dq.q[3].view(torch.int32), dq.q[2].view(torch.int32))

    # Restore slots and verify sparse vs dense end-to-end.
    logits = torch.full((2, N, vocab), -4.0, device="cuda")
    logits[:, :-1].scatter_(2, out_sp[:, 1:, None].long(), 4.0)
    logits[:, -1, 0] = 5.0
    tok_sp, len_sp = backend_sp.verify(
        LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1).clone()),
        SamplingBatchInfo(
            req_pool_indices=slots,
            valid_cache_lengths=states_sp.valid_cache_lengths,
            draft_q=dq,
            vocab_size=vocab,
        ),
        out_sp,
        tree=None,
    )
    tok_dn, len_dn = backend_dn.verify(
        LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1).clone()),
        SamplingBatchInfo(
            req_pool_indices=slots,
            valid_cache_lengths=states_dn.valid_cache_lengths,
            draft_probs=states_dn.draft_probs,
            vocab_size=vocab,
        ),
        out_dn,
        tree=None,
    )
    assert torch.equal(len_sp, len_dn)
    assert torch.equal(tok_sp, tok_dn)
    assert len_sp.tolist() == [N, N]
    assert torch.equal(tok_sp.view(2, N)[:, :-1], out_sp[:, 1:])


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
    executor.sampling_backend = _triton_backend()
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
    backend = _triton_backend(device="cuda")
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("method", ["standard", "block"])
def test_triton_walk_uses_the_same_frontier_across_roles_and_chunks(
    monkeypatch, method
):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    lattice = _lattice()
    slots = torch.tensor([2, 1], device="cuda")
    expected = None
    for role in ("null", "prefill", "decode"):
        args = ServerArgs(
            model="x",
            device="cuda",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            sampling_backend="triton",
            sampling_stream="per-request",
            disaggregation_mode=role,
            speculative_num_draft_tokens=N,
            speculative_num_steps=STEPS,
            speculative_rejection_sample_method=method,
        )
        config = SamplingBackendConfig.from_server_args(
            args,
            hf_config=SimpleNamespace(vocab_size=VOCAB),
            max_bs=MAX_BS,
            max_draft_tokens_per_req=N,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
        )
        assert config.max_draft_tokens_per_req == (1 if role == "prefill" else N)
        executor = ModelExecutor.__new__(ModelExecutor)
        backend = executor.sampling_backend = TritonSamplingBackend(config)
        states = executor.runtime_states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cuda")
        executor._samples_from_vocab_shard = False
        drafter = executor.drafter = _dflash2(states)
        drafter.draft_sampler = None
        drafter.device, drafter.draft_vocab_size = "cuda", VOCAB
        buffers = drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, "cuda")
        drafter._shares_dp_head = False
        drafter.logits_processor = LogitsProcessor(
            SimpleNamespace(vocab_size=VOCAB),
            do_argmax=True,
            dp_lm_head_tp=False,
            attn_tp_size=1,
        )
        launch = _executor_config("DFLASH")
        launch.prefill_only = role == "prefill"
        executor._init_draft_probs(launch, N)
        drafter.bind_sampling_backend(backend)
        assert (states.draft_probs is not None) == (method == "block")
        params = [SamplingParams(temperature=1.0, seed=seed) for seed in (7, 123)]
        for param in params:
            param.normalize(None)
        backend.prepare_step([2, 1], [2, 1], params, config.max_draft_tokens_per_req)
        buffers.req_pool_indices_buf[:2].copy_(slots)
        buffers.state_write_req_pool_indices_buf[:2].copy_(slots)
        buffers.seq_lens_buf[:2].fill_(64)
        accepted = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
        for prefix in (0, 48):
            # The same frontier reached by cold, chunked, or speculative execution.
            states.valid_cache_lengths[slots] = (
                64 - accepted if role == "decode" else prefix
            )
            before = states.valid_cache_lengths.clone()
            drafter._prepare_proposal_sampling(
                accepted, num_extends=0 if role == "decode" else 2
            )
            out = torch.empty((2, N), dtype=torch.int32, device="cuda")
            if drafter.draft_sampler is None:
                drafter._walk(*lattice, out, step=None)
            else:
                drafter._sample_dense(*lattice, out)
            states.future_input_map[slots] = out
            states.mark_spec_candidates_drafted(slots)
            q = states.bootstrap_draft_probs(slots)
            assert torch.equal(before, states.valid_cache_lengths)
            assert not states.invalid_draft_rows(slots, out[:, 1:]).any()
            if expected is None:
                expected = out, q
            assert torch.equal(out, expected[0])
            assert torch.equal(q, expected[1])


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
    drafter.model = _HeadlessDraftModel()
    drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=VOCAB),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    drafter._adaptive_enabled = False
    drafter.runtime_states = states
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
    return drafter


def _greedy_dflash2(
    device: str, *, adaptive: bool = False
) -> tuple[DFlash2, RuntimeStates]:
    """A DFlash2 whose proposal storage the executor chose for the greedy backend."""
    states = RuntimeStates(POOL, VOCAB, VOCAB, N, device)
    drafter = _dflash2(states)
    drafter._adaptive_enabled = adaptive
    drafter.input_buffers = InputBuffers(MAX_BS, MAX_BS * N, POOL, device)
    drafter.device, drafter.draft_vocab_size = device, VOCAB
    drafter.draft_sampler, drafter._pick_logits = None, None
    drafter._shares_dp_head = False
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter, executor.runtime_states = drafter, states
    executor._samples_from_vocab_shard = False
    executor.sampling_backend = GreedySamplingBackend(_sampling_config(device))
    executor._init_draft_probs(_executor_config("DFLASH"), N)
    drafter.bind_sampling_backend(executor.sampling_backend)
    return drafter, states


def test_greedy_dflash2_publishes_ids_without_a_dense_q():
    drafter, states = _greedy_dflash2("cpu")
    assert states.point_proposals
    assert states.draft_probs is None and states.future_draft_q is None
    assert states.draft_sample_ids.shape == (POOL + 1, STEPS)
    assert drafter.draft_sampler is None and drafter._pick_logits is None
    # The point walk neither reads nor writes tables, so it binds one
    # placeholder row.
    assert drafter._draft_q.q.shape == (1, STEPS, K)


def test_greedy_dflash2_keeps_dense_rows_for_adaptive_verify():
    drafter, states = _greedy_dflash2("cpu", adaptive=True)
    assert not states.point_proposals
    assert states.draft_probs.shape == (POOL + 1, N, VOCAB)
    assert drafter.draft_sampler is not None


@pytest.mark.parametrize(
    "config, adaptive, served",
    [
        ({}, False, True),
        ({"enable_nan_detection": True}, False, False),
        ({"enable_output_cumulative_probs": True}, False, False),
        ({"enable_output_logprobs": True}, False, False),
        ({}, True, False),
    ],
    ids=["greedy", "nan-detection", "cumulative-probs", "logprobs", "adaptive"],
)
def test_the_target_head_monokernel_binds_only_where_the_ids_suffice(
    monkeypatch, config, adaptive, served
):
    """The head returns ids, not logits: the target's processor gets it only
    when the verifier and the drafter read nothing else, and a binding that
    reads more takes an earlier head away."""
    drafter, _ = _greedy_dflash2("cpu", adaptive=adaptive)
    state = DFlash2MonokernelState.__new__(DFlash2MonokernelState)
    state.packed_head, state.bases, state.cpu_group = object(), None, None
    state.target_scratch, state.target_pairs = torch.zeros(4), 4
    monkeypatch.setattr(
        muse_spark_dflash2_monokernel,
        "prepare_muse_spark_target_head",
        lambda **_: SimpleNamespace(scratch_pairs=4),
    )
    drafter.model.monokernel_state = state
    processor = drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=VOCAB),
        do_argmax=True,
        dp_lm_head_tp=False,
        tp_rank=0,
        tp_size=8,
        tp_group=tuple(range(8)),
        attn_tp_size=8,
    )
    processor.final_logit_softcapping = 30.0
    processor.decode_argmax = "the head of an earlier binding"
    backend = GreedySamplingBackend(
        dataclasses.replace(_sampling_config("cpu"), **config)
    )
    drafter.bind_sampling_backend(backend)
    if served:
        assert sorted(processor.decode_argmax.heads) == [8, 16]
    else:
        assert processor.decode_argmax is None


def _tied_lattice() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unsorted candidates whose first step ties on lanes 0 and 2. Either lane
    leads to a different best edge in step 1, and so to a different window."""
    candidate_ids = torch.tensor([[[29, 11, 3], [7, 30, 2], [5, 1, 9]]])
    scores = torch.zeros(1, STEPS, K, K)
    scores[0, 0] = torch.tensor([4.0, 1.0, 4.0])
    scores[0, 1, 0] = torch.tensor([9.0, 0.0, 0.0])
    scores[0, 1, 2] = torch.tensor([0.0, 9.0, 0.0])
    scores[0, 2, 0] = torch.tensor([9.0, 0.0, 0.0])
    scores[0, 2, 1] = torch.tensor([0.0, 6.0, 6.0])
    tensors = (candidate_ids, scores, torch.tensor([5]))
    return tuple(t.repeat(2, *[1] * (t.ndim - 1)).cuda() for t in tensors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("ties", ["none", "chosen", "integer"])
def test_the_point_walk_proposes_the_dense_walks_ids(ties):
    point, _ = _greedy_dflash2("cuda")
    dense, states = _greedy_dflash2("cuda", adaptive=True)
    slots = torch.tensor([2, 1], device="cuda")
    dense.input_buffers.req_pool_indices_buf[:2] = slots
    dense.input_buffers.state_write_req_pool_indices_buf[:2] = slots
    for seed in range(1 if ties == "chosen" else 16):
        ids, scores, anchors = _tied_lattice() if ties == "chosen" else _lattice(seed)
        if ties == "integer":
            scores = scores.round()  # Most steps tie.
        outs = [torch.zeros(2, N, dtype=torch.int32, device="cuda") for _ in range(2)]
        point._walk(ids, scores, anchors, outs[0], step=None)
        dense._sample_dense(ids, scores, anchors, outs[1])
        assert torch.equal(*outs)
        assert not states.invalid_draft_rows(slots, outs[1][:, 1:]).any()
        if ties == "chosen":
            assert outs[0].tolist() == [[5, 3, 30, 1]] * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_per_step_point_walk_matches_the_whole_chain():
    """A head that draws step by step gets the whole-chain point tokens."""
    drafter, _ = _greedy_dflash2("cuda")
    batch = torch.arange(2, device="cuda")
    for seed in range(8):
        ids, scores, anchors = _lattice(seed)
        scores = scores.round()  # Most steps tie; both go to the lowest id.
        whole, stepped = (
            torch.zeros(2, N, dtype=torch.int32, device="cuda") for _ in range(2)
        )
        drafter._walk(ids, scores, anchors, whole, step=None)
        lane = torch.zeros_like(batch)
        for step in range(STEPS):
            token = drafter._sample_candidate_step(
                ids, scores[batch, step, lane], anchors, stepped, step=step
            )
            lane = (ids[:, step] == token[:, None]).int().argmax(dim=1)
        assert torch.equal(stepped, whole)

    # A non-finite last step keeps -1 in the block but returns a valid ID.
    ids, scores, anchors = _lattice(0)
    scores[1, STEPS - 1] = float("nan")
    stepped = torch.zeros(2, N, dtype=torch.int32, device="cuda")
    lane = torch.zeros_like(batch)
    for step in range(STEPS):
        token = drafter._sample_candidate_step(
            ids, scores[batch, step, lane], anchors, stepped, step=step
        )
        lane = (ids[:, step] == token[:, None]).int().argmax(dim=1)
    assert stepped[1, STEPS] == -1
    assert token[1] == 0
    assert token[0] == stepped[0, STEPS]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_a_point_walk_window_survives_the_pd_handoff():
    prefill, source = _greedy_dflash2("cuda")
    _, landed = _greedy_dflash2("cuda")
    out = torch.zeros(3, N, dtype=torch.int32, device="cuda")
    # The third row is graph padding, written to the reserved slot.
    lattice = [torch.cat([t, t[:1]]) for t in _lattice(seed=3)]
    slots = torch.tensor([2, 1, POOL], device="cuda")
    prefill._walk(*lattice, out, step=None)
    source.publish_draft_window(slots, out, proposed=True)
    assert torch.equal(source.draft_sample_ids[slots], out[:, 1:])
    untouched = [0, *range(3, POOL)]
    assert (source.draft_sample_ids[untouched] == -1).all()
    assert not source.spec_candidates_ready[untouched].any()

    rows = source.bootstrap_draft_probs(slots[:2])
    assert torch.equal(rows, F.one_hot(out[:2, 1:].long(), VOCAB).float())
    for row, slot in enumerate((4, 5)):
        landed.write_remote_spec_candidate_ids(
            slot, out[row].tolist(), rows[row].cpu().numpy().tobytes()
        )
    remote = torch.tensor([4, 5], device="cuda")
    assert torch.equal(landed.future_input_map[remote], out[:2])
    assert torch.equal(landed.draft_sample_ids[remote], out[:2, 1:])
    assert not landed.invalid_draft_rows(remote, out[:2, 1:]).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_point_step_fails_only_its_request_at_handoff(bad):
    drafter, states = _greedy_dflash2("cuda")
    candidate_ids, scores, anchors = _lattice()
    scores[0, 1] = bad
    out = torch.zeros(2, N, dtype=torch.int32, device="cuda")
    drafter._walk(candidate_ids, scores, anchors, out, step=None)
    assert out[0, 2] == -1 and (out[0, [1, 3]] >= 0).all() and (out[1] >= 0).all()
    slots = torch.tensor([2, 1], device="cuda")
    states.publish_draft_window(slots, out, proposed=True)
    assert states.invalid_draft_rows(slots, out[:, 1:]).tolist() == [True, False]
    rows = states.bootstrap_draft_probs(slots)
    first = rows[:, 0].gather(1, out[:, 1:2].long())
    assert first.flatten().tolist() == [0.0, 1.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_the_point_walk_replays_in_a_cuda_graph():
    drafter, _ = _greedy_dflash2("cuda")
    candidate_ids, scores, anchors = _lattice()
    out = torch.zeros(2, N, dtype=torch.int32, device="cuda")
    drafter._walk(candidate_ids, scores, anchors, out, step=None)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        drafter._walk(candidate_ids, scores, anchors, out, step=None)
    fresh_ids, fresh_scores, _ = _lattice(seed=1)
    candidate_ids.copy_(fresh_ids)
    scores.copy_(fresh_scores)
    graph.replay()
    expected = torch.zeros_like(out)
    drafter._walk(fresh_ids, fresh_scores, anchors, expected, step=None)
    assert torch.equal(out, expected)


def test_dflash2_binds_a_sparse_q_and_the_verifiers_pools():
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=N,
        device="cpu",
    )
    drafter = _dflash2(states)
    backend = _triton_backend()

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
    pools.top_p[2] = 0.4
    assert drafter._walk_pools.top_p[2] == 1.0
    assert drafter._walk_pools.seed is pools.seed


def test_unbound_selector_refuses_to_publish_a_greedy_chain():
    drafter = _dflash2(_states())
    with pytest.raises(RuntimeError, match="bound proposal tables"):
        drafter._walk(
            torch.empty(1, STEPS, K),
            torch.empty(1, STEPS, K, K),
            torch.zeros(1),
            torch.empty(1, N),
            step=None,
        )


@pytest.mark.parametrize(
    "prefill_only, points, ngram, launches",
    [
        (False, True, False, ["load"]),
        (False, True, True, []),
        (True, True, False, ["publish"]),
        (True, False, False, []),
    ],
)
def test_input_window_warmup_follows_the_role(
    monkeypatch, prefill_only, points, ngram, launches
):
    """A prefill-only worker publishes proposals but never reads a window."""
    from tokenspeed.runtime.execution import model_executor

    seen = []
    publish = model_executor.publish_point_window

    def record_publish(slots, window, future, samples, ready):
        seen.append("publish")
        publish(slots, window, future, samples, ready)
        assert (window.dtype, window.shape) == (torch.int32, (1, N))

    monkeypatch.setattr(model_executor, "publish_point_window", record_publish)
    monkeypatch.setattr(
        model_executor, "load_decode_window", lambda *a, **kw: seen.append("load")
    )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.config = SimpleNamespace(prefill_only=prefill_only)
    states = executor.runtime_states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cpu")
    if points:
        states.init_point_proposals(N)
    executor.input_buffers = SimpleNamespace(
        ngram_previous_tokens_buf=torch.zeros(1) if ngram else None
    )
    before = states.future_input_map.clone(), states.spec_candidates_ready.clone()
    executor._warmup_input_windows(torch.full((1,), POOL, dtype=torch.int64))
    assert seen == launches
    assert torch.equal(states.future_input_map, before[0])
    assert torch.equal(states.spec_candidates_ready, before[1])


def _executor_config(spec_algo: str | None) -> ModelExecutorConfig:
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
        enable_adaptive_verify=False,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        spec_algo=spec_algo,
        spec_num_tokens=N,
        acl_graph_memory_policy="discard",
    )


def test_v41_greedy_keeps_raw_proposals_without_dense_q():
    states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cpu")
    drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    BaseDrafter.__init__(
        drafter,
        N,
        runtime_states=states,
        input_buffers=InputBuffers(MAX_BS, MAX_BS * N, POOL, device="cpu"),
        vocab_size=VOCAB,
    )
    drafter.device = torch.device("cpu")
    drafter.draft_model = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1))
    )
    drafter.model = SimpleNamespace(
        markov_projection=SimpleNamespace(num_embeddings_per_partition=VOCAB)
    )
    drafter.candidates = None
    drafter.partials = None
    drafter._sampled_workspace = None
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = drafter
    executor.runtime_states = states
    executor._samples_from_vocab_shard = False
    executor.sampling_backend = GreedySamplingBackend(_sampling_config("cpu"))
    executor._init_draft_probs(_executor_config("DSPARK"), N)
    assert states.draft_probs is None
    assert states.point_proposals
    drafter.bind_sampling_backend(executor.sampling_backend)
    assert drafter.candidates is not None
    assert drafter._sampled_workspace is None

    window = torch.tensor([[VOCAB, 4, -1, VOCAB]], dtype=torch.int32)
    drafter._clamp_output_ids(window)
    assert window.tolist() == [[VOCAB - 1, 4, -1, VOCAB]]


def test_dspark_keeps_the_dense_q_and_the_shared_sampler():
    # DSpark samples its Markov steps from full-vocab logits through the
    # shared draft sampler; only DFLASH (DFlash2) records a sparse q instead.
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = None
    # Intermediate pipeline stages may produce draft context, but only the
    # stage that draws the candidates needs proposal storage.
    for spec_algo in ("DFLASH", "DSPARK", "MTP", None):
        executor.runtime_states = RuntimeStates(
            req_pool_size=POOL,
            input_vocab_size=VOCAB,
            vocab_size=VOCAB,
            output_length=N,
            device="cpu",
        )
        config = _executor_config(spec_algo)
        executor._init_draft_probs(config, N)
        assert executor.runtime_states.draft_probs is None

    # With a drafter, the q it records decides: DFlash2 records the sparse q,
    # base DFLASH the dense rows.
    executor.sampling_backend = _triton_backend()
    for drafter_cls, dense in ((DFlash2, False), (DFlash, True), (DSpark, True)):
        executor.drafter = drafter_cls.__new__(drafter_cls)
        executor.runtime_states = RuntimeStates(
            req_pool_size=POOL,
            input_vocab_size=VOCAB,
            vocab_size=VOCAB,
            output_length=N,
            device="cpu",
        )
        executor._samples_from_vocab_shard = False
        executor._init_draft_probs(_executor_config(drafter_cls.spec_algorithm), N)
        assert (executor.runtime_states.draft_probs is not None) == dense
    executor.drafter = None

    drafter = DSpark.__new__(DSpark)
    drafter._adaptive_enabled = False
    drafter._shares_dp_head = False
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

    drafter.bind_sampling_backend(_triton_backend())

    # Without the sampler the Markov steps would propose argmax blocks and
    # record no q, so verify would reject every draft.
    assert isinstance(drafter.draft_sampler, DraftProposalSampler)
    assert not drafter.logits_processor.do_argmax


class _HeadlessDraftModel(torch.nn.Module):
    """A DFLASH draft model: no ``lm_head``, it projects through the target's."""

    def __init__(self):
        super().__init__()
        self.monokernel_state = None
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


@pytest.mark.parametrize(
    "algorithm,prefill,columns",
    [("DFLASH", False, VOCAB), ("EAGLE3", True, VOCAB), ("EAGLE3", False, VOCAB // 2)],
)
def test_proposal_width_under_a_sharded_target(algorithm, prefill, columns):
    config = _executor_config(algorithm)
    config.prefill_only = prefill
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = RuntimeStates(POOL, VOCAB, VOCAB, N, "cpu")
    if algorithm == "EAGLE3":
        drafter = Eagle.__new__(Eagle)
        drafter.hot_token_ids = torch.tensor([5, 7, 19])
        model = SimpleNamespace(lm_head=torch.nn.Linear(4, 3))
    else:
        drafter = DFlash.__new__(DFlash)
        model = _HeadlessDraftModel()
    BaseDrafter.__init__(
        drafter, spec_num_tokens=N, draft_model_runner=SimpleNamespace(model=model)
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

    executor._init_draft_probs(config, N)
    assert executor.runtime_states.draft_probs.shape == (POOL + 1, N, columns)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))


@pytest.mark.parametrize("bad_id", [-1, VOCAB, 3])
def test_sparse_pd_export_rejects_invalid_unselected_id(bad_id):
    states = _states()
    states.init_draft_sample_ids(N)
    slots = torch.tensor([3, 1])
    table = states.future_draft_q
    table.q[slots] = torch.tensor([0.5, 0.25, 0.25])
    table.q_ids[slots] = torch.tensor([2, 3, 4], dtype=torch.int32)
    table.slot[slots, 1:] = torch.arange(STEPS, dtype=torch.int32)
    states.future_input_map[slots, 1:] = 2
    states.record_draft_samples(slots, states.future_input_map[slots, 1:], step=0)
    states.mark_spec_candidates_drafted(slots)
    table.q_ids[3, -1, 2] = bad_id
    rows = states.bootstrap_draft_probs(slots)
    assert rows[0, 0, 2] == 0
    assert torch.equal(rows[1], table.dense_chain(slots[1:], VOCAB)[0])
