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

"""CPU tests for Ascend per-request Philox chain streams and deferred logits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.context import ForwardOutputLayout
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.logits_processor_output import (
    DeferredLogitsOutput,
    DeferredVerifyResult,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends import ascend_full as mod
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams


@pytest.fixture
def cpu_backend(monkeypatch: pytest.MonkeyPatch):
    class _Workspace:
        mega_scratch = None

        @staticmethod
        def create(**kwargs):
            return _Workspace()

    has_accel = torch.cuda.is_available() or (
        hasattr(torch, "npu") and torch.npu.is_available()
    )
    if not has_accel:
        real_empty = torch.empty

        def _cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", _cpu_empty)

    monkeypatch.setattr(mod, "SamplingWorkspace", _Workspace)
    monkeypatch.setattr(mod, "has_mega_verify_sampling", lambda: False)
    monkeypatch.setattr(
        mod, "prepare_sampling_scores", lambda logits, *args: logits.float()
    )
    monkeypatch.setattr(
        mod,
        "gather_and_expand_scalars",
        lambda slots, *, n, **kw: (torch.ones(slots.numel() * n),) * 6,
    )
    monkeypatch.setattr(
        mod, "fused_topk_topp_renorm", lambda scores, k, p: scores.softmax(-1)
    )
    monkeypatch.setattr(mod, "min_p_renorm_prob", lambda probs, p: probs)
    monkeypatch.setattr(
        mod,
        "sample_from_probs",
        lambda probs, coins, ws, out=None: (
            out.copy_(probs.argmax(-1).int())
            if out is not None
            else probs.argmax(-1).int()
        ),
    )

    def make(
        *,
        sampling_stream: str = "per-request",
        width: int = 3,
        tp_group=None,
        disaggregation_mode: str = "null",
    ):
        return mod.AscendFullSamplingBackend(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                sampling_stream=sampling_stream,
                logprob_order="torch",
                enable_packed_verify=False,
                enable_nan_detection=True,
                max_bs=8,
                max_draft_tokens_per_req=width,
                max_req_pool_size=8,
                vocab_size=16,
                device="cpu",
                enable_tp_sync=False,
                tp_group=tp_group,
                disaggregation_mode=disaggregation_mode,
            )
        )

    return make


def test_per_request_step_hook_skips_cpu_coins_on_pure_chain_decode(cpu_backend):
    backend = cpu_backend(sampling_stream="per-request", width=4)
    sentinel = torch.full_like(backend._coins_packed, -9.0)
    backend._coins_packed.copy_(sentinel)
    params = [SamplingParams(seed=7, temperature=1.0)]

    # Pure chain decode skips CPU RNG refill.
    backend.prepare_step([1], [1], params, num_tokens_per_req=4)
    assert torch.equal(backend._coins_packed, sentinel)

    # Single-token step still fills CPU coins.
    backend.prepare_step([1], [1], params, num_tokens_per_req=1)
    assert (backend._coins_packed[0, 0] > 0).item()

    # Prefill chunk refills CPU coins even when width > 1, then resets flag.
    backend._coins_packed.copy_(sentinel)
    backend.set_prefill_chunks([0], [5], [5])
    backend.prepare_step([1], [1], params, num_tokens_per_req=4)
    assert (backend._coins_packed[0, :4] > 0).all()
    assert (backend._final_coins_buf[0] > 0).item()

    backend._coins_packed.copy_(sentinel)
    backend.prepare_step([1], [1], params, num_tokens_per_req=4)
    assert torch.equal(backend._coins_packed, sentinel)


def test_verification_coins_uses_positions_and_contiguous_buffers(
    cpu_backend, monkeypatch: pytest.MonkeyPatch
):
    recorded = []

    def fake_coins(slots, seeds, positions, *, coins, final_coins):
        assert coins.is_contiguous()
        assert final_coins.is_contiguous()
        recorded.append((slots.clone(), seeds.clone(), positions.clone(), coins.shape))
        coins.fill_(0.25)
        final_coins.fill_(0.75)

    monkeypatch.setattr(mod, "chain_verify_coins", fake_coins)
    backend = cpu_backend(sampling_stream="per-request", width=3)
    backend.prepare_step(
        [1, 2],
        [2, 5],
        [SamplingParams(seed=11), SamplingParams(seed=22)],
        num_tokens_per_req=3,
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([2, 5, 0], dtype=torch.int64),
        valid_cache_lengths=torch.tensor([99, 0, 10, 0, 0, 20, 0, 0, 0]),
        extend_lengths=torch.tensor([4]),
    )
    coins, final = backend._verification_coins(info, 3, 3)
    assert coins.shape == (3, 3) and final.shape == (3,)
    assert recorded[-1][0].tolist() == [0, 1, 2]
    assert recorded[-1][1].tolist() == [11, 22, 0]
    # Slot 2: 10 + 1 + (4 - 1) = 14; slot 5: 20 + 1 = 21; padding slot 0 -> 0.
    assert recorded[-1][2].tolist() == [14, 21, 0]

    # Empty batch skips kernel launch.
    recorded.clear()
    empty_c, empty_f = backend._verification_coins(info, 0, 3)
    assert empty_c.shape == (0, 3) and empty_f.shape == (0,)
    assert recorded == []

    # Missing frontiers raise cleanly.
    with pytest.raises(ValueError, match="cache frontiers"):
        backend._verification_coins(
            SamplingBatchInfo(req_pool_indices=torch.tensor([2])), 1, 3
        )


def test_dp_verify_per_request_uses_sharded_chain_coins(
    cpu_backend, monkeypatch: pytest.MonkeyPatch
):
    recorded = []

    def fake_coins(slots, seeds, positions, *, coins, final_coins):
        recorded.append((seeds.clone(), positions.clone(), coins.shape))
        coins.fill_(0.9)
        final_coins.fill_(0.5)

    class _FakeDpComm:
        def prepare_verify_outputs(self, dtype):
            pass

        def gather_verify_outputs(
            self, *, predict_local, accept_index_local, accept_length_local, pad_bs
        ):
            bs = pad_bs // 2
            full_p = torch.zeros((pad_bs, predict_local.shape[1]), dtype=torch.int32)
            full_l = torch.ones((pad_bs,), dtype=torch.int32)
            full_p[bs:] = predict_local
            full_l[bs:] = accept_length_local
            return full_p, None, full_l

    monkeypatch.setattr(mod, "chain_verify_coins", fake_coins)
    backend = cpu_backend(sampling_stream="per-request", width=3, tp_group=(0, 1))
    backend._dp_rank = 1
    backend._dp_comm = _FakeDpComm()
    backend._predict_local_buf = torch.zeros((6,), dtype=torch.int32)
    backend._accept_index_local_buf = torch.zeros((6,), dtype=torch.int32)
    backend._accept_length_local_buf = torch.zeros((2,), dtype=torch.int32)
    backend.prepare_step(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [SamplingParams(seed=s) for s in (10, 20, 30, 40)],
        num_tokens_per_req=3,
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 2, 3, 4]),
        draft_probs=torch.full((9, 3, 16), 1.0 / 16.0),
        valid_cache_lengths=torch.arange(9, dtype=torch.int32) * 10,
        extend_lengths=torch.tensor([3, 4, 5]),
    )
    logits = LogitsProcessorOutput(torch.zeros((6, 16)))
    logits.logits_layout_plan = SimpleNamespace(effective_bs=4, bucket_bs=4)
    backend.verify(logits, info, torch.ones((4, 3), dtype=torch.int32), tree=None)
    assert len(recorded) == 1
    seeds, positions, shape = recorded[0]
    assert shape == (2, 3)
    assert seeds.tolist() == [30, 40]
    # Rank 1 owns indices [2, 3]: index 2 has extend_length 5 -> 30+1+4=35; index 3 -> 40+1=41.
    assert positions.tolist() == [35, 41]


def test_draft_prepare_round_domain_separation_and_invalid_forced(
    cpu_backend, monkeypatch: pytest.MonkeyPatch
):
    recorded = []

    def fake_coins(slots, seeds, positions, *, coins, final_coins):
        recorded.append((seeds.clone(), positions.clone(), coins.shape))
        coins.fill_(0.5)
        final_coins.fill_(0.5)

    monkeypatch.setattr(mod, "chain_verify_coins", fake_coins)
    monkeypatch.setattr(mod, "resolve_draft_writer", lambda: None)

    backend = cpu_backend(sampling_stream="per-request", width=3)
    backend.prepare_step(
        [1, 2], [2, 5], [SamplingParams(seed=100), SamplingParams(seed=200)], 3
    )
    states = RuntimeStates(8, 16, 16, 3, device="cpu")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    states.valid_cache_lengths.copy_(torch.arange(9, dtype=torch.int32) * 10)
    buffers = InputBuffers(4, 12, 8, device="cpu")
    buffers.req_pool_indices_buf[:2].copy_(torch.tensor([2, 5]))
    buffers.state_write_req_pool_indices_buf[:2].copy_(torch.tensor([2, 5]))
    buffers.seq_lens_buf[:1].copy_(torch.tensor([77]))

    sampler = backend.create_draft_sampler(
        runtime_states=states, input_buffers=buffers, spec_num_tokens=3, vocab_map=None
    )
    sampler.prepare_round(torch.tensor([2, 1]), num_extends=1)
    assert len(recorded) == 1
    seeds, positions, shape = recorded[0]
    assert shape == (2, 2)
    assert seeds.tolist() == [
        100 ^ mod.DRAFT_SEED_DOMAIN,
        200 ^ mod.DRAFT_SEED_DOMAIN,
    ]
    assert positions.tolist() == [77, 51]

    # Empty accept_lengths is a no-op.
    sampler.prepare_round(torch.empty(0, dtype=torch.int32), num_extends=0)
    assert len(recorded) == 1

    # Native writer receives forced=-1 when greedy row has non-finite softmax.
    seen_forced = []

    def fake_writer(q, coins, forced, write, table, out, step, sentinel):
        seen_forced.append(forced.clone())
        out.copy_(forced.clamp_min(0).t())

    sampler._draft_op = fake_writer
    backend._top_k_pool.fill_(1)
    logits = torch.zeros((2, 2, 16))
    logits[0, 0, 3] = 5.0
    logits[0, 1, 2] = torch.nan
    logits[1, 0].fill_(-torch.inf)
    logits[1, 1, 4] = 5.0
    out = torch.empty((2, 2), dtype=torch.int32)
    sampler.propose(logits, step=0, out=out)
    assert seen_forced[0].tolist() == [[3, -1], [-1, 4]]

    # create_draft_sampler rejects missing or mismatched draft_probs tables.
    empty_states = RuntimeStates(8, 16, 16, 3, device="cpu")
    with pytest.raises(ValueError, match="draft_probs"):
        backend.create_draft_sampler(
            runtime_states=empty_states,
            input_buffers=buffers,
            spec_num_tokens=3,
            vocab_map=None,
        )
    wrong_states = RuntimeStates(8, 16, 16, 4, device="cpu")
    wrong_states.init_draft_probs(spec_num_tokens=4, reject_threshold=2.0)
    with pytest.raises(ValueError, match="draft_probs"):
        backend.create_draft_sampler(
            runtime_states=wrong_states,
            input_buffers=buffers,
            spec_num_tokens=3,
            vocab_map=None,
        )

    # Batch mode leaves prepare_round as a no-op.
    batch_backend = cpu_backend(sampling_stream="batch", width=3)
    batch_sampler = batch_backend.create_draft_sampler(
        runtime_states=states, input_buffers=buffers, spec_num_tokens=3, vocab_map=None
    )
    recorded.clear()
    batch_sampler.prepare_round(torch.tensor([2, 1]), num_extends=1)
    assert recorded == []


@dataclass(kw_only=True)
class _FakeDeferred(DeferredLogitsOutput):
    hidden: torch.Tensor
    allow_defer: bool = True
    fused_result: DeferredVerifyResult | None = None
    materialize_calls: int = 0
    verify_calls: int = 0
    last_query_start_loc: torch.Tensor | None = None

    def can_defer_nan_audit(self, ctx) -> bool:
        return self.allow_defer

    def materialize(self) -> None:
        self.materialize_calls += 1
        self.logits_layout_plan = None
        self.next_token_logits = self.hidden.clone()
        pending = NanGuard.consume_deferred_logits_audit(self)
        if pending is not None:
            pending[0]._audit_logits_eager(self, pending[1])

    def verify_deferred(self, backend, info, candidates, *, query_start_loc=None):
        self.verify_calls += 1
        self.last_query_start_loc = query_start_loc
        if self.fused_result is not None:
            NanGuard.consume_deferred_logits_audit(self)
            return self.fused_result
        self.materialize()
        return None


@dataclass(kw_only=True)
class _MaterializeOnlyDeferred(DeferredLogitsOutput):
    hidden: torch.Tensor
    materialize_calls: int = 0

    def materialize(self) -> None:
        self.materialize_calls += 1
        self.logits_layout_plan = None
        self.next_token_logits = self.hidden.clone()


def test_deferred_logits_protocol_nan_guard_sample_and_verify(
    cpu_backend, monkeypatch: pytest.MonkeyPatch
):
    backend = cpu_backend(
        sampling_stream="batch", width=3, disaggregation_mode="decode"
    )
    backend.prepare_step([1], [1], [SamplingParams(seed=3)], num_tokens_per_req=3)
    ctx = SimpleNamespace(
        bs=1,
        num_extends=0,
        decode_query_indptr=None,
        output_layout=ForwardOutputLayout(0, 0, 1, 3),
    )
    guard = NanGuard.create(True, 2, "cpu")
    guard.enable_deferred_logits_audit(True)

    # Plain LogitsProcessorOutput(None) stays untouched.
    plain = LogitsProcessorOutput(None)
    guard.audit_logits(plain, ctx)
    assert plain._deferred_nan_audit is None

    # Deferred output respects can_defer_nan_audit.
    deferred = _FakeDeferred(next_token_logits=None, hidden=torch.zeros((3, 16)))
    guard.audit_logits(deferred, ctx)
    assert deferred._deferred_nan_audit is not None
    assert deferred.next_token_logits is None

    eager = _FakeDeferred(
        next_token_logits=None, hidden=torch.zeros((3, 16)), allow_defer=False
    )
    eager.hidden[0, 0] = torch.nan
    guard.audit_logits(eager, ctx)
    assert eager.materialize_calls == 1
    assert guard.flags[0].item() == 1

    # Deferred outputs never defer NaN auditing on mixed/prefill batches (num_extends > 0).
    guard.reset(1)
    mixed_guard_out = _FakeDeferred(
        next_token_logits=None, hidden=torch.zeros((1, 16)), allow_defer=True
    )
    mixed_guard_out.hidden[0, 0] = torch.nan
    guard.audit_logits(
        mixed_guard_out,
        SimpleNamespace(
            **{
                **ctx.__dict__,
                "num_extends": 1,
                "output_layout": ForwardOutputLayout(1, 1, 0, 1),
            }
        ),
    )
    assert mixed_guard_out.materialize_calls == 1
    assert mixed_guard_out._deferred_nan_audit is None
    assert guard.flags[0].item() == 1

    # Subclass implementing only materialize() uses default can_defer_nan_audit=False.
    guard.reset(1)
    mat_only = _MaterializeOnlyDeferred(
        next_token_logits=None, hidden=torch.zeros((3, 16))
    )
    mat_only.hidden[0, 0] = torch.nan
    guard.audit_logits(mat_only, ctx)
    assert mat_only.materialize_calls == 1
    assert mat_only._deferred_nan_audit is None
    assert guard.flags[0].item() == 1

    # sample() materializes and flushes deferred audit.
    guard.reset(1)
    sample_out = _FakeDeferred(next_token_logits=None, hidden=torch.zeros((1, 16)))
    sample_out.hidden[0, 0] = torch.nan
    guard.audit_logits(
        sample_out,
        SimpleNamespace(
            **{**ctx.__dict__, "output_layout": ForwardOutputLayout(0, 0, 1, 1)}
        ),
    )
    backend.sample(sample_out, SamplingBatchInfo(req_pool_indices=torch.tensor([1])))
    assert sample_out.materialize_calls == 1
    assert guard.flags[0].item() == 1

    # Explicit overrides reject without materializing.
    draft_probs = torch.zeros((9, 3, 16))
    draft_probs[:, :, 1] = 1.0
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1]), draft_probs=draft_probs
    )
    cands = torch.ones((1, 3), dtype=torch.int32)
    override_out = _FakeDeferred(next_token_logits=None, hidden=torch.zeros((3, 16)))
    with pytest.raises(NotImplementedError, match="overrides"):
        backend.verify(
            override_out, replace(info, temperatures=torch.ones(1)), cands, tree=None
        )
    assert override_out.materialize_calls == 0 and override_out.verify_calls == 0

    # project_only=True flow: verify_deferred populates logits, verify finishes rejection.
    backend._coins_buf.fill_(0.9)
    backend._final_coins_buf.fill_(0.5)
    proj_out = _FakeDeferred(next_token_logits=None, hidden=torch.zeros((3, 16)))
    proj_out.hidden[:, 5] = 10.0
    tokens, lengths = backend.verify(proj_out, info, cands, tree=None)
    assert proj_out.verify_calls == 1 and proj_out.materialize_calls == 1
    assert tokens[0].item() == 5 and lengths.item() == 1

    # End-to-end fused Op1 flow: verify_deferred returns (predict, accept_length),
    # and the backend synchronizes TP ranks and updates _counts for the prefix.
    broadcasts = []
    monkeypatch.setattr(
        backend,
        "maybe_broadcast",
        lambda *tensors: broadcasts.append(tuple(t.clone() for t in tensors)),
    )
    backend._counts.zero_()
    expected_l = torch.tensor([2], dtype=torch.int32)
    fused_out = _FakeDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        # Out-of-vocab rejected tail must be zeroed before count indexing and OOV checks.
        fused_result=DeferredVerifyResult(
            predict=torch.tensor([7, 8, 99], dtype=torch.int32),
            accept_length=expected_l,
        ),
    )
    got_p, got_l = backend.verify(fused_out, info, cands, tree=None)
    assert fused_out.verify_calls == 1 and fused_out.materialize_calls == 0
    assert fused_out.next_token_logits is None
    assert got_p.tolist() == [7, 8, 0] and torch.equal(got_l, expected_l)
    assert len(broadcasts) == 1
    assert backend._counts[1, 7].item() == 1 and backend._counts[1, 8].item() == 1
    assert backend._counts[1, 0].item() == 0
    guard.reset(1)
    guard.merge_oov(got_p, ctx, vocab_size=16)
    assert guard.flags[0].item() == 0

    # Fused verify_deferred that forgets to consume a pending NaN audit fails closed.
    unconsumed_p = torch.tensor([7, 8, 0], dtype=torch.int32)
    unconsumed = _FakeDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        fused_result=DeferredVerifyResult(unconsumed_p, expected_l),
    )
    unconsumed._deferred_nan_audit = (guard, ctx)
    unconsumed.verify_deferred = lambda *a, **kw: DeferredVerifyResult(
        unconsumed_p, expected_l
    )
    with pytest.raises(RuntimeError, match="deferred NaN audit"):
        backend.verify(unconsumed, info, cands, tree=None)

    # Mixed prefill+decode in ModelExecutor._sample_and_verify materializes and flushes audit.
    from tokenspeed.runtime.execution.model_executor import (
        ModelExecutor,
        _materialize_deferred_logits,
    )

    guard.reset(1)
    mat_audit = _MaterializeOnlyDeferred(
        next_token_logits=None, hidden=torch.zeros((3, 16))
    )
    mat_audit.hidden[0, 0] = torch.nan
    mat_audit._deferred_nan_audit = (guard, ctx)
    _materialize_deferred_logits(mat_audit)
    assert mat_audit.materialize_calls == 1
    assert mat_audit._deferred_nan_audit is None
    assert guard.flags[0].item() == 1

    executor = object.__new__(ModelExecutor)
    executor.sampling_backend = backend
    executor.input_buffers = InputBuffers(4, 12, 8, device="cpu")
    executor.tree_spec = None
    executor._simulated_accept_length = None
    mixed_out = _MaterializeOnlyDeferred(
        next_token_logits=None, hidden=torch.zeros((4, 16))
    )
    mixed_out.hidden[:, 5] = 10.0
    mixed_ctx = SimpleNamespace(
        bs=2,
        num_extends=1,
        sampled_top_k=0,
        decode_query_indptr=None,
        output_layout=ForwardOutputLayout(1, 1, 1, 3),
    )
    mixed_info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 2]),
        draft_probs=draft_probs,
    )
    backend.prepare_step(
        [1, 2], [1, 2], [SamplingParams(seed=3), SamplingParams(seed=4)], 3
    )
    backend._coins_buf.fill_(0.9)
    backend._final_coins_buf.fill_(0.5)
    executor._sample_and_verify(
        mixed_out, mixed_info, mixed_ctx, torch.ones((1, 3), dtype=torch.int32)
    )
    assert mixed_out.materialize_calls == 1

    # Packed path also routes through verify_deferred with query_start_loc and zeroes negative tail.
    starts = torch.tensor([0, 2], dtype=torch.int32)
    packed_out = _FakeDeferred(
        next_token_logits=None,
        hidden=torch.zeros((2, 16)),
        fused_result=DeferredVerifyResult(
            predict=torch.tensor([7, 8, -1], dtype=torch.int32),
            accept_length=expected_l,
        ),
    )
    got_p, got_l = backend.verify(
        packed_out, info, cands, tree=None, query_start_loc=starts
    )
    assert packed_out.verify_calls == 1
    assert packed_out.last_query_start_loc is starts
    assert got_p.tolist() == [7, 8, 0] and torch.equal(got_l, expected_l)
    guard.reset(1)
    guard.merge_oov(got_p, ctx, vocab_size=16)
    assert guard.flags[0].item() == 0

    # vocab_mask skips verify_deferred and calls materialize() directly.
    masked_out = _FakeDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        fused_result=DeferredVerifyResult(
            predict=torch.tensor([7, 8, 0], dtype=torch.int32),
            accept_length=expected_l,
        ),
    )
    masked_info = replace(
        info,
        vocab_mask=torch.zeros((3, 16), dtype=torch.bool),
    )
    masked_info.apply_vocab_mask = lambda logits, vocab_mask: None
    backend.verify(masked_out, masked_info, cands, tree=None)
    assert masked_out.verify_calls == 0 and masked_out.materialize_calls == 1

    # Late logits_layout_plan materializes before DP-sampling checks so a
    # full-window materialize() can clear logits_layout_plan cleanly.
    layout_out = _FakeDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        logits_layout_plan=SimpleNamespace(bucket_bs=1, effective_bs=1),
    )
    layout_out.hidden[:, 5] = 10.0
    tok_layout, len_layout = backend.verify(layout_out, info, cands, tree=None)
    assert layout_out.verify_calls == 0 and layout_out.materialize_calls == 1
    assert layout_out.logits_layout_plan is None
    assert tok_layout[0].item() == 5 and len_layout.item() == 1


def test_server_args_defaults_sampling_stream_per_request_on_npu():
    from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args

    assert ServerArgs(model="x").sampling_stream == "batch"
    assert ServerArgs(model="x", device="cpu").sampling_stream == "batch"
    assert (
        ServerArgs(
            model="x", device="npu", disable_prefill_graph=True, disable_pdl=True
        ).sampling_stream
        == "per-request"
    )
    assert (
        ServerArgs(
            model="x",
            device="npu",
            disable_prefill_graph=True,
            disable_pdl=True,
            sampling_stream="batch",
        ).sampling_stream
        == "batch"
    )
    assert (
        prepare_server_args(
            [
                "--model",
                "x",
                "--device",
                "npu",
                "--disable-prefill-graph",
                "--disable-pdl",
            ]
        ).sampling_stream
        == "per-request"
    )
    assert (
        prepare_server_args(
            [
                "--model",
                "x",
                "--device",
                "npu",
                "--disable-prefill-graph",
                "--disable-pdl",
                "--sampling-stream",
                "batch",
            ]
        ).sampling_stream
        == "batch"
    )


def test_deferred_verify_in_kernel_counts_and_remote_anchor_hooks(cpu_backend):
    backend = cpu_backend(
        sampling_stream="batch", width=3, disaggregation_mode="decode"
    )
    backend.prepare_step([1], [1], [SamplingParams(seed=11)], 3)
    backend._coins_buf.fill_(0.5)
    backend._final_coins_buf.fill_(0.5)
    draft_probs = torch.full((9, 3, 16), 3.0)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1]),
        draft_probs=draft_probs,
    )
    cands = torch.tensor([[6, 2, 3]], dtype=torch.int32)
    guard = NanGuard.create(True, 2, "cpu")
    ctx = SimpleNamespace(
        bs=1,
        num_extends=0,
        decode_query_indptr=None,
        output_layout=ForwardOutputLayout(0, 0, 1, 3),
    )

    @dataclass(kw_only=True)
    class _FusedStateDeferred(DeferredLogitsOutput):
        hidden: torch.Tensor
        promise_anchor: bool = True
        set_anchor_done: bool = True
        set_counts_done: bool = True
        return_fused: bool = True
        predict_tokens: list[int] | None = None

        def can_consume_remote_anchor_in_deferred_verify(
            self, b, sinfo, cand, *, query_start_loc=None
        ) -> bool:
            return self.promise_anchor

        def materialize(self) -> None:
            self.next_token_logits = self.hidden

        def verify_deferred(self, b, sinfo, cand, *, query_start_loc=None):
            if not self.return_fused:
                self.materialize()
                return None
            if self.set_anchor_done:
                b._pending_remote_anchor[1] = 0
                b._counts[1, 6] += 1
            if self.set_counts_done:
                b._counts[1, 9] += 1
            toks = [9, 0, 0] if self.predict_tokens is None else self.predict_tokens
            return DeferredVerifyResult(
                predict=torch.tensor(toks, dtype=torch.int32),
                accept_length=torch.tensor([1], dtype=torch.int32),
                counts_and_tail_applied=self.set_counts_done,
                remote_anchor_consumed=self.set_anchor_done,
            )

    # 1. Rectangular path: anchor and accepted prefix each counted once in-kernel.
    backend._counts.zero_()
    backend._pending_remote_anchor[1] = 1
    out = _FusedStateDeferred(next_token_logits=None, hidden=torch.zeros((3, 16)))
    tok, length = backend.verify(out, info, cands, tree=None)
    assert tok.tolist() == [9, 0, 0] and length.tolist() == [1]
    assert backend._pending_remote_anchor[1].item() == 0
    assert backend._counts[1, 6].item() == 1 and backend._counts[1, 9].item() == 1
    assert backend._counts[1].sum().item() == 2

    # 2. Packed path (query_start_loc != None): same single-count state invariant.
    backend._counts.zero_()
    backend._pending_remote_anchor[1] = 1
    out_p = _FusedStateDeferred(next_token_logits=None, hidden=torch.zeros((2, 16)))
    tok_p, len_p = backend.verify(
        out_p,
        info,
        cands,
        tree=None,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    assert tok_p.tolist() == [9, 0, 0] and len_p.tolist() == [1]
    assert backend._pending_remote_anchor[1].item() == 0
    assert backend._counts[1, 6].item() == 1 and backend._counts[1, 9].item() == 1
    assert backend._counts[1].sum().item() == 2

    # 3. counts_and_tail_applied=False zeroes dirty rejected tail and accumulates on host.
    backend._counts.zero_()
    backend._pending_remote_anchor[1] = 1
    out_host_counts = _FusedStateDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        set_counts_done=False,
        predict_tokens=[9, 99, -1],
    )
    tok_hc, len_hc = backend.verify(out_host_counts, info, cands, tree=None)
    assert tok_hc.tolist() == [9, 0, 0] and len_hc.tolist() == [1]
    assert backend._pending_remote_anchor[1].item() == 0
    assert backend._counts[1, 6].item() == 1 and backend._counts[1, 9].item() == 1
    assert backend._counts[1, 0].item() == 0 and backend._counts[1].sum().item() == 2
    guard.reset(1)
    guard.merge_oov(tok_hc, ctx, vocab_size=16)
    assert guard.flags[0].item() == 0

    # 4. Fallback returning None still consumes remote anchor and counts on host.
    backend._counts.zero_()
    backend._pending_remote_anchor[1] = 1
    out_fb = _FusedStateDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        return_fused=False,
    )
    out_fb.hidden[:, 4] = 10.0
    tok_fb, len_fb = backend.verify(out_fb, info, cands, tree=None)
    assert tok_fb[0].item() == 4 and len_fb.tolist() == [1]
    assert backend._pending_remote_anchor[1].item() == 0
    assert backend._counts[1, 6].item() == 1 and backend._counts[1, 4].item() == 1
    assert backend._counts[1].sum().item() == 2

    # 5. Guardrails: mismatched remote_anchor_consumed or active TP sync must raise.
    backend._pending_remote_anchor[1] = 1
    bad_anchor = _FusedStateDeferred(
        next_token_logits=None, hidden=torch.zeros((3, 16)), set_anchor_done=False
    )
    with pytest.raises(RuntimeError, match="remote-anchor"):
        backend.verify(bad_anchor, info, cands, tree=None)

    backend._pending_remote_anchor[1] = 1
    spurious_anchor = _FusedStateDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        promise_anchor=False,
        set_anchor_done=True,
    )
    with pytest.raises(RuntimeError, match="remote_anchor_consumed"):
        backend.verify(spurious_anchor, info, cands, tree=None)

    backend._tp_pg = object()
    bad_tp = _FusedStateDeferred(
        next_token_logits=None,
        hidden=torch.zeros((3, 16)),
        promise_anchor=False,
        set_anchor_done=False,
    )
    with pytest.raises(RuntimeError, match="TP sync"):
        backend.verify(bad_tp, info, cands, tree=None)
