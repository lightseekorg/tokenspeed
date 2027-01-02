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

"""CPU unit tests for the executor NaN guard (execution/nan_guard.py)."""

from __future__ import annotations

import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

NAN = float("nan")


def _ctx(bs: int, num_extends: int = 0, width: int = 1):
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=num_extends + (bs - num_extends) * width,
        forward_mode=ForwardMode.from_num_extends(num_extends, bs),
        bs=bs,
        num_extends=num_extends,
        output_layout=ForwardOutputLayout(
            num_extends, num_extends, bs - num_extends, width
        ),
    )


def _logits_output(logits: torch.Tensor, layout_plan=None):
    return LogitsProcessorOutput(
        next_token_logits=logits, logits_layout_plan=layout_plan
    )


def test_audit_logits_flags_per_extend_row():
    guard = NanGuard(max_bs=4, device="cpu")
    logits = torch.zeros((3, 8))
    logits[1, 5] = NAN

    guard.audit_logits(_logits_output(logits), _ctx(bs=3, num_extends=3))

    assert guard.flags.tolist() == [0, 1, 0, 0]
    assert torch.isfinite(logits).all()  # sanitized in place


def test_audit_logits_reduces_verify_rows_per_decode_slot():
    """Spec-verify layout: ne extend rows then nd*n verify rows reduce to
    one flag per request slot."""
    guard = NanGuard(max_bs=4, device="cpu")
    # 1 extend row + 2 decode slots x 3 verify rows.
    logits = torch.zeros((7, 8))
    logits[5, 0] = NAN  # decode slot 1 (rows 4-6), middle row

    guard.audit_logits(_logits_output(logits), _ctx(bs=3, num_extends=1, width=3))

    assert guard.flags.tolist() == [0, 0, 1, 0]


def test_audit_logits_accumulates_and_reset_clears():
    """Flags OR across cycles (multi-cycle decode graphs); reset zeroes."""
    guard = NanGuard(max_bs=2, device="cpu")
    bad = torch.full((2, 4), 0.0)
    bad[0, 0] = NAN

    guard.audit_logits(_logits_output(bad.clone()), _ctx(bs=2, num_extends=2))
    # A clean later cycle must not clear the flag.
    guard.audit_logits(_logits_output(torch.zeros((2, 4))), _ctx(bs=2, num_extends=2))
    assert guard.flags.tolist() == [1, 0]

    guard.reset(2)
    assert guard.flags.tolist() == [0, 0]


def test_audit_logits_skips_attribution_for_dp_sharded_layout():
    """With a logits_layout_plan (Batch-DP verify), rows don't map onto this
    rank's batch: no flags, but sanitize still applies."""
    guard = NanGuard(max_bs=2, device="cpu")
    logits = torch.zeros((2, 4))
    logits[0, 0] = NAN

    guard.audit_logits(
        _logits_output(logits, layout_plan=object()), _ctx(bs=2, num_extends=2)
    )

    assert guard.flags.tolist() == [0, 0]
    assert torch.isfinite(logits).all()


def test_audit_logits_ignores_inf_but_sanitizes_it():
    """Only NaN flags a request — +-inf logits are legitimate (vocab masks,
    logit bias) — yet sanitize maps them to large finite values."""
    guard = NanGuard(max_bs=2, device="cpu")
    logits = torch.zeros((2, 4))
    logits[0, 1] = float("inf")
    logits[1, 2] = float("-inf")

    guard.audit_logits(_logits_output(logits), _ctx(bs=2, num_extends=2))

    assert guard.flags.tolist() == [0, 0]
    expected = float(torch.tensor(1e30, dtype=torch.float32))
    assert logits[0, 1].item() == expected
    assert logits[1, 2].item() == -expected


def test_merge_oov_flags_decode_slots():
    guard = NanGuard(max_bs=3, device="cpu")
    # 1 extend token + 2 decode slots x 2 predictions.
    tokens = torch.tensor([5, 7, 9, -1, 11])

    guard.merge_oov(tokens, _ctx(bs=3, num_extends=1, width=3), vocab_size=100)

    assert guard.flags.tolist() == [0, 0, 1]


def test_merge_oov_flags_above_vocab():
    guard = NanGuard(max_bs=2, device="cpu")
    tokens = torch.tensor([100, 99])

    guard.merge_oov(tokens, _ctx(bs=2, num_extends=2), vocab_size=100)

    assert guard.flags.tolist() == [1, 0]


def test_disabled_guard_is_inert():
    guard = NanGuard.create(False, 4, "cpu")
    logits = torch.zeros((1, 4))
    logits[0, 0] = NAN

    guard.reset(1)
    guard.audit_logits(_logits_output(logits), _ctx(bs=1, num_extends=1))
    guard.merge_oov(torch.tensor([-1]), _ctx(bs=1, num_extends=1), vocab_size=10)

    assert guard.flags_cpu is None
    # Disabled guard must not touch the logits either.
    assert torch.isnan(logits[0, 0])


def test_flags_cpu_returns_this_steps_flags():
    guard = NanGuard.create(True, 4, "cpu")
    guard.reset(2)
    guard.flags[1] = 1

    flags = guard.flags_cpu

    assert flags.device.type == "cpu"
    assert flags.tolist() == [0, 1]


def test_external_flags_view_set_batch_size_clear_and_invalid_drafts():
    backing = torch.zeros(10, dtype=torch.int32)
    flags_view = backing[4:8]
    guard = NanGuard.create(True, 4, "cpu", flags=flags_view)
    assert guard.flags is flags_view
    assert guard.flags_device_view(3).data_ptr() == flags_view.data_ptr()

    guard.set_batch_size(3)
    guard.flags[0] = 1
    # set_batch_size must not zero flags (e.g. target audit flags survive).
    guard.set_batch_size(3)
    assert guard.flags[:3].tolist() == [1, 0, 0]

    # merge_invalid_drafts ORs bit 1 into decode rows without losing bit 0.
    invalid = torch.tensor([True, False], dtype=torch.bool)
    guard.merge_invalid_drafts(invalid, num_extends=1)
    assert guard.flags[:3].tolist() == [1, 2, 0]
    assert backing[4:7].tolist() == [1, 2, 0]

    guard.clear_flags()
    assert guard.flags.tolist() == [0, 0, 0, 0]

    # Disabled guard stays inert with explicit None flags/view.
    disabled = NanGuard.create(False, 4, "cpu", flags=flags_view)
    assert disabled.flags is None
    assert disabled.flags_device_view(3) is None
    disabled.set_batch_size(3)
    disabled.clear_flags()
    disabled.merge_invalid_drafts(invalid, num_extends=1)
    assert disabled.flags_with_invalid_drafts(invalid, num_extends=1).tolist() == [
        0,
        2,
        0,
    ]


def test_prompt_logprob_target_audit_flags_survive_forward_step():
    """Prefill steps with prompt logprobs audit targets ahead of _forward_step;
    _forward_step must not clear nan_guard.flags when input_logprob_rows is set."""
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    guard = NanGuard(max_bs=4, device="cpu")
    guard.reset(2)
    guard.audit_input_logprob_targets(
        targets=torch.tensor([5, 99], dtype=torch.int64),
        slots=torch.tensor([0, 1], dtype=torch.int64),
        num_extends=2,
        vocab_size=32,
    )
    assert guard.flags[:2].tolist() == [0, 1]

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cpu"
    executor.device_module = SimpleNamespace(current_stream=lambda *_a: None)
    executor._gather_decode_ids_in_forward = False
    executor._update_runtime_state_in_forward = False
    executor._d2h_done_event = None
    executor.grammar_runtime = None
    executor.tree_spec = None
    executor.drafter = None
    executor.dspark_context_producer = None
    executor.config = SimpleNamespace(pp_size=1, spec_num_tokens=1)
    executor.nan_guard = guard
    executor.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.zeros(4, dtype=torch.int32),
        draft_sample_ids=None,
        vocab_size=32,
    )
    executor.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.tensor([1, 2], dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.tensor([1, 2], dtype=torch.int64),
        input_lengths_buf=torch.tensor([2, 2], dtype=torch.int32),
    )
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    executor.attn_backend = CachePoolBinding()
    executor._run_target_forward = lambda _ctx: LogitsProcessorOutput(
        next_token_logits=torch.zeros((2, 32))
    )
    executor._decode_candidates = lambda _ctx: None
    executor._run_sampling = lambda *_args: (
        torch.tensor([3, 4], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int32),
    )

    ctx = _ctx(bs=2, num_extends=2, width=1)
    ctx.input_logprob_rows = SimpleNamespace(slots=torch.tensor([0, 1]))
    executor._forward_step(
        bs=2, ctx=ctx, sampling_info=SimpleNamespace(vocab_mask=None)
    )
    # Target audit bit on slot 1 must survive _forward_step.
    assert guard.flags[:2].tolist() == [0, 1]

    # Without input_logprob_rows (decode / ordinary extend), _forward_step clears
    # stale flags from the prior step before audit_logits.
    ctx_plain = _ctx(bs=2, num_extends=2, width=1)
    ctx_plain.input_logprob_rows = None
    executor._forward_step(
        bs=2, ctx=ctx_plain, sampling_info=SimpleNamespace(vocab_mask=None)
    )
    assert guard.flags[:2].tolist() == [0, 0]
