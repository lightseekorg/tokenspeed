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

"""Prompt (input) logprobs, SGLang dialect: ``return_logprob`` with
``logprob_start_len``.

Covers the executor's expansion of a forward's row plan and the logits it
gathers. The ingress resolution and refusals, and the control plane's plan,
accumulation and emission are ``ts-control``'s (its ingress, output and
serving tests).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from tokenspeed.runtime.execution.types import (  # noqa: E402
    ForwardLogprobs,
    InputLogprobPlan,
)

# --------------------------------------------------------------------------
# Forward thread: the plan's device staging
# --------------------------------------------------------------------------


def _staging_executor(monkeypatch, *, shifted_ids: list[int], vocab_size: int = 32):
    from tokenspeed.runtime.execution import model_executor as executor_module
    from tokenspeed.runtime.execution.nan_guard import NanGuard

    monkeypatch.setattr(executor_module, "is_pin_memory_available", lambda: False)
    executor = object.__new__(executor_module.ModelExecutor)
    executor.device = "cpu"
    executor.runtime_states = SimpleNamespace(vocab_size=vocab_size)
    executor.config = SimpleNamespace(input_logprob_chunk_tokens=3)
    executor.input_buffers = SimpleNamespace(
        shifted_prefill_ids_buf=torch.tensor(shifted_ids, dtype=torch.int32)
    )
    executor.nan_guard = NanGuard(max_bs=4, device="cpu")
    executor.nan_guard.reset(4)
    return executor


def test_executor_expands_the_plan_into_rows_targets_and_slots(monkeypatch):
    """The per-slot triples become one arange per slot; each row's target is
    the next prompt token read from the scheduler's shifted input ids, which
    cover the chunk boundary (row 2 of slot 0 predicts a token of the next
    chunk)."""
    # Two extend slots: rows 0..2 (slot 0) and 3..5 (slot 1) of a 6-row forward.
    shifted = [11, 12, 13, 21, 22, 23]
    executor = _staging_executor(monkeypatch, shifted_ids=shifted)
    assert executor._input_logprob_rows(None, 2, 6, None) is None

    plan = InputLogprobPlan(row_starts=(0, 4), counts=(3, 2), position_starts=(5, 0))
    staged = executor._input_logprob_rows(plan, 2, 6, None)
    assert staged.rows.tolist() == [0, 1, 2, 4, 5]
    assert staged.targets.tolist() == [11, 12, 13, 22, 23]
    assert staged.slots.tolist() == [0, 0, 0, 1, 1]
    assert (
        staged.rows.dtype == staged.targets.dtype == staged.slots.dtype == torch.int64
    )
    assert staged.num_input_rows == 6
    assert staged.chunk_tokens == 3
    assert staged.rows_per_rank is None and staged.num_result_rows == 5
    assert staged.top_k == 0
    assert executor.nan_guard.flags.tolist() == [0, 0, 0, 0]
    plan = InputLogprobPlan(
        row_starts=(0, 4), counts=(3, 2), position_starts=(5, 0), top_k=4
    )
    assert executor._input_logprob_rows(plan, 2, 6, None).top_k == 4

    # A slot without rows contributes nothing and shifts no other slot.
    plan = InputLogprobPlan(
        row_starts=(0, 0, 3), counts=(2, 0, 1), position_starts=(0, 0, 7)
    )
    staged = executor._input_logprob_rows(plan, 3, 6, None)
    assert staged.rows.tolist() == [0, 1, 3]
    assert staged.slots.tolist() == [0, 0, 2]
    assert staged.token_ids is None and staged.token_id_offsets == ()

    # The requests' own token ids ride the same copy: the result row each is
    # scored at and the id, with the per-row offsets kept on the host.
    plan = InputLogprobPlan(
        row_starts=(0, 4),
        counts=(3, 2),
        position_starts=(5, 0),
        token_id_counts=(2, 0, 1, 0, 3),
        token_ids=np.array([7, 31, 4, 0, 9, 9], dtype="<i4").tobytes(),
    )
    staged = executor._input_logprob_rows(plan, 2, 6, None)
    assert staged.rows.tolist() == [0, 1, 2, 4, 5]
    assert staged.token_id_offsets == (0, 2, 2, 3, 3, 6)
    assert staged.token_id_rows.tolist() == [0, 0, 2, 4, 4, 4]
    assert staged.token_ids.tolist() == [7, 31, 4, 0, 9, 9]
    assert staged.token_id_rows.dtype == staged.token_ids.dtype == torch.int64
    # A forward whose lists are all empty stages none and runs as without lists.
    plan = InputLogprobPlan(
        row_starts=(0, 4),
        counts=(3, 2),
        position_starts=(5, 0),
        token_id_counts=(0, 0, 0, 0, 0),
    )
    staged = executor._input_logprob_rows(plan, 2, 6, None)
    assert staged.token_ids is None and staged.token_id_rows is None
    assert staged.token_id_offsets == ()

    with pytest.raises(RuntimeError, match="past the forward"):
        executor._input_logprob_rows(
            InputLogprobPlan(row_starts=(4,), counts=(3,), position_starts=(0,)),
            1,
            6,
            None,
        )


def test_executor_flags_an_out_of_vocab_target_instead_of_scoring_it(monkeypatch):
    """The ingress keeps such ids out; one that slips through terminates its
    request through the NaN guard, exactly like a NaN sample, and is clamped
    only so the gather cannot fault."""
    executor = _staging_executor(monkeypatch, shifted_ids=[1, 9, 2, 3], vocab_size=8)
    plan = InputLogprobPlan(row_starts=(0, 2), counts=(2, 2), position_starts=(0, 0))
    staged = executor._input_logprob_rows(plan, 2, 4, None)
    assert staged.targets.tolist() == [1, 7, 2, 3]
    assert executor.nan_guard.flags.tolist() == [1, 0, 0, 0]
    # So does a requested token id: the second slot names one at its first row.
    plan = InputLogprobPlan(
        row_starts=(0, 2),
        counts=(2, 2),
        position_starts=(0, 0),
        token_id_counts=(0, 0, 1, 0),
        token_ids=np.array([8], dtype="<i4").tobytes(),
    )
    staged = executor._input_logprob_rows(plan, 2, 4, None)
    assert staged.token_ids.tolist() == [7]
    assert executor.nan_guard.flags.tolist() == [1, 1, 0, 0]


def test_executor_stages_a_shards_rows_of_the_plan(monkeypatch):
    """Under a query shard each rank keeps as its rows the plan's rows inside
    its shard, as indices into it, with the per-rank split of the activation
    gather and the index that restores plan order after it; the targets and slots stay the whole plan's (every rank scores
    every row once the activations are gathered) and the target audit runs
    over the whole plan on every rank, so the NaN flags agree across the
    group."""
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    # Two requests of 4 and 6 rows over four ranks, rotated by request index:
    # rank 0 holds rows 0, 7, 8, rank 1 rows 1, 4, rank 2 rows 2, 5,
    # rank 3 rows 3, 6, 9. The plan wants rows 1..3 of the first request and
    # rows 4..7 of the second.
    shifted = list(range(100, 110))
    shifted[6] = 999  # out of vocab: flags slot 1 on every rank
    plans = {}
    for rank in range(4):
        executor = _staging_executor(monkeypatch, shifted_ids=shifted, vocab_size=200)
        shard = QueryShardPlan.from_forward(
            total_tokens=10, input_lengths=[4, 6], size=4, rank=rank, device="cpu"
        )
        plan = InputLogprobPlan(
            row_starts=(1, 4), counts=(3, 4), position_starts=(1, 0)
        )
        staged = executor._input_logprob_rows(plan, 2, 10, shard)
        plans[rank] = staged
        assert staged.rows_per_rank == (1, 2, 2, 2)
        # The gather returns rows 7, 1, 4, 2, 5, 3, 6 (rank by rank).
        assert staged.gathered_to_rows.tolist() == [1, 3, 5, 2, 4, 6, 0]
        assert staged.num_input_rows == shard.local_rows
        assert staged.num_result_rows == 7
        assert staged.slots.tolist() == [0, 0, 0, 1, 1, 1, 1]
        # The flagged row's target is clamped; every rank holds every target.
        assert staged.targets.tolist() == [101, 102, 103, 104, 105, 199, 107]
        assert executor.nan_guard.flags.tolist() == [0, 1, 0, 0]
    assert plans[0].rows.tolist() == [1]  # row 7, rank 0's second row
    assert plans[1].rows.tolist() == [0, 1]  # rows 1, 4
    assert plans[2].rows.tolist() == [0, 1]  # rows 2, 5
    assert plans[3].rows.tolist() == [0, 1]  # rows 3, 6


def test_nan_guard_flags_the_slot_of_a_non_finite_prompt_logprob():
    from tokenspeed.runtime.execution.nan_guard import NanGuard

    guard = NanGuard(max_bs=3, device="cpu")
    guard.reset(3)
    logprobs = torch.tensor([-1.0, float("nan"), -2.0, float("-inf")])
    guard.audit_input_logprobs(logprobs, torch.tensor([0, 0, 1, 2]), 3)
    assert guard.flags.tolist() == [1, 0, 1]
    assert torch.isfinite(logprobs).all()
    assert logprobs[0].item() == -1.0 and logprobs[2].item() == -2.0


def test_nan_guard_flags_the_slot_of_a_non_finite_requested_logprob(monkeypatch):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )

    # Every row predicts token 0 with logits [0, -inf]. Slot 0 scores no row;
    # slot 1 scores one row and asks for id 1 there, so the value's result row
    # (0) differs from its slot (1).
    plan = InputLogprobPlan(
        row_starts=(0, 1),
        counts=(0, 1),
        position_starts=(0, 0),
        token_id_counts=(1,),
        token_ids=np.array([1], dtype="<i4").tobytes(),
    )
    executor = _staging_executor(monkeypatch, shifted_ids=[0, 0], vocab_size=2)
    executor.config.pp_size = 1
    executor.input_buffers.req_pool_indices_buf = torch.arange(2)
    executor.runtime_states.valid_cache_lengths = torch.zeros(2, dtype=torch.int32)
    executor.device_module = torch.cpu
    executor.attn_backend = CachePoolBinding()
    executor.grammar_runtime = executor.drafter = executor.tree_spec = None
    executor.dspark_context_producer = None
    processor = LogitsProcessor(
        config=SimpleNamespace(model_type="test", vocab_size=2),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )
    head = torch.nn.Embedding.from_pretrained(torch.tensor([[0.0], [float("-inf")]]))
    executor._run_target_forward = lambda ctx: processor(
        None, torch.ones(2, 1), head, LogitsMetadata.from_forward_context(ctx)
    )
    executor._run_sampling = lambda out, *_: (
        out.next_token_logits.argmax(dim=-1),
        torch.ones(2, dtype=torch.int32),
    )
    for enabled in (False, True):
        executor.nan_guard = NanGuard.create(enabled, max_bs=2, device="cpu")
        executor.nan_guard.reset(2)
        ctx = ForwardContext(
            attn_backend=executor.attn_backend,
            token_to_kv_pool=None,
            bs=2,
            num_extends=2,
            input_num_tokens=2,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(2, 2, 0, 1),
            gather_ids=torch.arange(2),
            input_logprob_rows=executor._input_logprob_rows(plan, 2, 2, None),
        )
        result = executor._forward_step(bs=2, ctx=ctx, sampling_info=None)[-1].to_host()
        assert result.input_token_logprobs.tolist() == [0.0]
        if enabled:
            assert executor.nan_guard.flags_cpu.tolist() == [0, 1]
            assert torch.isfinite(result.input_token_ids_logprobs).item()
        else:
            assert executor.nan_guard.flags_cpu is None
            assert result.input_token_ids_logprobs.item() == float("-inf")


def test_sampled_top_logprobs_are_the_prefill_rows_log_softmax_top_k():
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.utils import gather_token_logprobs_torch

    torch.manual_seed(0)
    logits = (torch.randn(3, 50) * 4).to(torch.bfloat16)
    sampled = logits.argmax(dim=-1).to(torch.int32)
    sampled_logprobs = gather_token_logprobs_torch(logits, sampled.long())
    out = LogitsProcessorOutput(
        next_token_logits=logits, next_token_logprobs=sampled_logprobs.clone()
    )
    _set_sampled_top_logprobs(out, out, sampled, 0)
    assert out.sampled_top_logprobs_val is None
    assert ForwardLogprobs.of(out) is None
    _set_sampled_top_logprobs(out, out, sampled, 5)
    expected = torch.log_softmax(logits.float(), dim=-1).topk(5, dim=-1)
    assert torch.equal(out.sampled_top_logprobs_val, expected.values)
    assert torch.equal(out.sampled_top_logprobs_idx, expected.indices)
    bundle = ForwardLogprobs.of(out).to_host()
    assert bundle.input_token_logprobs is None
    assert torch.equal(bundle.output_top_logprobs_idx, expected.indices)


def test_sampled_top_logprobs_preserve_empty_support_and_healthy_peer():
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

    logits = torch.tensor([[-torch.inf] * 4, [1.0, 3.0, -0.25, -torch.inf]])
    tokens = torch.tensor([2, 1], dtype=torch.int32)
    out = LogitsProcessorOutput(
        next_token_logits=logits,
        next_token_logprobs=torch.tensor([-torch.inf, 0.0]),
    )
    _set_sampled_top_logprobs(out, out, tokens, 3)
    assert out.next_token_logprobs[0].item() == -torch.inf
    assert torch.isneginf(out.sampled_top_logprobs_val[0]).all()
    expected = logits[1].log_softmax(dim=-1).topk(3)
    assert torch.equal(out.sampled_top_logprobs_val[1], expected.values)
    assert torch.equal(out.sampled_top_logprobs_idx[1], expected.indices)
    assert out.next_token_logprobs[1] == expected.values[0]


def _client_check_top(token, value, top):
    """A client's check of one sampled token against its top-five, keyed by token."""
    return len(top) == 5 and token in top and value == top[token] == max(top.values())


def _fused_like(own_gather):
    """A backend's own gather, one ULP below the log-softmax value."""
    return torch.nextafter(own_gather, torch.full_like(own_gather, -float("inf")))


def test_sampled_logprob_is_gathered_from_the_top_k_log_softmax():
    """A backend may gather the sampled logprob with a kernel of its own (the
    triton backend's fused gather), a few ULPs off the log-softmax. With a
    top-k requested, the sampled logprob is replaced by the fp32 log-softmax
    gathered at the sampled id: inside the top-k it is its entry bit for bit,
    outside it is still that log-softmax value, and the top-k list itself is
    the plain log-softmax top-k."""
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

    torch.manual_seed(0)
    logits = (torch.randn(3, 50) * 4).to(torch.bfloat16)
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    expected = logprobs.topk(5, dim=-1)
    # Rows 0 and 1 sample a token in their top-k (the first and the third
    # most likely); row 2 samples its least likely token.
    sampled = torch.stack(
        [expected.indices[0, 0], expected.indices[1, 2], logprobs[2].argmin()]
    ).to(torch.int32)
    own_gather = logprobs.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1)
    fused = _fused_like(own_gather)
    assert not torch.equal(fused, own_gather)

    out = LogitsProcessorOutput(next_token_logits=logits, next_token_logprobs=fused)
    _set_sampled_top_logprobs(out, out, sampled, 5)

    assert torch.equal(out.sampled_top_logprobs_idx, expected.indices)
    assert torch.equal(out.sampled_top_logprobs_val, expected.values)
    assert torch.equal(out.next_token_logprobs, own_gather)
    assert out.next_token_logprobs[0] == out.sampled_top_logprobs_val[0, 0]
    assert out.next_token_logprobs[1] == out.sampled_top_logprobs_val[1, 2]


def test_exact_top_k_tie_keeps_the_greedy_token_at_the_maximum():
    """Coarse logits tie exactly. A greedy sample of either tied token must
    report the top-k maximum and its own entry, as one value, even when the
    backend's own gather rounded it one ULP lower: a client's top-five check
    passes for both tied tokens."""
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

    torch.manual_seed(1)
    logits = (torch.randint(-16, 9, (2, 64)) / 8).to(torch.bfloat16)
    logits[:, [7, 21]] = 2.5  # an exact tie for the largest logit
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    sampled = torch.tensor([7, 21], dtype=torch.int32)  # either tied token
    fused = _fused_like(logprobs.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1))

    out = LogitsProcessorOutput(next_token_logits=logits, next_token_logprobs=fused)
    _set_sampled_top_logprobs(out, out, sampled, 5)

    for row in range(2):
        top = dict(
            zip(
                out.sampled_top_logprobs_idx[row].tolist(),
                out.sampled_top_logprobs_val[row].tolist(),
            )
        )
        assert top[7] == top[21]
        token, value = int(sampled[row]), out.next_token_logprobs[row].item()
        assert _client_check_top(token, value, top), (row, token, value, top)


def test_rows_without_a_top_k_keep_the_backends_sampled_logprob():
    """No log-softmax is computed for a forward without a top-k, so its
    sampled logprobs stay the backend's own values, untouched."""
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

    torch.manual_seed(2)
    logits = (torch.randn(2, 50) * 4).to(torch.bfloat16)
    sampled = logits.argmax(dim=-1).to(torch.int32)
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    fused = _fused_like(logprobs.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1))
    kept = fused.clone()

    out = LogitsProcessorOutput(next_token_logits=logits, next_token_logprobs=fused)
    _set_sampled_top_logprobs(out, out, sampled, 0)

    assert out.sampled_top_logprobs_val is None
    assert torch.equal(out.next_token_logprobs, kept)


@pytest.mark.parametrize("chunk_tokens", [1, 2, 64])
def test_prompt_top_k_rides_the_chunk_loop_of_the_prompt_logprobs(chunk_tokens):
    """With a plan's top_k every chunk makes two calls: gather_token_logprobs
    for the targets' values (bit for bit the logprob without top-k), then
    top_token_logprobs for each row's alternatives; top_k 0 leaves the output
    as it was, and a top_k past the vocabulary returns every token."""
    from tokenspeed.runtime.execution.context import InputLogprobRows
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )

    torch.manual_seed(0)
    vocab = 12
    hidden = torch.randint(-8, 9, (5, 4)).float() / 8
    weight = torch.randint(-8, 9, (vocab, 4)).float() / 8
    rows, targets = [0, 1, 3], [5, 2, 3]
    processor = LogitsProcessor(
        config=SimpleNamespace(model_type="test", vocab_size=vocab),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )

    def run(top_k):
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            query_shard=None,
            gather_ids=torch.tensor([2, 4]),
            input_logprob_rows=InputLogprobRows(
                rows=torch.tensor(rows),
                targets=torch.tensor(targets),
                slots=torch.zeros(len(rows), dtype=torch.int64),
                num_input_rows=5,
                chunk_tokens=chunk_tokens,
                rows_per_rank=None,
                gathered_to_rows=None,
                top_k=top_k,
            ),
        )
        return processor(
            input_ids=None,
            hidden_states=hidden,
            lm_head=SimpleNamespace(weight=weight),
            logits_metadata=metadata,
        )

    plain, with_top = run(0), run(3)
    assert plain.input_top_logprobs_val is None
    assert torch.equal(with_top.input_token_logprobs, plain.input_token_logprobs)
    logprobs = torch.log_softmax(hidden[rows] @ weight.T, dim=-1)
    top = logprobs.topk(3, dim=-1)
    assert torch.equal(with_top.input_top_logprobs_val, top.values)
    assert torch.equal(with_top.input_top_logprobs_idx, top.indices)
    assert with_top.input_top_logprobs_idx.dtype == torch.int64
    every = run(vocab + 8)
    whole = logprobs.topk(vocab, dim=-1)
    assert torch.equal(every.input_top_logprobs_val, whole.values)
    assert torch.equal(every.input_top_logprobs_idx, whole.indices)


@pytest.mark.parametrize("chunk_tokens", [1, 2, 64])
def test_requested_token_ids_are_read_from_each_chunks_one_log_softmax(
    monkeypatch, chunk_tokens
):
    """With the plan's token ids every chunk computes one fp32 log-softmax
    and reads the prompt logprobs, the top-k and the requested ids from it.
    Each value is that log-softmax at its id, in its list's order with its
    repeats; a row's own next token equals its prompt logprob and its top-k
    entry bit for bit; a row that lists every id is the whole distribution;
    without ids the forward runs as before."""
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )

    torch.manual_seed(0)
    vocab = 12
    hidden = torch.randint(-8, 9, (7, 4)).float() / 8
    weight = torch.randint(-8, 9, (vocab, 4)).float() / 8
    # Rows 1..5 of a seven-row forward score prompt positions 3..7. The first
    # two name no id (so a chunk without ids comes first), the third names
    # every id, the fourth none, the last its own next token twice among
    # others, out of order.
    shifted = [0, 5, 2, 3, 6, 7, 0]
    targets = shifted[1:6]
    lists = [[], [], list(range(vocab)), [], [9, 7, 0, 7, 11]]
    processor = LogitsProcessor(
        config=SimpleNamespace(model_type="test", vocab_size=vocab),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )

    def run(token_lists):
        executor = _staging_executor(monkeypatch, shifted_ids=shifted, vocab_size=vocab)
        executor.config.input_logprob_chunk_tokens = chunk_tokens
        plan = InputLogprobPlan(
            row_starts=(1,),
            counts=(5,),
            position_starts=(3,),
            top_k=vocab,
            token_id_counts=tuple(len(ids) for ids in token_lists),
            token_ids=np.array(sum(token_lists, []), dtype="<i4").tobytes(),
        )
        return processor(
            input_ids=None,
            hidden_states=hidden,
            lm_head=SimpleNamespace(weight=weight),
            logits_metadata=LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                query_shard=None,
                gather_ids=torch.tensor([6]),
                input_logprob_rows=executor._input_logprob_rows(plan, 1, 7, None),
            ),
        )

    log_softmax, calls = torch.log_softmax, []

    def counted(*args, **kwargs):
        calls.append(None)
        return log_softmax(*args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(torch, "log_softmax", counted)
        scored = run(lists)
    assert len(calls) == -(-len(lists) // chunk_tokens)
    plain = run([])
    assert plain.input_token_ids_logprobs_val is None
    assert torch.equal(scored.input_token_logprobs, plain.input_token_logprobs)

    logits = hidden[1:6] @ weight.T
    logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    values = scored.input_token_ids_logprobs_val
    assert values.dtype == torch.float32
    assert torch.equal(
        values, torch.cat([logprobs[row, ids] for row, ids in enumerate(lists)])
    )
    dense, sparse = values[:vocab], values[vocab:]
    scalar = scored.input_token_logprobs
    assert dense[targets[2]] == scalar[2]
    assert torch.equal(sparse[[1, 3]], scalar[4].expand(2))
    in_top_k = scored.input_top_logprobs_idx[4] == targets[4]
    assert torch.equal(scored.input_top_logprobs_val[4][in_top_k], scalar[4:5])
    reference = torch.log_softmax(logits[2].double(), dim=-1)
    assert dense.exp().sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (reference.exp() * (reference - dense)).sum().abs().item() < 1e-6


def test_prompt_rows_and_sampled_rows_take_the_same_top_k_of_the_same_logits():
    """docs/design/numerics.md: one arithmetic for prompt and output. Scored
    as prompt rows (in uneven chunks) or sampled, the same bf16 logits rows
    get the same alternatives bit for bit, values and ids, exact ties in
    the top-k included."""
    from tokenspeed.runtime.execution.context import InputLogprobRows
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.model_executor import _set_sampled_top_logprobs
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )
    from tokenspeed.runtime.sampling.utils import gather_token_logprobs_torch

    torch.manual_seed(0)
    vocab, k, num_rows = 64, 8, 5
    # The identity head makes each row's logits its activations, exactly.
    # Three tokens tie for every row's largest logit, and the coarse grid
    # ties more of the rest.
    hidden = (torch.randint(-16, 17, (num_rows, vocab)) / 4).to(torch.bfloat16)
    hidden[:, [3, 17, 40]] = 5.0
    processor = LogitsProcessor(
        config=SimpleNamespace(model_type="test", vocab_size=vocab),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )
    out = processor(
        input_ids=None,
        hidden_states=hidden,
        lm_head=SimpleNamespace(weight=torch.eye(vocab, dtype=torch.bfloat16)),
        logits_metadata=LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            query_shard=None,
            gather_ids=torch.arange(num_rows),
            input_logprob_rows=InputLogprobRows(
                rows=torch.arange(num_rows),
                targets=torch.zeros(num_rows, dtype=torch.int64),
                slots=torch.zeros(num_rows, dtype=torch.int64),
                num_input_rows=num_rows,
                chunk_tokens=2,
                rows_per_rank=None,
                gathered_to_rows=None,
                top_k=k,
            ),
        ),
    )
    sampled = out.next_token_logits.argmax(dim=-1)
    out.next_token_logprobs = gather_token_logprobs_torch(
        out.next_token_logits, sampled
    )
    _set_sampled_top_logprobs(out, out, sampled, k)

    assert torch.equal(out.input_top_logprobs_val, out.sampled_top_logprobs_val)
    assert torch.equal(out.input_top_logprobs_idx, out.sampled_top_logprobs_idx)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
