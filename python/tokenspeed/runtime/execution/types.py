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

"""Shared result and enum types for model execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from tokenspeed_kernel.profile_utilization import ProfileStep

    from tokenspeed.runtime.execution._draft_overlap import RoundFence
    from tokenspeed.runtime.grammar.capturable_grammar import (
        GrammarStepCompletion,
    )


@dataclass(frozen=True)
class DpForwardMetadata:
    """CPU-only DP metadata, gathered by the event loop before each forward.

    Every DP rank must enter the model's collectives with the same shapes,
    so the loop all-gathers these before any GPU work and hands the result
    to the executor as one unit.
    """

    global_num_tokens: list[int]
    global_batch_size: list[int]
    global_num_decodes: list[int]
    global_forward_mode: list[int]
    all_decode_or_idle: bool
    all_extend: bool
    need_idle_forward: bool
    prompt_logprob_ranks: frozenset[int]

    @classmethod
    def from_ranks(
        cls,
        *,
        global_num_tokens: list[int],
        global_batch_size: list[int],
        global_num_extends: list[int],
        need_idle_forward: bool,
        prompt_logprob_ranks: frozenset[int],
    ) -> DpForwardMetadata:
        """The metadata from every rank's batch, in rank order.

        Args:
            global_num_tokens: Tokens each rank forwards.
            global_batch_size: Requests in each rank's batch; 0 for a rank
                without model work.
            global_num_extends: Prefill rows in each rank's batch.
            need_idle_forward: This rank has no batch while another has one.
            prompt_logprob_ranks: World ranks scoring prompt rows this round.
        """
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        global_forward_mode = [
            int(ForwardMode.from_num_extends(num_extends, batch_size))
            for num_extends, batch_size in zip(global_num_extends, global_batch_size)
        ]
        return cls(
            global_num_tokens=list(global_num_tokens),
            global_batch_size=list(global_batch_size),
            global_num_decodes=[
                batch_size - num_extends
                for batch_size, num_extends in zip(
                    global_batch_size, global_num_extends
                )
            ],
            global_forward_mode=global_forward_mode,
            all_decode_or_idle=all(
                mode in (int(ForwardMode.DECODE), int(ForwardMode.IDLE))
                for mode in global_forward_mode
            ),
            # Replicated prefill-graph gate (see PrefillGraph._select_bucket).
            all_extend=all(
                mode == int(ForwardMode.EXTEND) for mode in global_forward_mode
            ),
            need_idle_forward=need_idle_forward,
            prompt_logprob_ranks=prompt_logprob_ranks,
        )


@dataclass(frozen=True)
class NGramInputs:
    """Immutable, bounded raw-token windows captured on the control plane.

    Each row holds the token at ``positions[row]`` followed by its predecessors,
    newest first. Decode snapshots include one extra ID because the current
    input may already be committed or may still live in ``future_input_map``.
    No request objects or device tensors cross this boundary.
    """

    tokens: tuple[tuple[int, ...], ...]
    positions: tuple[int, ...]


@dataclass(frozen=True)
class RequestHistorySeeds:
    """Immutable committed prefixes that rebuild request-token history rows.

    Row ``i`` restores the committed prefix of request-pool slot ``slots[i]``,
    ``prefix_lengths[i]`` tokens long, from ``tokens[i]``: an extend that
    resumes a prefix it did not compute on this slot (a prefix-cache hit, a
    later chunk, a PD landing) must see that prefix before its own inputs are
    appended. For a model with a bounded history lookback ``tokens[i]`` is
    only the prefix's tail, ending at ``prefix_lengths[i]``. No request
    objects or device tensors cross this boundary.
    """

    slots: tuple[int, ...]
    prefix_lengths: tuple[int, ...]
    tokens: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not len(self.slots) == len(self.prefix_lengths) == len(self.tokens):
            raise ValueError("request history seed fields must have equal lengths")
        for prefix_length, tokens in zip(self.prefix_lengths, self.tokens):
            if len(tokens) > prefix_length:
                raise ValueError(
                    f"request history seed has {len(tokens)} tokens for a "
                    f"{prefix_length}-token prefix"
                )


@dataclass(frozen=True)
class InputLogprobPlan:
    """Which prompt rows of one forward need their next-token logprob.

    Built on the control plane as one ``(row_start, count, position_start)``
    triple per extend slot and captured into the submitted closure as plain
    tuples, so the plan stays O(slots) whatever the prompt length; only a
    plan with token id lists is larger, by one count per gathered row and
    four bytes per id. The
    forward thread expands the triples into the device row index (an
    ``arange`` per slot) and reads each row's target -- the next prompt
    token -- from the scheduler's shifted input ids, which every prefill
    already lands on the device; the logits processor then gathers exactly
    those rows out of the full ``[num_tokens, hidden]`` activations (position
    chunked, so the ``[rows, vocab]`` logits never materialize at once). The
    commit path slices the flat result back per slot by ``counts`` and places
    it at ``position_starts``.

    Attributes:
        row_starts: Per extend slot, the flat input-row index of its first
            gathered row (meaningful only where the count is non-zero).
        counts: Per extend slot, how many consecutive rows are gathered;
            0 for a slot that needs none.
        position_starts: Per extend slot, the prompt position of its first
            gathered row (meaningful only where the count is non-zero).
        top_k: How many most likely next tokens every gathered row also
            returns: the largest ``top_logprobs_num`` among the planned slots
            (each slot keeps its own), 0 for none.
        token_id_counts: Per gathered row, in plan order, how many of its
            request's own token ids the row also scores
            (``token_ids_logprob_rows``); empty when no planned slot has such
            lists.
        token_ids: Those token ids as little-endian int32 bytes,
            concatenated in row order.
    """

    row_starts: tuple[int, ...]
    counts: tuple[int, ...]
    position_starts: tuple[int, ...]
    top_k: int = 0
    token_id_counts: tuple[int, ...] = ()
    token_ids: bytes = b""

    def __post_init__(self) -> None:
        if not len(self.row_starts) == len(self.counts) == len(self.position_starts):
            raise ValueError("input logprob plan fields must have equal lengths")
        if any(count < 0 for count in self.counts):
            raise ValueError("input logprob plan counts must be non-negative")
        if self.top_k < 0:
            raise ValueError("input logprob plan top_k must be non-negative")
        if self.num_rows == 0:
            raise ValueError("an input logprob plan must name at least one row")
        if self.token_id_counts and len(self.token_id_counts) != self.num_rows:
            raise ValueError("input logprob plan needs one token id count per row")
        if len(self.token_ids) != 4 * sum(self.token_id_counts):
            raise ValueError("input logprob plan token ids do not match their counts")

    @property
    def num_rows(self) -> int:
        """Rows gathered by the whole batch (the flat result's length)."""
        return sum(self.counts)


# Most stop tokens a request may end on (its own plus the model's EOS ids):
# the width of the per-slot stop table the device cuts verify rounds with.
MAX_STOP_TOKEN_IDS = 16


@dataclass(frozen=True)
class StopCriteria:
    """Where a request's generation ends, as the device cuts verify rounds.

    Attributes:
        stop_token_ids: The tokens that end the request, at most
            ``MAX_STOP_TOKEN_IDS``; empty under ``ignore_eos``.
        token_limit: Total token count (prompt plus ``max_new_tokens``) at
            which the request ends.
    """

    stop_token_ids: tuple[int, ...]
    token_limit: int

    def __post_init__(self) -> None:
        if len(self.stop_token_ids) > MAX_STOP_TOKEN_IDS:
            raise ValueError(
                f"{len(self.stop_token_ids)} stop token ids exceed the device "
                f"table width {MAX_STOP_TOKEN_IDS}"
            )
        if self.token_limit <= 0:
            raise ValueError(f"token_limit must be positive, got {self.token_limit}")


@dataclass(frozen=True)
class PlannedForward:
    """One round's planned work, as the device side needs to see it.

    Everything the forward learns about a round arrives through here, so
    every field must be something nothing edits again once the forward is
    launched (the capture contract in ``execution/device.py``). A new field
    either satisfies that, or it is a new registered exception — not a
    comment.

    Attributes:
        forward_op: The scheduler's op for this round. A per-round value copy
            out of C++ (``rv_policy::copy`` on ``ExecutionPlan.forward``), so
            no later scheduler activity can reach it.
        sampling_params_list: Per-slot sampling params, gathered by the loop.
            Read-only for the request's lifetime.
        admission_ids: Immutable identities aligned with the forward's requests.
            A new admission gets a new identity even when its rid is reused.
        dp_metadata: CPU-gathered DP metadata, None outside DP. A frozen
            dataclass of plain lists.
        grammar_inputs: Per-batch grammar state, None when no request in the
            batch is constrained. A registered exception: these are the
            control plane's live matchers, see the contract's rule 5.
        ngram_inputs: Immutable raw-token snapshots, None without Engram.
        request_history_seeds: Immutable committed prefixes for the batch's
            resuming extends, None for a model that reads no request-token
            history or a batch without such extends.
        multimodal_context: Per-batch multimodal state, None for text-only.
            Its ``mm_inputs`` are shallow copies taken at gather time; the
            items inside are the other registered exception.
        input_logprob_plan: The prompt rows whose logprobs this forward
            gathers, None when no extend row needs any. A frozen dataclass
            of plain tuples.
        sampled_top_k: How many most likely tokens each prefill row's
            sampled token is reported with: the largest ``top_logprobs_num``
            among the extend slots, 0 for none. A plain int.
        stop_criteria: Per-slot stop tokens and token limits, gathered by the
            loop. Frozen values fixed for the request's lifetime.
    """

    forward_op: Any
    admission_ids: tuple[int, ...]
    sampling_params_list: list
    dp_metadata: "DpForwardMetadata | None"
    grammar_inputs: Any
    multimodal_context: Any
    ngram_inputs: NGramInputs | None
    request_history_seeds: RequestHistorySeeds | None
    input_logprob_plan: InputLogprobPlan | None
    sampled_top_k: int
    stop_criteria: tuple[StopCriteria, ...]


@dataclass
class ForwardLogprobs:
    """The logprobs an eager extend forward returns beside its sampled
    tokens': the planned prompt rows' (``ForwardContext.input_logprob_rows``),
    and the top-k alternatives of those rows and of the prefill rows' sampled
    tokens (``ForwardContext.sampled_top_k``). A forward that asked for none of
    them returns None in its place. Captured decode graphs may carry fixed-width
    full-vocabulary binary rows and their sampled logprobs; prompt/top-logprob
    lists remain eager-only.
    """

    input_token_logprobs: torch.Tensor | None = None
    input_top_logprobs_val: torch.Tensor | None = None
    input_top_logprobs_idx: torch.Tensor | None = None
    input_token_ids_logprobs: torch.Tensor | None = None
    output_top_logprobs_val: torch.Tensor | None = None
    output_top_logprobs_idx: torch.Tensor | None = None
    full_vocab_topk: torch.Tensor | None = None
    full_vocab_logprobs: torch.Tensor | None = None

    @classmethod
    def of(cls, logits_output: Any) -> ForwardLogprobs | None:
        """The forward's logprobs from its ``LogitsProcessorOutput``."""
        logprobs = cls(
            input_token_logprobs=logits_output.input_token_logprobs,
            input_top_logprobs_val=logits_output.input_top_logprobs_val,
            input_top_logprobs_idx=logits_output.input_top_logprobs_idx,
            input_token_ids_logprobs=logits_output.input_token_ids_logprobs_val,
            output_top_logprobs_val=logits_output.sampled_top_logprobs_val,
            output_top_logprobs_idx=logits_output.sampled_top_logprobs_idx,
            full_vocab_topk=logits_output.full_vocab_topk,
            full_vocab_logprobs=logits_output.full_vocab_logprobs,
        )
        return None if logprobs.is_empty() else logprobs

    def is_empty(self) -> bool:
        return all(value is None for value in vars(self).values())

    def to_host(self) -> ForwardLogprobs:
        """Non-blocking D2H copies, landed by the result's copy event."""
        fields = dict(vars(self))
        rows, sampled = fields.pop("full_vocab_topk"), fields.pop("full_vocab_logprobs")
        landed = {}
        for name, value in fields.items():
            # Preserve ordinary logprob copies, including CPU storage reuse.
            landed[name] = None if value is None else value.to("cpu", non_blocking=True)
        if rows is not None:
            if sampled is None or sampled.shape != rows.shape[:1]:
                raise ValueError("binary rows must have one sampled logprob per row")
            n, width = rows.shape
            if (
                rows.stride() != (width + 1, 1)
                or sampled.stride() != (width + 1,)
                or (
                    n > 0
                    and sampled.data_ptr()
                    != rows.data_ptr() + width * rows.element_size()
                )
            ):
                raise ValueError(
                    "binary rows and sampled scores must share the packed output"
                )
            packed = rows.as_strided((n, width + 1), (width + 1, 1))
            host = torch.empty(
                packed.shape, dtype=torch.int32, device="cpu", pin_memory=True
            )
            host.copy_(packed, non_blocking=True)
            landed["full_vocab_topk"] = host[:, :-1]
            landed["full_vocab_logprobs"] = host[:, -1].view(torch.float32)
        elif sampled is not None:
            raise ValueError("sampled full-vocabulary scores require binary rows")
        return ForwardLogprobs(**landed)


@dataclass
class ModelExecutionResult:
    """
    Result of model execution returned to scheduler.

    The Rust host reads these tensors after their CPU copies have landed.
    Producers emit fp32 logprob values and cumulative probabilities, and int64
    top-k IDs, independently of the model's weight or activation dtype. The host
    buffer reader also accepts fp64 values and int32 IDs; fp16/bfloat16 values
    are not part of this result contract.

    Attributes:
        output_tokens: Sampled token IDs
        output_lengths: Number of tokens generated per request (for spec decoding)
    """

    output_tokens: torch.Tensor
    copy_event: torch.cuda.Event | RoundFence | None = None
    output_lengths: torch.Tensor | None = None
    grammar_completion: GrammarStepCompletion | None = None
    # Per-position fp32 logprob of the sampled token, same layout as output_tokens.
    # Populated unconditionally by the sampling backend so it's always
    # available if any request asks for it.
    output_logprobs: torch.Tensor | None = None
    # fp32 probability mass preceding each sampled token in probability-descending,
    # token-ID-ascending order; aligned with output_tokens and output_logprobs.
    output_token_cumulative_probs: torch.Tensor | None = None
    # P role, final chunk only: the sampled rows the commit path folds into
    # the ExtendResult as the bootstrap payload the peer's decode needs.
    next_input_ids: torch.Tensor | None = None
    # Final prefill row indices and their FP32 q, without the bonus column.
    bootstrap_draft_probs: tuple[list[int], torch.Tensor] | None = None
    # Per-request NaN-guard flags (int32, [bs]); None when the guard is disabled.
    output_nan_flags: torch.Tensor | None = None
    # Per-request device verdicts (int32, [bs]): 0 while the request runs,
    # REQUEST_ENDED once the device ended it (tokenspeed_kernel.ops.metadata.
    # stop_conditions); None from a forward that reports none.
    output_request_ends: torch.Tensor | None = None
    # Optional verify-input snapshot used by speculative diagnostics. Layout is
    # [batch, verify_width]: anchor followed by draft candidate token ids.
    spec_candidate_tokens: torch.Tensor | None = None
    # Prompt (input) logprobs of the rows ``input_logprob_plan`` named, flat
    # fp32 in plan order; None when the forward gathered none (no plan, or a
    # pipeline stage without logits). The plan rides along so the commit path
    # slices the flat tensor per request without re-deriving the rows.
    input_token_logprobs: torch.Tensor | None = None
    input_logprob_plan: InputLogprobPlan | None = None
    # The top-k alternatives ([rows, k] fp32 values and int64 ids) of the
    # planned prompt rows (plan order) and of the prefill rows' sampled tokens
    # (prefill output order); None when the forward asked for none.
    input_top_logprobs_val: torch.Tensor | None = None
    input_top_logprobs_idx: torch.Tensor | None = None
    # The logprobs of the plan's token ids (``InputLogprobPlan.token_ids``),
    # flat fp32 in row then id order; None when the plan named none.
    input_token_ids_logprobs: torch.Tensor | None = None
    output_top_logprobs_val: torch.Tensor | None = None
    output_top_logprobs_idx: torch.Tensor | None = None
    full_vocab_topk: torch.Tensor | None = None
    full_vocab_logprobs: torch.Tensor | None = None
    # Optional per-step profiling identity bound to this forward's copy_event.
    profile_identity: ProfileStep | None = None
    _synced: bool = field(default=False, init=False, repr=False, compare=False)

    def sync(self) -> None:
        """Block until output copies and any retained draft tail have completed.

        Called exactly once, by the commit (``HostDataPlane.complete``) — the
        single gate between the forward thread and the control plane.
        Consumers receive an already-synced result and must not call this
        again; a second call means a redundant sync path was reintroduced, so
        it raises instead of silently costing a no-op event join.
        """
        if self._synced:
            raise RuntimeError(
                "ModelExecutionResult is synced exactly once, by the commit; "
                "consumers get a synced result."
            )
        if self.copy_event is None:
            raise RuntimeError("copy_event is required before synchronizing results.")
        self.copy_event.synchronize()
        self._synced = True
        if self.profile_identity is not None:
            self.profile_identity.device_results_ready(self.copy_event)
