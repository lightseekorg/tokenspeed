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

"""Lightweight output values shared by logits processing and sampling."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.sampling.full_vocab import FullVocabScores

    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.logits_layout import LogitsLayoutPlan


@dataclasses.dataclass
class LogitsProcessorOutput:
    ## Part 1: This part will be assigned in python/tokenspeed/runtime/layers/logits_processor.py::LogitsProcessor
    # The logits of the next tokens.       shape: [#seq, vocab_size]
    # None for a vocabulary shard or a greedy head returning only token IDs.
    next_token_logits: torch.Tensor | None
    # Used when ``do_argmax=True``.   shape: [#seq]
    next_token_ids: torch.Tensor | None = None
    # Used by speculative decoding.
    # The last hidden layers
    hidden_states: torch.Tensor | None = None
    logits_layout_plan: LogitsLayoutPlan | None = None
    # The sampled rows' logits as this rank's vocabulary shard, for a sampler
    # that selects from shards (``LogitsProcessor.keep_sampled_logits_vocab_sharded``);
    # ``next_token_logits`` is then None.
    vocab_shard: SampledVocabShard | None = None
    # True vocabulary width when ``next_token_logits`` is a zero-copy 3-D
    # untransposed view ``[rows, tp_size, vocab_shard]`` from all-to-all.
    untransposed_vocab_size: int | None = None

    ## Part 2: Sampling output metadata.
    # Selected-token logprobs written by the active SamplingBackend. shape: [#seq]
    next_token_logprobs: torch.Tensor | None = None
    # Probability mass before the selected token, ordered by descending logit
    # and then ascending token ID. Written by the common sampling diagnostic
    # boundary in the native Engine path. Optional, [#seq].
    next_token_cumulative_probs: torch.Tensor | None = None
    # The logprobs and ids of the top-k tokens in output positions. shape: [#seq, k]
    next_token_top_logprobs_val: list | None = None
    next_token_top_logprobs_idx: list | None = None
    # The logprobs and ids of the requested token ids in output positions. shape: [#seq, n] (n is the number of requested token ids)
    next_token_token_ids_logprobs_val: list | None = None
    next_token_token_ids_logprobs_idx: list | None = None
    # Eager prefills only (``ForwardContext.sampled_top_k``): the most likely
    # tokens of each prefill row's sampled position, fp32 log-softmax values
    # and int64 ids, set by the executor after sampling. shape: [#prefill rows, k]
    sampled_top_logprobs_val: torch.Tensor | None = None
    sampled_top_logprobs_idx: torch.Tensor | None = None
    # Flat output-token order, including verify-window padding until commit.
    full_vocab_topk: torch.Tensor | None = None
    full_vocab_logprobs: torch.Tensor | None = None
    # Original-logit scores reusable by samplers scoring that same distribution.
    logprob_scores: FullVocabScores | None = None

    ## Part 3: Prefill-only. This part will be assigned in python/tokenspeed/runtime/layers/logits_processor.py::LogitsProcessor
    # The logprobs of the prompt rows the forward's ``InputLogprobPlan``
    # named, fp32 in plan order, whole on every rank.  shape: [#rows]
    input_token_logprobs: torch.Tensor | None = None
    # With the plan's ``top_k``: each row's most likely next tokens, fp32
    # values and int64 ids, most likely first.  shape: [#rows, k]
    input_top_logprobs_val: torch.Tensor | None = None
    input_top_logprobs_idx: torch.Tensor | None = None
    # With the plan's token ids: their logprobs, fp32, flat in row then id
    # order.  shape: [#ids]
    input_token_ids_logprobs_val: torch.Tensor | None = None

    ## Part 4: Internal per-step handoff state.
    # Pending (NanGuard, ForwardContext) tuple when decode NaN auditing is
    # deferred into a fused verify-sampling kernel.
    _deferred_nan_audit: tuple[Any, Any] | None = None
    # The grammar mask may still be in flight when the target returns.
    # Resolve only in greedy verification, after the executor joins its stream.
    deferred_argmax: Callable[[torch.Tensor | None], torch.Tensor] | None = None

    # A pending projection has no logits or IDs yet. The capture buffer
    # can contain a different set of rows, or be absent.
    deferred_argmax_rows: int | None = None

    @property
    def num_rows(self) -> int:
        """Number of sampled rows, including rows waiting on a grammar mask."""
        if self.deferred_argmax is not None:
            assert self.deferred_argmax_rows is not None
            return self.deferred_argmax_rows
        if self.next_token_logits is not None:
            return self.next_token_logits.shape[0]
        if self.vocab_shard is not None:
            return self.vocab_shard.logits.shape[0]
        assert self.next_token_ids is not None
        return self.next_token_ids.shape[0]


@dataclasses.dataclass(frozen=True)
class DeferredVerifyResult:
    """Outcome of a fused ``DeferredLogitsOutput.verify_deferred`` call.

    Attributes:
        predict: Verified token IDs flattened to ``[B * W]``.
        accept_length: Per-request accepted counts ``[B]``.
        counts_and_tail_applied: Set ``True`` only when the fused kernel has
            both zeroed every rejected tail column past ``accept_length``
            (required by ``NanGuard.merge_oov``) and accumulated the accepted
            prefix into ``backend._counts``. Requires ``backend._tp_pg is None``.
        remote_anchor_consumed: Set ``True`` when the fused kernel consumed
            ``backend._pending_remote_anchor`` into ``backend._counts`` and
            cleared the pending flags for the batch.
    """

    predict: torch.Tensor
    accept_length: torch.Tensor
    counts_and_tail_applied: bool = False
    remote_anchor_consumed: bool = False


@dataclasses.dataclass
class DeferredLogitsOutput(LogitsProcessorOutput):
    """Logits output whose LM-head projection is deferred until sampling/verify.

    Subclasses implement ``materialize()`` to populate ``next_token_logits`` on
    demand. They may additionally override ``can_defer_nan_audit(ctx)`` to opt
    in to deferred ``NanGuard`` auditing and ``verify_deferred(...)`` to run a
    fused target-head projection or end-to-end verification.

    Returning ``None`` from ``verify_deferred`` leaves remote-anchor
    consumption, TP synchronization, rejected-tail zeroing, and accepted-prefix
    count updates to the host backend; a call that returns ``None`` must not
    consume ``backend._pending_remote_anchor``. Returning a
    :class:`DeferredVerifyResult` reports explicitly whether the fused kernel
    already applied both rejected-tail zeroing and ``backend._counts``
    accumulation (``counts_and_tail_applied=True``, only valid when
    ``backend._tp_pg is None``) and whether it consumed
    ``backend._pending_remote_anchor`` (``remote_anchor_consumed=True``, paired
    with ``can_consume_remote_anchor_in_deferred_verify`` returning ``True``).
    """

    def can_defer_nan_audit(self, ctx: Any) -> bool:
        return False

    def can_consume_remote_anchor_in_deferred_verify(
        self,
        backend: Any,
        sampling_info: Any,
        candidates: torch.Tensor,
        *,
        query_start_loc: torch.Tensor | None = None,
    ) -> bool:
        return False

    def materialize(self) -> None:
        raise NotImplementedError

    def verify_deferred(
        self,
        backend: Any,
        sampling_info: Any,
        candidates: torch.Tensor,
        *,
        query_start_loc: torch.Tensor | None = None,
    ) -> DeferredVerifyResult | None:
        return None
