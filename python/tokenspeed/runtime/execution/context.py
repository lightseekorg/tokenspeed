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

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.query_shard import QueryShardPlan

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.adaptive_verify_layout import (
        AdaptiveVerifyLayout,
    )
    from tokenspeed.runtime.execution.dspark_context import (
        DSparkContextProducer,
    )
    from tokenspeed.runtime.execution.types import DpForwardMetadata
    from tokenspeed.runtime.layers.attention.backends.base import (
        AttentionBackend,
        GraphStateCommit,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool


class TargetCaptureSink(Protocol):
    """A drafter's per-forward consumer of the target's captured taps.

    The target model calls it from inside its layer loop, once per capture
    layer in ascending layer order, as soon as that tap exists — so the
    drafter can start work on it under the target's remaining layers.
    """

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        """Consume capture ``capture_idx`` (the draft's positional tap index)
        for the forward's ``[num_tokens, hidden]`` rows, gathered across
        attention TP. The rows may be wider than the draft's dtype (a target
        with an FP32 residual hands it over as is) and are valid only in
        stream order at this call: the sink copies what it keeps. The sink
        may run a collective on the attention TP group (DFLASH gathers its
        context columns at the last tap), so the target must hold no
        borrowed collective output live across this call."""


class DraftNarrowing(Protocol):
    """The drafter's hand in a draft forward that narrows the target's
    verify-shaped rows to one live row per request (Eagle step 0).

    The forward's input rows are the target's verify window — ``N`` rows per
    decode request, ragged prompt rows in a MIXED round. The draft writes KV
    for every row, and from the attention onward each layer keeps only the
    ``gather_ids`` live rows. The drafter attaches this for exactly those
    forwards; ``None`` on every other draft step and on every target forward.
    """

    def publish_accepted_prefix(self) -> None:
        """Republish the draft's decode lengths as the accepted prefix
        (``valid_cache_len + accept_len`` per decode request) — the context
        the live row attends over. The drafter owns the lengths and the
        backend call; the model names the moment, right before the first
        kernel that reads the live rows. Idempotent. A layer that first runs
        verify-shaped kernels over the whole window (the QSA indexer's
        layout) calls it after them; a draft whose step 0 attends the whole
        verify window never calls it — the drafter's step loop publishes for
        the following steps."""


@dataclass(frozen=True)
class CapturedRows:
    """Row layout of a target forward's captured taps when the model narrowed.

    A model whose later layers run on a subset of the input rows (DeepSeek
    V4.1's CED decoder) captures its taps for that subset only. It reports
    the subset here so a drafter can address the captures: ``positions`` is
    every captured row's prompt position, extend requests first in
    ``prefill_spans`` order ((row offset, row count) each), then the decode
    rows in their verify layout.
    """

    positions: torch.Tensor
    prefill_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class InputLogprobRows:
    """Device-side form of an ``InputLogprobPlan`` for the logits processor.

    ``rows`` indexes the activations this rank holds, ``[num_input_rows,
    hidden]``: the planned rows it contributes. ``targets`` names the token
    every planned row of the forward predicts and ``slots`` the extend slot
    it belongs to (for per-request NaN flags) -- the whole plan's, in row
    order, on every rank, since every rank scores every row: the head is
    vocab-sharded, so a row's logits need every rank. Under a query shard
    ``rows`` are the plan's rows inside the shard, as indices into it,
    ``rows_per_rank`` is the plan's row count on every rank of the group,
    the split of the activation gather that puts the whole plan's rows on
    every rank, and ``gathered_to_rows`` puts the gathered rows (rank by
    rank) back in row order (``QueryShardPlan.split_rows``); without a shard
    both must be passed explicitly as ``None`` and ``rows`` are already the
    whole plan's. All index
    tensors are int64 on the device. ``chunk_tokens``
    bounds how many rows the processor pushes through the LM head at once (a
    memory knob, not a numerics one: log-softmax is row-local).
    """

    rows: torch.Tensor
    targets: torch.Tensor
    slots: torch.Tensor
    num_input_rows: int
    chunk_tokens: int
    rows_per_rank: tuple[int, ...] | None
    gathered_to_rows: torch.Tensor | None
    # The plan's ``top_k``: how many most likely next tokens every row also
    # returns (0 for none).
    top_k: int = 0
    # The requests' own token ids (``token_ids_logprob_rows``), flat in row
    # order: ``token_ids[j]`` is scored at result row ``token_id_rows[j]``
    # (both int64 on the device), and ``token_id_offsets[r]`` counts the ids
    # of the rows before row ``r`` (host ints, so a chunk finds its slice
    # without a device sync). None and () when no planned row names an id.
    token_id_rows: torch.Tensor | None = None
    token_ids: torch.Tensor | None = None
    token_id_offsets: tuple[int, ...] = ()

    @property
    def num_result_rows(self) -> int:
        """Rows of the result: the whole plan's."""
        return self.targets.shape[0]


@dataclass
class ForwardContext:
    """Do not contain Tensor.

    The context describes a forward (mode, counts, DP layout) and points at
    the two long-lived subsystems it runs against; data travels as forward
    arguments or through those subsystems (attention metadata, the backend's
    per-forward scratch, the KV pool). The collaborators a drafter attaches
    per forward (``draft_narrowing``, ``target_capture_sink``) lend behavior,
    not buffers. The logits-processor inputs -- ``gather_ids`` and the
    prompt-logprob rows -- are the tensors left, pending their move to a
    forward argument beside ``positions``.
    """

    # --- attention infrastructure ---
    attn_backend: AttentionBackend
    token_to_kv_pool: CachePool

    # --- meta data ---
    bs: int
    num_extends: int
    input_num_tokens: int
    forward_mode: ForwardMode | None
    output_layout: ForwardOutputLayout
    capture_hidden_mode: CaptureHiddenMode | None = CaptureHiddenMode.NULL
    # Normalized explicit decode input overrides for this forward, if any.
    decode_input_ids: list[int] | None = None

    # --- dp attention ---
    global_num_tokens: list[int] | None = None
    global_bs: list[int] | None = None
    global_num_decodes: list[int] | None = None
    all_decode_or_idle: bool = False
    all_extend: bool = False
    # --- query context parallelism ---
    # The rows this rank computes of a sharded extend forward (its zigzag
    # segments of every request); None means every rank computes every row. ``input_num_tokens``
    # and ``global_num_tokens`` keep the scheduler's full-chunk meaning, the
    # model's row axis is the shard.
    query_shard: QueryShardPlan | None = None
    # Models that need specific collective sizing (e.g. draft models whose
    # first-step forward narrows activations) report these via
    # ``report_collective_sizing``. Unset (None) means comm sizing falls
    # back to ``input_num_tokens`` / ``global_num_tokens``.
    collective_num_tokens: int | None = None
    collective_global_num_tokens: list[int] | None = None

    # Set by models that explicitly select their logits rows.
    logits_rows_selected: bool = False

    # --- logits processor ---
    gather_ids: torch.Tensor | None = None
    # Prompt rows whose next-token logprob this forward returns (SGLang
    # ``logprob_start_len``); None when no extend row asks for any.
    input_logprob_rows: InputLogprobRows | None = None
    prompt_logprob_ranks: frozenset[int] = frozenset()
    # How many most likely tokens each prefill row's sampled token is
    # reported with (the requests' ``top_logprobs_num``); 0 for none, and in every
    # captured graph.
    sampled_top_k: int = 0
    # Set by a target model that captures its taps on a narrowed row subset
    # (see CapturedRows); None means one captured row per input row.
    captured_rows: CapturedRows | None = None
    # Optional packed decode-query boundaries, excluding prefill rows. None
    # means the fixed output_layout.decode_width stride. Proposal/output
    # storage stays fixed-width even when the target queries are packed.
    decode_query_indptr: torch.Tensor | None = None
    # Persistent bool [num_tokens] mask marking live packed decode rows (True
    # before decode_query_indptr[actual_bs], False on padded request anchors
    # and trailing graph padding); None when no packed live mask is bound.
    decode_live_rows: torch.Tensor | None = None
    # Borrowed stable views: W describes candidate/state capacity, T input rows.
    adaptive_verify_layout: AdaptiveVerifyLayout | None = None
    adaptive_verify_native_required: bool = False
    # Per-forward graph temporaries, independent of other (B,T) captures.
    adaptive_verify_candidates: torch.Tensor | None = None
    adaptive_verify_positions: torch.Tensor | None = None

    # Bound only on the target forward that records a decode graph.
    graph_state_commit: GraphStateCommit | None = None
    # True when this pure-decode forward refreshed target/draft metadata in-graph.
    in_graph_decode_refresh: bool = False

    # --- spec-decode draft (drafter-attached collaborators, per forward) ---
    # Set on the draft forwards that narrow verify-shaped rows to the
    # ``gather_ids`` live rows; its presence is the narrowing flag.
    draft_narrowing: DraftNarrowing | None = None
    # The drafter's consumer of this target forward's captured taps, attached
    # by the drafter (prepare_target_forward) on the decode rounds whose taps
    # it consumes; None means the taps are only collected in aux_hidden_states.
    # While attached, the forward returns no hidden capture: the sink has
    # every tap.
    target_capture_sink: TargetCaptureSink | None = None
    # Context production carries behavior. Its accumulator stays in the model
    # forward or travels in PPStageState, never on ctx. A configured producer
    # owns context cache writes; otherwise the drafter owns them.
    dspark_context_producer: DSparkContextProducer | None = None

    # Dummy prefill histories warm up kernels needed by later graph replays.
    is_prefill_graph_dummy: bool = False

    # Shared attention-DP vote, including peers with explicit input IDs.
    has_decode_override: bool = False

    def apply_dp_metadata(
        self, metadata: DpForwardMetadata | None, *, required: bool
    ) -> None:
        """Install gathered counts when execution spans DP workers."""
        if metadata is None:
            if required:
                raise RuntimeError(
                    "DP forward metadata must be gathered on CPU by "
                    "the event loop before model execution."
                )
            return
        self.global_num_tokens = metadata.global_num_tokens
        self.global_bs = metadata.global_batch_size
        self.global_num_decodes = metadata.global_num_decodes
        self.prompt_logprob_ranks = metadata.prompt_logprob_ranks
        self.all_decode_or_idle = metadata.all_decode_or_idle
        self.all_extend = metadata.all_extend
        self.has_decode_override = metadata.has_decode_override


@contextmanager
def report_collective_sizing(
    ctx: ForwardContext,
    num_tokens: int,
    global_num_tokens: list[int] | None,
):
    """Report model-specific collective sizing for the duration of the scope.

    When a model needs to specify particular collective token counts (e.g.
    draft models narrowing activations to one row per request), wrap the
    model forward in this context manager.  Comm collectives will use the
    reported values instead of ``input_num_tokens`` / ``global_num_tokens``.
    Automatically cleared on exit so later forwards use the default sizing.
    """
    ctx.collective_num_tokens = num_tokens
    ctx.collective_global_num_tokens = global_num_tokens
    try:
        yield
    finally:
        ctx.collective_num_tokens = None
        ctx.collective_global_num_tokens = None
