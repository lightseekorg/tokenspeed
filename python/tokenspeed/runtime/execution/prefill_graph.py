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

"""Breakable CUDA graphs for prefill (extend) forwards.

:class:`PrefillGraph` owns captures keyed by token bucket and request capacity.
The ordinary graph has no request capacity and keeps attention at eager breaks.
Dummy batches balance tokens across the selected nonempty request count.
The embedding lookup stays OUTSIDE
the captured region: graphs start from a static input-embeds buffer, filled at
replay by the model's decoder-input lookup (text) or by precomputed merged
embeddings (multimodal, via the model's ``multimodal_input_embeds`` seam).
Capture borrows the decode
:class:`~tokenspeed.runtime.execution.forward_step.ForwardStepRunner`'s
stream; buckets share one private mempool, deliberately not the decode graphs'
pool (see :meth:`capture`). At serving time
the executor's target-forward dispatch is a simple
three-way -- decode & captured replays the decode graph (one level up, since
it captures the whole step), prefill & captured replays here (:meth:`select_buckets`
/ :meth:`replay`), everything else runs the eager model forward. With
``--enable-eager-prefill-padding``, an eager pure extend of an inner model
whose fast paths take whole row tiles (:class:`RowTiledPrefillModel`) runs
here too, padded to the tile the way a bucket replay pads
(:meth:`eager_padded_rows` / :meth:`run_eager_padded`).

Ordinary captures keep attention at eager breaks (see
:mod:`tokenspeed.runtime.execution.breakable_cuda_graph`) and reuse the
token-shaped segments across batch sizes. Inline captures include compatible
recurrent attention. An indexed GDN scan needs only one request capacity per
token bucket because unused slots take no tokens. Full attention keeps its
breaks. Mixed batches, request counts beyond capacity, layerwise transfer and
DP use the ordinary route subject to its admission rules. Both routes finish
with the model's eager logits tail.

A :class:`NarrowingPrefillModel` drops its row count once, at a fixed layer,
by a completion-dependent amount (DeepSeek-V4.1's CED decoder runs on each
prompt's last window). One token-shaped graph cannot express that, so such a
model is captured as two graph families around an eager narrowing: encoder
graphs per token bucket (``encoder_forward``) and decoder graphs per
decoder-row bucket (``decoder_forward`` from a fixed-row static state). The
decoder graphs depend only on their row count, so they are shared by every
token bucket; a forward whose narrowed rows exceed the largest decoder bucket
runs its decoder stage eager after the encoder replay. Under attention DP,
each stage uses the smallest graph covering its largest live rank. Models
must support fixed-capacity expert communication and empty peers.
"""

from __future__ import annotations

import bisect
import os
import zlib
from collections.abc import Callable, Collection, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import numpy as np
import torch
import tqdm

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    HandoffSlot,
    active_forward,
    eager_padded_forward,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.cudagraph_memory import (
    CapturedLadder,
    ladder_from_plan,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.forward_step import prepare_draft_extend_metadata
from tokenspeed.runtime.execution.history_embedding import HistoryEmbeddingModel
from tokenspeed.runtime.execution.memory_delta import MemoryDeltaObserver
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    build_managed_cache_metadata,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    STATE_LIVE_SLOT,
    STATE_TABLE_SLOTS,
)
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
from tokenspeed.runtime.moe.expert_location import (
    get_global_expert_location_metadata,
)
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.common import (
    get_available_gpu_memory,
    maybe_inference_mode,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = get_colorful_logger(__name__)

if TYPE_CHECKING:
    from tokenspeed_kernel.graph_archive import GraphArchive

    from tokenspeed.runtime.cache.l2.layerwise_load import LayerwiseLoadTracker
    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.execution.prefill_graph_archive import PrefillArchive
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.utils.server_args import ServerArgs


# Smallest prefill bucket; below this, denser rungs would only add capture time.
PREFILL_BUCKET_FLOOR: int = 16

# Relative rung spacing (largest pow2 <= size/8), bounding the padded tail at ~12.5%.
PREFILL_BUCKET_STEP_DIVISOR: int = 8

# Absolute rung-spacing cap, bounding the worst case at the top of the ladder.
PREFILL_BUCKET_MAX_STEP: int = 512

# Replays between two logs of the per-route replay counts.
PREFILL_ROUTE_LOG_INTERVAL: int = 256

# Default request capacity for scans that require positive sequence lengths.
PREFILL_DEFAULT_CAPTURE_REQUESTS: int = 4


def prefill_token_bucket_ceiling(max_tokens: int, chunked_prefill_size: int) -> int:
    """Cap the largest graph bucket by the scheduler's per-forward token limit."""
    if chunked_prefill_size > 0:
        return min(max_tokens, chunked_prefill_size)
    return max_tokens


def get_prefill_token_buckets(config: ModelExecutorConfig) -> list[int]:
    """Padded token-count buckets to capture for the breakable prefill graph.

    Both ordinary and inline captures use this total-token capacity ladder;
    inline captures additionally select a fitting request capacity. A live extend
    forward is padded up to a bucket fitting its tokens and any dummy scan slots.
    Forwards above the largest bucket run eager.

    Returns an empty list (graph disabled) when ``disable_prefill_graph`` is set or
    ``prefill_graph_max_tokens <= 0``. The largest bucket is clamped to the
    chunked-prefill size: the scheduler's per-forward token budget
    (``max_scheduled_tokens`` = chunked-prefill size) covers extends AND any fused
    decode rows -- with mixed batching, decodes are scheduled first and each
    decrements the budget, and the prefill chunk is sized to what remains
    (scheduler ``newForwardOperation``/``push_op``) -- so no forward, mixed or
    pure, ever exceeds the chunk. No headroom above it is needed.

    The default ladder bounds RELATIVE padding waste: a forward pads its graphed
    compute to the next bucket, so what matters is the gap as a fraction of the
    size -- a flat stride is needlessly coarse for short prompts and needlessly
    dense at the top. Each bucket's step is the largest power of two <= size/8,
    floored at 16 tokens and capped at 512 so the absolute worst case stays
    bounded at the top end. The ~12.5% tail that step implies holds only where
    size/8 exceeds the floor: below ~128 tokens the floor dominates and the
    relative waste grows sharply (17 -> 32 pads 88%, 1 -> 16 pads 1500%),
    which is where a graphed forward is least likely to pay for itself.
    Captures share a stream and mempool to reuse scratch, and share output and
    break-handoff buffers; graph objects and stable metadata are retained per
    configuration. Total memory
    is not determined by the largest bucket alone; denser ladders also add
    startup capture work.

    ``prefill_graph_capture_sizes`` overrides the ladder with an explicit list
    (mirroring decode's ``cudagraph_capture_sizes``) -- e.g. a short list for
    faster startup on dev boots; sizes are clamped to the largest bucket.

    Args:
        config: The model-executor config carrying ``disable_prefill_graph``,
            ``prefill_graph_max_tokens``, ``prefill_graph_capture_sizes`` and
            ``chunked_prefill_size``.

    Returns:
        Sorted ascending list of token-bucket sizes (possibly empty).
    """
    max_tokens = int(config.prefill_graph_max_tokens or 0)
    if config.disable_prefill_graph or max_tokens <= 0:
        return []
    max_tokens = prefill_token_bucket_ceiling(
        max_tokens, int(config.chunked_prefill_size or 0)
    )
    explicit = config.prefill_graph_capture_sizes
    if explicit:
        buckets = {int(b) for b in explicit if 0 < int(b) <= max_tokens}
        buckets.add(max_tokens)
        return sorted(buckets)
    buckets = []
    size = min(PREFILL_BUCKET_FLOOR, max_tokens)
    while size < max_tokens:
        buckets.append(size)
        size += _prefill_bucket_step(size)
    buckets.append(max_tokens)
    return sorted(set(buckets))


def _prefill_bucket_step(size: int) -> int:
    """Distance from bucket ``size`` to the next rung.

    The largest power of two <= ``size / PREFILL_BUCKET_STEP_DIVISOR`` (so the
    padded tail stays within ~1/8 of the real token count), clamped between
    ``PREFILL_BUCKET_FLOOR`` and ``PREFILL_BUCKET_MAX_STEP``.
    """
    relative = size // PREFILL_BUCKET_STEP_DIVISOR
    if relative <= PREFILL_BUCKET_FLOOR:
        return PREFILL_BUCKET_FLOOR
    largest_pow2 = 1 << (relative.bit_length() - 1)
    return min(largest_pow2, PREFILL_BUCKET_MAX_STEP)


def dummy_batch_size(num_tokens: int, context_len: int) -> int:
    """Minimum request count for a fabricated extend of ``num_tokens`` tokens.

    Each request holds at most ``context_len`` tokens, and takes one parent
    block of a capture-time arena.
    """
    return -(-num_tokens // max(1, int(context_len)))


def resolve_prefill_capture_batch_sizes(
    config: ModelExecutorConfig, token_bucket: int, *, allow_empty_slots: bool
) -> list[int]:
    """Resolve defaults, validate limits and select BS candidates for this bucket.

    Capture fabricates positive-length requests that fit the model context.
    When the scan can skip empty slots, every fitting live count reuses one
    capacity. Its default is the scheduler's rank-local request limit and an
    explicit list selects its largest value. Each bucket caps it at its token
    count. Scans with positive sequence lengths capture each fitting configured
    count and default to ``PREFILL_DEFAULT_CAPTURE_REQUESTS`` within the valid
    range. Invalid configured counts fail before capture.
    """
    minimum = dummy_batch_size(token_bucket, config.context_len)
    maximum = config.max_num_seqs // config.data_parallel_size
    sizes = config.prefill_graph_capture_batch_sizes
    if sizes is None:
        default = maximum if allow_empty_slots else PREFILL_DEFAULT_CAPTURE_REQUESTS
        sizes = [max(minimum, min(default, maximum, token_bucket))]
    if any(size <= 0 or size > maximum for size in sizes):
        raise ValueError(
            "prefill graph capture batch sizes must be positive and no larger "
            "than max_num_seqs / data_parallel_size"
        )
    if allow_empty_slots:
        capacity = min(max(sizes, default=0), token_bucket)
        return [capacity] if minimum <= capacity else []
    return sorted({size for size in sizes if minimum <= size <= token_bucket})


@runtime_checkable
class NarrowedRowState(Protocol):
    """Row-shaped activations a :class:`NarrowingPrefillModel` carries between
    its stages. The graph owner treats it opaquely except for these two."""

    @property
    def rows(self) -> int: ...

    def land_into(self, dst: NarrowedRowState) -> None:
        """Copy into the leading rows of the fixed-row ``dst``; zero its tail."""
        ...


@runtime_checkable
class NarrowingPrefillModel(Protocol):
    """An inner model whose prefill row count drops once, at a fixed layer.

    ``forward`` must equal ``finish_forward(*decoder_forward(narrowing_forward(
    encoder_forward(...))))``. The encoder stage is token-shaped and is captured
    per token bucket; the narrowing stage runs eager on the real rows and may
    receive the encoder's padded output; the decoder stage computes every row
    of the state it is given (a padded static one under the graph) and is
    captured per decoder-row bucket; the finish stage gathers the sampled rows
    and publishes any per-forward row report on ``ctx``. Stages read
    per-forward quantities from ``ctx`` and its attention backend, never from
    loose arguments a captured break would freeze.
    """

    # The most decoder rows one request can contribute (V4.1: its last window).
    max_decoder_rows_per_request: int

    def encoder_forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, ctx, **model_kwargs
    ) -> NarrowedRowState: ...

    def narrowing_forward(self, state: NarrowedRowState, ctx) -> NarrowedRowState: ...

    def decoder_forward(
        self, state: NarrowedRowState, ctx
    ) -> tuple[torch.Tensor, list[torch.Tensor]]: ...

    def finish_forward(
        self, hidden: torch.Tensor, captured: list[torch.Tensor], ctx
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]: ...

    def decoder_rows(self, ctx) -> int:
        """Rows ``narrowing_forward`` yields for the forward ``ctx`` describes."""
        ...

    def allocate_decoder_state(self, rows: int) -> NarrowedRowState:
        """A zero ``rows``-row state laid out like ``narrowing_forward``'s output."""
        ...


@runtime_checkable
class DPNarrowingPrefillModel(Protocol):
    """A narrowing model whose fixed-capacity EP supports padded and empty peers."""

    def dp_prefill_graph_live_counts(self) -> torch.Tensor | None:
        """Borrow the existing live/padded count pair, or decline DP capture.

        Each stage contains one row per physical token, so (live rows, bucket)
        selects its live prefix through the same filter as padded decode.
        """
        ...


@runtime_checkable
class RowStateViews(NarrowedRowState, Protocol):
    """Owning leading-row views of persistent decoder input storage."""

    def leading(self, rows: int) -> NarrowedRowState: ...


class DecoderStateBuffers:
    """One widest backing for decoder buckets that replay serially."""

    def __init__(self, allocate: Callable[[int], NarrowedRowState]) -> None:
        self._allocate = allocate
        self._shared: RowStateViews | None = None

    def for_rows(self, rows: int) -> NarrowedRowState:
        """Reused storage retains prior values. Fill it with ``land_into`` before use."""
        if self._shared is not None and rows <= self._shared.rows:
            return self._shared.leading(rows)
        state = self._allocate(rows)
        self._shared = state if isinstance(state, RowStateViews) else None
        return state


@runtime_checkable
class EncoderReplayState(Protocol):
    """Encoder outputs the graph rewrites or the runner owns through narrowing."""

    def encoder_replay_view(self) -> NarrowedRowState: ...


class PrefillRowTiles(NamedTuple):
    """Row counts an inner model's prefill fast paths take whole: multiples of
    ``tile`` from ``tile_from_rows`` rows, multiples of ``coarse_tile`` (a
    multiple of ``tile``) below that, up to ``max_rows``, which the model's
    prepared buffers hold."""

    tile: int
    tile_from_rows: int
    coarse_tile: int
    max_rows: int

    def padded_rows(self, rows: int) -> int:
        """The fewest rows, at least ``rows``, that the fast paths take whole
        (ignoring ``max_rows``)."""
        fine = -(-rows // self.tile) * self.tile
        if fine >= self.tile_from_rows:
            return fine
        return -(-rows // self.coarse_tile) * self.coarse_tile


@runtime_checkable
class RowTiledPrefillModel(Protocol):
    """An inner model whose prefill fast paths take only whole row tiles."""

    def prefill_row_tile(self) -> PrefillRowTiles | None:
        """The row counts the fast paths take whole, or None where no fast path
        needs whole tiles.

        Under ``--enable-eager-prefill-padding``, an eager pure extend then runs
        padded to the fewest such rows; None refuses the flag. Asked once, after
        the model's communication runtime is prepared.
        """
        ...


def text_and_inner_model(
    model: torch.nn.Module | None,
) -> tuple[torch.nn.Module | None, torch.nn.Module | None]:
    """The text model under a causal-LM wrapper, and the stack under that."""
    text_model = model.language_model if hasattr(model, "language_model") else model
    return text_model, getattr(text_model, "model", None)


def input_embedding(
    model, *, requires_request_token_history: bool
) -> Callable[..., torch.Tensor] | None:
    """Resolve the inner model's eager embedding, or None when unsupported."""
    text_model, inner = text_and_inner_model(model)
    embed_tokens = getattr(inner, "embed_tokens", None)
    if embed_tokens is None:
        return None
    if isinstance(inner, HistoryEmbeddingModel):
        return inner.compute_input_embeddings
    if requires_request_token_history:
        return None
    # A model whose decoder input transforms the lookup supplies its own.
    get_input_embedding = getattr(text_model, "get_decoder_input_embedding", None)
    if get_input_embedding is not None:
        embed_tokens = get_input_embedding()

    def compute_input_embeddings(input_ids, ctx, *, request_token_history):
        return embed_tokens(input_ids)

    return compute_input_embeddings


def narrowing_prefill_model(model) -> NarrowingPrefillModel | None:
    """The narrowing model a prefill capture would drive, or ``None``.

    The protocol is implemented by the inner text model, not the causal-LM
    wrapper the runner holds, so the wrapper is unwrapped first.
    """
    _, inner = text_and_inner_model(model)
    return inner if isinstance(inner, NarrowingPrefillModel) else None


def get_decoder_row_buckets(
    window: int, *, default_max: int, capacity: int, capture_sizes: list[int] | None
) -> list[int]:
    """Return the CED decoder capture sizes in retained rows.

    capacity bounds a live dummy batch by its token and request budgets.
    default_max limits only the automatic ladder. An explicit list captures
    exactly its distinct sizes, which may exceed the encoder graph maximum.
    """
    if window < 1 or capacity < 1 or default_max < 1:
        raise ValueError("decoder window and capture limits must be positive")
    if capture_sizes:
        if any(type(n) is not int or not 1 <= n <= capacity for n in capture_sizes):
            raise ValueError(
                f"--prefill-graph-decoder-capture-token-sizes must contain integers in [1, {capacity}]"
            )
        return sorted(set(capture_sizes))

    bound = min(default_max, capacity)
    sizes = []
    rows = 1
    while rows < min(window, bound):
        sizes.append(rows)
        rows *= 2
    rows = window
    while rows < bound:
        sizes.append(rows)
        # At large sizes take eight steps per power-of-two interval.
        rows += max(window, 1 << max(0, rows.bit_length() - 4))
    return [*sizes, bound]


def _covering_bucket(captured: Collection[int], rows: int) -> int | None:
    """Smallest captured capacity that fits the requested rows."""
    return min((size for size in captured if size >= rows), default=None)


class CapturedForward(NamedTuple):
    """A bucket's captured inner-forward outputs: leading rows of buffers shared by every capture."""

    # Final hidden states with shape [bucket, hidden]; padded tail is garbage.
    hidden_states: torch.Tensor

    # Aux hidden states for drafting, each [bucket, hidden]; None when mode is NULL.
    aux_hidden_states: list[torch.Tensor] | None

    def sliced(self, num_tokens: int) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """The leading real-token rows, in the (hidden, aux) shape callers expect."""
        hidden = self.hidden_states[:num_tokens]
        if self.aux_hidden_states is None:
            return hidden, None
        return hidden, [a[:num_tokens] for a in self.aux_hidden_states]


# Shape, dtype and device of one output tensor of a captured forward.
OutputSpec = tuple[tuple[int, ...], torch.dtype, torch.device]


def _output_spec(output: CapturedForward) -> list[OutputSpec]:
    """Shapes, dtypes and devices of ``output``'s hidden and aux tensors, in order."""
    tensors = [output.hidden_states, *(output.aux_hidden_states or ())]
    return [(tuple(t.shape), t.dtype, t.device) for t in tensors]


class CapturedEncoder(NamedTuple):
    """A token bucket's encoder and its output, valid from replay until narrowing."""

    capture: BreakableCapture
    state: NarrowedRowState


class CapturedDecoder(NamedTuple):
    """A decoder-row bucket's captured decoder stage.

    ``statics`` is the fixed-row input state the graph reads (landed into
    before each replay); ``output`` its normalized rows and taps, as views of
    the shared prefill output buffers that the next prefill replay overwrites.
    """

    capture: BreakableCapture
    statics: NarrowedRowState
    output: CapturedForward


class PrefillGraph:
    """The breakable prefill (extend) CUDA graphs.

    The executor calls :meth:`capture` after kernel tuning, borrowing the
    decode wrapper's stream. For each forward, :meth:`select_buckets` returns
    the buckets to pass to :meth:`replay`, or None for an eager model forward.
    A capture failure stops startup (see :meth:`capture`).

    Args:
        model_runner: The target ModelRunner. Supplies the loaded model
            (multimodal wrappers are unwrapped internally: the graph wraps the
            nested ``language_model``'s text transformer, image prefills run
            eager) and ``is_generation`` (embedding models run eager).
        attn_backend: Backend whose extend metadata the dummy capture batch sets.
        token_to_kv_pool: KV pool the dummy batch points at (reserved dummy slot).
        input_buffers: The shared static input buffers the graphs read from.
        config: Model-executor config (buckets, DP/world topology, device).
        memory_saver_adapter: Executor-owned adapter for persistent graph metadata.
        drafter: If present, aux-hidden capture (EAGLE3/MTP) is baked into the
            captured graphs.
    """

    def __init__(
        self,
        model_runner,
        attn_backend: AttentionBackend,
        token_to_kv_pool,
        input_buffers: InputBuffers,
        config: ModelExecutorConfig,
        memory_saver_adapter: TorchMemorySaverAdapter,
        drafter=None,
        num_warmup: int = 3,
        graph_supported: bool = True,
    ) -> None:
        model = model_runner.model if model_runner is not None else None
        requires_history = (
            model_runner is not None
            and model_runner.model_config.requires_request_token_history
        )
        # The multimodal seam does not consume or append token history.
        self._multimodal_input_embeds = (
            None
            if requires_history
            else getattr(model, "multimodal_input_embeds", None)
        )
        self.text_model, self.inner_model = text_and_inner_model(model)
        # Both embeddings run eagerly before graph padding, through one callable.
        self._compute_input_embeddings = input_embedding(
            model, requires_request_token_history=requires_history
        )
        self._input_embeds_buf: torch.Tensor | None = None
        self.attn_backend = attn_backend
        self.token_to_kv_pool = token_to_kv_pool
        self.input_buffers = input_buffers
        self.config = config
        self.memory_saver_adapter = memory_saver_adapter
        self.drafter = drafter
        self.num_warmup = num_warmup
        self.dp_size = config.data_parallel_size
        # The expert load counters' live-row mask (None without load
        # recording): a bucket replay marks the filler rows past each rank's
        # real tokens before the graph runs and clears the mark after.
        placement = get_global_expert_location_metadata()
        self._expert_load_rows: ExpertLoadRowMask | None = (
            placement.load_rows if placement is not None else None
        )

        # A narrowing model is captured as encoder + decoder graph families
        # around its eager narrowing stage (module docstring); None means the
        # whole inner forward is one token-shaped capture.
        self._narrowing: NarrowingPrefillModel | None = narrowing_prefill_model(model)
        # An eager pure extend runs padded to the inner model's row tile
        # (eager_padded_rows), graphs on or off.
        self._eager_row_tile: PrefillRowTiles | None = (
            self.inner_model.prefill_row_tile()
            if config.enable_eager_prefill_padding
            and isinstance(self.inner_model, RowTiledPrefillModel)
            and self._narrowing is None
            and self._compute_input_embeddings is not None
            and model_runner.is_generation
            and config.pp_size == 1
            and self.dp_size == 1
            and not config.model_is_mrope
            else None
        )
        if config.enable_eager_prefill_padding and self._eager_row_tile is None:
            raise ValueError(
                "--enable-eager-prefill-padding applies only to a generation model "
                "whose prefill fast paths take whole row tiles (Kimi-K3's TP8 Iris "
                "MoE tail on gfx950), without PP, attention DP or mrope"
            )
        if self._eager_row_tile is not None:
            tiles = self._eager_row_tile
            logger.info(
                f"Eager extends pad to multiples of {tiles.tile:d} rows from "
                f"{tiles.tile_from_rows:d}, of {tiles.coarse_tile:d} below, up to "
                f"{tiles.max_rows:d}"
            )

        self.capture_buckets = get_prefill_token_buckets(config)
        self.disable = (
            config.enforce_eager
            or config.disable_prefill_graph
            # Backend-declared restriction (cuda_graph_support), resolved by
            # ModelExecutor over the backend tree at startup.
            or not graph_supported
            or not self.capture_buckets
            or self.inner_model is None
            or self._compute_input_embeddings is None
            or model_runner is None
            or not model_runner.is_generation
            # DP replay decisions must come from replicated state, and a
            # forward's multimodal-ness is rank-local: one rank running its mm
            # prefill eager while text-only peers replay desyncs the EP
            # collectives. Until the DP metadata gather carries a multimodal
            # flag, keep the graph off for multimodal models under DP. A
            # narrowing model's staged DP rounds vote first, and a rank with
            # multimodal input vetoes the round's replay on every rank.
            or (
                config.data_parallel_size > 1
                and model_runner.model_config.is_multimodal_active
                and self._narrowing is None
            )
        )
        self._dp_stage_live_counts: torch.Tensor | None = None
        self._dp_stage_group: torch.distributed.ProcessGroup | None = None
        if not self.disable and self.dp_size > 1 and self._narrowing is not None:
            if isinstance(self.inner_model, DPNarrowingPrefillModel):
                self._dp_stage_live_counts = (
                    self.inner_model.dp_prefill_graph_live_counts()
                )
            if self._dp_stage_live_counts is None:
                self.disable = True
                logger.info(
                    "DP staged prefill graphs require fixed-capacity EP and "
                    "a stage live-row filter; using eager execution"
                )

        self.decoder_buckets: list[int] = []
        if self._narrowing is not None and not self.disable:
            window = self._narrowing.max_decoder_rows_per_request
            max_bs = config.max_num_seqs // self.dp_size
            token_budget = (
                config.chunked_prefill_size
                if config.chunked_prefill_size > 0
                else input_buffers.input_ids_buf.numel()
            )
            # Decoder capture warms the source on a dummy batch that retains
            # all rows. Each request must fit both the CED window and context.
            self.decoder_buckets = get_decoder_row_buckets(
                window,
                default_max=max(self.capture_buckets),
                capacity=min(token_budget, max_bs * min(window, config.context_len)),
                capture_sizes=config.prefill_graph_decoder_capture_token_sizes,
            )

        self._ctx: ForwardContext | None = None
        self._pool = None
        # Encoders keep their own handoff map, apart from the decoder replayed after them.
        self._handoff_storage: dict[HandoffSlot, torch.Tensor] = {}
        self._encoder_handoff_storage: dict[HandoffSlot, torch.Tensor] = {}
        self._outputs: list[torch.Tensor] | None = None
        self._engaged_logged: set[str] = set()
        # Replays per route, logged by rank 0 every PREFILL_ROUTE_LOG_INTERVAL replays.
        self._route_counts: dict[str, int] = {}
        # Aux-capture mode baked into the graphs; mismatched live forwards run eager.
        self._captured_hidden_mode = None
        # The pool's layerwise load tracker when the graphs were captured, on
        # which their segments wait for the Host loads (see replay).
        self._captured_load_tracker: LayerwiseLoadTracker | None = None
        # None denotes the ordinary attention-break graph. An integer denotes
        # the request capacity reserved by the inline graph.
        self._captures: dict[
            tuple[int, int | None], tuple[BreakableCapture, CapturedForward]
        ] = {}
        # The narrowing model's two families: encoders by token bucket,
        # decoders by decoder-row bucket (shared across token buckets).
        self._encoders: dict[int, CapturedEncoder] = {}
        self._decoders: dict[int, CapturedDecoder] = {}

    # ------------------------------------------------------------------
    # Graph capture
    # ------------------------------------------------------------------

    def capture(
        self,
        decode_wrapper: ForwardStepRunner | None = None,
        *,
        entries: int | None,
        observer: MemoryDeltaObserver,
        prefill_archive: GraphArchive | None = None,
    ) -> None:
        """Capture ordinary and compatible inline variants per token bucket.

        No-op when disabled. ``entries`` samples each ladder's buckets at the
        probe's positions, for a caller that sizes memory from ``observer``,
        measured around each capture; ``None`` captures every bucket.

        ``decode_wrapper`` supplies the shared capture stream (used here only,
        not stored). Buckets share
        one PRIVATE mempool (first capture
        allocates it) to reuse scratch; graph objects and metadata still cost
        memory per variant. Never use the decode graphs' pool: eager ops cache
        raw pointers to
        buffers they lazily allocated inside a decode capture (flashinfer's
        trtllm-gen MoE runner), and a prefill capture reusing those freed
        blocks means every replay rewrites them, corrupting the next eager
        call (IMA; A/B-proven on qwen3.5 MTP).

        Runs under inference mode like serving forwards (in-place updates on
        inference-mode model state buffers are only legal there). There is no
        handler here: every failure kills the boot, OOM included (the graph
        pool did not fit next to weights + KV cache -- free headroom, lower
        ``--prefill-graph-max-tokens``, or set it to 0). A model family that
        cannot capture has to say so up front in ``ModelExecutor``'s
        ``disable_prefill_graph`` condition, because degrading here silently
        served eager prefill to a whole model family while CI stayed green.
        """
        if self.disable:
            return
        if (
            self._narrowing is not None
            and self.dp_size > 1
            and self._dp_stage_group is None
        ):
            # The forward thread must not interleave its reductions with the
            # control plane. All peers build the same validated capture plan.
            world = tuple(range(self.config.world_size))
            pg_manager.init_process_group(
                world, backend="gloo", name="ced_stage_graphs"
            )
            self._dp_stage_group = pg_manager.get_process_group(
                "gloo", world, name="ced_stage_graphs"
            )
        weight = self.inner_model.embed_tokens.weight
        max_capture_tokens = max(self.capture_buckets)
        if self._narrowing is not None:
            max_capture_tokens = max(max_capture_tokens, max(self.decoder_buckets))
        with self.memory_saver_adapter.named_region("executor_inputs"):
            self._input_embeds_buf = torch.zeros(
                max_capture_tokens,
                weight.shape[1],
                dtype=weight.dtype,
                device=weight.device,
            )
        # Seam: backends alloc static buffers or refuse capture; kept
        # outside inference mode (in-place refresh). Base default: no-op.
        self._captures.clear()
        self._encoders.clear()
        self._decoders.clear()
        self._captured_load_tracker = self.token_to_kv_pool.layerwise_load_tracker
        with self.memory_saver_adapter.named_region("attention_state"):
            self.attn_backend.init_prefill_graph_state(
                max_num_tokens=max_capture_tokens,
                max_bs=int(self.config.max_num_seqs)
                // max(int(self.config.data_parallel_size), 1),
            )
        with maybe_inference_mode():
            self._capture_all_buckets(
                decode_wrapper, entries, observer, prefill_archive
            )
            if self._narrowing is not None:
                self._capture_decoders(decode_wrapper, entries, observer)

    @property
    def full_capture_warmups(self) -> int:
        """Number of eager forwards per variant for a full in-memory capture."""
        return self.capture_warmups(entries=None, prefill_archive=None)

    def capture_warmups(
        self, *, entries: int | None, prefill_archive: GraphArchive | None
    ) -> int:
        """Eager forwards per variant for this probe or serving capture."""
        if self.disable:
            return 0
        if entries is not None or self._narrowing is not None:
            return self.num_warmup
        # The warmup count is part of the archive layout. Keep existing
        # archives readable when the setting is unset or invalid.
        setting = envs.TOKENSPEED_PREFILL_GRAPH_SINGLE_WARMUP
        single = setting.get() if prefill_archive is None else setting.get_or(False)
        return min(1, self.num_warmup) if single else self.num_warmup

    def _capture_all_buckets(
        self,
        decode_wrapper: ForwardStepRunner | None,
        entries: int | None,
        observer: MemoryDeltaObserver,
        prefill_archive: GraphArchive | None = None,
    ) -> None:
        rank = self.config.global_rank
        # Off the plan: a bucket it omits is one nothing here can capture.
        series = "prefill" if self._narrowing is None else "prefill:encoder"
        ladder = self.capture_ladders(entries)[series]
        sampled = {ladder.widths[i] for i in ladder.sampled}
        buckets: list[int] = []
        inline_counts: dict[int, list[int]] = {}
        plan = self.capture_plan[series]
        for bucket, bs in plan:
            if bucket not in sampled:
                continue
            if bs is None:
                buckets.append(bucket)
            else:
                inline_counts.setdefault(bucket, []).append(bs)
        num_warmup = self.capture_warmups(
            entries=entries, prefill_archive=prefill_archive
        )
        archive = None
        if prefill_archive is not None:
            if self._narrowing is not None:
                raise ValueError("Cannot archive narrowing prefill graphs")
            if entries is not None or self._captured_load_tracker is not None:
                raise ValueError(
                    "Cannot archive a graph memory probe or layerwise load waits"
                )
            from tokenspeed.runtime.execution.prefill_graph_archive import (
                PrefillArchive,
            )

            archive = PrefillArchive(
                prefill_archive,
                self.inner_model,
                self._input_embeds_buf,
                plan,
                num_warmup,
                group=(
                    pg_manager.get_process_group(
                        "gloo", tuple(range(self.config.world_size))
                    )
                    if self.config.world_size > 1
                    else None
                ),
            )
        capture_range = tqdm.tqdm(buckets) if rank == 0 else buckets
        for bucket in capture_range:
            if rank == 0:
                avail_mem = get_available_gpu_memory(
                    self.config.device, self.config.gpu_id, empty_cache=False
                )
                capture_range.set_description(
                    f"Capturing prefill buckets ({bucket=} {avail_mem=:.2f} GB)"
                )
            minimum_bs = dummy_batch_size(bucket, self.config.context_len)
            self._ctx = self.make_dummy_batch(bucket, minimum_bs)
            self._input_embeds_buf[:bucket].zero_()
            self._captured_hidden_mode = self._ctx.capture_hidden_mode
            # Breaks record the ambient dummy ctx; it is rebound live at replay.
            try:
                with active_forward(self._ctx):
                    if self.dp_size == 1:
                        self.attn_backend.prepare_prefill_metadata(
                            bucket, minimum_bs, self._ctx.forward_mode, capture=False
                        )
                    if self._narrowing is not None:
                        self._encoders[bucket] = self._capture_encoder(
                            bucket, decode_wrapper, observer.measure("prefill:encoder")
                        )
                    else:
                        self._captures[bucket, None] = self._capture_bucket(
                            bucket,
                            decode_wrapper,
                            observer.measure("prefill"),
                            num_warmup=num_warmup,
                            archive=archive,
                        )
                for bs in inline_counts.get(bucket, ()):
                    self._ctx = self.make_dummy_batch(bucket, bs)
                    with active_forward(self._ctx):
                        if not self.attn_backend.prepare_prefill_metadata(
                            bucket, bs, self._ctx.forward_mode, capture=True
                        ):
                            raise RuntimeError(
                                f"{type(self.attn_backend).__name__} admitted "
                                f"({bucket}, {bs}) and then refused to prepare it"
                            )
                        self._captures[bucket, bs] = self._capture_bucket(
                            bucket,
                            decode_wrapper,
                            observer.measure("prefill"),
                            num_warmup=num_warmup,
                            archive=archive,
                        )
            finally:
                self._ctx = None
        if archive is not None:
            torch.cuda.synchronize()
            archive.finish()
            action = "restored" if archive.loading else "saved"
            count = archive.variant_index - archive.restore_start
            logger.info(
                f"Prefill graph archive {action} {count} variants, "
                f"recaptured {archive.restore_start}"
            )
        if self.config.global_rank == 0:
            if self._narrowing is not None:
                sample = next(iter(self._encoders.values()), None)
                logger.info(
                    "prefill breakable graph: captured encoder buckets "
                    f"{sorted(self._encoders)!s} (segments="
                    f"{(sample.capture.num_segments if sample is not None else 0):d}"
                    ", eager attention breaks; the narrowing stage runs eager)",
                )
                return
            ordinary = {
                bucket: value
                for (bucket, bs), value in self._captures.items()
                if bs is None
            }
            sample = next(iter(ordinary.values()), None)
            # Segments a replay runs behind the waits for their own layers'
            # Host loads: none without a Host L2 tier (no load trackers when
            # capturing), and none on a pool that does not declare
            # layer_accesses_wait_for_load, whose replays wait for the whole
            # load instead and skip the noted waits (see replay).
            waiting = (
                sum(1 for waits in sample[0].segment_waits if waits)
                if sample is not None
                and self.token_to_kv_pool.layer_accesses_wait_for_load
                else 0
            )
            logger.info(
                f"prefill breakable graph: captured buckets {sorted(ordinary)!s} "
                f"(segments={(sample[0].num_segments if sample is not None else 0):d}, "
                f"{waiting:d} behind per-layer Host-load waits, "
                f"eager attention breaks, warmups per variant={num_warmup:d})",
            )
            variants = {
                key: value
                for key, value in self._captures.items()
                if key[1] is not None
            }
            if variants:
                logger.info(
                    "prefill inline attention: captured (tokens, requests) "
                    f"{sorted(variants)!s} "
                    "with fixed request slots "
                    f"(segments={next(iter(variants.values()))[0].num_segments:d}, "
                    "ordinary captures retained for fallback)",
                )

    def _capture_decoders(
        self,
        decode_wrapper: ForwardStepRunner | None,
        entries: int | None,
        observer: MemoryDeltaObserver,
    ) -> None:
        """Capture the narrowing model's decoder stage per decoder-row bucket.

        Each bucket gets a static input state of exactly that many rows and a
        dummy batch whose decoder view keeps every row (requests of at most
        ``max_decoder_rows_per_request`` tokens, all completing), so the
        captured breaks see the full row count. The encoder and narrowing
        stages run eagerly on that batch first: the decoder stage consumes
        per-forward backend state its preceding layers produce (V4.1's reuse
        layers read the index source's selection), and their output fills the
        statics for warmup and capture. The graphs share the encoder pool; the
        statics live outside it, so no capture can alias them.
        """
        rank = self.config.global_rank
        per_request = min(
            self._narrowing.max_decoder_rows_per_request, self.config.context_len
        )
        # Off the plan, for the same reason the bucket ladder is.
        ladder = self.capture_ladders(entries)["prefill:decoder"]
        buckets = [ladder.widths[i] for i in ladder.sampled]
        capture_range = tqdm.tqdm(buckets) if rank == 0 else buckets
        state_buffers = DecoderStateBuffers(self._narrowing.allocate_decoder_state)
        for rows in capture_range:
            if rank == 0:
                avail_mem = get_available_gpu_memory(
                    self.config.device, self.config.gpu_id, empty_cache=False
                )
                capture_range.set_description(
                    f"Capturing prefill decoder buckets ({rows=} {avail_mem=:.2f} GB)"
                )
            bs = -(-rows // per_request)
            self._ctx = self.make_dummy_batch(rows, bs)
            self._input_embeds_buf[:rows].zero_()
            with self.memory_saver_adapter.named_region("executor_inputs"):
                statics = state_buffers.for_rows(rows)
            try:
                with active_forward(self._ctx):
                    if self.dp_size == 1:
                        self.attn_backend.prepare_prefill_metadata(
                            rows, bs, self._ctx.forward_mode, capture=False
                        )
                    kept = self._narrowing.decoder_rows(self._ctx)
                    if kept != rows:
                        raise RuntimeError(
                            f"prefill decoder capture for {rows} rows narrowed its "
                            f"dummy batch to {kept} rows"
                        )
                    encoded = self._run_encoder(rows)

                    def rearm() -> None:
                        self._narrowing.narrowing_forward(encoded, self._ctx).land_into(
                            statics
                        )

                    self._decoders[rows] = self._capture_decoder(
                        statics,
                        rearm,
                        decode_wrapper,
                        observer.measure("prefill:decoder"),
                    )
            finally:
                self._ctx = None
        if rank == 0:
            sample = next(iter(self._decoders.values()), None)
            logger.info(
                "prefill breakable graph: captured decoder buckets "
                f"{sorted(self._decoders)!s} (segments="
                f"{(sample.capture.num_segments if sample is not None else 0):d}"
                ", shared across token buckets)",
            )

    @property
    def capture_plan(self) -> dict[str, list[tuple[int, int | None]]]:
        """Every graph a full capture records, per ladder, widest first.

        The capture loops iterate this rather than deciding admission as they
        go, so what a capture records can be read without running one. An
        inline variant is entered only when the backend admits its shape, the
        same answer its ``prepare_prefill_metadata`` gives; asked as an extend
        because ``make_dummy_batch`` fabricates nothing else.
        The CUDA-graph memory projection counts the same plan, so it cannot
        price a graph the capture does not record.
        """
        if self.disable:
            return {}
        buckets = sorted(self.capture_buckets, reverse=True)
        # Resolved for every bucket: the counts are validated even where unused.
        allow_empty_slots = self.attn_backend.prefill_graph_allows_empty_slots
        counts = {
            bucket: resolve_prefill_capture_batch_sizes(
                self.config, bucket, allow_empty_slots=allow_empty_slots
            )
            for bucket in buckets
        }
        # A narrowing model's attention stays at its breaks: no inline
        # variants.
        if self._narrowing is not None:
            return {
                "prefill:encoder": [(bucket, None) for bucket in buckets],
                "prefill:decoder": [
                    (rows, None) for rows in sorted(self.decoder_buckets, reverse=True)
                ],
            }
        plan: list[tuple[int, int | None]] = []
        for bucket in buckets:
            # Retain the ordinary graph for mixed/different-count batches.
            plan.append((bucket, None))
            # DP admission must be rank-uniform; keep its existing route. A
            # role streaming KV layerwise arms its step counter after capture,
            # and replay then never takes an inline variant (_merged_capture_bs).
            if self.dp_size > 1 or self.config.prefill_graph_ordinary_only:
                continue
            plan.extend(
                (bucket, bs)
                for bs in counts[bucket]
                if self.attn_backend.admits_prefill_graph(
                    bucket, bs, ForwardMode.EXTEND
                )
            )
        return {"prefill": plan}

    def capture_ladders(self, entries: int | None) -> dict[str, CapturedLadder]:
        """Each ladder's entry widths off the plan, and the positions ``entries`` samples.

        A bucket's inline variants are entries at the bucket's width, sampled
        with it.
        """
        return {
            series: ladder_from_plan(graphs, entries)
            for series, graphs in self.capture_plan.items()
        }

    def captured_hidden_spec(self) -> tuple[int, torch.dtype]:
        """Per-row width and dtype of the hidden rows a captured forward hands
        a drafter: the FULL capture, its aux taps side by side (or the final
        hidden rows without taps), as the logits processor stores it.

        Raises:
            RuntimeError: Nothing has been captured yet.
        """
        if self._outputs is None:
            raise RuntimeError("the prefill graph has captured no output rows yet")
        taps = self._outputs[1:] or self._outputs[:1]
        return sum(int(tap.shape[1]) for tap in taps), taps[0].dtype

    def release_graphs(self) -> None:
        """Drop the captured buckets and the private pool they share.

        The captures recorded the bound cache pool's buffers, so a caller that
        rebinds releases here first; the next capture allocates a fresh pool.
        """
        if self.disable:
            return
        self._captures.clear()
        self._encoders.clear()
        self._decoders.clear()
        self._pool = None
        self._handoff_storage = {}
        self._encoder_handoff_storage = {}
        self._outputs = None

    def _capture_bucket(
        self,
        bucket: int,
        decode_wrapper: ForwardStepRunner | None,
        observer: AbstractContextManager[None],
        *,
        num_warmup: int,
        archive: PrefillArchive | None,
    ) -> tuple[BreakableCapture, CapturedForward]:
        """Warm up and capture the breakable graph for ``bucket`` from the buffers.

        ``observer`` wraps the capture alone: the warmups above it are eager
        forwards, and what they keep is left to the utilization headroom.
        """
        options = {
            "pool": self._pool,
            "stream": decode_wrapper.stream if decode_wrapper is not None else None,
            "handoff_storage": self._handoff_storage,
            "memory_saver_adapter": self.memory_saver_adapter,
        }
        if archive is None:
            cap, warmup = BreakableCapture(**options), nullcontext()
        else:
            cap, warmup, variant = archive.begin(bucket, self._ctx.bs, **options)
        cap.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap.stream):
            spec = None
            for i in range(num_warmup):
                with warmup if i == num_warmup - 1 else nullcontext():
                    spec = _output_spec(CapturedForward(*self._run_inner(bucket)))
            self._reserve_outputs(spec)
        torch.cuda.synchronize()

        def record() -> CapturedForward:
            with cap:
                return self._land_output(CapturedForward(*self._run_inner(bucket)))

        if archive is None:
            with observer:
                output = record()
        else:
            tensors, step = archive.capture_or_restore(
                cap, warmup, variant, self._outputs, record, observer
            )
            output = CapturedForward(*tensors)
        if self._pool is None:
            self._pool = cap.pool  # share the pool across all subsequent buckets
        cap.replay()  # capture records kernels without executing; smoke-test replay
        if archive is not None:
            archive.complete(step)
        return cap, output

    def _capture_encoder(
        self,
        bucket: int,
        decode_wrapper: ForwardStepRunner | None,
        observer: AbstractContextManager[None],
    ) -> CapturedEncoder:
        """Warm up and capture the encoder stage for ``bucket`` from the buffers."""
        stream = decode_wrapper.stream if decode_wrapper is not None else None
        cap = BreakableCapture(
            pool=self._pool,
            stream=stream,
            handoff_storage=self._encoder_handoff_storage,
            run_segments_while_capturing=True,
            memory_saver_adapter=self.memory_saver_adapter,
        )
        cap.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap.stream):
            for _ in range(self.num_warmup):
                self._run_encoder(bucket)
        torch.cuda.synchronize()
        with observer:
            with cap:
                state = self._run_encoder(bucket)
            if isinstance(state, EncoderReplayState):
                state = state.encoder_replay_view()
        if self._pool is None:
            self._pool = cap.pool
        cap.replay()
        return CapturedEncoder(cap, state)

    def _capture_decoder(
        self,
        statics: NarrowedRowState,
        rearm,
        decode_wrapper: ForwardStepRunner | None,
        observer: AbstractContextManager[None],
    ) -> CapturedDecoder:
        """Warm up and capture the decoder stage over the static state ``statics``.

        ``rearm`` runs the narrowing stage into ``statics`` and is called before
        every decoder run here, as serving does before every decoder replay:
        the decoder consumes per-forward backend state its predecessor
        produces and later layers overwrite (V4.1's index selection chain).
        """
        stream = decode_wrapper.stream if decode_wrapper is not None else None
        cap = BreakableCapture(
            pool=self._pool,
            stream=stream,
            handoff_storage=self._handoff_storage,
            run_segments_while_capturing=True,
            memory_saver_adapter=self.memory_saver_adapter,
        )
        cap.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap.stream):
            spec = None
            for _ in range(self.num_warmup):
                rearm()
                spec = _output_spec(
                    CapturedForward(
                        *self._narrowing.decoder_forward(statics, self._ctx)
                    )
                )
            self._reserve_outputs(spec)
        torch.cuda.synchronize()
        rearm()
        with observer, cap:
            output = self._land_output(
                CapturedForward(*self._narrowing.decoder_forward(statics, self._ctx))
            )
        if self._pool is None:
            self._pool = cap.pool
        rearm()
        cap.replay()
        return CapturedDecoder(cap, statics, output)

    def _reserve_outputs(self, spec: list[OutputSpec] | None) -> None:
        """Allocate the shared output buffers once, before the first capture.

        Sized for the widest graph that lands an output (the decoder ladder of a
        narrowing model, the token ladder otherwise) from ``spec``'s trailing
        shapes and dtypes, so every capture's output fits a leading slice; a
        later capture whose outputs differ in count, width, dtype or device is
        an error. The last warmup's outputs were just freed, so the allocation
        reuses their blocks and adds nothing a capture's memory observer sees.
        """
        if spec is None:
            raise ValueError("prefill graph capture needs a warmup to size its outputs")
        if self._outputs is None:
            ladder = (
                self.capture_buckets
                if self._narrowing is None
                else self.decoder_buckets
            )
            with self.memory_saver_adapter.named_region("workspace"):
                self._outputs = [
                    torch.empty((max(ladder), *shape[1:]), dtype=dtype, device=device)
                    for shape, dtype, device in spec
                ]
        reserved = [(tuple(b.shape[1:]), b.dtype, b.device) for b in self._outputs]
        wanted = [(shape[1:], dtype, device) for shape, dtype, device in spec]
        if wanted != reserved:
            raise RuntimeError(
                f"prefill graph outputs differ across captures: {wanted} vs {reserved}"
            )

    def _land_output(self, output: CapturedForward) -> CapturedForward:
        """Copy a captured forward's output into the leading rows of the shared buffers.

        Called inside the capture, so every replay does the copy. One graph
        replays at a time and its output is consumed before the next replay, so
        one buffer set serves every capture; the pool block the forward wrote is
        released for later captures to reuse instead of pinned per graph.
        """
        tensors = [output.hidden_states, *(output.aux_hidden_states or ())]
        views = [
            buf[: t.shape[0]].copy_(t)
            for buf, t in zip(self._outputs, tensors, strict=True)
        ]
        aux = views[1:] if output.aux_hidden_states is not None else None
        return CapturedForward(views[0], aux)

    def _positions(self, rows: int) -> torch.Tensor:
        if self.config.model_is_mrope:
            return self.input_buffers.mrope_positions_buf[:, :rows]
        return self.input_buffers.positions_buf[:rows]

    def _encoder_inputs(self, ctx, ids, positions, embeds, kwargs):
        kwargs = {**kwargs, "input_embeds": embeds}
        prepare = getattr(self.text_model, "prepare_model_kwargs", None)
        return ids, positions, kwargs if prepare is None else prepare(ctx, ids, kwargs)

    def _inner_inputs(self, num_tokens: int):
        """The static-buffer inputs of a captured forward over ``num_tokens`` rows."""
        ib = self.input_buffers
        return self._encoder_inputs(
            self._ctx,
            ib.input_ids_buf[:num_tokens],
            self._positions(num_tokens),
            self._input_embeds_buf[:num_tokens],
            ib.ngram_model_kwargs(num_tokens),
        )

    def _run_encoder(self, num_tokens: int) -> NarrowedRowState:
        """The narrowing model's encoder stage over the static buffers (see
        :meth:`_run_inner` for the padding contract it inherits)."""
        input_ids, positions, model_kwargs = self._inner_inputs(num_tokens)
        return self._narrowing.encoder_forward(
            input_ids, positions, self._ctx, **model_kwargs
        )

    def _run_inner(self, num_tokens: int):
        """Run the inner model over the leading ``num_tokens`` of the static buffers.

        ``num_tokens`` is the padded bucket size; the padded tail [real:bucket] is
        already scrubbed to safe values (embeds=0, positions=0) by
        :meth:`_land_input_embeds` and ``InputBuffers.fill_input_buffers``;
        the backends' extend write spans cover only the real tokens, so
        padded rows never write KV. The embedding is NOT part of the
        graph: the inner model starts from the static input-embeds buffer, so a
        replay can take precomputed (e.g. merged multimodal) embeddings.
        """
        input_ids, positions, model_kwargs = self._inner_inputs(num_tokens)
        return self.inner_model(
            input_ids,
            positions,
            self._ctx,
            **model_kwargs,
        )

    def _land_input_embeds(self, embeds: torch.Tensor, bucket: int) -> None:
        """Copy ``embeds`` into the static buffer's leading rows, zero the tail.

        The zeroed padded tail keeps the graphed compute over garbage-free rows
        (RMSNorm of zeros is zeros; the tail is discarded by the output slice).
        """
        num_tokens = embeds.shape[0]
        self._input_embeds_buf[:num_tokens].copy_(embeds)
        if num_tokens < bucket:
            self._input_embeds_buf[num_tokens:bucket].zero_()

    def _dummy_group_tables(self, bs: int) -> dict[str, "torch.Tensor"]:
        """Build the capture batch's group tables: one row per fabricated
        request, one width per group, and disjoint parents across groups.

        A history group's width is ``ceil(physical_context_len / grain)``,
        whatever its retention. The physical extent is the quantity every
        backend sizes its own per-request tables from
        (``BaseAttnConfig.context_len`` is the model context plus
        ``spec_context_pad``), so a row sized from it covers any column a
        consumer can derive: rows travel in the group's raw scheduler grain,
        and kernel-page expansion happens at the one conversion point (the
        router's table stacks; V4's bespoke metadata build). The width is
        a property of the group's published
        spec, not of the kernel that reads it, which is why no per-backend
        knob is needed. A state group's row is its two slots: a null input
        checkpoint (the fabricated request starts from the zero state) and
        the live block.

        Deliberately NOT ``compute_max_logical_pages_for_capture``: that
        helper answers the decode question, where a row describes live cache
        history, so a sliding group is bounded by its window. Capture derives
        a write column per position of the extend it fabricates
        (``extend_out_cache_locs``, ``(prefix + new - 1) // grain``)
        with no window bound, so a window-sized row underflows.
        Trying the helper here made Inkling capture die with "extend write
        locations out of table bounds" -- its ``sliding_attention_0`` row was
        6 columns against the 63 the bucket needed.

        Blocks are distinct per row because a state group takes one live
        block per request; two rows sharing one clobber each other. Note the
        runtime check for that (``compute_state_block_indices``) is gated on
        ``TOKENSPEED_CACHE_DEBUG``, so a regression here would be silent --
        ``test_each_capture_row_gets_its_own_block`` is the guard.

        An empty dict (a pool publishing no groups: unit fixtures, warmup
        before binding) skips the cache-metadata kwargs downstream.
        """
        # ALL groups, state included: hybrid wrappers forward the dict to the
        # mamba child, which requires its state group; KV children keep only
        # the families they declared (_consumed_group_tables).
        out = {}
        extent = max(1, int(self.config.physical_context_len))
        # Built on the host: make_dummy_batch's only use of these is
        # ``.cpu().numpy()`` for the contract packer, so a device tensor here
        # would be allocated and copied straight back off per group per bucket.
        specs = self.token_to_kv_pool.arena.cache_group_specs
        if not specs:
            return out
        contract = self.token_to_kv_pool.arena.runtime_contract
        independent_groups = getattr(contract, "independent_group_ids", ())
        parent_offset = 0
        for spec in specs:
            packing = contract.virtual_packing[spec.group_id]
            if spec.group_id in independent_groups:
                # Independent Host groups own private page planes and do not
                # share LCM parents with other groups.
                first_block = torch.arange(1, bs + 1, dtype=torch.int32)
            else:
                # Groups share byte planes, so each must own separate physical parents.
                first_block = (
                    torch.arange(1, bs + 1, dtype=torch.int32) + parent_offset * packing
                )
                parent_offset += -(-bs // packing)
            if spec.attn_kind == "state":
                rows = torch.zeros((bs, STATE_TABLE_SLOTS), dtype=torch.int32)
                rows[:, STATE_LIVE_SLOT] = first_block
                out[str(spec.group_id)] = rows
                continue
            cols = -(-extent // int(spec.block_granularity))
            # Never the reserved block 0: attention runs eager inside the
            # break, so capture really does write KV, and block 0 must stay
            # zero for the padding and table holes that resolve into it.
            # The upper bound is the group's own block count, enforced by the
            # contract packer: block_tables_from_forward_op rejects anything
            # past group_page_counts[gid] - 1, and capture failure is fatal, so
            # a violation is a loud dead boot rather than a bad table. A caller
            # reaches it by asking for more requests than the bound arena has
            # blocks for, as the warm-up's prompt rounds would on a probe
            # arena, so such callers stay within max_dummy_requests. A bs above
            # max_bs dies earlier, on the request buffers make_dummy_batch
            # writes before it gets here.
            out[str(spec.group_id)] = first_block[:, None].expand(bs, cols).contiguous()
        return out

    def max_dummy_requests(self) -> int:
        """Most requests one dummy batch can hold: the request buffers' rows,
        or fewer when the bound arena has no block of its own for each of them
        in every group (:meth:`_dummy_group_tables`)."""
        requests = self.input_buffers.max_bs
        arena = self.token_to_kv_pool.arena
        if not arena.cache_group_specs:
            return requests
        contract = arena.runtime_contract
        packing = []
        for spec in arena.cache_group_specs:
            group_id = spec.group_id
            if group_id in contract.independent_group_ids:
                requests = min(requests, contract.virtual_block_counts[group_id] - 1)
            else:
                packing.append(contract.virtual_packing[group_id])
        while (
            sum(-(-requests // blocks) for blocks in packing) > contract.num_lcm_blocks
        ):
            requests -= 1
        return requests

    def make_dummy_batch(self, num_tokens: int, bs: int) -> ForwardContext:
        """Populate the static buffers + attention metadata for a dummy extend
        forward of ``num_tokens`` tokens over ``bs`` positive-length requests,
        and return its ForwardContext.

        The tokens are balanced across the requested count, with the longer
        requests first. No request may exceed the model context length: every
        per-request structure (page-table rows, DSA indexer tables) is sized
        for ``physical_context_len``, and a longer fabricated request indexes
        past them. The request count must also fit the input buffers. A real
        forward carries more than ``context_len`` tokens only as
        a multi-request batch, never as one sequence.

        The prefill analogue of decode's ``_init_capture_metadata``. KV writes
        go to the reserved dummy slot; per-group table widths come from
        :meth:`_dummy_group_tables`. Backends with extra cache groups
        (DeepSeek V4.1: SWA + compressor + indexer state) need every group
        table, or their extend metadata is incomplete.

        On a query-sharding engine (``config.query_shard_size > 1``) the
        dummy carries the shard plan a real extend of these rows would, so the
        one extend form the engine runs is what startup tunes on; the model
        then takes ``ctx.query_shard.local_row_ids`` of the span, as
        ``ModelExecutor._run_target_forward`` does. (Query sharding refuses
        the prefill graph, so this serves the autotune alone.)
        """
        return self._make_dummy_batch(num_tokens, bs, draft_attn_backend=None)

    def make_dummy_draft_batch(
        self, num_tokens: int, bs: int, draft_attn_backend: AttentionBackend
    ) -> ForwardContext:
        """:meth:`make_dummy_batch`, with the draft backend's metadata too.

        The drafter's prefill-graph capture runs the draft model over the
        dummy extend, so the draft backend gets the metadata a live extend's
        prep gives it (``prepare_draft_extend_metadata``), from the same
        dummy tables and lengths as the target's.

        Args:
            num_tokens: Tokens of the dummy extend.
            bs: Its requests.
            draft_attn_backend: The draft model's attention backend.

        Returns:
            The target's ForwardContext for the dummy extend.
        """
        if self.drafter is None:
            raise RuntimeError("a dummy draft batch needs the drafter")
        return self._make_dummy_batch(
            num_tokens, bs, draft_attn_backend=draft_attn_backend
        )

    def _make_dummy_batch(
        self,
        num_tokens: int,
        bs: int,
        *,
        draft_attn_backend: AttentionBackend | None,
    ) -> ForwardContext:
        ib = self.input_buffers
        # Logical context_len, deliberately NOT physical_context_len: the
        # fabricated positions run 0..max_req_tokens-1 and must stay inside
        # the rope tables; per-request structures are sized for the (larger)
        # physical extent, so this remains in bounds.
        max_req_tokens = max(1, int(self.config.context_len))
        if not (
            1 <= bs <= min(num_tokens, ib.seq_lens_buf.numel())
            and num_tokens <= bs * max_req_tokens
        ):
            raise ValueError(
                "prefill capture requests do not fit token/context capacity"
            )
        length, remainder = divmod(num_tokens, bs)
        seq_lens = [length + (row < remainder) for row in range(bs)]
        seq_lens_cpu = torch.tensor(seq_lens, dtype=ib.seq_lens_buf.dtype)
        with self.memory_saver_adapter.named_region("attention_state"):
            seq_lens_gpu = seq_lens_cpu.to(self.config.device)
            gather_ids = torch.cumsum(seq_lens_gpu.to(torch.int64), dim=0) - 1
        ib.input_ids_buf[:num_tokens].fill_(1)
        ib.positions_buf[:num_tokens].copy_(
            torch.cat([torch.arange(l, device=self.config.device) for l in seq_lens])
        )
        ib.req_pool_indices_buf[:bs].copy_(
            torch.arange(bs, dtype=ib.req_pool_indices_buf.dtype)
        )
        ib.seq_lens_buf[:bs].copy_(seq_lens_gpu)
        ib.extend_seq_lens_buf[:bs].copy_(seq_lens_gpu)
        ib.extend_seq_lens_cpu[:bs].copy_(seq_lens_cpu)
        ib.extend_prefix_lens_buf[:bs].zero_()
        ib.extend_prefix_lens_cpu[:bs].zero_()
        ib.extend_replay_lens_cpu[:bs].zero_()
        ib.extend_prompt_lens_cpu[:bs].copy_(seq_lens_cpu)
        ib.input_lengths_buf[:bs].copy_(seq_lens_gpu)
        ib.mark_tails_dirty(num_tokens=num_tokens, bs=bs)
        ib.prepare_request_token_history_inputs(
            batch_size=bs, num_extends=bs, decode_width=1
        )

        query_shard = None
        if self.config.query_shard_size > 1:
            with self.memory_saver_adapter.named_region("attention_state"):
                query_shard = QueryShardPlan.from_forward(
                    total_tokens=num_tokens,
                    input_lengths=seq_lens,
                    size=self.config.query_shard_size,
                    rank=self.config.query_shard_rank,
                    device=self.config.device,
                )
        ctx = ForwardContext(
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            bs=bs,
            num_extends=bs,
            output_layout=ForwardOutputLayout(bs, bs, 0, 1),
            input_num_tokens=num_tokens,
            forward_mode=ForwardMode.EXTEND,
            is_prefill_graph_dummy=True,
            capture_hidden_mode=(
                CaptureHiddenMode.FULL
                if self.drafter is not None
                else CaptureHiddenMode.NULL
            ),
            gather_ids=gather_ids,
            query_shard=query_shard,
        )
        if self.dp_size > 1:
            ctx.global_num_tokens = [num_tokens] * self.config.world_size
            ctx.global_bs = [bs] * self.config.world_size
            ctx.global_num_decodes = [0] * self.config.world_size
        # Every backend gets the same kwargs; V4 reads num_tokens/positions
        # for its packed rows, the others absorb them via **kwargs.
        extra_metadata_kwargs: dict = {
            "num_tokens": num_tokens,
            "positions": ib.positions_buf[:num_tokens],
        }
        group_tables = self._dummy_group_tables(bs)
        if group_tables:
            # Route the dummy tables through the same bridge packer live
            # batches use: one packed device storage, contract order and
            # bounds validated (the router's packed unpack and V4's
            # packed-storage checks both key on that layout). These tables
            # are built here, not by the scheduler, so their page IDs are
            # always scanned; capture runs once, at startup.
            arrays = {
                group_id: table.cpu().numpy()
                for group_id, table in group_tables.items()
            }
            # A span covering the whole row is exact for any table.
            spans = {
                group_id: np.tile(
                    np.array([0, array.shape[1]], dtype=np.int32),
                    (array.shape[0], 1),
                )
                for group_id, array in arrays.items()
            }
            dummy_forward_op = SimpleNamespace(
                block_table_windows=lambda: {
                    key: (array, array.shape[1]) for key, array in arrays.items()
                },
                block_table_spans=lambda: spans,
            )
            cache_metadata = build_managed_cache_metadata(
                dummy_forward_op,
                memory_saver_adapter=self.memory_saver_adapter,
                device=self.config.device,
                contract=self.token_to_kv_pool.arena.runtime_contract,
                num_requests=bs,
                validate_page_ids=True,
                host_tables=True,
                compact_group_ids=frozenset(),
            )
            group_tables = dict(
                cache_metadata.tables(active_forward_op=dummy_forward_op)
            )
            extra_metadata_kwargs["block_tables"] = group_tables
            extra_metadata_kwargs["block_tables_cpu"] = dict(
                cache_metadata.tables_cpu(active_forward_op=dummy_forward_op)
            )
        extend_kwargs = dict(
            extend_seq_lens=ib.extend_seq_lens_buf[:bs],
            extend_seq_lens_cpu=ib.extend_seq_lens_cpu[:bs],
            extend_prefix_lens=ib.extend_prefix_lens_buf[:bs],
            extend_prefix_lens_cpu=ib.extend_prefix_lens_cpu[:bs],
            extend_replay_lens_cpu=ib.extend_replay_lens_cpu[:bs],
            extend_prompt_lens_cpu=ib.extend_prompt_lens_cpu[:bs],
            extend_with_prefix=False,
            query_shard=query_shard,
            **extra_metadata_kwargs,
        )
        with self.memory_saver_adapter.named_region("attention_state"):
            self.attn_backend.init_forward_metadata(
                bs=bs,
                num_extends=bs,
                req_pool_indices=ib.req_pool_indices_buf[:bs],
                seq_lens=ib.seq_lens_buf[:bs],
                forward_mode=ForwardMode.EXTEND,
                **extend_kwargs,
            )
            if draft_attn_backend is not None:
                prepare_draft_extend_metadata(
                    draft_attn_backend,
                    self.drafter,
                    padded_bs=bs,
                    num_extends=bs,
                    req_pool_indices=ib.req_pool_indices_buf[:bs],
                    seq_lens=ib.seq_lens_buf[:bs],
                    forward_mode=ForwardMode.EXTEND,
                    **extend_kwargs,
                )
        return ctx

    # ------------------------------------------------------------------
    # Replay dispatch
    # ------------------------------------------------------------------

    @contextmanager
    def _stage_rows(self, live_rows: int, bucket: int):
        """Limit expert dispatch and load recording to this stage's live rows."""
        counts = self._dp_stage_live_counts
        if not 0 <= live_rows <= bucket or bucket <= 0:
            raise ValueError("Stage live rows exceed its graph bucket")
        # The default (1, 1) already routes every row of an exact fit.
        if counts is None or live_rows == bucket:
            yield
            return
        try:
            counts[0].fill_(live_rows)
            counts[1].fill_(bucket)
            with (
                self._expert_load_rows.local_replay(bucket, live_rows)
                if self._expert_load_rows is not None
                else nullcontext()
            ):
                yield
        finally:
            # Eager narrowing and subsequent forwards must route all their rows.
            counts.fill_(1)

    def replay(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        multimodal_context=None,
        *,
        buckets: tuple[int | None, int | None],
        model_kwargs: dict | None = None,
    ):
        """Replay the buckets returned by :meth:`select_buckets` for this forward.

        The embedding runs eagerly here, outside the graph: a plain text
        prefill calls the decoder-input lookup into the static buffer; a
        multimodal prefill builds the merged text+vision embeddings via the
        model's ``multimodal_input_embeds`` seam (vision encoder included)
        instead. An inner model with ``compute_input_embeddings`` computes its
        embeddings from the live context and request-token history here too.
        The captured encoder reads the static embedding buffer. The eager
        encoder uses live embeddings. Both read positions from InputBuffers.
        """
        bucket, decoder_bucket = buckets
        if bucket is not None:
            self._log_engaged_once(bucket, ctx, multimodal_context is not None)
        num_tokens = ctx.input_num_tokens
        if model_kwargs is None:
            model_kwargs = (
                self.input_buffers.ngram_model_kwargs(num_tokens)
                if bucket is None
                else {}
            )
        input_embeds = model_kwargs.get("input_embeds")
        if input_embeds is None:
            input_embeds = model_kwargs.get("inputs_embeds")
        if input_embeds is None and multimodal_context is not None:
            input_embeds = self._multimodal_input_embeds(
                input_ids, ctx, multimodal_context
            )
        if input_embeds is None:
            input_embeds = self._compute_input_embeddings(
                input_ids,
                ctx,
                request_token_history=model_kwargs.get("request_token_history"),
            )
        eager_inputs = None
        if bucket is None:
            # An over-ladder encoder uses the executor's live inputs directly.
            # Its real span can exceed the graph's static embedding allocation.
            eager_inputs = self._encoder_inputs(
                ctx,
                input_ids,
                self._positions(num_tokens),
                input_embeds,
                model_kwargs,
            )
        else:
            self._land_input_embeds(input_embeds, bucket)
        # Re-pad tail rows: they hold the previous forward's residue, which captured kernels consume.
        if bucket is not None and num_tokens < bucket:
            ib = self.input_buffers
            ib.input_ids_buf[num_tokens:bucket].fill_(1)
            if self.config.model_is_mrope:
                ib.mrope_positions_buf[:, num_tokens:bucket].zero_()
            else:
                ib.positions_buf[num_tokens:bucket].zero_()
        # The live rows of every rank, read before _padded_to pins the
        # bucket onto ctx.
        live_global_num_tokens = (
            ctx.global_num_tokens
            if ctx.global_num_tokens is not None
            else [num_tokens] * self.config.world_size
        )
        # A captured segment waits for the Host loads of the layers it
        # touches on the tracker the capture noted them on
        # (BreakableCapture.wait_before_segment). The capture notes only the
        # accesses made through an accessor that waits, so these waits stand
        # in for the whole load only on a pool that declares that every access
        # a replay makes waits (layer_accesses_wait_for_load), and only for
        # graphs captured against its current tracker: graphs captured
        # against another tracker, or none, noted no wait on this one. Every
        # other replay waits for this pool's whole Host load (its tracker's
        # last layer event, which the load stream records after every earlier
        # layer's copy for this pool) before its first segment and skips the
        # segment waits its capture noted, which that wait covers: they are
        # on this pool's tracker, as a target forward's captured segments
        # touch no other view's cache.
        tracker = self.token_to_kv_pool.layerwise_load_tracker
        whole_load_waited = tracker is not None and not (
            self.token_to_kv_pool.layer_accesses_wait_for_load
            and tracker is self._captured_load_tracker
        )
        if whole_load_waited:
            tracker.wait_for_all_layers()
        if self._narrowing is not None:
            hidden_states, aux_hidden_states = self._replay_narrowed(
                bucket,
                ctx,
                num_tokens,
                decoder_bucket=decoder_bucket,
                noted_waits_done=whole_load_waited,
                eager_inputs=eager_inputs,
            )
        else:
            cap, output = self._captures[bucket, None]
            route = "ordinary"
            if self.dp_size == 1 and self.attn_backend.step_counter is None:
                capture_bs = self._merged_capture_bs(bucket, ctx)
                ready = self.attn_backend.prepare_prefill_metadata(
                    bucket,
                    capture_bs if capture_bs is not None else ctx.bs,
                    ctx.forward_mode,
                    capture=False,
                )
                if ready and capture_bs is not None:
                    cap, output = self._captures[bucket, capture_bs]
                    route = f"inline@{capture_bs:d}"
            self._count_route(route)
            with self._padded_to(ctx, bucket):
                if self._expert_load_rows is not None:
                    self._expert_load_rows.mark_padded(
                        padded_global_num_tokens=[bucket] * self.config.world_size,
                        live_global_num_tokens=live_global_num_tokens,
                    )
                cap.replay(valid_rows=num_tokens, noted_waits_done=whole_load_waited)
                if self._expert_load_rows is not None:
                    self._expert_load_rows.clear()
            hidden_states, aux_hidden_states = output.sliced(num_tokens)
        # The eager logits tail of BaseCausalLM.forward, on the replayed hidden states.
        logits_metadata = LogitsMetadata.from_forward_context(ctx)
        return self.text_model.logits_processor(
            input_ids,
            hidden_states,
            self.text_model.lm_head,
            logits_metadata,
            aux_hidden_states,
        )

    def eager_padded_rows(
        self,
        ctx: ForwardContext,
        multimodal_context,
        model_kwargs: Mapping[str, object],
    ) -> int | None:
        """Rows an eager pure extend runs padded to, or None to run it unpadded.

        The fewest rows the inner model's fast paths take whole
        (RowTiledPrefillModel), within its row cap, while the filler stays
        within the share a bucket replay pads at most
        (``1 / PREFILL_BUCKET_STEP_DIVISOR``).
        """
        if self._eager_row_tile is None:
            return None
        rows = ctx.input_num_tokens
        padded_rows = self._eager_row_tile.padded_rows(rows)
        if (
            padded_rows == rows
            or padded_rows > self._eager_row_tile.max_rows
            or (padded_rows - rows) * PREFILL_BUCKET_STEP_DIVISOR > padded_rows
            or ctx.num_extends != ctx.bs
            or ctx.query_shard is not None
            or ctx.draft_narrowing is not None
            or multimodal_context is not None
            or model_kwargs
        ):
            return None
        return padded_rows

    def run_eager_padded(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        padded_rows: int,
    ):
        """Run an eager extend over ``padded_rows`` rows, padded as a bucket replay is.

        The filler rows get what a replay's scrubbed tail holds: zero
        embeddings, input id 1 and position 0. Breaks narrow to the real rows
        and land their outputs back at ``padded_rows`` with a zero tail
        (:func:`eager_padded_forward`), so the filler stays zero through every
        layer and writes no cache, and the logits tail sees the real rows only.
        """
        rows = ctx.input_num_tokens
        tail = padded_rows - rows
        input_embeds = self._compute_input_embeddings(
            input_ids, ctx, request_token_history=None
        )
        ids, padded_positions, model_kwargs = self._encoder_inputs(
            ctx,
            torch.cat((input_ids, input_ids.new_ones(tail))),
            torch.cat((positions, positions.new_zeros(tail))),
            torch.cat(
                (input_embeds, input_embeds.new_zeros(tail, input_embeds.shape[1]))
            ),
            {},
        )
        self.attn_backend.prepare_prefill_metadata(
            padded_rows, ctx.bs, ctx.forward_mode, capture=False
        )
        with self._padded_to(ctx, padded_rows), eager_padded_forward(rows, padded_rows):
            if self._expert_load_rows is not None:
                self._expert_load_rows.mark_padded(
                    padded_global_num_tokens=[padded_rows] * self.config.world_size,
                    live_global_num_tokens=[rows] * self.config.world_size,
                )
            hidden_states, aux_hidden_states = self.inner_model(
                ids, padded_positions, ctx, **model_kwargs
            )
            if self._expert_load_rows is not None:
                self._expert_load_rows.clear()
        if aux_hidden_states is not None:
            aux_hidden_states = [hidden[:rows] for hidden in aux_hidden_states]
        return self.text_model.logits_processor(
            input_ids,
            hidden_states[:rows],
            self.text_model.lm_head,
            LogitsMetadata.from_forward_context(ctx),
            aux_hidden_states,
        )

    def _count_route(self, route: str) -> None:
        """Count a replay of ``route``; global rank 0 logs the route mix every
        ``PREFILL_ROUTE_LOG_INTERVAL`` replays, so a run shows how many
        forwards took the inline variants rather than the ordinary graph.

        Every rank also logs the first replay of each route: a run of fewer
        replays than the interval, such as an accuracy smoke, then still
        shows which routes its replays took, the inline variants an
        aggregated launch is meant to reach included."""
        counts = self._route_counts
        if route not in counts:
            logger.info(f"prefill graph route first replayed: {route!s}")
        counts[route] = counts.get(route, 0) + 1
        if (
            sum(counts.values()) % PREFILL_ROUTE_LOG_INTERVAL == 0
            and self.config.global_rank == 0
        ):
            logger.info(f"prefill graph routes: {dict(sorted(counts.items()))!s}")

    def _replay_narrowed(
        self,
        bucket: int | None,
        ctx: ForwardContext,
        num_tokens: int,
        *,
        noted_waits_done: bool,
        decoder_bucket: int | None,
        eager_inputs: tuple[torch.Tensor, torch.Tensor, dict] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Encoder replay, eager narrowing, decoder replay (or eager decoder).

        Each graphed stage pins its own bucket on the ambient context. The two
        stages can independently fall back to eager execution. The narrowing
        stage consumes the encoder output and the live attention metadata. The
        decoder graph replays with the narrowed row count as its valid rows,
        so its breaks scrub the static state's padded tail; a row count above
        the largest decoder bucket runs the decoder stage eager.
        """
        model = self._narrowing
        encoder = self._encoders[bucket] if bucket is not None else None
        if (
            encoder is not None
            and self.dp_size == 1
            and self.attn_backend.step_counter is None
        ):
            self.attn_backend.prepare_prefill_metadata(
                bucket, ctx.bs, ctx.forward_mode, capture=False
            )
        rows = model.decoder_rows(ctx)
        if decoder_bucket is not None and rows > decoder_bucket:
            raise ValueError("Local decoder rows exceed the selected bucket")
        route = "decoder graph" if decoder_bucket is not None else "decoder eager"
        if encoder is None:
            route += " with eager encoder"
        if route not in self._engaged_logged:
            self._engaged_logged.add(route)
            logger.info(
                f"prefill breakable graph {route!s} ENGAGED: bucket={bucket!s} "
                f"rows={rows:d} decoder_bucket={decoder_bucket!s}"
            )
        ambient = (
            self._padded_to(ctx, bucket) if bucket is not None else active_forward(ctx)
        )
        with self.attn_backend.prefill_graph_scope(), ambient:
            if encoder is not None:
                with self._stage_rows(num_tokens, bucket):
                    encoder.capture.replay(
                        valid_rows=num_tokens, noted_waits_done=noted_waits_done
                    )
                encoded = encoder.state
            else:
                assert eager_inputs is not None
                ids, positions, kwargs = eager_inputs
                encoded = model.encoder_forward(ids, positions, ctx, **kwargs)
            narrowed = model.narrowing_forward(encoded, ctx)
            if narrowed.rows != rows:
                raise RuntimeError(
                    f"prefill narrowing yielded {narrowed.rows} rows; the model "
                    f"reported {rows} for this forward"
                )
            if decoder_bucket is None:
                hidden, captured = model.decoder_forward(narrowed, ctx)
            else:
                decoder = self._decoders[decoder_bucket]
                narrowed.land_into(decoder.statics)
                with self._padded_to(ctx, decoder_bucket), self._stage_rows(
                    rows, decoder_bucket
                ):
                    decoder.capture.replay(
                        valid_rows=rows, noted_waits_done=noted_waits_done
                    )
                hidden, captured = decoder.output.sliced(rows)
        return model.finish_forward(hidden, list(captured), ctx)

    def _merged_capture_bs(self, bucket: int, ctx: ForwardContext) -> int | None:
        """Smallest captured request capacity that fits the live forward.

        Request padding belongs to recurrent execution metadata. The live
        context, attention breaks, logits and scheduler see the real count.
        """
        if (
            self.dp_size != 1
            or self.attn_backend.step_counter is not None
            or not ctx.forward_mode.is_extend()
        ):
            return None
        tokens_per_unused_slot = int(
            not self.attn_backend.prefill_graph_allows_empty_slots
        )
        return min(
            (
                bs
                for tokens, bs in self._captures
                if tokens == bucket
                and bs is not None
                and bs >= ctx.bs
                and ctx.input_num_tokens + (bs - ctx.bs) * tokens_per_unused_slot
                <= bucket
            ),
            default=None,
        )

    def select_buckets(
        self, ctx: ForwardContext, multimodal_context=None
    ) -> tuple[int | None, int | None] | None:
        """Select the captured encoder (or ordinary) and decoder buckets once.

        None selects an eager forward. A missing stage in a returned pair
        runs eagerly. In a staged DP round every rank, including idle peers,
        must enter selection before the target forward.
        For compatible pure extend batches, replay can select an inline
        recurrent variant after bucket selection.
        """
        if self.disable:
            return None
        supports_inputs = (
            multimodal_context is None or self._multimodal_input_embeds is not None
        )
        if self.dp_size > 1 and self._narrowing is not None:
            return self._select_dp_stage_buckets(
                ctx, supports_inputs and multimodal_context is None
            )
        if (
            not supports_inputs
            or ctx.num_extends <= 0
            or ctx.forward_mode is None
            or not (ctx.forward_mode.is_extend() or ctx.forward_mode.is_mixed())
            or ctx.draft_narrowing is not None
            or ctx.capture_hidden_mode != self._captured_hidden_mode
        ):
            return None
        if self._narrowing is not None:
            if ctx.query_shard is not None:
                return None
            rows = self._narrowing.decoder_rows(ctx) if self._decoders else 0
            # A local zero-row decoder stays eager. Under DP a zero-row
            # participant must still join its peers' decoder collectives.
            return self._stage_buckets(ctx.input_num_tokens, rows or None)
        bucket = self._select_bucket(ctx)
        if bucket is None or (bucket, None) not in self._captures:
            return None
        if self.attn_backend.prefill_graph_allows_empty_slots:
            return bucket, None
        # A full token bucket may have no room for padded native scan slots.
        # Reuse the next existing token bucket; never capture while serving.
        for candidate in sorted(
            {
                tokens
                for tokens, bs in self._captures
                if bs is not None and tokens >= bucket
            }
        ):
            if self._merged_capture_bs(candidate, ctx) is not None:
                return candidate, None
        return bucket, None

    def _stage_buckets(
        self, encoder_rows: int, decoder_rows: int | None
    ) -> tuple[int | None, int | None] | None:
        encoder = _covering_bucket(self._encoders, encoder_rows)
        decoder = (
            None
            if decoder_rows is None
            else _covering_bucket(self._decoders, decoder_rows)
        )
        return None if encoder is None and decoder is None else (encoder, decoder)

    def _select_dp_stage_buckets(
        self, ctx: ForwardContext, supports_inputs: bool
    ) -> tuple[int | None, int | None] | None:
        if (
            self._dp_stage_group is None
            or ctx.global_num_tokens is None
            or ctx.all_decode_or_idle
        ):
            return None
        # A local veto must reach every peer. Idle peers have no fresh
        # attention view yet and contribute zero to the same host MAX.
        eligible = (
            supports_inputs
            and ctx.forward_mode is not None
            and ctx.global_bs is not None
            and ctx.global_num_decodes is not None
            and ctx.draft_narrowing is None
            and ctx.query_shard is None
            and (ctx.bs == 0 or ctx.capture_hidden_mode == self._captured_hidden_mode)
        )
        rows = self._narrowing.decoder_rows(ctx) if eligible and ctx.bs else 0
        vote = torch.tensor([not eligible, rows], dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MAX, group=self._dp_stage_group
        )
        veto, max_rows = vote.tolist()
        if veto:
            return None
        # As without DP, a decoder that is empty on every rank stays eager.
        buckets = self._stage_buckets(max(ctx.global_num_tokens), max_rows or None)
        if buckets is not None and ctx.bs == 0:
            ctx.capture_hidden_mode = self._captured_hidden_mode
        return buckets

    def _select_bucket(self, ctx: ForwardContext) -> int | None:
        """The padded bucket for this forward, or ``None`` to run eager.

        Under data parallelism the MoE expert-parallel all-to-all is a collective
        across ALL ranks, sized from a replicated per-rank token list. The captured
        graph bakes a uniform ``[bucket]*world_size`` layout, so every rank must
        replay the SAME bucket or the collective desyncs (NCCL deadlock). Decide
        purely from replicated global state -- the all-extend flag and the global
        max token count -- so all ranks reach the identical decision/bucket with no
        extra sync (mirrors the decode graph). Idle ranks run a DECODE forward, so
        ``all_extend`` is False whenever any rank is idle and the graph stays off
        (e.g. warmup), correctly falling back to eager.
        """
        if self.dp_size <= 1 or ctx.global_num_tokens is None:
            return self._padded_bucket(ctx.input_num_tokens)
        if not ctx.all_extend:
            return None
        return self._padded_bucket(max(ctx.global_num_tokens))

    def _padded_bucket(self, num_tokens: int) -> int | None:
        """Smallest bucket >= ``num_tokens``, or ``None`` if over the largest.

        ``--disable-cuda-graph-padding`` deliberately does NOT apply here: the
        bucket ladder IS the padding scheme (real token counts almost never
        equal a bucket, so honoring the flag reduced the prefill graph to
        exact matches -- effectively off for ragged traffic). The flag keeps
        its decode-wrapper meaning, where padding trades wasted compute.
        """
        idx = bisect.bisect_left(self.capture_buckets, num_tokens)
        if idx == len(self.capture_buckets):
            return None
        return self.capture_buckets[idx]

    @contextmanager
    def _padded_to(self, ctx: ForwardContext, bucket: int):
        """Publish ``ctx`` as the ambient live context, pinned to the padded bucket.

        The graph replays over ``bucket`` tokens. Ordinary attention breaks read
        live metadata, then clear padding in their output handoffs. Inline KDA
        reads refreshed fixed-address capacity metadata and clears output padding
        inside the graph. Pin
        ``input_num_tokens`` to the bucket and, under DP, ``global_num_tokens`` /
        ``global_bs`` to the captured uniform layout so any live read during the
        break matches the baked EP shapes. The break reads ``forward_mode`` / ``bs``
        / ``num_extends`` LIVE off this same (ambient) ctx -- which we do NOT pin --
        so models split prefill vs decode and dispatch the per-mode backend
        correctly with no side channel.
        """
        saved = (ctx.input_num_tokens, ctx.global_num_tokens, ctx.global_bs)
        ctx.input_num_tokens = bucket
        if self.dp_size > 1 and ctx.global_num_tokens is not None:
            ctx.global_num_tokens = [bucket] * self.config.world_size
            ctx.global_bs = [1] * self.config.world_size
        try:
            with active_forward(ctx):
                yield
        finally:
            ctx.input_num_tokens, ctx.global_num_tokens, ctx.global_bs = saved

    def _log_engaged_once(
        self, bucket: int, ctx: ForwardContext, is_multimodal: bool
    ) -> None:
        kind = "multimodal" if is_multimodal else "text"
        if kind in self._engaged_logged:
            return
        self._engaged_logged.add(kind)
        logger.info(
            # The replay mode actually taken (mirrors _select_bucket), a DP-debug anchor.
            f"prefill breakable graph ENGAGED ({kind!s}): bucket={bucket:d} dp="
            f"{self.dp_size > 1 and ctx.global_num_tokens is not None!s} mode="
            f"{ctx.forward_mode!s} "
            "(mixed prefill+decode batches supported)",
        )


def _agree_on_prefill_values(
    prefill_graph: PrefillGraph,
    server_args: ServerArgs,
    prefill_archive: GraphArchive | None,
    **values: int,
) -> None:
    if server_args.mapping.world_size == 1:
        return
    group = pg_manager.get_process_group("gloo", server_args.mapping.world_group)
    # Reload and rollback recapture without the startup archive. Compare both
    # counts before any rank can enter a different number of collectives.
    values["reload_warmups_per_variant"] = (
        prefill_graph.full_capture_warmups
        if prefill_archive is not None and server_args.allow_reload_forward
        else 0
    )
    values["archive_save"] = int(
        prefill_archive is not None and not prefill_archive.loading
    )
    values["archive_load"] = int(
        prefill_archive is not None and prefill_archive.loading
    )
    low = torch.tensor(list(values.values()), dtype=torch.int64, device="cpu")
    high = low.clone()
    torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX, group=group)
    if not torch.equal(low, high):
        raise RuntimeError(
            f"prefill graph plan differs across ranks: ({', '.join(values)}) ranges "
            f"from {low.tolist()} to {high.tolist()}. Check launch arguments and "
            "TOKENSPEED_PREFILL_GRAPH_SINGLE_WARMUP, TOKENSPEED_PREFILL_GRAPH_SAVE "
            "and TOKENSPEED_PREFILL_GRAPH_LOAD on every rank."
        )


def check_rank_uniform_prefill_warmups(
    prefill_graph: PrefillGraph,
    server_args: ServerArgs,
    prefill_archive: GraphArchive | None = None,
) -> None:
    """Compare full-capture warmups even on ranks with prefill graphs disabled."""
    _agree_on_prefill_values(
        prefill_graph,
        server_args,
        prefill_archive,
        warmups_per_variant=prefill_graph.capture_warmups(
            entries=None, prefill_archive=prefill_archive
        ),
    )


def check_rank_uniform_prefill_plan(
    prefill_graph: PrefillGraph,
    server_args: ServerArgs,
    prefill_archive: GraphArchive | None = None,
) -> None:
    """Fail the boot unless every rank captures the same prefill graphs.

    Captured segments and the eager breaks between them run collectives (a DSA
    break's KVP exchanges among them), so a rank running eager where its peers
    replay hangs them. Over the world Gloo group, ranks compare whether
    prefill graphs are enabled, the plan size, the full-capture warmup count
    per variant and the NCCL graph mixing setting. They also compare a digest
    of the plan and ``--deepseek-v4-indexer-prefill-max-logits-mb``, which
    determines how many KVP index exchanges a forward makes.

    With prefill graphs enabled, ``NCCL_GRAPH_MIXING_SUPPORT=0`` is rejected
    because eager breaks and captured segments share NCCL communicators.

    Args:
        prefill_graph: This rank's prefill graph owner, before capture.
        server_args: The launch supplies the world size and group.
        prefill_archive: The archive selected at startup, if configured.

    Raises:
        RuntimeError: The ranks' plans differ, or graph mixing is off.
    """
    enabled = not prefill_graph.disable
    plan = prefill_graph.capture_plan
    max_logits_mb = server_args.deepseek_v4_indexer_prefill_max_logits_mb
    num_warmup = prefill_graph.capture_warmups(
        entries=None, prefill_archive=prefill_archive
    )
    key = repr((sorted(plan.items()), max_logits_mb)).encode()
    digest = zlib.crc32(key) & 0x7FFFFFFF
    mixing_off = os.environ.get("NCCL_GRAPH_MIXING_SUPPORT", "1") == "0"
    entries = sum(len(graphs) for graphs in plan.values())
    logger.info(
        f"prefill graph plan: enabled={enabled!s} entries={entries:d} "
        f"digest={digest:08x} indexer_prefill_max_logits_mb={max_logits_mb:d} "
        f"warmups_per_variant={num_warmup:d}"
    )
    _agree_on_prefill_values(
        prefill_graph,
        server_args,
        prefill_archive,
        enabled=int(enabled),
        entries=entries,
        digest=digest,
        mixing_off=int(mixing_off),
        warmups_per_variant=num_warmup,
    )
    if enabled and mixing_off:
        raise RuntimeError(
            "prefill graphs interleave captured and eager NCCL collectives; "
            "unset NCCL_GRAPH_MIXING_SUPPORT=0"
        )
