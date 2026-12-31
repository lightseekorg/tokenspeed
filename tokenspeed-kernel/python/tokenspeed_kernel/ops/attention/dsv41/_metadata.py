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

"""Invocation-owned index geometry, never persistent request or KV state."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from tokenspeed_kernel.platform import current_platform

# Packed index keys and scales per dense prefill gather on Blackwell.
INDEX_HISTORY_BYTES = (
    int(os.environ.get("TOKENSPEED_PREFILL_INDEX_HISTORY_MB", "1024")) << 20
)
if INDEX_HISTORY_BYTES <= 0:
    raise ValueError("TOKENSPEED_PREFILL_INDEX_HISTORY_MB must be a positive integer")

# One prefill [query rows, history columns] BF16 logits tile stays within
# this many bytes. Lowering it trades reserved memory for more tiles.
# Every logits producer and consumer addresses rows in 64 bits, so rows *
# columns may exceed 2**31.
INDEX_LOGIT_BYTES = (
    int(os.environ.get("TOKENSPEED_PREFILL_INDEX_LOGITS_MB", "10240")) << 20
)


def index_logit_rows(columns: int, *, budget_bytes: int | None = None) -> int:
    """Rows per BF16 logits tile, using the prefill budget unless supplied."""
    budget = INDEX_LOGIT_BYTES if budget_bytes is None else budget_bytes
    return max(1, budget // (max(1, columns) * 2))


# Tiled scorers (AMD Gluon) bound each FP32 [query rows, columns] logits tile
# by this many bytes; one tile is live per call. TOKENSPEED_PREFILL_INDEX_LOGITS_MB
# sets it when given. The unset default scores a capacity-wide 1M-token
# ratio-2 decode batch (2 MiB per row) in 255-row tiles: 32 requests verifying
# six tokens each stay whole.
TILED_INDEX_LOGIT_BYTES = (
    int(os.environ.get("TOKENSPEED_PREFILL_INDEX_LOGITS_MB", "512")) << 20
)


def tiled_index_logit_rows(columns: int, budget: int | None = None) -> int:
    """Most query rows of one tiled scorer's [rows, columns] FP32 logits tile.

    ``budget`` defaults to TILED_INDEX_LOGIT_BYTES. The scorers address a tile
    row as int32 row * columns, so a tile also stays below 2**31 elements.
    """
    columns = max(1, columns)
    budget = TILED_INDEX_LOGIT_BYTES if budget is None else budget
    return max(1, min(budget // (columns * 4), (2**31 - 1) // columns))


def tiled_index_logit_bytes(rows: int, columns: int) -> int:
    """Peak scratch of one tiled index_topk call over [rows, columns] logits.

    One FP32 logits tile plus its FP32 8-row block maxima.
    """
    tile = min(max(0, rows), tiled_index_logit_rows(columns)) * max(1, columns) * 4
    return tile + tile // 8


class IndexGeometry:
    def __init__(self, tensors):
        self.tensors = tensors
        self.stream = None
        self.ready = None
        if tensors[0].is_cuda:
            self.stream = torch.cuda.current_stream(tensors[0].device)
            self.ready = torch.cuda.Event()
            self.ready.record(self.stream)

    def acquire(self):
        if self.stream is not None:
            stream = torch.cuda.current_stream(self.tensors[0].device)
            if stream != self.stream:
                stream.wait_event(self.ready)
                for tensor in self.tensors:
                    if tensor is not None:
                        tensor.record_stream(stream)
        return self.tensors


class IndexMetadata:
    def __init__(
        self,
        table,
        lengths,
        request_indices,
        history_rows,
        immutable_index_k,
        visible_total=None,
        *,
        replicated_kv: bool,
    ):
        if request_indices is not None and (
            request_indices.shape != lengths.shape
            or request_indices.dtype not in (torch.int32, torch.int64)
            or request_indices.device != table.device
            or not request_indices.is_contiguous()
            or request_indices.numel() >= 2**31
        ):
            raise ValueError(
                "request_indices must be contiguous int32 or int64 [queries] "
                "on the table device, with fewer than 2**31 rows"
            )
        # Ascend narrows IDs while writing the native schedule in
        # _prepare_paged_mqa_inputs. Other scorers share the int32 vector.
        if (
            request_indices is not None
            and request_indices.dtype == torch.int64
            and not (table.device.type == "npu" and current_platform().is_ascend_950)
        ):
            request_indices = request_indices.to(torch.int32)
        self.source = IndexGeometry((table, lengths, request_indices))
        self.immutable_index_keys: dict[int, torch.Tensor] = {}
        if immutable_index_k is not None:
            self.bind_immutable_index_k(immutable_index_k)
        # Query rows per run that shares one request history, in table order.
        # None means every row may address its own history (decode/verify).
        self.history_rows = history_rows
        # Whether KV pages are replicated on this rank (False for sharded KVP
        # or unspecified callers, which keep consistent DeepSelect tie breaks).
        self.replicated_kv = bool(replicated_kv)
        # A host bound on the rows' summed visible counts (see new_index_metadata).
        self.visible_total = visible_total
        self.paged = {}
        self.sparse = {}
        self.dense = {}
        self.validated_candidates = {}

    def bind_immutable_index_k(self, cache: torch.Tensor) -> None:
        """Keep this owner’s cache alive for sparse-key reuse in this forward."""
        self.immutable_index_keys[id(cache)] = cache

    def validate(self, table, lengths):
        if self.source.tensors[0] is not table or self.source.tensors[1] is not lengths:
            raise ValueError("index metadata belongs to different table/length tensors")
        self.source.acquire()


class DeferredCandidateExtraction:
    """Collector for candidate-block extraction deferred off the row path.

    A candidate-source decode layer needs only its own row selections before
    core attention runs; candidate blocks are consumed by later Reindex layers.
    Collecting candidate extraction tasks here lets the caller release the main
    stream once row picks and slots are ready and run block extraction on the
    auxiliary stream immediately afterward.
    """

    def __init__(self) -> None:
        self._tasks: list[Callable[[], None]] = []

    @property
    def has_tasks(self) -> bool:
        """Whether at least one candidate-extraction task is queued."""
        return bool(self._tasks)

    def defer(self, task: Callable[[], None]) -> None:
        """Queue a candidate-extraction task for deferred execution.

        Args:
            task: Zero-argument callable running candidate block reduction,
                top-k selection, and candidate output writing.
        """
        self._tasks.append(task)

    def run(self) -> None:
        """Execute every queued candidate-extraction task and release closures.

        Clears the task list even if a task raises so held logits buffers
        never outlive the step.
        """
        tasks = self._tasks
        self._tasks = []
        try:
            for task in tasks:
                task()
        finally:
            tasks.clear()


# Context-local collector active only inside defer_candidate_extraction() so
# candidate-source index_topk can defer block extraction without threading
# optional state through intermediate attention backends.
_deferred_candidate_extraction: ContextVar[DeferredCandidateExtraction | None] = (
    ContextVar("dsv41_deferred_candidate_extraction", default=None)
)


@contextmanager
def defer_candidate_extraction(
    collector: DeferredCandidateExtraction,
) -> Iterator[DeferredCandidateExtraction]:
    """Scope deferred candidate-block extraction to a single selection call.

    Args:
        collector: Caller-owned ``DeferredCandidateExtraction`` receiving
            candidate-block extraction tasks queued inside the scope.

    Yields:
        ``collector`` while active on the current execution context.
    """
    token = _deferred_candidate_extraction.set(collector)
    try:
        yield collector
    finally:
        _deferred_candidate_extraction.reset(token)


def current_deferred_candidate_extraction() -> DeferredCandidateExtraction | None:
    """Return the active deferred candidate-extraction collector, if any."""
    return _deferred_candidate_extraction.get()
