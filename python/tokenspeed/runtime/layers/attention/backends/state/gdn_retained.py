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

"""Execution-slot retained recurrent history and convolution windows for GDN."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnRetainedReplay,
    gdn_retained_commit,
    gdn_retained_conv_writeback,
    gdn_retained_prefill,
    gdn_retained_round,
)


def gdn_retained_workspace_bytes(
    *,
    layers: int,
    batch_capacity: int,
    execution_slot_count: int,
    history_capacity: int,
    geometry: tuple[int, int, int, int],
    conv_shape: tuple[int, int],
    conv_dtype_bytes: int,
    verify_width: int,
) -> int:
    """Compute total retained GDN workspace size in bytes.

    Accounts for the FP32 retained-record arena, the per-slot convolution ring,
    and graph-stable slot/batch/layer metadata buffers.

    Args:
        layers: Number of GDN state layers.
        batch_capacity: Maximum decode batch size for graph-stable metadata.
        execution_slot_count: Number of execution-slot rows in the arena.
        history_capacity: Maximum FP32 records retained per slot and layer.
        geometry: ``(key_heads, value_heads, key_dim, value_dim)`` tuple.
        conv_shape: ``(channels, taps)`` convolution state shape per layer.
        conv_dtype_bytes: Element size in bytes of the convolution ring dtype.
        verify_width: Tokens verified per decode round (1 for ordinary decode).

    Returns:
        Total workspace size in bytes.
    """
    heads, value_heads, key_dim, value_dim = geometry
    channels, taps = conv_shape
    record_width = heads * key_dim + value_heads * (value_dim + 1)
    records = layers * execution_slot_count * history_capacity * record_width * 4
    ring = (
        layers
        * execution_slot_count
        * (taps + verify_width)
        * channels
        * conv_dtype_bytes
    )
    # Two int32 fields per slot, eight int32 fields and one int64 slot
    # per batch row, two selection counts, seven int64 descriptors per layer.
    return (
        records
        + ring
        + 8 * execution_slot_count
        + 40 * batch_capacity
        + 8
        + 56 * layers
    )


class _GdnHistoryWorkspace:
    """Keep accepted history until the execution slot is retracted or reused.

    Attributes:
        geometry: ``(key_heads, value_heads, key_dim, value_dim)`` head layout.
        ring: Per-slot pre-convolution ring buffer with shape
            ``(num_layers, execution_slot_count, taps + verify_width, channels)``
            in the convolution state dtype.
        slot_state: INT32 per-slot status table with shape
            ``(execution_slot_count, 2)``; column 0 holds the accepted record
            count and column 1 holds the encoded convolution ring head
            (``next_pos + 1``, or ``0`` when unseeded/empty). Cleared on
            retraction, prefill consumption, or execution-slot reset.
        decode_slots: Graph-stable INT64 vector of shape ``(batch_capacity,)``
            holding the active decode batch's execution-slot indices, updated
            in place by ``prepare``.
        lengths: Graph-stable INT32 two-bank tensor of shape
            ``(2, batch_capacity)`` shared with the verify descriptor; row 0
            holds the prepared record counts indexed by batch row.
        heads: Graph-stable INT32 vector of shape ``(batch_capacity,)`` holding
            the prepared encoded convolution ring heads for the current batch.
    """

    def __init__(
        self,
        states: list[tuple[torch.Tensor, torch.Tensor]],
        group_indices: list[int],
        group_count: int,
        *,
        batch_capacity: int,
        execution_slot_count: int,
        history_capacity: int,
        verify_width: int,
    ) -> None:
        """Allocate the retained GDN history arena and graph-stable metadata.

        Args:
            states: Per-layer ``(conv_state, recurrent_state)`` pool tensor
                pairs on the target device, ordered by GDN layer. ``conv_state``
                has shape ``(num_pages, channels, taps)`` and
                ``recurrent_state`` has shape
                ``(num_pages, value_heads, value_dim, key_dim)``.
            group_indices: Cache-group index for each layer in ``states``, with
                length ``len(states)`` and values in ``[0, group_count)``.
            group_count: Total number of distinct State cache groups referenced
                by ``group_indices``.
            batch_capacity: Maximum decode batch size (number of active decode
                rows per forward), sizing graph-stable per-batch buffers such
                as ``decode_slots``, ``lengths``, and ``heads``.
            execution_slot_count: Total execution-slot table capacity (active
                request slots plus null and graph-padding slots), sizing the
                per-slot convolution ring and metadata.
            history_capacity: Maximum number of decode records retained
                per execution slot and layer, including the active verify
                window.
            verify_width: Number of tokens processed in a single decode or
                speculative verification step (1 for ordinary decode), sizing
                the per-slot convolution ring to ``taps + verify_width``.
        """
        num_layers = len(states)
        self.group_count = group_count
        first_conv, first_state = states[0]
        device = first_state.device
        channels, self.taps = first_conv.shape[1:]
        value_heads, value_dim, key_dim = first_state.shape[1:]
        key_heads = (channels - value_heads * value_dim) // (2 * key_dim)
        self.geometry = (key_heads, value_heads, key_dim, value_dim)
        self.history_capacity = history_capacity
        self.verify_width = verify_width
        self.state_dtype = first_state.dtype
        self.ring = torch.empty(
            (num_layers, execution_slot_count, self.taps + verify_width, channels),
            device=device,
            dtype=first_conv.dtype,
        )
        self.slot_state = torch.zeros(
            (execution_slot_count, 2), device=device, dtype=torch.int32
        )
        self.decode_slots = torch.zeros(
            batch_capacity, device=device, dtype=torch.int64
        )
        self.rows = torch.arange(batch_capacity, device=device, dtype=torch.int32)
        # The verify descriptor also supports the two-bank layout. The
        # prepared counts use its first row and are indexed by batch row.
        self.lengths = torch.zeros(
            (2, batch_capacity), device=device, dtype=torch.int32
        )
        self.heads = torch.zeros(batch_capacity, device=device, dtype=torch.int32)
        self.selected = torch.empty(
            batch_capacity + 1, device=device, dtype=torch.int32
        )
        self._round_scratch = torch.empty(
            (3, batch_capacity), device=device, dtype=torch.int32
        )
        self._round_count = torch.empty((1,), device=device, dtype=torch.int32)
        self.state_addresses = torch.tensor(
            [state.data_ptr() for _, state in states], device=device, dtype=torch.uint64
        )
        self.state_strides = torch.tensor(
            [state.stride(0) for _, state in states], device=device, dtype=torch.int64
        )
        self.conv_addresses = torch.tensor(
            [conv.data_ptr() for conv, _ in states], device=device, dtype=torch.uint64
        )
        self.conv_strides = torch.tensor(
            [list(conv.stride()) for conv, _ in states],
            device=device,
            dtype=torch.int64,
        )
        self.group_indices = torch.tensor(
            group_indices, device=device, dtype=torch.int64
        )
        self.live_pages: torch.Tensor | None = None
        self.request_slots: torch.Tensor | None = None
        self._fold_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._fold_ready_event: torch.cuda.Event | None = (
            torch.cuda.Event() if device.type == "cuda" else None
        )
        self._fold_done_event: torch.cuda.Event | None = (
            torch.cuda.Event() if device.type == "cuda" else None
        )
        self._fold_pending: bool = False
        self._fold_pending_captured: bool = False

    def wait_pending_fold(self) -> None:
        """Join an in-flight asynchronous retained fold onto the current stream."""
        if self._fold_pending and self._fold_done_event is not None:
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and not self._fold_pending_captured:
                raise RuntimeError(
                    "wait_pending_fold() cannot join an uncaptured side-stream "
                    "fold during CUDA graph capture; call wait_pending_decode_prep() "
                    "before starting capture."
                )
            # An aborted capture leaves no outstanding device work to join.
            if capturing or not self._fold_pending_captured:
                torch.cuda.current_stream(self.ring.device).wait_event(
                    self._fold_done_event
                )
            self._fold_pending = False
            self._fold_pending_captured = False

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.nbytes
            for tensor in (
                self.ring,
                self.slot_state,
                self.decode_slots,
                self.rows,
                self.lengths,
                self.heads,
                self.selected,
                self._round_scratch,
                self._round_count,
                self.state_addresses,
                self.state_strides,
                self.conv_addresses,
                self.conv_strides,
                self.group_indices,
            )
        )

    def _write_conv(
        self, pages: torch.Tensor, slots: torch.Tensor, heads: torch.Tensor
    ) -> None:
        gdn_retained_conv_writeback(
            self.ring,
            slots=slots,
            heads=heads,
            pages=pages,
            selected=self.selected[: slots.numel() + 1],
            conv_addresses=self.conv_addresses,
            conv_strides=self.conv_strides,
            group_indices=self.group_indices,
            taps=self.taps,
        )

    def skip_round(self, batch: int) -> None:
        """Keep a forward that carries no prepared round off the history.

        Capture and idle replay run the verifier on ``batch`` padded rows
        without ``prepare``. Their padded state pages already make the
        verifier skip every row, so the base workspace has nothing to do.

        Args:
            batch: Number of leading batch rows the forward runs.
        """
        self.wait_pending_fold()

    def begin_verify(self, read_pages: torch.Tensor, write_pages: torch.Tensor) -> None:
        """Start any work that may only run once per actual forward."""
        del read_pages, write_pages
        self.wait_pending_fold()

    def warmup(self, conv: torch.Tensor, state: torch.Tensor) -> None:
        """Compile the prepare and acceptance stages before a request owns a slot."""
        slots = torch.zeros(1, device=self.ring.device, dtype=torch.int64)
        requests = torch.zeros(1, device=self.ring.device, dtype=torch.int64)
        accepted = torch.zeros(1, device=self.ring.device, dtype=torch.int32)
        pages = torch.full(
            (self.group_count, 1), -1, device=self.ring.device, dtype=torch.int32
        )
        stopped = torch.zeros(2, device=self.ring.device, dtype=torch.bool)
        self.prepare(slots, requests, pages, pages, actual_bs=1, async_fold=False)
        self.begin_verify(pages, pages)
        self.commit(accepted, stopped)
        self.materialize(pages, pages, slots)
        initial = torch.empty(
            (1, *state.shape[1:]), dtype=torch.float32, device=state.device
        )
        has_history = torch.zeros_like(requests, dtype=torch.bool)
        self.prepare_prefill(
            0, initial, has_history, conv, pages[0], slots, source_pages=pages[0]
        )


class GdnRetainedHistory(_GdnHistoryWorkspace):
    """FP32 retained records used by the Triton chain verifier."""

    def __init__(self, states, group_indices, group_count, **geometry):
        super().__init__(states, group_indices, group_count, **geometry)
        key_heads, value_heads, key_dim, value_dim = self.geometry
        record_width = key_heads * key_dim + value_heads * (value_dim + 1)
        self._commit_mask_zero_counts: bool = False
        self._in_graph_actual_bs_dev: torch.Tensor | None = None
        self.records = torch.empty(
            (len(states), self.slot_state.size(0), self.history_capacity, record_width),
            device=self.ring.device,
            dtype=torch.float32,
        )

    @property
    def nbytes(self) -> int:
        return super().nbytes + self.records.nbytes

    def warmup(self, conv: torch.Tensor, state: torch.Tensor) -> None:
        """Warm both acceptance dtypes and the captured fold dependencies."""
        super().warmup(conv, state)
        device = self.records.device
        slots = torch.zeros(1, device=device, dtype=torch.int64)
        pages = torch.full((self.group_count, 1), -1, device=device, dtype=torch.int32)
        stopped = torch.zeros(2, device=device, dtype=torch.bool)
        actual_bs_dev = torch.zeros(1, device=device, dtype=torch.int32)
        for dtype in (torch.int32, torch.int64):
            accepted = torch.zeros(1, device=device, dtype=dtype)
            self.prepare_in_graph(
                slots, slots, pages, pages, actual_bs_dev=actual_bs_dev, async_fold=True
            )
            self.begin_verify(pages, pages)
            self.commit_in_graph(accepted, stopped)
        self.clear_round()

    def descriptor(
        self, layer: int, batch: int, write_pages: torch.Tensor
    ) -> GdnRetainedReplay:
        """Return the verifier views for one layer and decode bucket."""
        return GdnRetainedReplay(
            self.records[layer],
            self.decode_slots[:batch],
            self.rows[:batch],
            self.lengths,
        )

    def _round(
        self,
        read_pages: torch.Tensor,
        write_pages: torch.Tensor,
        request_slots: torch.Tensor,
        *,
        accepted: torch.Tensor | None,
        stopped: torch.Tensor | None,
        async_fold: bool,
        source_slots: torch.Tensor | None,
        actual_bs_dev: torch.Tensor | None,
        mask_zero_counts: bool,
    ) -> None:
        self.wait_pending_fold()
        batch = write_pages.shape[1]
        use_async = (
            batch > 0
            and async_fold
            and accepted is None
            and self._fold_stream is not None
            and self._fold_ready_event is not None
            and self._fold_done_event is not None
        )
        gdn_retained_round(
            self.records,
            self.ring,
            slot_state=self.slot_state,
            slots=self.decode_slots[:batch],
            read_pages=read_pages,
            write_pages=write_pages,
            request_slots=request_slots,
            stopped=stopped,
            accepted=accepted,
            prepared_lengths=self.lengths[0, :batch],
            prepared_heads=self.heads[:batch],
            state_addresses=self.state_addresses,
            state_strides=self.state_strides,
            conv_addresses=self.conv_addresses,
            conv_strides=self.conv_strides,
            group_indices=self.group_indices,
            geometry=self.geometry,
            state_dtype=self.state_dtype,
            verify_width=self.verify_width,
            taps=self.taps,
            fold_stream=self._fold_stream if use_async else None,
            fold_ready_event=self._fold_ready_event if use_async else None,
            fold_done_event=self._fold_done_event if use_async else None,
            round_scratch=self._round_scratch,
            round_count=self._round_count,
            source_slots=source_slots,
            actual_bs_dev=actual_bs_dev,
            mask_zero_counts=mask_zero_counts,
        )
        if use_async:
            self._fold_pending = True
            self._fold_pending_captured = torch.cuda.is_current_stream_capturing()

    def _fold(
        self,
        read_pages: torch.Tensor,
        write_pages: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        *,
        mask: torch.Tensor | None,
    ) -> None:
        gdn_retained_commit(
            self.records,
            slots=slots,
            lengths=lengths,
            state_addresses=self.state_addresses,
            state_row_strides=self.state_strides,
            read_indices=read_pages,
            write_indices=write_pages,
            request_mask=mask,
            request_workspace=self.selected[: slots.numel() + 1],
            geometry=self.geometry,
            state_dtype=self.state_dtype,
            group_indices=self.group_indices,
        )

    def prepare(
        self,
        slots: torch.Tensor,
        request_slots: torch.Tensor,
        read_pages: torch.Tensor,
        write_pages: torch.Tensor,
        *,
        actual_bs: int,
        async_fold: bool,
    ) -> None:
        """Make room for verify and place each dense base on its live page.

        Copies ``slots`` into the graph-stable ``decode_slots`` and records the
        prepared record counts and ring heads used by the next ``commit``.
        Folds a slot's dense base from its read page into its write page when
        the pages differ, and folds its retained records into that page first
        when another verify round would exceed the history capacity. Retains
        ``request_slots`` and ``write_pages`` until ``commit``. Neither page
        table is modified.

        Args:
            slots: INT64 execution slots of the decode rows, one per row. They
                select rows of ``records``, ``ring``, and ``slot_state``.
            request_slots: Request slots of the same rows. ``commit`` uses them
                to read each request's stop flag.
            read_pages: INT32 table of shape ``(group_count, rows)`` holding the
                State page each row's dense base currently lives on.
            write_pages: INT32 table of the same shape holding each row's live
                State page for this step.
            actual_bs: Number of leading rows that belong to real requests;
                padded rows beyond it are not prepared.
            async_fold: When True, launch any dense-state fold on the retained
                history's side stream so subsequent metadata/input prep overlaps
                until ``wait_pending_fold()`` joins it onto the current stream.
        """
        self.wait_pending_fold()
        self.decode_slots[: slots.numel()].copy_(slots)
        self._round(
            read_pages[:, :actual_bs],
            write_pages[:, :actual_bs],
            request_slots[:actual_bs],
            accepted=None,
            stopped=None,
            async_fold=async_fold,
            source_slots=None,
            actual_bs_dev=None,
            mask_zero_counts=False,
        )
        self.bind_round(
            request_slots, write_pages, actual_bs_dev=None, mask_zero_counts=False
        )

    def bind_round(
        self,
        request_slots: torch.Tensor,
        live_pages: torch.Tensor,
        *,
        actual_bs_dev: torch.Tensor | None,
        mask_zero_counts: bool,
    ) -> None:
        """Borrow request and page views until publication or graph reset."""
        self._commit_mask_zero_counts = mask_zero_counts
        self.live_pages = live_pages
        self.request_slots = request_slots
        self._in_graph_actual_bs_dev = actual_bs_dev

    def prepare_in_graph(
        self,
        slots: torch.Tensor,
        request_slots: torch.Tensor,
        read_pages: torch.Tensor,
        write_pages: torch.Tensor,
        *,
        actual_bs_dev: torch.Tensor,
        async_fold: bool,
    ) -> None:
        """Prepare the full bucket using the device live count, including idle replay."""
        self._round(
            read_pages,
            write_pages,
            request_slots,
            accepted=None,
            stopped=None,
            async_fold=async_fold,
            source_slots=slots,
            actual_bs_dev=actual_bs_dev,
            mask_zero_counts=True,
        )
        # Eager execution of the same prologue publishes after the forward.
        self.bind_round(
            request_slots,
            write_pages,
            actual_bs_dev=actual_bs_dev,
            mask_zero_counts=True,
        )

    def commit_in_graph(self, accepted: torch.Tensor, stopped: torch.Tensor) -> None:
        """Record publication from final sampler counts, skipping zero rows."""
        self._commit(accepted, stopped, mask_zero_counts=True)

    def _commit(
        self, accepted: torch.Tensor, stopped: torch.Tensor, *, mask_zero_counts: bool
    ) -> None:
        if self.live_pages is None or self.request_slots is None:
            raise RuntimeError("retained GDN commit requires a prepared round")
        if not accepted.is_contiguous():
            raise ValueError("in-graph GDN acceptance requires contiguous lengths")
        batch = accepted.numel()
        if (
            accepted.ndim != 1
            or batch > self.live_pages.size(1)
            or batch > self.request_slots.numel()
        ):
            raise ValueError("GDN acceptance exceeds the prepared batch")
        pages = self.live_pages[:, :batch]
        self._round(
            pages,
            pages,
            self.request_slots[:batch],
            accepted=accepted,
            stopped=stopped,
            async_fold=False,
            source_slots=None,
            actual_bs_dev=self._in_graph_actual_bs_dev,
            mask_zero_counts=mask_zero_counts,
        )

    def clear_round(self) -> None:
        """Release borrowed round views without changing retained history."""
        self._commit_mask_zero_counts = False
        self.live_pages = None
        self.request_slots = None
        self._in_graph_actual_bs_dev = None

    def commit(self, accepted: torch.Tensor, stopped: torch.Tensor) -> None:
        """Advance the slot state, writing back only ended requests."""
        self._commit(
            accepted.contiguous(),
            stopped,
            mask_zero_counts=self._commit_mask_zero_counts,
        )
        self.clear_round()

    def prepare_prefill(
        self,
        layer: int,
        initial: torch.Tensor,
        has_history: torch.Tensor,
        conv: torch.Tensor,
        live_pages: torch.Tensor,
        slots: torch.Tensor,
        *,
        source_pages: torch.Tensor,
    ) -> None:
        """Fold retained history into prefill inputs for one GDN layer in place.

        Folds each slot's retained FP32 recurrent records into the gathered
        ``initial`` state, marks restored rows in ``has_history``, and writes
        accepted convolution ring taps back into ``conv`` at ``live_pages``.
        Does not clear ``slot_state``; the caller clears it once the last
        layer has consumed the shared counts.

        Args:
            layer: Zero-based GDN state layer index into ``records`` and
                ``ring``.
            source_pages: State pages already gathered into initial.
            initial: Gathered FP32 initial recurrent-state tensor for the
                prefill batch, updated in place.
            has_history: Boolean vector of length equal to the prefill batch
                size, set to ``True`` in place for rows whose history is
                restored.
            conv: Layer convolution state pool indexed by ``live_pages``,
                updated in place with accepted ring taps.
            live_pages: Destination State page indices for the prefill rows in
                ``conv``.
            slots: INT64 execution-slot indices mapping each prefill row to its
                row in ``records``, ``ring``, and ``slot_state``.
        """
        self.wait_pending_fold()
        gdn_retained_prefill(
            self.records[layer],
            self.ring[layer],
            slot_state=self.slot_state,
            slots=slots,
            initial=initial,
            has_history=has_history,
            conv=conv,
            live_pages=live_pages,
            geometry=self.geometry,
        )

    def materialize(
        self, read_pages: torch.Tensor, write_pages: torch.Tensor, slots: torch.Tensor
    ) -> None:
        """Materialize selected slots before retraction."""
        self.wait_pending_fold()
        state = self.slot_state.index_select(0, slots)
        lengths, heads = (column.contiguous() for column in state.unbind(1))
        pending = ((lengths > 0) | (heads > 0)) & (write_pages > 0).any(dim=0)
        self._fold(read_pages, write_pages, slots, lengths, mask=pending)
        self._write_conv(write_pages, slots, heads)
        self.slot_state.index_fill_(0, slots, 0)
