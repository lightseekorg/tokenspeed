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

"""GDN replay workspace and slot-generation ownership."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnConvolutionPendingReplay,
    GdnPendingReplay,
    GdnRetainedReplay,
    gdn_pending_metadata,
    gdn_replay_commit,
    gdn_retained_commit,
)

from tokenspeed.runtime.execution.slot_state import (
    pack_slot_rows,
    slot_state_image_bytes,
    stream_scope,
    unpack_slot_rows,
)


def deferred_gdn_metadata_bytes(
    *, layers: int, capacity: int, request_slot_count: int
) -> int:
    """Bytes for request-slot metadata and the two batch banks."""
    return 32 * request_slot_count + (77 + 8 * layers) * capacity + 12


def gdn_retained_workspace_bytes(
    *,
    layers: int,
    batch_capacity: int,
    execution_slot_count: int,
    history_capacity: int,
    geometry: tuple[int, int, int, int],
) -> int:
    """Bytes for retained records and the execution-slot IDs that route them."""
    heads, value_heads, key_dim, value_dim = geometry
    width = heads * key_dim + value_heads * (value_dim + 1)
    records = (
        layers
        * execution_slot_count
        * history_capacity
        * width
        * torch.float32.itemsize
    )
    execution_slots = 3 * batch_capacity * torch.int64.itemsize
    return records + execution_slots


class GdnPendingState:
    """Track replay ownership as request batches change.

    A slot record holds (generation, bank/row, frontier, current batch row).
    The bank row keeps its generation, so reordering and slot reuse cannot
    revive an old prefix. One-round replay stores inputs in the batch banks.
    Retained replay stores records by execution slot. Each bank keeps the
    execution slot alongside the request slot so retirement can find the data.
    All consumers run on the execution stream; a bank is overwritten only
    after its dropout materialization and the previous forward have landed.
    """

    # Retirement folds the records into the recurrent page before export.
    token_derived_slot_state: tuple[str, ...] = ("retained_records",)
    constant_slot_state: tuple[str, ...] = ()

    def __init__(
        self,
        payload: torch.Tensor,
        parameters: torch.Tensor,
        *,
        request_slot_count: int,
        execution_slot_count: int,
        verify_width: int,
        history_capacity: int | None,
        geometry: tuple[int, int, int, int],
        state_dtype: torch.dtype,
        state_addresses: torch.Tensor,
        state_row_strides: torch.Tensor,
        rows_aligned: bool,
        group_indices: torch.Tensor,
    ):
        layers, tokens, width = payload.shape
        self.capacity = tokens // verify_width
        self.verify_width = verify_width
        self.history_capacity = history_capacity
        self.geometry = geometry
        self.state_dtype = state_dtype
        self.parameters = parameters
        self.state_addresses = state_addresses
        self.state_row_strides = state_row_strides
        self.rows_aligned = rows_aligned
        self.payload = payload
        self.retained_records: torch.Tensor | None = None
        self.current_execution_slots: torch.Tensor | None = None
        self.bank_execution_slots: torch.Tensor | None = None
        if history_capacity is None:
            self.payload = torch.empty(
                (2, layers, tokens, width), dtype=payload.dtype, device=payload.device
            )
        else:
            heads, value_heads, key_dim, value_dim = geometry
            record_width = heads * key_dim + value_heads * (value_dim + 1)
            self.retained_records = torch.empty(
                (layers, execution_slot_count, history_capacity, record_width),
                dtype=torch.float32,
                device=payload.device,
            )
            self.current_execution_slots = torch.zeros(
                self.capacity, dtype=torch.int64, device=payload.device
            )
            self.bank_execution_slots = torch.zeros(
                (2, self.capacity), dtype=torch.int64, device=payload.device
            )
        self.records = torch.zeros(
            (request_slot_count, 4), dtype=torch.int64, device=payload.device
        )
        self.records[:, 1].fill_(-1)
        self.records[:, 3].fill_(-1)
        self.row_slots = torch.zeros(
            (2, self.capacity), dtype=torch.int64, device=payload.device
        )
        self.generations = torch.zeros_like(self.row_slots)
        self.steps = torch.zeros(
            (2, self.capacity), dtype=torch.int32, device=payload.device
        )
        self.pages = torch.full(
            (2, layers, self.capacity), -1, dtype=torch.int32, device=payload.device
        )
        self.valid = torch.zeros(
            (2, self.capacity), dtype=torch.bool, device=payload.device
        )
        self.bank = torch.zeros(1, dtype=torch.int32, device=payload.device)
        self.rows = torch.full(
            (self.capacity,), -1, dtype=torch.int32, device=payload.device
        )
        self.slots = torch.zeros(
            self.capacity, dtype=torch.int64, device=payload.device
        )
        self.immediate = torch.zeros_like(self.valid)
        self.current_stopped = torch.zeros(
            self.capacity, dtype=torch.bool, device=payload.device
        )
        self.current_frontier = torch.zeros(
            self.capacity, dtype=torch.int32, device=payload.device
        )
        self.current_steps = torch.zeros(
            self.capacity, dtype=torch.int32, device=payload.device
        )
        self.consumed = torch.zeros_like(self.valid)
        self.flush = torch.zeros_like(self.valid)
        self.request_workspaces = torch.empty(
            (2, self.capacity + 1), dtype=torch.int32, device=payload.device
        )
        self.group_indices = group_indices
        self.buffers = {
            name: value
            for name, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }
        self.enabled = False

    @property
    def nbytes(self) -> int:
        borrowed = {
            "parameters",
            "state_addresses",
            "state_row_strides",
            "group_indices",
        }
        if self.retained_records is not None:
            borrowed.add("payload")
        return sum(t.nbytes for name, t in self.buffers.items() if name not in borrowed)

    def descriptor(
        self, layer: int, batch: int, *, after_convolution: bool
    ) -> GdnPendingReplay | GdnRetainedReplay:
        if self.retained_records is not None:
            assert self.current_execution_slots is not None
            return GdnRetainedReplay(
                self.retained_records[layer],
                self.current_execution_slots[:batch],
                self.rows[:batch],
                self.steps,
            )
        replay = GdnConvolutionPendingReplay if after_convolution else GdnPendingReplay
        return replay(
            self.payload,
            layer,
            self.rows[:batch],
            self.current_steps[:batch].unsqueeze(0),
            self.pages,
            self.bank,
        )

    def warmup(self) -> None:
        """Prepare masked flush and ordinary commit before serving or capture.

        All destinations start at -1, so the ordinary launch touches no
        recurrent state. Mixed/unsupported forwards still need this variant.
        """
        self.materialize(None)
        self.materialize(self.slots[:1])
        # Target capture does not include the runner's acceptance. Prepare
        # those metadata stages too, while every slot and length is zero.
        self.prepare_acceptance(self.current_stopped, self.current_frontier)
        self.accept(
            self.current_steps, read_indices=self.pages[0], write_indices=self.pages[0]
        )
        gdn_replay_commit(
            self.payload[0] if self.retained_records is None else self.payload,
            self.parameters,
            state_addresses=self.state_addresses,
            state_row_strides=self.state_row_strides,
            read_indices=self.pages[0],
            write_indices=self.pages[0],
            accepted_length=self.steps[0],
            request_mask=None,
            selected_requests=None,
            draft_token_num=self.verify_width,
            geometry=self.geometry,
            state_dtype=self.state_dtype,
            rows_aligned=self.rows_aligned,
        )

    def _metadata(
        self,
        operation: str,
        *,
        input_slots=None,
        input_execution_slots=None,
        input_frontier=None,
        input_stopped=None,
        input_accepted=None,
        input_reads=None,
        input_writes=None,
        batch: int,
        requested: int,
    ) -> None:
        gdn_pending_metadata(
            operation=operation,
            buffers=self.buffers,
            input_slots=self.slots if input_slots is None else input_slots,
            input_execution_slots=(
                self.slots if input_execution_slots is None else input_execution_slots
            ),
            input_frontier=(
                self.current_frontier if input_frontier is None else input_frontier
            ),
            input_stopped=(
                self.current_stopped if input_stopped is None else input_stopped
            ),
            input_accepted=(
                self.current_steps if input_accepted is None else input_accepted
            ),
            input_reads=self.pages if input_reads is None else input_reads,
            input_writes=self.pages if input_writes is None else input_writes,
            batch=batch,
            requested=requested,
            verify_width=self.verify_width,
            history_capacity=self.history_capacity,
        )

    def _commit(
        self,
        selection: torch.Tensor | None,
        *,
        current_pages: tuple[torch.Tensor, torch.Tensor] | None,
        fold_pages: torch.Tensor | None = None,
    ) -> None:
        batch = self.capacity if current_pages is None else current_pages[0].shape[1]
        for bank in range(2):
            pages = self.pages[bank]
            read_indices, write_indices = (
                (pages, pages if fold_pages is None else fold_pages[bank])
                if current_pages is None
                else current_pages
            )
            workspace = self.request_workspaces[bank, : batch + 1]
            accepted = (
                self.steps[bank]
                if current_pages is None
                else self.current_steps[:batch]
            )
            mask = None if selection is None else selection[bank, :batch]
            if self.retained_records is not None:
                assert self.bank_execution_slots is not None
                assert self.current_execution_slots is not None
                slots = (
                    self.bank_execution_slots[bank]
                    if current_pages is None
                    else self.current_execution_slots[:batch]
                )
                gdn_retained_commit(
                    self.retained_records,
                    slots=slots,
                    lengths=accepted,
                    state_addresses=self.state_addresses,
                    state_row_strides=self.state_row_strides,
                    read_indices=read_indices,
                    write_indices=write_indices,
                    request_mask=mask,
                    request_workspace=workspace,
                    geometry=self.geometry,
                    state_dtype=self.state_dtype,
                )
                continue
            gdn_replay_commit(
                self.payload[bank],
                self.parameters,
                state_addresses=self.state_addresses,
                state_row_strides=self.state_row_strides,
                read_indices=read_indices,
                write_indices=write_indices,
                accepted_length=accepted,
                request_mask=mask,
                selected_requests=workspace if selection is None else None,
                request_workspace=workspace if selection is not None else None,
                draft_token_num=self.verify_width,
                geometry=self.geometry,
                state_dtype=self.state_dtype,
                rows_aligned=self.rows_aligned,
            )

    def fold_retained(self, pages: torch.Tensor, *, stream: torch.Stream) -> None:
        """Fold the scheduler's group-by-execution-slot pages and retire their owners."""
        execution_slots = self.bank_execution_slots
        assert execution_slots is not None
        with stream_scope(stream):
            planned_pages = pages.to(self.pages.device, non_blocking=True)
            layer_pages = planned_pages.index_select(0, self.group_indices)
            bank_pages = (
                layer_pages.index_select(1, execution_slots.flatten())
                .reshape(self.pages.shape[1], 2, self.capacity)
                .transpose(0, 1)
            )
            # A publication may have replaced a page with a dense cached
            # copy. Only fold destinations the scheduler still owns.
            matches = (bank_pages > 0) & (bank_pages == self.pages)
            self._metadata("materialize", batch=0, requested=0)
            self.flush.logical_and_(matches.any(dim=1))
            destinations = torch.where(matches, self.pages, -1).contiguous()
            self._commit(self.flush, current_pages=None, fold_pages=destinations)
            self._metadata("retire", batch=0, requested=0)

    def materialize(self, slots: torch.Tensor | None) -> None:
        """Write pending state for unique device slots, or for all slots."""
        if slots is None:
            self._metadata("materialize", batch=0, requested=0)
            self._commit(self.flush, current_pages=None)
            self._metadata("retire", batch=0, requested=0)
        elif slots.numel() > 0:
            slots = slots.to(dtype=torch.int64)
            self._metadata(
                "select_slots", input_slots=slots, batch=0, requested=slots.numel()
            )
            self._commit(None, current_pages=None)
            self.discard(slots)

    def discard(self, slots: torch.Tensor) -> None:
        """Retire replay inputs for unique device slots without state writes."""
        if slots.numel() > 0:
            self._metadata(
                "discard_slots",
                input_slots=slots.to(dtype=torch.int64),
                batch=0,
                requested=slots.numel(),
            )

    def prepare(
        self,
        slots: torch.Tensor,
        frontier: torch.Tensor,
        *,
        execution_slots: torch.Tensor | None,
        enabled: bool,
        reads: torch.Tensor | None,
    ) -> None:
        self.enabled = enabled
        if not enabled:
            self.materialize(None)
            return
        assert reads is not None
        count = slots.numel()
        if self.retained_records is not None and execution_slots is None:
            raise RuntimeError("retained GDN history requires bound execution slots")
        self._metadata("begin", batch=count, requested=0)
        self._metadata(
            "snapshot",
            input_slots=slots,
            input_execution_slots=execution_slots,
            input_frontier=frontier,
            input_reads=reads,
            batch=count,
            requested=0,
        )
        self._metadata("dropouts", batch=count, requested=0)
        self._commit(self.flush, current_pages=None)
        self._metadata("retire", batch=count, requested=0)

    def prepare_acceptance(self, stopped: torch.Tensor, frontier: torch.Tensor) -> None:
        self._metadata(
            "accept_facts",
            input_stopped=stopped,
            input_frontier=frontier,
            batch=0,
            requested=0,
        )

    def accept(
        self,
        accepted: torch.Tensor,
        *,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> None:
        self._metadata(
            "accept",
            input_accepted=accepted,
            input_reads=read_indices,
            input_writes=write_indices,
            batch=accepted.numel(),
            requested=0,
        )
        self._commit(self.immediate, current_pages=(read_indices, write_indices))

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        return [self.records[slot]]

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(
        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        del admission_id
        with stream_scope(stream):
            torch._assert_async(
                self.records[slot, 1] < 0,
                "pending GDN state must be materialized before export",
            )
            pack_slot_rows(self.slot_state_rows(slot), out, None)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        del admission_id
        with stream_scope(stream):
            unpack_slot_rows(self.slot_state_rows(slot), src, None)
            torch._assert_async(
                self.records[slot, 1] < 0,
                "a GDN snapshot cannot contain pending payloads",
            )
