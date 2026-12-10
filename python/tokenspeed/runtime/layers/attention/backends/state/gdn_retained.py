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
    """Budget retained records, convolution rings and graph-stable metadata."""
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
    # Two int32 fields per slot, seven int32 fields and one int64 slot
    # per batch row, a selection count, seven int64 descriptors per layer.
    return (
        records
        + ring
        + 8 * execution_slot_count
        + 36 * batch_capacity
        + 4
        + 56 * layers
    )


class GdnRetainedHistory:
    """Keep accepted history until the execution slot is retracted or reused."""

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
        record_width = key_heads * key_dim + value_heads * (value_dim + 1)
        self.records = torch.empty(
            (num_layers, execution_slot_count, history_capacity, record_width),
            device=device,
            dtype=torch.float32,
        )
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
        self.fold_lengths = torch.empty_like(self.heads)
        self.fold_heads = torch.empty_like(self.heads)
        self.selected = torch.empty(
            batch_capacity + 1, device=device, dtype=torch.int32
        )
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

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.nbytes
            for tensor in (
                self.records,
                self.ring,
                self.slot_state,
                self.decode_slots,
                self.rows,
                self.lengths,
                self.heads,
                self.fold_lengths,
                self.fold_heads,
                self.selected,
                self.state_addresses,
                self.state_strides,
                self.conv_addresses,
                self.conv_strides,
                self.group_indices,
            )
        )

    def descriptor(self, layer: int, batch: int) -> GdnRetainedReplay:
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
    ) -> None:
        batch = write_pages.shape[1]
        gdn_retained_round(
            slot_state=self.slot_state,
            slots=self.decode_slots[:batch],
            read_pages=read_pages,
            write_pages=write_pages,
            request_slots=request_slots,
            stopped=stopped,
            accepted=accepted,
            prepared_lengths=self.lengths[0, :batch],
            prepared_heads=self.heads[:batch],
            fold_lengths=self.fold_lengths[:batch],
            fold_heads=self.fold_heads[:batch],
            selected=self.selected[: batch + 1],
            verify_width=self.verify_width,
            history_capacity=self.history_capacity,
            taps=self.taps,
        )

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

    def prepare(
        self,
        slots: torch.Tensor,
        request_slots: torch.Tensor,
        read_pages: torch.Tensor,
        write_pages: torch.Tensor,
    ) -> None:
        """Make room for verify and place each dense base on its live page."""
        batch = slots.numel()
        self.decode_slots[:batch].copy_(slots)
        self.live_pages = write_pages
        self.request_slots = request_slots
        self._round(read_pages, write_pages, request_slots, accepted=None, stopped=None)
        self._fold(
            read_pages,
            write_pages,
            self.decode_slots[:batch],
            self.fold_lengths[:batch],
            mask=None,
        )

    def commit(self, accepted: torch.Tensor, stopped: torch.Tensor) -> None:
        """Advance the slot state, writing back only ended requests."""
        if self.live_pages is None or self.request_slots is None:
            return
        batch = accepted.numel()
        slots = self.decode_slots[:batch]
        pages = self.live_pages[:, :batch]
        self._round(
            pages,
            pages,
            self.request_slots[:batch],
            accepted=accepted.contiguous(),
            stopped=stopped,
        )
        self._fold(pages, pages, slots, self.fold_lengths[:batch], mask=None)
        self._write_conv(pages, slots, self.fold_heads[:batch])
        self.live_pages = None
        self.request_slots = None

    def materialize(
        self, read_pages: torch.Tensor, write_pages: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        """Materialize selected slots before retraction or a prefill continuation."""
        state = self.slot_state.index_select(0, slots)
        lengths, heads = (column.contiguous() for column in state.unbind(1))
        pending = ((lengths > 0) | (heads > 0)) & (write_pages > 0).any(dim=0)
        self._fold(read_pages, write_pages, slots, lengths, mask=pending)
        self._write_conv(write_pages, slots, heads)
        self.slot_state.index_fill_(0, slots, 0)
        return pending

    def warmup(self) -> None:
        """Compile the prepare and acceptance stages before a request owns a slot."""
        slots = torch.zeros(1, device=self.records.device, dtype=torch.int64)
        requests = torch.zeros(1, device=self.records.device, dtype=torch.int32)
        pages = torch.full(
            (self.group_count, 1), -1, device=self.records.device, dtype=torch.int32
        )
        stopped = torch.zeros(2, device=self.records.device, dtype=torch.bool)
        self.prepare(slots, requests, pages, pages)
        self.commit(requests, stopped)
        self.materialize(pages, pages, slots)
