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

"""FlashInfer retained verify with public BF16 scheduler checkpoints."""

import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnFlashInferReplay,
    gdn_retained_conv_writeback,
)
from tokenspeed_kernel.ops.attention.gdn.flashinfer_history import (
    accept_fp16_history,
    prepare_fp16_history,
    publish_fp16_history,
    select_history_rows,
    validate_fp16_history,
)

from tokenspeed.runtime.layers.attention.backends.state.gdn_retained import (
    _GdnHistoryWorkspace,
)


def fi_history_extra_bytes(
    layers: int,
    batch: int,
    slots: int,
    capacity: int,
    h: int,
    hv: int,
    k: int,
    v: int,
    width: int,
    *,
    paged: bool,
) -> int:
    """Byte difference from the FP32 retained arena, including the shared output."""
    records = layers * slots * capacity * (h * k + hv * (v + 1)) * 4
    matrix = 0 if paged else 2 * hv * v * k
    private = layers * slots * (matrix + 32 * (2 * h * k + 2 * hv * v + 4 * hv))
    return private - records + 4 * (slots + batch) + 2 * batch * width * hv * v


class GdnFlashInferHistory(_GdnHistoryWorkspace):
    """Each execution slot imports its public page once and publishes on handoff."""

    def __init__(self, states, group_indices, group_count, *, paged: bool, **geometry):
        h_v, v, k = states[0][1].shape[1:]
        h = (states[0][0].size(1) - h_v * v) // (2 * k)
        validate_fp16_history(
            states[0][1],
            h,
            h_v,
            k,
            v,
            geometry["verify_width"],
            geometry["history_capacity"],
        )
        super().__init__(states, group_indices, group_count, **geometry)
        l, s = self.ring.shape[:2]
        batch = self.decode_slots.numel()
        alloc = self.ring.new_empty
        # Only a request's exclusive, unpublished SSM field may contain
        # FP16 bits. The graph-stable page table is owned by the backend.
        self.paged = paged
        self.layer_groups = tuple(group_indices)
        self.page_views = (
            tuple(state.view(torch.float16) for _, state in states) if paged else ()
        )
        self.state = None if paged else alloc((l, s, h_v, v, k), dtype=torch.float16)
        self.keys = alloc((l, s, h, 32, k), dtype=torch.bfloat16)
        self.updates = alloc((l, s, h_v, 32, v), dtype=torch.float16)
        self.gates = alloc((l, s, h_v, 32), dtype=torch.float32)
        self.output = self.ring.new_zeros(
            (batch, self.verify_width, h_v, v), dtype=torch.bfloat16
        )
        self.bases = self.slot_state.new_zeros(s)
        self.fi_slots = self.rows.new_full((batch,), -1)
        # A single word can only name one group's destination. Reserve the
        # sign for padding and enough high bits for the largest live slot.
        # Wider shapes and multiple groups keep independent page indices.
        page_bits = 31 - (s - 2).bit_length()
        self.packed_page_bits: int | None = None
        if (
            paged
            and group_count == 1
            and page_bits > 0
            and all(x.size(0) <= 1 << page_bits for x in self.page_views)
        ):
            self.packed_page_bits = page_bits
        self.flush_min = self.history_capacity - self.verify_width + 1

    @property
    def nbytes(self):
        return super().nbytes + sum(
            x.nbytes
            for x in (
                self.state,
                self.keys,
                self.updates,
                self.gates,
                self.output,
                self.bases,
                self.fi_slots,
            )
            if x is not None
        )

    def descriptor(self, layer, batch, write_pages):
        packed = self.packed_page_bits is not None
        return GdnFlashInferReplay(
            self.page_views[layer] if self.paged else self.state[layer],
            self.keys[layer],
            self.updates[layer],
            self.gates[layer],
            (self.rows if packed else self.fi_slots)[:batch],
            self.lengths[0, :batch],
            self.lengths[1, :batch],
            self.output[:batch],
            self.flush_min,
            state_pages=(
                write_pages[self.layer_groups[layer], :batch]
                if self.paged and not packed
                else None
            ),
            packed_page_bits=self.packed_page_bits,
        )

    def prepare(
        self,
        slots,
        request_slots,
        read_pages,
        write_pages,
        *,
        actual_bs,
        async_fold: bool,
    ):
        del async_fold
        batch = slots.numel()
        self.decode_slots[:batch].copy_(slots)
        self.live_pages = write_pages
        self.request_slots = request_slots
        # FI skips negative rows. Clear them once before any layer consumes the
        # output, including when a smaller live cohort reuses a captured graph.
        self.output[actual_bs:batch].zero_()
        if self.paged:
            # The captured forward sees the padded batch size.
            self.decode_slots[actual_bs:batch].zero_()
        else:
            self._prepare_bases(read_pages, write_pages, actual_bs)

    def begin_verify(self, read_pages, write_pages):
        # Metadata can be refreshed more than once without a forward. In-place
        # BF16 -> FP16 conversion must happen exactly once, at first use.
        if self.paged:
            self._prepare_bases(read_pages, write_pages, write_pages.size(1))

    def _prepare_bases(self, read_pages, write_pages, actual_bs):
        batch = write_pages.size(1)
        prepare_fp16_history(
            self.decode_slots[:batch],
            self.slot_state,
            self.bases,
            self.fi_slots,
            self.lengths[0],
            self.lengths[1],
            self.heads,
            self.selected,
            read_pages,
            write_pages,
            self.state_addresses,
            self.state_strides,
            self.group_indices,
            self.state,
            actual_bs,
            paged_shape=self.geometry[1:] if self.paged else None,
            # FI does not need the Triton replay row map. Keep fi_slots
            # unchanged for the acceptance and publication kernels.
            packed_rows=(
                (self.rows, self.packed_page_bits)
                if self.packed_page_bits is not None
                else None
            ),
        )

    def skip_round(self, batch):
        # FI selects rows by these slots rather than by the padded state pages,
        # so slots left by an earlier round would be verified and flushed again.
        if self.paged:
            self.decode_slots[:batch].zero_()
        self.fi_slots[:batch].fill_(-1)
        self.output[:batch].zero_()

    def _publish(
        self, layers, slots, pages, heads, *, source_pages=None, gathered=None
    ):
        publish_fp16_history(
            None if self.paged else self.state[layers],
            self.keys[layers],
            self.updates[layers],
            self.gates[layers],
            lengths=self.slot_state[:, 0],
            bases=self.bases,
            slots=slots,
            pages=pages,
            source_pages=source_pages if self.paged else None,
            state_addresses=self.state_addresses[layers],
            state_row_strides=self.state_strides[layers],
            group_indices=self.group_indices[layers],
            selected=self.selected,
            gathered=gathered,
        )
        gdn_retained_conv_writeback(
            self.ring[layers],
            slots=slots,
            heads=heads,
            pages=pages,
            selected=self.selected,
            conv_addresses=self.conv_addresses[layers],
            conv_strides=self.conv_strides[layers],
            group_indices=self.group_indices[layers],
            taps=self.taps,
        )

    def commit(self, accepted, stopped):
        if self.live_pages is None or self.request_slots is None:
            raise RuntimeError("retained GDN commit requires a prepared round")
        n = accepted.numel()
        accept_fp16_history(
            self.fi_slots,
            self.request_slots,
            accepted.contiguous(),
            stopped,
            self.lengths[0],
            self.lengths[1],
            self.heads,
            self.slot_state,
            self.bases,
            self.selected,
            self.verify_width,
            self.taps,
            self.flush_min,
        )
        self._publish(
            slice(None), self.decode_slots[:n], self.live_pages[:, :n], self.heads[:n]
        )
        self.live_pages = None
        self.request_slots = None

    def materialize(self, read_pages, write_pages, slots):
        heads = self.slot_state[:, 1].index_select(0, slots)
        select_history_rows(heads > 0, self.selected)
        self._publish(slice(None), slots, write_pages, heads, source_pages=read_pages)
        self.slot_state.index_fill_(0, slots, 0)

    def prepare_prefill(
        self, layer, initial, has_history, conv, live_pages, slots, *, source_pages
    ):
        heads = self.slot_state[:, 1].index_select(0, slots)
        active = (heads > 0) & (live_pages > 0)
        if self.paged:
            active &= source_pages > 0
        select_history_rows(active, self.selected)
        self._publish(
            slice(layer, layer + 1),
            slots,
            live_pages.expand(self.group_count, -1),
            heads,
            source_pages=source_pages.expand(self.group_count, -1),
            gathered=initial,
        )
        has_history.logical_or_(active)
