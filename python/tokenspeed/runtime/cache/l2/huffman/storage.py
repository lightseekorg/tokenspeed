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

"""Host prefix capacity and disjoint storage for raw Huffman overflow pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tokenspeed_engine._host import scheduler as native
    from tokenspeed_engine.scheduler import SchedulerConfig


@dataclass(frozen=True, slots=True)
class HuffmanLayout:
    """Packing for prefix blocks and overflow slots in one shared Host allocation."""

    parent_bytes: int
    parents: int
    parts: int
    slot_bytes: int
    tail_bytes: int
    tail_stride: int
    tail_slots_per_parent: int

    @classmethod
    def plan(
        cls,
        *,
        total_parents: int,
        parent_bytes: int,
        block_bytes: int,
        parts: int,
        slot_bytes: int,
        alignment: int,
    ) -> HuffmanLayout:
        """Derive both packing factors from the shared Host parent size."""
        if (
            min(
                total_parents,
                parent_bytes,
                block_bytes,
                parts,
                slot_bytes,
                alignment,
            )
            <= 0
            or block_bytes % parts
        ):
            raise ValueError("expected positive dimensions and whole codec pages")
        if parent_bytes % alignment or slot_bytes % alignment or alignment % 4:
            raise ValueError("Host rows require word-aligned slots and parents")
        tail_bytes = block_bytes // parts - slot_bytes + 4
        if tail_bytes < 4 or slot_bytes * parts > parent_bytes:
            raise ValueError("invalid Host head or tail capacity")
        stride = (tail_bytes + alignment - 1) // alignment * alignment
        # A flat kernel row may straddle a parent boundary. Skip it, so
        # every assigned tail fits wholly inside its own LCM parent.
        if stride > parent_bytes:
            raise ValueError("a Host tail must fit in one parent")
        if stride * 2 > parent_bytes:
            stride = parent_bytes
        slots, remainder = divmod(parent_bytes, stride)
        tail_slots_per_parent = slots - int(remainder != 0)
        if (total_parents - 1) * tail_slots_per_parent < parts:
            raise ValueError("Host L2 cannot place one KV block and its tails")
        layout = cls(
            parent_bytes,
            total_parents,
            parts,
            slot_bytes,
            tail_bytes,
            stride,
            tail_slots_per_parent,
        )
        if max(layout.blocks, layout.tail_rows) > np.iinfo(np.int32).max:
            raise OverflowError("Host block and tail IDs must fit int32")
        return layout

    @property
    def packing(self) -> int:
        return self.parent_bytes // (self.parts * self.slot_bytes)

    @property
    def blocks(self) -> int:
        return self.parents * self.packing

    @property
    def tail_rows(self) -> int:
        return self.parents * self.parent_bytes // self.tail_stride

    def tail_row_ids(self, ids: np.ndarray) -> np.ndarray:
        """Map zero-based scheduler IDs to complete rows in the flat transfer view."""
        if self.parent_bytes % self.tail_stride == 0:
            return ids
        parents, slots = np.divmod(ids.astype(np.int64), self.tail_slots_per_parent)
        first = -((-parents * self.parent_bytes) // self.tail_stride)
        return np.where(ids < 0, -1, first + slots).astype(np.int32)

    def views(self, buffer):
        """Return two views whose active parents are disjoint by scheduler ownership."""
        import torch

        end = self.parents * self.parent_bytes
        if (
            buffer.dtype != torch.uint8
            or not buffer.is_contiguous()
            or buffer.ndim != 1
            or not buffer.is_pinned()
            or buffer.numel() < end
        ):
            raise ValueError("expected a sufficiently large pinned byte buffer")
        heads = buffer[:end].view(self.parents, self.parent_bytes)
        heads = heads[:, : self.packing * self.parts * self.slot_bytes]
        tails = buffer[: self.tail_rows * self.tail_stride].view(
            self.tail_rows, self.tail_stride
        )
        return (
            heads.view(torch.int32).view(self.parents, self.packing, self.parts, -1),
            tails[:, : self.tail_bytes],
        )


@dataclass(slots=True)
class HostTailBinding:
    """CPU-only startup exchange between the Host pool and the native scheduler."""

    group_index: int
    capacity: HuffmanLayout
    group_ids: tuple[str, ...]
    group_packing: tuple[int, ...]
    snapshot_packing: tuple[int, ...]
    _tails: native.HostTailPool | None = field(init=False, default=None)

    def configure_scheduler(self, config: SchedulerConfig) -> None:
        """Advertise shared L2 parents and preserve the raw snapshot layout."""
        if tuple(group.group_id for group in config.cache_groups) != self.group_ids:
            raise ValueError("scheduler and Host prefix group order disagree")
        if (
            config.num_host_pages != self.capacity.parents + 1
            or tuple(config.host_group_packing) != self.group_packing
        ):
            raise ValueError("scheduler and Host prefix capacity disagree")
        # Standalone schedulers may not have received the rank's snapshot layout.
        if config.num_snapshot_pages > 1:
            if not config.snapshot_group_packing:
                config.snapshot_group_packing = list(self.snapshot_packing)
            elif tuple(config.snapshot_group_packing) != self.snapshot_packing:
                raise ValueError("scheduler and Host snapshot packing disagree")
        config.set_host_tails(
            group=self.group_index,
            parts=self.capacity.parts,
            tail_slots_per_parent=self.capacity.tail_slots_per_parent,
        )

    def bind(self, host_tails: native.HostTailPool) -> None:
        """Bind once, before the control thread takes ownership of the scheduler."""
        if self._tails is not None:
            raise RuntimeError("Host tail pool already bound")
        if host_tails is None or (
            host_tails.group != self.group_index
            or host_tails.parts != self.capacity.parts
            or host_tails.tail_slots_per_parent != self.capacity.tail_slots_per_parent
            or host_tails.parents != self.capacity.parents
            or tuple(host_tails.packing) != self.group_packing
        ):
            raise ValueError("scheduler and Host prefix geometry disagree")
        self._tails = host_tails

    @property
    def tails(self) -> native.HostTailPool:
        if self._tails is None:
            raise RuntimeError("Host tail pool must be bound before transfers")
        return self._tails
