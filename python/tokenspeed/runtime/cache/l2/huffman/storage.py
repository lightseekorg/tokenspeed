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
    """One prefix pool split into mixed parents and a fixed byte range for tails."""

    parent_bytes: int
    parents: int
    parts: int
    slot_bytes: int
    tail_bytes: int
    tail_stride: int
    tail_count: int

    @classmethod
    def plan(
        cls,
        *,
        total_parents: int,
        parent_bytes: int,
        block_bytes: int,
        parts: int,
        slot_bytes: int,
        tail_count: int,
        alignment: int,
    ) -> HuffmanLayout:
        """Charge all tail storage against the supplied Host budget, including padding."""
        if (
            min(
                total_parents,
                parent_bytes,
                block_bytes,
                parts,
                slot_bytes,
                tail_count,
                alignment,
            )
            <= 0
            or block_bytes % parts
        ):
            raise ValueError("expected positive dimensions and whole codec pages")
        if parent_bytes % alignment or slot_bytes % alignment or alignment % 4:
            raise ValueError("Host rows require word-aligned slots and parents")
        tail_bytes = block_bytes // parts - slot_bytes + 4
        if tail_bytes < 4 or slot_bytes * parts > parent_bytes or tail_count < parts:
            raise ValueError("invalid Host head or tail capacity")
        stride = (tail_bytes + alignment - 1) // alignment * alignment
        tail_parents = (stride * tail_count + parent_bytes - 1) // parent_bytes
        parents = total_parents - tail_parents
        if parents < 1:
            raise ValueError("tail reservation leaves no prefix parents")
        layout = cls(
            parent_bytes, parents, parts, slot_bytes, tail_bytes, stride, tail_count
        )
        if max(layout.blocks, tail_count) > np.iinfo(np.int32).max:
            raise OverflowError("Host block and tail IDs must fit int32")
        return layout

    @property
    def packing(self) -> int:
        return self.parent_bytes // (self.parts * self.slot_bytes)

    @property
    def blocks(self) -> int:
        return self.parents * self.packing

    def views(self, buffer):
        """Return disjoint mapped slot and tail views of the original allocation."""
        import torch

        start = self.parents * self.parent_bytes
        end = start + self.tail_count * self.tail_stride
        if (
            buffer.dtype != torch.uint8
            or not buffer.is_contiguous()
            or buffer.ndim != 1
            or not buffer.is_pinned()
            or buffer.numel() < end
        ):
            raise ValueError("expected a sufficiently large pinned byte buffer")
        heads = buffer[:start].view(self.parents, self.parent_bytes)
        heads = heads[:, : self.packing * self.parts * self.slot_bytes]
        tails = buffer[start:end].view(self.tail_count, self.tail_stride)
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
        """Advertise only usable L2 parents and preserve the raw snapshot layout."""
        if tuple(group.group_id for group in config.cache_groups) != self.group_ids:
            raise ValueError("scheduler and Host prefix group order disagree")
        if (
            config.num_host_pages != self.capacity.parents + 1
            or tuple(config.host_group_packing) != self.group_packing
        ):
            raise ValueError("scheduler and Host prefix capacity disagree")
        if config.num_snapshot_pages > 1:
            config.snapshot_group_packing = list(self.snapshot_packing)
        config.set_host_tails(
            self.group_index, self.capacity.parts, self.capacity.tail_count
        )

    def bind(self, host_tails: native.HostTailPool) -> None:
        """Bind once, before the control thread takes ownership of the scheduler."""
        if self._tails is not None:
            raise RuntimeError("Host tail pool already bound")
        if host_tails is None or (
            host_tails.group != self.group_index
            or host_tails.parts != self.capacity.parts
            or host_tails.capacity != self.capacity.tail_count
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
