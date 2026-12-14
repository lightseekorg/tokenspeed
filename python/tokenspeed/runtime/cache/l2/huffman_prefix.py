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

"""Host prefix transfers with one compressed group in a shared parent pool."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.kvcache.host_transfer import BlockTransferBatch

from tokenspeed.runtime.cache.host_storage import HostCacheStorage
from tokenspeed.runtime.cache.l2.huffman import HuffmanTables
from tokenspeed.runtime.cache.l2.huffman_pool import HuffmanPool, OnlineCalibration
from tokenspeed.runtime.cache.l2.huffman_storage import HuffmanLayout
from tokenspeed.runtime.cache.transfer.lanes import (
    HostTransferLane,
    build_transfer_geometry,
)
from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout
from tokenspeed.runtime.utils import get_device_module
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed_engine._host import scheduler as native
    from tokenspeed_engine.scheduler import SchedulerConfig

device_module = get_device_module()


@dataclass(frozen=True, slots=True)
class HuffmanConfig:
    """Storage and transfer geometry for a single full-history group."""

    group_id: str
    parts: int
    slot_bytes: int
    tail_count: int
    alignment: int
    channels: int
    tokens_per_page: int
    calibration: OnlineCalibration | HuffmanTables
    chunk_blocks: int
    layers_per_chunk: int


@dataclass(frozen=True, slots=True)
class PrefixWrite:
    """The source reuse fence and unpublished overflow reservations of one D2H."""

    finish: device_module.Event
    blocks: np.ndarray
    reservation: native.HostTailWrite


class HuffmanPrefix:
    """Move rank-local prefix batches. The caller holds block ownership until ACK.

    The allocation is exclusively this pool's. Keep snapshots on their own raw
    allocation. Submit each direction on a single ordered stream, after its
    input dependencies, and wait for a write's fence before source reuse.
    """

    def __init__(
        self,
        layout: CacheTransferLayout,
        storage: HostCacheStorage,
        *,
        config: HuffmanConfig,
        memory_saver: TorchMemorySaverAdapter,
    ):
        group_index = storage.group_ids.index(config.group_id)
        if tuple(g.group_id for g in layout.groups) != storage.group_ids:
            raise ValueError("prefix group layout mismatch")
        self.group_index = group_index
        self.capacity = HuffmanLayout.plan(
            total_parents=storage.num_host_lcm_blocks,
            parent_bytes=storage.host_lcm_block_bytes,
            block_bytes=sum(f.payload_bytes for f in layout.groups[group_index].fields),
            parts=config.parts,
            slot_bytes=config.slot_bytes,
            tail_count=config.tail_count,
            alignment=config.alignment,
        )
        slots, tails = self.capacity.views(storage.host_buffer)
        self.group_packing = tuple(
            self.capacity.packing if i == group_index else p
            for i, p in enumerate(storage.group_packing)
        )
        self._tails: native.HostTailPool | None = None
        self._saver = memory_saver
        self._layout = layout
        self._storage = storage
        self._pool = HuffmanPool(
            layout,
            group_index=group_index,
            channels=config.channels,
            tokens_per_page=config.tokens_per_page,
            calibration=config.calibration,
            chunk_blocks=config.chunk_blocks,
            layers_per_chunk=config.layers_per_chunk,
            host_slots=slots,
            host_tails=tails,
            memory_saver=memory_saver,
        )
        self._writer = HostTransferLane(memory_saver)
        self._reader = HostTransferLane(memory_saver)
        with memory_saver.named_region("cache_transfer"):
            self.ordinary_geometry = build_transfer_geometry(
                layout, storage, io_backend="kernel"
            )

    def configure_scheduler(self, config: SchedulerConfig) -> None:
        """Advertise only usable L2 parents and preserve the raw snapshot layout."""
        if (
            tuple(group.group_id for group in config.cache_groups)
            != self._storage.group_ids
        ):
            raise ValueError("scheduler and Host prefix group order disagree")
        config.num_host_pages = self.capacity.parents + 1
        config.host_group_packing = list(self.group_packing)
        if config.num_snapshot_pages > 1:
            config.snapshot_group_packing = list(self._storage.group_packing)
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

    def warmup(self) -> None:
        """Warm the codec on the current stream while Host blocks are unassigned."""
        with self._saver.named_region("cache_transfer"):
            self._pool.warmup()

    def _split(self, batch: BlockTransferBatch):
        # Check all local coordinates against the reduced prefix capacity
        # before touching the shared allocation, including ordinary groups.
        ordinary_host = list(batch.host_groups)
        ordinary_device = list(batch.device_groups)
        for host, dev, packing, group in zip(
            batch.host_groups,
            batch.device_groups,
            self.group_packing,
            self._layout.groups,
            strict=True,
        ):
            if (
                np.any(host < 1)
                or np.any(host > packing * self.capacity.parents)
                or np.any(dev < 1)
                or np.any(
                    dev > group.cache_blocks_per_lcm_block * self._layout.num_lcm_blocks
                )
            ):
                raise ValueError("block outside prefix transfer layout")
        i = self.group_index
        ordinary_host[i] = ordinary_host[i][:0]
        ordinary_device[i] = ordinary_device[i][:0]
        return BlockTransferBatch.from_group_pairs(ordinary_device, ordinary_host)

    def _upload(self, batch: BlockTransferBatch, ids: np.ndarray):
        i = self.group_index
        pairs = np.column_stack((batch.device_groups[i], batch.host_groups[i]))
        device = self._pool.arena.device
        with self._saver.named_region("cache_transfer"):
            return (
                torch.from_numpy(pairs).to(device, non_blocking=True),
                torch.from_numpy(ids).to(device, non_blocking=True),
            )

    def _transfer(self, ordinary: BlockTransferBatch, stream, *, write: bool) -> None:
        if ordinary:
            submit = self._writer.start_d2h if write else self._reader.start_h2d
            submit(
                ordinary,
                device_buffers=self._layout.buffers,
                host_buffer=self._storage.host_buffer,
                geometry=self.ordinary_geometry,
                stream=stream,
                prerequisite_stream=None,
                backend="triton",
            )

    def write_back(self, batch: BlockTransferBatch, stream) -> PrefixWrite:
        """Submit a granted write. A launch failure must not produce a store ACK."""
        ordinary = self._split(batch)
        blocks = batch.host_groups[self.group_index].copy()
        ticket = self.tails.begin_write(blocks.tolist())
        try:
            with device_module.stream(stream):
                self._transfer(ordinary, stream, write=True)
                if blocks.size:
                    pairs, ids = self._upload(
                        batch, np.asarray(ticket.ids, dtype=np.int32)
                    )
                    self._pool.write_back(pairs, ids)
                finish = device_module.Event()
                finish.record(stream)
            return PrefixWrite(finish, blocks, ticket)
        except BaseException:
            # Even a partial launch can still be reading Device sources.
            stream.synchronize()
            raise

    def complete_write(self, write: PrefixWrite) -> None:
        """Report the spill mask once after the fence, before the scheduler ACK."""
        parent, child = np.divmod(write.blocks - 1, self.capacity.packing)
        words = self._pool.host_slots.numpy()[parent, child, :, 0]
        if np.any(words < 0) or np.any(words > self.capacity.slot_bytes // 4):
            raise ValueError("invalid Host slot lengths")
        self.tails.report(
            write.reservation, (words == 0).astype(np.uint8).ravel().tolist()
        )

    def load(
        self, batch: BlockTransferBatch, stream, *, layer_ready: Callable[[int], None]
    ):
        """Restore all groups and return the event protecting the Host sources."""
        ordinary = self._split(batch)
        ids = np.asarray(
            self.tails.read_ids(batch.host_groups[self.group_index].tolist()),
            dtype=np.int32,
        )
        with device_module.stream(stream):
            self._transfer(ordinary, stream, write=False)
            # The last consumer's event also fences whole-graph replay.
            # Even consumers without K/V must therefore publish in order.
            next_layer = 0

            def publish_through(layer: int) -> None:
                nonlocal next_layer
                while next_layer <= layer:
                    layer_ready(next_layer)
                    next_layer += 1

            if ids.size:
                publish_through(self._pool.consumers[0] - 1)
                pairs, device_ids = self._upload(batch, ids)
                self._pool.load(pairs, device_ids, layer_ready=publish_through)
            publish_through(len(self._layout.consumers) - 1)
            finish = device_module.Event()
            finish.record(stream)
            return finish
