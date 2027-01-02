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

import logging
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch

from tokenspeed.runtime.cache.host_storage import HostCacheStorage
from tokenspeed.runtime.cache.l2.compressed import CompressedPrefix
from tokenspeed.runtime.cache.l2.huffman.config import HuffmanConfig
from tokenspeed.runtime.cache.l2.huffman.pool import HuffmanPool
from tokenspeed.runtime.cache.l2.huffman.storage import HostTailBinding, HuffmanLayout
from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout
from tokenspeed.runtime.utils import get_device_module
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed_engine._host import scheduler as native
    from tokenspeed_kernel.ops.kvcache.host_transfer import HostTransferGeometry


logger = logging.getLogger(__name__)
device_module = get_device_module()


class HuffmanPrefix(CompressedPrefix):
    """Move rank-local prefix batches. The caller holds block ownership until ACK.

    The allocation is exclusively this pool's. Keep snapshots on their own raw
    allocation. Submit each direction on a single ordered stream, after its
    input dependencies, and wait for a write's fence before source reuse.
    """

    codec = "huffman"

    def __init__(
        self,
        layout: CacheTransferLayout,
        storage: HostCacheStorage,
        *,
        config: HuffmanConfig,
        capacity: HuffmanLayout,
        geometry: HostTransferGeometry,
        backend: str,
        memory_saver: TorchMemorySaverAdapter,
    ):
        group_index = storage.group_ids.index(config.group_id)

        super().__init__(
            layout,
            storage,
            group_index=group_index,
            packing=capacity.packing,
            geometry=geometry,
            backend=backend,
            memory_saver=memory_saver,
        )
        self.capacity = capacity
        slots, tails = self.capacity.views(storage.host_buffer)
        self.binding = HostTailBinding(
            group_index=group_index,
            capacity=self.capacity,
            group_ids=storage.group_ids,
            group_packing=self.group_packing,
            snapshot_packing=storage.group_packing,
        )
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
        self._consumers = self._pool.consumers
        logger.info(
            f"Host Huffman L2 group={config.group_id} "
            f"parents={capacity.parents} packing={capacity.packing} "
            f"parts={config.parts} slot_bytes={config.slot_bytes} "
            f"tail_slots_per_parent={capacity.tail_slots_per_parent} "
            f"chunk_blocks={config.chunk_blocks} "
            f"calibration={type(config.calibration).__name__}"
        )

    def warmup(self) -> None:
        """Warm the codec on the current stream while Host blocks are unassigned."""
        with self._saver.named_region("cache_transfer"):
            # No blocks have been allocated yet. Keep warmup tails
            # beyond the first parent containing the dummy KV block.
            start = -(-self.capacity.parent_bytes // self.capacity.tail_stride)
            self._pool.warmup(first_tail_row=start)
        device_module.current_stream().synchronize()

    def shutdown(self) -> None:
        self._pool.finish_calibration()

    def _tail_ids(self, ids) -> torch.Tensor:
        rows = self.capacity.tail_row_ids(np.asarray(ids, dtype=np.int32))
        return self._upload(rows, torch.int32)

    def _write(self, ordinary, pairs, lane, stream):
        # Own the Host IDs until the asynchronous spill report has run.
        blocks = pairs[:, 1].copy()
        ticket = self.binding.tails.begin_write(blocks.tolist())
        self._write_ordinary(ordinary, lane, stream)
        if len(pairs):
            self._pool.write_back(
                self._upload(pairs, torch.int64), self._tail_ids(ticket.ids)
            )
        return partial(self._report_spills, blocks, ticket)

    def _report_spills(
        self, blocks: np.ndarray, reservation: native.HostTailWrite
    ) -> None:
        """Report the spill mask once after the fence, before the scheduler ACK."""
        parent, child = np.divmod(blocks - 1, self.capacity.packing)
        words = self._pool.host_slots.numpy()[parent, child, :, 0]
        if np.any(words < 0) or np.any(words > self.capacity.slot_bytes // 4):
            raise ValueError("invalid Host slot lengths")
        self.binding.tails.report(
            reservation, (words == 0).astype(np.uint8).ravel().tolist()
        )

    def _read(self, ordinary, pairs, lane, stream, layer_ready) -> None:
        ids = self.binding.tails.read_ids(pairs[:, 1].tolist())
        self._load_ordinary(ordinary, lane, stream, layer_ready)
        if len(pairs):
            self._pool.load(
                self._upload(pairs, torch.int64),
                self._tail_ids(ids),
                layer_ready=layer_ready,
            )
