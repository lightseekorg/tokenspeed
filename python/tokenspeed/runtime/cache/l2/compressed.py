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

"""Shared layout and transfer ordering for compressed L2 prefixes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.kvcache.host_transfer import BlockTransferBatch

from tokenspeed.runtime.cache.l2.prefix import (
    PrefixLoad,
    PrefixWrite,
    RawPrefix,
    TransferRows,
)
from tokenspeed.runtime.utils import get_device_module
from tokenspeed.runtime.utils.host_sync import host_to_device

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.kvcache.host_transfer import HostTransferGeometry

    from tokenspeed.runtime.cache.host_storage import HostCachePlan, HostCacheStorage
    from tokenspeed.runtime.cache.l2.huffman.config import HuffmanConfig
    from tokenspeed.runtime.cache.l2.huffman.storage import HostTailBinding
    from tokenspeed.runtime.cache.l2.kv4 import KV4Config
    from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )


def plan_compressed_prefix(
    config: HuffmanConfig | KV4Config, plan: HostCachePlan, *, total_parents: int
) -> Callable[..., CompressedPrefix]:
    """Select the builder and check Huffman capacity before pinning Host memory."""
    from tokenspeed.runtime.cache.l2.huffman.config import HuffmanConfig

    if isinstance(config, HuffmanConfig):
        from tokenspeed.runtime.cache.l2.huffman.prefix import HuffmanPrefix

        capacity = config.capacity(plan, total_parents=total_parents)
        return partial(HuffmanPrefix, config=config, capacity=capacity)

    from tokenspeed.runtime.cache.l2.kv4 import KV4Config, KV4Prefix

    if isinstance(config, KV4Config):
        return partial(KV4Prefix, config=config)
    raise TypeError(f"unsupported prefix compression: {type(config)}")


def kv_fields(layout: CacheTransferLayout, group_index: int, field_bytes: int):
    """Return the byte arena, its K/V consumers and their field offsets and strides."""
    if not 0 <= group_index < len(layout.groups):
        raise ValueError("invalid K/V group index")
    group = layout.groups[group_index]
    blocks = layout.num_lcm_blocks * group.cache_blocks_per_lcm_block
    fields = {f.field_id: f for f in group.fields}
    consumers = []
    rows = [[], []]
    for i, names in enumerate(layout.consumers):
        selected = {name for name in names if name in fields}
        if not selected:
            continue
        keys = [name for name in selected if name.endswith(".k")]
        if len(keys) != 1 or selected != {keys[0], keys[0][:-1] + "v"}:
            raise ValueError("expected one K/V pair per consumer")
        consumers.append(i)
        for row, kind in zip(rows, ("k", "v"), strict=True):
            f = fields[keys[0][:-1] + kind]
            if (
                f.payload_bytes != field_bytes
                or f.device_buffer_index != group.fields[0].device_buffer_index
            ):
                raise ValueError("expected equal K/V fields in one arena")
            row.append((f.device_block_zero_offset_bytes, f.block_stride_bytes))
    arena = layout.buffers[group.fields[0].device_buffer_index]
    if (
        not isinstance(arena, torch.Tensor)
        or arena.dtype != torch.uint8
        or arena.ndim != 1
        or not arena.is_contiguous()
        or any(
            base + blocks * stride + field_bytes > arena.numel()
            for row in rows
            for base, stride in row
        )
    ):
        raise ValueError("K/V fields must fit in a contiguous byte arena")
    return arena, tuple(consumers), rows


def _group_rows(rows: TransferRows, num_groups: int) -> BlockTransferBatch:
    """Bucket translated restore triples in the same order as columnar L2 loads."""
    if isinstance(rows, BlockTransferBatch):
        return rows
    devices = [[] for _ in range(num_groups)]
    hosts = [[] for _ in range(num_groups)]
    for group, device, host in rows:
        devices[group].append(device)
        hosts[group].append(host)
    return BlockTransferBatch.from_group_pairs(devices, hosts)


class CompressedPrefix(ABC):
    """One compressed K/V group. All other groups use the ordinary transfer lane."""

    requires_kernel = True
    codec: str
    _consumers: tuple[int, ...]

    def __init__(
        self,
        layout: CacheTransferLayout,
        storage: HostCacheStorage,
        *,
        group_index: int,
        packing: int,
        geometry: HostTransferGeometry,
        backend: str,
        memory_saver: TorchMemorySaverAdapter,
    ):
        if tuple(g.group_id for g in layout.groups) != storage.group_ids:
            raise ValueError("prefix group layout mismatch")
        self.binding: HostTailBinding | None = None
        self.group_index = group_index
        self.group_packing = tuple(
            packing if i == group_index else p
            for i, p in enumerate(storage.group_packing)
        )
        self._raw = RawPrefix(layout, storage, geometry=geometry, backend=backend)
        self._saver = memory_saver
        buffer_id = layout.groups[group_index].fields[0].device_buffer_index
        self._device = layout.buffers[buffer_id].device
        self._consumer_count = len(layout.consumers)
        self._limits = tuple(
            (
                g.cache_blocks_per_lcm_block * layout.num_lcm_blocks,
                p * storage.num_host_lcm_blocks,
            )
            for g, p in zip(layout.groups, self.group_packing, strict=True)
        )

    def _split(self, rows: TransferRows) -> tuple[BlockTransferBatch, np.ndarray]:
        """Separate ordinary transfers from the compressed (Device, Host) pairs."""
        batch = _group_rows(rows, len(self._limits))
        devices, hosts = list(batch.device_groups), list(batch.host_groups)
        for dev, host, (device_limit, host_limit) in zip(
            devices, hosts, self._limits, strict=True
        ):
            if np.any(
                (dev < 1) | (dev > device_limit) | (host < 1) | (host > host_limit)
            ):
                raise ValueError("block outside prefix transfer layout")
        i = self.group_index
        pairs = np.column_stack((devices[i], hosts[i]))
        devices[i], hosts[i] = devices[i][:0], hosts[i][:0]
        return BlockTransferBatch.from_group_pairs(devices, hosts), pairs

    def _upload(self, array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        with self._saver.named_region("cache_transfer"):
            return host_to_device(
                torch.from_numpy(array), dtype=dtype, device=self._device
            )

    def _write_ordinary(self, ordinary, lane, stream):
        if ordinary:
            self._raw.write_back(ordinary, lane, stream, prerequisite_stream=None)

    def _load_ordinary(self, ordinary, lane, stream, layer_ready):
        if ordinary:
            self._raw.restore(ordinary, lane, stream)
        layer_ready(self._consumers[0] - 1)

    @abstractmethod
    def _write(self, ordinary, pairs, lane, stream) -> Callable[[], None] | None:
        """Enqueue the batch and return optional feedback for the write fence."""

    @abstractmethod
    def _read(self, ordinary, pairs, lane, stream, layer_ready) -> None:
        """Resolve any overflow slots before moving ordinary and compressed pages."""

    def write_back(self, rows, lane, stream, *, prerequisite_stream) -> PrefixWrite:
        ordinary, pairs = self._split(rows)
        stream.wait_stream(prerequisite_stream)
        device = get_device_module()
        try:
            with device.stream(stream):
                report = self._write(ordinary, pairs, lane, stream)
                finish = device.Event()
                finish.record(stream)
            return PrefixWrite(finish, report)
        except BaseException:
            # A partial launch may still be reading device pages.
            stream.synchronize()
            raise

    def prepare_load(self, rows, lane, stream) -> PrefixLoad:
        def submit(events):
            self._load(rows, lane, stream, lambda i: events[i].record(stream))

        return PrefixLoad(self.codec, True, None, submit)

    def restore(self, rows, lane, stream) -> None:
        self._load(rows, lane, stream, lambda _: None)

    def _load(self, rows, lane, stream, layer_ready):
        ordinary, pairs = self._split(rows)

        # Include gaps between K/V consumers and the final whole-graph fence.
        next_layer = 0

        def publish_through(layer: int) -> None:
            nonlocal next_layer
            while next_layer <= layer:
                layer_ready(next_layer)
                next_layer += 1

        with get_device_module().stream(stream):
            self._read(ordinary, pairs, lane, stream, publish_through)
            publish_through(self._consumer_count - 1)
