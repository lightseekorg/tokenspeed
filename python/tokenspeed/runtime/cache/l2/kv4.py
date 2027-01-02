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

"""Lossy target writes and fixed-width Host pages for a single K/V group."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.kvcache.kv4 import KV4Codebook, KV4Pages, check_kv4_rows

from tokenspeed.runtime.cache.l2.compressed import CompressedPrefix, kv_fields
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import is_flat_kv_plane
from tokenspeed.runtime.utils import get_device_module

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class KV4Config:
    """One target view owns both the write table and the Host format."""

    group_id: str
    layers: tuple[int, ...]
    codebook: KV4Codebook

    @classmethod
    def from_pool(cls, pool: MHATokenToKVPool) -> KV4Config:
        """Resolve the target layers and build their shared codebook before capture."""
        history = pool.history_group_by_layer()
        groups = [
            spec.group_id
            for spec in pool.arena.cache_group_specs
            if spec.attn_kind == "full_history"
            and spec.entry_stride_tokens == 1
            and spec.shard_count == 1
            and spec.group_id in history.values()
        ]
        if len(groups) != 1:
            raise ValueError("KV4 requires one unsharded full-history K/V group")
        if pool.dtype != torch.float8_e4m3fn or "k_scale" in pool.layer_plane_bindings:
            raise ValueError("KV4 requires unit-scale E4M3 K/V")
        group_id = groups[0]
        layers = tuple(sorted(i for i, group in history.items() if group == group_id))
        for layer in layers:
            k, v = pool.get_kv_buffer(layer)
            if not all(
                is_flat_kv_plane(
                    pool.arena.plan.field(pool.layer_fields[layer, plane]).plane_id
                )
                for plane in ("k", "v")
            ):
                raise ValueError("KV4 requires flat token slots for K and V")
            check_kv4_rows(k, v)
        with pool.arena.memory_saver_adapter.named_region("cache_transfer"):
            return cls(group_id, layers, KV4Codebook.build(pool.arena.device))


def _target_pool(pool: CachePool) -> MHATokenToKVPool:
    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool

    if not isinstance(pool, MHATokenToKVPool):
        raise ValueError("KV4 requires a head K/V pool")
    return pool


def bind_kv4(pool: CachePool) -> None:
    """Install the write codebook on the target view before warmup and capture."""
    target = _target_pool(pool)
    target.kv4 = KV4Config.from_pool(target)


def get_kv4_config(pool: CachePool) -> KV4Config:
    """Use the final pool's codebook even when startup rebuilt the probe arena."""
    config = _target_pool(pool).kv4
    if config is None:
        raise RuntimeError("KV4 is not bound to the final target pool")
    return config


class KV4Prefix(CompressedPrefix):
    """Fixed-width Host slots. Only published target K/V are packed."""

    codec = "kv4"

    def __init__(
        self, layout, storage, *, config: KV4Config, geometry, backend, memory_saver
    ):
        index = storage.group_ids.index(config.group_id)
        field_bytes = layout.groups[index].fields[0].payload_bytes
        arena, consumers, rows = kv_fields(layout, index, field_bytes)
        # Target consumers precede draft consumers, even if their fields are interleaved.
        if consumers[: len(config.layers)] != config.layers:
            raise ValueError("KV4 target layers do not match the transfer layout")
        self._consumers = consumers
        parents = storage.num_host_lcm_blocks
        with memory_saver.named_region("cache_transfer"):
            fields = torch.tensor(
                list(zip(*rows, strict=True)), dtype=torch.int64, device=arena.device
            )
        self._pages = KV4Pages(
            arena,
            storage.host_buffer.view(parents, storage.host_lcm_block_bytes),
            fields,
            config.codebook,
            field_bytes,
            len(config.layers),
        )
        packing = self._pages.packing
        if packing <= storage.group_packing[index]:
            raise ValueError("KV4 does not improve Host packing for this layout")
        if parents * packing >= 2**31:
            raise OverflowError("KV4 Host block IDs must fit int32")
        super().__init__(
            layout,
            storage,
            group_index=index,
            packing=packing,
            geometry=geometry,
            backend=backend,
            memory_saver=memory_saver,
        )

        logger.info(
            f"Host KV4 L2 group={config.group_id} parents={parents} packing={packing}"
        )

    def warmup(self) -> None:
        # Both pools are unassigned. Read an initialized page before encoding.
        self._pages.host[0, : self._pages.page_bytes].zero_()
        with self._saver.named_region("cache_transfer"):
            pair = torch.ones((1, 2), dtype=torch.int64, device=self._device)
            self._pages.transfer(
                pair, first_layer=0, layer_count=len(self._consumers), write=False
            )
            self._store(pair)
        get_device_module().current_stream().synchronize()

    def shutdown(self) -> None:
        """Fixed slots have no pending calibration or background work."""

    def _write(self, ordinary, pairs, lane, stream) -> None:
        self._write_ordinary(ordinary, lane, stream)
        if len(pairs):
            self._store(self._upload(pairs, torch.int64))

    def _store(self, pairs):
        self._pages.transfer(
            pairs, first_layer=0, layer_count=len(self._consumers), write=True
        )

    def _read(self, ordinary, pairs, lane, stream, layer_ready) -> None:
        self._load_ordinary(ordinary, lane, stream, layer_ready)
        if not len(pairs):
            return
        device_pairs = self._upload(pairs, torch.int64)
        for i, consumer in enumerate(self._consumers):
            self._pages.transfer(
                device_pairs, first_layer=i, layer_count=1, write=False
            )
            layer_ready(consumer)
