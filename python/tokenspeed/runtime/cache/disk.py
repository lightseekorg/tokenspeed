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

"""The Disk tier's startup settings (``docs/rfcs/0006-disk-tier.md``): the
scheduler's limits and the engine host's file and executor settings, resolved
once from the server arguments and the Host pool's geometry.

The Disk pool packs like the Host pool, so a Disk block id maps to a file
offset as a Host block id maps to a Host pool offset; the Host layout is
then aligned to ``DIRECT_IO_ALIGNMENT`` (``host_storage.py``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.transfer.ownership import BlockOwnerTranslation


# The direct-I/O alignment of every offset, address and length (``ts_disk::ALIGNMENT``).
DIRECT_IO_ALIGNMENT = 4096


def host_block_alignment(server_args) -> int:
    """The alignment the Host layout keeps: the direct-I/O one with a Disk
    tier, 1 without."""
    return DIRECT_IO_ALIGNMENT if server_args.disk_tier_paths is not None else 1


@dataclass(frozen=True, slots=True)
class DiskTierTuning:
    """``--disk-tier-config``: the Disk tier's tuning, each key optional.

    Attributes:
        queue_depth: Requests in flight on the drive; with psync, threads.
        write_queue_depth: Of those, at most this many cleaning writes.
        max_io_bytes: Longer ranges are issued as several requests.
        max_operations: Disk operations in flight, reads and writes.
        max_blocks_per_operation: Blocks one operation moves, from 1 to 1,048,576.
        host_blocks_fraction: The share of Host L2 blocks Disk operations
            may hold at once, counted in the densest group's blocks.
        write_host_blocks_fraction: Of those, the share cleaning writes may
            hold concurrently.
        clean_reserve_fraction: Optional share of Host L2 blocks to maintain as
            clean (Disk-backed or empty) reserve in (0, 1]. When None (default),
            falls back to the watermark derived from `max_write_host_blocks`
            (`host_blocks_fraction * write_host_blocks_fraction`). When set,
            background cleaning runs whenever clean + empty Host parents fall
            below this watermark and may burst up to `max(1, max_operations / 2)`
            concurrent writes when no read is in flight and fewer than 10% of
            Host parents are empty.
        max_queued_cleanings: Retained for configuration compatibility;
            cleaning discovers dirty Host entries directly from residency
            under both GDS and LRU.
        min_prefetch_tokens: The fewest tokens past the local hit worth a
            prefetch.
        wait_timeout_ms: How long a request waits for its prefetch.
        ready_timeout_ms: How long a finished prefetch is held for it.
        push_ring_mb: With peer sharing, the staging ring a peer push reads
            Disk blocks into, in MB, rounded up to whole blocks.
        min_clean_tokens: Minimum prefix branch length (in tokens) required to
            clean a Host tip to Disk when the branch length is known; 0 disables
            the length filter.
        require_reuse_for_cleaning: When True, skip cleaning Host tips that were
            never reused after initial publication.
    """

    queue_depth: int = 32
    write_queue_depth: int = 8
    max_io_bytes: int = 4 << 20
    max_operations: int = 16
    max_blocks_per_operation: int = 4096
    host_blocks_fraction: float = 0.25
    write_host_blocks_fraction: float = 0.5
    clean_reserve_fraction: float | None = None
    max_queued_cleanings: int = 1 << 16
    min_prefetch_tokens: int = 256
    wait_timeout_ms: int = 10000
    ready_timeout_ms: int = 5000
    push_ring_mb: int = 512
    min_clean_tokens: int = 0
    require_reuse_for_cleaning: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("queue_depth", self.queue_depth),
            ("write_queue_depth", self.write_queue_depth),
            ("max_io_bytes", self.max_io_bytes),
            ("max_operations", self.max_operations),
            ("max_blocks_per_operation", self.max_blocks_per_operation),
            ("max_queued_cleanings", self.max_queued_cleanings),
            ("min_prefetch_tokens", self.min_prefetch_tokens),
            ("wait_timeout_ms", self.wait_timeout_ms),
            ("ready_timeout_ms", self.ready_timeout_ms),
            ("push_ring_mb", self.push_ring_mb),
            ("min_clean_tokens", self.min_clean_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if not 1 <= self.max_blocks_per_operation <= (1 << 20):
            raise ValueError("max_blocks_per_operation must be in [1, 1048576]")
        for name, value in (
            ("host_blocks_fraction", self.host_blocks_fraction),
            ("write_host_blocks_fraction", self.write_host_blocks_fraction),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value <= 1
            ):
                raise ValueError(f"{name} must be a number in (0, 1]")
        if self.clean_reserve_fraction is not None and (
            isinstance(self.clean_reserve_fraction, bool)
            or not isinstance(self.clean_reserve_fraction, (int, float))
            or not 0 < self.clean_reserve_fraction <= 1
        ):
            raise ValueError("clean_reserve_fraction must be a number in (0, 1]")
        if not isinstance(self.require_reuse_for_cleaning, bool):
            raise ValueError("require_reuse_for_cleaning must be a boolean")

    @classmethod
    def from_json(cls, text: str | None) -> DiskTierTuning:
        """Parse ``--disk-tier-config``; an unknown key is refused."""
        if text is None:
            return cls()
        values = json.loads(text)
        if not isinstance(values, dict):
            raise ValueError("--disk-tier-config must be a JSON object")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown --disk-tier-config keys: {sorted(unknown)}")
        tuning = cls(**values)
        if not 0 < tuning.write_queue_depth <= tuning.queue_depth:
            raise ValueError("write_queue_depth must be in [1, queue_depth]")
        if tuning.max_io_bytes <= 0 or tuning.max_io_bytes % DIRECT_IO_ALIGNMENT:
            raise ValueError(
                f"max_io_bytes must be a positive multiple of {DIRECT_IO_ALIGNMENT}"
            )
        if tuning.push_ring_mb <= 0:
            raise ValueError("push_ring_mb must be positive")
        if tuning.min_clean_tokens < 0:
            raise ValueError("min_clean_tokens must be non-negative")
        return tuning


def num_disk_lcm_blocks(server_args, host_lcm_block_bytes: int) -> int:
    """The Disk pool's parents per rank: the size over the Host parent."""
    return int(server_args.disk_tier_size_gb * 1e9) // host_lcm_block_bytes


def disk_scheduler_config(tuning: DiskTierTuning, *, num_host_blocks: int):
    """The scheduler's ``DiskConfig``.

    Args:
        tuning: ``--disk-tier-config``.
        num_host_blocks: The Host pool's blocks in its densest group: its
            parents, the null block excluded, times that group's packing
            (``SchedulerConfig::host_group_packing``). A hybrid model's
            prefetch must hold every KV page under the State checkpoint it
            reaches, so the shares are of blocks, not parents.
    """
    from tokenspeed_engine.scheduler import DiskConfig

    max_host_blocks = max(1, int(num_host_blocks * tuning.host_blocks_fraction))
    clean_reserve_host_blocks = (
        max(1, int(num_host_blocks * tuning.clean_reserve_fraction))
        if tuning.clean_reserve_fraction is not None
        else 0
    )
    return DiskConfig(
        max_operations=tuning.max_operations,
        max_blocks_per_operation=tuning.max_blocks_per_operation,
        max_host_blocks=max_host_blocks,
        max_write_host_blocks=max(
            1, int(max_host_blocks * tuning.write_host_blocks_fraction)
        ),
        max_queued_cleanings=tuning.max_queued_cleanings,
        min_prefetch_tokens=tuning.min_prefetch_tokens,
        wait_timeout_us=tuning.wait_timeout_ms * 1000,
        ready_timeout_us=tuning.ready_timeout_ms * 1000,
        min_clean_tokens=tuning.min_clean_tokens,
        require_reuse_for_cleaning=tuning.require_reuse_for_cleaning,
        clean_reserve_host_blocks=clean_reserve_host_blocks,
    )


@dataclass(frozen=True, slots=True)
class DiskSettings:
    """What the engine host starts this rank's Disk tier from.

    Attributes:
        file: This rank's file.
        file_bytes: Its size, the Disk pool's.
        backend: ``"io_uring"`` or ``"psync"``.
        queue_depth: Requests in flight; with psync, threads.
        write_queue_depth: Of those, at most this many writes.
        max_io_bytes: Longer ranges are issued as several requests.
        write_bytes_per_second: The write budget.
        host_buffer: The Host pool's address.
        host_buffer_bytes: Its size.
        host_owner: The Host pool tensor whose storage is retained by the executor.
        groups: Per cache group, ``(packing, block_bytes, shard_count)``.
        lcm_block_bytes: One Host (and Disk) parent's bytes.
        num_host_lcm_blocks: Host parents, the null block excluded.
        num_disk_lcm_blocks: Disk parents, the null block excluded.
        owner_rank: This rank among a sharded group's owners.
        tp_rank: This rank's attention-TP rank.
        max_operations: The scheduler's Disk operation credits.
        push_ring_bytes: With peer sharing, the staging ring peer pushes
            read Disk blocks into; 0 without.
    """

    file: str
    file_bytes: int
    backend: str
    queue_depth: int
    write_queue_depth: int
    max_io_bytes: int
    write_bytes_per_second: int
    host_buffer: int
    host_buffer_bytes: int
    host_owner: torch.Tensor
    groups: tuple[tuple[int, int, int], ...]
    lcm_block_bytes: int
    num_host_lcm_blocks: int
    num_disk_lcm_blocks: int
    owner_rank: int
    tp_rank: int
    max_operations: int
    push_ring_bytes: int


def disk_file_path(server_args, *, global_rank: int) -> str:
    """This rank's file: one directory per drive, ranks spread over them,
    and the port and rank keep engines apart."""
    directory = server_args.disk_tier_paths[
        global_rank % len(server_args.disk_tier_paths)
    ]
    return os.path.join(
        directory, f"tokenspeed-disk-p{server_args.port}-r{global_rank}.bin"
    )


def disk_settings(
    server_args,
    *,
    tuning: DiskTierTuning,
    host_storage: HostCacheStorage,
    ownership: BlockOwnerTranslation,
    global_rank: int,
) -> DiskSettings:
    """The engine host's settings for this rank's Disk tier.

    Args:
        server_args: The resolved server arguments.
        tuning: ``--disk-tier-config``.
        host_storage: The Host pool, laid out with ``DIRECT_IO_ALIGNMENT``.
        ownership: The Host pool's block owners: each group's shard count
            and this rank among a sharded group's owners.
        global_rank: This rank's global rank, which names its file.
    """
    disk_blocks = num_disk_lcm_blocks(server_args, host_storage.host_lcm_block_bytes)
    if disk_blocks <= 0:
        raise ValueError(
            f"--disk-tier-size-gb {server_args.disk_tier_size_gb} holds no "
            f"{host_storage.host_lcm_block_bytes}-byte Host parent"
        )
    return DiskSettings(
        file=disk_file_path(server_args, global_rank=global_rank),
        file_bytes=disk_blocks * host_storage.host_lcm_block_bytes,
        backend=server_args.disk_tier_io,
        queue_depth=tuning.queue_depth,
        write_queue_depth=tuning.write_queue_depth,
        max_io_bytes=tuning.max_io_bytes,
        write_bytes_per_second=server_args.disk_tier_write_mbps * 1_000_000,
        host_buffer=int(host_storage.host_buffer.data_ptr()),
        host_buffer_bytes=int(host_storage.host_buffer_bytes),
        host_owner=host_storage.host_buffer,
        groups=tuple(
            (int(packing), int(block_bytes), int(shards))
            for packing, block_bytes, shards in zip(
                host_storage.group_packing,
                host_storage.host_cache_block_bytes,
                ownership.shard_counts,
                strict=True,
            )
        ),
        lcm_block_bytes=int(host_storage.host_lcm_block_bytes),
        num_host_lcm_blocks=int(host_storage.num_host_lcm_blocks),
        num_disk_lcm_blocks=disk_blocks,
        owner_rank=int(ownership.rank),
        tp_rank=int(server_args.mapping.attn.tp_rank),
        max_operations=tuning.max_operations,
        # A holder pushes its Disk pages to peers through the ring.
        push_ring_bytes=(
            tuning.push_ring_mb * 1_000_000
            if server_args.peer_prefix_port is not None
            else 0
        ),
    )
