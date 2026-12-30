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

"""Descriptor-driven executor for compact Host cache transfers, two tiers.

One executor, two pinned Host buffers over the same field geometry:

* the **L2 prefix tier** (``--enable-kvstore``): hash-complete prefix pages the
  scheduler publishes (``--kvstore-write-policy write_through``) or evicts
  (``write_back``), stored by ``WriteBackOp``, loaded by ``LoadBackOp`` with
  layerwise consumer fences, optionally backed by L3;
* the **retraction snapshot pool** (on by default where the engine retracts;
  sized by ``tokenspeed.runtime.cache.l2.sizing``): the request-private tail
  of a retracted request's image -- its unaligned tail
  pages, every block of a group L2 never holds, and its slot-state blob --
  stored by ``SnapshotOp`` and read back, together with the request's pinned
  L2 entries, by one ``RestoreOp`` whose rows name their source tier.

L3 is an independent Host-only executor. The copy ACK publishes L2 and
releases its Device source without waiting for a remote PUT; C++ then owns
backup admission and source references.

A retraction image is split between the two by publishability (the
scheduler's ``TakeImage``); the executor only chooses a buffer per row. Both
legs of a store ride the write stream under one fence on the forward
thread's default stream, because the victim's Device pages are re-granted in
the same plan; a restore rides the load stream after the plan's zeroing and
is acknowledged asynchronously, nothing in the round reading its pages. Every
row of every op passes one ownership translation on both ends (``ownership.py``),
so under KVP each rank copies exactly the blocks it owns.
"""

from __future__ import annotations

import math
import mmap
import os
import threading
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from tokenspeed_engine.scheduler import Cache
from tokenspeed_kernel import host_memory
from tokenspeed_kernel.ops.kvcache.host_transfer import (
    BlockTransferBatch,
    StagingBuffer,
    transfer_cache_blocks,
    wait_layer_ready,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.cache.host_allocation import (
    HOST_BUFFER_ALIGNMENT_BYTES,
    HostCacheSleep,
    host_prefault_share,
    host_register_enabled,
    pages_on_node,
    ranks_on_numa_node,
    registered_host_bytes,
)
from tokenspeed.runtime.cache.host_storage import (
    HostCachePlan,
    HostCacheStorage,
    validate_host_group_packing,
)
from tokenspeed.runtime.cache.l2.layerwise_load import LayerwiseLoadTracker
from tokenspeed.runtime.cache.l2.prefix import PrefixLoad, PrefixTransfer, RawPrefix
from tokenspeed.runtime.cache.l2.sizing import (
    NO_POOL,
    RetractionPoolRequest,
    RetractionPoolSizing,
    gigabytes_to_lcm_blocks,
    resolve_retraction_pool,
)
from tokenspeed.runtime.cache.transfer.lanes import (
    CompletionQueue,
    HostTransferLane,
    build_transfer_geometry,
    check_host_memory,
    host_memory_share,
    largest_pinned_fit,
    load_stream_priority,
    new_cache_stream,
    pinned_host_bytes,
)
from tokenspeed.runtime.cache.transfer.layout import combine_cache_transfer_layouts
from tokenspeed.runtime.cache.transfer.observations import (
    CompletedObservations,
    CopyCounts,
    ObservationBatch,
    PendingCopyTiming,
    TransferTiming,
    count_owned_rows,
    observe_copy,
)
from tokenspeed.runtime.cache.transfer.ops import (
    HostTier,
    PrefixLoadOp,
    RestoreOp,
    SnapshotOp,
)
from tokenspeed.runtime.cache.transfer.ownership import BlockOwnerTranslation
from tokenspeed.runtime.execution.forward_step import get_is_capture_mode
from tokenspeed.runtime.execution.slot_state import SlotStateExporter, SlotStateLayout
from tokenspeed.runtime.utils import get_colorful_logger, get_device_module
from tokenspeed.runtime.utils.pinned_host_observation import (
    trace_pinned_host_allocation,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.cache.host_storage import HostL2Allocator
    from tokenspeed.runtime.cache.l2.huffman.config import HuffmanConfig
    from tokenspeed.runtime.cache.l2.huffman.storage import HostTailBinding

logger = get_colorful_logger(__name__)
device_module = get_device_module()

_HOST_MEM_HEADROOM_BYTES = 10 * (1024**3)
_IO_TO_TRANSFER_BACKEND: dict[str, str] = {
    "direct": "dma",
    "kernel": "auto",
    "hybrid": "hybrid",
}


def release_checkpoint_file_cache(
    model_paths: Sequence[str], *, node_leader: bool, cpu_group
) -> None:
    """Offer this model's clean safetensors pages back before large pinned allocations."""
    if cpu_group is not None:
        torch.distributed.barrier(group=cpu_group)
    if node_leader:
        for directory in set(model_paths):
            count = 0
            try:
                for shard in Path(directory).glob("*.safetensors"):
                    with shard.open("rb") as file:
                        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
            except (AttributeError, OSError) as error:
                logger.warning(
                    "Could not release checkpoint file cache for %s: %s",
                    directory,
                    error,
                )
            logger.info(
                "Advised release of %d safetensors shards in %s", count, directory
            )
    if cpu_group is not None:
        torch.distributed.barrier(group=cpu_group)


_EMPTY_BLOCK_ARRAY = np.empty(0, dtype=np.int64)


class _BlockTransferAccumulator:
    """Zero-boxing per-group array accumulator for columnar cache transfers."""

    __slots__ = ("_num_groups", "_device_chunks", "_host_chunks")

    def __init__(self, num_groups: int) -> None:
        self._num_groups = int(num_groups)
        self._device_chunks: list[list[np.ndarray]] | None = None
        self._host_chunks: list[list[np.ndarray]] | None = None

    def append_pairs(
        self,
        device_groups: tuple[np.ndarray, ...],
        host_groups: tuple[np.ndarray, ...],
    ) -> None:
        """Append per-group local block-ID arrays into the accumulator.

        Args:
            device_groups: Per-group 1-D ``int64`` device block-ID arrays.
            host_groups: Per-group 1-D ``int64`` host block-ID arrays.
        """
        if self._device_chunks is None:
            self._device_chunks = [[] for _ in range(self._num_groups)]
            self._host_chunks = [[] for _ in range(self._num_groups)]
        assert self._host_chunks is not None
        for group, (device_ids, host_ids) in enumerate(zip(device_groups, host_groups)):
            if device_ids.size:
                self._device_chunks[group].append(device_ids)
                self._host_chunks[group].append(host_ids)

    def build(self) -> BlockTransferBatch:
        """Materialize accumulated per-group chunks as a batch.

        Returns:
            A :class:`BlockTransferBatch` with concatenated arrays per group.
        """
        if self._device_chunks is None or self._host_chunks is None:
            empty = (_EMPTY_BLOCK_ARRAY,) * self._num_groups
            return BlockTransferBatch(
                device_groups=empty,
                host_groups=empty,
                group_counts=(0,) * self._num_groups,
                total_blocks=0,
            )
        device_out: list[np.ndarray] = []
        host_out: list[np.ndarray] = []
        counts: list[int] = []
        total = 0
        for d_list, h_list in zip(self._device_chunks, self._host_chunks):
            if not d_list:
                device_out.append(_EMPTY_BLOCK_ARRAY)
                host_out.append(_EMPTY_BLOCK_ARRAY)
                counts.append(0)
            elif len(d_list) == 1:
                d_arr = d_list[0]
                device_out.append(d_arr)
                host_out.append(h_list[0])
                count = int(d_arr.size)
                counts.append(count)
                total += count
            else:
                d_arr = np.concatenate(d_list)
                device_out.append(d_arr)
                host_out.append(np.concatenate(h_list))
                count = int(d_arr.size)
                counts.append(count)
                total += count
        return BlockTransferBatch(
            device_groups=tuple(device_out),
            host_groups=tuple(host_out),
            group_counts=tuple(counts),
            total_blocks=total,
        )


def _ordered_unique(values: Iterable[int]) -> list[int]:
    return list(dict.fromkeys(int(value) for value in values))


class _AckKind(Enum):
    """Which scheduler ACK an in-flight copy's op ids become on completion."""

    WRITE_BACK = "WriteBackDone"
    LOAD_BACK = "LoadBackDone"
    SNAPSHOT = "SnapshotDone"
    RESTORE = "RestoreDone"


class _Ack(NamedTuple):
    """The scheduler ACK and optional CPU observations of one in-flight copy."""

    kind: _AckKind
    op_ids: list[int]
    observations: ObservationBatch = ObservationBatch()
    timing: PendingCopyTiming | None = None
    transfer_timing: TransferTiming | None = None
    observed_ready_ns: int | None = None
    report_write: Callable[[], None] | None = None


def _num_host_lcm_blocks(
    *,
    host_lcm_block_bytes: int,
    device_lcm_blocks: int,
    host_ratio: float,
    host_size_gb: float,
) -> int:
    if host_size_gb > 0:
        count = gigabytes_to_lcm_blocks(
            host_size_gb, host_lcm_block_bytes=host_lcm_block_bytes
        )
    else:
        count = int(device_lcm_blocks * host_ratio)
    if count <= 0:
        raise ValueError("Host L2 resolved to zero LCM blocks")
    return count


def _min_over_ranks(value: int, cpu_group) -> int:
    """``value``'s minimum over the gloo ``cpu_group``; ``value`` without one."""
    if cpu_group is None:
        return value
    tensor = torch.tensor(value, dtype=torch.int64)
    torch.distributed.all_reduce(
        tensor, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    return int(tensor.item())


_ranks_on_numa_node = ranks_on_numa_node


def allocate_blob_arena(
    rows: int,
    nbytes: int,
    *,
    numa_node: int | None,
    device: str | torch.device | Any | None = None,
) -> torch.Tensor:
    """The pinned ``[rows, nbytes]`` uint8 slot-state arena, its pages on ``numa_node``."""
    device_type = (
        None
        if device is None
        else (
            torch.device(device).type
            if isinstance(device, (str, torch.device))
            else device.type
        )
    )
    pin_memory = nbytes > 0 and device_type != "cpu"
    with pages_on_node(numa_node):
        return torch.empty((rows, nbytes), dtype=torch.uint8, pin_memory=pin_memory)


def _resolve_l2_lcm_blocks(
    *,
    l2_tier: bool,
    device_lcm_blocks: int,
    host_lcm_block_bytes: int,
    host_ratio: float,
    host_size_gb: float,
    host_l2_allocator: HostL2Allocator | None,
    chunked_registration: bool,
    alignment_padding: int,
    share_bytes: int,
    share_source: str,
    pool_pinned_bytes: int,
    nprocs_per_node: int,
    world_cpu_group,
) -> tuple[int, int]:
    """Resolve requested and cluster-agreed Host L2 LCM block counts."""
    host_lcm_blocks = (
        _num_host_lcm_blocks(
            host_lcm_block_bytes=host_lcm_block_bytes,
            device_lcm_blocks=device_lcm_blocks,
            host_ratio=host_ratio,
            host_size_gb=host_size_gb,
        )
        if l2_tier
        else 0
    )
    aligned_l2_blocks = host_lcm_blocks
    if l2_tier and alignment_padding:
        requested_l2_bytes = host_lcm_blocks * host_lcm_block_bytes
        reservation = pinned_host_bytes(requested_l2_bytes)
        padded_reservation = pinned_host_bytes(requested_l2_bytes + alignment_padding)
        if padded_reservation > max(
            reservation, requested_l2_bytes + alignment_padding
        ):
            aligned_blocks = (
                largest_pinned_fit(
                    reservation,
                    block_bytes=host_lcm_block_bytes,
                    padding_bytes=alignment_padding,
                )
                // host_lcm_block_bytes
            )
            if 0 < aligned_blocks < host_lcm_blocks:
                aligned_l2_blocks = aligned_blocks
                if host_size_gb > 0:
                    logger.warning(
                        f"Reduced Host L2 from {host_lcm_blocks} to "
                        f"{aligned_blocks} LCM blocks to keep alignment padding "
                        f"within its {reservation / 1e9:.2f} GB pinned reservation"
                    )
                    host_lcm_blocks = aligned_blocks
    # The L2 blocks every rank's share holds beside the pool. Agreeing on
    # it is also a barrier: no rank pins before every rank read its share.
    if host_l2_allocator is not None:
        # External pools in this interface are shared by all ranks on the
        # host. Their placement policy is owned by the plugin.
        try:
            fitting_l2_blocks = (
                host_l2_allocator.available_bytes(nprocs_per_node)
                // host_lcm_block_bytes
            )
        except OSError:
            # A local pool can be missing on just one host. Join the
            # agreement below before any rank refuses the allocation.
            logger.exception("Cannot query external Host L2 capacity")
            fitting_l2_blocks = -1
    elif chunked_registration:
        room = max(0, share_bytes - pool_pinned_bytes)
        fitting_l2_blocks = (
            room // mmap.PAGESIZE * mmap.PAGESIZE
        ) // host_lcm_block_bytes
    else:
        fitting_l2_blocks = (
            largest_pinned_fit(
                share_bytes - pool_pinned_bytes,
                block_bytes=host_lcm_block_bytes,
                padding_bytes=alignment_padding,
            )
            // host_lcm_block_bytes
        )
    if host_size_gb <= 0 or host_l2_allocator is not None:
        # Keep the agreed capacity within every rank's requested block count.
        fitting_l2_blocks = min(fitting_l2_blocks, aligned_l2_blocks)
    fitting_l2_blocks = _min_over_ranks(fitting_l2_blocks, world_cpu_group)
    if host_l2_allocator is not None and fitting_l2_blocks <= 0:
        if fitting_l2_blocks < 0:
            raise MemoryError(
                "External Host L2 capacity unavailable on at least one rank"
            )
        raise MemoryError(
            f"Insufficient external Host L2 capacity: need {host_lcm_blocks} "
            f"blocks per rank, tightest rank fits {fitting_l2_blocks}"
        )
    if (
        l2_tier
        and (host_size_gb <= 0 or host_l2_allocator is not None)
        and 0 < fitting_l2_blocks < host_lcm_blocks
    ):
        # The mirrored schedulers share one Host page count. External
        # pools cap either size mode. The built-in pool caps only ratios
        # here, after accounting for alignment in its original reservation.
        if host_l2_allocator is None:
            logger.warning(
                "Capped the compact Host L2 from "
                f"{host_lcm_blocks * host_lcm_block_bytes / 1e9:.2f} GB to "
                f"{fitting_l2_blocks * host_lcm_block_bytes / 1e9:.2f} GB per "
                "rank, fitting alignment padding within the requested pinned "
                "reservation and every rank's Host memory share: "
                f"--kvstore-ratio {host_ratio} asks for more. The "
                f"{nprocs_per_node} ranks of a node pin Host memory together, "
                "under the pinned allocator settings; this rank's share "
                f"is {share_bytes / 1e9:.2f} GB after headroom (from {share_source})"
            )
        else:
            requested_option = (
                f"--kvstore-size {host_size_gb}"
                if host_size_gb > 0
                else f"--kvstore-ratio {host_ratio}"
            )
            logger.warning(
                "Capped the compact Host L2 from "
                f"{host_lcm_blocks * host_lcm_block_bytes / 1e9:.2f} GB to "
                f"{fitting_l2_blocks * host_lcm_block_bytes / 1e9:.2f} GB per "
                "rank to fit every rank's external pool capacity and requested "
                f"block count. {requested_option} resolves to {host_lcm_blocks} "
                f"blocks on this rank, capped to {fitting_l2_blocks} blocks. "
                f"Each node's {nprocs_per_node} ranks share its external Host L2 pool."
            )
        host_lcm_blocks = fitting_l2_blocks
    return host_lcm_blocks, fitting_l2_blocks


class HostCacheExecutor:
    """Execute group-aware D2H/H2D operations against the two compact Host tiers."""

    _signal_emitter: Any = None
    unified_snapshot_storage: bool = False
    host_primary_group_ids: frozenset[str] = frozenset()
    _prefix: Any = None
    _slot_state: Any = None

    def __init__(
        self,
        device_pool,
        *,
        draft_pool=None,
        l2_tier: bool,
        host_ratio: float,
        host_size_gb: float,
        host_register_chunk_bytes: int,
        host_register_serialize: bool,
        release_host_cache_on_sleep: bool,
        release_snapshot_on_sleep: bool,
        host_l2_allocator: HostL2Allocator | None,
        host_headroom_bytes: int | None = None,
        snapshot_pool: RetractionPoolRequest,
        slot_state_exporters: Sequence[SlotStateExporter] | None,
        io_backend: str,
        huffman_config: HuffmanConfig | None,
        block_alignment: int,
        attn_tp_rank: int,
        kvp_rank: int,
        nprocs_per_node: int,
        world_cpu_group,
        unified_snapshot_storage: bool,
        cache_observation_capacity: int = 0,
        host_plan: HostCachePlan | None = None,
        host_storage: HostCacheStorage | None = None,
        host_primary_group_ids: Collection[str] = (),
    ):
        """
        Args:
            device_pool: The target cache pool; its arena publishes the
                transfer layout, the runtime contract and the group order.
            draft_pool: The draft pool sharing the arena, or None.
            l2_tier: Whether to allocate the L2 prefix tier
                (``--enable-kvstore``). Without it ``WriteBackOp`` /
                ``LoadBackOp`` are refused and a retraction image lives
                wholly in the snapshot pool.
            host_ratio: L2 LCM blocks as a multiple of the Device's, when
                ``host_size_gb`` is 0; capped to what fits in every rank's
                share of its node's Host memory.
            host_size_gb: L2 size in decimal gigabytes; overrides the ratio
                when positive. Alignment may reduce whole blocks to avoid a
                larger pinned bucket; one that exceeds Host memory is refused.
                An external allocator caps either size mode to its available capacity.
            host_register_chunk_bytes: L2 and snapshot registration chunk bytes.
                Zero uses PyTorch.
            host_l2_allocator: External L2 pool, or None for built-in allocation.
            host_register_serialize: Serialize both pools' registrations across workers.
            release_host_cache_on_sleep: Return local L2 pages on weight sleep.
            release_snapshot_on_sleep: Return idle snapshot pages on weight sleep.
            snapshot_pool: The retraction snapshot pool's knobs as
                ``ServerArgs`` resolved them, sized here against this
                rank's layout (``resolve_retraction_pool``); a disabled
                request builds no pool (``SnapshotOp`` / ``RestoreOp`` are
                then refused).
            slot_state_exporters: The owners of per-slot state outside the
                cache groups, in blob order (``ModelExecutor.
                slot_state_exporters``); laid out once here into the arena
                row. May be None only without a pool.
            io_backend: ``"direct"`` (DMA ranges), ``"kernel"`` (mapped-Host
                Triton copies), or ``"hybrid"`` (large-slab DMA + small-field
                Triton/Staged-DMA).
            block_alignment: Every Host block's size, in both pools, is a
                multiple of this (``cache/disk.py``'s
                ``host_block_alignment``).
            attn_tp_rank: Attention-TP rank; rank 0 logs.
            kvp_rank: This rank in the KVP subgroup; selects the blocks it
                owns of a sharded group (the identity for replicated groups).
            nprocs_per_node: The ranks on this node. They all pin their Host
                tiers here at once, so each checks against an equal share
                of the Host memory the node has available.
            world_cpu_group: The gloo group of every rank, over which the Host
                tier sizes are agreed and compared; None with a single rank.
            host_plan: Merged layout already sized for the retraction budget, if available.
            huffman_config: Pass None for raw prefixes. For a compressed group,
                configure and bind the scheduler through host_tails before submission.
            cache_observation_capacity: Maximum completed CPU observations
                retained between polls. Zero disables optional diagnostics;
                overflow reports a loss without changing scheduler ACKs.
        """
        self._cache_observations = CompletedObservations(cache_observation_capacity)
        self._next_copy_batch_id: int = 0
        try:
            transfer_backend = _IO_TO_TRANSFER_BACKEND[io_backend]
        except KeyError:
            raise ValueError(f"unsupported KVStore IO backend {io_backend!r}") from None
        if not l2_tier and snapshot_pool.disabled and host_storage is None:
            raise ValueError(
                "a Host cache executor needs the L2 tier, a snapshot pool or both"
            )
        if not snapshot_pool.disabled and slot_state_exporters is None:
            raise ValueError("a snapshot pool needs the slot-state exporters")
        if host_storage is not None:
            if not isinstance(host_storage, HostCacheStorage):
                raise TypeError(
                    "host_storage must be a HostCacheStorage "
                    f"(got {type(host_storage).__name__})"
                )
            if (
                not l2_tier
                and not unified_snapshot_storage
                and not (host_primary_group_ids or host_storage.host_primary_group_ids)
            ):
                raise ValueError(
                    "pre-allocated host_storage requires l2_tier=True, "
                    "unified_snapshot_storage=True, or host_primary_group_ids"
                )
            if host_l2_allocator is not None:
                raise ValueError(
                    "Cannot combine pre-allocated host_storage with an external Host L2 allocator"
                )
        if unified_snapshot_storage and host_storage is None and not l2_tier:
            raise ValueError(
                "unified_snapshot_storage=True requires l2_tier=True or a pre-allocated host_storage"
            )
        self.l2_tier_enabled: bool = bool(l2_tier)
        self.release_host_cache_on_sleep: bool = bool(release_host_cache_on_sleep)
        self.unified_snapshot_storage = bool(unified_snapshot_storage)
        self.host_primary_group_ids: frozenset[str] = frozenset(
            host_primary_group_ids
        ) | (
            frozenset(host_storage.host_primary_group_ids)
            if host_storage is not None
            else frozenset()
        )
        self.attn_tp_rank = attn_tp_rank
        self.transfer_backend = transfer_backend
        self._memory_saver_adapter = device_pool.arena.memory_saver_adapter
        target_layout = device_pool.cache_transfer_layout()
        draft_layout = (
            draft_pool.cache_transfer_layout() if draft_pool is not None else None
        )
        contract = device_pool.arena.runtime_contract
        layout = (
            host_plan.layout
            if host_plan is not None
            else combine_cache_transfer_layouts(
                target_layout,
                draft_layout,
                group_ids=tuple(spec.group_id for spec in contract.group_specs) or None,
            )
        )
        layout_host_primary = frozenset(
            group.group_id for group in layout.groups if group.host_primary
        )
        if layout_host_primary:
            self.host_primary_group_ids = (
                self.host_primary_group_ids | layout_host_primary
            )
        self.host_tails: HostTailBinding | None = None
        huffman = None
        if huffman_config is not None:
            if (
                self.unified_snapshot_storage
                or host_storage is not None
                or self.host_primary_group_ids
            ):
                raise ValueError(
                    "Huffman compression cannot be combined with unified HostPool "
                    "storage, pre-allocated host_storage, or host-primary cache groups"
                )
            if not l2_tier or io_backend != "kernel":
                raise ValueError("Huffman requires a kernel-backed L2 tier")
            if (
                nprocs_per_node != 1
                or attn_tp_rank != 0
                or kvp_rank != 0
                or (world_cpu_group is not None and world_cpu_group.size() != 1)
                or any(spec.shard_count != 1 for spec in contract.group_specs)
            ):
                raise ValueError("Huffman spill feedback requires a single rank")
        if host_plan is None:
            host_plan = HostCachePlan.build(
                layout,
                group_specs=contract.group_specs,
                block_alignment=block_alignment,
                host_primary_group_ids=self.host_primary_group_ids,
            )
        self.layout = host_plan.layout
        has_device_groups = any(
            group.group_id not in self.host_primary_group_ids
            for group in self.layout.groups
        )
        if has_device_groups and not self.layout.buffers:
            raise ValueError(
                "Device-primary cache groups require at least one device buffer"
            )
        has_device_transfer_groups = bool(self.layout.buffers) and has_device_groups
        device = (
            self.layout.buffers[0].device
            if self.layout.buffers
            else torch.device(device_pool.arena.device)
        )
        shard_by_id = {
            spec.group_id: int(spec.shard_count) for spec in contract.group_specs
        }
        if host_storage is not None:
            layout_group_ids = tuple(group.group_id for group in self.layout.groups)
            if host_storage.group_ids != layout_group_ids:
                raise ValueError(
                    "pre-allocated host_storage groups do not match layout groups: "
                    f"{host_storage.group_ids} != {layout_group_ids}"
                )
            host_lcm_block_bytes = host_storage.host_lcm_block_bytes
            self.host_group_packing = tuple(
                packing * shard_by_id[group.group_id]
                for group, packing in zip(
                    self.layout.groups, host_storage.group_packing, strict=True
                )
            )
        else:
            host_lcm_block_bytes = host_plan.parent_bytes
            self.host_group_packing = host_plan.virtual_packing

        # --- retraction snapshot pool -----------------------------------------
        unified_retract_active = (
            self.unified_snapshot_storage and not snapshot_pool.disabled
        )
        if self.unified_snapshot_storage:
            if snapshot_pool.disabled:
                self.snapshot_sizing = NO_POOL
            else:
                if snapshot_pool.max_retracted_requests <= 0:
                    raise ValueError(
                        "unified retraction snapshots need slot-state rows: "
                        "--retraction-snapshot-max-requests, or --max-num-seqs to derive them"
                    )
                self.snapshot_sizing = RetractionPoolSizing(
                    lcm_blocks=0,
                    max_retracted_requests=snapshot_pool.max_retracted_requests,
                    source="unified HostPool",
                )
            snapshot_lcm_blocks = 0
        else:
            self.snapshot_sizing = resolve_retraction_pool(
                snapshot_pool,
                l2_tier=l2_tier,
                device_lcm_blocks=self.layout.num_lcm_blocks,
                host_lcm_block_bytes=host_lcm_block_bytes,
            )
            snapshot_lcm_blocks = self.snapshot_sizing.lcm_blocks
        self.blob_bytes = 0
        # The blob layout is measured once here; every store and restore
        # slices the arena row at its recorded offsets.
        self._slot_state: SlotStateLayout | None = None
        if snapshot_lcm_blocks or unified_retract_active:
            self._slot_state = SlotStateLayout(slot_state_exporters)
            self.blob_bytes = self._slot_state.nbytes
        self.max_retracted_requests = self.snapshot_sizing.max_retracted_requests
        snapshot_bytes = snapshot_lcm_blocks * host_lcm_block_bytes
        arena_bytes = (
            (self.max_retracted_requests + 1) * self.blob_bytes
            if (snapshot_lcm_blocks or unified_retract_active)
            else 0
        )
        if host_headroom_bytes is None:
            host_headroom_bytes = _HOST_MEM_HEADROOM_BYTES
        if host_headroom_bytes < 0:
            raise ValueError("Host memory headroom must be nonnegative")
        share_bytes, share_source = host_memory_share(
            nprocs_per_node=nprocs_per_node, headroom_bytes=host_headroom_bytes
        )
        if host_register_chunk_bytes < 0:
            raise ValueError("Host registration chunk size must be nonnegative")
        chunked_registration = host_storage is None and host_register_chunk_bytes > 0
        has_registered_host_storage = (
            host_storage is not None and host_storage._registered_backing is not None
        )
        if chunked_registration and (not l2_tier or not current_platform().is_nvidia):
            raise ValueError("Chunked Host registration requires NVIDIA CUDA L2")
        if release_snapshot_on_sleep and not (
            snapshot_lcm_blocks or unified_retract_active
        ):
            raise ValueError("Snapshot sleep requires a retraction snapshot pool")
        sleep_enabled = release_host_cache_on_sleep or release_snapshot_on_sleep
        if sleep_enabled and not (chunked_registration or has_registered_host_storage):
            raise ValueError("Host cache sleep requires chunked Host registration")
        if (
            host_storage is None
            and host_register_serialize
            and not chunked_registration
        ):
            raise ValueError("Serialized registration requires a positive chunk size")
        if host_l2_allocator is not None and (not l2_tier or chunked_registration):
            raise ValueError(
                "An external allocator requires local L2 without chunked registration"
            )
        # A GPU's stores to the other node's pages are several times slower and stall its kernels.
        host_node = (
            host_memory.host_numa_node(
                device.index
                if isinstance(device, torch.device) and device.index is not None
                else torch.cuda.current_device()
            )
            if device.type == "cuda"
            else None
        )
        self.sleep_buffers = HostCacheSleep(host_node) if sleep_enabled else None
        track_host_in_sleep = release_host_cache_on_sleep or (
            release_snapshot_on_sleep and unified_retract_active
        )
        # Only the page pools use registered mappings. The slot-state arena
        # stays allocated on the PyTorch pinned allocator across sleep.
        page_pool_reservation = (
            registered_host_bytes if chunked_registration else pinned_host_bytes
        )
        pool_pinned_bytes = page_pool_reservation(snapshot_bytes) + pinned_host_bytes(
            arena_bytes
        )
        allocates_l2 = host_storage is None and l2_tier
        align_host_buffer = allocates_l2 and (
            chunked_registration
            or block_alignment > 1
            or (current_platform().is_nvidia and host_register_enabled())
        )
        alignment_padding = (
            HOST_BUFFER_ALIGNMENT_BYTES - 1
            if align_host_buffer
            and not chunked_registration
            and host_l2_allocator is None
            else 0
        )
        if host_storage is None:
            if chunked_registration:
                numa_ranks = _ranks_on_numa_node(
                    host_node, nprocs_per_node, world_cpu_group
                )
                # Sleepable mappings also prefault under the default memory policy.
                # Budget both pools before either is pinned.
                if host_node is not None or sleep_enabled:
                    prefault = host_prefault_share(
                        numa_node=host_node,
                        ranks_on_numa_node=numa_ranks,
                        nprocs_per_node=nprocs_per_node,
                    )
                    if prefault is not None and prefault[0] < share_bytes:
                        share_bytes, share_source = prefault
            host_lcm_blocks, fitting_l2_blocks = _resolve_l2_lcm_blocks(
                l2_tier=l2_tier,
                device_lcm_blocks=self.layout.num_lcm_blocks,
                host_lcm_block_bytes=host_lcm_block_bytes,
                host_ratio=host_ratio,
                host_size_gb=host_size_gb,
                host_l2_allocator=host_l2_allocator,
                chunked_registration=chunked_registration,
                alignment_padding=alignment_padding,
                share_bytes=share_bytes,
                share_source=share_source,
                pool_pinned_bytes=pool_pinned_bytes,
                nprocs_per_node=nprocs_per_node,
                world_cpu_group=world_cpu_group,
            )
        else:
            host_lcm_blocks = fitting_l2_blocks = host_storage.num_host_lcm_blocks
        # The ranks' mirrored schedulers share one page count per Host tier,
        # so every rank must resolve the same counts before any rank refuses
        # local Host memory.
        for name, count in (
            ("Host L2 LCM blocks", host_lcm_blocks),
            ("snapshot pool LCM blocks", snapshot_lcm_blocks),
            ("snapshot pool slot-state rows", self.max_retracted_requests),
        ):
            smallest = _min_over_ranks(count, world_cpu_group)
            largest = -_min_over_ranks(-count, world_cpu_group)
            if smallest != largest:
                raise ValueError(
                    f"the ranks size the Host tiers differently: {smallest} to "
                    f"{largest} {name} (this rank's Host LCM block is "
                    f"{host_lcm_block_bytes} bytes). The mirrored schedulers "
                    "need the same page counts on every rank: size Host L2 with "
                    "--kvstore-ratio, which every rank resolves to one count, "
                    "rather than --kvstore-size, and the snapshot pool with "
                    "--retraction-snapshot-ratio rather than "
                    "--retraction-snapshot-host-gb"
                )
        if chunked_registration:
            unit = math.lcm(host_lcm_block_bytes, mmap.PAGESIZE)
            effective_chunk_bytes = host_register_chunk_bytes // unit * unit
            # PP stages can need different units. All ranks must reject a
            # too-small limit before any peer allocates or joins later collectives.
            if _min_over_ranks(effective_chunk_bytes, world_cpu_group) == 0:
                raise ValueError(
                    "Host registration chunk must fit a page-aligned group of "
                    "LCM blocks on every rank: "
                    f"limit={host_register_chunk_bytes} bytes, "
                    f"this rank requires at least {unit} bytes"
                )
            host_register_chunk_bytes = effective_chunk_bytes
        validate_host_group_packing(self.host_group_packing, cpu_group=world_cpu_group)
        l2_bytes = host_lcm_blocks * host_lcm_block_bytes
        needs_builtin_l2_mem = host_l2_allocator is None and host_storage is None
        l2_pinned_bytes = (
            page_pool_reservation(l2_bytes + alignment_padding)
            if needs_builtin_l2_mem
            else 0
        )
        if needs_builtin_l2_mem or pool_pinned_bytes:
            check_host_memory(
                l2_pinned_bytes + pool_pinned_bytes,
                share_bytes=share_bytes,
                share_source=share_source,
                purpose="the compact Host cache",
            )
        if chunked_registration and fitting_l2_blocks < host_lcm_blocks:
            raise ValueError(
                f"Not enough Host memory on every rank for {host_lcm_blocks} "
                f"Host L2 blocks. The tightest rank fits {fitting_l2_blocks}."
            )
        logger.info(
            f"Host pinned memory budget: L2 payload={l2_bytes / 1e9:.2f} GB, "
            f"L2 reservation={l2_pinned_bytes / 1e9:.2f} GB, "
            f"snapshot reservation={pool_pinned_bytes / 1e9:.2f} GB, "
            f"rank share={share_bytes / 1e9:.2f} GB"
        )
        huffman_capacity = (
            huffman_config.capacity(host_plan, total_parents=host_lcm_blocks)
            if huffman_config is not None
            else None
        )
        if allocates_l2:
            with trace_pinned_host_allocation("prefix_l2", l2_bytes):
                host_storage = HostCacheStorage(
                    self.layout,
                    group_specs=contract.group_specs,
                    plan=host_plan,
                    num_host_lcm_blocks=host_lcm_blocks,
                    block_alignment=block_alignment,
                    align_host_buffer=align_host_buffer,
                    host_l2_allocator=host_l2_allocator,
                    register_chunk_bytes=host_register_chunk_bytes,
                    register_serialize=host_register_serialize,
                    numa_node=host_node if host_l2_allocator is None else None,
                    sleep_buffers=self.sleep_buffers if track_host_in_sleep else None,
                )
        elif (
            host_storage is not None
            and track_host_in_sleep
            and self.sleep_buffers is not None
            and host_storage._registered_backing is not None
        ):
            self.sleep_buffers.track(host_storage._registered_backing)
        self.host_storage: HostCacheStorage | None = host_storage
        self.block_owners: BlockOwnerTranslation | None = None
        self._transfer_geometry = None
        if self.host_storage is not None:
            if has_device_transfer_groups and (l2_tier or unified_retract_active):
                with self._memory_saver_adapter.named_region("cache_transfer"):
                    self._transfer_geometry = build_transfer_geometry(
                        self.layout, self.host_storage, io_backend=io_backend
                    )
            prefix_packing = self.host_storage.group_packing
            if huffman_config is not None:
                from tokenspeed.runtime.cache.l2.huffman.prefix import HuffmanPrefix

                huffman = HuffmanPrefix(
                    self.layout,
                    self.host_storage,
                    config=huffman_config,
                    capacity=huffman_capacity,
                    geometry=self._transfer_geometry,
                    backend=self.transfer_backend,
                    memory_saver=self._memory_saver_adapter,
                )
                self.host_tails = huffman.binding
                prefix_packing = self.host_group_packing = huffman.group_packing
                logger.info(
                    f"Host Huffman L2 group={huffman_config.group_id} "
                    f"parents={host_lcm_blocks} "
                    f"packing={prefix_packing[huffman.group_index]} "
                    f"parts={huffman_config.parts} slot_bytes={huffman_config.slot_bytes} "
                    f"tail_slots_per_parent={huffman.capacity.tail_slots_per_parent} "
                    f"chunk_blocks={huffman_config.chunk_blocks} "
                    f"calibration={type(huffman_config.calibration).__name__}"
                )
            # Scheduler block ids on both ends of every L2 copy to this rank's
            # local ids.
            self.block_owners = BlockOwnerTranslation.for_host_pool(
                self.layout,
                contract,
                num_host_lcm_blocks=host_lcm_blocks,
                host_group_packing=prefix_packing,
                rank=kvp_rank,
            )
        # The scheduler wire includes logical null LCMBlock 0 in its counts;
        # 0 L2 pages means no L2 tier, 1 snapshot page means no separate pool
        # (unified HostPool backs snapshots when max_retracted_requests > 0 and
        # Host-primary groups exist; otherwise capacity blocks abort victims).
        self.num_host_pages = (
            host_lcm_blocks + 1 if self.host_storage is not None else 0
        )
        self.num_snapshot_pages = snapshot_lcm_blocks + 1
        self.snapshot_storage: HostCacheStorage | None = None
        self.snapshot_block_owners: BlockOwnerTranslation | None = None
        self._snapshot_geometry = None
        self.blob_arena: torch.Tensor | None = None
        if unified_retract_active:
            assert self.host_storage is not None
            assert self.block_owners is not None
            self.snapshot_storage = self.host_storage
            self.snapshot_block_owners = self.block_owners
            self._snapshot_geometry = self._transfer_geometry
        elif snapshot_lcm_blocks:
            with trace_pinned_host_allocation("retraction_snapshot", snapshot_bytes):
                self.snapshot_storage = HostCacheStorage(
                    self.layout,
                    group_specs=contract.group_specs,
                    plan=host_plan,
                    num_host_lcm_blocks=snapshot_lcm_blocks,
                    host_l2_allocator=None,
                    block_alignment=block_alignment,
                    align_host_buffer=False,
                    register_chunk_bytes=host_register_chunk_bytes,
                    register_serialize=host_register_serialize,
                    numa_node=host_node,
                    sleep_buffers=(
                        self.sleep_buffers if release_snapshot_on_sleep else None
                    ),
                )
            self.snapshot_block_owners = BlockOwnerTranslation.for_host_pool(
                self.layout,
                contract,
                num_host_lcm_blocks=snapshot_lcm_blocks,
                host_group_packing=self.snapshot_storage.group_packing,
                rank=kvp_rank,
            )
        if unified_retract_active or snapshot_lcm_blocks:
            # One row per retracted request, indexed by the op's snapshot_slot.
            # The scheduler numbers slots from 1, like request-pool indices.
            with trace_pinned_host_allocation("snapshot_slot_state", arena_bytes):
                self.blob_arena = allocate_blob_arena(
                    self.max_retracted_requests + 1,
                    self.blob_bytes,
                    numa_node=host_node,
                    device=device,
                )
        if l2_tier:
            logger.info(
                f"Allocated {l2_bytes / 1000000000.0:.2f} GB compact Host L2 ("
                f"{host_lcm_blocks!s} LCM blocks, {host_lcm_block_bytes!s} bytes/block, "
                f"NUMA node {host_node!s})",
            )
        if attn_tp_rank == 0:
            if self.unified_snapshot_storage and self.max_retracted_requests > 0:
                logger.info(
                    "Retraction snapshot pool: unified HostPool "
                    f"(0 extra Host DRAM, max_retracted_requests="
                    f"{self.max_retracted_requests!s}, "
                    f"blob_bytes={self.blob_bytes!s})"
                )
            else:
                logger.info(
                    self.snapshot_sizing.describe(
                        host_lcm_block_bytes=host_lcm_block_bytes,
                        blob_bytes=self.blob_bytes,
                        l2_tier=l2_tier,
                    )
                )

        # Layerwise load fences exist for L2 prefix loads only: a restore's
        # pages are read by nothing in the round, and without an L2 tier no
        # load-back can occur, so the pools keep no tracker.
        self._load_trackers = []
        if l2_tier:
            pool_layouts = [(device_pool, target_layout)]
            if draft_pool is not None and len(self.layout.consumers) > len(
                target_layout.consumers
            ):
                pool_layouts.append((draft_pool, draft_layout))
            for pool, layout in pool_layouts:
                tracker = LayerwiseLoadTracker(len(layout.consumers))
                pool.register_layerwise_load_tracker(tracker)
                self._load_trackers.append((tracker, len(layout.consumers)))
        # Every copy runs on its own stream, ordered after the prerequisite
        # stream the caller names per submission: for a store the one the
        # forwards wrote the source pages on, for a load the one the plan's
        # zeroing ran on, behind the forwards in flight (a load's destination
        # pages are not zeroed). What differs per store is who waits on the
        # copy: a stream-ordered op (a retraction image's L2 leg, every
        # snapshot store, and under the Host write-back policy the store of
        # what the plan's admissions and restores evicted: sources this very
        # plan may re-grant) fences the fence stream the caller names on its
        # completion, so the plan's copies, zeroing, load-backs, restores and
        # forwards stay behind it; a pinned op (an ordinary publication under
        # write-through, whose sources the scheduler holds until the ACK)
        # does not fence page zeroing or ordinary forwards. An L2 load's
        # consumers are fenced per layer by the tracker events; a restore's by
        # its ACK. When cooperative all-SM kernels (MegaMoE, Gluon Petit)
        # cannot share compute units with SM-occupying transfer kernels,
        # ``fence_pending_transfers`` orders the default stream behind any
        # unretired kernel-IO write, load, or restore right before forward
        # launch; pure DMA transfers use copy engines only and stay overlapped.
        self.write_stream = new_cache_stream(None)
        self.load_stream = new_cache_stream(load_stream_priority())
        if snapshot_lcm_blocks and has_device_transfer_groups:
            with self._memory_saver_adapter.named_region("cache_transfer"):
                self._snapshot_geometry = build_transfer_geometry(
                    self.layout, self.snapshot_storage, io_backend=io_backend
                )
        # One staging lane per submission kind a round may make, so none
        # waits on another's pinned metadata tables: the stream-ordered and
        # pinned L2 write-backs, the snapshot store, and the restore's two
        # tiers. On Ascend NPU, lanes sharing one transfer stream also share one
        # discardable HBM staging buffer under ``kv_cache`` so colocated RL
        # sleep frees it without CPU backup.
        self._write_staging: StagingBuffer | None = None
        self._load_staging: StagingBuffer | None = None
        if device.type == "npu" and io_backend in ("kernel", "hybrid"):

            def _allocate_npu_staging(
                nbytes: int, target_device: torch.device
            ) -> torch.Tensor:
                with self._memory_saver_adapter.region(
                    tag="kv_cache", enable_cpu_backup=False
                ):
                    return torch.empty(nbytes, dtype=torch.uint8, device=target_device)

            self._write_staging = StagingBuffer(allocator=_allocate_npu_staging)
            self._load_staging = StagingBuffer(allocator=_allocate_npu_staging)
        write_lane_kwargs = (
            {"staging_buffer": self._write_staging}
            if self._write_staging is not None
            else {}
        )
        load_lane_kwargs = (
            {"staging_buffer": self._load_staging}
            if self._load_staging is not None
            else {}
        )
        self._ordered_write_lane = HostTransferLane(
            self._memory_saver_adapter, **write_lane_kwargs
        )
        self._pinned_write_lane = HostTransferLane(
            self._memory_saver_adapter, **write_lane_kwargs
        )
        self._snapshot_write_lane = HostTransferLane(
            self._memory_saver_adapter, **write_lane_kwargs
        )
        self._pinned_snapshot_write_lane = HostTransferLane(
            self._memory_saver_adapter, **write_lane_kwargs
        )
        self._restore_l2_lane = HostTransferLane(
            self._memory_saver_adapter, **load_lane_kwargs
        )
        self._restore_pool_lane = HostTransferLane(
            self._memory_saver_adapter, **load_lane_kwargs
        )
        # The tracker retires the final layer before reusing an index, so
        # each in-flight load keeps its own pinned and Device block-ID tables.
        self._load_lanes: tuple[HostTransferLane, ...] = ()
        if self._load_trackers:
            load_lane_count = len(self._load_trackers[0][0].event_sets)
            if any(
                len(tracker.event_sets) != load_lane_count
                for tracker, _ in self._load_trackers
            ):
                raise RuntimeError("target and draft Host-load event sets diverged")
            self._load_lanes = tuple(
                HostTransferLane(self._memory_saver_adapter, **load_lane_kwargs)
                for _ in range(load_lane_count)
            )

        self._prefix: PrefixTransfer | None = None
        if l2_tier and (huffman is not None or has_device_transfer_groups):
            self._prefix = huffman or RawPrefix(
                self.layout,
                self.host_storage,
                geometry=self._transfer_geometry,
                backend=self.transfer_backend,
            )

        # Submission runs on the forward thread and polling on the control
        # plane (event queries only). Every copy of every kind -- L2
        # write-back and load-back, snapshot store and restore -- is one
        # entry of the one completion queue, released as the ACK its _Ack
        # names once its event completes; the queue is the cross-thread
        # handoff. Loads with nothing owned to copy have no event and are
        # released from ``_ready_load_acks``; the lock protects that handoff.
        self._completions = CompletionQueue()
        self._signal_emitter = None
        self._ack_lock = threading.Lock()
        self._load_poisoned = False
        self._ready_load_acks: list[_Ack] = []
        self._unretired_write_event: Any = None
        self._unretired_load_event: Any = None
        self._l2_uses_kernel_transfers = (
            self._prefix is not None and self._prefix.requires_kernel
        )
        self._snapshot_uses_kernel_transfers: bool = False

        # Resolve each buffer binding on its eventual copy stream at startup,
        # so the first serving transfer only uploads its per-operation rows.
        for is_l2, storage, write_lanes, load_lanes in (
            (
                True,
                self.host_storage,
                (self._ordered_write_lane, self._pinned_write_lane),
                (self._restore_l2_lane, *self._load_lanes),
            ),
            (
                False,
                self.snapshot_storage,
                (
                    self._snapshot_write_lane,
                    self._pinned_snapshot_write_lane,
                ),
                (self._restore_pool_lane,),
            ),
        ):
            if storage is None or not has_device_transfer_groups:
                continue
            for stream, lanes in (
                (self.write_stream, write_lanes),
                (self.load_stream, load_lanes),
            ):
                with (
                    device_module.stream(stream),
                    self._memory_saver_adapter.named_region("cache_transfer"),
                ):
                    for lane in lanes:
                        mode = lane.workspace.prepare_backend(
                            self.layout.buffers,
                            storage.host_buffer,
                            backend=self.transfer_backend,
                        )
                        uses_kernels = self.transfer_backend != "dma" and bool(
                            mode.uses_device_tables
                        )
                        if is_l2:
                            self._l2_uses_kernel_transfers = (
                                self._l2_uses_kernel_transfers or uses_kernels
                            )
                        else:
                            self._snapshot_uses_kernel_transfers = (
                                self._snapshot_uses_kernel_transfers or uses_kernels
                            )
        self.write_stream.synchronize()
        self.load_stream.synchronize()

        if self._write_staging is not None and self._load_staging is not None:
            min_staging_bytes = max(
                (
                    block_bytes
                    for storage in (self.host_storage, self.snapshot_storage)
                    if storage is not None
                    for block_bytes in storage.host_cache_block_bytes
                ),
                default=1,
            )
            self._write_staging.acquire(min_staging_bytes, device)
            self._load_staging.acquire(min_staging_bytes, device)

        if (
            has_device_transfer_groups
            and (
                l2_tier
                or snapshot_lcm_blocks
                or unified_retract_active
                or device.type == "npu"
            )
            and io_backend in ("kernel", "hybrid")
        ):
            self._warmup_restore_transfers()
            if self._prefix is not None:
                self._prefix.warmup()

        from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

        arena = device_pool.arena
        if (
            self.host_storage is not None
            and isinstance(arena, CacheArena)
            and arena.unified_host_storage is self.host_storage
        ):
            arena.bind_host_cache_executor(self)

    def _warmup_restore_transfers(self) -> None:
        """Warm each Host tier's unflagged and layer-ready transfers cleanly."""
        # Host blocks must still be unassigned for this scratch round trip.
        # Warm one field-bearing group at a time so compact Host-parent writes
        # never overlap while every group's alignment variant compiles at init.
        group_indices = [
            i
            for i, group in enumerate(self.layout.groups)
            if group.fields and group.group_id not in self.host_primary_group_ids
        ]
        if not group_indices or self.layout.num_lcm_blocks < 1:
            return
        targets = [(self.host_storage, self._transfer_geometry, self._restore_l2_lane)]
        if (
            self.snapshot_storage is not None
            and self.snapshot_storage is not self.host_storage
        ):
            targets.append(
                (
                    self.snapshot_storage,
                    self._snapshot_geometry,
                    self._restore_pool_lane,
                )
            )
        for storage, geometry, lane in targets:
            if storage is None or geometry is None or storage.num_host_lcm_blocks < 1:
                continue
            launch = dict(
                device_buffers=self.layout.buffers,
                host_buffer=storage.host_buffer,
                geometry=geometry,
                stream=self.load_stream,
                prerequisite_stream=device_module.current_stream(),
                backend=self.transfer_backend,
            )
            warmed_layer_ready = False
            for group_index in group_indices:
                lane.start_d2h([(group_index, 1, 1)], **launch)
                lane.start_h2d([(group_index, 1, 1)], **launch)
                self.load_stream.synchronize()
                if (
                    not warmed_layer_ready
                    and storage is self.host_storage
                    and self._load_lanes
                    and geometry.layer_slices
                ):
                    warmed_layer_ready = self._warmup_l2_layer_ready(
                        group_index, storage, geometry
                    )

    def _warmup_l2_layer_ready(self, group_index: int, storage, geometry) -> bool:
        """Warm the L2 layer-ready H2D kernel and layer spin waiter at init."""
        workspace = self._load_lanes[0].workspace
        device = self.layout.buffers[0].device
        sample = [(group_index, 1, 1)]
        effective_backend = (
            geometry.resolve_backend(sample, backend=self.transfer_backend)
            if self.transfer_backend == "hybrid"
            else self.transfer_backend
        )
        num_blocks, _ = workspace.load_block_transfers(sample, geometry=geometry)
        with (
            device_module.stream(self.load_stream),
            self._memory_saver_adapter.named_region("cache_transfer"),
        ):
            mode = workspace.prepare_backend(
                self.layout.buffers,
                storage.host_buffer,
                backend=effective_backend,
            )
            if not mode.layer_ready:
                return False
            if mode.uses_device_tables:
                workspace.commit_block_transfers(num_blocks, device, non_blocking=False)
            flags = workspace.prepare_layer_ready(len(geometry.layer_slices), device)
            transfer_cache_blocks(
                "h2d",
                self.layout.buffers,
                storage.host_buffer,
                geometry,
                workspace,
                self.load_stream,
                num_blocks=num_blocks,
                geometry_offset=0,
                num_geometry_rows=geometry.num_field_rows,
                backend=effective_backend,
                layer_ready_flags=flags,
                grid_cap=None,
            )
            self.load_stream.synchronize()
            # transfer_cache_blocks released every layer slot to 1, so this
            # returns after one load.
            wait_layer_ready(flags, 0)
            if flags.numel() > 1:
                # Warm the non-16-byte-aligned slice class (4-byte offset)
                # used by multi-tracker consumer views.
                wait_layer_ready(flags[1:], 0)
            device_module.current_stream().synchronize()
            return True

    def _batch_uses_kernel_transfer(
        self,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        is_l2: bool,
    ) -> bool:
        """Whether copying ``transfers`` launches any SM kernel."""
        if not transfers:
            return False
        if is_l2 and self._prefix is not None and self._prefix.requires_kernel:
            return True
        uses_kernels = (
            self._l2_uses_kernel_transfers
            if is_l2
            else self._snapshot_uses_kernel_transfers
        )
        if not uses_kernels:
            return False
        geometry = self._transfer_geometry if is_l2 else self._snapshot_geometry
        if geometry is None:
            return False
        return bool(
            geometry.batch_uses_kernel_transfer(
                transfers, backend=self.transfer_backend
            )
        )

    def _submit_pinned_write(
        self, *, uses_kernel: bool, start: Callable[[], Any]
    ) -> None:
        """Submit a pinned D2H write and track its event if it launches kernels."""
        try:
            finish = start()
        except BaseException:
            # Pinned sources stay valid, so zeroing needs no immediate fence,
            # but any partially enqueued D2H kernel must still be fenced before
            # the next cooperative all-SM forward.
            if uses_kernel:
                tail = device_module.Event()
                tail.record(self.write_stream)
                self._unretired_write_event = tail
            raise
        if finish is not None and uses_kernel:
            self._unretired_write_event = finish

    def submit_write_backs(
        self, cache_ops: Sequence, *, prerequisite_stream, fence_stream
    ) -> None:
        """Enqueue the plan's D2H copies on the write stream.

        Must run BEFORE the plan's Device-to-Device copies and page zeroing.
        Every copy is ordered behind ``prerequisite_stream`` -- here the
        stream the forwards wrote the source pages on -- so it reads their
        final bytes. The scheduler marks each L2 op and ``SnapshotOp``
        ``source_pinned``: a pinned op's sources stay cached and unevictable
        until the ACK, so its copy rides the write stream without fencing the
        plan's zeroing or ordinary forwards (cooperative all-SM forwards fence
        pending kernel-IO writes later via ``fence_pending_transfers``); an
        unpinned op's sources may already be granted to another request in this
        very plan, so it goes first and ``fence_stream`` waits on its
        completion -- the plan's copies, zeroing, load-backs, restores and
        forwards are ordered behind that wait. Unpinned ``SnapshotOp`` entries
        follow the stream-ordered L2 rows on the same stream, so the one fence
        covers both legs; pinned ``SnapshotOp`` entries run after that fence
        ahead of pinned L2 write-backs so slot-state exports and their
        cooperative-forward fence precede both pinned KV payloads with zero
        ``fence_stream`` stall.

        Args:
            cache_ops: The round's cache ops as ``scheduler_utils.
                cache_ops_from_plan`` adapts them; the ``Cache.WriteBackOp``
                batches and the per-request ``SnapshotOp`` entries are read
                here, the rest belongs to ``submit_load_backs``.
            prerequisite_stream: The stream whose completed work every copy
                must observe -- the model executor's execution stream, where
                the forwards wrote the source pages and the slot state.
            fence_stream: The stream a stream-ordered op's completion fences
                -- the one the plan's Device-to-Device copies and page zeroing
                run on next.
        """
        num_groups = len(self.layout.groups)
        ordered_op_ids: list[int] = []
        ordered_transfers = _BlockTransferAccumulator(num_groups)
        pinned_op_ids: list[int] = []
        pinned_transfers = _BlockTransferAccumulator(num_groups)
        ordered_snapshot_ops: list[SnapshotOp] = []
        ordered_snapshot_transfers: list[tuple[int, int, int]] = []
        pinned_snapshot_ops: list[SnapshotOp] = []
        pinned_snapshot_transfers: list[tuple[int, int, int]] = []
        # The whole plan is validated and translated before the first launch:
        # a bad op must not leave the ordered rows in flight without the
        # fence that follows them.
        for operation in cache_ops:
            if isinstance(operation, Cache.WriteBackOp):
                self._append_write_backs(
                    operation,
                    ordered_op_ids=ordered_op_ids,
                    ordered_transfers=ordered_transfers,
                    pinned_op_ids=pinned_op_ids,
                    pinned_transfers=pinned_transfers,
                )
            elif isinstance(operation, SnapshotOp):
                if operation.source_pinned:
                    pinned_snapshot_ops.append(operation)
                    self._append_snapshot_store(
                        operation, transfers=pinned_snapshot_transfers
                    )
                else:
                    ordered_snapshot_ops.append(operation)
                    self._append_snapshot_store(
                        operation, transfers=ordered_snapshot_transfers
                    )
        self._check_distinct(ordered_snapshot_ops + pinned_snapshot_ops)
        ordered_batch = ordered_transfers.build() if ordered_op_ids else ()
        fence = None
        try:
            fence = self._start_writing(
                ordered_op_ids,
                ordered_batch,
                lane=self._ordered_write_lane,
                prerequisite_stream=prerequisite_stream,
            )
            if ordered_snapshot_ops:
                # Recorded after the ordered L2 rows on the same stream, so
                # waiting on it waits on both legs.
                fence = self._start_snapshot_store(
                    ordered_snapshot_ops,
                    ordered_snapshot_transfers,
                    lane=self._snapshot_write_lane,
                    prerequisite_stream=prerequisite_stream,
                )
        except BaseException:
            # Whatever of the two legs launched is in flight on the write
            # stream without its event (an exporter raised mid-export, a lane
            # failed); fence the stream's tail anyway, or the plan's zeroing
            # could run over copy sources still being read.
            tail = device_module.Event()
            tail.record(self.write_stream)
            fence_stream.wait_event(tail)
            self._unretired_write_event = None
            raise
        if fence is not None:
            fence_stream.wait_event(fence)
            self._unretired_write_event = None
        pinned_batch = pinned_transfers.build() if pinned_op_ids else ()
        if pinned_snapshot_ops:
            # Enqueue pinned snapshot stores before pinned L2 write-backs so
            # slot-state exports (and their cooperative-forward fence) precede
            # both pinned KV payloads on write_stream; later pinned L2 kernel
            # transfers extend the cooperative fence in _submit_pinned_write.
            self._start_snapshot_store(
                pinned_snapshot_ops,
                pinned_snapshot_transfers,
                lane=self._pinned_snapshot_write_lane,
                prerequisite_stream=prerequisite_stream,
            )
        self._submit_pinned_write(
            uses_kernel=self._batch_uses_kernel_transfer(pinned_batch, is_l2=True),
            start=lambda: self._start_writing(
                pinned_op_ids,
                pinned_batch,
                lane=self._pinned_write_lane,
                prerequisite_stream=prerequisite_stream,
            ),
        )

    def fence_pending_transfers(self, fence_stream) -> None:
        """Order ``fence_stream`` behind any unfenced kernel-IO write or load.

        Pure DMA transfers use copy engines rather than SMs, so they do not
        record unretired events and stay overlapped. ``fence_stream`` must be
        the same default stream passed to ``submit_write_backs``, since
        stream-ordered writes fenced onto it also retire earlier write-stream
        events.

        Args:
            fence_stream: Default stream to wait on pending kernel-IO write
                and load completion events before launching a cooperative
                all-SM forward.
        """
        if self._unretired_write_event is not None:
            fence_stream.wait_event(self._unretired_write_event)
            self._unretired_write_event = None
        if self._unretired_load_event is not None:
            fence_stream.wait_event(self._unretired_load_event)
            self._unretired_load_event = None

    def submit_load_backs(self, cache_ops: Sequence, *, prerequisite_stream) -> None:
        """Launch the plan's H2D loads; runs after the plan's page zeroing.

        The device handle calls it on every plan, cache ops or none: it also
        points the layerwise load trackers at this plan's load, or at none,
        which is what the forward's layers and a prefill graph replay's
        segments wait on.

        Every load-back row reads a Host L2 entry that is already there (an
        L3 prefetch, when one ran, filled and published it before the
        request was admitted), so a load cannot miss. A ``RestoreOp`` rides
        the same load stream with its rows split by source tier (the
        request's pinned L2 entries, the pool's tail pages), then its
        slot-state import; it arms no layerwise tracker, because the request
        is not schedulable until the ACK, and its destinations are
        overwritten whole rather than zeroed first.

        Args:
            cache_ops: The round's cache ops as ``scheduler_utils.
                cache_ops_from_plan`` adapts them; the ``Cache.LoadBackOp``
                batches and the per-request ``RestoreOp`` entries are read
                here.
            prerequisite_stream: The stream whose completed work every copy
                must observe -- the one the plan's page zeroing ran on, behind
                the store fence and the forwards in flight, so no earlier
                write to a destination lands after its copy.
        """
        num_groups = len(self.layout.groups)
        op_ids: list[int] = []
        transfers = _BlockTransferAccumulator(num_groups)
        restore_ops: list[RestoreOp] = []
        load_observations = []
        restore_observations = []
        restore_rows: dict[HostTier, list[tuple[int, int, int]]] = {
            HostTier.L2: [],
            HostTier.SNAPSHOT_POOL: [],
        }
        for operation in cache_ops:
            if isinstance(operation, Cache.LoadBackOp):
                batch_op_ids = operation.op_ids
                self._append_columnar_batch(
                    batch_op_ids,
                    operation.group_ids,
                    operation.src_pages,
                    operation.dst_pages,
                    collected_op_ids=op_ids,
                    accumulator=transfers,
                    source_is_device=False,
                    tier=HostTier.L2,
                )
                if self._cache_observations.enabled:
                    # An unobserved wire batch has no trustworthy admission
                    # identity. Keep its ACK and report missing evidence.
                    load_observations.append(
                        ObservationBatch(dropped=len(batch_op_ids))
                    )
            elif isinstance(operation, PrefixLoadOp):
                op_acc = (
                    _BlockTransferAccumulator(num_groups)
                    if self._cache_observations.enabled
                    else None
                )
                d_groups, h_groups = self._translate_columnar_op(
                    operation.op_id,
                    [row.group_id for row in operation.transfers],
                    [row.source_page for row in operation.transfers],
                    [row.destination_page for row in operation.transfers],
                    source_is_device=False,
                    tier=HostTier.L2,
                )
                op_ids.append(int(operation.op_id))
                transfers.append_pairs(d_groups, h_groups)
                if op_acc is not None:
                    op_acc.append_pairs(d_groups, h_groups)
                    load_observations.append(
                        observe_copy(
                            kind="prefix_load",
                            op_id=operation.op_id,
                            request_id=operation.request_id,
                            request_pool_index=operation.telemetry.request_pool_index,
                            telemetry=operation.telemetry,
                            l2=count_owned_rows(op_acc.build(), self.layout.groups),
                            pool=CopyCounts(0, 0),
                            slot_state_image_bytes=0,
                        )
                    )
            elif isinstance(operation, RestoreOp):
                restore_ops.append(operation)
                restore_observations.append(
                    self._append_restore(operation, rows_by_tier=restore_rows)
                )
        self._check_distinct(restore_ops)
        # Loads first: the forward reads them layer by layer behind the
        # layerwise fences, while a restore is read by nothing this round, so
        # it rides the same stream behind them instead of delaying them.
        load_index = self._start_loading(
            op_ids,
            transfers.build() if op_ids else (),
            prerequisite_stream=prerequisite_stream,
            observations=ObservationBatch(
                tuple(
                    record for batch in load_observations for record in batch.records
                ),
                sum(batch.dropped for batch in load_observations),
            ),
        )
        for tracker, _ in self._load_trackers:
            tracker.set_consumers(load_index if load_index is not None else -1)
        if restore_ops:
            self._start_restore(
                restore_ops,
                restore_rows,
                prerequisite_stream=prerequisite_stream,
                observations=ObservationBatch(
                    tuple(
                        record
                        for batch in restore_observations
                        for record in batch.records
                    ),
                    sum(batch.dropped for batch in restore_observations),
                ),
            )

    def _translate_columnar_op(
        self,
        op_id: int,
        groups: Sequence[int],
        sources: Sequence[int],
        destinations: Sequence[int],
        *,
        source_is_device: bool,
        tier: HostTier,
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Translate one op's transfer rows into this rank's per-group arrays.

        Returns:
            ``(device_groups, host_groups)`` of local block IDs per group.

        Raises:
            ValueError: If the op carries no rows or ragged row vectors.
        """
        # An op with no rows at all is a malformed plan: the scheduler
        # would hold a ticket for a copy nobody performs.
        if len(groups) == 0:
            raise ValueError(f"cache operation {op_id} carries no transfers")
        if not (len(groups) == len(sources) == len(destinations)):
            raise ValueError(f"ragged cache operation {op_id}")
        if self.host_primary_group_ids:
            for group in groups:
                group_idx = int(group)
                if (
                    0 <= group_idx < len(self.layout.groups)
                    and self.layout.groups[group_idx].group_id
                    in self.host_primary_group_ids
                ):
                    raise ValueError(
                        f"cache op {op_id} attempted D2H/H2D transfer for "
                        f"primary_tier=Host group "
                        f"{self.layout.groups[group_idx].group_id!r}"
                    )
        device_blocks, host_blocks = (
            (sources, destinations) if source_is_device else (destinations, sources)
        )
        return self._owners(tier).owned_group_pairs(groups, device_blocks, host_blocks)

    def _append_columnar_batch(
        self,
        operation_ids: Sequence[int],
        group_ids: Sequence[Sequence[int]],
        src_blocks: Sequence[Sequence[int]],
        dst_blocks: Sequence[Sequence[int]],
        *,
        collected_op_ids: list[int],
        accumulator: _BlockTransferAccumulator,
        source_is_device: bool,
        tier: HostTier,
    ) -> None:
        """Translate a batch of ops and append their rows to ``accumulator``.

        Each op's ID is appended to ``collected_op_ids`` in op order.

        Raises:
            ValueError: If the batch's per-op vectors differ in length.
        """
        if not (
            len(operation_ids) == len(group_ids) == len(src_blocks) == len(dst_blocks)
        ):
            raise ValueError("ragged cache operation batch")
        for op_id, groups, sources, destinations in zip(
            operation_ids, group_ids, src_blocks, dst_blocks
        ):
            d_groups, h_groups = self._translate_columnar_op(
                op_id,
                groups,
                sources,
                destinations,
                source_is_device=source_is_device,
                tier=tier,
            )
            collected_op_ids.append(int(op_id))
            accumulator.append_pairs(d_groups, h_groups)

    def _append_write_backs(
        self,
        operation,
        *,
        ordered_op_ids: list[int],
        ordered_transfers: _BlockTransferAccumulator,
        pinned_op_ids: list[int],
        pinned_transfers: _BlockTransferAccumulator,
    ) -> None:
        """Route each op of ``operation`` to the ordered or pinned write lane.

        Translates every op's rows to this rank's local block IDs and appends
        them, with the op ID, to the pinned lane's lists when its source is
        pinned and to the ordered lane's lists otherwise.

        Raises:
            ValueError: If the op vectors of ``operation`` differ in length.
        """
        # Read nanobind vector attributes once outside the loop so multi-op
        # batches never repeatedly marshal C++ std::vector fields to Python.
        source_pinned = operation.source_pinned
        op_ids = operation.op_ids
        group_ids = operation.group_ids
        src_pages = operation.src_pages
        dst_pages = operation.dst_pages
        if not (
            len(source_pinned)
            == len(op_ids)
            == len(group_ids)
            == len(src_pages)
            == len(dst_pages)
        ):
            raise ValueError("ragged cache operation batch")
        for op_id, groups, sources, destinations, pinned in zip(
            op_ids, group_ids, src_pages, dst_pages, source_pinned
        ):
            d_groups, h_groups = self._translate_columnar_op(
                op_id,
                groups,
                sources,
                destinations,
                source_is_device=True,
                tier=HostTier.L2,
            )
            target_op_ids, target_acc = (
                (pinned_op_ids, pinned_transfers)
                if pinned
                else (ordered_op_ids, ordered_transfers)
            )
            target_op_ids.append(int(op_id))
            target_acc.append_pairs(d_groups, h_groups)

    def _owners(self, tier: HostTier) -> BlockOwnerTranslation:
        """The ownership translation of one Host tier; raises without the tier."""
        if tier is HostTier.L2:
            if self.block_owners is None:
                raise RuntimeError(
                    "cache op names Host L2 blocks but this engine has no L2 tier "
                    "(--disable-kvstore)"
                )
            return self.block_owners
        if self.snapshot_block_owners is None:
            raise RuntimeError(
                "cache op names snapshot-pool blocks but this engine has no "
                "retraction snapshot pool (--retraction-snapshot-ratio 0)"
            )
        return self.snapshot_block_owners

    def _owned_rows(
        self,
        op_id: int,
        groups: Sequence[int],
        sources: Sequence[int],
        destinations: Sequence[int],
        *,
        source_is_device: bool,
        tier: HostTier,
    ) -> list[tuple[int, tuple[int, int, int]]]:
        """One op's wire rows through the ownership translation of ``tier``.

        The one place rows become ``(group_index, device_block, host_block)``:
        every row passes the translation on both ends, so a sharded group's
        row is kept only by the rank that owns it (the scheduler pairs blocks
        of equal residue) and a replicated group's row translates to itself.

        Returns:
            ``(position, local_row)`` for the rows this rank keeps, with
            ``position`` indexing the op's wire rows.
        """
        if not (len(groups) == len(sources) == len(destinations)):
            raise ValueError(f"ragged cache operation {op_id}")
        rows = []
        for group, source, destination in zip(groups, sources, destinations):
            group_idx = int(group)
            if (
                self.host_primary_group_ids
                and 0 <= group_idx < len(self.layout.groups)
                and self.layout.groups[group_idx].group_id
                in self.host_primary_group_ids
            ):
                raise ValueError(
                    f"cache op {op_id} attempted D2H/H2D transfer for "
                    f"primary_tier=Host group "
                    f"{self.layout.groups[group_idx].group_id!r}"
                )
            device_block_id, host_block_id = (
                (source, destination) if source_is_device else (destination, source)
            )
            rows.append((group_idx, int(device_block_id), int(host_block_id)))
        return self._owners(tier).owned_positions(rows)

    def _append_transfers(
        self,
        operation_ids: Sequence[int],
        group_ids: Sequence[Sequence[int]],
        src_blocks: Sequence[Sequence[int]],
        dst_blocks: Sequence[Sequence[int]],
        *,
        collected_op_ids: list[int],
        transfers: list[tuple[int, int, int]],
        source_is_device: bool,
        tier: HostTier,
    ) -> None:
        """Collect one batch's ops and this rank's local block triples.

        Every row passes :meth:`_owned_rows`. An op whose every row belongs
        to other ranks is still collected: this rank acknowledges it from an
        empty copy.

        """
        if not (
            len(operation_ids) == len(group_ids) == len(src_blocks) == len(dst_blocks)
        ):
            raise ValueError("ragged cache operation batch")
        for op_id, groups, sources, destinations in zip(
            operation_ids, group_ids, src_blocks, dst_blocks
        ):
            # An op with no rows at all is a malformed plan: the scheduler
            # would hold a ticket for a copy nobody performs.
            if not groups:
                raise ValueError(f"cache operation {op_id} carries no transfers")
            kept = self._owned_rows(
                op_id,
                groups,
                sources,
                destinations,
                source_is_device=source_is_device,
                tier=tier,
            )
            collected_op_ids.append(int(op_id))
            transfers.extend(row for _, row in kept)

    def _check_snapshot_op(self, op: SnapshotOp | RestoreOp) -> None:
        if self.snapshot_storage is None:
            raise RuntimeError(
                f"{type(op).__name__} {op.op_id} needs the retraction snapshot pool, "
                "which --retraction-snapshot-ratio 0 removed"
            )
        if not 1 <= int(op.snapshot_slot) <= self.max_retracted_requests:
            raise IndexError(
                f"snapshot slot {op.snapshot_slot} outside "
                f"[1, {self.max_retracted_requests}] for op {op.op_id}"
            )

    def _append_snapshot_store(
        self, op: SnapshotOp, *, transfers: list[tuple[int, int, int]]
    ) -> None:
        """A store's tail rows. Empty transfers are legal: every page of the
        victim went to L2 and the image is its slot state alone."""
        self._check_snapshot_op(op)
        if not op.transfers:
            return
        ignored: list[int] = []
        self._append_transfers(
            [op.op_id],
            [[t.group_id for t in op.transfers]],
            [[t.source_page for t in op.transfers]],
            [[t.destination_page for t in op.transfers]],
            collected_op_ids=ignored,
            transfers=transfers,
            source_is_device=True,
            tier=HostTier.SNAPSHOT_POOL,
        )

    def _append_restore(
        self, op: RestoreOp, *, rows_by_tier: dict[HostTier, list[tuple[int, int, int]]]
    ) -> ObservationBatch:
        """A restore's rows, split by the Host tier each one reads. Empty
        transfers are legal, mirroring the store: the image is its slot state
        alone."""
        starts = {
            tier: len(rows_by_tier[tier])
            for tier in (HostTier.L2, HostTier.SNAPSHOT_POOL)
        }
        self._check_snapshot_op(op)
        if len(op.source_tier) != len(op.transfers):
            raise ValueError(f"ragged cache operation {op.op_id}")
        for tier in (HostTier.L2, HostTier.SNAPSHOT_POOL):
            rows = [
                transfer
                for transfer, source_tier in zip(op.transfers, op.source_tier)
                if HostTier(source_tier) is tier
            ]
            if not rows:
                continue
            ignored: list[int] = []
            self._append_transfers(
                [op.op_id],
                [[t.group_id for t in rows]],
                [[t.source_page for t in rows]],
                [[t.destination_page for t in rows]],
                collected_op_ids=ignored,
                transfers=rows_by_tier[tier],
                source_is_device=False,
                tier=tier,
            )

        if not self._cache_observations.enabled:
            return ObservationBatch()
        return observe_copy(
            kind="snapshot_restore",
            op_id=op.op_id,
            request_id=op.request_id,
            request_pool_index=op.request_pool_index,
            telemetry=op.telemetry,
            l2=count_owned_rows(
                rows_by_tier[HostTier.L2][starts[HostTier.L2] :], self.layout.groups
            ),
            pool=count_owned_rows(
                rows_by_tier[HostTier.SNAPSHOT_POOL][starts[HostTier.SNAPSHOT_POOL] :],
                self.layout.groups,
            ),
            slot_state_image_bytes=self.blob_bytes,
        )

    @staticmethod
    def _check_distinct(ops: Sequence[SnapshotOp | RestoreOp]) -> None:
        """One plan names each snapshot op id and each arena row at most once.

        Runs with the other plan checks, before any copy is launched.
        """
        op_ids = [int(op.op_id) for op in ops]
        if len(set(op_ids)) != len(op_ids):
            raise ValueError(f"duplicate snapshot op id in one plan: {op_ids}")
        slots = [int(op.snapshot_slot) for op in ops]
        if len(set(slots)) != len(slots):
            raise ValueError(f"duplicate snapshot slot in one plan: {slots}")

    def _transfer_timing(
        self, phase: str, operation_count: int, l2_rows: Sequence, pool_rows: Sequence
    ) -> TransferTiming | None:
        """Capture copy payload and submission time only for opt-in cache tracing."""
        if not self._cache_observations.enabled:
            return None
        return TransferTiming(
            phase,
            operation_count,
            time.perf_counter_ns(),
            count_owned_rows(l2_rows, self.layout.groups),
            count_owned_rows(pool_rows, self.layout.groups),
        )

    @staticmethod
    def _observe_ready(ack: _Ack) -> _Ack:
        if ack.transfer_timing is None:
            return ack
        return ack._replace(observed_ready_ns=time.perf_counter_ns())

    def _complete_observations(self, ack: _Ack) -> None:
        """Publish bounded CPU observations after the copy event was observed ready."""
        observed = (
            ack.timing.complete(ack.observations)
            if ack.timing is not None
            else ack.observations
        )
        self._cache_observations.extend(observed)
        if ack.transfer_timing is not None:
            assert ack.observed_ready_ns is not None
            self._cache_observations.extend(
                ObservationBatch((ack.transfer_timing.complete(ack.observed_ready_ns),))
            )

    def _start_snapshot_store(
        self,
        ops: Sequence[SnapshotOp],
        transfers: Sequence[tuple[int, int, int]],
        *,
        lane: HostTransferLane,
        prerequisite_stream,
    ):
        """Image the ops' tail rows and slot state on the write stream.

        Returns the completion event recorded after the store and exports. For
        unpinned ops the caller fences ``fence_stream`` on it; for
        ``source_pinned`` ops the scheduler retains the victim's Device pages
        and request-pool slot until ``SnapshotDoneEvent`` lands. On pinned ops,
        tiny slot-state exports run before large KV-page DMA copies so the
        cooperative-forward fence retires any slot-state GPU kernel without
        stalling behind Copy Engine DMA payloads.
        """
        is_pinned = lane is self._pinned_snapshot_write_lane
        if self.attn_tp_rank == 0:
            logger.info(
                f"[snapshot] store started: operations={len(ops):d} blocks="
                f"{len(transfers):d} pinned={is_pinned!s}",
            )
        transfer_timing = self._transfer_timing(
            "snapshot_store", len(ops), (), transfers
        )
        self.write_stream.wait_stream(prerequisite_stream)
        transfers_use_kernel = is_pinned and self._batch_uses_kernel_transfer(
            transfers, is_l2=False
        )
        has_slot_state = bool(
            self._slot_state is not None and self._slot_state.segments
        )
        slot_fence_recorded = False

        def _export_slot_state() -> None:
            for op in ops:
                self._slot_state.export(
                    int(op.request_pool_index),
                    self.blob_arena[int(op.snapshot_slot)],
                    self.write_stream,
                    admission_id=op.admission_id,
                )

        try:
            if is_pinned:
                _export_slot_state()
                if has_slot_state and transfers and not transfers_use_kernel:
                    slot_state_done = device_module.Event()
                    slot_state_done.record(self.write_stream)
                    self._unretired_write_event = slot_state_done
                    slot_fence_recorded = True
            if transfers:
                lane.start_d2h(
                    transfers,
                    device_buffers=self.layout.buffers,
                    host_buffer=self.snapshot_storage.host_buffer,
                    geometry=self._snapshot_geometry,
                    stream=self.write_stream,
                    prerequisite_stream=None,
                    backend=self.transfer_backend,
                )
            if not is_pinned:
                _export_slot_state()
            finish = device_module.Event()
            finish.record(self.write_stream)
        except BaseException:
            if is_pinned and (
                transfers_use_kernel or (has_slot_state and not slot_fence_recorded)
            ):
                tail = device_module.Event()
                tail.record(self.write_stream)
                self._unretired_write_event = tail
            raise
        if self._use_host_signal_poller():
            from tokenspeed.runtime.engine.host_signal_emitter import LANE_L2_WRITE

            self._signal_emitter.emit_cache_op(
                LANE_L2_WRITE,
                "SnapshotDoneEvent",
                [int(op.op_id) for op in ops],
                stream=self.write_stream,
            )
        else:
            self._completions.push(
                finish,
                _Ack(
                    kind=_AckKind.SNAPSHOT,
                    op_ids=[int(op.op_id) for op in ops],
                    transfer_timing=transfer_timing,
                ),
            )
        if is_pinned and (transfers_use_kernel or (has_slot_state and not transfers)):
            self._unretired_write_event = finish
        return finish

    def _start_restore(
        self,
        ops: Sequence[RestoreOp],
        rows_by_tier: dict[HostTier, Sequence[tuple[int, int, int]]],
        *,
        prerequisite_stream,
        observations: ObservationBatch = ObservationBatch(),
    ) -> None:
        """Copy slot state and both tiers' rows into the restored requests.

        Tiny slot-state imports run before large KV-page copies (disjoint
        buffers) so cooperative forwards fence any slot-state GPU kernel without
        stalling behind pure Copy Engine DMA transfers. One final event after
        all copies publishes ``RestoreDone`` per op; the layerwise tracker is
        not armed.
        """
        if get_is_capture_mode():
            raise RuntimeError("a snapshot restore must run outside graph capture")
        l2_rows = rows_by_tier[HostTier.L2]
        pool_rows = rows_by_tier[HostTier.SNAPSHOT_POOL]
        if self.attn_tp_rank == 0:
            logger.info(
                f"[snapshot] restore started: operations={len(ops):d} "
                f"l2_blocks={len(l2_rows):d} pool_blocks={len(pool_rows):d}",
            )
        has_transfers = bool(l2_rows or pool_rows)
        transfers_use_kernel = self._batch_uses_kernel_transfer(
            l2_rows, is_l2=True
        ) or self._batch_uses_kernel_transfer(pool_rows, is_l2=False)
        has_slot_state = bool(
            self._slot_state is not None and self._slot_state.segments
        )
        transfer_timing = self._transfer_timing(
            "snapshot_restore", len(ops), l2_rows, pool_rows
        )
        self.load_stream.wait_stream(prerequisite_stream)
        slot_fence_recorded = False
        try:
            for op in ops:
                self._slot_state.import_(
                    int(op.request_pool_index),
                    self.blob_arena[int(op.snapshot_slot)],
                    self.load_stream,
                    admission_id=op.admission_id,
                )
            if has_slot_state and has_transfers and not transfers_use_kernel:
                slot_state_done = device_module.Event()
                slot_state_done.record(self.load_stream)
                self._unretired_load_event = slot_state_done
                slot_fence_recorded = True
            if l2_rows:
                # The joint ACK fences the entire image. No layer is consumed early.
                assert self._prefix is not None
                self._prefix.restore(l2_rows, self._restore_l2_lane, self.load_stream)
            if pool_rows:
                self._restore_pool_lane.start_h2d(
                    pool_rows,
                    device_buffers=self.layout.buffers,
                    host_buffer=self.snapshot_storage.host_buffer,
                    geometry=self._snapshot_geometry,
                    stream=self.load_stream,
                    prerequisite_stream=None,
                    backend=self.transfer_backend,
                )
            finish = device_module.Event()
            finish.record(self.load_stream)
        except BaseException:
            if transfers_use_kernel or (has_slot_state and not slot_fence_recorded):
                tail = device_module.Event()
                tail.record(self.load_stream)
                self._unretired_load_event = tail
            raise
        if self._use_host_signal_poller():
            from tokenspeed.runtime.engine.host_signal_emitter import LANE_L2_LOAD

            self._signal_emitter.emit_cache_op(
                LANE_L2_LOAD,
                "RestoreDoneEvent",
                [int(op.op_id) for op in ops],
                stream=self.load_stream,
            )
        else:
            self._completions.push(
                finish,
                _Ack(
                    kind=_AckKind.RESTORE,
                    op_ids=[int(op.op_id) for op in ops],
                    observations=observations,
                    transfer_timing=transfer_timing,
                ),
            )
        if transfers_use_kernel or (has_slot_state and not has_transfers):
            self._unretired_load_event = finish

    def _start_writing(
        self,
        op_ids: Sequence[int],
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        lane: HostTransferLane,
        prerequisite_stream,
    ):
        """Launch one D2H batch on the write stream.

        Returns:
            The batch's completion event, or None when the lane has no ops
            this round.
        """
        if not op_ids:
            return None
        op_ids = _ordered_unique(op_ids)
        if self.attn_tp_rank == 0:
            logger.info(
                f"[L2] writeback started: operations={len(op_ids):d} blocks="
                f"{len(transfers):d} pinned={lane is self._pinned_write_lane!s}",
            )
        transfer_timing = self._transfer_timing(
            "write_back", len(op_ids), transfers, ()
        )
        assert self._prefix is not None
        write = self._prefix.write_back(
            transfers, lane, self.write_stream, prerequisite_stream=prerequisite_stream
        )
        if self._use_host_signal_poller():
            from tokenspeed.runtime.engine.host_signal_emitter import LANE_L2_WRITE

            self._signal_emitter.emit_cache_op(
                LANE_L2_WRITE,
                "WriteBackDoneEvent",
                op_ids,
                stream=self.write_stream,
            )
        else:
            self._completions.push(
                write.finish,
                _Ack(
                    kind=_AckKind.WRITE_BACK,
                    report_write=write.report,
                    op_ids=op_ids,
                    transfer_timing=transfer_timing,
                ),
            )
        return write.finish

    def _start_loading(
        self,
        op_ids: Sequence[int],
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        prerequisite_stream,
        observations: ObservationBatch = ObservationBatch(),
    ) -> int | None:
        if self._load_poisoned:
            raise RuntimeError(
                "L2 cache executor is poisoned after failed Host-load retirement"
            )
        if not op_ids:
            return None
        if get_is_capture_mode():
            raise RuntimeError("Host cache load must run outside CUDA Graph capture")
        op_ids = _ordered_unique(op_ids)
        transfer_timing = self._transfer_timing(
            "prefix_load", len(op_ids), transfers, ()
        )
        if not transfers:
            # Every row belongs to other KVP ranks: nothing to copy, no layer
            # fence to arm (the trackers see no load this round), and the op
            # is acknowledged from an empty copy -- the hooks' replica
            # intersection completes it once the owners have copied theirs.
            if self._use_host_signal_poller():
                from tokenspeed.runtime.engine.host_signal_emitter import (
                    LANE_L2_LOAD,
                )

                self._signal_emitter.emit_cache_op(
                    LANE_L2_LOAD,
                    "LoadBackDoneEvent",
                    list(op_ids),
                    immediate=True,
                )
            else:
                with self._ack_lock:
                    self._ready_load_acks.append(
                        _Ack(
                            _AckKind.LOAD_BACK,
                            list(op_ids),
                            observations,
                            transfer_timing=transfer_timing,
                        )
                    )
            return None
        if self.attn_tp_rank == 0:
            logger.info(
                f"[L2] load started: operations={len(op_ids):d} blocks="
                f"{len(transfers):d}",
            )

        # The device handle orders the prerequisite stream behind the
        # forwards in flight and the plan's zeroing before submitting the
        # load. Recording the start event there makes the H2D copy wait for
        # both; per-layer ready flags
        # (Triton) or events (DMA) then keep model consumers from reading
        # partially restored cache state.
        load_index = None
        flags = None
        used_kernel = False
        active_trackers = []
        try:
            for tracker, consumer_count in self._load_trackers:
                current_load_index = tracker.begin_load()
                load_events = tracker.event_sets[current_load_index]
                # Register the generation immediately after begin_load so an
                # exception in tracker convergence or start-event setup still
                # retires every target/draft event set that advanced.
                active_trackers.append((load_events, consumer_count))
                if load_index is None:
                    load_index = current_load_index
                elif current_load_index != load_index:
                    raise RuntimeError("target and draft Host-load trackers diverged")
                load_events.start_event.record(prerequisite_stream)
                load_events.start_event.wait(self.load_stream)
            if load_index is None:
                raise RuntimeError("cache transfer layout has no layer consumers")

            assert self._prefix is not None
            # Until preparation succeeds, conservatively retire any kernels
            # it may have enqueued before raising.
            used_kernel = self._l2_uses_kernel_transfers
            with (
                device_module.stream(self.load_stream),
                self._memory_saver_adapter.named_region("cache_transfer"),
            ):
                load = self._prefix.prepare_load(
                    transfers, self._load_lanes[load_index], self.load_stream
                )
            used_kernel = load.uses_kernel
            flags = load.flags
            if flags is not None:
                for load_events, _ in active_trackers:
                    load_events.layer_ready_init_event.record(self.load_stream)
            timing = None
            if self._cache_observations.enabled:
                self._next_copy_batch_id += 1
                timing = PendingCopyTiming(
                    batch_id=self._next_copy_batch_id,
                    backend=load.backend,
                    groups=self.layout.groups,
                    rows=transfers,
                    device_kind=self.layout.buffers[0].device.type,
                    device_module=device_module,
                    stream=self.load_stream,
                )
            finish = self._submit_prefix_load(load, active_trackers)
            if timing is not None and timing.finish is not None:
                timing.finish.record(self.load_stream)
                finish = timing.finish
            if self._use_host_signal_poller():
                from tokenspeed.runtime.engine.host_signal_emitter import (
                    LANE_L2_LOAD,
                )

                self._signal_emitter.emit_cache_op(
                    LANE_L2_LOAD,
                    "LoadBackDoneEvent",
                    op_ids,
                    stream=self.load_stream,
                )
            else:
                self._completions.push(
                    finish,
                    _Ack(
                        kind=_AckKind.LOAD_BACK,
                        op_ids=op_ids,
                        observations=observations,
                        transfer_timing=transfer_timing,
                        timing=timing,
                    ),
                )
            if used_kernel:
                self._unretired_load_event = finish
            return load_index
        except BaseException as original_error:
            self._retire_failed_load(
                active_trackers,
                flags,
                original_error,
                fence_load_stream=used_kernel or flags is not None,
            )
            raise

    def _submit_prefix_load(self, load: PrefixLoad, active_trackers):
        """Bind target and draft consumers before launching the whole batch."""
        if load.flags is not None:
            offset = 0
            for load_events, count in active_trackers:
                load_events.layer_ready_flags = load.flags[offset : offset + count]
                load_events.wait_layer_ready = wait_layer_ready
                offset += count
            load.submit(())
            finish = device_module.Event()
            finish.record(self.load_stream)
            for load_events, _ in active_trackers:
                load_events.set_completion(finish)
            return finish

        events = []
        for load_events, count in active_trackers:
            load_events.layer_ready_flags = None
            load_events.wait_layer_ready = None
            for index in range(count):
                event = device_module.Event()
                load_events.layer_done_events[index] = event
                events.append(event)
        if not events or len(events) != len(self.layout.consumers):
            raise RuntimeError("Host-load trackers do not cover the transfer layout")
        load.submit(events)
        # Every transfer publishes in consumer order after its final scatter.
        return events[-1]

    def _retire_failed_load(
        self,
        active_trackers,
        flags,
        original_error,
        *,
        fence_load_stream: bool,
    ) -> None:
        """Retire submitted GPU readers without publishing a success ACK.

        Args:
            active_trackers: Advanced ``(load_events, consumer_count)`` pairs
                whose consumer waits must be retired on failure.
            flags: Optional per-layer ready flags tensor to release, or None.
            original_error: Exception raised during load submission.
            fence_load_stream: Whether ``load_stream`` may have enqueued GPU
                kernels that must fence before the next cooperative forward.
        """
        if not active_trackers:
            return
        try:
            if flags is not None:
                with device_module.stream(self.load_stream):
                    flags.fill_(1)
            retirement = device_module.Event()
            retirement.record(self.load_stream)
            for load_events, _ in active_trackers:
                load_events.set_completion(retirement)
            if fence_load_stream:
                self._unretired_load_event = retirement
            return
        except BaseException as retirement_error:
            # If event publication fails, only stream completion permits reuse.
            try:
                self.load_stream.synchronize()
                self._unretired_load_event = None
            except BaseException as sync_error:
                self._load_poisoned = True
                add_note = getattr(original_error, "add_note", None)
                if add_note is not None:
                    try:
                        add_note(
                            "Host-load retirement failed; executor poisoned: "
                            f"retirement error={retirement_error!r}; "
                            f"synchronize error={sync_error!r}"
                        )
                    except BaseException:
                        pass

    def set_signal_emitter(self, emitter) -> None:
        self._signal_emitter = emitter

    def _use_host_signal_poller(self) -> bool:
        return self._signal_emitter is not None and self._signal_emitter.cache_lanes

    def poll_results(self) -> list:
        """The completed ops' ACKs, both tiers; event queries only, never blocks."""
        results: list = []
        with self._ack_lock:
            ready = [self._observe_ready(ack) for ack in self._ready_load_acks]
            for ack in ready:
                results.extend(self._load_done(op_id) for op_id in ack.op_ids)
                self._complete_observations(ack)
            self._ready_load_acks.clear()
        for ack in self._completions.pop_ready(on_ready=self._observe_ready):
            if ack.kind is _AckKind.WRITE_BACK:
                if ack.report_write is not None:
                    # pop_ready has observed the D2H fence. Report the whole
                    # batch before any constituent op can be acknowledged.
                    ack.report_write()
                results.extend(self._write_done(op_id) for op_id in ack.op_ids)
            elif ack.kind is _AckKind.LOAD_BACK:
                results.extend(self._load_done(op_id) for op_id in ack.op_ids)
            elif ack.kind is _AckKind.SNAPSHOT:
                results.extend(self._snapshot_done(op_id) for op_id in ack.op_ids)
            else:
                results.extend(self._restore_done(op_id) for op_id in ack.op_ids)
            if self._cache_observations.enabled:
                with self._ack_lock:
                    self._complete_observations(ack)
        return results

    def poll_cache_observations(self) -> tuple[list[dict], int]:
        """Drain bounded CPU completion metadata and losses after the ACK poll.

        No device query, wait, serialization, or request-state lookup occurs
        here. The host adds engine/rank context and exports records off-loop.
        """
        with self._ack_lock:
            return self._cache_observations.drain()

    @staticmethod
    def _write_done(op_id: int):
        event = Cache.WriteBackDoneEvent()
        event.op_id = op_id
        return event

    @staticmethod
    def _load_done(op_id: int):
        return Cache.LoadBackDoneEvent(op_id)

    @staticmethod
    def _snapshot_done(op_id: int):
        event = Cache.SnapshotDoneEvent()
        event.op_id = op_id
        return event

    @staticmethod
    def _restore_done(op_id: int):
        event = Cache.RestoreDoneEvent()
        event.op_id = op_id
        return event

    def shutdown(self) -> None:
        # The fences and start events live on streams the callers named per
        # submission; the whole device covers them and the transfer streams.
        device_module.synchronize()
        self._unretired_write_event = None
        self._unretired_load_event = None
        self._completions.drop_all()
        if self._use_host_signal_poller():
            assert self._signal_emitter is not None
            self._signal_emitter.clear_cache_ops()
        with self._ack_lock:
            self._ready_load_acks.clear()
            self._cache_observations.clear()
        if self._prefix is not None:
            self._prefix.shutdown()
