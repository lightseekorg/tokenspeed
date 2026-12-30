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

"""Compact pinned Host storage for cache transfer entries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol

from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout

if TYPE_CHECKING:
    import torch

    from tokenspeed.runtime.cache.host_allocation import HostCacheSleep
    from tokenspeed.runtime.cache.l2.huffman.storage import HostTailBinding
    from tokenspeed.runtime.cache.transfer.layout import CacheGroupLayout
    from tokenspeed.runtime.cache.transfer.ownership import BlockOwnerTranslation
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
        CacheMemoryPlan,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )

# The State density at which a Host parent rounded up to whole KV pages must
# still pay: one State checkpoint (a payload of every State group) per this
# many cached tokens. A request publishes only a few checkpoints (at its prompt
# end, a junction cut, its finish), so a prefix cache of long prompts holds far
# fewer; a denser guess only makes rounding up rarer.
_TOKENS_PER_STATE_CHECKPOINT = 8192


def _host_bytes_per_token(
    parent_bytes: int, groups: Sequence[tuple[CacheGroupSpec, int]]
) -> Fraction:
    """Host L2 bytes per cached token when each parent is ``parent_bytes``.

    A history group stores one block per ``page_size`` tokens and a State
    group one per checkpoint, each dealt among its ``shard_count`` owners;
    a replayable group never reaches Host L2.
    """
    parents_per_token = Fraction(0)
    for spec, payload_bytes in groups:
        if spec.replayable:
            continue
        tokens_per_block = (
            _TOKENS_PER_STATE_CHECKPOINT
            if spec.attn_kind == "state"
            else spec.page_size
        )
        parents_per_token += Fraction(
            1,
            tokens_per_block * spec.shard_count * (parent_bytes // payload_bytes),
        )
    return parent_bytes * parents_per_token


def _host_parent_bytes(groups: Sequence[tuple[CacheGroupSpec, int]]) -> int:
    """Bytes of the shared Host parent for ``(spec, payload_bytes)`` groups."""
    largest = max(payload_bytes for _, payload_bytes in groups)
    if any(
        spec.attn_kind != "state" and not spec.replayable and payload_bytes == largest
        for spec, payload_bytes in groups
    ):
        # A KV page Host L2 caches is the largest payload and fills its parent
        # exactly, as in every pure-attention model without a replayable window.
        return largest
    # Host bytes per token and page of each KV group Host L2 stores.
    cached_kv = [
        (Fraction(payload_bytes, spec.page_size * spec.shard_count), payload_bytes)
        for spec, payload_bytes in groups
        if spec.attn_kind != "state" and not spec.replayable
    ]
    if not cached_kv:
        return largest
    # The largest payload is a State checkpoint or a replayable window page,
    # which Host L2 never stores and which only sizes the parent. It leaves a
    # gap after the last whole KV page of every KV parent. Rounding the parent
    # up to whole pages of the KV group with the most Host bytes per token
    # closes that gap but adds the same growth to every parent of the largest
    # payload as slack, so it is taken only when it lowers the Host bytes per
    # cached token.
    _, page = max(cached_kv)
    rounded = -(-largest // page) * page
    if _host_bytes_per_token(rounded, groups) < _host_bytes_per_token(largest, groups):
        return rounded
    return largest


def _compute_host_layout(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int, tuple[int, ...]]:
    if block_alignment <= 0:
        raise ValueError(f"block_alignment must be positive, got {block_alignment}")
    specs = {spec.group_id: spec for spec in group_specs}
    host_cache_block_bytes = []
    host_field_offsets = []
    for group in layout.groups:
        offsets = []
        cursor = 0
        for field in group.fields:
            offsets.append(cursor)
            cursor += field.payload_bytes
        # The Disk tier moves each block with one direct I/O, which needs
        # every block (and so every parent) aligned; the padding follows the
        # fields.
        host_cache_block_bytes.append(-(-cursor // block_alignment) * block_alignment)
        host_field_offsets.append(tuple(offsets))
    # Device packing satisfies model/kernel strides. Host bytes have no such
    # stride constraint: one shared parent fits the largest compact payload,
    # possibly rounded up to whole KV pages (``_host_parent_bytes``), and each
    # group fills it with as many complete payloads as it can hold.
    host_lcm_block_bytes = _host_parent_bytes(
        [
            (specs[group.group_id], size)
            for group, size in zip(layout.groups, host_cache_block_bytes)
        ]
    )
    host_group_packing = tuple(
        host_lcm_block_bytes // size for size in host_cache_block_bytes
    )
    return (
        tuple(host_cache_block_bytes),
        tuple(host_field_offsets),
        host_lcm_block_bytes,
        host_group_packing,
    )


@dataclass(frozen=True, slots=True)
class HostCachePlan:
    """Startup-only geometry shared by the prefix and raw snapshot pools.

    The plan carries the merged transfer layout. Host storage copies only
    scalar geometry from it so a retained Host allocation never pins Device KV.
    """

    layout: CacheTransferLayout
    group_specs: tuple[CacheGroupSpec, ...]
    block_alignment: int
    block_bytes: tuple[int, ...]
    field_offsets: tuple[tuple[int, ...], ...]
    parent_bytes: int
    packing: tuple[int, ...]
    virtual_packing: tuple[int, ...]

    @classmethod
    def build(
        cls,
        layout: CacheTransferLayout,
        *,
        group_specs: Sequence[CacheGroupSpec],
        block_alignment: int,
    ) -> HostCachePlan:
        blocks, offsets, parent, packing = _compute_host_layout(
            layout, group_specs=group_specs, block_alignment=block_alignment
        )
        shards = {spec.group_id: spec.shard_count for spec in group_specs}
        virtual = tuple(
            count * shards[group.group_id]
            for group, count in zip(layout.groups, packing, strict=True)
        )
        return cls(
            layout,
            tuple(group_specs),
            block_alignment,
            blocks,
            offsets,
            parent,
            packing,
            virtual,
        )


def compute_host_lcm_block_bytes(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
) -> int:
    """Return compact Host bytes required by one LCMBlock.

    Args:
        layout: The transfer layout whose payloads the Host packs.
        group_specs: The scheduler's group specs. Their kinds, page sizes,
            shard counts and replay flags decide whether the parent rounds
            up from the largest payload to whole KV pages.
        block_alignment: Every packed block's size is a multiple of this:
            the Disk tier's direct-I/O alignment with it, 1 without.
    """

    return _compute_host_layout(
        layout, group_specs=group_specs, block_alignment=block_alignment
    )[2]


def compute_host_group_packing(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
) -> tuple[int, ...]:
    """Return physical children per shared Host parent in layout group order.

    Args:
        layout: The transfer layout whose payloads the Host packs.
        group_specs: The scheduler's group specs, as for
            ``compute_host_lcm_block_bytes``.
        block_alignment: As for ``compute_host_lcm_block_bytes``.
    """

    return _compute_host_layout(
        layout, group_specs=group_specs, block_alignment=block_alignment
    )[3]


def host_block_capacity(storage: HostCacheStorage, shard_counts: Sequence[int]) -> int:
    """The Host pool's blocks in its densest group, as the scheduler counts
    them: its parents times the largest packing times owners
    (``SchedulerConfig::HostBlockCapacity``). The Host credits of L3 and the Disk
    tier are shares of it, counted in blocks of any
    group: a hybrid model's read holds every KV page under the State
    checkpoint it reaches.

    Args:
        storage: The Host pool.
        shard_counts: Each group's owner count, in the pool's group order.
    """
    densest = max(
        int(packing) * int(shards)
        for packing, shards in zip(storage.group_packing, shard_counts, strict=True)
    )
    return storage.num_host_lcm_blocks * densest


def validate_host_group_packing(packing: tuple[int, ...], *, cpu_group) -> None:
    """Require identical Host block IDs on every mirrored scheduler rank.

    Args:
        packing: Virtual Host children per parent in scheduler group order.
        cpu_group: The ranks' Gloo group, or None for one rank.
    """
    if cpu_group is None:
        return
    import torch
    import torch.distributed as dist

    # Compare lengths first so every rank joins the same number of collectives.
    for value in (len(packing), *packing):
        minimum = torch.tensor(value, dtype=torch.int64)
        negative_maximum = torch.tensor(-value, dtype=torch.int64)
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=cpu_group)
        dist.all_reduce(negative_maximum, op=dist.ReduceOp.MIN, group=cpu_group)
        if minimum.item() != -negative_maximum.item():
            raise ValueError(
                "Host packing must match across scheduler ranks; their compact "
                f"Host layouts differ (this rank's packing is {packing})"
            )


class HostL2Allocator(Protocol):
    """A separate Host L2 pool shared by local ranks on the same host."""

    def available_bytes(self, ranks: int) -> int:
        """Per-rank payload capacity, accounting for allocation granularity.

        Raise OSError for a missing or unreadable pool so all ranks can
        finish capacity agreement before refusing the allocation.
        """
        ...

    def allocate(self, nbytes: int) -> torch.Tensor:
        """Return an aligned pinned CPU uint8 vector whose storage owns the pin.

        The tensor and its views must report is_pinned() from the actual
        registered storage. Copies into pageable storage must report False,
        even when they inherit the tensor subclass.
        """
        ...


class SnapshotAllocator(HostL2Allocator, Protocol):
    """External snapshot storage sharing the local pool with external L2."""

    def reservation_bytes(self, nbytes: int) -> int:
        """Pool bytes consumed by one allocation, including page rounding."""
        ...


class HostCacheStorage:
    """Shared Host allocation indexed by scheduler CacheBlock IDs.

    L2 and L3 retain this resource independently. Construction consumes the
    transfer layout but never retains its device buffers.
    """

    def __init__(
        self,
        layout: CacheTransferLayout,
        *,
        group_specs: Sequence[CacheGroupSpec],
        num_host_lcm_blocks: int,
        block_alignment: int,
        align_host_buffer: bool,
        register_chunk_bytes: int,
        register_serialize: bool,
        numa_node: int | None,
        sleep_buffers: HostCacheSleep | None = None,
        host_l2_allocator: HostL2Allocator | None,
        plan: HostCachePlan | None = None,
    ):
        """
        Args:
            layout: The transfer layout whose payloads the Host packs.
            group_specs: The scheduler's group specs, which size the shared
                parent (``compute_host_lcm_block_bytes``).
            num_host_lcm_blocks: Parents to allocate, the null block excluded.
            block_alignment: Every packed block's size is a multiple of this
                (``compute_host_lcm_block_bytes``).
            align_host_buffer: Whether to align the pinned buffer to 4 KiB;
                block_alignment must divide that alignment.
            register_chunk_bytes: Maximum CUDA registration size; zero uses PyTorch.
            register_serialize: Whether to serialize registration across workers.
            numa_node: NUMA node for the built-in Host allocator. None keeps
                the thread's policy. An external allocator controls placement.
            sleep_buffers: Owner of this mapping across weight sleep, when enabled.
            host_l2_allocator: External local L2 pool, or None for built-in allocation.
            plan: Reuse geometry resolved for this layout at startup.
        """
        if num_host_lcm_blocks <= 0:
            raise ValueError("num_host_lcm_blocks must be > 0")
        self.group_ids = tuple(group.group_id for group in layout.groups)
        if plan is None:
            plan = HostCachePlan.build(
                layout, group_specs=group_specs, block_alignment=block_alignment
            )
        elif (
            plan.layout is not layout
            or plan.block_alignment != block_alignment
            or plan.group_specs != tuple(group_specs)
        ):
            raise ValueError(
                "Host storage and plan disagree on layout, groups or alignment"
            )
        self.host_cache_block_bytes = plan.block_bytes
        self.host_field_offsets = plan.field_offsets
        self.host_lcm_block_bytes = plan.parent_bytes
        self.group_packing = plan.packing
        self.num_host_lcm_blocks = int(num_host_lcm_blocks)
        self.host_buffer_bytes = self.num_host_lcm_blocks * self.host_lcm_block_bytes
        from tokenspeed.runtime.cache.host_allocation import (
            HOST_BUFFER_ALIGNMENT_BYTES,
            allocate_host_buffer,
        )

        if align_host_buffer and HOST_BUFFER_ALIGNMENT_BYTES % block_alignment:
            raise ValueError(
                f"block_alignment {block_alignment} must divide the "
                f"{HOST_BUFFER_ALIGNMENT_BYTES}-byte Host buffer alignment"
            )

        import math
        import mmap

        if host_l2_allocator is not None and (
            register_chunk_bytes
            or register_serialize
            or numa_node is not None
            or sleep_buffers is not None
        ):
            raise ValueError(
                "An external Host L2 allocator cannot use built-in registration, "
                "NUMA placement or sleep buffers"
            )
        self.register_chunk_bytes = register_chunk_bytes
        unit = mmap.PAGESIZE
        if register_chunk_bytes:

            # CUDA DMA cannot span separate registrations. All cache fields
            # fit in one LCM block, so never split a block across registrations.
            unit = math.lcm(self.host_lcm_block_bytes, mmap.PAGESIZE)
            self.register_chunk_bytes = register_chunk_bytes // unit * unit
            if not self.register_chunk_bytes:
                raise ValueError(
                    f"Host registration chunk must fit at least {unit} bytes "
                    f"(one page-aligned group of LCM blocks)"
                )

        if host_l2_allocator is None:
            self.host_buffer = allocate_host_buffer(
                self.host_buffer_bytes,
                align=align_host_buffer,
                register_chunk_bytes=self.register_chunk_bytes,
                serialize=register_serialize,
                numa_node=numa_node,
                chunk_alignment_bytes=unit,
                sleep_buffers=sleep_buffers,
            )
        else:
            import torch

            buffer = host_l2_allocator.allocate(self.host_buffer_bytes)
            if (
                buffer.device.type != "cpu"
                or buffer.dtype != torch.uint8
                or buffer.shape != (self.host_buffer_bytes,)
                or not buffer.is_contiguous()
                or (
                    align_host_buffer
                    and buffer.data_ptr() % HOST_BUFFER_ALIGNMENT_BYTES
                )
            ):
                raise ValueError("Invalid external Host L2 buffer layout or alignment")
            self.host_buffer = buffer
        if self.host_buffer.data_ptr() == 0 or not self.host_buffer.is_pinned():
            raise RuntimeError(
                f"Failed to allocate {self.host_buffer_bytes} pinned CPU bytes "
                f"for Host cache (address={self.host_buffer.data_ptr()})"
            )

    def host_block_offset(self, group_index: int, block_id: int) -> int:
        """Return the packed byte offset for one non-null CacheBlock."""

        try:
            packing = self.group_packing[group_index]
            host_cache_block_bytes = self.host_cache_block_bytes[group_index]
        except IndexError as exc:
            raise IndexError(f"unknown cache group index {group_index}") from exc
        max_block_id = self.num_host_lcm_blocks * packing
        if block_id <= 0 or block_id > max_block_id:
            raise IndexError(
                f"block_id {block_id} outside [1, {max_block_id}] for "
                f"group {self.group_ids[group_index]!r}"
            )
        zero_based = block_id - 1
        parent_index, child_index = divmod(zero_based, packing)
        return (
            parent_index * self.host_lcm_block_bytes
            + child_index * host_cache_block_bytes
        )

    def host_block_range(self, group_index: int, block_id: int) -> tuple[int, int]:
        """Return ``(byte_offset, payload_bytes)`` for one Host CacheBlock."""

        return (
            self.host_block_offset(group_index, block_id),
            self.host_cache_block_bytes[group_index],
        )

    def host_field_offset(
        self, group_index: int, block_id: int, field_index: int
    ) -> int:
        try:
            host_field_offset = self.host_field_offsets[group_index][field_index]
        except IndexError as exc:
            raise IndexError(
                f"unknown field {field_index} for cache group {group_index}"
            ) from exc
        return self.host_block_offset(group_index, block_id) + host_field_offset


@dataclass(frozen=True, slots=True)
class HostCacheResources:
    """Startup-only Host resources and resolved CPU cache facts.

    The memory plan and group descriptors carry no Device buffers. Consumers
    derive their own compatibility schema without retaining a Device executor.
    """

    storage: HostCacheStorage
    ownership: BlockOwnerTranslation
    groups: tuple[CacheGroupLayout, ...]
    memory_plan: CacheMemoryPlan
    attention_backend_name: str
    draft_attention_backend_name: str
    checkpoint_granularities: tuple[tuple[str, int], ...] = ()
    host_tails: HostTailBinding | None = None
