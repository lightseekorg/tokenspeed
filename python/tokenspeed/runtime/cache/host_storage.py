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

import math
import mmap
from bisect import bisect_left
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Protocol

from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout

if TYPE_CHECKING:
    import torch

    from tokenspeed.runtime.cache.host_allocation import (
        HostCacheSleep,
        HostDramAllocator,
        _RegisteredHostBuffer,
    )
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


def _host_parent_bytes(
    groups: Sequence[tuple[CacheGroupSpec, int]],
    *,
    host_primary_group_ids: Collection[str] = (),
) -> int:
    """Bytes of the shared Host parent for ``(spec, payload_bytes)`` groups."""
    largest = max(payload_bytes for _, payload_bytes in groups)
    if any(
        spec.attn_kind != "state" and not spec.replayable and payload_bytes == largest
        for spec, payload_bytes in groups
    ):
        # A KV page Host L2 caches is the largest payload and fills its parent
        # exactly, as in every pure-attention model without a replayable window.
        candidate = largest
    else:
        # Host bytes per token and page of each KV group Host L2 stores.
        cached_kv = [
            (Fraction(payload_bytes, spec.page_size * spec.shard_count), payload_bytes)
            for spec, payload_bytes in groups
            if spec.attn_kind != "state" and not spec.replayable
        ]
        if not cached_kv:
            candidate = largest
        else:
            # The largest payload is a State checkpoint or a replayable window page,
            # which Host L2 never stores and which only sizes the parent. It leaves a
            # gap after the last whole KV page of every KV parent. Rounding the parent
            # up to whole pages of the KV group with the most Host bytes per token
            # closes that gap but adds the same growth to every parent of the largest
            # payload as slack, so it is taken only when it lowers the Host bytes per
            # cached token.
            _, page = max(cached_kv)
            rounded = -(-largest // page) * page
            if _host_bytes_per_token(rounded, groups) < _host_bytes_per_token(
                largest, groups
            ):
                candidate = rounded
            else:
                candidate = largest

    if not host_primary_group_ids:
        return candidate
    primary_set = frozenset(host_primary_group_ids)
    primary_sizes = [
        payload_bytes for spec, payload_bytes in groups if spec.group_id in primary_set
    ]
    if len(primary_sizes) != len(primary_set):
        known = {spec.group_id for spec, _ in groups}
        unknown = sorted(primary_set - known)
        raise ValueError(f"unknown host_primary_group_ids: {unknown}")
    # Every host-primary group must tile the shared Host parent with zero
    # inter-parent remainder so strided direct GPU-kernel indexing stays linear
    # (page_stride_bytes == host_cache_block_bytes[g], zero divmod).
    primary_lcm = math.lcm(*primary_sizes)
    return -(-candidate // primary_lcm) * primary_lcm


def _compute_host_layout(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
    host_primary_group_ids: Collection[str] = (),
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int, tuple[int, ...]]:
    if block_alignment <= 0:
        raise ValueError(f"block_alignment must be positive, got {block_alignment}")
    specs = {spec.group_id: spec for spec in group_specs}
    primary_set = frozenset(host_primary_group_ids)
    host_cache_block_bytes = []
    host_field_offsets = []
    for group in layout.groups:
        is_primary = group.group_id in primary_set
        offsets = []
        cursor = 0
        for field in group.fields:
            if is_primary and cursor % 16 != 0:
                cursor = -(-cursor // 16) * 16
            offsets.append(cursor)
            cursor += field.payload_bytes
        # The Disk tier moves each block with one direct I/O, which needs
        # every block (and so every parent) aligned; the padding follows the
        # fields. Host-primary groups also page-align real LLM blocks (>= 4 KiB)
        # so lcm(host_lcm_block_bytes, PAGESIZE) stays bounded under chunked
        # CUDA host registration, and 16-byte-align smaller blocks so
        # vectorized GPU accesses stay aligned.
        effective_alignment = (
            math.lcm(block_alignment, 4096 if cursor >= 4096 else 16)
            if is_primary
            else block_alignment
        )
        host_cache_block_bytes.append(
            -(-cursor // effective_alignment) * effective_alignment
        )
        host_field_offsets.append(tuple(offsets))
    # Device packing satisfies model/kernel strides. Host bytes have no such
    # stride constraint except exact parent tiling for host-primary groups:
    # one shared parent fits the largest compact payload, possibly rounded up
    # to whole KV pages (``_host_parent_bytes``), and each group fills it with
    # as many complete payloads as it can hold.
    host_lcm_block_bytes = _host_parent_bytes(
        [
            (specs[group.group_id], size)
            for group, size in zip(layout.groups, host_cache_block_bytes)
        ],
        host_primary_group_ids=host_primary_group_ids,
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
    host_primary_group_ids: tuple[str, ...] = ()

    @classmethod
    def build(
        cls,
        layout: CacheTransferLayout,
        *,
        group_specs: Sequence[CacheGroupSpec],
        block_alignment: int,
        host_primary_group_ids: Collection[str] = (),
    ) -> HostCachePlan:
        primary_ids = tuple(dict.fromkeys(host_primary_group_ids))
        blocks, offsets, parent, packing = _compute_host_layout(
            layout,
            group_specs=group_specs,
            block_alignment=block_alignment,
            host_primary_group_ids=primary_ids,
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
            primary_ids,
        )


def compute_host_lcm_block_bytes(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
    host_primary_group_ids: Collection[str] = (),
) -> int:
    """Return compact Host bytes required by one LCMBlock.

    Args:
        layout: The transfer layout whose payloads the Host packs.
        group_specs: The scheduler's group specs. Their kinds, page sizes,
            shard counts and replay flags decide whether the parent rounds
            up from the largest payload to whole KV pages.
        block_alignment: Every packed block's size is a multiple of this:
            the Disk tier's direct-I/O alignment with it, 1 without.
        host_primary_group_ids: Optional groups whose primary tier is Host;
            the shared parent is guaranteed to be an exact multiple of each
            such group's block size.
    """

    return _compute_host_layout(
        layout,
        group_specs=group_specs,
        block_alignment=block_alignment,
        host_primary_group_ids=host_primary_group_ids,
    )[2]


def compute_host_group_packing(
    layout: CacheTransferLayout,
    *,
    group_specs: Sequence[CacheGroupSpec],
    block_alignment: int,
    host_primary_group_ids: Collection[str] = (),
) -> tuple[int, ...]:
    """Return physical children per shared Host parent in layout group order.

    Args:
        layout: The transfer layout whose payloads the Host packs.
        group_specs: The scheduler's group specs, as for
            ``compute_host_lcm_block_bytes``.
        block_alignment: As for ``compute_host_lcm_block_bytes``.
        host_primary_group_ids: As for ``compute_host_lcm_block_bytes``.
    """

    return _compute_host_layout(
        layout,
        group_specs=group_specs,
        block_alignment=block_alignment,
        host_primary_group_ids=host_primary_group_ids,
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


def _resolve_torch_dtype(dtype: torch.dtype | str) -> torch.dtype:
    import torch

    if isinstance(dtype, torch.dtype):
        return dtype
    resolved = getattr(torch, dtype, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"unsupported torch dtype {dtype!r}")
    return resolved


class HostCacheStorage:
    """Shared Host allocation indexed by scheduler CacheBlock IDs.

    L2, L3, Disk, and host-primary KV offload consumers share this single
    compact AoS Host pool. Construction consumes the transfer layout but never
    retains its device buffers.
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
        host_l2_allocator: HostL2Allocator | None = None,
        plan: HostCachePlan | None = None,
        host_primary_group_ids: Collection[str] = (),
        reserve_null_parent: bool | None = None,
        allocator: HostDramAllocator | None = None,
    ):
        """
        Args:
            layout: The transfer layout whose payloads the Host packs.
            group_specs: The scheduler's group specs, which size the shared
                parent (``compute_host_lcm_block_bytes``).
            num_host_lcm_blocks: Live parents to allocate, null parent excluded.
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
            host_primary_group_ids: Groups whose primary tier is Host. Their
                block sizes are guaranteed to divide ``host_lcm_block_bytes``
                evenly so 3D strided views have constant linear page stride.
            reserve_null_parent: Whether to prepend one zeroed null parent
                (Parent 0) so ``field_pages_view`` can anchor null block 0
                immediately before live Parent 1 without disturbing
                ``host_buffer`` indexing. Defaults to True when
                ``host_primary_group_ids`` is non-empty.
            allocator: Optional :class:`HostDramAllocator` providing unified
                NUMA-bound chunked registration and VA-invariant sleep/wake.
        """
        if num_host_lcm_blocks <= 0:
            raise ValueError("num_host_lcm_blocks must be > 0")
        self.group_ids = tuple(group.group_id for group in layout.groups)
        self.host_primary_group_ids = tuple(dict.fromkeys(host_primary_group_ids))
        self.has_null_parent = (
            bool(self.host_primary_group_ids)
            if reserve_null_parent is None
            else bool(reserve_null_parent)
        )
        if plan is None:
            plan = HostCachePlan.build(
                layout,
                group_specs=group_specs,
                block_alignment=block_alignment,
                host_primary_group_ids=self.host_primary_group_ids,
            )
        elif (
            plan.layout is not layout
            or plan.block_alignment != block_alignment
            or plan.group_specs != tuple(group_specs)
            or plan.host_primary_group_ids != self.host_primary_group_ids
        ):
            raise ValueError(
                "Host storage and plan disagree on layout, groups or alignment"
            )
        self.host_cache_block_bytes = plan.block_bytes
        self.host_field_offsets = plan.field_offsets
        self.host_lcm_block_bytes = plan.parent_bytes
        self.group_packing = plan.packing
        self._group_index_by_id: dict[str, int] = {
            group_id: idx for idx, group_id in enumerate(self.group_ids)
        }
        self._field_meta: dict[str, tuple[int, int, int]] = {}
        for group_index, group in enumerate(layout.groups):
            for field_index, field in enumerate(group.fields):
                self._field_meta[field.field_id] = (
                    group_index,
                    field_index,
                    field.payload_bytes,
                )
        self._field_views: dict[str, torch.Tensor] = {}

        self.num_host_lcm_blocks = int(num_host_lcm_blocks)
        self.host_buffer_bytes = self.num_host_lcm_blocks * self.host_lcm_block_bytes
        total_parents = self.num_host_lcm_blocks + (1 if self.has_null_parent else 0)
        self.total_allocation_bytes = total_parents * self.host_lcm_block_bytes

        from tokenspeed.runtime.cache.host_allocation import (
            HOST_BUFFER_ALIGNMENT_BYTES,
            allocate_host_buffer,
        )

        if align_host_buffer and HOST_BUFFER_ALIGNMENT_BYTES % block_alignment:
            raise ValueError(
                f"block_alignment {block_alignment} must divide the "
                f"{HOST_BUFFER_ALIGNMENT_BYTES}-byte Host buffer alignment"
            )

        if host_l2_allocator is not None and allocator is not None:
            raise ValueError(
                "Cannot combine an external Host L2 allocator with HostDramAllocator"
            )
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

        self._registered_backing: _RegisteredHostBuffer | None = None
        if host_l2_allocator is not None:
            import torch

            buffer = host_l2_allocator.allocate(self.total_allocation_bytes)
            if (
                buffer.device.type != "cpu"
                or buffer.dtype != torch.uint8
                or buffer.shape != (self.total_allocation_bytes,)
                or not buffer.is_contiguous()
                or (
                    align_host_buffer
                    and buffer.data_ptr() % HOST_BUFFER_ALIGNMENT_BYTES
                )
            ):
                raise ValueError("Invalid external Host L2 buffer layout or alignment")
            self._full_buffer = buffer
        elif allocator is not None:
            plane_sizes = (
                [
                    (self.host_lcm_block_bytes, self.host_lcm_block_bytes),
                    (self.host_lcm_block_bytes, self.host_buffer_bytes),
                ]
                if self.has_null_parent
                else [(self.host_lcm_block_bytes, self.host_buffer_bytes)]
            )
            full_buffer, backing = allocator.allocate_contiguous(
                self.total_allocation_bytes,
                plane_sizes=plane_sizes,
                sleep_buffers=sleep_buffers,
            )
            self._registered_backing = backing
            self._full_buffer = full_buffer
            if backing is not None:
                self.register_chunk_bytes = allocator.register_chunk_bytes
        else:
            self._full_buffer = allocate_host_buffer(
                self.total_allocation_bytes,
                align=align_host_buffer,
                register_chunk_bytes=self.register_chunk_bytes,
                serialize=register_serialize,
                numa_node=numa_node,
                chunk_alignment_bytes=unit,
                sleep_buffers=sleep_buffers,
            )
            self._registered_backing = getattr(
                self._full_buffer, "_registered_backing", None
            )
        if self._full_buffer.data_ptr() == 0 or not self._full_buffer.is_pinned():
            raise RuntimeError(
                f"Failed to allocate {self.total_allocation_bytes} pinned CPU bytes "
                f"for Host cache (address={self._full_buffer.data_ptr()})"
            )
        if self.has_null_parent:
            # Anchor Parent 0 as zeroed null pages before live Parent 1..M.
            self._full_buffer[: self.host_lcm_block_bytes].zero_()
            self.host_buffer = self._full_buffer[self.host_lcm_block_bytes :]
        else:
            self.host_buffer = self._full_buffer

    def field_pages_view(
        self,
        group_id: str,
        field_id: str,
        *,
        page_tokens: int,
        row_shape: Sequence[int],
        dtype: torch.dtype | str,
    ) -> torch.Tensor:
        """Return a zero-copy 3D+ strided pinned tensor view for a host-primary field.

        Shape is ``(num_host_lcm_blocks * packing + 1, page_tokens, *row_shape)``
        where page ``0`` is anchored to the zeroed null slot at the end of
        Parent 0 and page ``k`` (``1 <= k <= M * packing``) lands at the exact
        byte offset ``host_field_offset(group_index, k, field_index)`` inside
        ``self.host_buffer``, with constant linear page stride
        ``host_cache_block_bytes[group_index]`` across all parents.
        """
        import torch

        if not self.has_null_parent:
            raise ValueError(
                "field_pages_view requires null-parent anchoring "
                "(pass host_primary_group_ids or reserve_null_parent=True)"
            )
        if group_id not in self._group_index_by_id:
            raise KeyError(f"unknown cache group {group_id!r}")
        if field_id not in self._field_meta:
            raise KeyError(f"unknown cache field {field_id!r}")
        group_index = self._group_index_by_id[group_id]
        field_group_index, field_index, payload_bytes = self._field_meta[field_id]
        if field_group_index != group_index:
            raise ValueError(
                f"field {field_id!r} belongs to group "
                f"{self.group_ids[field_group_index]!r}, not {group_id!r}"
            )
        page_stride_bytes = self.host_cache_block_bytes[group_index]
        if self.host_lcm_block_bytes % page_stride_bytes != 0:
            raise ValueError(
                f"group {group_id!r} block size {page_stride_bytes} does not "
                f"divide host_lcm_block_bytes {self.host_lcm_block_bytes}; "
                "include it in host_primary_group_ids for linear page stride"
            )
        if page_tokens <= 0 or (page_tokens & (page_tokens - 1)) != 0:
            raise ValueError(
                f"page_tokens must be a positive power of two, got {page_tokens}"
            )
        row_shape_tuple = tuple(int(dim) for dim in row_shape)
        if not row_shape_tuple or any(dim <= 0 for dim in row_shape_tuple):
            raise ValueError(f"row_shape must contain positive ints, got {row_shape}")
        torch_dtype = _resolve_torch_dtype(dtype)
        elem_size = torch_dtype.itemsize
        row_elems = math.prod(row_shape_tuple)
        expected_page_bytes = page_tokens * row_elems * elem_size
        if expected_page_bytes != payload_bytes:
            raise ValueError(
                f"field {field_id!r} payload_bytes={payload_bytes} does not match "
                f"page_tokens={page_tokens} * row_shape={row_shape_tuple} * "
                f"{torch_dtype} ({expected_page_bytes} bytes)"
            )
        field_offset = self.host_field_offsets[group_index][field_index]
        start_byte = self.host_lcm_block_bytes - page_stride_bytes + field_offset
        if page_stride_bytes % elem_size != 0 or start_byte % elem_size != 0:
            raise ValueError(
                f"field {field_id!r} offset/stride ({start_byte}, {page_stride_bytes}) "
                f"must align to {torch_dtype} ({elem_size} bytes)"
            )
        packing = self.group_packing[group_index]
        num_pages = self.num_host_lcm_blocks * packing + 1
        end_byte = start_byte + (num_pages - 1) * page_stride_bytes + payload_bytes
        if end_byte > self._full_buffer.numel():
            raise AssertionError(
                f"field view end {end_byte} exceeds allocation {self._full_buffer.numel()}"
            )
        raw = self._full_buffer[start_byte:end_byte].view(torch_dtype)
        page_stride_elems = page_stride_bytes // elem_size
        inner_strides: list[int] = []
        running = 1
        for dim in reversed(row_shape_tuple):
            inner_strides.append(running)
            running *= dim
        inner_strides.reverse()
        return torch.as_strided(
            raw,
            size=(num_pages, page_tokens, *row_shape_tuple),
            stride=(page_stride_elems, row_elems, *inner_strides),
        )

    def bind_field_pages_view(
        self,
        group_id: str,
        field_id: str,
        *,
        page_tokens: int,
        row_shape: Sequence[int],
        dtype: torch.dtype | str,
    ) -> torch.Tensor:
        """Create and register a zero-copy strided view accessible via ``field()``."""
        view = self.field_pages_view(
            group_id,
            field_id,
            page_tokens=page_tokens,
            row_shape=row_shape,
            dtype=dtype,
        )
        self._field_views[field_id] = view
        return view

    def field(self, field_id: str) -> torch.Tensor:
        """Return a previously bound zero-copy field view (for ``SparseKVOffload``)."""
        try:
            return self._field_views[field_id]
        except KeyError as exc:
            raise KeyError(
                f"field {field_id!r} is not bound on HostCacheStorage; "
                "call bind_field_pages_view() first"
            ) from exc

    def cuda_registration_chunks(self) -> tuple[tuple[int, int], ...]:
        """Return active ``(address, size_bytes)`` CUDA registration chunks."""
        if self._registered_backing is None:
            return ()
        return self._registered_backing.registration_chunks

    @property
    def host_chunk_boundaries(self) -> tuple[int, ...]:
        """Return sorted interior ``host_buffer``-relative CUDA registration boundaries.

        Offsets account for ``has_null_parent`` phase shifts, non-uniform spans
        when ``per_plane_aligned=False``, injected ``HostDramAllocator`` chunks,
        and dynamic chunk halving inside ``_RegisteredHostBuffer._register_range``.
        """
        host_base = self.host_buffer.data_ptr()
        host_len = self.host_buffer_bytes
        chunks = self.cuda_registration_chunks()
        if chunks:
            boundaries: list[int] = []
            for addr, size in chunks:
                end_rel = addr + size - host_base
                if 0 < end_rel < host_len:
                    boundaries.append(end_rel)
            return tuple(sorted(set(boundaries)))
        if self.register_chunk_bytes > 0:
            full_base = self._full_buffer.data_ptr()
            offset_in_full = host_base - full_base
            chunk = self.register_chunk_bytes
            first_end = ((offset_in_full // chunk) + 1) * chunk
            return tuple(
                end - offset_in_full
                for end in range(first_end, offset_in_full + host_len, chunk)
            )
        return ()

    def release_physical_pages(self, *, synchronized: bool = False) -> bool:
        """Unpin and return Host pages while keeping tensor virtual addresses."""
        if self._registered_backing is None:
            return False
        return self._registered_backing.release(synchronized=synchronized)

    def restore_physical_pages(self) -> bool:
        """Re-fault NUMA-local zeroed pages and re-pin at the exact same VA."""
        if self._registered_backing is None:
            return False
        return self._registered_backing.restore()

    def discard(self, *, synchronized: bool = False) -> None:
        """Permanently release pinned Host pages while retired views still exist."""
        if self._registered_backing is not None:
            self._registered_backing.discard(synchronized=synchronized)

    def clear(self) -> None:
        """Zero all live and null Host pages."""
        self._full_buffer.zero_()

    def block_byte_ranges(
        self, block_ids_by_group: Mapping[str, Sequence[int] | Any]
    ) -> list[tuple[int, int]]:
        """Return ``(byte_offset, block_bytes)`` pairs relative to ``self.host_buffer``."""
        ranges: list[tuple[int, int]] = []
        for group_id, block_ids in block_ids_by_group.items():
            if len(block_ids) == 0:
                continue
            if group_id not in self._group_index_by_id:
                raise KeyError(f"unknown cache group {group_id!r}")
            group_index = self._group_index_by_id[group_id]
            block_bytes = self.host_cache_block_bytes[group_index]
            ids = block_ids.tolist() if hasattr(block_ids, "tolist") else block_ids
            for block_id in ids:
                offset = self.host_block_offset(group_index, int(block_id))
                ranges.append((offset, block_bytes))
        return ranges

    def zero_blocks(
        self, block_ids_by_group: Mapping[str, Sequence[int] | Any]
    ) -> None:
        """Zero whole compact Host blocks on CPU (for ``primary_tier=Host`` groups)."""
        for offset, block_bytes in self.block_byte_ranges(block_ids_by_group):
            self.host_buffer[offset : offset + block_bytes].zero_()

    def _plan_copy_byte_range_waves(
        self, block_pairs_by_group: Mapping[str, Sequence[tuple[int, int]] | Any]
    ) -> tuple[list[list[tuple[int, int, int]]], list[tuple[int, int, int]]]:
        """Validate block pairs and peel acyclic waves in O(W * N log N).

        Returns ``(waves, remaining)`` where each wave is a list of
        ``(src_offset, dst_offset, size)`` byte ranges relative to
        ``self.host_buffer`` whose destinations are mutually disjoint and
        disjoint from every pending source, and ``remaining`` holds any cyclic
        pairs left after peeling all acyclic waves.
        """
        pending: list[tuple[int, int, int]] = []
        dst_intervals: list[tuple[int, int]] = []
        for group_id, pairs in block_pairs_by_group.items():
            if len(pairs) == 0:
                continue
            if group_id not in self._group_index_by_id:
                raise KeyError(f"unknown cache group {group_id!r}")
            group_index = self._group_index_by_id[group_id]
            block_bytes = self.host_cache_block_bytes[group_index]
            raw_pairs = pairs.tolist() if hasattr(pairs, "tolist") else pairs
            for pair in raw_pairs:
                src_id, dst_id = int(pair[0]), int(pair[1])
                if src_id == dst_id:
                    raise ValueError(
                        f"Host block pair for group {group_id!r} copies block {src_id} onto itself"
                    )
                src_off = self.host_block_offset(group_index, src_id)
                dst_off = self.host_block_offset(group_index, dst_id)
                dst_intervals.append((dst_off, dst_off + block_bytes))
                pending.append((src_off, dst_off, block_bytes))
        if not pending:
            return [], []

        dst_intervals.sort()
        for index in range(1, len(dst_intervals)):
            prev_start, prev_end = dst_intervals[index - 1]
            cur_start, cur_end = dst_intervals[index]
            if cur_start < prev_end:
                raise ValueError(
                    f"Host block copies write overlapping destination bytes "
                    f"[{cur_start}, {cur_end}) and [{prev_start}, {prev_end})"
                )

        waves: list[list[tuple[int, int, int]]] = []
        while pending:
            # Merge all pending source ranges into sorted disjoint intervals so
            # each destination checks overlap in O(log N). Because src_id !=
            # dst_id within a group, a pair's own source never overlaps its own
            # destination.
            raw_srcs = sorted((src_off, src_off + size) for src_off, _, size in pending)
            merged_starts: list[int] = []
            merged_ends: list[int] = []
            cur_s, cur_e = raw_srcs[0]
            for s, e in raw_srcs[1:]:
                if s <= cur_e:
                    if e > cur_e:
                        cur_e = e
                else:
                    merged_starts.append(cur_s)
                    merged_ends.append(cur_e)
                    cur_s, cur_e = s, e
            merged_starts.append(cur_s)
            merged_ends.append(cur_e)

            ready: list[tuple[int, int, int]] = []
            next_pending: list[tuple[int, int, int]] = []
            for item in pending:
                _, dst_off, size = item
                pos = bisect_left(merged_starts, dst_off + size)
                if pos > 0 and merged_ends[pos - 1] > dst_off:
                    next_pending.append(item)
                else:
                    ready.append(item)
            if not ready:
                break
            waves.append(ready)
            pending = next_pending
        return waves, pending

    def copy_byte_range_waves(
        self, block_pairs_by_group: Mapping[str, Sequence[tuple[int, int]] | Any]
    ) -> tuple[list[list[tuple[int, int, int]]], bool]:
        """Plan wave-safe ``(src_offset, dst_offset, size)`` ranges for async copy.

        Returns:
            ``(waves, has_cycle)`` where every wave can run concurrently in one
            GPU kernel with zero source/destination overlap, and ``has_cycle``
            is ``True`` only when a cyclic dependency remains after peeling all
            acyclic waves.
        """
        waves, remaining = self._plan_copy_byte_range_waves(block_pairs_by_group)
        return waves, bool(remaining)

    def copy_blocks(
        self, block_pairs_by_group: Mapping[str, Sequence[tuple[int, int]] | Any]
    ) -> None:
        """Copy whole compact Host blocks on CPU in cycle-safe wave order.

        Used at the forward safepoint for ``ExecutionPlan::host_pages_to_copy``
        (safe-point AoS ``HostCompact`` relocations and Host-primary CoW partial
        tails). Each block copy is one contiguous ``memcpy(host_cache_block_bytes[g])``
        inside ``self.host_buffer`` with zero GPU compute overhead.
        """
        waves, pending = self._plan_copy_byte_range_waves(block_pairs_by_group)
        if not waves and not pending:
            return

        buf = self.host_buffer
        for wave in waves:
            for src_off, dst_off, size in wave:
                buf[dst_off : dst_off + size].copy_(buf[src_off : src_off + size])

        deferred: list[tuple[int, int, Any]] = []
        while pending:
            # Cycle fallback: stash one node's source bytes into a scratch
            # buffer so its source can be overwritten, drain all newly
            # unblocked pending copies, and only flush deferred writes once
            # their destination no longer overlaps any remaining pending source.
            src_off, dst_off, size = pending.pop(0)
            deferred.append((dst_off, size, buf[src_off : src_off + size].clone()))
            # Execute remaining copies that were only blocked on stashed sources.
            while pending:
                progressed = False
                for idx in range(len(pending) - 1, -1, -1):
                    s_off, d_off, sz = pending[idx]
                    d_end = d_off + sz
                    if not any(
                        other_idx != idx and d_off < o_s + o_sz and o_s < d_end
                        for other_idx, (o_s, _, o_sz) in enumerate(pending)
                    ):
                        buf[d_off : d_off + sz].copy_(buf[s_off : s_off + sz])
                        pending.pop(idx)
                        progressed = True
                if not progressed:
                    break
            for idx in range(len(deferred) - 1, -1, -1):
                d_off, sz, scratch = deferred[idx]
                d_end = d_off + sz
                if not any(
                    d_off < o_s + o_sz and o_s < d_end for o_s, _, o_sz in pending
                ):
                    buf[d_off : d_off + sz].copy_(scratch)
                    deferred.pop(idx)
        for d_off, sz, scratch in deferred:
            buf[d_off : d_off + sz].copy_(scratch)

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


__all__ = [
    "HostCachePlan",
    "HostCacheResources",
    "HostCacheStorage",
    "HostL2Allocator",
    "compute_host_group_packing",
    "compute_host_lcm_block_bytes",
    "host_block_capacity",
    "validate_host_group_packing",
]
