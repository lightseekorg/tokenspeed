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

"""The cache owner for ordinary allocations and mixed host/device planes."""

from __future__ import annotations

import math
import mmap
import weakref
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from tokenspeed_kernel import host_memory
from tokenspeed_kernel.ops.kvcache import (
    copy_byte_ranges,
    supports_host_byte_ops,
    zero_byte_ranges,
    zero_page_groups,
)
from tokenspeed_kernel.ops.kvcache.triton import copy_page_fields

from tokenspeed.runtime.cache.host_allocation import (
    _RegisteredHostBuffer,
    allocate_registered_host_buffers,
    check_host_memory_available,
    host_prefault_lock,
    pages_on_node,
    registered_host_bytes,
    restore_registered_host_buffers,
)
from tokenspeed.runtime.layers.attention.kv_cache.offload import SparseKVOffload
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    CacheRuntimeContract,
    virtual_block_count,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldLayout,
    CacheGroupLayout,
    CacheMemoryPlan,
    CachePlaneLayout,
    is_flat_kv_plane,
    is_mxfp8_scale_field,
    uses_atom_pages,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    CacheGroupSpec,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    CacheStoragePlan,
    plan_cache_storage,
)
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.host_sync import allow_host_sync
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = get_colorful_logger(__name__)

_HOST_RDMA_MAX_CHUNK_BYTES = 4 << 30


def run_unified_host_byte_op(
    storage,
    *,
    device: str | torch.device,
    op_stream,
    companion_streams: Sequence[Any],
    drain_cpu: Callable[[], None],
    gpu_plan: Callable[[], Sequence[tuple[torch.Tensor, list]] | None],
    gpu_apply: Callable[[torch.Tensor, list], None],
    cpu_apply: Callable[[], None],
    stream_context: Callable[[Any], Any] | None = None,
    post_companion_streams: Sequence[Any] | None = None,
) -> None:
    """Run a unified Host block op via GPU byte-range kernel or drained CPU fallback."""
    if torch.device(device).type == "cpu":
        cpu_apply()
        return
    waves = (
        gpu_plan()
        if supports_host_byte_ops(device) and storage.host_buffer.is_pinned()
        else None
    )
    if waves is None:
        drain_cpu()
        cpu_apply()
        return
    if not waves:
        return
    pre_ordered = (
        [s for s in companion_streams if s is not None and s is not op_stream]
        if op_stream is not None
        else ()
    )
    post_src = (
        companion_streams if post_companion_streams is None else post_companion_streams
    )
    post_ordered = (
        [s for s in post_src if s is not None and s is not op_stream]
        if op_stream is not None
        else ()
    )
    for stream in pre_ordered:
        op_stream.wait_stream(stream)
    ctx = (
        stream_context(op_stream)
        if stream_context is not None and op_stream is not None
        else nullcontext()
    )
    with ctx:
        for buf, items in waves:
            gpu_apply(buf, items)
    for stream in post_ordered:
        stream.wait_stream(op_stream)


def _host_rdma_registration_chunks(
    base_address: int,
    total_bytes: int,
    parent_bytes: int,
    *,
    max_chunk_bytes: int = _HOST_RDMA_MAX_CHUNK_BYTES,
) -> tuple[tuple[int, int], ...]:
    """Split a contiguous Host buffer into parent- and OS-page-aligned RDMA MRs."""
    if total_bytes <= 0:
        return ()
    unit = math.lcm(max(1, parent_bytes), mmap.PAGESIZE)
    chunk_bytes = max(1, max_chunk_bytes // unit) * unit
    if total_bytes <= chunk_bytes:
        return ((base_address, total_bytes),)
    chunks: list[tuple[int, int]] = []
    offset = 0
    while offset < total_bytes:
        size = min(chunk_bytes, total_bytes - offset)
        chunks.append((base_address + offset, size))
        offset += size
    return tuple(chunks)


def _copy_waves(
    pairs_by_group: Mapping[str, np.ndarray],
    field_layouts: Mapping[str, Sequence[tuple[int, int, int]]],
) -> list[dict[str, np.ndarray]]:
    """Read each source before any group overwrites its field byte ranges.

    Groups can reuse the same LCM parent with different packing. Block ids
    alone cannot express that aliasing, while ordering whole parents would
    invent dependencies between disjoint child blocks. Use the plan's field
    ranges, which also retain their identity when storage is split into
    separate Host and Device regions.

    Raises:
        ValueError: The pairs copy blocks in a cycle.
    """
    waves: list[dict[str, np.ndarray]] = []
    remaining = {group: pairs for group, pairs in pairs_by_group.items() if len(pairs)}
    sources: dict[str, np.ndarray] = {}
    destinations: dict[str, np.ndarray] = {}
    for group, pairs in remaining.items():
        fields = np.asarray(field_layouts[group], dtype=np.int64)
        ids = pairs.astype(np.int64, copy=False)
        source_start = fields[:, 0] + ids[:, :1] * fields[:, 1]
        destination_start = fields[:, 0] + ids[:, 1:] * fields[:, 1]
        sources[group] = np.stack((source_start, source_start + fields[:, 2]), axis=-1)
        destinations[group] = np.stack(
            (destination_start, destination_start + fields[:, 2]), axis=-1
        )
    while remaining:
        reads = np.concatenate([ranges.reshape(-1, 2) for ranges in sources.values()])
        order = np.argsort(reads[:, 0])
        starts = reads[order, 0]
        # For a destination [a, b), a source overlaps iff a source starting
        # before b ends after a. Prefix maxima answer all fields together
        # without constructing a quadratic matrix of copy dependencies.
        past_ends = np.maximum.accumulate(reads[order, 1])
        wave: dict[str, np.ndarray] = {}
        for group, pairs in tuple(remaining.items()):
            writes = destinations[group]
            last = np.searchsorted(starts, writes[..., 1], side="left") - 1
            overlaps = (last >= 0) & (past_ends[np.maximum(last, 0)] > writes[..., 0])
            ready = ~overlaps.any(axis=1)
            if ready.any():
                wave[group] = pairs[ready]
            if ready.all():
                del remaining[group], sources[group], destinations[group]
            else:
                remaining[group] = pairs[~ready]
                sources[group] = sources[group][~ready]
                destinations[group] = writes[~ready]
        if not wave:
            remaining_pairs = {
                group: pairs.tolist() for group, pairs in remaining.items()
            }
            raise ValueError(
                f"block pairs copy in a cycle: {remaining_pairs}; "
                "no order reads every byte range before it is overwritten"
            )
        waves.append(wave)
    return waves


def _host_registration_chunks(page_stride_bytes: int) -> tuple[int, int]:
    # CUDA DMA cannot span separate registrations. Every boundary must land
    # on a KV page boundary and on an OS page boundary.
    alignment = math.lcm(page_stride_bytes, mmap.PAGESIZE)
    chunk_bytes = max(1, (128 << 20) // alignment) * alignment
    return chunk_bytes, alignment


class CacheArena:
    """Own the cache allocation, its typed field views, and its contract.

    One model, one arena. Every ``CachePool`` is a compute view onto an
    arena and owns no memory of its own: target and draft views of one
    merged plan share this object, so "who allocates" and "who may clear"
    stop being per-pool modes and become properties of the single owner.

    The arena is the sole publisher of the scheduler-facing runtime
    contract, so a secondary view cannot republish or diverge from it.
    Publication is unconditional: an arena without group specs would be an
    arena no scheduler can address, and ModelExecutor rejects it anyway.

    ``device_pool``, when given, is the memory pool the device regions are
    allocated from instead of the ordinary allocator: memory that RDMA NICs
    can register without the device charging it twice
    (``pd.host_peer.cache_arena_pool``). The arena owns it, so dropping the
    arena, or releasing a probe arena's storage, returns its memory.
    """

    unified_host_storage: Any = None
    _owns_unified_host_storage: bool = False
    _unified_host_group_ids: frozenset[str] = frozenset()
    _host_cache_executor_ref: weakref.ReferenceType[Any] | None = None

    def __init__(
        self,
        plan: CacheMemoryPlan,
        device: str,
        *,
        cache_group_specs: tuple[CacheGroupSpec, ...],
        token_capacity: int | None = None,
        enable_memory_saver: bool = False,
        backup_device_kv: bool | None = None,
        storage_plan: CacheStoragePlan | None = None,
        device_pool: torch.cuda.MemPool | None = None,
        unified_host_storage=None,
        host_block_alignment: int = 1,
        host_register_chunk_bytes: int = 0,
        host_register_serialize: bool = False,
        host_headroom_bytes: int | None = None,
        nprocs_per_node: int = 1,
        world_cpu_group=None,
        _probe: bool = False,
    ):
        if not cache_group_specs:
            raise ValueError(
                "cache arena requires at least one cache group spec to publish"
            )
        if device_pool is not None and enable_memory_saver:
            raise ValueError(
                "a cache arena cannot take its device regions from a pool under "
                "the memory saver, which remaps them at fixed addresses"
            )
        self.plan = plan
        self.device = device
        if (
            enable_memory_saver
            and str(device).split(":", 1)[0] == "npu"
            and backup_device_kv is None
        ):
            raise ValueError(
                "An enabled Ascend saver requires the target KV backup policy"
            )
        self.backup_device_kv = bool(backup_device_kv)
        self._cache_group_specs_by_id = {
            spec.group_id: spec for spec in cache_group_specs
        }
        self.storage_plan = storage_plan or plan_cache_storage(
            plan,
            cache_group_specs,
            offload=None,
        )
        expected_storage = plan_cache_storage(
            plan,
            cache_group_specs,
            offload=self.storage_plan.offload,
            device=device,
        )
        if self.storage_plan != expected_storage:
            raise ValueError("cache physical binding does not match its memory plan")
        self.offload_config = self.storage_plan.offload
        self.offload: SparseKVOffload | None = None
        self.regions: dict[str, torch.Tensor] = {}
        self._registered_host_regions: dict[str, _RegisteredHostBuffer] = {}
        self._device_pool = device_pool
        self.unified_host_storage = None
        self._owns_unified_host_storage = False
        self._unified_host_group_ids: frozenset[str] = frozenset()
        self._host_cache_executor_ref: weakref.ReferenceType[Any] | None = None
        # Device history regions and SparseKVOffload's GPU hot/metadata buffers
        # live in the memory saver's kv_cache pool; pinned Host regions (sparse
        # offload history) are allocated outside the CUDA VMM pool and, when
        # explicitly registered, release their physical Host pages across sleep
        # via cudaHostUnregister + MADV_DONTNEED while keeping virtual addresses
        # invariant. Validate before touching torch_memory_saver or CUDA memory.
        target = torch.device(device)
        host_node = None
        host_regions = tuple(
            r for r in self.storage_plan.regions if r.placement == "host"
        )
        device_regions = tuple(
            r for r in self.storage_plan.regions if r.placement == "device"
        )
        can_register_for_saver = (
            enable_memory_saver
            and bool(host_regions)
            and self.offload_config is not None
            and sum(registered_host_bytes(r.size_bytes) for r in host_regions)
            <= self.offload_config.host_budget_bytes
        )
        register_host = (
            (self.storage_plan.register_host or can_register_for_saver)
            and target.type == "cuda"
            and torch.version.cuda is not None
        )
        if (
            enable_memory_saver
            and host_regions
            and target.type != "cpu"
            and not register_host
        ):
            raise ValueError(
                "enable_memory_saver with Host KV offload requires explicitly "
                "registered NVIDIA CUDA Host regions within host_budget_bytes"
            )
        # Materialize immutable byte geometry at setup, not on first hand-out.
        # zero_blocks and copy_blocks ship only page ids per call; each group's
        # field table (page-0 offset, page stride, payload bytes) lives on the
        # device. The kernels trust these ranges, so their bound is checked
        # once here.
        # A group may have no fields on this rank: pipeline parallelism keeps
        # every group but drops the fields of layers another stage owns.
        # The payload and geometry share an adapter but have distinct lifetimes.
        # Preserve bytes only when the target can resume its original weights.
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver, device=device
        )
        self._zero_field_tables: dict[str, tuple[int, torch.Tensor, int]] = {}
        with self.memory_saver_adapter.named_region("cache_layout"):
            for group in plan.groups:
                page_count, fields = plan.page_field_layout(group.group_id)
                for base, stride, size in fields:
                    if base + (page_count - 1) * stride + size > plan.arena_bytes:
                        raise ValueError(
                            f"cache group {group.group_id!r} field geometry reaches "
                            f"past the {plan.arena_bytes}-byte arena"
                        )
                self._zero_field_tables[group.group_id] = (
                    page_count,
                    torch.tensor(fields, dtype=torch.int64, device=device).reshape(
                        len(fields), 3
                    ),
                    max((size for _, _, size in fields), default=0),
                )
        if (
            self.storage_plan.register_host
            and not register_host
            and target.type != "cpu"
        ):
            logger.warning(
                "Explicit Host registration requires NVIDIA CUDA; falling back to "
                "the cached pinned allocator, whose power-of-two rounding may "
                "exceed the configured host_budget_bytes"
            )
        host_page_strides = {}
        if register_host:
            # The storage planner ensures one contiguous field per Host plane.
            host_plane_ids = {region.region_id for region in host_regions}
            host_page_strides = {
                field.plane_id: field.page_stride_bytes
                for field in plan.fields
                if field.plane_id in host_plane_ids
            }
        if host_regions and target.type == "cuda":
            device_index = (
                target.index
                if target.index is not None
                else torch.cuda.current_device()
            )
            # Bind Host KV pages to the GPU's local NUMA node so high-miss
            # PCIe gathers do not traverse QPI/UPI links.
            host_node = host_memory.host_numa_node(device_index)
        self._host_numa_node = host_node
        has_independent_host_groups = self.offload_config is not None and bool(
            self.offload_config.independent_group_ids
        )
        if unified_host_storage is not None and self.offload_config is None:
            raise ValueError("unified_host_storage requires an active offload_config")
        use_unified = (not _probe) and (
            unified_host_storage is not None or has_independent_host_groups
        )
        allocated_regions: dict[str, torch.Tensor] = {}
        try:
            if not use_unified and host_regions and register_host:
                specs = []
                for region in host_regions:
                    chunk, alignment = _host_registration_chunks(
                        host_page_strides[region.region_id]
                    )
                    specs.append(
                        (
                            region.region_id,
                            region.size_bytes,
                            chunk,
                            True,
                            alignment,
                            None,
                        )
                    )
                backings = allocate_registered_host_buffers(
                    specs,
                    numa_node=host_node,
                    device=device,
                    prefault=True,
                )
                for region in host_regions:
                    backing = backings[region.region_id]
                    self._registered_host_regions[region.region_id] = backing
                    allocated_regions[region.region_id] = torch.frombuffer(
                        backing, dtype=torch.uint8, count=region.size_bytes
                    )
            elif not use_unified and host_regions:
                pow2_host_bytes = sum(
                    1 << (region.size_bytes - 1).bit_length() for region in host_regions
                )
                lock = (
                    host_prefault_lock(host_node)
                    if target.type == "cuda"
                    else nullcontext()
                )
                with pages_on_node(host_node), lock:
                    if target.type == "cuda":
                        check_host_memory_available(
                            pow2_host_bytes, numa_node=host_node
                        )
                    for region in host_regions:
                        allocated_regions[region.region_id] = torch.zeros(
                            region.size_bytes,
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
            with (
                self.memory_saver_adapter.kv_cache_region(
                    device=device,
                    has_device_regions=bool(device_regions),
                    enable_cpu_backup=self.backup_device_kv,
                ),
                (
                    # A device pool takes the device regions only; Host regions are
                    # pinned Host allocations either way.
                    nullcontext()
                    if device_pool is None
                    else torch.cuda.use_mem_pool(device_pool)
                ),
            ):
                for region in device_regions:
                    with pages_on_node(None):
                        allocated_regions[region.region_id] = torch.zeros(
                            region.size_bytes,
                            dtype=torch.uint8,
                            device=device,
                            pin_memory=False,
                        )
            if use_unified:
                if unified_host_storage is not None:
                    self.unified_host_storage = unified_host_storage
                    self._owns_unified_host_storage = False
                else:
                    self.unified_host_storage = self._allocate_unified_host_storage(
                        allocated_regions=allocated_regions,
                        cache_group_specs=cache_group_specs,
                        host_node=host_node,
                        register_host=register_host,
                        block_alignment=host_block_alignment,
                        register_chunk_bytes=host_register_chunk_bytes,
                        register_serialize=host_register_serialize,
                        host_headroom_bytes=host_headroom_bytes,
                        nprocs_per_node=nprocs_per_node,
                        world_cpu_group=world_cpu_group,
                    )
                    self._owns_unified_host_storage = True
                self.regions = {
                    region.region_id: allocated_regions[region.region_id]
                    for region in device_regions
                }
                self._field_bindings = {b.field_id: b for b in self.storage_plan.fields}
                selected_offload = frozenset(self.offload_config.field_ids)
                self._fields: dict[str, torch.Tensor] = {}
                for field in plan.fields:
                    if field.field_id in selected_offload:
                        spec = self._cache_group_specs_by_id[field.group_id]
                        self._fields[field.field_id] = (
                            self.unified_host_storage.bind_field_pages_view(
                                field.group_id,
                                field.field_id,
                                page_tokens=spec.rows_per_page,
                                row_shape=field.shape[1:],
                                dtype=field.dtype,
                            )
                        )
                    else:
                        self._fields[field.field_id] = self._bind(field)
                self.offload = SparseKVOffload(
                    self,
                    self.offload_config,
                    workspaces=self.storage_plan.workspaces,
                    host_storage=self.unified_host_storage,
                )
            else:
                self.regions = {
                    region.region_id: allocated_regions[region.region_id]
                    for region in self.storage_plan.regions
                }
                self._field_bindings = {b.field_id: b for b in self.storage_plan.fields}
                self._fields = {
                    field.field_id: self._bind(field) for field in plan.fields
                }
                if self.offload_config is not None:
                    self.offload = SparseKVOffload(
                        self,
                        self.offload_config,
                        workspaces=self.storage_plan.workspaces,
                    )
            expected_device = (
                self.storage_plan.device_history_bytes
                + self.storage_plan.persistent_workspace_bytes
            )
            if self.allocated_device_bytes != expected_device:
                raise RuntimeError(
                    "cache allocation differs from its physical workspace plan"
                )
            plan_groups = {group.group_id: group for group in plan.groups}
            # The contract joins the recipe's logical specs with the plan's
            # physical facts for the same groups. The plan owns page counts and
            # packing; the contract carries them beside the specs rather than
            # copying them in, and the recipe packs the plan from the same
            # (spec, fields) pairs these specs come from, so both name one group
            # set by construction.
            group_page_counts = {
                spec.group_id: plan_groups[spec.group_id].page_count
                for spec in cache_group_specs
            }
            group_packing = {
                spec.group_id: plan_groups[spec.group_id].cache_blocks_per_lcm_block
                for spec in cache_group_specs
            }
            if self.unified_host_storage is not None:
                self._unified_host_group_ids = frozenset(
                    self.unified_host_storage.host_primary_group_ids
                )
                unified_packing = dict(
                    zip(
                        self.unified_host_storage.group_ids,
                        self.unified_host_storage.group_packing,
                        strict=True,
                    )
                )
                for gid in self.unified_host_storage.host_primary_group_ids:
                    if gid in unified_packing:
                        group_packing[gid] = unified_packing[gid]
                        group_page_counts[gid] = (
                            self.unified_host_storage.num_host_lcm_blocks
                            * unified_packing[gid]
                            + 1
                        )
                        if gid in self._zero_field_tables:
                            _, fields_tensor, max_field_bytes = self._zero_field_tables[
                                gid
                            ]
                            self._zero_field_tables[gid] = (
                                group_page_counts[gid],
                                fields_tensor,
                                max_field_bytes,
                            )
            resolved_token_capacity = (
                token_capacity
                if token_capacity is not None
                else (max(group_page_counts.values()) - 1) * plan.prefix_granularity
            )
            if self.unified_host_storage is not None:
                max_virtual_child_pages = max(
                    virtual_block_count(
                        group_page_counts[spec.group_id], spec.shard_count
                    )
                    - 1
                    for spec in cache_group_specs
                )
                resolved_token_capacity = min(
                    resolved_token_capacity,
                    max_virtual_child_pages * plan.prefix_granularity,
                )
                for gid in self._unified_host_group_ids:
                    spec = self._cache_group_specs_by_id.get(gid)
                    if (
                        spec is not None
                        and gid in unified_packing
                        and spec.attn_kind == "full_history"
                    ):
                        host_group_token_capacity = (
                            self.unified_host_storage.num_host_lcm_blocks
                            * unified_packing[gid]
                            * spec.shard_count
                            * spec.block_granularity
                        )
                        resolved_token_capacity = min(
                            resolved_token_capacity, host_group_token_capacity
                        )
            self.runtime_contract = CacheRuntimeContract(
                # The identity axis comes from the plan, never read back out of
                # view state. Per-group CacheBlock spans live in the group specs
                # as block_granularity.
                prefix_granularity=plan.prefix_granularity,
                num_lcm_blocks=plan.num_lcm_blocks,
                token_capacity=resolved_token_capacity,
                group_specs=tuple(cache_group_specs),
                group_page_counts=group_page_counts,
                group_packing=group_packing,
                independent_group_ids=frozenset(
                    group.group_id for group in plan.groups if group.independent
                ),
            )
        except BaseException:
            if (
                self._owns_unified_host_storage
                and self.unified_host_storage is not None
            ):
                try:
                    self.unified_host_storage.discard()
                except Exception:
                    logger.exception(
                        "Could not discard unified HostCacheStorage after arena init failure"
                    )
                self.unified_host_storage = None
                self._owns_unified_host_storage = False
            for backing in reversed(list(self._registered_host_regions.values())):
                try:
                    backing.discard()
                except Exception:
                    logger.exception(
                        "Could not discard registered Host buffer after arena init failure"
                    )
            self._registered_host_regions.clear()
            raise
        logger.info(
            f"Allocated cache arena: device_bytes={self.allocated_device_bytes:d}, "
            f"host_bytes={self.allocated_host_bytes:d}, logical_plan_bytes={plan.arena_bytes:d}, prefix_granularity="
            f"{plan.prefix_granularity:d}, num_lcm_blocks={plan.num_lcm_blocks:d}, "
            f"device {device!s}",
        )
        if self.offload_config is not None:
            logger.info(
                f"Sparse KV hot pool: rows={self.offload_config.device_rows}, "
                f"buffer_rows={self.offload_config.buffer_tokens}, "
                f"request_slots={self.offload_config.request_slots}, "
                f"persistent_bytes={self.storage_plan.persistent_workspace_bytes}, "
                f"temporary_budget_bytes={self.storage_plan.temporary_workspace_bytes}"
            )

    @property
    def cache_group_specs(self) -> tuple[CacheGroupSpec, ...]:
        """The published group specs. Stored once, in the contract."""
        return self.runtime_contract.group_specs

    @property
    def cache_group_page_counts(self) -> Mapping[str, int]:
        """Per-group CacheBlock counts. Stored once, in the contract."""
        return self.runtime_contract.group_page_counts

    @classmethod
    def for_probe(
        cls,
        plan: CacheMemoryPlan,
        device: str,
        *,
        cache_group_specs: tuple[CacheGroupSpec, ...],
        token_capacity: int | None = None,
        enable_memory_saver: bool = False,
        backup_device_kv: bool | None = None,
        storage_plan: CacheStoragePlan | None = None,
        device_pool: torch.cuda.MemPool | None = None,
    ) -> CacheArena:
        """Build a throwaway startup probe arena without allocating unified Host storage."""
        return cls(
            plan,
            device,
            cache_group_specs=cache_group_specs,
            token_capacity=token_capacity,
            enable_memory_saver=enable_memory_saver,
            backup_device_kv=backup_device_kv,
            storage_plan=storage_plan,
            device_pool=device_pool,
            _probe=True,
        )

    @property
    def prefix_granularity(self) -> int:
        """The identity grain, from the plan that defined this arena."""
        return self.plan.prefix_granularity

    @property
    def kv_page_size(self) -> int:
        """KV arena page span for paged consumers.

        Pinned 1:1 to the identity grain -- this property is the single point
        of the prefix-page <-> KV-page convention, and geometry math must read
        it rather than ``prefix_granularity``.
        """
        return self.plan.prefix_granularity

    @property
    def size(self) -> int:
        """Token slots addressed by the largest physical page pool."""
        return (
            max(self.runtime_contract.group_page_counts.values()) - 1
        ) * self.prefix_granularity

    def _bind(self, field) -> torch.Tensor:
        """Stride one planned field's view over the arena bytes.

        Pages are the physical unit, so the stride math is page-major; a
        per-token field then folds that axis into its entries (see
        :meth:`field` for why the planned shape decides).
        """
        dtype = getattr(torch, field.dtype)
        group = self.plan.group(field.group_id)
        element_strides = []
        stride = 1
        for extent in reversed(field.shape):
            element_strides.append(stride)
            stride *= extent
        binding = self._field_bindings[field.field_id]
        buffer = self.regions[binding.region_id]
        offset = binding.offset_bytes
        pages = buffer.view(dtype).as_strided(
            (group.page_count, *field.shape),
            (
                field.page_stride_bytes // field.element_size,
                *reversed(element_strides),
            ),
            offset // field.element_size,
        )
        spec = self._cache_group_specs_by_id[field.group_id]
        # Keep ordinary fields' addressing contract. History groups can also
        # contain page-indexed compressor state whose shape starts with rows.
        token_rows = self.plan.prefix_granularity
        if (
            self.offload_config is not None
            and field.field_id in self.offload_config.field_ids
        ):
            token_rows = spec.rows_per_page
        is_mxfp8_scale = is_mxfp8_scale_field(field)
        if (
            is_flat_kv_plane(field.plane_id)
            and uses_atom_pages(spec, field.field_id)
            and (field.shape[0] == spec.rows_per_page or is_mxfp8_scale)
        ):
            # Interleaved scale pages use the same atom IDs as K/V and retain
            # the scale tile axes inside each page.
            if not is_mxfp8_scale and field.page_stride_bytes % (
                field.payload_bytes // field.shape[0]
            ):
                raise ValueError(
                    f"cache field {field.field_id!r} stride does not cover "
                    "a whole number of atom rows"
                )
            if field.page_stride_bytes % field.payload_bytes:
                raise ValueError(
                    f"cache field {field.field_id!r} stride does not cover "
                    "a whole number of atom pages"
                )
            span_bytes = (
                group.page_count - 1
            ) * field.page_stride_bytes + field.payload_bytes
            pages = pages.as_strided(
                (span_bytes // field.payload_bytes, *field.shape),
                (field.payload_bytes // field.element_size, *reversed(element_strides)),
            )
            if is_mxfp8_scale or field.shape[0] != token_rows:
                return pages
        elif (
            spec.attn_kind == "state"
            or field.shape[0] != token_rows
            or field.page_stride_bytes != field.payload_bytes
        ):
            return pages
        return pages.view(-1, *field.shape[1:])

    def field(self, field_id: str) -> torch.Tensor:
        """Return one planned field's view into the arena.

        The view is shaped the way the field is addressed. A history field whose
        planned shape leads with the prefix grain stores an entry per token,
        so its page axis is folded away when pages are contiguous. FlatKV
        fields expose contiguous atom rows with translated page IDs; other
        padded pages retain the page axis and its explicit stride.
        Offloaded fields use their group's physical row grain for this fold.
        Other fields (recurrent state, compressor state, block-scaled scale
        planes, V4's byte-shaped planes) retain page-indexed views.
        The plan decides which, so no compute view restates
        its kernel's geometry, and the dtype likewise comes from the plan.

        Args:
            field_id: A field id named by the memory plan.

        Returns:
            The field's view over its arena bytes.

        Raises:
            ValueError: The plan does not name this field.
        """
        try:
            return self._fields[field_id]
        except KeyError:
            raise ValueError(f"cache field {field_id!r} is not planned") from None

    def field_address(self, field_id: str) -> int:
        """Address of physical block zero, including host placement."""
        return self._fields[field_id].data_ptr()

    @property
    def buffer(self) -> torch.Tensor:
        """Compatibility view for consumers requiring a single device slab."""
        if not self.storage_plan.monolithic:
            raise ValueError("this cache uses physical regions, not a device slab")
        return self.regions["arena"]

    def device_registration_regions(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, size_bytes)`` pairs for arena-owned region buffers."""
        return tuple((b.data_ptr(), b.nbytes) for b in self.regions.values())

    def registration_regions(self) -> tuple[tuple[int, int], ...]:
        """Return RDMA-registrable ``(address, size_bytes)`` regions (Device first)."""
        regions = self.device_registration_regions()
        storage = self.unified_host_storage
        if storage is not None:
            full = storage._full_buffer
            host_chunks = _host_rdma_registration_chunks(
                full.data_ptr(),
                full.nbytes,
                storage.host_lcm_block_bytes,
            )
            regions = (*regions, *host_chunks)
        return regions

    def pd_memory_plan(
        self, logical_plan: CacheMemoryPlan | None = None
    ) -> CacheMemoryPlan:
        """Rewrite host-primary groups onto AoS unified-host planes for PD RDMA."""
        base_plan = logical_plan if logical_plan is not None else self.plan
        storage = self.unified_host_storage
        if storage is None or not storage.host_primary_group_ids:
            return base_plan

        primary_gids = {
            gid
            for gid in storage.host_primary_group_ids
            if gid in storage._group_index_by_id
        }
        rewritten_gids = {
            group.group_id
            for group in base_plan.groups
            if group.group_id in primary_gids
        }
        if not rewritten_gids:
            return base_plan

        new_groups: list[CacheGroupLayout] = []
        for group in base_plan.groups:
            if group.group_id in rewritten_gids:
                g_idx = storage._group_index_by_id[group.group_id]
                packing = storage.group_packing[g_idx]
                new_groups.append(
                    CacheGroupLayout(
                        group_id=group.group_id,
                        cache_blocks_per_lcm_block=packing,
                        page_count=storage.num_host_lcm_blocks * packing + 1,
                        independent=False,
                    )
                )
            else:
                new_groups.append(group)

        replaced_plane_ids: set[str] = set()
        retained_plane_ids: set[str] = set()
        new_fields: list[CacheFieldLayout] = []
        for field in base_plan.fields:
            if field.group_id in rewritten_gids:
                g_idx = storage._group_index_by_id[field.group_id]
                unified_plane_id = f"unified_host.{field.group_id}"
                if field.field_id not in storage._field_meta:
                    raise ValueError(
                        f"primary_tier=Host field {field.field_id!r} "
                        f"(group {field.group_id!r}) is missing from "
                        "unified_host_storage"
                    )
                _, f_idx, _ = storage._field_meta[field.field_id]
                field_offset = storage.host_field_offsets[g_idx][f_idx]
                page_stride = storage.host_cache_block_bytes[g_idx]
                replaced_plane_ids.add(field.plane_id)
                new_fields.append(
                    CacheFieldLayout(
                        group_id=field.group_id,
                        field_id=field.field_id,
                        plane_id=unified_plane_id,
                        shape=field.shape,
                        dtype=field.dtype,
                        field_offset_bytes=field_offset,
                        page_stride_bytes=page_stride,
                    )
                )
            else:
                retained_plane_ids.add(field.plane_id)
                new_fields.append(field)

        dropped_plane_ids = replaced_plane_ids - retained_plane_ids
        new_planes: list[CachePlaneLayout] = [
            plane
            for plane in base_plan.planes
            if plane.plane_id not in dropped_plane_ids
        ]
        existing_plane_ids = {plane.plane_id for plane in new_planes}
        for group in base_plan.groups:
            if group.group_id in rewritten_gids:
                plane_id = f"unified_host.{group.group_id}"
                if plane_id in existing_plane_ids:
                    raise ValueError(
                        f"unified host plane id {plane_id!r} collides with existing plane"
                    )
                existing_plane_ids.add(plane_id)
                new_planes.append(
                    CachePlaneLayout(
                        plane_id=plane_id,
                        bytes_per_lcm_block=storage.host_lcm_block_bytes,
                        arena_offset_bytes=0,
                        independent_size_bytes=0,
                    )
                )
        for field in new_fields:
            if field.plane_id not in existing_plane_ids:
                raise AssertionError(
                    f"field {field.field_id!r} references missing plane {field.plane_id!r}"
                )

        return CacheMemoryPlan(
            prefix_granularity=base_plan.prefix_granularity,
            lcm_block_bytes=base_plan.lcm_block_bytes,
            num_lcm_blocks=base_plan.num_lcm_blocks,
            groups=tuple(new_groups),
            planes=tuple(new_planes),
            fields=tuple(new_fields),
            resident_block_bytes=base_plan.resident_block_bytes,
        )

    @property
    def allocated_device_bytes(self) -> int:
        history = sum(
            self.regions[r.region_id].nbytes
            for r in self.storage_plan.regions
            if r.placement == "device"
        )
        return history + (0 if self.offload is None else self.offload.device_nbytes)

    def _allocate_unified_host_storage(
        self,
        *,
        allocated_regions: dict[str, torch.Tensor],
        cache_group_specs: tuple[CacheGroupSpec, ...],
        host_node: int | None,
        register_host: bool,
        block_alignment: int,
        register_chunk_bytes: int,
        register_serialize: bool,
        host_headroom_bytes: int | None,
        nprocs_per_node: int,
        world_cpu_group,
    ):
        """Allocate ONE unified AoS HostCacheStorage shared with HostCacheExecutor."""
        from tokenspeed.runtime.cache.host_allocation import (
            HostDramAllocator,
            ranks_on_numa_node,
        )
        from tokenspeed.runtime.cache.host_storage import (
            HostCacheStorage,
            compute_host_group_packing,
            compute_host_lcm_block_bytes,
        )
        from tokenspeed.runtime.cache.transfer.layout import (
            layout_from_storage_regions,
        )

        assert self.offload_config is not None
        host_primary_ids = tuple(self.offload_config.independent_group_ids)
        # Group fields by layer order for transfer layout construction.
        consumers = tuple((field.field_id,) for field in self.plan.fields)
        layout = layout_from_storage_regions(
            self.plan,
            self.storage_plan,
            allocated_regions,
            consumers=consumers,
            group_ids=tuple(spec.group_id for spec in cache_group_specs),
        )
        host_lcm_block_bytes = compute_host_lcm_block_bytes(
            layout,
            group_specs=cache_group_specs,
            block_alignment=block_alignment,
            host_primary_group_ids=host_primary_ids,
        )
        budget = self.offload_config.host_budget_bytes
        chunk_bytes = register_chunk_bytes
        if register_host and chunk_bytes <= 0:
            unit = math.lcm(host_lcm_block_bytes, mmap.PAGESIZE)
            chunk_bytes = max(1, (128 << 20) // unit) * unit
        effective_chunk = chunk_bytes if register_host else 0
        ranks_per_numa = ranks_on_numa_node(host_node, nprocs_per_node, world_cpu_group)
        allocator = HostDramAllocator(
            device=self.device,
            numa_node=host_node,
            nprocs_per_node=nprocs_per_node,
            ranks_per_numa_node=ranks_per_numa,
            register_chunk_bytes=effective_chunk,
            register_serialize=bool(register_serialize and effective_chunk > 0),
        )
        physical_packing = compute_host_group_packing(
            layout,
            group_specs=cache_group_specs,
            block_alignment=block_alignment,
            host_primary_group_ids=host_primary_ids,
        )
        max_packing = max(
            (
                packing * int(spec.shard_count)
                for spec, packing in zip(
                    cache_group_specs, physical_packing, strict=True
                )
            ),
            default=1,
        )
        host_primary_set = frozenset(host_primary_ids)
        all_host_primary = bool(cache_group_specs) and all(
            spec.group_id in host_primary_set for spec in cache_group_specs
        )
        planned_max_parents = (
            max(
                1,
                max(
                    math.ceil((self.plan.group(spec.group_id).page_count - 1) / packing)
                    for spec, packing in zip(
                        cache_group_specs, physical_packing, strict=True
                    )
                    if spec.group_id in host_primary_set
                ),
            )
            if all_host_primary
            else None
        )
        if (
            world_cpu_group is not None
            or host_headroom_bytes is not None
            or register_host
        ):
            resolved = allocator.resolve_num_lcm_blocks(
                lcm_block_bytes=host_lcm_block_bytes,
                explicit_budget_bytes=budget,
                headroom_bytes=(
                    host_headroom_bytes if host_headroom_bytes is not None else 0
                ),
                reserve_null_parent=True,
                max_packing=max_packing,
                max_lcm_blocks=planned_max_parents,
                world_cpu_group=world_cpu_group,
            )
            num_host_lcm_blocks = resolved.num_host_lcm_blocks
        else:
            num_host_lcm_blocks = min(
                budget // host_lcm_block_bytes - 1,
                ((1 << 31) - 2) // max_packing,
            )
            if planned_max_parents is not None:
                num_host_lcm_blocks = min(num_host_lcm_blocks, planned_max_parents)
            if num_host_lcm_blocks < 1:
                raise ValueError(
                    f"unified Host budget ({budget} bytes) cannot hold the "
                    f"null parent plus one {host_lcm_block_bytes}-byte Host LCM block"
                )
        return HostCacheStorage(
            layout,
            group_specs=cache_group_specs,
            num_host_lcm_blocks=num_host_lcm_blocks,
            block_alignment=block_alignment,
            align_host_buffer=True,
            register_chunk_bytes=effective_chunk,
            register_serialize=bool(register_serialize and effective_chunk > 0),
            numa_node=host_node,
            allocator=allocator if register_host else None,
            host_primary_group_ids=host_primary_ids,
            reserve_null_parent=True,
            device=self.device,
        )

    @property
    def allocated_host_bytes(self) -> int:
        if self.unified_host_storage is not None:
            return self.unified_host_storage.total_allocation_bytes
        return sum(
            self.regions[r.region_id].nbytes
            for r in self.storage_plan.regions
            if r.placement == "host"
        )

    def compute_field(self, field_id: str) -> torch.Tensor:
        if self.offload is not None and field_id in self.offload.fields:
            return self.offload.fields[field_id].device
        return self.field(field_id)

    def field_ids(self) -> frozenset[str]:
        """Every field the plan names, all of them materialized."""
        return frozenset(self._fields)

    def field_block_byte_offset(self, field_id: str, block_id: int) -> int:
        return self.plan.field_page_byte_offset(field_id, block_id)

    def _validate_block_ids(
        self, group_id: str, ids: np.ndarray, *, expected_ndim: int
    ) -> bool:
        """Check one group's local block ids; False when this rank holds no bytes."""
        page_count, fields, _ = self._zero_field_tables[group_id]
        if (
            not isinstance(ids, np.ndarray)
            or ids.ndim != expected_ndim
            or ids.dtype.kind not in "iu"
        ):
            raise TypeError(
                f"block IDs for group {group_id!r} must be a {expected_ndim}-D "
                "integer array"
            )
        if ids.size == 0:
            return False
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= page_count:
            raise IndexError(
                f"local block ID {low if low < 0 else high} outside "
                f"[0, {page_count}) for group {group_id!r}"
            )
        # Validated, but this rank may hold none of the group's bytes.
        return fields.shape[0] > 0

    def _upload_block_ids(
        self, arrays: Sequence[np.ndarray], *, columns: int
    ) -> tuple[torch.Tensor, list[int]]:
        """Stage every group's ids through one pinned copy, 16-byte aligned spans."""
        spans: list[int] = []
        total = 0
        for ids in arrays:
            spans.append(total)
            # Each group's span starts 16-byte aligned, as the kernels require
            # of the pointer they receive.
            total += -(-ids.shape[0] * columns // 4) * 4
        # The caching host allocator tracks the pinned block's pending copy,
        # so the next call cannot overwrite it early.
        staging = torch.empty(total, dtype=torch.int32, pin_memory=True)
        host = staging.numpy()
        for start, ids in zip(spans, arrays, strict=True):
            host[start : start + ids.size] = ids.reshape(-1)
        return staging.to(self.buffer.device, non_blocking=True), spans

    def bind_host_cache_executor(self, host_cache_executor) -> None:
        """Bind companion HostCacheExecutor via weakref for cross-stream Host sync."""
        if host_cache_executor is None:
            self._host_cache_executor_ref = None
        else:
            self._host_cache_executor_ref = weakref.ref(host_cache_executor)

    def _bound_host_cache_executor(self):
        ref = self._host_cache_executor_ref
        return None if ref is None else ref()

    def _companion_host_streams(self, *, include_l2: bool) -> list[Any]:
        """Return active offload and optionally bound L2 streams touching unified Host storage."""
        streams: list[Any] = []
        if self.offload is not None:
            for stream in (self.offload.write_stream, self.offload.prefetch_stream):
                if stream is not None:
                    streams.append(stream)
        if include_l2:
            l2 = self._bound_host_cache_executor()
            if l2 is not None:
                for stream in (l2.write_stream, l2.load_stream):
                    if stream is not None:
                        streams.append(stream)
        return streams

    def _drain_for_cpu_host_ops(
        self, reason: str, *, sync_l2_streams: bool = True
    ) -> None:
        """Drain GPU writers/readers before mutating pinned Host storage from the CPU."""
        device_type = torch.device(self.device).type
        if device_type == "cpu" and self.offload is None:
            return
        with allow_host_sync(reason):
            if device_type in ("cuda", "npu"):
                torch.get_device_module(device_type).current_stream(
                    self.device
                ).synchronize()
            self.synchronize()
            if sync_l2_streams:
                l2 = self._bound_host_cache_executor()
                if l2 is not None:
                    for stream in (l2.write_stream, l2.load_stream):
                        if stream is not None:
                            stream.synchronize()

    def _run_unified_host_op(
        self,
        storage,
        *,
        reason: str,
        gpu_plan,
        gpu_apply,
        cpu_apply,
        sync_l2_streams: bool = True,
    ) -> None:
        op_stream = (
            torch.cuda.current_stream(self.device)
            if torch.device(self.device).type == "cuda"
            else None
        )
        pre_streams = self._companion_host_streams(include_l2=sync_l2_streams)
        post_streams = list(pre_streams)
        if not sync_l2_streams:
            l2 = self._bound_host_cache_executor()
            if l2 is not None and l2.write_stream is not None:
                post_streams.append(l2.write_stream)
        run_unified_host_byte_op(
            storage,
            device=self.device,
            op_stream=op_stream,
            companion_streams=pre_streams,
            post_companion_streams=post_streams,
            drain_cpu=lambda: self._drain_for_cpu_host_ops(
                reason, sync_l2_streams=sync_l2_streams
            ),
            gpu_plan=gpu_plan,
            gpu_apply=gpu_apply,
            cpu_apply=cpu_apply,
        )

    def _zero_unified_host_blocks(
        self,
        storage,
        host_primary_blocks: Mapping[str, np.ndarray],
        *,
        sync_l2_streams: bool = True,
    ) -> None:
        """Zero Host-primary blocks inside ``unified_host_storage``."""
        live_blocks: dict[str, np.ndarray] = {}
        null_ranges: list[tuple[int, int]] = []
        for group_id, ids in host_primary_blocks.items():
            flat = ids.reshape(-1)
            null_mask = flat == 0
            if null_mask.any():
                if not storage.has_null_parent:
                    raise IndexError(
                        f"local block ID 0 requires a null parent for group {group_id!r}"
                    )
                g_idx = storage._group_index_by_id[group_id]
                block_bytes = storage.host_cache_block_bytes[g_idx]
                null_ranges.append(
                    (storage.host_lcm_block_bytes - block_bytes, block_bytes)
                )
            live = flat[~null_mask]
            if live.size > 0:
                live_blocks[group_id] = live
        if not live_blocks and not null_ranges:
            return

        def _gpu_plan():
            waves = (
                [(storage.host_buffer, r)]
                if live_blocks and (r := storage.block_byte_ranges(live_blocks))
                else []
            )
            if null_ranges:
                waves.append((storage._full_buffer, null_ranges))
            return waves

        def _cpu_apply():
            if live_blocks:
                storage.zero_blocks(live_blocks)
            for offset, size in null_ranges:
                storage._full_buffer[offset : offset + size].zero_()

        self._run_unified_host_op(
            storage,
            reason="drain GPU writers before zeroing host-primary KV blocks on CPU",
            gpu_plan=_gpu_plan,
            gpu_apply=lambda buf, ranges: zero_byte_ranges(
                buf, ranges, device=self.device
            ),
            cpu_apply=_cpu_apply,
            sync_l2_streams=sync_l2_streams,
        )

    def _copy_unified_host_blocks(
        self, storage, host_primary_pairs: Mapping[str, np.ndarray]
    ) -> None:
        """Copy Host-primary block pairs inside ``unified_host_storage``."""
        has_null = any((pairs == 0).any() for pairs in host_primary_pairs.values())
        if not has_null:

            def _gpu_plan():
                waves, has_cycle = storage.copy_byte_range_waves(host_primary_pairs)
                return None if has_cycle else [(storage.host_buffer, w) for w in waves]

            self._run_unified_host_op(
                storage,
                reason="drain GPU writers before copying host-primary KV blocks on CPU",
                gpu_plan=_gpu_plan,
                gpu_apply=lambda buf, wave: copy_byte_ranges(
                    buf, wave, device=self.device
                ),
                cpu_apply=lambda: storage.copy_blocks(host_primary_pairs),
            )
            return

        if not storage.has_null_parent:
            raise IndexError(
                "local block ID 0 requires a null parent in unified_host_storage"
            )
        # Null block 0 lives at the end of Parent 0 inside _full_buffer; copy
        # any batch involving block 0 cleanly via _full_buffer offsets.
        self._drain_for_cpu_host_ops(
            "drain GPU writers before copying host-primary blocks involving null block 0"
        )
        full_buf = storage._full_buffer
        parent_bytes = storage.host_lcm_block_bytes
        staged: list[tuple[int, int, torch.Tensor]] = []
        for group_id, pairs in host_primary_pairs.items():
            g_idx = storage._group_index_by_id[group_id]
            block_bytes = storage.host_cache_block_bytes[g_idx]
            for src_id, dst_id in pairs.tolist():
                src_off = (
                    parent_bytes - block_bytes
                    if src_id == 0
                    else parent_bytes + storage.host_block_offset(g_idx, int(src_id))
                )
                dst_off = (
                    parent_bytes - block_bytes
                    if dst_id == 0
                    else parent_bytes + storage.host_block_offset(g_idx, int(dst_id))
                )
                staged.append(
                    (
                        dst_off,
                        block_bytes,
                        full_buf[src_off : src_off + block_bytes].clone(),
                    )
                )
        for dst_off, size, payload in staged:
            full_buf[dst_off : dst_off + size].copy_(payload)

    def zero_blocks(
        self,
        block_ids_by_group: Mapping[str, np.ndarray],
        *,
        sync_l2_streams: bool = True,
    ) -> None:
        """Clear local physical blocks after validating every group's IDs.

        Host work stays O(pages) with no per-page Python object: the ids are
        validated as one array, staged through one pinned copy, and each
        group's page x field expansion runs in the kernel. A long prompt's
        admission hands out thousands of pages, so per-range Python here
        would stall the forward thread.

        Args:
            block_ids_by_group: Local block IDs per group as 1-D integer
                arrays, each in [0, group.page_count).
            sync_l2_streams: Whether unified Host-primary clears wait on bound
                L2 transfer streams beforehand. Standalone callers keep True;
                scheduler admission clears pass False to overlap unrelated
                pinned L2 writes.

        Raises:
            IndexError: A block ID is outside its group's physical range.
            TypeError: A group's IDs are not a 1-D integer array.
        """
        storage = self.unified_host_storage
        host_primary_ids = (
            frozenset(storage.host_primary_group_ids)
            if storage is not None
            else frozenset()
        )
        groups: list[str] = []
        arrays: list[np.ndarray] = []
        host_primary_blocks: dict[str, np.ndarray] = {}
        for group_id, ids in block_ids_by_group.items():
            if self._validate_block_ids(group_id, ids, expected_ndim=1):
                if group_id in host_primary_ids:
                    host_primary_blocks[group_id] = ids
                else:
                    groups.append(group_id)
                    arrays.append(ids)
        if host_primary_blocks:
            self._zero_unified_host_blocks(
                storage, host_primary_blocks, sync_l2_streams=sync_l2_streams
            )
        if not arrays:
            return
        if not self.storage_plan.monolithic:
            # Mixed regions use physical bindings; Host clears run on the
            # execution stream through the CuTeDSL kernel boundary on Hopper+
            # CUDA, falling back to synchronized CPU clears otherwise.
            segments = [
                segment
                for group_id, ids in zip(groups, arrays, strict=True)
                for segment in self.block_byte_segments(group_id, ids.tolist())
            ]
            drained_for_cpu = False
            use_gpu_host = supports_host_byte_ops(self.device)
            for region_id, ranges in self.storage_plan.split_ranges(segments).items():
                if not ranges:
                    continue
                region = self.regions[region_id]
                if region.device.type == "cpu" and (
                    not use_gpu_host or not region.is_pinned()
                ):
                    if not drained_for_cpu:
                        self._drain_for_cpu_host_ops(
                            "drain GPU writers before zeroing host-backed KV blocks",
                            sync_l2_streams=sync_l2_streams,
                        )
                        drained_for_cpu = True
                    zero_byte_ranges(region, ranges, device="cpu")
                else:
                    zero_byte_ranges(region, ranges, device=self.device)
            return
        # One packed descriptor clears every group in one launch on the clearing
        # stream. The field pointers belong to this arena for its lifetime.
        zero_page_groups(
            self.buffer,
            [
                (
                    ids,
                    self._zero_field_tables[gid][1],
                    self._zero_field_tables[gid][2],
                )
                for gid, ids in zip(groups, arrays, strict=True)
            ],
        )

    def copy_blocks(self, block_pairs_by_group: Mapping[str, np.ndarray]) -> None:
        """Copy local physical blocks whole onto other blocks of their group.

        One pinned upload of the ``(source, destination)`` pairs, one page x
        field expansion per group and wave in the kernel. Waves order all
        groups by their source and destination byte ranges: a published
        block evicted and re-granted to another group is read before the
        new owner's copy overwrites it. Pairs of one wave copy in parallel.

        Args:
            block_pairs_by_group: Local ``[n, 2]`` integer arrays per group of
                ``(source, destination)`` block IDs, each in
                [0, group.page_count).

        Raises:
            IndexError: A block ID is outside its group's physical range.
            TypeError: A group's pairs are not an ``[n, 2]`` integer array.
            ValueError: A pair copies a block onto itself, two pairs share a
                destination, or the byte ranges form a copy cycle.
        """
        validated: dict[str, np.ndarray] = {}
        for group_id, pairs in block_pairs_by_group.items():
            if not self._validate_block_ids(group_id, pairs, expected_ndim=2):
                continue
            if pairs.shape[1] != 2:
                raise TypeError(
                    f"block pairs for group {group_id!r} must be an [n, 2] array"
                )
            destinations = pairs[:, 1]
            if (pairs[:, 0] == destinations).any():
                raise ValueError(
                    f"block pairs for group {group_id!r} copy a block onto itself"
                )
            if np.unique(destinations).size != destinations.size:
                raise ValueError(
                    f"block pairs for group {group_id!r} write one destination "
                    "twice; the copies of a wave run in parallel"
                )
            validated[group_id] = pairs
        if not validated:
            return
        storage = self.unified_host_storage
        host_primary_ids = (
            frozenset(storage.host_primary_group_ids)
            if storage is not None
            else frozenset()
        )
        host_primary_pairs = {
            gid: pairs for gid, pairs in validated.items() if gid in host_primary_ids
        }
        arena_pairs = {
            gid: pairs
            for gid, pairs in validated.items()
            if gid not in host_primary_ids
        }
        if host_primary_pairs:
            self._copy_unified_host_blocks(storage, host_primary_pairs)
        if not arena_pairs:
            return
        waves = _copy_waves(
            arena_pairs,
            {group: self.plan.page_field_layout(group)[1] for group in arena_pairs},
        )
        groups: list[str] = []
        arrays: list[np.ndarray] = []
        for wave in waves:
            for group_id, pairs in wave.items():
                groups.append(group_id)
                arrays.append(pairs)
        if not self.storage_plan.monolithic:
            self._copy_block_byte_ranges(groups, arrays)
            return
        pairs, spans = self._upload_block_ids(arrays, columns=2)
        for group_id, start, ids in zip(groups, spans, arrays, strict=True):
            _, fields, max_field_bytes = self._zero_field_tables[group_id]
            copy_page_fields(
                self.buffer,
                pairs[start : start + ids.size].view(-1, 2),
                fields,
                max_field_bytes=max_field_bytes,
            )

    def _copy_block_byte_ranges(
        self, groups: list[str], waves: list[np.ndarray]
    ) -> None:
        """Copy blocks of a region-backed cache field by field, in wave order.

        A device region copies on the current stream. A Host region is pinned
        memory that GPU kernels write on that stream, so the stream drains
        once before the first host copy; the copies themselves are host
        memcpys that complete before the thread enqueues the next forward.
        Block copies are rare (a tail hit, an owner's move off a published
        block), so the per-field Python here is affordable.
        """
        drained = False
        for group_id, pairs in zip(groups, waves, strict=True):
            for source, destination in pairs.tolist():
                source_ranges = self.storage_plan.split_ranges(
                    self.block_byte_segments(group_id, [source])
                )
                destination_ranges = self.storage_plan.split_ranges(
                    self.block_byte_segments(group_id, [destination])
                )
                for region_id, region in self.regions.items():
                    ranges = zip(
                        source_ranges[region_id],
                        destination_ranges[region_id],
                        strict=True,
                    )
                    if (
                        region.device.type == "cpu"
                        and not drained
                        and source_ranges[region_id]
                    ):
                        with allow_host_sync(
                            "drain GPU writers before copying host-backed KV blocks"
                        ):
                            if torch.device(self.device).type == "cuda":
                                torch.cuda.current_stream(self.device).synchronize()
                            self.synchronize()
                        drained = True
                    for (src, size), (dst, _) in ranges:
                        region[dst : dst + size].copy_(region[src : src + size])

    def block_byte_segments(
        self, group_id: str, block_ids: list[int]
    ) -> list[tuple[int, int]]:
        return self.plan.block_byte_segments(group_id, block_ids)

    @property
    def supports_disaggregation(self) -> bool:
        """Whether the arena exposes complete inputs for cache transfer."""
        return all(spec.transfer_policy is not None for spec in self.cache_group_specs)

    def contract_binding(self) -> torch.Tensor:
        """Return the arena buffer the cache contract is bound to.

        Field dtypes are not returned: the plan carries them, and the PD
        contract reads them from there.
        """
        if not self.supports_disaggregation:
            raise RuntimeError(
                "cache arena has no transfer policy in its runtime contract"
            )
        return self.buffer

    def synchronize(self) -> None:
        """Wait for the arena's own copy streams (sparse KV offload).

        A sleep release calls this before the device regions are unmapped, so
        no prefetch or writeback still reads or writes them.
        """
        if self.offload is not None:
            self.offload.synchronize()

    def prepare_release(self) -> None:
        """Quiesce offload copy streams and drop transient per-step GPU refs."""
        if self.offload is not None:
            self.offload.prepare_release()

    def release_host_storage(self, *, synchronized: bool = False) -> None:
        """Unpin and return physical Host KV pages to the OS across sleep.

        Call only after GPU copy streams have drained and any PD transfer
        engine has deregistered the arena's memory regions. Virtual addresses
        stay reserved; :meth:`restore_host_storage` (called before wake or by
        :meth:`clear`) repopulates zeroed NUMA-local pages and re-pins them.
        """
        storage = self.unified_host_storage
        if storage is not None:
            if not synchronized:
                with allow_host_sync(
                    "drain GPU writers before releasing registered Host KV pages"
                ):
                    self.synchronize()
                    if torch.device(self.device).type == "cuda":
                        torch.cuda.synchronize(self.device)
            storage.release_physical_pages(synchronized=True)
            return
        if not self._registered_host_regions:
            return
        if not synchronized:
            with allow_host_sync(
                "drain GPU writers before releasing registered Host KV pages"
            ):
                self.synchronize()
                if torch.device(self.device).type == "cuda":
                    torch.cuda.synchronize(self.device)
        for backing in self._registered_host_regions.values():
            backing.release(synchronized=True)

    def restore_host_storage(self) -> set[str]:
        """Re-fault zeroed NUMA-local pages and re-pin released Host regions."""
        storage = self.unified_host_storage
        if storage is not None:
            restored = storage.restore_physical_pages()
            return {"unified_host_storage"} if restored else set()
        released = [
            (region_id, backing)
            for region_id, backing in self._registered_host_regions.items()
            if backing._released
        ]
        if not released:
            return set()
        return restore_registered_host_buffers(released, numa_node=self._host_numa_node)

    def release_probe_storage(self) -> None:
        """Discard a quiesced startup probe arena before allocating its replacement.

        The startup caller has synchronized the device and dropped the captured
        graphs. Cache views can still hold the arena until rebinding, so release
        the shared storage in place. The retired arena is only a source of
        geometry until the replacement binds; its fields must not be read or
        written.
        """
        if self.offload is not None:
            self.offload.release_probe_storage()
        if self._owns_unified_host_storage and self.unified_host_storage is not None:
            self.unified_host_storage.discard(synchronized=True)
        for region_id, buffer in self.regions.items():
            registered = self._registered_host_regions.get(region_id)
            if registered is not None:
                registered.discard()
            else:
                buffer.untyped_storage().resize_(0)
        # A pool keeps its freed segments until it is dropped; drop it so the
        # replacement arena can take its memory.
        self._device_pool = None

    @torch.no_grad()
    def clear(
        self,
        *,
        freshly_restored_host_regions: AbstractSet[str] = frozenset(),
    ) -> None:
        """Zero the arena after sleep/wake remaps its storage.

        Exactly one owner, so callers may fan this out over every compute
        view without double-clearing or needing a "views skip" rule. Any
        registered Host regions released across sleep are re-faulted as
        zeroed NUMA-local pages and re-pinned first; callers that already
        restored them via :meth:`restore_host_storage` without writing in
        between may pass those region ids in ``freshly_restored_host_regions``
        to skip redundant CPU zeroing. Remaining Host regions are zeroed in
        place, and the sparse offload's hot-pool tags and replacement state
        are reset with them.
        """
        storage = self.unified_host_storage
        restored_host = self.restore_host_storage() | set(freshly_restored_host_regions)
        has_unrestored_host = (
            storage is not None and "unified_host_storage" not in restored_host
        ) or any(
            buffer.device.type == "cpu" and region_id not in restored_host
            for region_id, buffer in self.regions.items()
        )
        if self.offload is not None or (
            has_unrestored_host and torch.device(self.device).type == "cuda"
        ):
            with allow_host_sync(
                "drain offload and GPU streams before clearing host-backed KV buffers"
            ):
                if self.offload is not None:
                    self.synchronize()
                if has_unrestored_host:
                    l2 = self._bound_host_cache_executor()
                    if l2 is not None:
                        for stream in (l2.write_stream, l2.load_stream):
                            if stream is not None:
                                stream.synchronize()
                    if torch.device(self.device).type == "cuda":
                        torch.cuda.current_stream(self.device).synchronize()
        if self.offload is not None:
            self.offload.clear()
        if storage is not None and "unified_host_storage" not in restored_host:
            storage.clear()
        for region_id, buffer in self.regions.items():
            if buffer.device.type == "cpu":
                if region_id not in restored_host:
                    buffer.zero_()
            else:
                zero_byte_ranges(buffer, [(0, buffer.nbytes)], device=self.device)
