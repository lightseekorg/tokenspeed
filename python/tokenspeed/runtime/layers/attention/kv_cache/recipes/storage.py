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

"""Physical cache regions and workspace, bound from the logical memory plan.

All capacities are bytes of actual regions, including null parents. Host
placement describes authoritative storage and never creates an L2 owner.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import lcm, prod
from typing import TYPE_CHECKING, Literal

from tokenspeed.runtime.cache.host_allocation import registered_host_bytes
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
    KVOffloadConfig,
    KVOffloadPolicy,
    metadata_element_size,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheLayout,
    CacheMemoryPlan,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class StorageRegion:
    region_id: str
    placement: Literal["device", "host"]
    logical_offset: int
    size_bytes: int


@dataclass(frozen=True)
class FieldStorageBinding:
    field_id: str
    region_id: str
    offset_bytes: int


@dataclass(frozen=True)
class OffloadFieldWorkspace:
    field_id: str
    row_shape: tuple[int, ...]
    dtype: str
    row_bytes: int
    device_rows: int
    metadata: tuple[tuple[str, int], ...]
    temporary_bytes: int

    @property
    def persistent_bytes(self) -> int:
        return self.device_rows * self.row_bytes + sum(
            n * metadata_element_size(name) for name, n in self.metadata
        )


@dataclass(frozen=True)
class CacheStoragePlan:
    """One physical build result shared by allocation, budgets and consumers."""

    regions: tuple[StorageRegion, ...]
    fields: tuple[FieldStorageBinding, ...]
    workspaces: tuple[OffloadFieldWorkspace, ...]
    offload: KVOffloadConfig | None

    @property
    def device_history_bytes(self) -> int:
        return sum(r.size_bytes for r in self.regions if r.placement == "device")

    @property
    def host_bytes(self) -> int:
        return sum(r.size_bytes for r in self.regions if r.placement == "host")

    @property
    def register_host(self) -> bool:
        if self.offload is None:
            return False
        host_sizes = tuple(r.size_bytes for r in self.regions if r.placement == "host")
        budget = self.offload.host_budget_bytes
        registered_bytes = sum(registered_host_bytes(size) for size in host_sizes)
        if self.offload.independent_group_ids or self.offload.require_registered_host:
            if registered_bytes > budget:
                raise ValueError(
                    "OS-page-aligned host allocation exceeds configured budget"
                )
            return True
        # Coupled capacity is based on logical bytes. Keep the cached allocator
        # when OS-page rounding would put explicit registration over budget.
        return (
            registered_bytes
            <= budget
            < sum(1 << (size - 1).bit_length() for size in host_sizes)
        )

    @property
    def persistent_workspace_bytes(self) -> int:
        return sum(w.persistent_bytes for w in self.workspaces)

    @property
    def temporary_workspace_bytes(self) -> int:
        # Selection producers can prefetch another field concurrently.
        # Reserving every field's peak also bounds graph-private workspaces.
        return sum(w.temporary_bytes for w in self.workspaces)

    @property
    def fixed_device_bytes(self) -> int:
        return self.persistent_workspace_bytes + self.temporary_workspace_bytes

    @property
    def device_budget_bytes(self) -> int:
        return self.device_history_bytes + self.fixed_device_bytes

    @property
    def monolithic(self) -> bool:
        return len(self.regions) == 1 and self.regions[0].region_id == "arena"

    def split_ranges(
        self, ranges: list[tuple[int, int]]
    ) -> dict[str, list[tuple[int, int]]]:
        """Translate plan byte ranges into region-relative ranges."""
        result = {r.region_id: [] for r in self.regions}
        for offset, size in ranges:
            covered = 0
            for region in self.regions:
                start = max(offset, region.logical_offset)
                end = min(offset + size, region.logical_offset + region.size_bytes)
                if start < end:
                    result[region.region_id].append(
                        (start - region.logical_offset, end - start)
                    )
                    covered += end - start
            if covered != size:
                raise ValueError("cache byte range is outside the physical binding")
        return result


def independent_offload_page_counts(
    layout: CacheLayout, offload: KVOffloadPolicy
) -> dict[str, int]:
    """Spend the host budget on contiguous physical pages, including page zero."""
    if not offload.independent_group_ids:
        return {}
    if len(offload.independent_group_ids) != 1:
        raise ValueError("independent offload currently budgets one group")
    (group_id,) = offload.independent_group_ids
    selected = set(offload.field_ids)
    members = tuple(f for f in layout.fields if f.group_id == group_id)
    if not members or {f.field_id for f in members} != selected:
        raise ValueError("independent offload must contain one entire host-only group")
    # Each field has a private registration rounded to OS pages. Find the
    # largest physical page count whose mappings fit, including the null page,
    # while keeping scheduler total_pages within signed int32.
    low, high = (
        0,
        min(
            offload.host_budget_bytes // sum(f.payload_bytes for f in members),
            (1 << 31) - 1,
        ),
    )
    while low < high:
        pages = (low + high + 1) // 2
        pinned = sum(registered_host_bytes(pages * f.payload_bytes) for f in members)
        if pinned <= offload.host_budget_bytes:
            low = pages
        else:
            high = pages - 1
    page_count = low
    if page_count < 2:
        raise ValueError("host budget must cover the null page and a live page")
    return {group_id: page_count}


def compute_offload_capacity(
    layout: CacheLayout,
    group_specs: tuple[CacheGroupSpec, ...],
    *,
    offload: KVOffloadConfig,
    device_budget_bytes: int,
    max_lcm_blocks: int,
    probe_lcm_blocks: int | None,
    device: torch.device | str | None = None,
    independent_group_page_counts: Mapping[str, int] | None = None,
) -> tuple[int, KVOffloadConfig]:
    """Compute history capacity after reserving every configured hot partition.

    Request-slot ownership grants a complete hot partition, including during
    PD landing. Insufficient memory is a startup error, never a lower implicit
    concurrency limit. Probe and final rebind use the same fixed hot geometry.
    Supply independent page counts if the caller has already budgeted them.

    Returns the history LCM block count (excluding the null parent) and the
    offload configuration with page-aligned device rows. No buffers are allocated.
    """
    if independent_group_page_counts is None:
        independent_group_page_counts = independent_offload_page_counts(layout, offload)
    unit_plan = layout.bind(
        1, independent_group_page_counts=independent_group_page_counts
    )
    unit = plan_cache_storage(unit_plan, group_specs, offload=offload, device=device)
    specs = {s.group_id: s for s in group_specs}
    alignment = lcm(
        *(
            specs[f.group_id].rows_per_page
            for f in layout.fields
            if f.field_id in offload.field_ids
        )
    )
    row_bytes = sum(w.row_bytes for w in unit.workspaces)
    overhead = unit.temporary_workspace_bytes + sum(
        sum(n * metadata_element_size(name) for name, n in w.metadata)
        for w in unit.workspaces
    )
    device_parent = unit.device_history_bytes // 2
    host_parent = 0 if independent_group_page_counts else unit.host_bytes // 2
    rows = ((offload.minimum_device_rows + alignment - 1) // alignment) * alignment
    if rows > 2**63:
        raise ValueError("KV offload fixed hot row IDs must fit int64")
    history_budget = device_budget_bytes - overhead - rows * row_bytes
    if probe_lcm_blocks is None:
        if history_budget < 0:
            raise ValueError("configured fixed hot pool exceeds cache budget")
        limits = [max_lcm_blocks]
        if host_parent:
            max_host_parents = offload.host_budget_bytes // host_parent - 1
            if offload.require_registered_host:
                host_region_parents = tuple(
                    r.size_bytes // 2 for r in unit.regions if r.placement == "host"
                )
                while max_host_parents >= 1 and (
                    sum(
                        registered_host_bytes((max_host_parents + 1) * region_parent)
                        for region_parent in host_region_parents
                    )
                    > offload.host_budget_bytes
                ):
                    max_host_parents -= 1
            limits.append(max_host_parents)
        if device_parent:
            limits.append(history_budget // device_parent - 1)
        if not device_parent and not host_parent and independent_group_page_counts:
            limits.append(
                min(pages - 1 for pages in independent_group_page_counts.values())
            )
        parents = min(limits)
    else:
        # A zero budget is the existing geometry-only profiling contract.
        parents = probe_lcm_blocks
        if not device_parent and not host_parent and independent_group_page_counts:
            parents = min(
                parents,
                min(pages - 1 for pages in independent_group_page_counts.values()),
            )
        if device_budget_bytes > 0 and history_budget < (parents + 1) * device_parent:
            raise ValueError(
                "fixed hot pool leaves insufficient probe history capacity"
            )
    if parents < 1:
        raise ValueError("fixed hot pool leaves insufficient history capacity")
    return parents, replace(offload, device_rows=rows)


def plan_cache_storage(
    plan: CacheMemoryPlan,
    group_specs: tuple[CacheGroupSpec, ...],
    *,
    offload: KVOffloadConfig | None,
    device: torch.device | str | None = None,
) -> CacheStoragePlan:
    """Bind placements and exact persistent allocations; validate row geometry."""
    independent = {group.group_id for group in plan.groups if group.independent}
    if independent != (set(offload.independent_group_ids) if offload else set()):
        raise ValueError("independent cache groups must match the host offload policy")
    if offload is None:
        return CacheStoragePlan(
            (StorageRegion("arena", "device", 0, plan.arena_bytes),),
            tuple(
                FieldStorageBinding(
                    f.field_id, "arena", plan.field_page_byte_offset(f.field_id, 0)
                )
                for f in plan.fields
            ),
            (),
            None,
        )
    selected = frozenset(offload.field_ids)
    fields = {f.field_id: f for f in plan.fields}
    if not selected <= fields.keys():
        raise ValueError("offload policy names an absent cache field")
    if any(
        f.group_id in independent and f.field_id not in selected
        for f in fields.values()
    ):
        raise ValueError("independent cache groups must be entirely host offloaded")
    specs = {s.group_id: s for s in group_specs}
    for producer, consumer in offload.selection_consumers:
        if producer not in fields or consumer not in fields:
            raise ValueError("selection dependency names an absent cache field")
        if fields[producer].group_id != fields[consumer].group_id:
            raise ValueError("shared selections must use the same history group")
    regions, bindings, workspaces = [], [], []
    for plane in plan.planes:
        members = [f for f in plan.fields if f.plane_id == plane.plane_id]
        host = any(f.field_id in selected for f in members)
        if host and (
            len(members) != 1
            or members[0].page_stride_bytes != members[0].payload_bytes
        ):
            raise ValueError("offloaded fields require contiguous independent planes")
        regions.append(
            StorageRegion(
                plane.plane_id,
                "host" if host else "device",
                plane.arena_offset_bytes,
                plane.size_bytes(plan.num_lcm_blocks),
            )
        )
        for f in members:
            bindings.append(
                FieldStorageBinding(
                    f.field_id,
                    plane.plane_id,
                    plan.field_page_byte_offset(f.field_id, 0)
                    - plane.arena_offset_bytes,
                )
            )
            if not host:
                continue
            spec = specs[f.group_id]
            if (
                spec.attn_kind != "full_history"
                or spec.entry_stride_tokens != 1
                or spec.shard_count != 1
                or f.shape[0] != spec.rows_per_page
            ):
                raise ValueError(
                    "sparse residency requires unsharded full-history token rows"
                )
            row_shape = f.shape[1:]
            workspaces.append(
                OffloadFieldWorkspace(
                    f.field_id,
                    row_shape,
                    f.dtype,
                    prod(row_shape) * f.element_size,
                    (
                        (offload.device_rows + spec.rows_per_page - 1)
                        // spec.rows_per_page
                    )
                    * spec.rows_per_page,
                    tuple(offload.metadata_counts(device=device).items()),
                    offload.temporary_bytes(),
                )
            )
            if plan.group(f.group_id).page_count * spec.rows_per_page > 2**63:
                raise ValueError("KV offload history row IDs must fit int64")
    result = CacheStoragePlan(
        tuple(regions), tuple(bindings), tuple(workspaces), offload
    )
    if result.host_bytes > offload.host_budget_bytes:
        raise ValueError("offload host allocation exceeds configured budget")
    return result
