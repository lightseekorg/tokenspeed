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

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch

from tokenspeed.runtime.engine.scheduler_utils import (
    CompactWindowTable,
    SlotBlockTable,
    packed_block_tables_from_forward_op,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    CacheRuntimeContract,
    require_positive_int,
)

if TYPE_CHECKING:
    import numpy as np

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )


class BatchBlockTables(Mapping[str, torch.Tensor]):
    """One forward's table views, spans, compact windows, and slot tables."""

    def __init__(
        self,
        tables: Mapping[str, torch.Tensor],
        spans: Mapping[str, np.ndarray],
        compact_windows: Mapping[str, CompactWindowTable] | None = None,
        slot_tables: Mapping[str, SlotBlockTable] | None = None,
    ) -> None:
        self._tables = tables
        self.spans = spans
        self.compact_windows: Mapping[str, CompactWindowTable] = (
            MappingProxyType({}) if compact_windows is None else compact_windows
        )
        self.slot_tables: Mapping[str, SlotBlockTable] = (
            MappingProxyType({}) if slot_tables is None else slot_tables
        )

    def __getitem__(self, group_id: str) -> torch.Tensor:
        return self._tables[group_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tables)

    def __len__(self) -> int:
        return len(self._tables)


def build_managed_cache_metadata(
    forward_op: Any,
    *,
    memory_saver_adapter: TorchMemorySaverAdapter,
    device: torch.device | str,
    contract: CacheRuntimeContract,
    num_requests: int,
    validate_page_ids: bool,
    host_tables: bool,
    compact_group_ids: frozenset[str],
    slot_tables: Mapping[str, SlotBlockTable] | None = None,
) -> CacheBatchMetadata:
    """Build forward tables in the pool that preserves them across weights sleep."""
    with memory_saver_adapter.named_region("attention_state"):
        return CacheBatchMetadata.from_forward_op(
            forward_op,
            device=device,
            contract=contract,
            num_requests=num_requests,
            validate_page_ids=validate_page_ids,
            host_tables=host_tables,
            compact_group_ids=compact_group_ids,
            slot_tables=slot_tables,
        )


@dataclass(frozen=True, init=False)
class CacheBatchMetadata:
    """Factory-only views tied to one scheduler forward operation.

    Attributes:
        group_ids: Cache group IDs in runtime-contract order.
    """

    group_ids: tuple[str, ...]
    _group_tables: Mapping[str, torch.Tensor] = field(repr=False, compare=False)
    # None unless the factory was asked for host tables.
    _group_tables_cpu: Mapping[str, torch.Tensor] | None = field(
        repr=False, compare=False
    )
    _forward_op: Any = field(repr=False, compare=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("CacheBatchMetadata is factory-only; use from_forward_op()")

    @classmethod
    def from_forward_op(
        cls,
        forward_op: Any,
        *,
        device: torch.device | str,
        contract: CacheRuntimeContract,
        num_requests: int,
        validate_page_ids: bool,
        host_tables: bool,
        compact_group_ids: frozenset[str] = frozenset(),
        slot_tables: Mapping[str, SlotBlockTable] | None = None,
    ) -> CacheBatchMetadata:
        """Validate tables against the contract, pack once, and keep provenance.

        The group set, dtype, shape and row count are always checked. With
        ``validate_page_ids`` every page ID is also scanned against its
        group's virtual block count: tables built outside the scheduler
        (prefill-graph capture) always ask for it, scheduler-built ones under
        ``TOKENSPEED_VALIDATE_PAGE_IDS``. ``host_tables`` also keeps a host
        copy for ``tables_cpu``: a forward with extends plans from it, a pure
        decode never reads it. ``compact_group_ids`` names groups whose decode
        consumers update persistent tables directly from compact scheduler
        windows instead of expanding them into dense tables. ``slot_tables``
        provides already-updated slot-indexed tables skipped by the dense
        upload.
        """
        if forward_op is None:
            raise ValueError("forward_op must not be None")
        require_positive_int("num_reqs", num_requests)
        group_ids = tuple(spec.group_id for spec in contract.group_specs)
        counts = contract.virtual_block_counts
        max_page_ids = {
            group_id: require_positive_int(
                f"max page ID for {group_id!r}",
                counts[group_id] - 1,
            )
            for group_id in group_ids
        }
        if (
            not group_ids
            or any(
                not isinstance(group_id, str) or not group_id for group_id in group_ids
            )
            or len(group_ids) != len(set(group_ids))
        ):
            raise ValueError(
                "runtime contract must provide ordered nonempty unique group IDs"
            )
        skip_group_ids = frozenset(slot_tables) if slot_tables else frozenset()
        tables = packed_block_tables_from_forward_op(
            forward_op,
            device,
            host_tables=host_tables,
            num_reqs=num_requests,
            # State groups pack last and end to end, so their rows pad in one launch.
            expected_group_ids=tuple(
                spec.group_id
                for spec in sorted(
                    contract.group_specs, key=lambda spec: spec.attn_kind == "state"
                )
            ),
            # The packer scans every page ID against bounds it is given.
            max_page_ids=max_page_ids if validate_page_ids else None,
            compact_group_ids=compact_group_ids,
            skip_group_ids=skip_group_ids,
        )
        return cls._from_validated_tables(
            group_ids=group_ids,
            group_tables={
                group_id: tables.tables[group_id]
                for group_id in group_ids
                if group_id in tables.tables
            },
            group_tables_cpu=(
                {group_id: tables.tables_cpu[group_id] for group_id in group_ids}
                if host_tables
                else None
            ),
            group_table_spans={
                group_id: tables.spans[group_id] for group_id in group_ids
            },
            compact_windows={
                group_id: tables.compact_windows[group_id]
                for group_id in group_ids
                if group_id in tables.compact_windows
            },
            slot_tables={
                group_id: slot_tables[group_id]
                for group_id in group_ids
                if slot_tables and group_id in slot_tables
            },
            num_requests=num_requests,
            forward_op=forward_op,
        )

    @classmethod
    def _from_validated_tables(
        cls,
        *,
        group_ids: tuple[str, ...],
        group_tables: Mapping[str, torch.Tensor],
        group_tables_cpu: Mapping[str, torch.Tensor] | None,
        group_table_spans: Mapping[str, np.ndarray],
        compact_windows: Mapping[str, CompactWindowTable],
        slot_tables: Mapping[str, SlotBlockTable] = MappingProxyType({}),
        num_requests: int,
        forward_op: Any,
    ) -> CacheBatchMetadata:
        if (compact_windows or slot_tables) and group_tables_cpu is not None:
            raise ValueError(
                "compact_windows/slot_tables cannot be combined with host tables"
            )
        if (
            (set(group_tables) & set(compact_windows))
            or (set(group_tables) & set(slot_tables))
            or (set(compact_windows) & set(slot_tables))
        ):
            raise ValueError("cache group cannot belong to multiple table forms")
        expected_dense = tuple(
            gid
            for gid in group_ids
            if gid not in compact_windows and gid not in slot_tables
        )
        expected_compact = tuple(gid for gid in group_ids if gid in compact_windows)
        expected_slot = tuple(gid for gid in group_ids if gid in slot_tables)
        if (
            tuple(group_tables) != expected_dense
            or tuple(compact_windows) != expected_compact
            or tuple(slot_tables) != expected_slot
        ):
            raise ValueError(
                "cache group table mapping must exactly match contract order"
            )
        if group_tables_cpu is not None and tuple(group_tables_cpu) != group_ids:
            raise ValueError(
                "cache group table mapping must exactly match contract order"
            )
        table_device: torch.device | None = None
        ordered = dict(group_tables)
        for group_id, table in ordered.items():
            if not isinstance(table, torch.Tensor):
                raise ValueError(f"cache group {group_id!r} must be a tensor")
            if table.dtype != torch.int32:
                raise ValueError(f"cache group {group_id!r} must use int32")
            if table.ndim != 2 or table.shape[0] != num_requests:
                raise ValueError(f"cache group {group_id!r} has invalid shape")
            if table.shape[1] == 0:
                raise ValueError(f"cache group {group_id!r} has zero width")
            if table.device.type not in ("cpu", "cuda", "npu"):
                raise ValueError(
                    f"cache group {group_id!r} must be on CPU, CUDA, or NPU"
                )
            if table_device is None:
                table_device = table.device
            elif table.device != table_device:
                raise ValueError("cache group tables must use one CPU/CUDA/NPU device")
        nonempty = [table for table in ordered.values() if table.numel()]
        if nonempty:
            pointers = {table.untyped_storage().data_ptr() for table in nonempty}
            if len(pointers) != 1:
                raise ValueError("cache group tables must share packed storage")

        ordered_compact = dict(compact_windows)
        for group_id, cw in ordered_compact.items():
            if not isinstance(cw, CompactWindowTable):
                raise ValueError(
                    f"compact group {group_id!r} must be a CompactWindowTable"
                )
            if cw.windows.dtype != torch.int32 or cw.first_cols.dtype != torch.int32:
                raise ValueError(f"compact group {group_id!r} must use int32")
            if (
                cw.windows.ndim != 2
                or cw.windows.shape[0] != num_requests
                or cw.first_cols.shape != (num_requests,)
            ):
                raise ValueError(f"compact group {group_id!r} has invalid shape")
            if cw.columns <= 0 or cw.windows.shape[1] > cw.columns:
                raise ValueError(f"compact group {group_id!r} has invalid width")
            if cw.windows.device.type not in ("cpu", "cuda", "npu"):
                raise ValueError(
                    f"compact group {group_id!r} must be on CPU, CUDA, or NPU"
                )
            if cw.first_cols.device != cw.windows.device:
                raise ValueError("cache group tables must use one CPU/CUDA/NPU device")
            if table_device is None:
                table_device = cw.windows.device
            elif cw.windows.device != table_device:
                raise ValueError("cache group tables must use one CPU/CUDA/NPU device")

        for group_id, table in (group_tables_cpu or {}).items():
            if not isinstance(table, torch.Tensor) or table.device.type != "cpu":
                raise ValueError(
                    f"CPU table for cache group {group_id!r} must be on the CPU"
                )
            if tuple(table.shape) != tuple(ordered[group_id].shape):
                raise ValueError(f"CPU and device tables for {group_id!r} disagree")

        ordered_slot = dict(slot_tables)
        for group_id, st in ordered_slot.items():
            if not isinstance(st, SlotBlockTable):
                raise ValueError(f"slot group {group_id!r} must be a SlotBlockTable")
            if st.slot_table.dtype != torch.int32:
                raise ValueError(f"slot group {group_id!r} must use int32")
            if st.slot_table.ndim != 2:
                raise ValueError(f"slot group {group_id!r} has invalid shape")
            if st.slot_table.device.type not in ("cpu", "cuda", "npu"):
                raise ValueError(
                    f"slot group {group_id!r} must be on CPU, CUDA, or NPU"
                )
            if st.columns <= 0 or st.columns > st.slot_table.shape[1]:
                raise ValueError(f"slot group {group_id!r} has invalid width")
            if st.row_slots is not None:
                if st.row_slots.dtype not in (torch.int32, torch.int64):
                    raise ValueError(
                        f"slot group {group_id!r} row_slots must use int32 or int64"
                    )
                if st.row_slots.shape != (num_requests,):
                    raise ValueError(f"slot group {group_id!r} has invalid shape")
                if st.row_slots.device != st.slot_table.device:
                    raise ValueError(
                        "cache group tables must use one CPU/CUDA/NPU device"
                    )
            if st.row_pages is not None:
                if st.row_pages.dtype != torch.int32:
                    raise ValueError(f"slot group {group_id!r} must use int32")
                if st.row_pages.shape != (num_requests,):
                    raise ValueError(f"slot group {group_id!r} has invalid shape")
                if st.row_pages.device != st.slot_table.device:
                    raise ValueError(
                        "cache group tables must use one CPU/CUDA/NPU device"
                    )
            if table_device is None:
                table_device = st.slot_table.device
            elif st.slot_table.device != table_device:
                raise ValueError("cache group tables must use one CPU/CUDA/NPU device")

        metadata = object.__new__(cls)
        object.__setattr__(metadata, "group_ids", group_ids)
        object.__setattr__(
            metadata,
            "_group_tables",
            BatchBlockTables(
                MappingProxyType(ordered),
                MappingProxyType(dict(group_table_spans)),
                MappingProxyType(ordered_compact),
                MappingProxyType(ordered_slot),
            ),
        )
        object.__setattr__(
            metadata,
            "_group_tables_cpu",
            (
                None
                if group_tables_cpu is None
                else MappingProxyType(dict(group_tables_cpu))
            ),
        )
        # A strong reference makes Python/nanobind object identity safe against
        # id reuse until all metadata views become unreachable.
        object.__setattr__(metadata, "_forward_op", forward_op)
        return metadata

    @classmethod
    def validated_slot_block_tables(
        cls,
        *,
        group_ids: tuple[str, ...],
        slot_tables: Mapping[str, SlotBlockTable],
        num_requests: int,
    ) -> BatchBlockTables:
        """Validate an all-slot-table decode mapping without re-exporting host tables."""
        require_positive_int("num_reqs", num_requests)
        ordered_slot: dict[str, SlotBlockTable] = {}
        table_device: torch.device | None = None
        for group_id in group_ids:
            st = slot_tables.get(group_id)
            if not isinstance(st, SlotBlockTable):
                raise ValueError(f"slot group {group_id!r} must be a SlotBlockTable")
            if st.slot_table.dtype != torch.int32:
                raise ValueError(f"slot group {group_id!r} must use int32")
            if st.slot_table.ndim != 2:
                raise ValueError(f"slot group {group_id!r} has invalid shape")
            if st.slot_table.device.type not in ("cpu", "cuda", "npu"):
                raise ValueError(
                    f"slot group {group_id!r} must be on CPU, CUDA, or NPU"
                )
            if st.columns <= 0 or st.columns > st.slot_table.shape[1]:
                raise ValueError(f"slot group {group_id!r} has invalid width")
            if st.row_slots is not None:
                if st.row_slots.dtype not in (torch.int32, torch.int64):
                    raise ValueError(
                        f"slot group {group_id!r} row_slots must use int32 or int64"
                    )
                if st.row_slots.shape != (num_requests,):
                    raise ValueError(f"slot group {group_id!r} has invalid shape")
                if st.row_slots.device != st.slot_table.device:
                    raise ValueError(
                        "cache group tables must use one CPU/CUDA/NPU device"
                    )
            if st.row_pages is not None:
                if st.row_pages.dtype != torch.int32:
                    raise ValueError(f"slot group {group_id!r} must use int32")
                if st.row_pages.shape != (num_requests,):
                    raise ValueError(f"slot group {group_id!r} has invalid shape")
                if st.row_pages.device != st.slot_table.device:
                    raise ValueError(
                        "cache group tables must use one CPU/CUDA/NPU device"
                    )
            if table_device is None:
                table_device = st.slot_table.device
            elif st.slot_table.device != table_device:
                raise ValueError("cache group tables must use one CPU/CUDA/NPU device")
            ordered_slot[group_id] = st
        if len(ordered_slot) != len(slot_tables):
            raise ValueError(
                "cache group table mapping must exactly match contract order"
            )
        empty = MappingProxyType({})
        return BatchBlockTables(empty, empty, empty, MappingProxyType(ordered_slot))

    def _validate_active_forward_op(self, active_forward_op: Any) -> None:
        if active_forward_op is not self._forward_op:
            raise RuntimeError(
                "stale cache metadata does not match the active forward operation"
            )

    def tables(self, *, active_forward_op: Any) -> Mapping[str, torch.Tensor]:
        """Return every group's table view, in a read-only mapping, after
        freshness validation. The views are this step's own upload, with the
        state groups' tables end to end at its tail: the executor pads
        stopped requests' state rows in them in place."""
        self._validate_active_forward_op(active_forward_op)
        return self._group_tables

    def tables_cpu(self, *, active_forward_op: Any) -> Mapping[str, torch.Tensor]:
        """The same tables as CPU views of one host copy (pinned for a device)."""
        self._validate_active_forward_op(active_forward_op)
        if self._group_tables_cpu is None:
            raise RuntimeError("this batch's metadata was built without host tables")
        return self._group_tables_cpu
