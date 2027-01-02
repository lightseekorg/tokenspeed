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

"""Host mirrors and incremental updates for backend-owned decode tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import torch
from tokenspeed_kernel.ops.metadata.decode_tables import update_slot_block_tables
from tokenspeed_kernel.ops.metadata.state_decode import update_slot_state_tables

from tokenspeed.runtime.engine.scheduler_utils import SlotBlockTable
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    STATE_INPUT_SLOT,
    STATE_LIVE_SLOT,
    STATE_TABLE_SLOTS,
)


def paged_slot_capacity(
    specs, *, tokens_per_req: int, overlap_schedule_depth: int
) -> int:
    """Reserve the overlap horizon and align each int32 row to 64 bytes."""
    horizon = (max(int(overlap_schedule_depth), 0) + 1) * max(int(tokens_per_req), 1)
    blocks = max(
        -(-spec.max_num_pages // spec.ratio) + -(-horizon // spec.block_granularity)
        for spec in specs
    )
    return ((max(blocks, 1) + 15) // 16) * 16


class _Window(NamedTuple):
    values: np.ndarray
    columns: int
    spans: np.ndarray

    def matches(self, entry, spans) -> bool:
        if entry is None:
            return False
        values, columns = entry
        return (
            type(columns) is int
            and columns == self.columns
            and isinstance(values, np.ndarray)
            and isinstance(spans, np.ndarray)
            and values.dtype == spans.dtype == np.int32
            and np.array_equal(spans, self.spans)
            and np.array_equal(values, self.values)
        )


def _group_keys(mapping, group_ids):
    if all(gid in mapping for gid in group_ids):
        return mapping
    return {str(key): value for key, value in mapping.items()}


def _ids(values) -> tuple[int, ...]:
    # Scheduler vectors arrive as Python lists. Snapshot array-like inputs too.
    return tuple(values) if type(values) in (list, tuple) else tuple(map(int, values))


class _SlotTables:
    """Keep stable views of device storage allocated and exported by the backend."""

    def __init__(self, group_ids: Sequence[str], tables: torch.Tensor, pad: int):
        self.group_ids = tuple(group_ids)
        self.views = tuple(tables.unbind(0))
        self._result = MappingProxyType(
            {
                gid: SlotBlockTable(view, None, None, tables.shape[2])
                for gid, view in zip(self.group_ids, self.views, strict=True)
            }
        )
        self._host = np.full(tables.shape, pad, dtype=np.int32)
        self._admissions = np.full(tables.shape[:2], -1, dtype=np.int64)
        self._last_batch: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._snapshot: dict[str, _Window] = {}

    def reset(self) -> None:
        """Invalidate admissions while retaining bounds for stale-tail clearing."""
        self._last_batch = None
        self._admissions.fill(-1)

    def invalidate_slot(self, slot: int) -> None:
        """Force the next update to upload this restored slot."""
        self._last_batch = None
        if 0 <= slot < self._admissions.shape[1]:
            # Retain the old bounds to clear any stale tail after restoration.
            self._admissions[:, slot] = -1

    def _valid_columns(self, columns: int) -> bool:
        raise NotImplementedError

    def _apply(self, tables, slots, admissions, groups) -> None:
        raise NotImplementedError

    def update(
        self, tables: torch.Tensor, forward_op, admission_ids: Sequence[int] | None
    ) -> tuple[Mapping[str, SlotBlockTable], Mapping[str, np.ndarray] | None]:
        """Return eligible tables and, on a cache miss, the scheduler spans."""
        if admission_ids is None:
            return {}, None
        slots = _ids(forward_op.request_pool_indices)
        bs = len(slots)
        if not bs or len(admission_ids) != bs:
            return {}, None
        admissions = _ids(admission_ids)
        batch = (slots, admissions)
        windows = forward_op.block_table_windows()
        spans = forward_op.block_table_spans()
        if batch == self._last_batch and all(
            saved.matches(windows.get(gid), spans.get(gid))
            for gid, saved in self._snapshot.items()
        ):
            return self._result, None

        if min(slots) < 0 or max(slots) >= self._host.shape[1] or len(set(slots)) != bs:
            return {}, None
        windows = _group_keys(windows, self.group_ids)
        spans = _group_keys(spans, self.group_ids)
        groups = {}
        for g, gid in enumerate(self.group_ids):
            entry = windows.get(gid)
            if entry is None:
                continue
            values, columns = entry
            bounds = spans.get(gid)
            if (
                type(columns) is not int
                or not self._valid_columns(columns)
                or not isinstance(values, np.ndarray)
                or values.dtype != np.int32
                or values.ndim != 2
                or values.shape[0] != bs
                or values.shape[1] > columns
                or not isinstance(bounds, np.ndarray)
                or bounds.dtype != np.int32
                or bounds.shape != (bs, 2)
            ):
                continue
            rows = bounds.tolist()
            if all(
                0 <= lo <= hi <= columns and hi - lo <= values.shape[1]
                for lo, hi in rows
            ):
                groups[g] = (values, rows)

        self._last_batch = None
        self._apply(tables, slots, admissions, groups)
        if len(groups) != len(self.group_ids):
            # Missing groups still need dense staging by the caller.
            return {
                self.group_ids[g]: self._result[self.group_ids[g]] for g in groups
            }, spans

        # The scheduler can reuse its arrays. Own the snapshot, including [B, 0]
        # windows, which cannot be cast to byte views via memoryview.cast.
        self._snapshot = {
            gid: _Window(windows[gid][0].copy(), windows[gid][1], spans[gid].copy())
            for gid in self.group_ids
        }
        self._last_batch = batch
        return self._result, spans


class PagedSlotTables(_SlotTables):
    """Clear dropped columns and upload one changed interval per live row."""

    def __init__(self, group_ids: Sequence[str], tables: torch.Tensor):
        super().__init__(group_ids, tables, 0)
        self._bounds = np.zeros((*tables.shape[:2], 2), dtype=np.int32)

    def _valid_columns(self, columns: int) -> bool:
        return 0 < columns <= self._host.shape[2]

    def _apply(self, tables, slots, admissions, groups) -> None:
        runs = []
        segments = []
        count = 0
        for g, (values, rows) in groups.items():
            for row, (lo, hi) in enumerate(rows):
                slot = slots[row]
                host = self._host[g, slot]
                left, right = self._bounds[g, slot].tolist()
                self._bounds[g, slot] = lo, hi
                same = self._admissions[g, slot] == admissions[row]
                self._admissions[g, slot] = admissions[row]
                # A negative source offset denotes a zero-fill run.
                dropped = (
                    ((left, right),)
                    if lo == hi
                    else ((left, min(right, lo)), (max(left, hi), right))
                )
                for start, end in dropped:
                    if start < end:
                        runs.append((g, slot, start, end - start, -1))
                        host[start:end] = 0
                if lo == hi:
                    continue
                first = max(hi - values.shape[1], 0)
                live = values[row, lo - first : hi - first]
                if same:
                    changed = np.flatnonzero(live != host[lo:hi])
                    if not changed.size:
                        continue
                    start, end = int(changed[0]), int(changed[-1]) + 1
                    lo += start
                    live = live[start:end]
                runs.append((g, slot, lo, len(live), count))
                segments.append(live)
                host[lo : lo + len(live)] = live
                count += len(live)

        if runs:
            # Pack descriptors and values into a single asynchronous upload.
            offset = 5 * len(runs)
            staged = torch.empty(
                offset + count,
                device="cpu",
                dtype=torch.int32,
                pin_memory=tables.is_cuda,
            )
            data = staged.numpy()
            data[:offset].reshape(-1, 5)[:] = runs
            if segments:
                np.concatenate(segments, out=data[offset:])
            uploaded = (
                staged.to(tables.device, non_blocking=True)
                if tables.is_cuda
                else staged
            )
            update_slot_block_tables(
                tables, uploaded[:offset].view(-1, 5), uploaded[offset:]
            )


def _state_id(row, column, lo, hi):
    # Evicted prefix entries read as zero, unallocated suffix entries as -1.
    if column < lo:
        return 0
    if column >= hi:
        return -1
    return int(row[column - max(hi - len(row), 0)])


class StateSlotTables(_SlotTables):
    """Update the input and live state IDs together for each changed slot."""

    def _valid_columns(self, columns: int) -> bool:
        return columns >= STATE_TABLE_SLOTS

    def _apply(self, tables, slots, admissions, groups) -> None:
        updates = []
        for g, (values, rows) in groups.items():
            for row, (lo, hi) in enumerate(rows):
                slot = slots[row]
                ids = values[row]
                input_id = _state_id(ids, STATE_INPUT_SLOT, lo, hi)
                live_id = _state_id(ids, STATE_LIVE_SLOT, lo, hi)
                host = self._host[g, slot]
                if (
                    self._admissions[g, slot] != admissions[row]
                    or host[STATE_INPUT_SLOT] != input_id
                    or host[STATE_LIVE_SLOT] != live_id
                ):
                    updates.append((g, slot, input_id, live_id))
                    host[STATE_INPUT_SLOT] = input_id
                    host[STATE_LIVE_SLOT] = live_id
                    self._admissions[g, slot] = admissions[row]
        if updates:
            staged = torch.empty(
                (len(updates), 4),
                device="cpu",
                dtype=torch.int32,
                pin_memory=tables.is_cuda,
            )
            staged.numpy()[:] = updates
            uploaded = (
                staged.to(tables.device, non_blocking=True)
                if tables.is_cuda
                else staged
            )
            update_slot_state_tables(tables, uploaded)
