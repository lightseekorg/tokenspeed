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

"""The cache-group router: the one place scheduler blocks become kernel pages.

``CacheGroupRouter`` is the runner-facing attention backend for every model
whose attention is paged KV. It holds one ``PagedAttentionBackend`` leaf per
attention (history) cache group and is the only object between the
scheduler bridge and the kernels that expands raw group tables:

* it learns each group's block granularity from the pool's published specs
  (``CacheGroupGeometry``) and each leaf's kernel page size, and expands the
  bridge's raw per-group block tables into kernel page tables — the single
  logical -> physical mapping point cache-concepts.md Principle 5 asks for;
* it derives every KV write location (extend spans, the decode / verify
  window, and the draft steps the drafters publish) from those same tables,
  so slot math has exactly one home;
* it dispatches a layer's forward to the leaf of ``layer.group_id`` with
  that group's write locations.

Leaves see ``page_table`` / ``seq_lens`` / ``out_cache_loc``. Indexers consume
resolved ``group_view`` results for cross-group indexing. Their verification
state is registered at startup on the outermost backend and committed through
its side-state hook, independently of these leaves. A single-group model is a
router with one leaf; there is no single-table special case.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.kvcache.triton import compact_window_rows
from tokenspeed_kernel.ops.metadata.decode_tables import update_slot_block_tables

from tokenspeed.runtime.engine.scheduler_utils import SlotBlockTable
from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    PrefillRequestLayout,
    reject_bounded_replay,
)
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
    learn_cache_group_geometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
    GROUP_WRITE_SLOT_DTYPE,
    GroupTableSpec,
    GroupTableStacks,
)
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.paged.offload_adapter import (
        KVOffloadAdapter,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
        TreeVerifyInputs,
    )
    from tokenspeed.runtime.layers.attention.dcp.cache import (
        HistoryGatherWorkspace,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

_PREWRITTEN = "paged attention KV is written by the prologue before core attention"


@dataclass(frozen=True)
class DraftHistoryView:
    """The full-history table as the draft chain's write-location source.

    Attributes:
        table: ``[max_bs, stack_max_num_pages]`` contiguous kernel-page table
            (one group's table in the router's stack; address-stable for the
            graph's lifetime).
        page_size: Tokens per kernel page.
        max_tokens: Per-request token capacity of the group's own columns.
    """

    table: torch.Tensor
    page_size: int
    max_tokens: int


@dataclass
class RouterDecodeWriteLocations:
    """Per-group decode write-slot views published for one padded ``bs``.

    Pointer-stable views of the router's location stack; the captured graph
    records them through the leaves' KV writes, so the pointer guard walks
    this object (``decode_write_locations`` slot).
    """

    tokens_per_req: int
    by_group: dict[str, torch.Tensor]


@dataclass(frozen=True)
class PagedGroupView:
    """Resolved pages for a backend runtime consuming one cache group.

    The table aliases the router's persistent stack, with its kernel page size.
    """

    page_table: torch.Tensor
    kernel_page_size: int


class CacheGroupRouter(AttentionBackend):
    """One paged leaf per attention cache group; see the module docstring."""

    # Scheduler-rebuilt slot-indexed block tables; never copied into retraction
    # snapshots (import_slot_state invalidates host mirrors so restored pages
    # re-upload cleanly on the next decode).
    token_derived_slot_state: tuple[str, ...] = ("_slot_block_tables",)

    def __init__(
        self,
        leaf_factory: Callable[[str, int], PagedAttentionBackend],
        *,
        is_draft: bool,
        spec_num_tokens: int,
        device,
        consumed_group_ids: tuple[str, ...] | None,
        query_sharded: bool = False,
    ) -> None:
        """Args:
        leaf_factory: ``(group_id, block_granularity) -> leaf``; called once
            per paged group of the bound pool's view at :meth:`set_cache_pool`
            (the pool is the only source of the group set and geometry).
        is_draft: Whether this is the draft side (selects the draft-hook
            behavior; write locations are router-owned on both sides).
        spec_num_tokens: Verify width ``N`` (1 without speculation); the
            target's decode write window and the location stack's
            per-request capacity.
        device: Buffer device.
        consumed_group_ids: Groups served by attention leaves, or None to
            serve every local paged group. Other groups go to peer consumers.
        query_sharded: Whether this side's config carries a query-context
            shard; False without ``--query-context-parallel-size``.
        """
        self._verify_layout = None
        self._leaf_factory = leaf_factory
        self._consumed_group_ids = consumed_group_ids
        self.leaves: dict[str, PagedAttentionBackend] = {}
        self._geometry: CacheGroupGeometry | None = None
        self._offload_adapter: KVOffloadAdapter | None = None
        self.is_draft = bool(is_draft)
        self.spec_num_tokens = max(int(spec_num_tokens or 1), 1)
        self.device = device
        self._query_sharded = bool(query_sharded)
        # Draft-tree verify: compaction's K/V address table, rebuilt on every pool bind.
        self._tree_verify_armed = False
        self._tree_window_rows: dict[str, tuple[torch.Tensor, int]] = {}
        self._init_pool_binding()
        self._forget_bound_pool_state()

    def bind(
        self,
        geometry: CacheGroupGeometry,
        leaves: Mapping[str, PagedAttentionBackend],
    ) -> None:
        """Install the pool-derived geometry and one leaf per paged group.

        ``set_cache_pool`` is the production caller; unit fixtures bind
        hand-built leaves directly.
        """
        self._check_routable(geometry, tuple(leaves))
        self._geometry = geometry
        self.leaves = dict(sorted(leaves.items()))
        self._forget_bound_pool_state()

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    @property
    def group_ids(self) -> tuple[str, ...]:
        return tuple(self.leaves)

    @property
    def query_sharded(self) -> bool:
        """Whether this side computes a query-context shard of the extend span.

        Taken from this side's attention config by :func:`create_paged_router`.
        A draft planning its own attention family is configured ``qcp_size`` 1
        even under a sharded target (``model_wide_kwargs``'s ``draft_unsharded``).
        """
        return self._query_sharded

    def child_backends(self) -> tuple[PagedAttentionBackend, ...]:
        return tuple(self.leaves.values())

    def _forget_bound_pool_state(self) -> None:
        """The table stacks and write locations built for a bound pool; init rebuilds them."""
        self._offload_adapter = None
        self._stacks: GroupTableStacks | None = None
        self._decode_views: dict[tuple[int, int], RouterDecodeWriteLocations] = {}
        # Published write locations: the decode slot (graph-recorded views,
        # refreshed in place) and the extend span (the stack's buffer, or fresh past it).
        self.decode_write_locations: RouterDecodeWriteLocations | None = None
        self._extend_write_locations: dict[str, torch.Tensor] | None = None
        self._decode_request_offset = 0
        # Groups whose pages are dealt over KVP owners (configure_runtime).
        self._page_sharded_groups: frozenset[str] = frozenset()
        # Persistent slot-indexed block tables ([G, num_slots, max_blocks])
        # and their host mirrors for incremental delta decode uploads.
        self._slot_block_tables: torch.Tensor | None = None
        self._slot_table_views: tuple[torch.Tensor, ...] = ()
        self._slot_table_objs: tuple[SlotBlockTable, ...] = ()
        self._all_slot_tables_result: Mapping[str, SlotBlockTable] = MappingProxyType(
            {}
        )
        self._slot_table_fast_cache: tuple | None = None
        self._slot_table_host: np.ndarray | None = None
        self._slot_table_adm: np.ndarray | None = None
        self._slot_table_dirty_lo: np.ndarray | None = None
        self._slot_table_dirty_hi: np.ndarray | None = None

    def _check_routable(
        self, geometry: CacheGroupGeometry, group_ids: tuple[str, ...]
    ) -> None:
        if not group_ids:
            raise ValueError(
                f"{type(self).__name__}: the bound pool view has no paged "
                "(history) cache groups to route"
            )
        for gid in group_ids:
            if geometry.attn_kinds[gid] == "state":
                raise ValueError(
                    f"cache group {gid!r} is a state group; the router serves "
                    "paged history groups only"
                )

    def _derive(
        self, cache_pool: CachePool
    ) -> tuple[CacheGroupGeometry, tuple[str, ...]]:
        """The geometry and paged group ids ``cache_pool`` publishes."""
        geometry = learn_cache_group_geometry(cache_pool.arena.cache_group_specs)
        group_ids = cache_pool.paged_group_ids
        if self._consumed_group_ids is not None:
            group_ids = tuple(
                gid for gid in group_ids if gid in self._consumed_group_ids
            )
        return geometry, tuple(sorted(group_ids))

    def _learn(
        self, cache_pool: CachePool
    ) -> tuple[CacheGroupGeometry, tuple[str, ...]]:
        """The geometry and paged group ids of ``cache_pool``, or raise on a change."""
        geometry, group_ids = self._derive(cache_pool)
        self._check_routable(geometry, group_ids)
        if self._geometry is not None and (
            geometry != self._geometry or group_ids != tuple(self.leaves)
        ):
            raise RuntimeError(
                "CacheGroupRouter cannot rebind a pool of a different geometry"
            )
        return geometry, group_ids

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        self._learn(cache_pool)
        for gid, leaf in self.leaves.items():
            leaf.validate_cache_group_read_range(cache_pool, gid)

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        """A first bind builds and binds the leaves; every bind drops the tables."""
        geometry, group_ids = self._derive(cache_pool)
        if self._geometry is not None:
            self._geometry = geometry
            self._forget_bound_pool_state()
        else:
            leaves = {
                gid: self._leaf_factory(gid, geometry.granularity_of(gid))
                for gid in group_ids
            }
            for gid, leaf in leaves.items():
                leaf.validate_cache_group_read_range(cache_pool, gid)
            self.bind(geometry, leaves)
            for leaf in self.leaves.values():
                leaf.set_cache_pool(cache_pool)
        super()._publish_cache_pool(cache_pool)
        if self._tree_verify_armed:
            self._bind_tree_window_rows()

        if cache_pool.arena.offload is not None and not self.is_draft:
            from tokenspeed.runtime.layers.attention.backends.paged.offload_adapter import (
                KVOffloadAdapter,
            )

            self._offload_adapter = KVOffloadAdapter(self, cache_pool)

    def configure_runtime(self, **kwargs) -> None:
        if self._offload_adapter is not None:
            self._offload_adapter.validate_slots(kwargs["request_slot_capacity"])
        specs = {
            spec.group_id: spec for spec in self.cache_pool.arena.cache_group_specs
        }
        self._page_sharded_groups = frozenset(
            group_id for group_id in self.leaves if specs[group_id].shard_count > 1
        )
        for group_id, leaf in self.leaves.items():
            leaf.configure_runtime(
                block_granularity=self.geometry.granularity_of(group_id),
                shard_count=specs[group_id].shard_count,
                virtual_block_count=self.cache_pool.arena.runtime_contract.virtual_block_counts[
                    group_id
                ],
                **kwargs,
            )

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        for leaf in self.leaves.values():
            leaf.init_prefill_graph_state(max_num_tokens, max_bs)

    def preallocate_history_gather_workspace(self, max_model_len: int) -> int:
        return sum(
            leaf.preallocate_history_gather_workspace(max_model_len)
            for leaf in self.leaves.values()
        )

    def history_gather_workspace(self) -> HistoryGatherWorkspace | None:
        workspaces = [
            workspace
            for leaf in self.leaves.values()
            if (workspace := leaf.history_gather_workspace()) is not None
        ]
        if len(workspaces) > 1:
            raise RuntimeError(
                "CacheGroupRouter holds more than one history gather workspace"
            )
        return workspaces[0] if workspaces else None

    def adopt_history_gather_workspace(self, workspace: HistoryGatherWorkspace) -> None:
        for leaf in self.leaves.values():
            leaf.adopt_history_gather_workspace(workspace)

    def register_step_counter(self, step_counter) -> None:
        # The MLA leaves record the PD layerwise step inside their chunked
        # prefill themselves; everything else records at the router's forward.
        self.step_counter = step_counter
        for leaf in self.leaves.values():
            leaf.step_counter = step_counter

    def _leaf_for(self, layer: PagedAttention) -> PagedAttentionBackend:
        try:
            return self.leaves[layer.group_id]
        except KeyError:
            raise KeyError(
                f"layer {getattr(layer, 'layer_id', '?')} names cache group "
                f"{layer.group_id!r}; this router serves {self.group_ids}"
            ) from None

    def _sole_leaf(self, what: str) -> PagedAttentionBackend:
        if len(self.leaves) != 1:
            raise RuntimeError(
                f"{what} assumes a single attention cache group; this router "
                f"serves {self.group_ids}"
            )
        return next(iter(self.leaves.values()))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def geometry(self) -> CacheGroupGeometry:
        if self._geometry is None:
            raise RuntimeError(
                f"{type(self).__name__} is not bound to a cache pool yet"
            )
        return self._geometry

    def _table_specs(self) -> list[GroupTableSpec]:
        return [
            GroupTableSpec(
                group_id=gid,
                block_granularity=self.geometry.granularity_of(gid),
                kernel_page_size=leaf.kernel_page_size,
                max_num_pages=leaf.max_num_pages,
                atom_pages_per_block=self.cache_pool.atom_pages_per_block(
                    gid,
                    leaf.kernel_page_size,
                    write_slot_dtype=GROUP_WRITE_SLOT_DTYPE,
                ),
            )
            for gid, leaf in self.leaves.items()
        ]

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        """Allocate the group stacks and every leaf's persistent buffers.

        Sized by the max decode batch (never the capture ladder); runs
        unconditionally at wrapper construction so eager decode refreshes the
        same buffers a graph would.
        """
        self._stacks = GroupTableStacks(
            self._table_specs(),
            max_bs=max_bs,
            max_tokens_per_req=self.spec_num_tokens,
            max_extend_tokens=int(kwargs.get("max_extend_tokens", 0)),
            device=self.device,
        )
        self._decode_views = {}
        incremental_slot_count = int(kwargs.get("incremental_slot_count", 0))
        if incremental_slot_count > 0:
            self.init_incremental_slot_tables(
                incremental_slot_count,
                max_tokens_per_req=int(
                    kwargs.get("max_tokens_per_req", self.spec_num_tokens)
                ),
                overlap_schedule_depth=int(kwargs.get("overlap_schedule_depth", 0)),
            )
        for leaf in self.leaves.values():
            leaf.init_cuda_graph_state(max_bs)

    def init_incremental_slot_tables(
        self,
        num_slots: int,
        *,
        max_tokens_per_req: int | None = None,
        overlap_schedule_depth: int = 0,
    ) -> None:
        """Allocate persistent slot-indexed tables for incremental decode uploads.

        Args:
            num_slots: Total request-pool slots (including null and padding).
            max_tokens_per_req: Decode/verify token width for horizon sizing.
            overlap_schedule_depth: Overlapped steps for reservation horizon.
        """
        device_type = torch.device(self.device).type
        if device_type not in ("cuda", "cpu") or num_slots <= 0 or not self.leaves:
            return
        specs = self._table_specs()
        tokens_per_req = max(
            int(
                self.spec_num_tokens
                if max_tokens_per_req is None
                else max_tokens_per_req
            ),
            1,
        )
        horizon = (max(int(overlap_schedule_depth), 0) + 1) * tokens_per_req
        max_blocks = max(
            max(
                1,
                -(-spec.max_num_pages // spec.ratio)
                + -(-horizon // spec.block_granularity),
            )
            for spec in specs
        )
        # Align row width to 16 int32s (64 B) for coalesced slot loads and
        # constant stride alignment in Triton's decode-table kernel.
        max_blocks = ((max_blocks + 15) // 16) * 16
        num_groups = len(specs)
        if self._slot_block_tables is not None and tuple(
            self._slot_block_tables.shape
        ) == (num_groups, num_slots, max_blocks):
            return
        self._slot_block_tables = torch.zeros(
            (num_groups, num_slots, max_blocks), dtype=torch.int32, device=self.device
        )
        self._slot_table_views = tuple(
            self._slot_block_tables[g] for g in range(num_groups)
        )
        self._slot_table_objs = tuple(
            SlotBlockTable(
                slot_table=self._slot_table_views[g],
                row_slots=None,
                row_pages=None,
                columns=max_blocks,
            )
            for g in range(num_groups)
        )
        self._all_slot_tables_result = MappingProxyType(
            dict(zip(self.group_ids, self._slot_table_objs, strict=True))
        )
        self._slot_table_fast_cache = None
        self._slot_table_host = np.zeros(
            (num_groups, num_slots, max_blocks), dtype=np.int32
        )
        self._slot_table_adm = np.full((num_groups, num_slots), -1, dtype=np.int64)
        self._slot_table_dirty_lo = np.zeros((num_groups, num_slots), dtype=np.int32)
        self._slot_table_dirty_hi = np.zeros((num_groups, num_slots), dtype=np.int32)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        """Restore slot state and invalidate cached slot-table mirrors."""
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        self._slot_table_fast_cache = None
        if (
            self._slot_table_adm is not None
            and 0 <= slot < self._slot_table_adm.shape[1]
        ):
            # Keep dirty_lo/dirty_hi intact so stale device tail columns past
            # the restored request's length are still zeroed on the next decode.
            self._slot_table_adm[:, slot] = -1

    def prepare_incremental_decode_tables(
        self, forward_op, admission_ids
    ) -> Mapping[str, SlotBlockTable]:
        """Incrementally upload changed paged block-table entries into slots.

        Unchanged steady-state decode steps issue zero pinned allocations, zero
        H2D copies, and zero scatter kernels. Changed, newly admitted, sliding,
        or shrunk rows across all routed groups upload in one pinned H2D copy
        and apply in one ``update_slot_block_tables`` launch.
        """
        if self._slot_block_tables is None or admission_ids is None:
            return {}
        device = torch.device(self.device)
        if device.type not in ("cuda", "cpu"):
            return {}
        slots_raw = forward_op.request_pool_indices
        bs = len(slots_raw)
        if bs == 0 or len(admission_ids) != bs:
            return {}
        slots_tuple = (
            tuple(slots_raw)
            if type(slots_raw) is list
            else tuple(int(s) for s in slots_raw)
        )
        adms_tuple = (
            tuple(admission_ids)
            if type(admission_ids) in (list, tuple)
            else tuple(int(a) for a in admission_ids)
        )

        windows_raw = forward_op.block_table_windows()
        spans_raw = forward_op.block_table_spans()

        # Zero-delta steady-state fast path: compare contiguous C buffers via
        # memoryview equality (single memcmp per group) and reuse the immutable
        # SlotBlockTable mapping without per-row NumPy/dict/set allocations.
        fast_cache = self._slot_table_fast_cache
        if (
            fast_cache is not None
            and slots_tuple == fast_cache[0]
            and adms_tuple == fast_cache[1]
        ):
            all_unchanged = True
            for (
                gid,
                prev_cols,
                prev_arr_shape,
                prev_spans_shape,
                prev_spans_mv,
                prev_arr_mv,
            ) in fast_cache[2]:
                win_entry = windows_raw.get(gid)
                spans = spans_raw.get(gid)
                if win_entry is None or spans is None:
                    all_unchanged = False
                    break
                arr, columns = win_entry
                if (
                    columns != prev_cols
                    or not isinstance(arr, np.ndarray)
                    or not isinstance(spans, np.ndarray)
                    or arr.dtype != np.int32
                    or spans.dtype != np.int32
                    or arr.shape != prev_arr_shape
                    or spans.shape != prev_spans_shape
                    or not arr.flags.c_contiguous
                    or not spans.flags.c_contiguous
                    or memoryview(spans).cast("B") != prev_spans_mv
                    or memoryview(arr).cast("B") != prev_arr_mv
                ):
                    all_unchanged = False
                    break
            if all_unchanged:
                return self._all_slot_tables_result

        num_slots = self._slot_block_tables.shape[1]
        max_blocks = self._slot_block_tables.shape[2]
        if bs == 1:
            s0 = slots_tuple[0]
            if s0 < 0 or s0 >= num_slots:
                return {}
        else:
            if min(slots_tuple) < 0 or max(slots_tuple) >= num_slots:
                return {}
            if len(set(slots_tuple)) != bs:
                return {}

        windows_map = (
            windows_raw
            if all(gid in windows_raw for gid in self.group_ids)
            else {str(k): v for k, v in windows_raw.items()}
        )
        spans_map = (
            spans_raw
            if all(gid in spans_raw for gid in self.group_ids)
            else {str(k): v for k, v in spans_raw.items()}
        )

        runs: list[tuple[int, int, int, int, int]] = []
        val_segments: list[np.ndarray] = []
        total_vals = 0
        result: dict[str, SlotBlockTable] = {}
        fast_entries: list[tuple] = []
        can_fast_cache = True

        for g, gid in enumerate(self.group_ids):
            win_entry = windows_map.get(gid)
            spans = spans_map.get(gid)
            if win_entry is None or spans is None:
                can_fast_cache = False
                continue
            arr, columns = win_entry
            if (
                not isinstance(arr, np.ndarray)
                or arr.dtype != np.int32
                or arr.ndim != 2
                or arr.shape[0] != bs
                or type(columns) is not int
                or columns <= 0
                or arr.shape[1] > columns
                or columns > max_blocks
                or not isinstance(spans, np.ndarray)
                or spans.dtype != np.int32
                or spans.shape != (bs, 2)
            ):
                can_fast_cache = False
                continue
            width = int(arr.shape[1])
            spans_list = spans.tolist()
            if any(
                cur_lo < 0
                or cur_lo > cur_hi
                or cur_hi > columns
                or (cur_hi - cur_lo) > width
                for cur_lo, cur_hi in spans_list
            ):
                can_fast_cache = False
                continue

            host_mirror = self._slot_table_host[g]
            adm_arr = self._slot_table_adm[g]
            dirty_lo = self._slot_table_dirty_lo[g]
            dirty_hi = self._slot_table_dirty_hi[g]

            for row, (cur_lo, cur_hi) in enumerate(spans_list):
                slot = slots_tuple[row]
                adm = adms_tuple[row]
                prev_lo = int(dirty_lo[slot])
                prev_hi = int(dirty_hi[slot])
                same_adm = int(adm_arr[slot]) == adm

                # Clear any previously non-zero columns outside [cur_lo, cur_hi).
                if prev_lo < prev_hi:
                    if cur_lo >= cur_hi:
                        runs.append((g, slot, prev_lo, prev_hi - prev_lo, -1))
                        host_mirror[slot, prev_lo:prev_hi] = 0
                    else:
                        if cur_lo > prev_lo:
                            c1_end = min(prev_hi, cur_lo)
                            if c1_end > prev_lo:
                                runs.append((g, slot, prev_lo, c1_end - prev_lo, -1))
                                host_mirror[slot, prev_lo:c1_end] = 0
                        if cur_hi < prev_hi:
                            c2_start = max(prev_lo, cur_hi)
                            if prev_hi > c2_start:
                                runs.append((g, slot, c2_start, prev_hi - c2_start, -1))
                                host_mirror[slot, c2_start:prev_hi] = 0

                if cur_lo < cur_hi:
                    first = max(cur_hi - width, 0)
                    live_slice = arr[row, cur_lo - first : cur_hi - first]
                    if same_adm:
                        mir_slice = host_mirror[slot, cur_lo:cur_hi]
                        if not np.array_equal(live_slice, mir_slice):
                            diff = np.flatnonzero(live_slice != mir_slice)
                            d0 = int(diff[0])
                            d1 = int(diff[-1]) + 1
                            seg = live_slice[d0:d1]
                            runs.append((g, slot, cur_lo + d0, d1 - d0, total_vals))
                            val_segments.append(seg)
                            total_vals += d1 - d0
                            host_mirror[slot, cur_lo + d0 : cur_lo + d1] = seg
                    else:
                        count = cur_hi - cur_lo
                        runs.append((g, slot, cur_lo, count, total_vals))
                        val_segments.append(live_slice)
                        total_vals += count
                        host_mirror[slot, cur_lo:cur_hi] = live_slice
                    dirty_lo[slot] = cur_lo
                    dirty_hi[slot] = cur_hi
                else:
                    dirty_lo[slot] = 0
                    dirty_hi[slot] = 0
                adm_arr[slot] = adm

            result[gid] = self._slot_table_objs[g]
            if can_fast_cache and arr.flags.c_contiguous and spans.flags.c_contiguous:
                fast_entries.append(
                    (
                        gid,
                        columns,
                        arr.shape,
                        spans.shape,
                        memoryview(spans.tobytes()),
                        memoryview(arr.tobytes()),
                    )
                )
            else:
                can_fast_cache = False

        if runs:
            num_runs = len(runs)
            meta_len = num_runs * 5
            is_cuda = device.type == "cuda"
            staged = torch.empty(
                meta_len + total_vals, dtype=torch.int32, pin_memory=is_cuda
            )
            staged_np = staged.numpy()
            staged_np[:meta_len].reshape(num_runs, 5)[:] = runs
            if total_vals > 0:
                cursor = meta_len
                for seg in val_segments:
                    n = int(seg.shape[0])
                    staged_np[cursor : cursor + n] = seg
                    cursor += n
            uploaded = (
                staged.to(self.device, non_blocking=is_cuda) if is_cuda else staged
            )
            runs_dev = uploaded[:meta_len].view(num_runs, 5)
            values_dev = uploaded[meta_len:]
            update_slot_block_tables(self._slot_block_tables, runs_dev, values_dev)

        if len(result) == len(self.group_ids):
            self._slot_table_fast_cache = (
                (slots_tuple, adms_tuple, tuple(fast_entries))
                if can_fast_cache and len(fast_entries) == len(self.group_ids)
                else None
            )
            return self._all_slot_tables_result
        self._slot_table_fast_cache = None
        return result

    def warmup_decode_kernels(self) -> None:
        """Precompile decode kernels only live requests invoke."""
        if self._slot_block_tables is not None and self._slot_block_tables.is_cuda:
            scratch_tables = torch.zeros(
                (1, 2, 4), dtype=torch.int32, device=self.device
            )
            scratch_runs = torch.tensor(
                [[0, 1, 0, 1, 0], [0, 1, 1, 1, -1]],
                dtype=torch.int32,
                device=self.device,
            )
            scratch_vals = torch.ones((1,), dtype=torch.int32, device=self.device)
            update_slot_block_tables(scratch_tables, scratch_runs, scratch_vals)
            if self._stacks is not None and self._stacks.max_bs >= 1:
                # Warm the slot-indexed decode table kernel with the router's
                # exact group geometry and persistent slot-table alignment so
                # live decode never JITs even on Triton builds without nested
                # NamedTuple do_not_specialize support.
                max_blocks = self._slot_block_tables.shape[2]
                slot_tables = BatchBlockTables(
                    {},
                    {},
                    {},
                    {
                        gid: SlotBlockTable(
                            slot_table=self._slot_table_views[g],
                            row_slots=None,
                            row_pages=None,
                            columns=max_blocks,
                        )
                        for g, gid in enumerate(self.group_ids)
                    },
                )
                dummy_slots = torch.zeros((1,), dtype=torch.int64, device=self.device)
                dummy_lens = torch.ones((1,), dtype=torch.int32, device=self.device)
                self._fill_decode_stacks(
                    1, 1, slot_tables, dummy_lens, req_pool_indices=dummy_slots
                )
                self._fill_decode_stacks(
                    1, 0, {}, dummy_lens, req_pool_indices=dummy_slots
                )
                # Warm the 1-column dense shape used by short extend/draft
                # metadata refreshes (source_stride=(1, 1), columns=1) so the
                # first live short prefill never triggers a Triton JIT compile.
                dense_one_col = {
                    gid: torch.zeros((1, 1), dtype=torch.int32, device=self.device)
                    for gid in self.group_ids
                }
                self._fill_decode_stacks(
                    1, 1, dense_one_col, dummy_lens, req_pool_indices=dummy_slots
                )
                if self.supports_in_graph_decode_refresh():
                    dummy_actual_bs = torch.zeros(
                        (1,), dtype=torch.int32, device=self.device
                    )
                    self.refresh_decode_metadata_in_graph(
                        padded_bs=1,
                        actual_bs_dev=dummy_actual_bs,
                        req_pool_indices=dummy_slots,
                        seq_lens=dummy_lens,
                    )
        super().warmup_decode_kernels()

    @property
    def stacks(self) -> GroupTableStacks:
        if self._stacks is None:
            raise RuntimeError(
                "CacheGroupRouter.init_cuda_graph_state must run before any "
                "metadata call"
            )
        return self._stacks

    def group_view(self, group_id: str, bs: int) -> PagedGroupView:
        """Return a group's resolved kernel pages for the current batch.

        Args:
            group_id: A paged group published by the bound cache pool.
            bs: Number of batch rows, including graph padding.

        Returns:
            A view over the router's table with its kernel page size.
            The router remains the only geometry owner.
        """
        page_size = self.stacks.group_kernel_page_size(group_id)
        return PagedGroupView(
            page_table=self.stacks.table(group_id, bs),
            kernel_page_size=page_size,
        )

    # ------------------------------------------------------------------
    # Write locations
    # ------------------------------------------------------------------

    @property
    def _decode_tokens_per_req(self) -> int:
        # The refresh-time window: the target's verify width, and the draft
        # step-0 window (the verify-shaped round writes the same N slots).
        # Draft steps 1+ republish their own windows through the draft hooks.
        return self.spec_num_tokens

    def _publish_decode_locations(self, bs: int, tokens_per_req: int) -> None:
        key = (bs, tokens_per_req)
        views = self._decode_views.get(key)
        if views is None:
            views = RouterDecodeWriteLocations(
                tokens_per_req=tokens_per_req,
                by_group={
                    gid: self.stacks.decode_locations(gid, bs, tokens_per_req)
                    for gid in self.leaves
                },
            )
            self._decode_views[key] = views
        self.decode_write_locations = views

    def _refresh_decode_locations(self, bs: int, seq_lens: torch.Tensor) -> None:
        n = self._decode_tokens_per_req
        self.stacks.compute_decode_locations(bs, seq_lens, n)
        self._publish_decode_locations(bs, n)

    def decode_window_locations(self) -> torch.Tensor:
        """The full-history group's current decode write window view
        (``[decode_bs * tokens_per_req]``, address-stable; a MIXED round's
        extend requests are skipped). A block drafter writes its KV through the
        window of ITS OWN router: the target's full-history group when the
        draft's fields are the target's shape (an MLA depth), a group of its own
        when its family declares another (a DFlash GQA stack). The page-id
        spaces differ, so the side asking must be the side writing."""
        return self._decode_window_of(self.group_ids[self._draft_history_index()])

    def _decode_window_of(self, gid: str) -> torch.Tensor:
        """Group ``gid``'s current decode write window view (see ``decode_window_locations``)."""
        published = self.decode_write_locations
        if published is None:
            raise RuntimeError("decode window requested before any decode refresh")
        locs = published.by_group[gid]
        if self._decode_request_offset:
            locs = locs[self._decode_request_offset * published.tokens_per_req :]
        return locs

    def extend_span_locations(self) -> torch.Tensor:
        """The full-history group's extend write span of the current round
        (``[sum(extend_seq_lens)]``, request-major)."""
        if self._extend_write_locations is None:
            raise RuntimeError("extend spans requested before init_forward_metadata")
        gid = self.group_ids[self._draft_history_index()]
        return self._extend_write_locations[gid]

    def tree_support(self) -> TreeSupport:
        unsupported = []
        for gid in self.group_ids:
            attn_kind = self.geometry.attn_kinds[gid]
            _, entry_stride_tokens = self.geometry.row_geometry[gid]
            if attn_kind != "full_history" or entry_stride_tokens not in (None, 1):
                unsupported.append(gid)
        if not unsupported:
            return TreeSupport(verify_blocker=None, draft_blocker=None)
        blocker = (
            "draft trees need full-history cache groups of one row per token; "
            f"{', '.join(unsupported)} slide or pack several tokens per row"
        )
        return TreeSupport(verify_blocker=blocker, draft_blocker=blocker)

    def bind_tree_verify(self, inputs: TreeVerifyInputs) -> None:
        super().bind_tree_verify(inputs)
        self._tree_verify_armed = True
        if self.cache_pool is not None:
            self._bind_tree_window_rows()

    def _bind_tree_window_rows(self) -> None:
        """Per group, the address table of the K/V token-row buffers compaction moves rows in."""
        pool = self.cache_pool
        buffers_by_group: dict[str, list[torch.Tensor]] = {}
        for layer, gid in sorted(pool.history_group_by_layer().items()):
            if gid in self.leaves:
                buffers_by_group.setdefault(gid, []).extend(pool.get_kv_buffer(layer))
        self._tree_window_rows = {}
        for gid, buffers in buffers_by_group.items():
            # MLA's value is a view of its latent key row at the same address; the key row covers it.
            widest: dict[int, torch.Tensor] = {}
            for buf in buffers:
                kept = widest.get(buf.data_ptr())
                if kept is None or buf[0].numel() > kept[0].numel():
                    widest[buf.data_ptr()] = buf
            buffers = list(widest.values())
            row_bytes = {buf[0].numel() * buf.element_size() for buf in buffers}
            contiguous = all(buf.is_contiguous() for buf in buffers)
            if len(row_bytes) != 1 or not contiguous:
                raise NotImplementedError(
                    "draft-tree compaction needs contiguous K/V token rows of one "
                    f"width per cache group; {gid} has widths {sorted(row_bytes)}, "
                    f"contiguous={contiguous}"
                )
            # Layers may alias one region through the memory plan; move each region once.
            addresses = torch.tensor(
                sorted(widest),
                dtype=torch.int64,
                device=self.device,
            )
            self._tree_window_rows[gid] = (addresses, row_bytes.pop())
        if not self._tree_window_rows:
            raise NotImplementedError(
                f"draft-tree compaction found no K/V rows in cache groups {self.group_ids}"
            )

    def compact_verify_window(self, path: torch.Tensor) -> None:
        for gid, (addresses, row_bytes) in self._tree_window_rows.items():
            compact_window_rows(
                addresses, self._decode_window_of(gid), path, row_bytes=row_bytes
            )

    def prepare_cache_batch(self, request_slots, *, num_extends, stream):
        """Begin target KV offloading residency; ordinary arenas do nothing."""
        if self._offload_adapter is not None:
            self._offload_adapter.begin(
                request_slots, num_extends=num_extends, stream=stream
            )

    def writeback_accepted_kv(self, accept_lengths):
        """Write accepted offloaded KV to Host and join before completion."""
        if self._offload_adapter is not None:
            self._offload_adapter.commit(accept_lengths)

    def prepare_kv_release(self) -> None:
        """Drop per-step write slots and offload tensors before kv_cache sleep."""
        self.sparse_topk.write_slots.clear()
        if self._offload_adapter is not None:
            self._offload_adapter.clear_step_state()

    def invalidate_cache_residency(self, request_slots, *, stream):
        """Fence offloading streams and discard recycled slots' hot tags."""
        if self._offload_adapter is not None:
            self._offload_adapter.engine.reset_requests(request_slots, stream=stream)

    def prepare_sparse_kv_access(self, layer, selection, positions, *, forward_mode):
        """Return offloading compute writes after loading or joining prefetch.

        Offloaded fields accept decode only. Other fields keep their
        ordinary history addresses.
        """
        if self._offload_adapter is not None:
            return self._offload_adapter.prepare(
                layer, selection, positions, forward_mode
            )
        return self.write_locations(layer, forward_mode)

    def prefetch_sparse_kv(self, layer, selection, positions):
        """Prefetch offloaded consumer fields sharing this layer's selection.

        This producer hook does not prepare the consumer's compute access.
        """
        if self._offload_adapter is not None:
            self._offload_adapter.prefetch(layer, selection, positions)

    def offloads_sparse_kv(self, layer) -> bool:
        """Whether this layer reads and writes through sparse KV offloading."""
        return (
            self._offload_adapter is not None
            and self._offload_adapter.offloads_layer(layer.layer_id)
        )

    def sparse_kv_read_indices(self, layer, selection):
        """Return prepared hot-buffer read slots for an offloaded layer."""
        if self._offload_adapter is not None:
            return self._offload_adapter.read_indices(layer, selection)
        return selection

    def write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        """Return history IDs without entering the KV offloading access path.

        Index-K writers query these before selection exists. IDs belong to
        layer.group_id and never refer to hot/staging storage; metadata must
        already have been initialized/refreshed. No KV is copied here.
        Decode (and the decode half of a MIXED round) returns the token-major
        ``[bs * N]`` window view over the location stack; extend returns the
        ``[sum(extend_seq_lens)]`` span computed at ``init_forward_metadata``.
        """
        self._leaf_for(layer)
        gid = layer.group_id
        if forward_mode.is_decode():
            published = self.decode_write_locations
            if published is None:
                raise RuntimeError(
                    "decode write locations requested before any decode refresh"
                )
            locs = published.by_group[gid]
            if self._decode_request_offset:
                locs = locs[self._decode_request_offset * published.tokens_per_req :]
            if self._verify_layout is not None:
                layout = self._verify_layout
                if isinstance(layout, AdaptiveVerifyLayout):
                    override = layout.decode_write_locations(gid)
                    if override is not None:
                        return override
                locs = torch.where(
                    layout.live_rows, locs.index_select(0, layout.source_rows), 0
                )
            return locs
        if self._extend_write_locations is None:
            raise RuntimeError(
                "extend write locations requested before init_forward_metadata"
            )
        return self._extend_write_locations[gid]

    def padded_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode, rows: int
    ) -> torch.Tensor:
        """The forward's rows padded with the dummy slot 0 to the rows a
        graph-padded forward carries: the extend span, then a MIXED round's
        decode rows, then the stack buffer's zero tail; decode rows carry their
        own slots, and a narrower tree verify of one request its window's
        first ``rows`` (``_tree_verify_rows``). A forward wider than the buffer
        runs eager and gets a fresh tensor."""
        locations = self.forward_write_locations(layer, forward_mode)
        if locations.numel() == rows:
            return locations
        if (
            forward_mode.is_decode()
            and self._tree_verify_armed
            and rows < locations.numel() == self._decode_tokens_per_req
        ):
            return locations[:rows]
        if not forward_mode.is_extend_or_mixed():
            raise ValueError(
                f"{locations.numel()} {forward_mode.name.lower()} write slots for {rows} rows"
            )
        return self.stacks.padded_extend_span(layer.group_id, rows)

    def _append_decode_rows(self, bs: int, num_extends: int) -> None:
        """A MIXED round's decode rows follow its extend span in the padded span."""
        n = self._decode_tokens_per_req
        self.stacks.append_decode_rows(num_extends * n, (bs - num_extends) * n)

    def forward_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        """A draft step 0 over a MIXED round carries the extend rows and then the
        decode rows, whether it dispatches as MIXED or locally as DECODE."""
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        if self._offload_adapter is not None:
            return self._offload_adapter.compute_write_locations(layer, forward_mode)
        mixed_draft_step_zero = (
            (forward_mode.is_decode() or forward_mode.is_mixed())
            and self.is_draft
            and self._decode_request_offset != 0
            and self._extend_write_locations is not None
        )
        if not mixed_draft_step_zero:
            return self.write_locations(layer, forward_mode)
        extend_locations = self._extend_write_locations[layer.group_id]
        decode_locations = self.write_locations(layer, ForwardMode.DECODE)
        if decode_locations.numel() == 0:
            return extend_locations
        return torch.cat((extend_locations, decode_locations))

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _check_live_delivery(self, actual_bs: int, block_tables) -> None:
        """A live batch must deliver every routed group's table — the
        persistent decode buffers would otherwise serve stale pages."""
        if actual_bs <= 0:
            return
        slot_tables = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        missing = [
            gid
            for gid in self.leaves
            if gid not in block_tables and gid not in slot_tables
        ]
        if missing:
            delivered = sorted(set(block_tables) | set(slot_tables))
            raise RuntimeError(
                f"{type(self).__name__}: block_tables at bs={actual_bs} is missing "
                f"cache groups {missing} (delivered: {delivered})"
            )

    def init_forward_metadata(
        self,
        bs: int,
        num_extends: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        block_tables: Mapping[str, torch.Tensor],
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_replay_lens_cpu: torch.Tensor,
        extend_prompt_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        query_shard: QueryShardPlan | None,
        block_tables_cpu: Mapping[str, torch.Tensor],
        **kwargs,
    ) -> None:
        """Extend / mixed / idle-warmup metadata for every leaf.

        Expands each group's raw table into the stack, computes the extend
        write spans (and, for a MIXED round, the decode requests' verify
        window), then hands every leaf its ``[bs, max_num_pages]`` kernel page
        table. ``extend_with_prefix`` (some extend request continues a cached
        or chunked prefix) travels with the extend lengths: leaves size their
        paged-prefix metadata by it, so it must reach them unchanged. A
        ``query_shard`` reaches every leaf too, with the host mirror of the
        extend rows of its kernel page table (``block_tables_cpu``, the
        runner's host mirror of ``block_tables``, expanded the way the stack
        expands the device tables), so a leaf that gathers history by page
        owner can split the gather without a device sync. A page-sharded
        group's leaf gets the mirror for an extend with a prefix too, to split
        its prefix-chunk gathers the same way, and for any pure extend, to
        bound the pages each rank owns (the DSA leaf's owned-width index
        tiles). Bounded native prefill also uses it for cold batches to keep
        the receive pages within the scheduler's budget; other forwards read
        nothing from the mirror.
        """
        del extend_prompt_lens_cpu
        reject_bounded_replay(extend_replay_lens_cpu, "CacheGroupRouter")
        self._verify_layout = None
        if kwargs.get("verify_layout") is not None:
            raise ValueError("paged CSR verification requires pure decode metadata")
        del kwargs
        sharded = query_shard is not None and query_shard.size > 1
        # A new forward: the sparse layers' shared top-k is per forward.
        self.sparse_topk.clear()
        if not (forward_mode.is_extend_or_mixed() or forward_mode.is_idle()):
            raise RuntimeError(
                "decode metadata goes through refresh_decode_metadata; "
                f"init_forward_metadata only serves extend/mixed/idle ({forward_mode})"
            )
        self._prefill_request_layout = (
            PrefillRequestLayout.from_cpu_lengths(
                num_extends, extend_seq_lens_cpu, extend_prefix_lens_cpu
            )
            if num_extends and not forward_mode.is_idle()
            else None
        )
        live_bs = 0 if forward_mode.is_idle() else bs
        self._check_live_delivery(live_bs, block_tables)
        self.stacks.fill(bs, live_bs, block_tables)
        self._extend_write_locations = None
        self._decode_request_offset = 0
        if forward_mode.is_extend_or_mixed() and num_extends > 0:
            total = int(sum(int(x) for x in extend_seq_lens_cpu[:num_extends].tolist()))
            self._extend_write_locations = self.stacks.extend_locations(
                extend_prefix_lens[:num_extends], extend_seq_lens[:num_extends], total
            )
        if forward_mode.is_mixed():
            # The decode requests follow the extend requests; their verify
            # window is the same math as a pure decode over every request,
            # sliced.
            self._refresh_decode_locations(bs, seq_lens)
            self._decode_request_offset = num_extends
            self._append_decode_rows(bs, num_extends)
        for gid, leaf in self.leaves.items():
            leaf.init_forward_metadata(
                bs,
                num_extends,
                seq_lens,
                self.stacks.table(gid, bs),
                forward_mode,
                extend_seq_lens=extend_seq_lens,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                extend_prefix_lens=extend_prefix_lens,
                extend_prefix_lens_cpu=extend_prefix_lens_cpu,
                extend_with_prefix=extend_with_prefix,
                query_shard=query_shard,
                page_table_cpu=(
                    self.stacks.host_table(gid, block_tables_cpu[gid], num_extends)
                    if sharded
                    or (
                        gid in self._page_sharded_groups
                        and (extend_with_prefix or forward_mode.is_extend_or_mixed())
                    )
                    or (num_extends > 0 and leaf.prefill_needs_host_page_table)
                    else None
                ),
            )
            leaf.set_request_slots(req_pool_indices[:bs])

    @property
    def supports_packed_verify(self):
        return self._offload_adapter is None and all(
            leaf.supports_packed_verify for leaf in self.leaves.values()
        )

    def _packed_metadata_kwargs(self, layout):
        self._verify_layout = layout
        return (
            {}
            if layout is None
            else dict(verify_layout=layout, decode_query_indptr=layout.query_start_loc)
        )

    def supports_in_graph_decode_refresh(self) -> bool:
        """True when persistent CUDA slot tables and copy-only leaves allow
        refreshing pure-decode metadata inside ``_forward_step`` / CUDA graph."""
        return (
            self._slot_block_tables is not None
            and self._stacks is not None
            and torch.device(self.device).type == "cuda"
            and self._offload_adapter is None
            and bool(self.leaves)
            and all(
                leaf.decode_buffer_targets(1) is not None
                for leaf in self.leaves.values()
            )
        )

    def refresh_decode_metadata_in_graph(
        self,
        *,
        padded_bs: int,
        actual_bs_dev: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        stopped: torch.Tensor | None = None,
    ) -> None:
        """Refresh page tables, decode write slots, and copy-only leaf views
        inside ``_forward_step`` / CUDA graph from persistent slot tables."""
        del stopped
        if not self.supports_in_graph_decode_refresh():
            raise RuntimeError(
                "CacheGroupRouter.refresh_decode_metadata_in_graph requires "
                "initialized CUDA slot tables and copy-only paged leaves"
            )
        self._prefill_request_layout = None
        self._verify_layout = None
        self.sparse_topk.clear()
        targets = {}
        repeats = tuple(self.leaves[gid].decode_buffer_repeat for gid in self.group_ids)
        for gid, leaf in self.leaves.items():
            pair = leaf.decode_buffer_targets(padded_bs)
            if pair is None:
                raise RuntimeError(
                    f"leaf {gid!r} does not support copy-only in-graph decode refresh"
                )
            targets[gid] = (*pair, leaf.decode_seq_lens_floor)
        repeat_kwargs = (
            {"target_repeats": repeats} if any(r != 1 for r in repeats) else {}
        )
        self.stacks.fill_decode_from_slot_tables(
            padded_bs,
            actual_bs_dev,
            self._slot_table_views,
            req_pool_indices[:padded_bs],
            seq_lens[:padded_bs],
            self._decode_tokens_per_req,
            targets=targets,
            max_columns=self._slot_block_tables.shape[2],
            **repeat_kwargs,
        )
        self._decode_request_offset = 0
        self._publish_decode_locations(padded_bs, self._decode_tokens_per_req)
        for leaf in self.leaves.values():
            leaf.publish_decode_metadata(padded_bs, seq_lens, num_extends=0)
            leaf.set_request_slots(req_pool_indices[:padded_bs])

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: Mapping[str, torch.Tensor],
        num_extends: int = 0,
        for_graph_replay: bool = False,
        **kwargs,
    ) -> None:
        """The single decode path: fill the stacks from this step's tables,
        derive the decode write window, refresh every leaf in place."""
        if num_extends == 0:
            self._prefill_request_layout = None
        layout = kwargs.get("verify_layout")
        packed_kwargs = self._packed_metadata_kwargs(layout)
        self.sparse_topk.clear()
        if forward_mode.is_extend_or_mixed():
            raise RuntimeError(
                f"refresh_decode_metadata serves decode only ({forward_mode})"
            )
        self._check_live_delivery(actual_bs, block_tables)
        targets = self._fill_decode_stacks(
            bs,
            actual_bs,
            block_tables,
            seq_lens,
            req_pool_indices=req_pool_indices,
        )
        # Draft refreshes after mixed rounds still publish only their decode tail.
        self._decode_request_offset = num_extends
        self._publish_decode_locations(bs, self._decode_tokens_per_req)
        if num_extends and self._extend_write_locations is not None:
            self._append_decode_rows(bs, num_extends)
        for gid, leaf in self.leaves.items():
            if targets[gid] is None or layout is not None:
                leaf.refresh_decode_metadata(
                    bs,
                    actual_bs,
                    seq_lens,
                    self.stacks.table(gid, bs),
                    num_extends=num_extends,
                    for_graph_replay=for_graph_replay,
                    **packed_kwargs,
                )
            else:
                leaf.publish_decode_metadata(bs, seq_lens, num_extends=num_extends)
            leaf.set_request_slots(req_pool_indices[:bs])

    def _fill_decode_stacks(
        self,
        bs: int,
        actual_bs: int,
        block_tables: Mapping[str, torch.Tensor],
        seq_lens: torch.Tensor,
        *,
        req_pool_indices: torch.Tensor | None = None,
    ) -> dict:
        """Fill the stacks, the decode write window and the leaves' copy-only
        buffers for a decode step of ``actual_bs`` live requests (0: idle);
        returns each leaf's buffer targets (None for a leaf that refreshes
        itself)."""
        targets = {
            gid: leaf.decode_buffer_targets(bs) for gid, leaf in self.leaves.items()
        }
        repeats = tuple(
            self.leaves[gid].decode_buffer_repeat if targets[gid] is not None else 1
            for gid in self.group_ids
        )
        repeat_kwargs = (
            {"target_repeats": repeats} if any(r != 1 for r in repeats) else {}
        )
        self.stacks.fill_decode(
            bs,
            actual_bs,
            block_tables,
            seq_lens,
            self._decode_tokens_per_req,
            targets={
                gid: (*pair, self.leaves[gid].decode_seq_lens_floor)
                for gid, pair in targets.items()
                if pair is not None
            },
            req_pool_indices=req_pool_indices,
            **repeat_kwargs,
        )
        return targets

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        block_tables: Mapping[str, torch.Tensor],
        **kwargs,
    ) -> None:
        """Capture seeding: the idle fill over the same stacks replay
        refreshes, then each leaf's own capture hook (the leaf default is
        its idle refresh; FlashMLA installs its recorded tile schedule)."""
        layout = kwargs.get("verify_layout")
        packed_kwargs = self._packed_metadata_kwargs(layout)
        self.sparse_topk.clear()
        if not forward_mode.is_decode_or_idle():
            raise NotImplementedError(
                f"{type(self).__name__} CUDA graphs record decode only, got {forward_mode}"
            )
        self._prefill_request_layout = None
        # The idle arm of the refresh replay runs, so capture compiles the
        # kernel replay launches.
        self._fill_decode_stacks(
            bs, 0, block_tables, seq_lens, req_pool_indices=req_pool_indices
        )
        self._decode_request_offset = 0
        self._refresh_decode_locations(bs, seq_lens)
        for gid, leaf in self.leaves.items():
            leaf.init_forward_metadata_capture_cuda_graph(
                bs, seq_lens, self.stacks.table(gid, bs), **packed_kwargs
            )
            leaf.set_request_slots(req_pool_indices[:bs])

    # ------------------------------------------------------------------
    # Draft write locations (the drafters' in-graph slot math)
    # ------------------------------------------------------------------

    def _draft_history_index(self) -> int:
        """Stack index of the full-history group the draft chain writes.

        The multi-step drafters commit their KV along the full-history
        table; a pool without one serves a single group, which then IS the
        history.
        """
        gid = self.geometry.full_history_group_id
        if gid is not None and gid in self.leaves:
            return self.stacks.index(gid)
        if len(self.leaves) == 1:
            return 0
        raise RuntimeError(
            f"{type(self).__name__}: no full-history group among {self.group_ids} "
            "to derive draft write locations from"
        )

    def draft_history_view(self) -> DraftHistoryView:
        """The address-stable full-history table for in-graph draft consumers.

        The multi-step drafters resolve their KV write slots inside the
        captured graph (inputs derive from verify's in-graph accept lengths),
        so their kernels record this table's address at capture; the router
        owns the storage and its refresh rewrites it in place each round.

        The tensor is the group's FULL contiguous table in the stack
        (``[max_bs, stack_max_num_pages]``, batch-ordered): the slot kernels
        assume row-major contiguity. Columns past the group's own
        ``max_num_pages`` are null pages by the fill contract and resolve to
        the dummy slot 0; ``max_tokens`` is the
        group's real per-request capacity, the bound block drafters clamp
        their prefix against.
        """
        i = self._draft_history_index()
        gid = self.group_ids[i]
        # Host-side spec, never ``int(self.stacks.page_sizes[i])``: the block
        # drafters call this inside the captured graph, where a device->host
        # read is a stream-capture violation.
        return DraftHistoryView(
            table=self.stacks.tables[i],
            page_size=self.stacks.group_kernel_page_size(gid),
            max_tokens=self.stacks.group_capacity_tokens(gid),
        )

    def draft_write_locations_uniform(
        self, out: torch.Tensor, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Scratch-buffer slot resolve over the full-history table (side
        writes that must not clobber the published step window)."""
        if out.dtype != GROUP_WRITE_SLOT_DTYPE:
            raise ValueError("draft write slots require an int64 destination")
        view = self.draft_history_view()
        if view.table.is_cuda or view.table.device.type == "npu":
            from tokenspeed.runtime.execution.cache_loc_kernel import (
                compute_out_cache_loc_uniform,
            )

            compute_out_cache_loc_uniform(
                out_cache_loc_ptr=out,
                uniform_input_length=num_tokens,
                cache_start=cache_start,
                page_table=view.table,
                page_size=view.page_size,
            )
            return out
        # CPU reference (unit tests): same slot rule, overflow/holes -> 0.
        bs = cache_start.shape[0]
        steps = torch.arange(num_tokens, dtype=torch.int64, device=view.table.device)
        pos = cache_start.to(torch.int64).unsqueeze(1) + steps
        max_num_pages = view.table.shape[1]
        page_idx = (pos // view.page_size).clamp_max(max_num_pages - 1)
        overflow = (pos // view.page_size) >= max_num_pages
        pages = view.table[:bs].to(torch.int64).gather(1, page_idx)
        locs = pages * view.page_size + pos % view.page_size
        locs = torch.where(overflow | (pages <= 0), torch.zeros_like(locs), locs)
        out[: bs * num_tokens].copy_(locs.reshape(-1))
        return out

    def publish_draft_step_locations(
        self, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Publish this draft step's KV write window: ``num_tokens`` slots
        per request starting at ``cache_start``, for every routed group.

        The drafters declare the window (they own the step semantics — the
        Eagle chain's one advancing slot, MTP's re-anchored k-window, the
        DFLASH block); the math and the address-stable storage live here.
        Captured-graph friendly: the same fused launch the decode refresh
        records, over the same location stack, so ``write_locations`` /
        the leaf forwards read the step's slots at recorded addresses.

        Returns the full-history group's ``[bs * num_tokens]`` view (the
        block drafters hand it to their fused prep kernels).
        """
        bs = cache_start.shape[0]
        # The device kernel rewrites the slots without bumping their Torch version.
        self.sparse_topk.write_slots.clear()
        self.stacks.compute_window_locations(bs, cache_start, num_tokens)
        self._decode_request_offset = 0
        self._publish_decode_locations(bs, num_tokens)
        i = self._draft_history_index()
        return self.stacks.decode_locs[i, : bs * num_tokens]

    def mask_draft_write_locations(self, missing: torch.Tensor) -> None:
        # All published group views alias this stack, including index-K writers.
        self.stacks.decode_locs[:, : missing.numel()].masked_fill_(missing[None, :], 0)

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        """Eagle chain step: republish the leaves' seq_lens, in-graph.

        Deliberately seq-lens-only: Eagle's step-0 rejected-tail correction
        fires this BEFORE the step-0 attention has consumed the verify-shaped
        write window, so window publication stays an explicit drafter-loop
        call (:meth:`publish_draft_step_locations`)."""
        for leaf in self.leaves.values():
            leaf.advance_draft_forward_metadata(seq_lens)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        """Vanilla MTP re-anchor: seq_lens become the committed frontier,
        in-graph. Seq-lens-only like :meth:`advance_draft_forward_metadata`;
        the drafter publishes its k-window explicitly. Each leaf's own hook
        decides whether the k-row window needs more than the seq_lens edit
        (the leaf default is that edit; DSA re-expands its per-token rows)."""
        for leaf in self.leaves.values():
            leaf.update_draft_forward_metadata(frontier)

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        for leaf in self.leaves.values():
            leaf.fill_block_decode_seq_lens(bs, block_seq_lens)

    @contextmanager
    def override_num_extends(self, num_extends: int):
        with ExitStack() as stack:
            for leaf in self.leaves.values():
                stack.enter_context(leaf.override_num_extends(num_extends))
            yield

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        return all(
            leaf.supports_narrowed_draft_decode(forward_mode)
            for leaf in self.leaves.values()
        )

    def cache_placement(self, layer):
        return self._leaf_for(layer).cache_placement(layer)

    def takes_owned_decode_topk(self, layer):
        # Offloaded layers read prepared hot rows of the scheduler slots.
        if self._offload_adapter is not None and self._offload_adapter.offloads_layer(
            layer.layer_id
        ):
            return False
        return self._leaf_for(layer).takes_owned_decode_topk(layer)

    def projects_decode_values(self, layer, **sizes):
        if self._offload_adapter is not None and self._offload_adapter.offloads_layer(
            layer.layer_id
        ):
            return False
        return self._leaf_for(layer).projects_decode_values(layer, **sizes)

    def dcp_decode_query_rider(self, layer, q):
        if not self.takes_owned_decode_topk(layer):
            return None
        return self._leaf_for(layer).dcp_decode_query_rider(layer, q)

    def reads_fp8_kv_scales(self, layer):
        return self._leaf_for(layer).reads_fp8_kv_scales(layer)

    def gates_decode_output(self, layer):
        return self._leaf_for(layer).gates_decode_output(layer)

    def can_prepare_cached_extend(self, layer):
        return self._offload_adapter is None and self._leaf_for(
            layer
        ).can_prepare_cached_extend(layer)

    def decode_kv_view(self, layer, token_to_kv_pool):
        return self._leaf_for(layer).decode_kv_view(layer, token_to_kv_pool)

    def query_dtype(self, layer, forward_mode, activation):
        return self._leaf_for(layer).query_dtype(layer, forward_mode, activation)

    @break_point
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool: CachePool,
        forward_mode: ForwardMode,
        bs: int,
        save_kv_cache: bool,
        record_kv_cache: bool | None = None,
        **kwargs,
    ):
        # No ambient-ctx override: a MIXED round's halves pass sub-context modes this must honor.
        assert not save_kv_cache, _PREWRITTEN
        leaf = self._leaf_for(layer)
        layout = self._verify_layout
        if layout is not None:
            kwargs["verify_layout"] = layout
        if self._offload_adapter is not None and "topk_indices" in kwargs:
            kwargs["topk_indices"] = self._offload_adapter.read_indices(
                layer, kwargs["topk_indices"]
            )
        out_cache_loc = self.forward_write_locations(layer, forward_mode)
        with self.record_pd_cache_step(
            forward_mode, writes_in_call=False, record_kv_cache=record_kv_cache
        ):
            if forward_mode.is_decode():
                return leaf.forward_decode(
                    q,
                    k,
                    v,
                    layer,
                    out_cache_loc,
                    token_to_kv_pool,
                    bs,
                    **kwargs,
                )
            return leaf.forward_extend(
                q,
                k,
                v,
                layer,
                out_cache_loc,
                token_to_kv_pool,
                bs,
                forward_mode=forward_mode,
                **kwargs,
            )

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        token_to_kv_pool,
        bs,
        save_kv_cache: bool,
        **kwargs,
    ):
        """Composite hosts (hybrid GDN/KDA) dispatch decode directly."""
        assert not save_kv_cache, _PREWRITTEN
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        leaf = self._leaf_for(layer)
        layout = self._verify_layout
        if layout is not None:
            kwargs["verify_layout"] = layout
        if self._offload_adapter is not None and "topk_indices" in kwargs:
            kwargs["topk_indices"] = self._offload_adapter.read_indices(
                layer, kwargs["topk_indices"]
            )
        out_cache_loc = self.forward_write_locations(layer, ForwardMode.DECODE)
        return leaf.forward_decode(
            q,
            k,
            v,
            layer,
            out_cache_loc,
            token_to_kv_pool,
            bs,
            **kwargs,
        )

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        token_to_kv_pool,
        bs,
        save_kv_cache: bool,
        forward_mode=None,
        **kwargs,
    ):
        """Composite hosts dispatch extend directly."""
        assert not save_kv_cache, _PREWRITTEN
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        leaf = self._leaf_for(layer)
        out_cache_loc = self.forward_write_locations(layer, ForwardMode.EXTEND)
        return leaf.forward_extend(
            q,
            k,
            v,
            layer,
            out_cache_loc,
            token_to_kv_pool,
            bs,
            forward_mode=forward_mode,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Single-group model-side surface (the MLA family's model code reads the
    # leaf's metadata and chunked prefill directly)
    # ------------------------------------------------------------------

    @property
    def chunked_prefill_metadata(self):
        return self._sole_leaf("chunked_prefill_metadata").chunked_prefill_metadata

    @property
    def forward_decode_metadata(self):
        return self._sole_leaf("forward_decode_metadata").forward_decode_metadata

    @property
    def forward_prefill_metadata(self):
        return self._sole_leaf("forward_prefill_metadata").forward_prefill_metadata

    @property
    def supports_mla_projected_value_decode(self) -> bool:
        return all(
            getattr(leaf, "supports_mla_projected_value_decode", False)
            for leaf in self.leaves.values()
        )

    @property
    def supports_layer_sliding_window(self) -> bool:
        # A window dropped by any leaf is a window dropped, so this is all().
        return bool(self.leaves) and all(
            leaf.supports_layer_sliding_window for leaf in self.leaves.values()
        )

    @property
    def supports_layer_window_sink(self) -> bool:
        # A sink dropped by any leaf is a sink dropped, as for the window.
        return bool(self.leaves) and all(
            leaf.supports_layer_window_sink for leaf in self.leaves.values()
        )

    @property
    def supports_draft_forward_batch_invariance(self) -> bool:
        # Bitwise DFLASH requires invariant decode in every cache group.
        return bool(self.leaves) and all(
            leaf.supports_draft_forward_batch_invariance
            for leaf in self.leaves.values()
        )

    @property
    def data_type(self):
        return self._sole_leaf("data_type").data_type

    @property
    def max_context_len(self) -> int:
        # Every leaf sizes from the one config.context_len; any leaf answers.
        return next(iter(self.leaves.values())).max_context_len

    def forward_extend_chunked(self, *args, **kwargs):
        return self._sole_leaf("forward_extend_chunked").forward_extend_chunked(
            *args, **kwargs
        )

    def read_prefix_history(self, *args, **kwargs):
        return self._sole_leaf("read_prefix_history").read_prefix_history(
            *args, **kwargs
        )

    def forward_sparse_prefill(self, *args, **kwargs):
        return self._sole_leaf("forward_sparse_prefill").forward_sparse_prefill(
            *args, **kwargs
        )

    # ------------------------------------------------------------------
    # DSA query-shard surface: a sparse-attention model's own top-k over KVP
    # pages reads the sharded extend's request groups and gathers each
    # group's index-K history through the leaf (``docs/design/unified_path.md``,
    # "Query context parallelism").
    # ------------------------------------------------------------------

    def require_query_shard_metadata(self):
        return self._sole_leaf(
            "require_query_shard_metadata"
        ).require_query_shard_metadata()

    def gather_history_index_k(self, layer_id: int, token_to_kv_pool, group):
        return self._sole_leaf("gather_history_index_k").gather_history_index_k(
            layer_id, token_to_kv_pool, group
        )

    def gather_history_index_k_pages(self, layer_id: int, token_to_kv_pool, group):
        return self._sole_leaf(
            "gather_history_index_k_pages"
        ).gather_history_index_k_pages(layer_id, token_to_kv_pool, group)

    def history_prefill_plan(self):
        return self._sole_leaf("history_prefill_plan").history_prefill_plan()

    # DSA KVP prefill: top-k over KVP pages tiles by the leaf's planned owned width.

    def prefill_index_columns(self) -> int | None:
        return self._sole_leaf("prefill_index_columns").prefill_index_columns()

    # ------------------------------------------------------------------
    # DSA KPool surface (GLM-5.3-Flash): the model drives the leaf's pooled
    # indexing runtime through the router.
    # ------------------------------------------------------------------

    def require_kpool_runtime(self):
        return self._sole_leaf("require_kpool_runtime").require_kpool_runtime()

    def kpool_prefill_page_table(self, num_requests: int):
        return self._sole_leaf("kpool_prefill_page_table").kpool_prefill_page_table(
            num_requests
        )

    def kpool_decode_page_table(self, row_start: int, num_requests: int):
        return self._sole_leaf("kpool_decode_page_table").kpool_decode_page_table(
            row_start, num_requests
        )
