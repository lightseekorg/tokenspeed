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

"""QSA cache-table metadata and target verification, independent of attention."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.qsa import (
    qwen4_exp_qsa_block_topk_auto_plan,
    qwen4_exp_qsa_block_topk_check_plan,
)
from tokenspeed_kernel.ops.metadata.decode_tables import update_slot_block_tables
from tokenspeed_kernel.workspace import persistent_workspace_region

from tokenspeed.runtime.engine.scheduler_utils import SlotBlockTable
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import get_is_cuda_graph_phase
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    GraphStateCommit,
    reject_bounded_replay,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
    GroupTableSpec,
    GroupTableStacks,
)
from tokenspeed.runtime.layers.attention.backends.support import CudaGraphSupport
from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.qsa import QSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
)
from tokenspeed.runtime.layers.attention.qsa.verify_state import QSAVerifyState
from tokenspeed.runtime.utils.env import envs

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tokenspeed_kernel.ops.attention.qsa import QSATopKAutoPlan

    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool


@dataclass(frozen=True)
class QSAIndexerMetadata:
    """One invocation's request lengths and stable raw cache-group tables."""

    seq_lens: torch.Tensor
    extend_seq_lens: torch.Tensor | None
    queries_per_request: int | None
    qsa_block_table: torch.Tensor
    recent_block_table: torch.Tensor


def qsa_indexer_table_specs(
    cache_pool: CachePool, max_context_len: int
) -> tuple[GroupTableSpec, ...]:
    """Validate one cache view's compressed and recent QSA groups for the indexer's
    tables and the write slots ``qwen4_exp_qsa_prepare_metadata`` emits for them."""
    groups = (QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP)
    local_groups = {
        field.group_id
        for field in cache_pool.arena.plan.fields
        if field.group_id in groups
        and cache_field_layer_id(field.field_id) in cache_pool.field_layer_range
    }
    if local_groups != set(groups):
        raise RuntimeError(
            "QSA indexer cache view requires compressed and recent fields"
        )
    specs = {spec.group_id: spec for spec in cache_pool.arena.cache_group_specs}
    return tuple(
        GroupTableSpec(
            group_id=gid,
            block_granularity=specs[gid].block_granularity,
            kernel_page_size=specs[gid].block_granularity,
            max_num_pages=(max_context_len + specs[gid].block_granularity - 1)
            // specs[gid].block_granularity,
            atom_pages_per_block=cache_pool.atom_pages_per_block(
                gid, specs[gid].block_granularity, write_slot_dtype=torch.int64
            ),
        )
        for gid in groups
    )


class _QSAGraphStateCommit:
    """In-graph QSA verify commit bound to one captured decode bucket."""

    def __init__(
        self,
        backend: QSAIndexerBackend,
        *,
        bs: int,
        generation: int,
    ) -> None:
        self._backend = backend
        self._bs = bs
        self._generation = generation

    def prepare_replay(self) -> None:
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "QSA GraphStateCommit binding is stale after backend rebind or reset"
            )

    @contextmanager
    def during_draft(self, accepted_lengths: torch.Tensor):
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "QSA GraphStateCommit binding is stale after backend rebind or reset"
            )
        if accepted_lengths.shape[0] != self._bs:
            raise ValueError(
                f"in-graph QSA commit expected {self._bs} accepted lengths, "
                f"got {accepted_lengths.shape[0]}"
            )
        if self._backend._verify_state is None:
            raise RuntimeError("QSA in-graph commit requires target verify state")
        self._backend._verify_state.commit_after_mtp_verify_in_graph(accepted_lengths)
        yield


class QSAIndexerBackend(AttentionBackend):
    """Prepare the two indexer cache groups once for all local QSA layers."""

    # The indexer's break runs request-shaped writes eagerly and slices padded
    # token rows before building its live QSA layout.
    cuda_graph_support = CudaGraphSupport(prefill_graph=True)
    cache_consumer_attn_kinds = frozenset({"full_history", "sliding_window"})
    # Scheduler-rebuilt slot-indexed QSA block tables; never copied into
    # retraction snapshots (import_slot_state invalidates host mirrors).
    token_derived_slot_state: tuple[str, ...] = ("_slot_block_tables",)

    def __init__(self, config: AttnConfig, full_attn_backend: CacheGroupRouter) -> None:
        super().__init__(config, config.component(SoftmaxAttnConfig))
        self._config = config
        self.full_attn_backend = full_attn_backend
        self.max_context_len = int(config.context_len)
        self._table_specs: tuple[GroupTableSpec, ...] = ()
        self._tables: GroupTableStacks | None = None
        self._seq_lens: torch.Tensor | None = None
        self._decode_views: dict[int, QSAIndexerMetadata] = {}
        self.forward_extend_metadata: QSAIndexerMetadata | None = None
        self.forward_decode_metadata: QSAIndexerMetadata | None = None
        self._active_metadata: QSAIndexerMetadata | None = None
        self._verify_state: QSAVerifyState | None = None
        self._decode_page_counts: tuple[int, ...] | None = None
        self._topk_plans: dict[tuple[int, int, int], QSATopKAutoPlan | None] = {}
        self._qsa_config = config.component(QSAConfig)
        self._capture_graph_variant: str | None = None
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
        self._graph_state_generation: int = 0

    def _state_region(self):
        pool = self.cache_pool
        adapter = (
            None if pool is None else getattr(pool.arena, "memory_saver_adapter", None)
        )
        if adapter is None:
            return persistent_workspace_region()
        return adapter.named_region("attention_state")

    def _clear_slot_tables(self) -> None:
        self._slot_block_tables = None
        self._slot_table_views = ()
        self._slot_table_objs = ()
        self._all_slot_tables_result = MappingProxyType({})
        self._slot_table_fast_cache = None
        self._slot_table_host = None
        self._slot_table_adm = None
        self._slot_table_dirty_lo = None
        self._slot_table_dirty_hi = None

    def _table_specs_for(self, cache_pool: CachePool) -> tuple[GroupTableSpec, ...]:
        """Validate this view's indexer groups without publishing any state."""
        return qsa_indexer_table_specs(cache_pool, self.max_context_len)

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        self._table_specs_for(cache_pool)

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        already_bound = self.cache_pool is cache_pool
        self._topk_plans.clear()
        super()._publish_cache_pool(cache_pool)
        if already_bound:
            return
        self._table_specs = self._table_specs_for(cache_pool)
        self._clear_slot_tables()
        self._decode_page_counts = None
        self._graph_state_generation += 1
        if not self.is_draft and self.spec_num_tokens > 1:
            self._verify_state = QSAVerifyState(self._config, cache_pool)

    def _topk_plan(self, bs: int, query_tokens: int) -> QSATopKAutoPlan | None:
        max_logits_bytes = envs.TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB.get() << 20
        key = (bs, query_tokens, max_logits_bytes)
        if key not in self._topk_plans:
            self._topk_plans[key] = self._compute_topk_plan(
                bs, query_tokens, max_logits_bytes=max_logits_bytes
            )
        return self._topk_plans[key]

    def _compute_topk_plan(
        self, bs: int, query_tokens: int, *, max_logits_bytes: int
    ) -> QSATopKAutoPlan | None:
        qsa = self._qsa_config
        if (
            qsa is None
            or self.cache_pool is None
            or self.is_draft
            or self.spec_num_tokens != 4
            or self.dtype != torch.bfloat16
            or query_tokens != 4 * bs
        ):
            return None
        table_spec = next(
            spec
            for spec in self._table_specs
            if spec.group_id == QWEN4_EXP_QSA_CACHE_GROUP
        )
        num_blocks = table_spec.max_num_pages * qsa.compressed_page_size
        key_slots = (
            self.cache_pool.arena.plan.group(QWEN4_EXP_QSA_CACHE_GROUP).page_count
            * qsa.compressed_page_size
        )
        return qwen4_exp_qsa_block_topk_auto_plan(
            rows=query_tokens,
            num_q_heads=qsa.index_n_heads,
            head_dim=qsa.index_head_dim,
            key_slots=key_slots,
            num_blocks=num_blocks,
            page_size=qsa.compressed_page_size,
            block_topk=qsa.block_topk,
            queries_per_request=self.spec_num_tokens,
            max_partial_bytes=32 * 1024 * 1024,
            max_logits_bytes=max_logits_bytes,
        )

    def decode_graph_capture_variants(
        self, variant: str, bs: int, query_tokens: int
    ) -> tuple[str, ...]:
        if envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() != "auto":
            return (variant,)
        plan = self._topk_plan(bs, query_tokens)
        if plan is None or not plan.needs_dual_decode_graph():
            return (variant,)
        return (variant, f"{variant}:qsa_logits")

    def resolve_topk_capture(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        page_table: torch.Tensor,
        request_indices: torch.Tensor,
        complete_blocks: torch.Tensor,
        *,
        page_size: int,
        block_topk: int,
        queries_per_request: int | None,
        max_partial_bytes: int,
    ) -> str | None:
        variant = self._capture_graph_variant
        if (
            self.is_draft
            or variant is None
            or envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() != "auto"
        ):
            return None
        plan = self._topk_plan(query.shape[0] // 4, query.shape[0])
        force_logits = variant.endswith(":qsa_logits")
        if plan is None:
            if force_logits:
                raise RuntimeError(f"QSA logits graph {variant!r} was not planned")
            return None
        qwen4_exp_qsa_block_topk_check_plan(
            plan,
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=max_partial_bytes,
        )
        if plan.needs_dual_decode_graph():
            return "logits" if force_logits else "stream"
        if force_logits:
            raise RuntimeError(f"QSA logits capture is invalid for {variant}")
        return None

    def decode_graph_replay_variant(
        self, variant: str, bs: int, query_tokens: int
    ) -> str:
        if (
            envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() != "auto"
            or not self._decode_page_counts
        ):
            return variant
        plan = self._topk_plan(bs, query_tokens)
        if (
            plan is not None
            and plan.needs_dual_decode_graph()
            and plan.path(self._decode_page_counts) == "logits"
        ):
            return f"{variant}:qsa_logits"
        return variant

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        """Allocate target staging for this capacity and return its byte count."""
        if self._verify_state is None:
            return 0
        return self._verify_state.preallocate_verify_workspace(max_bs, draft_token_num)

    def verify_staging_buffers(
        self, layer_id: int, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return this local layer's key, position, logical-position and slot views."""
        if self._verify_state is None:
            raise RuntimeError(
                "QSA staging requires a speculative target indexer backend"
            )
        return self._verify_state.verify_staging_buffers(layer_id, bs)

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Bind an in-graph QSA verify commit for one captured decode bucket."""
        if (
            self.is_draft
            or self.spec_num_tokens <= 1
            or self._verify_state is None
            or not self._verify_state.can_commit_in_graph(bs)
        ):
            return None
        return _QSAGraphStateCommit(
            self, bs=bs, generation=self._graph_state_generation
        )

    def commit_after_mtp_verify(
        self, accepted_lengths: torch.Tensor, *, num_extends: int
    ) -> None:
        """Commit accepted decode rows, excluding the leading extend requests."""
        if self._verify_state is not None:
            self._verify_state.commit_after_mtp_verify(
                accepted_lengths, num_extends=num_extends
            )

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        if not self._table_specs:
            raise RuntimeError(
                "QSA cache pool must be bound before metadata allocation"
            )
        if self._tables is None:
            # The indexer reads the physical page tables. Its metadata kernel
            # writes compressed and recent locations into separate typed buffers.
            with self._state_region():
                self._tables = GroupTableStacks(
                    self._table_specs,
                    max_bs=max_bs,
                    max_tokens_per_req=self.spec_num_tokens,
                    max_extend_tokens=0,
                    device=self.device,
                )
                self._seq_lens = torch.empty(
                    max_bs, dtype=torch.int32, device=self.device
                )
        elif self._tables.max_bs != max_bs:
            raise RuntimeError("QSA metadata capacity cannot change after allocation")
        incremental_slot_count = int(kwargs.get("incremental_slot_count", 0))
        if incremental_slot_count > 0:
            self.init_incremental_slot_tables(
                incremental_slot_count,
                max_tokens_per_req=int(
                    kwargs.get("max_tokens_per_req", self.spec_num_tokens)
                ),
                overlap_schedule_depth=int(kwargs.get("overlap_schedule_depth", 0)),
            )

    def init_incremental_slot_tables(
        self,
        num_slots: int,
        *,
        max_tokens_per_req: int | None = None,
        overlap_schedule_depth: int = 0,
    ) -> None:
        """Allocate persistent slot-indexed tables for incremental decode uploads."""
        device_type = torch.device(self.device).type
        if (
            device_type not in ("cuda", "cpu")
            or num_slots <= 0
            or not self._table_specs
        ):
            return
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
            for spec in self._table_specs
        )
        # Align row width to 16 int32s (64 B) for coalesced slot loads and
        # constant stride alignment in Triton's decode-table kernel.
        max_blocks = ((max_blocks + 15) // 16) * 16
        num_groups = len(self._table_specs)
        group_ids = tuple(spec.group_id for spec in self._table_specs)
        if self._slot_block_tables is not None and tuple(
            self._slot_block_tables.shape
        ) == (num_groups, num_slots, max_blocks):
            return
        with self._state_region():
            self._slot_block_tables = torch.zeros(
                (num_groups, num_slots, max_blocks),
                dtype=torch.int32,
                device=self.device,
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
            dict(zip(group_ids, self._slot_table_objs, strict=True))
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

    def _update_host_decode_page_counts(
        self, bs: int, spans: np.ndarray | None
    ) -> None:
        """Refresh host compressed-cache page counts for MTP dual-graph top-k."""
        if (
            self.is_draft
            or self.spec_num_tokens != 4
            or bs == 0
            or envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() != "auto"
        ):
            self._decode_page_counts = None
            return
        if (
            spans is None
            or not isinstance(spans, np.ndarray)
            or spans.shape != (bs, 2)
            or spans[:, 0].any()
        ):
            self._decode_page_counts = None
            return
        self._decode_page_counts = tuple(spans[:, 1].tolist())

    def prepare_incremental_decode_tables(
        self, forward_op, admission_ids
    ) -> Mapping[str, SlotBlockTable]:
        """Incrementally upload changed QSA compressed/recent block tables into slots."""
        if (
            self._slot_block_tables is None
            or admission_ids is None
            or not self._table_specs
        ):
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
        group_ids = tuple(spec.group_id for spec in self._table_specs)

        # Zero-delta steady-state fast path via contiguous buffer memcmp.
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
                # Spans are unchanged byte-for-byte; refresh cached page counts
                # only when MTP dual-graph top-k selection can inspect them.
                if (
                    not self.is_draft
                    and self.spec_num_tokens == 4
                    and envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() == "auto"
                ):
                    self._decode_page_counts = fast_cache[3]
                return self._all_slot_tables_result

        num_slots = int(self._slot_block_tables.shape[1])
        max_blocks = int(self._slot_block_tables.shape[2])
        if bs == 1:
            if slots_tuple[0] < 0 or slots_tuple[0] >= num_slots:
                return {}
        else:
            if min(slots_tuple) < 0 or max(slots_tuple) >= num_slots:
                return {}
            if len(set(slots_tuple)) != bs:
                return {}

        windows_map = (
            windows_raw
            if all(gid in windows_raw for gid in group_ids)
            else {str(k): v for k, v in windows_raw.items()}
        )
        spans_map = (
            spans_raw
            if all(gid in spans_raw for gid in group_ids)
            else {str(k): v for k, v in spans_raw.items()}
        )

        runs: list[tuple[int, int, int, int, int]] = []
        val_segments: list[np.ndarray] = []
        total_vals = 0
        result: dict[str, SlotBlockTable] = {}
        fast_entries: list[tuple] = []
        can_fast_cache = True

        for g, gid in enumerate(group_ids):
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

                # Clear previously non-zero columns outside [cur_lo, cur_hi)
                # (handles sliding-window release on qwen4_exp_qsa_recent and shrink).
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

        self._update_host_decode_page_counts(
            bs, spans_map.get(QWEN4_EXP_QSA_CACHE_GROUP)
        )
        if len(result) == len(group_ids):
            self._slot_table_fast_cache = (
                (
                    slots_tuple,
                    adms_tuple,
                    tuple(fast_entries),
                    self._decode_page_counts,
                )
                if can_fast_cache and len(fast_entries) == len(group_ids)
                else None
            )
            return self._all_slot_tables_result
        self._slot_table_fast_cache = None
        return result

    def supports_in_graph_decode_refresh(self) -> bool:
        """Whether QSA indexer decode metadata can refresh in-graph from slot tables."""
        return (
            torch.device(self.device).type == "cuda"
            and self._slot_block_tables is not None
            and self._tables is not None
            and self._seq_lens is not None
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
        """Refresh QSA compressed/recent tables and clamped seq_lens in one launch."""
        del stopped
        if not self.supports_in_graph_decode_refresh():
            raise RuntimeError(
                "QSAIndexerBackend.refresh_decode_metadata_in_graph requires "
                "initialized CUDA slot tables and metadata stacks"
            )
        floor = 1 if self.is_draft else self.spec_num_tokens
        self._tables.fill_decode_from_slot_tables(
            padded_bs,
            actual_bs_dev,
            self._slot_table_views,
            req_pool_indices[:padded_bs],
            seq_lens[:padded_bs],
            1,
            targets={
                QWEN4_EXP_QSA_CACHE_GROUP: (self._seq_lens[:padded_bs], None, floor)
            },
            max_columns=self._slot_block_tables.shape[2],
        )
        metadata = self._decode_views.get(padded_bs)
        if metadata is None:
            metadata = self._metadata(
                padded_bs,
                self._seq_lens[:padded_bs],
                None,
                self.max_context_len,
                self.spec_num_tokens,
            )
            self._decode_views[padded_bs] = metadata
        self.forward_decode_metadata = metadata
        self._active_metadata = None
        if not get_is_cuda_graph_phase():
            self._capture_graph_variant = None

    def warmup_decode_kernels(self) -> None:
        """Precompile QSA slot-table scatter, decode refresh, and verify commit kernels."""
        super().warmup_decode_kernels()
        if torch.device(self.device).type != "cuda":
            return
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
            if (
                self._tables is not None
                and self._seq_lens is not None
                and self._tables.max_bs >= 1
            ):
                max_blocks = int(self._slot_block_tables.shape[2])
                group_ids = tuple(spec.group_id for spec in self._table_specs)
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
                        for g, gid in enumerate(group_ids)
                    },
                )
                dummy_slots = torch.zeros((1,), dtype=torch.int64, device=self.device)
                dummy_lens = torch.ones((1,), dtype=torch.int32, device=self.device)
                floor = 1 if self.is_draft else self.spec_num_tokens
                targets = {QWEN4_EXP_QSA_CACHE_GROUP: (self._seq_lens[:1], None, floor)}
                self._tables.fill_decode(
                    1,
                    1,
                    slot_tables,
                    dummy_lens,
                    1,
                    targets=targets,
                    req_pool_indices=dummy_slots,
                )
                self._tables.fill_decode(
                    1,
                    0,
                    {},
                    dummy_lens,
                    1,
                    targets=targets,
                    req_pool_indices=dummy_slots,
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
        if self._verify_state is not None:
            self._verify_state.warmup_commit_kernel()

    def _fill_tables(
        self, bs: int, actual_bs: int, block_tables: Mapping[str, torch.Tensor]
    ) -> None:
        if self._tables is None:
            raise RuntimeError("QSA metadata must be allocated before forward")
        if actual_bs > 0:
            missing = [gid for gid in self._tables.group_ids if gid not in block_tables]
            if missing:
                raise RuntimeError(f"QSA indexer is missing cache groups {missing}")
            if any(block_tables[gid].ndim != 2 for gid in self._tables.group_ids):
                raise RuntimeError("QSA indexer requires two-dimensional block tables")
            if any(block_tables[gid].shape[1] == 0 for gid in self._tables.group_ids):
                raise RuntimeError("QSA indexer requires nonempty block-table columns")
        self._tables.fill(bs, actual_bs, block_tables)

    def _metadata(
        self,
        bs: int,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor | None,
        max_seq_len: int,
        queries_per_request: int | None,
    ) -> QSAIndexerMetadata:
        # The host bound covers prefix + new tokens, not just this chunk.
        # Keep the persistent allocation intact; only this invocation's view
        # is shortened. Decode passes the capacity to preserve graph shapes.
        table = self._tables.table(QWEN4_EXP_QSA_CACHE_GROUP, bs)
        granularity = next(
            spec.block_granularity
            for spec in self._table_specs
            if spec.group_id == QWEN4_EXP_QSA_CACHE_GROUP
        )
        columns = max(1, (max_seq_len + granularity - 1) // granularity)
        return QSAIndexerMetadata(
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            queries_per_request=queries_per_request,
            qsa_block_table=table[:, :columns],
            recent_block_table=self._tables.table(QWEN4_EXP_QSA_RECENT_CACHE_GROUP, bs),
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
        **kwargs,
    ) -> None:
        reject_query_shard(query_shard, "QSAIndexerBackend")
        del req_pool_indices, extend_prefix_lens
        del extend_prompt_lens_cpu, extend_with_prefix, kwargs
        reject_bounded_replay(extend_replay_lens_cpu, "QSAIndexerBackend")
        if not (forward_mode.is_extend_or_mixed() or forward_mode.is_idle()):
            raise RuntimeError("QSA decode metadata uses refresh_decode_metadata")
        self._fill_tables(bs, 0 if forward_mode.is_idle() else bs, block_tables)
        # Keep this slot independent: draft extend init is followed by a decode
        # refresh before the first (still extend-shaped) model invocation.
        lengths = extend_seq_lens[:num_extends]
        if num_extends < bs:
            lengths = torch.cat(
                (
                    lengths,
                    torch.full_like(seq_lens[num_extends:bs], self.spec_num_tokens),
                )
            )
        max_seq_len = self.max_context_len
        queries_per_request = None
        if bs > 0:
            # The scheduler already supplies host query lengths. Never infer
            # equal request runs from divisibility of the total row count.
            if num_extends == 0:
                queries_per_request = self.spec_num_tokens
            else:
                host_lengths = extend_seq_lens_cpu[:num_extends]
                width = int(host_lengths[0])
                if (
                    width > 0
                    and bool((host_lengths == width).all())
                    and (num_extends == bs or width == self.spec_num_tokens)
                ):
                    queries_per_request = width
        if bs > 0 and num_extends == bs:
            # All request lengths are already known on the host. Mixed batches
            # retain the capacity bound for their device-only decode lengths.
            max_seq_len = int(
                (
                    extend_prefix_lens_cpu[:num_extends]
                    + extend_seq_lens_cpu[:num_extends]
                ).max()
            )
        self.forward_extend_metadata = self._metadata(
            bs, seq_lens[:bs].clone(), lengths, max_seq_len, queries_per_request
        )
        self._active_metadata = None
        self._decode_page_counts = None
        self._capture_graph_variant = None

    def _live_decode_page_counts(
        self,
        bs: int,
        actual_bs: int,
        block_tables: Mapping[str, torch.Tensor],
    ) -> tuple[int, ...] | None:
        if (
            envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get() != "auto"
            or actual_bs == 0
            or not isinstance(block_tables, BatchBlockTables)
        ):
            return None
        plan = self._topk_plan(bs, 4 * bs)
        if plan is None or not plan.needs_dual_decode_graph():
            return None
        if (
            not block_tables.spans
            and QWEN4_EXP_QSA_CACHE_GROUP in block_tables.slot_tables
        ):
            # Slot-only views are reused. Incremental preparation refreshes
            # counts for this batch even when an override forces eager decode.
            return self._decode_page_counts
        spans = block_tables.spans[QWEN4_EXP_QSA_CACHE_GROUP]
        if spans.shape != (actual_bs, 2) or spans[:, 0].any():
            raise ValueError("QSA page spans must cover the full live cache history")
        return tuple(spans[:, 1].tolist())

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: Mapping[str, torch.Tensor],
        cuda_graph_variant: str | None = None,
        **kwargs,
    ) -> None:
        del kwargs
        self._capture_graph_variant = cuda_graph_variant
        if not forward_mode.is_decode_or_idle():
            raise RuntimeError("QSA refresh_decode_metadata serves decode only")
        if self._tables is None:
            raise RuntimeError("QSA metadata must be allocated before forward")
        floor = 1 if self.is_draft else self.spec_num_tokens
        slot_tables = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        uses_slot_tables = actual_bs > 0 and any(
            gid in slot_tables for gid in self._tables.group_ids
        )
        if uses_slot_tables:
            missing = [
                gid
                for gid in self._tables.group_ids
                if gid not in block_tables and gid not in slot_tables
            ]
            if missing:
                raise RuntimeError(f"QSA indexer is missing cache groups {missing}")
            self._tables.fill_decode(
                bs,
                actual_bs,
                block_tables,
                seq_lens,
                1,
                targets={QWEN4_EXP_QSA_CACHE_GROUP: (self._seq_lens[:bs], None, floor)},
                req_pool_indices=req_pool_indices,
            )
        else:
            self._fill_tables(bs, actual_bs, block_tables)
            torch.clamp_min(
                seq_lens[:bs],
                floor,
                out=self._seq_lens[:bs],
            )
        metadata = self._decode_views.get(bs)
        if metadata is None:
            metadata = self._metadata(
                bs,
                self._seq_lens[:bs],
                None,
                self.max_context_len,
                self.spec_num_tokens,
            )
            self._decode_views[bs] = metadata
        self.forward_decode_metadata = metadata
        self._active_metadata = None
        self._decode_page_counts = self._live_decode_page_counts(
            bs, actual_bs, block_tables
        )

    def page_counts_for_topk(
        self, ctx, num_rows: int, queries_per_request: int | None
    ) -> tuple[int, ...] | None:
        """Live compressed-cache page counts for a complete four-query verify."""
        counts = self._decode_page_counts
        if (
            counts is None
            or self.is_draft
            or self.spec_num_tokens != 4
            or not ctx.forward_mode.is_decode()
            or ctx.num_extends != 0
            or ctx.query_shard is not None
            or ctx.draft_narrowing is not None
            or queries_per_request != 4
            or num_rows != 4 * len(counts)
        ):
            return None
        return counts

    def metadata_for(self, forward_mode: ForwardMode) -> QSAIndexerMetadata:
        metadata = (
            self.forward_extend_metadata
            if forward_mode.is_extend_or_mixed()
            else self.forward_decode_metadata
        )
        if metadata is None:
            raise RuntimeError(f"QSA indexer has no {forward_mode} metadata")
        self._active_metadata = metadata
        return metadata

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        if self._seq_lens is None:
            raise RuntimeError("QSA draft metadata must be allocated before advancing")
        bs = seq_lens.shape[0]
        self._seq_lens[:bs].copy_(seq_lens)
        # Step zero computes logical positions before publishing its accepted
        # frontier. Its layout retains this tensor so the subsequent write mask
        # sees the frontier without recomputing the original verify window.
        active = self._active_metadata
        if active is not None and active is not self.forward_decode_metadata:
            active.seq_lens[:bs].copy_(seq_lens)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        self.advance_draft_forward_metadata(frontier)

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        self.advance_draft_forward_metadata(
            block_seq_lens[:bs].clamp(self.spec_num_tokens, self.max_context_len)
        )
