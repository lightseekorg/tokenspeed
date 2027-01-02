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

"""V4.1 FlatKV model-facing baseline.

The model owns projection, RMSNorm, RoPE and inverse output RoPE. This backend
owns logical-position resolution, all cache writes, and sparse selection. All
request history is in the four LCM groups; cross-layer scratch contains only
the current forward's selection and immutable query-address plans. Memory-only
writes need not have query rows. Decode/verify uses a fixed request-major token
window, including graph padding. Rejected suffix bytes stay invisible until
overwritten at their absolute positions; no backend-private rollback is needed.

Request indices below are BATCH TABLE ROWS, not request-pool slots. Obtain the
ordinary full-query inputs from query_metadata(mode); the CED decoder layers use
decoder_view() instead, the per-request tail of the same rows. A source must
select every query needed by its Reuse consumers. Compressor projections cover
the full canonical query window: request spans have consecutive positions, so
pair metadata is prepared once by direct row lookup.

Bounded replay: the SWA and compressor-tail groups are never prefix-cached. A
prefix hit re-feeds the cached prefix's last window (``extend_replay_lens``);
those rows regenerate SWA rows and tails into private pages, see SWA keys only
from the replay start, and never write the global/index rows the hit already
holds (``V41Metadata.global_write_floor``).
"""

import logging
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.mla._triton.dcp import normalize_dcp_partials
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (
    CompressorWrite,
    IndexSelection,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import retain_for_capture

from tokenspeed.runtime.distributed.comm_ops import all_gather, token_all_gather
from tokenspeed.runtime.engine.scheduler_utils import (
    CompactWindowTable,
    SlotBlockTable,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    break_point,
    scrub_padding_tail,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.support import CudaGraphSupport
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config
from tokenspeed.runtime.layers.attention.dcp.comm import (
    combine_attention_partials,
    gather_query_heads,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    resolve_cache_slots,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_COMPRESSOR_TAIL_GROUP_ID,
    V41_GLOBAL_R1_GROUP_ID,
    V41_GLOBAL_R2_GROUP_ID,
    V41_GROUP_GEOMETRY,
    V41_HEAD_DIM,
    V41_PREFILL_QUERY_TILE,
    V41_SWA_GROUP_ID,
    V41_WINDOW_SIZE,
    v41_table_widths,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_kvp import (
    PrefillIndexHistoryCache,
    gather_decode_history,
    gather_paged_history,
    index_history_reuse_bytes,
)
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
from tokenspeed.runtime.layers.attention.kv_cache.deepseek_v41 import (
    DeepseekV41CachePool,
)
from tokenspeed.runtime.layers.attention.prefill_head_exchange import (
    selected_prefill_with_head_exchange,
    should_exchange_prefill_heads,
)
from tokenspeed.runtime.layers.attention.query_partition import InterleavedQueryPlan
from tokenspeed.runtime.layers.paged_attention import QueryShardGather
from tokenspeed.runtime.utils.host_sync import allow_host_sync

# Initial long-prefill history threshold; the query-row minimum comes from
# dsv41.index_query_split_min_rows.
_INDEXER_PARTITION_MIN_HISTORY = 8192
# Bound per-launch MQA scoring / selection rows so >8K chunks stay below
# tensor-core power/thermal downclocking thresholds and limit scratch.
V41_INDEXER_MAX_QUERY_CHUNK = 8192


def _indexer_query_chunk_size(rows: int) -> int:
    return min(V41_INDEXER_MAX_QUERY_CHUNK, max(1, rows))


@dataclass(frozen=True)
class V41GroupedDecode:
    """Canonical grouped FP8 output for post-RoPE queries with unpadded heads."""

    heads: int
    inverse_rope: torch.Tensor


class V41CompressorPlan(NamedTuple):
    """Current-forward pair indices and addresses shared by all ratio-2 owners.

    Contains no projected inputs or request history. Decode storage is allocated
    at max_decode_bs * verify_width and refreshed in place before execution.
    """

    active: torch.Tensor
    pair_positions: torch.Tensor
    pair_requests: torch.Tensor
    previous: torch.Tensor
    read_slots: torch.Tensor
    write_slots: torch.Tensor

    @classmethod
    def allocate(cls, n: int, device: torch.device):
        return cls(
            torch.empty(n, dtype=torch.bool, device=device),
            *(torch.empty(n, dtype=torch.int64, device=device) for _ in range(5)),
        )

    def window(self, start: int, stop: int):
        """Slice canonical rows, rebasing predecessors without changing the parent.

        Prefix views retain every pointer for decode capture/replay. A mixed
        suffix owns only its rebased predecessor indices; addresses remain views.
        """
        plan = V41CompressorPlan(*(value[start:stop] for value in self))
        if start:
            plan = plan._replace(previous=(plan.previous - start).clamp_min(-1))
        return plan


@dataclass
class V41Metadata:
    block_tables: dict[str, torch.Tensor]
    positions: torch.Tensor
    request_indices: torch.Tensor
    request_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    num_extends: int
    swa_write_slots: torch.Tensor
    swa_read_slots: torch.Tensor | None
    swa_read_lens: torch.Tensor | None
    compressor: V41CompressorPlan
    # [bs] first position whose global/index rows this forward may write; rows
    # below it (a prefix hit's replay window) are read-only. None on decode.
    global_write_floor: torch.Tensor | None
    rope_positions: torch.Tensor | None = None


def _pinned_upload_allowed() -> bool:
    """Whether host metadata may reach the device through pinned staging.

    Freeing a pinned source after its asynchronous copy leaves a CUDA event
    that the pinned allocator's background thread queries. During a breakable
    capture that query lands in the next graph segment and invalidates it, so
    eager breaks then upload synchronously from pageable memory. Replays and
    eager forwards upload asynchronously.
    """
    return BreakableCapture.current() is None


class V41PrefillStage:
    """Shared bucket-sized coordinate buffers for all V4.1 prefill layers.

    Only the old SWA prefix can grow independently of the token bucket. Its
    gather reads the live slots and workspace addresses from the descriptor.
    """

    def __init__(self, device, capacity, ratios):
        # All integer fields share one backing so the bucket tail takes one fill.
        first_pair = 2 + int(1 in ratios)
        fields = first_pair + (6 if 2 in ratios else 0)
        self.rows = torch.empty((fields, capacity), device=device, dtype=torch.int64)
        self.positions, self.swa_slots = self.rows[:2].unbind()
        self.source_slots = self.rows[2] if 1 in ratios else None
        self.pair_rows = self.rows[first_pair:] if 2 in ratios else None
        self.pairs: V41CompressorPlan | None = None
        self.pair_slots: torch.Tensor | None = None
        if self.pair_rows is not None:
            self.pair_slots, *coordinates = self.pair_rows.unbind()
            self.pairs = V41CompressorPlan(
                self.rows.new_empty(capacity, dtype=torch.bool), *coordinates
            )
        self.descriptor = self.rows.new_empty(6)
        self.counts = self.descriptor[4:]
        self.live_rows = self.counts[1:]
        self._prefix_workspace = self.rows.new_empty(
            (1, V41_HEAD_DIM), dtype=torch.bfloat16
        )
        self.prefix = self._prefix_workspace[:0]
        self._prefix_slots = self.positions[:0]
        self._decoder_swa_workspace: weakref.ReferenceType[torch.Tensor] | None = None
        self.swa_current: torch.Tensor | None = None

    def decoder_swa_current(self, rows: int) -> torch.Tensor | None:
        """Borrow the captured decoder workspace for this many rows, if it fits."""
        ref = self._decoder_swa_workspace
        workspace = ref() if ref is not None else None
        if rows and BreakableCapture.current() is not None:
            # The decoder captures its widest bucket first. Each graph owns the
            # address it recorded, even if a later capture needs a larger one.
            if workspace is None or rows > workspace.shape[0]:
                workspace = self.rows.new_empty(
                    (rows, V41_HEAD_DIM), dtype=torch.bfloat16
                )
                self._decoder_swa_workspace = weakref.ref(workspace)
            retain_for_capture(workspace)
        if workspace is not None and rows <= workspace.shape[0]:
            return workspace[:rows]
        return None

    def refresh(
        self, meta, capacity, source_slots, pair_slots, prefix_slots, prefill_rows
    ):
        live = meta.positions.numel()
        if not live <= capacity <= self.rows.shape[1]:
            raise ValueError("V4.1 stage rows exceed the token bucket")
        sources = [meta.positions, meta.swa_write_slots]
        if source_slots is not None:
            sources.append(source_slots)
        if pair_slots is not None:
            plan = meta.compressor
            sources.extend((pair_slots, *plan[1:]))
            self.pairs.active[:live].copy_(plan.active)
            self.pairs.active[live:capacity].zero_()
        dst = self.rows[: len(sources)]
        if live:
            torch._foreach_copy_(list(dst[:, :live].unbind()), sources)
        dst[:, live:capacity].fill_(-1)
        count = prefix_slots.numel()
        if count > self._prefix_workspace.shape[0]:
            self._prefix_workspace = self._prefix_workspace.new_empty(
                (count, V41_HEAD_DIM)
            )
        self.prefix = self._prefix_workspace[:count]
        # The gather dereferences these after refresh returns. Retain them until
        # the next refresh and cover an allocator reuse on another CUDA stream.
        self._prefix_slots = prefix_slots.contiguous()
        stream = torch.cuda.current_stream(self.descriptor.device)
        self._prefix_slots.record_stream(stream)
        self._prefix_workspace.record_stream(stream)
        async_copy = _pinned_upload_allowed()
        host = torch.tensor(
            [
                self._prefix_slots.data_ptr(),
                self._prefix_workspace.data_ptr(),
                count,
                self._prefix_workspace.shape[0],
                prefill_rows,
                live,
            ],
            dtype=torch.int64,
            device="cpu",
            pin_memory=async_copy,
        )
        self.descriptor.copy_(host, non_blocking=async_copy)


class V41PrefillSpan(NamedTuple):
    """One request's consecutive query rows in a canonical prefill window."""

    request: int
    offset: int
    prefix: int
    count: int
    # First SWA key position a query may see. Ordinary rows look back 127
    # positions into their own retained rows; replayed rows and CED decoder
    # rows start at their window (bounded replay truncation).
    swa_prefix_begin: int


class V41RowPlan(NamedTuple):
    """Rows one layer's attention receives and rows it attends.

    ``source`` describes the hidden rows the layer is called with; a KV owner
    writes its global rows for all of them. ``query`` describes the rows the
    layer attends and returns; ``keep_rows`` gathers them out of the source
    rows, None when the two are the same window. Only the first CED decoder
    layer narrows: it projects the decoder's global KV from every encoder row
    and then attends the per-request tail only. Under model QCP the metadata
    stays full-window, source_shard/query_shard describe local ownership, and
    keep_rows indexes local source rows. Cache production still uses the full
    metadata, never a shard-relative prefix or compressor plan.
    """

    source: V41Metadata
    query: V41Metadata
    keep_rows: torch.Tensor | None
    source_shard: QueryShardPlan | None
    query_shard: QueryShardPlan | None


class V41DecoderView(NamedTuple):
    """Rows the CED decoder layers run on: each extend request's tail, then decode rows.

    ``keep_rows`` gathers them from the full query window (None: identity);
    ``logits_rows`` gathers the sampled rows from the view (None: identity).
    """

    metadata: V41Metadata
    prefill: V41Metadata | None
    spans: tuple[V41PrefillSpan, ...]
    keep_rows: torch.Tensor | None
    logits_rows: torch.Tensor | None
    # Host copy for planning output ownership without reading device metadata.
    logits_rows_cpu: tuple[int, ...] | None = None


class V41PrefillQueryShard(NamedTuple):
    """This rank's rows of a model-wide QCP prefill, planned once per forward.

    Cache-production metadata stays in the full layout. keep_rows selects
    this rank's CED decoder rows from its encoder rows. decoder_plan splits
    the decoder view's rows at the encoder shard boundaries, without
    redistributing ownership; its sampled rows are the view's logits rows,
    which sampled_rows holds on the device in the view's layout.
    """

    keep_rows: torch.Tensor
    decoder_plan: QueryShardPlan
    sampled_rows: torch.Tensor


@dataclass
class V41Candidates:
    positions: torch.Tensor
    request_indices: torch.Tensor
    block_ids: torch.Tensor
    lengths: torch.Tensor


@dataclass
class V41Selection:
    owner: int
    source: int
    positions: torch.Tensor
    request_indices: torch.Tensor
    logical_rows: torch.Tensor
    lengths: torch.Tensor
    candidates: V41Candidates | None
    physical_slots: torch.Tensor


@dataclass
class V41PrefillRequestPlan:
    request: int
    rows: slice | torch.Tensor
    last_position: int
    prefix_slots: torch.Tensor
    # Sharded and free query windows need a request-local map. Unsharded
    # scheduler spans build their map directly in batch workspace coordinates.
    swa_indices: torch.Tensor | None
    history_slots: dict[int, torch.Tensor]
    # Source KV rows can span other ranks; rows above index local queries.
    current_rows: slice | torch.Tensor | None = None


class V41SWAWorkspaceRows(NamedTuple):
    """SWA-segment-relative addresses shared by layers with the same request group."""

    prefix_source: torch.Tensor
    prefix_target: torch.Tensor
    current_source: torch.Tensor
    current_target: torch.Tensor
    swa_indices: torch.Tensor
    history_bases: dict[int, torch.Tensor]
    rope_positions: torch.Tensor | None
    history_spans: dict[int, torch.Tensor]


@dataclass
class V41SWAQueryPlan:
    """Prefill SWA query plan shared across all KV owners of one query window.

    Attributes:
        positions: [queries] logical token positions of the query window.
        request_indices: [queries] batch-table row indices matching positions.
        requests: Per-request SWA prefix slots and workspace row indices.
        prefix_slots: [prefix] old SWA prefix cache slots in request order.
        clamped_positions_i32: [queries] contiguous int32 positions clamped at 0.
    """

    positions: torch.Tensor
    request_indices: torch.Tensor
    requests: tuple[V41PrefillRequestPlan, ...]
    prefix_slots: torch.Tensor
    clamped_positions_i32: torch.Tensor
    # Unsharded scheduler spans have contiguous query and current-KV rows.
    workspace_rows: dict[tuple[int, int], V41SWAWorkspaceRows] | None


@dataclass
class V41PrefillBatch:
    """Prefill requests sharing one attention call over one KV workspace.

    Workspace rows are [every request's owner history | every request's SWA
    keys]. Row tensors are fixed for every layer sharing the plan and the
    owner's compression ratio.
    """

    kv_rows: int
    history_rows: int
    # Add this base to SWA-relative targets and valid attention indices.
    swa_offset: int
    # (request plan, first history row, history rows) per request, including
    # requests without local queries: they still join KVP history gathers.
    histories: tuple[tuple[V41PrefillRequestPlan, int, int], ...]
    # Device (table row, workspace start, row count) for batched paged reads.
    history_spans: torch.Tensor | None
    # Local query rows in call order; None when no request has local queries.
    query_rows: slice | torch.Tensor | None
    # Rows copied into the workspace: old SWA prefix rows (indexing the
    # plan's prefix_slots order) and step rows (indexing the SWA input). A
    # slice when the rows are consecutive, None when there are none.
    prefix_source: slice | torch.Tensor | None
    prefix_target: slice | torch.Tensor | None
    current_source: slice | torch.Tensor | None
    current_target: slice | torch.Tensor | None
    # [queries, WINDOW] workspace rows of each query's SWA keys, -1 for none.
    swa_indices: torch.Tensor
    # [queries] first workspace row of each query's owner history.
    history_base: torch.Tensor
    # (slots, dst_start, dst_stop) per active request with prefix slots.
    prefix_spans: tuple[tuple[torch.Tensor, int, int], ...]

    rope_positions: torch.Tensor | None = None

    def copy_swa_rows(self, workspace, values, source_rows, target_rows):
        # Ascend index_copy_ requires the full workspace as its destination
        # when the SWA segment starts beyond the size of the segment itself.
        if self.swa_offset:
            target_rows = target_rows + self.swa_offset
        _copy_rows(workspace, target_rows, values, source_rows)


@dataclass
class V41PrefillLayout:
    """Batched prefill attention addressing for one SWA plan and ratio.

    KV owners with the same compression ratio address histories of the same
    length through the same cache group, so they share batches and history
    slots; each owner still gathers its histories from its own cache.
    """

    plan: V41SWAQueryPlan
    batches: tuple[V41PrefillBatch, ...]
    # Per batch: owner history slots in workspace order (replicated cache).
    history_slots: tuple[torch.Tensor | None, ...]


@dataclass
class V41IndexGeometry:
    # positions, request_indices and source_table are never read back: they
    # pin the tensors whose id()s key the per-invocation geometry cache, so a
    # freed tensor's id cannot be reused for a false hit while the entry lives.
    positions: torch.Tensor
    request_indices: torch.Tensor
    source_table: torch.Tensor
    table: torch.Tensor
    lengths: torch.Tensor
    kernel_metadata: object | None


def _copy_rows(
    dst: torch.Tensor,
    target: slice | torch.Tensor | None,
    src: torch.Tensor | None,
    source: slice | torch.Tensor | None,
) -> None:
    """Copy src[source] into dst[target]; slices copy views, tensors index.

    None for target means no rows; source then is None too.
    """
    if target is None:
        return
    rows = src[source] if isinstance(source, slice) else src.index_select(0, source)
    if isinstance(target, slice):
        dst[target].copy_(rows)
    else:
        dst.index_copy_(0, target, rows)


class _SlotGroupDeltaPlan(NamedTuple):
    """Staged per-group delta runs for one incremental decode step.

    Attributes:
        group_id: Global cache group ID (``v41.global_r1`` or ``v41.global_r2``).
        columns: Logical absolute column width reported by the scheduler.
        window: Scheduler 2-D int32 page table window for this batch.
        pages: ``[bs]`` int32 valid page count per batch row.
        active_rows: Row indices in ``0..bs-1`` with non-empty delta runs.
        run_slots: Request-pool slot index per delta run.
        run_starts: Starting column index per delta run.
        run_counts: Entry count per delta run.
        run_offsets: Packed value offset per delta run.
    """

    group_id: str
    columns: int
    window: np.ndarray
    pages: np.ndarray
    active_rows: np.ndarray
    run_slots: np.ndarray
    run_starts: np.ndarray
    run_counts: np.ndarray
    run_offsets: np.ndarray


class DeepseekV41AttentionBackend(AttentionBackend):
    # Decode uses fixed-capacity rows and refresh-time history validation. The
    # CED decoder runs on a per-request tail of the prefill rows, so the model
    # is a NarrowingPrefillModel: the prefill graph captures the encoder and
    # decoder stages separately around the eager narrowing layer, attention
    # staying at its breaks in both.
    cuda_graph_support = CudaGraphSupport(decode_graph=True, prefill_graph=True)
    supports_layer_sliding_window = True
    token_derived_slot_state: tuple[str, ...] = ("_slot_block_tables",)

    skips_incomplete_prefill_outputs = True

    def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
        super().__init__(config, spec)
        self._attention_exchange_layers: set[int] = set()
        self.prefill_stage: V41PrefillStage | None = None
        self._prefill_storage: V41PrefillStage | None = None
        self.kvp_size = config.kvp_size
        self.kvp_rank = config.kvp_rank
        self.kvp_group = config.kvp_group
        if self.kvp_size > 1:
            self.cuda_graph_support = CudaGraphSupport(
                decode_graph=True, prefill_graph=False
            )
        self._kvp_tables_cpu: Mapping[str, torch.Tensor] = {}
        if config.is_draft:
            raise NotImplementedError("V4.1 FlatKV implements target attention only")
        if config.kernel_page_size not in (None, 64):
            raise ValueError("V4.1 SWA/global readers require 64-row pages")
        if (
            spec.head_dim != 512
            or spec.sliding_window_tokens != 128
            or spec.candidate_block_size != 8
        ):
            raise ValueError(
                "V4.1 baseline requires head_dim=512, window=128, candidate blocks=8"
            )
        if not (1 <= spec.index_topk <= 512 and 1 <= spec.candidate_topk <= 2048):
            raise ValueError(
                "V4.1 selection sizes exceed the budgeted Top-512/2048 capacities"
            )
        self.spec = spec
        rows = spec.row_layout()
        # The kernel format names the cache rows are packed in. One choice for
        # the whole pool: the recipe sized the fields from the same record.
        self.swa_format = rows.swa_kernel_format
        self.global_format = rows.global_kernel_format
        self.index_format = rows.index_kernel_format
        self._index_history = PrefillIndexHistoryCache(
            index_history_reuse_bytes(config.context_len, rows.index_row_bytes)
        )
        self.context_len = config.context_len
        self.forward_metadata: V41Metadata | None = None
        self.forward_prefill_metadata: V41Metadata | None = None
        self.forward_decode_metadata: V41Metadata | None = None
        self._decode_views_by_shape: dict[tuple[int, int], V41Metadata] = {}
        self._decode_buffers: V41Metadata | None = None
        self._max_decode_bs = 0
        self._block_table_dirty_cols: dict[str, int] = {}
        self._block_table_dirty_rows: dict[str, int] = {}
        self._windowed_dirty_spans: dict[str, torch.Tensor] = {}
        self._windowed_dirty: dict[str, bool] = {}
        self._slot_block_tables: dict[str, torch.Tensor] = {}
        self._slot_table_host: dict[str, np.ndarray] = {}
        self._slot_table_adm: dict[str, np.ndarray] = {}
        self._slot_table_pages: dict[str, np.ndarray] = {}
        self._swa_plans: dict[tuple[ForwardMode, int], V41SWAQueryPlan] = {}
        self._sharded_swa_plans: dict[tuple[int, int], tuple] = {}
        self._prefill_spans: tuple[V41PrefillSpan, ...] = ()
        self._decoder_view: V41DecoderView | None = None
        self._prefill_query_shard: V41PrefillQueryShard | None = None
        self._decode_schedule_keepalive: list[object] = []
        # One native decode schedule per distinct (SWA lengths, global lengths)
        # pair within a forward; layers reusing a selection share it.
        self._decode_schedules: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor | None, object]
        ] = {}
        self._prepared_selections: dict[tuple, tuple] = {}
        # Decode SWA rows a layer wrote before its forward_v41
        # (write_decode_swa), keyed like _prepared_selections: positions and
        # requests pin the ids in the key, and forward_v41 checks it attends
        # the rows written.
        self._prepared_swa_writes: dict[
            tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._index_geometry: dict[tuple, V41IndexGeometry | torch.Tensor] = {}
        self._in_model_forward = False
        # Batched prefill attention packs requests' owner histories and SWA
        # keys into this persistent workspace; requests beyond it start
        # another batch. Decode-only engines skip the prefill gather.
        self._prefill_kv_rows = spec.prefill_kv_workspace_rows(config.context_len)
        self._prefill_kv: torch.Tensor | None = None
        # Batch addressing per (SWA plan, compression ratio); cleared with the
        # SWA plans.
        self._prefill_layouts: dict[tuple[int, int], V41PrefillLayout] = {}
        # (owner, batch) whose rows the workspace holds; owners of one ratio
        # share batches, and SWA-only layers (owner -1) overwrite the history
        # rows. A layer reading the same owner and batch skips the history
        # gather; any global write and every layout reset clears it.
        self._prefill_kv_batch: tuple[int, V41PrefillBatch] | None = None
        # Workspace attention indices per batch, keyed by id(batch): (batch,
        # logical rows, global slots, indices). Reuse layers read their source's
        # selection tensors, so one build serves them. Index scratch: it lives
        # as long as _index_geometry.
        self._prefill_indices: dict[
            int, tuple[V41PrefillBatch, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._local_decode_selections: dict[tuple, tuple] = {}
        self._partitioned_index_layers: set[int] = set()

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        if not isinstance(cache_pool, DeepseekV41CachePool):
            raise TypeError("V4.1 backend requires DeepseekV41CachePool")
        specs = {s.group_id: s for s in cache_pool.arena.cache_group_specs}
        for gid, (rows, stride) in V41_GROUP_GEOMETRY.items():
            if gid not in specs or (
                specs[gid].rows_per_page,
                specs[gid].entry_stride_tokens,
            ) != (rows, stride):
                raise ValueError(f"V4.1 pool is missing the {gid} row geometry")
        for gid, group_spec in specs.items():
            expected = (
                self.kvp_size
                if gid in (V41_GLOBAL_R1_GROUP_ID, V41_GLOBAL_R2_GROUP_ID)
                else 1
            )
            if group_spec.shard_count != expected:
                raise ValueError(f"V4.1 {gid} requires shard_count={expected}")
        # The write mask and SWA truncation assume these two groups are private
        # to the request: regenerated by replay over their whole retention
        # window, never shared through a hit.
        for gid in (V41_SWA_GROUP_ID, V41_COMPRESSOR_TAIL_GROUP_ID):
            if not specs[gid].replayable:
                raise ValueError(f"V4.1 {gid} must be a replayable group")

        # V4.1 readers consume raw group page IDs at stored-row granularity,
        # not the router's logical-token atom pages. Limit only the fields this
        # layer view actually reads; compressor tails are addressed in int64.
        read_groups = {
            cache_pool.arena.plan.field(field_id).group_id
            for (_, plane), field_id in cache_pool.layer_fields.items()
            if plane in {"swa", "global_kv"}
        }
        for gid in read_groups:
            page_count = (
                cache_pool.arena.runtime_contract.virtual_block_counts[gid]
                if gid in (V41_GLOBAL_R1_GROUP_ID, V41_GLOBAL_R2_GROUP_ID)
                else cache_pool.arena.cache_group_page_counts[gid]
            )
            max_read_slot = page_count * V41_GROUP_GEOMETRY[gid][0] - 1
            if max_read_slot > torch.iinfo(torch.int32).max:
                raise ValueError(
                    f"V4.1 {gid} attention read slot {max_read_slot} exceeds int32"
                )

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        self.prefill_stage = self._prefill_storage = None
        super()._publish_cache_pool(cache_pool)
        self._index_history.clear()
        self._kvp_tables_cpu = {}
        # Allocated once with the pool (the recipe reserves it); every layer
        # and forward rewrites its rows instead of allocating workspaces.
        if self._prefill_kv_rows:
            self._prefill_kv = torch.empty(
                (self._prefill_kv_rows, V41_HEAD_DIM),
                dtype=torch.bfloat16,
                device=self.device,
            )
        self.forward_metadata = None
        self.forward_prefill_metadata = None
        self.forward_decode_metadata = None
        self._decode_views_by_shape.clear()
        self._decode_buffers = None
        self._max_decode_bs = 0
        self._block_table_dirty_cols.clear()
        self._block_table_dirty_rows.clear()
        self._windowed_dirty_spans.clear()
        self._windowed_dirty.clear()
        self._slot_block_tables.clear()
        self._slot_table_host.clear()
        self._slot_table_adm.clear()
        self._slot_table_pages.clear()
        self._swa_plans.clear()
        self._sharded_swa_plans.clear()
        self._prefill_layouts.clear()
        self._prefill_kv_batch = None
        self._prefill_spans = ()
        self._decoder_view = None
        self._prefill_query_shard = None
        self._decode_schedule_keepalive.clear()
        self._decode_schedules.clear()
        self._local_decode_selections.clear()
        self._prepared_selections.clear()
        self._prepared_swa_writes.clear()
        self._index_geometry.clear()
        self._prefill_indices.clear()

    def init_cuda_graph_state(
        self,
        max_bs: int,
        *,
        max_tokens_per_req: int,
        overlap_schedule_depth: int,
        **kwargs,
    ) -> None:
        """Allocate request tables and packed token views for eager and graph verify."""
        incremental_slot_count = int(kwargs.pop("incremental_slot_count", 0))
        del kwargs
        if max_tokens_per_req != self.spec_num_tokens:
            raise ValueError(
                "V4.1 decode capacity must use the configured verify width"
            )
        max_tokens = max_bs * self.spec_num_tokens
        if max_tokens > self.spec.max_query_tokens:
            raise ValueError("V4.1 decode capacity exceeds budgeted query workspace")
        if self._decode_buffers is not None:
            if max_bs != self._max_decode_bs:
                raise RuntimeError(
                    "V4.1 decode capacity cannot change after initialization"
                )
            if incremental_slot_count > 0:
                self.init_incremental_slot_tables(incremental_slot_count)
            return
        self._max_decode_bs = max_bs
        horizon = (1 + overlap_schedule_depth) * max_tokens_per_req
        swa_read_lens, rope_positions = torch.zeros(
            (2, max_tokens), dtype=torch.int32, device=self.device
        ).unbind()
        self._decode_buffers = V41Metadata(
            block_tables={
                gid: torch.zeros((max_bs, width), dtype=torch.int32, device=self.device)
                for gid, width in v41_table_widths(self.context_len, horizon).items()
            },
            positions=torch.full(
                (max_tokens,), -1, dtype=torch.int64, device=self.device
            ),
            request_indices=torch.full(
                (max_tokens,), -1, dtype=torch.int64, device=self.device
            ),
            request_pool_indices=torch.full(
                (max_bs,), -1, dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            num_extends=0,
            swa_write_slots=torch.full(
                (max_tokens,), -1, dtype=torch.int64, device=self.device
            ),
            swa_read_slots=torch.full(
                (max_tokens, 128), -1, dtype=torch.int32, device=self.device
            ),
            swa_read_lens=swa_read_lens,
            compressor=V41CompressorPlan.allocate(max_tokens, self.device),
            global_write_floor=None,
            rope_positions=rope_positions,
        )
        self._block_table_dirty_cols = {
            gid: 0 for gid in self._decode_buffers.block_tables
        }
        self._block_table_dirty_rows = {
            gid: 0 for gid in self._decode_buffers.block_tables
        }
        self._windowed_dirty_spans = {
            gid: torch.zeros((max_bs, 2), dtype=torch.int32, device=self.device)
            for gid in self._decode_buffers.block_tables
        }
        self._windowed_dirty = {gid: False for gid in self._decode_buffers.block_tables}
        if incremental_slot_count > 0:
            self.init_incremental_slot_tables(incremental_slot_count)

    def compact_decode_block_table_groups(self) -> frozenset[str]:
        """Return replayable groups updated directly from compact windows."""
        return frozenset({V41_SWA_GROUP_ID, V41_COMPRESSOR_TAIL_GROUP_ID})

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        """Restore slot state and invalidate cached slot-table mirrors."""
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        for gid, adm_arr in self._slot_table_adm.items():
            if 0 <= slot < adm_arr.shape[0]:
                adm_arr[slot] = -1
                self._slot_table_pages[gid][slot] = 0

    def init_incremental_slot_tables(self, num_slots: int) -> None:
        """Allocate persistent slot-indexed tables for global decode groups.

        Args:
            num_slots: Total number of request-pool slots (including padding).
        """
        device_type = torch.device(self.device).type
        if (
            self._decode_buffers is None
            or device_type not in ("cuda", "cpu")
            or num_slots <= 0
            or self._slot_block_tables
        ):
            return
        for gid in (V41_GLOBAL_R1_GROUP_ID, V41_GLOBAL_R2_GROUP_ID):
            width = self._decode_buffers.block_tables[gid].shape[1]
            self._slot_block_tables[gid] = torch.zeros(
                (num_slots, width), dtype=torch.int32, device=self.device
            )
            self._slot_table_host[gid] = np.full((num_slots, width), -2, dtype=np.int32)
            self._slot_table_adm[gid] = np.full(num_slots, -1, dtype=np.int64)
            self._slot_table_pages[gid] = np.zeros(num_slots, dtype=np.int32)

    def _plan_incremental_group_delta(
        self,
        gid: str,
        slots_np: np.ndarray,
        adms_np: np.ndarray,
        windows_map: Mapping[str, tuple[np.ndarray, int]],
        spans_map: Mapping[str, np.ndarray],
    ) -> tuple[_SlotGroupDeltaPlan, int] | None:
        """Compute delta runs for one global group against host mirrors.

        Args:
            gid: Global cache group identifier.
            slots_np: ``[bs]`` int32 request-pool slot indices.
            adms_np: ``[bs]`` int64 admission IDs.
            windows_map: Scheduler ``block_table_windows()`` mapping.
            spans_map: Scheduler ``block_table_spans()`` mapping.

        Returns:
            ``(plan, int32_count)`` for the shared upload buffer, or ``None``
            when the group is ineligible for incremental upload on this step.
        """
        slot_table = self._slot_block_tables.get(gid)
        if slot_table is None or gid not in windows_map or gid not in spans_map:
            return None
        bs = int(slots_np.shape[0])
        arr, columns = windows_map[gid]
        spans = spans_map[gid]
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype != np.int32
            or arr.ndim != 2
            or arr.shape[0] != bs
            or arr.shape[1] != columns
            or columns <= 0
            or columns > slot_table.shape[1]
            or spans.shape != (bs, 2)
            or bool((spans[:, 0] != 0).any())
        ):
            return None
        num_slots = slot_table.shape[0]
        if int(slots_np.min()) < 0 or int(slots_np.max()) >= num_slots:
            return None
        pages_np = spans[:, 1]
        if bool(((pages_np < 0) | (pages_np > columns)).any()):
            return None

        adm_arr = self._slot_table_adm[gid]
        prev_pages_arr = self._slot_table_pages[gid]
        host_mirror = self._slot_table_host[gid]

        # Compare each slot's retained prefix against the host mirror so both
        # CoW last-page splits and interior block relocations (such as
        # compaction SwapInFreshBlock) upload from the first differing column.
        starts = np.zeros(bs, dtype=np.int32)
        for row in range(bs):
            pages = int(pages_np[row])
            if pages <= 0:
                continue
            slot = int(slots_np[row])
            prev_pages = int(prev_pages_arr[slot])
            if adm_arr[slot] == int(adms_np[row]) and 0 < prev_pages <= pages:
                cur_prefix = arr[row, :prev_pages]
                mir_prefix = host_mirror[slot, :prev_pages]
                if np.array_equal(cur_prefix, mir_prefix):
                    starts[row] = prev_pages
                else:
                    starts[row] = int(np.flatnonzero(cur_prefix != mir_prefix)[0])
        counts = np.maximum(pages_np - starts, 0).astype(np.int32, copy=False)
        active_rows = np.flatnonzero(counts > 0)
        num_runs = int(active_rows.shape[0])
        if num_runs > 0:
            run_slots = slots_np[active_rows]
            run_starts = starts[active_rows]
            run_counts = counts[active_rows]
            run_offsets = np.empty(num_runs, dtype=np.int32)
            run_offsets[0] = 0
            if num_runs > 1:
                np.cumsum(run_counts[:-1], out=run_offsets[1:])
            val_count = int(run_offsets[-1] + run_counts[-1])
        else:
            empty = np.empty(0, dtype=np.int32)
            run_slots = run_starts = run_counts = run_offsets = empty
            val_count = 0

        plan = _SlotGroupDeltaPlan(
            group_id=gid,
            columns=columns,
            window=arr,
            pages=pages_np,
            active_rows=active_rows,
            run_slots=run_slots,
            run_starts=run_starts,
            run_counts=run_counts,
            run_offsets=run_offsets,
        )
        # Layout: [pages(bs), slots, starts, counts, offsets, vals].
        return plan, bs + 4 * num_runs + val_count

    def prepare_incremental_decode_tables(
        self,
        forward_op,
        admission_ids,
    ) -> dict[str, SlotBlockTable]:
        """Incrementally upload changed global block-table pages into slots.

        Args:
            forward_op: Active scheduler forward operation.
            admission_ids: Admission ID per request row in ``forward_op``.

        Returns:
            Mapping from eligible global group IDs to ``SlotBlockTable`` views.
        """
        device = torch.device(self.device)
        if not self._slot_block_tables or device.type not in ("cuda", "cpu"):
            return {}
        slots_np = np.asarray(forward_op.request_pool_indices, dtype=np.int32)
        adms_np = np.asarray(admission_ids, dtype=np.int64)
        bs = int(slots_np.shape[0])
        if bs == 0 or adms_np.shape[0] != bs:
            return {}
        windows_map = {str(k): v for k, v in forward_op.block_table_windows().items()}
        spans_map = {str(k): v for k, v in forward_op.block_table_spans().items()}

        plans: list[_SlotGroupDeltaPlan] = []
        total_ints = bs  # Shared row_slots prefix.
        for gid in (V41_GLOBAL_R1_GROUP_ID, V41_GLOBAL_R2_GROUP_ID):
            planned = self._plan_incremental_group_delta(
                gid, slots_np, adms_np, windows_map, spans_map
            )
            if planned is not None:
                plan, group_ints = planned
                plans.append(plan)
                total_ints += group_ints
        if not plans:
            return {}

        is_cuda = device.type == "cuda"
        staged = torch.empty(total_ints, dtype=torch.int32, pin_memory=is_cuda)
        staged_np = staged.numpy()
        staged_np[:bs] = slots_np
        cursor = bs
        slices: list[tuple[str, int, int, int, int, int]] = []
        for plan in plans:
            gid = plan.group_id
            host_mirror = self._slot_table_host[gid]
            pages_off = cursor
            staged_np[pages_off : pages_off + bs] = plan.pages
            cursor += bs
            nr = int(plan.run_slots.shape[0])
            meta_off = cursor
            val_off = meta_off + 4 * nr
            val_count = int(plan.run_offsets[-1] + plan.run_counts[-1]) if nr > 0 else 0
            if nr > 0:
                staged_np[meta_off : meta_off + nr] = plan.run_slots
                staged_np[meta_off + nr : meta_off + 2 * nr] = plan.run_starts
                staged_np[meta_off + 2 * nr : meta_off + 3 * nr] = plan.run_counts
                staged_np[meta_off + 3 * nr : meta_off + 4 * nr] = plan.run_offsets
                vals_dst = staged_np[val_off : val_off + val_count]
                if int(plan.run_counts.max()) == 1:
                    vals = plan.window[plan.active_rows, plan.run_starts]
                    vals_dst[:] = vals
                    host_mirror[plan.run_slots, plan.run_starts] = vals
                else:
                    for idx in range(nr):
                        row = int(plan.active_rows[idx])
                        slot = int(plan.run_slots[idx])
                        start = int(plan.run_starts[idx])
                        count = int(plan.run_counts[idx])
                        off = int(plan.run_offsets[idx])
                        seg = plan.window[row, start : start + count]
                        vals_dst[off : off + count] = seg
                        host_mirror[slot, start : start + count] = seg
            cursor = val_off + val_count
            slices.append((gid, plan.columns, pages_off, meta_off, nr, val_off))

            self._slot_table_adm[gid][slots_np] = adms_np
            self._slot_table_pages[gid][slots_np] = plan.pages

        uploaded = staged.to(self.device, non_blocking=is_cuda) if is_cuda else staged
        row_slots_dev = uploaded[:bs]
        from tokenspeed_kernel.ops.attention.mla import (
            scatter_slot_block_table_runs_pair,
        )
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            scatter_slot_block_table_runs,
        )

        non_empty = [s for s in slices if s[4] > 0]
        if len(non_empty) == 2:
            gid0, _, _, meta0, nr0, val0 = non_empty[0]
            gid1, _, _, meta1, nr1, val1 = non_empty[1]
            scatter_slot_block_table_runs_pair(
                self._slot_block_tables[gid0],
                uploaded[meta0 : meta0 + nr0],
                uploaded[meta0 + nr0 : meta0 + 2 * nr0],
                uploaded[meta0 + 2 * nr0 : meta0 + 3 * nr0],
                uploaded[meta0 + 3 * nr0 : meta0 + 4 * nr0],
                uploaded[val0:],
                self._slot_block_tables[gid1],
                uploaded[meta1 : meta1 + nr1],
                uploaded[meta1 + nr1 : meta1 + 2 * nr1],
                uploaded[meta1 + 2 * nr1 : meta1 + 3 * nr1],
                uploaded[meta1 + 3 * nr1 : meta1 + 4 * nr1],
                uploaded[val1:],
            )
        else:
            for gid, _, _, meta_off, nr, val_off in non_empty:
                scatter_slot_block_table_runs(
                    self._slot_block_tables[gid],
                    uploaded[meta_off : meta_off + nr],
                    uploaded[meta_off + nr : meta_off + 2 * nr],
                    uploaded[meta_off + 2 * nr : meta_off + 3 * nr],
                    uploaded[meta_off + 3 * nr : meta_off + 4 * nr],
                    uploaded[val_off:],
                )

        result: dict[str, SlotBlockTable] = {}
        for gid, columns, pages_off, _meta_off, _nr, _val_off in slices:
            result[gid] = SlotBlockTable(
                slot_table=self._slot_block_tables[gid],
                row_slots=row_slots_dev,
                row_pages=uploaded[pages_off : pages_off + bs],
                columns=columns,
            )
        return result

    def warmup_decode_kernels(self) -> None:
        """Precompile decode kernels only live requests invoke."""
        from tokenspeed_kernel.ops.attention.mla import (
            refresh_decode_page_tables_2w2s,
            scatter_slot_block_table_runs_pair,
        )
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            gather_slot_page_table,
            scatter_slot_block_table_runs,
            update_windowed_page_table,
            update_windowed_page_tables,
        )

        # Graph capture uses dense placeholder tables; compile the windowed
        # and incremental slot updaters on tiny scratch tensors so the first
        # live step never JITs.
        scratch = [
            (
                torch.zeros((1, 1), dtype=torch.int32, device=self.device),
                torch.zeros((1,), dtype=torch.int32, device=self.device),
                torch.zeros((1, 1), dtype=torch.int32, device=self.device),
                torch.zeros((1, 2), dtype=torch.int32, device=self.device),
            )
            for _ in range(2)
        ]
        update_windowed_page_table(*scratch[0], 1)
        update_windowed_page_tables(scratch, 1)
        scratch_slot = torch.zeros((2, 4), dtype=torch.int32, device=self.device)
        scratch_slot_out = torch.zeros((1, 2), dtype=torch.int32, device=self.device)
        scratch_idx = torch.zeros((1,), dtype=torch.int32, device=self.device)
        scratch_cnt = torch.ones((1,), dtype=torch.int32, device=self.device)
        scratch_vals = torch.zeros((1,), dtype=torch.int32, device=self.device)
        scatter_slot_block_table_runs(
            scratch_slot,
            scratch_idx,
            scratch_idx,
            scratch_cnt,
            scratch_idx,
            scratch_vals,
        )
        scatter_slot_block_table_runs_pair(
            scratch_slot,
            scratch_idx,
            scratch_idx,
            scratch_cnt,
            scratch_idx,
            scratch_vals,
            scratch_slot,
            scratch_idx,
            scratch_idx,
            scratch_cnt,
            scratch_idx,
            scratch_vals,
        )
        gather_slot_page_table(
            scratch_slot, scratch_idx, scratch_cnt, scratch_slot_out, 1, 2
        )
        if scratch_slot.is_cuda:
            refresh_decode_page_tables_2w2s(
                scratch[0],
                scratch[1],
                (scratch_slot, scratch_idx, scratch_cnt, scratch_slot_out, 2),
                (scratch_slot, scratch_idx, scratch_cnt, scratch_slot_out, 2),
                1,
            )
        super().warmup_decode_kernels()

    def _refresh_decode_block_tables_2w2s(
        self,
        meta: V41Metadata,
        compact_windows: Mapping[str, CompactWindowTable],
        slot_tables: Mapping[str, SlotBlockTable],
        bs: int,
        actual_bs: int,
    ) -> None:
        """Refresh two compact windowed and two slot page tables in one launch.

        Args:
            meta: Decode metadata owning the four persistent block tables.
            compact_windows: Mapping of the two windowed group tables.
            slot_tables: Mapping of the two slot-indexed group tables.
            bs: Padded batch row count.
            actual_bs: Live batch row count.
        """
        from tokenspeed_kernel.ops.attention.mla import refresh_decode_page_tables_2w2s
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            update_windowed_page_table,
        )

        w_args = []
        s_args = []
        for gid, dest in meta.block_tables.items():
            if gid in compact_windows:
                cw = compact_windows[gid]
                if cw.columns > dest.shape[1]:
                    raise ValueError(
                        f"V4.1 {gid} table exceeds initialized context capacity"
                    )
                prev_cols = self._block_table_dirty_cols.get(gid, dest.shape[1])
                prev_rows = self._block_table_dirty_rows.get(gid, self._max_decode_bs)
                if prev_cols > 0 and prev_rows > 0:
                    self._decode_buffers.block_tables[gid][
                        :prev_rows, :prev_cols
                    ].zero_()
                    self._block_table_dirty_cols[gid] = 0
                    self._block_table_dirty_rows[gid] = 0
                    self._windowed_dirty_spans[gid].zero_()
                w_args.append(
                    (
                        cw.windows,
                        cw.first_cols,
                        dest,
                        self._windowed_dirty_spans[gid][:bs],
                    )
                )
                self._windowed_dirty[gid] = True
            else:
                st = slot_tables[gid]
                src_cols = st.columns
                if src_cols > dest.shape[1]:
                    raise ValueError(
                        f"V4.1 {gid} table exceeds initialized context capacity"
                    )
                if self._windowed_dirty.get(gid, False):
                    full_dest = self._decode_buffers.block_tables[gid]
                    spans = self._windowed_dirty_spans[gid]
                    update_windowed_page_table(
                        full_dest[:0, :0], spans[:0, 0], full_dest, spans, 0
                    )
                    self._windowed_dirty[gid] = False
                prev_cols = self._block_table_dirty_cols.get(gid, dest.shape[1])
                prev_rows = self._block_table_dirty_rows.get(gid, self._max_decode_bs)
                copy_cols = min(dest.shape[1], max(prev_cols, src_cols))
                s_args.append(
                    (
                        st.slot_table,
                        st.row_slots,
                        st.row_pages,
                        dest[:, :copy_cols],
                        src_cols,
                    )
                )
                if bs >= prev_rows:
                    self._block_table_dirty_cols[gid] = src_cols if actual_bs > 0 else 0
                    self._block_table_dirty_rows[gid] = actual_bs
                else:
                    self._block_table_dirty_cols[gid] = copy_cols
                    self._block_table_dirty_rows[gid] = max(prev_rows, actual_bs)
        refresh_decode_page_tables_2w2s(
            w_args[0], w_args[1], s_args[0], s_args[1], actual_bs
        )

    def _decode_view(self, bs: int, num_tokens: int | None = None) -> V41Metadata:
        if self._decode_buffers is None or not 0 <= bs <= self._max_decode_bs:
            raise ValueError("V4.1 decode batch exceeds initialized capacity")
        if num_tokens is None:
            num_tokens = bs * self.spec_num_tokens
        if not 0 <= num_tokens <= self._decode_buffers.positions.numel():
            raise ValueError("V4.1 query rows exceed initialized capacity")
        key = (bs, num_tokens)
        if key not in self._decode_views_by_shape:
            b = self._decode_buffers
            self._decode_views_by_shape[key] = V41Metadata(
                {gid: t[:bs] for gid, t in b.block_tables.items()},
                b.positions[:num_tokens],
                b.request_indices[:num_tokens],
                b.request_pool_indices[:bs],
                b.seq_lens[:bs],
                0,
                b.swa_write_slots[:num_tokens],
                b.swa_read_slots[:num_tokens],
                b.swa_read_lens[:num_tokens],
                b.compressor.window(0, num_tokens),
                None,
                b.rope_positions[:num_tokens],
            )
        return self._decode_views_by_shape[key]

    def _check_tables(self, block_tables: Mapping[str, torch.Tensor], bs: int) -> None:
        for gid in V41_GROUP_GEOMETRY:
            if gid not in block_tables:
                raise ValueError(f"V4.1 missing cache block table: {gid}")
            t = block_tables[gid]
            if t.ndim != 2 or t.shape[0] < bs or t.dtype != torch.int32:
                raise ValueError(f"V4.1 {gid} requires int32 [>= batch, columns] table")

    def _check_decode_tables(
        self,
        block_tables: Mapping[str, torch.Tensor],
        compact_windows: Mapping[str, CompactWindowTable],
        slot_tables: Mapping[str, SlotBlockTable],
        bs: int,
    ) -> None:
        for gid in V41_GROUP_GEOMETRY:
            if gid in compact_windows:
                if gid in block_tables or gid in slot_tables:
                    raise ValueError(
                        f"V4.1 {gid} cannot belong to multiple table forms"
                    )
                cw = compact_windows[gid]
                if (
                    cw.windows.ndim != 2
                    or cw.windows.shape[0] < bs
                    or cw.windows.dtype != torch.int32
                    or cw.first_cols.ndim != 1
                    or cw.first_cols.shape[0] < bs
                    or cw.first_cols.dtype != torch.int32
                    or cw.columns < cw.windows.shape[1]
                ):
                    raise ValueError(
                        f"V4.1 {gid} requires int32 [>= batch, width] compact window"
                    )
                continue
            if gid in slot_tables:
                if gid in block_tables:
                    raise ValueError(
                        f"V4.1 {gid} cannot be both dense and slot-indexed"
                    )
                st = slot_tables[gid]
                if (
                    st.slot_table.ndim != 2
                    or st.slot_table.dtype != torch.int32
                    or st.row_slots.shape[0] < bs
                    or st.row_pages.shape[0] < bs
                    or st.columns > st.slot_table.shape[1]
                ):
                    raise ValueError(f"V4.1 {gid} has invalid slot table view")
                continue
            if gid not in block_tables:
                raise ValueError(f"V4.1 missing cache block table: {gid}")
            t = block_tables[gid]
            if t.ndim != 2 or t.shape[0] < bs or t.dtype != torch.int32:
                raise ValueError(f"V4.1 {gid} requires int32 [>= batch, columns] table")

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: Mapping[str, torch.Tensor],
        for_graph_replay: bool,
        **kwargs,
    ) -> None:
        self.prefill_stage = None
        self._index_history.clear()
        if self.kvp_size > 1 and kwargs.get("num_extends", 0):
            raise NotImplementedError("V4.1 KVP does not support mixed decode batches")
        # The target runner omits num_extends on pure decode; mixed/draft
        # refresh callers can name the leading extend window explicitly.
        num_extends = kwargs.pop("num_extends", 0)
        query_start_loc = kwargs.pop("decode_query_indptr", None)
        num_tokens = kwargs.pop("num_tokens", bs * self.spec_num_tokens)
        if query_start_loc is None:
            if num_tokens != bs * self.spec_num_tokens:
                raise ValueError(
                    "V4.1 num_tokens must equal batch size times verify width"
                )
        elif self.kvp_size > 1 or num_extends:
            # KVP's indexer currently constructs host spans with fixed strides.
            # Refuse a packed window until that consumer takes device boundaries.
            raise NotImplementedError(
                "V4.1 packed decode requires KVP1 and pure decode"
            )
        del for_graph_replay, kwargs
        self._prepared_selections.clear()
        self._prepared_swa_writes.clear()
        self._index_geometry.clear()
        self._prefill_indices.clear()
        self._decode_schedules.clear()
        self._local_decode_selections.clear()
        if not forward_mode.is_decode_or_idle():
            raise ValueError("V4.1 refresh requires decode or idle mode")
        if not 0 <= num_extends <= actual_bs <= bs:
            raise ValueError("V4.1 invalid live/decode batch sizes")
        compact_windows: Mapping[str, CompactWindowTable] = (
            block_tables.compact_windows
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        slot_tables: Mapping[str, SlotBlockTable] = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        self._check_decode_tables(block_tables, compact_windows, slot_tables, actual_bs)
        if num_extends:
            for key in [k for k in self._swa_plans if k[0] is ForwardMode.DECODE]:
                del self._swa_plans[key]
        else:
            self._swa_plans.clear()
            self._sharded_swa_plans.clear()
            self._prefill_layouts.clear()
            self._prefill_kv_batch = None
        meta = self._decode_view(bs, num_tokens)
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            copy_page_tables,
            gather_slot_page_table,
            update_windowed_page_table,
            update_windowed_page_tables,
        )

        # The groups' tables in one launch (four a launch).
        copies = []
        windowed = []
        if (
            len(meta.block_tables) == 4
            and len(compact_windows) == 2
            and len(slot_tables) == 2
            and all(
                (gid in compact_windows or gid in slot_tables) and dest.is_cuda
                for gid, dest in meta.block_tables.items()
            )
        ):
            self._refresh_decode_block_tables_2w2s(
                meta, compact_windows, slot_tables, bs, actual_bs
            )
            block_table_items = ()
        else:
            block_table_items = meta.block_tables.items()

        for gid, dest in block_table_items:
            if gid in compact_windows:
                cw = compact_windows[gid]
                if cw.columns > dest.shape[1]:
                    raise ValueError(
                        f"V4.1 {gid} table exceeds initialized context capacity"
                    )
                prev_cols = self._block_table_dirty_cols.get(gid, dest.shape[1])
                prev_rows = self._block_table_dirty_rows.get(gid, self._max_decode_bs)
                if prev_cols > 0 and prev_rows > 0:
                    self._decode_buffers.block_tables[gid][
                        :prev_rows, :prev_cols
                    ].zero_()
                    self._block_table_dirty_cols[gid] = 0
                    self._block_table_dirty_rows[gid] = 0
                    self._windowed_dirty_spans[gid].zero_()
                windowed.append(
                    (
                        cw.windows,
                        cw.first_cols,
                        dest,
                        self._windowed_dirty_spans[gid][:bs],
                    )
                )
                self._windowed_dirty[gid] = True
                continue

            if gid in slot_tables:
                st = slot_tables[gid]
                src_cols = st.columns
                if src_cols > dest.shape[1]:
                    raise ValueError(
                        f"V4.1 {gid} table exceeds initialized context capacity"
                    )
                if self._windowed_dirty.get(gid, False):
                    full_dest = self._decode_buffers.block_tables[gid]
                    spans = self._windowed_dirty_spans[gid]
                    update_windowed_page_table(
                        full_dest[:0, :0], spans[:0, 0], full_dest, spans, 0
                    )
                    self._windowed_dirty[gid] = False
                prev_cols = self._block_table_dirty_cols.get(gid, dest.shape[1])
                prev_rows = self._block_table_dirty_rows.get(gid, self._max_decode_bs)
                copy_cols = min(dest.shape[1], max(prev_cols, src_cols))
                if copy_cols > 0:
                    gather_slot_page_table(
                        st.slot_table,
                        st.row_slots,
                        st.row_pages,
                        dest[:, :copy_cols],
                        actual_bs,
                        src_cols,
                    )
                if bs >= prev_rows:
                    self._block_table_dirty_cols[gid] = src_cols if actual_bs > 0 else 0
                    self._block_table_dirty_rows[gid] = actual_bs
                else:
                    self._block_table_dirty_cols[gid] = copy_cols
                    self._block_table_dirty_rows[gid] = max(prev_rows, actual_bs)
                continue

            src = block_tables[gid]
            src_cols = src.shape[1]
            if src_cols > dest.shape[1]:
                raise ValueError(
                    f"V4.1 {gid} table exceeds initialized context capacity"
                )
            # Packed-target refresh passes the persistent table itself; skip
            # self-copy so windowed-dirty entries stay intact. Reject partial
            # aliases that would mutate ``src`` before copying.
            src_storage = src.untyped_storage().data_ptr()
            dest_storage = dest.untyped_storage().data_ptr()
            if src_storage == dest_storage:
                if (
                    src.data_ptr() == dest.data_ptr()
                    and src.shape == dest.shape
                    and src.stride() == dest.stride()
                    and actual_bs == bs
                ):
                    continue
                raise ValueError(
                    f"V4.1 {gid} table aliases persistent decode storage with "
                    f"mismatched shape/bounds ({tuple(src.shape)}, actual_bs={actual_bs}) "
                    f"vs ({tuple(dest.shape)}, bs={bs})"
                )
            if self._windowed_dirty.get(gid, False):
                full_dest = self._decode_buffers.block_tables[gid]
                spans = self._windowed_dirty_spans[gid]
                update_windowed_page_table(
                    full_dest[:0, :0], spans[:0, 0], full_dest, spans, 0
                )
                self._windowed_dirty[gid] = False
            prev_cols = self._block_table_dirty_cols.get(gid, dest.shape[1])
            prev_rows = self._block_table_dirty_rows.get(gid, self._max_decode_bs)
            copy_cols = min(dest.shape[1], max(prev_cols, src_cols))
            if copy_cols > 0:
                copies.append((src, dest[:, :copy_cols]))
            if bs >= prev_rows:
                self._block_table_dirty_cols[gid] = src_cols if actual_bs > 0 else 0
                self._block_table_dirty_rows[gid] = actual_bs
            else:
                self._block_table_dirty_cols[gid] = copy_cols
                self._block_table_dirty_rows[gid] = max(prev_rows, actual_bs)
        if windowed:
            update_windowed_page_tables(windowed, actual_bs)
        for start in range(0, len(copies), 4):
            copy_page_tables(copies[start : start + 4], actual_bs)
        meta.num_extends = num_extends
        self.forward_metadata = self.forward_decode_metadata = meta
        self._prefill_query_shard = None
        from tokenspeed_kernel.ops.attention.dsv41 import (
            DecodeAddressOutputs,
            decode_rows,
        )

        pages = self.cache_pool.arena.cache_group_page_counts

        decode_rows(
            seq_lens,
            req_pool_indices,
            meta.positions,
            meta.request_indices,
            meta.seq_lens,
            meta.request_pool_indices,
            actual_bs,
            num_extends,
            self.spec_num_tokens,
            query_start_loc=query_start_loc,
            cache_addresses=DecodeAddressOutputs(
                swa_table=meta.block_tables[V41_SWA_GROUP_ID],
                swa_pages=pages[V41_SWA_GROUP_ID],
                swa_write=meta.swa_write_slots,
                swa_read=meta.swa_read_slots,
                swa_lens=meta.swa_read_lens,
                rope_positions=meta.rope_positions,
                tail_table=meta.block_tables[V41_COMPRESSOR_TAIL_GROUP_ID],
                tail_pages=pages[V41_COMPRESSOR_TAIL_GROUP_ID],
                compressor=meta.compressor,
            ),
        )
        if num_extends:
            self.sparse_topk.decode = None
        else:
            self.forward_prefill_metadata = None
            # Decode rows all reach the decoder: an identity view, no tensors.
            self._decoder_view = V41DecoderView(meta, None, (), None, None)
            self.sparse_topk.clear()

    def _prepare_compressor(self, metadata: V41Metadata) -> None:
        from tokenspeed_kernel.ops.attention.dsv41 import compressor_metadata

        gid = V41_COMPRESSOR_TAIL_GROUP_ID
        compressor_metadata(
            metadata.positions,
            metadata.request_indices,
            metadata.block_tables[gid],
            self.cache_pool.arena.cache_group_page_counts[gid],
            *metadata.compressor,
        )

    def window_slots(
        self, group_id: str, positions: torch.Tensor, request_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve each decode query's 128-row window in ``group_id`` to slots.

        Args:
            group_id: A group with the SWA row geometry.
            positions: Absolute query positions, one per decode token row.
            request_indices: Batch rows of the decode metadata, same shape.

        Returns:
            ``[n, 128]`` int32 slots of positions ``p-127..p`` (``-1`` before
            the sequence start) and the ``[n]`` int32 count of live rows.
        """
        from tokenspeed_kernel.ops.attention.dsv41 import decode_window

        if V41_GROUP_GEOMETRY[group_id] != V41_GROUP_GEOMETRY[V41_SWA_GROUP_ID]:
            raise ValueError(f"{group_id} does not have the SWA row geometry")
        if positions.shape != request_indices.shape or positions.ndim != 1:
            raise ValueError("window queries need equal [n] positions and requests")
        n = positions.numel()
        slots = torch.empty((n, 128), dtype=torch.int32, device=self.device)
        lens = torch.empty((n,), dtype=torch.int32, device=self.device)
        # The kernel also resolves each query's own write slot; the callers
        # of this resolver address only the history rows.
        decode_window(
            positions,
            request_indices,
            torch.empty((n,), dtype=torch.int64, device=self.device),
            slots,
            lens,
            self.query_metadata(ForwardMode.DECODE).block_tables[group_id],
            self.cache_pool.arena.cache_group_page_counts[group_id],
        )
        return slots, lens

    def _refresh_decode_window(self, metadata):
        """Build SWA query addresses before any layer runs.

        Eager, mixed, capture setup and live graph replay use the same producer.
        All persistent outputs are refreshed in place; history remains LCM-owned,
        and its residency is the scheduler's retention contract: the window
        rows [p-127, p-1] of a decoding request are retained (or replayed) by
        construction, so nothing here reads back to the host.
        """
        from tokenspeed_kernel.ops.attention.dsv41 import decode_window

        n = metadata.positions.numel()
        if not n:
            return
        counts = self.cache_pool.arena.cache_group_page_counts
        decode_window(
            metadata.positions,
            metadata.request_indices,
            metadata.swa_write_slots,
            metadata.swa_read_slots,
            metadata.swa_read_lens,
            metadata.block_tables[V41_SWA_GROUP_ID],
            counts[V41_SWA_GROUP_ID],
            rope_positions=metadata.rope_positions,
        )

    def _upload_int64(self, values: list[int]) -> torch.Tensor:
        """Host ints to a device int64 tensor without waiting for the stream.

        A pageable upload blocks until the copy engine reaches it, i.e. until
        the round in flight drains; pinned staging makes it stream-ordered
        and asynchronous. CPU backends (tests) and eager breaks during a
        breakable capture (see _pinned_upload_allowed) take the plain path.
        """
        if (
            torch.device(self.device).type not in ("cuda", "npu")
            or not _pinned_upload_allowed()
        ):
            return torch.tensor(values, dtype=torch.int64, device=self.device)
        return torch.tensor(
            values, dtype=torch.int64, device="cpu", pin_memory=True
        ).to(self.device, non_blocking=True)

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
        self.prefill_stage = None
        self._index_history.clear()
        if query_shard is not None:
            if (
                not forward_mode.is_extend()
                or forward_mode.is_mixed()
                or num_extends != bs
            ):
                raise ValueError("V4.1 model QCP requires pure prefill")
            if (
                len(self.spec.indexer_query_group) > 1
                or len(self.spec.attention_query_group) > 1
            ):
                raise ValueError(
                    "V4.1 model QCP cannot combine with operator-level QCP"
                )
        if self.kvp_size > 1:
            if (
                not forward_mode.is_extend()
                or forward_mode.is_mixed()
                or num_extends != bs
            ):
                raise NotImplementedError("V4.1 KVP requires a pure prefill batch")
            tables_cpu = kwargs.get("block_tables_cpu")
            if tables_cpu is None:
                raise ValueError("V4.1 KVP requires host block tables")
            self._check_tables(tables_cpu, bs)
            if any(t.device.type != "cpu" for t in tables_cpu.values()):
                raise ValueError("V4.1 KVP planning requires CPU block tables")
            self._kvp_tables_cpu = tables_cpu
        del extend_with_prefix
        if forward_mode.is_decode():
            raise ValueError("V4.1 decode metadata must use refresh_decode_metadata")
        self._check_tables(block_tables, bs)
        self._swa_plans.clear()
        self._sharded_swa_plans.clear()
        self._prefill_layouts.clear()
        self._prefill_kv_batch = None
        self._prepared_selections.clear()
        self._prepared_swa_writes.clear()
        self._index_geometry.clear()
        self._prefill_indices.clear()
        self._decode_schedules.clear()
        self._local_decode_selections.clear()
        if not 0 <= num_extends <= bs:
            raise ValueError("V4.1 invalid extend/decode batch sizes")
        width = self.spec_num_tokens
        window = self.spec.sliding_window_tokens
        counts = [int(n) for n in extend_seq_lens_cpu[:num_extends].tolist()] + [
            width
        ] * (bs - num_extends)
        total = sum(counts)
        if query_shard is not None and query_shard.total_rows != total:
            raise ValueError("V4.1 query shard must cover the full prefill span")
        if "num_tokens" in kwargs and kwargs["num_tokens"] != total:
            raise ValueError("V4.1 num_tokens disagrees with extend/verify lengths")
        prefixes = [int(n) for n in extend_prefix_lens_cpu[:num_extends].tolist()]
        replays = [int(n) for n in extend_replay_lens_cpu[:num_extends].tolist()]
        prompt_lens = [int(n) for n in extend_prompt_lens_cpu[:num_extends].tolist()]
        offset = 0
        spans = []
        floors = []
        completes = []
        for request, (prefix, count, replay, prompt_len) in enumerate(
            zip(prefixes, counts[:num_extends], replays, prompt_lens, strict=True)
        ):
            if not 0 <= replay <= count or prefix + count > prompt_len:
                raise ValueError("V4.1 replay/prompt lengths disagree with the extend")
            # Replayed rows regenerate the SWA window from its first position;
            # an ordinary chunk continues from its own retained rows.
            swa_prefix_begin = prefix if replay else max(0, prefix - (window - 1))
            spans.append(
                V41PrefillSpan(request, offset, prefix, count, swa_prefix_begin)
            )
            floors.append(prefix + replay)
            completes.append(prefix + count == prompt_len)
            offset += count
        self._prefill_spans = tuple(spans)
        if total > self.spec.max_query_tokens:
            raise ValueError("V4.1 forward exceeds budgeted query workspace")
        from tokenspeed_kernel.ops.metadata import (
            uses_packed_prefill_metadata,
        )

        tables = {
            gid: t[:bs] for gid, t in block_tables.items() if gid in V41_GROUP_GEOMETRY
        }
        incomplete_rows = int(any(completes) or num_extends < bs)
        keeps = [
            min(window if done else incomplete_rows, span.count)
            for span, done in zip(self._prefill_spans, completes, strict=True)
        ]
        identity = all(completes) and all(
            keep == span.count and span.swa_prefix_begin == span.prefix
            for keep, span in zip(keeps, self._prefill_spans, strict=True)
        )
        kept = None
        compressor = V41CompressorPlan.allocate(total, self.device)
        packed = uses_packed_prefill_metadata(self.device)
        if packed:
            # This solution consumes the scheduler's compact host spans directly.
            from tokenspeed_kernel.ops.attention.dsv41 import prefill_addresses

            pages = self.cache_pool.arena.cache_group_page_counts
            positions, requests, swa_slots, global_write_floor, kept = (
                prefill_addresses(
                    counts,
                    prefixes,
                    floors,
                    seq_lens,
                    width,
                    tables[V41_COMPRESSOR_TAIL_GROUP_ID],
                    tables[V41_SWA_GROUP_ID],
                    pages[V41_COMPRESSOR_TAIL_GROUP_ID],
                    pages[V41_SWA_GROUP_ID],
                    compressor,
                    None if identity else keeps + counts[num_extends:],
                )
            )
        else:
            lengths = self._upload_int64(counts)
            requests = torch.repeat_interleave(
                torch.arange(bs, device=self.device), lengths, output_size=total
            )
            starts = lengths.cumsum(0) - lengths
            prefix = torch.cat(
                (
                    extend_prefix_lens[:num_extends],
                    seq_lens[num_extends:bs].clamp_min(width) - width,
                )
            ).to(torch.int64)
            positions = (
                torch.arange(total, device=self.device)
                - starts[requests]
                + prefix[requests]
            )
            global_write_floor = self._upload_int64(floors + [0] * (bs - num_extends))
            swa_slots = torch.empty(total, dtype=torch.int64, device=self.device)
        if not packed or num_extends < bs:
            seq_lens = torch.cat(
                (seq_lens[:num_extends], seq_lens[num_extends:bs].clamp_min(width))
            )
        meta = V41Metadata(
            tables,
            positions,
            requests,
            req_pool_indices[:bs],
            seq_lens[:bs],
            num_extends,
            swa_slots,
            None,
            None,
            compressor,
            global_write_floor,
        )
        self.forward_metadata = meta
        if not packed:
            self._prepare_compressor(meta)
            meta.swa_write_slots.copy_(
                self.cache_slots(
                    V41_SWA_GROUP_ID, positions, requests, ForwardMode.MIXED
                )
            )
        n = sum(counts[:num_extends])
        self.forward_prefill_metadata = V41Metadata(
            tables,
            positions[:n],
            requests[:n],
            meta.request_pool_indices,
            meta.seq_lens,
            num_extends,
            meta.swa_write_slots[:n],
            None,
            None,
            meta.compressor.window(0, n),
            global_write_floor,
        )
        self.forward_decode_metadata = V41Metadata(
            tables,
            positions[n:],
            requests[n:],
            meta.request_pool_indices,
            meta.seq_lens,
            num_extends,
            meta.swa_write_slots[n:],
            torch.empty((total - n, 128), dtype=torch.int32, device=self.device),
            torch.empty(total - n, dtype=torch.int32, device=self.device),
            meta.compressor.window(n, total),
            None,
            torch.empty(total - n, dtype=torch.int32, device=self.device),
        )
        self._refresh_decode_window(self.forward_decode_metadata)
        self._decoder_view = self._build_decoder_view(
            meta, completes, keeps, identity, kept, forward_mode
        )
        self._prefill_query_shard = (
            None
            if query_shard is None
            else self._partition_prefill_queries(query_shard)
        )
        view = self._decoder_view
        if (
            view.keep_rows is not None
            and view.prefill is not None
            and view.spans
            and query_shard is None
            and self.kvp_size == 1
            and self._uses_paged_prefill_history(view.prefill.positions, forward_mode)
        ):
            # The narrowed rows and their SWA floor become known together.
            # Build one shared layout here for all subsequent decoder sources.
            plan = self._swa_query_plan(
                view.prefill.positions,
                view.prefill.request_indices,
                ForwardMode.EXTEND,
                query_shard=None,
            )
            self._prefill_layout(
                plan,
                self.spec.kv_owners[self.spec.candidate_source],
                ForwardMode.EXTEND,
            )
        self.sparse_topk.clear()

    def _build_decoder_view(
        self,
        meta: V41Metadata,
        completes: list[bool],
        keeps: list[int],
        identity: bool,
        kept: torch.Tensor | None,
        forward_mode: ForwardMode,
    ) -> V41DecoderView:
        """Select the rows the CED decoder layers run on.

        The decoder attends the prompt's last window only, so a chunk that ends
        its prompt keeps its last ``window`` rows. A batch without outputs
        keeps no decoder rows. Otherwise an incomplete chunk retains its
        original single compute row, preserving the numerical shape of the
        other requests, but contributes no logits. Global KV is produced from
        every input row before narrowing. Decode rows are all kept. The scheduler
        never leaves a final chunk shorter than the window, so a kept tail is the
        prompt's last window unless the whole prompt is shorter.
        """
        n = self.forward_prefill_metadata.positions.numel()
        total = meta.positions.numel()
        if identity:
            # Reuse metadata only when both rows and visible SWA history match.
            return V41DecoderView(
                self.query_metadata(forward_mode),
                self.forward_prefill_metadata,
                self._prefill_spans,
                None,
                None,
                tuple(span.offset + span.count - 1 for span in self._prefill_spans),
            )
        rows = []
        spans = []
        logits_rows = []
        view_offset = 0
        for span, keep, done in zip(self._prefill_spans, keeps, completes, strict=True):
            begin = span.offset + span.count - keep
            if kept is None:
                rows.extend(range(begin, span.offset + span.count))
            if keep:
                first_position = span.prefix + span.count - keep
                spans.append(
                    V41PrefillSpan(
                        span.request, view_offset, first_position, keep, first_position
                    )
                )
                if done:
                    logits_rows.append(view_offset + keep - 1)
            view_offset += keep
        k = view_offset
        logits_rows.extend(range(k, k + total - n))
        if kept is None:
            rows.extend(range(n, total))
            keep_rows = self._upload_int64(rows)
            positions = meta.positions[keep_rows]
            requests = meta.request_indices[keep_rows]
            write_slots = meta.swa_write_slots[keep_rows]
        else:
            keep_rows, positions, requests, write_slots = kept.unbind()
        view = V41Metadata(
            meta.block_tables,
            positions,
            requests,
            meta.request_pool_indices,
            meta.seq_lens,
            meta.num_extends,
            write_slots,
            None,
            None,
            meta.compressor.window(0, 0),
            meta.global_write_floor,
        )
        # Without decode rows the view is its own prefill window: consumers
        # hand back the same tensors, and _window recognizes them by identity.
        prefill = (
            view
            if total == n
            else V41Metadata(
                meta.block_tables,
                positions[:k],
                requests[:k],
                meta.request_pool_indices,
                meta.seq_lens,
                meta.num_extends,
                write_slots[:k],
                None,
                None,
                meta.compressor.window(0, 0),
                meta.global_write_floor,
            )
        )
        return V41DecoderView(
            view,
            prefill,
            tuple(spans),
            keep_rows,
            self._upload_int64(logits_rows),
            tuple(logits_rows),
        )

    def decoder_view(self) -> V41DecoderView:
        """Rows for the CED decoder layers of the current forward (see V41DecoderView)."""
        if self._decoder_view is None:
            raise RuntimeError("V4.1 metadata has not been prepared for this forward")
        return self._decoder_view

    def prefill_query_shard(self) -> V41PrefillQueryShard:
        """This rank's rows of the current model-wide QCP prefill."""
        if self._prefill_query_shard is None:
            raise RuntimeError("V4.1 metadata was not prepared with a query shard")
        return self._prefill_query_shard

    def _partition_prefill_queries(self, plan: QueryShardPlan) -> V41PrefillQueryShard:
        """Derive encoder/CED row ownership without slicing cache-write plans.

        Planning uses host spans and the decoder view's host logits rows; it
        never copies a GPU selection to the host or treats a rank boundary as
        a cache prefix. Device row maps are uploaded once per forward.
        """
        view = self.decoder_view()
        sources = {span.request: span for span in self._prefill_spans}
        kept = []
        for span in view.spans:
            source = sources[span.request]
            start = source.offset + span.prefix - source.prefix
            if (
                not source.offset
                <= start
                <= start + span.count
                <= (source.offset + source.count)
            ):
                raise ValueError("V4.1 CED rows fall outside their source request")
            kept.extend(range(start, start + span.count))
        kept_cpu = torch.tensor(kept, dtype=torch.int64)
        sampled_cpu = torch.tensor(view.logits_rows_cpu, dtype=torch.int64)
        decoder_plan = plan.select_rows(
            kept_cpu,
            input_lengths=[span.count for span in view.spans],
            sampled_rows=sampled_cpu,
        )
        local = plan.split_rows(kept_cpu).local_ids
        return V41PrefillQueryShard(
            self._upload_int64(local.tolist()),
            decoder_plan,
            (
                view.logits_rows
                if view.logits_rows is not None
                else self._upload_int64(sampled_cpu.tolist())
            ),
        )

    def _window(self, positions, requests, forward_mode):
        """Canonical window backing (positions, requests), or None for a free subset.

        Canonical windows are the full query metadata of the mode and the CED
        decoder view's prefill rows; both carry host spans and write slots, so
        planning them needs no device snapshot.
        """
        meta = self.query_metadata(forward_mode)
        if positions is meta.positions and requests is meta.request_indices:
            return meta, self._prefill_spans
        view = self._decoder_view
        if (
            view is not None
            and view.prefill is not None
            and positions is view.prefill.positions
            and requests is view.prefill.request_indices
        ):
            return view.prefill, view.spans
        return None

    def query_metadata(self, forward_mode: ForwardMode) -> V41Metadata:
        """Return token positions/request table rows and current per-group tables.

        EXTEND and DECODE select explicit windows; MIXED returns the combined
        request-major token span. Never interpret request_pool_indices as rows.
        """
        meta = (
            self.forward_decode_metadata
            if forward_mode.is_decode()
            else (
                self.forward_prefill_metadata
                if forward_mode.is_extend()
                else self.forward_metadata
            )
        )
        if meta is None:
            raise RuntimeError("V4.1 metadata has not been prepared for this mode")
        return meta

    def _owner_group(self, owner: int) -> str:
        if (
            not 0 <= owner < len(self.spec.kv_owners)
            or self.spec.kv_owners[owner] != owner
        ):
            raise ValueError(f"V4.1 layer {owner} is not a global KV owner")
        return (
            V41_GLOBAL_R2_GROUP_ID
            if self.spec.compress_ratios[owner] == 2
            else V41_GLOBAL_R1_GROUP_ID
        )

    def _kvp_placement(self, group_id: str) -> CachePlacement | None:
        if self.kvp_size == 1 or group_id not in (
            V41_GLOBAL_R1_GROUP_ID,
            V41_GLOBAL_R2_GROUP_ID,
        ):
            return None
        return CachePlacement(
            block_granularity=64,
            virtual_block_count=self.cache_pool.arena.runtime_contract.virtual_block_counts[
                group_id
            ],
            group=self.kvp_group,
            rank=self.kvp_rank,
        )

    def _gather_kvp_history(self, cache, owner, request, rows, forward_mode):
        gid = self._owner_group(owner)
        return gather_paged_history(
            cache,
            self.query_metadata(forward_mode).block_tables[gid][request],
            self._kvp_tables_cpu[gid][request],
            rows=rows,
            placement=self._kvp_placement(gid),
        )

    def cache_slots(
        self,
        group_id: str,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> torch.Tensor:
        """Resolve raw positions to field-relative slots; null/invalid rows are -1.

        Positions and request_indices have equal shape (including selection
        matrices). The caller names the address domain, never a physical page.
        """
        if positions.shape != request_indices.shape:
            raise ValueError("positions and request_indices must have equal shape")
        rows, stride = V41_GROUP_GEOMETRY[group_id]
        meta = self.query_metadata(forward_mode)
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            bounded_group_slots,
        )

        placement = self._kvp_placement(group_id)
        slots = bounded_group_slots(
            positions,
            request_indices,
            meta.block_tables[group_id],
            rows,
            stride,
            1,
            (
                placement.virtual_block_count
                if placement is not None
                else self.cache_pool.arena.cache_group_page_counts[group_id]
            ),
        )
        if placement is not None:
            slots, owned = resolve_cache_slots(slots, placement)
            slots = slots.masked_fill(~owned, -1)
        return slots

    def write_locations(self, layer, forward_mode: ForwardMode) -> torch.Tensor:
        return self.query_metadata(forward_mode).swa_write_slots

    def global_read_slots(
        self,
        owner: int,
        logical_rows: torch.Tensor,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> torch.Tensor:
        """Resolve causal global selections; KVP prefill keeps virtual read slots.

        Remote selections are valid: materialized history is addressed by the
        logical IDs, not these virtual slots. Writes use local cache_slots.
        """
        from tokenspeed_kernel.ops.attention.dsv41 import global_slots

        return global_slots(
            logical_rows,
            positions,
            request_indices,
            *self._global_slot_table(owner, forward_mode),
        )

    def _global_slot_table(self, owner: int, forward_mode: ForwardMode):
        """The owner's (block table, ratio, page bound) global slots resolve with."""
        gid = self._owner_group(owner)
        return (
            self.query_metadata(forward_mode).block_tables[gid],
            self.spec.compress_ratios[owner],
            (
                self.cache_pool.arena.runtime_contract.virtual_block_counts[gid]
                if self.kvp_size > 1
                else self.cache_pool.arena.cache_group_page_counts[gid]
            ),
        )

    @break_point
    def prepare_prefill_stage(self, ctx, capacity: int, *, decoder: bool) -> None:
        self.prefill_stage = None
        mode = ctx.forward_mode
        # With DP counts, a peer's extend also admits local decode and idle rows.
        has_prefill = (
            mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
            if ctx.global_num_tokens is None
            else not ctx.all_decode_or_idle
        )
        if (
            not has_prefill
            or torch.device(self.device).type != "cuda"
            or not self.supports_fused_prefill
            or self.spec.attn_tp_size != 1
            or len(self.spec.indexer_query_group) != 1
            or ctx.query_shard is not None
        ):
            return
        meta = self.decoder_view().metadata if decoder else self.query_metadata(mode)
        if mode.is_mixed():
            prefill = (
                self.decoder_view().prefill
                if decoder
                else self.forward_prefill_metadata
            )
        else:
            prefill = meta if mode.is_extend() else None
        prefill_rows = 0 if prefill is None else prefill.positions.numel()
        with self.cache_pool.arena.memory_saver_adapter.named_region("attention_state"):
            if self._prefill_storage is None:
                self._prefill_storage = V41PrefillStage(
                    self.device, self.spec.max_query_tokens, self.spec.compress_ratios
                )
            stage = self._prefill_storage
            source_slots = pair_slots = None
            if not decoder and stage.source_slots is not None:
                source_slots = self._global_write_slots(
                    V41_GLOBAL_R1_GROUP_ID,
                    1,
                    meta.positions,
                    meta.request_indices,
                    mode,
                )
            if not decoder and stage.pairs is not None:
                pairs = meta.compressor
                pair_slots = self._global_write_slots(
                    V41_GLOBAL_R2_GROUP_ID,
                    2,
                    pairs.pair_positions,
                    pairs.pair_requests,
                    mode,
                )
            prefix = meta.positions[:0]
            if prefill_rows:
                prefix = self._swa_query_plan(
                    prefill.positions,
                    prefill.request_indices,
                    ForwardMode.EXTEND,
                    query_shard=None,
                ).prefix_slots
            stage.refresh(
                meta, capacity, source_slots, pair_slots, prefix, prefill_rows
            )
            stage.swa_current = stage.decoder_swa_current(capacity) if decoder else None
            self.prefill_stage = stage

    def publish_prefill_swa(self, layer_id, swa, rope, norm, *, decoder: bool):
        from tokenspeed_kernel.ops.attention import dsv41

        stage = self.prefill_stage
        cache = self.cache_pool.swa(layer_id)
        # A CED decoder's SWA window starts at its first retained row.
        # An encoder graph can replay with a different prefix on every forward.
        if not decoder:
            dsv41.snapshot_swa_prefix(cache, stage.descriptor, self.swa_format)
        n = swa.shape[0]
        current = (
            stage.swa_current[:n]
            if stage.swa_current is not None
            else swa.new_empty(swa.shape)
        )
        dsv41.swa_rope_scatter(
            swa,
            stage.positions[:n],
            rope,
            cache,
            stage.swa_slots[:n],
            self.swa_format,
            current,
            norm.weight,
            norm.variance_epsilon,
            prefill_counts=stage.counts,
        )
        return current

    @break_point
    def forward_live_queries(
        self,
        ctx,
        q,
        index_q,
        weights,
        current,
        rope,
        sink,
        codes,
        scales,
        *,
        layer_id,
        decoder,
        softmax_scale,
        groups,
    ):
        from tokenspeed_kernel.ops.attention import dsv41

        mode = ctx.forward_mode
        if mode.is_idle() and codes is not None:
            scrub_padding_tail(0, codes, scales)
            return None
        meta = self.decoder_view().metadata if decoder else self.query_metadata(mode)
        live = meta.positions.numel()
        if live > q.shape[0]:
            raise ValueError("V4.1 queries exceed the stage bucket")
        if self.spec.kv_owners[layer_id] == layer_id:
            self._prefill_kv_batch = None
        dst = None
        if codes is not None:
            scrub_padding_tail(live, codes, scales)
            dst = codes[:live], scales[:live]
        if not live:
            return (
                None
                if dst is not None
                else dsv41.allocate_fp8_output(q.device, groups, 0, zeroed=False)
            )
        out = self.forward_v41(
            q[:live],
            current[:live],
            layer_id=layer_id,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=mode,
            index_q=None if index_q is None else index_q[:live],
            index_weights=None if weights is None else weights[:live],
            attn_sink=sink,
            softmax_scale=softmax_scale,
            index_process_group=None,
            swa_rope_cache=rope,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=groups,
            key_rows=None,
            fp8_out=dst,
            swa_prefix_snapshot=self.prefill_stage.prefix,
        )
        return out if dst is None else None

    def _lookup_rows(
        self, source_positions, source_requests, positions, requests
    ) -> torch.Tensor:
        if source_positions.numel() == 0:
            return torch.full_like(positions, -1, dtype=torch.int64)
        grain = self.context_len + 1
        keys, order = (
            source_requests.to(torch.int64) * grain + source_positions
        ).sort()
        return self._lookup_sorted(keys, order, positions, requests)

    def _lookup_sorted(self, keys, order, positions, requests) -> torch.Tensor:
        wanted = requests.to(torch.int64) * (self.context_len + 1) + positions
        index = torch.searchsorted(keys, wanted.contiguous()).clamp_max(
            keys.numel() - 1
        )
        valid = (keys[index] == wanted) & (positions >= 0) & (requests >= 0)
        return order[index].masked_fill(~valid, -1)

    def read_compressor_tail(self, owner, positions, request_indices, forward_mode):
        """Return FP32 [rows, 2, 512] content/score history; missing rows fail."""
        if self.spec.compress_ratios[owner] != 2:
            raise ValueError("Only ratio-2 owners have compressor tails")
        self._owner_group(owner)
        slots = self.cache_slots(
            V41_COMPRESSOR_TAIL_GROUP_ID, positions, request_indices, forward_mode
        )
        return self.cache_pool.compressor_tail(owner)[slots // 2, slots % 2]

    def write_compressor_tail(
        self, owner, content, scores, positions, request_indices, forward_mode
    ) -> None:
        """Store FP32 projected inputs only at LCM-retained token rows.

        Released rows in a prefill are skipped; completed pairs use this
        forward's projection tensors rather than requiring expired tail pages.
        """
        self._owner_group(owner)
        tail = self.cache_pool.compressor_tail(owner)
        if content.shape != (positions.numel(), 512) or scores.shape != content.shape:
            raise ValueError("compressor content/scores must be [tokens, 512]")
        slots = self.cache_slots(
            V41_COMPRESSOR_TAIL_GROUP_ID, positions, request_indices, forward_mode
        )
        from tokenspeed_kernel.ops.attention import dsv41

        if dsv41.has_compressor_kernel(content):
            dsv41.compressor_tail_scatter(content, scores, tail, slots)
        else:
            live = slots >= 0
            tail[slots[live] // 2, slots[live] % 2, 0] = content[live].float()
            tail[slots[live] // 2, slots[live] % 2, 1] = scores[live].float()

    def compress(
        self,
        owner,
        content,
        scores,
        forward_mode,
        norm_weight,
        norm_eps,
        pair_plan: V41CompressorPlan | None = None,
    ):
        """Pool projected inputs in query_metadata(forward_mode) row order.

        Inputs: FP32 [T,512] content/scores for the complete canonical query
        window, plus optional RMSNorm weight and epsilon. Reordered/subset rows
        must not be passed to this entry point. Pairing and tail addresses come
        from the current forward's shared compressor plan; all request history
        stays in LCM. Metadata preparation validates dependencies before layers.
        A supplied pair_plan is sliced to T rows for the current prefill bucket.

        Returns pooled rows and pair-start positions/requests, all with capacity
        T on eager and graph paths. Inactive outputs are zero with coordinates
        -1. With norm_weight, output is BF16 and pooling is rounded to BF16 BEFORE
        RMSNorm; otherwise output is FP32. RoPE remains model-owned.
        """
        plan = (
            self.query_metadata(forward_mode).compressor
            if pair_plan is None
            else pair_plan.window(0, content.shape[0])
        )
        active, pair_positions, pair_requests, previous, slots, write_slots = plan
        positions = pair_positions
        if content.dtype != torch.float32 or scores.dtype != torch.float32:
            raise ValueError("V4.1 ratio-2 projection/pooling requires FP32 inputs")
        if self.spec.compress_ratios[owner] != 2:
            raise ValueError("compress() is only for ratio-2 owners")
        self._owner_group(owner)
        if content.shape != (positions.numel(), 512) or scores.shape != content.shape:
            raise ValueError("compressor content/scores must be [tokens, 512]")
        # Read before any writes: a scheduler-reused tail page must not destroy
        # the odd-prefix input needed by the first completed pair in this chunk.
        tail = self.cache_pool.compressor_tail(owner)
        from tokenspeed_kernel.ops.attention import dsv41

        use_kernels = dsv41.has_compressor_kernel(content)
        if use_kernels:
            pooled = dsv41.compressor_pool(
                content,
                scores,
                previous,
                tail,
                slots,
                active,
                None,
                norm_weight,
                norm_eps,
            )
        else:
            missing = active & (previous < 0)
            pooled = torch.empty_like(content)
            for start in range(0, positions.numel(), 8):
                stop = min(start + 8, positions.numel())
                slot = slots[start:stop].clamp_min(0)
                history = tail[slot // 2, slot % 2]
                prior = previous[start:stop].clamp_min(0)
                prior_content = torch.where(
                    missing[start:stop, None], history[:, 0], content[prior]
                )
                prior_scores = torch.where(
                    missing[start:stop, None], history[:, 1], scores[prior]
                )
                weights = torch.stack(
                    (prior_scores, scores[start:stop]), dim=1
                ).softmax(1)
                pooled[start:stop] = (
                    weights[:, 0] * prior_content + weights[:, 1] * content[start:stop]
                ).masked_fill(~active[start:stop, None], 0)
        if not use_kernels and norm_weight is not None:
            normalized = pooled.to(torch.bfloat16).float()
            normalized = normalized * torch.rsqrt(
                normalized.square().mean(-1, keepdim=True) + norm_eps
            )
            pooled = (normalized * norm_weight.float()).to(torch.bfloat16)
        if use_kernels:
            dsv41.compressor_tail_scatter(content, scores, tail, write_slots)
        else:
            live = write_slots >= 0
            tail[write_slots[live] // 2, write_slots[live] % 2, 0] = content[live]
            tail[write_slots[live] // 2, write_slots[live] % 2, 1] = scores[live]
        return pooled, pair_positions, pair_requests

    def write_global(
        self,
        owner,
        main_kv,
        index_k,
        positions,
        request_indices,
        forward_mode,
        main_rope_cache,
    ) -> None:
        """Store both owner fields, including memory-only positions.

        main_kv is BF16/FP32 [rows,512], index_k [rows,128]. Positions name
        global row STARTS (j*ratio), not pair ends; ratio-1 uses token positions.
        main_rope_cache is None for post-RoPE main rows, or the FP32 RoPE table
        for BF16 pre-RoPE main rows written through the fused global FP4 codec.
        index_k is post-RoPE, or IndexKeyInput for a fused norm/RoPE/cache write.
        Neither path modifies the input rows.
        Both writes are enqueued on the model stream before returning; later
        attention on that stream observes both fields, without a host sync.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        gid = self._owner_group(owner)
        ratio = self.spec.compress_ratios[owner]
        self._index_history.clear()
        # New global rows make any history held by the prefill workspace stale.
        self._prefill_kv_batch = None
        index_values = (
            index_k.values if isinstance(index_k, dsv41.IndexKeyInput) else index_k
        )
        if main_kv.shape != (positions.numel(), 512) or index_values.shape != (
            positions.numel(),
            128,
        ):
            raise ValueError(
                "global main/index rows must have matching positions and dimensions"
            )
        slots = self._global_write_slots(
            gid, ratio, positions, request_indices, forward_mode
        )
        self.write_global_slots(
            owner, main_kv, index_k, positions, slots, main_rope_cache
        )

    def _global_write_slots(self, gid, ratio, positions, request_indices, forward_mode):
        meta = self.query_metadata(forward_mode)
        floor = meta.global_write_floor
        if (
            self.kvp_size == 1
            and positions.device.type == "npu"
            and forward_mode.is_extend()
            and not forward_mode.is_mixed()
        ):
            from tokenspeed_kernel.ops.attention import dsv41
            from tokenspeed_kernel.platform import current_platform

            if current_platform().is_ascend_950:
                return dsv41.global_write_slots(
                    positions,
                    request_indices,
                    meta.block_tables[gid],
                    ratio,
                    self.cache_pool.arena.cache_group_page_counts[gid],
                    floor,
                )
        slots = self.cache_slots(gid, positions, request_indices, forward_mode)
        if floor is not None:
            # A replayed row's global rows already sit in the shared pages the
            # prefix hit claimed: skip every row whose last covered position
            # lies below the request's write floor (a negative slot is skipped
            # by the scatter kernels).
            below = (positions >= 0) & (
                positions + (ratio - 1) < floor[request_indices.clamp_min(0)]
            )
            slots = slots.masked_fill(below, -1)
        return slots

    def write_global_slots(
        self, owner, main_kv, index_k, positions, slots, main_rope_cache
    ):
        from tokenspeed_kernel.ops.attention import dsv41

        if main_rope_cache is None:
            dsv41.cache_scatter(
                main_kv, self.cache_pool.global_kv(owner), slots, self.global_format
            )
        else:
            if self.global_format != "global":
                raise ValueError(
                    "Fused global RoPE requires the global FP4 cache format"
                )
            dsv41.global_rope_scatter(
                main_kv,
                positions,
                main_rope_cache,
                self.cache_pool.global_kv(owner),
                slots,
            )
        if isinstance(index_k, dsv41.IndexKeyInput):
            if self.index_format == "index":
                dsv41.index_key_norm_rope_scatter(
                    index_k.values,
                    index_k.norm_weight,
                    positions,
                    index_k.cos_sin_cache,
                    index_k.norm_eps,
                    self.cache_pool.index_k(owner),
                    slots,
                )
                return
            index_k = dsv41.index_key_norm_rope(
                index_k.values,
                index_k.norm_weight,
                positions,
                index_k.cos_sin_cache,
                index_k.norm_eps,
            )
        dsv41.cache_scatter(
            index_k, self.cache_pool.index_k(owner), slots, self.index_format
        )

    def _selection_rows(self, record, positions, requests):
        if positions is record.positions and requests is record.request_indices:
            return torch.arange(positions.numel(), device=positions.device).masked_fill(
                (positions < 0) | (requests < 0), -1
            )
        # Coverage of a consumer's rows by its source is the selection
        # contract (a source scores the refresh-validated request window, and
        # subset consumers reorder within it); it is not re-verified per round.
        return self._lookup_rows(
            record.positions, record.request_indices, positions, requests
        )

    def plan_indexer_queries(
        self, layer_id, positions, requests, forward_mode, index_process_group
    ) -> InterleavedQueryPlan | None:
        """Plan encoder indexer QCP rows before projection using shared host metadata."""
        from tokenspeed_kernel.ops.attention import dsv41

        owner = self.spec.kv_owners[layer_id]
        source = self.spec.index_sources[layer_id]
        group = self.spec.indexer_query_group
        total = positions.numel()
        if (
            forward_mode.is_mixed()
            or not forward_mode.is_extend()
            or not positions.is_cuda
            or index_process_group is not None
            or owner < 0
            or source != owner
            or layer_id != source
            or layer_id >= self.spec.candidate_source
            or len(group) <= 1
            or total < max(dsv41.index_query_split_min_rows(), len(group))
        ):
            return None
        window = self._window(positions, requests, forward_mode)
        if window is None:
            return None
        ratio = self.spec.compress_ratios[owner]
        visible = max(
            ((span.prefix + span.count) // ratio for span in window[1]), default=0
        )
        if visible < _INDEXER_PARTITION_MIN_HISTORY:
            return None
        return InterleavedQueryPlan(
            total_rows=total, rank=self.spec.indexer_query_rank, size=len(group)
        )

    def select_global(
        self,
        layer_id,
        index_q,
        index_weights,
        positions,
        request_indices,
        forward_mode,
        index_process_group,
        *,
        projected_partition: InterleavedQueryPlan | None = None,
        query_shard: QueryShardPlan | None,
    ):
        """Select/reuse request-local global rows; return (physical slots, lengths).

        Index Q is post-RoPE BF16 [T,Hindex,128] or packed MXFP4 with scaled weights,
        or IndexQueryInput containing pre-RoPE BF16 values, paired with
        unscaled BF16 weights. Preprocessing applies its weight_scale once.
        Sources may omit both when indexer_needs_scores is false; Reuse layers
        always supply None. A sharded indexer must supply its head-reduction
        process group; replicated indexer heads supply None. Candidates survive
        Reindex updates.
        query_shard supplies a model-level row plan: coordinates remain
        the complete canonical window on entry, projections contain local rows,
        and returned selections/candidates stay local. History bounds are taken
        from the full request spans, including requests with no local queries.
        Decode graph Full sources use the refresh's full query window; consumers
        may reorder/subset it. A subset Reindex and its Reuse consumers share the
        same window tensors. Other source windows retain eager coverage validation.
        Full scans device-visible history; Reindex scans shape-bounded candidates.
        Replicated-cache decode scores the caller's complete query batch;
        owner-local history retains per-request windows. Canonical replicated-cache
        prefill bounds each logits tile by index_logit_rows. A long request
        can reuse one packed history across tiles. TP gathers Q/weight once per call.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        if (
            positions.numel() > self.spec.max_query_tokens
            or positions.shape != request_indices.shape
        ):
            raise ValueError(
                "V4.1 selection queries exceed or disagree with the workspace budget"
            )
        source_window = None
        if query_shard is not None:
            if not forward_mode.is_extend() or forward_mode.is_mixed():
                raise ValueError("Model QCP selection requires pure prefill")
            if (
                projected_partition is not None
                or len(self.spec.indexer_query_group) > 1
            ):
                raise ValueError(
                    "Model QCP cannot combine with operator-level indexer QCP"
                )
            source_window = self._window(positions, request_indices, forward_mode)
            if source_window is None or positions.numel() != query_shard.total_rows:
                raise ValueError(
                    "Model QCP selection requires its canonical source window"
                )
            positions = positions[query_shard.local_row_ids]
            request_indices = request_indices[query_shard.local_row_ids]
        owner, source = self.spec.kv_owners[layer_id], self.spec.index_sources[layer_id]
        if owner < 0:
            if index_q is not None or index_weights is not None:
                raise ValueError("SWA-only layers have no indexer")
            return None, None
        if forward_mode.is_mixed():
            raise ValueError(
                "select_global requires the explicit EXTEND or DECODE query window"
            )
        share = self.sparse_topk
        record = share.decode if forward_mode.is_decode() else share.prefill
        if layer_id != source:
            if index_q is not None or index_weights is not None:
                raise ValueError("Reuse layers must not supply index projections")
            if record is None or record.owner != owner or record.source != source:
                raise RuntimeError(
                    "V4.1 Reuse has no compatible selection from this forward"
                )
            if (
                positions is record.positions
                and request_indices is record.request_indices
            ):
                return record.physical_slots, record.lengths
            index = self._selection_rows(record, positions, request_indices)
            rows = record.logical_rows[index.clamp_min(0)].masked_fill(
                index[:, None] < 0, -1
            )
            lens = record.lengths[index.clamp_min(0)].masked_fill(index < 0, 0)
            return (
                self.global_read_slots(
                    owner, rows, positions, request_indices, forward_mode
                ),
                lens,
            )
        history_bound = (
            max((span.prefix + span.count for span in source_window[1]), default=0)
            if source_window is not None
            else self._index_history_bound(positions, request_indices, forward_mode)
        )
        selection_kind = self._index_selection_kind(layer_id, history_bound)
        if (index_q is None) != (index_weights is None):
            raise ValueError("V4.1 index_q and index_weights must be supplied together")
        if index_q is None and selection_kind != "all":
            raise ValueError("V4.1 index sources require index_q and index_weights")
        candidates = (
            record.candidates if record is not None and record.owner == owner else None
        )
        reindex = source != owner
        if reindex and candidates is None:
            raise RuntimeError("V4.1 Reindex is missing candidate-source selections")
        same_candidate_rows = reindex and (
            positions is candidates.positions
            and request_indices is candidates.request_indices
        )
        candidate_index = (
            self._selection_rows(candidates, positions, request_indices)
            if reindex and not same_candidate_rows
            else None
        )
        produce_candidates = layer_id == self.spec.candidate_source
        metadata = self.query_metadata(forward_mode)
        source_table = metadata.block_tables[self._owner_group(owner)]
        table = source_table
        ratio = self.spec.compress_ratios[owner]
        if history_bound is not None:
            table = table[:, : max(1, (history_bound // ratio + 63) // 64)]
        window = (
            source_window or self._window(positions, request_indices, forward_mode)
            if forward_mode.is_extend()
            else None
        )
        spans = window[1] if window is not None else ()
        kvp_decode = self.kvp_size > 1 and forward_mode.is_decode()
        if kvp_decode:
            if (
                positions is not metadata.positions
                or request_indices is not metadata.request_indices
            ):
                raise NotImplementedError(
                    "V4.1 KVP decode requires canonical query rows"
                )
            width = self.spec_num_tokens
            spans = tuple(
                V41PrefillSpan(i, i * width, 0, width, 0)
                for i in range(metadata.seq_lens.numel())
            )
        if window is not None:
            visible_bound = max(
                ((span.prefix + span.count) // ratio for span in spans),
                default=0,
            )
            table = table[:, : max(1, (visible_bound + 63) // 64)]
        index_cache = self.cache_pool.index_k(owner)
        if self.kvp_size > 1 and window is None and not kvp_decode:
            raise NotImplementedError(
                "V4.1 KVP selection requires canonical prefill or decode queries"
            )
        # Full-history residency bounds logical pages. Trim replicated table
        # scratch; the kernel separately bounds work by device-visible lengths.
        if self.kvp_size == 1:
            table = table[:, : max(0, index_cache.shape[0] - 1)]
        candidate_capacity = min(self.spec.candidate_topk, table.shape[1] * 8)
        n = positions.numel()
        partition = self.plan_indexer_queries(
            layer_id, positions, request_indices, forward_mode, index_process_group
        )
        scoring_positions = positions
        scoring_requests = request_indices
        query_group = self.spec.indexer_query_group
        if projected_partition is not None and projected_partition != partition:
            raise ValueError("Projected indexer rows disagree with the query plan")
        expected_rows = (
            projected_partition.local_rows if projected_partition is not None else n
        )
        if isinstance(index_q, dsv41.PreparedIndexQuery):
            index_values = index_q.data
        else:
            index_values = (
                index_q.values
                if isinstance(index_q, dsv41.IndexQueryInput)
                else index_q
            )
        if index_values is not None and (
            index_values.shape[0] != expected_rows
            or index_weights.shape[0] != expected_rows
        ):
            raise ValueError(
                "Indexer projection row count disagrees with its query plan"
            )
        if partition is not None:
            if projected_partition is None:
                index_q = index_q[partition.local_slice]
                index_weights = index_weights[partition.local_slice].contiguous()
            scoring_positions = positions[partition.local_slice].contiguous()
            scoring_requests = request_indices[partition.local_slice].contiguous()
            n = partition.local_rows
            if layer_id not in self._partitioned_index_layers:
                self._partitioned_index_layers.add(layer_id)
                if self.spec.indexer_query_rank == 0:
                    logging.getLogger(__name__).info(
                        f"V4.1 indexer QCP: layer={layer_id}, "
                        f"layout=interleave, size={partition.size}, "
                        f"global_rows={partition.total_rows}, local_rows={n}, "
                        f"local_projection={projected_partition is not None}"
                    )
        # The windows below partition all n query rows, and index_topk fully
        # writes each window's IDs and lengths, including empty/padded history.
        rows = torch.empty(
            (n, self.spec.index_topk), dtype=torch.int32, device=self.device
        )
        lens = torch.empty(n, dtype=torch.int32, device=self.device)
        blocks = torch.empty(
            (n, candidate_capacity if produce_candidates else 0),
            dtype=torch.int32,
            device=self.device,
        )
        block_lens = torch.empty(n, dtype=torch.int32, device=self.device)
        # Canonical replicated-cache prefill batches request windows so one
        # logits tile fits the index_logit_rows budget. KVP windows stay
        # per request; other prefill windows use 256-row tiles and decode
        # scores its whole batch.
        canonical_prefill = window is not None
        query_tile = 1024 if canonical_prefill else 256
        if forward_mode.is_decode():
            query_tile = max(1, n)
        if kvp_decode:
            windows = [
                (span.offset, span.offset + span.count, span)
                for span in spans
                if span.count
            ]
        elif canonical_prefill:
            windows = [
                (span.offset, span.offset + span.count, span)
                for span in spans
                if span.count
            ]
        else:
            windows = [
                (start, min(start + query_tile, n), None)
                for start in range(0, n, query_tile)
            ]
        if query_shard is not None:
            # Keep the complete request list: even empty query owners must join
            # the same KVP history gathers, using the original history bounds.
            windows = [
                (*query_shard.local_bounds(start, stop), span)
                for start, stop, span in windows
            ]
        if partition is not None:
            windows = [
                (*partition.local_bounds(start, stop), span)
                for start, stop, span in windows
            ]
        if canonical_prefill and self.kvp_size == 1:
            windows = self._merge_index_windows(windows, ratio, reindex)
        elif canonical_prefill and not reindex:
            # KVP gathers one request's history per window; only a request whose
            # own logits exceed one call is split.
            windows = self._split_index_windows(windows, ratio)
        # Candidate-source Full passes still gather history for block maxima.
        # Ordinary Full and Reindex exchange only local row candidates.
        local_index_available = (
            kvp_decode
            and not produce_candidates
            and (not reindex or candidate_capacity == self.spec.candidate_topk)
            and index_process_group is None
            and dsv41.local_index_supported(
                index_q, index_cache, candidates.block_ids if reindex else None
            )
        )
        # When one index_topk call selects every query row (replicated-cache
        # decode), it also resolves their physical slots, replacing
        # global_read_slots below; the native selection does it in the kernel
        # that finishes the picks.
        slot_request = None
        if (
            self.kvp_size == 1
            and partition is None
            and (
                (forward_mode.is_decode() and windows == [(0, n, None)])
                or (
                    canonical_prefill
                    and selection_kind == "full"
                    and not reindex
                    and dsv41.prefill_topk_writes_slots(
                        index_values, index_cache, index_process_group
                    )
                )
            )
        ):
            slot_request = dsv41.SelectionSlots(
                torch.empty(
                    (n, self.spec.index_topk), dtype=torch.int32, device=self.device
                ),
                positions,
                request_indices,
                *self._global_slot_table(owner, forward_mode),
            )
        selected_slots = None
        kvp_visible = kvp_requests = kvp_columns = None
        if self.kvp_size > 1:
            # KVP scores one request per window; its windows slice row metadata
            # built once for every query row.
            kvp_visible = (
                ((scoring_positions + 1) // ratio).clamp_min(0).to(torch.int32)
            )
            kvp_requests = scoring_requests.to(torch.int32)
            kvp_width = max(
                (
                    (
                        table.shape[1]
                        if kvp_decode
                        else max(1, ((span.prefix + span.count) // ratio + 63) // 64)
                    )
                    for start, stop, span in windows
                    if start < stop
                ),
                default=0,
            )
            kvp_columns = torch.arange(
                1, kvp_width + 1, device=self.device, dtype=table.dtype
            )[None, :]
        for start, stop, span in windows:
            members = self._index_window_members(span)
            window_history = (
                max((item.prefix + item.count for item, _ in members), default=0)
                if members
                else (history_bound if span is None else span.prefix + span.count)
            )
            selection_kind = self._index_selection_kind(
                layer_id,
                window_history if canonical_prefill else history_bound,
            )
            local_index = local_index_available and selection_kind != "all"
            scoring_cache = index_cache
            if kvp_decode and not local_index:
                scoring_cache = gather_decode_history(
                    index_cache,
                    table[span.request],
                    metadata.seq_lens[span.request] // ratio,
                    placement=self._kvp_placement(self._owner_group(owner)),
                )
            elif self.kvp_size > 1 and not local_index:
                # All owners gather, including ranks with no queries in this request.
                gid = self._owner_group(owner)
                scoring_cache = self._index_history.gather(
                    index_cache,
                    self.query_metadata(forward_mode).block_tables[gid][span.request],
                    self._kvp_tables_cpu[gid][span.request],
                    owner=owner,
                    request=span.request,
                    rows=(span.prefix + span.count) // ratio,
                    placement=self._kvp_placement(gid),
                )
            if start == stop:
                del scoring_cache
                continue
            if self.kvp_size > 1:
                visible = kvp_visible[start:stop]
                width = (
                    table.shape[1]
                    if kvp_decode
                    else max(1, ((span.prefix + span.count) // ratio + 63) // 64)
                )
                if local_index:
                    slots, owned = resolve_cache_slots(
                        table[span.request : span.request + 1].long() * 64,
                        self._kvp_placement(self._owner_group(owner)),
                    )
                    row = (slots // 64).to(torch.int32).masked_fill(~owned, -1)
                else:
                    row = kvp_columns[:, :width]
                tile_table = row.expand(stop - start, -1)
                if kvp_decode:
                    # Decode/verify needs paged Full and candidate-only sparse
                    # Reindex scoring; prefill scores the request's history densely.
                    tile_table = tile_table.contiguous()
                geometry = V41IndexGeometry(
                    scoring_positions,
                    scoring_requests,
                    source_table,
                    tile_table,
                    visible,
                    dsv41.new_index_metadata(
                        tile_table,
                        visible,
                        kvp_requests[start:stop],
                        history_rows=None if kvp_decode else (stop - start,),
                        replicated_kv=False,
                    ),
                )
            else:
                geometry = self._selection_geometry(
                    scoring_positions,
                    scoring_requests,
                    source_table,
                    table,
                    ratio,
                    start,
                    stop,
                    span,
                    forward_mode,
                    immutable_index_k=(
                        scoring_cache
                        if reindex
                        and forward_mode.is_decode()
                        and self._in_model_forward
                        else None
                    ),
                )
            cb = None
            if reindex and selection_kind == "candidates":
                if same_candidate_rows:
                    cb = candidates.block_ids[start:stop]
                else:
                    ci = candidate_index[start:stop]
                    cb = candidates.block_ids[ci.clamp_min(0)].masked_fill(
                        ci[:, None] < 0, -1
                    )
            outputs = (
                rows[start:stop],
                lens[start:stop],
                blocks[start:stop],
                block_lens[start:stop],
            )
            if selection_kind == "all":
                dsv41.index_select_all(
                    geometry.table,
                    geometry.lengths,
                    scoring_cache.shape[0],
                    self.spec.candidate_block_size,
                    outputs,
                )
                if slot_request is not None:
                    # A short request can share a batch with scored windows.
                    target = slot_request[start:stop]
                    target.out.copy_(
                        self.global_read_slots(
                            owner,
                            outputs[0],
                            target.positions,
                            target.requests,
                            forward_mode,
                        )
                    )
                    selected_slots = slot_request.out
                continue
            if local_index:
                packed = dsv41.index_candidates(
                    index_q[start:stop],
                    index_weights[start:stop],
                    index_cache,
                    tile_table,
                    visible,
                    cb,
                    self.spec.index_topk,
                )
                packed = all_gather(packed, self.kvp_group, dim=1)
                dsv41.merge_index_candidates(packed, rows[start:stop], lens[start:stop])
                continue
            query_chunk = _indexer_query_chunk_size(stop - start)
            if len(members) == 1 and not reindex:
                # A single packed history may span several logits tiles.
                query_chunk = min(
                    query_chunk, dsv41.index_logit_rows(geometry.table.shape[1] * 64)
                )
            topk_args = (
                index_q[start:stop],
                index_weights[start:stop],
                scoring_cache,
                geometry.table,
                geometry.lengths,
                cb,
                self.spec.index_topk,
                candidate_capacity if produce_candidates else 0,
                self.spec.candidate_block_size,
                query_chunk,
                256,
                index_process_group,
                outputs,
                None,
                geometry.kernel_metadata,
            )
            if slot_request is None:
                dsv41.index_topk(*topk_args)
            else:
                dsv41.index_topk(*topk_args, slots=slot_request[start:stop])
                selected_slots = slot_request.out
            del scoring_cache
        if partition is not None:
            rows, lens = partition.gather_selection(rows, lens, query_group)
        if produce_candidates:
            candidates = V41Candidates(positions, request_indices, blocks, block_lens)
        slots = selected_slots
        if slots is None:
            slots = self.global_read_slots(
                owner, rows, positions, request_indices, forward_mode
            )
        record = V41Selection(
            owner,
            source,
            positions,
            request_indices,
            rows,
            lens,
            candidates,
            slots,
        )
        if forward_mode.is_decode():
            share.decode = record
        else:
            share.prefill = record
        return slots, lens

    def prepare_global_selection(
        self,
        layer_id,
        index_q,
        index_weights,
        positions,
        requests,
        forward_mode,
        index_process_group,
        *,
        projected_partition: InterleavedQueryPlan | None = None,
    ):
        """Prepare source selection on the caller's stream for this one forward."""
        result = self.select_global(
            layer_id,
            index_q,
            index_weights,
            positions,
            requests,
            forward_mode,
            index_process_group,
            projected_partition=projected_partition,
            query_shard=None,
        )
        key = (layer_id, forward_mode, id(positions), id(requests))
        self._prepared_selections[key] = (positions, requests, result)
        return result

    def fused_index_selection(
        self,
        layer_id: int,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
        outputs: tuple[torch.Tensor, ...] | None = None,
    ) -> IndexSelection:
        """Build an index source's decode selection for an outside kernel.

        An index source's decode selection for a kernel outside this
        backend (a decode monokernel's attention front) to run: the scoring
        geometry and the outputs select_global's replicated-cache decode
        fills, which the forward's later readers (forward_v41,
        decode_core_inputs, its Reuse and Reindex layers) take as this
        layer's selection. The caller's kernel must fill the outputs before
        any of them runs. ``outputs``: the kernel's rows, lengths and slots
        on the symmetric heap (IndexSelection.split), else new buffers.
        """

        owner, source = self.spec.kv_owners[layer_id], self.spec.index_sources[layer_id]
        if (
            not forward_mode.is_decode()
            or self.kvp_size > 1
            or source != layer_id
            or owner < 0
        ):
            raise ValueError("V4.1 fused selection needs a decode index source")
        share = self.sparse_topk
        record = share.decode
        reindex = source != owner
        candidates = (
            record.candidates if record is not None and record.owner == owner else None
        )
        if reindex and candidates is None:
            raise RuntimeError("V4.1 Reindex is missing candidate-source selections")
        metadata = self.query_metadata(forward_mode)
        source_table = metadata.block_tables[self._owner_group(owner)]
        index_cache = self.cache_pool.index_k(owner)
        table = source_table[:, : max(0, index_cache.shape[0] - 1)]
        ratio = self.spec.compress_ratios[owner]
        n = positions.numel()
        geometry = self._selection_geometry(
            positions,
            request_indices,
            source_table,
            table,
            ratio,
            0,
            n,
            None,
            forward_mode,
        )
        produce = layer_id == self.spec.candidate_source
        capacity = min(self.spec.candidate_topk, table.shape[1] * 8)
        i32 = {"dtype": torch.int32, "device": self.device}
        if outputs is None:
            rows = torch.empty((n, self.spec.index_topk), **i32)
            lens = torch.empty(n, **i32)
            slots = torch.empty((n, self.spec.index_topk), **i32)
        else:
            rows, lens, slots = outputs
        blocks = torch.empty((n, capacity if produce else 0), **i32)
        block_lens = torch.empty(n, **i32)
        slot_table, slot_ratio, pages = self._global_slot_table(owner, forward_mode)
        if produce:
            candidates = V41Candidates(positions, request_indices, blocks, block_lens)
        share.decode = V41Selection(
            owner,
            source,
            positions,
            request_indices,
            rows,
            lens,
            candidates,
            slots,
        )
        key = (layer_id, forward_mode, id(positions), id(request_indices))
        self._prepared_selections[key] = (positions, request_indices, (slots, lens))
        if reindex:
            kind = "reindex"
        elif produce:
            kind = "produce"
        else:
            kind = "full"
        return IndexSelection(
            kind=kind,
            cache=index_cache,
            table=geometry.table,
            visible=geometry.lengths,
            candidates=(
                self._candidate_blocks(candidates, positions, request_indices)
                if reindex
                else None
            ),
            slot_table=slot_table,
            ratio=slot_ratio,
            slot_pages=int(pages),
            positions=positions,
            requests=request_indices,
            rows_out=rows,
            lens_out=lens,
            slots_out=slots,
            blocks_out=blocks,
            block_lens=block_lens,
            group=self.spec_num_tokens,
            split=outputs is not None,
        )

    def fused_compressor_write(
        self,
        owner: int,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> CompressorWrite:
        """Build a KV source's decode compressor write for an outside kernel.

        A KV source's decode compressor write for a kernel outside this
        backend (a decode monokernel's attention front) to run, as compress
        and write_global run it: the step's pair plan, the compressor tail
        and the owner's caches and block table.
        """
        if (
            not forward_mode.is_decode()
            or self.kvp_size > 1
            or self.spec.kv_owners[owner] != owner
        ):
            raise ValueError("V4.1 fused compressor needs a decode KV source")
        gid = self._owner_group(owner)
        ratio = self.spec.compress_ratios[owner]
        metadata = self.query_metadata(forward_mode)
        if metadata.global_write_floor is not None:
            raise ValueError("V4.1 fused compressor has no write floor")
        # New global rows make any history held by the prefill workspace stale.
        self._prefill_kv_batch = None
        plan = metadata.compressor
        return CompressorWrite(
            active=plan.active,
            pair_positions=plan.pair_positions,
            pair_requests=plan.pair_requests,
            previous=plan.previous,
            read_slots=plan.read_slots,
            write_slots=plan.write_slots,
            tail=self.cache_pool.compressor_tail(owner) if ratio == 2 else None,
            positions=positions,
            requests=request_indices,
            table=metadata.block_tables[gid],
            pages=int(self.cache_pool.arena.cache_group_page_counts[gid]),
            glb=self.cache_pool.global_kv(owner),
            idx=self.cache_pool.index_k(owner),
        )

    def _candidate_blocks(self, candidates, positions, requests):
        """The candidate blocks of the query rows, as select_global reads them."""
        n = positions.numel()
        if positions is candidates.positions and requests is candidates.request_indices:
            return candidates.block_ids[:n]
        index = self._selection_rows(candidates, positions, requests)
        return (
            candidates.block_ids[index.clamp_min(0)]
            .masked_fill(index[:, None] < 0, -1)
            .contiguous()
        )

    def prepare_decode_index_geometry(
        self, forward_mode: ForwardMode, *, index_heads: int
    ) -> None:
        """Build the decode Full sources' index geometry, on the caller's stream.

        Builds, ahead of the layers, the selection tables and the scorer's
        tile geometry (paged schedules) select_global builds inside the first
        Full source of each owner group (L2 for ratio 2, L20 for ratio 1),
        from the same kernels on the same per-forward metadata, under the
        keys select_global and index_topk look up. Call it after
        begin_indexer_forward, before those layers run; consumers on other
        streams wait for it. index_heads is the indexer's head count.
        A no-op outside replicated-cache decode.
        """
        for layer_id in range(len(self.spec.kv_owners)):
            owner = self.spec.kv_owners[layer_id]
            if self.spec.index_sources[layer_id] == layer_id == owner:
                self._prepare_decode_index(layer_id, forward_mode, None, index_heads)

    def prepare_reindex_index_geometry(
        self, forward_mode: ForwardMode, *, index_heads: int
    ) -> None:
        """Build the Reindex sources' sparse scoring geometry, on the caller's stream.

        Call it after the candidate source's selection, before the first
        Reindex layer: it builds the normalized candidates and the sparse
        schedule that layer would build, from the candidate source's
        published blocks, which every Reindex layer of the forward shares.
        A no-op outside replicated-cache decode or without candidates.
        """
        record = self.sparse_topk.decode
        if record is None or record.candidates is None:
            return
        for layer_id in range(len(self.spec.kv_owners)):
            owner = self.spec.kv_owners[layer_id]
            if (
                self.spec.index_sources[layer_id] == layer_id != owner
                and record.owner == owner
            ):
                self._prepare_decode_index(
                    layer_id, forward_mode, record.candidates, index_heads
                )

    def _prepare_decode_index(self, layer_id, forward_mode, candidates, index_heads):
        """select_global's decode geometry and index_topk preparation for a source.

        Mirrors select_global for replicated-cache decode over the refreshed
        query window: one query tile, no history bound, the table trimmed to
        the index field's pages.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        if not forward_mode.is_decode() or self.kvp_size > 1:
            return
        metadata = self.query_metadata(forward_mode)
        positions, requests = metadata.positions, metadata.request_indices
        n = positions.numel()
        if n == 0 or self._index_selection_kind(layer_id, None) == "all":
            return
        if candidates is not None and not (
            positions is candidates.positions and requests is candidates.request_indices
        ):
            return
        owner = self.spec.kv_owners[layer_id]
        source_table = metadata.block_tables[self._owner_group(owner)]
        index_cache = self.cache_pool.index_k(owner)
        table = source_table[:, : max(0, index_cache.shape[0] - 1)]
        geometry = self._selection_geometry(
            positions,
            requests,
            source_table,
            table,
            self.spec.compress_ratios[owner],
            0,
            n,
            None,
            forward_mode,
            immutable_index_k=(
                index_cache
                if candidates is not None and self._in_model_forward
                else None
            ),
        )
        produce_candidates = layer_id == self.spec.candidate_source
        dsv41.prepare_index_topk(
            index_cache,
            geometry.table,
            geometry.lengths,
            None if candidates is None else candidates.block_ids[0:n],
            self.spec.index_topk,
            (
                min(self.spec.candidate_topk, table.shape[1] * 8)
                if produce_candidates
                else 0
            ),
            index_heads,
            torch.bfloat16,
            _indexer_query_chunk_size(n),
            geometry.kernel_metadata,
        )

    def write_decode_swa(
        self,
        layer_id: int,
        swa_kv: torch.Tensor,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        swa_rope_cache: torch.Tensor | None,
        swa_norm_weight: torch.Tensor | None,
        swa_norm_eps: float,
    ) -> bool:
        """Publish a decode layer's SWA rows on the caller's stream, before
        its forward_v41.

        This is forward_v41's own decode SWA write (same rows, slots, RoPE,
        deferred norm and cache format), issued early: an index-source layer
        can write while its index branch still runs instead of after the
        join. forward_v41 for the same layer, mode, positions and request
        tensors then skips its write; it must receive the same ``swa_kv``.
        Only rows of the refreshed decode window are written early; for any
        other rows this writes nothing and returns False, and forward_v41
        writes them as before. The arguments follow forward_v41's.
        """
        if not forward_mode.is_decode():
            raise ValueError("write_decode_swa takes decode rows only")
        n = positions.numel()
        if (
            not 0 <= layer_id < len(self.spec.kv_owners)
            or request_indices.shape != positions.shape
            or swa_kv.ndim != 2
            or swa_kv.shape[0] != n
        ):
            raise ValueError("V4.1 SWA rows disagree with the decode window")
        if swa_norm_weight is not None and swa_rope_cache is None:
            raise ValueError("A deferred SWA norm requires the SWA RoPE cache")
        window = self._window(positions, request_indices, forward_mode)
        if window is None or n == 0:
            return False
        key = (layer_id, forward_mode, id(positions), id(request_indices))
        if key in self._prepared_swa_writes:
            raise RuntimeError(f"V4.1 layer {layer_id} already wrote its SWA rows")
        self._scatter_decode_swa(
            swa_kv,
            positions,
            self.cache_pool.swa(layer_id),
            window[0].swa_write_slots,
            swa_rope_cache,
            swa_norm_weight,
            swa_norm_eps,
        )
        self._prepared_swa_writes[key] = (positions, request_indices, swa_kv)
        return True

    def write_decode_swa_with_query(
        self,
        layer_id: int,
        swa_kv: torch.Tensor,
        q: torch.Tensor,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        swa_rope_cache: torch.Tensor,
        swa_norm_weight: torch.Tensor,
        swa_norm_eps: float,
        heads_out: int | None,
    ) -> torch.Tensor | None:
        """:meth:`write_decode_swa` (with the deferred norm) and the decode
        query's ``rope_pad_query`` (to ``heads_out`` heads, see
        ``dsv41.rope_pad_query_swa_scatter``) in one launch. Returns the query, or
        None when the rows are not the refreshed decode window: then it wrote
        nothing, and the caller pads the query and forward_v41 writes the
        rows as before."""
        from tokenspeed_kernel.ops.attention import dsv41

        if not forward_mode.is_decode():
            raise ValueError("write_decode_swa_with_query takes decode rows only")
        n = positions.numel()
        if (
            not 0 <= layer_id < len(self.spec.kv_owners)
            or request_indices.shape != positions.shape
            or swa_kv.ndim != 2
            or swa_kv.shape[0] != n
            or q.shape[0] != n
        ):
            raise ValueError("V4.1 SWA rows disagree with the decode window")
        window = self._window(positions, request_indices, forward_mode)
        if window is None or n == 0:
            return None
        key = (layer_id, forward_mode, id(positions), id(request_indices))
        if key in self._prepared_swa_writes:
            raise RuntimeError(f"V4.1 layer {layer_id} already wrote its SWA rows")
        padded = dsv41.rope_pad_query_swa_scatter(
            q,
            positions,
            swa_rope_cache,
            swa_kv,
            positions,
            swa_rope_cache,
            self.cache_pool.swa(layer_id),
            window[0].swa_write_slots,
            self.swa_format,
            swa_norm_weight,
            swa_norm_eps,
            heads_out,
            None,
        )
        self._prepared_swa_writes[key] = (positions, request_indices, swa_kv)
        return padded

    def write_decode_swa_with_q_norm(
        self,
        layer_id: int,
        swa_kv: torch.Tensor,
        q_latent: torch.Tensor,
        q_norm_weight: torch.Tensor,
        q_norm_eps: float,
        scale_layout: str,
        return_normalized: bool,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        swa_rope_cache: torch.Tensor,
        swa_norm_weight: torch.Tensor,
        swa_norm_eps: float,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
        """Write decode SWA rows together with q-latent norm and FP8 quant.

        Runs :meth:`write_decode_swa` (with the deferred norm) and the q
        latent's ``rmsnorm_quantize_fp8_group32`` in one launch (see
        ``dsv41.rmsnorm_quantize_fp8_group32_swa_scatter``).

        Args:
            layer_id: The layer whose SWA cache gets the rows.
            swa_kv: [N, 512] BF16 SWA rows of the decode tokens, not yet
                normalized or rotated; forward_v41 must receive the same tensor.
            q_latent: [N, K] BF16 q latent rows, K a multiple of 32.
            q_norm_weight: [K] BF16 q norm weight.
            q_norm_eps: Positive q norm epsilon.
            scale_layout: Scale layout of the q latent's group-32 scales:
                "canonical", "swizzled", "packed" or "packed_int16", as
                rmsnorm_quantize_fp8_group32 takes it.
            return_normalized: Whether to also return the BF16 normalized q
                latent rows; when False, the first element is None.
            positions: [N] token positions of the decode rows.
            request_indices: [N] request index of each row.
            forward_mode: The decode forward mode.
            swa_rope_cache: SWA RoPE cos/sin cache, indexed by position.
            swa_norm_weight: SWA (kv) norm weight, applied before the RoPE.
            swa_norm_eps: SWA (kv) norm epsilon.

        Returns:
            A tuple (normalized, codes, scales) as rmsnorm_quantize_fp8_group32
            returns it, where normalized is the BF16 normalized rows or None
            when return_normalized is False.

            The whole result is None when no kernel fuses the write here
            (registered for gfx950+ and NVIDIA Blackwell sm100+, for 512-wide
            rows with 64-wide RoPE) or the rows are not the refreshed decode
            window. Then nothing was written: the caller normalizes the latent,
            and forward_v41 writes the rows as before.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        if not forward_mode.is_decode():
            raise ValueError("write_decode_swa_with_q_norm takes decode rows only")
        if not (
            swa_kv.shape[-1] == 512
            and swa_rope_cache.shape[-1] == 64
            and dsv41.has_rmsnorm_quantize_fp8_group32_swa_scatter(q_latent)
        ):
            return None
        n = positions.numel()
        if (
            not 0 <= layer_id < len(self.spec.kv_owners)
            or request_indices.shape != positions.shape
            or swa_kv.ndim != 2
            or swa_kv.shape[0] != n
            or q_latent.shape[0] != n
        ):
            raise ValueError("V4.1 SWA rows disagree with the decode window")
        window = self._window(positions, request_indices, forward_mode)
        if window is None or n == 0:
            return None
        key = (layer_id, forward_mode, id(positions), id(request_indices))
        if key in self._prepared_swa_writes:
            raise RuntimeError(f"V4.1 layer {layer_id} already wrote its SWA rows")
        result = dsv41.rmsnorm_quantize_fp8_group32_swa_scatter(
            q_latent,
            q_norm_weight,
            q_norm_eps,
            scale_layout,
            return_normalized,
            swa_kv,
            positions,
            swa_rope_cache,
            self.cache_pool.swa(layer_id),
            window[0].swa_write_slots,
            self.swa_format,
            swa_norm_weight,
            swa_norm_eps,
            None,
        )
        self._prepared_swa_writes[key] = (positions, request_indices, swa_kv)
        return result

    def decode_swa_slots(
        self,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> torch.Tensor | None:
        """Return the decode window's SWA write slots.

        The decode window's int64 SWA write slots, or None when the rows
        are not that window (the layer then writes them through forward_v41).
        """
        if not forward_mode.is_decode():
            return None
        window = self._window(positions, request_indices, forward_mode)
        return None if window is None else window[0].swa_write_slots

    def decode_core_inputs(
        self,
        layer_id: int,
        positions: torch.Tensor,
        request_indices: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> tuple:
        """Return a decode layer's attention core operands.

        The operands of a decode step's attention outside this backend (a
        decode monokernel's attention core) for layer ``layer_id``, whose SWA
        rows a kernel outside it wrote at :meth:`decode_swa_slots`: the
        window's int32 read slots and lengths, the global cache and the
        layer's int32 global selection (its source's, or for an index source
        the one :meth:`prepare_global_selection` prepared) and lengths, as
        forward_v41's decode reads them. A window-only layer has no global
        cache: the last three are None.
        """
        if self.kvp_size > 1:
            raise ValueError("V4.1 decode core inputs need a local KV cache")
        metadata = self.query_metadata(forward_mode)
        owner = self.spec.kv_owners[layer_id]
        if owner < 0:
            return metadata.swa_read_slots, metadata.swa_read_lens, None, None, None
        prepared = self._prepared_selections.pop(
            (layer_id, forward_mode, id(positions), id(request_indices)), None
        )
        if prepared is None:
            if self.spec.index_sources[layer_id] == layer_id:
                raise ValueError(
                    "V4.1 decode core inputs of an index source need its "
                    "prepared selection"
                )
            global_slots, global_lens = self.select_global(
                layer_id,
                None,
                None,
                positions,
                request_indices,
                forward_mode,
                None,
                projected_partition=None,
                query_shard=None,
            )
        else:
            global_slots, global_lens = prepared[2]
        return (
            metadata.swa_read_slots,
            metadata.swa_read_lens,
            self.cache_pool.global_kv(owner),
            global_slots.to(torch.int32),
            global_lens.to(torch.int32),
        )

    def _scatter_decode_swa(
        self,
        swa_kv,
        positions,
        cache,
        locations,
        swa_rope_cache,
        swa_norm_weight,
        swa_norm_eps,
    ) -> None:
        from tokenspeed_kernel.ops.attention import dsv41

        if swa_rope_cache is None:
            dsv41.cache_scatter(swa_kv, cache, locations, self.swa_format)
        else:
            dsv41.swa_rope_scatter(
                swa_kv,
                positions,
                swa_rope_cache,
                cache,
                locations,
                self.swa_format,
                None,
                swa_norm_weight,
                swa_norm_eps,
            )

    def _swa_query_plan(
        self,
        positions,
        requests,
        forward_mode,
        *,
        query_shard: QueryShardPlan | None,
    ) -> V41SWAQueryPlan:
        """Validate one prefill query window and retain only address scratch.

        Canonical spans reuse the scheduler's CPU lengths: one slot lookup
        covers every request's old SWA prefix, and each query's window rows
        follow from its position. Arbitrary reordered or subset windows take
        one host metadata snapshot. Strong references distinguish equal-sized
        windows; only the latest plan per mode is held. Every metadata refresh
        invalidates these plans. No KV payload is cached.
        """

        if query_shard is not None:
            if not forward_mode.is_extend() or forward_mode.is_mixed():
                raise ValueError("V4.1 sharded SWA requires pure prefill")
            if positions.numel() != query_shard.total_rows:
                raise ValueError("V4.1 SWA source rows disagree with the query shard")
            window = self._window(positions, requests, forward_mode)
            if window is None:
                raise ValueError("V4.1 sharded SWA requires a canonical source window")
            source = self._swa_query_plan(
                positions, requests, forward_mode, query_shard=None
            )
            # Retain both identities: equal row counts do not imply equal ownership.
            key = (id(source), id(query_shard))
            cached = self._sharded_swa_plans.get(key)
            if cached is not None and cached[0] is source and cached[1] is query_shard:
                return cached[2]
            from tokenspeed_kernel.ops.attention.dsv41 import prefill_swa_indices

            local = query_shard.local_row_ids
            begins = [0] * window[0].num_extends
            for span in window[1]:
                begins[span.request] = span.swa_prefix_begin
            with self.cache_pool.arena.memory_saver_adapter.named_region(
                "attention_state"
            ):
                local_positions, local_requests = positions[local], requests[local]
                local_clamped_positions = source.clamped_positions_i32[local]
                indices = prefill_swa_indices(
                    local_positions,
                    local_requests,
                    self._upload_int64(begins),
                    V41_WINDOW_SIZE,
                )
            plans = []
            for request in source.requests:
                rows = request.rows
                # Canonical windows have contiguous request spans. Preserve
                # every request (even with no local query) for KV collectives.
                start, stop = query_shard.local_bounds(rows.start, rows.stop)
                local_rows = slice(start, stop)
                plans.append(
                    V41PrefillRequestPlan(
                        request.request,
                        local_rows,
                        request.last_position,
                        request.prefix_slots,
                        indices[local_rows],
                        request.history_slots,
                        current_rows=rows,
                    )
                )
            result = V41SWAQueryPlan(
                local_positions,
                local_requests,
                tuple(plans),
                source.prefix_slots,
                local_clamped_positions,
                None,
            )
            self._sharded_swa_plans[key] = (source, query_shard, result)
            return result
        key = (forward_mode, id(positions))
        plan = self._swa_plans.get(key)
        if (
            plan is not None
            and plan.positions is positions
            and plan.request_indices is requests
        ):
            return plan
        with self.cache_pool.arena.memory_saver_adapter.named_region("attention_state"):
            window = self._window(positions, requests, forward_mode)
            if window is not None:
                # A span holds positions [prefix, prefix + count) in consecutive
                # rows after its old SWA prefix [swa_prefix_begin, prefix). Keys
                # before swa_prefix_begin are outside the window: a replayed or CED
                # decoder row sees only [max(begin, i - 127), i].
                spans = [span for span in window[1] if span.count]
                prefix_counts = [span.prefix - span.swa_prefix_begin for span in spans]
                first_row = spans[0].offset if spans else 0
                stop_row = first_row
                begins = {}
                prefix_positions, prefix_requests = [], []
                for span, prefix_count in zip(spans, prefix_counts, strict=True):
                    if (
                        span.offset != stop_row
                        or prefix_count < 0
                        or span.request in begins
                    ):
                        raise ValueError("V4.1 canonical spans must be consecutive")
                    begins[span.request] = span.swa_prefix_begin
                    prefix_positions.extend(range(span.swa_prefix_begin, span.prefix))
                    prefix_requests.extend([span.request] * prefix_count)
                    stop_row += span.count
                # One lookup resolves every request's old prefix, in request order.
                prefix_slots = (
                    self.cache_slots(
                        V41_SWA_GROUP_ID,
                        self._upload_int64(prefix_positions),
                        self._upload_int64(prefix_requests),
                        forward_mode,
                    )
                    if prefix_positions
                    else torch.empty(0, dtype=torch.int64, device=self.device)
                )
                plans = []
                if spans:
                    rows = slice(first_row, stop_row)
                    first_keys = self._upload_int64(
                        [begins.get(request, 0) for request in range(max(begins) + 1)]
                    )
                    # Row r of a request's [old prefix | step rows] holds position
                    # swa_prefix_begin + r; a query at i reads rows of i - 127 .. i.
                    if positions.device.type == "npu":
                        split_indices = [None] * len(spans)
                    else:
                        indices = (positions[rows] - first_keys[requests[rows]]).to(
                            torch.int32
                        )[:, None] + torch.arange(
                            -127, 1, dtype=torch.int32, device=self.device
                        )
                        if min(prefix_counts) < 127:
                            indices.masked_fill_(indices < 0, -1)
                        split_indices = indices.split([span.count for span in spans])
                    for span, request_prefix_slots, request_indices in zip(
                        spans,
                        prefix_slots.split(prefix_counts),
                        split_indices,
                        strict=True,
                    ):
                        plans.append(
                            V41PrefillRequestPlan(
                                span.request,
                                slice(span.offset, span.offset + span.count),
                                span.prefix + span.count - 1,
                                request_prefix_slots,
                                request_indices,
                                {},
                            )
                        )
                plan = V41SWAQueryPlan(
                    positions,
                    requests,
                    tuple(plans),
                    prefix_slots,
                    positions.clamp_min(0).to(torch.int32),
                    {} if positions.device.type == "npu" else None,
                )
                self._swa_plans[key] = plan
                return plan
            # This is prefill-only control metadata. All layer consumers share
            # the resulting plan; decode/capture never reads device values here.
            with allow_host_sync("prefill-only SWA plan grouping"):
                snapshot = torch.stack((requests, positions), dim=-1).cpu().tolist()
            grouped = {}
            for row, (request, position) in enumerate(snapshot):
                if request >= 0 and position >= 0:
                    grouped.setdefault(request, []).append((row, position))
            plans = []
            for request, entries in grouped.items():
                rows = self._upload_int64([row for row, _ in entries])
                current_positions = positions[rows]
                current = {position for _, position in entries}
                needed = set()
                for position in current:
                    needed.update(range(max(0, position - 127), position + 1))
                prefix_positions = self._upload_int64(sorted(needed - current))
                prefix_slots = self.cache_slots(
                    V41_SWA_GROUP_ID,
                    prefix_positions,
                    torch.full_like(prefix_positions, request),
                    forward_mode,
                )
                workspace_positions = torch.cat((prefix_positions, current_positions))
                keys, order = workspace_positions.sort()
                wanted = current_positions[:, None] - torch.arange(
                    127, -1, -1, device=self.device
                )
                lookup = torch.searchsorted(keys, wanted.contiguous()).clamp_max(
                    keys.numel() - 1
                )
                indices = (
                    order[lookup]
                    .masked_fill((wanted < 0) | (keys[lookup] != wanted), -1)
                    .to(torch.int32)
                )
                plans.append(
                    V41PrefillRequestPlan(
                        request, rows, max(current), prefix_slots, indices, {}
                    )
                )
            prefix_slots = (
                torch.cat([request.prefix_slots for request in plans])
                if plans
                else torch.empty(0, dtype=torch.int64, device=self.device)
            )
            plan = V41SWAQueryPlan(
                positions,
                requests,
                tuple(plans),
                prefix_slots,
                positions.clamp_min(0).to(torch.int32),
                None,
            )
            self._swa_plans[key] = plan
            return plan

    def _uses_paged_prefill_history(self, positions, forward_mode):
        from tokenspeed_kernel.platform import current_platform

        return (
            positions.device.type == "npu"
            and current_platform().is_ascend_950
            and self.global_format == "global"
            and forward_mode.is_extend()
            and not forward_mode.is_mixed()
        )

    def _prefill_layout(self, plan, owner, forward_mode) -> V41PrefillLayout:
        """Pack a plan's requests into batches of the persistent KV workspace.

        Requests fill a batch in plan order, each taking its owner history and
        its SWA keys (old prefix plus step rows); one that does not fit starts
        the next batch. The workspace holds several worst-case requests, so any
        one request fits. Layers with the same plan and compression ratio share
        page addressing. Layers with the same request groups share SWA maps.
        """
        ratio = self.spec.compress_ratios[owner] if owner >= 0 else 0
        key = (id(plan), ratio)
        layout = self._prefill_layouts.get(key)
        if layout is not None and layout.plan is plan:
            return layout
        groups, pending, rows = [], [], 0
        prefix_offset = 0
        for request_plan in plan.requests:
            prefix_count = request_plan.prefix_slots.numel()
            current = (
                request_plan.current_rows
                if request_plan.current_rows is not None
                else request_plan.rows
            )
            history = (request_plan.last_position + 1) // ratio if owner >= 0 else 0
            need = history + prefix_count + self._row_count(current)
            if need > self._prefill_kv_rows:
                raise RuntimeError("V4.1 prefill request exceeds the KV workspace")
            if pending and rows + need > self._prefill_kv_rows:
                groups.append(pending)
                pending, rows = [], 0
            pending.append((request_plan, prefix_offset, current, history))
            rows += need
            prefix_offset += prefix_count
        if pending:
            groups.append(pending)
        with self.cache_pool.arena.memory_saver_adapter.named_region("attention_state"):
            paged_global = self._uses_paged_prefill_history(
                plan.positions, forward_mode
            )
            batches = tuple(
                self._prefill_batch(
                    group,
                    plan,
                    ratio,
                    paged_global=paged_global and self.kvp_size == 1,
                )
                for group in groups
            )
            history_slots = tuple(
                (
                    self._prefill_history_slots(batch, owner, forward_mode)
                    if owner >= 0
                    and self.kvp_size == 1
                    and batch.histories
                    and not paged_global
                    else None
                )
                for batch in batches
            )
        layout = V41PrefillLayout(plan, batches, history_slots)
        self._prefill_layouts[key] = layout
        return layout

    def _prefill_history_slots(self, batch, owner, forward_mode) -> torch.Tensor:
        """Owner history slots of a batch's requests, in workspace order.

        One lookup resolves every request still missing slots for the owner's
        ratio; the request plans keep them for other layouts of the ratio.
        """
        ratio = self.spec.compress_ratios[owner]
        missing = [
            request
            for request, _, _ in batch.histories
            if ratio not in request.history_slots
        ]
        if len(missing) == 1:
            self._prefill_global_history(missing[0], owner, forward_mode)
        elif missing:
            counts = [(request.last_position + 1) // ratio for request in missing]
            total = sum(counts)
            slots = torch.empty(0, dtype=torch.int64, device=self.device)
            if total:
                host = self._upload_int64(
                    counts + [request.request for request in missing]
                )
                counts_t, requests_t = host[: len(missing)], host[len(missing) :]
                members = torch.repeat_interleave(counts_t, output_size=total)
                starts = counts_t.cumsum(0) - counts_t
                positions = torch.arange(total, device=self.device) - starts[members]
                slots = self.cache_slots(
                    self._owner_group(owner),
                    positions * ratio,
                    requests_t[members],
                    forward_mode,
                )
            for request, request_slots in zip(
                missing, slots.split(counts), strict=True
            ):
                request.history_slots[ratio] = request_slots
            if len(missing) == len(batch.histories):
                return slots
        parts = [request.history_slots[ratio] for request, _, _ in batch.histories]
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _prefill_batch(self, entries, plan, ratio, *, paged_global) -> V41PrefillBatch:
        device = self.device
        histories = []
        history_rows = 0
        for request, _, _, count in entries:
            histories.append((request, history_rows, count))
            history_rows += count
        if plan.workspace_rows is not None:
            first, last = entries[0][0], entries[-1][0]
            query_rows = slice(first.rows.start, last.rows.stop)
            group = (first.request, last.request)
            shared = plan.workspace_rows.get(group)
            if shared is None:
                shared = self._canonical_workspace_rows(
                    entries,
                    plan.request_indices[query_rows],
                    plan.positions[query_rows],
                    paged_global=paged_global,
                )
                plan.workspace_rows[group] = shared
            prefix_spans = []
            preceding_prefix_rows = 0
            for req, _, current, _ in entries:
                count = req.prefix_slots.numel()
                if count:
                    dst = (
                        history_rows
                        + current.start
                        - first.rows.start
                        + preceding_prefix_rows
                    )
                    prefix_spans.append((req.prefix_slots, dst, dst + count))
                    preceding_prefix_rows += count
            return V41PrefillBatch(
                history_rows
                + shared.prefix_target.numel()
                + shared.current_target.numel(),
                history_rows,
                history_rows,
                tuple(histories),
                shared.history_spans.get(ratio),
                query_rows,
                shared.prefix_source,
                shared.prefix_target,
                shared.current_source,
                shared.current_target,
                shared.swa_indices,
                shared.history_bases[ratio],
                tuple(prefix_spans),
                shared.rope_positions,
            )
        history_spans = (
            self._upload_int64(
                [
                    v
                    for req, start, count in histories
                    for v in (req.request, start, count)
                ]
            ).view(-1, 3)
            if paged_global and ratio
            else None
        )
        query_parts, swa_parts = [], []
        query_counts, swa_shifts, history_bases = [], [], []
        prefix_source, prefix_target = [], []
        current_source, current_target = [], []
        history_start, swa_start = 0, history_rows
        prefix_spans = []
        for request_plan, prefix_offset, current, history in entries:
            prefix_count = request_plan.prefix_slots.numel()
            current_count = self._row_count(current)
            swa_count = prefix_count + current_count
            queries = self._row_count(request_plan.rows)
            if queries:
                # Requests without local queries only join history gathers.
                if prefix_count:
                    prefix_spans.append(
                        (
                            request_plan.prefix_slots,
                            swa_start,
                            swa_start + prefix_count,
                        )
                    )
                prefix_source.append(slice(prefix_offset, prefix_offset + prefix_count))
                prefix_target.append(slice(swa_start, swa_start + prefix_count))
                current_source.append(current)
                current_target.append(
                    slice(swa_start + prefix_count, swa_start + swa_count)
                )
                query_parts.append(request_plan.rows)
                # Local SWA indices address [old prefix | step rows].
                swa_parts.append(request_plan.swa_indices)
                query_counts.append(queries)
                swa_shifts.append(swa_start)
                history_bases.append(history_start)
                swa_start += swa_count
            history_start += history
        if not swa_parts:
            swa_indices = torch.empty(
                (0, V41_WINDOW_SIZE), dtype=torch.int32, device=device
            )
            history_base = torch.empty(0, dtype=torch.int32, device=device)
        elif len(swa_parts) == 1:
            local, shift = swa_parts[0], swa_shifts[0]
            swa_indices = (
                local if shift == 0 else torch.where(local >= 0, local + shift, local)
            )
            history_base = torch.full(
                (query_counts[0],), history_bases[0], dtype=torch.int32, device=device
            )
        else:
            local = torch.cat(swa_parts)
            requests = len(swa_parts)
            host = self._upload_int64(query_counts + swa_shifts + history_bases)
            # [queries, 2]: each query's request (SWA shift, history base).
            per_query = torch.repeat_interleave(
                host[requests:].view(2, requests).t(),
                host[:requests],
                dim=0,
                output_size=local.shape[0],
            ).to(torch.int32)
            swa_indices = torch.where(local >= 0, local + per_query[:, :1], local)
            history_base = per_query[:, 1].contiguous()
        rows = self._joined_prefill_rows(query_parts)
        rope_positions = (
            plan.clamped_positions_i32[rows]
            if ratio == 0
            and rows is not None
            and plan.positions.device.type == "npu"
            and self.supports_fused_prefill
            else None
        )
        return V41PrefillBatch(
            swa_start,
            history_rows,
            0,
            tuple(histories),
            history_spans,
            rows,
            self._joined_prefill_rows(prefix_source),
            self._joined_prefill_rows(prefix_target),
            self._joined_prefill_rows(current_source),
            self._joined_prefill_rows(current_target),
            swa_indices,
            history_base,
            tuple(prefix_spans),
            rope_positions,
        )

    def _canonical_workspace_rows(
        self, entries, requests, positions, *, paged_global
    ) -> V41SWAWorkspaceRows:
        from tokenspeed_kernel.ops.attention.dsv41 import prefill_workspace_rows

        # Source rows are contiguous within a group, including a narrowed CED
        # view. A different owner only shifts the SWA segment past its history.
        ratios = sorted(set(self.spec.compress_ratios) | {0})
        history_bases = [0] * len(ratios)
        history_by_ratio = {ratio: [] for ratio in ratios if paged_global and ratio}
        first = entries[0][0]
        width = 4 + len(ratios)
        spans = [0] * ((entries[-1][0].request - first.request + 1) * width)
        prefix_rows = 0
        for req, prefix_source, current, _ in entries:
            prefix_count = req.prefix_slots.numel()
            start = (req.request - first.request) * width
            spans[start : start + width] = [
                current.start - first.rows.start,
                prefix_rows,
                prefix_source,
                prefix_count,
                *history_bases,
            ]
            prefix_rows += prefix_count
            for i, ratio in enumerate(ratios):
                if ratio:
                    count = (req.last_position + 1) // ratio
                    if paged_global:
                        history_by_ratio[ratio].extend(
                            (req.request, history_bases[i], count)
                        )
                    history_bases[i] += count
        # All layers using this request group share one immutable descriptor
        # upload, including contiguous (request, offset, count) triples for
        # each paged history reader. Requests skipped by CED have no triples.
        span_words = len(spans)
        for values in history_by_ratio.values():
            spans.extend(values)
        descriptor = self._upload_int64(spans)
        history_spans = {}
        offset = span_words
        for ratio, values in history_by_ratio.items():
            history_spans[ratio] = descriptor.narrow(0, offset, len(values)).view(-1, 3)
            offset += len(values)
        rope = (
            torch.empty(requests.shape, dtype=torch.int32, device=requests.device)
            if positions.device.type == "npu" and self.supports_fused_prefill
            else None
        )
        prefix, current, indices, bases = prefill_workspace_rows(
            requests,
            descriptor[:span_words].view(-1, width),
            first.request,
            first.rows.start,
            prefix_rows,
            V41_WINDOW_SIZE,
            rope_io=None if rope is None else (positions, rope),
        )
        return V41SWAWorkspaceRows(
            prefix[0],
            prefix[1],
            current[0],
            current[1],
            indices,
            dict(zip(ratios, bases.unbind(), strict=True)),
            rope,
            history_spans,
        )

    @staticmethod
    def _row_count(rows: slice | torch.Tensor) -> int:
        if isinstance(rows, slice):
            return rows.stop - rows.start
        return rows.numel()

    def _prefill_rows(self, rows) -> torch.Tensor:
        if isinstance(rows, slice):
            return torch.arange(rows.start, rows.stop, device=self.device)
        return rows.to(torch.int64)

    def _joined_prefill_rows(self, parts):
        """One slice for consecutive slices, else int64 row indices; None if empty."""
        parts = [
            part
            for part in parts
            if (part.stop > part.start if isinstance(part, slice) else part.numel())
        ]
        if not parts:
            return None
        if all(isinstance(part, slice) for part in parts) and all(
            left.stop == right.start for left, right in zip(parts, parts[1:])
        ):
            return slice(parts[0].start, parts[-1].stop)
        return torch.cat([self._prefill_rows(part) for part in parts])

    def _prefill_global_history(self, plan, owner, forward_mode):
        ratio = self.spec.compress_ratios[owner]
        if ratio not in plan.history_slots:
            count = (plan.last_position + 1) // ratio
            positions = torch.arange(0, count * ratio, ratio, device=self.device)
            plan.history_slots[ratio] = self.cache_slots(
                self._owner_group(owner),
                positions,
                torch.full_like(positions, plan.request),
                forward_mode,
            )
        return plan.history_slots[ratio]

    def _holds_prefill_histories(self, owner: int, batch: V41PrefillBatch) -> bool:
        """Whether the prefill workspace holds this owner's batch histories."""
        held = self._prefill_kv_batch
        return owner >= 0 and held is not None and held[0] == owner and held[1] is batch

    def _prefill_attention_indices(
        self,
        batch: V41PrefillBatch,
        logical_rows: torch.Tensor,
        global_slots: torch.Tensor,
    ) -> torch.Tensor:
        """Workspace attention indices of a batch's queries.

        Each query reads its SWA rows, then its selected history rows shifted
        to its request's history in the workspace, as int32 built in one
        kernel. Reuse layers pass their source's selection tensors, so they
        share one build until the index scratch is cleared.

        Args:
            batch: The batch whose query_rows select the queries.
            logical_rows: [T, K] selected request-local history rows.
            global_slots: [T, K] physical slots of logical_rows.

        Returns:
            Contiguous int32 [queries, WINDOW + K] workspace rows, -1 for none.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        entry = self._prefill_indices.get(id(batch))
        if (
            entry is not None
            and entry[0] is batch
            and entry[1] is logical_rows
            and entry[2] is global_slots
        ):
            return entry[3]
        indices = dsv41.prefill_indices(
            batch.swa_indices,
            logical_rows,
            global_slots,
            batch.query_rows,
            batch.history_base,
            swa_offset=0,
        )
        # The entry pins batch, so its id cannot name another batch meanwhile.
        self._prefill_indices[id(batch)] = (batch, logical_rows, global_slots, indices)
        return indices

    def _local_decode_selection(self, owner, slots, lengths, swa_lengths):
        from tokenspeed_kernel.ops.attention import dsv41

        # Reuse only identical selection tensors within this forward. Subset
        # windows and Reindex results have their own tensors and cannot alias.
        key = (owner, id(slots), id(lengths), id(swa_lengths))
        entry = self._local_decode_selections.get(key)
        if entry is not None:
            return entry[3:]
        local_slots, owned = resolve_cache_slots(
            slots, self._kvp_placement(self._owner_group(owner))
        )
        local_slots, local_counts = dsv41.compact_slots(
            local_slots.masked_fill(~owned, -1), lengths
        )
        local_swa_lengths = (
            swa_lengths if self.kvp_rank == 0 else torch.zeros_like(swa_lengths)
        )
        # Retain the source tensors so their identities cannot be recycled.
        entry = (
            slots,
            lengths,
            swa_lengths,
            local_slots,
            local_counts,
            local_swa_lengths,
        )
        self._local_decode_selections[key] = entry
        return entry[3:]

    def _decode_schedule(self, swa_lens, global_lens):
        from tokenspeed_kernel.ops.attention import dsv41

        from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing

        # The native schedule is a function of the per-request lengths, so
        # layers that read the same length tensors within one forward share
        # one producer and its GPU work runs once. Every forward starts from
        # an empty table: a producer initialized by an earlier forward (or by
        # warmup during capture) would skip its length-dependent GPU work.
        key = (id(swa_lens), id(global_lens))
        entry = self._decode_schedules.get(key)
        if entry is not None and entry[0] is swa_lens and entry[1] is global_lens:
            return entry[2]
        schedule = dsv41.new_attention_schedule()
        if schedule is not None:
            self._decode_schedules[key] = (swa_lens, global_lens, schedule)
            if is_current_stream_capturing(swa_lens.device):
                self._decode_schedule_keepalive.append(schedule)
        return schedule

    @property
    def supports_fused_attention(self) -> bool:
        # FP8 output must follow the complete softmax, not a DCP partial.
        return self.kvp_size == 1

    @property
    def supports_mxfp8_output(self) -> bool:
        # forward_v41(mxfp8_out=True) may return paged decode output as
        # group-32 MXFP8 codes and scales.
        return True

    @property
    def supports_canonical_fused_decode(self) -> bool:
        return (
            self.supports_fused_attention
            and self.swa_format == "swa"
            and self.global_format == "global"
        )

    @property
    def supports_fused_prefill(self) -> bool:
        # Prefill with a query group exchanges BF16 partial heads and merges
        # them. The fused kernel returns the output already permuted, grouped
        # and cast, so exchanging it would mean undoing all three.
        return self.supports_fused_attention and (
            len(self.spec.attention_query_group) == 1
        )

    @property
    def pads_decode_query_heads(self) -> bool:
        # Decode kernels take the 64-head padded query when local heads differ
        # from the kernel heads.
        return True

    def plan_grouped_decode(
        self,
        layer_id: int,
        q: torch.Tensor,
        groups: int,
        inverse_rope: torch.Tensor | None,
    ) -> V41GroupedDecode | None:
        """Choose the canonical FP8 epilogue before the query prologue pads heads."""
        from tokenspeed_kernel.ops.attention import dsv41

        if (
            inverse_rope is not None
            and self.spec.kv_owners[layer_id] >= 0
            and self.supports_canonical_fused_decode
            and dsv41.can_use_h16_decode(q, groups, self.spec.index_topk)
        ):
            return V41GroupedDecode(q.shape[1], inverse_rope)
        return None

    def forward_v41(
        self,
        q,
        swa_kv,
        *,
        layer_id: int,
        positions,
        request_indices,
        forward_mode: ForwardMode,
        index_q,
        index_weights,
        attn_sink,
        softmax_scale: float,
        index_process_group,
        swa_rope_cache,
        swa_norm_weight,
        swa_norm_eps,
        fused_decode_groups: int | None,
        out_rope_cache=None,
        grouped_decode: V41GroupedDecode | None = None,
        key_rows: QueryShardGather | None,
        fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        swa_prefix_snapshot: torch.Tensor | None = None,
        prefill_query_rope_cache: torch.Tensor | None = None,
        query_rope_cache: torch.Tensor | None = None,
        mxfp8_out: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Joint SWA/global attention; returns BF16 [T,Hlocal,512].

        The output is BEFORE inverse RoPE unless out_rope_cache (the inverse
        FP32 [positions,64] table) is given; then it is rotated with it.
        With query_rope_cache (pure prefill or decode without a model query
        shard), q is not yet rotated: its RoPE tail is rotated with that table,
        inside the attention kernel where one serves it and otherwise in place.

        With grouped_decode, the post-RoPE heads return the canonical
        grouped FP8 input (codes and scales) after the complete local softmax.

        With fused_decode_groups, q instead uses the prepared weight's unrotated
        layout. Local decode, prefill and mixed batches return grouped FP8
        codes/scales after inverse RoPE for one matching prepared output
        projection. Prefill batches and the mixed decode suffix fill disjoint
        rows. fp8_out optionally supplies the writable destination, including
        a row view of a graph bucket. Skipped rows of arbitrary maps get zeros.
        SWA uses the same RoPE table. Operator query context parallelism keeps
        the BF16 return.

        q and swa_kv are [T,Hlocal,512] / [T,512]. q is post-RoPE; SWA can
        defer RMSNorm and RoPE using swa_norm_weight/eps and swa_rope_cache.
        Each SWA input
        corresponds to the explicit query positions/requests. Global memory is
        written separately by write_global; index inputs follow select_global.
        Prefill SWA writes follow all old-prefix reads, using only LCM-retained
        pages. Decode publishes the current row before its paged read; it cannot
        alias the preceding 127 logical rows. CED callers supply the required SWA
        activation range, not only the final output position. Supplying
        swa_prefix_snapshot means the cache write is complete. It holds the
        old prefix and swa_kv contains the restored current rows.

        With key_rows, q and swa_kv hold local query rows while positions and
        request_indices describe the complete canonical source window. The
        source SWA is gathered before reading/writing cache; only local queries
        are evaluated. Global selections and Reindex candidates remain query-local.

        With mxfp8_out, paged decode rotated back by out_rope_cache may instead
        return E4M3 codes [T,Hlocal,512] and UE8M0 scales [T,Hlocal*16] of the
        BF16 output (group 32) where a kernel serves it; callers handle both.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        if grouped_decode is not None and (
            not forward_mode.is_decode()
            or not self.supports_canonical_fused_decode
            or fused_decode_groups is not None
            or out_rope_cache is not None
            or mxfp8_out
            or key_rows is not None
        ):
            raise ValueError("Grouped FP8 output needs a complete local paged decode")
        if query_rope_cache is not None and (
            not (forward_mode.is_extend() or forward_mode.is_decode())
            or forward_mode.is_mixed()
            or key_rows is not None
            or fused_decode_groups is not None
        ):
            raise ValueError(
                "A deferred query RoPE requires pure prefill or decode without a "
                "query shard or fused output"
            )
        if prefill_query_rope_cache is not None and (
            not forward_mode.is_extend() or fused_decode_groups is None
        ):
            raise ValueError("A separate query RoPE table requires fused prefill")
        fused_query_rope_cache = (
            swa_rope_cache
            if prefill_query_rope_cache is None
            else prefill_query_rope_cache
        )
        if fp8_out is not None and fused_decode_groups is None:
            raise ValueError("An FP8 destination requires fused V4.1 attention")
        if fused_decode_groups is not None and (
            q.shape[1] not in (64, 128) or q.shape[1] != 8 * fused_decode_groups
        ):
            raise ValueError("Fused V4.1 output requires 8 heads per group")
        if fused_decode_groups is not None and (
            not (forward_mode.is_decode() or forward_mode.is_extend_or_mixed())
            or not self.supports_fused_attention
            or fused_query_rope_cache is None
            or out_rope_cache is not None
        ):
            raise ValueError(
                "Fused V4.1 attention requires local decode, extend or mixed "
                "with its RoPE table"
            )
        # Two prefill shapes keep the regular path. The operator's query group
        # exchanges BF16 partial heads and merges them, which the permuted,
        # grouped and cast rows cannot serve. A model query shard hands this
        # call the shard's query rows, whereas the caller rotates Q from its
        # own source rows, so the fused Q RoPE would use other positions.
        if fused_decode_groups is not None and forward_mode.is_extend_or_mixed():
            if len(self.spec.attention_query_group) > 1:
                raise ValueError(
                    "Fused V4.1 prefill does not serve operator query context "
                    "parallelism"
                )
            if key_rows is not None:
                raise ValueError(
                    "Fused V4.1 prefill does not serve a model query shard"
                )

        source_positions, source_requests = positions, request_indices
        source_window = None
        if key_rows is not None:
            if not forward_mode.is_extend() or forward_mode.is_mixed():
                raise ValueError("V4.1 sharded SWA requires pure prefill")
            if not 0 <= layer_id < len(self.spec.kv_owners):
                raise ValueError("V4.1 layer_id is outside the backbone")
            if len(self.spec.attention_query_group) > 1:
                raise ValueError(
                    "Model QCP cannot combine with operator-level attention QCP"
                )
            if positions.numel() != key_rows.plan.total_rows:
                raise ValueError("V4.1 SWA source rows disagree with the query shard")
            if positions.numel() > self.spec.max_query_tokens:
                raise ValueError("V4.1 SWA source rows exceed the query budget")
            source_window = self._window(positions, request_indices, forward_mode)
            if source_window is None:
                raise ValueError("V4.1 sharded SWA requires a canonical source window")
            positions = positions[key_rows.plan.local_row_ids]
            request_indices = request_indices[key_rows.plan.local_row_ids]
        n = positions.numel()
        if (
            n > self.spec.max_query_tokens
            or q.shape[0] != n
            or swa_kv.shape != (n, 512)
            or request_indices.shape != positions.shape
        ):
            raise ValueError(
                "V4.1 query/SWA shapes exceed or disagree with the query budget"
            )
        if not 0 <= layer_id < len(self.spec.kv_owners):
            raise ValueError("V4.1 layer_id is outside the backbone")
        if swa_norm_weight is not None and swa_rope_cache is None:
            # Only the fused RoPE writers apply the deferred SWA norm.
            raise ValueError("A deferred SWA norm requires the SWA RoPE cache")
        if forward_mode.is_mixed():
            meta = self.query_metadata(forward_mode)
            view = self._decoder_view
            # The full window and the decoder view are both canonical: their
            # extend rows carry host spans (the view's prefill sub-window) and
            # their decode rows are the same refreshed decode window.
            if positions is meta.positions and request_indices is meta.request_indices:
                extend_window = self.forward_prefill_metadata
            elif (
                view is not None
                and positions is view.metadata.positions
                and request_indices is view.metadata.request_indices
            ):
                extend_window = view.prefill
            else:
                extend_window = None
            canonical = extend_window is not None
            boundary = meta.num_extends
            extend_tokens = extend_window.positions.numel() if canonical else 0
            # The two windows cover every parent row, including holes that the
            # prefill child fills with zeros.
            if fp8_out is not None:
                out = fp8_out
            elif fused_decode_groups is not None:
                out = dsv41.allocate_fp8_output(
                    q.device, fused_decode_groups, n, zeroed=False
                )
            else:
                out = torch.empty_like(q)
            for mode, rows in (
                (
                    ForwardMode.EXTEND,
                    (
                        slice(0, extend_tokens)
                        if canonical
                        else request_indices < boundary
                    ),
                ),
                (
                    ForwardMode.DECODE,
                    (
                        slice(extend_tokens, n)
                        if canonical
                        else request_indices >= boundary
                    ),
                ),
            ):
                window = (
                    extend_window if mode.is_extend() else self.query_metadata(mode)
                )
                child_out = (
                    (out[0][rows], out[1][rows])
                    if fused_decode_groups is not None and isinstance(rows, slice)
                    else None
                )
                result = self.forward_v41(
                    q[rows],
                    swa_kv[rows],
                    layer_id=layer_id,
                    positions=window.positions if canonical else positions[rows],
                    request_indices=(
                        window.request_indices if canonical else request_indices[rows]
                    ),
                    forward_mode=mode,
                    index_q=index_q[rows] if index_q is not None else None,
                    index_weights=(
                        index_weights[rows] if index_weights is not None else None
                    ),
                    attn_sink=attn_sink,
                    softmax_scale=softmax_scale,
                    index_process_group=index_process_group,
                    swa_rope_cache=swa_rope_cache,
                    swa_norm_weight=swa_norm_weight,
                    swa_norm_eps=swa_norm_eps,
                    fused_decode_groups=fused_decode_groups,
                    out_rope_cache=out_rope_cache,
                    key_rows=None,
                    fp8_out=child_out,
                    swa_prefix_snapshot=swa_prefix_snapshot,
                )
                if fused_decode_groups is not None:
                    if child_out is None:
                        dsv41.scatter_attention_output_fp8(out, rows, result)
                else:
                    out[rows] = result
            return out
        if n == 0 and key_rows is None:
            if fused_decode_groups is not None:
                return (
                    fp8_out
                    if fp8_out is not None
                    else dsv41.allocate_fp8_output(
                        q.device, fused_decode_groups, 0, zeroed=True
                    )
                )
            return torch.empty_like(q)
        prepared = self._prepared_selections.pop(
            (layer_id, forward_mode, id(positions), id(request_indices)), None
        )
        if prepared is None:
            global_slots, global_lens = self.select_global(
                layer_id,
                index_q,
                index_weights,
                source_positions if key_rows is not None else positions,
                source_requests if key_rows is not None else request_indices,
                forward_mode,
                index_process_group,
                projected_partition=None,
                query_shard=key_rows.plan if key_rows is not None else None,
            )
        else:
            global_slots, global_lens = prepared[2]
        owner = self.spec.kv_owners[layer_id]
        global_cache = self.cache_pool.global_kv(owner) if owner >= 0 else None
        cache = self.cache_pool.swa(layer_id)
        metadata = self.query_metadata(forward_mode)
        window = (
            source_window
            if key_rows is not None
            else self._window(positions, request_indices, forward_mode)
        )
        canonical = window is not None
        if self.kvp_size > 1 and (
            not canonical or not (forward_mode.is_extend() or forward_mode.is_decode())
        ):
            raise NotImplementedError(
                "V4.1 KVP attention requires canonical prefill or decode queries"
            )
        locations = (
            window[0].swa_write_slots
            if canonical
            else self.cache_slots(
                V41_SWA_GROUP_ID, positions, request_indices, forward_mode
            )
        )
        if forward_mode.is_decode():
            # The current position cannot alias one of its previous 127 logical
            # rows. Ordinary retained-page writes therefore precede paged decode.
            # The layer may have written them already (write_decode_swa).
            written = self._prepared_swa_writes.pop(
                (layer_id, forward_mode, id(positions), id(request_indices)), None
            )
            if written is None and swa_prefix_snapshot is None:
                self._scatter_decode_swa(
                    swa_kv,
                    positions,
                    cache,
                    locations,
                    swa_rope_cache,
                    swa_norm_weight,
                    swa_norm_eps,
                )
            elif written is not None and written[2] is not swa_kv:
                raise RuntimeError(
                    f"V4.1 layer {layer_id} wrote other SWA rows than it attends"
                )
            swa_slots, swa_lens = (
                (metadata.swa_read_slots, metadata.swa_read_lens)
                if canonical
                else self.window_slots(V41_SWA_GROUP_ID, positions, request_indices)
            )
            if query_rope_cache is not None and (
                out_rope_cache is None or (self.kvp_size > 1 and owner >= 0)
            ):
                # Only selected_attention_rope rotates a deferred query.
                dsv41.rope_inplace(q, positions, query_rope_cache, None)
                query_rope_cache = None
            if grouped_decode is not None:
                # The standalone RoPE prologue can still return padded heads.
                return dsv41.h16_decode(
                    q[:, : grouped_decode.heads],
                    cache,
                    swa_slots,
                    swa_lens,
                    global_cache,
                    global_slots,
                    global_lens,
                    attn_sink,
                    softmax_scale,
                    positions,
                    grouped_decode.inverse_rope,
                )
            if fused_decode_groups is not None:
                return dsv41.selected_attention_fp8(
                    q,
                    cache,
                    swa_slots,
                    swa_lens,
                    global_cache,
                    global_slots,
                    global_lens,
                    attn_sink,
                    softmax_scale,
                    (
                        dsv41.PreparedRoPEPositions(metadata.rope_positions)
                        if canonical
                        and positions is metadata.positions
                        and metadata.rope_positions is not None
                        else positions
                    ),
                    swa_rope_cache,
                    fused_decode_groups,
                    None,
                    None,
                    positions_nonnegative=False,
                    out=fp8_out,
                )
            if self.kvp_size > 1 and owner >= 0:
                # Indexer selections remain global; only KV reads are owner-local.
                local_slots, local_counts, local_swa_lens = (
                    self._local_decode_selection(
                        owner, global_slots, global_lens, swa_lens
                    )
                )
                # rope_pad_query pads decode heads; never communicate padding.
                heads = self.spec.num_attention_heads // self.spec.attn_tp_size
                query = gather_query_heads(q[:, :heads], self.kvp_group)
                lse = torch.empty(query.shape[:2], dtype=torch.float32, device=q.device)
                partial = dsv41.selected_attention(
                    query,
                    cache,
                    swa_slots,
                    local_swa_lens,
                    global_cache,
                    local_slots,
                    local_counts,
                    None,
                    softmax_scale,
                    None,
                    256,
                    self._decode_schedule(local_swa_lens, local_counts),
                    None,
                    None,
                    lse=lse,
                )
                partial, lse = normalize_dcp_partials(
                    partial, lse, local_swa_lens, local_counts
                )
                out = combine_attention_partials(
                    partial,
                    lse,
                    group=self.kvp_group,
                    rank=self.kvp_rank,
                    sink=attn_sink[:heads],
                    keep_all_heads=False,
                )
                if out_rope_cache is not None:
                    dsv41.rope_inplace(out, positions, out_rope_cache, None)
                return out
            if out_rope_cache is not None:
                args = (
                    q,
                    cache,
                    swa_slots,
                    swa_lens,
                    global_cache,
                    global_slots,
                    global_lens,
                    attn_sink,
                    softmax_scale,
                    self._decode_schedule(swa_lens, global_lens),
                    positions,
                    out_rope_cache,
                    query_rope_cache,
                )
                if mxfp8_out:
                    quantized = dsv41.selected_attention_rope_mxfp8(*args)
                    if quantized is not None:
                        return quantized
                return dsv41.selected_attention_rope(*args)
            return dsv41.selected_attention(
                q,
                cache,
                swa_slots,
                swa_lens,
                global_cache,
                global_slots,
                global_lens,
                attn_sink,
                softmax_scale,
                None,
                256,
                self._decode_schedule(swa_lens, global_lens),
                None,
                None,
                lse=None,
            )
        if key_rows is not None:
            swa_kv = key_rows.plan.to_span_order(
                token_all_gather(
                    swa_kv.contiguous(), key_rows.group, list(key_rows.plan.row_counts)
                )
            )
        plan = self._swa_query_plan(
            source_positions,
            source_requests,
            forward_mode,
            query_shard=key_rows.plan if key_rows is not None else None,
        )
        # Quantize current rows exactly as cache storage without publishing them
        # until every request has read its old sliding prefix.
        layout = self._prefill_layout(plan, owner, forward_mode)
        # A single batch taking all of swa_kv contiguously in workspace order
        # receives those step rows straight from the writer.
        direct = None
        only = layout.batches[0] if len(layout.batches) == 1 else None
        if (
            swa_prefix_snapshot is None
            and only is not None
            and isinstance(only.current_source, slice)
            and isinstance(only.current_target, slice)
            and only.current_source == slice(0, swa_kv.shape[0])
            and swa_kv.dtype == self._prefill_kv.dtype
        ):
            direct = self._prefill_kv[only.current_target]
        mapped = (
            only
            if only is not None
            and isinstance(only.current_source, torch.Tensor)
            and only.current_source.numel() == swa_kv.shape[0]
            and swa_prefix_snapshot is None
            and swa_rope_cache is not None
            and prefill_query_rope_cache is not None
            and plan.workspace_rows is not None
            else None
        )
        if swa_prefix_snapshot is not None:
            if swa_prefix_snapshot.shape != (plan.prefix_slots.numel(), V41_HEAD_DIM):
                raise ValueError("SWA snapshot disagrees with the live prefill prefix")
            prefixes, current = swa_prefix_snapshot, swa_kv
        else:
            # Read old prefixes directly into workspace before swa_rope_scatter
            # when one batch holds the step and few requests carry prefixes.
            if plan.prefix_slots.numel() == 0:
                prefixes = None
            elif only is not None and len(only.prefix_spans) <= 4:
                for prefix_slots, dst_start, dst_stop in only.prefix_spans:
                    dsv41.cache_gather(
                        cache,
                        prefix_slots,
                        self.swa_format,
                        self._prefill_kv[dst_start:dst_stop],
                    )
                prefixes = None
            else:
                prefixes = dsv41.cache_gather(
                    cache, plan.prefix_slots, self.swa_format, None
                )
            if swa_rope_cache is None:
                current = dsv41.cache_unpack(
                    dsv41.cache_pack(swa_kv, self.swa_format, None),
                    self.swa_format,
                    direct,
                )
            else:
                batch = mapped
                current = (
                    self._prefill_kv[batch.swa_offset : batch.kv_rows]
                    if batch is not None
                    else (torch.empty_like(swa_kv) if direct is None else direct)
                )
                dsv41.swa_rope_scatter(
                    swa_kv,
                    source_positions,
                    swa_rope_cache,
                    cache,
                    locations,
                    self.swa_format,
                    current,
                    swa_norm_weight,
                    swa_norm_eps,
                    out_rows=(
                        (batch.current_source, batch.current_target)
                        if batch is not None
                        else None
                    ),
                )
        logical_rows = None
        if owner >= 0:
            record = self.sparse_topk.prefill
            if (
                record.positions is positions
                and record.request_indices is request_indices
            ):
                logical_rows = record.logical_rows
            else:
                selected = self._selection_rows(record, positions, request_indices)
                logical_rows = record.logical_rows[selected.clamp_min(0)].masked_fill(
                    selected[:, None] < 0, -1
                )
        # Every request and every query row of a batch run as one attention
        # call. FlashMLA writes the output by row coordinates, so the row count
        # is not split. When one batch covers every row in order, the kernel's
        # output is the layer output; otherwise batches fill a zeroed output.
        whole = (
            len(layout.batches) == 1
            and isinstance(layout.batches[0].query_rows, slice)
            and layout.batches[0].query_rows == slice(0, q.shape[0])
        )
        if fp8_out is not None:
            out = fp8_out
            if not canonical and not whole:
                out[0].zero_()
                out[1].zero_()
        elif whole:
            out = None
        elif fused_decode_groups is not None:
            out = dsv41.allocate_fp8_output(
                q.device, fused_decode_groups, n, zeroed=True
            )
        else:
            out = torch.zeros_like(q)
        batches = list(zip(layout.batches, layout.history_slots, strict=True))
        # Run the batch whose histories the workspace still holds first, so a
        # layer after its owner reuses them even when the step needs several
        # batches. Batches write disjoint output rows; the order is the same
        # on every rank, so KVP and QCP collectives stay matched.
        held = next(
            (
                i
                for i, (batch, _) in enumerate(batches)
                if self._holds_prefill_histories(owner, batch)
            ),
            0,
        )
        batches = batches[held:] + batches[:held]
        for batch, history_slots in batches:
            # Workspace rows: [owner histories | SWA keys]. SWA keys are
            # rewritten per layer; histories only when the workspace holds
            # another owner or batch, or the owner has written new global rows.
            workspace = self._prefill_kv[: batch.kv_rows]
            reuse = self._holds_prefill_histories(owner, batch)
            self._prefill_kv_batch = None
            if prefixes is not None:
                batch.copy_swa_rows(
                    workspace, prefixes, batch.prefix_source, batch.prefix_target
                )
            if mapped is None and direct is None:
                batch.copy_swa_rows(
                    workspace, current, batch.current_source, batch.current_target
                )
            if history_slots is not None and not reuse:
                dsv41.cache_gather(
                    global_cache,
                    history_slots,
                    self.global_format,
                    workspace[: batch.history_rows],
                )
            elif batch.history_spans is not None and not reuse:
                table = self.query_metadata(forward_mode).block_tables[
                    self._owner_group(owner)
                ]
                dsv41.load_global_histories(
                    global_cache,
                    table,
                    batch.history_spans,
                    workspace[: batch.history_rows],
                    max_rows=max(count for _, _, count in batch.histories),
                )
            elif owner >= 0 and not reuse:
                # KVP owners exchange each request's history; every rank joins.
                for request_plan, start, history_count in batch.histories:
                    packed = self._gather_kvp_history(
                        global_cache,
                        owner,
                        request_plan.request,
                        history_count,
                        forward_mode,
                    )
                    compact_slots = torch.arange(
                        64, 64 + history_count, device=self.device, dtype=torch.int64
                    )
                    dsv41.cache_gather(
                        packed,
                        compact_slots,
                        self.global_format,
                        workspace[start : start + history_count],
                    )
                    del packed, compact_slots
            # Owners of one ratio share batches, so record the owner too.
            self._prefill_kv_batch = (owner, batch)
            rows = batch.query_rows
            if rows is None:
                # Only empty query shards: they joined the history gathers.
                continue
            # [SWA rows | selected history rows shifted to the request's
            # history in the workspace], built as int32 in one kernel.
            prepared_positions = None
            if owner < 0:
                indices = batch.swa_indices
                if batch.rope_positions is not None:
                    prepared_positions = dsv41.PreparedRoPEPositions(
                        batch.rope_positions
                    )
            elif plan.workspace_rows is None:
                indices = self._prefill_attention_indices(
                    batch, logical_rows, global_slots
                )
            elif prefill_query_rope_cache is not None:
                indices, prepared_positions = dsv41.prefill_indices_with_positions(
                    batch.swa_indices,
                    logical_rows,
                    global_slots,
                    rows,
                    batch.history_base,
                    positions,
                    swa_offset=batch.swa_offset,
                )
            else:
                indices = dsv41.prefill_indices(
                    batch.swa_indices,
                    logical_rows,
                    global_slots,
                    rows,
                    batch.history_base,
                    swa_offset=batch.swa_offset,
                )
            output = (
                out[rows]
                if out is not None
                and fused_decode_groups is None
                and isinstance(rows, slice)
                else None
            )
            batch_q = q[rows]
            if prefill_query_rope_cache is None:
                batch_q = batch_q.contiguous()
            # Padded head counts need a padded query copy per call; keep that
            # bounded by tiles. Native head counts run the batch in one call.
            query_chunk = (
                max(1, batch_q.shape[0])
                if batch_q.shape[1] in (64, 128)
                else V41_PREFILL_QUERY_TILE
            )
            group = self.spec.attention_query_group
            if fused_decode_groups is not None:
                # One call per batch: the fused kernel rotates this batch's
                # queries, attends, rotates the result back and casts it, so
                # the rows it returns are already the output projection's
                # grouped FP8 input. Checked first: the guards above leave the
                # head exchange and this path mutually exclusive.
                result = dsv41.selected_attention_fp8(
                    batch_q,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    attn_sink,
                    softmax_scale,
                    (
                        plan.clamped_positions_i32[rows]
                        if prepared_positions is None
                        else prepared_positions
                    ),
                    fused_query_rope_cache,
                    fused_decode_groups,
                    workspace[:, None, :],
                    indices.contiguous(),
                    positions_nonnegative=True,
                )
            elif (
                canonical
                and q.is_cuda
                and index_process_group is None
                and should_exchange_prefill_heads(
                    num_queries=batch_q.shape[0],
                    local_heads=batch_q.shape[1],
                    group_size=len(group),
                    min_queries=self.spec.attention_query_min_tokens,
                    swa_min_queries=self.spec.attention_query_swa_min_tokens,
                    has_global=owner >= 0,
                )
            ):
                if layer_id not in self._attention_exchange_layers:
                    logging.getLogger(__name__).info(
                        f"V4.1 prefill attention QCP: layer={layer_id}, "
                        f"size={len(group)}, rows={batch_q.shape[0]}, "
                        f"local_heads={batch_q.shape[1]}"
                    )
                    self._attention_exchange_layers.add(layer_id)
                if query_rope_cache is not None:
                    dsv41.rope_inplace(batch_q, positions[rows], query_rope_cache, None)
                result = selected_prefill_with_head_exchange(
                    batch_q,
                    workspace[:, None, :],
                    indices,
                    attn_sink,
                    softmax_scale=softmax_scale,
                    query_chunk_size=query_chunk,
                    group=group,
                    rank=self.spec.attention_query_rank,
                )
                if out_rope_cache is not None:
                    dsv41.rope_inplace(result, positions[rows], out_rope_cache, None)
                if output is not None:
                    output.copy_(result)
            elif query_rope_cache is not None or out_rope_cache is not None:
                # Each batch rotates its own rows, inside the kernel where
                # one serves the shape.
                result = dsv41.selected_prefill_attention_rope(
                    batch_q,
                    cache,
                    global_cache,
                    attn_sink,
                    softmax_scale,
                    output,
                    query_chunk,
                    workspace[:, None, :],
                    indices.contiguous(),
                    positions[rows],
                    query_rope_cache,
                    out_rope_cache,
                )
            else:
                result = dsv41.selected_attention(
                    batch_q,
                    cache,
                    None,
                    None,
                    global_cache,
                    None,
                    None,
                    attn_sink,
                    softmax_scale,
                    output,
                    query_chunk,
                    None,
                    workspace[:, None, :],
                    indices.contiguous(),
                    lse=None,
                )
            if out is None:
                out = result
            elif fused_decode_groups is not None:
                dsv41.scatter_attention_output_fp8(out, rows, result)
            elif output is None:
                out[rows] = result
            del workspace, indices
        if swa_rope_cache is None:
            dsv41.cache_scatter(swa_kv, cache, locations, self.swa_format)
        return out

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError(
            "V4.1 model layers call forward_v41 with explicit positions"
        )

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError(
            "V4.1 model layers call forward_v41 with explicit positions"
        )

    def _index_history_bound(self, positions, requests, mode) -> int | None:
        if mode.is_decode_or_idle() or mode.is_mixed():
            # Decode records one fixed indexer path, including eager execution.
            # Live GPU lengths may short-circuit work inside kernels, never
            # choose a different Python branch or a different captured graph.
            return None
        window = self._window(positions, requests, mode)
        if window is not None:
            return max((span.prefix + span.count for span in window[1]), default=0)
        return (
            self.query_metadata(mode).block_tables[V41_GLOBAL_R1_GROUP_ID].shape[1] * 64
        )

    def _index_selection_kind(self, layer_id: int, bound: int | None) -> str:
        owner = self.spec.kv_owners[layer_id]
        ratio = self.spec.compress_ratios[owner]
        reindex = self.spec.index_sources[layer_id] != owner
        if reindex and (
            bound is None
            or bound // ratio
            > self.spec.candidate_topk * self.spec.candidate_block_size
        ):
            return "candidates"
        if (
            bound is not None
            and bound // ratio <= self.spec.index_topk
            and (
                layer_id != self.spec.candidate_source
                or bound // ratio
                <= self.spec.candidate_topk * self.spec.candidate_block_size
            )
        ):
            return "all"
        return "full"

    def indexer_needs_scores(self, layer_id, positions, requests, mode) -> bool:
        """Whether this source needs Q/weight projections for its query window."""
        return (
            self._index_selection_kind(
                layer_id, self._index_history_bound(positions, requests, mode)
            )
            != "all"
        )

    def prepare_index_query(self, layer_id, query, weights):
        """Prepare a deferred index query for the scorer bound to the current cache."""
        from tokenspeed_kernel.ops.attention import dsv41

        if not isinstance(query, dsv41.IndexQueryInput):
            return query, weights
        owner = self.spec.kv_owners[layer_id]
        stage = self.prefill_stage
        return dsv41.prepare_index_query(
            query,
            weights,
            self.cache_pool.index_k(owner),
            candidate_consumer=self.kvp_size == 1
            and layer_id != owner
            and self.spec.candidate_topk > 0,
            num_live_rows=None if stage is None else stage.live_rows,
        )

    @contextmanager
    def prefill_graph_scope(self):
        """Use the eager forward's indexer scratch lifetime across graph stages."""
        self.begin_indexer_forward()
        try:
            yield
        finally:
            self.end_indexer_forward()

    def begin_indexer_forward(self) -> None:
        """Start fresh geometry shared across this forward's stages.

        Successful calls pair with end_indexer_forward; failures stop the engine.
        """
        self._index_geometry.clear()
        self._prefill_indices.clear()
        self._index_history.clear()
        self._sharded_swa_plans.clear()
        self._in_model_forward = True

    def end_indexer_forward(self) -> None:
        """Release shared scratch when the full model forward finishes."""
        self._in_model_forward = False
        self._index_geometry.clear()
        self._prefill_indices.clear()
        self._index_history.clear()
        self._sharded_swa_plans.clear()

    def begin_indexer_stage(self) -> None:
        """Clear scratch only when the stage runs outside a full model forward."""
        if not self._in_model_forward:
            self._index_geometry.clear()
            self._prefill_indices.clear()
            self._index_history.clear()
            self._sharded_swa_plans.clear()

    @staticmethod
    def _index_columns(span, ratio):
        """Logits columns of a request's index call: its page-table width in rows."""
        return max(1, ((span.prefix + span.count) // ratio + 63) // 64) * 64

    def _split_index_windows(self, windows, ratio):
        """Split a request window whose own logits exceed one index_topk call.

        index_topk scores each window in one call, so every piece keeps
        rows * columns BF16 logits within index_logit_rows. Empty and spanless
        windows pass through unchanged.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        pieces = []
        for start, stop, span in windows:
            if span is None or start >= stop:
                pieces.append((start, stop, span))
                continue
            limit = dsv41.index_logit_rows(self._index_columns(span, ratio))
            pieces.extend(
                (cursor, min(cursor + limit, stop), span)
                for cursor in range(start, stop, limit)
            )
        return pieces

    def _merge_index_windows(self, windows, ratio, reindex):
        """Batch requests by logits budget and share long histories across tiles."""
        from tokenspeed_kernel.ops.attention import dsv41

        # Hopper and portable scorers tile each request internally; merging
        # histories would turn their broadcast dense tables into paged tables.
        if not dsv41.prefill_indexer_batching_supported(
            self.spec.row_layout().index_row_bytes
        ):
            return windows

        active = [
            (start, stop, span)
            for start, stop, span in windows
            if span is not None and start < stop
        ]
        if not active:
            return windows
        if reindex:
            return [
                (
                    active[0][0],
                    active[-1][1],
                    tuple((item[2], item[1] - item[0]) for item in active),
                )
            ]
        pieces = [
            (start, stop, span, self._index_columns(span, ratio))
            for start, stop, span in self._split_index_windows(active, ratio)
        ]
        merged = []
        batch = []
        rows = 0
        max_k = 0

        def flush():
            nonlocal batch, rows, max_k
            if not batch:
                return
            start = batch[0][0]
            stop = batch[-1][1]
            members = tuple((item[2], item[1] - item[0]) for item in batch)
            # Join only consecutive tiles owned entirely by the same span.
            # A partial last tile can still batch with the following request.
            if (
                len(members) == 1
                and merged
                and merged[-1][1] == start
                and len(merged[-1][2]) == 1
                and merged[-1][2][0][0] is members[0][0]
            ):
                start, _, _ = merged.pop()
                members = ((members[0][0], stop - start),)
            merged.append((start, stop, members))
            batch = []
            rows = 0
            max_k = 0

        for start, stop, span, columns in pieces:
            next_rows = rows + (stop - start)
            next_k = max(max_k, columns)
            if batch and next_rows > dsv41.index_logit_rows(next_k):
                flush()
                next_rows = stop - start
                next_k = columns
            batch.append((start, stop, span))
            rows = next_rows
            max_k = next_k
        flush()
        return merged

    def _index_window_members(self, span):
        """Normalize a window payload to ((request span, local rows), ...)."""
        if span is None or isinstance(span, V41PrefillSpan):
            return ()
        if not isinstance(span, tuple) or not span:
            return ()
        first = span[0]
        if isinstance(first, tuple) and len(first) == 2:
            return span
        if isinstance(first, V41PrefillSpan):
            return tuple((item, item.count) for item in span)
        return ()

    def _selection_geometry(
        self,
        positions,
        requests,
        source_table,
        table,
        ratio,
        start,
        stop,
        span,
        mode,
        *,
        immutable_index_k=None,
    ):
        from tokenspeed_kernel.ops.attention import dsv41

        key = (
            mode,
            id(positions),
            id(requests),
            id(source_table),
            ratio,
            table.shape[1],
            start,
            stop,
            span,
        )
        geometry = self._index_geometry.get(key)
        if geometry is None:
            # Prefill windows know which rows share a request history; the
            # kernel scores those densely. Other windows (decode, arbitrary
            # rows) carry None and score through the paged table.
            history_rows = None
            members = self._index_window_members(span)
            if members:
                visible = (
                    ((positions[start:stop] + 1) // ratio).clamp_min(0).to(torch.int32)
                )
                width = max(
                    1,
                    max((item.prefix + item.count) // ratio + 63 for item, _ in members)
                    // 64,
                )
                active = [(item, local) for item, local in members if local]
                history_rows = tuple(local for _, local in active) or None
                if not active:
                    tile_table = table[:0, :width]
                elif len(active) == 1:
                    item, local = active[0]
                    row = table[item.request : item.request + 1, :width]
                    tile_table = row.masked_fill(row <= 0, -1).expand(local, -1)
                else:
                    # One gather of the members' page rows, each repeated for
                    # its query rows.
                    host = self._upload_int64(
                        [item.request for item, _ in active] + list(history_rows)
                    )
                    rows = table[host[: len(active)], :width]
                    tile_table = torch.repeat_interleave(
                        rows.masked_fill(rows <= 0, -1),
                        host[len(active) :],
                        dim=0,
                        output_size=sum(history_rows),
                    )
            elif span is not None:
                visible = (
                    ((positions[start:stop] + 1) // ratio).clamp_min(0).to(torch.int32)
                )
                width = max(1, ((span.prefix + span.count) // ratio + 63) // 64)
                row = table[span.request : span.request + 1, :width]
                row = row.masked_fill(row <= 0, -1)
                tile_table = row.expand(stop - start, -1)
                history_rows = (stop - start,) if stop > start else None
            else:
                tile_table, visible = dsv41.selection_table(
                    positions[start:stop],
                    requests[start:stop],
                    table,
                    ratio,
                    active_only=mode.is_decode()
                    and not (current_platform().is_amd and stop - start <= 24),
                )
            # Arbitrary prefill windows may cover a whole prompt. Retaining
            # every replicated table would defeat query tiling's memory bound.
            cacheable = mode.is_decode() or span is not None
            # DeepGEMM schedules a request from its last query's length. A
            # free decode window can put a shorter query after a longer one.
            decode = self.forward_decode_metadata
            ordered = span is not None or (
                decode is not None
                and positions is decode.positions
                and requests is decode.request_indices
            )
            ordered_requests = None
            if ordered and cacheable and requests.is_cuda:
                requests_key = ("requests_i32", id(requests), start, stop)
                ordered_requests = self._index_geometry.get(requests_key)
                if ordered_requests is None:
                    ordered_requests = requests[start:stop].to(torch.int32)
                    self._index_geometry[requests_key] = ordered_requests
            elif ordered and cacheable:
                ordered_requests = requests[start:stop].contiguous()
            geometry = V41IndexGeometry(
                positions,
                requests,
                source_table,
                tile_table,
                visible,
                (
                    dsv41.new_index_metadata(
                        tile_table,
                        visible,
                        ordered_requests,
                        history_rows=history_rows,
                        replicated_kv=True,
                    )
                    if cacheable
                    else None
                ),
            )
            if cacheable:
                self._index_geometry[key] = geometry
        if immutable_index_k is not None:
            geometry.kernel_metadata.bind_immutable_index_k(immutable_index_k)
        return geometry

    def warmup_prefill_kernels(self) -> None:
        """Compile the cache reads and index selections that dummy extends miss.

        Those extends carry no prefix, and top-k covers their whole history,
        so they never gather old SWA or global rows nor score an index. Each
        read here addresses invalid slots or zeroed scratch pages shaped like
        the owner's index field, so the cache and request state stay as they
        are. Selection runs with the arguments select_global passes.
        """
        from tokenspeed_kernel.ops.attention import dsv41

        if torch.device(self.device).type != "cuda":
            return
        device = self.device
        invalid_slots = torch.full((1,), -1, dtype=torch.int64, device=device)
        dsv41.cache_gather(self.cache_pool.swa(0), invalid_slots, self.swa_format, None)
        owner = next((owner for owner in self.spec.kv_owners if owner >= 0), None)
        if owner is None:
            return
        dsv41.cache_gather(
            self.cache_pool.global_kv(owner),
            invalid_slots,
            self.global_format,
            torch.empty((1, V41_HEAD_DIM), dtype=torch.bfloat16, device=device),
        )

        # Scoring reads two zeroed pages with the index field's strides: the
        # scorer chooses its sparse path from the page stride.
        index_cache = self.cache_pool.index_k(owner)
        scratch_cache = torch.zeros(
            2 * index_cache.stride(0), dtype=torch.uint8, device=device
        ).as_strided((2, *index_cache.shape[1:]), index_cache.stride())
        # 65 candidate blocks of 8 rows: 520 visible rows in a 9-page table.
        table = torch.zeros((1, 9), dtype=torch.int32, device=device)
        visible_lens = torch.full((1,), 520, dtype=torch.int32, device=device)
        candidates = torch.arange(65, dtype=torch.int32, device=device).unsqueeze(0)
        positions = torch.full((1,), 1023, dtype=torch.int64, device=device)
        index_heads = self.spec.index_n_heads
        index_q = dsv41.IndexQueryInput(
            values=torch.zeros(
                (1, index_heads, 128), dtype=torch.bfloat16, device=device
            ),
            positions=positions,
            cos_sin_cache=torch.zeros((1024, 64), dtype=torch.float32, device=device),
            weight_scale=1.0,
        )
        weights = torch.zeros((1, index_heads), dtype=torch.bfloat16, device=device)
        slots = dsv41.SelectionSlots(
            out=torch.empty(
                (1, self.spec.index_topk), dtype=torch.int32, device=device
            ),
            positions=positions,
            requests=torch.zeros((1,), dtype=torch.int64, device=device),
            table=table,
            ratio=self.spec.compress_ratios[owner],
            pages=2,
        )
        # (candidates, candidate capacity, metadata, slots): sparse Reindex,
        # dense prefill Full sourcing candidates, paged decode Full. Long
        # histories source the full candidate capacity.
        for blocks, capacity, metadata, selection_slots in (
            (candidates, 0, None, slots),
            (
                None,
                self.spec.candidate_topk,
                dsv41.new_index_metadata(table, visible_lens, None, history_rows=(1,)),
                None,
            ),
            (None, self.spec.candidate_topk, None, slots),
        ):
            dsv41.index_topk(
                index_q,
                weights,
                scratch_cache,
                table,
                visible_lens,
                blocks,
                self.spec.index_topk,
                capacity,
                self.spec.candidate_block_size,
                1,
                256,
                None,
                None,
                None,
                index_metadata=metadata,
                slots=selection_slots,
            )
