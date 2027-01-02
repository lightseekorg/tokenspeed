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

"""
CuteDSL MLA attention leaf for TokenSpeed scheduling.

Uses CuTe DSL JIT-compiled kernels for MLA decode and prefill on Blackwell SM100 GPUs:
- tokenspeed_mla_decode for decode/verify
- tokenspeed_mla_prefill for prefill
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.mla.tokenspeed_mla import (
    get_num_sm,
    tokenspeed_mla_decode,
    tokenspeed_mla_decode_split_kvs,
    tokenspeed_mla_decode_task_capacity,
    tokenspeed_mla_decode_workspace_size,
    tokenspeed_mla_prefill,
    warmup_compile_prefill,
)
from tokenspeed_kernel.ops.metadata import broadcast_block_lengths

from tokenspeed.runtime.execution.workspace import workspace_pool
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedMLABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeCascadeRows,
)
from tokenspeed.runtime.layers.attention.backends.paged.trtllm_mla import (
    TRTLLMMLAChunkedPrefillMetadata,
    calc_padded_blocks,
    finish_mla_tree,
    mla_tree_support,
)
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.chunk import (
    build_chunked_prefill_metadata_arrays,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.dcp.comm import (
    ValueProjection,
    combine_attention_partials,
    combine_project_attention_partials,
    gather_query_heads,
)
from tokenspeed.runtime.layers.attention.dcp.metadata import (
    CompactDCPLayout,
    CompactDCPMetadata,
    refresh_dcp_page_table_metadata,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
    TOKENSPEED_MLA_DEFAULT_PAGE_SIZE,
    TOKENSPEED_MLA_SUPPORTED_PAGE_SIZES,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

logger = logging.getLogger(__name__)


@dataclass
class CuteDSLMLAPrefillMetadata:
    max_seq_len: int
    cum_seq_lens: torch.Tensor
    seq_lens: torch.Tensor


@dataclass
class CuteDSLMLADecodeMetadata:
    num_extends: int = 0
    page_table: torch.Tensor | None = None
    max_seq_len_k: int | None = None
    seq_lens_k: torch.Tensor | None = None
    # Verify window width baked into the graph views (1 outside target verify).
    q_len_per_req: int = 1
    # Block decode only: the same rows before expansion, one per request. The
    # query-axis fold reads these instead of re-deriving them once per layer.
    block_page_table: torch.Tensor | None = None
    block_seq_lens: torch.Tensor | None = None
    # Separate read view; page_table keeps the global virtual addresses.
    dcp: CompactDCPMetadata | None = None


class _DCPDecodeState:
    """Own pool-bound DCP decode storage and its refresh operations.

    Per-batch CompactDCPMetadata objects are views of this storage. The leaf
    caches those views alongside its ordinary decode views and drops this
    owner when rebinding the cache pool.
    """

    def __init__(self, placement: CachePlacement):
        self.placement = placement
        self.metadata: CompactDCPMetadata | None = None
        self._visible_lens_buf: torch.Tensor | None = None
        self._query_offsets_buf: torch.Tensor | None = None

    def initialize(
        self,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        page_size: int,
        query_count: int,
        causal: bool,
    ) -> None:
        device = page_table.device
        self._visible_lens_buf = torch.zeros(
            (page_table.shape[0], query_count), dtype=torch.int32, device=device
        )
        self._query_offsets_buf = (
            torch.arange(1 - query_count, 1, dtype=torch.int32, device=device)
            if causal
            else torch.zeros(query_count, dtype=torch.int32, device=device)
        )
        self.metadata = refresh_dcp_page_table_metadata(
            page_table=page_table,
            virtual_block_count=self.placement.virtual_block_count,
            degree=len(self.placement.group),
            rank=self.placement.rank,
            layout=CompactDCPLayout(
                seq_lens,
                page_size,
                self.placement.block_granularity,
                self._global_visible_lengths(seq_lens),
            ),
            previous=None,
        )

    def refresh(self, metadata: CompactDCPMetadata, seq_lens: torch.Tensor) -> None:
        """Rebuild local tables and ownership prefixes at the existing addresses."""
        refresh_dcp_page_table_metadata(
            page_table=metadata.virtual_page_table,
            virtual_block_count=self.placement.virtual_block_count,
            degree=len(self.placement.group),
            rank=self.placement.rank,
            layout=CompactDCPLayout(
                seq_lens,
                metadata.page_size,
                self.placement.block_granularity,
                self._global_visible_lengths(seq_lens),
            ),
            previous=metadata,
        )

    def refresh_lengths(
        self, metadata: CompactDCPMetadata, seq_lens: torch.Tensor
    ) -> None:
        """Reuse the ownership prefix when only the draft frontier changes."""
        metadata.refresh_visible_lengths(self._global_visible_lengths(seq_lens))

    def _global_visible_lengths(self, seq_lens: torch.Tensor) -> torch.Tensor:
        visible = self._visible_lens_buf[: seq_lens.shape[0]]
        torch.add(seq_lens[:, None], self._query_offsets_buf, out=visible)
        # Initialization starts with zero lengths; causal offsets can be negative.
        # Prefix-table lookups require nonnegative endpoints even for dummy rows.
        visible.clamp_min_(0)
        return visible


class CuteDSLMLABackend(PagedMLABackend):
    """CuteDSL MLA leaf for Blackwell SM100 GPUs.

    Decode uses CuTe DSL JIT-compiled kernels via tokenspeed_mla_decode().
    BF16 Q/KV remain BF16 through the decode and prefill paths.
    Prefill uses CuTe DSL FMHA kernel via tokenspeed_mla_prefill().

    DCP decode gathers TP query heads, reads compact local KV with per-query
    visibility, then merges partials back to the original TP heads, projecting
    their values as it merges when given ``value_weight``. CuTe's base-2 LSE
    is converted to natural logs at the shared merge boundary.

    A block drafter's proposal rides the query axis with one page table row and
    one cache length per request, non-causal and bounded by the layer's window.
    There is no dispatcher here, so a shape the kernel does not serve is an
    error rather than a fallback.
    """

    default_kernel_page_size = TOKENSPEED_MLA_DEFAULT_PAGE_SIZE
    # Decode forwards layer.sliding_window_size as window_left; prefill takes
    # no window, and a draft model only ever runs decode.
    supports_layer_sliding_window: bool = True
    supports_mla_dcp: bool = True

    _logged_decode = False
    _logged_prefill = False

    def __init__(self, config: AttnConfig, spec: MLAConfig, *, kernel_page_size: int):
        if kernel_page_size not in TOKENSPEED_MLA_SUPPORTED_PAGE_SIZES:
            raise ValueError(
                f"tokenspeed_mla backend requires page_size 32 or 64, got {kernel_page_size}"
            )
        super().__init__(config, spec, kernel_page_size=kernel_page_size)

        # Block draft: one decode metadata entry per block position; see
        # block_decode_expansion.
        self.draft_block_decode = bool(config.draft_block_decode)
        # Its queries attend causally within the block (Kimi-K3.1 DSpark).
        self.draft_block_causal = bool(config.draft_block_causal)

        # MLA dimensions
        self.kv_lora_rank = spec.kv_lora_rank
        self.qk_nope_head_dim = spec.qk_nope_head_dim
        self.qk_rope_head_dim = spec.qk_rope_head_dim
        self.v_head_dim = spec.v_head_dim
        self.kv_cache_dim = spec.kv_cache_dim
        self.scaling = spec.scaling
        self.data_type = config.kv_cache_dtype
        self.q_data_type = config.dtype
        self.min_kv_split = 1 if spec.min_kv_split is None else spec.min_kv_split
        if not 1 <= self.min_kv_split <= 256:
            raise ValueError("min_kv_split must be in [1, 256]")
        self._decode_row_capacity = config.max_bs * self.block_decode_expansion
        self._decode_split_kvs_buf: torch.Tensor | None = None
        self._decode_split_offsets_buf: torch.Tensor | None = None
        self._decode_split_tasks_buf: torch.Tensor | None = None
        self._decode_split_tasks_storage: torch.Tensor | None = None

        # Layers reuse the partial-accumulator workspace. Reserve its peak
        # capacity before capture freezes the pool.
        self.kvp_group = tuple(config.kvp_group)
        self.kvp_rank = config.kvp_rank
        self._num_heads_per_tp = spec.num_attention_heads // spec.attn_tp_size
        self._workspace_pool = workspace_pool(config.device)
        self.cutedsl_workspace = self._cutedsl_workspace(self.spec_num_tokens or 1)

        # Pre-compile prefill kernel variants so JIT doesn't run during serving.
        # The backend may be constructed once per attention layer (60x for
        # Kimi-K2.5), but `warmup_compile_prefill` is idempotent: each config
        # is only JIT'd once and cached in a module-global dict.
        # The model's unit-scale FP8 path quantizes Q/K/V for prefill;
        # BF16 cache keeps the model's BF16 Q/K/V throughout.
        d_qk = self.qk_nope_head_dim + self.qk_rope_head_dim
        with torch.cuda.device(config.device):
            warmup_compile_prefill(
                q_dtype=self.data_type,
                d_qk=d_qk,
                d_v=self.v_head_dim,
            )

        self.num_local_heads = self._num_heads_per_tp

        # Metadata
        self.forward_decode_metadata: CuteDSLMLADecodeMetadata | None = None
        self.forward_prefill_metadata: CuteDSLMLAPrefillMetadata | None = None
        self.chunked_prefill_metadata: TRTLLMMLAChunkedPrefillMetadata | None = None
        self._block_page_table_buf: torch.Tensor | None = None
        self._block_seq_lens_buf: torch.Tensor | None = None
        self._logged_block_layouts: set[tuple[int, int, bool]] = set()
        self._dcp: _DCPDecodeState | None = None

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        self.forward_decode_metadata = None
        self.forward_prefill_metadata = None
        self.chunked_prefill_metadata = None
        self._block_page_table_buf = None
        self._block_seq_lens_buf = None
        self._decode_split_kvs_buf = None
        self._decode_split_offsets_buf = None
        self._decode_split_tasks_buf = None
        self._decode_split_tasks_storage = None
        self._dcp = None

    def configure_runtime(
        self,
        *,
        block_granularity: int,
        virtual_block_count: int,
        shard_count: int,
        **kwargs,
    ) -> None:
        super().configure_runtime(**kwargs)
        if shard_count != len(self.kvp_group):
            raise ValueError("CuTe MLA cache and KVP topology disagree")
        self._dcp = (
            _DCPDecodeState(
                CachePlacement(
                    block_granularity,
                    virtual_block_count,
                    self.kvp_group,
                    self.kvp_rank,
                )
            )
            if shard_count > 1
            else None
        )

    def _cutedsl_workspace(self, q_len_capacity: int) -> torch.Tensor:
        """Per-use view of the shared block, sized by the closed-form bound."""
        required = (
            get_num_sm(self.device)
            * self._num_heads_per_tp
            * len(self.kvp_group)
            * q_len_capacity
            * (self.kv_lora_rank + 1)
            * 4
        )
        required = max(
            required,
            tokenspeed_mla_decode_workspace_size(
                self._decode_row_capacity // self.block_decode_expansion,
                self._num_heads_per_tp * len(self.kvp_group),
                q_len_capacity,
                self.kv_lora_rank,
                self.min_kv_split,
                get_num_sm(self.device),
            ),
        )
        if self.min_kv_split > 1:
            head_rows = self._num_heads_per_tp * len(self.kvp_group) * q_len_capacity
            # Packed queries pad the combined query/head axis to 128 rows.
            head_rows = ((head_rows + 127) // 128) * 128
            required = max(
                required,
                # The uniform fallback can flatten a block into separate rows.
                self._decode_row_capacity
                * head_rows
                * self.min_kv_split
                * (self.kv_lora_rank + 1)
                * 4,
            )
        (buf,) = self._workspace_pool.allocate(((required,), torch.int8))
        return buf

    @property
    def max_num_pages(self) -> int:
        # Kernel page-table width, padded to the fused-kernel block constraint.
        return calc_padded_blocks(self.max_context_len, self.kernel_page_size)

    @max_num_pages.setter
    def max_num_pages(self, value: int) -> None:
        # The base constructor assigns the plain ceil-div width; this leaf
        # derives the padded width from context instead.
        del value

    # ---- Metadata initialization ----

    def _init_prefill_metadata(
        self,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        *,
        extend_with_prefix: bool,
        page_table_cpu: torch.Tensor | None,
    ):
        del extend_with_prefix  # Unused: the prefix lengths drive the chunk loops.
        # Worst-case bound to avoid GPU->CPU sync from seq_lens.max().item().
        # TODO: track a loose CPU upper bound (advance by chunked_prefill_size /
        # accept_lengths.max(); correct when accurate values land) for tighter
        # kernel-grid sizing without syncing.
        max_seq_len = self.max_context_len
        cum_seq_lens = torch.zeros(
            len(seq_lens) + 1, dtype=torch.int32, device=seq_lens.device
        )
        torch.cumsum(seq_lens, dim=0, out=cum_seq_lens[1:])

        assert (
            seq_lens.dtype == torch.int32
        ), f"seq_lens must be int32, got {seq_lens.dtype}"
        num_extends = extend_seq_lens.shape[0]
        self.forward_prefill_metadata = CuteDSLMLAPrefillMetadata(
            max_seq_len=max_seq_len,
            cum_seq_lens=cum_seq_lens,
            seq_lens=seq_lens,
        )
        cum_extend_seq_lens = torch.zeros(
            num_extends + 1, device=self.device, dtype=torch.int32
        )
        torch.cumsum(extend_seq_lens, dim=0, out=cum_extend_seq_lens[1:])
        max_extend_seq_len = extend_seq_lens_cpu.max().item()
        (
            chunked_loop_num,
            chunk_kv_indices_list,
            chunked_seq_len,
            cu_chunked_seq_len,
            max_chunk_len_per_loop,
            chunk_bounds_cpu,
        ) = build_chunked_prefill_metadata_arrays(
            extend_prefix_lens,
            extend_prefix_lens_cpu,
            page_table,
            self.kernel_page_size,
        )
        self._prepare_prefix_history(
            chunk_kv_indices_list,
            page_table_cpu=page_table_cpu,
            chunk_bounds_cpu=chunk_bounds_cpu,
        )
        self.chunked_prefill_metadata = TRTLLMMLAChunkedPrefillMetadata(
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            cum_extend_seq_lens=cum_extend_seq_lens,
            max_extend_seq_len=max_extend_seq_len,
            chunked_loop_num=chunked_loop_num,
            chunk_kv_indices_list=chunk_kv_indices_list,
            chunked_seq_len=chunked_seq_len,
            cu_chunked_seq_len=cu_chunked_seq_len,
            max_chunk_len_per_loop=max_chunk_len_per_loop,
            page_table=page_table,
        )

    # ---- CUDA Graph ----

    def init_cuda_graph_state(self, max_bs: int) -> None:
        super().init_cuda_graph_state(max_bs)
        # These rows also belong to the initialization lifecycle, not a graph
        # capture's allocation pool. Reinitialization must replace them too.
        self._block_page_table_buf = None
        self._block_seq_lens_buf = None
        self._decode_split_kvs_buf = torch.ones(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._decode_split_offsets_buf = torch.arange(
            max_bs + 1, dtype=torch.int32, device=self.device
        )
        self._decode_split_tasks_buf = torch.empty(
            tokenspeed_mla_decode_task_capacity(
                max_bs,
                self._num_heads_per_tp * len(self.kvp_group),
                1,
                self.min_kv_split,
                get_num_sm(self.device),
            ),
            dtype=torch.int64,
            device=self.device,
        )
        self._decode_split_tasks_storage = self._decode_split_tasks_buf
        if self._dcp is None:
            return
        if self.block_decode_active:
            self._ensure_block_row_buffers()
            table, lengths = self._block_page_table_buf, self._block_seq_lens_buf
        else:
            table, lengths = self.page_table_buf, self.seq_lens_buf
        # Full-window draft/verify views share storage with one-query draft
        # steps, which can use local_seq_lens as their [B, 1] bound.
        self._dcp.initialize(
            table,
            lengths,
            page_size=self.kernel_page_size,
            query_count=self.spec_num_tokens,
            causal=not self.block_decode_active or self.draft_block_causal,
        )

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        self._update_draft_lengths(seq_lens, 1)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        self._update_draft_lengths(frontier, self.spec_num_tokens)

    def _update_draft_lengths(self, seq_lens: torch.Tensor, q_len: int) -> None:
        super().advance_draft_forward_metadata(seq_lens)
        if self._dcp is not None:
            self._dcp.refresh_lengths(
                self._decode_views(seq_lens.shape[0]).dcp, seq_lens
            )
        self._refresh_split_kvs(self.seq_lens_buf[: seq_lens.shape[0]], q_len)

    def _ensure_block_row_buffers(self) -> None:
        """Resident per-request rows behind the block entries, sized once.

        Allocated against the graph buffers' capacity so a captured graph
        records a block that outlives it.
        """
        if self._block_page_table_buf is not None:
            return
        max_bs = self.page_table_buf.shape[0] // max(self.block_decode_expansion, 1)
        self._block_page_table_buf = torch.zeros(
            (max_bs, self.page_table_buf.shape[1]),
            dtype=self.page_table_buf.dtype,
            device=self.page_table_buf.device,
        )
        self._block_seq_lens_buf = torch.zeros(
            max_bs, dtype=self.seq_lens_buf.dtype, device=self.seq_lens_buf.device
        )

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        """Broadcast, keeping the per-request row the query-axis fold reads.

        The drafter calls this inside the captured graph, so the row has to be
        written there too rather than derived from the expanded view per layer;
        one launch writes both.
        """
        self._copy_block_decode_seq_lens(bs, block_seq_lens)
        if self._dcp is not None:
            self._dcp.refresh_lengths(
                self._decode_views(bs).dcp, self._block_seq_lens_buf[:bs]
            )
        self._refresh_split_kvs(self._block_seq_lens_buf[:bs], self.spec_num_tokens)

    def _copy_block_decode_seq_lens(
        self, bs: int, block_seq_lens: torch.Tensor
    ) -> None:
        self._ensure_block_row_buffers()
        expansion = self.block_decode_expansion
        broadcast_block_lengths(
            block_seq_lens[:bs],
            self.spec_num_tokens,
            self.max_context_len,
            causal=False,
            rows_out=self._block_seq_lens_buf[:bs],
            entries_out=self.decode_seq_lens_buffer[: bs * expansion].view(
                bs, expansion
            ),
        )

    def _refresh_split_kvs(self, seq_lens: torch.Tensor, q_len: int) -> None:
        """Recompute the batch's per-request split-KV plan in place.

        Counts, offsets and the chunk map land in the resident decode buffers,
        so CUDA graph replays reuse the same storage.
        """
        if self._decode_split_kvs_buf is None:
            return
        if self._dcp is not None:
            seq_lens = self._decode_views(seq_lens.shape[0]).dcp.local_seq_lens
        capacity = tokenspeed_mla_decode_task_capacity(
            seq_lens.shape[0],
            self._num_heads_per_tp * len(self.kvp_group),
            q_len,
            self.min_kv_split,
            get_num_sm(self.device),
        )
        self._decode_split_tasks_buf = self._decode_split_tasks_storage[:capacity]
        tokenspeed_mla_decode_split_kvs(
            seq_lens,
            self._decode_split_kvs_buf[: seq_lens.shape[0]],
            self._decode_split_offsets_buf[: seq_lens.shape[0] + 1],
            self._decode_split_tasks_buf,
            num_heads=self._num_heads_per_tp * len(self.kvp_group),
            q_len=q_len,
            max_seq_len=self.max_context_len,
            min_split_kv=self.min_kv_split,
            dtype=self.data_type,
        )

    def _log_block_layout(
        self, num_q_heads: int, q_len: int, sliding_window: bool
    ) -> None:
        """Say which block layout this leaf sends, once per combination.

        The shared leaf logs the same line from ``_takes_query_blocks``; this
        one has no probe to log from, so it reports what the shapes decided.
        """
        key = (num_q_heads, q_len, sliding_window)
        if key in self._logged_block_layouts:
            return
        self._logged_block_layouts.add(key)
        logger.info(
            "CuteDSL MLA block decode uses the "
            f"{('query-axis' if q_len == self.spec_num_tokens else 'flattened')!s} "
            "layout "
            f"(heads={num_q_heads:d}, block={q_len:d}, page={self.kernel_page_size:d}, "
            f"dtype={self.data_type!s}, window={sliding_window!s}).",
        )

    def _decode_views(self, bs: int) -> CuteDSLMLADecodeMetadata:
        """Per-bs decode metadata views over the persistent buffers.

        One builder for capture and refresh; cached per bs — pointer-stable,
        no storage allocated.
        """
        metadata = self._decode_views_by_bs.get(bs)
        if metadata is not None:
            return metadata
        if self.block_decode_active:
            expanded_bs = bs * self.block_decode_expansion
            self._ensure_block_row_buffers()
            metadata = CuteDSLMLADecodeMetadata(
                page_table=self.page_table_buf[:expanded_bs],
                max_seq_len_k=self.max_context_len,
                seq_lens_k=self.seq_lens_buf[:expanded_bs],
                num_extends=0,
                q_len_per_req=1,
                # The rows the block entries were expanded from. Re-deriving
                # them from the expanded view costs a strided copy per layer
                # instead of one write per forward.
                block_page_table=self._block_page_table_buf[:bs],
                block_seq_lens=self._block_seq_lens_buf[:bs],
            )
        else:
            metadata = CuteDSLMLADecodeMetadata(
                page_table=self.page_table_buf[:bs],
                max_seq_len_k=self.max_context_len,
                seq_lens_k=self.seq_lens_buf[:bs],
                num_extends=0,
                q_len_per_req=self.verify_floor,
            )
        if self._dcp is not None:
            metadata.dcp = self._dcp.metadata.slice_requests(0, bs)
        self._decode_views_by_bs[bs] = metadata
        return metadata

    # Capture is inherited (the leaf default: idle refresh over the same buffers).

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        num_extends: int = 0,
        for_graph_replay: bool = False,
    ) -> None:
        metadata = self._decode_views(bs)
        # The cached view bakes num_extends=0; a mixed round's decode requests
        # start after the extend requests, so publish this round's split.
        metadata.num_extends = num_extends
        if self.block_decode_active:
            # Replicate each request's page table across its block positions.
            # Under replay the lengths come from fill_block_decode_seq_lens,
            # inside the graph; eager has no in-graph writer, so fill here (and
            # the capture seeding needs the same safe baseline).
            spec = self.spec_num_tokens
            max_num_pages = self.page_table_buf.shape[1]
            self._ensure_block_row_buffers()
            rows = self._block_page_table_buf[:bs]
            num_pages = min(page_table.shape[1], max_num_pages)
            rows[:, :num_pages].copy_(page_table[:bs, :num_pages])
            if num_pages < max_num_pages:
                rows[:, num_pages:].zero_()
            replicated = self.page_table_buf[: bs * spec].view(bs, spec, max_num_pages)
            replicated.copy_(rows[:, None, :])
            write_lengths = not for_graph_replay or actual_bs == 0
            if write_lengths:
                self._copy_block_decode_seq_lens(bs, seq_lens)
            if self._dcp is not None:
                self._dcp.refresh(metadata.dcp, metadata.block_seq_lens)
            if write_lengths:
                self._refresh_split_kvs(metadata.block_seq_lens, self.spec_num_tokens)
            self.forward_decode_metadata = metadata
            return
        # clamp_min(1) is the identity, so the verify clamp is unconditional.
        torch.clamp_min(
            seq_lens[:bs], metadata.q_len_per_req, out=self.seq_lens_buf[:bs]
        )
        self._refresh_tree_prefix(bs, self.seq_lens_buf)
        # The persistent buffer is padded to the fused-kernel block constraint;
        # columns past the router table's width stay 0 (never read: the kernel
        # bounds access by seq_lens). Padded (and idle) requests are already
        # null pages in the router table.
        num_pages = min(page_table.shape[1], self.page_table_buf.shape[1])
        self.page_table_buf[:bs, :num_pages].copy_(page_table[:bs, :num_pages])
        if metadata.dcp is not None:
            # Compact tables retain reserve pages, so stale columns must not
            # become future draft destinations when a narrower table arrives.
            self.page_table_buf[:bs, num_pages:].zero_()
        if self._dcp is not None:
            self._dcp.refresh(metadata.dcp, metadata.seq_lens_k)
        # Local lengths must be current; mixed-round drafts consume every row.
        self._refresh_split_kvs(self.seq_lens_buf[:bs], metadata.q_len_per_req)
        self.forward_decode_metadata = metadata

    def decode_buffer_targets(
        self, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            type(self).refresh_decode_metadata
            is not CuteDSLMLABackend.refresh_decode_metadata
            or self.block_decode_active
            or self._dcp is not None
            or len(self.kvp_group) > 1
            or self.tree_verify is not None
            or self.seq_lens_buf is None
            or self.page_table_buf is None
            or self.page_table_buf.shape[1] < self.max_num_pages
        ):
            return None
        return self.seq_lens_buf[:bs], self.page_table_buf[:bs, : self.max_num_pages]

    @property
    def decode_seq_lens_floor(self) -> int:
        return self.verify_floor

    def publish_decode_metadata(
        self, bs: int, seq_lens: torch.Tensor, *, num_extends: int
    ) -> None:
        del seq_lens
        metadata = self._decode_views(bs)
        metadata.num_extends = num_extends
        self._refresh_tree_prefix(bs, self.seq_lens_buf)
        # seq_lens_buf[:bs] already holds the floored lengths; refresh the
        # per-request split-KV plan in place (CUDA-graph-capturable).
        self._refresh_split_kvs(self.seq_lens_buf[:bs], metadata.q_len_per_req)
        self.forward_decode_metadata = metadata

    # ---- Forward: Decode ----

    def cache_placement(self, layer: PagedAttention) -> CachePlacement | None:
        return self._dcp.placement if self._dcp is not None else None

    @property
    def supports_mla_projected_value_decode(self) -> bool:
        """Whether decode projects values, which only a KVP merge does.

        The merge projects as it combines the partials.
        """
        return self._dcp is not None

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        # q is the absorbed query [T, H, head_dim]; the prologue wrote the latent cache.
        value_weight = kwargs.get("value_weight")
        if value_weight is not None and self._dcp is None:
            raise ValueError("CuTe MLA projects values only in a KVP merge")
        lanes = self._tree_lane_rows(bs)
        if lanes is not None:
            return self._tree_cascade(q, layer, token_to_kv_pool, lanes, value_weight)
        metadata = self.forward_decode_metadata
        num_extends = metadata.num_extends
        tree = self._tree_verify_rows(
            bs,
            q.shape[0] // bs if bs > 0 else 1,
            metadata.page_table[num_extends:],
            metadata.seq_lens_k[num_extends:],
        )
        if tree is not None:
            return self._tree_cascade(q, layer, token_to_kv_pool, tree, value_weight)
        window_left = int(getattr(layer, "sliding_window_size", -1) or -1)
        causal_mask = True
        if self.block_decode_active:
            q_len_per_req = q.shape[0] // bs if bs > 0 else 1
            # Causal row r ends at block end minus the rows after it; no extend offset.
            self._log_block_layout(layer.tp_q_head_num, q_len_per_req, window_left >= 0)
            if q_len_per_req == self.spec_num_tokens:
                causal_mask = self.draft_block_causal
                query = q.view(bs, q_len_per_req, layer.tp_q_head_num, layer.head_dim)
                page_table = metadata.block_page_table
                cache_seqlens = metadata.block_seq_lens
            else:
                # Guards the arithmetic rather than any shipping configuration:
                # resolve_speculative_num_tokens reconciles the two widths for
                # every drafter this backend serves.
                if self._dcp is not None:
                    raise ValueError("DCP block draft requires the full query block")
                if self.draft_block_causal:
                    raise ValueError(
                        "a causal block draft requires the full query block"
                    )
                if window_left >= 0:
                    raise ValueError(
                        f"a {q_len_per_req}-wide draft forward over a "
                        f"{self.spec_num_tokens}-wide block cannot carry the "
                        "block on the query axis, and the flattened rows do "
                        "not spell this layer's sliding window"
                    )
                query = q.view(-1, layer.tp_q_head_num, layer.head_dim).unsqueeze(1)
                page_table = metadata.page_table
                cache_seqlens = metadata.seq_lens_k
        else:
            q_len_per_req = q.shape[0] // bs
            query = q.view(bs, q_len_per_req, layer.tp_q_head_num, layer.head_dim)
            page_table = metadata.page_table[num_extends:]
            cache_seqlens = metadata.seq_lens_k[num_extends:]
        request_start = 0 if self.block_decode_active else num_extends
        block_split_kvs = (
            self._decode_split_kvs_buf[request_start : request_start + bs]
            if self._decode_split_kvs_buf is not None
            and (not self.block_decode_active or q_len_per_req == self.spec_num_tokens)
            and window_left < 0
            else None
        )

        softmax_scale = layer.scaling
        if self.data_type == torch.float8_e4m3fn:
            query = query.to(self.data_type)

        local_visible_lens = None
        if metadata.dcp is not None:
            local = metadata.dcp.slice_requests(request_start, request_start + bs)
            page_table = local.local_page_table
            cache_seqlens = local.local_seq_lens
            # One-query draft steps consume the final endpoint of the reserved
            # verify window; verify/block queries consume the whole window.
            local_visible_lens = (
                cache_seqlens[:, None]
                if query.shape[1] == 1
                else local.local_visible_lens
            )
            query = gather_query_heads(
                query.reshape(-1, layer.tp_q_head_num, layer.head_dim), self.kvp_group
            ).view(bs, query.shape[1], -1, layer.head_dim)

        # Prepare KV cache: [num_pages, page_size, kv_cache_dim] (3D for CuteDSL)
        k_cache = token_to_kv_pool.get_key_buffer(layer.layer_id)
        if self.data_type != k_cache.dtype:
            k_cache = k_cache.to(self.data_type)
        kv_cache = k_cache.view(-1, self.kernel_page_size, self.kv_cache_dim)

        if not CuteDSLMLABackend._logged_decode:
            logger.info(
                "CuteDSL MLA decode kernel invoked (tokenspeed_mla_decode, query_dtype="
                f"{query.dtype!s}, kv_dtype={kv_cache.dtype!s})",
            )
            CuteDSLMLABackend._logged_decode = True

        self.cutedsl_workspace = self._cutedsl_workspace(query.shape[1])

        raw_out = tokenspeed_mla_decode(
            query=query,
            kv_cache=kv_cache,
            workspace_buffer=self.cutedsl_workspace,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=page_table,
            seq_lens=cache_seqlens,
            max_seq_len=metadata.max_seq_len_k,
            softmax_scale=softmax_scale,
            causal_mask=causal_mask,
            window_left=window_left,
            local_visible_lens=local_visible_lens,
            return_lse=metadata.dcp is not None,
            min_split_kv=self.min_kv_split,
            block_split_kvs=block_split_kvs,
            block_split_offsets=(
                self._decode_split_offsets_buf[request_start : request_start + bs + 1]
                if block_split_kvs is not None
                else None
            ),
            block_split_tasks=(
                self._decode_split_tasks_buf if block_split_kvs is not None else None
            ),
        )
        if metadata.dcp is not None:
            partial, lse_log2 = raw_out
            partial = partial.flatten(0, 1)
            # CuTe exports base-2 LSE; the shared DCP merge uses natural logs.
            lse = lse_log2.flatten(0, 1) * math.log(2)
            if value_weight is not None:
                return combine_project_attention_partials(
                    partial,
                    lse,
                    group=self.kvp_group,
                    rank=self.kvp_rank,
                    projection=ValueProjection(
                        weight=value_weight,
                        gate=kwargs.get("output_gate"),
                        out=kwargs["projected_output"],
                        group_weight=None,
                    ),
                )
            raw_out = combine_attention_partials(
                partial,
                lse,
                group=self.kvp_group,
                rank=self.kvp_rank,
                sink=None,
                keep_all_heads=False,
            )

        return raw_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def tree_support(self) -> TreeSupport:
        support = mla_tree_support(
            type(self).__name__, self.data_type, self.q_data_type
        )
        if len(self.kvp_group) == 1:
            return support
        reason = f"{type(self).__name__} has no draft-tree path under KV parallelism"
        return TreeSupport(verify_blocker=reason, draft_blocker=reason)

    def _tree_cascade(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        tree: TreeCascadeRows,
        value_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Draft-tree attention (verify nodes or drafting lanes): the CuTe
        causal ``rows``-token MLA decode over the committed prefix, with its
        base-2 log-sum-exp, then the tree window merged in
        (``finish_mla_tree``). It projects no values, so it refuses a
        ``value_weight``."""
        if value_weight is not None:
            raise ValueError("a draft tree's attention projects no values")
        if layer.sliding_window_size >= 0:
            raise NotImplementedError("draft trees have no sliding-window path yet")
        k_cache = token_to_kv_pool.get_key_buffer(layer.layer_id)
        if self.data_type != k_cache.dtype:
            k_cache = k_cache.to(self.data_type)
        query = q.view(-1, tree.rows, layer.tp_q_head_num, layer.head_dim)
        self.cutedsl_workspace = self._cutedsl_workspace(tree.rows)
        prefix_out, prefix_lse = tokenspeed_mla_decode(
            query=query.to(self.data_type),
            kv_cache=k_cache.view(-1, self.kernel_page_size, self.kv_cache_dim),
            workspace_buffer=self.cutedsl_workspace,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=tree.page_table,
            seq_lens=tree.prefix_lens,
            max_seq_len=self.max_context_len,
            softmax_scale=layer.scaling,
            causal_mask=True,
            return_lse=True,
        )
        return finish_mla_tree(
            q,
            layer,
            k_cache,
            tree,
            prefix_out,
            prefix_lse,
            page_size=self.kernel_page_size,
            query_dtype=self.q_data_type,
        )

    # ---- Forward: Extend/Prefill ----

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "tokenspeed_mla has no dense extend kernel; DeepSeek's model path "
            "runs prefill through forward_extend_chunked"
        )

    def forward_extend_chunked(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scaling,
        logits_soft_cap,
        *,
        cum_seq_lens_q,
        cum_seq_lens_kv,
        max_q_len,
        max_kv_len,
        seq_lens,
        batch_size,
        causal,
        out: torch.Tensor | None = None,
    ):
        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        destination = out
        if logits_soft_cap not in (None, 0.0):
            raise ValueError("TokenSpeed MLA prefill does not support logits_soft_cap")
        if out is not None:
            expected_shape = (
                q.numel() // (self.num_local_heads * head_dim),
                self.num_local_heads,
                self.v_head_dim,
            )
            if out.shape != expected_shape or not out.is_contiguous():
                raise ValueError(f"out must be contiguous with shape {expected_shape}")
            if out.device != q.device or out.dtype != self.q_data_type:
                raise ValueError(
                    f"out must use device {q.device} and dtype {self.q_data_type}"
                )

        if causal:
            step_counter = self.step_counter
            if step_counter is not None:
                step_counter.record_cache()

        # The CuteDSL FMHA prefill kernel assumes packed (contiguous) Q/K/V; its
        # TMA descriptors ignore input strides. On the BF16 (NoPE, e.g. Kimi-K3)
        # path V arrives as a non-contiguous slice ``kv[..., qk_nope:]`` of the
        # fused kv_b_proj output (its stride skips the interleaved k_nope block),
        # so without this the kernel reads interleaved garbage and produces an
        # attention output orthogonal to the correct result. Force contiguity on
        # all three; Q/K are already contiguous so ``.contiguous()`` is a no-op.
        q = q.reshape(-1, self.num_local_heads, head_dim).contiguous()
        k = k.reshape(-1, self.num_local_heads, head_dim).contiguous()
        v = v.reshape(-1, self.num_local_heads, self.v_head_dim).contiguous()

        # CuteDSL FMHA MLA: if Q is FP8, ensure K/V match. `.to()` is a no-op
        # when the source dtype already matches.
        if q.dtype == torch.float8_e4m3fn:
            k = k.to(torch.float8_e4m3fn)
            v = v.to(torch.float8_e4m3fn)

        if not CuteDSLMLABackend._logged_prefill:
            logger.info(
                "CuteDSL MLA prefill kernel invoked (tokenspeed_mla_prefill, "
                f"q_dtype={q.dtype})"
            )
            CuteDSLMLABackend._logged_prefill = True

        out, lse = tokenspeed_mla_prefill(
            query=q,
            key=k,
            value=v,
            seq_lens=seq_lens,
            cum_seq_lens=cum_seq_lens_kv,
            max_seq_len=max_kv_len,
            batch_size=batch_size,
            softmax_scale=scaling,
            is_causal=causal,
            return_lse=True,
            cum_seq_lens_q=cum_seq_lens_q,
            max_seq_len_q=max_q_len,
            # The kernel stores BF16. FP16 models convert into the caller's
            # output after launch, preserving the supplied destination.
            out=out if out is None or out.dtype == torch.bfloat16 else None,
        )

        if destination is not None:
            if out is not destination:
                destination.copy_(out)
            out = destination
        elif out.dtype != self.q_data_type:
            out = out.to(self.q_data_type)

        return out, lse
