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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_prefill_capturable,
    qwen4_exp_qsa_block_topk_auto_plan,
    qwen4_exp_qsa_block_topk_check_plan,
)
from tokenspeed_kernel.ops.attention.qsa.triton import (
    QWEN4_EXP_QSA_COMPRESSED_LOCATION_DTYPE,
    QWEN4_EXP_QSA_RECENT_LOCATION_DTYPE,
    qwen4_exp_qsa_prepare_metadata,
)
from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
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
    QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE,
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


@dataclass(frozen=True)
class QSAPrefillRows:
    """A prefill graph's QSA row metadata at fixed addresses, one entry per row.

    The rows of a token bucket: the live requests' rows first, then padding
    rows (position -1, request 0, no write location, no complete block). The
    refresh before each use rewrites them in place; the captured indexer and
    attention kernels read every bound from them on device.
    """

    logical_positions: torch.Tensor
    request_indices: torch.Tensor
    qsa_locs: torch.Tensor
    recent_locs: torch.Tensor
    complete_blocks: torch.Tensor

    def leading(self, rows: int) -> QSAPrefillRows:
        """The first ``rows`` entries of each field, at the same addresses."""
        return QSAPrefillRows(
            logical_positions=self.logical_positions[:rows],
            request_indices=self.request_indices[:rows],
            qsa_locs=self.qsa_locs[:rows],
            recent_locs=self.recent_locs[:rows],
            complete_blocks=self.complete_blocks[:rows],
        )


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


class QSAIndexerBackend(AttentionBackend):
    """Prepare the two indexer cache groups once for all local QSA layers."""

    # The indexer's break runs request-shaped writes eagerly and slices padded
    # token rows before building its live QSA layout.
    cuda_graph_support = CudaGraphSupport(prefill_graph=True)
    cache_consumer_attn_kinds = frozenset({"full_history", "sliding_window"})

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
        # Prefill graphs: one row buffer as wide as the widest captured bucket
        # (every captured shape uses its leading rows; replays run serially),
        # the (tokens, requests) shapes whose inline captures read it, and the
        # rows prepared for the current forward when it has such a shape.
        self._prefill_row_storage: QSAPrefillRows | None = None
        self._prefill_shapes: set[tuple[int, int]] = set()
        self._prefill_rows: QSAPrefillRows | None = None
        self._prefill_kernels_capturable: bool | None = None
        # (compressed page tokens, recent page tokens, compress ratio) of the
        # bound pool's QSA groups: the geometry the row metadata maps to.
        self._row_geometry: tuple[int, int, int] | None = None
        self._decode_page_counts: tuple[int, ...] | None = None
        self._topk_plans: dict[tuple[int, int, int], QSATopKAutoPlan | None] = {}
        self._qsa_config = config.component(QSAConfig)
        self._capture_graph_variant: str | None = None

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
        if not self.is_draft and self.spec_num_tokens > 1:
            self._verify_state = QSAVerifyState(self._config, cache_pool)
        # Captured graphs read the old pool's fields: graphs are released
        # and recaptured with a new pool (init_prefill_graph_state).
        specs = {spec.group_id: spec for spec in cache_pool.arena.cache_group_specs}
        compressed = specs[QWEN4_EXP_QSA_CACHE_GROUP]
        self._row_geometry = (
            compressed.block_granularity,
            specs[QWEN4_EXP_QSA_RECENT_CACHE_GROUP].block_granularity,
            compressed.entry_stride_tokens,
        )
        self._prefill_shapes.clear()
        self._prefill_rows = None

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

    def commit_after_mtp_verify(
        self, accepted_lengths: torch.Tensor, *, num_extends: int
    ) -> None:
        """Commit accepted decode rows, excluding the leading extend requests."""
        if self._verify_state is not None:
            self._verify_state.commit_after_mtp_verify(
                accepted_lengths, num_extends=num_extends
            )

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        del kwargs
        if not self._table_specs:
            raise RuntimeError(
                "QSA cache pool must be bound before metadata allocation"
            )
        if self._tables is not None:
            if self._tables.max_bs != max_bs:
                raise RuntimeError(
                    "QSA metadata capacity cannot change after allocation"
                )
            return
        # The indexer reads the physical page tables. Its metadata kernel
        # writes compressed and recent locations into separate typed buffers.
        self._tables = GroupTableStacks(
            self._table_specs,
            max_bs=max_bs,
            max_tokens_per_req=self.spec_num_tokens,
            max_extend_tokens=0,
            device=self.device,
        )
        self._seq_lens = torch.empty(max_bs, dtype=torch.int32, device=self.device)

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
        self._prefill_rows = None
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
        del req_pool_indices, kwargs
        self._capture_graph_variant = cuda_graph_variant
        if not forward_mode.is_decode_or_idle():
            raise RuntimeError("QSA refresh_decode_metadata serves decode only")
        self._fill_tables(bs, actual_bs, block_tables)
        torch.clamp_min(
            seq_lens[:bs],
            1 if self.is_draft else self.spec_num_tokens,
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
        self._prefill_rows = None
        self._decode_page_counts = self._live_decode_page_counts(
            bs, actual_bs, block_tables
        )

    # ---- Prefill graphs (docs/design/unified_path.md, "QSA in the prefill graph")

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        # Called before (re)capture, under the memory saver's attention-state
        # region: the row buffer every captured shape reads.
        del max_bs
        device = self.device
        self._prefill_row_storage = QSAPrefillRows(
            logical_positions=torch.empty(
                max_num_tokens, dtype=torch.int64, device=device
            ),
            request_indices=torch.empty(
                max_num_tokens, dtype=torch.int32, device=device
            ),
            qsa_locs=torch.empty(
                max_num_tokens,
                dtype=QWEN4_EXP_QSA_COMPRESSED_LOCATION_DTYPE,
                device=device,
            ),
            recent_locs=torch.empty(
                max_num_tokens, dtype=QWEN4_EXP_QSA_RECENT_LOCATION_DTYPE, device=device
            ),
            complete_blocks=torch.empty(
                max_num_tokens, dtype=torch.int32, device=device
            ),
        )
        self._prefill_shapes.clear()
        self._prefill_rows = None

    def _prefill_attention_capturable(self) -> bool:
        """Whether the QSA kernels and the attention leaf read their bounds on device."""
        from tokenspeed.runtime.layers.attention.backends.paged.qsa import (
            QSAAttnBackend,
        )

        if self._prefill_kernels_capturable is None:
            self._prefill_kernels_capturable = qsa_prefill_capturable(
                self.dtype,
                self._config.kv_cache_dtype,
                self.dtype,
                num_q_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                value_head_dim=self.head_dim,
            )
        leaves = [
            leaf
            for leaf in self.full_attn_backend.leaves.values()
            if isinstance(leaf, QSAAttnBackend)
        ]
        return (
            self._prefill_kernels_capturable
            and len(leaves) == 1
            and not leaves[0].prefill_reads_host_lengths
        )

    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        """Whether a prefill graph can capture the QSA indexer and attention.

        A target pure extend whose kernels read every row bound on device
        (``qsa_prefill_capturable``) and whose attention leaf sizes nothing
        from host lengths (no BF16 prefill scratch). Draft views keep their
        own graphs; a layerwise PD transfer keeps the breaks.
        """
        del bs
        return (
            not self.is_draft
            and self.step_counter is None
            and forward_mode.is_extend()
            and self._tables is not None
            and self._full_width_scores_fit(token_capacity)
            and self._prefill_attention_capturable()
        )

    def scores_budget_bytes(self) -> int:
        """FP32 block-score bytes one single-pass selection may materialize.

        At least ``TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB`` and never less
        than a decode step's worst case: every decode row of the widest batch
        (``max_bs`` requests x ``spec_num_tokens`` rows) scored over the full
        table width. A captured decode graph fixes that width, and the
        scores kernel writes only each row's complete blocks, so the live
        context does not change what a step needs. A smaller budget would
        split the decode selection into several chunks that follow the
        configured maximum length, not the batch.
        """
        if self._tables is None:
            raise RuntimeError("QSA metadata must be allocated before forward")
        decode_rows = self._tables.max_bs * self.spec_num_tokens
        decode_bytes = (
            decode_rows
            * self.capacity_block_table(1).shape[1]
            * QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE
            * 4
        )
        return max(
            envs.TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB.get() << 20, decode_bytes
        )

    def _full_width_scores_fit(self, token_capacity: int) -> bool:
        """Whether a bucket's block scores at the full table width fit the
        single-pass logits budget the indexer selects with.

        Wider buckets would select in streamed row chunks over the full width,
        slower than the live-width selection their eager break runs, while
        their GPU time already hides the break's host cost.
        """
        blocks = (
            self.capacity_block_table(1).shape[1]
            * QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE
        )
        return token_capacity * blocks * 4 <= self.scores_budget_bytes()

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        """Lay this forward's QSA rows out over ``token_capacity`` fixed rows.

        Only a shape an inline capture retained (or is capturing) gets the
        fixed rows; any other admitted forward keeps the per-forward layout
        of ``qsa_forward_layout`` and the indexer and attention breaks.
        """
        if not self.admits_prefill_graph(token_capacity, bs, forward_mode):
            return False
        key = (token_capacity, bs)
        if key not in self._prefill_shapes and not capture:
            return True
        storage = self._prefill_row_storage
        if storage is None or storage.logical_positions.shape[0] < token_capacity:
            raise RuntimeError(
                "QSA prefill rows exceed the capacity init_prefill_graph_state sized"
            )
        metadata = self.metadata_for(forward_mode)
        actual_bs = metadata.seq_lens.shape[0]
        if actual_bs > bs:
            raise ValueError(
                "QSA prefill rows: the forward exceeds the captured requests"
            )
        rows = storage.leading(token_capacity)
        qsa_page_tokens, recent_page_tokens, compress_ratio = self._row_geometry
        qwen4_exp_qsa_prepare_metadata(
            metadata.seq_lens,
            metadata.extend_seq_lens[:actual_bs],
            token_capacity,
            metadata.qsa_block_table,
            qsa_page_tokens,
            metadata.recent_block_table,
            recent_page_tokens,
            compress_ratio,
            enable_pdl=pdl_enabled(),
            out=(
                rows.logical_positions,
                rows.request_indices,
                rows.qsa_locs,
                rows.recent_locs,
                rows.complete_blocks,
            ),
        )
        if capture:
            self._prefill_shapes.add(key)
        self._prefill_rows = rows
        return True

    @property
    def prefill_metadata_is_capture_ready(self) -> bool:
        """Whether this forward's QSA rows are a captured shape's fixed rows."""
        return self._prefill_rows is not None

    def rows_are_capture_ready(self, forward_mode: ForwardMode) -> bool:
        """Whether a breakable graph can record this forward's QSA layers inline.

        A prefill graph's captured shape reads the fixed rows. A decode
        forward (a drafter's decode steps) reads the per-batch-size decode
        views, which every step refreshes in place as for the decode graphs:
        the row layout is rebuilt from them inside the graph.
        """
        if forward_mode.is_decode():
            return True
        return self.prefill_metadata_is_capture_ready

    def prefill_rows(self) -> QSAPrefillRows | None:
        """This forward's fixed QSA rows, or None for a per-forward layout."""
        return self._prefill_rows

    def capacity_block_table(self, bs: int) -> torch.Tensor:
        """The compressed-cache table at its full width, ``bs`` requests.

        A captured block selection reads this view: its width, not the
        forward's longest request, sizes the score grid, and each row's
        complete-block count bounds its work on device.
        """
        return self._tables.table(QWEN4_EXP_QSA_CACHE_GROUP, bs)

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
        # Step zero lays out the target's verify window before the accepted
        # frontier is published. A forward on metadata of its own keeps that
        # tensor, so the following steps read the frontier from it.
        active = self._active_metadata
        if active is not None and active is not self.forward_decode_metadata:
            active.seq_lens[:bs].copy_(seq_lens)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        self.advance_draft_forward_metadata(frontier)

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        self.advance_draft_forward_metadata(
            block_seq_lens[:bs].clamp(self.spec_num_tokens, self.max_context_len)
        )
