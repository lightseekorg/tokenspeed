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

"""Model-owned QSA projection and top-k indexer."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.qsa import qwen4_exp_qsa_block_topk
from tokenspeed_kernel.ops.attention.qsa.triton import (
    qwen4_exp_qsa_compress_and_store,
    qwen4_exp_qsa_recent_write,
    qwen4_exp_qsa_selected_slots,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import pdl_enabled
from torch import nn

from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    break_point,
    current_forward_ctx,
    current_valid_rows,
    slice_to_real_tokens,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.numerical_choices import ModelDecodeNumerics
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    qwen4_exp_backend,
)
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE,
    QWEN4_EXP_QSA_RECENT_ROWS_PER_PAGE,
    qsa_compressed_field,
    qsa_raw_key_field,
    qsa_rope_position_field,
)
from tokenspeed.runtime.layers.attention.qsa.metadata import (
    QSASelection,
    qsa_forward_layout,
)
from tokenspeed.runtime.layers.attention.qsa.slot_expansion import (
    DeferredQSASlots,
    slots_for_attention,
)
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import envs

_DRAFT_INVALID_POSITION = torch.iinfo(torch.int64).min


def _can_defer_slots(
    ctx: ForwardContext, q: torch.Tensor, *, is_draft: bool, share_topk: bool
) -> bool:
    """Allow deferred expansion only for pure eager target prefill.

    is_draft identifies a draft indexer, and share_topk reserves the selection
    for reuse by a draft step. Both paths require physical slots up front.
    """
    # Breaks execute Python again on replay, including for an exact-size bucket.
    # active_forward spans both capture and replay. They retain Tensor handoffs.
    return (
        ctx.forward_mode.is_extend()
        and ctx.num_extends == ctx.bs
        and not is_draft
        and not share_topk
        and ctx.draft_narrowing is None
        and ctx.query_shard is None
        and current_forward_ctx() is None
        and BreakableCapture.current() is None
        and current_valid_rows() is None
        and not is_warming_up()
        and not (q.is_cuda and torch.cuda.is_current_stream_capturing())
    )


class QSAIndexer(nn.Module, ModelDecodeNumerics):
    """Config-driven QSA indexer backed by TokenSpeed cache groups."""

    def ready_decode_numerical_facts(self) -> tuple[tuple[str, object], ...]:
        from tokenspeed.runtime.execution.numerical_choices import kernel_choice

        path = envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get()
        if path not in ("auto", "stream", "logits"):
            raise ValueError(f"Unsupported QSA top-k path: {path!r}")
        facts = [("qsa_topk_path", path)]
        if path == "auto":
            facts.append(
                (
                    "qsa_max_logits_bytes",
                    envs.TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB.get() << 20,
                )
            )
        if path in ("auto", "logits"):
            facts.extend(
                kernel_choice("attention", op, None)
                for op in ["qsa_block_scores", "qsa_block_topk_select"]
            )
        if path in ("auto", "stream"):
            facts.append(kernel_choice("attention", "qsa_block_topk_stream", None))
        return tuple(facts)

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        rotary_emb,
    ) -> None:
        super().__init__()
        required = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        missing = [name for name in required if getattr(config, name, None) is None]
        if missing:
            raise ValueError(f"Qwen4-Exp QSA config is missing {missing}")
        invalid = {
            name: getattr(config, name)
            for name in required
            if int(getattr(config, name)) <= 0
        }
        if invalid:
            raise ValueError(f"Qwen4-Exp QSA config values must be positive: {invalid}")
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.compressed_token_page_size = (
            QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE * self.compress_ratio
        )
        self.recent_page_size = QWEN4_EXP_QSA_RECENT_ROWS_PER_PAGE
        self.block_topk = self.token_topk // self.compress_ratio
        if self.index_kv_heads != 1:
            raise ValueError("QSA requires indexer_kv_heads == 1")
        if self.token_topk % self.compress_ratio:
            raise ValueError("indexer_budget must be divisible by compress ratio")
        if self.block_topk not in (512, 2048):
            raise ValueError(
                "Qwen4-Exp QSA requires indexer_budget / "
                "indexer_compress_ratio to be 512 or 2048"
            )
        if rotary_emb.rotary_dim > self.index_head_dim:
            raise ValueError("QSA index head is narrower than the rotary dimension")
        self.rotary_emb = rotary_emb
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("index_qk_proj", prefix),
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        # Draft QSA indexers can publish step-0 top-k through backend scratch
        # and reuse the target-aligned rows on later MTP steps.
        self.share_topk_for_mtp_iteration = False
        self._draft_scratch: dict[
            tuple[int, torch.device],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def cache_fields(self, pool):
        """``(raw_key, compressed, rope_position)`` views of this layer."""
        layer_id = pool._field_layer_id(self.layer_id)
        raw = pool.arena.field(qsa_raw_key_field(layer_id))
        compressed = pool.arena.field(qsa_compressed_field(layer_id))
        rope_positions = pool.arena.field(qsa_rope_position_field(layer_id))
        return raw, compressed, rope_positions

    def _project_qk_raw(self, hidden_states):
        """Project packed raw index queries and keys without materializing copies."""

        qk, _ = self.index_qk_proj(hidden_states)
        q, k = qk.split(
            [
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ],
            dim=-1,
        )
        k = k.reshape(-1, 1, self.index_head_dim)
        return q, k

    @staticmethod
    def _position_values(rope_positions: torch.Tensor) -> torch.Tensor:
        """Reshape positions to ``[tokens, 3]`` as a strided, cast-free view."""

        values = (
            rope_positions
            if rope_positions.ndim == 2
            else rope_positions.unsqueeze(0).expand(3, -1)
        )
        return values.reshape(3, -1).T

    def draft_scratch(
        self, bs: int, key_dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The request-local raw-key ring of one draft MTP round: raw keys
        ``[bs, compress_ratio, 1, dim]``, int64 group-start positions ``[bs,
        3]`` and int64 position tags ``[bs, compress_ratio]``. One set per
        batch size and device, shared by the regular path and the
        monokernel."""

        key = (bs, device)
        scratch = self._draft_scratch.get(key)
        if scratch is None:
            scratch = (
                torch.empty(
                    (bs, self.compress_ratio, 1, self.index_head_dim),
                    dtype=key_dtype,
                    device=device,
                ),
                torch.empty((bs, 3), dtype=torch.int64, device=device),
                torch.full(
                    (bs, self.compress_ratio),
                    _DRAFT_INVALID_POSITION,
                    dtype=torch.int64,
                    device=device,
                ),
            )
            self._draft_scratch[key] = scratch
        elif scratch[0].dtype != key_dtype:
            raise RuntimeError("QSA draft scratch requested with another key dtype")
        return scratch

    def reset_draft_tags(
        self, bs: int, key_dtype: torch.dtype, device: torch.device
    ) -> None:
        """Start a draft round: no staged key of an earlier round matches."""
        self.draft_scratch(bs, key_dtype, device)[2].fill_(_DRAFT_INVALID_POSITION)

    @staticmethod
    def _draft_accepted_write_mask(
        ctx: ForwardContext,
        accepted_seq_lens: torch.Tensor,
        logical_positions: torch.Tensor,
        request_indices: torch.Tensor,
        recent_locs: torch.Tensor,
    ) -> torch.Tensor:
        """Select extend rows and the accepted prefix of draft verify rows:
        the rows whose logical position lies under the published accepted
        frontier (``valid_cache_len + accept_len``)."""

        frontier = (
            accepted_seq_lens[: ctx.bs]
            .to(logical_positions.dtype)
            .index_select(0, request_indices)
        )
        return (recent_locs > 0) & (
            (request_indices < ctx.num_extends) | (logical_positions < frontier)
        )

    def _write_and_compress(
        self,
        token_k: torch.Tensor,
        rope_positions: torch.Tensor,
        logical_positions: torch.Tensor,
        request_indices: torch.Tensor,
        qsa_locs: torch.Tensor,
        recent_locs: torch.Tensor,
        pool,
        *,
        recent_request_limit: int | None = None,
        write_mask: torch.Tensor | None = None,
        draft_scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        stage_draft: bool,
        query: torch.Tensor | None = None,
        stage_verify_buffers: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ),
    ) -> torch.Tensor | None:
        raw, compressed, position_cache = self.cache_fields(pool)
        position_values = self._position_values(rope_positions)
        rotary = self.rotary_emb
        if query is not None and not rotary.is_neox_style:
            raise ValueError("QSA indexer RoPE requires neox-style embeddings")
        sections = getattr(rotary, "mrope_section", None)
        # PDL lets the raw-key write launch while the compression kernel's
        # tail drains; the writer still waits before touching raw pages.
        pdl = pdl_enabled()
        prepared_query = qwen4_exp_qsa_compress_and_store(
            token_k,
            logical_positions,
            request_indices,
            recent_locs,
            raw,
            position_values,
            position_cache,
            self.k_layernorm.gemma_weight,
            self.k_layernorm.variance_epsilon,
            rotary.cos_sin_cache,
            qsa_locs,
            compressed,
            self.recent_page_size,
            self.compress_ratio,
            self.compressed_token_page_size,
            sections=tuple(sections) if sections else None,
            interleaved=bool(getattr(rotary, "mrope_interleaved", False)),
            write_mask=write_mask,
            draft_raw_cache=None if draft_scratch is None else draft_scratch[0],
            draft_position_cache=None if draft_scratch is None else draft_scratch[1],
            draft_logical_positions=(
                None if draft_scratch is None else draft_scratch[2]
            ),
            enable_pdl=pdl,
            query=query,
            query_norm_weight=(
                self.q_layernorm.gemma_weight if query is not None else None
            ),
            query_norm_epsilon=(
                self.q_layernorm.variance_epsilon if query is not None else None
            ),
            num_query_heads=self.index_n_heads if query is not None else None,
            stage_verify_buffers=stage_verify_buffers,
            stage_draft=stage_draft,
        )
        if stage_draft:
            if draft_scratch is None:
                raise RuntimeError("QSA draft staging requires scratch buffers")
            return prepared_query
        if recent_request_limit == 0:
            # Pure target verification must not commit speculative raw keys;
            # the root backend's side state commits accepted rows after execution.
            return prepared_query
        qwen4_exp_qsa_recent_write(
            token_k,
            logical_positions,
            request_indices,
            recent_locs,
            position_values,
            raw,
            position_cache,
            self.recent_page_size,
            self.compress_ratio,
            write_mask=write_mask,
            request_limit=recent_request_limit,
            enable_pdl=pdl,
        )
        return prepared_query

    def _select(
        self,
        q: torch.Tensor,
        logical_positions: torch.Tensor,
        request_indices: torch.Tensor,
        qsa_page_table: torch.Tensor,
        full_page_table: torch.Tensor,
        compressed: torch.Tensor,
        *,
        full_page_size: int,
        complete_blocks: torch.Tensor,
        queries_per_request: int | None,
        defer_slots: bool,
        live_page_counts: tuple[int, ...] | None,
        backend,
    ) -> QSASelection:
        """Select logical QSA blocks and prepare their physical slots for attention."""

        output_width = self.token_topk + self.compress_ratio - 1
        if q.shape[0] == 0:
            return QSASelection(
                torch.empty((0, output_width), dtype=torch.int32, device=q.device),
                torch.empty((0, self.block_topk), dtype=torch.int32, device=q.device),
                self.compress_ratio,
            )
        page_size = compressed.shape[1]
        cache = compressed.view(-1, 1, self.index_head_dim)
        enable_pdl = pdl_enabled()
        max_partial_bytes = 32 * 1024 * 1024
        max_logits_bytes = envs.TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB.get() << 20
        path = backend.resolve_topk_capture(
            q,
            cache,
            qsa_page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=self.block_topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=max_partial_bytes,
        )
        if path is None:
            path = envs.TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH.get()
        selected_blocks = qwen4_exp_qsa_block_topk(
            q,
            cache,
            qsa_page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=self.block_topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=max_partial_bytes,
            path=path,
            max_logits_bytes=max_logits_bytes,
            live_page_counts=live_page_counts,
            solution=None,
            override=None,
            enable_pdl=enable_pdl,
        )
        selected_slots = slots_for_attention(
            selected_blocks,
            complete_blocks,
            logical_positions,
            request_indices,
            full_page_table,
            full_page_size,
            self.compress_ratio,
            self.token_topk,
            enable_pdl=enable_pdl,
            defer_slots=defer_slots,
            expand=qwen4_exp_qsa_selected_slots,
        )
        return QSASelection(selected_slots, selected_blocks, self.compress_ratio)

    def split_round_locations(
        self, ctx: ForwardContext, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """A split round's per-row index-key locations; resets the draft-step tags."""
        # The draft steps then stage keys over fresh tags, as after a narrowed step 0.
        scratch = self._draft_scratch.get((ctx.bs, self.index_qk_proj.weight.device))
        layout = qsa_forward_layout(
            ctx,
            rows,
            compressed_token_page_size=self.compressed_token_page_size,
            recent_page_size=self.recent_page_size,
            compress_ratio=self.compress_ratio,
            reset_draft_tags=None if scratch is None else scratch[2],
        )
        return (
            layout.logical_positions,
            layout.request_indices,
            layout.qsa_locs,
            layout.recent_locs,
        )

    def write_split_keys(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
        pool,
    ) -> None:
        """Write and compress each row's index key at its split-round locations."""
        logical, requests, qsa_locs, recent_locs = locations
        _, token_k = self._project_qk_raw(hidden_states)
        self._write_and_compress(
            token_k,
            positions,
            logical,
            requests,
            qsa_locs,
            recent_locs,
            pool,
            stage_draft=False,
            stage_verify_buffers=None,
        )

    def can_overlap(self, ctx: ForwardContext, *, num_rows: int) -> bool:
        """Whether the projected tail can run on the caller's auxiliary stream.

        Only a complete target verify batch is eligible. Graph breaks need the
        live-row slicing in ``forward``; load-backs retain their stream ordering.
        The caller separately selects the shapes worth overlapping.
        """
        if (
            not ctx.forward_mode.is_decode()
            or ctx.num_extends != 0
            or ctx.draft_narrowing is not None
        ):
            return False
        if (
            BreakableCapture.current() is not None
            or current_valid_rows() is not None
            or ctx.token_to_kv_pool.layerwise_load_tracker is not None
        ):
            return False
        backend = qwen4_exp_backend(ctx.attn_backend).indexer_backend
        return (
            backend is not None
            and not backend.is_draft
            and backend.spec_num_tokens > 1
            and num_rows == ctx.bs * backend.spec_num_tokens
        )

    @break_point
    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor | DeferredQSASlots:
        """Top-k sparse cache slots for this layer, one eager graph break.

        Everything here is per-request: the logical layout comes from the live
        query lengths, the compressed / recent writes address this forward's
        rows of the indexer backend's block tables, and the compress / top-k grids are
        sized by the batch. A prefill capture sees one dummy request, so
        graphing this would bake that request's layout and one-row table views
        into every replay. Running it as a break keeps it all live; direct call
        off the capture path.
        """
        num_real = current_valid_rows()
        if num_real is not None:
            (hidden_states,) = slice_to_real_tokens(num_real, hidden_states)
            # mrope positions come in as [3, tokens]: the token axis is last.
            positions = (
                positions[..., :num_real]
                if positions.ndim == 2
                else positions[:num_real]
            )
        raw_q, token_k = self._project_qk_raw(hidden_states)
        return self.forward_projected(raw_q, token_k, positions, ctx)

    def forward_projected(
        self,
        raw_q: torch.Tensor,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor | DeferredQSASlots:
        """Write index keys and select slots from already projected rows.

        The caller owns projection and stream ordering. Prefill continues to
        enter through ``forward`` so its graph break and live-row slicing stay
        outside this shared tail.
        """
        num_rows = raw_q.shape[0]
        pool = ctx.token_to_kv_pool
        if pool.layerwise_load_tracker is not None:
            pool.layerwise_load_tracker.wait_for_layer(self.layer_id)
        _, compressed, _ = self.cache_fields(pool)
        root = qwen4_exp_backend(ctx.attn_backend)
        backend = root.indexer_backend
        if backend is None:
            raise RuntimeError("QSA requires an indexer backend")
        verify_bs = ctx.bs - ctx.num_extends
        is_target_verify = (
            (ctx.forward_mode.is_decode() or ctx.forward_mode.is_mixed())
            and verify_bs > 0
            and backend.spec_num_tokens > 1
            and not backend.is_draft
        )
        is_draft = backend.is_draft
        is_draft_first_step = is_draft and ctx.draft_narrowing is not None
        is_draft_decode_step = (
            is_draft and ctx.draft_narrowing is None and ctx.forward_mode.is_decode()
        )
        draft_scratch = None
        if is_draft_decode_step and token_k.shape[0] != ctx.bs:
            raise RuntimeError("QSA draft decode requires one row per request")
        if is_draft_first_step or is_draft_decode_step:
            draft_scratch = self.draft_scratch(ctx.bs, token_k.dtype, token_k.device)
        layout = qsa_forward_layout(
            ctx,
            num_rows,
            compressed_token_page_size=self.compressed_token_page_size,
            recent_page_size=self.recent_page_size,
            compress_ratio=self.compress_ratio,
            reset_draft_tags=(
                draft_scratch[2] if is_draft_first_step and draft_scratch else None
            ),
        )
        logical = layout.logical_positions
        requests = layout.request_indices
        qsa_locs = layout.qsa_locs
        recent_locs = layout.recent_locs
        complete_blocks = layout.complete_blocks
        write_mask = None
        if is_draft_first_step:
            # Layout uses the target's verify window. The draft then publishes
            # its accepted frontier for the write mask and the live attention.
            ctx.draft_narrowing.publish_accepted_prefix()
            write_mask = self._draft_accepted_write_mask(
                ctx,
                layout.seq_lens,
                logical,
                requests,
                recent_locs,
            )
        shared_topk = None
        if self.share_topk_for_mtp_iteration:
            shared_topk = ctx.attn_backend.sparse_topk.decode
            if shared_topk is not None and shared_topk.shape[0] < num_rows:
                raise RuntimeError(
                    "QSA MTP top-k reuse requires target-aligned step-0 indices"
                )
        verify_scratch = None
        if is_target_verify:
            verify_tokens = verify_bs * backend.spec_num_tokens
            if verify_tokens > token_k.shape[0]:
                raise RuntimeError("QSA verify rows exceed the current input")
            verify_scratch = backend.verify_staging_buffers(self.layer_id, verify_bs)
        q = self._write_and_compress(
            token_k,
            positions,
            logical,
            requests,
            qsa_locs,
            recent_locs,
            pool,
            recent_request_limit=ctx.num_extends if is_target_verify else None,
            write_mask=write_mask,
            draft_scratch=draft_scratch if is_draft_decode_step else None,
            stage_draft=is_draft_decode_step,
            # Later MTP iterations reuse step-0 top-k, so their projected Q
            # region is dead; K compression and draft staging still proceed.
            query=None if shared_topk is not None else raw_q,
            stage_verify_buffers=verify_scratch,
        )
        if shared_topk is not None:
            return shared_topk[:num_rows]
        if q is None:
            raise RuntimeError("QSA fused query preparation did not return queries")
        live_page_counts = backend.page_counts_for_topk(
            ctx, num_rows, layout.queries_per_request
        )
        selection = self._select(
            q,
            logical,
            requests,
            layout.qsa_page_table,
            layout.full_page_table,
            compressed,
            full_page_size=layout.full_kernel_page_size,
            complete_blocks=complete_blocks,
            queries_per_request=layout.queries_per_request,
            defer_slots=root.uses_logical_qsa_prefill
            and _can_defer_slots(
                ctx,
                q,
                is_draft=backend.is_draft,
                share_topk=self.share_topk_for_mtp_iteration,
            ),
            live_page_counts=live_page_counts,
            backend=backend,
        )
        ctx.attn_backend.sparse_topk.qsa_selection = selection
        selected_slots = selection.selected_slots
        if self.share_topk_for_mtp_iteration:
            ctx.attn_backend.sparse_topk.decode = selected_slots
        return selected_slots


__all__ = ["QSAIndexer"]
