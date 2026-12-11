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

"""QSA paged attention leaf: cache writes and sparse kernel dispatch."""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.qsa import (
    QSASparseMetadata,
    QSAWorkspace,
    qsa_sparse_attention,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry

from tokenspeed.runtime.execution.breakable_cuda_graph import (
    current_valid_rows,
    slice_to_real_tokens,
)
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
    QSABf16PrefillScratch,
    QSABf16ScratchPlan,
    QSAExtendLengths,
    extend_lengths,
)
from tokenspeed.runtime.layers.attention.qsa.metadata import (
    QSADraftRows,
    QSALayout,
    QSASelection,
    decode_query_lengths,
)
from tokenspeed.runtime.layers.attention.qsa.slot_expansion import (
    DeferredQSASlots,
    physical_slots,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.tensor import select_rows

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention


class QSAAttnBackend(MHAAttnBackend):
    """Sparse MHA leaf over the ordinary router's resolved pages and slots.

    MHA supplies the unified metadata path. The indexer owns cross-group
    indexing; the root backend's side state owns verify commits outside this leaf.
    """

    # Its sparse decode does not take the call sites that read
    # --enable-draft-forward-batch-invariant; only the dense fallback does.
    supports_draft_forward_batch_invariance: bool = False
    _fp8_query: bool = False

    @classmethod
    def resolve_kernel_page_size(
        cls, config: AttnConfig, block_granularity: int
    ) -> int:
        """The block's own grain, which the QSA recipe plans its pages and
        scratch at, not the gfx950 MHA decode page."""
        return super(MHAAttnBackend, cls).resolve_kernel_page_size(
            config, block_granularity
        )

    def __init__(
        self, config: AttnConfig, spec: MHAConfig, *, kernel_page_size: int
    ) -> None:
        super().__init__(
            config,
            dataclasses.replace(spec, backend_name="mha"),
            kernel_page_size=kernel_page_size,
        )
        self._metadata_capacity_rows = 0
        self._qsa_workspace = QSAWorkspace()
        self._fp8_query = (
            envs.TOKENSPEED_QWEN4_EXP_QSA_FP8_QUERY.get() and not self.is_draft
        )
        if self._fp8_query:
            if self.dtype is not torch.bfloat16:
                raise ValueError("QSA FP8 queries require BF16 activations")
            if self.kv_cache_dtype is not torch.float8_e4m3fn or self.is_mxfp8:
                raise ValueError("QSA FP8 queries require E4M3 FP8 KV cache")
            # Init-time capability probe so unsupported GPUs fail at startup,
            # not at the first sparse attention dispatch.
            primts = KernelRegistry.get().get_by_name(
                "flashinfer_prims_qsa_sparse_attention"
            )
            if primts is None or not primts.capability.satisfied_by(current_platform()):
                raise ValueError("QSA FP8 queries require PrimTS on SM100 or SM103")
        # The target's BF16 copy of large FP8 prefill calls, allocated from
        # the plan the cache recipe reserved (preallocate_bf16_scratch).
        self._bf16_scratch: QSABf16PrefillScratch | None = None
        # Host lengths of the current forward while the scratch is in use.
        self._extend_lengths: QSAExtendLengths | None = None

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        # Selected slots feed int32 TMA coordinates for full-KV reads.
        cache_pool.validate_int32_read_slots(
            FULL_ATTENTION,
            self.kernel_page_size,
            consumer="QSA sparse",
        )

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        self._qsa_workspace = QSAWorkspace(
            allocation_region=partial(
                cache_pool.arena.memory_saver_adapter.named_region, "workspace"
            )
        )
        self._extend_lengths = None

    def init_cuda_graph_state(self, max_bs: int) -> None:
        super().init_cuda_graph_state(max_bs)
        self._metadata_capacity_rows = max_bs * self.spec_num_tokens

    def preallocate_bf16_scratch(self, plan: QSABf16ScratchPlan) -> int:
        """Allocate the BF16 prefill scratch the cache recipe reserved.

        Every attention-component build hands the same plan to the same leaf,
        which allocates it once.

        Args:
            plan: The recipe's ``qsa_bf16_scratch_plan``.

        Returns:
            The bytes allocated, which the caller checks against the plan.
        """
        if self.is_draft:
            raise RuntimeError("the QSA BF16 prefill scratch serves the target only")
        if self.kv_cache_dtype is not torch.float8_e4m3fn or self.is_mxfp8:
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs an FP8 E4M3 KV cache"
            )
        planned = (plan.page_size, plan.kv_heads, plan.head_dim, plan.q_heads)
        served = (
            self.kernel_page_size,
            self.tp_kv_head_num,
            self.head_dim,
            self.tp_q_head_num,
        )
        if planned != served:
            raise RuntimeError(
                f"QSA BF16 scratch plan (page, KV heads, head dim, query heads) "
                f"{planned} does not match the attention leaf's {served}"
            )
        if self._bf16_scratch is None:
            self._bf16_scratch = QSABf16PrefillScratch(plan, device=self.device)
        elif self._bf16_scratch.plan != plan:
            raise RuntimeError("the QSA BF16 prefill scratch was planned differently")
        return self._bf16_scratch.nbytes

    def init_forward_metadata(
        self,
        bs: int,
        num_extends: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        query_shard: QueryShardPlan | None,
        page_table_cpu: torch.Tensor | None,
        **kwargs,
    ) -> None:
        super().init_forward_metadata(
            bs,
            num_extends,
            seq_lens,
            page_table,
            forward_mode,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_with_prefix=extend_with_prefix,
            query_shard=query_shard,
            page_table_cpu=page_table_cpu,
            **kwargs,
        )
        # The scratch sizes a call from host mirrors, never a device read.
        self._extend_lengths = (
            extend_lengths(
                bs,
                num_extends,
                forward_mode.is_extend(),
                extend_prefix_lens_cpu,
                extend_seq_lens_cpu,
            )
            if self._bf16_scratch is not None
            else None
        )

    @property
    def prefill_reads_host_lengths(self) -> bool:
        """Whether prefill attention sizes work from host request lengths.

        The BF16 prefill scratch copies each call's pages by the host lengths,
        which a captured graph would freeze; without it the sparse kernels
        read every row bound on device.
        """
        return self._bf16_scratch is not None

    def tree_support(self) -> TreeSupport:
        # The sparse layers do not read the tree mask; keep the base blockers
        # instead of the MHA tree cascade.
        return PagedAttentionBackend.tree_support(self)

    def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
        # The sparse kernel reads an FP8 cache at unit scale.
        return False

    def query_dtype(
        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
    ) -> torch.dtype:
        # The sparse kernel reads activation-dtype queries.
        return activation

    def applies_sigmoid_output_gate(self, layer: PagedAttention) -> bool:
        # qsa_sparse_attention gates in the kernel that stores the output, or
        # runs the separate op after where none here can; the BF16 scratch
        # and the dense fallback run it after.
        return True

    def _sparse_attention(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool: CachePool,
        topk_indices: torch.Tensor | DeferredQSASlots,
        ctx: ForwardContext,
        sigmoid_output_gate: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.is_mxfp8:
            raise NotImplementedError(
                "QSA sparse attention does not support MXFP8 KV cache"
            )
        # Only an eager break narrows a padded forward to its live rows. An
        # inline forward attends the fixed rows its indexer selected over.
        inline = ctx.attn_backend.attention_is_capture_ready(layer, ctx.forward_mode)
        num_real = None if inline else current_valid_rows()
        if isinstance(topk_indices, DeferredQSASlots):
            share = ctx.attn_backend.sparse_topk
            if num_real is not None or ctx.draft_narrowing is not None:
                raise RuntimeError(
                    "deferred QSA selection reached a graph or draft row gather"
                )
            if not isinstance(share.qsa_selection, QSASelection) or not isinstance(
                share.qsa_metadata, QSALayout
            ):
                raise RuntimeError(
                    "deferred QSA selection requires current logical metadata"
                )
            topk_indices.check_owner(share.qsa_selection, share.qsa_metadata)
        if num_real is not None:
            q, topk_indices = slice_to_real_tokens(num_real, q, topk_indices)
            if sigmoid_output_gate is not None:
                (sigmoid_output_gate,) = slice_to_real_tokens(
                    num_real, sigmoid_output_gate
                )
        q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        if sigmoid_output_gate is not None:
            sigmoid_output_gate = sigmoid_output_gate.view(
                -1, layer.tp_q_head_num, layer.v_head_dim
            )
        k_cache, v_cache = token_to_kv_pool.get_kv_buffer(layer.layer_id)
        max_seqlen_q = decode_query_lengths(
            ctx,
            q.shape[0],
            force_uniform=ctx.draft_narrowing is not None,
        )
        sparse_metadata = None
        share = ctx.attn_backend.sparse_topk
        selection = share.qsa_selection
        if selection is not None:
            if not isinstance(selection, QSASelection):
                raise RuntimeError("invalid QSA logical selection memo")
            rows = q.shape[0]
            layout = share.qsa_metadata
            if not isinstance(layout, QSALayout):
                raise RuntimeError("QSA selection requires the current row layout")
            selected_blocks = selection.selected_blocks
            request_indices = layout.request_indices
            query_positions = layout.logical_positions
            if ctx.draft_narrowing is not None:
                # Step zero uses the accepted row of each request's verify
                # window for Q and physical slots. Gather its logical metadata
                # from the same row, while seq_lens reflects the accepted prefix.
                gather_ids = ctx.gather_ids
                if gather_ids is None or gather_ids.shape != (rows,):
                    raise RuntimeError("QSA draft requires one gather index per query")
                # The plan reads the current tensors each run. Keep the
                # gathers in the forward's allocator and share the row layout.
                draft_rows = share.qsa_draft_rows
                if draft_rows is None:
                    draft_rows = QSADraftRows(
                        selection,
                        select_rows(selected_blocks, gather_ids),
                        request_indices.index_select(0, gather_ids),
                        query_positions.index_select(0, gather_ids),
                    )
                elif draft_rows.selection is not selection:
                    draft_rows = dataclasses.replace(
                        draft_rows,
                        selection=selection,
                        selected_blocks=select_rows(selected_blocks, gather_ids),
                    )
                share.qsa_draft_rows = draft_rows
                selected_blocks = draft_rows.selected_blocks
                request_indices = draft_rows.request_indices
                query_positions = draft_rows.query_positions
            elif selected_blocks.shape[0] != rows or (
                isinstance(selection.selected_slots, torch.Tensor)
                and selection.selected_slots.shape[0] != rows
            ):
                raise RuntimeError("QSA selection must have one row per query")
            if max_seqlen_q is None:
                metadata = self.forward_extend_metadata
                if metadata is None:
                    raise RuntimeError("QSA ragged queries require extend metadata")
                offsets = tuple(metadata.cu_extend_seq_lens_cpu[: ctx.bs + 1])
                if inline and offsets[-1] < rows:
                    # A padded inline forward. Its kernels read each row's
                    # request and position on device, where padding rows
                    # select no slot. The host offsets only cover the rows:
                    # the last request's span takes the padding rows.
                    offsets = (*offsets[:-1], rows)
                cu_query_lens = metadata.cu_extend_seq_lens[: ctx.bs + 1]
            else:
                offsets = tuple(range(0, rows + 1, max_seqlen_q))
                cu_query_lens = None
            # Graph breaks may copy physical slots into a stable buffer;
            # logical candidates stay in the indexer's per-forward memo.
            sparse_metadata = QSASparseMetadata(
                selected_blocks=selected_blocks[:rows],
                block_table=layout.full_page_table,
                token_to_request=request_indices[:rows],
                query_positions=query_positions[:rows],
                query_start_loc=offsets,
                page_size=layout.full_kernel_page_size,
                block_size=selection.block_size,
                workspace=self._qsa_workspace,
                seq_lens=layout.seq_lens,
                decode_warmup_shape=(
                    self._metadata_capacity_rows // self.spec_num_tokens,
                    self.spec_num_tokens,
                ),
                cu_query_lens=cu_query_lens,
            )
            if (
                self._bf16_scratch is not None
                and max_seqlen_q is None
                and ctx.draft_narrowing is None
            ):
                output = self._bf16_scratch.attention(
                    q,
                    k_cache,
                    v_cache,
                    topk_indices,
                    page_table=layout.full_page_table,
                    seq_lens=layout.seq_lens,
                    lengths=self._extend_lengths,
                    scale=layer.scaling,
                    sparse_metadata=sparse_metadata,
                )
                if output is not None:
                    output = output.reshape(rows, -1)
                    if sigmoid_output_gate is not None:
                        output = sigmoid_mul(output.contiguous(), sigmoid_output_gate)
                    return output
        if k_cache.dtype == torch.uint8:
            # Inline FP4 carries the E4M3 bytes in the payload rows.
            k_scale, v_scale = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
        elif k_cache.dtype == torch.float8_e4m3fn:
            k_scale = v_scale = 1.0
        else:
            k_scale = v_scale = None
        fp8_query = self._fp8_query and sparse_metadata is not None
        if fp8_query:
            q = q.to(torch.float8_e4m3fn)
        output = qsa_sparse_attention(
            q,
            k_cache,
            v_cache,
            physical_slots(topk_indices),
            scale=layer.scaling,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=max(q.shape[0], self._metadata_capacity_rows),
            k_scale=k_scale,
            v_scale=v_scale,
            override=None,
            solution=None,
            sparse_metadata=sparse_metadata,
            output_gate=sigmoid_output_gate,
            q_scale=1.0 if fp8_query else None,
        )
        return output.reshape(q.shape[0], -1)

    @staticmethod
    def _gated(
        output: torch.Tensor, sigmoid_output_gate: torch.Tensor | None
    ) -> torch.Tensor:
        """A dense MHA output times ``sigmoid(gate)``; MHA kernels do not gate.

        MHA attends the live rows of a padded replay, so the gate follows them.
        """
        if sigmoid_output_gate is None:
            return output
        (sigmoid_output_gate,) = slice_to_real_tokens(
            output.shape[0], sigmoid_output_gate
        )
        return sigmoid_mul(output.contiguous(), sigmoid_output_gate)

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        out_cache_loc,
        token_to_kv_pool,
        bs,
        *,
        # Both are required; explicit topk_indices=None selects dense MHA.
        topk_indices: torch.Tensor | DeferredQSASlots | None,
        ctx: ForwardContext,
        sigmoid_output_gate: torch.Tensor | None = None,
        **kwargs,
    ):
        if topk_indices is None:
            self._reject_dense_fp4()
            return self._gated(
                super().forward_decode(
                    q, k, v, layer, out_cache_loc, token_to_kv_pool, bs, **kwargs
                ),
                sigmoid_output_gate,
            )
        return self._sparse_attention(
            q, layer, token_to_kv_pool, topk_indices, ctx, sigmoid_output_gate
        )

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        out_cache_loc,
        token_to_kv_pool,
        bs,
        *,
        # Both are required; explicit topk_indices=None selects dense MHA.
        topk_indices: torch.Tensor | DeferredQSASlots | None,
        ctx: ForwardContext,
        sigmoid_output_gate: torch.Tensor | None = None,
        **kwargs,
    ):
        if topk_indices is None:
            self._reject_dense_fp4()
            return self._gated(
                super().forward_extend(
                    q, k, v, layer, out_cache_loc, token_to_kv_pool, bs, **kwargs
                ),
                sigmoid_output_gate,
            )
        return self._sparse_attention(
            q, layer, token_to_kv_pool, topk_indices, ctx, sigmoid_output_gate
        )

    def _reject_dense_fp4(self) -> None:
        if self.kv_cache_dtype is torch.float4_e2m1fn_x2:
            raise NotImplementedError(
                "FP4 KV cache reads through QSA sparse selection; dense MHA "
                "attention cannot decode it"
            )
