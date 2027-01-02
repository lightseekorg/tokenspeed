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

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.mha import (
    OwnerHeads,
    mha_decode_schedule,
    mha_decode_takes_schedule,
    mha_decode_with_kvcache,
    mha_extend_with_kvcache,
    mha_plan,
    mha_prefill,
)
from tokenspeed_kernel.ops.attention.tree import (
    tree_decode_attention,
    tree_decode_query_dtype,
    tree_window_attention,
)
from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid
from tokenspeed_kernel.ops.metadata import broadcast_block_lengths
from tokenspeed_kernel.ops.quantization import quantize_mxfp8
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import current_platform, pdl_enabled

from tokenspeed.runtime.execution.adaptive_verify_layout import packed_cache_lengths
from tokenspeed.runtime.execution.breakable_cuda_graph import slice_to_real_tokens
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    DecodeKVView,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeCascadeRows,
)
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
    GLUON_MHA_DECODE_PAGE_SIZE,
)
from tokenspeed.runtime.layers.attention.packed_verify import (
    packed_mha_supported,
    packed_verify_layer_supported,
)
from tokenspeed.runtime.utils.env import dflash_batch_invariant

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import (
        PagedAttention,
        RMSNormOutputGate,
    )

from tokenspeed.runtime.layers.attention.registration import (
    MHA_KERNEL_SOLUTIONS as _KERNEL_SOLUTION_BY_BACKEND,
)


def _fp8_scale_kwargs(layer: PagedAttention) -> dict:
    """The per-tensor scales an FP8 cache was written with, for the kernel's read."""
    scales = layer.fp8_kv_scales
    return {} if scales is None else {"fp8_kv_scales": (scales.k, scales.v)}


def _slice_extend_inputs(metadata, *tensors):
    """Remove prefill-graph padding rows before calling an attention kernel.

    The live cu-seqlens describe only real tokens. Some kernels tolerate extra
    zero rows, but others still derive work from the tensor shape. Use the
    pinned CPU mirror (sync-free) so every solution receives the same exact-row
    contract. No-op on normal unpadded forwards.
    """
    return slice_to_real_tokens(metadata.cu_extend_seq_lens_cpu[-1], *tensors)


@dataclass(kw_only=True)
class MHAExtendMetadata:
    # Device-side metadata:
    # - seq_lens: total length after this step
    # - extend_seq_lens: length of new tokens
    #   cu_extend_seq_lens: the cumsum version of extend_seq_lens
    #   cu_seqlens_kv: the cumsum version of seq_lens
    # - extend_prefix_lens: length of the cached prefix tokens
    # seq_lens[i] = extend_prefix_lens[i] + extend_seq_lens[i]
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    cu_extend_seq_lens: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    extend_prefix_lens: torch.Tensor
    extend_seq_lens_cpu: list[int]
    cu_extend_seq_lens_cpu: list[int]
    max_extend_seq_len: int
    # Bound on seq_lens for the cached-prefix kernel, which may size its work
    # (e.g. split counts) from it: the longest request when every length is
    # known on the host, else the context limit.
    max_seqlen_k: int
    # Mixed target queries are cache-backed even when the leading prefills
    # have no prefix; the fresh-prefill path must not discard decode history.
    is_mixed: bool
    num_extends: int
    max_extend_prefix_len: int = 0


@dataclass(kw_only=True)
class MHADecodeMetadata:
    page_table: torch.Tensor
    seq_lens: torch.Tensor


class MHAAttnBackend(PagedAttentionBackend):
    """Standard MHA leaf routed through tokenspeed_kernel attention APIs.

    Full-attention decode calls whose shape takes a split schedule
    (``mha_decode_takes_schedule``, e.g. speculative verify on gfx950) read
    one schedule per forward from ``decode_schedule_buf``. Like the layers'
    shared sparse top-k, the first such layer computes it in place from the
    step's lengths (``mha_decode_schedule``), inside the captured graph
    under replay, and the rest reuse it; each decode metadata build marks it
    stale.
    """

    # Every kernel call site forwards layer.sliding_window_size.
    supports_packed_verify = True
    supports_layer_sliding_window: bool = True
    # Set from the resolved kernel solution in __init__: a token sink reaches
    # only the Triton decode leaf, so a backend pinned to another solution
    # cannot serve one and says so before a layer declares a sink.
    supports_layer_window_sink: bool = False
    # ``batch_invariant`` below reaches every decode call site. Set from the
    # resolved kernel solution in __init__: only the Triton decode leaf declares
    # ``batch_invariant``, so a backend pinned to another solution would fail
    # kernel selection at its first decode. A subclass declaring False stays so.
    supports_draft_forward_batch_invariance: bool = True

    @classmethod
    def resolve_kernel_page_size(
        cls, config: AttnConfig, block_granularity: int
    ) -> int:
        """On gfx950, view a block of whole 64-token pages as those pages.

        The Gluon decode there reads only 64-token pages. A coarser block
        (128 under a hybrid GDN model's prefix granularity) would leave its
        decode on the Triton split kernel, whose fixed split count lets the
        longest request of a ragged batch set the step time.
        """
        if (
            config.kernel_page_size is None
            and current_platform().is_cdna4
            and block_granularity % GLUON_MHA_DECODE_PAGE_SIZE == 0
        ):
            return GLUON_MHA_DECODE_PAGE_SIZE
        return super().resolve_kernel_page_size(config, block_granularity)

    def __init__(self, config: AttnConfig, spec: MHAConfig, *, kernel_page_size: int):
        super().__init__(config, spec, kernel_page_size=kernel_page_size)
        # Target attention and other draft algorithms keep their own decode policy.
        self.batch_invariant = self.is_draft and dflash_batch_invariant()
        # Map the selected backend to the corresponding kernel solution string.
        backend_name = spec.backend_name or "mha"
        self.kernel_solution = _KERNEL_SOLUTION_BY_BACKEND[backend_name]
        # Initially admit the SM90 prewritten-cache varlen solutions.
        self.supports_packed_verify = packed_mha_supported(
            is_hopper=current_platform().is_hopper,
            is_draft=config.is_draft,
            kernel_solution=self.kernel_solution,
            kv_cache_dtype=config.kv_cache_dtype,
            is_mxfp8=config.kv_cache_mxfp8,
            scaled_fp8=config.kv_cache_quant_method != "none",
        )
        # Only Triton serves window sinks and invariant decode. An unpinned
        # solution can select it. Keep any stricter subclass capability.
        can_select_triton = self.kernel_solution in (None, "triton")
        self.supports_layer_window_sink = can_select_triton
        self.supports_draft_forward_batch_invariance = (
            self.supports_draft_forward_batch_invariance and can_select_triton
        )

        self.skip_softmax_threshold = spec.skip_softmax_threshold

        self.tp_q_head_num = max(spec.num_attention_heads // spec.attn_tp_size, 1)
        self.tp_kv_head_num = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        self.qkv_dtype = config.dtype
        self.kv_cache_dtype = config.kv_cache_dtype
        self.is_mxfp8 = bool(config.kv_cache_mxfp8)
        # mxfp8 shares the fp8 storage dtype but uses block scales; keep it off
        # the per-tensor casts
        self.is_fp8 = (
            self.kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and not self.is_mxfp8
        )
        self.plan = partial(
            mha_plan,
            dtype=(
                torch.float8_e4m3fn
                if self.is_mxfp8
                else (self.kv_cache_dtype if self.is_fp8 else self.qkv_dtype)
            ),
            head_dim=self.head_dim,
            return_lse=False,
            solution=self.kernel_solution,
        )
        # DFLASH draft: the whole block in one decode forward. A non-causal
        # block keeps one decode metadata entry per block position, all at the
        # block-end seq_len (block_decode_expansion). A causal block keeps one
        # entry per request and decodes its positions as packed causal query
        # rows, as a verify does, so each request's keys are read once.
        self.draft_block_decode = bool(config.draft_block_decode)
        self.draft_block_causal = bool(config.draft_block_causal)
        # The block_draft kernel trait selects non-causal block attention; a
        # causal block's packed rows decode as a verify does.
        self.noncausal_block_draft = (
            self.draft_block_decode and not self.draft_block_causal
        )

        # Query dtype of the one-pass tree decode per (head dim, sliding), or
        # None where none serves this cache (see _tree_decode_query_dtype).
        self._tree_query_dtypes: dict[tuple[int, bool], torch.dtype | None] = {}

        self.forward_decode_metadata: MHADecodeMetadata | None = None
        self.forward_extend_metadata: MHAExtendMetadata | None = None
        # The per-forward split schedule (see the class docstring), whether
        # this forward's first schedule-reading layer has yet to compute it,
        # and which (layer, query rows per request) calls read it.
        self.decode_schedule_buf: torch.Tensor | None = None
        self._packed_seq_lens_buf: torch.Tensor | None = None
        self._block_end_lens: torch.Tensor | None = None
        self._schedule_stale = True
        self._layer_reads_schedule: dict[tuple[int, int], bool] = {}

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        self.forward_decode_metadata = None
        self.forward_extend_metadata = None
        self.decode_schedule_buf = None
        self._packed_seq_lens_buf = None
        self._block_end_lens = None

    def init_cuda_graph_state(self, max_bs: int) -> None:
        super().init_cuda_graph_state(max_bs)
        self._block_end_lens = (
            self.seq_lens_buf.new_full((max_bs,), self.spec_num_tokens)
            if self.block_decode_expansion > 1
            else None
        )
        self._packed_seq_lens_buf = None
        # One header row and one row per request (mha_decode_schedule).
        self.decode_schedule_buf = torch.zeros(
            (self.seq_lens_buf.shape[0] + 1, 2), dtype=torch.int32, device=self.device
        )

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        # Decode metadata exists only in decode rounds.
        return forward_mode.is_decode()

    def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
        # Both reads hand them to the kernel (_fp8_scale_kwargs).
        return True

    def can_prepare_cached_extend(self, layer: PagedAttention) -> bool:
        # Only the dense cached-prefix arm consumes no live K/V rows.
        metadata = self.forward_extend_metadata
        return (
            type(self) is MHAAttnBackend
            and metadata is not None
            and not metadata.is_mixed
            and (metadata.max_extend_prefix_len > 0 or is_warming_up())
        )

    def decode_kv_view(
        self, layer: PagedAttention, token_to_kv_pool
    ) -> DecodeKVView | None:
        # A sliding window reads the cache through the page table alone; full
        # layers' verify decode takes a split schedule, and scaled caches more.
        # A bound draft tree attends through its mask (forward_decode's tree
        # cascade), which the view does not carry.
        metadata = self.forward_decode_metadata
        if (
            metadata is None
            or not self.is_fp8
            or layer.fp8_kv_scales is not None
            or layer.sliding_window_size < 0
            or self.draft_block_decode
            or self.tree_verify is not None
            or self.tree_lane_step_active
        ):
            return None
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        return DecodeKVView(
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            seq_lens=metadata.seq_lens,
            max_seqlen_k=self.max_context_len,
        )

    def query_dtype(
        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
    ) -> torch.dtype:
        # Decode reads an FP8 cache with FP8 queries. A fresh prefill attends
        # the activation-dtype K/V rows instead, so extend converts its own.
        # A bound draft tree reads it with the query its tree decode takes
        # (see _tree_cascade).
        if not self.is_fp8 or not forward_mode.is_decode():
            return activation
        if self.tree_verify is not None or self.tree_lane_step_active:
            return (
                self._tree_decode_query_dtype(
                    layer.qk_head_dim, layer.sliding_window_size >= 0
                )
                or activation
            )
        return self.kv_cache_dtype

    def _tree_decode_query_dtype(
        self, head_dim: int, sliding: bool
    ) -> torch.dtype | None:
        """The query dtype of the one-pass tree decode (tree_decode_attention)
        over this cache, or None where none serves it: an MXFP8 cache, a
        pinned kernel solution without one, or another platform."""
        key = (head_dim, sliding)
        if key not in self._tree_query_dtypes:
            self._tree_query_dtypes[key] = (
                None
                if self.is_mxfp8
                else tree_decode_query_dtype(
                    kv_cache_dtype=self.kv_cache_dtype,
                    activation_dtype=self.qkv_dtype,
                    head_dim=head_dim,
                    page_size=self.kernel_page_size,
                    sliding_window=sliding,
                    solution=self.kernel_solution,
                )
            )
        return self._tree_query_dtypes[key]

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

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
        reject_query_shard(query_shard, "MHAAttnBackend")
        del page_table_cpu
        if not forward_mode.is_extend_or_mixed():
            raise RuntimeError(
                "MHA decode metadata goes through refresh_decode_metadata; "
                f"init_forward_metadata only serves extend/mixed ({forward_mode})"
            )
        is_mixed = forward_mode.is_mixed()
        if is_mixed and self.is_draft and not self.draft_block_decode:
            raise RuntimeError("MHA mixed draft metadata requires block decoding")
        # Block drafters share the target's mixed metadata initialization.
        # Before their model forward, they refresh decode metadata and publish
        # a uniform block window starting at each request's accepted prefix.
        # This does not enable a mixed forward for ordinary token drafters.
        if is_mixed and not 0 < num_extends < bs:
            raise ValueError(
                "MHA mixed metadata requires both prefill and decode requests"
            )

        seq_lens = seq_lens[:bs]
        prefill_prefix_lens = extend_prefix_lens[:num_extends]
        query_lens_cpu = [int(x) for x in extend_seq_lens_cpu[:num_extends].tolist()]
        if is_mixed:
            # The runner supplies extend lengths only for the leading prefill
            # requests. Decode/verify queries follow them in request order and
            # attend a causal suffix of each request's already-written cache.
            query_lens = seq_lens.new_full((bs,), self.spec_num_tokens)
            query_lens[:num_extends] = extend_seq_lens[:num_extends]
            query_lens_cpu.extend([self.spec_num_tokens] * (bs - num_extends))
            prefix_lens = seq_lens - query_lens
        else:
            query_lens = extend_seq_lens[:bs]
            prefix_lens = prefill_prefix_lens
        cu_extend_seq_lens = torch.nn.functional.pad(
            torch.cumsum(query_lens, dim=0, dtype=torch.int32),
            (1, 0),
        )
        cu_extend_seq_lens_cpu = [0]
        for length in query_lens_cpu:
            cu_extend_seq_lens_cpu.append(cu_extend_seq_lens_cpu[-1] + length)
        cu_seqlens_kv = torch.nn.functional.pad(
            torch.cumsum(seq_lens, dim=0, dtype=torch.int32),
            (1, 0),
        )
        # Mixed batches keep the context limit: their decode lengths live only
        # on the device.
        max_seqlen_k = self.max_context_len
        if not is_mixed:
            max_seqlen_k = int(
                (
                    extend_prefix_lens_cpu[:num_extends]
                    + extend_seq_lens_cpu[:num_extends]
                )
                .max()
                .item()
            )
        self.forward_extend_metadata = MHAExtendMetadata(
            page_table=page_table[:bs],
            seq_lens=seq_lens,
            extend_seq_lens=query_lens,
            cu_extend_seq_lens=cu_extend_seq_lens,
            cu_seqlens_kv=cu_seqlens_kv,
            extend_prefix_lens=prefix_lens,
            extend_seq_lens_cpu=query_lens_cpu,
            cu_extend_seq_lens_cpu=cu_extend_seq_lens_cpu,
            max_extend_seq_len=max(query_lens_cpu),
            max_seqlen_k=max_seqlen_k,
            is_mixed=is_mixed,
            num_extends=num_extends,
            # Only prefills have a host prefix mirror. Mixed batches always
            # use cached attention, without reading decode lengths back to CPU.
            max_extend_prefix_len=int(
                extend_prefix_lens_cpu[:num_extends].max().item()
            ),
        )

    def _decode_views(self, bs: int) -> MHADecodeMetadata:
        """Per-bs decode metadata views over the persistent buffers: one
        builder for capture and refresh, cached per bs — pointer-stable."""
        metadata = self._decode_views_by_bs.get(bs)
        if metadata is None:
            expanded_bs = bs * self.block_decode_expansion
            metadata = MHADecodeMetadata(
                page_table=self.page_table_buf[:expanded_bs],
                seq_lens=self.seq_lens_buf[:expanded_bs],
            )
            self._decode_views_by_bs[bs] = metadata
        return metadata

    @property
    def block_decode_expansion(self) -> int:
        if self.draft_block_causal:
            return 1
        return super().block_decode_expansion

    def fused_block_length_buffers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Use the same two destinations as fill_block_decode_seq_lens."""
        return self.decode_seq_lens_buffer, self._block_end_lens

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        """Publish both the request lengths and the per-position MHA lengths."""
        if self._block_end_lens is None:
            super().fill_block_decode_seq_lens(bs, block_seq_lens)
            return
        expansion = self.block_decode_expansion
        broadcast_block_lengths(
            block_seq_lens[:bs].contiguous(),
            self.spec_num_tokens,
            self.max_context_len,
            causal=False,
            rows_out=self._block_end_lens[:bs],
            entries_out=self.decode_seq_lens_buffer[: bs * expansion].view(
                bs, expansion
            ),
        )

    def block_request_lengths(self, bs: int) -> torch.Tensor:
        """Return contiguous block-end lengths, one per request in this forward."""
        if self._block_end_lens is None:
            return self.decode_seq_lens_buffer[:bs]
        return self._block_end_lens[:bs]

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        num_extends: int = 0,
        for_graph_replay: bool = False,
        verify_layout=None,
        decode_query_indptr=None,
    ) -> None:
        del num_extends, verify_layout, decode_query_indptr
        if self.block_decode_active:
            # DFLASH draft: replicate each request's page table to its
            # block_decode_expansion entries. Under replay the block-end
            # seq_lens are re-derived inside the captured graph
            # (fill_block_decode_seq_lens); eager has no in-graph writer, and
            # the capture seeding needs the same safe baseline.
            expansion = self.block_decode_expansion
            self.page_table_buf[: bs * expansion].view(
                bs, expansion, self.max_num_pages
            ).copy_(page_table[:bs, None, :])
            if not for_graph_replay or actual_bs == 0:
                self.fill_block_decode_seq_lens(bs, seq_lens)
        else:
            # Clamp short requests (padded requests replay at seq_len 1) to
            # the verify floor: verify derives per-token lengths as
            # seq - N + t + 1, which must stay positive. Plain decode and
            # drafts have floor 1 (identity).
            torch.clamp_min(
                seq_lens[:bs], self.verify_floor, out=self.seq_lens_buf[:bs]
            )
            self._refresh_tree_prefix(bs, self.seq_lens_buf)
            self.page_table_buf[:bs].copy_(page_table[:bs])
        self.forward_decode_metadata = self._decode_views(bs)
        self._schedule_stale = True

    def init_forward_metadata_capture_cuda_graph(
        self, bs, seq_lens, page_table, *, verify_layout=None, **kwargs
    ):
        # Capture metadata runs in the named attention_state memory region.
        # Allocate once at the full decode capacity, only for a real packed graph.
        if verify_layout is not None and self._packed_seq_lens_buf is None:
            self._packed_seq_lens_buf = torch.empty_like(self.seq_lens_buf)
        self.refresh_decode_metadata(
            bs,
            0,
            seq_lens,
            page_table,
            for_graph_replay=True,
            verify_layout=verify_layout,
            **kwargs,
        )

    def decode_buffer_targets(
        self, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.seq_lens_buf is None or self.page_table_buf is None:
            return None
        entries = bs * self.decode_buffer_repeat
        return self.seq_lens_buf[:entries], self.page_table_buf[:entries]

    @property
    def decode_buffer_repeat(self) -> int:
        return self.block_decode_expansion

    @property
    def decode_seq_lens_floor(self) -> int:
        return self.spec_num_tokens if self.block_decode_active else self.verify_floor

    def publish_decode_metadata(
        self, bs: int, seq_lens: torch.Tensor, *, num_extends: int
    ) -> None:
        del seq_lens, num_extends
        # The router filled seq_lens_buf (floored) through decode_buffer_targets.
        if not self.block_decode_active:
            self._refresh_tree_prefix(bs, self.seq_lens_buf)
        self.forward_decode_metadata = self._decode_views(bs)
        self._schedule_stale = True

    def _decode_schedule(
        self,
        layer: PagedAttention,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_q: int,
        sinks: torch.Tensor | None,
        scale_kwargs: dict,
    ) -> torch.Tensor | None:
        """The split schedule this layer's decode call reads, or None for
        the kernel's default split. Only the target's full-attention layers
        of the leaf's own shape read it; drafts keep the default, as their
        in-round length updates rebuild no metadata."""
        if self.is_draft or layer.sliding_window_size >= 0:
            return None
        key = (layer.layer_id, max_seqlen_q)
        reads = self._layer_reads_schedule.get(key)
        if reads is None:
            reads = (
                q.shape[1] == self.tp_q_head_num
                and k_cache.shape[2] == self.tp_kv_head_num
                and max_seqlen_q == self.verify_floor
                and mha_decode_takes_schedule(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    max_seqlen_q=max_seqlen_q,
                    logit_cap=layer.logit_cap,
                    sinks=sinks,
                    block_draft=self.noncausal_block_draft,
                    solution=self.kernel_solution,
                    **scale_kwargs,
                )
            )
            self._layer_reads_schedule[key] = reads
        if not reads:
            return None
        if self._schedule_stale:
            computed = mha_decode_schedule(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=cache_seqlens,
                max_seqlen_q=max_seqlen_q,
                logit_cap=layer.logit_cap,
                sinks=sinks,
                out=self.decode_schedule_buf,
                block_draft=self.noncausal_block_draft,
                solution=self.kernel_solution,
                **scale_kwargs,
            )
            if computed is None:
                # No schedule kernel serves these calls. Its selection can
                # differ from the decode kernel's, for example under an
                # override. These calls keep the default split rather than
                # read an unset schedule.
                self._layer_reads_schedule[key] = False
                return None
            self._schedule_stale = False
        return self.decode_schedule_buf

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def gates_decode_output(self, layer: PagedAttention) -> bool:
        # mha_decode_with_kvcache gates in the kernel that stores the output,
        # or runs the separate op after where none here can.
        return True

    def _forward_packed_decode(
        self, q, layer, token_to_kv_pool, metadata, layout, output_gate, sinks
    ):
        if not self.supports_packed_verify or not packed_verify_layer_supported(
            fp8_kv_scales=layer.fp8_kv_scales,
            sliding_window_sink=layer.sliding_window_sink,
        ):
            raise ValueError(
                "packed MHA does not support this cache format or window sink"
            )
        indptr = layout.query_start_loc
        bs = indptr.numel() - 1
        lengths = self._packed_seq_lens_buf[:bs]
        packed_cache_lengths(
            metadata.seq_lens[:bs], indptr, layout.candidate_width, out=lengths
        )
        scale_kwargs = {}
        if self.is_mxfp8:
            q, q_sf = self._quantize_mxfp8_tokens(q)
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(q_scale=q_sf, k_scale=k_sf, v_scale=v_sf)
        elif self.is_fp8:
            q = q.to(self.kv_cache_dtype)
            scale_kwargs = _fp8_scale_kwargs(layer)
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        # The cache already contains the projected suffix; no k_new/v_new.
        cu_q = indptr.to(torch.int32)
        cu_kv = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        output = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table[:bs],
            cache_seqlens=lengths,
            max_seqlen_q=layout.candidate_width,
            max_seqlen_k=self.max_context_len,
            is_causal=True,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            sinks=sinks,
            solution=self.kernel_solution,
            **scale_kwargs,
        )
        output.masked_fill_(~layout.live_rows[:, None, None], 0)
        if output_gate is not None:
            return weightless_rmsnorm_gated_sigmoid(
                output.contiguous(),
                output_gate.gate,
                layer.tp_q_head_num,
                layer.v_head_dim,
                output_gate.eps,
                pdl_enabled(),
            )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        *,
        rmsnorm_output_gate: RMSNormOutputGate | None = None,
        **kwargs,
    ) -> torch.Tensor:
        assert layer.qk_head_dim == layer.v_head_dim

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        metadata = self.forward_decode_metadata
        layout = kwargs.get("verify_layout")
        if layout is not None:
            return self._forward_packed_decode(
                q,
                layer,
                token_to_kv_pool,
                metadata,
                layout,
                rmsnorm_output_gate,
                kwargs.get("sinks"),
            )
        max_seqlen_q = q.shape[0] // metadata.seq_lens.shape[0]

        tree = self._tree_lane_rows(bs) or self._tree_verify_rows(
            bs, max_seqlen_q, metadata.page_table, metadata.seq_lens
        )
        if tree is not None:
            output = self._tree_cascade(
                q, layer, token_to_kv_pool, tree, sinks=kwargs.get("sinks")
            )
            if rmsnorm_output_gate is None:
                return output
            return weightless_rmsnorm_gated_sigmoid(
                output.contiguous(),
                rmsnorm_output_gate.gate,
                layer.tp_q_head_num,
                layer.v_head_dim,
                rmsnorm_output_gate.eps,
                pdl_enabled(),
            )

        # A tree verify of the root alone decodes it over the committed prefix,
        # where that is exact (_tree_verify_rows refused it elsewhere).
        root_seq_lens = self._tree_root_seq_lens(bs, max_seqlen_q)
        scale_kwargs = {}
        if self.is_mxfp8:
            q, q_sf = self._quantize_mxfp8_tokens(q)
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(q_scale=q_sf, k_scale=k_sf, v_scale=v_sf)
        elif self.is_fp8:
            # A no-op on the prologue's decode query (see query_dtype).
            q = q.to(self.kv_cache_dtype)
            scale_kwargs = _fp8_scale_kwargs(layer)

        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        sinks = kwargs.get("sinks")
        cache_seqlens = metadata.seq_lens if root_seq_lens is None else root_seq_lens
        schedule = self._decode_schedule(
            layer,
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            max_seqlen_q,
            sinks,
            scale_kwargs,
        )
        output = mha_decode_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=cache_seqlens,
            window_left=layer.sliding_window_size,
            window_sink=layer.sliding_window_sink,
            logit_cap=layer.logit_cap,
            sinks=sinks,
            # The root's row of a wider verify takes the cascade's scale.
            softmax_scale=None if root_seq_lens is None else layer.scaling,
            max_seqlen_k=self.max_context_len,
            max_seqlen_q=max_seqlen_q,
            schedule=schedule,
            block_draft=self.noncausal_block_draft,
            output_gate=(
                None if rmsnorm_output_gate is None else rmsnorm_output_gate.gate
            ),
            output_gate_eps=(
                None if rmsnorm_output_gate is None else rmsnorm_output_gate.eps
            ),
            # A draft block's positions share their request's page-table row
            # and length (refresh_decode_metadata): one key read per block.
            uniform_row_groups=self.block_decode_expansion,
            solution=self.kernel_solution,
            batch_invariant=self.batch_invariant,
            **scale_kwargs,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def root_verify_decode_supported(self) -> bool:
        """``forward_decode`` decodes a one-row verify's root over
        ``_tree_root_seq_lens``, on a model-dtype cache only: over an FP8
        cache that decode would quantize the query, which the tree decode
        keeps in the model dtype (``query_dtype``)."""
        return self.kv_cache_dtype == self.qkv_dtype

    def packed_tree_verify_supported(self) -> bool:
        """The verify cascade reads each request's leading rows' mask words
        request-major (``_tree_cascade``)."""
        return True

    def tree_support(self) -> TreeSupport:
        # The Triton cascade reads model-dtype K/V; the one-pass tree decode
        # (gfx950 Gluon) also reads a unit-scale FP8 E4M3 cache.
        if self.kv_cache_dtype == self.qkv_dtype or (
            self.kv_cache_dtype == torch.float8_e4m3fn
            and all(
                self._tree_decode_query_dtype(self.head_dim, sliding) is not None
                for sliding in (False, True)
            )
        ):
            return TreeSupport(verify_blocker=None, draft_blocker=None)
        name = type(self).__name__
        kv = (
            f"kv_cache_dtype {self.kv_cache_dtype}{' (MXFP8)' if self.is_mxfp8 else ''}"
        )
        return TreeSupport(
            verify_blocker=f"{name} reads the verify window K/V in the model dtype, "
            f"or unit-scale FP8 E4M3 through a tree decode kernel; {kv} is not "
            "supported here",
            draft_blocker=f"{name} reads the lane window K/V in the model dtype, "
            f"or unit-scale FP8 E4M3 through a tree decode kernel; {kv} is not "
            "supported here",
        )

    def _tree_cascade(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        tree: TreeCascadeRows,
        *,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        """Draft-tree attention (verify nodes or drafting lanes).

        Where a tree decode kernel serves this cache (gfx950 Gluon), one pass
        over each request's keys: every row sees the committed prefix and its
        tree-mask bits of the window (``tree_decode_attention``). It reads an
        FP8 E4M3 cache under the query dtype query_dtype returned for it.

        Otherwise a causal ``rows``-token pass over the committed prefix with
        its log-sum-exp, then the tree window and the prefix tail merged into
        it (``tree_window_attention``); the trtllm leaf's cascade with a
        portable prefix half.

        A sliding-window draft layer sees the window frozen at the round's
        prefix end: each lane decodes the prefix alone (its query placed at the
        prefix's last key), so no prefix tail remains for the window kernel.
        """
        causal_prefix = layer.sliding_window_size < 0
        # Only lane rows (their own tables) decode a sliding window.
        if sinks is not None or (not causal_prefix and tree.row_page_table is None):
            raise NotImplementedError(
                "draft trees have no sliding-window or attention-sink path yet"
            )
        if layer.logit_cap:
            raise NotImplementedError("draft trees have no logit-cap path yet")
        if layer.fp8_kv_scales is not None:
            raise NotImplementedError(
                "draft trees read a unit-scale FP8 cache only; per-tensor "
                "scales have no tree path yet"
            )
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        q_dtype = self._tree_decode_query_dtype(layer.qk_head_dim, not causal_prefix)
        if q_dtype is not None:
            out = tree_decode_attention(
                # A no-op on the prologue's query (see query_dtype).
                q.to(q_dtype),
                k_cache,
                v_cache,
                tree.page_table,
                tree.seq_lens,
                tree.mask,
                rows_per_req=tree.rows,
                window=tree.window,
                max_seqlen_k=self.max_context_len,
                window_left=layer.sliding_window_size,
                sm_scale=layer.scaling,
                solution=self.kernel_solution,
            )
            return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if causal_prefix:
            # Pinned to Triton, bypassing selection: its causal mask keeps row r
            # at key P - R + r even when the prefix P is shorter than the R rows
            # (the partial then covers fewer keys, or none), which the window
            # kernel's merge assumes. Its decode folds a request's rows into one
            # pass over the prefix, which every row shares.
            prefix_out, prefix_lse = mha_decode_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=tree.page_table,
                cache_seqlens=tree.prefix_lens,
                max_seqlen_k=self.max_context_len,
                max_seqlen_q=tree.rows,
                window_left=-1,
                logit_cap=0.0,
                sinks=None,
                return_lse=True,
                softmax_scale=layer.scaling,
                solution="triton",
                block_draft=False,
                batch_invariant=self.batch_invariant,
            )
        else:
            prefix_out, prefix_lse = self._lane_prefix_decode(
                q, layer, k_cache, v_cache, tree
            )
        dim = layer.qk_head_dim
        out = tree_window_attention(
            q,
            k_cache.view(-1, layer.tp_k_head_num, dim),
            v_cache.view(-1, layer.tp_v_head_num, dim),
            tree.page_table,
            tree.seq_lens,
            tree.mask,
            prefix_out,
            # The window kernel merges in base 2.
            prefix_lse * 1.4426950408889634,
            rows_per_req=tree.rows,
            window=tree.window,
            causal_prefix=causal_prefix,
            page_size=self.kernel_page_size,
            sm_scale=layer.scaling,
        )
        return out.view(-1, layer.tp_q_head_num * dim)

    def _lane_prefix_decode(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        tree: TreeCascadeRows,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The drafting lanes' sliding-window prefix partial. Every lane of a
        request queries the same keys (the window ending at the request's
        prefix end), so the lanes ride as extra query heads of one decode per
        request: head ``h * rows + r`` is lane ``r``'s head ``h``, a grouped
        query of KV head ``h``, and each request's keys are read once instead
        of once per lane."""
        rows = tree.rows
        num_reqs = q.shape[0] // rows
        heads, dim = q.shape[1], q.shape[2]
        folded = q.view(num_reqs, rows, heads, dim).transpose(1, 2)
        # Pinned to Triton, bypassing selection: its folded decode returns the
        # log-sum-exp the window kernel merges with, and one program per KV
        # head and key split serves every lane's grouped heads.
        out, lse = mha_decode_with_kvcache(
            q=folded.reshape(num_reqs, heads * rows, dim),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=tree.page_table,
            cache_seqlens=tree.prefix_lens,
            max_seqlen_k=self.max_context_len,
            max_seqlen_q=1,
            window_left=layer.sliding_window_size,
            return_lse=True,
            softmax_scale=layer.scaling,
            solution="triton",
            block_draft=False,
            batch_invariant=self.batch_invariant,
        )
        out = out.view(num_reqs, heads, rows, -1).transpose(1, 2)
        lse = lse.view(num_reqs, heads, rows).transpose(1, 2)
        return out.reshape(q.shape[0], heads, -1), lse.reshape(q.shape[0], heads)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        assert layer.qk_head_dim == layer.v_head_dim
        if k is None or v is None:
            assert k is None and v is None and self.can_prepare_cached_extend(layer)
            assert self.forward_extend_metadata.max_extend_prefix_len > 0
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        metadata = self.forward_extend_metadata
        sinks = kwargs.get("sinks")
        plan = self.plan(
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            sinks=sinks,
        )
        extend_mode = plan.get("extend_mode", "prewrite")
        if (
            metadata.is_mixed
            and plan.get("mixed_decode", False)
            and self.spec_num_tokens == 1
        ):
            return self._forward_mixed(q, layer, token_to_kv_pool, metadata, sinks)
        if (
            not metadata.is_mixed
            and metadata.max_extend_prefix_len == 0
            and extend_mode == "postwrite"
        ):
            if is_warming_up():
                # Startup warms kernels with a fresh prefill, which skips the
                # cached-prefix kernel a later prefix-cache hit runs. Run that
                # too, on the same rows, so it compiles its variants now; its
                # output is not used.
                self._forward_extend(
                    q,
                    layer,
                    token_to_kv_pool,
                    metadata,
                    sinks,
                    owner_heads=kwargs.get("owner_heads"),
                )
            k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
            v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
            return self._forward_prefill(q, k, v, layer, metadata, sinks)
        return self._forward_extend(
            q,
            layer,
            token_to_kv_pool,
            metadata,
            sinks,
            owner_heads=None if metadata.is_mixed else kwargs.get("owner_heads"),
        )

    def _forward_mixed(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prefill attention for the leading extends, decode attention for the
        trailing single-token rows."""
        n = metadata.num_extends
        (q,) = _slice_extend_inputs(metadata, q)
        prefill_tokens = metadata.cu_extend_seq_lens_cpu[n]
        prefill_metadata = replace(
            metadata,
            page_table=metadata.page_table[:n],
            seq_lens=metadata.seq_lens[:n],
            extend_seq_lens=metadata.extend_seq_lens[:n],
            cu_extend_seq_lens=metadata.cu_extend_seq_lens[: n + 1],
            cu_seqlens_kv=metadata.cu_seqlens_kv[: n + 1],
            extend_prefix_lens=metadata.extend_prefix_lens[:n],
            extend_seq_lens_cpu=metadata.extend_seq_lens_cpu[:n],
            cu_extend_seq_lens_cpu=metadata.cu_extend_seq_lens_cpu[: n + 1],
            max_extend_seq_len=max(metadata.extend_seq_lens_cpu[:n]),
            is_mixed=False,
        )
        prefill_output = self._forward_extend(
            q[:prefill_tokens], layer, token_to_kv_pool, prefill_metadata, sinks
        )
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        decode_output = mha_decode_with_kvcache(
            q=q[prefill_tokens:],
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table[n:],
            cache_seqlens=metadata.seq_lens[n:],
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            sinks=sinks,
            max_seqlen_k=self.max_context_len,
            max_seqlen_q=1,
            block_draft=False,
            solution=self.kernel_solution,
            batch_invariant=self.batch_invariant,
        )
        decode_output = decode_output.reshape(
            -1, layer.tp_q_head_num * layer.v_head_dim
        )
        return torch.cat((prefill_output, decode_output), dim=0)

    def _forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        q, k, v = _slice_extend_inputs(metadata, q, k, v)
        output = mha_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens=metadata.cu_extend_seq_lens,
            cu_seqlens_cpu=metadata.cu_extend_seq_lens_cpu,
            max_seqlen=metadata.max_extend_seq_len,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            sinks=sinks,
            skip_softmax_threshold=self.skip_softmax_threshold,
            solution=self.kernel_solution,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_extend(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
        *,
        owner_heads: OwnerHeads | None = None,
    ) -> torch.Tensor:
        (q,) = _slice_extend_inputs(metadata, q)

        scale_kwargs = {}
        if self.is_mxfp8:
            q, q_sf = self._quantize_mxfp8_tokens(q)
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(q_scale=q_sf, k_scale=k_sf, v_scale=v_sf)
        elif self.is_fp8:
            q = q.to(self.kv_cache_dtype)
            scale_kwargs = _fp8_scale_kwargs(layer)

        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        output = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=metadata.cu_extend_seq_lens,
            cu_seqlens_kv=metadata.cu_seqlens_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.seq_lens,
            max_seqlen_q=metadata.max_extend_seq_len,
            max_seqlen_k=metadata.max_seqlen_k,
            is_causal=True,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            sinks=sinks,
            solution=self.kernel_solution,
            owner_heads=owner_heads,
            **scale_kwargs,
        )
        if owner_heads is not None and output is owner_heads.output:
            return output
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    # ------------------------------------------------------------------
    # MXFP8 helpers
    # ------------------------------------------------------------------

    def _quantize_mxfp8_tokens(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token MXFP8: (fp8-e4m3 [T, H, D], UE8M0 scales [T, H, D // 32]).

        Accepts query rows as [T, H, D] or [T, H * D].
        """
        t, d = x.shape[0], self.head_dim
        h = x.numel() // (t * d)
        # (A PDL triton variant measured 0.07 ms slower e2e at decode Q shapes; flashinfer stays)
        data, sf = quantize_mxfp8(x.reshape(t * h, d))
        return (
            data.view(t, h, d),
            sf.view(torch.float8_e8m0fnu).view(t, h, d // 32),
        )

    def _get_kv_cache(self, layer: PagedAttention, token_to_kv_pool):
        # Page ids are in this leaf's kernel-page units (the router expanded
        # them), so view the cache at that size.
        k_raw = token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_raw = token_to_kv_pool.get_value_buffer(layer.layer_id)
        if k_raw.ndim == 4:
            if k_raw.shape[1] != self.kernel_page_size:
                raise ValueError("strided MHA pages must match the kernel page size")
            return k_raw, v_raw
        k_cache = k_raw.view(
            -1,
            self.kernel_page_size,
            layer.tp_k_head_num,
            layer.qk_head_dim,
        )
        v_cache = v_raw.view(
            -1,
            self.kernel_page_size,
            layer.tp_v_head_num,
            layer.v_head_dim,
        )
        return k_cache, v_cache
