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
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.mla import (
    mla_decode_query_rows,
    mla_decode_with_kvcache,
    mla_extend_with_kvcache,
    mla_prefill,
    mla_use_absorbed_extend,
    supports_mla_decode_query_blocks,
    supports_mla_decode_query_rows,
)
from tokenspeed_kernel.ops.attention.mla._triton.dcp import normalize_dcp_partials
from tokenspeed_kernel.ops.attention.sink import apply_attention_sink
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (
    kvp_decode_visible_lengths,
)
from tokenspeed_kernel.ops.metadata import broadcast_block_lengths
from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedMLABackend,
)
from tokenspeed.runtime.layers.attention.backends.support import CudaGraphSupport
from tokenspeed.runtime.layers.attention.chunk import (
    build_chunked_prefill_metadata_arrays,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.dcp.comm import (
    combine_attention_partials,
    gather_query_heads_lent,
)
from tokenspeed.runtime.layers.attention.dcp.metadata import (
    CompactDCPLayout,
    CompactDCPMetadata,
    refresh_dcp_page_table_metadata,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
    MLA_PAGE_SIZE,
)
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.dsa import DSADecodePlan

    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

logger = get_colorful_logger(__name__)

# The gfx950 FP8-cache decode kernels that return an LSE take at most 16 heads.
_DCP_KERNEL_MAX_HEADS = 16


def _dcp_kernel_heads(heads: int) -> int:
    """The gathered heads one DCP decode launch row takes: the widest divisor
    of ``heads`` the LSE-returning kernels run."""
    return max(h for h in range(1, _DCP_KERNEL_MAX_HEADS + 1) if heads % h == 0)


@dataclass(kw_only=True)
class MLAPrefillMetadata:
    # Device-side metadata for explicit Q/K/V MLA prefill and prefix replay.
    seq_lens: torch.Tensor
    extend_prefix_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    cum_extend_seq_lens: torch.Tensor
    cum_seq_lens_kv: torch.Tensor | None
    page_table: torch.Tensor | None
    # Host-side metadata.
    extend_prefix_lens_cpu: torch.Tensor
    extend_seq_lens_cpu: torch.Tensor
    max_extend_seq_len: int
    max_extend_prefix_len: int
    use_absorbed_cached_extend: bool
    # Per-prefix-chunk arrays consumed by DeepSeek's chunked prefix replay.
    # None when not planned (init_forward_metadata_without_prefix_loops).
    chunked_loop_num: int | None
    chunk_kv_indices_list: list[torch.Tensor] | None
    chunked_seq_len: torch.Tensor | None
    cu_chunked_seq_len: torch.Tensor | None
    max_chunk_len_per_loop: list[int] | None


@dataclass(kw_only=True)
class MLADecodeMetadata:
    # num_extends lets mixed batches slice decode requests after extend requests.
    num_extends: int
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    # Verify window width baked into the graph views (1 outside target verify).
    q_len_per_req: int = 1
    # Block decode only: the same rows before expansion, one per request.
    # The query-axis fold reads these instead of re-deriving them once
    # per layer.
    block_page_table: torch.Tensor | None = None
    block_seq_lens: torch.Tensor | None = None
    # DSA wrapper's per-token indexer rows (``[bs * spec_num_tokens, 1]``
    # context lengths) and replicated decode plan. The dense leaf reads neither.
    _dsa_seq_lens_2d: torch.Tensor | None = None
    _dsa_plan: DSADecodePlan | None = None
    # Per-token causal KV lengths ([bs * spec_num_tokens] int32) for sparse decode.
    _dsa_kv_seq_lens: torch.Tensor | None = None

    @property
    def seq_lens_k(self) -> torch.Tensor:
        return self.seq_lens


class MLAMetadataBackend(PagedMLABackend):
    """Prepare MLA cache and graph metadata for a backend that supplies attention."""

    supports_mla_projected_value_decode = True
    supports_mla_dcp = True
    default_kernel_page_size = MLA_PAGE_SIZE
    # A DSA wrapper's dense delegate shares the KVP config but is never handed
    # cache geometry; only a configured leaf deals its pages over owners.
    kvp_block_granularity: int | None = None
    kvp_virtual_block_count: int | None = None
    dcp_metadata: CompactDCPMetadata | None = None
    _dcp_visible_lens_buf: torch.Tensor | None = None
    draft_block_causal: bool = False
    _dcp_causal_block: bool = False
    # Decode forwards layer.sliding_window_size as window_left.
    supports_layer_sliding_window: bool = True

    def __init__(self, config: AttnConfig, spec: MLAConfig, *, kernel_page_size: int):
        super().__init__(config, spec, kernel_page_size=kernel_page_size)

        self.kv_lora_rank = spec.kv_lora_rank
        self.qk_nope_head_dim = spec.qk_nope_head_dim
        self.qk_rope_head_dim = spec.qk_rope_head_dim
        self.v_head_dim = spec.v_head_dim
        self.kv_cache_dim = spec.kv_cache_dim
        self.scaling = spec.scaling
        self.data_type = config.kv_cache_dtype
        self.q_data_type = config.dtype
        self.num_local_heads = spec.num_attention_heads // spec.attn_tp_size

        # DFLASH/DSpark draft: the drafter proposes a whole block in one decode
        # forward. Rather than a mask, each request materializes one
        # single-query decode metadata entry per block position
        # (block_decode_expansion). A non-causal block (Kimi-K3 DSpark) gives
        # every entry the block-end seq_len, so each query sees the whole block
        # including its own future; a causal block (Kimi-K3.1 DSpark/DFlash2)
        # backs entry j up to seq_len - (block - 1 - j), the verify layout.
        # Under KVP a causal block keeps one block-end entry per request
        # instead: the DCP decode derives every row's causal length at forward
        # time, as for target verify. Target verify and ordinary decode are
        # untouched.
        self.draft_block_decode = bool(config.draft_block_decode)
        self.draft_block_causal = bool(config.draft_block_causal)
        self._dcp_causal_block = (
            self.draft_block_decode
            and self.draft_block_causal
            and len(tuple(config.kvp_group)) > 1
        )

        backend_name = spec.backend_name or "mla"
        self.kernel_solution = {"mla": None, "gluon": "gluon"}[backend_name]
        self.batch_invariant = global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        self.extend_kernel_plan = None
        self.decode_kernel_plan = None
        # The strict arithmetic materializes latent output before value projection.
        self.supports_mla_projected_value_decode = not self.batch_invariant
        self.supports_layer_sliding_window = not self.batch_invariant

        self.forward_decode_metadata: MLADecodeMetadata | None = None
        self.forward_prefill_metadata: MLAPrefillMetadata | None = None
        self.chunked_prefill_metadata: MLAPrefillMetadata | None = None
        self._query_block_decode: dict[tuple[int, int, bool], bool] = {}
        self._query_rows: dict[tuple[torch.dtype, int, bool], bool] = {}
        self._block_page_table_buf: torch.Tensor | None = None
        self._block_seq_lens_buf: torch.Tensor | None = None

        self.kvp_group = tuple(config.kvp_group)
        self.kvp_rank = config.kvp_rank

    def configure_runtime(
        self,
        *,
        block_granularity: int,
        virtual_block_count: int,
        shard_count: int,
        **kwargs,
    ) -> None:
        super().configure_runtime(**kwargs)
        self._configure_cache_geometry(
            block_granularity=block_granularity,
            virtual_block_count=virtual_block_count,
            shard_count=shard_count,
        )

    def _configure_cache_geometry(
        self, *, block_granularity: int, virtual_block_count: int, shard_count: int
    ) -> None:
        """Bind the arena geometry for this backend's decode implementation."""
        if shard_count == 1:
            return
        if shard_count != len(self.kvp_group):
            raise ValueError("MLA cache and KVP topology disagree")
        if block_granularity is None or block_granularity % self.kernel_page_size:
            raise ValueError("MLA ownership blocks must contain whole kernel pages")
        if self.batch_invariant or (
            self.draft_block_decode and not self.draft_block_causal
        ):
            raise ValueError(
                "MLA DCP decode supports neither batch-invariant numerics nor "
                "non-causal block drafts"
            )
        if not self._dcp_decode_kernel_registered():
            raise ValueError(
                "MLA DCP decode needs an mla_decode_with_kvcache kernel that "
                f"returns the LSE for a {self.data_type} cache on this platform"
            )
        self.kvp_block_granularity = block_granularity
        self.kvp_virtual_block_count = virtual_block_count
        # Partials merge as latent rows, so the value projection follows the merge.
        self.supports_mla_projected_value_decode = False

    def _dcp_decode_kernel_registered(self) -> bool:
        """Whether the registry holds a decode kernel returning the LSE the
        partials merge needs, for the head groups ``_forward_dcp_decode``
        launches and either query dtype that call may reach."""
        heads = _dcp_kernel_heads(self.num_local_heads * len(self.kvp_group))
        traits = {
            "batch_size": 1,
            "q_len": 1,
            "num_q_heads": heads,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "page_size": self.kernel_page_size,
            "noncausal_block_size": 1,
            "block_on_query_axis": True,
            "logit_cap": False,
            "return_lse": True,
            "sliding_window": False,
        }
        for q_dtype in dict.fromkeys((self.q_data_type, self.data_type)):
            signature = format_signature(
                q=dense_tensor_format(q_dtype),
                kv_cache=dense_tensor_format(self.data_type),
            )
            try:
                select_kernel(
                    "attention",
                    "mla_decode_with_kvcache",
                    signature,
                    traits=traits,
                    solution=self.kernel_solution,
                )
            except NoKernelFoundError:
                continue
            return True
        return False

    @property
    def _dcp_active(self) -> bool:
        return self.kvp_block_granularity is not None

    @property
    def _expands_block(self) -> bool:
        return self.block_decode_active and not self._dcp_causal_block

    @property
    def block_decode_expansion(self) -> int:
        if self._dcp_causal_block:
            return 1
        return super().block_decode_expansion

    def init_cuda_graph_state(self, max_bs: int) -> None:
        super().init_cuda_graph_state(max_bs)
        if self._dcp_active:
            self._init_dcp_state()

    def _init_dcp_state(self) -> None:
        """Allocate the compact owned-page table over the persistent decode
        buffers; every refresh rewrites it in place for graph replay."""
        self._dcp_visible_lens_buf = torch.zeros(
            (self.page_table_buf.shape[0], 1),
            dtype=torch.int32,
            device=self.page_table_buf.device,
        )
        self.dcp_metadata = refresh_dcp_page_table_metadata(
            page_table=self.page_table_buf,
            virtual_block_count=self.kvp_virtual_block_count,
            degree=len(self.kvp_group),
            rank=self.kvp_rank,
            layout=CompactDCPLayout(
                seq_lens=self.seq_lens_buf,
                page_size=self.kernel_page_size,
                block_granularity=self.kvp_block_granularity,
                visible_lens=self._dcp_visible_lens_buf,
            ),
            previous=None,
        )

    def _refresh_dcp_metadata(self, bs: int) -> None:
        """Compact rows [0, bs) of this rank's owned pages.

        Supplying query endpoints keeps every allocated page, so a draft step
        that only advances seq_lens maps through the same owned-page prefix.
        """
        if self.dcp_metadata is None:
            raise RuntimeError("MLA DCP metadata has not been initialized")
        visible = self._dcp_visible_lens_buf[:bs]
        visible.copy_(self.seq_lens_buf[:bs, None])
        refresh_dcp_page_table_metadata(
            page_table=self.page_table_buf[:bs],
            virtual_block_count=self.kvp_virtual_block_count,
            degree=len(self.kvp_group),
            rank=self.kvp_rank,
            layout=CompactDCPLayout(
                seq_lens=self.seq_lens_buf[:bs],
                page_size=self.kernel_page_size,
                block_granularity=self.kvp_block_granularity,
                visible_lens=visible,
            ),
            previous=self.dcp_metadata.slice_requests(0, bs),
        )

    def cache_placement(self, layer: PagedAttention) -> CachePlacement | None:
        if not self._dcp_active:
            return None
        return CachePlacement(
            block_granularity=self.kvp_block_granularity,
            virtual_block_count=self.kvp_virtual_block_count,
            group=self.kvp_group,
            rank=self.kvp_rank,
        )

    def _takes_query_blocks(
        self, num_q_heads: int, q_len: int, sliding_window: bool
    ) -> bool:
        """Whether a decode kernel wants this block on the query axis.

        Only the shapes this backend was built for and the layer's mask decide
        it, so it is resolved once per combination and reused. False keeps the
        flattened one-row-per-block-position metadata the portable kernel
        reads, which is what every other configuration has always sent.
        """
        if self.decode_kernel_plan is not None:
            return False
        key = (num_q_heads, q_len, sliding_window)
        answer = self._query_block_decode.get(key)
        if answer is None:
            answer = supports_mla_decode_query_blocks(
                q_dtype=self.data_type,
                kv_dtype=self.data_type,
                page_size=self.kernel_page_size,
                num_q_heads=num_q_heads,
                q_len=q_len,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                sliding_window=sliding_window,
                noncausal_block_size=(
                    q_len
                    if self.block_decode_active and not self.draft_block_causal
                    else 1
                ),
                solution=self.kernel_solution,
            )
            self._query_block_decode[key] = answer
            logger.info(
                "MLA block decode uses the "
                f"{('query-axis' if answer else 'flattened')!s} layout "
                f"(heads={num_q_heads:d}, block={q_len:d}, page="
                f"{self.kernel_page_size:d}, dtype={self.data_type!s}, window="
                f"{sliding_window!s}).",
            )
        return answer

    def _takes_query_rows(
        self, q_dtype: torch.dtype, q_len: int, *, return_lse: bool
    ) -> bool:
        """Whether a decode hands each request's rows, with their own lengths,
        to one query-row kernel instead of one launch row per query (and head
        group): the DCP decode with its local lengths (and LSE), or a causal
        block draft with its backed-up entries."""
        key = (q_dtype, q_len, return_lse)
        answer = self._query_rows.get(key)
        if answer is None:
            answer = supports_mla_decode_query_rows(
                q_dtype=q_dtype,
                kv_dtype=self.data_type,
                page_size=self.kernel_page_size,
                q_len=q_len,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                return_lse=return_lse,
                solution=self.kernel_solution,
            )
            self._query_rows[key] = answer
            logger.info(
                f"MLA {'DCP' if return_lse else 'block'} decode uses "
                f"{'query rows' if answer else 'one launch row per query'} "
                f"(q_len={q_len:d}, q={q_dtype!s}, kv={self.data_type!s})."
            )
        return answer

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        self.forward_decode_metadata = None
        self.forward_prefill_metadata = None
        self.chunked_prefill_metadata = None
        self._block_page_table_buf = None
        self._block_seq_lens_buf = None
        self.kvp_block_granularity = None
        self.kvp_virtual_block_count = None
        self.dcp_metadata = None
        self._dcp_visible_lens_buf = None

    def _should_use_absorbed_cached_extend(
        self, *, max_extend_seq_len: int, max_extend_prefix_len: int
    ) -> bool:
        if self._dcp_active:
            # The paged extend kernel would read only this rank's pages; the
            # chunked prefix replay gathers the history from its owners.
            return False
        if self.batch_invariant:
            # Initial and cached prefill need the same query representation
            # as decode, independent of prefix length or batch geometry.
            return True
        return max_extend_prefix_len > 0 and mla_use_absorbed_extend(
            q_dtype=self.q_data_type,
            kv_dtype=self.data_type,
            num_q_heads=self.num_local_heads,
            page_size=self.kernel_page_size,
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            max_seqlen_q=max_extend_seq_len,
            solution=self.kernel_solution,
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def warmup_prefill_kernels(self) -> None:
        """Compile the cached-prefix chunk planning an extend over a prefix
        runs (``build_chunked_prefill_metadata_arrays``); the startup's
        extends carry no prefix. One request's one-token prefix resolves the
        null page's slot into a scratch index list."""
        super().warmup_prefill_kernels()
        prefix_lens = torch.ones(1, dtype=torch.int32, device=self.device)
        build_chunked_prefill_metadata_arrays(
            prefix_lens,
            prefix_lens.cpu(),
            torch.zeros((1, 1), dtype=torch.int32, device=self.device),
            self.kernel_page_size,
        )

    def _init_prefill_metadata(
        self,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        page_table: torch.Tensor,
        page_table_cpu: torch.Tensor | None,
        *,
        extend_with_prefix: bool,
    ):
        self._init_prefill_lengths(
            seq_lens=seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            page_table=page_table,
            page_table_cpu=page_table_cpu,
            extend_with_prefix=extend_with_prefix,
        )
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
        metadata = replace(
            self.chunked_prefill_metadata,
            chunked_loop_num=chunked_loop_num,
            chunk_kv_indices_list=chunk_kv_indices_list,
            chunked_seq_len=chunked_seq_len,
            cu_chunked_seq_len=cu_chunked_seq_len,
            max_chunk_len_per_loop=max_chunk_len_per_loop,
        )
        self.forward_prefill_metadata = metadata
        self.chunked_prefill_metadata = metadata

    def _init_prefill_lengths(
        self,
        *,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        page_table: torch.Tensor,
        page_table_cpu: torch.Tensor | None,
        extend_with_prefix: bool,
    ) -> None:
        del page_table_cpu  # Only the prefix loops' history gather reads it.
        del extend_with_prefix  # Unused: the prefix lengths pick the prefill path.
        extend_seq_lens_cpu_list = [int(x) for x in extend_seq_lens_cpu.tolist()]
        cum_extend_seq_lens = torch.zeros(
            extend_seq_lens.shape[0] + 1,
            device=self.device,
            dtype=torch.int32,
        )
        torch.cumsum(extend_seq_lens, dim=0, out=cum_extend_seq_lens[1:])

        max_extend_seq_len = max(extend_seq_lens_cpu_list, default=0)
        max_extend_prefix_len = int(extend_prefix_lens_cpu.max().item())
        use_absorbed_cached_extend = self._should_use_absorbed_cached_extend(
            max_extend_seq_len=max_extend_seq_len,
            max_extend_prefix_len=max_extend_prefix_len,
        )

        cum_seq_lens_kv = None
        if use_absorbed_cached_extend:
            cum_seq_lens_kv = torch.zeros_like(cum_extend_seq_lens)
            torch.cumsum(seq_lens, dim=0, out=cum_seq_lens_kv[1:])

        metadata = MLAPrefillMetadata(
            seq_lens=seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
            cum_extend_seq_lens=cum_extend_seq_lens,
            cum_seq_lens_kv=cum_seq_lens_kv,
            page_table=page_table if use_absorbed_cached_extend else None,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            max_extend_seq_len=max_extend_seq_len,
            max_extend_prefix_len=max_extend_prefix_len,
            use_absorbed_cached_extend=use_absorbed_cached_extend,
            chunked_loop_num=None,
            chunk_kv_indices_list=None,
            chunked_seq_len=None,
            cu_chunked_seq_len=None,
            max_chunk_len_per_loop=None,
        )
        self.forward_prefill_metadata = metadata
        self.chunked_prefill_metadata = metadata

    def _ensure_block_row_buffers(self, bs: int) -> None:
        """Resident per-request rows behind the block entries, sized once.

        Allocated against the graph buffers' capacity so a captured graph
        records a block that outlives it.
        """
        if self._block_page_table_buf is not None:
            return
        max_bs = self.page_table_buf.shape[0] // max(self.block_decode_expansion, 1)
        self._block_page_table_buf = torch.zeros(
            (max_bs, self.max_num_pages),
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
        if self._dcp_causal_block:
            torch.clamp(
                block_seq_lens[:bs],
                self.spec_num_tokens,
                self.max_context_len,
                out=self.seq_lens_buf[:bs],
            )
            return
        self._ensure_block_row_buffers(bs)
        expansion = self.block_decode_expansion
        broadcast_block_lengths(
            block_seq_lens[:bs],
            self.spec_num_tokens,
            self.max_context_len,
            # rows >= spec_num_tokens = expansion: a causal entry keeps >= 1 token.
            causal=self.draft_block_causal,
            rows_out=self._block_seq_lens_buf[:bs],
            entries_out=self.decode_seq_lens_buffer[: bs * expansion].view(
                bs, expansion
            ),
        )

    def _decode_views(self, bs: int) -> MLADecodeMetadata:
        """Per-bs decode metadata views over the persistent buffers.

        One builder for capture and refresh; cached per bs — pointer-stable,
        no storage allocated.
        """
        metadata = self._decode_views_by_bs.get(bs)
        if metadata is not None:
            return metadata
        if self._expands_block:
            expanded_bs = bs * self.block_decode_expansion
            self._ensure_block_row_buffers(bs)
            metadata = MLADecodeMetadata(
                num_extends=0,
                page_table=self.page_table_buf[:expanded_bs],
                seq_lens=self.seq_lens_buf[:expanded_bs],
                # The rows the block entries were expanded from. A kernel that
                # reads the block on the query axis wants exactly these, and
                # re-deriving them from the expanded view costs a strided copy
                # per layer instead of one write per forward.
                block_page_table=self._block_page_table_buf[:bs],
                block_seq_lens=self._block_seq_lens_buf[:bs],
            )
        else:
            metadata = MLADecodeMetadata(
                num_extends=0,
                page_table=self.page_table_buf[:bs],
                seq_lens=self.seq_lens_buf[:bs],
                # A causal block's first row backs up spec_num_tokens - 1
                # from the block end, like the first verify query.
                q_len_per_req=(
                    self.spec_num_tokens
                    if self._dcp_causal_block
                    else self.verify_floor
                ),
            )
        self._decode_views_by_bs[bs] = metadata
        return metadata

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
        if self._expands_block:
            # Replicate each request's page table across its block positions.
            # Under replay the seq_lens are re-derived in-graph from the live
            # draft length; eager has no in-graph writer, and the capture
            # seeding needs the same safe baseline the recorded
            # fill_block_decode_seq_lens overwrites on replay.
            spec = self.spec_num_tokens
            self._ensure_block_row_buffers(bs)
            rows = self._block_page_table_buf[:bs]
            rows.copy_(page_table[:bs])
            self.page_table_buf[: bs * spec].view(bs, spec, self.max_num_pages).copy_(
                rows[:, None, :]
            )
            if not for_graph_replay or actual_bs == 0:
                self.fill_block_decode_seq_lens(bs, seq_lens)
            self.forward_decode_metadata = metadata
            return
        # clamp_min(1) is the identity, so the verify clamp is unconditional.
        torch.clamp_min(
            seq_lens[:bs], metadata.q_len_per_req, out=self.seq_lens_buf[:bs]
        )
        num_pages = page_table.shape[1]
        self.page_table_buf[:bs, :num_pages].copy_(page_table[:bs])
        if self._dcp_active:
            # The compact table keeps every allocated page, so a stale column
            # of a wider earlier table must not survive as a reserve page.
            self.page_table_buf[:bs, num_pages:].zero_()
            self._refresh_dcp_metadata(bs)
        self.forward_decode_metadata = metadata

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError("MLA metadata delegates cannot compute attention")

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError("MLA metadata delegates cannot compute attention")


class MLAAttnBackend(MLAMetadataBackend):
    """Run MLA attention with the provider selected for this numerical policy."""

    def __init__(self, config: AttnConfig, spec: MLAConfig, *, kernel_page_size: int):
        super().__init__(config, spec, kernel_page_size=kernel_page_size)
        if self.batch_invariant:
            if spec.sliding_window_tokens is not None:
                raise ValueError(
                    "Absorbed MLA extend does not yet carry a sliding-window mask"
                )
            signature = format_signature(
                q=dense_tensor_format(self.q_data_type),
                kv_cache=dense_tensor_format(self.data_type),
            )
            traits = {
                "num_q_heads": self.num_local_heads,
                "qk_nope_head_dim": self.qk_nope_head_dim,
                "kv_lora_rank": self.kv_lora_rank,
                "qk_rope_head_dim": self.qk_rope_head_dim,
                "page_size": self.kernel_page_size,
                "logit_cap": False,
                "return_lse": False,
            }
            variable_traits = frozenset({"batch_size", "max_seqlen_q", "max_seqlen_k"})
            self.extend_kernel_plan = KernelPlan.select(
                "attention",
                "mla_extend_with_kvcache",
                signature,
                features=frozenset({"batch_invariant"}),
                static_traits={**traits, "is_causal": True},
                variable_traits=variable_traits,
                solution=self.kernel_solution,
                declared_traits=frozenset(),
                ignore_layout=False,
            )
            self.decode_kernel_plan = KernelPlan.select(
                "attention",
                "mla_decode_with_kvcache",
                signature,
                features=frozenset({"batch_invariant"}),
                static_traits={
                    **traits,
                    "q_len": 1,
                    "sliding_window": False,
                    "noncausal_block_size": 1,
                },
                variable_traits=variable_traits,
                solution=self.kernel_solution,
                declared_traits=frozenset(),
                ignore_layout=False,
            )
        self.cuda_graph_support = CudaGraphSupport.from_plans(
            prefill=self.extend_kernel_plan, decode=self.decode_kernel_plan
        )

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
        # q is the absorbed MLA query [T, H, R + D_rope]; the prologue wrote the latent cache.
        if (
            kwargs.get("value_weight") is not None
            and not self.supports_mla_projected_value_decode
        ):
            raise ValueError("Batch-invariant MLA requires a separate value projection")
        metadata = self.forward_decode_metadata
        assert metadata is not None
        num_extends = metadata.num_extends
        q_len_per_req = q.shape[0] // bs if bs > 0 else 1

        raw_window = getattr(layer, "sliding_window_size", None)
        window_left = -1 if raw_window is None else int(raw_window)
        sinks = kwargs.get("sinks")
        noncausal_block_size = (
            self.spec_num_tokens
            if self.block_decode_active and not self.draft_block_causal
            else 1
        )

        if self._dcp_active:
            if window_left >= 0 or layer.logit_cap != 0.0:
                raise NotImplementedError(
                    "MLA DCP decode supports neither sliding windows nor logit caps"
                )
            return self._forward_dcp_decode(
                q,
                layer,
                token_to_kv_pool,
                bs,
                q_len_per_req,
                num_extends,
                sinks=sinks,
            )

        want_lse = sinks is not None
        query_rows = False
        if self.block_decode_active:
            if q_len_per_req == noncausal_block_size and self._takes_query_blocks(
                layer.tp_q_head_num, q_len_per_req, window_left >= 0
            ):
                # One page table row and one cache length per request, both
                # built once per forward. Valid only at the stride the
                # metadata was expanded with, which the width test above
                # pins: a narrower forward would read the next request's row.
                query = q.view(bs, q_len_per_req, layer.tp_q_head_num, layer.head_dim)
                page_table = metadata.block_page_table
                cache_seqlens = metadata.block_seq_lens
            elif (
                self.draft_block_causal
                and q_len_per_req == self.block_decode_expansion
                and window_left < 0
                and layer.logit_cap == 0.0
                and kwargs.get("value_weight") is None
                and self.decode_kernel_plan is None
                and self._takes_query_rows(q.dtype, q_len_per_req, return_lse=want_lse)
            ):
                # Every row of a request shares its KV reads, each row stopping
                # at the length its entry was backed off to.
                query_rows = True
                query = q.view(bs, q_len_per_req, layer.tp_q_head_num, layer.head_dim)
                page_table = metadata.block_page_table
                cache_seqlens = metadata.seq_lens.view(bs, q_len_per_req)
            else:
                # One metadata row per block position already: each at the
                # block-end length for a non-causal draft, or backed off to its
                # own position for a causal one. Either way the ordering is
                # baked in, so the causal offsets below would apply it twice.
                # No extend offset either: refresh_decode_metadata expanded rows [0, bs), which
                # is exactly what this query covers.
                query = q.view(-1, layer.tp_q_head_num, layer.head_dim).unsqueeze(1)
                page_table = metadata.page_table
                cache_seqlens = metadata.seq_lens
            max_seqlen_k = self.max_context_len
        elif (
            q_len_per_req > 1
            and q.dtype == self.data_type
            and layer.logit_cap == 0.0
            and self._takes_query_blocks(
                layer.tp_q_head_num, q_len_per_req, window_left >= 0
            )
        ):
            query = q.view(bs, q_len_per_req, layer.tp_q_head_num, layer.head_dim)
            page_table = metadata.page_table[num_extends:]
            cache_seqlens = metadata.seq_lens[num_extends:]
            if self.is_draft:
                # Draft catch-up stores the first query's visible KV length;
                # this kernel expects the last query's visible KV length.
                cache_seqlens = cache_seqlens + (q_len_per_req - 1)
            max_seqlen_k = self.max_context_len
        elif q_len_per_req > 1:
            query = q.view(-1, layer.tp_q_head_num, layer.head_dim).unsqueeze(1)
            page_table = metadata.page_table[num_extends:].repeat_interleave(
                q_len_per_req, dim=0
            )
            cache_seqlens = metadata.seq_lens[num_extends:].repeat_interleave(
                q_len_per_req
            )
            # Draft catch-up starts from the current draft KV length; target
            # verify starts from the final target KV length and backs up.
            offset_start = 0 if self.is_draft else 1 - q_len_per_req
            offsets = torch.arange(
                offset_start,
                offset_start + q_len_per_req,
                device=cache_seqlens.device,
                dtype=cache_seqlens.dtype,
            ).repeat(bs)
            cache_seqlens = cache_seqlens + offsets
            max_seqlen_k = self.max_context_len
        else:
            query = q.view(bs, -1, layer.tp_q_head_num, layer.head_dim)
            page_table = metadata.page_table[num_extends:]
            cache_seqlens = metadata.seq_lens[num_extends:]
            max_seqlen_k = self.max_context_len

        softmax_scale = layer.scaling

        kv_cache = token_to_kv_pool.get_key_buffer(layer.layer_id)
        if self.data_type != kv_cache.dtype:
            kv_cache = kv_cache.to(self.data_type)
        kv_cache = kv_cache.view(-1, self.kernel_page_size, 1, self.kv_cache_dim)

        value_weight = kwargs.get("value_weight")
        gate = kwargs.get("output_gate")
        projected_out = kwargs.get("projected_output")
        if sinks is not None and value_weight is not None:
            raise NotImplementedError(
                "MLA projected-value decode does not support attention sinks"
            )
        if query_rows:
            result = mla_decode_query_rows(
                query,
                kv_cache,
                page_table,
                cache_seqlens,
                max_seqlen_k,
                softmax_scale,
                kv_lora_rank=self.kv_lora_rank,
                return_lse=want_lse,
                solution=self.kernel_solution,
            )
        elif value_weight is not None:
            # Fuse projection and gate into decode to avoid materializing latent output.
            result = mla_decode_with_kvcache(
                query,
                kv_cache,
                page_table,
                cache_seqlens,
                max_seqlen_k,
                self.qk_nope_head_dim,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                softmax_scale,
                value_weight=value_weight,
                gate=gate,
                out=projected_out,
                logit_cap=layer.logit_cap,
                window_left=window_left,
                noncausal_block_size=noncausal_block_size,
            )
        else:
            result = mla_decode_with_kvcache(
                q=query,
                kv_cache=kv_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                max_seqlen_k=max_seqlen_k,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=softmax_scale,
                logit_cap=layer.logit_cap,
                return_lse=want_lse,
                solution=self.kernel_solution,
                plan=self.decode_kernel_plan,
                window_left=window_left,
                noncausal_block_size=noncausal_block_size,
            )
        if sinks is not None:
            output, lse = result
            apply_attention_sink(
                output.reshape(-1, layer.tp_q_head_num, output.shape[-1]),
                lse.reshape(-1, layer.tp_q_head_num),
                sinks,
                inplace=True,
            )
        else:
            output = self._unwrap_output(result)
        if value_weight is not None:
            return output.reshape(-1, value_weight.shape[0] * value_weight.shape[2])
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_dcp_decode(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        bs: int,
        q_len_per_req: int,
        num_extends: int,
        *,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend this rank's owned pages with every KVP rank's query heads,
        then merge the partials back onto the TP-local heads.

        Every query row runs as its own kernel row against its local causal
        length: a multi-query causal mask would subtract the query's global
        offset from a local length.
        """
        metadata = self.forward_decode_metadata
        dcp = self.dcp_metadata.slice_requests(num_extends, num_extends + bs)
        heads = layer.tp_q_head_num * len(self.kvp_group)
        # Heads attend independently, so a wide gathered group folds onto the
        # batch axis for the kernels that return an LSE.
        kernel_heads = _dcp_kernel_heads(heads)
        groups = heads // kernel_heads
        # Every query row's local causal length, and its kernel length (at
        # least one) for each folded head group. Draft catch-up stores the
        # first query's visible KV length; target verify and a causal block
        # draft store the last one's and back up.
        local_lengths = torch.empty(
            (bs * q_len_per_req,), device=q.device, dtype=torch.int32
        )
        cache_seqlens = torch.empty(
            (bs * q_len_per_req * groups,), device=q.device, dtype=torch.int32
        )
        kvp_decode_visible_lengths(
            dcp.page_prefix,
            metadata.seq_lens[num_extends : num_extends + bs],
            offset=(
                0
                if self.is_draft and not self.block_decode_active
                else 1 - q_len_per_req
            ),
            queries=q_len_per_req,
            groups=groups,
            page_size=self.kernel_page_size,
            local_lengths=local_lengths,
            cache_lengths=cache_seqlens,
        )

        query = gather_query_heads_lent(
            q.view(-1, layer.tp_q_head_num, layer.head_dim), self.kvp_group
        )
        rows = query.shape[0]
        kv_cache = token_to_kv_pool.get_key_buffer(layer.layer_id)
        if self.data_type != kv_cache.dtype:
            kv_cache = kv_cache.to(self.data_type)
        kv_cache = kv_cache.view(-1, self.kernel_page_size, 1, self.kv_cache_dim)
        if self._takes_query_rows(query.dtype, q_len_per_req, return_lse=True):
            # Every row of a request shares its KV reads, each row stopping at
            # its own local length.
            output, lse = mla_decode_query_rows(
                query.reshape(bs, q_len_per_req, heads, layer.head_dim),
                kv_cache,
                dcp.local_page_table,
                local_lengths.view(bs, q_len_per_req),
                self.max_context_len,
                layer.scaling,
                kv_lora_rank=self.kv_lora_rank,
                return_lse=True,
                solution=self.kernel_solution,
            )
        else:
            output, lse = mla_decode_with_kvcache(
                q=query.reshape(rows * groups, 1, kernel_heads, layer.head_dim),
                kv_cache=kv_cache,
                page_table=dcp.local_page_table.repeat_interleave(
                    q_len_per_req * groups, dim=0
                ),
                cache_seqlens=cache_seqlens,
                max_seqlen_k=self.max_context_len,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=layer.scaling,
                return_lse=True,
                solution=self.kernel_solution,
            )
        output, local_lse = normalize_dcp_partials(
            output.reshape(rows, heads, self.kv_lora_rank),
            lse.reshape(rows, heads),
            local_lengths,
            None,
        )
        output = combine_attention_partials(
            output,
            local_lse,
            group=self.kvp_group,
            rank=self.kvp_rank,
            sink=sinks,
            keep_all_heads=False,
            lend_records=True,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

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
        metadata = self.forward_prefill_metadata
        assert metadata is not None
        raw_window = getattr(layer, "sliding_window_size", None)
        window_left = -1 if raw_window is None else int(raw_window)
        sinks = kwargs.get("sinks")
        want_lse = sinks is not None
        if metadata.use_absorbed_cached_extend:
            if window_left >= 0:
                raise NotImplementedError(
                    "Absorbed MLA cached extend does not support sliding windows"
                )
            assert metadata.page_table is not None
            assert metadata.cum_seq_lens_kv is not None
            q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            kv_cache = token_to_kv_pool.get_key_buffer(layer.layer_id)
            if self.data_type != kv_cache.dtype:
                kv_cache = kv_cache.to(self.data_type)
            kv_cache = kv_cache.view(-1, self.kernel_page_size, 1, self.kv_cache_dim)
            result = mla_extend_with_kvcache(
                q=q,
                kv_cache=kv_cache,
                page_table=metadata.page_table,
                cache_seqlens=metadata.seq_lens,
                cu_seqlens_q=metadata.cum_extend_seq_lens,
                cu_seqlens_kv=metadata.cum_seq_lens_kv,
                max_seqlen_q=metadata.max_extend_seq_len,
                max_seqlen_k=self.max_context_len,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=layer.scaling,
                is_causal=True,
                logit_cap=layer.logit_cap,
                return_lse=want_lse,
                solution=self.kernel_solution,
                plan=self.extend_kernel_plan,
            )
            if sinks is not None:
                output, lse = result
                apply_attention_sink(output, lse, sinks, inplace=True)
            else:
                output = self._unwrap_output(result)
            return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

        if metadata.max_extend_prefix_len > 0:
            raise NotImplementedError(
                "MLA prefix-cache extend is handled by DeepSeek's chunked "
                "prefix replay path via forward_extend_chunked"
            )

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        result = mla_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=metadata.cum_extend_seq_lens,
            cu_seqlens_kv=metadata.cum_extend_seq_lens,
            max_seqlen_q=metadata.max_extend_seq_len,
            max_seqlen_kv=metadata.max_extend_seq_len,
            softmax_scale=layer.scaling,
            seq_lens_kv=metadata.extend_seq_lens,
            is_causal=True,
            logit_cap=layer.logit_cap,
            return_lse=want_lse,
            solution=self.kernel_solution,
            window_left=window_left,
        )
        if sinks is not None:
            output, lse = result
            apply_attention_sink(output, lse, sinks, inplace=True)
        else:
            output = self._unwrap_output(result)
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend_chunked(
        self,
        q,
        k,
        v,
        scaling,
        logits_soft_cap=None,
        *,
        cum_seq_lens_q,
        cum_seq_lens_kv,
        max_q_len,
        max_kv_len,
        seq_lens,
        batch_size,
        causal,
        out: torch.Tensor | None = None,
        window_left: int = -1,
        query_start_offsets: torch.Tensor | None = None,
    ):
        if causal:
            step_counter = self.step_counter
            if step_counter is not None:
                step_counter.record_cache()

        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        q = q.reshape(-1, self.num_local_heads, head_dim)
        k = k.reshape(-1, self.num_local_heads, head_dim)
        v = v.reshape(-1, self.num_local_heads, self.v_head_dim)

        if q.dtype == torch.float8_e4m3fn:
            k = k.to(torch.float8_e4m3fn)
            v = v.to(torch.float8_e4m3fn)

        result = mla_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cum_seq_lens_q,
            cu_seqlens_kv=cum_seq_lens_kv,
            max_seqlen_q=max_q_len,
            max_seqlen_kv=max_kv_len,
            softmax_scale=scaling,
            seq_lens_kv=seq_lens,
            is_causal=causal,
            logit_cap=logits_soft_cap or 0.0,
            return_lse=True,
            out=out,
            solution=self.kernel_solution,
            window_left=window_left,
            query_start_offsets=query_start_offsets,
        )

        if isinstance(result, tuple):
            return result[0], result[1]
        return result, None

    def _unwrap_output(self, result):
        if isinstance(result, tuple):
            return result[0]
        return result
