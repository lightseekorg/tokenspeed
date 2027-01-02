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

"""The paged-KV attention leaf: the kernel-facing contract.

A ``PagedAttentionBackend`` serves the layers of exactly one cache group and
perceives exactly what a paged attention kernel perceives — a kernel page
table, cache sequence lengths and write slots. It never sees cache groups,
scheduler block tables, the pool's contract or which side (target/draft)
it runs on beyond the ``is_draft`` verify-floor geometry. The
``CacheGroupRouter`` owns all of that and hands every leaf a fully resolved
``page_table`` (kernel pages, batch-ordered, padded to ``[bs,
max_num_pages]``) on every metadata call; the leaf copies it into its own
graph-recorded buffers. This is the interface the backends had before cache
groups existed, minus the scheduler-table gather the router now performs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

from tokenspeed.runtime.layers.attention.backends.base import (
    CachePoolBinding,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeCascadeRows,
)
from tokenspeed.runtime.layers.attention.backends.support import (
    CudaGraphSupport,
    TreeSupport,
)
from tokenspeed.runtime.layers.attention.chunk import (
    build_chunked_prefill_metadata_arrays,
)
from tokenspeed.runtime.layers.attention.dcp.cache import PrefixHistoryGather
from tokenspeed.runtime.utils.common import ceil_div

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
        TreeDraftInputs,
        TreeVerifyInputs,
    )
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.dcp.cache import (
        HistoryGatherWorkspace,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention


class PagedAttentionBackend(CachePoolBinding, ABC):
    """One cache group's paged attention kernels and their metadata.

    Persistent decode state is leaf-owned: ``init_cuda_graph_state`` allocates
    the page-table buffer (``[entries, max_num_pages]``) and the cache-seqlens
    buffer (``[entries]``) a captured graph records, where ``entries`` is
    ``max_bs * block_decode_expansion`` — one metadata entry per request,
    materialized per block position under block decode (see
    :attr:`block_decode_expansion`) — and every ``refresh_decode_metadata``
    copies the router-supplied table and lengths into them in place. Extend
    metadata is rebuilt per round from the supplied table (never
    graph-recorded; the prefill graph breaks at attention).
    """

    # Static CUDA-graph capability of this leaf class (see support.py).
    cuda_graph_support: CudaGraphSupport = CudaGraphSupport()
    supports_packed_verify = False
    # Whether a block draft (DFLASH/DSpark) runs its whole non-causal block
    # in one decode forward (see block_decode_active / block_decode_expansion);
    # set from config by leaves that support it.
    draft_block_decode: bool = False
    # PD layerwise transfer counter, installed by the router; the MLA
    # leaves record the step inside their chunked prefill.
    step_counter = None
    # The kernel's page span when the config does not override it
    # (kernel_page_sizes.py). None means the kernel is page-size flexible and
    # views the cache at its group's own block granularity (no expansion).
    default_kernel_page_size: int | None = None
    # This leaf forwards each layer's ``sliding_window_size`` to its kernels.
    # Left False, a declared window silently widens to full-history attention.
    # Declared here as well as on AttentionBackend: the refactor made the two
    # separate roots, so a paged leaf inherits only this one.
    supports_layer_sliding_window: bool = False
    # This leaf keeps each layer's ``sliding_window_sink`` leading tokens
    # visible outside the window. Left False, a declared sink silently
    # degrades to plain sliding-window attention: no error, only a quality
    # loss. Declared alongside the window flag for the same reason.
    supports_layer_window_sink: bool = False
    # Bitwise DFLASH requires batch-invariant decode on every attention path.
    supports_draft_forward_batch_invariance: bool = False
    supports_mla_dcp: bool = False
    prefill_needs_host_page_table: bool = False

    @classmethod
    def resolve_kernel_page_size(
        cls, config: AttnConfig, block_granularity: int
    ) -> int:
        """The page span this leaf class runs at for a group of
        ``block_granularity`` tokens per scheduler block: the config override
        when given, else the class default, else the group's own grain."""
        if config.kernel_page_size is not None:
            return int(config.kernel_page_size)
        if cls.default_kernel_page_size is not None:
            return int(cls.default_kernel_page_size)
        return int(block_granularity)

    def __init__(
        self, config: AttnConfig, spec: SoftmaxAttnConfig, *, kernel_page_size: int
    ) -> None:
        """Args:
        config: The side's attention config (device, dtypes, spec width).
        spec: The softmax attention component this leaf serves.
        kernel_page_size: Tokens per kernel page, resolved by the caller
            from the kernel registry (``kernel_page_sizes.py``) and the
            group's block granularity.
        """
        self.device = config.device
        self.dtype = config.dtype
        self.is_draft = bool(config.is_draft)
        self.spec_num_tokens = max(int(config.speculative_num_draft_tokens or 1), 1)
        self.max_context_len = int(config.context_len)
        if kernel_page_size <= 0:
            raise ValueError(
                f"kernel_page_size must be positive, got {kernel_page_size}"
            )
        self.kernel_page_size = int(kernel_page_size)
        self.max_num_pages = ceil_div(self.max_context_len, self.kernel_page_size)
        self.num_qo_heads = spec.num_attention_heads // spec.attn_tp_size
        self.num_kv_heads = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        self.head_dim = spec.head_dim
        self._init_pool_binding()
        # Persistent decode buffers (``init_cuda_graph_state``) and the cached
        # per-bs metadata views over them (each leaf's ``_decode_views``).
        self.page_table_buf: torch.Tensor | None = None
        self.seq_lens_buf: torch.Tensor | None = None
        self._decode_views_by_bs: dict[int, Any] = {}
        # Draft-tree verify inputs; unset for chains and for draft leaves.
        self.tree_verify: TreeVerifyInputs | None = None
        # Draft-tree lane inputs; set on the drafter's leaves only.
        self.tree_draft: TreeDraftInputs | None = None
        # Draft-tree verify: committed keys per request, the cascade's prefix.
        self.tree_prefix_lens_buf: torch.Tensor | None = None
        # A cache dealt over owners: the prefill reads of its cached prefix,
        # from the first _prepare_prefix_history; None reads this rank's cache.
        self._prefix_history: PrefixHistoryGather | None = None

    def tree_support(self) -> TreeSupport:
        name = type(self).__name__
        return TreeSupport(
            verify_blocker=f"{name} has no tree verify path; use --attention-backend trtllm (MLA: trtllm_mla or tokenspeed_mla)",
            draft_blocker=f"{name} has no tree lane path; use --drafter-attention-backend trtllm (MLA: trtllm_mla or tokenspeed_mla)",
        )

    def bind_tree_verify(self, inputs: TreeVerifyInputs) -> None:
        self.tree_verify = inputs

    def bind_tree_draft(self, inputs: TreeDraftInputs) -> None:
        self.tree_draft = inputs

    @property
    def tree_lane_step_active(self) -> bool:
        return self.tree_draft is not None and self.tree_draft.active

    def _refresh_tree_prefix(self, bs: int, verify_seq_lens: torch.Tensor) -> None:
        """Publish the verify cascade's prefix (``verify_seq_lens`` minus the
        window) when a tree is bound; ``verify_seq_lens`` is already clamped
        to the window width."""
        if self.tree_verify is not None:
            torch.sub(
                verify_seq_lens[:bs],
                self.tree_verify.num_nodes,
                out=self.tree_prefix_lens_buf[:bs],
            )

    def _tree_lane_rows(self, bs: int) -> TreeCascadeRows | None:
        """The drafting lanes' cascade while a lane forward runs, else None."""
        if not self.tree_lane_step_active:
            return None
        return self.tree_draft.cascade_rows(self, bs)

    def _tree_verify_rows(
        self, bs: int, q_len: int, page_table: torch.Tensor, seq_lens: torch.Tensor
    ) -> TreeCascadeRows | None:
        """The verify cascade when a tree is bound and this forward verifies
        (``q_len > 1``), else None; ``seq_lens`` include the window.

        A narrower verify (``q_len`` below the window,
        ``EagleHarness.decode_graph_query_capacities``) forwards each request's
        first ``q_len`` nodes, which see no later node; the window keys past
        them, never written this round, are masked out. Several requests' rows
        lead the mask words request-major (EAGLE-Harness's narrow verify).

        Raises:
            ValueError: a verify this leaf does not declare exact: several
                requests' narrower rows (``packed_tree_verify_supported``),
                or a one-row verify, each request's root alone
                (``root_verify_decode_supported``; a leaf that declares it
                decodes the root over ``_tree_root_seq_lens``).
        """
        if self.tree_verify is None:
            return None
        name = type(self).__name__
        if q_len == 1 and bs > 0 and not self.root_verify_decode_supported():
            raise ValueError(
                f"{name} has no exact one-row tree verify (the root alone): "
                "root_verify_decode_supported() is False"
            )
        if q_len <= 1:
            return None
        nodes = self.tree_verify.num_nodes
        if q_len != nodes and bs != 1 and not self.packed_tree_verify_supported():
            raise ValueError(
                f"a {q_len}-row verify of a {nodes}-node window takes one "
                f"request, not {bs}: {name}.packed_tree_verify_supported() is False"
            )
        return TreeCascadeRows(
            page_table=page_table,
            seq_lens=seq_lens,
            prefix_lens=self.tree_prefix_lens_buf[:bs],
            mask=self.tree_verify.mask[: bs * q_len],
            rows=q_len,
            window=nodes,
        )

    def _tree_root_seq_lens(self, bs: int, q_len: int) -> torch.Tensor | None:
        """A one-row verify's key lengths when a tree is bound: each request
        verifies its root alone (an EAGLE-Harness W=0 round), which sees the
        committed prefix and itself, not the window keys past it (never
        written that round); else None. ``seq_lens`` include the window.
        ``_tree_verify_rows`` refuses the verify where the leaf does not
        declare it (``root_verify_decode_supported``)."""
        if self.tree_verify is None or q_len != 1:
            return None
        return self.tree_prefix_lens_buf[:bs] + 1

    # ------------------------------------------------------------------
    # Static shape / lifecycle
    # ------------------------------------------------------------------

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        # Graph buffers and views return with init_cuda_graph_state.
        self.page_table_buf = None
        self.seq_lens_buf = None
        self.tree_prefix_lens_buf = None
        self._decode_views_by_bs = {}
        # Its gathers read the previous pool's layers.
        self._prefix_history = None

    def configure_runtime(self, **kwargs) -> None:
        """Post-load configuration hook (e.g. sliding window sizes)."""

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        """Allocate static buffers the breakable prefill graphs bake; most
        leaves keep attention eager at the break points and need none."""

    @property
    def verify_floor(self) -> int:
        """Minimum per-request cache seq_len decode metadata must present.

        The target's verify window spans ``seq - N .. seq - 1`` so its
        requests need ``seq_len >= N``; plain decode and drafts have floor 1,
        where the clamp is the identity.
        """
        return self.spec_num_tokens if not self.is_draft else 1

    @property
    def block_decode_active(self) -> bool:
        """DFLASH/DSpark block draft: every decode forward runs a whole
        non-causal block of ``spec_num_tokens`` positions per request."""
        return self.draft_block_decode and self.spec_num_tokens > 1

    @property
    def block_decode_expansion(self) -> int:
        """Decode metadata entries materialized per request in the persistent
        buffers.

        ``spec_num_tokens`` under block decode: one entry per block position,
        because each position carries its own length (the block-end length for
        a non-causal block, backed off per position for a causal one) and the
        drafter rewrites those lengths in-graph
        (:meth:`fill_block_decode_seq_lens`), so they must exist as storage.
        Otherwise 1: plain decode and a vanilla MTP draft have one position
        per request, and target verify derives its causal per-position
        lengths at forward time from the request's single entry. Leaves that
        keep one entry per request even under block decode (FlashMLA,
        TRT-LLM MLA: they repeat it across the block's queries at forward
        time) override this to 1 together with ``fill_block_decode_seq_lens``.
        """
        return self.spec_num_tokens if self.block_decode_active else 1

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def init_cuda_graph_state(self, max_bs: int) -> None:
        """Allocate the persistent decode buffers for
        ``max_bs * block_decode_expansion`` metadata entries. Runs
        unconditionally at wrapper construction, enforce-eager included: the
        unified refresh serves eager decode from the same buffers. A leaf
        with more persistent decode state extends this (``super()`` first).
        """
        entries = max_bs * self.block_decode_expansion
        # The router hands this leaf [bs, max_num_pages] tables (context_len
        # already carries the spec-verify overshoot); null page 0 is the
        # padding contract's dereferenceable dummy.
        self.page_table_buf = torch.zeros(
            (entries, self.max_num_pages), dtype=torch.int32, device=self.device
        )
        # Own the cache-seqlens buffer; every refresh copies the live lengths
        # in, so graph state never depends on a shared mutable tensor. Under
        # block decode the drafter fills it in-graph; seed the block width so
        # any pre-broadcast read stays in range.
        self.seq_lens_buf = torch.full(
            (entries,),
            self.spec_num_tokens if self.block_decode_active else 0,
            dtype=torch.int32,
            device=self.device,
        )
        self.tree_prefix_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        # Buffers were (re)allocated: cached per-bs views must rebuild.
        self._decode_views_by_bs = {}

    @abstractmethod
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
        """Build extend/mixed (or idle warmup) metadata.

        Args:
            bs: Requests in the batch (extend requests first, then any decode
                requests).
            num_extends: Leading extend requests; ``bs`` for a pure extend.
            seq_lens: ``[>= bs]`` total cache lengths after this step.
            page_table: ``[bs, max_num_pages]`` kernel page table,
                batch-ordered and padded (request i is batch position i).
            forward_mode: EXTEND, MIXED or IDLE; a DECODE call is a contract
                violation (decode metadata is :meth:`refresh_decode_metadata`).
            extend_*: ``[>= num_extends]`` per-request new-token / prefix
                lengths with their pinned host mirrors (empty on idle warmup).
            extend_with_prefix: Whether any extend request continues a cached or
                chunked prefix (some ``extend_prefix_lens`` entry is non-zero);
                leaves that size ragged-vs-paged prefill metadata read it.
            query_shard: The rows of the extend span this rank computes under
                query context parallelism, or ``None`` when every rank computes
                every row. Every length above describes the whole span; a leaf
                without a gathered-history extend arm calls
                :func:`reject_query_shard`.
            page_table_cpu: Host mirror of ``page_table``'s extend rows
                (``[num_extends, cols]`` int32 kernel pages, unpadded) when the
                forward is sharded, or when this leaf's group is KVP
                page-sharded and the forward extends a prefix or is a pure
                extend; else ``None``. The only host-side table a leaf sees:
                the sharded extend arm and the KVP prefix-chunk gather count
                how many history rows each page owner holds from it, so the
                gather's per-rank split never waits on the device, and the DSA
                leaf bounds the index pages each rank owns from it.
        """

    @abstractmethod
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
        """The single decode metadata path — eager decode and graph replay.

        Copies ``seq_lens`` (clamped to :attr:`verify_floor`) and
        ``page_table`` into the persistent buffers in place and points
        ``forward_decode_metadata`` at the pointer-stable per-bs views over
        them. Requests in ``[actual_bs, bs)`` are padding (already null pages in
        ``page_table``, seq_len 1 in ``seq_lens``); ``actual_bs == 0`` is the
        idle replay and the capture seeding.

        Args:
            bs: Requests to prepare (the padded graph batch under replay).
            actual_bs: Live requests.
            seq_lens: ``[>= bs]`` live cache lengths.
            page_table: ``[bs, max_num_pages]`` kernel page table for these
                requests, batch-ordered and padded.
            num_extends: Leading extend requests of a MIXED round whose decode
                half this refresh describes; 0 for pure decode.
            for_graph_replay: A graph is in play (live replay or the capture
                seeding). Branch on it only for graph-mechanics asymmetries
                a shared in-place refresh cannot express.
        """

    def validate_cache_group_read_range(
        self, cache_pool: CachePool, group_id: str
    ) -> None:
        """Check a leaf-specific read index limit for the group bound by its router."""

    def decode_buffer_targets(
        self, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The ``(seq_lens, page_table)`` buffer views a decode refresh copies into.

        A leaf whose :meth:`refresh_decode_metadata` is exactly those two
        copies (seq_lens clamped to :attr:`decode_seq_lens_floor`) followed
        by :meth:`publish_decode_metadata` returns them, so the router can
        produce its disjoint buffers together with the group tables. A leaf
        with any other refresh returns None and refreshes itself.

        Args:
            bs: Requests to prepare (the padded graph batch under replay).
        """
        return None

    @property
    def decode_buffer_repeat(self) -> int:
        """Row replication factor when copying into :meth:`decode_buffer_targets`.

        Plain decode and causal block drafts keep one row per request (1).
        Non-causal block drafts replicate each request's page-table row and
        length across its ``block_decode_expansion`` positions.
        """
        return 1

    @property
    def decode_seq_lens_floor(self) -> int:
        """The minimum the router clamps ``seq_lens`` to before copying them
        into :meth:`decode_buffer_targets`. Decode ``seq_lens`` are at least
        1 (padding rows replay at 1), so 1 copies them unchanged."""
        return 1

    def publish_decode_metadata(
        self, bs: int, seq_lens: torch.Tensor, *, num_extends: int
    ) -> None:
        """The rest of :meth:`refresh_decode_metadata` once the router has
        filled :meth:`decode_buffer_targets`; arguments as there."""
        raise NotImplementedError(
            f"{type(self).__name__} returns no decode_buffer_targets"
        )

    def init_forward_metadata_capture_cuda_graph(
        self, bs: int, seq_lens: torch.Tensor, page_table: torch.Tensor, **kwargs
    ) -> None:
        """Capture seeding: the idle refresh over the same buffers replay
        refreshes. Override only for a kernel-imposed capture asymmetry."""
        self.refresh_decode_metadata(
            bs, 0, seq_lens, page_table, for_graph_replay=True, **kwargs
        )

    def preallocate_history_gather_workspace(self, max_model_len: int) -> int:
        """A leaf without the sharded extend arm reserves nothing; the router
        sums its leaves and the registry checks the total against the plan."""
        del max_model_len
        return 0

    def adopt_history_gather_workspace(self, workspace: HistoryGatherWorkspace) -> None:
        """A leaf without the sharded extend arm has nothing to gather into."""
        del workspace

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        """Publish a drafter's in-graph seq_lens edits into this leaf's own
        cache-seqlens buffer (one token per request per step)."""
        buf = self.decode_seq_lens_buffer
        bs = seq_lens.shape[0]
        buf[:bs].copy_(seq_lens[:bs])

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        """Publish a multi-depth MTP drafter's re-anchored window: every depth
        re-runs ``spec_num_tokens`` rows per request ending at ``frontier``
        (``[bs]`` committed lengths), in-graph.

        The decode kernels derive each row's causal bound from the request's
        single cache length, so for most leaves this is the same seq_lens
        edit as :meth:`advance_draft_forward_metadata`. A leaf holding
        per-row decode metadata (DSA's per-token indexer rows) re-expands it
        to the k-row shape here instead.
        """
        self.advance_draft_forward_metadata(frontier)

    def fused_block_length_buffers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """The per-position and optional per-request targets for fused DFLASH.

        A leaf opts in only if broadcasting the clamped end to these buffers
        covers every effect of its block length update. Other leaves keep
        their own update, including any scheduling or sharding metadata.
        """
        return None

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        """DFLASH: broadcast each request's block-end length to its
        ``block_decode_expansion`` materialized entries (uniform, non-causal),
        clamped to the block width and the context limit."""
        expansion = self.block_decode_expansion
        self.decode_seq_lens_buffer[: bs * expansion].view(bs, expansion).copy_(
            block_seq_lens[:bs]
            .clamp(self.spec_num_tokens, self.max_context_len)
            .unsqueeze(1)
        )

    @property
    def decode_seq_lens_buffer(self) -> torch.Tensor:
        """The persistent cache-seqlens buffer decode metadata views."""
        return self.seq_lens_buf

    @contextmanager
    def override_num_extends(self, num_extends: int):
        """Temporarily override the decode-request slice discriminator (MLA
        family: drafter step 0 slices ``[num_extends:]``, step 1+ ``[0:]``).
        Default no-op for leaves with separate prefill/decode slots."""
        yield

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        return False

    def set_request_slots(self, req_pool_indices: torch.Tensor) -> None:
        """Publish this forward's ``[bs]`` request-pool slots (batch order).

        The one side channel beyond ``page_table`` / ``seq_lens``: a leaf that
        owns per-request side state indexed by pool slot (DSA's KPool tails)
        reads it; paged KV leaves need nothing but the table. The router
        calls this after every metadata build (extend init, decode refresh,
        capture seeding), before the model runs. Default: no-op.
        """
        del req_pool_indices

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @abstractmethod
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool: CachePool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        """Decode attention over the current ``forward_decode_metadata``; the
        prologue has already written this forward's KV rows."""

    @abstractmethod
    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool: CachePool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        """Extend attention over the current extend metadata; the prologue has
        already written this forward's KV rows."""

    def forward_extend_chunked(self, *args, **kwargs):
        """DeepSeek's chunked prefix replay (MLA family); others never call it."""
        raise NotImplementedError(
            f"{type(self).__name__} has no chunked prefix-replay prefill"
        )

    def _prepare_prefix_history(
        self,
        chunk_kv_indices_list: Sequence[torch.Tensor],
        *,
        page_table_cpu: torch.Tensor | None,
        chunk_bounds_cpu: torch.Tensor,
    ) -> None:
        """Record a prefill forward's prefix-chunk loops for
        :meth:`read_prefix_history`.

        A leaf declaring ``supports_mla_dcp`` calls this from its prefill metadata
        init with the loops it cut (``chunk.build_chunked_prefill_metadata_arrays``);
        while its cache is local this does nothing.

        Args:
            chunk_kv_indices_list: Each loop's ``[rows]`` virtual slots.
            page_table_cpu: ``[requests, columns]`` host kernel-page table of
                the extend requests; required when the cache is dealt over
                owners and there are loops.
            chunk_bounds_cpu: ``[loops + 1, requests]`` host prefix positions
                delimiting exactly the same loops as the slot indices.
        """
        if self._prefix_history is None:
            # A leaf deals every layer's pages the same way.
            placement = self.cache_placement(None)
            if placement is None:
                return
            self._prefix_history = PrefixHistoryGather.on_history_groups(
                placement, page_size=self.kernel_page_size
            )
        self._prefix_history.prepare(
            chunk_kv_indices_list,
            page_table_cpu=page_table_cpu,
            chunk_bounds_cpu=chunk_bounds_cpu,
        )

    def read_prefix_history(
        self,
        pool: CachePool,
        layer: PagedAttention,
        chunk_kv_indices_list: Sequence[torch.Tensor],
        *,
        dst_dtype: torch.dtype,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """The latent and RoPE keys of ``layer`` at every prefix-chunk loop's
        virtual slots (``chunked_prefill_metadata``), one pair per loop in
        loop order, for DeepSeek's chunked prefix replay (MLA family).

        A local cache is read in place; one dealt over owners is gathered
        from them as :meth:`_prepare_prefix_history` recorded.
        """
        if self._prefix_history is not None:
            return self._prefix_history.read(
                pool, layer, chunk_kv_indices_list, dst_dtype=dst_dtype
            )
        if self.cache_placement(layer) is not None:
            raise NotImplementedError(
                f"{type(self).__name__} deals history pages over owners but "
                "prepared no prefix read (_prepare_prefix_history)"
            )
        return (
            pool.get_mla_kv_buffer(layer, slots, dst_dtype)
            for slots in chunk_kv_indices_list
        )


class PagedMLABackend(PagedAttentionBackend):
    """An MLA leaf: extend requests lead, decode requests follow them."""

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

    def validate_cache_group_read_range(
        self, cache_pool: CachePool, group_id: str
    ) -> None:
        # Prefix chunks expand virtual pages into int32 indices before the KVP gather.
        cache_pool.validate_int32_read_slots(
            group_id, self.kernel_page_size, consumer="MLA prefill"
        )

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
        self._init_forward_metadata(
            self._init_prefill_metadata,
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
        )

    def init_forward_metadata_without_prefix_loops(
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
    ) -> None:
        """:meth:`init_forward_metadata` for an owner that never runs the dense
        chunked-prefix path (a sparse leaf's delegate): the prefill metadata
        carries no prefix loops (:meth:`_init_prefill_lengths`)."""
        self._init_forward_metadata(
            self._init_prefill_lengths,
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
        )

    def _init_forward_metadata(
        self,
        init_prefill: Callable[..., None],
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
    ) -> None:
        reject_query_shard(query_shard, type(self).__name__)
        if not (forward_mode.is_extend_or_mixed() or forward_mode.is_idle()):
            raise RuntimeError(
                f"{type(self).__name__} decode metadata goes through "
                "refresh_decode_metadata; init_forward_metadata only serves "
                f"extend/mixed ({forward_mode})"
            )
        if forward_mode.is_extend_or_mixed():
            init_prefill(
                seq_lens=seq_lens[:num_extends],
                extend_prefix_lens=extend_prefix_lens[:num_extends],
                extend_prefix_lens_cpu=extend_prefix_lens_cpu[:num_extends],
                extend_seq_lens=extend_seq_lens[:num_extends],
                extend_seq_lens_cpu=extend_seq_lens_cpu[:num_extends],
                extend_with_prefix=extend_with_prefix,
                page_table=page_table[:num_extends],
                page_table_cpu=page_table_cpu,
            )
        # A target's mixed/idle decode requests refresh here; a draft's in its wrapper.
        if forward_mode.is_idle() or (forward_mode.is_mixed() and not self.is_draft):
            self.refresh_decode_metadata(
                bs, bs, seq_lens, page_table, num_extends=num_extends
            )

    @abstractmethod
    def _init_prefill_metadata(
        self,
        *,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        page_table: torch.Tensor,
        page_table_cpu: torch.Tensor | None,
    ) -> None:
        """Build the prefill metadata of the leading extend requests."""

    def _init_prefill_lengths(
        self,
        *,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        page_table: torch.Tensor,
        page_table_cpu: torch.Tensor | None,
    ) -> None:
        """:meth:`_init_prefill_metadata` without the prefix-chunk loops, which
        only the dense chunked-prefix path reads; a leaf that serves as a
        sparse leaf's delegate implements it."""
        raise NotImplementedError(
            f"{type(self).__name__} builds no prefill metadata without prefix loops"
        )

    @contextmanager
    def override_num_extends(self, num_extends: int):
        assert self.forward_decode_metadata is not None
        prev = self.forward_decode_metadata.num_extends
        self.forward_decode_metadata.num_extends = num_extends
        try:
            yield
        finally:
            self.forward_decode_metadata.num_extends = prev
