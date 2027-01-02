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

"""The runner-facing attention backend contract.

An ``AttentionBackend`` is what ``ForwardStepRunner`` / ``ModelExecutor`` /
``PrefillGraph`` talk to: it receives the scheduler bridge's per-group
``block_tables`` (raw scheduler blocks, batch-ordered) on every metadata
call and answers the model's ``forward``. Three kinds of node implement it:

* ``CacheGroupRouter`` — the paged-KV composite that maps blocks to kernel
  pages once and fans out to ``PagedAttentionBackend`` leaves (``paged.py``);
* composites that wrap a router next to a state consumer (hybrid GDN/KDA,
  Inkling's conv columns, MSA's sparse layers);
* block consumers that read raw tables of their own state groups (Mamba /
  KDA state paging, DeepSeek V4.1's bespoke multi-group backend).

``block_tables`` is always a complete mapping — the runner synthesizes
placeholder tables for capture, idle and warmup — so no implementation
carries a "no tables" arm. Padding is the consumer's job: requests in
``[actual_bs, bs)`` are dummies it must route to the null page itself.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import torch

from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
from tokenspeed.runtime.execution.slot_state import (
    pack_slot_rows,
    slot_state_image_bytes,
    unpack_slot_rows,
)
from tokenspeed.runtime.layers.attention.backends.support import (  # noqa: F401
    CudaGraphSupport,
    TreeSupport,
    resolve_cuda_graph_support,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
        TreeDraftInputs,
        TreeVerifyInputs,
    )
    from tokenspeed.runtime.layers.attention.backends.remote_cache import (
        RemoteCacheAdmission,
    )
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.dcp.cache import (
        HistoryGatherWorkspace,
    )
    from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention
    from tokenspeed.runtime.pd.utils import StepCounter


ModelBindingT = TypeVar("ModelBindingT")


@dataclass(frozen=True)
class PrefillRequestLayout:
    """Host request lengths for the extend prefix of one forward.

    These immutable host integers describe the scheduler's input, before
    query sharding or graph padding. Decode rows use the forward's explicit
    decode width. No device-to-host copy is allowed when constructing this view.
    """

    input_lengths: tuple[int, ...]
    prefix_lengths: tuple[int, ...]

    @classmethod
    def from_cpu_lengths(
        cls,
        num_extends: int,
        input_lengths: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> PrefillRequestLayout:
        """Copy the active extend prefix of CPU integer mirrors into a view."""
        if num_extends < 0:
            raise ValueError("num_extends must be nonnegative")
        for lengths in (input_lengths, prefix_lengths):
            if (
                lengths.device.type != "cpu"
                or lengths.ndim != 1
                or lengths.dtype not in (torch.int32, torch.int64)
                or lengths.numel() < num_extends
            ):
                raise ValueError(
                    "Prefill request layout requires CPU integer length mirrors"
                )
        inputs = tuple(input_lengths[:num_extends].tolist())
        prefixes = tuple(prefix_lengths[:num_extends].tolist())
        if any(value < 0 for value in (*inputs, *prefixes)):
            raise ValueError("Prefill request lengths must be nonnegative")
        return cls(inputs, prefixes)


@dataclass(frozen=True)
class DecodeKVView:
    """The paged cache and decode metadata one layer's decode attention reads.

    For a kernel that runs this layer's decode attention inside a larger
    launch instead of through the backend's ``forward``.
    """

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    max_seqlen_k: int


@dataclass(frozen=True)
class DraftStepTargets:
    """Where one captured DFLASH block step's lengths and cache slots go.

    ``dflash_prepare_decode`` writes them in its own launch. Each request's
    block-end length is clamped to ``[min_seq_len, max_context_len]``.
    """

    decode_seq_lens: torch.Tensor  # int32, one length per block position
    request_lens: torch.Tensor | None  # int32, one length per request
    min_seq_len: int
    max_context_len: int
    decode_locs: torch.Tensor  # int64, one cache slot per block position
    page_table: torch.Tensor  # int32 [requests, pages], batch-ordered
    page_size: int


@dataclass
class SparseTopKShare:
    """The sparse indexer's selection shared across one forward's layers.

    Sparse attention (GLM DSA, Qwen4-Exp QSA) selects the KV positions each
    query row attends to with an indexer; a model may declare layers that
    carry no indexer and reuse the previous indexer layer's selection
    (``indexer_types == "shared"``), and an MTP head may reuse the target's
    selection for its draft steps. The indexer layer that computes a
    selection publishes it here; the consumers read it. It is the sparse
    kernels' per-forward metadata, so it lives on the backend like the rest
    — as scratch outside the graph-guarded metadata slots — and the node
    clears it when it builds the next forward's metadata; between draft
    steps the drafter carries it across explicitly.

    ``prefill`` covers the extend rows, ``decode`` the decode rows (or the
    verify window); each family stores its own record type. ``qsa_metadata``
    holds QSA's layer-invariant row geometry so it is built once per forward;
    ``qsa_selection`` retains its logical candidates alongside physical slots.
    ``qsa_draft_rows`` memoizes the logical inputs for narrowed draft attention.
    ``write_slots`` holds the KVP-local write slots the layers resolved from
    the round's virtual write slots (``placement.resolve_write_slots``).
    """

    prefill: Any | None = None
    decode: Any | None = None
    qsa_metadata: Any | None = None
    qsa_selection: Any | None = None
    qsa_draft_rows: Any | None = None
    write_slots: list = field(default_factory=list)

    def clear(self) -> None:
        self.prefill = None
        self.decode = None
        self.clear_qsa()
        self.write_slots = []

    def clear_qsa(self) -> None:
        """Drop QSA inputs while keeping the physical slots carried to another step."""
        self.qsa_metadata = None
        self.qsa_selection = None
        self.qsa_draft_rows = None


class CachePoolBinding:
    """A node's bound cache pool."""

    def warmup_prefill_kernels(self) -> None:
        """Compile prefill kernels the startup's dummy extends never reach.

        Runs inside ``kernel_warmup`` after those extends, so it must leave
        the cache and every request's state unchanged. Default: warm the
        composed nodes; a leaf has none."""
        for child in self.child_backends():
            child.warmup_prefill_kernels()

    def warmup_decode_kernels(self) -> None:
        """Compile decode kernels only a round with live requests runs.

        Capture and the dummy decodes run padding rows alone, so a node's
        per-round work on live rows (paging, commits) first runs on a served
        batch. Runs inside ``kernel_warmup``; it must leave the cache and
        every request's state unchanged. Default: warm the composed nodes;
        a leaf has none."""
        for child in self.child_backends():
            child.warmup_decode_kernels()

    def preallocate_prefill_workspace(self, pool_options: object | None = None) -> int:
        """Allocate recipe-budgeted Prefill storage; options belong to its owner."""
        return sum(
            child.preallocate_prefill_workspace(pool_options)
            for child in self.child_backends()
        )

    @property
    def prefill_kv_capacity(self) -> int:
        """Maximum summed prefill KV rows supported by fixed workspace; 0 if unbounded."""
        capacities = [child.prefill_kv_capacity for child in self.child_backends()]
        return min((capacity for capacity in capacities if capacity), default=0)

    #: Slot-sized tensors a retraction image leaves out (``SlotStateExporter``):
    #: none by default; a node that keeps some names them.
    token_derived_slot_state: tuple[str, ...] = ()
    constant_slot_state: tuple[str, ...] = ()

    def _init_pool_binding(self) -> None:
        self.cache_pool: CachePool | None = None

    def child_backends(self) -> tuple[CachePoolBinding, ...]:
        """The nodes this one composes (graph support, pointer walk, binding); leaves: ()."""
        return ()

    def mask_draft_write_locations(self, missing: torch.Tensor) -> None:
        """Route unavailable MTP history rows to the padding slot in every cache group."""
        for backend in self.child_backends():
            backend.mask_draft_write_locations(missing)

    def replay_retirement_enabled(self) -> bool:
        """Whether the host must order request-exit replay before cache reuse."""
        return any(
            backend.replay_retirement_enabled() for backend in self.child_backends()
        )

    def prepare_pending_recurrent_state(
        self, slots: torch.Tensor, frontier: torch.Tensor, *, allow_defer: bool
    ) -> None:
        """Order pending recurrent reads before this forward's state consumers."""
        for backend in self.child_backends():
            backend.prepare_pending_recurrent_state(
                slots, frontier, allow_defer=allow_defer
            )

    def prepare_recurrent_state_acceptance(
        self, stopped: torch.Tensor, frontier: torch.Tensor, *, allow_defer: bool
    ) -> None:
        """Bind stop-truncated completion facts before accepted-state commit."""
        for backend in self.child_backends():
            backend.prepare_recurrent_state_acceptance(
                stopped, frontier, allow_defer=allow_defer
            )

    def set_verify_query_width(self, rows_per_request: int | None) -> None:
        """The rows per request this round's verify graph forwards (``None``:
        the full window), set after the decode metadata refresh; state
        backends whose commit reads per-row verify outputs keep it."""
        for backend in self.child_backends():
            backend.set_verify_query_width(rows_per_request)

    def root_verify_decode_supported(self) -> bool:
        """Whether a one-row tree verify (each request verifies its root
        alone: an EAGLE-Harness W=0 round) is exact on every node: a paged
        leaf must decode the root over the committed prefix alone, not the
        window keys past it (``PagedAttentionBackend._tree_root_seq_lens``).
        A leaf supports it only where it says so."""
        children = self.child_backends()
        return bool(children) and all(
            backend.root_verify_decode_supported() for backend in children
        )

    def packed_tree_verify_supported(self) -> bool:
        """Whether a tree verify of several requests may forward each
        request's leading ``R`` window rows, request-major (as EAGLE-Harness's
        narrow verify gathers them), on every node: a leaf must read no
        per-token decode input but the ids, positions (M-RoPE too), n-gram
        inputs and the tree's mask words and parents, which the drafter
        gathers. A leaf supports it only where it says so."""
        children = self.child_backends()
        return bool(children) and all(
            backend.packed_tree_verify_supported() for backend in children
        )

    def materialize_recurrent_state(self, slots: torch.Tensor | None) -> None:
        """Replay unique device slots, or all rows when slots is None."""
        for backend in self.child_backends():
            backend.materialize_recurrent_state(slots)

    def fixed_workspace_bytes(self) -> int:
        """Return recipe-reserved workspace bytes, excluding the shared arena.

        Stateless leaves return zero. Owners add their allocations to the
        children's total, without counting graph metadata or arena views.
        """
        return sum(child.fixed_workspace_bytes() for child in self.child_backends())

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        """Raise if this node or any child cannot rebind to ``cache_pool``."""
        for backend in self.child_backends():
            backend.validate_cache_pool(cache_pool)

    def set_cache_pool(self, cache_pool: CachePool) -> None:
        """Bind: every node agrees, then the children publish, then this node."""
        self.validate_cache_pool(cache_pool)
        self._bind(cache_pool)

    def _bind(self, cache_pool: CachePool) -> None:
        for backend in self.child_backends():
            backend._bind(cache_pool)
        self._publish_cache_pool(cache_pool)

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        """A node's own binding work: read the old pool before super(), use the new one after."""
        self.cache_pool = cache_pool

    def cache_placement(self, layer: PagedAttention) -> CachePlacement | None:
        """Return logical-slot ownership, or None for local/replicated storage."""
        return None

    def can_prepare_cached_extend(self, layer: PagedAttention) -> bool:
        """Whether to prepare a query-only cached extend, including its warmup."""
        return False

    def decode_kv_view(
        self, layer: PagedAttention, token_to_kv_pool
    ) -> DecodeKVView | None:
        """``layer``'s decode cache view (:class:`DecodeKVView`), or None when
        this backend's decode needs more than the cache and metadata (block
        or per-tensor scales, a split schedule, another kernel family)."""
        return None

    def takes_owned_decode_topk(self, layer: PagedAttention) -> bool:
        """Whether ``layer``'s sparse decode takes this rank's share of the
        top-k as local cache slots (``topk_owned``) instead of the whole
        selection as scheduler slots."""
        return False

    def projects_decode_values(
        self,
        layer: PagedAttention,
        *,
        tokens: int,
        topk: int,
        q_len_per_req: int,
        value_head_dim: int,
        gated: bool,
    ) -> bool:
        """Whether ``layer``'s sparse decode of ``tokens`` rows over the whole
        ``topk`` selection applies a ``value_projection`` it is given (its
        latent's per-head value projection and gate) as it merges."""
        return False

    def dcp_decode_query_rider(
        self, layer: PagedAttention, q: torch.Tensor
    ) -> torch.Tensor | None:
        """Bytes of ``q`` for an owned decode top-k's score gather to carry
        to ``layer``'s sparse decode (``gathered_query``), or None where
        that decode gathers its query itself."""
        return None

    def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
        """Whether ``layer``'s reads apply the per-tensor scales its FP8 cache
        was written at (``PagedAttention.fp8_kv_scales``)."""
        return False

    def gates_decode_output(self, layer: PagedAttention) -> bool:
        """Whether ``forward_decode`` for ``layer`` takes
        ``rmsnorm_output_gate`` and returns the gated output: from the store
        of a kernel that can gate, else by running the separate op itself
        (:meth:`PagedAttention.attend`)."""
        return False

    def query_dtype(
        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
    ) -> torch.dtype:
        """The dtype ``layer``'s attention reads its query in this forward,
        which the GQA prologue returns it in so no separate cast runs."""
        return activation

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter)
    # ------------------------------------------------------------------

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        """This node's own per-slot rows a retraction snapshot images.

        Backend-private state keyed by ``req_pool_index`` -- a recurrent
        ring, a partial index pool not yet in a page -- is the exception
        (``AGENTS.md``); a backend that keeps some lists it here, in a fixed
        order, so a restore carries it with the pages. Paged state is in
        cache groups and never listed. A node lists its own rows only; the
        tree is flattened by :meth:`slot_state_exporters`. A leaf's default
        is empty.
        """
        del slot
        return []

    def bind_request_stop_flags(self, stopped: torch.Tensor) -> None:
        """Share the request-end stop flags with the nodes that read them.

        ``stopped`` is ``RuntimeStates.stopped``, one bool per request slot.
        The sampling epilogue sets it in the forward that ends a request,
        before the decode commit runs. The executor binds it once; its storage
        lives as long as the executor. Broadcast to child backends; a node
        whose commit leaves no deferred state ignores it.
        """
        for child in self.child_backends():
            child.bind_request_stop_flags(stopped)

    def bind_execution_slots(self, execution_slots: torch.Tensor) -> None:
        """Bind the per-row device INT64 execution slots buffer; broadcast to children."""
        for child in self.child_backends():
            child.bind_execution_slots(execution_slots)

    def reset_execution_workspace(
        self, execution_slots: torch.Tensor, *, stream: torch.Stream
    ) -> None:
        """Clear execution-slot workspace for fresh rows on ``stream``; broadcast to children."""
        for child in self.child_backends():
            child.reset_execution_workspace(execution_slots, stream=stream)

    def fold_deferred_state(
        self, state_folds: Mapping[str, torch.Tensor], *, stream: torch.Stream
    ) -> None:
        """Fold retraction victims' deferred decode state into their live blocks.

        ``state_folds`` maps each State group id in
        ``deferred_decode_state_groups`` to an ``(n, 2)`` int32 CPU tensor of
        (page id, execution slot). The data plane calls this on
        ``stream`` ahead of the plan's stores, device copies, zeroing and
        forward. Broadcast to child backends; a node whose pages always hold
        complete state does nothing.
        """
        for child in self.child_backends():
            child.fold_deferred_state(state_folds, stream=stream)

    def reset_request_workspace(
        self, request_slots: torch.Tensor, *, stream: torch.Stream
    ) -> None:
        """Clear the slot-keyed working state a slot's previous owner left.

        ``request_slots`` holds the device indices of the slots that start
        serving a new admission: at its first forward
        (``RuntimeStates.bind_stop_criteria``) and, for a prompt computed on
        another node, already at its landing, which a retraction may follow
        before any forward. The executor calls this on ``stream`` ahead of
        both. Broadcast to child backends; a node without such state does
        nothing. KDA clears the accepted-record counts of an owner whose end
        the device did not see (an abort, a finish decided on the host).
        """
        for child in self.child_backends():
            child.reset_request_workspace(request_slots, stream=stream)

    def deferred_decode_state_groups(self) -> frozenset[str]:
        """State groups whose decode state reaches the live block only when
        this node commits it at a request's end or a retraction.

        A retraction's plan lists its victims' live blocks in such a group for
        ``fold_deferred_state``, and the scheduler withholds the decoded
        endpoint it publishes there from peers until the data plane
        acknowledges the fold (``ExecutionPlan.state_commit_fence``); local
        readers order behind it on the device. The union over child backends;
        a node whose pages always hold complete state declares none.
        """
        return frozenset().union(
            *(child.deferred_decode_state_groups() for child in self.child_backends())
        )

    def compact_decode_block_table_groups(self) -> frozenset[str]:
        """Return cache groups refreshed directly from compact decode windows.

        Groups listed here skip full-width expansion during pure decode; every
        pure-decode consumer must read the persistent decode table populated by
        ``refresh_decode_metadata`` rather than indexing ``block_tables[gid]``.
        Default: none.
        """
        return frozenset()

    def prepare_incremental_decode_tables(
        self, forward_op, admission_ids
    ) -> Mapping[str, object]:
        """Upload per-slot page-table deltas for eligible pure-decode groups.

        Args:
            forward_op: Active scheduler forward operation.
            admission_ids: Admission ID per request row in ``forward_op``.

        Returns:
            Mapping from cache group ID to its ``SlotBlockTable`` view; empty
            when the backend uses dense or compact-window uploads only.
        """
        del forward_op, admission_ids
        return {}

    def adjust_profile_context(self, context: int, *, verify_width: int) -> int:
        """Choose a representative context compatible with every cache owner."""
        for backend in self.child_backends():
            context = backend.adjust_profile_context(context, verify_width=verify_width)
        return context

    def prepare_profile_blocks(self, blocks, *, prefix_len: int) -> None:
        """Seed recurrent headers outside each synthetic replay's timer."""
        for backend in self.child_backends():
            backend.prepare_profile_blocks(blocks, prefix_len=prefix_len)

    def slot_state_exporters(self) -> tuple[CachePoolBinding, ...]:
        """This node and every node below it, each imaging its own rows.

        The model executor lists these in the blob, so a composite's rows and
        its children's are separate segments laid out once by the Host cache
        executor rather than re-measured at every export.
        """
        exporters = [self]
        for child in self.child_backends():
            exporters.extend(child.slot_state_exporters())
        return tuple(exporters)

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(
        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        # Backend rows are rewritten by every forward and prepared at a PD
        # landing, never keyed by request: always valid, nothing to mark.
        del admission_id
        pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        del admission_id
        unpack_slot_rows(self.slot_state_rows(slot), src, stream)

    def prepare_cache_batch(
        self, request_slots: torch.Tensor, *, num_extends: int, stream: torch.Stream
    ) -> None:
        """Begin KV offloading access for this target batch's request slots.

        Broadcast to child backends; leaves without offloading do nothing.
        Clear last-step read/write mappings, mask null/padded requests, and
        order residency work on stream. This does not allocate history.
        num_extends identifies prefill rows, which offloaded arenas reject.
        """
        for child in self.child_backends():
            child.prepare_cache_batch(
                request_slots, num_extends=num_extends, stream=stream
            )

    def writeback_accepted_kv(self, accept_lengths: torch.Tensor) -> None:
        """Persist accepted KV from offloading compute buffers to Host history.

        Broadcast to child backends; leaves without offloading do nothing.
        Join writeback to the execution stream before publishing completion.
        accept_lengths counts accepted target-input rows, not output tokens.
        """
        for child in self.child_backends():
            child.writeback_accepted_kv(accept_lengths)

    def invalidate_cache_residency(
        self, request_slots: torch.Tensor, *, stream: torch.Stream
    ) -> None:
        """Fence KV offloading work and invalidate reused request-slot tags.

        Broadcast to child backends; leaves without offloading do nothing.
        Reset hot-cache tags, seed state, and LRU on stream. This does not
        erase authoritative history or release scheduler-owned cache blocks.
        """
        for child in self.child_backends():
            child.invalidate_cache_residency(request_slots, stream=stream)

    def prepare_kv_release(self) -> None:
        """Drop transient per-step KV offload references before sleep."""
        for child in self.child_backends():
            child.prepare_kv_release()

    def release_forward_caches(self) -> None:
        """Drop host-side caches of ordinary device allocations built for past
        forwards, before any memory release (weights-only included)."""
        for child in self.child_backends():
            child.release_forward_caches()

    def prefetch_sparse_kv(
        self,
        layer: PagedAttention,
        selection: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Overlap sparse KV offloading loads for this producer's consumers.

        layer identifies the selection producer. Its recipe declares which
        offloaded consumer fields share selection. Load those fields on the
        prefetch stream when overlap is enabled; otherwise do nothing.
        Each consumer must still call prepare_sparse_kv_access to join its
        ready event and publish compute slots before projection/attention.
        """


@dataclass(frozen=True, slots=True)
class GraphCommitBinding:
    """Identify a captured publication by backend generation and bucket."""

    generation: int
    bs: int

    def check_generation(self, generation: int) -> None:
        """Reject a writer whose tables have been replaced."""
        if generation != self.generation:
            raise RuntimeError(
                "GraphStateCommit binding is stale after backend rebind or reset"
            )

    def check_acceptance(self, generation: int, accepted_lengths: torch.Tensor) -> None:
        """Require one final count for each row in the captured bucket."""
        self.check_generation(generation)
        if accepted_lengths.shape != (self.bs,):
            raise ValueError(
                f"expected {self.bs} accepted lengths, got {accepted_lengths.shape}"
            )


class GraphStateCommit(Protocol):
    """A target state commit owned by one captured decode graph."""

    def during_draft(
        self, accepted_lengths: torch.Tensor
    ) -> AbstractContextManager[None]:
        """Record publication from final, unclamped counts. Join before exit.

        The graph covers the whole bucket. Zero counts and padding must not
        publish state. Nothing may read or reuse the records before the join.
        """

    def prepare_replay(self) -> None:
        """Take ownership of refreshed metadata and reject stale graph bindings."""


class AttentionBackend(CachePoolBinding, ABC):
    """The runner-facing contract; see the module docstring.

    A subclass that skips ``__init__`` calls ``_init_pool_binding()`` itself.
    """

    # Cache-group kinds this node consumes from the pool contract (startup
    # validation: every published kind must have a consumer); composites
    # union their children's. Paged backends read rows of either history kind.
    cache_consumer_attn_kinds: frozenset[str] = frozenset(
        {"full_history", "sliding_window"}
    )

    # Whether this side computes a query-context shard of the extend span. The
    # runner reads it to decide whether to hand a side the forward's shard plan:
    # the draft of a sharded target may itself be unsharded, and a backend that
    # cannot attend a shard refuses one (``reject_query_shard``). A subclass that
    # skips ``__init__`` sets it from its config or the child it wraps.
    query_sharded: bool = False

    supports_packed_verify = False
    # ACLGraph backends with device-resident lengths can opt out.
    requires_npu_graph_update = True

    @property
    def stores_in_forward_state_checkpoints(self) -> bool:
        """Whether every State group this node consumes stores in-forward checkpoints.

        With ``--enable-state-checkpoint-in-forward``, the state at a checkpoint
        goes into the third block of an extend row. A node consuming no State
        group has none to miss; a State consumer opts in, and a composite answers
        for its children.
        """
        return "state" not in self.cache_consumer_attn_kinds

    # Only backends whose model skips incomplete-prefill outputs opt in.
    skips_incomplete_prefill_outputs: bool = False
    # MLA sharded history reads/writes and global attention-partial merging,
    # independent of whether the model also has linear-attention layers.
    supports_mla_dcp: bool = False
    supports_mla_projected_value_decode: bool = False
    # Bound by register_step_counter (PD layerwise transfer); None otherwise.
    step_counter: StepCounter | None = None
    # Static CUDA-graph capability of this class; the executor AND-composes
    # it over the target+draft trees (resolve_cuda_graph_support).
    cuda_graph_support: CudaGraphSupport = CudaGraphSupport()
    # This backend forwards each layer's ``sliding_window_size`` to its kernels.
    # Left False, a declared window silently widens to full-history attention.
    supports_layer_sliding_window: bool = False
    # This backend keeps each layer's ``sliding_window_sink`` leading tokens
    # visible outside the window. Left False, a declared sink silently
    # degrades to plain sliding-window attention: no error, only a quality
    # loss, so a drafter refuses the pairing up front.
    supports_layer_window_sink: bool = False
    # Bitwise DFLASH requires batch-invariant decode on every attention path.
    supports_draft_forward_batch_invariance: bool = False

    def __init__(self, config: AttnConfig, spec: SoftmaxAttnConfig) -> None:
        self.device = config.device
        self.dtype = config.dtype
        self.is_draft = bool(config.is_draft)
        self.spec_num_tokens = max(int(config.speculative_num_draft_tokens or 1), 1)
        self.num_qo_heads = spec.num_attention_heads // spec.attn_tp_size
        self.num_kv_heads = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        self.head_dim = spec.head_dim
        self._init_pool_binding()

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    def _init_pool_binding(self) -> None:
        """The binding lifecycle fields; wrappers that skip __init__ call this."""
        super()._init_pool_binding()
        self._sparse_topk = SparseTopKShare()
        self._prefill_request_layout: PrefillRequestLayout | None = None

    def release_forward_caches(self) -> None:
        # KVP-local write slots resolved by past rounds (and their ownership
        # masks) would pin an ordinary allocator segment through the sleep.
        self._sparse_topk.clear()
        super().release_forward_caches()

    def prefill_request_layout(self) -> PrefillRequestLayout | None:
        """Return this forward's extend request layout, or None outside an extend.

        Composites delegate to the attention child that receives the scheduler's
        complete input span. Models must not recover these lengths from a
        recurrent consumer's private metadata.
        """
        return self._prefill_request_layout

    def model_binding(
        self, layer_id: int, binding_type: type[ModelBindingT]
    ) -> ModelBindingT | None:
        """Return an explicitly offered model interface for ``layer_id``.

        The consumer defines the interface type and its owner returns the bound
        implementation. None means unsupported. Composites route by layer, never
        search children by Python type. Bindings expose operands or preparation
        operations; attention forward and lifecycle still go through this backend.
        """
        return None

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        """Record the pool and clear shared sparse-forward metadata."""
        super()._publish_cache_pool(cache_pool)
        self._sparse_topk.clear()
        self._prefill_request_layout = None

    def configure_runtime(self, **kwargs) -> None:
        """Post-load configuration hook (information unavailable at
        construction, e.g. sliding window sizes). Default: no-op."""

    @contextmanager
    def prefill_graph_scope(self):
        """Keep per-forward scratch alive across encoder/narrowing/decoder replay."""
        yield

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        """Allocate static buffers the breakable prefill graphs bake.
        Default: no-op — attention stays eager at the break points."""

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        """Allocate graph-stable target verify buffers and return their bytes.

        ``max_bs`` is the serving batch capacity; ``draft_token_num`` is the
        verify width. Composites delegate to their verify consumers. Backends
        without verify buffers return zero.
        """
        return 0

    def preallocate_history_gather_workspace(self, max_model_len: int) -> int:
        """Allocate the query-context-parallel history gather workspace and
        return its bytes (the recipe reserved them from the cache budget;
        the registry checks the two agree). Only a tree with the GPU DSA
        sharded extend arm has one."""
        raise NotImplementedError(
            f"{type(self).__name__} has no sharded extend arm; query context "
            "parallelism needs GPU DSA attention"
        )

    def history_gather_workspace(self) -> HistoryGatherWorkspace | None:
        """The allocated history gather workspace of this tree, or ``None``
        before :meth:`preallocate_history_gather_workspace` ran (or on a tree
        without the sharded extend arm)."""
        return None

    def adopt_history_gather_workspace(self, workspace: HistoryGatherWorkspace) -> None:
        """Share another tree's history gather workspace: the draft tree
        gathers into the target's buffers, which are idle while the draft
        runs. A leaf without the sharded extend arm ignores it."""
        raise NotImplementedError(
            f"{type(self).__name__} has no sharded extend arm to share a history "
            "gather workspace with"
        )

    @property
    def prefill_metadata_is_capture_ready(self) -> bool:
        """Whether the current execution metadata supports a captured forward."""
        return False

    @property
    def prefill_graph_allows_empty_slots(self) -> bool:
        """Whether unused request slots can have zero scan tokens."""
        return False

    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        """Whether a captured prefill graph can include attention for this shape.

        The question ``prepare_prefill_metadata`` answers on its way to doing
        the work, asked on its own so a caller can decide before anything is
        written. Must read no forward context and change nothing.
        """
        return False

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        """Prepare execution metadata before eager forward or graph replay.

        ``capture`` only retains startup buffers at their captured addresses;
        it must not select different computation. Returns the same answer as
        :meth:`admits_prefill_graph`, except that a forward writing in-forward
        State checkpoints keeps its live metadata and gets False from a
        backend whose fixed-capacity metadata stores none; the prefill
        capture raises if an override refuses a shape that query admitted.
        Other backends keep
        their existing metadata and attention breaks. Call on the consumer
        stream, after the scheduler-derived metadata is built and before any
        layer consumes it.
        """
        return self.admits_prefill_graph(token_capacity, bs, forward_mode)

    # ------------------------------------------------------------------
    # Metadata (docs/design/unified_path.md)
    # ------------------------------------------------------------------

    def decode_graph_capture_variants(
        self, variant: str, bs: int, query_tokens: int
    ) -> tuple[str, ...]:
        """Declare graph names, excluding query packing."""
        return (variant,)

    def decode_graph_replay_variant(
        self, variant: str, bs: int, query_tokens: int
    ) -> str:
        """Select a captured graph after refreshing this step's host metadata."""
        return variant

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        """Allocate the persistent decode buffers, sized by ``max_bs`` (the
        max decode bs, never the capture ladder). Runs unconditionally at
        wrapper construction, ``enforce_eager`` included.

        Args:
            max_bs: Persistent-buffer row capacity.
            **kwargs: Runner extras every node accepts
                (``cache_group_specs``, ``cache_group_page_counts``,
                ``max_tokens_per_req``, ``overlap_schedule_depth``); a
                narrower signature TypeErrors at boot.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement init_cuda_graph_state"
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
        """Build metadata for an extend / mixed (or idle warmup) forward.

        Decode metadata goes through :meth:`refresh_decode_metadata`; a pure
        DECODE call here is a contract violation.

        Args:
            bs: Requests in the batch (extend requests first, then decode
                requests).
            num_extends: Leading extend requests.
            req_pool_indices: ``[>= bs]`` request-pool slots.
            seq_lens: ``[>= bs]`` total cache lengths after this step.
            forward_mode: EXTEND, MIXED or IDLE.
            block_tables: ``group_id -> [>= bs, cols]`` int32 raw scheduler
                tables for every published group (placeholders on warmup).
            extend_*: ``[>= num_extends]`` per-request new-token / prefix
                lengths and their pinned host mirrors (empty on idle warmup).
            extend_replay_lens_cpu: ``[>= num_extends]`` host-only leading
                input rows per request that re-feed cached prompt positions
                (bounded replay). Positions ``[prefix, prefix + replay)``
                regenerate replayable cache groups only; a node that cannot
                honour that calls :func:`reject_bounded_replay`.
            extend_prompt_lens_cpu: ``[>= num_extends]`` host-only whole
                prompt lengths, so a node can tell the chunk that ends a
                prompt from an intermediate one.
            extend_with_prefix: Whether any extend row continues a cached or
                chunked prefix (some ``extend_prefix_lens`` entry is non-zero).
            query_shard: The rows of the extend span this rank computes under
                query context parallelism, or ``None`` when every rank computes
                every row. The lengths above describe the whole span on every
                rank; a node that cannot attend a query shard calls
                :func:`reject_query_shard`.
            **kwargs: Model-side extras (positions, capture mode, ...) a
                node may ignore.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement init_forward_metadata"
        )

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
        """The single decode metadata path — eager decode and graph replay.

        Refreshes the persistent decode buffers in place; there is no
        fresh-allocation decode arm anywhere (capture runs the idle arm of
        this refresh, replay refreshes before ``graph.replay()``, eager
        refreshes before the same forward the graph recorded).

        Args:
            bs: Requests to prepare (the padded capture batch under replay);
                eager passes ``bs == actual_bs``.
            actual_bs: Live requests; ``[actual_bs, bs)`` are padding the node
                routes to the null page. ``0`` is the idle replay / capture
                seeding.
            req_pool_indices: ``[>= bs]`` request-pool slots.
            seq_lens: ``[>= bs]`` live cache lengths (padding requests hold 1).
            forward_mode: A decode mode.
            block_tables: ``group_id -> [>= actual_bs, cols]`` raw scheduler
                tables for every published group (placeholders when idle).
            num_extends: Leading extend requests of a MIXED round whose decode
                half this refresh describes; 0 for pure decode.
            for_graph_replay: A graph is in play (live replay or capture
                seeding). Branch on it only for graph-mechanics asymmetries.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement refresh_decode_metadata"
        )

    def supports_in_graph_decode_refresh(self) -> bool:
        """Whether this backend can refresh pure-decode metadata inside the forward/graph."""
        return False

    def refresh_decode_metadata_in_graph(
        self,
        *,
        padded_bs: int,
        actual_bs_dev: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        stopped: torch.Tensor | None = None,
    ) -> None:
        """Refresh pure-decode metadata in place inside ``_forward_step`` / CUDA graph.

        Reads persistent slot-indexed tables and device-resident ``actual_bs_dev``
        so one captured graph for ``padded_bs`` serves any live batch size
        ``0 <= actual_bs <= padded_bs`` without host-side pre-graph launches.
        """
        raise NotImplementedError

    def arm_async_decode_prep(self) -> None:
        """Allow the next ``refresh_decode_metadata`` to overlap async prep work.

        The caller must join the work with ``wait_pending_decode_prep`` before
        launching the decode forward or starting a CUDA graph capture.
        """

    def wait_pending_decode_prep(self) -> None:
        """Join any asynchronous decode metadata/state preparation onto the current stream."""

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
        """Default capture: the idle refresh (``actual_bs=0``,
        ``for_graph_replay=True``) over the same persistent buffers replay
        refreshes, against the runner's placeholder tables and the seeded
        ``seq_lens``. Idempotent. Override only for a kernel-imposed
        capture asymmetry (unified_path.md, "Capture is inherited")."""
        if not forward_mode.is_decode_or_idle():
            raise NotImplementedError(
                f"{type(self).__name__} CUDA graphs record decode only, got {forward_mode}"
            )
        self.refresh_decode_metadata(
            bs,
            0,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            num_extends=0,
            for_graph_replay=True,
            **kwargs,
        )

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        """Publish a drafter's in-graph seq_lens edits (Eagle chains); nodes
        without per-request decode lengths ignore it."""

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        """Vanilla MTP re-anchors the draft requests to the committed frontier."""

    def draft_single_group_step_targets(
        self, draft_query_width: int
    ) -> DraftStepTargets | None:
        """Fused draft length and write-location targets, if supported.

        Composite backends retain their normal block metadata updates.
        """
        return None

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        """DFLASH: broadcast block-end lengths to each request's materialized
        decode entries."""

    @contextmanager
    def override_num_extends(self, num_extends: int):
        """Temporarily override the decode-row slice discriminator (MLA
        family). Default no-op."""
        yield

    @property
    def sparse_topk(self) -> SparseTopKShare:
        """This node's layer-shared sparse selection for the current forward
        (:class:`SparseTopKShare`). Every runner-facing node clears it when it
        builds a forward's metadata; composites fronting a paged child route
        to the child's, so the model, the indexer and the drafter meet the
        same object whichever level of the tree they hold."""
        return self._sparse_topk

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        """Whether a narrowed draft step in a round of ``forward_mode`` can
        attend its live rows as a DECODE dispatch (Eagle3's first step)."""
        return False

    # ------------------------------------------------------------------
    # Write locations
    # ------------------------------------------------------------------

    def draft_write_locations_uniform(
        self, out: torch.Tensor, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Resolve ``num_tokens`` KV write slots per request into a
        caller-owned scratch buffer (in-graph safe: fixed table address).

        For slots a FORWARD will consume, use
        :meth:`publish_draft_step_locations` instead — this variant serves
        side writes that must not clobber the published step window (e.g.
        DFLASH copying target-row KV into the draft cache).
        """
        raise NotImplementedError(
            f"{type(self).__name__} owns no draft write locations"
        )

    def publish_draft_step_locations(
        self, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Publish a draft step's write window (``num_tokens`` slots per
        request starting at ``cache_start``) so the next forward's
        ``write_locations`` serve it. The drafters declare the window; the
        math and the address-stable storage live in the backend. In-graph
        safe."""
        raise NotImplementedError(
            f"{type(self).__name__} owns no draft write locations"
        )

    def tree_support(self) -> TreeSupport:
        """This node's own draft-tree capability; ``resolve_tree_support`` asks
        every node before any bind. Nodes without a tree path keep this."""
        name = type(self).__name__
        return TreeSupport(
            verify_blocker=f"{name} has no draft-tree verify path",
            draft_blocker=f"{name} has no draft-tree lane path",
        )

    def bind_tree_verify(self, inputs: TreeVerifyInputs) -> None:
        """Arm draft-tree verify (--speculative-eagle-topk > 1) on every node,
        after ``resolve_tree_support``; leaves that verify trees keep ``inputs``."""
        for backend in self.child_backends():
            backend.bind_tree_verify(inputs)

    def bind_tree_draft(self, inputs: TreeDraftInputs) -> None:
        """Arm draft-tree lanes on every node of the drafter's backend, after
        ``resolve_tree_support``; leaves that draft trees keep ``inputs``."""
        for backend in self.child_backends():
            backend.bind_tree_draft(inputs)

    def compact_verify_window(self, path: torch.Tensor) -> None:
        """After a draft-tree verify, move each request's accepted path to the
        front of its verify window in the cache this node owns; nodes that own
        none forward to their children.

        Args:
            path: ``[bs, N]`` int32 accepted window row at each depth, root
                first, ``-1`` past the path.
        """
        for backend in self.child_backends():
            backend.compact_verify_window(path)

    def write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        """Return this layer's authoritative history write slots.

        Index-K uses these before selection, independently of KV offloading.
        Offloaded latent KV writers use the compute slots returned by
        prepare_sparse_kv_access instead. This query does not copy KV.
        """
        raise NotImplementedError(
            f"{type(self).__name__} owns no paged write locations"
        )

    def forward_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        """Slots for the K/V rows a forward in ``forward_mode`` carries: the
        attention prologue's write target."""
        raise NotImplementedError(
            f"{type(self).__name__} owns no paged write locations"
        )

    def padded_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode, rows: int
    ) -> torch.Tensor:
        """:meth:`forward_write_locations` widened to the ``rows`` a graph-padded
        forward carries, the extra rows landing in the dummy slot 0, so the
        prologue can be captured; a backend without a padded span serves exact
        counts only."""
        locations = self.forward_write_locations(layer, forward_mode)
        if locations.numel() != rows:
            raise ValueError(f"{locations.numel()} write slots for {rows} rows")
        return locations

    def prepare_sparse_kv_access(
        self,
        layer: PagedAttention,
        selection: torch.Tensor,
        positions: torch.Tensor,
        *,
        forward_mode: ForwardMode,
    ) -> torch.Tensor:
        """Prepare sparse KV offloading and return this layer's compute writes.

        selection contains history row IDs, including masks and duplicates;
        positions contains token positions. Decode loads history or joins
        prefetch, then publishes hot reads/writes. Extend reserves projection
        staging; sparse-prefill iteration later flushes and gathers history.
        Use the returned slots for KV projection before attention. Layers
        without offloading return ordinary history writes without copying KV.
        Wrappers route by layer and preserve the returned tensor.
        """
        return self.write_locations(layer, forward_mode)

    def offloads_sparse_kv(self, layer: PagedAttention) -> bool:
        """Whether this layer reads and writes through sparse KV offloading."""
        del layer
        return False

    def sparse_kv_read_indices(
        self, layer: PagedAttention, selection: torch.Tensor
    ) -> torch.Tensor:
        """Return prepared hot-buffer read slots for an offloaded layer.

        Non-offloaded layers return ``selection`` unchanged. Offloaded layers
        require a matching :meth:`prepare_sparse_kv_access` for the current step.
        """
        del layer
        return selection

    # ------------------------------------------------------------------
    # PD / speculative side state
    # ------------------------------------------------------------------

    def prepare_remote_cache_slots(self, slot_indices: list[int]) -> None:
        """Clear model-specific restore state before remote cache admission."""
        del slot_indices

    @property
    def needs_remote_cache_admissions(self) -> bool:
        """Whether remote landing needs request frontiers and destination page tables."""
        return False

    def prepare_remote_cache_admissions(
        self, admissions: Mapping[int, RemoteCacheAdmission]
    ) -> None:
        """Prepare before transfer. Slot-only backends keep their existing hook."""
        self.prepare_remote_cache_slots(list(admissions))

    def mark_remote_cache_ready(self, slot_index: int) -> None:
        """Arm model-specific hydration after a remote cache transfer succeeds."""
        del slot_index

    def register_step_counter(self, step_counter: StepCounter) -> None:
        self.step_counter = step_counter

    def atomic_incremental_table_groups(self) -> tuple[frozenset[str], ...]:
        """Return sets of cache groups that must use the same staging path."""
        return ()

    def prepare_host_state_commit_after_graph_replay(
        self,
        *,
        bs: int,
        padded_bs: int,
        req_pool_indices: torch.Tensor,
        actual_bs_dev: torch.Tensor,
    ) -> None:
        """Bind live rows for host publication when replay owns only refresh."""

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Optionally take over the entire post-acceptance step for this graph.

        Called for fixed-width chain verification with an independent drafter.
        This runs after the warmup forwards and before capture. Finish any
        lazy setup here so the first ``during_draft`` is safe to record.
        A binding replaces both ``prepare_recurrent_state_acceptance`` and
        ``commit_state_after_acceptance`` for the whole target. Return ``None``
        if any child still needs either call, including for deferred state.
        """
        return None

    def commit_state_after_acceptance(
        self,
        accepted_lengths: torch.Tensor,
        *,
        num_extends: int,
        accepted_path: torch.Tensor | None,
    ) -> None:
        """Commit live acceptance after decode/mixed execution or replay.

        ``num_extends == 0`` identifies pure decode; otherwise extend requests
        lead the mixed batch. ``accepted_path`` is the ``[bs, N]`` accepted
        draft-tree path (root first, ``-1`` past it), ``None`` for a chain.
        Stateless backends inherit this no-op.
        """

    @contextmanager
    def record_pd_cache_step(
        self,
        forward_mode: ForwardMode,
        writes_in_call: bool,
        record_kv_cache: bool | None,
    ):
        """Anchor the PD layerwise cache-step record to the layer's last cache
        write: after the wrapped call when it writes a cache field
        (``writes_in_call``), before it otherwise. No-op without a step
        counter."""
        if record_kv_cache is None:
            record_cache = not forward_mode.is_decode() and not forward_mode.is_idle()
        else:
            record_cache = record_kv_cache
        record_cache = record_cache and self.step_counter is not None
        if record_cache and not writes_in_call:
            self.step_counter.record_cache()
        yield
        if record_cache and writes_in_call:
            self.step_counter.record_cache()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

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
        save_kv_cache: bool = True,
        record_kv_cache: bool | None = None,
        **kwargs,
    ):
        """Run one attention layer; KV write locations come from
        :meth:`write_locations` (there is no caller-supplied location
        vector). ``record_kv_cache`` overrides the PD layerwise recording
        (None: record on the extend-side path)."""
        out_cache_loc = self.write_locations(layer, forward_mode)
        with self.record_pd_cache_step(forward_mode, save_kv_cache, record_kv_cache):
            if forward_mode.is_decode():
                return self.forward_decode(
                    q,
                    k,
                    v,
                    layer,
                    out_cache_loc,
                    token_to_kv_pool,
                    bs,
                    save_kv_cache=save_kv_cache,
                    **kwargs,
                )
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                out_cache_loc,
                token_to_kv_pool,
                bs,
                save_kv_cache=save_kv_cache,
                forward_mode=forward_mode,
                **kwargs,
            )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool: CachePool,
        bs: int,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        raise NotImplementedError()

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool: CachePool,
        bs: int,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        raise NotImplementedError()


def reject_query_shard(query_shard: QueryShardPlan | None, node: str) -> None:
    """Fail loud when a forward shards its query rows over a node that attends
    every row.

    Under query context parallelism the model feeds a node its shard of the
    extend rows while the metadata describes the whole span; only a backend
    whose extend arm gathers each request's history for its local rows may
    accept the shard.

    Args:
        query_shard: The forward's shard plan, or ``None`` when not sharded.
        node: Backend name for the diagnostic.
    """
    if query_shard is not None and query_shard.size > 1:
        raise RuntimeError(
            f"{node} cannot attend a query shard; query context parallelism "
            "needs the gathered-history DSA extend arm"
        )


def reject_bounded_replay(extend_replay_lens_cpu: torch.Tensor, node: str) -> None:
    """Fail loud when a forward re-feeds cached positions a node cannot mask.

    Replayed rows must not rewrite the groups whose rows the prefix hit
    already holds; only a backend that plans its writes around
    ``extend_replay_lens_cpu`` may accept them.

    Args:
        extend_replay_lens_cpu: ``[num_extends]`` host replay lengths.
        node: Backend name for the diagnostic.
    """
    if extend_replay_lens_cpu.numel() and bool((extend_replay_lens_cpu != 0).any()):
        raise RuntimeError(
            f"{node} cannot mask bounded-replay rows; its cache groups must not "
            "be replayable"
        )


def tree_verify_query_width(bs: int, rows_per_request: int, window: int) -> int | None:
    """The width a draft-tree verify of ``bs`` requests (a graph's padded
    count), ``rows_per_request`` rows each, declares
    (``CachePoolBinding.set_verify_query_width``).

    ``None`` where its rows sit where the ``window``-node verify's do: the
    window itself, or one request's narrower rows, which lead its window.
    Else ``rows_per_request``: a batch's narrower rows, request-major, or
    each request's root alone. The forward step declares it before a verify
    replay; a state backend checks an eager verify's rows against it.
    """
    if rows_per_request == window or (bs == 1 and rows_per_request > 1):
        return None
    return rows_per_request
