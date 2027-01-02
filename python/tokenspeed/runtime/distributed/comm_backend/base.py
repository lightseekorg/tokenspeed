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

"""Abstract base class for communication backends."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.quantization import MXFP8Rows

from tokenspeed.runtime.distributed.mapping import Group

if TYPE_CHECKING:
    from tokenspeed.runtime.distributed.comm_backend.projection import (
        ProjectionSpec,
        ProjectionWorkspace,
    )
    from tokenspeed.runtime.execution.workspace import WorkspacePool


@dataclass(frozen=True)
class PeerScores:
    """A region every rank of a group reads in place
    (:meth:`CommBackend.owned_scores`): this rank's bytes and every rank's
    region address (int64 ``[ranks]``), in rank order."""

    local: torch.Tensor
    peers: torch.Tensor


ScoreGather = Callable[[], tuple[torch.Tensor, torch.Tensor | None]]


class CommWork(Protocol):
    """A collective started by an ``*_async`` op (``torch.distributed.Work``
    is one)."""

    def wait(self) -> object:
        """Order the current stream after the collective; the host does not
        block on a device collective."""


class CommBackend(ABC):
    """Interface that all communication backends must implement.

    All group parameters are tuples of global ranks, e.g. (0, 1, 2, 3).
    Process groups are looked up from pg_manager, not created here.
    """

    def for_named_groups(self, name: str) -> "CommBackend":
        """A backend running its collectives on the process groups named
        ``name`` (``ProcessGroupManager.init_process_group``) instead of the
        shared ones.

        A named group has communicators of its own, so these collectives never
        queue behind the shared ones: a caller overlaps transfers with the
        shared collectives by starting them with an ``*_async`` op here.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not run on named process groups"
        )

    # ---- Collective ops ----

    def get_prepared_all_gather(self, group: Group, dtype: torch.dtype):
        """Return a prepared column all-gather allowed by this backend's policy."""
        return None

    def broadcast_from_first_rank(self, tensor: torch.Tensor, group: Group) -> bool:
        """Broadcast in place when prepared; otherwise let the caller fall back."""
        return False

    def prepare_broadcast(self, group: Group, cap_bytes: int, timeout_ns: int) -> bool:
        """Collectively prepare a one-hop ``broadcast_from_first_rank``.

        Payloads of up to ``cap_bytes`` take it; False keeps the generic
        broadcast.
        """
        return False

    def try_word_max(self, words: torch.Tensor, group: Group) -> bool:
        """Reduce 1-D int64 ``words`` with MAX over ``group`` in place when a
        model prepared the group's word MAX; False lets the caller run
        ``all_reduce`` MAX. Only group-wide facts decide, so every rank takes
        the same path."""
        return False

    def vocab_argmax(
        self, logits: torch.Tensor, group: Group, vocab_offset: int
    ) -> torch.Tensor | None:
        """Each row's global argmax over the group's vocabulary shards in one
        launch, or None when the prepared word MAX cannot serve it."""
        return None

    def prepare_word_max(self, group: Group, max_rows: int) -> bool:
        """Prepare ``group``'s word MAX (``try_word_max``) for calls of up to
        ``max_rows`` words, unless one is prepared already.

        Collective: every rank of the group calls it in the same order,
        before graph capture. Returns whether the group's word MAX takes
        ``max_rows`` words; False keeps ``all_reduce`` MAX.
        """
        return False

    def prepare_token_rsag(self, group: Group, width: int, max_rows: int) -> bool:
        """Collectively prepare one-shot states for token reduce-scatters and
        activation all-gathers of ``width``-wide rows, up to ``max_rows`` rows
        per rank; False keeps the backend's ordinary token collectives."""
        return False

    def prepare_shard_exchange(
        self, group: Group, channels: int, max_rows: int, dtype: torch.dtype
    ) -> bool:
        """Collectively prepare an even token/channel-shard exchange of
        ``channels`` full width and up to ``max_rows`` rows per rank (see
        ``try_shard_exchange``); False keeps the generic all-to-all."""
        return False

    def prepare_small_exchange(
        self,
        group: Group,
        cap_bytes: int,
        float_cap_bytes: int,
        score_cap_bytes: int,
        timeout_ns: int,
    ) -> bool:
        """Collectively prepare a one-hop exchange for small payloads.

        It serves ``all_gather_single``, ``all_gather`` and equal-split
        ``all_to_all_single`` calls of up to ``cap_bytes`` per rank, and
        ``all_gather_float_words_single`` calls of up to ``float_cap_bytes``
        (0 for none), and lends :meth:`owned_scores` regions of up to
        ``score_cap_bytes`` (0 for none); False keeps the generic collectives.
        """
        return False

    def owned_scores(self, nbytes: int, group: Group) -> PeerScores | None:
        """A region of ``nbytes`` per rank that every rank of ``group`` reads
        in place, or None where the backend lends none.

        Returns this rank's region and every rank's region address. Peers read
        it in place: between their reads and this rank's next write to it, the
        group must pass a collective every rank enters after its reads. Only
        sizes and the group decide, the same on every rank.
        """
        return None

    def reserve_pull_exchange(self, group: Group, max_bytes: int) -> None:
        """Reserve the memory :meth:`prepare_pull_exchange` takes for
        ``group``, before the backend's shared buffers exist. Nothing where
        the backend prepares none."""

    def prepare_pull_exchange(self, group: Group, max_bytes: int) -> bool:
        """Collectively prepare an exchange that pulls lent inputs in place.

        Inputs of up to ``max_bytes`` per rank from
        :meth:`acquire_exchange_input` are then storage the exchange lends,
        which an ``all_gather_single`` or even ``all_to_all_single`` over
        ``group`` pulls from every rank in one hop
        (:meth:`lends_exchange_input`). A group that has one already keeps
        it. Every rank of ``group`` calls this in the same order, before
        graph capture, after :meth:`reserve_pull_exchange`.

        Returns:
            Whether the group's lent inputs hold ``max_bytes``; False keeps
            the generic collectives for inputs past the lent capacity.
        """
        return False

    def lends_exchange_input(self, nbytes: int, group: Group) -> bool:
        """Whether :meth:`acquire_exchange_input` of ``nbytes`` lends storage
        the group's exchanges pull in place, so that a producer that would
        otherwise write elsewhere pays a copy into it only where the copy
        buys the one-hop exchange. Host values only: every rank of ``group``
        decides alike."""
        return False

    def all_gather_float_words_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        """Run ``all_gather_single`` over float words.

        The words are FP32, BF16 pairs, or E4M3 bytes; a NaN word may come
        back with other NaN bits.
        """
        self.all_gather_single(output, input, group)

    def prepare_multicast_selection(self, group: Group, *, eligible: bool) -> None:
        """Vote on owned-score multicast after preparing the group's exchange."""

    def multicast_selection(self, group: Group):
        """Prepared owned-score multicast for this group, if available."""
        return None

    def prepare_score_gather(
        self,
        shape: tuple[int, int],
        dtype: torch.dtype,
        like: torch.Tensor,
        group: Group,
        query: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ScoreGather]:
        """Return local score storage and a gather to run once both inputs are ready.

        Scores are [tokens, candidates], optional query bytes [tokens, bytes].
        Both results have a leading rank dimension, with arbitrary rank stride.
        """
        rows, width = shape
        score_bytes = rows * width * dtype.itemsize
        send = self.acquire_exchange_input(
            score_bytes + (0 if query is None else query.nbytes), like, group
        )
        local = send[:score_bytes].view(dtype).view(shape)

        def gather():
            if query is not None:
                send[score_bytes:].view_as(query).copy_(query)
            received = send.new_empty((len(group), send.numel()))
            self.all_gather_float_words_single(received.flatten(), send, group)
            scores = received[:, :score_bytes].view(dtype).view(len(group), *shape)
            heads = None
            if query is not None:
                heads = received[:, score_bytes:].view(len(group), *query.shape)
            return scores, heads

        return local, gather

    def try_shard_exchange(
        self, tensor: torch.Tensor, group: Group, inverse: bool
    ) -> torch.Tensor | None:
        """Run a prepared even shard exchange, or return None for the caller's
        generic all-to-all. Forward: ``[M, K]`` (every channel shard of this
        rank's rows) to ``[W * M, K / W]`` (this rank's shard of every rank's
        rows, rank-major); inverse: back. Must decide identically on every
        rank of ``group``."""
        return None

    def prepare_projection(
        self, spec: "ProjectionSpec", scratch_pool: "WorkspacePool | None" = None
    ) -> "ProjectionWorkspace":
        """Prepare model-owned scratch for this backend before graph capture."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            prepare_projection_workspace,
        )

        return prepare_projection_workspace(spec, self, scratch_pool)

    def try_fused_dp_column_linear(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
        workspace: "ProjectionWorkspace",
    ) -> bool:
        """Run fused DP column-linear, or leave out untouched and return False."""
        return False

    def try_fused_dp_row_linear(
        self,
        tensor: torch.Tensor,
        input_scales: torch.Tensor | None,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
        workspace: "ProjectionWorkspace",
    ) -> bool:
        """Run fused DP row-linear, or leave out untouched and return False."""
        return False

    def projection_all_gather(
        self,
        tensor: torch.Tensor,
        rows: int,
        quantize: bool,
        workspace: "ProjectionWorkspace",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather owner rows into borrowed activations and optional FP8 scales."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_all_gather,
        )

        return projection_all_gather(tensor, rows, quantize, workspace, self)

    def projection_gather_mm(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        out: torch.Tensor,
        workspace: "ProjectionWorkspace",
    ) -> torch.Tensor:
        """Gather owner rows and project them through a weight shard into out."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_gather_mm,
        )

        return projection_gather_mm(tensor, rows, weight, out, workspace, self)

    def projection_mm_reduce_scatter(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: "ProjectionWorkspace",
    ) -> torch.Tensor:
        """Project all rows through a weight shard and reduce them into owner rows."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_mm_reduce_scatter,
        )

        return projection_mm_reduce_scatter(tensor, rows, weight, workspace, self)

    def projection_mm_to_owners(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: "ProjectionWorkspace",
    ) -> torch.Tensor:
        """Project all rows through an output shard and return owner rows complete."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_mm_to_owners,
        )

        return projection_mm_to_owners(tensor, rows, weight, workspace, self)

    def projection_all_to_all(
        self,
        tensor: torch.Tensor,
        rows: int,
        inverse: bool,
        quantize: bool,
        out: torch.Tensor | None,
        workspace: "ProjectionWorkspace",
        *,
        input_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exchange token/channel axes using prepared layout and fusion resources."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_all_to_all,
        )

        return projection_all_to_all(
            tensor,
            rows,
            inverse,
            quantize,
            out,
            workspace,
            self,
            input_scales=input_scales,
        )

    def acquire_projection_output(
        self, rows: int, workspace: "ProjectionWorkspace"
    ) -> torch.Tensor:
        """Borrow a GEMM destination consumed by projection_reduce_scatter."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            acquire_projection_output,
        )

        return acquire_projection_output(rows, workspace, self)

    def projection_reduce_scatter(
        self, tensor: torch.Tensor, rows: int, workspace: "ProjectionWorkspace"
    ) -> torch.Tensor:
        """Reduce padded owner segments into an owned local output tensor."""
        from tokenspeed.runtime.distributed.comm_backend.projection import (
            projection_reduce_scatter,
        )

        return projection_reduce_scatter(tensor, rows, workspace, self)

    @abstractmethod
    def all_reduce(
        self,
        tensor: torch.Tensor | tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Reduce one tensor or a collection of independent tensors."""
        if isinstance(tensor, torch.Tensor):
            raise NotImplementedError
        tensors = tensor
        if len(tensors) == 0:
            raise ValueError("all-reduce requires at least one tensor")
        return tuple(self.all_reduce(value, group, op=op) for value in tensors)

    def supports_all_reduce_mhc_norm(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        group: Group,
        *,
        routed_top_k: int | None = None,
    ) -> bool:
        """Whether the prepared group can fuse the anticipated output spec of x."""
        return False

    def all_reduce_mhc_norm(
        self,
        x: torch.Tensor | DeferredExpertRows,
        residual,
        post,
        comb,
        pre,
        weight,
        eps,
        group: Group,
        *,
        fp8_out: MXFP8Rows | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute admitted fusion; return residual/norm outputs or raise."""
        raise NotImplementedError(
            "This backend does not support mHC communication fusion"
        )

    def supports_all_reduce_sconv(
        self, x: torch.Tensor, weight: torch.Tensor, group: Group
    ) -> bool:
        """Whether the group can all-reduce the anticipated x and hand the sum
        to the decode ring convolution with taps ``weight`` early."""
        return False

    def all_reduce_sconv(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        ring: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        checkpoint: torch.Tensor,
        output_scale: float,
        group: Group,
    ) -> torch.Tensor:
        """Execute admitted fusion; return the convolution output or raise."""
        raise NotImplementedError(
            "This backend does not support the all-reduce convolution fusion"
        )

    def prepare_all_reduce_lane(self, group: Group, hidden_dim: int) -> bool:
        """Prepare an implementation-specific one-shot lane when supported."""

        return False

    def can_prepare_all_reduce_buffers(self, group: Group, dtype: torch.dtype) -> bool:
        """Whether the backend permits preparation of fast all-reduce buffers."""
        return False

    def prepare_all_reduce_buffers(
        self,
        group: Group,
        *,
        staged_max_numel: int,
        producer_direct_max_numel: int,
        dtype: torch.dtype,
    ) -> bool:
        """Return false when the backend has no persistent buffers to prepare."""

        return False

    def prepare_all_reduce_runtime(self, group: Group, dtype: torch.dtype) -> bool:
        """Prepare ordinary reductions that may first be selected by a small batch."""
        return False

    def reserve_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> None:
        """Reserve the memory :meth:`prepare_lamport_two_shot` takes for
        ``group``, before the backend's shared buffers exist. Nothing where
        the backend prepares none."""

    def prepare_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> bool:
        """Collectively prepare ``group``'s Lamport two-shot all-reduce.

        Payloads of up to ``max_numel`` elements then reduce through it, with
        data as the ready signal instead of device barriers: producer-direct
        outputs (``all_reduce``) and ``all_reduce_mhc_post``, which then also
        takes partials in ordinary memory. Every rank of ``group`` calls this
        in the same order, before graph capture, after
        :meth:`reserve_lamport_two_shot`.

        Returns:
            Whether the group's Lamport two-shot serves ``max_numel``
            elements; False keeps the group's other reductions.
        """
        return False

    def can_acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> bool:
        """Whether ``acquire_all_reduce_outputs`` returns producer-direct memory.

        The base implementation of ``acquire_all_reduce_outputs`` always
        succeeds, but by allocating ordinary tensors that the collective must
        then stage. Callers that only want the buffers when the reduction can
        consume them in place -- and would otherwise keep a persistent buffer of
        their own -- ask here first.

        Must be answerable without side effects beyond the backend's own lazy
        setup, and must return the same answer on every rank of ``group``: a
        caller that acquires on some ranks and not others would leave the group
        disagreeing on which collective runs.
        """

        return False

    def defers_all_reduce_to_mhc_post(self) -> bool:
        """Whether a deferred producer all-reduce completes in all_reduce_mhc_post.

        Such a backend fuses the reduction with the mHC post alone, and the
        consumer computes its own input; otherwise all_reduce_mhc_norm fuses
        the post and the consumer's input norm.
        """
        return False

    def supports_all_reduce_mhc_post(self, x: torch.Tensor, group: Group) -> bool:
        """Whether ``all_reduce_mhc_post`` fuses a producer output shaped like ``x``.

        Selects fusion before the producer runs: ``x`` describes the
        anticipated [T, H] BF16 output, in producer-direct or ordinary memory.
        The answer depends on that spec, the group, the backend configuration
        (platform, routing, deterministic and batch-invariant collectives) and
        the prepared state. The configuration must stay fixed and alike on
        every rank until the fused operation runs, so every rank agrees.
        """
        return False

    def all_reduce_mhc_post(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        group: Group,
        addend: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Sum ``tensor`` over ``group`` and apply the hc=4 mHC post in one step.

        Args:
            tensor: BF16 [T, H] partial, normally from
                ``acquire_all_reduce_outputs``.
            residual: BF16 residual streams [T, 4, H].
            post: FP32 post coefficients [T, 4].
            comb: FP32 combination [T, 4 input, 4 output].
            group: Global ranks participating in the reduction.
            addend: Optional BF16 [T, H] second term of this rank's partial
                (tensor + addend, rounded as a BF16 add).

        Returns:
            The new BF16 residual streams [T, 4, H], or None when the backend
            has no fused path for these operands (nothing has run then; the
            caller reduces and applies the post itself). The answer must agree
            on every rank of ``group``.
        """
        return None

    def acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> tuple[torch.Tensor, ...]:
        """Acquire writable outputs for a later all-reduce.

        Args:
            shapes: Shapes of the outputs the producer will write.
            like: Tensor providing dtype and device for ordinary allocations.
            group: Global ranks participating in every reduction.
            op: Reduction operation.

        Returns:
            Writable outputs accepted by ``all_reduce`` after production.
        """
        if not shapes:
            raise ValueError("all-reduce requires at least one output")
        return tuple(like.new_empty(shape) for shape in shapes)

    def acquire_exchange_input(
        self, nbytes: int, like: torch.Tensor, group: Group
    ) -> torch.Tensor:
        """Acquire ``nbytes`` (uint8) for a producer to fill and a later
        ``all_gather_single``, even ``all_to_all_single`` or
        ``try_combine_records`` over ``group`` to send.

        A backend that pulls inputs in place lends its storage, which the
        next such exchange's producer may overwrite. Every rank of ``group``
        asks for the same size.

        Args:
            nbytes: Size of the input.
            like: Tensor providing the device for ordinary allocations.
            group: Global ranks of the exchange.
        """
        return torch.empty((nbytes,), dtype=torch.uint8, device=like.device)

    def try_combine_records(
        self,
        records: torch.Tensor,
        group: Group,
        *,
        head_dim: int,
        partial_dtype: torch.dtype,
        output_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Exchange DCP attention ``records`` to their head owners and combine
        this rank's in one step, bit for bit what an even
        ``all_to_all_single`` and ``combine_dcp_attention_partials`` give, as
        contiguous ``[tokens, local_heads, head_dim]`` of ``output_dtype``; or
        return None for the caller to run those. Every rank of ``group``
        decides alike.

        Args:
            records: Contiguous int32 ``[len(group), tokens, local_heads,
                words + 1]``: row ``r`` goes to group rank ``r``.
            group: Global ranks of the exchange.
            head_dim: Unpadded partial head dimension.
            partial_dtype: The dtype the records pack.
            output_dtype: The combined output's dtype.
        """
        return None

    def score_gather_takes_rider(
        self, rows: int, score_row_bytes: int, rider_row_bytes: int, group: Group
    ) -> bool:
        """Whether :meth:`prepare_score_gather` of ``rows`` rows of
        ``score_row_bytes`` scores should carry a rider of ``rider_row_bytes``
        per row, rather than the rider gathered on its own (``all_gather_single``)
        beside the scoring. Host values only, alike on every rank of ``group``."""
        return True

    def supports_gather_owned_topk(
        self, rows: int, topk: int, group: Group, rider_bytes: int
    ) -> bool:
        """Whether the group can run :meth:`gather_owned_topk` on ``rows``
        rows of ``topk`` local candidates, each with ``rider_bytes`` of rider.
        Host values only, so every rank of ``group`` decides alike before it
        scores."""
        return False

    def gather_owned_topk(
        self,
        scores: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        group: Group,
        *,
        page_size: int,
        out: torch.Tensor,
        lens_out: torch.Tensor,
        rider: torch.Tensor | None = None,
        gathered_rider: torch.Tensor | None = None,
    ) -> None:
        """This rank's share of the global top-k over every rank of
        ``group``'s local candidates, as local cache slots: bit for bit what
        ``dsa_select_owned_candidates`` selects from the gathered ``scores``,
        without gathering them; and every rank's ``rider`` rows, as an
        all-gather lands them. Only where :meth:`supports_gather_owned_topk`.

        Args:
            scores: FP32 ``[rows, topk]`` local candidate scores, ``-inf``
                for invalid ones.
            positions: Int32 ``[rows, topk]`` logical positions of them.
            local_page_table: Int32 ``[requests, pages]`` local pages of
                this rank (``-1`` where not owned).
            query_requests: Int32 ``[rows]`` request of every row.
            group: Global ranks of the KVP group.
            page_size: Tokens per page of ``local_page_table``.
            out: Contiguous int32 ``[rows, topk]`` local slots, kept ones
                first in candidate order, ``-1`` after.
            lens_out: Int32 ``[rows]`` counts.
            rider: Contiguous uint8 ``[rows, width]`` of this rank, or None.
            gathered_rider: Contiguous uint8 ``[len(group), rows, width]``
                for every rank's ``rider``, or None without one.
        """
        raise NotImplementedError("this backend does not gather owned top-k")

    @abstractmethod
    def all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int = 0
    ) -> torch.Tensor: ...

    @abstractmethod
    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None: ...

    def all_gather_single_async(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> CommWork:
        """Start ``all_gather_single`` without ordering the current stream
        after it.

        The collective reads ``input`` after the work queued on the current
        stream so far. ``wait()`` on the returned work orders the stream it is
        called on after the collective; ``output`` holds the gathered rows
        from there on. The backend keeps both tensors' memory from reuse until
        the collective completes.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no asynchronous all-gather"
        )

    @abstractmethod
    def reduce_scatter(self, tensor: torch.Tensor, group: Group) -> torch.Tensor: ...

    @abstractmethod
    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: Group,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        """All-to-all along dim 0 into a pre-allocated output buffer.

        Without split sizes both tensors split evenly into ``len(group)``
        chunks. With them, ``input_split_sizes[i]`` rows go to the group's
        ``i``-th rank and ``output_split_sizes[i]`` rows arrive from it (a
        zero-row chunk is allowed); the sizes must sum to the tensors' rows.
        """
        ...

    # ---- Token-aware ops (uneven token distribution) ----

    def acquire_token_reduce_scatter_input(
        self, like: torch.Tensor, group: Group
    ) -> torch.Tensor | None:
        """Lend a projection destination until the next token reduce-scatter."""
        return None

    def token_add3_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
        addends: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Gather activation rows, adding the two local addends first when given.

        A zero may arrive with either sign; rows that must keep their bytes
        travel through ``token_all_gather``.
        """
        if addends is None:
            return self.token_all_gather(tensor, group, scattered_num_tokens)
        from tokenspeed_kernel.ops.activation import add3

        return self.token_all_gather(
            add3(tensor, *addends), group, scattered_num_tokens
        )

    @abstractmethod
    def token_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        """Gather token rows in rank order into caller-owned storage."""

    @abstractmethod
    def token_reduce_scatter(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor: ...
