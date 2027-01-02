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

"""Auto backend: per-call strategy selection.

Wraps NCCL and optional low-latency GPU backends. CUDA IPC and symmetric-memory
backends are only selected for node-local groups; groups spanning nodes fall
back to NCCL, except for the Iris all-reduce on gfx1250, which maps a world in
one fabric domain. ``AutoBackend.route`` is the one place that decides which
implementation serves a collective; every public method asks it first.
"""

import enum
import logging
from typing import TYPE_CHECKING, NamedTuple

import torch
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.communication.iris_support import iris_kernels_supported
from tokenspeed_kernel.ops.quantization import MXFP8Rows
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_backend.base import (
    CommBackend,
    CommWork,
    Group,
    PeerScores,
    ScoreGather,
)
from tokenspeed.runtime.distributed.comm_backend.iris import (
    IrisBackend,
)
from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
from tokenspeed.runtime.distributed.comm_backend.projection import (
    ProjectionBackend,
    ProjectionWorkspace,
)
from tokenspeed.runtime.distributed.comm_backend.triton_rsag import TritonRSAGBackend
from tokenspeed.runtime.distributed.comm_backend.trtllm_allreduce import (
    MAX_ONESHOT_BYTES,
    TrtllmAllReduceBackend,
)
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.utils.env import global_server_args_dict

logger = logging.getLogger(__name__)


def ordered_fold_sum(parts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Fold ``[world, ...]`` partial sums left to right in fp32 into ``out``.

    The association order depends only on the rank axis, never on the payload
    shape, so a row's folded value is bitwise identical at any batch size.
    GPU partials whose last axis is contiguous fold in one kernel with the
    same order and rounding.
    """
    if parts.is_cuda and parts.stride(-1) == 1 and out.stride(-1) == 1:
        from tokenspeed_kernel.ops.communication.triton import rank_ordered_fold

        width = out.shape[-1] if out.dim() else 1
        rank_ordered_fold(parts.reshape(parts.shape[0], -1, width), out.view(-1, width))
        return out
    accumulator = parts[0].to(torch.float32)
    for rank in range(1, parts.shape[0]):
        accumulator = accumulator + parts[rank].to(torch.float32)
    # A -0.0 sum leaves as +0.0, as the kernel stores it.
    out.copy_((accumulator + 0.0).to(out.dtype))
    return out


class Collective(enum.Enum):
    """The collectives ``AutoBackend.route`` decides for."""

    ALL_REDUCE = "all_reduce"
    REDUCE_SCATTER = "reduce_scatter"
    TOKEN_REDUCE_SCATTER = "token_reduce_scatter"
    ALL_GATHER = "all_gather"
    TOKEN_ALL_GATHER = "token_all_gather"

    @property
    def is_reduction(self) -> bool:
        return self in (
            Collective.ALL_REDUCE,
            Collective.REDUCE_SCATTER,
            Collective.TOKEN_REDUCE_SCATTER,
        )


class Route(enum.Enum):
    """Which implementation serves a collective."""

    # The vendor collective (NCCL / RCCL).
    NCCL = "nccl"
    # NCCL data movement plus the rank-ordered fp32 fold: batch-invariant,
    # at world_size x the traffic for an all-reduce.
    ORDERED_FOLD = "ordered_fold"
    # Symmetric-memory multicast: multicast stores for the gathers, the
    # in-switch reduction for the token reduce-scatter (performance only).
    MULTIMEM = "multimem"
    # The all-reduce's performance tiers (trtllm / Iris / NCCL), outside
    # any numerics contract.
    TIERED = "tiered"


if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication.trtllm import (
        TrtllmAllGatherState,
        TrtllmReduceScatterState,
    )


class _OneShotTokenStates(NamedTuple):
    """A group's prepared one-shot token reduce-scatter and all-gather states."""

    reduction: "TrtllmReduceScatterState"
    gather: "TrtllmAllGatherState"


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` contiguous at a 16-byte aligned address: itself, or a copy."""
    tensor = tensor.contiguous()
    return tensor.clone() if tensor.data_ptr() % 16 else tensor


def _one_hop_score_rows(rows: int, row_bytes: int, float_cap_bytes: int) -> int:
    """Rows per one-hop call of a score gather, or 0 where NCCL's gather is faster."""
    if not 0 < row_bytes <= float_cap_bytes:
        return 0
    chunk = min(rows, float_cap_bytes // row_bytes)
    # Two one-hop calls beat NCCL's gather up to 1.75x the capacity (8 ranks).
    if rows > 2 * chunk or rows * row_bytes > 7 * float_cap_bytes // 4:
        return 0
    return chunk


def _one_hop_joint_rows(
    rows: int, row_score_bytes: int, rider_bytes: int, float_cap_bytes: int
) -> int:
    """Rows per one-hop call of a score gather with a rider, or 0 for NCCL."""
    if rider_bytes % 16 or rows * row_score_bytes % 16:
        return 0
    chunk = _one_hop_score_rows(rows, row_score_bytes + rider_bytes, float_cap_bytes)
    # Chunked calls start scores at a row boundary, which must be 16-byte aligned.
    if chunk < rows and row_score_bytes % 16:
        return 0
    return chunk


class AutoBackend(CommBackend):
    """Composite backend that selects the best strategy per call."""

    def __init__(self):
        self._nccl = NcclBackend()
        self._trtllm_ar = TrtllmAllReduceBackend(fallback=self._nccl)
        self._iris = IrisBackend(fallback=self._nccl)
        self._rsag = TritonRSAGBackend(fallback=self._nccl)
        # Projection fallbacks retain Auto's ordinary routing and numerics.
        self._projection = ProjectionBackend(fallback=self)
        # Lamport token/channel-shard exchanges prepared by layers at build
        # time (prepare_shard_exchange), keyed by (group, full channel width).
        self._shard_exchanges: dict[tuple[Group, int], object] = {}
        # One-hop LL exchanges of small payloads (prepare_small_exchange).
        self._small_exchanges: dict[Group, object] = {}
        self._multicast_selections: dict[Group, object] = {}
        # One-hop LL broadcasts from a group's first rank (prepare_broadcast).
        self._broadcasts: dict[Group, object] = {}
        # One-shot token RS/AG states (prepare_token_rsag), keyed by (group, width).
        self._token_rsag: dict[tuple[Group, int], _OneShotTokenStates] = {}

    @property
    def nccl(self) -> NcclBackend:
        return self._nccl

    @property
    def iris(self) -> IrisBackend:
        return self._iris

    @property
    def trtllm_ar(self) -> TrtllmAllReduceBackend:
        return self._trtllm_ar

    def configure(self, use_pynccl: bool = False) -> None:
        self._nccl.configure(use_pynccl=use_pynccl)

    def for_named_groups(self, name: str) -> CommBackend:
        # NCCL alone: the low-latency backends hold per-group state prepared
        # for the shared groups.
        return self._nccl.for_named_groups(name)

    @staticmethod
    def _force_deterministic_rsag() -> bool:
        return bool(global_server_args_dict.get("force_deterministic_rsag", False))

    @staticmethod
    def _batch_invariant_collectives() -> bool:
        return bool(global_server_args_dict.get("batch_invariant_collectives", False))

    def _ordered_fold_all_reduce(
        self, tensor: torch.Tensor, group: Group, op
    ) -> torch.Tensor:
        """All-gather the partials and fold them in fixed rank order.

        Every element folds rank 0..n-1 left to right in fp32 with one final
        rounding, independent of the tensor's shape -- unlike a ring
        all-reduce, whose per-element association order follows the
        size-dependent chunking. An armed trtllm workspace that holds the
        rows folds the same way in one kernel and returns a new tensor; the
        gather path works in place like the NCCL all-reduce.
        """
        if op is not None and op != torch.distributed.ReduceOp.SUM:
            raise ValueError("batch-invariant collectives fold SUM reductions only")
        world_size = len(group)
        if world_size == 1:
            return tensor
        if not self._force_deterministic_rsag() and self._trtllm_ar.has_trtllm_ar(
            group
        ):
            folded = self._trtllm_ar.ordered_all_reduce(tensor, group)
            if folded is not None:
                return folded
        rows = tensor.contiguous().view(-1, tensor.shape[-1] if tensor.dim() else 1)
        if current_platform().is_amd and not self._iris.gathers_in_one_launch(
            rows, group
        ):
            # Past one Iris launch, NCCL's row gather is faster (TP4 MI350, 2048
            # rows of 2304: 221 against 778 us) and is already rank-major.
            parts = rows.new_empty((world_size, *rows.shape))
            self._nccl.all_gather_single(parts.view(-1, rows.shape[1]), rows, group)
        else:
            # Last-dim gather on the multicast kernels: [rows, world * width], rank-major.
            gathered = self.all_gather(rows, group, dim=-1)
            parts = gathered.view(rows.shape[0], world_size, rows.shape[1]).transpose(
                0, 1
            )
        ordered_fold_sum(parts, rows)
        if rows.data_ptr() != tensor.data_ptr():
            tensor.copy_(rows.view(tensor.shape))
        return tensor

    def _ordered_fold_reduce_scatter(
        self, tensor: torch.Tensor, group: Group
    ) -> torch.Tensor:
        """Exchange each rank's chunks, then fold them in fixed rank order.

        ``tensor`` holds ``len(group)`` equal chunks along dim 0, chunk ``i``
        destined for the group's ``i``-th rank. The all-to-all moves the same
        bytes a reduce-scatter does; each rank then folds the chunks it
        received from ranks 0..n-1 in fp32, so its output does not depend on
        the payload size the way a ring reduce-scatter's association does.
        """
        world_size = len(group)
        if world_size == 1:
            return tensor
        if tensor.shape[0] % world_size:
            raise ValueError(
                f"reduce-scatter input rows ({tensor.shape[0]}) must split evenly "
                f"across {world_size} ranks"
            )
        received = torch.empty_like(tensor)
        self._nccl.all_to_all_single(received, tensor.contiguous(), group)
        parts = received.view(
            (world_size, tensor.shape[0] // world_size, *tensor.shape[1:])
        )
        return ordered_fold_sum(parts, torch.empty_like(parts[0]))

    def _ordered_fold_token_reduce_scatter(
        self, tensor: torch.Tensor, group: Group, scattered_num_tokens: list[int]
    ) -> torch.Tensor:
        """Token reduce-scatter through the ordered fold (uneven token split).

        Pads every rank's token slice to the largest one, as the NCCL path
        does, so the exchange splits evenly; the padding rows are dropped.
        """
        max_tokens = max(scattered_num_tokens)
        padded = tensor.new_zeros(
            (len(scattered_num_tokens) * max_tokens, tensor.shape[-1])
        )
        offset = 0
        for rank_index, count in enumerate(scattered_num_tokens):
            padded[rank_index * max_tokens : rank_index * max_tokens + count].copy_(
                tensor[offset : offset + count]
            )
            offset += count
        folded = self._ordered_fold_reduce_scatter(padded, group)
        rank_index = group.index(torch.distributed.get_rank())
        return folded[: scattered_num_tokens[rank_index]].contiguous()

    @staticmethod
    def _group_spans_nodes(group: Group) -> bool:
        mapping = global_server_args_dict.get("mapping")
        if mapping is None or not mapping.nprocs_per_node:
            return False
        nprocs_per_node = mapping.nprocs_per_node
        return len({rank // nprocs_per_node for rank in group}) > 1

    @staticmethod
    def _iris_maps_world() -> bool | None:
        """Whether the Iris heap, which spans the world, can map every rank.

        Distributed initialization decides this on AMD; None before it does,
        or off AMD, where the Iris module is never loaded.
        """
        if not current_platform().is_amd:
            return None
        from tokenspeed_kernel.ops.communication.iris import iris_maps_world

        return iris_maps_world()

    def _iris_reaches(self, group: Group) -> bool:
        """Whether Iris may run over ``group``.

        An AMD GPU without Iris kernels and a world the heap cannot map keep
        every group on NCCL. Groups spanning nodes also need gfx1250 and a world
        known to be mapped; before that is decided, only node-local groups
        qualify.
        """
        platform = current_platform()
        if platform.is_amd and not iris_kernels_supported(platform):
            return False
        maps_world = self._iris_maps_world()
        if not self._group_spans_nodes(group):
            return maps_world is not False
        return platform.is_cdna5 and maps_world is True

    @staticmethod
    def _multicast_reachable(group: Group) -> bool:
        """Whether symmetric-memory multicast can map across ``group``.

        The rsag paths rendezvous a symmetric buffer and store through its
        multicast pointer, so a group the fabric cannot map hangs inside the
        rendezvous instead of falling back. Topology alone was too strict --
        a rack's NVLink domain can span hosts, and vetoing on spread gives
        those groups NCCL forever -- so it now only admits, and anything
        crossing a host is probed rather than refused.

        The rank count is not a substitute for the topology test. ``Mapping``
        builds strided groups: an attention DP group is ``(0, 8)`` at
        ``attn_tp_size=8``, which is smaller than one host's device count while
        living on two hosts, so counting would admit it with no probe at all.

        The world fabric map is gathered during distributed initialization, so
        the group verdict is a local lookup with no dispatch-time collective.
        """
        from tokenspeed_kernel.ops.communication.fabric import group_has_fabric

        if not AutoBackend._group_spans_nodes(group):
            return True
        return group_has_fabric(group)

    def route(
        self, collective: Collective, tensor: torch.Tensor, group: Group
    ) -> Route:
        """The one routing decision for every collective this backend serves.

        In precedence order:

        1. ``--force-deterministic-rsag``: no symmetric-memory path. A
           reduction takes the ordered fold under
           ``--batch-invariant-collectives`` and NCCL otherwise; a gather
           takes NCCL.
        2. ``--batch-invariant-collectives``: one association order per
           reduction, independent of the batch. Every reduction takes the
           ordered fold. The NVLS in-switch reduction does not qualify even
           with a fixed issuer: its association order moves with a row's
           offset in the buffer, so a row reduced at another position in
           another batch can round differently (docs/design/numerics.md,
           "Why not the in-switch reduction").
        3. Otherwise the performance defaults: gathers and the token
           reduce-scatter take the multicast kernels where multicast reaches
           (the RSAG backend itself falls back to NCCL past its capacity),
           the plain reduce-scatter NCCL, the all-reduce its tiered dispatch.

        Gathers are pure data movement, so the envelope leaves them to the
        performance default.
        """
        if collective.is_reduction and self._batch_invariant_collectives():
            return Route.ORDERED_FOLD
        if self._force_deterministic_rsag():
            return Route.NCCL
        if collective is Collective.ALL_REDUCE:
            return Route.TIERED
        if collective is Collective.REDUCE_SCATTER:
            return Route.NCCL
        return Route.MULTIMEM if self._multicast_reachable(group) else Route.NCCL

    # ---- Token-aware ops ----

    def _token_rsag_states(
        self, collective: Collective, like: torch.Tensor, group: Group, rows: int
    ) -> _OneShotTokenStates | None:
        """The prepared one-shot states when they serve ``rows`` rows per rank."""
        prepared = self._token_rsag.get((group, like.size(-1)))
        if (
            prepared is None
            or like.dtype != torch.bfloat16
            or not 0 < rows <= prepared.reduction.max_rows
            or self.route(collective, like, group) is not Route.MULTIMEM
        ):
            return None
        return prepared

    @staticmethod
    def _one_shot_token_reduce_scatter(
        reduction: "TrtllmReduceScatterState",
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        """Sum the ranks' partials of this rank's rows through the one-shot RS."""
        from tokenspeed_kernel.ops.communication.trtllm import trtllm_reduce_scatter

        rows = max(scattered_num_tokens)
        partial = reduction.input_buffer(rows)
        borrowed = partial.data_ptr() == tensor.data_ptr()
        if not borrowed or any(count != rows for count in scattered_num_tokens):
            # Rank r's rows start at r * rows of the padded partial.
            source = tensor.clone() if borrowed else tensor
            start = 0
            for rank, count in enumerate(scattered_num_tokens):
                partial[rank * rows : rank * rows + count].copy_(
                    source[start : start + count]
                )
                start += count
        owned = trtllm_reduce_scatter(reduction, partial, rows)
        return owned[: scattered_num_tokens[group.index(torch.distributed.get_rank())]]

    @staticmethod
    def _one_shot_token_all_gather(
        gather: "TrtllmAllGatherState",
        tensor: torch.Tensor,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        """Gather every rank's rows, in rank order, through the one-shot AG."""
        from tokenspeed_kernel.ops.communication.trtllm import trtllm_allgather

        rows = max(scattered_num_tokens)
        local = tensor.contiguous()
        if local.size(0) != rows:
            padding = local.new_empty(rows - local.size(0), local.size(1))
            local = torch.cat((local, padding))
        padded = local.new_empty(len(scattered_num_tokens) * rows, local.size(1))
        trtllm_allgather(gather, local, padded)
        if all(count == rows for count in scattered_num_tokens):
            return padded
        return torch.cat(
            [
                padded[rank * rows : rank * rows + count]
                for rank, count in enumerate(scattered_num_tokens)
            ]
        )

    def _direct_token_rsag_state(self, tensor: torch.Tensor, group: Group, rows: int):
        if (
            current_platform().is_nvidia
            and tensor.dtype == torch.bfloat16
            and tensor.size(-1) % 8 == 0
            and self.route(Collective.TOKEN_REDUCE_SCATTER, tensor, group)
            is Route.MULTIMEM
        ):
            return self._rsag.token_state(group, tensor.size(-1), rows)
        return None

    def acquire_token_reduce_scatter_input(
        self, like: torch.Tensor, group: Group
    ) -> torch.Tensor | None:
        # Rows split evenly over the group land where the one-shot RS reads them.
        rows, uneven = divmod(like.size(0), len(group))
        prepared = (
            None
            if uneven
            else self._token_rsag_states(
                Collective.TOKEN_REDUCE_SCATTER, like, group, rows
            )
        )
        if prepared is not None:
            return prepared.reduction.input_buffer(rows)
        state = self._direct_token_rsag_state(like, group, like.size(0))
        return state.comm_buff[: like.size(0)] if state is not None else None

    def token_add3_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
        addends: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        prepared = self._token_rsag_states(
            Collective.TOKEN_ALL_GATHER, tensor, group, max(scattered_num_tokens)
        )
        if prepared is not None:
            from tokenspeed_kernel.ops.activation.triton import add3

            # add3 keeps the multicast FP32 order; -0.0 may arrive as +0.0.
            rows = tensor if addends is None else add3(tensor, *addends)
            return self._one_shot_token_all_gather(
                prepared.gather, rows, scattered_num_tokens
            )
        if addends is None:
            return self.token_all_gather(tensor, group, scattered_num_tokens)
        state = self._direct_token_rsag_state(tensor, group, sum(scattered_num_tokens))
        if state is None:
            return super().token_add3_all_gather(
                tensor, group, scattered_num_tokens, addends
            )
        from tokenspeed_kernel.ops.communication.triton import nvidia_rsag_all_gather

        return nvidia_rsag_all_gather(
            state, tensor, token_list_in_group=scattered_num_tokens, addends=addends
        )

    def token_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        if self.route(Collective.TOKEN_ALL_GATHER, tensor, group) is Route.MULTIMEM:
            return self._rsag.token_all_gather(tensor, group, scattered_num_tokens)
        return self._nccl.token_all_gather(tensor, group, scattered_num_tokens)

    def token_reduce_scatter(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        prepared = self._token_rsag_states(
            Collective.TOKEN_REDUCE_SCATTER, tensor, group, max(scattered_num_tokens)
        )
        if prepared is not None:
            return self._one_shot_token_reduce_scatter(
                prepared.reduction, tensor, group, scattered_num_tokens
            )
        route = self.route(Collective.TOKEN_REDUCE_SCATTER, tensor, group)
        if route is Route.ORDERED_FOLD:
            return self._ordered_fold_token_reduce_scatter(
                tensor, group, scattered_num_tokens
            )
        if route is Route.MULTIMEM:
            return self._rsag.token_reduce_scatter(tensor, group, scattered_num_tokens)
        return self._nccl.token_reduce_scatter(tensor, group, scattered_num_tokens)

    # ---- Public CommBackend interface ----

    def get_prepared_all_gather(self, group: Group, dtype: torch.dtype):
        if current_platform().is_nvidia:
            # One lamport exchange on the all-reduce workspace; the NCCL-only knob keeps NCCL.
            if self._force_deterministic_rsag():
                return None
            return self._trtllm_ar.prepared_lamport_all_gather(group, dtype)
        # Unlike the all-reduce gates, gathers keep spanning groups on NCCL even
        # where Iris maps other nodes: the column gather is unvalidated across
        # the gfx1250 fabric.
        if (
            not iris_kernels_supported(current_platform())
            or len(group) not in (4, 8)
            or self._force_deterministic_rsag()
            or self._group_spans_nodes(group)
            or self._trtllm_ar.has_trtllm_ar(group)
        ):
            return None
        return self._iris.get_prepared_all_gather(group, dtype)

    def broadcast_from_first_rank(self, tensor: torch.Tensor, group: Group) -> bool:
        state = self._broadcasts.get(group)
        # Only the size decides, which every rank of a call shares.
        if state is not None and state.serves(tensor.numel() * tensor.element_size()):
            from tokenspeed_kernel.ops.communication.cute_dsl import (
                cute_dsl_ll_broadcast,
            )

            target = _aligned(tensor)
            cute_dsl_ll_broadcast(state, target)
            if target is not tensor:
                tensor.copy_(target)
            return True
        if (
            not current_platform().is_cdna4
            or len(group) not in (4, 8)
            or self._group_spans_nodes(group)
        ):
            return False
        return self._iris.broadcast_from_first_rank(tensor, group)

    def try_word_max(self, words: torch.Tensor, group: Group) -> bool:
        return self._iris.try_word_max(words, group)

    def vocab_argmax(
        self, logits: torch.Tensor, group: Group, vocab_offset: int
    ) -> torch.Tensor | None:
        return self._iris.vocab_argmax(logits, group, vocab_offset)

    def prepare_word_max(self, group: Group, max_rows: int) -> bool:
        if not self.can_prepare_all_reduce_buffers(group, torch.bfloat16):
            return False
        return self._iris.prepare_word_max(group, max_rows)

    def all_reduce(
        self,
        tensor: torch.Tensor | tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if self._batch_invariant_collectives():
            # Each tensor folds on its own; grouping is a NCCL optimization
            # the contract has no use for.
            if isinstance(tensor, torch.Tensor):
                return self._all_reduce_one(tensor, group, op)
            return tuple(self._all_reduce_one(value, group, op) for value in tensor)
        if not isinstance(tensor, torch.Tensor):
            tensors = tensor
            if len(tensors) == 0:
                raise ValueError("all-reduce requires at least one tensor")
            use_nccl = self._force_deterministic_rsag() or not self._iris_reaches(group)
            if (
                not use_nccl
                and current_platform().is_amd
                and self._iris.can_reduce_outputs(tensors, group, op=op)
            ):
                return self._iris.all_reduce(tensors, group, op=op)
            # Collections past the one-shot window are headed for NCCL;
            # grouping avoids the copy required to concatenate them first.
            use_nccl = use_nccl or all(
                value.numel() * value.element_size() > MAX_ONESHOT_BYTES
                for value in tensors
            )
            use_nccl = use_nccl or (
                current_platform().is_amd
                and sum(value.numel() * value.element_size() for value in tensors)
                > self._iris.producer_direct_max_bytes
            )
            if use_nccl and len(tensors) == 2:
                return self._nccl.all_reduce_two(*tensors, group, op=op)
            return super().all_reduce(tensors, group, op=op)
        return self._all_reduce_one(tensor, group, op)

    def _all_reduce_one(self, tensor: torch.Tensor, group: Group, op) -> torch.Tensor:
        """All-reduce a single tensor along the route ``route`` picked for it."""
        route = self.route(Collective.ALL_REDUCE, tensor, group)
        if route is Route.ORDERED_FOLD and op in (
            torch.distributed.ReduceOp.MAX,
            torch.distributed.ReduceOp.MIN,
        ):
            # Max and min are exact in any reduction order, so NCCL already
            # gives the batch-invariant result the fold exists for.
            return self._nccl.all_reduce(tensor, group, op=op)
        if route is Route.ORDERED_FOLD:
            return self._ordered_fold_all_reduce(tensor, group, op)
        if route is Route.NCCL:
            return self._nccl.all_reduce(tensor, group, op=op)
        # Tiered dispatch -- first match wins. This is Tier 1 (which backend);
        # the trtllm backend then runs Tier 2 (mnnvl vs IPC, by pattern, payload
        # bytes and the IPC kernel's strategy) inside _ar_fusion_workspace.
        #   1. trtllm_ar armed for this group ...... trtllm_ar   (mnnvl / IPC fusion)
        #   2. group Iris cannot map ............... NCCL
        #   3. producer-owned memory or Iris can run Iris
        #   4. otherwise ........................... NCCL
        # trtllm_ar carries an mnnvl workspace that spans nodes; it is only
        # armed for a group when that succeeded, so has_trtllm_ar() is itself
        # the "usable here" test. Checking it before the cross-node NCCL
        # fallback is what lets a cross-node group use mnnvl at all -- otherwise
        # the workspace is armed and never called.
        if self._trtllm_ar.has_trtllm_ar(group):
            return self._trtllm_ar.all_reduce(tensor, group, op=op)
        if not self._iris_reaches(group):
            return self._nccl.all_reduce(tensor, group, op=op)
        if self._iris.can_reduce_outputs((tensor,), group, op=op):
            # The producer wrote into acquired Iris symmetric memory, so the
            # reduction skips the staging copy.
            return self._iris.all_reduce((tensor,), group, op=op)[0]
        if self._iris.can_run(tensor, group, op=op):
            return self._iris.all_reduce(tensor, group, op=op)
        return self._nccl.all_reduce(tensor, group, op=op)

    def supports_all_reduce_sconv(
        self, x: torch.Tensor, weight: torch.Tensor, group: Group
    ) -> bool:
        # The fusion sums as the tiered dispatch's trtllm all-reduce does;
        # the batch-invariant and deterministic routes keep fusions off.
        return (
            self.route(Collective.ALL_REDUCE, x, group) is Route.TIERED
            and self._trtllm_ar.has_trtllm_ar(group)
            and self._trtllm_ar.supports_all_reduce_sconv(x, weight, group)
        )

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
        return self._trtllm_ar.all_reduce_sconv(
            x,
            weight,
            ring,
            cu_seqlens,
            seq_idx,
            cache_indices,
            has_initial_state,
            seq_lens,
            block_table,
            checkpoint,
            output_scale,
            group,
            fp32_acc=False,
        )

    def supports_all_reduce_mhc_norm(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        group: Group,
        *,
        routed_top_k: int | None = None,
    ) -> bool:
        return (
            not self._batch_invariant_collectives()
            and not self._force_deterministic_rsag()
            and self._trtllm_ar.supports_all_reduce_mhc_norm(
                x, norm_weight, group, routed_top_k=routed_top_k
            )
        )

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
        return self._trtllm_ar.all_reduce_mhc_norm(
            x, residual, post, comb, pre, weight, eps, group, fp8_out=fp8_out
        )

    def defers_all_reduce_to_mhc_post(self) -> bool:
        # The AMD fusion is Iris's all-reduce + mHC post; CUDA's is TRT-LLM's
        # all-reduce + mHC post + norm.
        return current_platform().is_amd

    def supports_all_reduce_mhc_post(self, x: torch.Tensor, group: Group) -> bool:
        """Admit Iris's fused all-reduce and mHC post where all_reduce_mhc_post runs it."""
        return (
            current_platform().is_amd
            and not self._batch_invariant_collectives()
            and not self._force_deterministic_rsag()
            and self.route(Collective.ALL_REDUCE, x, group) is Route.TIERED
            and not self._trtllm_ar.has_trtllm_ar(group)
            and not self._group_spans_nodes(group)
            and self._iris_reaches(group)
            and self._iris.supports_all_reduce_mhc_post(x, group)
        )

    def all_reduce_mhc_post(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        group: Group,
        addend: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Delegate fused all-reduce and mHC post to Iris when routing permits.

        Return None unless AMD uses a node-local tiered route without trtllm.
        """
        # The fused mHC kernel runs only on gfx950, which keeps groups spanning
        # nodes on NCCL. It stays node-local even where the Iris all-reduce spans trays.
        if (
            not current_platform().is_amd
            or self.route(Collective.ALL_REDUCE, tensor, group) is not Route.TIERED
            or self._trtllm_ar.has_trtllm_ar(group)
            or self._group_spans_nodes(group)
            or not self._iris_reaches(group)
        ):
            return None
        return self._iris.all_reduce_mhc_post(
            tensor, residual, post, comb, group, addend
        )

    def prepare_all_reduce_lane(self, group: Group, hidden_dim: int) -> bool:
        return self._trtllm_ar.ensure_group_lane(group, hidden_dim)

    def can_prepare_all_reduce_buffers(self, group: Group, dtype: torch.dtype) -> bool:
        """Whether this group's performance route permits Iris preparation."""
        return not (
            not current_platform().is_amd
            or len(group) <= 1
            or dtype != torch.bfloat16
            or self._force_deterministic_rsag()
            or self._batch_invariant_collectives()
            or not self._iris_reaches(group)
            or self._trtllm_ar.has_trtllm_ar(group)
        )

    def prepare_all_reduce_buffers(
        self,
        group: Group,
        *,
        staged_max_numel: int,
        producer_direct_max_numel: int,
        dtype: torch.dtype,
    ) -> bool:
        if not self.can_prepare_all_reduce_buffers(group, dtype):
            return False
        return self._iris.prepare_all_reduce_buffers(
            group,
            staged_max_numel=staged_max_numel,
            producer_direct_max_numel=producer_direct_max_numel,
            dtype=dtype,
        )

    def prepare_all_reduce_runtime(self, group: Group, dtype: torch.dtype) -> bool:
        if not self.can_prepare_all_reduce_buffers(group, dtype):
            return False
        return self._iris.prepare_all_reduce_runtime(group, dtype)

    def reserve_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> None:
        if self.can_prepare_all_reduce_buffers(group, dtype):
            self._iris.reserve_lamport_two_shot(group, max_numel, dtype)

    def prepare_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> bool:
        if not self.can_prepare_all_reduce_buffers(group, dtype):
            return False
        return self._iris.prepare_lamport_two_shot(group, max_numel, dtype)

    def can_acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> bool:
        """Whether ``acquire_all_reduce_outputs`` returns producer-direct memory.

        Mirrors the routing in ``acquire_all_reduce_outputs`` below: the cases
        that fall through to ``super()`` there get ordinary allocations, so they
        answer False here.
        """
        if (
            self._force_deterministic_rsag()
            or self._batch_invariant_collectives()
            or not self._iris_reaches(group)
            or self._trtllm_ar.has_trtllm_ar(group)
        ):
            return False
        if current_platform().is_amd:
            return self._iris.can_acquire_outputs(
                shapes, like, group, spans_nodes=self._group_spans_nodes(group), op=op
            )
        return self._iris.can_acquire_all_reduce_outputs(shapes, like, group, op=op)

    def acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> tuple[torch.Tensor, ...]:
        """Acquire ordinary or producer-direct all-reduce outputs."""
        # The fold and NCCL read ordinary tensors; the
        # producer-direct staging below only serves the Iris all-reduce.
        if (
            self._force_deterministic_rsag()
            or self._batch_invariant_collectives()
            or not self._iris_reaches(group)
            or self._trtllm_ar.has_trtllm_ar(group)
        ):
            return super().acquire_all_reduce_outputs(shapes, like, group, op=op)
        if current_platform().is_amd:
            return self._iris.acquire_outputs(
                shapes, like, group, spans_nodes=self._group_spans_nodes(group), op=op
            )
        return self._iris.acquire_all_reduce_outputs(shapes, like, group, op=op)

    def all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int = 0
    ) -> torch.Tensor:
        if (
            self.route(Collective.ALL_GATHER, tensor, group) is Route.MULTIMEM
            and tensor.dim() == 2
            and dim in (-1, tensor.dim() - 1)
        ):
            # Spanning groups stay off Iris here too; see get_prepared_all_gather.
            if (
                iris_kernels_supported(current_platform())
                and not self._group_spans_nodes(group)
                and self._iris_reaches(group)
                and not self._trtllm_ar.has_trtllm_ar(group)
            ):
                return self._iris.all_gather(tensor, group, dim)
            # Small rows ride the all-reduce workspace's barrier-free exchange.
            gathered = self._trtllm_ar.lamport_all_gather(tensor, group)
            if gathered is None:
                gathered = self._small_all_gather(tensor, group, dim)
            if gathered is not None:
                return gathered
            return self._rsag.all_gather(tensor, group, dim)
        gathered = self._small_all_gather(tensor, group, dim)
        if gathered is not None:
            return gathered
        return self._nccl.all_gather(tensor, group, dim)

    def _small_all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int
    ) -> torch.Tensor | None:
        """Run ``all_gather`` through the group's prepared one-hop exchange.

        Returns None where the exchange does not serve ``tensor``.
        """
        state = self._small_exchanges.get(group)
        # Only the size decides, which every rank of a call shares.
        if state is None or not state.serves(
            tensor.numel() * tensor.element_size(), floats=False
        ):
            return None
        from tokenspeed_kernel.ops.communication.cute_dsl import cute_dsl_ll_all_gather

        # NCCL's layout: rank blocks gathered along dim 0, then moved to ``dim``.
        world = len(group)
        gathered = tensor.new_empty((world * tensor.shape[0], *tensor.shape[1:]))
        cute_dsl_ll_all_gather(state, _aligned(tensor), gathered)
        dim = dim + tensor.dim() if dim < 0 else dim
        if dim == 0:
            return gathered
        blocks = gathered.reshape((world, *tensor.shape)).unbind(0)
        return torch.cat(blocks, dim=dim)

    def acquire_exchange_input(
        self, nbytes: int, like: torch.Tensor, group: Group
    ) -> torch.Tensor:
        if self._iris_reaches(group):
            return self._iris.acquire_exchange_input(nbytes, like, group)
        return super().acquire_exchange_input(nbytes, like, group)

    def _takes_pull_exchange(self, group: Group) -> bool:
        """Whether ``group`` may get an Iris pull exchange of its own: two to
        eight CDNA4 ranks whose Iris state this backend may prepare (the
        exchange pulls through that state's peers)."""
        return (
            current_platform().is_cdna4
            and len(group) <= 8
            and self.can_prepare_all_reduce_buffers(group, torch.bfloat16)
        )

    def reserve_pull_exchange(self, group: Group, max_bytes: int) -> None:
        if max_bytes <= 0 or not self._takes_pull_exchange(group):
            return
        from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
            IrisPullExchange,
        )
        from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap

        reserve_iris_heap(
            f"pull_exchange{group}",
            IrisPullExchange.heap_bytes(max_bytes, len(group)),
        )

    def prepare_pull_exchange(self, group: Group, max_bytes: int) -> bool:
        if max_bytes <= 0 or not self._takes_pull_exchange(group):
            return False
        prepared = self._iris.pull_exchange(group)
        if prepared is not None:
            # A model prepared the group's exchange: its storage may be
            # captured already, so it is kept rather than grown.
            return prepared.max_bytes >= max_bytes
        if not self.prepare_all_reduce_runtime(group, torch.bfloat16):
            return False
        from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
            IrisPullExchange,
        )

        peers = self._iris.state(group, torch.bfloat16).peers
        exchange = IrisPullExchange(peers, max_bytes)
        peers.finish_prepare()
        self._iris.install_pull_exchange(group, exchange)
        return True

    def lends_exchange_input(self, nbytes: int, group: Group) -> bool:
        return self._iris_reaches(group) and self._iris.lends_exchange_input(
            nbytes, group
        )

    def try_combine_records(
        self,
        records: torch.Tensor,
        group: Group,
        *,
        head_dim: int,
        partial_dtype: torch.dtype,
        output_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        # The combine is the unfused one's, bit for bit, so neither the
        # batch-invariant envelope nor determinism vetoes it.
        if self._iris_reaches(group):
            return self._iris.try_combine_records(
                records,
                group,
                head_dim=head_dim,
                partial_dtype=partial_dtype,
                output_dtype=output_dtype,
            )
        return None

    def score_gather_takes_rider(
        self, rows: int, score_row_bytes: int, rider_row_bytes: int, group: Group
    ) -> bool:
        state = self._small_exchanges.get(group)
        if state is None or _one_hop_joint_rows(
            rows, score_row_bytes, rider_row_bytes, state.float_cap_bytes
        ):
            return True
        # Past the joint bound: the scores alone in one call, the rider beside them.
        return not state.serves(rows * score_row_bytes, floats=True)

    def supports_gather_owned_topk(
        self, rows: int, topk: int, group: Group, rider_bytes: int
    ) -> bool:
        # The selection is the gathered one's, bit for bit.
        return self._iris_reaches(group) and self._iris.supports_gather_owned_topk(
            rows, topk, group, rider_bytes
        )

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
        self._iris.gather_owned_topk(
            scores,
            positions,
            local_page_table,
            query_requests,
            group,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
            rider=rider,
            gathered_rider=gathered_rider,
        )

    def prepare_small_exchange(
        self,
        group: Group,
        cap_bytes: int,
        float_cap_bytes: int,
        score_cap_bytes: int,
        timeout_ns: int,
    ) -> bool:
        # Pure data movement over symmetric memory; the NCCL-only switch keeps NCCL.
        if group in self._small_exchanges:
            state = self._small_exchanges[group]
            return (
                state.cap_bytes >= cap_bytes
                and state.float_cap_bytes >= float_cap_bytes
                and state.score_cap_bytes >= score_cap_bytes
            )
        if len(group) < 2 or not current_platform().is_nvidia:
            return False
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            create_ll_exchange_state,
        )

        coordination = pg_manager.get_process_group("gloo", group)
        state = create_ll_exchange_state(
            coordination,
            torch.device("cuda", torch.cuda.current_device()),
            cap_bytes=cap_bytes,
            float_cap_bytes=float_cap_bytes,
            score_cap_bytes=score_cap_bytes,
            timeout_ns=timeout_ns,
            eligible=not self._force_deterministic_rsag(),
        )
        if state is None:
            return False
        self._small_exchanges[group] = state
        return True

    def prepare_multicast_selection(self, group: Group, *, eligible: bool) -> None:
        state = self._small_exchanges.get(group)
        if state is None or group in self._multicast_selections:
            return
        from tokenspeed_kernel.ops.attention.dsa.cute_dsl import (
            create_multicast_selection,
        )

        coordination = pg_manager.get_process_group("gloo", group)
        selection = create_multicast_selection(coordination, state, eligible=eligible)
        if selection is not None:
            self._multicast_selections[group] = selection

    def multicast_selection(self, group: Group):
        return self._multicast_selections.get(group)

    def owned_scores(self, nbytes: int, group: Group) -> PeerScores | None:
        state = self._small_exchanges.get(group)
        region = None if state is None else state.scores(nbytes)
        if region is None:
            return None
        local, peers = region
        return PeerScores(local=local, peers=peers)

    def prepare_broadcast(self, group: Group, cap_bytes: int, timeout_ns: int) -> bool:
        # Pure data movement over symmetric memory; the NCCL-only switch keeps NCCL.
        if group in self._broadcasts:
            return self._broadcasts[group].cap_bytes >= cap_bytes
        from tokenspeed_kernel.ops.communication.iris import iris_broadcast_supported

        if (
            iris_broadcast_supported(len(group), cap_bytes)
            and not self._group_spans_nodes(group)
            and self.can_prepare_all_reduce_buffers(group, torch.bfloat16)
        ):
            # broadcast_from_first_rank's Iris arm (Lamport mailboxes) instead
            # of the RCCL broadcast inside every decode graph, for calls it
            # sends in one round; larger ones keep RCCL.
            return self._iris.prepare_broadcast(group, cap_bytes)
        if len(group) < 2 or not current_platform().is_nvidia:
            return False
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            create_ll_broadcast_state,
        )

        process_group = pg_manager.get_process_group("gloo", group)
        state = create_ll_broadcast_state(
            process_group,
            torch.device("cuda", torch.cuda.current_device()),
            root=torch.distributed.get_group_rank(process_group, group[0]),
            cap_bytes=cap_bytes,
            timeout_ns=timeout_ns,
            eligible=not self._force_deterministic_rsag(),
        )
        if state is None:
            return False
        self._broadcasts[group] = state
        return True

    def all_gather_float_words_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        # Words travel as themselves when the prepared exchange serves the size.
        state = self._small_exchanges.get(group)
        payload = input.numel() * input.element_size()
        received = output.numel() * output.element_size()
        if (
            state is None
            or not state.serves(payload, floats=True)
            or received != payload * len(group)
        ):
            return self.all_gather_single(output, input, group)
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            cute_dsl_ll_all_gather_floats,
        )

        target = output
        if not output.is_contiguous() or output.data_ptr() % 16:
            target = torch.empty(output.shape, dtype=output.dtype, device=output.device)
        cute_dsl_ll_all_gather_floats(state, _aligned(input), target)
        if target is not output:
            output.copy_(target)

    def prepare_score_gather(
        self,
        shape: tuple[int, int],
        dtype: torch.dtype,
        like: torch.Tensor,
        group: Group,
        query: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ScoreGather]:
        state = self._small_exchanges.get(group)
        rows, width = shape
        chunk = (
            0
            if state is None or query is None
            else _one_hop_joint_rows(
                rows, width * dtype.itemsize, query.shape[1], state.float_cap_bytes
            )
        )
        if chunk == 0:
            return super().prepare_score_gather(shape, dtype, like, group, query)

        from tokenspeed_kernel.ops.communication.cute_dsl import (
            cute_dsl_ll_all_gather_with_query,
        )

        local = like.new_empty(shape, dtype=dtype)

        def gather():
            scores = local.new_empty((len(group), *shape))
            heads = query.new_empty((rows, len(group), query.shape[1]))
            aligned = _aligned(query)
            if chunk == rows:
                cute_dsl_ll_all_gather_with_query(state, local, aligned, scores, heads)
                return scores, heads.transpose(0, 1)
            for start in range(0, rows, chunk):
                stop = min(rows, start + chunk)
                cute_dsl_ll_all_gather_with_query(
                    state,
                    local[start:stop],
                    aligned[start:stop],
                    scores[:, start:stop],
                    heads[start:stop],
                )
            return scores, heads.transpose(0, 1)

        return local, gather

    def _small_exchange(
        self, output: torch.Tensor, input: torch.Tensor, group: Group, gather: bool
    ) -> object | None:
        """The group's prepared LL exchange when it serves this call, else None.

        Only sizes and the group decide, which every rank of a call shares;
        a rank's unaligned or strided operands are staged locally
        (``_run_small_exchange``).
        """
        state = self._small_exchanges.get(group)
        if state is None:
            return None
        payload = input.numel() * input.element_size()
        if not gather:
            if payload % len(group):
                return None
            payload //= len(group)
        received = output.numel() * output.element_size()
        if not state.serves(payload, floats=False) or received != payload * len(group):
            return None
        return state

    @staticmethod
    def _run_small_exchange(
        state, output: torch.Tensor, input: torch.Tensor, gather: bool
    ) -> None:
        """Run one LL call into ``output``, staging operands it cannot address."""
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            cute_dsl_ll_all_gather,
            cute_dsl_ll_all_to_all,
        )

        exchange = cute_dsl_ll_all_gather if gather else cute_dsl_ll_all_to_all
        # The call writes every output byte: a staged output needs no copy in.
        target = output
        if not output.is_contiguous() or output.data_ptr() % 16:
            target = torch.empty(output.shape, dtype=output.dtype, device=output.device)
        exchange(state, _aligned(input), target)
        if target is not output:
            output.copy_(target)

    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        # Pure data movement: an input borrowed from Iris's pull exchange is
        # pulled in place, every bit preserved. Only NVIDIA prepares the
        # one-hop exchange, and Iris is AMD's.
        state = self._small_exchange(output, input, group, gather=True)
        if state is not None:
            return self._run_small_exchange(state, output, input, gather=True)
        if self._iris_reaches(group):
            return self._iris.all_gather_single(output, input, group)
        return self._nccl.all_gather_single(output, input, group)

    def all_gather_single_async(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> CommWork:
        return self._nccl.all_gather_single_async(output, input, group)

    def reduce_scatter(self, tensor: torch.Tensor, group: Group) -> torch.Tensor:
        if self.route(Collective.REDUCE_SCATTER, tensor, group) is Route.ORDERED_FOLD:
            return self._ordered_fold_reduce_scatter(tensor, group)
        return self._nccl.reduce_scatter(tensor, group)

    def prepare_token_rsag(self, group: Group, width: int, max_rows: int) -> bool:
        # The one-shot Lamport RS/AG: 2.4-3.2x the multicast pair at TP4 decode sizes.
        world_size = len(group)
        if (
            self._force_deterministic_rsag()
            or self._batch_invariant_collectives()
            or not current_platform().is_nvidia
            or world_size not in (2, 4, 8, 16)
            or width % 128
        ):
            return False
        from tokenspeed_kernel.ops.communication.trtllm import (
            TrtllmAllGatherState,
            TrtllmReduceScatterState,
        )
        from tokenspeed_kernel.workspace import persistent_workspace_region

        # Rows past the kernel's int32 reach keep the ordinary token collectives.
        max_rows = min(
            max_rows, TrtllmReduceScatterState.max_rows_for(world_size, width)
        )
        if max_rows < 1 or not self._multicast_reachable(group):
            return False
        prepared = self._token_rsag.get((group, width))
        if prepared is not None:
            # Growing would move scratch that captured graphs hold.
            return prepared.reduction.max_rows >= max_rows

        device_group = pg_manager.get_device_process_group(group)
        device = torch.device("cuda", torch.cuda.current_device())
        with persistent_workspace_region():
            self._token_rsag[(group, width)] = _OneShotTokenStates(
                TrtllmReduceScatterState(device_group, max_rows, width, device),
                TrtllmAllGatherState(device_group, max_rows, width, device, True),
            )
        return True

    def prepare_shard_exchange(
        self, group: Group, channels: int, max_rows: int, dtype: torch.dtype
    ) -> bool:
        # The Lamport exchange (tokenspeed_a2a_lamport): one NVLink hop per
        # packet instead of NCCL's send/recv kernel, for the small decode
        # exchanges of head / tensor parallel layouts. Pure data movement,
        # every bit preserved, so no numerics envelope vetoes it.
        world_size = len(group)
        if (
            not current_platform().is_nvidia
            or dtype != torch.bfloat16
            or world_size not in (2, 4, 8)
            or channels <= 0
            or channels % (2 * world_size)
            or max_rows < 1
            or 3 * (max_rows * channels // 2) + 2 * world_size > 2**31 - 1
            or self._group_spans_nodes(group)
        ):
            return False
        prepared = self._shard_exchanges.get((group, channels))
        if prepared is not None:
            # Growing would move scratch that captured graphs hold.
            return prepared.max_rows >= max_rows
        from tokenspeed_kernel.ops.communication.cuda import TokenSpeedA2ALamportState

        device = torch.device("cuda", torch.cuda.current_device())
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        state = TokenSpeedA2ALamportState(
            pg_manager.get_device_process_group(group),
            max_rows,
            channels,
            device,
            min(128, sms),
        )
        # Use the projection backend's chunk transition for large exchanges.
        chunk_threshold_bytes = 8 * 2**20 + 1
        if (
            max_rows * channels * 2 >= chunk_threshold_bytes
            and channels % (8 * world_size) == 0
        ):
            state.prepare_chunk_exchange(chunk_threshold_bytes)
        self._shard_exchanges[(group, channels)] = state
        return True

    def try_shard_exchange(
        self, tensor: torch.Tensor, group: Group, inverse: bool
    ) -> torch.Tensor | None:
        world_size = len(group)
        rows = tensor.shape[0] // world_size if inverse else tensor.shape[0]
        channels = tensor.shape[1] * world_size if inverse else tensor.shape[1]
        state = self._shard_exchanges.get((group, channels))
        # Only group-wide facts decide (preparation, rows, dtype): every rank
        # takes the same path. Layout is fixed up locally.
        if state is None or rows > state.max_rows or tensor.dtype != torch.bfloat16:
            return None
        from tokenspeed_kernel.ops.communication.cuda import tokenspeed_a2a_lamport

        sent = tensor.contiguous()
        if sent.data_ptr() % 16:
            sent = sent.clone()
        out = sent.new_empty(
            (rows, channels) if inverse else (world_size * rows, channels // world_size)
        )
        return tokenspeed_a2a_lamport(state, sent, inverse=inverse, out=out)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: Group,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        # Pure data movement: no reduction, so nothing to fold for the
        # batch-invariant envelope and no symmetric-memory path to veto.
        even = output_split_sizes is None and input_split_sizes is None
        state = (
            self._small_exchange(output, input, group, gather=False) if even else None
        )
        if state is not None:
            return self._run_small_exchange(state, output, input, gather=False)
        if self._iris_reaches(group):
            return self._iris.all_to_all_single(
                output,
                input,
                group,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
            )
        return self._nccl.all_to_all_single(
            output,
            input,
            group,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )

    def prepare_projection(self, spec, scratch_pool=None):
        """Prepare optional Lamport paths without changing ordinary routing.

        Projection collectives have an explicit pre-capture lifetime. Their
        large-message and unsupported-topology paths return to this backend;
        batch-invariant reductions retain the rank-ordered fold at every size.
        """
        use_lamport = (
            current_platform().is_nvidia
            and spec.device.type == "cuda"
            and spec.dtype == torch.bfloat16
            and not self._force_deterministic_rsag()
        )
        batch_invariant = self._batch_invariant_collectives()
        return self._projection.prepare(
            spec,
            use_lamport,
            use_lamport and not batch_invariant,
            batch_invariant,
            scratch_pool,
        )

    def try_fused_dp_column_linear(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> bool:
        return self._projection.try_fused_dp_column_linear(
            tensor, weight, weight_scales, owner_rows, out, workspace
        )

    def try_fused_dp_row_linear(
        self,
        tensor: torch.Tensor,
        input_scales: torch.Tensor | None,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> bool:
        return self._projection.try_fused_dp_row_linear(
            tensor, input_scales, weight, weight_scales, owner_rows, out, workspace
        )

    def projection_all_gather(
        self,
        tensor: torch.Tensor,
        rows: int,
        quantize: bool,
        workspace: ProjectionWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._projection.all_gather(tensor, rows, quantize, workspace)

    def projection_gather_mm(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        out: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        return self._projection.gather_mm(tensor, rows, weight, out, workspace)

    def projection_mm_reduce_scatter(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        return self._projection.mm_reduce_scatter(tensor, rows, weight, workspace)

    def projection_mm_to_owners(
        self,
        tensor: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        return self._projection.mm_to_owners(tensor, rows, weight, workspace)

    def projection_all_to_all(
        self,
        tensor: torch.Tensor,
        rows: int,
        inverse: bool,
        quantize: bool,
        out: torch.Tensor | None,
        workspace: ProjectionWorkspace,
        *,
        input_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._projection.all_to_all(
            tensor, rows, inverse, quantize, out, workspace, input_scales=input_scales
        )

    def acquire_projection_output(
        self, rows: int, workspace: ProjectionWorkspace
    ) -> torch.Tensor:
        return self._projection.acquire_output(rows, workspace)

    def projection_reduce_scatter(
        self, tensor: torch.Tensor, rows: int, workspace: ProjectionWorkspace
    ) -> torch.Tensor:
        return self._projection.reduce_scatter(tensor, rows, workspace)

    def send(self, tensor: torch.Tensor, dst: int, group: Group) -> None:
        return self._nccl.send(tensor, dst, group)

    def recv(
        self,
        size: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        src: int,
        group: Group,
    ) -> torch.Tensor:
        return self._nccl.recv(size, dtype, device, src, group)
