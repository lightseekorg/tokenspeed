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

"""Kimi-K3 communication routing and collective state ownership.

The routed all-reduce and RMSNorm run before joining the shared-expert stream.
The up-projection and shared all-reduce assemble the output after the join.
AMD and attention-DP execution are owned by the model.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication import (
    AllReduceFusionPattern,
    AllReduceFusionWorkspace,
    allreduce_fusion,
    create_allreduce_fusion_workspace,
)
from tokenspeed_kernel.ops.communication.multimem import (
    multimem_all_reduce_staged,
    multimem_multicast_address,
    multimem_prealloc,
    multimem_view,
)
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe._cute_dsl.latent_tail import (
    K3_SHARED_RS_MAX_TOKENS,
    KimiK3LatentTailOp,
    attn_reduce_shape_supported,
    build_attn_reduce_collective,
    multicast_backend_available,
)
from tokenspeed_kernel.ops.residual import column_block_add_
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda.attn_res import (
    AttnResJunction,
    AttnResRowJunction,
    RowWindowRound,
)

from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_gather,
    all_reduce,
    can_acquire_all_reduce_outputs,
    prepare_all_reduce_fusion,
    prepare_all_reduce_lane,
)
from tokenspeed.runtime.distributed.utils import in_kernel_wait_timeout_ns
from tokenspeed.runtime.layers.attention.prefill_head_exchange import (
    lend_head_row_workspace,
)
from tokenspeed.runtime.layers.layernorm import RMSNorm, _get_process_group
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import K3IrisState

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3 import (
        _AttentionBankPremix,
        _AttnResMixSpec,
    )

logger = logging.getLogger(__name__)

_MULTIMEM_AR_MIN_TOKENS = 1024
# Fewest rows whose AttnRes junctions keep each rank's residual rows (NVIDIA): a K3.1 step nets -293 us at 384, +37 at 512.
_OWNED_JUNCTION_MIN_TOKENS = 512

_IRIS_MAX_TOKENS = 16384
_IRIS_ATTN_PRODUCER_DIRECT_MIN_TOKENS = 16
# Stays above the Iris K3 fused decode rows: a sharded prefix turns off the
# replicated mix and gather tail.
_IRIS_ATTN_SHARDED_PREFIX_MIN_TOKENS = 200

# Widest reduce this instance is built for; it becomes the collective's max_m.
ATTN_AR_MAX_TOKENS = 8

# AttnRes junction parities: attention and MoE junctions alternate, so another collective separates each parity's uses.
_ATTENTION_JUNCTION = 0
_MOE_JUNCTION = 1


def attn_ar_eligible(
    *, armed: bool, has_prefix: bool, num_tokens: int, fusion_max_tokens: int
) -> bool:
    """Whether the tokenspeed collective, not the vendor AR, serves this reduce.

    ``fusion_max_tokens`` is the operator's window; it goes negative to forbid a
    fused attention all-reduce outright, and this path is one.
    """
    window = min(ATTN_AR_MAX_TOKENS, fusion_max_tokens)
    return armed and has_prefix and 0 < num_tokens <= window


def _unified_tail_applicable(
    *,
    mapping,
    hidden_size: int,
    latent_size: int,
    top_k: int,
    is_blackwell: bool,
    has_routed_norm: bool,
) -> bool:
    return (
        is_blackwell
        and mapping.moe.tp_ep_size in (4, 8, 16)
        and mapping.attn.tp_size == mapping.moe.tp_ep_size
        and hidden_size == 7168
        and latent_size == 3584
        and top_k == 16
        and has_routed_norm
    )


def _kept(owner: str, name: str, initial: Any) -> Any:
    """Return ``initial``, or the live ``owner`` class's value on re-execution.

    A forward reload re-executes this module and patches the live classes in
    place from the new class bodies; keeping their prepared values keeps K3's
    startup workspaces.
    """
    live = globals().get(owner)
    return initial if live is None else vars(live).get(name, initial)


def moe_takes_owned_rows(mapping: Mapping) -> bool:
    """Whether a MoE layer accepts a residual of only this rank's rows."""
    return (
        mapping.attn.dp_size == 1
        and mapping.attn.tp_size == 8
        and mapping.moe.tp_size == 8
        and mapping.moe.ep_size == 1
        and mapping.attn.tp_group == mapping.moe.tp_ep_group
    )


def attention_dp_moe_takes_owned_rows(mapping: Mapping) -> bool:
    """Whether the attention-DP MoE tail accepts a residual of only this rank's rows.

    Under attention DP with expert parallelism every attention-TP rank routes
    its own ``scatter_count`` share of the replica's rows; the owned-row
    AttnRes junction splits the rows alike.
    """
    return (
        mapping.attn.dp_size > 1
        and mapping.attn.tp_size > 1
        and mapping.moe.tp_ep_size > 1
        and mapping.pp_size == 1
    )


def residual_rows_stay_owned(mapping: Mapping) -> bool:
    """Whether a MoE layer takes a residual of only this rank's rows, so the decode residual can stay row-sharded."""
    return moe_takes_owned_rows(mapping) or attention_dp_moe_takes_owned_rows(mapping)


def moe_shares_attnres_junction(mapping: Mapping) -> bool:
    """Whether the MoE output all-reduce and the owned-row junctions take the AttnRes junction.

    They take its other parity on eight ranks of the attention group.
    Elsewhere, as for a MoE on another group (EP under attention DP), the
    MoE's own reduce leaves the mailboxes to the attention reduces (and to
    ``mix_summed_rows``, which takes the other parity); the MoE's collectives
    over a group spanning theirs (dispatch, combine, the token RS / AG)
    separate their consecutive uses.
    """
    # The MoE output all-reduce uses the attention group's mailboxes too.
    same_group = mapping.attn.tp_group == mapping.moe.tp_ep_group
    return same_group and len(mapping.attn.tp_group) == AttnResJunction.RANKS


def _share_windows(
    tensor: torch.Tensor, rows: int, begin: int, end: int
) -> list[torch.Tensor]:
    """Batched views of a row range from every rank's share.

    The range is rows ``[begin, end)`` of each share of ``tensor``'s first
    ``rows`` rows.
    Shares are the row junction's: ``ceil(rows / 8)`` rows each, the last one
    shorter, so the views are an ``[8, n, C]`` view of the rows every share
    holds and, where the range passes the last share's end, a ``[7, n, C]`` view
    of the rest.
    """
    share = -(-rows // AttnResRowJunction.RANKS)
    last = rows - (AttnResRowJunction.RANKS - 1) * share
    views = []
    for ranks, start, stop in (
        (AttnResRowJunction.RANKS, begin, min(end, last)),
        (AttnResRowJunction.RANKS - 1, max(begin, last), min(end, share)),
    ):
        if start < stop:
            views.append(
                tensor.as_strided(
                    (ranks, stop - start, tensor.shape[1]),
                    (share * tensor.stride(0), tensor.stride(0), tensor.stride(1)),
                    tensor.storage_offset() + start * tensor.stride(0),
                )
            )
    return views


@dataclass(frozen=True)
class RowWindows:
    """A staged partial that ``K3AttnComm.mix_rows`` mixes window by window.

    Window ``w`` is rows ``[w * window_rows, (w + 1) * window_rows)`` of every
    rank's row-junction share. ``project`` opens a round of ``junction``'s
    windows, stores each window and signals it on the same stream, and returns
    the round, which ``mix_rows`` hands to the junction's launch.

    Attributes:
        partial: The staged symmetric partial the junction reads.
        window_rows: Rows in each window of a rank's share.
        windows: Number of windows in a rank's share.
        junction: The row junction whose rounds and signals the windows use.
    """

    partial: torch.Tensor
    window_rows: int
    windows: int
    junction: AttnResRowJunction

    def project(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        *,
        accumulate: bool,
    ) -> RowWindowRound:
        """Store ``activation @ weight.T`` into ``out``, signalling each window.

        Args:
            activation: ``[rows, K]`` GEMM input.
            weight: ``[N, K]`` weight.
            out: ``[rows, N]`` view of ``partial`` with contiguous rows.
            accumulate: Add the product into ``out`` instead of storing it.

        Returns:
            The round of the windows, for the junction launch that takes them.
        """
        rows = self.partial.shape[0]
        window_round = self.junction.window_open(self.window_rows)
        for window in range(self.windows):
            begin = window * self.window_rows
            end = begin + self.window_rows
            for activation_batch, output_batch in zip(
                _share_windows(activation, rows, begin, end),
                _share_windows(out, rows, begin, end),
            ):
                batched_weight = weight.t().expand(activation_batch.shape[0], -1, -1)
                # Bypasses the registry for one batched GEMM per view; its bits are the registry mm's where neither splits K.
                if accumulate:
                    output_batch.baddbmm_(activation_batch, batched_weight)
                else:
                    torch.bmm(activation_batch, batched_weight, out=output_batch)
            self.junction.window_ready(window_round, window)
        return window_round


@dataclass(frozen=True)
class ProjectedWindows:
    """A partial ``RowWindows.project`` stored, and the round it opened.

    Attributes:
        partial: The staged partial holding the projection.
        window_round: The round the projection opened, which the junction launch consumes.
    """

    partial: torch.Tensor
    window_round: RowWindowRound


def project_attention_partial(
    activation: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | RowWindows
) -> torch.Tensor | ProjectedWindows:
    """``o_proj`` into storage from ``K3AttnComm.acquire_projection_output``.

    At prefill widths an Iris state publishes the finished row tiles for
    ``K3AttnComm.take_published``; either GEMM gives ``mm``'s bits. A
    ``RowWindows`` from ``K3AttnComm.row_windows`` takes the partial window by
    window, and the result then carries the round ``mix_rows`` takes.
    """
    if isinstance(out, RowWindows):
        return ProjectedWindows(
            out.partial, out.project(activation, weight, out.partial, accumulate=False)
        )
    for state in K3AttnComm.iris_states.values():
        if state.project_attention(activation, weight, out):
            return out
    return mm(activation, weight, bias=None, out=out)


class K3AttnComm:
    """Attention all-reduce, residual fusion, and shared state for Kimi-K3.

    Each decoder layer owns an instance. NVIDIA workspaces are initialized by
    the first instance; Iris states are bound during model preparation.
    Layers reuse this state and supply their own weights at each call.
    """

    # Prepared once per process; a forward reload keeps the live class's state.
    _prepared_hidden_size: ClassVar[int | None] = _kept(
        "K3AttnComm", "_prepared_hidden_size", None
    )
    attn_ar_fusion_ok: ClassVar[bool] = _kept("K3AttnComm", "attn_ar_fusion_ok", False)
    dummy_norm: ClassVar[RMSNorm | None] = _kept("K3AttnComm", "dummy_norm", None)
    cute_ar: ClassVar[Callable | None] = _kept("K3AttnComm", "cute_ar", None)
    # The multimem staging group and row capacity of an o-projection past
    # _MULTIMEM_AR_MIN_TOKENS rows (NVIDIA), or None.
    staged_projection: ClassVar[tuple[str, int] | None] = _kept(
        "K3AttnComm", "staged_projection", None
    )
    # Target and draft execute sequentially and share each group's fixed buffers.
    iris_states: ClassVar[dict[tuple[int, ...], K3IrisState]] = _kept(
        "K3AttnComm", "iris_states", {}
    )
    # Mailboxes fusing each decode all-reduce with the AttnRes mix after it (NVIDIA), or None.
    attnres_junction: ClassVar[AttnResJunction | None] = _kept(
        "K3AttnComm", "attnres_junction", None
    )
    # Buffers of the staged all-reduces whose rows their owners mix (NVIDIA), or None.
    row_junction: ClassVar[AttnResRowJunction | None] = _kept(
        "K3AttnComm", "row_junction", None
    )
    # The parity of the next owned-row gather; consecutive gathers alternate.
    owned_gather_parity: ClassVar[int] = _kept("K3AttnComm", "owned_gather_parity", 0)

    def __init__(self, *, mapping, hidden_size: int) -> None:
        self.mapping = mapping
        self.hidden_size = hidden_size
        self.iris_state: K3IrisState | None = None
        if self._prepared_hidden_size is not None:
            if hidden_size != self._prepared_hidden_size:
                raise ValueError(
                    "K3 attention workspace hidden size differs from its initial configuration"
                )
            return
        hidden = hidden_size
        # Fused AR+residual for the attention reduce: a ones-weight RMSNorm
        # rides the one-shot pattern and its norm output is discarded.
        K3AttnComm.attn_ar_fusion_ok = dist.is_initialized() and (
            mapping.attn.tp_size > 1
            and prepare_all_reduce_lane(mapping.attn.tp_group, hidden)
            and prepare_all_reduce_fusion(
                mapping.attn.tp_group,
                hidden,
                max(int(global_server_args_dict["comm_fusion_max_num_tokens"]), 1),
            )
        )
        # Plain attribute (not a registered submodule): the model loader
        # never migrates it, so the device must be pinned explicitly here.
        # The eps only shapes the discarded ones-weight norm output.
        K3AttnComm.dummy_norm = RMSNorm(hidden, eps=1e-6)
        self.dummy_norm.weight.data = torch.ones(
            hidden,
            dtype=torch.bfloat16,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        self.dummy_norm.weight.requires_grad_(False)

        if (
            self.attn_ar_fusion_ok
            and global_server_args_dict["comm_fusion_max_num_tokens"] > 0
        ):
            group = _get_process_group(mapping.attn.tp_group)
            if multicast_backend_available(group) and attn_reduce_shape_supported(
                tp_size=mapping.attn.tp_size, hidden_size=hidden
            ):
                K3AttnComm.cute_ar = build_attn_reduce_collective(
                    group=group,
                    rank=mapping.attn.tp_rank,
                    tp_size=mapping.attn.tp_size,
                    hidden_size=hidden,
                    max_tokens=ATTN_AR_MAX_TOKENS,
                )
        K3AttnComm._prepared_hidden_size = hidden_size
        attention_reduce_backend = (
            f"tokenspeed CuteDSL collective at M<={ATTN_AR_MAX_TOKENS}"
            if self.cute_ar is not None
            else "not armed; the existing backends serve every M"
        )
        logger.info(f"Kimi K3 attention reduce: {attention_reduce_backend}")

    def prepare_staged_projection(self, max_num_tokens: int) -> bool:
        """Reserve the multimem buffer a wide o-projection writes its partial into.

        Collective: every rank calls it once, before KV sizing and graph
        capture. The buffer is the MoE tail's when both use one group.
        """
        if (
            not current_platform().is_nvidia
            or self.mapping.attn.tp_size == 1
            or max_num_tokens <= _MULTIMEM_AR_MIN_TOKENS
            or global_server_args_dict.get("force_deterministic_rsag", False)
            or global_server_args_dict.get("batch_invariant_collectives", False)
        ):
            return False
        if self.staged_projection is not None:
            if max_num_tokens > self.staged_projection[1]:
                raise RuntimeError("Cannot grow a prepared K3 o-projection buffer")
            return True
        group = _get_process_group(self.mapping.attn.tp_group)
        if not multimem_prealloc(max_num_tokens, (self.hidden_size,), group.group_name):
            return False
        K3AttnComm.staged_projection = (group.group_name, max_num_tokens)
        logger.info(
            f"K3 o-projection multimem staging prepared through M={max_num_tokens}"
        )
        return True

    def prepare_row_junction(self) -> bool:
        """Reserve the buffers of the staged all-reduces whose rows their owners mix.

        Collective over the attention group, after ``prepare_staged_projection``,
        whose buffer stages the partials these junctions sum. Only a MoE that
        takes this rank's rows uses them.

        Returns:
            Whether the row junctions serve this group.
        """
        staged = self.staged_projection
        if staged is None or not moe_takes_owned_rows(self.mapping):
            return False
        if self.row_junction is not None:
            if staged[1] > self.row_junction.max_rows:
                raise RuntimeError("Cannot grow prepared AttnRes row junction buffers")
            return True
        group = _get_process_group(self.mapping.attn.tp_group)
        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        # Its peer tables survive a memory release; the symmetric buffers keep the communication lifecycle.
        with saver.named_region("runtime_states"):
            K3AttnComm.row_junction = AttnResRowJunction(
                group,
                staged[1],
                self.hidden_size,
                timeout_ns=in_kernel_wait_timeout_ns(
                    global_server_args_dict["distributed_timeout_seconds"]
                ),
            )
            # Its gather buffer is idle from a DSA core's output to the value projection that reads the exchanged rows.
            junction = K3AttnComm.row_junction
            lend_head_row_workspace(
                tuple(self.mapping.attn.tp_group),
                junction.gathered,
                junction.gathered_peers,
                junction.gathered_handle,
            )
        logger.info(f"K3 AttnRes row junctions prepared through M={staged[1]}")
        return True

    @classmethod
    def row_windows(
        cls,
        partial: torch.Tensor,
        num_sources: int,
        *,
        eps: float,
        out_norm_eps: float,
    ) -> RowWindows | None:
        """Windows in which ``mix_rows`` takes a staged ``partial``.

        Args:
            partial: A staged partial, before its GEMM.
            num_sources: Snapshots ``mix_rows`` will mix, plus the residual.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.

        Returns:
            The windows for the GEMM to store, which ``mix_rows`` then takes;
            None where the row junction takes the partial whole or not at all.
        """
        junction = cls.row_junction
        rows = partial.shape[0]
        if (
            junction is None
            or not _MULTIMEM_AR_MIN_TOKENS < rows
            or eps != out_norm_eps
            or not junction.serves(partial, num_sources)
        ):
            return None
        window_rows = junction.window_rows(rows)
        if window_rows is None:
            return None
        return RowWindows(
            partial,
            window_rows,
            -(-rows // AttnResRowJunction.RANKS // window_rows),
            junction,
        )

    @classmethod
    def owns_rows(cls, rows: int) -> bool:
        """Whether the AttnRes junctions of ``rows`` rows can leave each rank its own residual rows (NVIDIA)."""
        junction = cls.attnres_junction
        if junction is None:
            return False
        # The threshold counts the rows each rank owns: 512 over eight ranks.
        min_rows = _OWNED_JUNCTION_MIN_TOKENS * junction.ranks // AttnResJunction.RANKS
        return min_rows <= rows <= junction.max_rows

    @classmethod
    def owned_span(cls, rows: int, rank: int) -> tuple[int, int]:
        """The first row and the count of the rows ``rank`` keeps of ``rows`` while the residual stays row-sharded.

        The owned-row junction's split where ``owns_rows``, else the row junction's.
        """
        if cls.owns_rows(rows):
            return cls.attnres_junction.owned_rows(rows, rank)
        return AttnResRowJunction.owned_rows(rows, rank)

    @classmethod
    def keeps_rows_sharded(cls, rows: int) -> bool:
        """Whether every ``mix_for_moe`` of ``rows`` rows can leave each rank its own rows.

        Args:
            rows: Token rows of the forward.

        Returns:
            Whether the Iris sharded mix (gfx950) or the row junction serves
            this width.
        """
        if current_platform().is_cdna4:
            return rows <= _IRIS_MAX_TOKENS and rows % 8 == 0
        junction = cls.row_junction
        return (
            junction is not None and _MULTIMEM_AR_MIN_TOKENS < rows <= junction.max_rows
        )

    @classmethod
    def residual_columns(
        cls, rows: int, mapping: Mapping
    ) -> tuple[int, torch.Tensor] | None:
        """The block index and the residual column blocks ``mix_for_moe`` of ``rows`` rows left this rank, or None."""
        # The owned-row junction scatters columns only for the TP MoE that injects them (mix_for_moe's scatter_columns).
        owned = cls.owns_rows(rows) and moe_takes_owned_rows(mapping)
        junction = cls.attnres_junction if owned else cls.row_junction
        return None if junction is None else (junction.rank, junction.columns)

    @classmethod
    def gather_rows(cls, owned: torch.Tensor, rows: int, group) -> torch.Tensor:
        """Every row of a tensor of which each rank of ``group`` holds its own rows.

        Args:
            owned: This rank's rows, as ``mix_for_moe`` leaves the residual.
            rows: Rows of the whole tensor.
            group: The attention group.

        Returns:
            A new ``[rows, hidden]`` tensor, from the owned-row or row
            junction's gather where it keeps the rows, else from the group's
            all-gather of equal shares.
        """
        if cls.owns_rows(rows):
            parity = cls.owned_gather_parity
            K3AttnComm.owned_gather_parity = parity ^ 1
            return cls.attnres_junction.gather_owned(owned, rows, parity)
        junction = cls.row_junction
        if junction is None:
            return all_gather(owned.contiguous(), group, dim=0, backend=None)
        return junction.gather(owned, rows).clone()

    @classmethod
    def mix_rows(
        cls,
        partial: torch.Tensor,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor,
        num_valid_blocks: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
        out_norm_eps: float,
        block_write_idx: int,
        residual_is_sharded: bool,
        scatter_columns: bool,
        window_round: RowWindowRound | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Reduce a staged partial, keeping this rank's residual rows, and mix every row.

        Args:
            partial: This rank's partial in the multimem staging buffer.
            prefix: Residual the sum is added to in place, or None to use the
                sum itself as the residual.
            block_residual: Block-major ``[blocks, rows, hidden]`` snapshots;
                the owned rows of the mixed ones are read.
            num_valid_blocks: Number of leading snapshots to mix.
            weights: Score, score-normalization and output-normalization weights.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.
            block_write_idx: Snapshot that keeps the residual rows, or -1.
            residual_is_sharded: ``prefix`` holds only this rank's rows.
            scatter_columns: Also store the residual's column blocks into the
                row junction's ``columns`` of the ranks that inject them.
            window_round: The round ``RowWindows.project`` returned after
                storing ``partial`` in ``row_windows``' windows, whose rows the
                junction takes as they land beside the later windows' GEMMs;
                None when ``partial`` is complete.

        Returns:
            ``(residual rows, hidden)``, the hidden rows all of the normed mix,
            bit for bit the staged all-reduce followed by ``attn_res_fwd``, or
            None where the row junction does not serve.
        """
        junction = cls.row_junction
        if (
            junction is None
            or eps != out_norm_eps
            or not junction.serves(partial, num_valid_blocks + 1)
        ):
            if window_round is not None:
                raise ValueError(
                    "The row junction must take the windows it was signalled"
                )
            return None
        first_row, count = junction.owned_rows(partial.shape[0], junction.rank)
        if block_write_idx >= 0:
            residual = block_residual[block_write_idx, first_row : first_row + count]
        elif prefix is None:
            residual = partial.new_empty((count, partial.shape[1]))
        elif residual_is_sharded:
            residual = prefix
        else:
            residual = prefix[first_row : first_row + count]
        hidden = junction(
            partial,
            multimem_multicast_address(partial, cls.staged_projection[0]),
            residual,
            prefix is not None,
            block_residual,
            num_valid_blocks,
            *weights,
            eps,
            scatter_columns=scatter_columns,
            window_round=window_round,
        )
        return residual, hidden

    @classmethod
    def mix_owned_rows(
        cls,
        partial: torch.Tensor,
        parity: int,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor,
        num_valid_blocks: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
        out_norm_eps: float,
        block_write_idx: int,
        residual_is_sharded: bool,
        scatter_columns: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``junction_mix``, keeping this rank's residual rows (``owns_rows``).

        Args:
            partial: This rank's contiguous BF16 ``[T, H]`` partial.
            parity: ``_ATTENTION_JUNCTION`` or ``_MOE_JUNCTION``.
            prefix: Residual the sum is added to in place, or None to use the
                sum itself as the residual.
            block_residual: Block-major ``[blocks, T, H]`` snapshots; the
                owned rows of the mixed ones are read.
            num_valid_blocks: Number of leading snapshots to mix.
            weights: Score, score-normalization and output-normalization weights.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.
            block_write_idx: Snapshot that keeps the residual rows, or -1.
            residual_is_sharded: ``prefix`` holds only this rank's rows.
            scatter_columns: Also leave every rank its residual column block
                (``residual_columns``) for the MoE's ``inject_row_residual``.

        Returns:
            ``(residual rows, hidden)``, the hidden rows all of the normed mix,
            bit for bit ``junction_mix``'s but for the sign of zero, or None
            where the junction does not serve. Without a prefix or a snapshot
            the residual rows are the junction's ``residual``, and the hidden
            rows are always its ``mixed``: the next call overwrites both.
        """
        junction = cls.attnres_junction
        if eps != out_norm_eps or not junction.serves(partial, num_valid_blocks + 1):
            return None
        first_row, count = junction.owned_rows(partial.shape[0], junction.rank)
        if block_write_idx >= 0:
            residual = block_residual[block_write_idx, first_row : first_row + count]
        elif prefix is None:
            residual = junction.residual[:count]
        elif residual_is_sharded:
            residual = prefix
        else:
            residual = prefix[first_row : first_row + count]
        hidden = junction.mix_owned(
            partial,
            parity,
            residual,
            prefix is not None,
            block_residual,
            num_valid_blocks,
            *weights,
            eps,
            scatter_columns,
        )
        return residual, hidden

    @classmethod
    def mix_summed_rows(
        cls,
        prefix: torch.Tensor,
        projected: torch.Tensor,
        shared: torch.Tensor,
        rows: int,
        first_row: int,
        block_residual: torch.Tensor,
        num_valid_blocks: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
        out_norm_eps: float,
        block_write_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``mix_owned_rows`` of rows this rank already holds summed: no reduce stage.

        Args:
            prefix, projected, shared: BF16 ``[count, H]``, this rank's
                ``owned_rows`` of ``rows``; the residual rows are their sum
                (``add3``'s order).
            rows: Rows of the whole tensor.
            first_row: The first of this rank's rows.
            block_residual: Block-major ``[blocks, rows, H]`` snapshots; the
                owned rows of the mixed ones are read.
            num_valid_blocks: Number of leading snapshots to mix.
            weights: Score, score-normalization and output-normalization weights.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.
            block_write_idx: Snapshot that keeps the residual rows, or -1 to
                update ``prefix`` in place.

        Returns:
            ``(residual rows, hidden)``, the hidden rows all of the normed mix
            (the junction's ``mixed``, which the next call overwrites), or
            None where the junction does not serve.
        """
        junction = cls.attnres_junction
        if (
            not cls.owns_rows(rows)
            or eps != out_norm_eps
            or num_valid_blocks + 1 > junction.MAX_SOURCES
        ):
            return None
        residual = (
            prefix
            if block_write_idx < 0
            else block_residual[
                block_write_idx, first_row : first_row + prefix.shape[0]
            ]
        )
        hidden = junction.mix_owned_sum(
            prefix,
            projected,
            shared,
            _MOE_JUNCTION,
            residual,
            rows,
            block_residual,
            num_valid_blocks,
            *weights,
            eps,
        )
        return residual, hidden

    def prepare_attnres_junction(self, max_rows: int) -> bool:
        """Reserve the mailboxes that fuse each decode all-reduce with its AttnRes mix.

        Collective over the attention group, before graph capture. Every rank
        takes the junction's support probe and the group votes on it.

        Args:
            max_rows: Most rows a junction reduces.

        Returns:
            Whether the mailboxes serve this group.
        """
        if not self._attnres_junction_eligible():
            return False
        if self.attnres_junction is not None:
            if max_rows > self.attnres_junction.max_rows:
                raise RuntimeError("Cannot grow prepared AttnRes junction mailboxes")
            return True
        group = _get_process_group(self.mapping.attn.tp_group)
        error = AttnResJunction.support_error(group, self.hidden_size, max_rows)
        supported = torch.tensor(
            [int(error is None)],
            dtype=torch.int32,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=group)
        if supported.item() == 0:
            logger.info(f"K3 AttnRes junctions not armed: {error}")
            return False
        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        # Its tables and Lamport rows survive a memory release; the symmetric buffers keep the communication lifecycle.
        with saver.named_region("runtime_states"):
            K3AttnComm.attnres_junction = AttnResJunction(
                group,
                max_rows,
                self.hidden_size,
                keeps_rows=residual_rows_stay_owned(self.mapping),
            )
        logger.info(
            f"K3 AttnRes junctions prepared over {len(self.mapping.attn.tp_group)} "
            f"ranks through M={max_rows}"
        )
        return True

    def _attnres_junction_eligible(self) -> bool:
        """Whether this group's decode all-reduces may take the AttnRes junction."""
        deterministic = global_server_args_dict.get(
            "force_deterministic_rsag", False
        ) or global_server_args_dict.get("batch_invariant_collectives", False)
        attention = set(self.mapping.attn.tp_group)
        # Same-parity junctions need a group collective between them; a dense MLP off the attention group runs none.
        dense_spans = attention <= set(self.mapping.dense.tp_group)
        return (
            current_platform().is_nvidia
            and not deterministic
            and len(attention) in (4, 8)
            and dense_spans
        )

    @classmethod
    def junction_mix(
        cls,
        partial: torch.Tensor,
        parity: int,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor,
        num_valid_blocks: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
        out_norm_eps: float,
        block_write_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Reduce ``partial`` and mix it in one launch where BT would reduce it.

        Args:
            partial: This rank's contiguous BF16 ``[T, H]`` partial.
            parity: ``_ATTENTION_JUNCTION`` or ``_MOE_JUNCTION``.
            prefix: Residual the sum is added to in place, or None to use the
                sum itself as the residual.
            block_residual: Block-major ``[blocks, T, H]`` snapshots.
            num_valid_blocks: Number of leading snapshots to mix.
            weights: Score, score-normalization and output-normalization weights.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.
            block_write_idx: Snapshot that keeps the residual, or -1.

        Returns:
            ``(residual, hidden)``, bit for bit the BT all-reduce followed by
            ``attn_res_fwd``, or None where the junction does not serve.
        """
        junction = cls.attnres_junction
        if (
            junction is None
            or eps != out_norm_eps
            or not junction.serves(partial, num_valid_blocks + 1)
        ):
            return None
        if block_write_idx >= 0:
            if prefix is not None:
                raise ValueError(
                    "A block-write junction takes the sum itself as the residual"
                )
            residual = block_residual[block_write_idx]
        elif prefix is None:
            residual = torch.empty_like(partial)
        else:
            residual = prefix
        hidden = junction(
            partial,
            parity,
            residual,
            prefix is not None,
            block_residual[:num_valid_blocks],
            num_valid_blocks,
            *weights,
            eps,
        )
        return residual, hidden

    def acquire_projection_output(
        self,
        like: torch.Tensor,
        projection,
    ) -> torch.Tensor | None:
        """Return prepared storage for an eligible attention producer, or None."""
        from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod

        if not current_platform().is_cdna4:
            # Prepared on NVIDIA only (prepare_staged_projection).
            staged = self.staged_projection
            if (
                staged is None
                or like.ndim != 2
                or not _MULTIMEM_AR_MIN_TOKENS < like.shape[0] <= staged[1]
                or like.dtype != torch.bfloat16
                or type(projection.quant_method) is not UnquantizedLinearMethod
                or projection.weight.dtype != torch.bfloat16
                or projection.weight.shape[0] != self.hidden_size
                or projection.bias is not None
                or projection.reduce_results
                or not projection.input_is_parallel
            ):
                return None
            return multimem_view(like.shape[0], self.hidden_size, staged[0])
        if (
            like.ndim != 2
            or not _IRIS_ATTN_PRODUCER_DIRECT_MIN_TOKENS
            <= like.shape[0]
            <= _IRIS_MAX_TOKENS
            or like.dtype != torch.bfloat16
            or self.mapping.attn.tp_size != 8
            or self.mapping.moe.tp_size != 8
            or self.mapping.moe.ep_size != 1
            or self.mapping.attn.tp_group != self.mapping.moe.tp_ep_group
            or self.mapping.pp_size != 1
            or type(projection.quant_method) is not UnquantizedLinearMethod
            or projection.weight.dtype != torch.bfloat16
            or projection.weight.shape[0] != 7168
            or projection.bias is not None
            or projection.reduce_results
            or not projection.input_is_parallel
        ):
            return None
        shapes = ((like.shape[0], 7168),)
        group = self.mapping.attn.tp_group
        if not can_acquire_all_reduce_outputs(
            shapes, like, group, backend=None, op=dist.ReduceOp.SUM
        ):
            return None
        out = acquire_all_reduce_outputs(
            shapes, like, group, backend=None, op=dist.ReduceOp.SUM
        )[0]
        if self.iris_state is not None:
            # A new producer forgets an earlier projection's publication.
            self.iris_state.take_published(out)
        return out

    def take_published(self, partial: torch.Tensor):
        """The record of ``project_attention_partial`` publishing ``partial``, or None.

        Pass it to ``mix_for_moe``, whose scatter then reduces each owned row tile
        while the GEMM is still computing later ones.
        """
        if self.iris_state is None:
            return None
        return self.iris_state.take_published(partial)

    def reduce_for_attnres(
        self,
        partial: torch.Tensor,
        prefix: torch.Tensor | None,
        *,
        producer_direct: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the residual and optional delta consumed by the AttnRes mixer.

        A multimem-reduced delta stays in the staging buffer: add it into owned
        storage before the MoE's shared partial (``acquire_shared_output``)
        overwrites it.
        """
        # The reduce lands in owned storage, which outlives the producer's input reuse.
        reduced = (
            self.iris_state.reduce_attention(partial)
            if self.iris_state is not None
            and not global_server_args_dict.get("force_deterministic_rsag", False)
            and not global_server_args_dict.get("batch_invariant_collectives", False)
            else None
        )
        if reduced is None and producer_direct and self.staged_projection is not None:
            reduced = multimem_all_reduce_staged(partial, self.staged_projection[0])
            if prefix is None:
                # This residual outlives the shared partial that lands in the buffer.
                reduced = reduced.clone()
        if reduced is None:
            if producer_direct:
                reduced = all_reduce((partial,), self.mapping.attn.tp_group)[0]
            else:
                reduced = all_reduce(partial, self.mapping.attn.tp_group)
        return (reduced, None) if prefix is None else (prefix, reduced)

    def reduce_and_mix(
        self,
        partial: torch.Tensor,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor,
        num_valid_blocks: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
        out_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Reduce ``partial`` and finish its AttnRes mix in one collective.

        Args:
            partial: This rank's contiguous BF16 attention partial.
            prefix: Residual prefix to add the reduced partial to, or None to
                use the reduction itself as the residual.
            block_residual: Block-major ``[blocks, rows, hidden]`` snapshots.
            num_valid_blocks: Number of leading snapshots to mix.
            weights: Score, score-normalization, and output-normalization
                weights, in that order.
            eps: Epsilon of the score RMS normalization.
            out_norm_eps: Epsilon of the output RMS normalization.

        Returns:
            ``(residual, hidden)``, or None where the separate reduce and mix
            are faster.
        """
        if self.iris_state is None:
            return self.junction_mix(
                partial,
                _ATTENTION_JUNCTION,
                prefix,
                block_residual,
                num_valid_blocks,
                weights,
                eps=eps,
                out_norm_eps=out_norm_eps,
                block_write_idx=-1,
            )
        if (
            self.iris_state.attnres is None
            or global_server_args_dict.get("force_deterministic_rsag", False)
            or global_server_args_dict.get("batch_invariant_collectives", False)
        ):
            return None
        state = self.iris_state.attnres
        if not state.bank_preferred(
            partial.shape[0], num_valid_blocks
        ) or not state.bank_supported(
            partial, prefix, block_residual, num_valid_blocks, weights
        ):
            return None
        hidden, residual = state.bank(
            partial,
            prefix,
            block_residual,
            num_valid_blocks,
            weights,
            score_eps=eps,
            output_eps=out_norm_eps,
        )
        return residual, hidden

    def mix_for_moe(
        self,
        partial: torch.Tensor,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        *,
        eps: float,
        out_norm_weight: torch.Tensor,
        out_norm_eps: float,
        num_valid_blocks: int,
        residual_is_sharded: bool,
        published,
        window_round: RowWindowRound | None,
        defer_gather: bool,
    ) -> tuple | None:
        """Mix a prepared projection, retaining the MoE's local residual rows.

        A sharded ``prefix`` holds only this rank's consecutive rows;
        ``published`` is ``take_published``'s record of ``partial``, or None.
        With ``defer_gather`` the activation still gathers on a side stream and
        a third value is the pending gather, for the MoE to join.
        Off gfx950 the row junction mixes the staged ``partial`` and stores the
        residual's column blocks for the MoE's ``inject_row_residual``;
        ``window_round`` is the round of the windows ``partial`` was stored in,
        or None. Where ``owns_rows`` the owned-row junction mixes the complete
        ``partial`` instead and leaves the column blocks in
        ``residual_columns``.
        """
        if not current_platform().is_cdna4:
            if self.owns_rows(partial.shape[0]):
                return self.mix_owned_rows(
                    partial,
                    _ATTENTION_JUNCTION,
                    prefix,
                    block_residual,
                    num_valid_blocks,
                    (res_weight, rms_weight, out_norm_weight),
                    eps=eps,
                    out_norm_eps=out_norm_eps,
                    block_write_idx=-1,
                    residual_is_sharded=residual_is_sharded,
                    scatter_columns=moe_takes_owned_rows(self.mapping),
                )
            return self.mix_rows(
                partial,
                prefix,
                block_residual,
                num_valid_blocks,
                (res_weight, rms_weight, out_norm_weight),
                eps=eps,
                out_norm_eps=out_norm_eps,
                block_write_idx=-1,
                residual_is_sharded=residual_is_sharded,
                scatter_columns=True,
                window_round=window_round,
            )
        if window_round is not None:
            raise ValueError("Only the row junction takes a windowed projection")
        if (
            partial.ndim != 2
            or not _IRIS_ATTN_SHARDED_PREFIX_MIN_TOKENS
            <= partial.shape[0]
            <= _IRIS_MAX_TOKENS
            or partial.shape[0] % 8 != 0
        ):
            return None
        if self.iris_state is None:
            return None
        return self.iris_state.attention_mix(
            partial,
            prefix,
            block_residual,
            res_weight,
            rms_weight,
            eps=eps,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            num_valid_blocks=num_valid_blocks,
            residual_is_sharded=residual_is_sharded,
            published=published,
            defer_gather=defer_gather,
        )

    def fused_attnres_reduce_available(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        combine: tuple,
        score_weight: torch.Tensor | None,
    ) -> bool:
        """Whether the communication path can consume the AttnRes epilogue."""
        scratch, _, _, output_weight, _ = combine
        if score_weight is None or output_weight is None:
            return False

        # A symmetric-memory reduction in the kernel's own order: off under
        # the NCCL-only knob and under the batch-invariant contract alike.
        if global_server_args_dict.get(
            "force_deterministic_rsag", False
        ) or global_server_args_dict.get("batch_invariant_collectives", False):
            return False
        return self.iris_state is not None and self.iris_state.attnres_supported(
            partial,
            residual,
            score_weight,
            output_weight,
            scratch,
        )

    def attn_reduce(
        self,
        attn_partial: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        combine: tuple | None = None,
        *,
        producer_direct: bool,
        mlp_wp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """All-reduce the attention partial and accumulate the residual.

        Small batches fold the residual add into the one-shot AR kernel;
        with ``combine = (scratch, res_w, rms_w, out_norm_w, eps)`` the
        mlp-side AttnRes prefix combine also rides its epilogue and the mixed
        hidden comes back as the second return (else None -- block-write
        layers, large batches and the plain-reduce fallback).

        The tokenspeed collective is the exception: it serves the narrow window
        ahead of those branches and returns None for the mixed hidden even when
        ``combine`` is set, so the caller runs the combine as its own kernel.
        Measured net faster despite the extra launch at the width that
        actually reaches it -- one token per step, where every layer but the
        block-write ones arrives with a residual. Wider steps mostly take the
        fused AttnRes graph instead, and the block-write layers that still
        arrive pass no prefix: instrumented at eight tokens on a DSpark
        deployment, this window was armed and served nothing. A layer that
        declines the fused graph for some other reason does reach it with a
        prefix, so that is a property of the configuration, not of the width.

        Like the vendor branch below it, that window does not consult
        ``force_deterministic_rsag``: the collective reduces in ascending rank
        order with an fp32 accumulator, so it is already run-to-run stable.

        ``mlp_wp`` is the calling layer's precomputed ``rms_w * res_w``
        product (per-layer state, filled in post_load_weights); the B1
        combine kernels consume it in place of the separate weights.
        """
        num_tokens = attn_partial.shape[0]
        if attn_ar_eligible(
            armed=self.cute_ar is not None,
            has_prefix=prefix_sum is not None,
            num_tokens=num_tokens,
            fusion_max_tokens=global_server_args_dict["comm_fusion_max_num_tokens"],
        ):
            # Any later reduce in this process overwrites it; this layer is done by then.
            residual_out, _ = self.cute_ar(
                attn_partial,
                prefix_sum,
                self.dummy_norm.weight,
                include_reduce_scatter=False,
                include_routed=True,
            )
            return residual_out, None
        if (
            prefix_sum is not None
            and self.attn_ar_fusion_ok
            and 0 < num_tokens
            and num_tokens <= global_server_args_dict["comm_fusion_max_num_tokens"]
        ):
            if combine is not None:
                from tokenspeed_kernel.ops.communication.trtllm import (
                    allreduce_residual_attnres_combine,
                )

                scratch, res_w, rms_w, out_norm_w, eps = combine
                h, residual_out = allreduce_residual_attnres_combine(
                    attn_partial,
                    prefix_sum,
                    res_w,
                    rms_w,
                    out_norm_w,
                    scratch=scratch,
                    rank=self.mapping.attn.tp_rank,
                    group=_get_process_group(self.mapping.attn.tp_group),
                    eps=eps,
                    max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                )
                return residual_out, h
            _, residual_out, *_ = self.dummy_norm.forward_with_allreduce_fusion(
                self.mapping.attn.tp_rank,
                self.mapping.attn.tp_group,
                attn_partial,
                prefix_sum,
            )
            if residual_out is not None:
                return residual_out, None
        if combine is not None and prefix_sum is not None and num_tokens > 0:
            scratch, _, _, out_norm_w, eps = combine
            if out_norm_w is not None and self.fused_attnres_reduce_available(
                attn_partial,
                prefix_sum,
                combine,
                mlp_wp,
            ):
                h, residual_out = self.iris_state.attnres_combine(
                    attn_partial,
                    prefix_sum,
                    mlp_wp,
                    out_norm_w,
                    scratch,
                    eps=eps,
                )
                return residual_out, h
        residual, delta = self.reduce_for_attnres(
            attn_partial, prefix_sum, producer_direct=producer_direct
        )
        return (residual if delta is None else residual + delta), None

    def gated_projection_reduce_available(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        combine: tuple | None,
        mlp_wp: torch.Tensor | None,
    ) -> bool:
        """Whether ``gated_projection_reduce`` can replace a KDA layer's gated
        o-projection GEMV and the ``attn_reduce`` of its output.

        Only where ``attn_reduce`` would take the Iris AttnRes combine.
        """
        if combine is None or prefix_sum is None or x.ndim != 2:
            return False
        num_tokens = x.shape[0]
        fusion_max_tokens = global_server_args_dict["comm_fusion_max_num_tokens"]
        if (
            num_tokens == 0
            or prefix_sum.shape[0] != num_tokens
            or attn_ar_eligible(
                armed=self.cute_ar is not None,
                has_prefix=True,
                num_tokens=num_tokens,
                fusion_max_tokens=fusion_max_tokens,
            )
            or (self.attn_ar_fusion_ok and num_tokens <= fusion_max_tokens)
        ):
            return False
        scratch, _, _, out_norm_w, _ = combine
        return (
            out_norm_w is not None
            and self.fused_attnres_reduce_available(
                prefix_sum, prefix_sum, combine, mlp_wp
            )
            and self.iris_state.attnres_projection_supported(
                x, gate, norm_weight, weight, prefix_sum, mlp_wp, out_norm_w, scratch
            )
        )

    def gated_projection_reduce(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        norm_eps: float,
        prefix_sum: torch.Tensor,
        combine: tuple,
        mlp_wp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``attn_reduce`` of ``mv_rmsnorm_gated_sigmoid(x, gate, norm_weight,
        weight)``'s rows in one launch, where
        ``gated_projection_reduce_available`` holds.

        Returns ``(residual, hidden)``; the residual matches bit for bit.
        """
        scratch, _, _, out_norm_w, eps = combine
        h, residual_out = self.iris_state.attnres_projection_combine(
            x,
            gate,
            norm_weight,
            weight,
            prefix_sum,
            mlp_wp,
            out_norm_w,
            scratch,
            norm_eps=norm_eps,
            eps=eps,
        )
        return residual_out, h


class K3MoeTailComm:
    """Combine routed and shared expert outputs over 4, 8, or 16 MoE ranks.

    Stage 1 -- routed_ar_fusion:
        Finalize deferred routed output, all-reduce, and apply RMSNorm.
        Runs on the routed branch before the stream join.

    Stage 2 -- shared_rs + up_proj_ag, for 1..32 tokens:
        Reduce-scatter the shared output in the shared-expert branch. After
        the join, up-project the routed latent, add the reduced shared shard,
        and all-gather the output.

    Stage 2 -- inject_residual + up_proj_inject_ar, for 33 or more tokens:
        Add the attention residual to this rank's block of the full
        shared-expert partial in the shared-expert branch. After the join,
        accumulate this rank's up-projection block into it, then all-reduce
        the combined output.

    Past 1024 tokens a residual that the attention's row junction left
    row-sharded is injected from the column block that junction stored
    (``inject_row_residual``), and the all-reduce may be a row junction that
    keeps each rank's rows and applies the next layer's input mix.

    Both stage-2 patterns add the attention residual exactly once. Token count
    selects the pattern; the model controls stream scheduling independently.
    Workspaces are prepared once and reused by sequential layers, while each
    layer supplies its own normalization and projection weights.
    """

    # Prepared once per process; a forward reload keeps the live class's state.
    _routed_workspace: ClassVar[AllReduceFusionWorkspace | None] = _kept(
        "K3MoeTailComm", "_routed_workspace", None
    )
    _latent_tail: ClassVar[KimiK3LatentTailOp | None] = _kept(
        "K3MoeTailComm", "_latent_tail", None
    )
    _stage2_capacity: ClassVar[int | None] = _kept(
        "K3MoeTailComm", "_stage2_capacity", None
    )
    _multimem_group_name: ClassVar[str | None] = _kept(
        "K3MoeTailComm", "_multimem_group_name", None
    )
    _workspace_config: ClassVar[tuple[tuple[int, ...], int, int, float] | None] = _kept(
        "K3MoeTailComm", "_workspace_config", None
    )

    def __init__(
        self,
        *,
        mapping,
        hidden_size: int,
        routed_hidden: int,
        top_k: int,
        routed_norm,
        up_proj,
        experts_supports_deferred_finalize: bool,
    ) -> None:
        self.mapping = mapping
        self.hidden_size = hidden_size
        self.routed_hidden = routed_hidden
        self.top_k = top_k
        self.routed_norm = routed_norm
        self.up_proj = up_proj
        self.use_allreduce_fusion = _unified_tail_applicable(
            mapping=mapping,
            hidden_size=hidden_size,
            latent_size=routed_hidden,
            top_k=top_k,
            is_blackwell=current_platform().is_blackwell,
            has_routed_norm=routed_norm is not None,
        )
        self.defer_finalize = (
            self.use_allreduce_fusion and experts_supports_deferred_finalize
        )
        self.rms_eps = (
            float(routed_norm.variance_epsilon) if routed_norm is not None else 1e-5
        )
        if self.use_allreduce_fusion:
            configuration = (
                tuple(mapping.moe.tp_ep_group),
                routed_hidden,
                top_k,
                self.rms_eps,
            )
            if K3MoeTailComm._workspace_config is None:
                K3MoeTailComm._workspace_config = configuration
            elif K3MoeTailComm._workspace_config != configuration:
                raise ValueError(
                    "K3 routed workspace geometry differs from its initial configuration"
                )

    def prepare(self, max_num_tokens: int) -> bool:
        """Prepare both tail stages once, before KV sizing and graph capture."""
        if self.mapping.moe.tp_ep_size == 1:
            return False
        if self._stage2_capacity is not None:
            if max_num_tokens > self._stage2_capacity:
                raise RuntimeError("Cannot grow a prepared K3 MoE workspace")
            return True
        group = _get_process_group(self.mapping.moe.tp_ep_group)
        if self.use_allreduce_fusion:
            K3MoeTailComm._routed_workspace = create_allreduce_fusion_workspace(
                group=group,
                hidden_size=self.routed_hidden,
                top_k=self.top_k,
                max_num_tokens=max_num_tokens,
                rms_eps=self.rms_eps,
            )
        K3MoeTailComm._latent_tail = KimiK3LatentTailOp(
            group=group, hidden_size=self.hidden_size, latent_size=self.routed_hidden
        )
        if max_num_tokens > _MULTIMEM_AR_MIN_TOKENS:
            if not multimem_prealloc(
                max_num_tokens, (self.hidden_size,), group.group_name
            ):
                raise RuntimeError("K3 MoE tail requires Multimem all-reduce")
            K3MoeTailComm._multimem_group_name = group.group_name
        K3MoeTailComm._stage2_capacity = max_num_tokens
        logger.info(f"K3 MoE tail workspaces prepared through M={max_num_tokens}")
        return True

    def shared_rs(self, shared_partial: torch.Tensor) -> torch.Tensor:
        """Reduce-scatter the shared-expert partial in the shared branch.

        Args:
            shared_partial: Rank-local BF16 [M,H], with M in [1,32].

        Returns:
            Padded [64,H/TP] reduced shard, with the first M rows live.
        """
        if self.mapping.moe.tp_ep_size == 1:
            return shared_partial
        tail = self._latent_tail
        if tail is None:
            raise RuntimeError("K3 shared RS must be prepared before forward")
        return tail.reduce_scatter_shared(shared_partial)

    def routed_ar_fusion(
        self,
        routed_out: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        num_tokens: int,
    ) -> torch.Tensor:
        """Finalize, all-reduce and normalize routed output before the stream join.

        ``routed_out`` is deferred expert rows with weights and indices when
        ``defer_finalize`` is true, otherwise a finalized rank-local tensor.
        Returns replicated [M, latent] output, normalized when configured.
        """
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ValueError("K3 tail expects a positive token count")
        if self.use_allreduce_fusion:
            workspace = self._routed_workspace
            if workspace is None:
                raise RuntimeError(
                    "K3 routed workspace must be prepared before forward"
                )
            if not workspace.supports_num_tokens(num_tokens):
                raise ValueError("K3 token count exceeds the prepared routed workspace")
            if self.defer_finalize:
                routed_input, weights, indices = routed_out
                pattern = AllReduceFusionPattern.MOE_FINALIZE_ALLREDUCE_RMSNORM
            else:
                routed_input, weights, indices = routed_out, None, None
                pattern = AllReduceFusionPattern.ALLREDUCE_RMSNORM
            return allreduce_fusion(
                routed_input,
                workspace,
                pattern=pattern,
                rms_gamma=self.routed_norm.weight,
                num_tokens=num_tokens,
                expert_weights=weights,
                expanded_idx_to_permuted_idx=indices,
            )
        if self.mapping.moe.has_tp_ep:
            routed_out = all_reduce(routed_out, self.mapping.moe.tp_ep_group)
        if self.routed_norm is not None:
            routed_out = self.routed_norm(routed_out)
        return routed_out

    def up_proj_ag(
        self,
        routed_latent: torch.Tensor,
        shared_shard: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Up-project, add the reduced shared shard, and gather after the join.

        Args:
            routed_latent: Replicated normalized BF16 [M,L], with M in [1,32].
            shared_shard: Padded rank-local output returned by shared_rs.
            prefix_sum: Replicated BF16 [M,H] attention residual.

        Returns:
            BF16 [M,H] combined output on every rank. Projection uses SIMT
            for M1..5 and TensorCore for M6..32.
        """
        if self.mapping.moe.tp_ep_size == 1:
            return self.up_proj_inject_ar(
                routed_latent,
                shared_shard,
                prefix_sum,
                attention_mix=None,
                next_mix=None,
            )
        capacity = self._stage2_capacity
        if capacity is None:
            raise RuntimeError("K3 MoE tail must be prepared before forward")
        if routed_latent.shape[0] > capacity:
            raise ValueError("K3 token count exceeds the prepared MoE workspace")
        return self._latent_tail.project_and_gather(
            routed_latent, self.up_proj.weight, shared_shard, prefix_sum
        )

    def inject_residual(
        self, shared_partial: torch.Tensor, prefix_sum: torch.Tensor
    ) -> None:
        """Add the residual to this rank's shared block, in the shared branch.

        Args:
            shared_partial: Unreduced rank-local BF16 [M,H] shared-expert
                output of a group of more than one rank, updated in place.
            prefix_sum: Replicated BF16 [M,H] attention residual.
        """
        if self.mapping.moe.tp_ep_size == 1:
            raise ValueError("A one-rank K3 MoE tail adds the residual in add3")
        num_tokens = shared_partial.shape[0]
        start, width = self.up_proj.shard_slice
        target = shared_partial.view(num_tokens, self.hidden_size)
        column_block_add_(
            target[:, start : start + width],
            prefix_sum.view(num_tokens, self.hidden_size)[:, start : start + width],
        )

    def row_columns_ready(self, num_tokens: int) -> bool:
        """Whether a row-sharded residual's columns wait in a junction (NVIDIA)."""
        return K3AttnComm.residual_columns(num_tokens, self.mapping) is not None

    def inject_row_residual(self, shared_partial: torch.Tensor) -> None:
        """Add the residual columns the attention's junction left this rank, in the shared branch.

        Args:
            shared_partial: Unreduced rank-local BF16 [M,H] shared-expert
                output, updated in place, after ``K3AttnComm.mix_for_moe``
                kept only this rank's residual rows.
        """
        num_tokens = shared_partial.shape[0]
        start, width = self.up_proj.shard_slice
        block, columns = K3AttnComm.residual_columns(num_tokens, self.mapping)
        if (start, width) != (block * width, columns.shape[1]):
            raise ValueError(
                "The junction scatters other columns than this rank's block"
            )
        target = shared_partial.view(num_tokens, self.hidden_size)
        column_block_add_(target[:, start : start + width], columns[:num_tokens])

    def acquire_shared_output(self, num_tokens: int) -> torch.Tensor | None:
        """Return the staging view the shared experts write their partial into.

        Args:
            num_tokens: Rows of the current MoE forward on this rank.

        Returns:
            A BF16 ``[num_tokens, hidden_size]`` view of the Multimem staging
            buffer, which ``up_proj_inject_ar`` later reduces in place. None at
            or below ``_MULTIMEM_AR_MIN_TOKENS`` rows and for one-rank groups,
            where the shared experts allocate their own output.
        """
        if self.mapping.moe.tp_ep_size == 1 or num_tokens <= _MULTIMEM_AR_MIN_TOKENS:
            return None
        capacity = self._stage2_capacity
        if capacity is None:
            raise RuntimeError("K3 MoE tail must be prepared before forward")
        if num_tokens > capacity:
            raise ValueError("K3 token count exceeds the prepared MoE workspace")
        view = multimem_view(num_tokens, self.hidden_size, self._multimem_group_name)
        if view is None:
            raise RuntimeError("K3 Multimem staging was not prepared")
        return view

    def up_proj_inject_ar(
        self,
        routed_latent: torch.Tensor,
        shared_partial: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        attention_mix: _AttentionBankPremix | None,
        next_mix: _AttnResMixSpec | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, None]:
        """Inject the projection block and residual, then all-reduce after the join.

        Args:
            routed_latent: Replicated normalized BF16 [M,L].
            shared_partial: Unreduced rank-local BF16 [M,H] shared-expert
                output, in the ``acquire_shared_output`` view for M>1024.
            prefix_sum: Replicated BF16 [M,H] attention residual, or None
                when inject_residual already added it to ``shared_partial``.
            attention_mix: The next layer's input mix, whose ``out`` receives
                the mixed input where the reduce applies it, or None.
            next_mix: The next layer's input mix for a row junction to apply
                past M=1024, or None.

        Returns:
            BF16 [M,H] combined output on every rank. M33..1024 uses ordinary
            AR; M>1024 uses Multimem AR. Where ``next_mix``'s row junction
            serves, ``(rows, hidden, None)`` instead: this rank's rows of the
            output and every row of ``next_mix``'s normed mix.
        """
        num_tokens = routed_latent.shape[0]
        if self.mapping.moe.tp_ep_size == 1:
            if prefix_sum is None:
                raise ValueError("A one-rank K3 MoE tail adds the residual in add3")
            return self.up_proj.forward_add3(routed_latent, prefix_sum, shared_partial)
        capacity = self._stage2_capacity
        if capacity is None:
            raise RuntimeError("K3 MoE tail must be prepared before forward")
        if num_tokens > capacity:
            raise ValueError("K3 token count exceeds the prepared MoE workspace")
        shared_partial = shared_partial.view(num_tokens, self.hidden_size)
        if prefix_sum is not None:
            self.inject_residual(shared_partial, prefix_sum)
        start, width = self.up_proj.shard_slice
        target = shared_partial[:, start : start + width]
        if (
            next_mix is not None
            and moe_shares_attnres_junction(self.mapping)
            and K3AttnComm.owns_rows(num_tokens)
        ):
            target.addmm_(routed_latent, self.up_proj.weight.t())
            mixed = K3AttnComm.mix_owned_rows(
                shared_partial,
                _MOE_JUNCTION,
                None,
                next_mix.block_residual,
                next_mix.num_valid_blocks,
                (
                    next_mix.res_weight,
                    next_mix.rms_weight,
                    next_mix.out_norm_weight,
                ),
                eps=next_mix.eps,
                out_norm_eps=next_mix.out_norm_eps,
                block_write_idx=next_mix.block_write_idx,
                residual_is_sharded=False,
                scatter_columns=False,
            )
            if mixed is not None:
                return (*mixed, None)
            if num_tokens > _MULTIMEM_AR_MIN_TOKENS:
                # The next layer reuses the symmetric staging buffer.
                return multimem_all_reduce_staged(
                    shared_partial, self._multimem_group_name
                ).clone()
            return all_reduce(shared_partial, self.mapping.moe.tp_ep_group)
        if num_tokens > _MULTIMEM_AR_MIN_TOKENS and next_mix is not None:
            windows = K3AttnComm.row_windows(
                shared_partial,
                next_mix.num_valid_blocks + 1,
                eps=next_mix.eps,
                out_norm_eps=next_mix.out_norm_eps,
            )
        else:
            windows = None
        if windows is None:
            target.addmm_(routed_latent, self.up_proj.weight.t())
            window_round = None
        else:
            window_round = windows.project(
                routed_latent, self.up_proj.weight, target, accumulate=True
            )
        if num_tokens > _MULTIMEM_AR_MIN_TOKENS:
            mixed = (
                None
                if next_mix is None
                else K3AttnComm.mix_rows(
                    shared_partial,
                    None,
                    next_mix.block_residual,
                    next_mix.num_valid_blocks,
                    (
                        next_mix.res_weight,
                        next_mix.rms_weight,
                        next_mix.out_norm_weight,
                    ),
                    eps=next_mix.eps,
                    out_norm_eps=next_mix.out_norm_eps,
                    block_write_idx=next_mix.block_write_idx,
                    residual_is_sharded=False,
                    scatter_columns=False,
                    window_round=window_round,
                )
            )
            if mixed is not None:
                return (*mixed, None)
            # The next layer reuses the symmetric staging buffer.
            return multimem_all_reduce_staged(
                shared_partial, self._multimem_group_name
            ).clone()
        spec = None if attention_mix is None else attention_mix.mix
        mixed = (
            None
            if spec is None or not moe_shares_attnres_junction(self.mapping)
            else K3AttnComm.junction_mix(
                shared_partial,
                _MOE_JUNCTION,
                None,
                spec.block_residual,
                spec.num_valid_blocks,
                (spec.res_weight, spec.rms_weight, spec.out_norm_weight),
                eps=spec.eps,
                out_norm_eps=spec.out_norm_eps,
                block_write_idx=spec.block_write_idx,
            )
        )
        if mixed is None:
            return all_reduce(shared_partial, self.mapping.moe.tp_ep_group)
        output, attention_mix.out = mixed
        return output


def draft_all_reduce(hidden_states: torch.Tensor, tp_group) -> torch.Tensor:
    """Sum a draft layer's row-parallel ``[rows, hidden]`` output across
    ``tp_group``.

    Rows within the target's Lamport windows reduce through its prepared
    Iris state, which target and draft share in stream order; other widths,
    groups without a K3 target, and the deterministic-collective modes take
    the ordinary all-reduce.
    """
    state = K3AttnComm.iris_states.get(tp_group)
    if (
        state is not None
        and hidden_states.shape[0] > 0
        and not global_server_args_dict.get("force_deterministic_rsag", False)
        and not global_server_args_dict.get("batch_invariant_collectives", False)
    ):
        reduced = state.reduce_attention(hidden_states)
        if reduced is not None:
            return reduced
    return all_reduce(hidden_states, tp_group)


__all__ = [
    "K3_SHARED_RS_MAX_TOKENS",
    "K3AttnComm",
    "K3MoeTailComm",
    "draft_all_reduce",
]
