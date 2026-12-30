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

from collections.abc import Callable, Sequence

import torch

from tokenspeed.runtime.distributed.comm_ops import (
    all_reduce,
    all_to_all_transpose,
    quantized_allreduce_selected,
    token_all_gather,
    token_all_gather_rows,
    token_reduce_scatter,
)
from tokenspeed.runtime.distributed.mapping import Group, Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    is_breakable_capture_active,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan, scatter_count
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine

IRIS_PREFILL_TWO_SHOT_MIN_ROWS = 384


def gather_sampled_rows(
    hidden_states: torch.Tensor,
    plan: QueryShardPlan,
    *,
    group: tuple[int, ...],
) -> torch.Tensor:
    """Gather the sampled rows of a sharded extend forward to every rank.

    The plan assigns the last row of every request to exactly one rank;
    each rank selects its rows with ``plan.local_sampled_index``. One
    all-gather with the plan's per-rank sampled-row counts concatenates them
    rank by rank, and ``sampled_to_request`` puts them in request order.
    The logits processor runs this in place of its ``hidden_states[gather_ids]``
    selection on a sharded forward, for the
    final hidden rows and for a LAST capture's aux hidden rows alike; the
    gather is byte-preserving (:func:`token_all_gather_rows`), so any row
    dtype and width travel, the per-rank sampled-row counts being whatever
    the batch makes them.

    Args:
        hidden_states: ``[local_rows, hidden]`` this rank's final rows.
        plan: The forward's query shard.
        group: The query-context-parallel group.

    Returns:
        ``[bs, hidden]`` sampled rows in request order, on every rank.
    """
    if hidden_states.shape[0] != plan.local_rows:
        raise ValueError(
            f"query shard rank {plan.rank} holds {plan.local_rows} rows, got "
            f"{hidden_states.shape[0]}"
        )
    local = hidden_states.index_select(0, plan.local_sampled_index)
    gathered = token_all_gather_rows(local, group, list(plan.sampled_rows_per_rank))
    return gathered.index_select(0, plan.sampled_to_request)


def _dp_group_rows(attn, rank, padded_global_num_tokens, live_global_num_tokens):
    """``(padded, live, tp_rank)`` of ``rank``'s attention-DP group."""
    dp_rank, tp_rank = divmod(attn.scatter_index(rank), attn.tp_size)
    # The count table is indexed by global rank with the DP stride.
    first = dp_rank * attn.tp_size
    padded = int(padded_global_num_tokens[first])
    live = int(live_global_num_tokens[first])
    if not 0 <= live <= padded:
        raise ValueError(
            f"rank {rank}: {live} live rows do not fit {padded} padded rows"
        )
    return padded, live, tp_rank


def scattered_moe_source_rows(
    mapping, padded_global_num_tokens, live_global_num_tokens, ranks
):
    """Return the padded and live rows of each requested attention scatter shard."""
    attn = mapping.attn
    world_size = mapping.world_size
    if len(padded_global_num_tokens) != world_size:
        raise ValueError(
            f"padded_global_num_tokens has {len(padded_global_num_tokens)} "
            f"entries, world_size={world_size}"
        )
    if len(live_global_num_tokens) != world_size:
        raise ValueError(
            f"live_global_num_tokens has {len(live_global_num_tokens)} "
            f"entries, world_size={world_size}"
        )

    segments = []
    for rank in ranks:
        padded, live, tp_rank = _dp_group_rows(
            attn, rank, padded_global_num_tokens, live_global_num_tokens
        )
        lengths = scatter_count(padded, attn.tp_size)
        offset = sum(lengths[:tp_rank])
        segments.append(
            (lengths[tp_rank], min(max(live - offset, 0), lengths[tp_rank]))
        )
    return segments


def moe_input_row_segments(
    mapping: Mapping,
    *,
    padded_global_num_tokens: Sequence[int],
    live_global_num_tokens: Sequence[int],
) -> list[tuple[int, int]]:
    """``(rows, live_rows)`` of each segment of the MoE layers' input, in row order.

    Mirrors the row layout ``CommManager.post_attn_comm`` and ``pre_moe_comm``
    produce for a padded forward (a decode graph replayed at a ladder batch
    size, a prefill graph replayed at a bucket): every rank's rows are padded
    to the same count and only a prefix of each rank's rows carries real
    tokens. The MoE input is either this rank's own rows -- the whole
    attention-DP group's rows after an all-reduce, or this rank's contiguous
    reduce-scatter shard of them -- or the all-gather of such shards over the
    MoE TP-EP group, one segment per group rank in group order.

    Args:
        mapping: The parallel layout.
        padded_global_num_tokens: Rows every rank feeds the model, indexed by
            global rank (the ranks of one attention-DP group share a value).
        live_global_num_tokens: Real token rows per global rank, same index;
            a rank's live rows are the first ones of its padded rows.

    Returns:
        One ``(rows, live_rows)`` per segment, ``live_rows <= rows``, summing
        to the MoE input's row count.
    """
    attn = mapping.attn
    moe_all_reduce = attn.tp_size == mapping.moe.tp_ep_size
    if not moe_all_reduce and (mapping.moe.has_tp_ep or mapping.has_attn_tp):
        ranks = mapping.moe.tp_ep_group if mapping.moe.has_tp_ep else (mapping.rank,)
        return scattered_moe_source_rows(
            mapping, padded_global_num_tokens, live_global_num_tokens, ranks
        )
    if (
        len(padded_global_num_tokens) != mapping.world_size
        or len(live_global_num_tokens) != mapping.world_size
    ):
        raise ValueError(
            f"MoE row tables must have world_size={mapping.world_size} entries"
        )
    padded, live, _ = _dp_group_rows(
        attn, mapping.rank, padded_global_num_tokens, live_global_num_tokens
    )
    return [(padded, live)]


def dp_group_row_counts(
    table: list[int] | None,
    group: Group,
    rank: int,
    num_rows: int,
) -> list[int]:
    """Per-rank row counts of ``group`` read from a world-indexed DP table.

    ``num_rows`` is the rows this rank holds; the table's entry for it must
    agree, so a layout mistake fails here instead of hanging in the
    collective. The caller picks the table by the forward phase (input rows
    or collective rows, see ``forward_input_row_table`` and
    ``forward_collective_row_table``), never by matching ``num_rows``: a rank
    with no rows of its own could not tell the tables apart, and every rank
    of the group must pick the same one.
    """
    if table is None:
        raise ValueError(
            "DP row counts are unavailable: the forward carries no global token "
            "table (attention DP is required)"
        )
    if table[rank] != num_rows:
        raise ValueError(
            f"rank {rank} holds {num_rows} rows but the forward's DP row table "
            f"gives it {table[rank]}"
        )
    return [table[peer] for peer in group]


def forward_input_row_table(ctx: ForwardContext) -> list[int] | None:
    """Per-rank input rows of the forward (the token counts)."""
    return ctx.global_num_tokens


def forward_collective_row_table(ctx: ForwardContext) -> list[int] | None:
    """Per-rank rows the forward's collectives size by: the sizing a model
    reported (a drafter narrowing to its live rows), else the input rows."""
    if ctx.collective_global_num_tokens is not None:
        return ctx.collective_global_num_tokens
    return ctx.global_num_tokens


def head_tp_row_counts(
    ctx: ForwardContext, mapping: Mapping, num_rows: int, *, collective: bool
) -> list[int]:
    """Per-rank rows of the head group for one leg of the head-TP exchange.

    Head TP shards the head projections over ranks that hold different rows,
    and its exchanges split by how many rows each of them holds. Under
    attention DP those counts are the forward's world-indexed DP tables;
    under query context parallelism the head group is the query-shard group
    and the counts are the shard plan's. One resolver, so no model code
    branches on the layout.

    Args:
        ctx: The forward.
        mapping: The parallel layout (``mapping.attn.head_tp_group`` is the
            group).
        num_rows: Rows this rank holds in this leg; the table's entry for it
            must agree, so a layout mistake fails here instead of hanging in
            the collective.
        collective: Which rows the leg moves. ``False`` is the forward's input
            rows (the legs up to core attention); ``True`` the rows the
            forward's collectives size by -- the live rows a narrowing drafter
            reported, else the input rows (the legs after core attention).
            Every rank of the group picks the same leg, never by matching
            ``num_rows``: a rank with no rows could not tell the tables apart.

    Returns:
        One count per rank of the head group, in group order.

    Raises:
        ValueError: The forward carries no table for the layout -- no DP
            table under attention DP, or a replicated-row forward under query
            sharding (every rank holds every row; the attention exchanges
            nothing there) -- or ``num_rows`` disagrees with it.
    """
    attn = mapping.attn
    if not attn.has_qcp:
        table = (
            forward_collective_row_table(ctx)
            if collective
            else forward_input_row_table(ctx)
        )
        return dp_group_row_counts(table, attn.head_tp_group, mapping.rank, num_rows)
    plan = ctx.query_shard
    if plan is None or plan.size == 1:
        raise ValueError(
            "head-TP row counts are unavailable: the forward carries no query "
            "shard, so every rank holds every row and the attention exchanges "
            "nothing"
        )
    if plan.size != len(attn.head_tp_group):
        raise ValueError(
            f"query shard over {plan.size} ranks does not match the head TP group "
            f"of {len(attn.head_tp_group)}"
        )
    counts = (
        plan.rows_for_collective(ctx.collective_num_tokens)
        if collective
        else plan.row_counts
    )
    if counts[plan.rank] != num_rows:
        raise ValueError(
            f"query shard rank {plan.rank} holds {num_rows} rows but the shard "
            f"table gives it {counts[plan.rank]}"
        )
    return list(counts)


class CommManager:
    """Manages communication patterns (all_reduce vs RSAG) for each decoder layer.

    ``query_sharded`` declares the model slices its extend rows by
    ``ctx.query_shard`` (query context parallelism). Under that mapping an
    attention output row is complete wherever it is computed -- the
    attention weights are head-replicated on every rank, or, under head TP
    over the query shards (``--attn-head-tp-size``), the attention's own
    tail (``DeepseekV3AttentionMLA.project_output``) returns complete rows --
    so the attention legs are identity on every forward, a sharded extend
    and the drafter's replicated decode steps alike; nothing is ever
    scattered by attention, so nothing is gathered before it or at the final
    norm either. The dense and MoE legs follow the forward: with a shard they
    run the existing all-gather / reduce-scatter path over the shard's
    per-rank row table, without one (decode steps, idle) the replicated
    all-reduce legs, which is why dense TP and the MoE TP x EP group must
    each be 1 or the attention TP width (``validate_qcp``). The logits
    processor gathers only the sampled rows of the shard
    (:func:`gather_sampled_rows` over its TP group). The flag must agree with
    ``mapping.attn.has_qcp``: a model that does not slice its rows cannot run
    under a query-sharding mapping, and one that does cannot run without it.

    ``dense_batch_invariant`` selects the TP-batch-invariant dense tail: the
    layer's ``down_proj`` is column-parallel on hidden and ``post_dense_comm``
    transposes its ``[T_full, H / W]`` output back to this rank's rows instead
    of reduce-scattering partial sums.
    """

    def __init__(
        self,
        mapping: Mapping,
        layer_id: int,
        is_moe: bool,
        prev_is_moe: bool,
        dense_batch_invariant: bool,
        input_layernorm: torch.nn.Module | None = None,
        post_attn_layernorm: torch.nn.Module | None = None,
        *,
        query_sharded: bool,
    ) -> None:
        if query_sharded != mapping.attn.has_qcp:
            raise ValueError(
                f"CommManager(query_sharded={query_sharded}) disagrees with the "
                f"attention mapping (qcp_size={mapping.attn.qcp_size}): a model "
                "declares query sharding only when it slices its extend rows by "
                "ctx.query_shard, and must when the mapping shards queries"
            )
        if query_sharded and (
            mapping.dense.tp_size not in (1, mapping.attn.tp_size)
            or mapping.moe.tp_ep_size not in (1, mapping.attn.tp_size)
        ):
            # A replicated-row forward (the drafter's decode steps) keeps its
            # rows whole through attention, so a dense / MoE group narrower
            # than attention TP would gather rows nobody scattered.
            raise ValueError(
                "query sharding needs dense TP and the MoE TP x EP group to be 1 "
                f"or the attention TP width {mapping.attn.tp_size}; got dense "
                f"{mapping.dense.tp_size}, MoE {mapping.moe.tp_ep_size}"
            )
        self.mapping = mapping
        self.layer_id = layer_id
        self.is_moe = is_moe
        self.prev_is_moe = prev_is_moe
        self.input_layernorm = input_layernorm
        self.post_attn_layernorm = post_attn_layernorm
        self.query_sharded = query_sharded
        self.prefill_all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None
        self.prefill_all_reduce_max_rows = 0
        # utils.env imports server_args, which imports this package: resolve
        # the launch options lazily, as the fusion predicates below do.
        from tokenspeed.runtime.utils.env import global_server_args_dict

        # --layer-boundary-norm: how input_reduce_norm and final_norm add the
        # residual (docs/design/numerics.md, alignment.trainer).
        self.layer_boundary_norm: str = global_server_args_dict["layer_boundary_norm"]
        # --moe-combine-order: whether the MoE leaf already combined the routed
        # output across the MoE TP-EP group (post_moe_comm).
        self.moe_combine_order: str = global_server_args_dict["moe_combine_order"]
        if dense_batch_invariant and (
            not mapping.dense.has_tp or self.use_all_reduce(is_moe=False)
        ):
            raise ValueError(
                "the batch-invariant dense tail replaces a token reduce-scatter "
                "and needs a dense TP group wider than attention TP"
            )
        self.dense_batch_invariant = dense_batch_invariant

    # ---- Scattered token counts ----

    def _shard(self, ctx: ForwardContext) -> QueryShardPlan | None:
        """The forward's query shard when the rows this layer holds are a
        shard; None for replicated rows."""
        plan = ctx.query_shard
        if plan is None or plan.size == 1:
            return None
        if not self.query_sharded:
            raise RuntimeError(
                "a query-sharded forward reached a CommManager whose model did "
                "not declare query_sharded"
            )
        return plan

    def get_num_tokens(self, ctx: ForwardContext):
        scattered = self.scattered_num_tokens(ctx)
        return sum(scattered), max(scattered)

    def scattered_num_tokens(self, ctx: ForwardContext) -> list[int]:
        plan = self._shard(ctx)
        if plan is not None:
            # The shard is the scattered table (attention DP is refused under
            # query sharding, so one group); a model that narrowed its rows to
            # the sampled rows reports that through collective_num_tokens.
            return list(plan.rows_for_collective(ctx.collective_num_tokens))
        global_counts = (
            ctx.collective_global_num_tokens
            if ctx.collective_global_num_tokens is not None
            else ctx.global_num_tokens
        )
        if global_counts is not None:
            scattered = []
            for attn_dp_rank in range(self.mapping.attn.dp_size):
                # global_counts is indexed by global rank with dp stride
                # tp_size.
                num_tokens = global_counts[attn_dp_rank * self.mapping.attn.tp_size]
                scattered.extend(scatter_count(num_tokens, self.mapping.attn.tp_size))
            return scattered
        num_tokens = (
            ctx.collective_num_tokens
            if ctx.collective_num_tokens is not None
            else ctx.input_num_tokens
        )
        return scatter_count(num_tokens, self.mapping.attn.tp_size)

    def attn_tp_group_scattered_num_tokens(self, ctx: ForwardContext) -> list[int]:
        counts = self.scattered_num_tokens(ctx)
        if ctx.collective_global_num_tokens is None and ctx.global_num_tokens is None:
            return counts
        start = self.mapping.attn.tp_size * self.mapping.attn.dp_rank
        return counts[start : start + self.mapping.attn.tp_size]

    def dense_tp_group_scattered_num_tokens(self, ctx: ForwardContext) -> list[int]:
        counts = self.scattered_num_tokens(ctx)
        if ctx.collective_global_num_tokens is None and ctx.global_num_tokens is None:
            if self.mapping.dense.tp_group != self.mapping.attn.tp_group:
                raise ValueError(
                    "Different dense/attention groups require global token counts"
                )
            return counts
        start = self.mapping.dense.tp_size * self.mapping.dense.dp_rank
        return counts[start : start + self.mapping.dense.tp_size]

    def moe_tp_ep_group_scattered_num_tokens(self, ctx: ForwardContext) -> list[int]:
        tp_ep_size = self.mapping.moe.tp_ep_size
        global_counts = (
            ctx.collective_global_num_tokens
            if ctx.collective_global_num_tokens is not None
            else ctx.global_num_tokens
        )
        # Without DP, all ranks share the batch and the scattered table needs
        # no global metadata, so the lookup below stays valid.
        if global_counts is not None or not self.mapping.attn.has_dp:
            # After post_attn_comm reduce-scatter, each rank holds its
            # scattered share of its attn dp group's tokens, not the raw
            # global count; MoE collectives must size from those rows.
            scattered = self.scattered_num_tokens(ctx)
            return [
                scattered[self.mapping.attn.scatter_index(rank)]
                for rank in self.mapping.moe.tp_ep_group
            ]
        # With DP but no gathered metadata, other dp groups' counts are
        # unknown; only the local rank's contribution can be reported.
        num_tokens = (
            ctx.collective_num_tokens
            if ctx.collective_num_tokens is not None
            else ctx.input_num_tokens
        )
        result = [0] * tp_ep_size
        result[self.mapping.moe.tp_ep_rank] = num_tokens
        return result

    # ---- Communication patterns ----

    def use_all_reduce(self, is_moe: bool):
        if is_moe:
            return self.mapping.attn.tp_size == self.mapping.moe.tp_ep_size
        return self.mapping.attn.tp_size == self.mapping.dense.tp_size

    def needs_pre_attn_all_gather(self) -> bool:
        """Whether attention preparation must gather the previous layer's rows
        (replicated-row layouts whose attention legs reduce-scatter; a
        query-sharded model's attention never scatters, so never)."""
        return (
            not self.query_sharded
            and self.layer_id > 0
            and self.mapping.has_attn_tp
            and not self.use_all_reduce(self.prev_is_moe)
        )

    def pre_attn_comm(self, hidden_states: torch.Tensor, ctx: ForwardContext):
        if not self.needs_pre_attn_all_gather():
            return hidden_states

        return token_all_gather(
            hidden_states,
            group=self.mapping.attn.tp_group,
            scattered_num_tokens=self.attn_tp_group_scattered_num_tokens(ctx),
        )

    def gather_residual(self, residual: torch.Tensor, ctx: ForwardContext):
        """All-gather a residual left scattered by the previous layer's RSAG
        path (e.g. for aux hidden capture); no-op when rows are already full.

        Mirrors the pre_attn_comm gather conditions.
        """
        if not self.needs_pre_attn_all_gather():
            return residual
        return self.gather_scattered_rows(residual, ctx)

    # ---- Row layouts ----
    #
    # An all-reduce layer holds every row of its attention DP group on each
    # attention-TP rank; an RSAG layer holds this rank's scattered share. The
    # two helpers below convert between the layouts for a model whose MLPs do
    # not all follow one pattern (LongCat runs a MoE beside dense MLPs). On a
    # sharded forward the rows a layer holds ARE the scattered share and no
    # layer ever holds full rows, so both conversions are identity there; a
    # model never branches on the shard for its row layout.

    def slice_scattered_rows(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """Keep this rank's scattered share of the full rows (no collective);
        identity on a sharded forward, whose rows are already the share."""
        if self._shard(ctx) is not None:
            return hidden_states
        token_list = self.attn_tp_group_scattered_num_tokens(ctx)
        if hidden_states.shape[0] != sum(token_list):
            raise RuntimeError(
                "slice_scattered_rows expects the full rows of the attention "
                f"DP group: got {hidden_states.shape[0]} rows for "
                f"scattered counts {token_list}"
            )
        offset = sum(token_list[: self.mapping.attn.tp_rank])
        return hidden_states[offset : offset + token_list[self.mapping.attn.tp_rank]]

    def gather_scattered_rows(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """All-gather the scattered shares back into full rows; identity on a
        sharded forward, which never holds full rows."""
        if self._shard(ctx) is not None:
            return hidden_states
        token_list = self.attn_tp_group_scattered_num_tokens(ctx)
        if hidden_states.shape[0] != token_list[self.mapping.attn.tp_rank]:
            raise RuntimeError(
                "gather_scattered_rows expects this rank's scattered share: "
                f"got {hidden_states.shape[0]} rows for scattered counts "
                f"{token_list} at attention-TP rank {self.mapping.attn.tp_rank}"
            )
        if sum(token_list) == 0:
            return hidden_states
        return token_all_gather(
            hidden_states,
            group=self.mapping.attn.tp_group,
            scattered_num_tokens=token_list,
        )

    def post_attn_comm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        # A query-sharded model's attention output rows are complete on every
        # forward (sharded extend or replicated decode step): head-replicated
        # weights, or the head-TP tail that already returned this rank's rows.
        # Nothing to reduce or scatter.
        if self.query_sharded or not self.mapping.has_attn_tp:
            return hidden_states, residual

        if self.use_all_reduce(self.is_moe):
            hidden_states = all_reduce(hidden_states, self.mapping.attn.tp_group)
            # The output residual is expected to have attn_tp_num_tokens.
            # For first layer, the input residual has attn_tp_num_tokens.
            # Otherwise, if this layer experiences a RSAG -> AR switch, residual needs allgather.
            if self.layer_id > 0 and not self.use_all_reduce(self.prev_is_moe):
                # The gather must finish before combine-norm preloads the residual.
                residual = token_all_gather(
                    residual,
                    group=self.mapping.attn.tp_group,
                    scattered_num_tokens=self.attn_tp_group_scattered_num_tokens(ctx),
                )
        else:
            token_list = self.attn_tp_group_scattered_num_tokens(ctx)
            hidden_states = token_reduce_scatter(
                hidden_states,
                group=self.mapping.attn.tp_group,
                scattered_num_tokens=token_list,
            )
            # The output residual is expected to have scattered_num_tokens.
            # For first layer, the input residual has attn_tp_num_tokens, so needs slice.
            # Otherwise, if this layer experiences a AR -> RSAG switch, residual needs slice.
            if self.layer_id == 0 or self.use_all_reduce(self.prev_is_moe):
                offset = sum(token_list[: self.mapping.attn.tp_rank])
                residual = residual[offset : offset + hidden_states.size(0)]

        return hidden_states, residual

    def post_attn_all_reduce_group(self, ctx: ForwardContext) -> Group | None:
        """The group ``post_attn_comm`` all-reduces the attention output over
        on this forward, when that all-reduce is its only work (no residual
        gather or slice); otherwise None."""
        if self.query_sharded or not self.mapping.has_attn_tp:
            return None
        if not self.use_all_reduce(self.is_moe):
            return None
        if self.layer_id > 0 and not self.use_all_reduce(self.prev_is_moe):
            return None
        return self.mapping.attn.tp_group

    def post_mlp_all_reduce_group(self, ctx: ForwardContext) -> Group | None:
        """The group ``post_mlp_comm`` all-reduces the MLP output over on this
        forward, when it does; otherwise None."""
        if self.is_moe:
            return (
                self.mapping.moe.tp_ep_group
                if self.moe_output_all_reduced(ctx)
                else None
            )
        if not self.mapping.dense.has_tp:
            return None
        if self._shard(ctx) is None and self.use_all_reduce(is_moe=False):
            return self.mapping.dense.tp_group
        return None

    def pre_mlp_comm(self, hidden_states: torch.Tensor, ctx: ForwardContext):
        if self.is_moe:
            return self.pre_moe_comm(hidden_states, ctx)
        else:
            return self.pre_dense_comm(hidden_states, ctx)

    def pre_mlp_comm_keeps_rows(self, ctx: ForwardContext) -> bool:
        """Whether ``pre_mlp_comm`` returns its input unchanged on this
        forward (no all-gather of other ranks' rows), so values derived from
        the input rows, such as their quantized form, still match the MLP's."""
        if self.is_moe:
            return not self.mapping.moe.has_tp_ep or (
                self._shard(ctx) is None and self.use_all_reduce(is_moe=True)
            )
        return not self.mapping.dense.has_tp or (
            self._shard(ctx) is None and self.use_all_reduce(is_moe=False)
        )

    def pre_dense_comm(self, hidden_states: torch.Tensor, ctx: ForwardContext):
        if not self.mapping.dense.has_tp:
            return hidden_states

        if self._shard(ctx) is None and self.use_all_reduce(is_moe=False):
            return hidden_states

        return token_all_gather(
            hidden_states,
            group=self.mapping.dense.tp_group,
            scattered_num_tokens=self.dense_tp_group_scattered_num_tokens(ctx),
        )

    def pre_moe_comm(self, hidden_states: torch.Tensor, ctx: ForwardContext):
        if not self.mapping.moe.has_tp_ep:
            return hidden_states

        if self._shard(ctx) is None and self.use_all_reduce(is_moe=True):
            return hidden_states

        return token_all_gather(
            hidden_states,
            group=self.mapping.moe.tp_ep_group,
            scattered_num_tokens=self.moe_tp_ep_group_scattered_num_tokens(ctx),
        )

    def post_mlp_comm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        if self.is_moe:
            return self.post_moe_comm(hidden_states, residual, ctx)
        else:
            return self.post_dense_comm(hidden_states, residual, ctx)

    def post_dense_comm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        if not self.mapping.dense.has_tp:
            return hidden_states, residual

        if self._shard(ctx) is None and self.use_all_reduce(is_moe=False):
            hidden_states = all_reduce(hidden_states, self.mapping.dense.tp_group)
            return hidden_states, residual
        if self.dense_batch_invariant:
            # The column-parallel down_proj already reduced the whole
            # intermediate dim on each rank: [T_full, H / W] holds every
            # token's hidden shard, so only the rows move -- no sum.
            hidden_states = all_to_all_transpose(
                hidden_states,
                group=self.mapping.dense.tp_group,
                input_split_sizes=self.dense_tp_group_scattered_num_tokens(ctx),
            )
            return hidden_states, residual
        hidden_states = token_reduce_scatter(
            hidden_states,
            group=self.mapping.dense.tp_group,
            scattered_num_tokens=self.dense_tp_group_scattered_num_tokens(ctx),
        )
        return hidden_states, residual

    def moe_output_all_reduced(self, ctx: ForwardContext) -> bool:
        """Whether post_moe_comm sums the MoE output with a plain all-reduce."""
        return (
            self.mapping.moe.has_tp_ep
            and self.moe_combine_order != "slot"
            and self._shard(ctx) is None
            and self.use_all_reduce(is_moe=True)
        )

    def post_moe_comm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        """Bring the routed-expert output back to this rank's layout.

        Under ``--moe-combine-order rank`` the MoE leaf returned this rank's
        partial and the group sums them here (all-reduce, or reduce-scatter
        in the RSAG layout). Under ``slot`` the leaf already folded every
        token's slots across the EP group, so the rows are complete on every
        rank and nothing is reduced; in the RSAG layout this rank still takes
        back its own token rows, as the reduce-scatter would have.
        """
        if not self.mapping.moe.has_tp_ep:
            return hidden_states, residual

        # A query shard always took the all-gather leg in pre_moe_comm, so it
        # takes the reduce-scatter back -- or, under the slot-ordered combine,
        # the shard's rows out of the combined span: ``replicated`` is the one
        # predicate both branches follow, never ``use_all_reduce`` alone.
        replicated = self._shard(ctx) is None and self.use_all_reduce(is_moe=True)
        if self.moe_combine_order == "slot":
            if replicated:
                return hidden_states, residual
            token_list = self.moe_tp_ep_group_scattered_num_tokens(ctx)
            offset = sum(token_list[: self.mapping.moe.tp_ep_rank])
            own = token_list[self.mapping.moe.tp_ep_rank]
            return hidden_states[offset : offset + own], residual

        if replicated:
            hidden_states = all_reduce(hidden_states, self.mapping.moe.tp_ep_group)
            return hidden_states, residual
        hidden_states = token_reduce_scatter(
            hidden_states,
            group=self.mapping.moe.tp_ep_group,
            scattered_num_tokens=self.moe_tp_ep_group_scattered_num_tokens(ctx),
        )
        return hidden_states, residual

    def needs_final_all_gather(self) -> bool:
        """Whether the model output must gather the final layer's rows
        (replicated-row layouts whose attention legs reduce-scatter; a
        query-sharded model never scatters, and the logits processor gathers
        only the sampled rows of its shard, see :func:`gather_sampled_rows`)."""
        return (
            not self.query_sharded
            and self.mapping.has_attn_tp
            and not self.use_all_reduce(self.is_moe)
        )

    def gather_final_residual(self, residual: torch.Tensor, ctx: ForwardContext):
        """All-gather the final norm's scattered residual for aux hidden capture."""
        if not self.needs_final_all_gather():
            return residual
        return self.gather_scattered_rows(residual, ctx)

    def post_final_norm_comm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        if not self.needs_final_all_gather():
            return hidden_states, residual
        hidden_states = token_all_gather(
            hidden_states,
            group=self.mapping.attn.tp_group,
            scattered_num_tokens=self.attn_tp_group_scattered_num_tokens(ctx),
        )
        return hidden_states, residual

    # ---- Fused allreduce+norm ----

    def use_all_reduce_norm_fusion(self, is_moe: bool) -> bool:
        """Whether the ``is_moe`` layout's all-reduce may fuse with the next norm."""
        from tokenspeed.runtime.utils.env import global_server_args_dict

        # A query-sharded model's rows are never replicated at the
        # all-reduce boundary, so the fused all-reduce + norm has no place.
        return (
            not self.query_sharded
            and self.use_all_reduce(is_moe)
            and self.mapping.has_attn_tp
            and global_server_args_dict.get("enable_allreduce_fusion", False)
        )

    def should_use_prefill_two_shot(
        self, num_tokens: int, ctx: ForwardContext | None
    ) -> bool:
        return (
            self.prefill_all_reduce is not None
            and IRIS_PREFILL_TWO_SHOT_MIN_ROWS
            <= num_tokens
            <= self.prefill_all_reduce_max_rows
            and ctx is not None
            and ctx.forward_mode == ForwardMode.EXTEND
            and not quantized_allreduce_selected(num_tokens)
            and not is_breakable_capture_active()
            and not torch.cuda.is_current_stream_capturing()
        )

    def reduce_prefill(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.prefill_all_reduce is not None
        return self.prefill_all_reduce(hidden_states)

    def should_fuse(self, num_tokens: int, *, ctx: ForwardContext | None) -> bool:
        """Whether this layer's all-reduces run at the following norm.

        They fuse after attention, after the MLP (``post_mlp_fused`` then leaves
        the reduction to the next layer's input norm) and at the final norm.

        The trainer-order switches veto it at the point that relies on the
        veto, not only in ``resolve_numerics``: the unfused boundary norm needs
        the bf16 ``hidden + residual`` materialized first, and the slot-order
        MoE combine returns complete rows a fused all-reduce would sum
        ``tp_size`` times. Past the fusion limit, a prepared prefill two-shot
        or selected communication quantization can still defer the reduction.
        """
        return self._should_fuse(num_tokens, is_moe=self.is_moe, ctx=ctx)

    def should_fuse_input(self, num_tokens: int, *, ctx: ForwardContext | None) -> bool:
        """Whether the input norm completes the producer's pending all-reduce.

        The producer decided by its own layout: the previous layer in
        ``post_mlp_fused``, so a layer whose MLP layout differs (a MoE layer
        after a dense one) follows the previous layer's, not its own. The
        first layer's producer is the embedding, which asks this predicate.
        """
        producer_is_moe = self.prev_is_moe if self.layer_id > 0 else self.is_moe
        return self._should_fuse(num_tokens, is_moe=producer_is_moe, ctx=ctx)

    def _should_fuse(
        self, num_tokens: int, *, is_moe: bool, ctx: ForwardContext | None
    ) -> bool:
        from tokenspeed.runtime.utils.env import global_server_args_dict

        if self.layer_boundary_norm == "unfused" or self.moe_combine_order == "slot":
            return False
        return (
            self.use_all_reduce_norm_fusion(is_moe)
            and num_tokens > 0
            and (
                num_tokens <= global_server_args_dict["comm_fusion_max_num_tokens"]
                or quantized_allreduce_selected(num_tokens)
                or self.should_use_prefill_two_shot(num_tokens, ctx)
            )
        )

    def _fused_add_norm(
        self,
        norm: torch.nn.Module,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        *,
        fuse_all_reduce: bool,
        ctx: ForwardContext | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add the residual and normalize in one kernel (the fp32 sum feeds
        the norm), fused with the pending all-reduce when ``fuse_all_reduce``."""
        if (
            fuse_all_reduce
            and residual is not None
            and self.should_use_prefill_two_shot(hidden_states.shape[0], ctx)
        ):
            hidden_states, residual = norm(self.reduce_prefill(hidden_states), residual)
        elif fuse_all_reduce:
            hidden_states, residual, *_ = norm.forward_with_allreduce_fusion(
                self.mapping.attn.tp_rank,
                self.mapping.attn.tp_group,
                hidden_states,
                residual,
            )
        else:
            hidden_states, residual = norm(hidden_states, residual)
        return hidden_states, residual

    @staticmethod
    def _unfused_add_norm(
        norm: torch.nn.Module,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The trainer's layer boundary: the bf16 sum is materialized and is
        both the new residual and the norm's input."""
        hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = norm(hidden_states)
        return hidden_states, residual

    def _deferred_combine_reduce_norm(
        self,
        norm: torch.nn.Module,
        deferred: DeferredMoECombine,
        residual: torch.Tensor,
        *,
        fuse_all_reduce: bool,
        ctx: ForwardContext | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The fused all-reduce + residual add + norm of a MoE output whose
        finalize was deferred to it (``DeepseekV3DecoderLayer.defers_moe_combine``,
        which defers only where this fusion runs). One kernel finalizes,
        reduces and normalizes where it serves the group; otherwise the
        finalize runs first and the add + norm follow as for a combined
        output at this boundary (``fuse_all_reduce``, the caller's predicate)."""
        if fuse_all_reduce and self.should_use_prefill_two_shot(
            deferred.num_tokens, ctx
        ):
            return norm(self.reduce_prefill(deferred.finalize()), residual)
        fused = norm.forward_with_moe_combine_allreduce_fusion(
            self.mapping.attn.tp_rank,
            self.mapping.attn.tp_group,
            deferred.route_outputs,
            deferred.route_weights,
            deferred.shared_outputs,
            residual,
        )
        if fused is not None:
            return fused
        return self._fused_add_norm(
            norm,
            deferred.finalize(),
            residual,
            fuse_all_reduce=fuse_all_reduce,
            ctx=None,
        )

    def input_reduce_norm(
        self,
        hidden_states: torch.Tensor | DeferredMoECombine,
        residual: torch.Tensor | None,
        *,
        ctx: ForwardContext | None,
    ):
        """The norm that opens a physical layer, consuming the previous
        layer's output (``--layer-boundary-norm``)."""
        if isinstance(hidden_states, DeferredMoECombine):
            return self._deferred_combine_reduce_norm(
                self.input_layernorm,
                hidden_states,
                residual,
                fuse_all_reduce=self.should_fuse_input(
                    hidden_states.num_tokens, ctx=ctx
                ),
                ctx=ctx,
            )
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif self.layer_boundary_norm == "unfused":
            hidden_states, residual = self._unfused_add_norm(
                self.input_layernorm, hidden_states, residual
            )
        else:
            hidden_states, residual = self._fused_add_norm(
                self.input_layernorm,
                hidden_states,
                residual,
                fuse_all_reduce=self.should_fuse_input(hidden_states.shape[0], ctx=ctx),
                ctx=ctx,
            )
        return hidden_states, residual

    def input_reduce_norm_group_fp8(
        self,
        hidden_states: torch.Tensor | DeferredMoECombine,
        residual: torch.Tensor | None,
        *,
        ctx: ForwardContext | None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """``input_reduce_norm`` for a layer whose first projection takes rows
        its producer quantized (``takes_group_fp8_rows``): a fused all-reduce
        + norm also returns the normalized rows as E4M3 codes and FP32
        per-128-column scales.

        A prefill two-shot uses the same group quantizer after RMSNorm.
        Returns ``(hidden_states, residual, (codes, scales))``. When the pair
        is None, the projection quantizes the BF16 rows.
        """
        norm = self.input_layernorm
        rows = (
            hidden_states.num_tokens
            if isinstance(hidden_states, DeferredMoECombine)
            else hidden_states.shape[0]
        )
        if (
            residual is not None
            and self.should_use_prefill_two_shot(rows, ctx)
            and self.should_fuse_input(rows, ctx=ctx)
        ):
            from tokenspeed.runtime.layers.layernorm import quantize_norm_group_fp8

            if isinstance(hidden_states, DeferredMoECombine):
                hidden_states = hidden_states.finalize()
            hidden_states, residual = norm(self.reduce_prefill(hidden_states), residual)
            return hidden_states, residual, quantize_norm_group_fp8(hidden_states)
        if isinstance(hidden_states, DeferredMoECombine):
            fused = norm.forward_with_moe_combine_allreduce_fusion_group_fp8(
                self.mapping.attn.tp_rank,
                self.mapping.attn.tp_group,
                hidden_states.route_outputs,
                hidden_states.route_weights,
                hidden_states.shared_outputs,
                residual,
            )
            if fused is not None:
                return fused
            hidden_states = hidden_states.finalize()
        elif residual is None or self.layer_boundary_norm == "unfused":
            return (*self.input_reduce_norm(hidden_states, residual, ctx=ctx), None)
        # Like input_reduce_norm: the producer's layout decided whether its
        # all-reduce is still pending here.
        if self.should_fuse_input(hidden_states.shape[0], ctx=ctx):
            return norm.forward_with_allreduce_fusion_group_fp8(
                self.mapping.attn.tp_rank,
                self.mapping.attn.tp_group,
                hidden_states,
                residual,
                group_size=128,
            )
        hidden_states, residual = norm(hidden_states, residual)
        return hidden_states, residual, None

    def intra_layer_add_norm(self, hidden_states: torch.Tensor, residual: torch.Tensor):
        """An add+norm inside a physical layer on ``input_layernorm`` (LongCat's
        second attention branch). Not a layer boundary, so it keeps the fused
        form under every ``--layer-boundary-norm``, as the trainer does."""
        return self._fused_add_norm(
            self.input_layernorm,
            hidden_states,
            residual,
            fuse_all_reduce=self.should_fuse(hidden_states.shape[0], ctx=None),
            ctx=None,
        )

    def post_attn_reduce_norm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        if self.should_fuse(hidden_states.shape[0], ctx=ctx):
            # An RSAG -> AR switch: post_attn_comm would gather the residual too.
            residual = self.gather_residual(residual, ctx)
            hidden_states, residual = self._fused_add_norm(
                self.post_attn_layernorm,
                hidden_states,
                residual,
                fuse_all_reduce=True,
                ctx=ctx,
            )
        else:
            hidden_states, residual = self.post_attn_comm(hidden_states, residual, ctx)
            hidden_states, residual = self.post_attn_layernorm(hidden_states, residual)
        return hidden_states, residual

    def post_attn_reduce_norm_group32_fp8(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """``post_attn_reduce_norm`` for an MLP whose gate/up projection takes
        rows its producer quantized (``takes_group32_fp8_rows``): also returns
        the normalized rows as E4M3 codes and UE8M0 per-32-column scales. The
        pair is None, for the projection to quantize the BF16 rows, unless the
        fused all-reduce + norm runs."""
        rows = hidden_states.shape[0]
        if not self.should_fuse(rows, ctx=ctx) or self.should_use_prefill_two_shot(
            rows, ctx
        ):
            return (*self.post_attn_reduce_norm(hidden_states, residual, ctx), None)
        return self.post_attn_layernorm.forward_with_allreduce_fusion_group_fp8(
            self.mapping.attn.tp_rank,
            self.mapping.attn.tp_group,
            hidden_states,
            self.gather_residual(residual, ctx),
            group_size=32,
        )

    def post_mlp_fused(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, ctx: ForwardContext
    ):
        if not self.should_fuse(hidden_states.shape[0], ctx=ctx):
            hidden_states, residual = self.post_mlp_comm(hidden_states, residual, ctx)
        return hidden_states, residual

    def reduce_output(
        self,
        hidden_states: torch.Tensor | DeferredMoECombine,
        residual: torch.Tensor,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Finish the reduction that a layer left to the next norm, for a
        consumer that adds the residual before that norm."""
        if isinstance(hidden_states, DeferredMoECombine):
            hidden_states = hidden_states.finalize()
        rows = hidden_states.shape[0]
        if self.should_fuse(rows, ctx=ctx):
            if self.should_use_prefill_two_shot(rows, ctx):
                hidden_states = self.reduce_prefill(hidden_states)
            else:
                hidden_states, residual = self.post_mlp_comm(
                    hidden_states, residual, ctx
                )
        return hidden_states, residual

    def final_norm(
        self,
        hidden_states: torch.Tensor | DeferredMoECombine,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
        norm: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The model's final norm, consuming the last layer's output. Without
        a ``residual``, the rows are complete, as in ``input_reduce_norm``."""
        if ctx.forward_mode.is_idle():
            return hidden_states, None
        if residual is None:
            return norm(hidden_states), hidden_states
        if isinstance(hidden_states, DeferredMoECombine):
            return self._deferred_combine_reduce_norm(
                norm,
                hidden_states,
                residual,
                fuse_all_reduce=self.should_fuse(hidden_states.num_tokens, ctx=ctx),
                ctx=ctx,
            )

        if self.layer_boundary_norm == "unfused":
            hidden_states, residual_out = self._unfused_add_norm(
                norm, hidden_states, residual
            )
            hidden_states, _ = self.post_final_norm_comm(hidden_states, residual, ctx)
        elif self.should_fuse(hidden_states.shape[0], ctx=ctx):
            hidden_states, residual_out = self._fused_add_norm(
                norm,
                hidden_states,
                residual,
                fuse_all_reduce=True,
                ctx=ctx,
            )
        else:
            hidden_states, residual_out = norm(hidden_states, residual)
            hidden_states, _ = self.post_final_norm_comm(hidden_states, residual, ctx)

        return hidden_states, residual_out
