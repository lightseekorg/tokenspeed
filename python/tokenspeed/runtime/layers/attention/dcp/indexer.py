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

"""Distributed sparse selection over sharded Index-K storage."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.attention.dsa import (
    DSAIndexCandidatePages,
    DSAIndexCandidatePlan,
    dsa_index_candidates,
    dsa_index_candidates_accepts_pages,
    dsa_merge_candidates,
    dsa_select_owned_candidates,
    dsa_select_owned_candidates_supported,
    dsa_select_owned_topm,
    dsa_select_owned_topm_supported,
    dsa_send_owned_topm,
    plan_dsa_decode_index_candidates,
    plan_dsa_index_candidates,
)
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    candidate_record_views,
    new_candidate_records,
    pack_index_candidates,
)

# Cache-placement ops are portable Triton with no registry entry to dispatch through.
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (
    virtual_pages_to_local_table,
)
from tokenspeed_kernel.ops.tuning import is_warming_up

from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_exchange_input,
    all_gather,
    all_gather_single,
    all_to_all_single,
    gather_owned_topk,
    lends_exchange_input,
    owned_scores,
    prepare_score_gather,
    score_gather_takes_rider,
    supports_gather_owned_topk,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
from tokenspeed.runtime.utils.cuda_stream import StreamFork

# Some leaves offset logits rows in int32: a tile's padded logits stay < 2**31.
_MAX_TILE_LOGITS = 1 << 31
# DeepGEMM rows align to both 384-token splits and 1024-byte stores.
_LOGITS_ROW_ALIGNMENT_BYTES = 3072
# Rows from which _select_owned_topm's smaller gather pays for its extra pass (measured).
OWNED_TOPM_MIN_ROWS = 256


def _tile_rows(
    rows: int,
    columns: int,
    page_size: int,
    max_logits_bytes: int | None,
    *,
    logits_dtype: torch.dtype,
    query_group_size: int | None = None,
) -> int:
    """Query rows per candidate tile: the logits budget, else every row,
    never more than 32-bit logits offsets allow."""
    width = columns * page_size
    element_bytes = logits_dtype.itemsize
    alignment = _LOGITS_ROW_ALIGNMENT_BYTES // element_bytes
    padded_width = (width + alignment - 1) // alignment * alignment
    limit = max(1, _MAX_TILE_LOGITS // padded_width)
    if max_logits_bytes is not None and max_logits_bytes > 0:
        limit = min(limit, max(1, max_logits_bytes // (width * element_bytes)))
    # Cutting a verify window makes every row in the tile a separate request.
    # Preserve complete windows whenever one fits in the tile.
    if query_group_size is not None and 1 < query_group_size <= limit < rows:
        limit -= limit % query_group_size
    return min(rows, limit)


# Budget for the widest records (FP32). BF16 uses two fewer bytes per score.
_EXCHANGE_BYTES_PER_CANDIDATE = 12
# Row-owner: 8-byte records sent and received, FP32 score, int32 selection, any degree.
_ROW_OWNER_EXCHANGE_BYTES_PER_CANDIDATE = 24


def _exchange_rows(
    rows: int,
    tile_rows: int,
    degree: int,
    topk: int,
    max_logits_bytes: int | None,
    *,
    row_owner: bool = False,
) -> int:
    """Query rows per candidate exchange: whole tiles whose exchange buffers
    fit the logits budget, at least one tile; every row without a budget.

    An exchange that merges every row on every rank holds ``degree * topk *
    12`` bytes per row, a ``row_owner`` exchange ``topk * 24``.
    """
    if max_logits_bytes is None or max_logits_bytes <= 0:
        return rows
    if row_owner:
        row_bytes = topk * _ROW_OWNER_EXCHANGE_BYTES_PER_CANDIDATE
    else:
        row_bytes = degree * topk * _EXCHANGE_BYTES_PER_CANDIDATE
    fitting = max_logits_bytes // row_bytes
    return max(1, fitting // tile_rows) * tile_rows


def _owned_tile_rows(
    rows: int,
    columns: int,
    full_tile_rows: int,
    page_size: int,
    degree: int,
    topk: int,
    max_logits_bytes: int | None,
    *,
    row_owner: bool,
    logits_dtype: torch.dtype,
) -> int:
    """Query rows per candidate tile over pages planned ``columns`` wide.

    Narrower logits fit more rows per tile, but an exchange joins whole
    tiles, so a tile is also held to the rows one exchange of the same kind
    (``row_owner`` or not, see :func:`_exchange_rows`) fits, or to the
    table-width tile where that is larger: no exchange grows past the
    table-width plan's."""
    tile_rows = _tile_rows(
        rows, columns, page_size, max_logits_bytes, logits_dtype=logits_dtype
    )
    exchange_rows = _exchange_rows(
        rows, 1, degree, topk, max_logits_bytes, row_owner=row_owner
    )
    return min(tile_rows, max(full_tile_rows, exchange_rows))


def _exchanges_packed_records(offsets: torch.Tensor, scores: torch.Tensor) -> bool:
    return (
        offsets.is_cuda
        and offsets.dtype == torch.int32
        and scores.dtype in (torch.float32, torch.bfloat16)
    )


def merge_index_candidates(
    offsets: torch.Tensor,
    scores: torch.Tensor,
    *,
    topk: int,
    group: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge disjoint local candidates with one global Top-K selection.

    Communicates only K candidate positions and scores per query and rank.
    Int32 positions and BF16 or FP32 scores share one bit-preserving all-gather.
    Returns global logical positions and valid counts, identical on every rank.
    Positive infinity marks mandatory candidates; negative infinity is padding.
    Equal-score candidates have no prescribed logical-position order.
    """
    if offsets.shape != scores.shape or offsets.ndim != 2 or topk <= 0:
        raise ValueError("Candidate offsets/scores must be matching matrices")
    if _exchanges_packed_records(offsets, scores):
        packed = pack_index_candidates(offsets, scores)
        if len(group) > 1:
            if lends_exchange_input(packed.nbytes, group):
                # A pull exchange gathers only the storage it lends, in one
                # hop; the copy in costs less than the generic gather.
                send = acquire_exchange_input(packed.nbytes, packed, group)
                send = send.view(packed.dtype).view(packed.shape)
                send.copy_(packed)
                packed = send
            records = torch.empty(
                (len(group), *packed.shape), dtype=packed.dtype, device=packed.device
            )
            all_gather_single(records.flatten(), packed.flatten(), group)
        else:
            records = packed.unsqueeze(0)
        return dsa_merge_candidates(records, topk=topk, solution=None)
    if len(group) > 1:
        if offsets.dtype == torch.int32 and scores.dtype == torch.float32:
            # Numeric conversion would lose large positions or score bits.
            # Stack also packs strided producer views into contiguous records.
            packed = torch.stack((offsets, scores.view(torch.int32)), dim=-1)
            gathered = all_gather(packed.flatten(1), group, dim=-1)
            candidates = gathered.reshape(
                offsets.shape[0], offsets.shape[1] * len(group), packed.shape[-1]
            )
            offsets, score_bits = candidates.unbind(dim=-1)
            scores = score_bits.view(torch.float32)
        else:
            # Keep the existing input domain for callers using other dtypes.
            offsets = all_gather(offsets.contiguous(), group, dim=-1)
            scores = all_gather(scores.contiguous(), group, dim=-1)
    valid = (offsets >= 0) & ~torch.isnan(scores) & (scores > -float("inf"))
    scores = torch.where(valid, scores, -float("inf"))
    selected_scores, order = torch.topk(scores, topk, dim=-1)
    result = offsets.gather(1, order)
    valid = selected_scores > -float("inf")
    result = torch.where(valid, result, -1)
    return result, valid.sum(dim=-1, dtype=torch.int32)


def warmup_index_candidate_merge(
    offsets: torch.Tensor, scores: torch.Tensor, *, topk: int, degree: int
) -> None:
    """Run :func:`merge_index_candidates`' merge of packed records, without
    the gather, on ``degree`` copies of one rank's candidates laid out as the
    gather lands them: its kernels compile for this group and score dtype."""
    packed = pack_index_candidates(offsets, scores)
    records = packed.unsqueeze(0).expand(degree, *packed.shape).contiguous()
    dsa_merge_candidates(records, topk=topk, solution=None)


def merge_index_candidates_row_owner(
    records: torch.Tensor,
    rows: int,
    *,
    topk: int,
    group: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge disjoint local candidates like :func:`merge_index_candidates`,
    each query row on one rank of ``group`` instead of on every rank.

    Rank ``d`` owns the ``d``-th equal slice of the rows. One all-to-all sends
    every slice's candidates to its owner, the owner merges its rows over
    every rank's candidates with the kernel the all-gather path uses, and two
    all-gathers (positions, then counts) return every row's selection to
    every rank. A row's merge reads the same rank-major candidates as on the
    all-gather path, so the selection is the same. Every rank must call with
    the same ``rows`` and record shape.

    Args:
        records: This rank's contiguous packed candidates
            (:func:`pack_index_candidates`): ``rows`` query rows, then
            padding rows of invalid candidates (-1, -inf) up to the next
            multiple of the group's size.
        rows: Query rows before the padding.
        topk: Candidates selected per row.
        group: The KVP group's ranks.

    Returns:
        Global logical positions ``[rows, topk]`` (padding -1) and valid
        counts ``[rows]``, int32 views of buffers with ``padded_rows`` rows,
        identical on every rank.
    """
    degree = len(group)
    packed = (
        records.dtype == torch.int32 and records.ndim == 3 and records.shape[2] == 2
    ) or (records.dtype == torch.uint8 and records.ndim == 2)
    if (
        not packed
        or not records.is_contiguous()
        or topk <= 0
        or records.shape[0] % degree
        or not records.shape[0] - degree < rows <= records.shape[0]
    ):
        raise ValueError(
            "Row-owner candidates must be contiguous packed rows padded "
            "to the next multiple of the group size"
        )
    padded = records.shape[0]
    received = torch.empty(
        (degree, padded // degree, *records.shape[1:]),
        dtype=records.dtype,
        device=records.device,
    )
    # Equal splits: rank d gets slice d, laid out source-rank-major as the merge reads.
    all_to_all_single(received.flatten(), records.flatten(), group)
    positions, counts = dsa_merge_candidates(received, topk=topk, solution=None)
    all_positions = positions.new_empty((padded, topk))
    all_counts = counts.new_empty((padded,))
    all_gather_single(all_positions, positions, group)
    all_gather_single(all_counts, counts, group)
    return all_positions[:rows], all_counts[:rows]


@dataclass(frozen=True)
class DCPIndexMetadata:
    """Layer-invariant inputs of :func:`select_dsa_topk` for one forward's rows.

    Every layer scores the same query rows against the same local table.
    Decode plans share tile views of the compact pages. Prefill stores
    compact pages only when the owned width is known and fits the budget.
    All tensors have fixed shapes, so a captured build
    refreshes them from the live page table and lengths on replay.

    ``columns`` is the owned width the rows are tiled by: ``pages``, when
    planned, are that wide, and otherwise every tile plans its own pages at
    it. ``None`` tiles by the table's width (decode's static width, or a leaf
    that compacts the whole table per call).

    Decode fixes ``tile_rows`` at preparation. Each entry in ``candidate_plans``
    serves the corresponding slice of the compact pages for every layer.
    The logits budget also bounds how many tiles one exchange can join.

    ``index_k_format`` names the plane's format for the candidate leaf where
    its dtype does not (``"mxfp4"``); ``None`` reads it off the dtype.
    """

    page_table: torch.Tensor
    local_page_table: torch.Tensor
    query_requests: torch.Tensor
    causal_lens: torch.Tensor
    pages: DSAIndexCandidatePages | None
    placement: CachePlacement
    logits_dtype: torch.dtype
    columns: int | None = None
    index_k_format: str | None = None
    tile_rows: int | None = None
    candidate_plans: tuple[DSAIndexCandidatePlan, ...] = ()
    max_logits_bytes: int | None = None


# Above this, plan pages per tile: forward-wide pages stay live across MoE peaks.
_MAX_FORWARD_PAGES_BYTES = 256 << 20
_PAGES_BYTES_PER_COLUMN = 8


def _local_index_table(
    page_table: torch.Tensor, placement: CachePlacement, page_size: int
) -> torch.Tensor:
    if placement.block_granularity % page_size:
        raise ValueError("a KVP index table needs whole pages per cache block")
    return virtual_pages_to_local_table(
        page_table,
        pages_per_block=placement.block_granularity // page_size,
        virtual_block_count=placement.virtual_block_count,
        degree=len(placement.group),
        rank=placement.rank,
    )


def _owned_columns(
    columns: int | None,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_table: torch.Tensor,
    page_size: int,
    index_k_format: str | None,
    logits_dtype: torch.dtype,
) -> int | None:
    """The owned width to tile by, or ``None`` for the table's width.

    A row never owns more pages than the table has columns, so a wider bound
    is clamped to the table. A leaf that does not score planned pages sizes
    its logits by the whole table, so it keeps the table's width.
    """
    if columns is None or not dsa_index_candidates_accepts_pages(
        q,
        weights,
        index_k_cache,
        page_size=page_size,
        index_k_format=index_k_format,
        logits_dtype=logits_dtype,
    ):
        return None
    if columns <= 0:
        raise ValueError(f"owned index columns must be positive, got {columns}")
    return min(columns, local_table.shape[1])


def build_dcp_index_metadata(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    query_group_size: int | None,
    logits_dtype: torch.dtype,
    placement: CachePlacement,
    page_size: int,
    topk: int | None = None,
    max_logits_bytes: int | None = None,
    columns: int | None = None,
    index_k_format: str | None = None,
) -> DCPIndexMetadata:
    """Prepare the local page table and query rows for KVP selection.

    Decode supplies ``topk`` and ``query_group_size``. Each tile gets a scorer
    and any required schedule after page compaction. ``max_logits_bytes``
    bounds the tiles and exchanges, including the last partial tile.

    Prefill passes ``query_group_size=None``. When the per-rank page bound
    (``columns``) is known, compact once up to ``_MAX_FORWARD_PAGES_BYTES``.
    Otherwise each tile compacts its own pages. The logits budget can vary
    by layer, so prefill supplies it at selection.
    """
    local_table = _local_index_table(page_table, placement, page_size)
    query_requests = query_requests.contiguous()
    causal_lens = causal_lens.to(torch.int32).contiguous()
    columns = _owned_columns(
        columns,
        q,
        weights,
        index_k_cache,
        local_table,
        page_size,
        index_k_format,
        logits_dtype,
    )
    pages = None
    tile_rows = None
    candidate_plans = ()
    if query_group_size is not None and columns is None and q.shape[0]:
        if topk is None:
            raise ValueError("KVP decode planning requires topk")
        if query_requests.shape != (q.shape[0],):
            raise ValueError("KVP decode requests must match query rows")
        decode_pages = DSAIndexCandidatePages.for_decode(
            local_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            query_group_size=query_group_size,
        )
        rows = q.shape[0]
        tile_rows = _tile_rows(
            rows,
            local_table.shape[1],
            page_size,
            max_logits_bytes,
            logits_dtype=logits_dtype,
            query_group_size=query_group_size,
        )
        plans = []
        for start in range(0, rows, tile_rows):
            end = min(start + tile_rows, rows)
            plans.append(
                plan_dsa_decode_index_candidates(
                    q[start:end],
                    weights[start:end],
                    index_k_cache,
                    decode_pages.rows(start, end),
                    page_size=page_size,
                    topk=topk,
                    logits_dtype=logits_dtype,
                    index_k_format=index_k_format,
                )
            )
        candidate_plans = tuple(plans)
        # Warm before row count, tiling or a missing query rider rules out
        # multicast for this particular dummy forward.
        if is_warming_up() and len(placement.group) > 1:
            selection = get_global_backend().multicast_selection(placement.group)
            if selection is not None:
                for plan in candidate_plans:
                    selection.warmup(plan)
    elif (
        columns is not None
        and q.shape[0] * columns * _PAGES_BYTES_PER_COLUMN <= _MAX_FORWARD_PAGES_BYTES
    ):
        pages = plan_dsa_index_candidates(
            q,
            weights,
            index_k_cache,
            local_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            query_group_size=query_group_size,
            columns=columns,
            index_k_format=index_k_format,
            logits_dtype=logits_dtype,
        )
    return DCPIndexMetadata(
        page_table,
        local_table,
        query_requests,
        causal_lens,
        pages,
        placement,
        logits_dtype,
        columns=columns,
        index_k_format=index_k_format,
        tile_rows=tile_rows,
        candidate_plans=candidate_plans,
        max_logits_bytes=max_logits_bytes,
    )


def select_dsa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    max_logits_bytes: int | None,
    row_owner: bool,
    q_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return global logical top-k positions and counts for the prepared rows.

    Decode reuses the tile and exchange budget from build_dcp_index_metadata.
    Prefill tiles by the layer's max_logits_bytes. None or zero permits one
    tile up to the 32-bit logits offset limit. Exchanges combine whole tiles
    within the same budget, with at least one tile per exchange.

    With row_owner, one rank merges each row and shares the result. Otherwise
    every rank merges all rows. Query scales follow the rows of q and weights.
    """
    if metadata.query_requests.shape != (q.shape[0],):
        raise ValueError("DCP index metadata was built for other rows")
    if not q.shape[0]:
        return q.new_empty((0, topk), dtype=torch.int32), q.new_empty(
            (0,), dtype=torch.int32
        )
    placement = metadata.placement
    logits_dtype = metadata.logits_dtype
    rows, table_columns = q.shape[0], metadata.local_page_table.shape[1]
    degree = len(placement.group)
    # One rank merges its rows alone either way.
    row_owner = row_owner and degree > 1
    if metadata.tile_rows is not None:
        if max_logits_bytes is not None and max_logits_bytes != (
            metadata.max_logits_bytes or 0
        ):
            raise ValueError("Decode logits budget differs from the prepared metadata")
        max_logits_bytes = metadata.max_logits_bytes
        tile_rows = metadata.tile_rows
    else:
        tile_rows = _tile_rows(
            rows,
            table_columns,
            page_size,
            max_logits_bytes,
            logits_dtype=logits_dtype,
        )
    if metadata.columns is not None:
        tile_rows = _owned_tile_rows(
            rows,
            metadata.columns,
            tile_rows,
            page_size,
            degree,
            topk,
            max_logits_bytes,
            row_owner=row_owner,
            logits_dtype=logits_dtype,
        )
    exchange_rows = _exchange_rows(
        rows,
        tile_rows,
        degree,
        topk,
        max_logits_bytes,
        row_owner=row_owner,
    )

    def score_tile(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _score_rows(
            q,
            weights,
            index_k_cache,
            metadata,
            start,
            end,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            q_scales=q_scales,
        )

    def exchange(first: int, last: int) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, scores = _join_tiles(
            score_tile, first, last, tile_rows, pad_to=degree if row_owner else 1
        )
        if not row_owner:
            return merge_index_candidates(
                offsets,
                scores,
                topk=topk,
                group=placement.group,
            )
        if not _exchanges_packed_records(offsets, scores):
            raise ValueError(
                "The row-owner candidate merge exchanges CUDA int32 positions "
                "and BF16 or FP32 scores"
            )
        return merge_index_candidates_row_owner(
            pack_index_candidates(offsets, scores),
            last - first,
            topk=topk,
            group=placement.group,
        )

    if exchange_rows >= rows:
        return exchange(0, rows)
    indices = lengths = None
    for first in range(0, rows, exchange_rows):
        last = min(rows, first + exchange_rows)
        part, part_lengths = exchange(first, last)
        if indices is None:
            indices = part.new_empty((rows, *part.shape[1:]))
            lengths = part_lengths.new_empty((rows,))
        indices[first:last].copy_(part)
        lengths[first:last].copy_(part_lengths)
    return indices, lengths


def _tile_inputs(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    start: int,
    end: int,
    *,
    page_size: int,
    forced: bool,
) -> tuple[DSAIndexCandidatePages | None, DSAIndexCandidatePlan | None]:
    """Return either compact pages for general scoring or a bound decode plan."""
    if metadata.tile_rows is not None:
        tile = metadata.tile_rows
        if start % tile or end != min(start + tile, metadata.query_requests.numel()):
            raise ValueError("Candidate rows do not match the prepared decode tile")
        plan = metadata.candidate_plans[start // tile]
        # Forced windows use the general scorer on the same compact pages.
        return (plan.pages, None) if forced else (None, plan)
    if metadata.pages is not None:
        return metadata.pages.rows(start, end), None

    if metadata.columns is None:
        return None, None
    # Plan this tile's pages, or the leaf would size its logits by the whole table.
    pages = plan_dsa_index_candidates(
        q,
        weights,
        index_k_cache,
        metadata.local_page_table,
        metadata.query_requests[start:end],
        metadata.causal_lens[start:end],
        page_size=page_size,
        query_group_size=None,
        columns=metadata.columns,
        index_k_format=metadata.index_k_format,
        logits_dtype=metadata.logits_dtype,
    )
    if pages is None:
        raise RuntimeError(
            "owned-width index tiles need a candidate leaf that scores planned pages"
        )
    return pages, None


def _score_rows(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    start: int,
    end: int,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    q_scales: torch.Tensor | None,
    scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score local candidates before either kind of cross-rank exchange."""
    q = q[start:end]
    weights = weights[start:end]
    q_scales = None if q_scales is None else q_scales[start:end]
    pages, plan = _tile_inputs(
        q,
        weights,
        index_k_cache,
        metadata,
        start,
        end,
        page_size=page_size,
        forced=bool(initial_tokens or local_tokens),
    )
    return dsa_index_candidates(
        q,
        weights,
        index_k_cache,
        metadata.local_page_table,
        metadata.query_requests[start:end],
        metadata.causal_lens[start:end],
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        solution=None,
        pages=pages,
        plan=plan,
        scores_out=scores_out,
        q_scales=q_scales,
        index_k_format=metadata.index_k_format,
        logits_dtype=metadata.logits_dtype,
    )


def _score_owned_rows(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    q_scales: torch.Tensor | None,
    scores_out: torch.Tensor,
) -> torch.Tensor:
    """Local candidates of every row for the owned selections: each prepared
    tile scores its rows into their rows of ``scores_out``; returns the
    candidates' int32 ``[rows, topk]`` positions."""
    rows = q.shape[0]
    tile = metadata.tile_rows or rows

    def score(start: int, end: int) -> torch.Tensor:
        return _score_rows(
            q,
            weights,
            index_k_cache,
            metadata,
            start,
            end,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            q_scales=q_scales,
            scores_out=scores_out[start:end],
        )[0]

    if tile >= rows:
        return score(0, rows)
    return torch.cat(
        [score(start, min(rows, start + tile)) for start in range(0, rows, tile)]
    )


def owned_dsa_topk_fits(
    rows: int,
    metadata: DCPIndexMetadata,
    *,
    page_size: int,
    topk: int,
    rider_bytes: int,
) -> bool:
    """Whether :func:`select_owned_dsa_topk`, gathering ``rider_bytes`` per
    rank with the scores, serves ``metadata``'s rows: over a decode plan's
    tiles, or else in one tile. Host values only, the same on every rank."""
    if metadata.tile_rows is None:
        columns = metadata.columns or metadata.local_page_table.shape[1]
        tile_rows = _tile_rows(
            rows, columns, page_size, None, logits_dtype=metadata.logits_dtype
        )
        if tile_rows < rows:
            return False
    return dsa_select_owned_candidates_supported(
        ranks=len(metadata.placement.group),
        rows=rows,
        topk=topk,
        rank_stride=rows * topk + rider_bytes // metadata.logits_dtype.itemsize,
        score_dtype=metadata.logits_dtype,
    )


def _owned_topm_sent(topk: int, ranks: int) -> int:
    """Best scores of its ``topk`` candidates a rank gathers per row on the
    owned top-m path: twice its even share of the top-k, so the ranks' best
    scores outnumber the top-k and a rank is read in full only past that."""
    return 2 * topk // ranks


def owned_topm_score_bytes(
    max_rows: int, *, topk: int, ranks: int, score_dtype: torch.dtype
) -> int:
    """Bytes of candidate scores one rank lends its peers (``owned_scores``)
    for owned top-k selections of up to ``max_rows`` rows over ``ranks``
    ranks, or 0 where none takes the owned top-m path. Host values only."""
    if max_rows < OWNED_TOPM_MIN_ROWS or not dsa_select_owned_topm_supported(
        ranks=ranks,
        topk=topk,
        sent=_owned_topm_sent(topk, ranks),
        score_dtype=score_dtype,
        solution=None,
    ):
        return 0
    return max_rows * topk * score_dtype.itemsize


def takes_owned_topm(
    rows: int, topk: int, group: tuple[int, ...], score_dtype: torch.dtype
) -> bool:
    """Whether :func:`select_owned_dsa_topk` gathers only each rank's best
    scores (:func:`_select_owned_topm`): from ``OWNED_TOPM_MIN_ROWS`` rows,
    where the group lends a region for its scores. Host values only, the same
    on every rank."""
    return (
        owned_topm_score_bytes(
            rows, topk=topk, ranks=len(group), score_dtype=score_dtype
        )
        > 0
        and owned_scores(rows * topk * score_dtype.itemsize, group) is not None
    )


def owned_dsa_topk_takes_rider(
    rows: int,
    *,
    topk: int,
    group: tuple[int, ...],
    score_dtype: torch.dtype,
    rider_bytes: int,
) -> bool:
    """Whether :func:`select_owned_dsa_topk` over ``rows`` rows should carry a
    rider of ``rider_bytes`` per row in its exchange, rather than the caller
    gathering the rider on its own beside the scoring. Host values only, the
    same on every rank."""
    if len(group) <= 1 or supports_gather_owned_topk(rows, topk, group, rider_bytes):
        return True
    sent = (
        _owned_topm_sent(topk, len(group))
        if takes_owned_topm(rows, topk, group, score_dtype)
        else topk
    )
    return score_gather_takes_rider(
        rows, sent * score_dtype.itemsize, rider_bytes, group
    )


def select_owned_dsa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    metadata: DCPIndexMetadata,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    rider: torch.Tensor | None,
    rider_fork: StreamFork | None,
    q_scales: torch.Tensor | None,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """This rank's share of :func:`select_dsa_topk`'s selection over
    ``metadata``'s rows, as local cache slots, for rows that
    :func:`owned_dsa_topk_fits`.

    Only the candidates' scores are gathered: every rank derives the same
    k-th score from all of them and keeps its own candidates through it, so
    positions never leave their rank. The same all-gather normally carries
    the ``rider`` bytes. Multicast gathers them separately alongside scoring.
    If the backend merges candidates itself (:func:`supports_gather_owned_topk`),
    its exchange carries the rider and only the scores near the k-th.

    Args:
        q: Index queries ``[rows, index_heads, head_dim]``, BF16, or FP8 E4M3
            with ``q_scales``; or uint8 E2M1 codes ``[rows, index_heads,
            head_dim / 2]`` with ``q_scales`` for an mxfp4 plane.
        weights: Per-head weights ``[rows, index_heads]``.
        index_k_cache: This rank's packed Index-K pages (uint8), in
            ``metadata``'s ``index_k_format``.
        metadata: :func:`build_dcp_index_metadata` for these rows; its
            placement names the KVP group and this rank.
        page_size: Tokens per cache page.
        topk: Candidates selected per row across the group.
        softmax_scale: Score scale, as in :func:`select_dsa_topk`.
        initial_tokens: Leading tokens of each row's window (global
            positions) always selected.
        local_tokens: Trailing tokens of each row's window always selected.
        rider: Contiguous uint8 ``[rows, width]`` of this rank, ``width`` a
            multiple of 4, or None.
        rider_fork: Open fork producing the rider, or None if already ordered.
            Multicast continues the query gather on this fork. Other paths
            join it before reading the rider.
        q_scales: FP32 ``[rows, index_heads]`` scales of FP8 queries, int32
            UE8M0 scale words of mxfp4 ones, or None.
        out: Preallocated int32 ``[rows, topk]`` local slots.
        lens_out: Preallocated int32 ``[rows]`` counts.

    Returns:
        ``out``: int32 ``[rows, topk]`` local slots, this rank's selected
        candidates first and ``-1`` after; ``lens_out``: int32 ``[rows]``
        counts, bit for bit what compacting :func:`select_dsa_topk`'s
        selection to this rank's owned slots gives; and every rank's rider
        rows ``[ranks, rows, width]`` (a view of the gathered buffer; None
        without a rider).
    """
    rows = q.shape[0]
    if metadata.query_requests.shape != (rows,):
        raise ValueError("DCP index metadata was built for other rows")
    if rider is not None and (
        rider.dtype != torch.uint8
        or rider.dim() != 2
        or rider.shape[0] != rows
        or rider.shape[1] % 4
        or not rider.is_contiguous()
    ):
        raise ValueError(
            "a rider is a contiguous uint8 [rows, width] matrix, width a "
            "multiple of 4"
        )
    group = metadata.placement.group
    rider_bytes = 0 if rider is None else rider.shape[1]
    if len(group) > 1 and supports_gather_owned_topk(rows, topk, group, rider_bytes):
        return _merge_owned_dsa_topk(
            q,
            weights,
            index_k_cache,
            metadata,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            rider=rider,
            rider_fork=rider_fork,
            q_scales=q_scales,
            out=out,
            lens_out=lens_out,
        )
    if len(group) > 1 and takes_owned_topm(rows, topk, group, metadata.logits_dtype):
        return _select_owned_topm(
            q,
            weights,
            index_k_cache,
            metadata,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            rider=rider,
            rider_fork=rider_fork,
            q_scales=q_scales,
            out=out,
            lens_out=lens_out,
        )
    score_dtype = metadata.logits_dtype
    if (
        rider_fork is not None
        and rider is not None
        and len(metadata.candidate_plans) == 1
        and not (initial_tokens or local_tokens)
    ):
        plan = metadata.candidate_plans[0]
        selection = get_global_backend().multicast_selection(group)
        if selection is not None and selection.supports(
            q,
            q_scales,
            plan,
            rider,
            page_size=page_size,
            topk=topk,
            logits_dtype=score_dtype,
            index_k_format=metadata.index_k_format,
        ):
            # Only the query uses the regular exchange. The score mailbox
            # has its own clock, so neither stream waits for the other here.
            with rider_fork.branch():
                gathered_rider = selection.gather_query(rider)
            selection.score_and_select(
                q,
                q_scales,
                weights,
                index_k_cache,
                softmax_scale,
                plan,
                out,
                lens_out,
                query_overlap=rider_fork.overlaps,
            )
            rider_fork.join()
            return out, lens_out, gathered_rider
    if len(group) > 1:
        local, gather = prepare_score_gather((rows, topk), score_dtype, q, group, rider)
    else:
        local = torch.empty((rows, topk), device=q.device, dtype=score_dtype)
    positions = _score_owned_rows(
        q,
        weights,
        index_k_cache,
        metadata,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        q_scales=q_scales,
        scores_out=local,
    )
    # The rider's producer may run beside the scoring until here.
    if rider_fork is not None:
        rider_fork.join()
    if len(group) > 1:
        scores, gathered_rider = gather()
    else:
        scores = local.unsqueeze(0)
        gathered_rider = None if rider is None else rider.unsqueeze(0)
    out, lens_out = dsa_select_owned_candidates(
        scores,
        positions,
        metadata.local_page_table,
        metadata.query_requests,
        rank=metadata.placement.rank,
        topk=topk,
        page_size=page_size,
        solution=None,
        out=out,
        lens_out=lens_out,
    )
    return out, lens_out, gathered_rider


def _select_owned_topm(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    rider: torch.Tensor | None,
    rider_fork: StreamFork | None,
    q_scales: torch.Tensor | None,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """:func:`select_owned_dsa_topk` gathering each rank's best
    ``_owned_topm_sent`` scores (:func:`takes_owned_topm`), with the same
    result.

    Every rank scores its rows into the region its peers read in place
    (``owned_scores``), so the selection reads a rank in full where its best
    scores cannot vouch for the rest (``dsa_select_owned_topm``).
    """
    group = metadata.placement.group
    rows = q.shape[0]
    score_dtype = metadata.logits_dtype
    region = owned_scores(rows * topk * score_dtype.itemsize, group)
    # Peers read them until the value exchange, which each rank enters after its selection.
    scores = region.local.view(score_dtype).view(rows, topk)
    positions = _score_owned_rows(
        q,
        weights,
        index_k_cache,
        metadata,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        q_scales=q_scales,
        scores_out=scores,
    )
    sent = _owned_topm_sent(topk, len(group))
    local, gather = prepare_score_gather((rows, sent), score_dtype, q, group, rider)
    dsa_send_owned_topm(
        scores,
        ranks=len(group),
        out=local,
        solution=None,
    )
    # The rider's producer may run beside the scoring until here.
    if rider_fork is not None:
        rider_fork.join()
    gathered_scores, gathered_rider = gather()
    out, lens_out = dsa_select_owned_topm(
        gathered_scores,
        region.peers,
        positions,
        metadata.local_page_table,
        metadata.query_requests,
        rank=metadata.placement.rank,
        topk=topk,
        page_size=page_size,
        solution=None,
        out=out,
        lens_out=lens_out,
    )
    return out, lens_out, gathered_rider


def _merge_owned_dsa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    rider: torch.Tensor | None,
    rider_fork: StreamFork | None,
    q_scales: torch.Tensor | None,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """:func:`select_owned_dsa_topk` through the group backend's merge of
    every rank's local candidates (:func:`gather_owned_topk`)."""
    group = metadata.placement.group
    scores = torch.empty((q.shape[0], topk), device=q.device, dtype=torch.float32)
    positions = _score_owned_rows(
        q,
        weights,
        index_k_cache,
        metadata,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        q_scales=q_scales,
        scores_out=scores,
    )
    gathered_rider = None
    if rider is not None:
        # The rider's producer may run beside the scoring until here.
        if rider_fork is not None:
            rider_fork.join()
        gathered_rider = torch.empty(
            (len(group), *rider.shape), device=q.device, dtype=torch.uint8
        )
    gather_owned_topk(
        scores,
        positions,
        metadata.local_page_table,
        metadata.query_requests,
        group,
        page_size=page_size,
        out=out,
        lens_out=lens_out,
        rider=rider,
        gathered_rider=gathered_rider,
    )
    if rider is None and rider_fork is not None:
        rider_fork.join()
    return out, lens_out, gathered_rider


def _join_tiles(
    score_tile, first: int, last: int, tile_rows: int, *, pad_to: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local candidates of rows ``[first, last)``, scored ``tile_rows`` at a
    time and joined for one exchange.

    Packed candidates (see :func:`_exchanges_packed_records`) come back with
    their rows rounded up to a multiple of ``pad_to``, the padding rows
    holding invalid candidates (-1, -inf); other candidates are not padded.
    """
    rows = last - first
    padded = -(-rows // pad_to) * pad_to
    if rows <= tile_rows:
        offsets, scores = score_tile(first, last)
        if padded == rows or not _exchanges_packed_records(offsets, scores):
            return offsets, scores
        # One tile whose rows do not split evenly: copy it into padded records.
        records = _joined_records(rows, padded, scores)
        records[:rows].copy_(pack_index_candidates(offsets, scores))
        return candidate_record_views(records)
    records, parts = None, []
    for start in range(first, last, tile_rows):
        end = min(last, start + tile_rows)
        offsets, scores = score_tile(start, end)
        if records is None and not parts and _exchanges_packed_records(offsets, scores):
            records = _joined_records(rows, padded, scores)
        if records is not None:
            # Copy each tile in and free it before scoring the next; packing is free.
            records[start - first : end - first].copy_(
                pack_index_candidates(offsets, scores)
            )
        else:
            parts.append((offsets, scores))
    if records is not None:
        return candidate_record_views(records)
    return (
        torch.cat([part[0] for part in parts]),
        torch.cat([part[1] for part in parts]),
    )


def _joined_records(rows: int, padded: int, scores: torch.Tensor) -> torch.Tensor:
    """Allocate packed rows with invalid candidates (-1, -inf) in the padding."""
    records = new_candidate_records(
        padded, scores.shape[1], scores.dtype, scores.device
    )
    if padded > rows:
        offsets, values = candidate_record_views(records[rows:])
        offsets.fill_(-1)
        values.fill_(-float("inf"))
    return records
