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

from collections.abc import Callable
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.attention.dsa import (
    DSAIndexCandidatePages,
    dsa_decode_index_candidates,
    dsa_decode_index_candidates_supported,
    dsa_index_candidates,
    dsa_index_candidates_accepts_pages,
    dsa_merge_candidates,
    dsa_select_owned_candidates,
    dsa_select_owned_candidates_supported,
    dsa_select_owned_topm,
    dsa_select_owned_topm_supported,
    dsa_send_owned_topm,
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

from tokenspeed.runtime.distributed.comm_ops import (
    acquire_exchange_input,
    all_gather,
    all_gather_float_words_single,
    all_gather_single,
    all_to_all_single,
    gather_owned_topk,
    lends_exchange_input,
    owned_scores,
    prepare_score_gather,
    supports_gather_owned_topk,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement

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

    Every indexer layer of a forward scores the same rows against the same
    page table, so the local table, the row geometry and the compact owned
    pages are built once and read by every layer. ``pages`` is ``None`` when
    the candidate leaf compacts per call, or when per-tile compaction bounds
    memory (prefill). All tensors have fixed shapes, so a captured build
    refreshes them from the live page table and lengths on replay.

    ``columns`` is the owned width the rows are tiled by: ``pages``, when
    planned, are that wide, and otherwise every tile plans its own pages at
    it. ``None`` tiles by the table's width (decode's static width, or a leaf
    that compacts the whole table per call).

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
    columns: int | None = None,
    index_k_format: str | None = None,
    fill_pages: bool = True,
) -> DCPIndexMetadata:
    """Resolve owned pages once for every indexer layer of a forward.

    ``q``, ``weights`` and ``index_k_cache`` select the candidate leaf the
    pages are planned for; any indexer layer's tensors serve every layer.
    ``query_group_size`` is the decode verify width, or None for prefill.

    ``columns`` (a prefill's) bounds the pages any row owns on any rank
    (``placement.max_owned_index_pages``) and plans the pages that wide, so
    tiles cover proportionally more rows. Pages that would exceed
    ``_MAX_FORWARD_PAGES_BYTES`` are not planned here; :func:`select_dsa_topk`
    plans each tile's at the same width. ``None`` plans the table's width
    (decode's static width); without ``fill_pages`` those pages are left
    unset past each row's causal length (``plan_dsa_index_candidates``).
    """
    if not fill_pages and columns is not None:
        raise ValueError("only table-width pages are left unset")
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
    if (
        columns is None
        or q.shape[0] * columns * _PAGES_BYTES_PER_COLUMN <= _MAX_FORWARD_PAGES_BYTES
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
            **({} if fill_pages else {"fill": False}),
        )
    return DCPIndexMetadata(
        page_table,
        local_table,
        query_requests,
        causal_lens,
        pages,
        placement,
        logits_dtype,
        columns,
        index_k_format,
    )


def select_dsa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    placement: CachePlacement,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    max_logits_bytes: int | None,
    metadata: DCPIndexMetadata | None = None,
    row_owner: bool = False,
    columns: int | None = None,
    q_scales: torch.Tensor | None = None,
    query_group_size: int = 1,
    index_k_format: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return request-relative global Top-K from local Index-K pages.

    Metadata has global positions throughout. Only cache addresses are local;
    global Top-K precedes the attention-side ownership mask and LSE reduction.
    Query tiling targets logical logits in the requested dtype;
    kernel padding and selection scratch require additional memory.
    A ``max_logits_bytes`` of ``None`` or ``0`` scores all rows in one tile,
    up to the 2**31 logits elements that 32-bit row offsets address, and
    exchanges every row's local candidates once for one global merge. A
    positive budget also bounds an exchange: consecutive whole tiles join one
    exchange while its gathered records and merge scores
    (``degree * topk * 12`` bytes per row) fit, and a tile that alone exceeds
    the budget is exchanged by itself.
    ``metadata`` from :func:`build_dcp_index_metadata` for these rows replaces
    the per-call table resolution; without it, tiles compact their own rows.
    ``row_owner`` merges each row on one rank of a multi-rank group
    (:func:`merge_index_candidates_row_owner`) instead of on every rank, with
    the same selection; its exchange holds ``topk * 24`` bytes per row. It
    needs the int32 positions and BF16 or FP32 scores CUDA candidate leaves emit.
    ``columns`` tiles a call without ``metadata`` by that owned width, each
    tile planning its pages at it, as ``build_dcp_index_metadata``'s
    ``columns`` does (metadata carries its own). An owned-width tile also
    stays within the rows one exchange of the call's kind (``row_owner`` or
    not) fits, or the table-width tile where that is larger, so no exchange
    outgrows the table-width plan's.
    ``q_scales`` is the FP32 ``[rows, index_heads]`` scale of FP8 E4M3
    queries, or the int32 UE8M0 scale words of mxfp4 (uint8) ones, its rows
    aligned with ``q``'s and sliced to each tile like them; None for BF16
    queries. ``query_group_size`` consecutive rows form one request's verify
    window and share key tiles,
    each row keeping its own causal length. A tile whose first or end row is
    not a multiple of it scores its rows in groups of one.
    ``index_k_format`` names the plane's format where its dtype does not
    (``"mxfp4"``), as :class:`DCPIndexMetadata`'s does; ``metadata`` must
    carry the same.
    """
    if q.shape[0] == 0:
        return (
            torch.empty((0, topk), device=q.device, dtype=torch.int32),
            torch.empty(0, device=q.device, dtype=torch.int32),
        )
    if metadata is None:
        local_table = _local_index_table(page_table, placement, page_size)
        metadata = DCPIndexMetadata(
            page_table,
            local_table,
            query_requests,
            causal_lens,
            None,
            placement,
            logits_dtype,
            _owned_columns(
                columns,
                q,
                weights,
                index_k_cache,
                local_table,
                page_size,
                index_k_format,
                logits_dtype,
            ),
            index_k_format,
        )
    elif columns is not None:
        raise ValueError("DCP index metadata carries its own columns")
    elif (
        metadata.placement != placement
        or metadata.page_table.shape != page_table.shape
        or metadata.query_requests.shape != (q.shape[0],)
        or metadata.index_k_format != index_k_format
        or metadata.logits_dtype != logits_dtype
    ):
        raise ValueError(
            "DCP index metadata was built for another placement, table or rows"
        )
    rows, table_columns = q.shape[0], metadata.local_page_table.shape[1]
    degree = len(placement.group)
    # One rank merges its rows alone either way.
    row_owner = row_owner and degree > 1
    tile_rows = _tile_rows(
        rows, table_columns, page_size, max_logits_bytes, logits_dtype=logits_dtype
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
        rows, tile_rows, degree, topk, max_logits_bytes, row_owner=row_owner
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
            query_group_size=query_group_size,
        )

    def exchange(first: int, last: int) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, scores = _join_tiles(
            score_tile, first, last, tile_rows, pad_to=degree if row_owner else 1
        )
        if not row_owner:
            return merge_index_candidates(
                offsets, scores, topk=topk, group=placement.group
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


def _tile_pages(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    metadata: DCPIndexMetadata,
    start: int,
    end: int,
    page_size: int,
) -> DSAIndexCandidatePages | None:
    """Candidate pages for query rows ``[start, end)``: the forward's planned
    pages sliced to them, None when tiles are not planned at an owned width,
    else this tile's pages planned ``metadata.columns`` wide. Raises when the
    candidate leaf cannot score planned pages."""
    if metadata.pages is not None:
        return metadata.pages.rows(start, end)
    if metadata.columns is None:
        return None
    # Plan this tile's pages, or the leaf would size its logits by the whole table.
    pages = plan_dsa_index_candidates(
        q[start:end],
        weights[start:end],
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
    return pages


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
    query_group_size: int,
    scores_out: torch.Tensor | None = None,
    mla_prologue: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local candidates of rows ``[start, end)`` in one tile; ``mla_prologue``
    (``mla_rope`` / ``mla_absorb``) rides the scorer's launch."""
    return dsa_index_candidates(
        q[start:end],
        weights[start:end],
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
        pages=_tile_pages(q, weights, index_k_cache, metadata, start, end, page_size),
        scores_out=scores_out,
        q_scales=None if q_scales is None else q_scales[start:end],
        query_group_size=(
            query_group_size
            if start % query_group_size == 0 and end % query_group_size == 0
            else 1
        ),
        index_k_format=metadata.index_k_format,
        logits_dtype=metadata.logits_dtype,
        **(mla_prologue or {}),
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
    query_group_size: int,
    scores_out: torch.Tensor,
    mla_prologue: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the owned top-k's decode rows into their local candidates.

    The KVP decode candidates op serves them where it can (BF16 queries, no
    mandatory windows, planned pages), else :func:`_score_rows` in one tile.
    Host values only, the same on every rank.
    """
    rows = q.shape[0]
    pages = _tile_pages(q, weights, index_k_cache, metadata, 0, rows, page_size)
    # A plane without a stated format holds its dtype's; mxfp4 is always stated.
    index_k_format = metadata.index_k_format or (
        "bf16" if index_k_cache.dtype == torch.bfloat16 else "fp8_scaled"
    )
    if (
        mla_prologue is None
        and pages is not None
        and metadata.logits_dtype == torch.float32
        and q_scales is None
        and q.dtype == torch.bfloat16
        and initial_tokens == 0
        and local_tokens == 0
        and dsa_decode_index_candidates_supported(
            requests=rows // query_group_size,
            index_heads=q.shape[1],
            head_dim=q.shape[2],
            page_size=page_size,
            topk=topk,
            query_group_size=query_group_size,
            index_k_format=index_k_format,
            solution=None,
        )
    ):
        return dsa_decode_index_candidates(
            q,
            weights,
            index_k_cache,
            pages,
            row_lengths=metadata.causal_lens,
            query_group_size=query_group_size,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            index_k_format=index_k_format,
            solution=None,
            scores_out=scores_out,
        )
    return _score_rows(
        q,
        weights,
        index_k_cache,
        metadata,
        0,
        rows,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        q_scales=q_scales,
        query_group_size=query_group_size,
        scores_out=scores_out,
        mla_prologue=mla_prologue,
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
    rank with the scores, serves ``metadata``'s rows in one tile. Host values
    only, the same on every rank."""
    return _owned_topk_fits(
        rows,
        metadata.columns or metadata.local_page_table.shape[1],
        len(metadata.placement.group),
        page_size=page_size,
        topk=topk,
        rider_bytes=rider_bytes,
        logits_dtype=metadata.logits_dtype,
    )


def _owned_topk_fits(
    rows: int,
    columns: int,
    ranks: int,
    *,
    page_size: int,
    topk: int,
    rider_bytes: int,
    logits_dtype: torch.dtype,
) -> bool:
    """:func:`owned_dsa_topk_fits` of rows tiled by ``columns`` table
    columns over ``ranks`` ranks."""
    if _tile_rows(rows, columns, page_size, None, logits_dtype=logits_dtype) < rows:
        return False
    return dsa_select_owned_candidates_supported(
        ranks=ranks,
        rows=rows,
        topk=topk,
        rank_stride=rows * topk + rider_bytes // logits_dtype.itemsize,
        score_dtype=logits_dtype,
    )


def _owned_topm_sent(topk: int) -> int:
    """Best scores of its ``topk`` candidates a rank gathers per row on the
    owned top-m path."""
    return topk // 4


def owned_topm_score_bytes(
    max_rows: int, *, topk: int, ranks: int, score_dtype: torch.dtype
) -> int:
    """Bytes of candidate scores one rank lends its peers (``owned_scores``)
    for owned top-k selections of up to ``max_rows`` rows over ``ranks``
    ranks, or 0 where none takes the owned top-m path. Host values only."""
    if max_rows < OWNED_TOPM_MIN_ROWS or not dsa_select_owned_topm_supported(
        ranks=ranks,
        topk=topk,
        sent=_owned_topm_sent(topk),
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


def owned_dsa_topk_input_sent(
    rows: int,
    page_table: torch.Tensor,
    placement: CachePlacement,
    *,
    page_size: int,
    topk: int,
    rider_width: int,
    logits_dtype: torch.dtype,
) -> bool:
    """Whether :func:`acquire_owned_dsa_topk_input` acquires an input for
    these arguments rather than returning None. Host values only, the same
    on every rank."""
    group = placement.group
    return (
        len(group) >= 2
        and not supports_gather_owned_topk(rows, topk, group, rider_width)
        # The owned top-m path gathers a narrower input it acquires itself.
        and not takes_owned_topm(rows, topk, group, logits_dtype)
        and _owned_topk_fits(
            rows,
            page_table.shape[1],
            len(group),
            page_size=page_size,
            topk=topk,
            rider_bytes=rows * rider_width,
            logits_dtype=logits_dtype,
        )
    )


def acquire_owned_dsa_topk_input(
    rows: int,
    page_table: torch.Tensor,
    placement: CachePlacement,
    *,
    page_size: int,
    topk: int,
    rider_width: int,
    logits_dtype: torch.dtype,
) -> torch.Tensor | None:
    """The score gather's input that a decode's :func:`select_owned_dsa_topk`
    over ``rows`` rows of ``page_table`` sends with ``rider_width`` bytes of
    rider per row, acquired before the rider is produced: written in its
    rider rows (:func:`owned_dsa_topk_rider_rows`), the rider needs no copy
    there (``send``). None where that call sends no such input
    (:func:`owned_dsa_topk_input_sent`): one rank, a backend that merges the
    candidates itself, the owned top-m path (:func:`takes_owned_topm`), or
    rows that do not fit (:func:`owned_dsa_topk_fits` at the decode table's
    width). ``logits_dtype`` is the metadata's, the dtype of the gathered
    scores. Host values only, the same on every rank.

    A backend that pulls inputs in place lends this storage to the next
    exchange input acquired over the group: acquire none before the call.
    """
    if not owned_dsa_topk_input_sent(
        rows,
        page_table,
        placement,
        page_size=page_size,
        topk=topk,
        rider_width=rider_width,
        logits_dtype=logits_dtype,
    ):
        return None
    return acquire_exchange_input(
        rows * (topk * logits_dtype.itemsize + rider_width),
        page_table,
        placement.group,
    )


def owned_dsa_topk_rider_rows(
    send: torch.Tensor, rows: int, topk: int, *, logits_dtype: torch.dtype
) -> torch.Tensor:
    """The rider rows, uint8 ``[rows, width]``, of an
    :func:`acquire_owned_dsa_topk_input` input for ``rows`` rows of
    ``logits_dtype`` scores: where every rank's rider follows its scores."""
    return send[rows * topk * logits_dtype.itemsize :].view(rows, -1)


def _sent_score_gather(
    send: torch.Tensor,
    shape: tuple[int, int],
    dtype: torch.dtype,
    group: tuple[int, ...],
    rider: torch.Tensor | None,
) -> tuple[torch.Tensor, Callable[[], tuple[torch.Tensor, torch.Tensor | None]]]:
    """:func:`prepare_score_gather` over ``send``, an input
    :func:`acquire_owned_dsa_topk_input` acquired: every rank's chunk is its
    scores, then its rider rows, where an exchange that pulls in place reads
    them, and a ``rider`` already in its rider rows is not copied."""
    rows = shape[0]
    score_bytes = rows * shape[1] * dtype.itemsize
    local = send[:score_bytes].view(dtype).view(shape)

    def gather():
        if rider is not None and rider.data_ptr() != send.data_ptr() + score_bytes:
            send[score_bytes:].view(rows, -1).copy_(rider)
        gathered = send.new_empty((len(group), send.numel()))
        all_gather_float_words_single(gathered.flatten(), send, group)
        scores = gathered[:, :score_bytes].view(dtype).view(len(group), *shape)
        riders = None
        if rider is not None:
            riders = gathered[:, score_bytes:].view(len(group), rows, -1)
        return scores, riders

    return local, gather


def _direct_pick_shape(
    rows: int, query_group_size: int, topk: int, page_size: int, rider_bytes: int
) -> bool:
    """Direct peer selection handles 4 to 48 six-row groups with 12 FP8 heads."""
    return (
        query_group_size == 6
        and 24 <= rows <= 288
        and rows % 6 == 0
        and topk == 2048
        and page_size == 64
        and rider_bytes == 6912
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
    rider_ready: Callable[[], None] | None,
    q_scales: torch.Tensor | None,
    query_group_size: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    send: torch.Tensor | None = None,
    mla_prologue: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """This rank's share of :func:`select_dsa_topk`'s selection over
    ``metadata``'s rows, as local cache slots, for rows that
    :func:`owned_dsa_topk_fits`.

    Only the candidates' scores are gathered: every rank derives the same
    k-th score from all of them and keeps its own candidates through it, so
    positions never leave their rank. ``rider`` bytes of every row ride the
    same all-gather, saving a later gather of the same rows. Where the group's
    backend merges the candidates itself (:func:`supports_gather_owned_topk`),
    the rider rides that exchange, which moves only the scores near the k-th.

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
        rider_ready: Called once the scores are enqueued and before
            ``rider`` is read, to order the current stream after the
            rider's producer; None when ``rider`` is already ordered.
        q_scales: FP32 ``[rows, index_heads]`` scales of FP8 queries, int32
            UE8M0 scale words of mxfp4 ones, or None.
        query_group_size: Consecutive rows of one request's verify window,
            as in :func:`select_dsa_topk`.
        out: Preallocated int32 ``[rows, topk]`` local slots.
        lens_out: Preallocated int32 ``[rows]`` counts.
        send: The score gather's input :func:`acquire_owned_dsa_topk_input`
            acquired for these rows and ``rider``, or None for the group
            backend's gather (:func:`prepare_score_gather`); a ``rider``
            already in its rider rows is not copied.
        mla_prologue: ``mla_rope`` / ``mla_absorb`` of the rows' MLA
            prologue, as the fused index-K write takes them, for the
            scorer's launch to make, or None.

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
    score_dtype = metadata.logits_dtype
    score_bytes = rows * topk * score_dtype.itemsize
    if send is not None and (
        len(group) < 2
        or send.dtype != torch.uint8
        or send.shape != (score_bytes + rows * rider_bytes,)
    ):
        raise ValueError(
            "a score-gather input holds a multi-rank group's scores and "
            "rider rows, uint8 [rows * (topk * score bytes + rider width)]"
        )
    if len(group) > 1 and supports_gather_owned_topk(rows, topk, group, rider_bytes):
        if send is not None:
            raise ValueError("a backend that merges the candidates sends no input")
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
            rider_ready=rider_ready,
            q_scales=q_scales,
            query_group_size=query_group_size,
            out=out,
            lens_out=lens_out,
            mla_prologue=mla_prologue,
        )
    if len(group) > 1 and takes_owned_topm(rows, topk, group, score_dtype):
        if send is not None:
            raise ValueError("the owned top-m path acquires its own input")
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
            rider_ready=rider_ready,
            q_scales=q_scales,
            query_group_size=query_group_size,
            out=out,
            lens_out=lens_out,
            mla_prologue=mla_prologue,
        )
    if len(group) > 1 and send is not None:
        local, gather = _sent_score_gather(
            send, (rows, topk), score_dtype, group, rider
        )
    elif len(group) > 1:
        local, gather = prepare_score_gather((rows, topk), score_dtype, q, group, rider)
    else:
        local = torch.empty((rows, topk), device=q.device, dtype=score_dtype)
    positions, _ = _score_owned_rows(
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
        query_group_size=query_group_size,
        scores_out=local,
        mla_prologue=mla_prologue,
    )
    # The rider's producer may run beside the scoring until here.
    if rider_ready is not None:
        rider_ready()
    if (
        len(group) == 8
        and _direct_pick_shape(rows, query_group_size, topk, page_size, rider_bytes)
        and score_dtype == torch.float32
        and initial_tokens == 0
        and local_tokens == 0
    ):
        from tokenspeed_kernel.platform import current_platform

        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
        from tokenspeed.runtime.distributed.comm_backend.registry import (
            get_global_backend,
        )

        backend = get_global_backend()
        if (
            isinstance(backend, AutoBackend)
            and current_platform().is_cdna5
            and backend.lends_exchange_input(rows * 15104, group)
            and (exchange := backend.iris.pull_exchange(group)) is not None
            and 0 < exchange.input_capacity < exchange.max_bytes
            and rows * 98688 <= exchange.max_bytes
        ):
            from tokenspeed.runtime.layers.attention.dcp._iris_topk_gfx1250 import (
                pick_after_ready,
            )

            return pick_after_ready(
                exchange,
                metadata.placement.rank,
                local,
                rider,
                positions,
                metadata.local_page_table,
                metadata.query_requests,
                out,
                lens_out,
            )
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
    rider_ready: Callable[[], None] | None,
    q_scales: torch.Tensor | None,
    query_group_size: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    mla_prologue: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """:func:`select_owned_dsa_topk` gathering each rank's best quarter of
    its scores (:func:`takes_owned_topm`), with the same result.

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
    positions, _ = _score_owned_rows(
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
        query_group_size=query_group_size,
        scores_out=scores,
        mla_prologue=mla_prologue,
    )
    sent = _owned_topm_sent(topk)
    local, gather = prepare_score_gather((rows, sent), score_dtype, q, group, rider)
    dsa_send_owned_topm(
        scores,
        ranks=len(group),
        out=local,
        solution=None,
    )
    # The rider's producer may run beside the scoring until here.
    if rider_ready is not None:
        rider_ready()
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
    rider_ready: Callable[[], None] | None,
    q_scales: torch.Tensor | None,
    query_group_size: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    mla_prologue: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """:func:`select_owned_dsa_topk` through the group backend's merge of
    every rank's local candidates (:func:`gather_owned_topk`)."""
    group = metadata.placement.group
    scores = torch.empty((q.shape[0], topk), device=q.device, dtype=torch.float32)
    positions, _ = _score_owned_rows(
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
        query_group_size=query_group_size,
        scores_out=scores,
        mla_prologue=mla_prologue,
    )
    gathered_rider = None
    if rider is not None:
        # The rider's producer may run beside the scoring until here.
        if rider_ready is not None:
            rider_ready()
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
    if rider is None and rider_ready is not None:
        rider_ready()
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
