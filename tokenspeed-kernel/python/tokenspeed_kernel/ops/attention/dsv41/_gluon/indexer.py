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

"""Shared validation, query preparation, and CSA2 selection for AMD scorers."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsv41 import _inputs
from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41_triton
from tokenspeed_kernel.ops.attention.dsv41._metadata import tiled_index_logit_rows
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _index_gather_heads,
    _index_topk_outputs,
    _mxfp4_index_rows,
    _ue8m0_word,
    write_global_slots,
)

_PAGE_SIZE = 64
# gfx1250 keeps the native paged scorer's transient score budget and 256-query
# API chunks; gfx950 sizes tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB instead.
_LOGITS_BUDGET_BYTES = 32 << 20
_QUERY_CHUNK_CAP = 256


def _score_query_tile(queries: int, width: int, budget: int | None = None) -> int:
    """Fit as many queries as possible in one bounded FP32 logits tile.

    Heads are packed once per call; only score/selection work is split at
    wider histories. ``budget`` defaults to tiled_index_logit_rows' budget
    (TOKENSPEED_PREFILL_INDEX_LOGITS_MB).
    """
    return min(queries, tiled_index_logit_rows(width, budget))


@triton.jit(
    do_not_specialize=[
        "Q0",
        "Q1",
        "Q2",
        "W0",
        "W1",
        "P0",
        "CS0",
        "MAX_POS",
        "ROWS",
        "WIDTH",
    ],
)
def _pack_index_queries_padded(
    Q,
    W,
    V,
    S,
    F,
    Z,
    POS,
    CS,
    VIS,
    STARTS,
    Q0,
    Q1,
    Q2,
    W0,
    W1,
    P0,
    CS0,
    MAX_POS,
    ROWS,
    WIDTH,
    HEADS: tl.constexpr,
    ZERO: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE: tl.constexpr,
    PACKED_STARTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * BLOCK_H
    if ZERO:
        # Zero a per-token int32 output alongside the pack, saving a launch.
        if first == 0:
            tl.store(Z + token, 0)
    if PACKED_STARTS:
        # The packed row starts (_packed_row_starts) alongside the pack, saving
        # a launch.
        if (token == 0) & (first == 0):
            r = tl.arange(0, BLOCK_R)
            vis = tl.load(VIS + r, mask=r < ROWS, other=0).to(tl.int64)
            span = (tl.minimum(tl.maximum(vis, 0), WIDTH) + 63) // 64 * 64
            tl.store(STARTS + r, tl.cumsum(span, 0) - span, mask=r < ROWS)
    head = (first + tl.arange(0, BLOCK_H)).to(tl.int64)
    d = tl.arange(0, 128)
    live = head < HEADS
    # Inner-strided views can span more than int32 elements within one head.
    x = tl.load(
        Q + token * Q0 + head[:, None] * Q1 + d[None, :].to(tl.int64) * Q2,
        live[:, None],
        0.0,
    ).to(tl.float32)
    if ROPE:
        # As index_query_rope_quant: RoPE on dims 64-127, rounded to BF16.
        partner = tl.gather(x, tl.broadcast_to((d ^ 1)[None, :], (BLOCK_H, 128)), 1)
        position = tl.maximum(tl.load(POS + token * P0).to(tl.int64), 0)
        rotary = (d >= 64)[None, :] & (position < MAX_POS)
        pair = (d - 64) // 2
        cosine = tl.load(CS + position * CS0 + pair[None, :], rotary, 1.0)
        sine = tl.load(CS + position * CS0 + 32 + pair[None, :], rotary, 0.0)
        odd = (d[None, :] & 1) != 0
        rotated = dsv41_triton._rotate_interleaved(x, partner, cosine, sine, odd)
        x = tl.where((d >= 64)[None, :], rotated, x).to(tl.bfloat16).to(tl.float32)
    grouped = tl.reshape(x, (BLOCK_H, 4, 32))
    # Match cache_pack(index): multiplication by the rounded reciprocal of six.
    raw = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126) * (1.0 / 6.0)
    packed, exponent = _mxfp4_index_rows(grouped, raw, BLOCK_H)
    word = _ue8m0_word(exponent)
    row = token * 32 + head
    tl.store(
        V + row[:, None] * 64 + tl.arange(0, 64)[None, :],
        tl.where(live[:, None], packed, 0),
    )
    tl.store(S + row, tl.where(live, word, 0))
    weight = tl.load(W + token * W0 + head * W1, live, 0.0).to(tl.float32)
    if ROPE:
        # The weight scale in FP32, rounded once to BF16.
        weight = (weight * tl.full((), SCALE, tl.float32)).to(tl.bfloat16)
        weight = weight.to(tl.float32)
    tl.store(F + row, weight)


def _pack_index_q(
    q: torch.Tensor, weights: torch.Tensor, zero, rope, packed_starts=None
):
    """Write AMD's dense 32-head FP4 planes and FP32 weights without relayouts.

    ``zero`` is None or an int32 [tokens] tensor to fill with zeros. ``rope`` is
    None or the IndexQueryInput of pre-RoPE ``q``: the pack applies its RoPE and
    weight scale first. ``packed_starts`` is None or (visible, starts, width):
    the pack also writes the tokens' packed row starts into starts.
    """
    tokens, heads, _ = q.shape
    if not 1 <= heads <= 32:
        raise ValueError("AMD CSA2 MXFP4 indexer supports 1..32 heads")
    values = torch.empty((tokens, 32, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, 32), dtype=torch.int32, device=q.device)
    folded = torch.empty((tokens, 32), dtype=torch.float32, device=q.device)
    if tokens:
        positions = q if rope is None else rope.positions
        cos_sin = q if rope is None else rope.cos_sin_cache
        _pack_index_queries_padded[(tokens, 8)](
            q,
            weights,
            values,
            scales,
            folded,
            folded if zero is None else zero,
            positions,
            cos_sin,
            folded if packed_starts is None else packed_starts[0],
            folded if packed_starts is None else packed_starts[1],
            *q.stride(),
            *weights.stride(),
            0 if rope is None else positions.stride(0),
            0 if rope is None else cos_sin.stride(0),
            0 if rope is None else cos_sin.shape[0],
            tokens,
            0 if packed_starts is None else packed_starts[2],
            heads,
            zero is not None,
            4,
            rope is not None,
            1.0 if rope is None else float(rope.weight_scale),
            packed_starts is not None,
            triton.next_power_of_2(tokens) if packed_starts is not None else 1,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return values, scales, folded


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "blocks_stride",
        "out_stride",
        "num_blocks",
        "width",
        "window",
        "window_elems",
    ]
)
def _gather_block_logits(
    logits,
    blocks,
    visible,
    lens,
    out,
    live_widths,
    logits_stride,
    blocks_stride,
    out_stride,
    num_blocks,
    width,
    row_starts,
    window,
    window_elems,
    BLOCKS: tl.constexpr,
    PACKED: tl.constexpr,
):
    """Compact each query row's selected blocks into out.

    Program (q, p) handles block slots p * BLOCKS, (p + P) * BLOCKS, ... of row q
    (P programs a row), BLOCKS slots from each. Block slot s
    of the row (a block id of logits, -1 for padding) fills
    out[q, s * 8 : s * 8 + 8] with that block's 8 logits. A padding block, or a
    column at or past the row's visible length (capped at width), stores -inf.
    Slots at or past num_blocks are neither read nor written.

    Args:
        logits: FP32 scores, [queries, width].
        blocks: Selected block ids, [queries, num_blocks] int32.
        visible: Visible key count of each row, [queries].
        lens: Selected blocks of each row, [queries].
        out: FP32 destination, [queries, num_blocks * 8], fully overwritten.
        live_widths: Int32 destination, [queries]; row q receives the columns that
            can be finite, 8 for each of its lens[q] selected blocks.
        logits_stride, blocks_stride, out_stride: Row strides, in elements.
        num_blocks: Block slots of a row.
        width: Columns of a logits row.
        row_starts, window, window_elems: With PACKED, logits is a packed
            window's flat buffer: row q starts at row_starts[q] less
            window * window_elems, and rows starting outside the window are
            skipped.
        BLOCKS: Block slots a program handles.
        PACKED: Whether logits is a packed window.
    """
    query = tl.program_id(0).to(tl.int64)
    if PACKED:
        start = tl.load(row_starts + query) - window.to(tl.int64) * window_elems
        if (start >= 0) & (start < window_elems):
            _gather_row(logits + start, blocks, visible, lens, out, live_widths, query, blocks_stride, out_stride, num_blocks, width, BLOCKS)  # fmt: skip
    else:
        _gather_row(logits + query * logits_stride, blocks, visible, lens, out, live_widths, query, blocks_stride, out_stride, num_blocks, width, BLOCKS)  # fmt: skip


@triton.jit
def _gather_row(row, blocks, visible, lens, out, live_widths, query, blocks_stride, out_stride, num_blocks, width, BLOCKS: tl.constexpr):  # fmt: skip
    """Gather query's picked 8-row blocks of row into its out row.

    Program (query, p) takes the block slots p * BLOCKS, then every
    num_programs(1) * BLOCKS on, and writes each slot's 8 logits (-inf for a
    padding slot and past the visible count). Program (query, 0) also writes
    live_widths[query]: 8 per picked block.
    """
    if tl.program_id(1) == 0:
        selected = tl.minimum(tl.load(lens + query).to(tl.int32), num_blocks)
        tl.store(live_widths + query, selected * 8)
    vis = tl.minimum(tl.load(visible + query).to(tl.int64), width)
    for first in range(
        tl.program_id(1) * BLOCKS, num_blocks, tl.num_programs(1) * BLOCKS
    ):
        slots = first + tl.arange(0, BLOCKS)
        in_range = slots < num_blocks
        block = tl.load(
            blocks + query * blocks_stride + slots, mask=in_range, other=-1
        ).to(tl.int64)
        columns = block[:, None] * 8 + tl.arange(0, 8)[None, :]
        valid_columns = (block[:, None] >= 0) & (columns < vis)
        values = tl.load(row + columns, mask=valid_columns, other=-float("inf"))
        tl.store(
            out + query * out_stride + slots[:, None] * 8 + tl.arange(0, 8)[None, :],
            values,
            mask=in_range[:, None],
        )


@triton.jit(do_not_specialize=["rows", "width"])
def _packed_row_starts(visible, starts, rows, width, BLOCK: tl.constexpr):
    """starts[r]: the sum of rows 0..r-1's visible counts (clamped to
    [0, width]), each rounded up to 64."""
    r = tl.arange(0, BLOCK)
    vis = tl.load(visible + r, mask=r < rows, other=0).to(tl.int64)
    span = (tl.minimum(tl.maximum(vis, 0), width) + 63) // 64 * 64
    tl.store(starts + r, tl.cumsum(span, 0) - span, mask=r < rows)


def _packed_window(rows: int, width: int, budget: int | None):
    """(window_elems, buffer_elems) of packed logits over at most rows rows, in
    the scratch of one tiled_index_logit_rows tile, or None.

    Rows are at most span = width rounded up to 64 long; a window holds the
    rows starting in the tile's first (tile rows - 1) spans, which end within
    the tile. None when one tile holds every row (packing saves no launch) or
    below 12-row tiles.
    """
    span = triton.cdiv(width, 64) * 64
    tile_rows = tiled_index_logit_rows(width, budget)
    if rows <= tile_rows or tile_rows < 12:
        return None
    return (tile_rows - 1) * span, tile_rows * span


def _score_select_packed(
    values,
    scales,
    folded,
    cache_2d,
    page_table,
    visible_lens,
    request_ids,
    topk,
    candidate_topk,
    query_chunk_size,
    width,
    score_chunk_size,
    window_elems,
    buffer_elems,
    out,
    launch_logits,
    select_rows,
    select_blocks,
    block_maxima=None,
    gather_blocks=False,
    row_starts=None,
    visible_total=None,
):
    """Score and select Full rows into packed logits windows (gfx950).

    A row's logits are as long as its visible count rounded up to 64, packed in
    row order. One flat buffer of buffer_elems holds a window (_packed_window),
    and each window scores and selects the rows that start in it. The window
    count covers capacity-wide rows, so the launches do not depend on the rows'
    lengths; a window past the rows' total does nothing. ``row_starts`` is
    None or the rows' packed starts (one query chunk), as the pack wrote them.
    ``visible_total`` is None or a host bound on the rows' summed spans (each
    visible count clamped to width and rounded up to 64): the windows then
    cover that total instead of capacity-wide rows.
    """
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import PackedLogits

    row_out, row_lens, block_out, block_lens = out
    device = values.device
    span = triton.cdiv(width, 64) * 64
    buffer = torch.empty(buffer_elems, dtype=torch.float32, device=device)
    make_blocks = bool(candidate_topk)
    # Rows select within their best blocks: a candidate source within its
    # candidate_topk blocks, a Full row without blocks within topk + 1 blocks
    # (the top-k rows lie in at most topk of them, the forced newest block takes
    # one more). Either holds every top-k row for finite scores.
    if make_blocks:
        block_k = candidate_topk
        within = topk < candidate_topk and candidate_topk * 8 < width
    else:
        block_k = topk + 1
        within = topk * 16 < width
    for start in range(0, page_table.shape[0], query_chunk_size):
        end = min(start + query_chunk_size, page_table.shape[0])
        queries = end - start
        table = page_table[start:end]
        if table.stride(0):
            table = table.contiguous()
        visible = visible_lens[start:end].contiguous()
        if row_starts is not None and queries == page_table.shape[0]:
            starts = row_starts
        else:
            starts = torch.empty(queries, dtype=torch.int64, device=device)
            _packed_row_starts[(1,)](
                visible, starts, queries, width, BLOCK=triton.next_power_of_2(queries)
            )
        if make_blocks:
            blocks, lens = block_out[start:end], block_lens[start:end]
        elif within:
            blocks = torch.empty((queries, block_k), dtype=torch.int32, device=device)
            lens = torch.empty(queries, dtype=torch.int32, device=device)
        if within:
            compact = torch.empty(
                (queries, block_k * 8), dtype=torch.float32, device=device
            )
            live_widths = torch.empty(queries, dtype=torch.int32, device=device)
        fused = {}
        if block_maxima is not None and (make_blocks or within):
            # The scorer writes the block maxima: one buffer for every window.
            fused = {
                "block_max": block_maxima(
                    buffer, visible, PackedLogits(starts, 0, window_elems, width)
                )
            }
        total = queries * span
        if visible_total is not None:
            total = min(total, int(visible_total))
        for window in range(triton.cdiv(total + 1, window_elems)):
            packed = PackedLogits(starts, window, window_elems, width)
            launch_logits(
                values[start:end],
                scales[start:end],
                folded[start:end],
                cache_2d,
                table,
                visible,
                None,
                buffer,
                score_chunk_size,
                request_ids=request_ids[start:end],
                packed=packed,
                **fused,
            )
            if make_blocks or within:
                select_blocks(
                    buffer,
                    visible,
                    block_k,
                    blocks,
                    lens,
                    visible_capacity=int(table.shape[1]) * _PAGE_SIZE,
                    packed=packed,
                    **fused,
                    **(
                        {"gather": (compact, live_widths)}
                        if within and gather_blocks
                        else {}
                    ),
                )
            if within:
                if not gather_blocks:
                    # Later windows rarely hold rows: one program a row costs less.
                    gather_grid = (queries, 1 if window else triton.cdiv(block_k, 256))
                    _gather_block_logits[gather_grid](
                        buffer,
                        blocks,
                        visible,
                        lens,
                        compact,
                        live_widths,
                        0,
                        blocks.stride(0),
                        compact.stride(0),
                        block_k,
                        width,
                        starts,
                        window,
                        window_elems,
                        BLOCKS=256,
                        PACKED=True,
                        num_warps=4,
                    )
            else:
                select_rows(
                    buffer,
                    None,
                    visible,
                    topk,
                    row_out[start:end],
                    row_lens[start:end],
                    window=packed,
                )
        if within:
            # Every window gathered its rows' best blocks into compact, a buffer
            # no window reuses: one select over all rows, the blocks listed in
            # ascending order by the block select.
            select_rows(
                compact,
                blocks,
                live_widths,
                topk,
                row_out[start:end],
                row_lens[start:end],
                ordered=True,
            )


def _logical_from_scan(columns: torch.Tensor, candidate_blocks: torch.Tensor | None):
    if candidate_blocks is None:
        return columns
    block = candidate_blocks.gather(
        1, (columns // 8).clamp(max=candidate_blocks.shape[1] - 1)
    )
    logical = block.to(torch.int64) * 8 + columns % 8
    return torch.where(block >= 0, logical, torch.iinfo(torch.int64).max)


def select_rows_torch(logits, candidates, live_widths, topk, row_out, row_lens):
    """Write each row's top-``topk`` finite logits as position-sorted ids.

    Column c maps to logical row c, or ``candidates[q, c // 8] * 8 + c % 8``.
    ``live_widths`` (None or [Q]) bounds the columns a selector may read; the
    rest may be unwritten. This reference scans whole rows, so its callers
    fill the rest with -inf.
    Row q of ``row_out`` gets the ids ascending, then -1; ``row_lens`` the
    count. Equal-score boundary ties may pick any equivalent subset.
    """
    width = logits.shape[1]
    values_topk, columns = logits.topk(min(int(topk), width), dim=1, sorted=False)
    _write_selected_rows(values_topk, columns, candidates, row_out, row_lens)


def _write_selected_rows(values_topk, columns, candidates, row_out, row_lens):
    logical = _logical_from_scan(columns, candidates)
    packed = torch.where(
        values_topk > -torch.inf,
        logical,
        torch.iinfo(torch.int64).max,
    )
    ordered = packed.sort(dim=1).values
    ordered = ordered.masked_fill(ordered == torch.iinfo(torch.int64).max, -1)
    take = ordered.shape[1]
    row_out[:, :take].copy_(ordered.to(row_out.dtype))
    row_out[:, take:].fill_(-1)
    row_lens.copy_((values_topk > -torch.inf).sum(dim=1).to(row_lens.dtype))


def run_dsv41_csa2_index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
    slots=None,
    *,
    launch_logits,
    select_rows,
    select_blocks,
    legacy_tiles,
    rows_within_blocks,
    group_requests,
    packed_logits,
    split_rows=None,
    block_maxima=None,
    gather_blocks=False,
):
    """Gather, score, and select CSA2 rows with shape-bounded, graph-safe scratch.

    ``index_q`` is the BF16 index query ``[tokens, heads, 128]`` with
    ``weights`` its head weights ``[tokens, heads]`` (the projection's,
    gathered across ``process_group`` and packed here), an IndexQueryInput
    (the same, before RoPE, with unscaled BF16 weights: the pack applies
    both), or a PreparedIndexQuery: queries packed ahead as the scorer reads them (E2M1
    values ``[tokens, 32, 64]`` and UE8M0 exponent words ``[tokens, 32]``,
    as the decode monokernel's front writes them). A PreparedIndexQuery
    skips the gather and the pack, and its ``weights`` must be the FP32
    head weights ``[tokens, 32]`` already scaled and folded as the pack
    would produce them for those queries.

    ``launch_logits`` scores a tile of packed queries into FP32 logits and
    writes every column the selections read (-inf where nothing is scored);
    ``select_rows`` has the ``select_rows_torch`` contract and
    ``select_blocks`` the ``index_block_select`` contract. ``slots`` is a
    SelectionSlots for every query row, or None; its out receives the
    global_slots of the selected rows. ``legacy_tiles`` keeps the fixed 32MiB
    logits tiles and 256-query chunks instead of tiled_index_logit_rows.
    ``rows_within_blocks`` makes a candidate source select its rows over its
    selected blocks only: for finite scores every top-k row lies in one of the
    best ``candidate_topk`` blocks when ``topk`` is smaller, so the selection
    reads ``candidate_topk * 8`` columns instead of the whole row. A Full layer
    without candidate blocks selects the same way over its best ``topk + 1``
    blocks, when its rows are wider than ``16 * topk`` columns, unless
    ``split_rows`` (rows, width, topk, device) gives at least 3: ``select_rows``
    then splits each row into that many parts of its own. ``block_maxima``
    (logits, visible, packed) returns buffers for the scorer to also write the
    8-row block maxima into (``launch_logits`` and ``select_blocks`` then take
    them as ``block_max``), for rows scored with request ids.
    ``gather_blocks``: ``select_blocks`` also takes ``gather`` (out, live), may
    write the picked blocks' logits there, and returns whether it did; rows
    within blocks then need no gather of their own.
    ``group_requests`` passes the metadata's request ids to ``launch_logits``,
    which then scores the rows of one request together. ``packed_logits`` (with
    request ids, and Full rows) packs each row's logits at its own offset in
    windows of the logits budget, instead of capacity-wide row tiles:
    ``launch_logits``, ``select_rows`` and ``select_blocks`` then take a
    window (``packed``/``window``) and the selections are the same.
    """
    request_ids = None
    # A host bound on the rows' packed logits, from the metadata (or None).
    visible_total = None
    if (
        index_metadata is not None
        and index_metadata.source.tensors[0] is page_table
        and index_metadata.source.tensors[1] is visible_lens
    ):
        visible_total = index_metadata.visible_total
    if (
        group_requests
        and index_metadata is not None
        and index_metadata.history_rows is None
        and index_metadata.source.tensors[0] is page_table
        and index_metadata.source.tensors[1] is visible_lens
    ):
        request_ids = index_metadata.source.tensors[2]
    # An IndexQueryInput's RoPE and weight scale are applied by the query pack.
    rope = index_q if isinstance(index_q, _inputs.IndexQueryInput) else None
    if rope is not None:
        index_q = rope.values
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    if index_cache.shape[2] != 68:
        raise ValueError("AMD Gluon CSA2 requires 68-byte MXFP4 index rows")
    if process_group is not None:
        raise ValueError("AMD Gluon CSA2 requires local or replicated index heads")
    # The shared contract requires eight-row candidate blocks.
    need = (
        int(candidate_blocks.shape[1]) * 8
        if candidate_blocks is not None
        else int(page_table.shape[1]) * _PAGE_SIZE
    )

    tokens = page_table.shape[0]
    row_out, row_lens, block_out, block_lens = out
    if not tokens or not page_table.shape[1] or need < 1:
        row_out.fill_(-1)
        row_lens.zero_()
        block_out.fill_(-1)
        block_lens.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out

    # Arena pages have gaps between them but contiguous bytes within each page.
    # Flatten only the inner dimensions to preserve their storage and page stride.
    cache_2d = index_cache.flatten(1)
    if cache_2d.stride(1) != 1 or cache_2d.stride(0) % 16:
        # Flatten can retain a non-unit byte stride (for example [..., ::2]).
        # The scorers address adjacent page bytes, and the gfx1250 scorer
        # loads 16-byte row chunks, so normalize only those layouts. Runtime
        # arenas align index pages to 256 bytes and never take this copy.
        cache_2d = cache_2d.contiguous()
    query_chunk_size = int(query_chunk_size)
    budget = None
    if legacy_tiles:
        budget = _LOGITS_BUDGET_BYTES
        query_chunk_size = min(query_chunk_size, _QUERY_CHUNK_CAP)
    make_blocks = bool(candidate_topk)
    width = need
    window = _packed_window(min(query_chunk_size, tokens), width, budget)
    packed = (
        packed_logits
        and window is not None
        and request_ids is not None
        and candidate_blocks is None
    )
    packed_starts = None
    if isinstance(index_q, _inputs.PreparedIndexQuery):
        # The caller packed every query, with FP32 scaled head weights.
        if weights.dtype != torch.float32:
            raise ValueError("Prepared index queries need FP32 head weights")
        # Row-sliced queries (an interleaved query partition) are strided; the
        # scorer reads dense planes, so copy them (a no-op when dense).
        values = index_q.data.contiguous()
        scales = index_q.scales.contiguous()
        folded = weights.contiguous()
        if not make_blocks:
            block_lens.zero_()
    else:
        # Pack every query once; the pack also zeroes unused block lengths and,
        # for packed logits in one query chunk, writes the packed row starts.
        q, w, _shards = _index_gather_heads(index_q, weights, process_group)
        if packed and tokens <= query_chunk_size and visible_lens.is_contiguous():
            packed_starts = (
                visible_lens,
                torch.empty(tokens, dtype=torch.int64, device=q.device),
                width,
            )
        values, scales, folded = _pack_index_q(
            q, w, None if make_blocks else block_lens, rope, packed_starts
        )
    if (
        packed
        and values.is_contiguous()
        and scales.is_contiguous()
        and folded.is_contiguous()
    ):
        _score_select_packed(
            values,
            scales,
            folded,
            cache_2d,
            page_table,
            visible_lens,
            request_ids,
            topk=int(topk),
            candidate_topk=int(candidate_topk),
            query_chunk_size=query_chunk_size,
            width=width,
            score_chunk_size=score_chunk_size,
            window_elems=window[0],
            buffer_elems=window[1],
            out=out,
            launch_logits=launch_logits,
            select_rows=select_rows,
            select_blocks=select_blocks,
            block_maxima=block_maxima,
            gather_blocks=gather_blocks,
            row_starts=None if packed_starts is None else packed_starts[1],
            visible_total=visible_total,
        )
    else:
        # Every tile has the same width, so one logits buffer serves them all; a
        # short final tile scores into its leading rows.
        width = need
        score_query_tile = _score_query_tile(
            min(query_chunk_size, tokens), width, budget
        )
        # The scorers index a tile with int32 row offsets (query row times packed
        # query stride, and row times page-table width); keep both below 2**31.
        row_elems = max(values[0].numel(), int(page_table.shape[1]), 1)
        score_query_tile = max(1, min(score_query_tile, (2**31 - 1) // row_elems))
        # The gfx950 Full scorer reads keys for groups of 6 rows from a tile's first
        # row, once for each request in a group. Tiles of whole groups keep a
        # decode request's 6 verify rows in one group; a tile edge inside a request
        # makes every later group of the tile read two requests' keys.
        if 6 <= score_query_tile < min(query_chunk_size, tokens):
            score_query_tile -= score_query_tile % 6
        logits_buffer = torch.empty(
            (score_query_tile, width), dtype=torch.float32, device=values.device
        )

        for start in range(0, tokens, query_chunk_size):
            end = min(start + query_chunk_size, tokens)
            table = page_table[start:end]
            if table.stride(0):
                table = table.contiguous()
            # Consumers bound raw int64 lengths before narrowing. A dense input
            # needs no launch here; preserve the previous strided-input support.
            visible = visible_lens[start:end].contiguous()
            candidates = (
                None
                if candidate_blocks is None
                else candidate_blocks[start:end].contiguous()
            )
            queries = end - start
            for query_begin in range(0, queries, score_query_tile):
                query_end = min(query_begin + score_query_tile, queries)
                output_begin = start + query_begin
                output_end = start + query_end
                tile_candidates = (
                    None if candidates is None else candidates[query_begin:query_end]
                )
                tile_visible = visible[query_begin:query_end]
                logits = logits_buffer[: query_end - query_begin]
                within = (
                    rows_within_blocks
                    and tile_candidates is None
                    and make_blocks
                    and int(topk) < int(candidate_topk)
                    and int(candidate_topk) * 8 < width
                )
                # A Full row that emits no blocks (a ratio-2 layer) selects over its
                # best topk + 1 blocks: the top-k rows lie in at most topk blocks,
                # and the forced newest block takes at most one more. Above 512 rows
                # (prefill) the direct select fills the GPU and reads less.
                full_within = (
                    rows_within_blocks
                    and tile_candidates is None
                    and not make_blocks
                    and int(topk) * 16 < width
                    and query_end - query_begin <= 512
                    and (
                        split_rows is None
                        or split_rows(
                            query_end - query_begin, width, int(topk), logits.device
                        )
                        < 3
                    )
                )
                within = within or full_within
                maxima = None
                if (
                    block_maxima is not None
                    and (make_blocks or within)
                    and tile_candidates is None
                    and group_requests
                    and request_ids is not None
                ):
                    maxima = block_maxima(logits, tile_visible, None)
                fused = {} if maxima is None else {"block_max": maxima}
                grouping = {}
                if group_requests:
                    tile_requests = None
                    if request_ids is not None:
                        tile_requests = request_ids[output_begin:output_end]
                    grouping["request_ids"] = tile_requests
                launch_logits(
                    values[output_begin:output_end],
                    scales[output_begin:output_end],
                    folded[output_begin:output_end],
                    cache_2d,
                    table[query_begin:query_end],
                    tile_visible,
                    tile_candidates,
                    logits,
                    score_chunk_size,
                    **grouping,
                    **fused,
                )
                if not within:
                    select_rows(
                        logits,
                        tile_candidates,
                        # Full selection scores only each query's visible rows; the
                        # rest of its page-table-capacity row is unwritten and must
                        # not be read.
                        tile_visible if tile_candidates is None else None,
                        int(topk),
                        row_out[output_begin:output_end],
                        row_lens[output_begin:output_end],
                    )
                gathered = {}
                if within:
                    block_k = int(block_out.shape[1]) if make_blocks else int(topk) + 1
                    compact = torch.empty(
                        (query_end - query_begin, block_k * 8),
                        dtype=torch.float32,
                        device=logits.device,
                    )
                    live_widths = torch.empty(
                        query_end - query_begin, dtype=torch.int32, device=logits.device
                    )
                    if gather_blocks:
                        gathered = {"gather": (compact, live_widths)}
                done = False
                if make_blocks:
                    done = select_blocks(
                        logits,
                        tile_visible,
                        int(candidate_topk),
                        block_out[output_begin:output_end],
                        block_lens[output_begin:output_end],
                        visible_capacity=int(table.shape[1]) * _PAGE_SIZE,
                        **fused,
                        **gathered,
                    )
                if full_within:
                    blocks = torch.empty(
                        (query_end - query_begin, int(topk) + 1),
                        dtype=torch.int32,
                        device=logits.device,
                    )
                    lens = torch.empty(
                        query_end - query_begin, dtype=torch.int32, device=logits.device
                    )
                    done = select_blocks(
                        logits,
                        tile_visible,
                        int(topk) + 1,
                        blocks,
                        lens,
                        visible_capacity=int(table.shape[1]) * _PAGE_SIZE,
                        **fused,
                        **gathered,
                    )
                elif within:
                    blocks = block_out[output_begin:output_end]
                    lens = block_lens[output_begin:output_end]
                if within and not (gathered and done):
                    _gather_block_logits[
                        (compact.shape[0], triton.cdiv(blocks.shape[1], 256))
                    ](
                        logits,
                        blocks,
                        tile_visible,
                        lens,
                        compact,
                        live_widths,
                        logits.stride(0),
                        blocks.stride(0),
                        compact.stride(0),
                        blocks.shape[1],
                        width,
                        logits,
                        0,
                        0,
                        BLOCKS=256,
                        PACKED=False,
                        num_warps=4,
                    )
                if within:
                    # The block select lists the blocks in ascending order
                    # (rows within blocks are gfx950 only).
                    select_rows(
                        compact,
                        blocks,
                        live_widths,
                        int(topk),
                        row_out[output_begin:output_end],
                        row_lens[output_begin:output_end],
                        ordered=True,
                    )
    if slots is not None:
        # One pass over every selected row writes the caller's slots directly.
        write_global_slots(
            row_out,
            slots.positions,
            slots.requests,
            slots.table,
            slots.ratio,
            slots.pages,
            slots.out,
        )
    return out


def launch_gfx950_logits(
    values,
    scales,
    w,
    cache_2d,
    table,
    visible,
    candidates,
    logits,
    score_chunk_size,
    request_ids,
    packed=None,
    block_max=None,
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        dsv41_index_logits_gfx950,
    )

    dsv41_index_logits_gfx950(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        score_chunk_size,
        request_ids,
        packed,
        block_max,
    )


def launch_gfx1250_logits(
    values,
    scales,
    w,
    cache_2d,
    table,
    visible,
    candidates,
    logits,
    score_chunk_size,
):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        dsv41_index_logits_gfx1250,
    )

    dsv41_index_logits_gfx1250(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        score_chunk_size,
    )


def select_rows_gfx950(
    logits,
    candidates,
    live_widths,
    topk,
    row_out,
    row_lens,
    window=None,
    ordered=False,
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_gfx950,
    )

    launch_gluon_dsv41_index_topk_select_gfx950(
        logits,
        candidates,
        live_widths,
        topk,
        row_out,
        row_lens,
        window=window,
        ordered=ordered,
    )


def split_rows_gfx950(queries, width, topk, device):
    """Parts each of queries rows of width columns splits into when the select
    picks topk of them on device: select_parts_gfx950's count when it is at
    least 5, else 1 (rows split into fewer parts select faster within their
    best blocks)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import select_parts_gfx950

    parts = select_parts_gfx950(queries, width, topk, device)
    return parts if parts >= 5 else 1


def select_blocks_gfx950(
    logits,
    visible,
    candidate_topk,
    block_out,
    block_lens,
    *,
    visible_capacity,
    packed=None,
    block_max=None,
    gather=None,
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_block_select_gfx950,
    )

    return launch_gluon_dsv41_index_block_select_gfx950(
        logits,
        visible,
        candidate_topk,
        block_out,
        block_lens,
        visible_capacity,
        packed,
        block_max,
        gather,
    )


def block_maxima_gfx950(logits, visible, packed):
    """Uninitialized (maxima, counts) buffers for the 8-row block maxima of
    the logits rows with visible counts (logits is the flat buffer of the
    PackedLogits window packed). The grouped scorer writes them, and the block
    select reads them."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import new_block_maxima

    return new_block_maxima(logits, visible, packed)


def select_rows_gfx1250(logits, candidates, live_widths, topk, row_out, row_lens):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_gfx1250,
    )

    launch_gluon_dsv41_index_topk_select_gfx1250(
        logits, candidates, live_widths, topk, row_out, row_lens
    )
