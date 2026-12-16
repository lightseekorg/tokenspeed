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

"""Compact owned Index-K pages without changing logical selection positions."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    candidate_record_views,
    new_candidate_records,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled


@triton.jit(
    do_not_specialize=["ROWS", "COLS", "STRIDE", "OUT_COLS", "QUERY_GROUP_SIZE"]
)
def _compact_bounded(
    Table,
    Requests,
    Causal,
    Pages,
    Positions,
    Lengths,
    Overflow,
    # Runtime, unspecialized batch geometry: every batch shape shares one binary.
    ROWS,
    COLS,
    STRIDE,
    OUT_COLS,
    QUERY_GROUP_SIZE,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # Keep only the first OUT_COLS valid pages: Lengths covers them, Overflow the rest.
    row = tl.program_id(0).to(tl.int64)
    req = tl.load(Requests + row)
    length = tl.load(Causal + row)
    # Share the last query's pages, but count only this query's visible tokens.
    last = (row // QUERY_GROUP_SIZE + 1) * QUERY_GROUP_SIZE - 1
    page_length = tl.maximum(tl.load(Causal + last), 0)
    end = tl.minimum(COLS, page_length // PAGE + (page_length % PAGE != 0))
    end = tl.where((req >= 0) & (req < ROWS), end, 0)
    table = Table + req.to(tl.int64) * STRIDE
    found = 0
    visible_pages = 0
    tokens = 0
    for start in range(0, end, BLOCK):
        col = start + tl.arange(0, BLOCK)
        page = tl.load(table + col, mask=col < end, other=-1)
        valid = page > 0
        index = found + tl.cumsum(valid.to(tl.int32), axis=0) - 1
        stored = valid & (index < OUT_COLS)
        tl.store(Pages + row * OUT_COLS + index, page, mask=stored)
        tl.store(Positions + row * OUT_COLS + index, col, mask=stored)
        visible = tl.maximum(0, tl.minimum(PAGE, length - col * PAGE))
        tokens += tl.sum(tl.where(stored, visible.to(tl.int32), 0), axis=0)
        if Overflow is not None:
            visible_pages += tl.sum((valid & (visible > 0)).to(tl.int32), axis=0)
        found += tl.sum(valid.to(tl.int32), axis=0)
    tl.store(Lengths + row, tokens)
    if Overflow is not None:
        tl.store(Overflow + row, tl.maximum(visible_pages - OUT_COLS, 0))


@triton.jit
def _mask_block(
    Logits,
    Positions,
    Causal,
    row,
    start,
    length,
    WIDTH,
    STRIDE,
    COL_STRIDE,
    COLS,
    PAGE: tl.constexpr,
    INITIAL: tl.constexpr,
    LOCAL: tl.constexpr,
    MASK_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = start + tl.arange(0, BLOCK)
    valid = (col < WIDTH) & (col < length)
    page = tl.load(Positions + row * COLS + col // PAGE, mask=valid, other=-1)
    logical = page * PAGE + col % PAGE
    causal = tl.load(Causal + row)
    score = tl.load(
        Logits + row * STRIDE + col * COL_STRIDE, mask=valid, other=-float("inf")
    )
    finite = (score == score) & (tl.abs(score) != float("inf"))
    score = tl.where(finite, score, -float("inf"))
    forced = (logical < INITIAL) | (logical >= causal - LOCAL)
    score = tl.where(valid & forced, float("inf"), score)
    tl.store(
        Logits + row * STRIDE + col * COL_STRIDE,
        tl.where(valid, score, -float("inf")),
        mask=(col < WIDTH) & (MASK_TAIL | valid),
    )


@triton.jit(do_not_specialize=["WIDTH", "STRIDE", "COL_STRIDE", "COLS"])
def _mask_scores(
    Logits,
    Positions,
    Lengths,
    Causal,
    # Table and logits geometry follows the batch; runtime so every batch
    # shape shares one binary.
    WIDTH,
    STRIDE,
    COL_STRIDE,
    COLS,
    PAGE: tl.constexpr,
    INITIAL: tl.constexpr,
    LOCAL: tl.constexpr,
    MASK_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Lengths + row)
    if MASK_TAIL:
        # Full-width selection reads the tail: initialize it, even on an empty replay.
        _mask_block(
            Logits,
            Positions,
            Causal,
            row,
            tl.program_id(1) * BLOCK,
            length,
            WIDTH,
            STRIDE,
            COL_STRIDE,
            COLS,
            PAGE,
            INITIAL,
            LOCAL,
            MASK_TAIL,
            BLOCK,
        )
    else:
        # Selection never reads the tail; a replay-fixed grid strides the valid prefix.
        for start in range(
            tl.program_id(1) * BLOCK, length, tl.num_programs(1) * BLOCK
        ):
            _mask_block(
                Logits,
                Positions,
                Causal,
                row,
                start,
                length,
                WIDTH,
                STRIDE,
                COL_STRIDE,
                COLS,
                PAGE,
                INITIAL,
                LOCAL,
                MASK_TAIL,
                BLOCK,
            )


# Table columns one bounded-compaction program reads per iteration.
_COMPACT_BLOCK = 1024


def _launch_compact_bounded(
    table: torch.Tensor,
    requests: torch.Tensor,
    causal_lens: torch.Tensor,
    page_size: int,
    pages: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    overflow: torch.Tensor | None,
    query_group_size: int,
) -> None:
    """Compact each row's pages into ``pages`` / ``positions`` (``[rows,
    columns]``, zero-filled by the caller), at most ``columns`` per row."""
    enable_pdl = pdl_enabled()
    _compact_bounded[(requests.numel(),)](
        table,
        requests,
        causal_lens,
        pages,
        positions,
        lengths,
        overflow,
        table.shape[0],
        table.shape[1],
        table.stride(0),
        pages.shape[1],
        query_group_size,
        page_size,
        _COMPACT_BLOCK,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def compact_index_pages(
    table: torch.Tensor,
    requests: torch.Tensor,
    causal_lens: torch.Tensor,
    page_size: int,
    *,
    query_group_size: int,
    columns: int | None = None,
    overflow: torch.Tensor | None = None,
    fill: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return compact physical pages, logical page positions and local lengths.

    Consecutive groups of ``query_group_size`` rows belong to one request in
    causal order. Each row lists the last query's pages but retains its own
    visible length. Table entries <= 0 are absent pages. Outputs have fixed
    shapes for CUDA graph replay.

    With ``columns`` the outputs are ``[rows, columns]`` instead of the
    table's width: a row keeps its first ``columns`` pages, its length counts
    only their tokens, and ``overflow`` (an optional ``[rows]`` int32 output)
    receives the number of pages it left out, zero when they all fit. Without
    ``columns`` (decode's static width) the outputs keep the table's width.
    One binary serves every table and output width. The kernel reads a row
    only up to its causal length, so a decode table sized for a long context
    costs the history it holds.

    Without ``fill`` (table-width outputs only) the outputs past each row's
    listed pages are left unset, for consumers that never read past them.
    """
    if query_group_size < 1 or requests.numel() % query_group_size:
        raise ValueError("compact index pages require complete positive query groups")
    if columns is None:
        if overflow is not None:
            raise ValueError("only pages compacted to columns can overflow")
        columns = table.shape[1]
    elif columns <= 0:
        raise ValueError(f"compact index pages need columns > 0, got {columns}")
    elif not fill:
        raise ValueError("only table-width pages are left unset")
    rows = requests.numel()
    allocate = torch.zeros if fill else torch.empty
    pages = allocate((rows, columns), device=table.device, dtype=torch.int32)
    positions = allocate((rows, columns), device=table.device, dtype=torch.int32)
    lengths = torch.empty((rows, 1), device=table.device, dtype=torch.int32)
    if overflow is not None and (
        overflow.shape != (rows,)
        or overflow.dtype != torch.int32
        or not overflow.is_contiguous()
    ):
        raise ValueError("overflow must be a contiguous [rows] int32 tensor")
    _launch_compact_bounded(
        table,
        requests,
        causal_lens,
        page_size,
        pages,
        positions,
        lengths,
        overflow,
        query_group_size,
    )
    return pages, positions, lengths


# Scores per iteration; the prefix mask has few programs per row, so it loads wider.
_TAIL_MASK_BLOCK = 256
_PREFIX_MASK_BLOCK = 1024


def _launch_mask_scores(
    logits: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    causal_lens: torch.Tensor,
    page_size: int,
    initial_tokens: int,
    local_tokens: int,
    *,
    mask_tail: bool,
    programs: int,
    block: int,
    num_warps: int = 4,
) -> None:
    """Launch ``programs`` mask programs per row, ``block`` scores at a time."""
    enable_pdl = pdl_enabled()
    _mask_scores[(logits.shape[0], programs)](
        logits,
        positions,
        lengths,
        causal_lens,
        logits.shape[1],
        logits.stride(0),
        logits.stride(1),
        positions.shape[1],
        page_size,
        initial_tokens,
        local_tokens,
        mask_tail,
        block,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def mask_index_scores(
    logits: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    causal_lens: torch.Tensor,
    page_size: int,
    initial_tokens: int,
    local_tokens: int,
    *,
    mask_tail: bool,
) -> None:
    """Mark mandatory windows; mask the tail only for full-width consumers."""
    rows = logits.shape[0]
    if mask_tail:
        block = _TAIL_MASK_BLOCK
        programs = triton.cdiv(logits.shape[1], block)
    else:
        # Size the grid to the device, not the width; static shapes keep replay valid.
        block = _PREFIX_MASK_BLOCK
        target = triton.cdiv(8 * current_platform().sm_count, max(rows, 1))
        programs = min(max(target, 1), triton.cdiv(logits.shape[1], block))
    _launch_mask_scores(
        logits,
        positions,
        lengths,
        causal_lens,
        page_size,
        initial_tokens,
        local_tokens,
        mask_tail=mask_tail,
        programs=programs,
        block=block,
    )


@triton.jit(
    do_not_specialize=[
        "WIDTH",
        "LOGIT_STRIDE",
        "LOGIT_COL_STRIDE",
        "COLS",
        "OFFSET_STRIDE",
        "VALUE_STRIDE",
        "SCORE_STRIDE",
    ]
)
def _gather_candidates(
    Offsets,
    Logits,
    Positions,
    Lengths,
    Values,
    Logical,
    Scores,
    TOPK: tl.constexpr,
    # Table and logits geometry follows the batch; runtime so every batch
    # shape shares one binary.
    LOGIT_STRIDE,
    LOGIT_COL_STRIDE,
    WIDTH,
    COLS,
    OFFSET_STRIDE,
    VALUE_STRIDE,
    SCORE_STRIDE,
    ID_STRIDE: tl.constexpr,
    STEP: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    offset = tl.load(Offsets + row * OFFSET_STRIDE + col, mask=col < TOPK, other=-1)
    end = WIDTH
    if Lengths is not None:
        end = tl.minimum(end, tl.load(Lengths + row))
    valid = (col < TOPK) & (offset >= 0) & (offset < end)
    if Values is None:
        score = tl.load(
            Logits + row * LOGIT_STRIDE + offset * LOGIT_COL_STRIDE,
            mask=valid,
            other=-float("inf"),
        )
    else:
        score = tl.load(
            Values + row * VALUE_STRIDE + col, mask=valid, other=-float("inf")
        )
    page = tl.load(Positions + row * COLS + offset // PAGE, mask=valid, other=-1)
    valid = valid & (score > -float("inf"))
    logical = page * PAGE + offset % PAGE
    tl.store(
        Logical + row * ID_STRIDE + col * STEP,
        tl.where(valid, logical, -1),
        mask=col < TOPK,
    )
    tl.store(
        Scores + row * SCORE_STRIDE + col * STEP,
        tl.where(valid, score, -float("inf")),
        mask=col < TOPK,
    )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def candidate_topk_offsets(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Select unsorted candidate offsets, padding short rows with -1.

    Scores must already mask invalid/NaN candidates to -inf. Equal-score
    ordering is unspecified; candidate gathering removes masked selections.
    """
    offsets = torch.topk(
        scores, min(topk, scores.shape[1]), dim=-1, sorted=False
    ).indices
    if offsets.shape[1] < topk:
        offsets = torch.nn.functional.pad(
            offsets, (0, topk - offsets.shape[1]), value=-1
        )
    return offsets


def gather_index_candidates(
    offsets: torch.Tensor,
    logits: torch.Tensor,
    positions: torch.Tensor,
    page_size: int,
    *,
    lengths: torch.Tensor | None = None,
    selected_scores: torch.Tensor | None = None,
    scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map local offsets to logical positions and scores in the logits dtype.

    Optional lengths bound reads when the logits tail is uninitialized.
    Optional selected_scores reuse values already returned by the selector.
    The two outputs share packed records for candidate exchange,
    unless ``scores_out`` (``[rows, topk]`` with contiguous rows, such
    as a collective's send buffer) takes the scores: the positions are then
    their own contiguous int32 matrix and ``scores_out`` is returned.
    """
    if scores_out is None:
        logical, scores_out = candidate_record_views(
            new_candidate_records(*offsets.shape, logits.dtype, offsets.device)
        )
    else:
        logical = torch.empty(offsets.shape, device=offsets.device, dtype=torch.int32)
    enable_pdl = pdl_enabled()
    _gather_candidates[(offsets.shape[0], triton.cdiv(offsets.shape[1], 256))](
        offsets,
        logits,
        positions,
        lengths,
        selected_scores,
        logical,
        scores_out,
        offsets.shape[1],
        logits.stride(0),
        logits.stride(1),
        logits.shape[1],
        positions.shape[1],
        offsets.stride(0),
        0 if selected_scores is None else selected_scores.stride(0),
        scores_out.stride(0),
        logical.stride(0),
        logical.stride(1),
        page_size,
        256,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return logical, scores_out
