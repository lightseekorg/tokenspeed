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

"""Packed candidate views and rank-major selection for DCP collectives."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled

# Number of candidate scores processed by one Triton program.
_SCORE_BLOCK_SIZE = 256
# Bound each gather iteration's vector width; larger top-k values use more iterations.
_MAX_GATHER_BLOCK_SIZE = 2048


def candidate_record_width(records: torch.Tensor) -> int:
    """Candidates per row of packed BF16 bytes or interleaved FP32 records."""
    return records.shape[-1] // 6 if records.dtype == torch.uint8 else records.shape[-2]


def _bf16_row_bytes(width: int) -> int:
    # One int32 position and one BF16 score per candidate, aligned for the next row.
    return (6 * width + 3) // 4 * 4


def candidate_record_views(records: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """View position and score matrices in a local or rank-major exchange.

    FP32 records interleave two int32 words. BF16 rows keep all int32 positions
    first so every position stays aligned, then two scores per word.
    """
    if records.dtype == torch.uint8:
        width = candidate_record_width(records)
        offsets = records[..., : 4 * width].view(torch.int32)
        scores = records[..., 4 * width : 6 * width].view(torch.bfloat16)
        return offsets, scores
    return records[..., 0], records[..., 1].view(torch.float32)


def new_candidate_records(
    rows: int, width: int, score_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Allocate packed rows for ``width`` int32 positions and their scores."""
    if score_dtype == torch.bfloat16:
        records = torch.empty(
            (rows, _bf16_row_bytes(width)), device=device, dtype=torch.uint8
        )
        if width % 2:
            records[:, -2:].zero_()
        return records
    return torch.empty((rows, width, 2), device=device, dtype=torch.int32)


def pack_index_candidates(offsets: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Pack positions and scores, reusing the candidate kernel's storage."""
    rows, width = offsets.shape
    same_storage = (
        scores.untyped_storage().data_ptr() == offsets.untyped_storage().data_ptr()
    )
    if scores.dtype == torch.bfloat16:
        row_bytes = _bf16_row_bytes(width)
        if (
            same_storage
            and offsets.stride() == (row_bytes // 4, 1)
            and scores.stride() == (row_bytes // 2, 1)
            and scores.storage_offset() == 2 * (offsets.storage_offset() + width)
        ):
            return offsets.view(torch.uint8).as_strided(
                (rows, row_bytes), (row_bytes, 1)
            )
        packed = new_candidate_records(rows, width, scores.dtype, offsets.device)
        ids, values = candidate_record_views(packed)
        ids.copy_(offsets)
        values.copy_(scores)
        return packed
    if (
        same_storage
        and offsets.stride() == (width * 2, 2)
        and scores.stride() == offsets.stride()
        and scores.storage_offset() == offsets.storage_offset() + 1
    ):
        return offsets.as_strided((rows, width, 2), (width * 2, 2, 1))
    return torch.stack((offsets, scores.view(torch.int32)), dim=-1)


@triton.jit(do_not_specialize=["rows"])
def _extract_rank_major_scores(
    offsets,
    values,
    scores,
    rows,
    ID_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    STEP: tl.constexpr,
    WIDTH: tl.constexpr,
    DEGREE: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source, local = col // WIDTH, col % WIDTH
    base = source.to(tl.int64) * rows + row
    position = tl.load(
        offsets + base * ID_STRIDE + local * STEP, col < DEGREE * WIDTH, other=-1
    )
    score = tl.load(
        values + base * SCORE_STRIDE + local * STEP, col < DEGREE * WIDTH, other=0
    ).to(tl.float32)
    valid = (position >= 0) & (score == score) & (score > -float("inf"))
    tl.store(
        scores + row * DEGREE * WIDTH + col,
        tl.where(valid, score, -float("inf")),
        col < DEGREE * WIDTH,
    )


@triton.jit(do_not_specialize=["rows"])
def _select_through_threshold(
    offsets,
    scores,
    order,
    positions,
    counts,
    rows,
    ID_STRIDE: tl.constexpr,
    STEP: tl.constexpr,
    COLUMNS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # Any exact top-k has the k-th largest score as minimum and keeps all above it.
    row = tl.program_id(0).to(tl.int64)
    threshold = tl.full((), float("inf"), tl.float32)
    for start in range(0, TOPK, TOPK_BLOCK):
        col = start + tl.arange(0, TOPK_BLOCK)
        selected = tl.load(order + row * TOPK + col, col < TOPK, other=-1)
        score = tl.load(
            scores + row * COLUMNS + selected,
            (col < TOPK) & (selected >= 0),
            other=float("inf"),
        )
        threshold = tl.minimum(threshold, tl.min(score, axis=0))
    above = tl.full((), 0, tl.int32)
    for start in range(0, TOPK, TOPK_BLOCK):
        col = start + tl.arange(0, TOPK_BLOCK)
        selected = tl.load(order + row * TOPK + col, col < TOPK, other=-1)
        score = tl.load(
            scores + row * COLUMNS + selected,
            (col < TOPK) & (selected >= 0),
            other=-float("inf"),
        )
        above += tl.sum((score > threshold).to(tl.int32))
    # Keep scores above it plus the first ties, in candidate order, so all ranks agree.
    count = tl.full((), 0, tl.int32)
    tied = tl.full((), 0, tl.int32)
    for start in range(0, COLUMNS, BLOCK):
        col = start + tl.arange(0, BLOCK)
        score = tl.load(
            scores + row * COLUMNS + col, col < COLUMNS, other=-float("inf")
        )
        tie = (col < COLUMNS) & (score == threshold)
        tie_rank = tied + tl.cumsum(tie.to(tl.int32), axis=0) - 1
        keep = ((score > threshold) | (tie & (tie_rank < TOPK - above))) & (
            score > -float("inf")
        )
        source, local = col // WIDTH, col % WIDTH
        base = source.to(tl.int64) * rows + row
        position = tl.load(offsets + base * ID_STRIDE + local * STEP, keep, other=-1)
        slot = count + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(positions + row * TOPK + slot, position, keep)
        count += tl.sum(keep.to(tl.int32))
        tied += tl.sum(tie.to(tl.int32))
    for start in range(0, TOPK, TOPK_BLOCK):
        col = start + tl.arange(0, TOPK_BLOCK)
        tl.store(positions + row * TOPK + col, -1, (col >= count) & (col < TOPK))
    tl.store(counts + row, count)


def rank_major_scores(records: torch.Tensor) -> torch.Tensor:
    """Unpack FP32 or BF16 records to FP32 merge scores, invalid ones set to -inf."""
    offsets, values = candidate_record_views(records)
    degree, rows, width = offsets.shape
    scores = torch.empty(
        (rows, degree * width), device=records.device, dtype=torch.float32
    )
    if rows:
        enable_pdl = pdl_enabled()
        _extract_rank_major_scores[
            (rows, triton.cdiv(degree * width, _SCORE_BLOCK_SIZE))
        ](
            offsets,
            values,
            scores,
            rows,
            ID_STRIDE=offsets.stride(1),
            SCORE_STRIDE=values.stride(1),
            STEP=offsets.stride(2),
            WIDTH=width,
            DEGREE=degree,
            BLOCK=_SCORE_BLOCK_SIZE,
            ENABLE_PDL=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return scores


def select_through_threshold(
    records: torch.Tensor, scores: torch.Tensor, order: torch.Tensor, *, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k positions from any exact top-k ``order`` of
    ``scores`` (:func:`rank_major_scores` of ``records``).

    Keeps every candidate scoring above the k-th largest score and, among the
    candidates tied at it, the first ones in candidate order. Returns int32
    [rows, topk] positions in candidate order with -1 after the valid ones,
    and int32 [rows] counts of valid positions.
    """
    offsets, _ = candidate_record_views(records)
    _, rows, width = offsets.shape
    positions = torch.empty((rows, topk), device=records.device, dtype=torch.int32)
    counts = torch.empty((rows,), device=records.device, dtype=torch.int32)
    if rows:
        enable_pdl = pdl_enabled()
        _select_through_threshold[(rows,)](
            offsets,
            scores,
            order,
            positions,
            counts,
            rows,
            ID_STRIDE=offsets.stride(1),
            STEP=offsets.stride(2),
            COLUMNS=scores.shape[1],
            WIDTH=width,
            TOPK=topk,
            TOPK_BLOCK=triton.next_power_of_2(min(topk, _MAX_GATHER_BLOCK_SIZE)),
            BLOCK=_MAX_GATHER_BLOCK_SIZE,
            ENABLE_PDL=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return positions, counts


def merge_packed_index_candidates(
    records: torch.Tensor, *, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select global logical positions from rank-major candidate records.

    The contiguous records keep the collective's source-rank layout. Filtering
    and selection use the same rank/candidate order as a row-major exchange.
    Every KVP rank must select the same candidates from the same records, but
    ``torch.topk`` may keep different tied candidates on identical inputs
    (ROCm does), so only its k-th largest score is used and
    :func:`select_through_threshold` redoes the selection from it.
    Returns int32 [rows, topk] positions in candidate order and [rows] counts;
    padding is -1.
    """
    scores = rank_major_scores(records)
    order = torch.topk(scores, topk, dim=-1).indices
    return select_through_threshold(records, scores, order, topk=topk)
