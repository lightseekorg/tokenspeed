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

"""Candidate pool of a DFlash2 Domino corrector over a vocabulary-parallel head.

A token ranks by its best logit over a request's block slots. Every shard
keeps its own ``pool`` best columns, the ranks gather them, and each rank
keeps the ``pool`` best of what it gathered. Equal ranks go to the lower token
id, which makes the two-stage pool the whole vocabulary's ``pool`` best, in id
order.

Both selections are radix selects spread over chunks of a request's
candidates: one kernel per 8-bit digit of the logits' sortable bits stores
each chunk's digit counts, and a last kernel finds the ``pool``-th best key
from them and packs each chunk's members behind those of earlier chunks.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["domino_merge_pool", "domino_shard_pool"]

_CHUNK = 1024


def _key_passes(dtype: torch.dtype) -> int:
    """8-bit digits that order logits of ``dtype`` widened to FP32; widened
    BF16 has zero low halves."""
    return 2 if dtype == torch.bfloat16 else 4


@triton.jit
def _sortable(x, PASSES: tl.constexpr):
    """The top ``8 * PASSES`` bits of an int32 that orders as FP32 ``x``."""
    bits = x.to(tl.int32, bitcast=True)
    return (bits ^ ((bits >> 31) & 0x7FFFFFFF)) >> (32 - 8 * PASSES)


@triton.jit
def _digit(key, P: tl.constexpr, PASSES: tl.constexpr):
    """Digit ``P`` of ``key`` from the top, as a bin in ``[0, 256)``."""
    if P == 0:
        return (key >> 8 * (PASSES - 1)) + 128
    return (key >> 8 * (PASSES - 1 - P)) & 255


@triton.jit
def _floor(
    counts_ptr,
    chunks,
    chunk,
    count,
    DONE: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """The ``count``-th largest key down to digit ``DONE``, from the chunks'
    digit counts ``[PASSES, chunks, 256]``.

    Returns the key with zero lower digits, how many keys sharing its top
    digits rank, and how many keys of chunks before ``chunk`` rank above it
    or share its top digits.
    """
    bins = tl.arange(0, 256)
    rows = tl.arange(0, CHUNKS)
    floor = 0
    above_before = 0
    equal_before = 0
    for p in tl.static_range(DONE):
        tile = tl.load(
            counts_ptr + (p * chunks + rows[:, None]) * 256 + bins[None, :],
            mask=rows[:, None] < chunks,
            other=0,
        )
        hist = tl.sum(tile, 0)
        above = tl.sum(hist, 0) - tl.cumsum(hist, 0)
        hit = (above < count) & (above + hist >= count)
        d = tl.max(tl.where(hit, bins, 0), 0)
        count -= tl.sum(tl.where(bins == d, above, 0), 0)
        before = tl.where(rows[:, None] < chunk, tile, 0)
        above_before += tl.sum(tl.where(bins[None, :] > d, before, 0))
        equal_before = tl.sum(tl.where(bins[None, :] == d, before, 0))
        if p == 0:
            floor = (d - 128) << 8 * (PASSES - 1)
        else:
            floor += d << 8 * (PASSES - 1 - p)
    return floor, count, above_before, equal_before


@triton.jit
def _count_digits_kernel(
    keys_ptr,
    n,
    counts_ptr,
    count,
    P: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    req = tl.program_id(0)
    chunk = tl.program_id(1)
    chunks = tl.num_programs(1)
    counts_ptr += req * PASSES * chunks * 256
    floor, _, _, _ = _floor(counts_ptr, chunks, chunk, count, P, PASSES, CHUNKS)
    lane = chunk * CHUNK + tl.arange(0, CHUNK)
    live = lane < n
    key = tl.load(keys_ptr + req * n + lane, mask=live)
    prefix = live & (key >> 8 * (PASSES - P) == floor >> 8 * (PASSES - P))
    hist = tl.histogram(_digit(key, P, PASSES), 256, mask=prefix)
    tl.store(counts_ptr + (P * chunks + chunk) * 256 + tl.arange(0, 256), hist)


@triton.jit
def _store_keys(key, lane, live, keys_ptr, n, counts_ptr, PASSES: tl.constexpr):
    """Store a chunk's keys and its counts of their top digits."""
    req = tl.program_id(0)
    chunk = tl.program_id(1)
    chunks = tl.num_programs(1)
    tl.store(keys_ptr + req * n + lane, key, mask=live)
    hist = tl.histogram(_digit(key, 0, PASSES), 256, mask=live)
    counts_ptr += (req * PASSES * chunks + chunk) * 256
    tl.store(counts_ptr + tl.arange(0, 256), hist)


@triton.jit
def _places(
    keys_ptr,
    n,
    counts_ptr,
    count,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """Which of this chunk's keys rank among the ``count`` largest, and the
    rank of each in id order."""
    req = tl.program_id(0)
    chunk = tl.program_id(1)
    chunks = tl.num_programs(1)
    counts_ptr += req * PASSES * chunks * 256
    floor, need, above_before, equal_before = _floor(
        counts_ptr, chunks, chunk, count, PASSES, PASSES, CHUNKS
    )
    lane = chunk * CHUNK + tl.arange(0, CHUNK)
    live = lane < n
    key = tl.load(keys_ptr + req * n + lane, mask=live)
    equal = live & (key == floor)
    first = equal_before + tl.cumsum(equal.to(tl.int32), 0) <= need
    take = (live & (key > floor)) | (equal & first)
    before = above_before + tl.minimum(equal_before, need)
    return lane, take, before + tl.cumsum(take.to(tl.int32), 0) - 1


@triton.jit
def _shard_keys_kernel(
    logits_ptr,
    logits_stride,
    columns,
    keys_ptr,
    counts_ptr,
    SLOTS: tl.constexpr,
    CHUNK: tl.constexpr,
    PASSES: tl.constexpr,
):
    lane = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    live = lane < columns
    rows = logits_ptr + tl.program_id(0) * SLOTS * logits_stride + lane
    best = tl.load(rows, mask=live, other=float("-inf")).to(tl.float32)
    for s in tl.static_range(1, SLOTS):
        logit = tl.load(rows + s * logits_stride, mask=live, other=float("-inf"))
        best = tl.maximum(best, logit.to(tl.float32))
    key = _sortable(best, PASSES)
    _store_keys(key, lane, live, keys_ptr, columns, counts_ptr, PASSES)


@triton.jit
def _shard_select_kernel(
    logits_ptr,
    logits_stride,
    columns,
    vocab_start,
    keys_ptr,
    counts_ptr,
    out_ptr,
    out_stride,
    SLOTS: tl.constexpr,
    POOL: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    lane, take, place = _places(
        keys_ptr, columns, counts_ptr, POOL, PASSES, CHUNK, CHUNKS
    )
    req = tl.program_id(0)
    rows = logits_ptr + req * SLOTS * logits_stride + lane
    out = out_ptr + req * out_stride + place
    for s in tl.static_range(SLOTS):
        logit = tl.load(rows + s * logits_stride, mask=take)
        tl.store(out + s * POOL, logit.to(tl.float32), mask=take)
    tl.store(out + SLOTS * POOL, (lane + vocab_start).to(tl.float32), mask=take)


def _count_digits(keys, counts, count, passes, chunks):
    bs, n = keys.shape
    for p in range(1, passes):
        _count_digits_kernel[(bs, chunks)](
            keys,
            n,
            counts,
            count,
            P=p,
            PASSES=passes,
            CHUNK=_CHUNK,
            CHUNKS=triton.next_power_of_2(chunks),
            num_warps=4,
        )


def domino_shard_pool(
    logits: torch.Tensor,
    slots: int,
    columns: int,
    vocab_start: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Each request's ``pool`` best columns of a vocabulary shard, packed for
    the ranks' gather.

    Args:
        logits: ``[bs * slots, >= columns]`` logits with unit column stride;
            request ``b`` owns rows ``b * slots`` onward.
        slots: Rows per request.
        columns: Leading columns of each row that the shard owns.
        vocab_start: Token id of the shard's first column.
        out: FP32 ``[bs, (slots + 1) * pool]`` with unit column stride: each
            slot's logits at the kept columns, then their token ids, all in id
            order.

    Returns:
        ``out``.
    """
    bs, width = out.shape
    pool = width // (slots + 1)
    assert logits.shape[0] == bs * slots and logits.stride(1) == 1
    assert out.dtype == torch.float32 and out.stride(1) == 1
    assert width == (slots + 1) * pool and pool <= columns <= logits.shape[1]
    passes = _key_passes(logits.dtype)
    chunks = triton.cdiv(columns, _CHUNK)
    keys = torch.empty((bs, columns), dtype=torch.int32, device=out.device)
    counts = torch.empty(
        (bs, passes, chunks, 256), dtype=torch.int32, device=out.device
    )
    grid = (bs, chunks)
    _shard_keys_kernel[grid](
        logits,
        logits.stride(0),
        columns,
        keys,
        counts,
        SLOTS=slots,
        CHUNK=_CHUNK,
        PASSES=passes,
        num_warps=4,
    )
    _count_digits(keys, counts, pool, passes, chunks)
    _shard_select_kernel[grid](
        logits,
        logits.stride(0),
        columns,
        vocab_start,
        keys,
        counts,
        out,
        out.stride(0),
        SLOTS=slots,
        POOL=pool,
        PASSES=passes,
        CHUNK=_CHUNK,
        CHUNKS=triton.next_power_of_2(chunks),
        num_warps=4,
    )
    return out


@triton.jit
def _gathered_rows(gathered_ptr, rank_stride, req_stride, lane, POOL: tl.constexpr):
    """Each candidate's first-slot logit in rows ``domino_shard_pool`` packed."""
    rank = lane // POOL
    return (
        gathered_ptr + tl.program_id(0) * req_stride + rank * rank_stride + lane % POOL
    )


@triton.jit
def _merge_keys_kernel(
    gathered_ptr,
    rank_stride,
    req_stride,
    keys_ptr,
    counts_ptr,
    SLOTS: tl.constexpr,
    POOL: tl.constexpr,
    CANDIDATES: tl.constexpr,
    CHUNK: tl.constexpr,
    PASSES: tl.constexpr,
):
    lane = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    live = lane < CANDIDATES
    rows = _gathered_rows(gathered_ptr, rank_stride, req_stride, lane, POOL)
    best = tl.load(rows, mask=live, other=float("-inf"))
    for s in tl.static_range(1, SLOTS):
        best = tl.maximum(
            best, tl.load(rows + s * POOL, mask=live, other=float("-inf"))
        )
    key = _sortable(best, PASSES)
    _store_keys(key, lane, live, keys_ptr, CANDIDATES, counts_ptr, PASSES)


@triton.jit
def _merge_select_kernel(
    gathered_ptr,
    rank_stride,
    req_stride,
    keys_ptr,
    counts_ptr,
    ids_ptr,
    scores_ptr,
    SLOTS: tl.constexpr,
    POOL: tl.constexpr,
    CANDIDATES: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    lane, take, place = _places(
        keys_ptr, CANDIDATES, counts_ptr, POOL, PASSES, CHUNK, CHUNKS
    )
    req = tl.program_id(0)
    rows = _gathered_rows(gathered_ptr, rank_stride, req_stride, lane, POOL)
    ids = tl.load(rows + SLOTS * POOL, mask=take)
    tl.store(ids_ptr + req * POOL + place, ids.to(tl.int64), mask=take)
    scores = scores_ptr + req * SLOTS * POOL + place
    for s in tl.static_range(SLOTS):
        tl.store(scores + s * POOL, tl.load(rows + s * POOL, mask=take), mask=take)


def domino_merge_pool(
    gathered: torch.Tensor,
    logits_dtype: torch.dtype,
    ids: torch.Tensor,
    scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each request's ``pool`` best candidates of every rank's shard pool.

    Args:
        gathered: ``[ranks, bs, (slots + 1) * pool]`` FP32 rows that
            ``domino_shard_pool`` packed, with unit last stride.
        logits_dtype: The dtype of the logits the shards packed.
        ids: Contiguous int64 ``[bs, pool]`` output: the candidates' token ids,
            in id order.
        scores: Contiguous FP32 ``[bs, slots, pool]`` output: each slot's
            logits at them.

    Returns:
        ``ids`` and ``scores``.
    """
    ranks, bs, width = gathered.shape
    _, slots, pool = scores.shape
    assert width == (slots + 1) * pool and gathered.stride(2) == 1
    assert ids.shape == (bs, pool) and ids.is_contiguous()
    assert scores.shape[0] == bs and scores.is_contiguous()
    passes = _key_passes(logits_dtype)
    candidates = ranks * pool
    chunks = triton.cdiv(candidates, _CHUNK)
    keys = torch.empty((bs, candidates), dtype=torch.int32, device=ids.device)
    counts = torch.empty(
        (bs, passes, chunks, 256), dtype=torch.int32, device=ids.device
    )
    grid = (bs, chunks)
    strides = (gathered.stride(0), gathered.stride(1))
    _merge_keys_kernel[grid](
        gathered,
        *strides,
        keys,
        counts,
        SLOTS=slots,
        POOL=pool,
        CANDIDATES=candidates,
        CHUNK=_CHUNK,
        PASSES=passes,
        num_warps=4,
    )
    _count_digits(keys, counts, pool, passes, chunks)
    _merge_select_kernel[grid](
        gathered,
        *strides,
        keys,
        counts,
        ids,
        scores,
        SLOTS=slots,
        POOL=pool,
        CANDIDATES=candidates,
        PASSES=passes,
        CHUNK=_CHUNK,
        CHUNKS=triton.next_power_of_2(chunks),
        num_warps=4,
    )
    return ids, scores
