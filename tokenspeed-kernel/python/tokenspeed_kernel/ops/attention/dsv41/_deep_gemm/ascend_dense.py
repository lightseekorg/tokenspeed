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

"""Prepare hole-free per-request K ranges for Ascend dense MQA and DeepSelect."""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize=["PAGES", "NP", "T0", "T1"])
def _dense_page_map(Table, Prefix, Logical, PAGES, NP, T0, T1, TILE: tl.constexpr):
    history = tl.program_id(0).to(tl.int64)
    # Negative entries encode the number of preceding live pages as ~prefix.
    preceding = 0
    for start in range(tl.cdiv(PAGES, TILE)):
        p = start * TILE + tl.arange(0, TILE)
        page = tl.load(Table + history * T0 + p.to(tl.int64) * T1, p < PAGES, -1)
        live = (page >= 0) & (page < NP)
        rank = preceding + tl.cumsum(live.to(tl.int32), 0) - live.to(tl.int32)
        tl.store(
            Prefix + history * (PAGES + 1) + p, tl.where(live, rank, ~rank), p < PAGES
        )
        tl.store(Logical + history * PAGES + rank, p, live)
        preceding += tl.sum(live.to(tl.int32), 0)
    tl.store(Prefix + history * (PAGES + 1) + PAGES, preceding)


@triton.jit(do_not_specialize=["PAGES", "NP", "T0", "T1", "C0"])
def _load_dense_index_pages(Cache, Table, Prefix, Data, Scales, PAGES, NP, T0, T1, C0):
    page_idx = tl.program_id(0).to(tl.int64)
    history = page_idx // PAGES
    page = page_idx % PAGES
    physical = tl.load(Table + history * T0 + page * T1).to(tl.int64)
    if Prefix is None:
        # Block top-k uses logical offsets even for pages after a hole.
        rank = page
        live = (physical >= 0) & (physical < NP)
    else:
        rank = tl.load(Prefix + history * (PAGES + 1) + page)
        live = rank >= 0
    dest = history * PAGES + rank
    # A page is 64 rows of 64 E2M1 bytes followed by 64 packed scale words.
    word = tl.arange(0, 1024)
    row = tl.arange(0, 64)
    if live:
        # The caller checks the byte pointer and page stride for word alignment.
        # An imported storage can start unaligned even when its field is aligned.
        src = Cache.to(tl.pointer_type(tl.int32)) + physical * C0
        tl.store(Data + dest * 1024 + word, tl.load(src + word))
        tl.store(Scales + dest * 64 + row, tl.load(src + 1024 + row))
    elif Prefix is None:
        tl.store(Data + dest * 1024 + word, 0)
        tl.store(Scales + dest * 64 + row, 0x7F7F7F7F)


@triton.jit(do_not_specialize=["N", "PAGES", "RUN", "L0"])
def _dense_mqa_ranges(
    Lengths,
    Origins,
    Prefix,
    Starts,
    Stops,
    Ends,
    BlockCounts,
    N,
    PAGES,
    RUN,
    L0,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    live = row < N
    if Origins is None:
        history = row // RUN
    else:
        history = tl.load(Origins + row, live, 0).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(Lengths + row * L0, live, 0), 0), PAGES * 64)
    if Prefix is not None:
        rank = tl.load(Prefix + history * (PAGES + 1) + end // 64, live, 0)
        end = tl.where(rank < 0, (~rank) * 64, rank * 64 + end % 64)
    start = history * PAGES * 64
    tl.store(Starts + row, start, live)
    tl.store(Stops + row, start + end, live)
    tl.store(Ends + row, end, live)
    if BlockCounts is not None:
        tl.store(BlockCounts + row, 0, live)


def pack_dense_histories(cache, table, lengths, runs, block_counts, *, compact_pages):
    """Return packed K, absolute MQA bounds, relative top-k ends and inverse page IDs.

    Consecutive query rows in each run share one page table. Keep every valid
    page in logical order. For block selection, preserve holes at their original
    offsets; otherwise compact them and return inverse page IDs. Page zero is valid.
    """
    n, pages = table.shape
    histories = len(runs)
    run = runs[0]
    origins = None
    if all(count == run for count in runs):
        tables = table[::run]
    else:
        tables = []
        origins = lengths.new_empty((n,), dtype=torch.int32)
        first = 0
        for i, count in enumerate(runs):
            tables.append(table[first : first + 1])
            origins[first : first + count].fill_(i)
            first += count
        tables = torch.cat(tables)
    prefix = logical = None
    if compact_pages:
        prefix = lengths.new_empty((histories, pages + 1), dtype=torch.int32)
        logical = lengths.new_empty((histories, pages), dtype=torch.int32)
        _dense_page_map[(histories,)](
            tables, prefix, logical, pages, cache.size(0), *tables.stride(), 128
        )
    total = histories * pages * 64
    data = cache.new_empty((total, 64), dtype=torch.int8)
    scales = lengths.new_empty((total,), dtype=torch.int32)
    _load_dense_index_pages[(histories * pages,)](
        cache,
        tables,
        prefix,
        data.view(torch.int32),
        scales,
        pages,
        cache.size(0),
        *tables.stride(),
        cache.stride(0) // 4
    )
    starts, stops, ends = lengths.new_empty((3, n), dtype=torch.int32).unbind()
    _dense_mqa_ranges[(triton.cdiv(n, 128),)](
        lengths,
        origins,
        prefix,
        starts,
        stops,
        ends,
        block_counts,
        n,
        pages,
        run,
        lengths.stride(0),
        128,
    )
    return (data, scales.view(torch.int16).view(-1, 2)), starts, stops, ends, logical
