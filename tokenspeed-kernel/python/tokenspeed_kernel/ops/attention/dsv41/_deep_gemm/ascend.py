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

"""Ascend FP4 MQA scoring over TokenSpeed's page-planar index cache."""

import deep_gemm
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend_dense import (
    pack_dense_histories,
)
from tokenspeed_kernel.ops.attention.dsv41._inputs import IndexQueryInput
from tokenspeed_kernel.ops.attention.dsv41._metadata import INDEX_LOGIT_BYTES
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _index_topk_outputs,
    cache_pack,
    write_global_slots,
)
from tokenspeed_kernel.ops.attention.mla._triton.page_table import resolve_group_slot
from tokenspeed_kernel.thirdparty.deep_select import (
    deep_select_alignment,
    deep_select_api,
    is_deep_select_available,
)


def _select(scores, ids, dest, lengths):
    """Write selected logical IDs in position order and pad the tail with -1."""
    k = min(scores.shape[1], dest.shape[1])
    if k == 0:
        return
    values, picks = scores.topk(k, dim=1, sorted=False)
    live = values > -torch.inf
    chosen = picks.int() if ids is None else ids.gather(1, picks.long()).int()
    sentinel = torch.iinfo(torch.int32).max
    ordered = chosen.masked_fill(~live, sentinel).sort(dim=1).values
    dest[:, :k].copy_(ordered.masked_fill(ordered == sentinel, -1))
    lengths.copy_(live.sum(dim=1))


def _pack_queries(q, weights):
    if isinstance(q, IndexQueryInput):
        from tokenspeed_kernel.ops.attention.dsv41 import index_query_rope_quant

        (data, scales), weights = index_query_rope_quant(
            q.values,
            weights,
            q.positions,
            q.cos_sin_cache,
            q.weight_scale,
            torch.bfloat16,
        )
        codes = data.view(torch.int8)
        scales = scales.view(torch.int16).reshape(-1, 2)
        heads = weights.shape[1]
    else:
        tokens, heads, _ = q.shape
        packed = cache_pack(q.reshape(-1, 128), "index", None)
        codes = packed[:, :64].contiguous().view(torch.int8).view(tokens, heads, 64)
        scales = packed[:, 64:].contiguous().view(torch.int16)
    # Ascend MQA reads the logical heads on a 16-byte row stride.
    if weights.stride(0) % 8 or weights.stride(1) != 1:
        aligned = weights.new_zeros((weights.shape[0], (heads + 7) // 8 * 8))
        aligned[:, :heads].copy_(weights)
        weights = aligned[:, :heads]
    return (codes, scales), weights


@triton.jit(do_not_specialize=["S0", "L0", "T0", "T1", "NP", "PAGES"])
def _mask_unselectable_pages(
    S, L, T, S0, L0, T0, T1, NP, PAGES, MASK_FUTURE: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    page = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    end = tl.load(L + row * L0)
    physical = tl.load(T + row * T0 + page * T1, page < PAGES, other=-1)
    hole = ((physical < 0) | (physical >= NP)) & (page * 64 < end)
    needs_mask = hole
    if MASK_FUTURE:
        needs_mask |= (page + 1) * 64 > end
    if tl.sum(((page < PAGES) & needs_mask).to(tl.int32), 0):
        col = page[:, None] * 64 + tl.arange(0, 64)[None, :]
        invalid = hole[:, None]
        if MASK_FUTURE:
            invalid = invalid | (col >= end)
        tl.store(S + row * S0 + col, -float("inf"), (page[:, None] < PAGES) & invalid)


@triton.jit(do_not_specialize=["PAGE_STRIDE", "ROW_STRIDE", "BYTE_STRIDE"])
def _gather_index_blocks(C, BLOCKS, DATA, SCALES, PAGE_STRIDE, ROW_STRIDE, BYTE_STRIDE):
    block = tl.program_id(0).to(tl.int64)
    physical = tl.load(BLOCKS + block).to(tl.int64)
    page = C + (physical // 8) * PAGE_STRIDE
    row = (physical % 8) * 8 + tl.arange(0, 8)
    byte = row[:, None] * 64 + tl.arange(0, 64)[None, :]
    data = tl.load(page + (byte // 68) * ROW_STRIDE + (byte % 68) * BYTE_STRIDE)
    tl.store(
        DATA + block * 512 + tl.arange(0, 8)[:, None] * 64 + tl.arange(0, 64)[None, :],
        data,
    )
    byte = 4096 + row[:, None] * 4 + tl.arange(0, 4)[None, :]
    scales = tl.load(page + (byte // 68) * ROW_STRIDE + (byte % 68) * BYTE_STRIDE)
    tl.store(
        SCALES + block * 32 + tl.arange(0, 8)[:, None] * 4 + tl.arange(0, 4)[None, :],
        scales,
    )


def _candidate_scores(q, weights, cache, physical, active, direct):
    tokens, blocks = physical.shape
    if direct:
        columns = torch.arange(blocks, dtype=torch.int32, device=cache.device)
        # Give each candidate its own logical page. Native sparse metadata
        # requires a strictly increasing, in-range prefix even with padding.
        # Padded slots alias a live candidate and are masked before selection.
        page_table = (physical // 8).int().contiguous()
        indices = (columns * 8 + physical % 8).int().contiguous()
        requests = torch.arange(tokens, dtype=torch.int32, device=cache.device)
        context = active.int() * (blocks * 64)
        # Ascend metadata also holds a snapshot of the selected K. Each layer
        # must read its own cache, even when the candidates are unchanged.
        meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
            context, page_table, requests, 64, indices, torch.int8, 8
        )
        return deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
            (q[0].unsqueeze(1), q[1]), cache.unsqueeze(2), weights, meta, blocks, 8
        )
    # The native sparse reader accepts up to 32 heads and packed page bytes.
    # For other supported inputs, pack only the candidate blocks for this Q.
    width = blocks * 8
    data = cache.new_empty((width, 64))
    scales = cache.new_empty((width, 4))
    _gather_index_blocks[(blocks,)](cache, physical, data, scales, *cache.stride())
    return deep_gemm.fp8_fp4_mqa_logits(
        q,
        (data.view(torch.int8), scales.view(torch.int16)),
        weights,
        torch.zeros_like(active, dtype=torch.int32),
        active.int() * width,
        width,
    )


@triton.jit(do_not_specialize=["COUNT", "CAP", "C0", "T0", "T1", "TC", "NP", "L0", "K"])
def _pack_sparse_candidate_blocks(
    Blocks,
    Table,
    Lengths,
    Logical,
    Pages,
    Indices,
    Requests,
    Contexts,
    Ends,
    LiveRows,
    COUNT,
    CAP,
    C0,
    T0,
    T1,
    TC,
    NP,
    L0,
    K,
    TILE: tl.constexpr,
):
    # Compact valid blocks in ascending order. Only the last causal block
    # can be partial, so one exclusive end describes all selectable rows.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    block = tl.load(Blocks + row * C0 + col, col < COUNT, -1).to(tl.int64)
    prev = tl.load(Blocks + row * C0 + col - 1, (col > 0) & (col < COUNT), -1)
    end = tl.minimum(
        tl.maximum(tl.load(Lengths + row * L0).to(tl.int64), 0), TC.to(tl.int64) * 64
    )
    keep = (
        (col < COUNT)
        & (block >= 0)
        & (block <= (end - 1) // 8)
        & (block != prev)
        & (end > 0)
    )
    page = tl.load(Table + row * T0 + block // 8 * T1, keep, other=-1).to(tl.int64)
    keep &= (page >= 0) & (page < NP)
    rank = tl.cumsum(keep.to(tl.int32), 0)
    blocks = tl.sum(keep.to(tl.int32), 0)
    dst = tl.where(keep, rank - 1, blocks + col - rank)
    dest = row * CAP + dst
    physical = page * 8 + block % 8
    # The native sparse metadata requires in-bounds source pages even for
    # unused columns. DeepSelect's end excludes all of these aliases.
    safe = tl.max(tl.where(keep, physical, 0), 0)
    physical = tl.where(keep, physical, safe)
    tl.store(Logical + dest, tl.where(keep, block, -1), col < CAP)
    tl.store(Pages + dest, (physical // 8).to(tl.int32), col < CAP)
    tl.store(Indices + dest, dst * 8 + (physical % 8).to(tl.int32), col < CAP)
    length = tl.sum(tl.where(keep, tl.minimum(end - block * 8, 8), 0).to(tl.int32), 0)
    active = length > K
    tl.store(Requests + row, row.to(tl.int32))
    tl.store(Contexts + row, tl.where(active, CAP * 64, 0))
    tl.store(Ends + row, tl.where(active, length, 0))
    tl.store(LiveRows + row, length)


def _deepselect_sparse_prefill(
    index_q, weights, cache, table, visible, candidates, rows, lengths, capacity
):
    n, count = candidates.shape
    ordered = candidates.sort(dim=1).values.contiguous()
    # The synthetic sparse page table maps each compact block to one page.
    logical, pages, indices = torch.empty(
        (3, n, capacity), device=table.device, dtype=torch.int32
    ).unbind()
    requests, contexts, ends, live_rows = pages.new_empty((4, n)).unbind()
    _pack_sparse_candidate_blocks[(n,)](
        ordered,
        table,
        visible,
        logical,
        pages,
        indices,
        requests,
        contexts,
        ends,
        live_rows,
        count,
        capacity,
        ordered.stride(0),
        *table.stride(),
        table.size(1),
        cache.size(0),
        visible.stride(0),
        rows.size(1),
        triton.next_power_of_2(capacity),
    )
    q, w = _pack_queries(index_q, weights)
    meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
        contexts, pages, requests, 64, indices, torch.int8, 8
    )
    scores = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (q[0].unsqueeze(1), q[1]), cache.unsqueeze(2), w, meta, capacity, 8
    )
    _deepselect(
        scores,
        ends,
        rows.size(1),
        rows,
        lengths,
        candidate_blocks=logical,
        candidate_counts=live_rows,
    )


def _reindex(
    index_q,
    weights,
    cache,
    table,
    visible,
    candidates,
    rows,
    lengths,
    chunk_size,
    paged,
    workspace_bytes,
    prefill,
):
    count = candidates.size(1)
    if not count:
        return
    # Paged sparse MQA takes a multiple of eight blocks (one 64-row page).
    capacity = (count + 7) // 8 * 8
    direct = paged and weights.size(1) <= 32
    tile = (
        min(chunk_size, max(1, workspace_bytes // (capacity * 8 * 68))) if direct else 1
    )
    native = (
        prefill
        and direct
        and capacity * 8 >= rows.size(1)
        and is_deep_select_available()
    )
    offsets = None if native else torch.arange(8, device=cache.device)
    for start in range(0, len(weights), tile):
        stop = min(start + tile, len(weights))
        if native:
            _deepselect_sparse_prefill(
                index_q[start:stop],
                weights[start:stop],
                cache,
                table[start:stop],
                visible[start:stop],
                candidates[start:stop],
                rows[start:stop],
                lengths[start:stop],
                capacity,
            )
            continue
        end = visible[start:stop].clamp(0, table.size(1) * 64)
        blocks = torch.nn.functional.pad(
            candidates[start:stop].long(), (0, capacity - count), value=-1
        )
        blocks = blocks.sort(dim=1).values
        valid = (blocks >= 0) & (blocks < (end[:, None].long() + 7) // 8)
        valid[:, 1:] &= blocks[:, 1:] != blocks[:, :-1]
        blocks = blocks.masked_fill(~valid, 0)
        pages = table[start:stop].gather(1, blocks // 8).long()
        valid &= (pages >= 0) & (pages < cache.size(0))
        ids = (blocks[:, :, None] * 8 + offsets).flatten(1)
        live = valid.repeat_interleave(8, dim=1) & (ids < end[:, None])
        if count * 8 <= rows.size(1):
            scores = torch.zeros_like(ids, dtype=torch.bfloat16)
        else:
            physical = (pages.clamp(0, cache.size(0) - 1) * 8 + blocks % 8).masked_fill(
                ~valid, -1
            )
            physical = torch.where(
                valid, physical, physical.amax(1, keepdim=True).clamp_min(0)
            )
            active = live.sum(1) > rows.size(1)
            q, w = _pack_queries(index_q[start:stop], weights[start:stop])
            scores = _candidate_scores(q, w, cache, physical, active, direct)
            scores.masked_fill_(~active[:, None], 0)
        _select(
            scores.masked_fill_(~live, -torch.inf),
            ids,
            rows[start:stop],
            lengths[start:stop],
        )


@triton.jit(
    do_not_specialize=[
        "CAP",
        "N",
        "K",
        "PICK_COUNT",
        "VALUE_STRIDE",
        "INDEX_STRIDE",
        "TR",
        "TC",
        "T0",
        "T1",
        "PS",
        "RS",
        "NP",
    ]
)
def _write_sorted_picks(
    Values,
    Picks,
    Dest,
    Counts,
    N,
    K,
    PICK_COUNT,
    VALUE_STRIDE,
    INDEX_STRIDE,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    Logical=None,
    Starts=None,
    CandidateBlocks=None,
    CandidateCounts=None,
    CAP=0,
    SlotOut=None,
    Pos=None,
    Req=None,
    Table=None,
    TR=0,
    TC=0,
    T0=0,
    T1=0,
    PS=0,
    RS=0,
    NP=0,
    RATIO: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    mask = (row[:, None] < N) & (col[None, :] < K)
    read = mask & (col[None, :] < PICK_COUNT)
    value = tl.load(
        Values + row[:, None] * VALUE_STRIDE + col[None, :], read, other=-float("inf")
    )
    pick = tl.load(Picks + row[:, None] * INDEX_STRIDE + col[None, :], read, other=-1)
    live = (pick >= 0) & (value > -float("inf"))
    if Logical is not None:
        start = tl.load(Starts + row, row < N, 0).to(tl.int64)
        page = tl.load(Logical + start[:, None] // 64 + pick // 64, mask & live, 0)
        pick = page * 64 + pick % 64
    if CandidateBlocks is not None:
        count = tl.load(CandidateCounts + row, row < N, 0)
        short = (count <= K)[:, None]
        pick = tl.where(short, col[None, :], pick)
        live = tl.where(short, mask & (col[None, :] < count[:, None]), live)
        block = tl.load(
            CandidateBlocks + row[:, None] * CAP + pick // 8, mask & live, 0
        )
        pick = block * 8 + pick % 8
    count = tl.sum(live.to(tl.int32), 1)
    tl.store(Counts + row, count, row < N)
    dst = Dest + row[:, None] * K
    # A short row can include masked pages interspersed with valid IDs.
    # Compact only if some valid ID lies beyond the output prefix.
    misplaced = live & (col[None, :] >= count[:, None])
    if tl.sum(tl.sum(misplaced.to(tl.int32), 1), 0):
        prefix = tl.cumsum(live.to(tl.int32), 1)
        slot = tl.where(live, prefix - 1, count[:, None] + col[None, :] - prefix)
    else:
        slot = tl.broadcast_to(col[None, :], (ROWS, COLS))
    tl.store(dst + slot, tl.where(live, pick, -1), mask)
    if SlotOut is not None:
        pos = tl.load(Pos + row * PS, row < N, -1).to(tl.int64)
        req = tl.load(Req + row * RS, row < N, -1).to(tl.int64)
        causal = live & (pick < ((pos + 1) // RATIO)[:, None])
        raw = tl.where(causal, pick.to(tl.int64) * RATIO, -1)
        physical = resolve_group_slot(
            Table, raw, req[:, None], TR, TC, T0, T1, 64, RATIO, 1, NP
        )
        tl.store(SlotOut + row[:, None] * K + slot, physical.to(tl.int32), mask)


def _deepselect(
    scores,
    ends,
    k,
    dest,
    counts,
    *,
    logical_pages=None,
    starts=None,
    slots=None,
    candidate_blocks=None,
    candidate_counts=None
):
    # A prefill window can contain fewer keys or blocks than the model's
    # output capacity. Select only available columns and pad the same output.
    pick_count = min(k, scores.shape[1])
    values, picks = deep_select_api().topk(
        scores,
        pick_count,
        end=ends,
        indices_type=torch.int32,
        sorted=False,
        sorted_index=True,
        return_value=True,
        idx_oob_fill_value=-1,
        value_oob_fill_value=-float("inf"),
    )
    # The scan and scatter share the vector core's on-chip buffer. Cap a tile
    # at 4096 entries. index_topk validates row and block capacities (512/2048).
    cols = triton.next_power_of_2(k)
    rows = min(8, 4096 // cols)
    _write_sorted_picks[(triton.cdiv(len(scores), rows),)](
        values,
        picks,
        dest,
        counts,
        len(scores),
        k,
        pick_count,
        values.stride(0),
        picks.stride(0),
        rows,
        cols,
        logical_pages,
        starts,
        CandidateBlocks=candidate_blocks,
        CandidateCounts=candidate_counts,
        CAP=candidate_blocks.size(1) if candidate_blocks is not None else 0,
        **(
            {
                "SlotOut": slots.out,
                "Pos": slots.positions,
                "Req": slots.requests,
                "Table": slots.table,
                "TR": slots.table.size(0),
                "TC": slots.table.size(1),
                "T0": slots.table.stride(0),
                "T1": slots.table.stride(1),
                "PS": slots.positions.stride(0),
                "RS": slots.requests.stride(0),
                "NP": slots.pages,
                "RATIO": slots.ratio,
            }
            if slots is not None
            else {}
        ),
    )


@triton.jit(do_not_specialize=["N", "PAGES", "NP", "S0", "L0", "T0", "T1", "M0"])
def _mask_and_reduce_index_blocks(
    Scores,
    Ends,
    Table,
    Maxima,
    BlockEnds,
    N,
    PAGES,
    NP,
    S0,
    L0,
    T0,
    T1,
    M0,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    tile = tl.program_id(1).to(tl.int64)
    end = tl.load(Ends + row * L0, row < N, other=0)
    block_end = end // 8 + (end % 8 != 0).to(tl.int32)
    if tile == 0:
        tl.store(BlockEnds + row, block_end, row < N)

    page = tile * (COLS // 64) + tl.arange(0, COLS // 64)
    physical = tl.load(
        Table + row[:, None] * T0 + page[None, :] * T1,
        (row[:, None] < N) & (page[None, :] < PAGES),
        other=-1,
    )
    hole = ((physical < 0) | (physical >= NP)) & (page[None, :] * 64 < end[:, None])
    hole = tl.broadcast_to(hole[:, :, None], (ROWS, COLS // 64, 64))
    hole = tl.reshape(hole, (ROWS, COLS))
    col = tile * COLS + tl.arange(0, COLS)
    ptr = Scores + row[:, None] * S0 + col[None, :]
    value = tl.load(ptr, (col[None, :] < end[:, None]) & ~hole, other=-float("inf"))
    # Row selection consumes the same logits and must also skip holes inside its end.
    if tl.sum(tl.sum(hole.to(tl.int32), 1), 0):
        tl.store(ptr, -float("inf"), hole)
    value = tl.reshape(value.to(tl.float32), (ROWS, COLS // 8, 8))
    has_nan = tl.sum((value != value).to(tl.int32), 2) != 0
    maxima = tl.where(has_nan, float("nan"), tl.max(value, 2))
    block = tile * (COLS // 8) + tl.arange(0, COLS // 8)
    newest = block[None, :] == block_end[:, None] - 1
    maxima = tl.where(newest & (maxima > -float("inf")), float("inf"), maxima)
    tl.store(
        Maxima + row[:, None] * M0 + block[None, :],
        maxima,
        (row[:, None] < N) & (block[None, :] < M0),
    )


def _prepare_candidate_blocks(scores, ends, table, num_pages, alignment):
    rows, pages = table.shape
    stride = triton.cdiv(pages * 8, alignment) * alignment
    maxima = scores.new_empty((rows, stride), dtype=torch.float32)
    block_ends = ends.new_empty(rows, dtype=torch.int32)
    _mask_and_reduce_index_blocks[(triton.cdiv(rows, 4), triton.cdiv(stride, 128))](
        scores,
        ends,
        table,
        maxima,
        block_ends,
        rows,
        pages,
        num_pages,
        scores.stride(0),
        ends.stride(0),
        *table.stride(),
        stride,
        4,
        1024,
    )
    return maxima, block_ends


def _select_visible_logits(
    scores, ends, table, num_pages, topk, candidate_topk, out, slots=None
):
    rows, counts, blocks, block_counts = out
    if candidate_topk:
        input_alignment, _ = deep_select_alignment()
        maxima, block_ends = _prepare_candidate_blocks(
            scores, ends, table, num_pages, input_alignment // 4
        )
        _deepselect(maxima, block_ends, candidate_topk, blocks, block_counts)
    else:
        _mask_unselectable_pages[(len(ends), triton.cdiv(table.size(1), 64))](
            scores,
            ends,
            table,
            scores.stride(0),
            ends.stride(0),
            *table.stride(),
            num_pages,
            table.size(1),
            False,
            64,
        )
    _deepselect(scores, ends, topk, rows, counts, slots=slots)


def ascend_deep_gemm_dsv41_index_topk(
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
    slots,
):
    from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import _pack_index_keys

    values = index_q.values if isinstance(index_q, IndexQueryInput) else index_q
    out = _index_topk_outputs(
        values,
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
    if weights.dtype != torch.bfloat16 or process_group is not None:
        raise ValueError("Ascend MQA requires replicated heads and BF16 head weights")
    rows, lengths, blocks, block_lengths = out
    tokens, heads, _ = values.shape
    width = page_table.size(1) * 64
    paged = (
        index_cache.stride()[1:] == (68, 1)
        and index_cache.stride(0) >= 64 * 68
        and index_cache.stride(0) % 4 == 0
        and index_cache.data_ptr() % 4 == 0
        and index_cache.size(0) <= (2**32 - 1) // 64
    )
    runs = index_metadata.history_rows if index_metadata is not None else None
    # Ascend DeepSelect reads only [0, end), even if the score tail is unwritten.
    use_deep_select = (
        bool(tokens and index_cache.size(0))
        and candidate_blocks is None
        and runs is not None
        and 0 < width < 2**23
        and is_deep_select_available()
    )
    native_dense = use_deep_select and paged
    if not native_dense:
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
    if not tokens or not width or not index_cache.size(0):
        if slots is not None:
            slots.out.fill_(-1)
        return out
    # Prefill can use the configured logits budget. Decode retains its graph's
    # original tile size, including when it scores a broadcast page table.
    workspace_bytes = INDEX_LOGIT_BYTES if runs is not None else 32 << 20
    if candidate_blocks is not None:
        _reindex(
            index_q,
            weights,
            index_cache,
            page_table,
            visible_lens,
            candidate_blocks,
            rows,
            lengths,
            query_chunk_size,
            paged,
            workspace_bytes,
            runs is not None,
        )
        if slots is not None:
            write_global_slots(
                rows,
                slots.positions,
                slots.requests,
                slots.table,
                slots.ratio,
                slots.pages,
                slots.out,
            )
        return out

    paged_full = paged and runs is None
    if width > torch.iinfo(torch.int32).max:
        raise ValueError("Ascend MQA history exceeds its int32 length range")
    # The packed data and scales use 68 bytes per key. Absolute K range
    # endpoints passed to DeepGEMM must also fit its int32 interface.
    histories_per_batch = min(
        max(1, workspace_bytes // (width * 68)),
        torch.iinfo(torch.int32).max // width,
    )
    if runs is None:
        runs = (tokens,) if paged_full or page_table.stride(0) == 0 else (1,) * tokens
        histories_per_batch = 1
    tile = min(query_chunk_size, max(1, workspace_bytes // (width * 4)))
    if candidate_topk and not use_deep_select:
        block_ids = torch.arange(width // 8, dtype=torch.int32, device=values.device)[
            None, :
        ]
    base = 0
    for first in range(0, len(runs), histories_per_batch):
        batch = runs[first : first + histories_per_batch]
        count = sum(batch)
        if native_dense:
            keys, starts, stops, select_ends, logical_pages = pack_dense_histories(
                index_cache,
                page_table[base : base + count],
                visible_lens[base : base + count],
                batch,
                None if candidate_topk else block_lengths[base : base + count],
                compact_pages=not candidate_topk,
            )
        elif not paged_full:
            (data, scales), _, origins = _pack_index_keys(
                index_cache, page_table[base : base + count], batch
            )
            keys = data.view(torch.int8), scales.view(torch.int16).view(-1, 2)
        for start in range(base, base + count, tile):
            stop = min(start + tile, base + count)
            q, w = _pack_queries(index_q[start:stop], weights[start:stop])
            if native_dense:
                chunk = slice(start - base, stop - base)
                scores = deep_gemm.fp8_fp4_mqa_logits(
                    q, keys, w, starts[chunk], stops[chunk], width
                )
                chunk_slots = None if slots is None else slots[start:stop]
                if candidate_topk:
                    _select_visible_logits(
                        scores,
                        select_ends[chunk],
                        page_table[start:stop],
                        index_cache.size(0),
                        topk,
                        candidate_topk,
                        tuple(t[start:stop] for t in out),
                        chunk_slots,
                    )
                else:
                    _deepselect(
                        scores,
                        select_ends[chunk],
                        topk,
                        rows[start:stop],
                        lengths[start:stop],
                        logical_pages=logical_pages,
                        starts=starts[chunk],
                        slots=chunk_slots,
                    )
                continue
            ends = visible_lens[start:stop].clamp(0, width).int().contiguous()
            if paged_full:
                table = page_table[start:stop]
                valid_pages = (table >= 0) & (table < index_cache.size(0))
                safe_table = table.masked_fill(~valid_pages, 0).int().contiguous()
                requests = torch.arange(
                    stop - start, dtype=torch.int32, device=values.device
                )
                context = ends[:, None]
                meta = deep_gemm.get_paged_mqa_logits_metadata(
                    context, heads, indices=requests
                )
                scores = deep_gemm.fp8_fp4_paged_mqa_logits(
                    (q[0].unsqueeze(1), q[1]),
                    index_cache.unsqueeze(2),
                    w,
                    context,
                    safe_table,
                    meta,
                    width,
                    indices=requests,
                    use_ascend_kv_layout=False,
                )
            else:
                origins_tile = origins[start - base : stop - base]
                scores = deep_gemm.fp8_fp4_mqa_logits(
                    q, keys, w, origins_tile, origins_tile + ends, width
                )
            table = page_table[start:stop]
            if use_deep_select:
                _select_visible_logits(
                    scores,
                    ends,
                    table,
                    index_cache.size(0),
                    topk,
                    candidate_topk,
                    tuple(t[start:stop] for t in out),
                    None if slots is None else slots[start:stop],
                )
                continue
            pages = table.size(1)
            _mask_unselectable_pages[(stop - start, triton.cdiv(pages, 64))](
                scores,
                ends,
                table,
                scores.stride(0),
                ends.stride(0),
                *table.stride(),
                index_cache.size(0),
                pages,
                True,
                64,
            )
            if candidate_topk:
                maxima = scores.unflatten(-1, (-1, 8)).amax(-1)
                maxima.masked_fill_(
                    (block_ids == (ends[:, None] - 1) // 8) & (maxima > -torch.inf),
                    torch.inf,
                )
                _select(maxima, None, blocks[start:stop], block_lengths[start:stop])
            _select(scores, None, rows[start:stop], lengths[start:stop])
        base += count
    if slots is not None and not use_deep_select:
        write_global_slots(
            rows,
            slots.positions,
            slots.requests,
            slots.table,
            slots.ratio,
            slots.pages,
            slots.out,
        )
    return out
