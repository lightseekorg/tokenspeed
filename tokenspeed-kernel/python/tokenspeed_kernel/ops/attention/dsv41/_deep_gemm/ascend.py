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

import os

import deep_gemm
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend_dense import (
    pack_dense_histories,
)
from tokenspeed_kernel.ops.attention.dsv41._inputs import IndexQueryInput
from tokenspeed_kernel.ops.attention.dsv41._metadata import (
    INDEX_LOGIT_BYTES,
    index_logit_rows,
)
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
    require_ascend_deep_select,
)

# Ascend DeepSelect takes strictly fewer than 2M columns per score row.
_DEEPSELECT_COLUMN_LIMIT = 2 * 1024 * 1024
_FUSE_INDEX = os.getenv("TOKENSPEED_DSV41_ASCEND_DECODE_FUSION") == "1"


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


def _pack_queries(q, weights, *, decode=False):
    if isinstance(q, IndexQueryInput):
        from tokenspeed_kernel.ops.attention.dsv41 import index_query_rope_quant

        if decode and _FUSE_INDEX:
            from tokenspeed_kernel.thirdparty.ascend.index_query import (
                can_fuse_index_query,
                fused_index_query,
            )

            if can_fuse_index_query(q, weights):
                (codes, scales), scaled = fused_index_query(
                    q.values, weights, q.positions, q.cos_sin_cache, q.weight_scale
                )
                return (
                    codes.view(torch.int8),
                    scales.view(torch.int16).view(-1, 2),
                ), scaled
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


@triton.jit(
    do_not_specialize=["PAGES", "CACHE_PAGES", "ROW_STRIDE", "COL_STRIDE", "LEN_STRIDE"]
)
def _prepare_paged_mqa_inputs(
    Table,
    Lengths,
    OrderedRequestIds,
    SafeTable,
    Ends,
    RequestIds,
    RowHasHole,
    PAGES,
    CACHE_PAGES,
    ROW_STRIDE,
    COL_STRIDE,
    LEN_STRIDE,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Lengths + row * LEN_STRIDE).to(tl.int64)
    end = tl.minimum(tl.maximum(length, 0), PAGES * 64)
    tl.store(Ends + row, end)
    if OrderedRequestIds is None:
        request = row
    else:
        request = tl.load(OrderedRequestIds + row)
        # The scheduler reads the last length in each adjacent request run.
        # Give padding its own ID so it cannot truncate live requests.
        request = tl.where((end > 0) & (request >= 0), request, -2147483648 + row)
    tl.store(RequestIds + row, request)
    active_pages = (end + 63) // 64
    num_chunks = (active_pages + TILE - 1) // TILE
    has_hole = tl.zeros((), dtype=tl.int32)
    offs = tl.arange(0, TILE)
    for chunk in range(0, num_chunks):
        page = chunk * TILE + offs
        in_bounds = page < PAGES
        physical = tl.load(
            Table + row * ROW_STRIDE + page.to(tl.int64) * COL_STRIDE,
            in_bounds,
            other=0,
        )
        valid = (physical >= 0) & (physical < CACHE_PAGES)
        safe = tl.where(valid, physical, 0)
        tl.store(SafeTable + row * PAGES + page, safe, in_bounds)
        hole = in_bounds & (page.to(tl.int64) * 64 < end) & (~valid)
        has_hole = has_hole | (tl.sum(hole.to(tl.int32), 0) != 0).to(tl.int32)
    tl.store(RowHasHole + row, has_hole)


def _paged_mqa_inputs(table, lengths, cache_pages, ordered_request_ids=None):
    # _prepare_paged_mqa_inputs validates active pages [0, cdiv(end, 64)) and
    # replaces holes with page 0; zero-initializing safe_table keeps inactive
    # tail columns and end == 0 rows at valid page 0 (cached once per step in
    # index_metadata.paged). Keep the original table for excluding holes before
    # logical selection.
    rows, pages = table.shape
    safe_table = torch.zeros((rows, pages), dtype=torch.int32, device=table.device)
    ends = safe_table.new_empty(rows)
    requests = safe_table.new_empty(rows)
    row_has_hole = safe_table.new_empty(rows)
    tile = 2048
    _prepare_paged_mqa_inputs[(rows,)](
        table,
        lengths,
        ordered_request_ids,
        safe_table,
        ends,
        requests,
        row_has_hole,
        pages,
        cache_pages,
        *table.stride(),
        lengths.stride(0),
        tile,
    )
    return safe_table, ends, requests, row_has_hole


def _cached_paged_mqa_inputs(
    table, lengths, cache_pages, ordered_request_ids, index_metadata
):
    if index_metadata is None:
        return _paged_mqa_inputs(table, lengths, cache_pages, ordered_request_ids)
    key = (
        "inputs",
        torch.npu.current_stream(table.device).npu_stream,
        cache_pages,
        table.data_ptr(),
        table.shape,
        table.stride(),
        lengths.data_ptr(),
        lengths.shape,
        lengths.stride(),
        (
            None
            if ordered_request_ids is None
            else (
                ordered_request_ids.data_ptr(),
                ordered_request_ids.shape,
                ordered_request_ids.stride(),
            )
        ),
    )
    saved = index_metadata.paged.get(key)
    if saved is None:
        inputs = _paged_mqa_inputs(table, lengths, cache_pages, ordered_request_ids)
        index_metadata.paged[key] = (table, lengths, ordered_request_ids, inputs)
        return inputs
    return saved[3]


def _cached_paged_mqa_meta(ends, heads, requests, index_metadata):
    context = ends[:, None]
    if index_metadata is None:
        return context, deep_gemm.get_paged_mqa_logits_metadata(
            context, heads, indices=requests
        )
    key = (
        "meta",
        torch.npu.current_stream(ends.device).npu_stream,
        heads,
        ends.data_ptr(),
        ends.shape,
        requests.data_ptr(),
        requests.shape,
    )
    saved = index_metadata.paged.get(key)
    if saved is None:
        meta = deep_gemm.get_paged_mqa_logits_metadata(context, heads, indices=requests)
        index_metadata.paged[key] = (ends, requests, context, meta)
        return context, meta
    return saved[2], saved[3]


@triton.jit
def _mask_index_page_tile(
    S, T, row, page, end, S0, T0, T1, NP, PAGES, MASK_FUTURE: tl.constexpr
):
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


@triton.jit(do_not_specialize=["S0", "L0", "T0", "T1", "NP", "PAGES"])
def _mask_unselectable_pages(
    S,
    L,
    T,
    S0,
    L0,
    T0,
    T1,
    NP,
    PAGES,
    MASK_FUTURE: tl.constexpr,
    TILE: tl.constexpr,
    Latest=None,
    RowHasHole=None,
):
    row = tl.program_id(0).to(tl.int64)
    first_page = tl.program_id(1).to(tl.int64) * TILE
    has_hole = True if RowHasHole is None else (tl.load(RowHasHole + row) != 0)
    if Latest is not None:
        if tl.program_id(1) == 0:
            end = tl.load(L + row * L0).to(tl.int64)
            # An eight-key block belongs to one page. Resolve that page before
            # reading its score: another shard can mask its logits concurrently.
            last = tl.maximum(end - 1, 0)
            page = last // 64
            physical = tl.load(
                T + row * T0 + page * T1, (end > 0) & (page < PAGES), other=-1
            )
            col = last // 8 * 8 + tl.arange(0, 8)
            values = tl.load(
                S + row * S0 + col,
                (physical >= 0) & (physical < NP) & (col < end),
                other=-float("inf"),
            ).to(tl.float32)
            best = tl.max(values, 0)
            has_nan = tl.sum((values != values).to(tl.int32), 0) != 0
            latest = tl.where(
                has_nan,
                float("nan"),
                tl.where(best > -float("inf"), float("inf"), best),
            )
            tl.store(Latest + row, latest)
    if MASK_FUTURE:
        end = tl.load(L + row * L0).to(tl.int64)
        # The generic TopK path consumes the full logits width.
        pages = first_page + tl.arange(0, TILE)
        _mask_index_page_tile(S, T, row, pages, end, S0, T0, T1, NP, PAGES, True)
    else:
        if has_hole:
            end = tl.load(L + row * L0).to(tl.int64)
            # DeepSelect reads only [0, end). Check interior holes through the
            # last visible page, even when a replay grows beyond the capture length.
            visible_pages = tl.minimum(PAGES, (tl.maximum(end, 0) + 63) // 64)
            for first in range(first_page, visible_pages, tl.num_programs(1) * TILE):
                pages = first + tl.arange(0, TILE)
                _mask_index_page_tile(
                    S, T, row, pages, end, S0, T0, T1, NP, PAGES, False
                )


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


@triton.jit(do_not_specialize=["N", "CAP", "C0", "L0", "BC0", "K"])
def _sparse_validated_bounds(
    Blocks,
    BlockCounts,
    ClampedEnds,
    Ends,
    LiveRows,
    N,
    CAP,
    C0,
    L0,
    BC0,
    K,
    TILE: tl.constexpr,
):
    # Validated candidates are already strictly increasing, unique, in-range,
    # non-hole block IDs from Full MQA's DeepSelect. Only the last valid block
    # can be partially causal, so live_rows is O(1) per query row.
    row = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    mask = row < N
    cnt = tl.load(BlockCounts + row * BC0, mask, other=0).to(tl.int64)
    cnt = tl.minimum(tl.maximum(cnt, 0), CAP.to(tl.int64))
    end = tl.load(ClampedEnds + row * L0, mask, other=0).to(tl.int64)
    has_blocks = mask & (cnt > 0) & (end > 0)
    last_col = tl.maximum(cnt - 1, 0)
    last_block = tl.load(Blocks + row * C0 + last_col, has_blocks, other=-1).to(
        tl.int64
    )
    last_causal_block = (end - 1) // 8
    tail_tokens = (end - 1) % 8 + 1
    tail_missing = tl.where(
        has_blocks & (last_block == last_causal_block), 8 - tail_tokens, 0
    )
    length = tl.where(has_blocks, cnt * 8 - tail_missing, 0).to(tl.int32)
    active = length > K
    tl.store(Ends + row, tl.where(active, length, 0), mask)
    tl.store(LiveRows + row, length, mask)


@triton.jit(do_not_specialize=["COUNT", "CAP", "C0", "T0", "T1", "TC", "NP", "L0", "K"])
def _pack_sparse_candidate_blocks_real(
    Blocks,
    Table,
    Lengths,
    Logical,
    Indices,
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
    # Compact valid unique non-hole logical block IDs in ascending order while
    # keeping real page-table block IDs so DeepGEMM shares K across a request's
    # consecutive queries.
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
    logical_val = tl.where(keep, block, -1).to(tl.int32)
    tl.store(Logical + dest, logical_val, col < CAP)
    tl.store(Indices + dest, tl.where(keep, block, 0).to(tl.int32), col < CAP)
    length = tl.sum(tl.where(keep, tl.minimum(end - block * 8, 8), 0).to(tl.int32), 0)
    active = length > K
    tl.store(Ends + row, tl.where(active, length, 0))
    tl.store(LiveRows + row, length)


def _sparse_candidate_geometry(
    cache,
    table,
    visible,
    candidates,
    topk,
    capacity,
    paged_mqa,
    ordered_request_ids=None,
    index_metadata=None,
):
    n, count = candidates.shape
    if paged_mqa:
        safe_table, clamped_ends, requests, _ = _cached_paged_mqa_inputs(
            table, visible, cache.size(0), ordered_request_ids, index_metadata
        )
        validated = (
            index_metadata.validated_candidates.get(
                (candidates.data_ptr(), candidates.shape, candidates.stride())
            )
            if index_metadata is not None
            and count == capacity
            and candidates.is_contiguous()
            else None
        )
        if (
            validated is not None
            and validated[2] == (table.data_ptr(), table.shape, table.stride())
            and validated[3] == (visible.data_ptr(), visible.shape, visible.stride())
        ):
            _, block_counts, _, _ = validated
            ends, live_rows = safe_table.new_empty((2, n)).unbind()
            tile = 64
            _sparse_validated_bounds[(triton.cdiv(n, tile),)](
                candidates,
                block_counts,
                clamped_ends,
                ends,
                live_rows,
                n,
                capacity,
                candidates.stride(0),
                clamped_ends.stride(0),
                block_counts.stride(0),
                topk,
                tile,
            )
            meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                ends, safe_table, requests, 64, candidates, torch.int8, 8
            )
            return candidates, None, None, ends, live_rows, meta
        ordered = candidates.sort(dim=1).values.contiguous()
        logical, indices = torch.empty(
            (2, n, capacity), device=table.device, dtype=torch.int32
        ).unbind()
        ends, live_rows = safe_table.new_empty((2, n)).unbind()
        _pack_sparse_candidate_blocks_real[(n,)](
            ordered,
            table,
            visible,
            logical,
            indices,
            ends,
            live_rows,
            count,
            capacity,
            ordered.stride(0),
            *table.stride(),
            table.size(1),
            cache.size(0),
            visible.stride(0),
            topk,
            triton.next_power_of_2(capacity),
        )
        meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
            ends, safe_table, requests, 64, indices, torch.int8, 8
        )
        return logical, None, None, ends, live_rows, meta
    ordered = candidates.sort(dim=1).values.contiguous()
    # The non-paged fallback gathers each compact block directly from cache.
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
        topk,
        triton.next_power_of_2(capacity),
    )
    return logical, pages, indices, ends, live_rows, None


def _deepselect_sparse(
    index_q,
    weights,
    cache,
    table,
    visible,
    candidates,
    rows,
    lengths,
    capacity,
    paged_mqa,
    index_metadata,
    *,
    decode,
    ordered_request_ids=None,
    slots=None,
    empty_block_counts=None,
):
    topk = rows.size(1)
    reuse = (
        paged_mqa
        and index_metadata is not None
        and index_metadata.immutable_index_keys.get(id(cache)) is cache
    )
    if reuse:
        # Owners can share a page table but have different key values.
        # Pack once per owner and stream. Each layer still supplies its own Q.
        key = (
            id(cache),
            torch.npu.current_stream(cache.device).npu_stream,
            topk,
            tuple(
                (t.data_ptr(), t.shape, t.stride())
                for t in (table, visible, candidates)
            ),
            (
                None
                if ordered_request_ids is None
                else (
                    ordered_request_ids.data_ptr(),
                    ordered_request_ids.shape,
                    ordered_request_ids.stride(),
                )
            ),
        )
        saved = index_metadata.sparse.get(key)
    else:
        saved = None
    if saved is None:
        geometry = _sparse_candidate_geometry(
            cache,
            table,
            visible,
            candidates,
            topk,
            capacity,
            paged_mqa,
            ordered_request_ids=ordered_request_ids,
            index_metadata=index_metadata,
        )
        if reuse:
            # Keep the candidate view alive so its address cannot be recycled.
            index_metadata.sparse[key] = (candidates, geometry)
    else:
        _, geometry = saved
    logical, pages, indices, ends, live_rows, meta = geometry
    q, w = _pack_queries(index_q, weights, decode=decode and paged_mqa)
    if paged_mqa:
        scores = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
            (q[0].unsqueeze(1), q[1]), cache.unsqueeze(2), w, meta, capacity, 8
        )
    else:
        physical = pages.to(torch.int64) * 8 + indices % 8
        scores = _candidate_scores(q, w, cache, physical, ends > 0, False)
    _deepselect(
        scores,
        ends,
        rows.size(1),
        rows,
        lengths,
        slots=slots,
        candidate_blocks=logical,
        candidate_counts=live_rows,
        decode=decode and paged_mqa,
        empty_block_counts=empty_block_counts,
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
    prefill,
    index_metadata,
    slots=None,
    empty_block_counts=None,
):
    count = candidates.size(1)
    if not count:
        return False
    # Paged sparse MQA takes a multiple of eight blocks (one 64-row page).
    capacity = (count + 7) // 8 * 8
    direct = paged and weights.size(1) <= 32
    tile = chunk_size if direct else 1
    if prefill:
        tile = min(tile, max(1, INDEX_LOGIT_BYTES // (capacity * 8 * 68)))
        use_deep_select = is_deep_select_available()
    else:
        # Decode requires the same native selection contract in Full and Reindex.
        require_ascend_deep_select()
        use_deep_select = True
    ordered_request_ids = (
        index_metadata.source.acquire()[2]
        if direct
        and not prefill
        and index_metadata is not None
        and index_metadata.source is not None
        else None
    )
    offsets = None if use_deep_select else torch.arange(8, device=cache.device)
    for start in range(0, len(weights), tile):
        stop = min(start + tile, len(weights))
        if use_deep_select:
            _deepselect_sparse(
                index_q[start:stop],
                weights[start:stop],
                cache,
                table[start:stop],
                visible[start:stop],
                candidates[start:stop],
                rows[start:stop],
                lengths[start:stop],
                capacity,
                direct,
                index_metadata,
                decode=not prefill,
                ordered_request_ids=(
                    None
                    if ordered_request_ids is None
                    else ordered_request_ids[start:stop]
                ),
                slots=None if slots is None else slots[start:stop],
                empty_block_counts=(
                    None
                    if empty_block_counts is None
                    else empty_block_counts[start:stop]
                ),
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
    return use_deep_select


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
    EmptyBlockCounts=None,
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
    if EmptyBlockCounts is not None:
        tl.store(EmptyBlockCounts + row, 0, row < N)
    if SlotOut is not None:
        pos = tl.load(Pos + row * PS, row < N, -1).to(tl.int64)
        req = tl.load(Req + row * RS, row < N, -1).to(tl.int64)
        causal = live & (pick < ((pos + 1) // RATIO)[:, None])
        # Picks already index compressed rows, one per entry of a 64-row page.
        logical = tl.where(causal, pick.to(tl.int64), -1)
        physical = resolve_group_slot(
            Table, logical, req[:, None], TR, TC, T0, T1, 64, 1, 1, NP
        ).to(tl.int32)
    dst = row[:, None] * K
    if tl.min(tl.where(row < N, count, K), 0) == K:
        # DeepSelect returns increasing IDs. A full row can be stored contiguously.
        tl.store(Dest + dst + col[None, :], pick, mask)
        if SlotOut is not None:
            tl.store(SlotOut + dst + col[None, :], physical, mask)
    else:
        # A short row can have -inf scores interspersed with its live IDs.
        prefix = tl.cumsum(live.to(tl.int32), 1)
        slot = tl.where(live, prefix - 1, count[:, None] + col[None, :] - prefix)
        tl.store(Dest + dst + slot, tl.where(live, pick, -1), mask)
        if SlotOut is not None:
            tl.store(SlotOut + dst + slot, physical, mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "K",
        "PICK_COUNT",
        "VALUE_STRIDE",
        "INDEX_STRIDE",
        "CAP",
        "TR",
        "TC",
        "T0",
        "T1",
        "PS",
        "RS",
        "NP",
    ]
)
def _write_sorted_picks_1d(
    Values,
    Picks,
    Dest,
    Counts,
    N,
    K,
    PICK_COUNT,
    VALUE_STRIDE,
    INDEX_STRIDE,
    COLS: tl.constexpr,
    CandidateBlocks,
    CandidateCounts,
    CAP,
    SlotOut,
    Pos,
    Req,
    Table,
    TR,
    TC,
    T0,
    T1,
    PS,
    RS,
    NP,
    EmptyBlockCounts,
    RATIO: tl.constexpr,
    HAS_CAND: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    UNIT_T1: tl.constexpr,
    HAS_EMPTY_BC: tl.constexpr,
    FULL_WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, COLS)
    mask = col < K
    read = mask & (col < PICK_COUNT)
    if FULL_WIDTH:
        # The allocation has K columns. Individual rows can still be short.
        value = tl.load(Values + row * VALUE_STRIDE + col)
        pick = tl.load(Picks + row * INDEX_STRIDE + col)
    else:
        value = tl.load(Values + row * VALUE_STRIDE + col, read, other=-float("inf"))
        pick = tl.load(Picks + row * INDEX_STRIDE + col, read, other=-1)
    live = (pick >= 0) & (value > -float("inf"))
    if HAS_CAND:
        cc = tl.load(CandidateCounts + row)
        short = cc <= K
        pick = tl.where(short, col, pick)
        live = tl.where(short, mask & (col < cc), live)
        cb_base = CandidateBlocks + row * CAP
        if FULL_WIDTH:
            ix = tl.where(live, pick >> 3, 0)
            # Decode has at most 2048 candidate blocks. Read the row in
            # contiguous bursts, then resolve selected blocks on chip.
            j = tl.arange(0, 2048)
            cand = tl.load(cb_base + j, j < CAP, other=0)
            block = tl.gather(cand, ix, axis=0)
        else:
            block = tl.load(cb_base + (pick >> 3), mask & live, other=0)
        pick = (block << 3) | (pick & 7)
    count = tl.sum(live.to(tl.int32), 0)
    tl.store(Counts + row, count)
    if HAS_EMPTY_BC:
        tl.store(EmptyBlockCounts + row, 0)
    if HAS_SLOTS:
        pos = tl.load(Pos + row * PS).to(tl.int64)
        req = tl.load(Req + row * RS).to(tl.int64)
        causal_lim = tl.maximum((pos + 1) // RATIO, 0)
        req_ok = (req >= 0) & (req < TR)
        t_col = pick >> 6
        if FULL_WIDTH:
            # Do the wide division once per row, then compare vector IDs in int32.
            limit = tl.minimum(causal_lim, 2147483647).to(tl.int32)
            causal = (pick < limit) | (causal_lim > 2147483647)
        else:
            causal = pick.to(tl.int64) < causal_lim
        valid = live & req_ok & causal & (t_col >= 0) & (t_col < TC)
        t_base = Table + tl.where(req_ok, req, 0) * T0
        if FULL_WIDTH:
            # Redirect invalid lanes to a safe address and keep the valid mask
            # on the result. Neither the row count nor padding semantics change.
            ix_page = tl.where(valid, t_col, 0)
            if causal_lim <= 131072:
                # Up to 2048 pages of 64 compressed positions per row.
                j_page = tl.arange(0, 2048)
                pages = tl.load(t_base + j_page, j_page < TC, other=0)
                page = tl.gather(pages, ix_page, axis=0)
            else:
                page = tl.load(t_base + ix_page)
        elif UNIT_T1:
            page = tl.load(t_base + t_col, valid, other=-1)
        else:
            page = tl.load(t_base + t_col.to(tl.int64) * T1, valid, other=-1)
        valid &= (page >= 1) & (page < NP)
        physical = tl.where(valid, (page << 6) | (pick & 63), -1)
    dst = Dest + row * K
    if count == K:
        if FULL_WIDTH:
            tl.store(dst + col, pick)
            if HAS_SLOTS:
                tl.store(SlotOut + row * K + col, physical)
        else:
            tl.store(dst + col, pick, mask)
            if HAS_SLOTS:
                tl.store(SlotOut + row * K + col, physical, mask)
    else:
        prefix = tl.cumsum(live.to(tl.int32), 0)
        slot = tl.where(live, prefix - 1, count + col - prefix)
        tl.store(dst + slot, tl.where(live, pick, -1), mask)
        if HAS_SLOTS:
            tl.store(SlotOut + row * K + slot, physical, mask)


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
    candidate_counts=None,
    empty_block_counts=None,
    decode=False,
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
    if (
        decode
        and _FUSE_INDEX
        and logical_pages is None
        and len(scores)
        and cols <= 2048
    ):
        has_cand = candidate_blocks is not None
        has_slots = slots is not None
        _write_sorted_picks_1d[(len(scores),)](
            values,
            picks,
            dest,
            counts,
            len(scores),
            k,
            pick_count,
            values.stride(0),
            picks.stride(0),
            cols,
            candidate_blocks if has_cand else dest,
            candidate_counts if has_cand else counts,
            candidate_blocks.size(1) if has_cand else 0,
            slots.out if has_slots else dest,
            slots.positions if has_slots else counts,
            slots.requests if has_slots else counts,
            slots.table if has_slots else dest,
            slots.table.size(0) if has_slots else 0,
            slots.table.size(1) if has_slots else 0,
            slots.table.stride(0) if has_slots else 0,
            slots.table.stride(1) if has_slots else 0,
            slots.positions.stride(0) if has_slots else 0,
            slots.requests.stride(0) if has_slots else 0,
            slots.pages if has_slots else 0,
            empty_block_counts if empty_block_counts is not None else counts,
            RATIO=slots.ratio if has_slots else 1,
            HAS_CAND=has_cand,
            HAS_SLOTS=has_slots,
            UNIT_T1=(slots.table.stride(1) == 1) if has_slots else True,
            HAS_EMPTY_BC=empty_block_counts is not None,
            FULL_WIDTH=(
                has_slots
                and k == pick_count == cols
                and slots.table.stride(1) == 1
                and slots.table.numel() > 0
                and (not has_cand or 0 < candidate_blocks.size(1) <= 2048)
            ),
        )
        return
    # Each decode row resolves its own physical page table. A small verify
    # batch has enough independent rows to give each one a vector core.
    rows = (
        1
        if slots is not None and len(scores) <= 64 and cols <= 512
        else min(8, 4096 // cols)
    )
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
        EmptyBlockCounts=empty_block_counts,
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


def _prepare_candidate_blocks(
    scores, ends, table, num_pages, alignment_bytes, row_has_hole=None
):
    from tokenspeed_kernel.thirdparty.ascend.candidate_blocks import candidate_block_max

    rows, pages = table.shape
    width = pages * 64
    if scores.dtype != torch.bfloat16 or scores.stride(1) != 1:
        raise ValueError(
            "Ascend candidate reduction requires BF16 logits with contiguous columns"
        )
    if scores.shape[0] != rows or scores.shape[1] < width:
        raise ValueError("Candidate logits must cover the supplied page table")
    # DeepSelect only reads [0, counts[row]); the graph can reserve a wider row.
    blocks = width // 8
    alignment = alignment_bytes // scores.element_size()
    stride = triton.cdiv(blocks, alignment) * alignment
    maxima = scores.new_empty((rows, stride))
    counts = ends.new_empty(triton.cdiv(rows, 4) * 4, dtype=torch.int32)
    latest = scores.new_empty(rows, dtype=torch.float32)
    _mask_unselectable_pages[(rows, min(8, triton.cdiv(pages, 64)))](
        scores,
        ends,
        table,
        scores.stride(0),
        ends.stride(0),
        *table.stride(),
        num_pages,
        pages,
        False,
        64,
        Latest=latest,
        RowHasHole=row_has_hole,
    )
    candidate_block_max(
        scores[:, :width], ends.contiguous(), latest, maxima[:, :blocks], counts
    )
    return maxima, counts[:rows]


def _select_visible_logits(
    scores,
    ends,
    table,
    num_pages,
    topk,
    candidate_topk,
    out,
    slots=None,
    index_metadata=None,
    visible=None,
    row_has_hole=None,
    decode=False,
):
    rows, counts, blocks, block_counts = out
    if candidate_topk:
        input_alignment, _ = deep_select_alignment()
        maxima, block_ends = _prepare_candidate_blocks(
            scores, ends, table, num_pages, input_alignment, row_has_hole=row_has_hole
        )
        _deepselect(maxima, block_ends, candidate_topk, blocks, block_counts)
        if (
            index_metadata is not None
            and visible is not None
            and blocks.is_contiguous()
            and blocks.size(1) % 8 == 0
        ):
            index_metadata.validated_candidates[
                (blocks.data_ptr(), blocks.shape, blocks.stride())
            ] = (
                blocks,
                block_counts,
                (table.data_ptr(), table.shape, table.stride()),
                (visible.data_ptr(), visible.shape, visible.stride()),
            )
    else:
        shards = min(8, triton.cdiv(table.size(1), 64))
        _mask_unselectable_pages[(len(ends), shards)](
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
            RowHasHole=row_has_hole,
        )
    _deepselect(
        scores,
        ends,
        topk,
        rows,
        counts,
        slots=slots,
        empty_block_counts=block_counts if not candidate_topk else None,
        decode=decode,
    )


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
    use_deep_select = False
    if tokens and index_cache.size(0) and width and candidate_blocks is None:
        if runs is None:
            if width >= _DEEPSELECT_COLUMN_LIMIT:
                raise ValueError(
                    f"Ascend Full decode requires fewer than {_DEEPSELECT_COLUMN_LIMIT} "
                    f"logit columns per query for DeepSelect, got {width}"
                )
            # Ascend Full decode uses bounded rows and needs both values and IDs.
            # Fail before allocating or scoring the full logits matrix.
            require_ascend_deep_select()
            use_deep_select = True
        else:
            use_deep_select = (
                width < _DEEPSELECT_COLUMN_LIMIT and is_deep_select_available()
            )
    # Full decode scores paged K in place. DeepSelect consumes those logits
    # under the same per-query visible bounds as dense prefill logits.
    native_dense = use_deep_select and paged and runs is not None
    paged_reindex = (
        candidate_blocks is not None
        and paged
        and (runs is None or is_deep_select_available())
        and blocks.size(1) == 0
        and bool(
            tokens
            and width
            and index_cache.size(0)
            and candidate_blocks.size(1)
            and weights.size(1) <= 32
        )
    )
    # Paged Full and paged direct Reindex write every output row (including
    # zeroing block_lengths for Reindex), so skip redundant pre-fill launches.
    if not ((use_deep_select and paged) or paged_reindex):
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
    if not tokens or not width or not index_cache.size(0):
        if slots is not None:
            slots.out.fill_(-1)
        return out
    if candidate_blocks is not None:
        fused_slots = _reindex(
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
            runs is not None,
            index_metadata,
            slots=slots,
            empty_block_counts=block_lengths if paged_reindex else None,
        )
        if slots is not None and not fused_slots:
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
    if runs is not None:
        histories_per_batch = min(
            max(1, INDEX_LOGIT_BYTES // (width * 68)),
            torch.iinfo(torch.int32).max // width,
        )
        tile = min(
            query_chunk_size, index_logit_rows(width, budget_bytes=INDEX_LOGIT_BYTES)
        )
    else:
        tile = query_chunk_size
        runs = (tokens,) if paged_full or page_table.stride(0) == 0 else (1,) * tokens
        histories_per_batch = 1
    if candidate_topk and not use_deep_select:
        block_ids = torch.arange(width // 8, dtype=torch.int32, device=values.device)[
            None, :
        ]
    ordered_request_ids = (
        index_metadata.source.acquire()[2]
        if paged_full and index_metadata is not None
        else None
    )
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
            q, w = _pack_queries(
                index_q[start:stop], weights[start:stop], decode=paged_full
            )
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
                # Release this tile before DeepGEMM allocates the next one.
                del scores
                continue
            if paged_full:
                safe_table, ends, requests, row_has_hole = _cached_paged_mqa_inputs(
                    page_table[start:stop],
                    visible_lens[start:stop],
                    index_cache.size(0),
                    (
                        None
                        if ordered_request_ids is None
                        else ordered_request_ids[start:stop]
                    ),
                    index_metadata,
                )
                context, meta = _cached_paged_mqa_meta(
                    ends, heads, requests, index_metadata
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
                row_has_hole = None
                ends = visible_lens[start:stop].clamp(0, width).int().contiguous()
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
                    index_metadata=index_metadata,
                    visible=visible_lens[start:stop],
                    row_has_hole=row_has_hole,
                    decode=paged_full,
                )
                del scores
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
            del scores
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
