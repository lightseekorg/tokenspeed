# Copyright (c) 2026 LightSeek Foundation
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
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

"""Score a request's verify rows together over its compact owned Index-K
pages: every key tile is read once for all of the group's rows.

Two plane formats: FP8 queries over fp8_scaled pages (one FP32 scale per key,
applied after the head sum), and mxfp4 queries over mxfp4 pages (DSV4.1's
68-byte rows: each page's E2M1 code bytes, then one word of four UE8M0 scales
per row), whose query and key scales the scaled WMMA applies."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
    _device_compute_units,
)

_PAGE_SIZE = 64
_HEAD_DIM = 128
_HEADS = 32
_ROW_BYTES = _HEAD_DIM + 4
_MXFP4_ROW_BYTES = _HEAD_DIM // 2 + 4
_BLOCK_N = 128
_MAX_GROUP = 8
# Programs per compute unit sharing a decode call's key tiles: two beat one
# and four on MI455X from 4 to 48 requests.
_PROGRAMS_PER_CU = 2


@gluon.constexpr_function
def _rows_wmma_layout(NUM_WARPS: gl.constexpr, INSTR_K: gl.constexpr):
    """``[ROWS * 32, BLOCK_N]`` scores with 16-row tile ``t`` in warp
    ``t % NUM_WARPS``. INSTR_K is 64 for the FP8 WMMA and for packed E2M1
    operands, 128 for the scaled WMMA's accumulator."""
    warp_bases = [[1 << i, 0] for i in range(NUM_WARPS.bit_length() - 1)]
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, INSTR_K],
    )


@gluon.jit
def _query_heads(m, NUM_WARPS: gl.constexpr):
    """Score row ``m``'s query row and head: tile ``t = m // 16`` with
    ``t // NUM_WARPS = 2 * a + b`` holds heads ``16 * b + m % 16`` of query
    ``t % NUM_WARPS + NUM_WARPS * a``, so a query's 32 heads share one warp
    and its head sum never leaves it."""
    tile = m // 16
    repeat = tile // NUM_WARPS
    return tile % NUM_WARPS + NUM_WARPS * (repeat // 2), 16 * (repeat % 2) + m % 16


@gluon.jit
def _key_page_offsets(
    pages,
    positions,
    valid,
    table_row,
    pages_stride,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    ROW_UNITS: gl.constexpr,
    WORKSPACE: gl.constexpr,
):
    """Return each key position's page offset and row, in PAGE_STRIDE_BYTES
    and ROW_UNITS units, from its cache slot (WORKSPACE) or block-table page."""
    # One return after both branches: the code generator also visits code
    # after a constexpr branch that returns, and int64 workspace slots would
    # make that path's return type disagree.
    if WORKSPACE:
        slots = gl.amd.cdna5.buffer_load(pages, positions, mask=valid, other=0).to(
            gl.int32
        )
        offsets = (slots // PAGE_SIZE) * PAGE_STRIDE_BYTES + (
            slots % PAGE_SIZE
        ) * ROW_UNITS
    else:
        page = gl.amd.cdna5.buffer_load(
            pages,
            table_row * pages_stride + positions // PAGE_SIZE,
            mask=valid,
            other=0,
        )
        offsets = page * PAGE_STRIDE_BYTES + (positions % PAGE_SIZE) * ROW_UNITS
    return offsets


@gluon.jit
def _group_rows(
    request,
    lengths,
    num_rows,
    width,
    group_size,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SEQ_LENS: gl.constexpr,
):
    """Request ``request``'s group rows, which of them exist, the keys each
    sees (within ``width``) and the ``pages`` row the group reads."""
    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 32], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    local_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, out_layout))
    rows = request * group_size + local_rows
    row_valid = (local_rows < group_size) & (rows < num_rows)
    if SEQ_LENS:
        ends = gl.load(lengths + request) - (group_size - 1) + local_rows
        # The group's rows read their request's block-table row.
        table_row = request
    else:
        ends = gl.load(lengths + rows, mask=row_valid, other=0)
        # The group's last row holds the union of its rows' pages.
        table_row = request * group_size + group_size - 1
    ends = gl.where(row_valid, gl.minimum(gl.maximum(ends, 0), width), 0)
    return rows, row_valid, ends, table_row


@gluon.jit
def _score_run(
    request,
    candidate_start,
    candidate_end,
    rows,
    row_valid,
    begins,
    ends,
    table_row,
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    pages,
    logits,
    num_rows,
    group_size,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    pages_stride,
    logits_stride,
    model_scale,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WORKSPACE: gl.constexpr,
    MXFP4: gl.constexpr,
):
    """Score request ``request``'s group rows over keys ``[candidate_start,
    candidate_end)``, each row storing the keys in its ``[begins, ends)``.
    MXFP4: ``q`` holds E2M1 code bytes, ``q_scales`` their UE8M0 scale bytes
    (strides in bytes), and ``index_k_fp8`` and ``index_k_scale`` the plane's
    bytes."""
    operand_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 64)
    wmma_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 128 if MXFP4 else 64)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, operand_layout, k_width=16)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, operand_layout, k_width=16)
    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 32], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    col_layout: gl.constexpr = gl.SliceLayout(0, out_layout)
    m_layout: gl.constexpr = gl.SliceLayout(1, wmma_layout)
    # A row's code bytes; an mxfp4 row also has one UE8M0 scale per group.
    KEY_BYTES: gl.constexpr = HEAD_DIM // 2 if MXFP4 else HEAD_DIM
    GROUPS: gl.constexpr = HEAD_DIM // 32

    key_dims = gl.arange(0, KEY_BYTES, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    key_columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, dot_b_layout))
    columns = gl.arange(0, BLOCK_N, layout=col_layout)
    if MXFP4:
        key_scale_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(
            dot_b_layout, [BLOCK_N, GROUPS]
        )
        scale_columns = gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(1, key_scale_layout)
        )
        scale_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, key_scale_layout))[
            None, :
        ]
        # A page's scale words follow its rows of codes; byte offsets.
        scale_base: gl.constexpr = PAGE_SIZE * KEY_BYTES
        scale_page_units: gl.constexpr = PAGE_STRIDE_BYTES
        scale_row_units: gl.constexpr = GROUPS
    else:
        scale_columns = columns
        # FP32 offsets: a page's scales follow its rows of keys.
        scale_base: gl.constexpr = (PAGE_SIZE * HEAD_DIM) // 4
        scale_page_units: gl.constexpr = PAGE_STRIDE_BYTES // 4
        scale_row_units: gl.constexpr = 1
    # Every tile's key and scale offsets come from page lookups. Each tile's
    # lookups are issued a tile ahead, the first before the query, so a tile
    # waits on one round of loads (keys and scales together) rather than on
    # the lookups before them.
    key_offsets = _key_page_offsets(
        pages,
        candidate_start + key_columns,
        candidate_start + key_columns < candidate_end,
        table_row,
        pages_stride,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        KEY_BYTES,
        WORKSPACE,
    )
    scale_offsets = _key_page_offsets(
        pages,
        candidate_start + scale_columns,
        candidate_start + scale_columns < candidate_end,
        table_row,
        pages_stride,
        PAGE_SIZE,
        scale_page_units,
        scale_row_units,
        WORKSPACE,
    )

    q_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 16], [32 // (KEY_BYTES // 16), KEY_BYTES // 16], [NUM_WARPS, 1], [1, 0]
    )
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, q_load_layout))
    dims = gl.arange(0, KEY_BYTES, layout=gl.SliceLayout(0, q_load_layout))
    q_local, q_heads = _query_heads(m, NUM_WARPS)
    q_rows = request * group_size + q_local
    q_valid = (q_local < group_size) & (q_rows < num_rows)
    query = gl.amd.cdna5.buffer_load(
        q,
        (
            q_rows[:, None] * stride_q_row
            + q_heads[:, None] * stride_q_head
            + dims[None, :]
        ).to(gl.int32),
        mask=q_valid[:, None],
        other=0.0,
    )
    query = gl.convert_layout(query, dot_a_layout)
    w_local, w_heads = _query_heads(gl.arange(0, ROWS * 32, layout=m_layout), NUM_WARPS)
    w_rows = request * group_size + w_local
    w_valid = (w_local < group_size) & (w_rows < num_rows)
    head_weights = gl.amd.cdna5.buffer_load(
        weights,
        (w_rows * stride_w_row + w_heads * stride_w_head).to(gl.int32),
        mask=w_valid,
        other=0.0,
    ).to(gl.float32)
    if MXFP4:
        query_scale_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(
            dot_a_layout, [ROWS * 32, GROUPS]
        )
        s_local, s_heads = _query_heads(
            gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, query_scale_layout)),
            NUM_WARPS,
        )
        s_rows = request * group_size + s_local
        s_valid = (s_local < group_size) & (s_rows < num_rows)
        s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, query_scale_layout))
        query_scales = gl.amd.cdna5.buffer_load(
            q_scales,
            (
                (s_rows * stride_qs_row + s_heads * stride_qs_head)[:, None]
                + s_groups[None, :]
            ).to(gl.int32),
            mask=s_valid[:, None],
            other=0,
        )
    else:
        # Positive FP8 query scales fold into the head weights; padding rows
        # weigh nothing.
        head_weights *= gl.amd.cdna5.buffer_load(
            q_scales,
            (w_rows * stride_qs_row + w_heads * stride_qs_head).to(gl.int32),
            mask=w_valid,
            other=0.0,
        )

    row_offsets = rows * logits_stride
    for tile_start in range(candidate_start, candidate_end, BLOCK_N):
        key_valid = tile_start + key_columns < candidate_end
        positions = tile_start + columns
        valid = positions < candidate_end
        key = gl.amd.cdna5.buffer_load(
            index_k_fp8,
            key_offsets[None, :] + key_dims,
            mask=key_valid[None, :],
            other=0.0,
        )
        if MXFP4:
            key_scales = gl.amd.cdna5.buffer_load(
                index_k_scale,
                scale_base + scale_offsets[:, None] + scale_groups,
                mask=(tile_start + scale_columns < candidate_end)[:, None],
                other=0,
            )
        else:
            key_scales = gl.amd.cdna5.buffer_load(
                index_k_scale, scale_base + scale_offsets, mask=valid, other=0.0
            )
        next_start = tile_start + BLOCK_N
        key_offsets = _key_page_offsets(
            pages,
            next_start + key_columns,
            next_start + key_columns < candidate_end,
            table_row,
            pages_stride,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            KEY_BYTES,
            WORKSPACE,
        )
        scale_offsets = _key_page_offsets(
            pages,
            next_start + scale_columns,
            next_start + scale_columns < candidate_end,
            table_row,
            pages_stride,
            PAGE_SIZE,
            scale_page_units,
            scale_row_units,
            WORKSPACE,
        )
        if MXFP4:
            head_scores = gl.amd.cdna5.wmma_scaled(
                query,
                query_scales,
                "e2m1",
                key,
                key_scales,
                "e2m1",
                gl.zeros([ROWS * 32, BLOCK_N], gl.float32, layout=wmma_layout),
            )
        else:
            head_scores = gl.amd.cdna5.wmma(
                query,
                key,
                gl.zeros([ROWS * 32, BLOCK_N], gl.float32, layout=wmma_layout),
            )
        head_scores = gl.maximum(head_scores, 0.0, propagate_nan=tl.PropagateNan.ALL)
        contributions = gl.reshape(
            head_scores * head_weights[:, None],
            [ROWS // NUM_WARPS, 2, NUM_WARPS, 16, BLOCK_N],
        )
        scores = gl.sum(gl.sum(contributions, axis=3), axis=1)
        scores = gl.convert_layout(gl.reshape(scores, [ROWS, BLOCK_N]), out_layout)
        if MXFP4:
            scores = scores * model_scale
        else:
            scores = scores * (key_scales * model_scale)[None, :]
        finite = (scores == scores) & (gl.abs(scores) != float("inf"))
        scores = gl.where(finite, scores, -float("inf"))
        gl.amd.cdna5.buffer_store(
            scores,
            logits,
            row_offsets[:, None] + positions[None, :],
            mask=row_valid[:, None]
            & (positions[None, :] >= begins[:, None])
            & (positions[None, :] < ends[:, None]),
        )


@gluon.jit(do_not_specialize=("num_rows", "width", "group_size"))
def _owned_rows_logits_kernel(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    starts,
    lengths,
    pages,
    logits,
    num_rows,
    width,
    group_size,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    pages_stride,
    logits_stride,
    model_scale,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SEQ_LENS: gl.constexpr,
    WORKSPACE: gl.constexpr,
    MXFP4: gl.constexpr,
):
    # Program (i, j): request i's rows over the j-th run of its key span.
    # SEQ_LENS: ``lengths`` holds each request's sequence length, of which
    # verify row j of q_len sees seq_len - (q_len - 1) + j keys, and
    # ``pages`` one block-table row per request. WORKSPACE: rows see the
    # workspace rows [starts, lengths), ``pages`` holds each workspace row's
    # cache slot, and the group spans the union of its rows' ranges.
    # Otherwise ``lengths`` holds every row's length and ``pages`` every
    # row's pages.
    request = gl.program_id(0)
    split = gl.program_id(1)
    rows, row_valid, ends, table_row = _group_rows(
        request,
        lengths,
        num_rows,
        width,
        group_size,
        ROWS,
        BLOCK_N,
        NUM_WARPS,
        SEQ_LENS,
    )
    span_end = gl.max(ends, axis=0)
    if WORKSPACE:
        begins = gl.load(starts + rows, mask=row_valid, other=0)
        begins = gl.where(row_valid, gl.minimum(gl.maximum(begins, 0), ends), width)
        span_start = gl.min(begins, axis=0)
        span_start = gl.minimum(span_start, span_end)
    else:
        begins = gl.zeros_like(ends)
        span_start = 0
    run = tl.cdiv(tl.cdiv(span_end - span_start, BLOCK_N), gl.num_programs(1)) * BLOCK_N
    candidate_start = gl.minimum(span_start + split * run, span_end)
    candidate_end = gl.minimum(candidate_start + run, span_end)
    if candidate_start == candidate_end:
        return
    _score_run(
        request,
        candidate_start,
        candidate_end,
        rows,
        row_valid,
        begins,
        ends,
        table_row,
        q,
        q_scales,
        index_k_fp8,
        index_k_scale,
        weights,
        pages,
        logits,
        num_rows,
        group_size,
        stride_q_row,
        stride_q_head,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        pages_stride,
        logits_stride,
        model_scale,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
        ROWS,
        BLOCK_N,
        NUM_WARPS,
        WORKSPACE,
        MXFP4,
    )


@gluon.jit(do_not_specialize=("num_rows", "num_requests", "width", "group_size"))
def _balanced_rows_logits_kernel(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    lengths,
    pages,
    logits,
    num_rows,
    num_requests,
    width,
    group_size,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    pages_stride,
    logits_stride,
    model_scale,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SEQ_LENS: gl.constexpr,
    REQUESTS: gl.constexpr,
    MXFP4: gl.constexpr,
):
    # Every program scores an equal share of all requests' key tiles, taken
    # in request order, so a share may finish one request's span and start
    # the next: a long request no longer holds the launch on its own
    # programs. Rows and pages as in _owned_rows_logits_kernel without
    # WORKSPACE. Each warp holds the whole per-request vector, so its scan
    # and sums stay within the warp.
    program = gl.program_id(0)
    vector_layout: gl.constexpr = gl.BlockedLayout(
        [REQUESTS // 32], [32], [NUM_WARPS], [0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 32], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, out_layout)
    local_rows = gl.arange(0, ROWS, layout=row_layout)
    request_ids = gl.arange(0, REQUESTS, layout=vector_layout)
    if SEQ_LENS:
        # A request's last verify row sees all of its keys.
        seq_lens = gl.load(
            lengths + request_ids, mask=request_ids < num_requests, other=0
        )
        span_ends = seq_lens
    else:
        span_layout: gl.constexpr = gl.BlockedLayout(
            [REQUESTS // 32, ROWS], [32, 1], [NUM_WARPS, 1], [1, 0]
        )
        span_requests = gl.arange(0, REQUESTS, layout=gl.SliceLayout(1, span_layout))
        span_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(0, span_layout))
        row_ids = span_requests[:, None] * group_size + span_rows[None, :]
        row_ends = gl.load(
            lengths + row_ids,
            mask=(span_requests[:, None] < num_requests)
            & (span_rows[None, :] < group_size)
            & (row_ids < num_rows),
            other=0,
        )
        span_ends = gl.convert_layout(gl.max(row_ends, axis=1), vector_layout)
    tiles = (gl.minimum(gl.maximum(span_ends, 0), width) + BLOCK_N - 1) // BLOCK_N
    inclusive = gl.cumsum(tiles, 0)
    exclusive = inclusive - tiles
    total = gl.sum(tiles, axis=0)
    share = tl.cdiv(total, gl.num_programs(0))
    first = program * share
    last = gl.minimum(first + share, total)
    begin_request = gl.sum((inclusive <= first).to(gl.int32), axis=0)
    end_request = gl.sum((exclusive < last).to(gl.int32), axis=0)
    # Per-request vectors and row lengths kept live across the tile loop cost
    # occupancy, so only a share's first request reads them from registers:
    # later ones reload their lengths and step past the previous span.
    before = gl.sum(gl.where(request_ids == begin_request, exclusive, 0), axis=0)
    if SEQ_LENS:
        first_len = gl.sum(gl.where(request_ids == begin_request, seq_lens, 0), axis=0)
    else:
        first_ends = gl.convert_layout(
            gl.sum(
                gl.where(span_requests[:, None] == begin_request, row_ends, 0), axis=0
            ),
            row_layout,
        )
    for request in range(begin_request, end_request):
        rows = request * group_size + local_rows
        row_valid = (local_rows < group_size) & (rows < num_rows)
        if SEQ_LENS:
            if request == begin_request:
                seq_len = first_len
            else:
                seq_len = gl.load(lengths + request)
            ends = seq_len - (group_size - 1) + local_rows
            table_row = request
        else:
            if request == begin_request:
                ends = first_ends
            else:
                ends = gl.load(lengths + rows, mask=row_valid, other=0)
            table_row = request * group_size + group_size - 1
        ends = gl.where(row_valid, gl.minimum(gl.maximum(ends, 0), width), 0)
        span_end = gl.max(ends, axis=0)
        candidate_start = (gl.maximum(first, before) - before) * BLOCK_N
        candidate_end = gl.minimum((last - before) * BLOCK_N, span_end)
        if candidate_start < candidate_end:
            _score_run(
                request,
                candidate_start,
                candidate_end,
                rows,
                row_valid,
                gl.zeros_like(ends),
                ends,
                table_row,
                q,
                q_scales,
                index_k_fp8,
                index_k_scale,
                weights,
                pages,
                logits,
                num_rows,
                group_size,
                stride_q_row,
                stride_q_head,
                stride_w_row,
                stride_w_head,
                stride_qs_row,
                stride_qs_head,
                pages_stride,
                logits_stride,
                model_scale,
                PAGE_SIZE,
                PAGE_STRIDE_BYTES,
                HEAD_DIM,
                ROWS,
                BLOCK_N,
                NUM_WARPS,
                False,
                MXFP4,
            )
        before += (span_end + BLOCK_N - 1) // BLOCK_N


def _plane_format(
    q: torch.Tensor, q_scales: torch.Tensor | None, index_k_cache: torch.Tensor
) -> str | None:
    """``"fp8"`` for FP8 queries over a packed FP8 plane, ``"mxfp4"`` for mxfp4
    queries (E2M1 code bytes and int32 UE8M0 scale words) over an mxfp4 plane,
    each of 32 heads by 128, else None."""
    if q_scales is None or q.dim() != 3 or q.shape[1] != _HEADS or q.stride(-1) != 1:
        return None
    if q.dtype == torch.float8_e4m3fn and q.shape[2] == _HEAD_DIM:
        plane_format, row_bytes = "fp8", _ROW_BYTES
    elif (
        q.dtype == torch.uint8
        and q.shape[2] == _HEAD_DIM // 2
        and q_scales.dtype == torch.int32
        and q_scales.shape == q.shape[:2]
    ):
        plane_format, row_bytes = "mxfp4", _MXFP4_ROW_BYTES
    else:
        return None
    if index_k_cache.dim() != 2 or index_k_cache.shape[1] != row_bytes:
        return None
    if not index_k_cache.is_contiguous():
        return None
    return plane_format


def _plane_inputs(q, q_scales, index_k_cache):
    """The kernels' query, query-scale, key and key-scale operands, the
    query-scale strides, its plane's row bytes and whether it is mxfp4."""
    if q.dtype == torch.uint8:
        scales = q_scales.contiguous()
        return (
            (q, scales.view(torch.uint8), index_k_cache, index_k_cache),
            (scales.stride(0) * 4, scales.stride(1) * 4),
            _MXFP4_ROW_BYTES,
            True,
        )
    return (
        (
            q,
            q_scales,
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.float32),
        ),
        (q_scales.stride(0), q_scales.stride(1)),
        _ROW_BYTES,
        False,
    )


def owned_rows_logits_supported(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    pages: torch.Tensor,
    *,
    page_size: int,
    query_group_size: int,
) -> bool:
    """Whether :func:`launch_gluon_dsa_owned_rows_logits_gfx1250` scores these
    rows: FP8 queries over packed FP8 pages or mxfp4 queries over mxfp4 pages
    (:func:`_plane_format`), in complete groups of at most eight rows, every
    offset within int32."""
    if _plane_format(q, q_scales, index_k_cache) is None:
        return False
    if not 1 <= query_group_size <= _MAX_GROUP or q.shape[0] % query_group_size:
        return False
    if page_size != _PAGE_SIZE:
        return False
    logits_bytes = q.shape[0] * pages.shape[1] * page_size * 4
    return all(
        nbytes < 2**31
        for nbytes in (
            index_k_cache.nbytes,
            q.nbytes,
            weights.nbytes,
            q_scales.nbytes,
            pages.nbytes,
            logits_bytes,
        )
    )


def _launch_rows_logits(
    q,
    q_scales,
    weights,
    index_k_cache,
    pages,
    lengths,
    *,
    rows,
    page_size,
    softmax_scale,
    group_size,
    seq_lens,
):
    width = pages.shape[1] * page_size
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        return logits
    requests = rows // group_size
    group_rows = triton.next_power_of_2(group_size)
    num_warps = min(group_rows, 4)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    programs = _PROGRAMS_PER_CU * _device_compute_units(device_index)
    operands, q_scale_strides, row_bytes, mxfp4 = _plane_inputs(
        q, q_scales, index_k_cache
    )
    inputs = (*operands, weights)
    scalars = (
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        *q_scale_strides,
        pages.stride(0),
        logits.stride(0),
        float(softmax_scale),
    )
    meta = dict(
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=page_size * row_bytes,
        HEAD_DIM=_HEAD_DIM,
        ROWS=group_rows,
        BLOCK_N=_BLOCK_N,
        NUM_WARPS=num_warps,
        SEQ_LENS=seq_lens,
        MXFP4=mxfp4,
        num_warps=num_warps,
    )
    if requests == 1:
        # One request leaves nothing to balance, and programs that know their
        # request load its queries without waiting on the lengths first.
        splits = max(1, min(programs, triton.cdiv(width, _BLOCK_N)))
        _owned_rows_logits_kernel[(1, splits)](
            *inputs,
            lengths,
            lengths,
            pages,
            logits,
            rows,
            width,
            group_size,
            *scalars,
            WORKSPACE=False,
            **meta,
        )
    else:
        _balanced_rows_logits_kernel[(programs,)](
            *inputs,
            lengths,
            pages,
            logits,
            rows,
            requests,
            width,
            group_size,
            *scalars,
            REQUESTS=max(32, triton.next_power_of_2(requests)),
            **meta,
        )
    return logits


def launch_gluon_dsa_owned_rows_logits_gfx1250(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
    query_group_size: int,
) -> torch.Tensor:
    """Score each query row against its compact owned pages, ``query_group_size``
    consecutive rows (one request's verify rows, whose page lists are prefixes
    of the last row's) per program.

    Returns ``[rows, columns * page_size]`` FP32 logits of which only each
    row's first ``lengths`` columns are written, NaN and infinite scores as
    -inf; :func:`owned_rows_logits_supported` must hold.
    """
    return _launch_rows_logits(
        q,
        q_scales,
        weights,
        index_k_cache,
        pages,
        lengths,
        rows=pages.shape[0],
        page_size=page_size,
        softmax_scale=softmax_scale,
        group_size=query_group_size,
        seq_lens=False,
    )


def launch_gluon_dsa_decode_rows_logits_gfx1250(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
    q_len_per_req: int,
) -> torch.Tensor:
    """Score each request's ``q_len_per_req`` verify rows together over its
    block-table pages, verify row j seeing ``seq_len - (q_len_per_req - 1) + j``
    keys.

    Returns ``[rows, block_table columns * page_size]`` FP32 logits of which
    only each row's visible prefix is written, NaN and infinite scores as
    -inf; :func:`owned_rows_logits_supported` (``block_table`` as ``pages``)
    must hold.
    """
    return _launch_rows_logits(
        q,
        q_scales,
        weights,
        index_k_cache,
        block_table,
        seq_lens,
        rows=q.shape[0],
        page_size=page_size,
        softmax_scale=softmax_scale,
        group_size=q_len_per_req,
        seq_lens=True,
    )


# Prefill tile: sixteen rows over four warps (four rows' heads per warp) and
# 64-key tiles beat wider tiles, which spill, on MI455X.
_PREFILL_ROWS = 16
_PREFILL_WARPS = 4
_PREFILL_BLOCK_N = 64
_PREFILL_PROGRAMS_PER_CU = 8


def prefill_rows_logits_supported(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    *,
    page_size: int,
    logits_rows: int,
) -> bool:
    """Whether :func:`launch_gluon_dsa_prefill_rows_logits_gfx1250` scores
    ``logits_rows``-row chunks of these prefill rows: FP8 queries over a packed
    FP8 plane or mxfp4 queries over an mxfp4 plane (:func:`_plane_format`),
    every offset (and every slot) within int32."""
    if _plane_format(q, q_scales, index_k_cache) is None:
        return False
    if page_size != _PAGE_SIZE:
        return False
    return all(
        nbytes < 2**31
        for nbytes in (
            index_k_cache.nbytes,
            q.nbytes,
            weights.nbytes,
            q_scales.nbytes,
            logits_rows * kv_workspace_slots.numel() * 4,
        )
    )


def launch_gluon_dsa_prefill_rows_logits_gfx1250(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Score prefill rows over workspace rows, ``_PREFILL_ROWS`` consecutive rows per
    program sharing every key tile of the union of their ``[row_starts,
    row_ends)`` ranges; ``kv_workspace_slots`` maps workspace rows to cache
    slots.

    Returns ``[rows, workspace rows]`` FP32 logits of which only each row's
    range is written, NaN and infinite scores as -inf;
    :func:`prefill_rows_logits_supported` must hold.
    """
    rows = q.shape[0]
    width = kv_workspace_slots.numel()
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        return logits
    groups = triton.cdiv(rows, _PREFILL_ROWS)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    programs = _PREFILL_PROGRAMS_PER_CU * _device_compute_units(device_index)
    splits = max(
        1, min(triton.cdiv(programs, groups), triton.cdiv(width, _PREFILL_BLOCK_N))
    )
    operands, q_scale_strides, row_bytes, mxfp4 = _plane_inputs(
        q, q_scales, index_k_cache
    )
    _owned_rows_logits_kernel[(groups, splits)](
        *operands,
        weights,
        row_starts,
        row_ends,
        kv_workspace_slots,
        logits,
        rows,
        width,
        _PREFILL_ROWS,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        *q_scale_strides,
        0,
        logits.stride(0),
        float(softmax_scale),
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=page_size * row_bytes,
        HEAD_DIM=_HEAD_DIM,
        ROWS=_PREFILL_ROWS,
        BLOCK_N=_PREFILL_BLOCK_N,
        NUM_WARPS=_PREFILL_WARPS,
        SEQ_LENS=False,
        WORKSPACE=True,
        MXFP4=mxfp4,
        num_warps=_PREFILL_WARPS,
    )
    return logits
