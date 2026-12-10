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
# From this many 6-row requests on, mxfp4 calls stream page tiles through a
# TDM ring of _KEY_RING slots per program, _RING_PROGRAMS_PER_CU programs per
# compute unit. 8-row groups take the ring at any request count: its 249-VGPR
# programs run four per compute unit where 128-key register tiles run two
# (one request over 131k / 217k / 629k keys: 7.6 / 11.2 / 22.4 -> 7.0 / 9.2 /
# 16.7 us; two and four requests over 217k: 17.0 / 30.6 -> 13.0 / 22.0 us).
# One request's decode rows stride each program's pages over the programs
# (_strided_rows_logits_kernel): 6.9 / 9.1 / 16.6 -> 5.1 / 6.3 / 13.4 us.
_RING_MIN_REQUESTS = 20
_KEY_RING = 4
_RING_PROGRAMS_PER_CU = 4


@gluon.constexpr_function
def _row_warps(NUM_WARPS, ROWS):
    """The warps a ``ROWS``-row score block spreads its rows over; any others
    split its columns."""
    return min(NUM_WARPS, ROWS)


@gluon.constexpr_function
def _rows_wmma_layout(NUM_WARPS, INSTR_K, ROWS):
    """``[ROWS * 32, BLOCK_N]`` scores with 16-row tile ``t`` in row warp
    ``t % W`` of ``W = _row_warps(NUM_WARPS, ROWS)`` and 16-column tile ``u``
    in column warp ``u % (NUM_WARPS // W)``. INSTR_K is 64 for the FP8 WMMA
    and for packed E2M1 operands, 128 for the scaled WMMA's accumulator."""
    row_warps = _row_warps(NUM_WARPS, ROWS)
    column_warps = NUM_WARPS // row_warps
    warp_bases = [[1 << i, 0] for i in range(row_warps.bit_length() - 1)]
    warp_bases += [[0, 1 << i] for i in range(column_warps.bit_length() - 1)]
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, INSTR_K],
    )


@gluon.constexpr_function
def _rows_out_layout(NUM_WARPS, ROWS, BLOCK_N):
    """``[ROWS, BLOCK_N]`` head-summed scores as the head sum over
    :func:`_rows_wmma_layout` leaves them: a 16-column tile's columns over
    lanes 0-15 and again over lanes 16-31, so they reach the stores without a
    pass through LDS."""
    row_warps = _row_warps(NUM_WARPS, ROWS)
    column_warps = NUM_WARPS // row_warps
    column_tiles = BLOCK_N // (16 * column_warps)
    return gl.DistributedLinearLayout(
        reg_bases=[
            [0, (16 * column_warps) << i] for i in range(column_tiles.bit_length() - 1)
        ]
        + [[row_warps << i, 0] for i in range((ROWS // row_warps).bit_length() - 1)],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 0]],
        warp_bases=[[1 << i, 0] for i in range(row_warps.bit_length() - 1)]
        + [[0, 16 << i] for i in range(column_warps.bit_length() - 1)],
        block_bases=[],
        shape=[ROWS, BLOCK_N],
    )


@gluon.jit
def _query_heads(m, NUM_WARPS: gl.constexpr):
    """Score row ``m``'s query row and head: tile ``t = m // 16`` with
    ``t // NUM_WARPS = 2 * a + b`` holds heads ``16 * b + m % 16`` of query
    ``t % NUM_WARPS + NUM_WARPS * a``, so a query's 32 heads share one warp
    and its head sum never leaves it. NUM_WARPS counts the row warps."""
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
def _workspace_slots(pages, positions, last):
    """The cache slots of workspace rows ``positions``, positions past ``last``
    reading ``last``'s: the low words of the int64 entries, which an
    unmasked load returns without a select waiting on its data."""
    return gl.amd.cdna5.buffer_load(
        pages.to(gl.pointer_type(gl.int32)), gl.minimum(positions, last) * 2
    )


@gluon.jit
def _slot_offsets(
    slots,
    PAGE_SIZE: gl.constexpr,
    PAGE_UNITS: gl.constexpr,
    ROW_UNITS: gl.constexpr,
):
    return (slots // PAGE_SIZE) * PAGE_UNITS + (slots % PAGE_SIZE) * ROW_UNITS


@gluon.jit
def _gather_tile_keys(
    index_k_fp8,
    index_k_scale,
    key_offsets,
    scale_offsets,
    key_dims,
    scale_groups,
    scale_base: gl.constexpr,
    MXFP4: gl.constexpr,
):
    """One key tile's codes and scales at the given offsets, unmasked."""
    key = gl.amd.cdna5.buffer_load(index_k_fp8, key_offsets[None, :] + key_dims)
    if MXFP4:
        key_scales = gl.amd.cdna5.buffer_load(
            index_k_scale, scale_base + scale_offsets[:, None] + scale_groups
        )
    else:
        key_scales = gl.amd.cdna5.buffer_load(index_k_scale, scale_base + scale_offsets)
    return key, key_scales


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
    first_row=None,
):
    """Request ``request``'s group rows, which of them exist, the keys each
    sees (within ``width``) and the ``pages`` row the group reads; with
    ``first_row`` the group is the ``group_size`` rows from it."""
    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 32], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    local_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, out_layout))
    if first_row is None:
        rows = request * group_size + local_rows
    else:
        gl.static_assert(not SEQ_LENS, "a row table groups workspace rows")
        rows = first_row + local_rows
    row_valid = (local_rows < group_size) & (rows < num_rows)
    if SEQ_LENS:
        ends = gl.load(lengths + request) - (group_size - 1) + local_rows
        # The group's rows read their request's block-table row.
        table_row = request
    else:
        ends = gl.load(lengths + rows, mask=row_valid, other=0)
        # The group's last row holds the union of its rows' pages.
        if first_row is None:
            table_row = request * group_size + group_size - 1
        else:
            table_row = first_row + group_size - 1
    ends = gl.where(row_valid, gl.minimum(gl.maximum(ends, 0), width), 0)
    return rows, row_valid, ends, table_row


@gluon.jit
def _store_tile_scores(
    query,
    query_scales,
    key,
    key_scales,
    head_weights,
    logits,
    row_offsets,
    row_valid,
    begins,
    ends,
    positions,
    model_scale,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    MXFP4: gl.constexpr,
    interior=False,
):
    """Store one key tile's head-weighted ReLU scores for a block of ROWS of
    the group's rows at ``positions``, each row within its ``[begins, ends)``.
    FP8 ``key_scales`` hold one FP32 scale per key. ``interior``: every
    position is within every row's range, so the store needs no mask.
    A NaN head score counts as zero, as a negative one does: that ReLU
    dual-issues, a NaN-propagating one does not."""
    wmma_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 128 if MXFP4 else 64, ROWS)
    out_layout: gl.constexpr = _rows_out_layout(NUM_WARPS, ROWS, BLOCK_N)
    ROW_WARPS: gl.constexpr = _row_warps(NUM_WARPS, ROWS)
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
    head_scores = gl.maximum(head_scores, 0.0)
    contributions = gl.reshape(
        head_scores * head_weights[:, None],
        [ROWS // ROW_WARPS, 2, ROW_WARPS, 16, BLOCK_N],
    )
    scores = gl.sum(gl.sum(contributions, axis=3), axis=1)
    scores = gl.convert_layout(gl.reshape(scores, [ROWS, BLOCK_N]), out_layout)
    if MXFP4:
        scores = scores * model_scale
    else:
        scores = scores * (key_scales * model_scale)[None, :]
    finite = (scores == scores) & (gl.abs(scores) != float("inf"))
    scores = gl.where(finite, scores, -float("inf"))
    if interior:
        gl.amd.cdna5.buffer_store(
            scores, logits, row_offsets[:, None] + positions[None, :]
        )
    else:
        gl.amd.cdna5.buffer_store(
            scores,
            logits,
            row_offsets[:, None] + positions[None, :],
            mask=row_valid[:, None]
            & (positions[None, :] >= begins[:, None])
            & (positions[None, :] < ends[:, None]),
        )


@gluon.jit
def _issue_key_page(
    code_desc,
    scale_desc,
    code_ring,
    scale_ring,
    slot,
    page,
    PAGE_SIZE: gl.constexpr,
    PAGE_ROWS: gl.constexpr,
):
    # The descriptors view the plane as rows of one key's code bytes, so a
    # page is PAGE_ROWS of them: its keys' codes, then their scale words.
    gl.amd.cdna5.tdm.async_load(code_desc, [page * PAGE_ROWS, 0], code_ring.index(slot))
    gl.amd.cdna5.tdm.async_load(
        scale_desc, [page * PAGE_ROWS + PAGE_SIZE, 0], scale_ring.index(slot)
    )


@gluon.jit
def _query_block(
    q,
    q_scales,
    weights,
    request,
    group_size,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    BASE: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    MXFP4: gl.constexpr,
    CONVERT_QUERY: gl.constexpr = True,
    first_row=None,
):
    """Return the query operand, its scales (MXFP4; FP8 has none and returns
    the weights in their place) and the head weights of group rows ``[BASE,
    BASE + ROWS)`` in the layouts :func:`_store_tile_scores` scores them in.
    Without CONVERT_QUERY the operand stays in its load layout, for the
    caller to convert to the WMMA operand layout. With ``first_row`` the
    group is the ``group_size`` rows from it."""
    operand_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 64, ROWS)
    wmma_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 128 if MXFP4 else 64, ROWS)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, operand_layout, k_width=16)
    m_layout: gl.constexpr = gl.SliceLayout(1, wmma_layout)
    ROW_WARPS: gl.constexpr = _row_warps(NUM_WARPS, ROWS)
    KEY_BYTES: gl.constexpr = HEAD_DIM // 2 if MXFP4 else HEAD_DIM
    GROUPS: gl.constexpr = HEAD_DIM // 32
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 16], [32 // (KEY_BYTES // 16), KEY_BYTES // 16], [NUM_WARPS, 1], [1, 0]
    )
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, q_load_layout))
    dims = gl.arange(0, KEY_BYTES, layout=gl.SliceLayout(0, q_load_layout))
    q_local, q_heads = _query_heads(m, ROW_WARPS)
    q_local += BASE
    if first_row is None:
        q_rows = request * group_size + q_local
    else:
        q_rows = first_row + q_local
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
    if CONVERT_QUERY:
        query = gl.convert_layout(query, dot_a_layout)
    w_local, w_heads = _query_heads(gl.arange(0, ROWS * 32, layout=m_layout), ROW_WARPS)
    w_local += BASE
    if first_row is None:
        w_rows = request * group_size + w_local
    else:
        w_rows = first_row + w_local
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
            ROW_WARPS,
        )
        s_local += BASE
        if first_row is None:
            s_rows = request * group_size + s_local
        else:
            s_rows = first_row + s_local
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
        query_scales = head_weights
    return query, query_scales, head_weights


@gluon.jit
def _pick_rows(
    values,
    BASE: gl.constexpr,
    ROWS: gl.constexpr,
    GROUP_ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Entries ``[BASE, BASE + ROWS)`` of the group's per-row ``values`` in the
    row layout of a ROWS-row block's head sums."""
    pick_layout: gl.constexpr = gl.BlockedLayout(
        [1, GROUP_ROWS], [32, 1], [NUM_WARPS, 1], [1, 0]
    )
    group = gl.convert_layout(values, gl.SliceLayout(0, pick_layout))
    index = gl.arange(0, GROUP_ROWS, layout=gl.SliceLayout(0, pick_layout))
    wanted = BASE + gl.arange(0, ROWS, layout=gl.SliceLayout(1, pick_layout))
    picked = gl.sum(
        gl.where(index[None, :] == wanted[:, None], group[None, :], 0), axis=1
    )
    return gl.convert_layout(
        picked, gl.SliceLayout(1, _rows_out_layout(NUM_WARPS, ROWS, BLOCK_N))
    )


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
    code_desc=None,
    scale_desc=None,
    code_ring=None,
    scale_ring=None,
    TAIL_ROWS: gl.constexpr = 0,
    ROW_RELATIVE: gl.constexpr = False,
    first_row=None,
):
    """Score request ``request``'s group rows (with ``first_row``, the
    ``group_size`` rows from it) over keys ``[candidate_start,
    candidate_end)``, each row storing the keys in its ``[begins, ends)``;
    ROW_RELATIVE stores a row's key ``begins + j`` at its logits column ``j``.
    MXFP4: ``q`` holds E2M1 code bytes, ``q_scales`` their UE8M0 scale bytes
    (strides in bytes), and ``index_k_fp8`` and ``index_k_scale`` the plane's
    bytes.

    With ``code_ring`` (mxfp4 page tiles, no WORKSPACE), TDM streams each
    page's codes and scale words through the LDS rings of ``code_desc`` and
    ``scale_desc`` blocks, every slot but the one being scored in flight;
    otherwise each tile's keys are gathered straight into registers, a
    WORKSPACE tile's while the tile before it is scored.

    TAIL_ROWS > 0 (with ``code_ring``): the group has only ``ROWS // 2 +
    TAIL_ROWS`` rows, so its first ROWS // 2 rows and the TAIL_ROWS after
    them score as two blocks rather than as ROWS rows, of which the padding
    would take a quarter or more of every tile's work."""
    MAIN_ROWS: gl.constexpr = ROWS // 2 if TAIL_ROWS else ROWS
    operand_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 64, MAIN_ROWS)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, operand_layout, k_width=16)
    out_layout: gl.constexpr = _rows_out_layout(NUM_WARPS, MAIN_ROWS, BLOCK_N)
    col_layout: gl.constexpr = gl.SliceLayout(0, out_layout)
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
        scale_groups = None
        # FP32 offsets: a page's scales follow its rows of keys.
        scale_base: gl.constexpr = (PAGE_SIZE * HEAD_DIM) // 4
        scale_page_units: gl.constexpr = PAGE_STRIDE_BYTES // 4
        scale_row_units: gl.constexpr = 1
    if WORKSPACE:
        # A run ends inside a tile only at the span's end, past every row's
        # range: the keys past it are never stored, so they read the run's
        # last slot instead of masking the loads.
        last = candidate_end - 1
        key_offsets = _slot_offsets(
            _workspace_slots(pages, candidate_start + key_columns, last),
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            KEY_BYTES,
        )
        scale_offsets = _slot_offsets(
            _workspace_slots(pages, candidate_start + scale_columns, last),
            PAGE_SIZE,
            scale_page_units,
            scale_row_units,
        )
    elif code_ring is None:
        # Every tile's key and scale offsets come from page lookups. Each
        # tile's lookups are issued a tile ahead, the first before the query,
        # so a tile waits on one round of loads (keys and scales together)
        # rather than on the lookups before them.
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
    else:
        gl.static_assert(MXFP4 and not WORKSPACE, "the TDM ring streams mxfp4 pages")
        gl.static_assert(BLOCK_N == PAGE_SIZE, "a ring tile is one page")
        RING: gl.constexpr = code_ring.shape[0]
        PAGE_ROWS: gl.constexpr = PAGE_STRIDE_BYTES // KEY_BYTES
        num_tiles = (candidate_end - candidate_start + BLOCK_N - 1) // BLOCK_N
        page_ids = pages + table_row * pages_stride + candidate_start // PAGE_SIZE
        # Slots past the run load page 0, so every tile waits on the same
        # count of outstanding loads.
        for ahead in gl.static_range(RING - 1):
            _issue_key_page(
                code_desc,
                scale_desc,
                code_ring,
                scale_ring,
                ahead,
                gl.load(page_ids + ahead, mask=ahead < num_tiles, other=0),
                PAGE_SIZE,
                PAGE_ROWS,
            )
        # Page ids are read two tiles before their loads are issued.
        next_page = gl.load(page_ids + RING - 1, mask=RING - 1 < num_tiles, other=0)
        later_page = gl.load(page_ids + RING, mask=RING < num_tiles, other=0)

    query, query_scales, head_weights = _query_block(
        q,
        q_scales,
        weights,
        request,
        group_size,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        0,
        MAIN_ROWS,
        BLOCK_N,
        HEAD_DIM,
        NUM_WARPS,
        MXFP4,
        first_row=first_row,
    )
    row_offsets = rows * logits_stride
    if ROW_RELATIVE:
        row_offsets -= begins
    if TAIL_ROWS:
        gl.static_assert(code_ring is not None, "a tail block scores ring tiles")
        tail_query, tail_query_scales, tail_weights = _query_block(
            q,
            q_scales,
            weights,
            request,
            group_size,
            num_rows,
            stride_q_row,
            stride_q_head,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            MAIN_ROWS,
            TAIL_ROWS,
            BLOCK_N,
            HEAD_DIM,
            NUM_WARPS,
            MXFP4,
        )
        tail_offsets = _pick_rows(
            row_offsets, MAIN_ROWS, TAIL_ROWS, ROWS, BLOCK_N, NUM_WARPS
        )
        tail_valid = (
            _pick_rows(
                row_valid.to(gl.int32), MAIN_ROWS, TAIL_ROWS, ROWS, BLOCK_N, NUM_WARPS
            )
            != 0
        )
        tail_begins = _pick_rows(begins, MAIN_ROWS, TAIL_ROWS, ROWS, BLOCK_N, NUM_WARPS)
        tail_ends = _pick_rows(ends, MAIN_ROWS, TAIL_ROWS, ROWS, BLOCK_N, NUM_WARPS)
        tail_columns = gl.arange(
            0,
            BLOCK_N,
            layout=gl.SliceLayout(0, _rows_out_layout(NUM_WARPS, TAIL_ROWS, BLOCK_N)),
        )
        row_offsets = _pick_rows(row_offsets, 0, MAIN_ROWS, ROWS, BLOCK_N, NUM_WARPS)
        row_valid = (
            _pick_rows(row_valid.to(gl.int32), 0, MAIN_ROWS, ROWS, BLOCK_N, NUM_WARPS)
            != 0
        )
        begins = _pick_rows(begins, 0, MAIN_ROWS, ROWS, BLOCK_N, NUM_WARPS)
        ends = _pick_rows(ends, 0, MAIN_ROWS, ROWS, BLOCK_N, NUM_WARPS)
    else:
        row_layout: gl.constexpr = gl.SliceLayout(1, out_layout)
        row_offsets = gl.convert_layout(row_offsets, row_layout)
        row_valid = gl.convert_layout(row_valid, row_layout)
        begins = gl.convert_layout(begins, row_layout)
        ends = gl.convert_layout(ends, row_layout)
    if code_ring is not None:
        for tile in range(num_tiles):
            # The slot refilled held the previous tile, already scored.
            _issue_key_page(
                code_desc,
                scale_desc,
                code_ring,
                scale_ring,
                (tile + RING - 1) % RING,
                next_page,
                PAGE_SIZE,
                PAGE_ROWS,
            )
            next_page = later_page
            later_page = gl.load(
                page_ids + tile + RING + 1,
                mask=tile + RING + 1 < num_tiles,
                other=0,
            )
            gl.amd.cdna5.tdm.async_wait(2 * (RING - 1))
            slot = tile % RING
            key = code_ring.index(slot).permute([1, 0]).load(layout=dot_b_layout)
            scales = scale_ring.index(slot).reshape([BLOCK_N, GROUPS])
            key_scales = scales.load(key_scale_layout)
            tile_start = candidate_start + tile * BLOCK_N
            _store_tile_scores(
                query,
                query_scales,
                key,
                key_scales,
                head_weights,
                logits,
                row_offsets,
                row_valid,
                begins,
                ends,
                tile_start + columns,
                model_scale,
                MAIN_ROWS,
                BLOCK_N,
                NUM_WARPS,
                MXFP4,
            )
            if TAIL_ROWS:
                tail_operand_layout: gl.constexpr = _rows_wmma_layout(
                    NUM_WARPS, 64, TAIL_ROWS
                )
                tail_key_layout: gl.constexpr = gl.DotOperandLayout(
                    1, tail_operand_layout, k_width=16
                )
                tail_scale_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(
                    tail_key_layout, [BLOCK_N, GROUPS]
                )
                _store_tile_scores(
                    tail_query,
                    tail_query_scales,
                    code_ring.index(slot).permute([1, 0]).load(layout=tail_key_layout),
                    scales.load(tail_scale_layout),
                    tail_weights,
                    logits,
                    tail_offsets,
                    tail_valid,
                    tail_begins,
                    tail_ends,
                    tile_start + tail_columns,
                    model_scale,
                    TAIL_ROWS,
                    BLOCK_N,
                    NUM_WARPS,
                    MXFP4,
                )
        gl.amd.cdna5.tdm.async_wait(0)
    elif WORKSPACE:
        # Two tiles a step: each tile's keys load into their own registers
        # while the tile before it is scored (a loop-carried copy would wait
        # on the load), and slots load two tiles ahead of their keys, since
        # loads return in order and offsets must not wait on keys in flight.
        # The scheduling barriers keep the loads ahead of the scoring.
        num_tiles = (candidate_end - candidate_start + BLOCK_N - 1) // BLOCK_N
        interior_start = gl.max(begins, axis=0)
        interior_end = gl.min(ends, axis=0)
        key_a, scales_a = _gather_tile_keys(
            index_k_fp8,
            index_k_scale,
            key_offsets,
            scale_offsets,
            key_dims,
            scale_groups,
            scale_base,
            MXFP4,
        )
        key_offsets = _slot_offsets(
            _workspace_slots(pages, candidate_start + BLOCK_N + key_columns, last),
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            KEY_BYTES,
        )
        scale_offsets = _slot_offsets(
            _workspace_slots(pages, candidate_start + BLOCK_N + scale_columns, last),
            PAGE_SIZE,
            scale_page_units,
            scale_row_units,
        )
        key_slots_a = _workspace_slots(
            pages, candidate_start + 2 * BLOCK_N + key_columns, last
        )
        scale_slots_a = _workspace_slots(
            pages, candidate_start + 2 * BLOCK_N + scale_columns, last
        )
        for pair in range(0, num_tiles, 2):
            start = candidate_start + pair * BLOCK_N
            key_slots_b = _workspace_slots(
                pages, start + 3 * BLOCK_N + key_columns, last
            )
            scale_slots_b = _workspace_slots(
                pages, start + 3 * BLOCK_N + scale_columns, last
            )
            key_b, scales_b = _gather_tile_keys(
                index_k_fp8,
                index_k_scale,
                key_offsets,
                scale_offsets,
                key_dims,
                scale_groups,
                scale_base,
                MXFP4,
            )
            gl.amd.hint.sched_barrier()
            _store_tile_scores(
                query,
                query_scales,
                key_a,
                scales_a,
                head_weights,
                logits,
                row_offsets,
                row_valid,
                begins,
                ends,
                start + columns,
                model_scale,
                MAIN_ROWS,
                BLOCK_N,
                NUM_WARPS,
                MXFP4,
                (start >= interior_start) & (start + BLOCK_N <= interior_end),
            )
            key_offsets = _slot_offsets(
                key_slots_a, PAGE_SIZE, PAGE_STRIDE_BYTES, KEY_BYTES
            )
            scale_offsets = _slot_offsets(
                scale_slots_a, PAGE_SIZE, scale_page_units, scale_row_units
            )
            key_slots_a = _workspace_slots(
                pages, start + 4 * BLOCK_N + key_columns, last
            )
            scale_slots_a = _workspace_slots(
                pages, start + 4 * BLOCK_N + scale_columns, last
            )
            key_a, scales_a = _gather_tile_keys(
                index_k_fp8,
                index_k_scale,
                key_offsets,
                scale_offsets,
                key_dims,
                scale_groups,
                scale_base,
                MXFP4,
            )
            gl.amd.hint.sched_barrier()
            if pair + 1 < num_tiles:
                _store_tile_scores(
                    query,
                    query_scales,
                    key_b,
                    scales_b,
                    head_weights,
                    logits,
                    row_offsets,
                    row_valid,
                    begins,
                    ends,
                    start + BLOCK_N + columns,
                    model_scale,
                    MAIN_ROWS,
                    BLOCK_N,
                    NUM_WARPS,
                    MXFP4,
                    (start + BLOCK_N >= interior_start)
                    & (start + 2 * BLOCK_N <= interior_end),
                )
            key_offsets = _slot_offsets(
                key_slots_b, PAGE_SIZE, PAGE_STRIDE_BYTES, KEY_BYTES
            )
            scale_offsets = _slot_offsets(
                scale_slots_b, PAGE_SIZE, scale_page_units, scale_row_units
            )
    else:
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
            _store_tile_scores(
                query,
                query_scales if MXFP4 else None,
                key,
                key_scales,
                head_weights,
                logits,
                row_offsets,
                row_valid,
                begins,
                ends,
                positions,
                model_scale,
                MAIN_ROWS,
                BLOCK_N,
                NUM_WARPS,
                MXFP4,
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
    ROW_RELATIVE: gl.constexpr = False,
    group_rows=None,
):
    # Program (i, j): request i's rows over the j-th run of its key span.
    # SEQ_LENS: ``lengths`` holds each request's sequence length, of which
    # verify row j of q_len sees seq_len - (q_len - 1) + j keys, and
    # ``pages`` one block-table row per request. WORKSPACE: rows see the
    # workspace rows [starts, lengths), ``pages`` holds each workspace row's
    # cache slot, and the group spans the union of its rows' ranges; with
    # ROW_RELATIVE a row's logits start at its range's first workspace row,
    # and with ``group_rows`` group i is rows [group_rows[i],
    # group_rows[i + 1]). Otherwise ``lengths`` holds every row's length and
    # ``pages`` every row's pages.
    request = gl.program_id(0)
    split = gl.program_id(1)
    first_row = None
    if group_rows is not None:
        gl.static_assert(WORKSPACE, "a row table groups workspace rows")
        first_row = gl.load(group_rows + request)
        group_size = gl.load(group_rows + request + 1) - first_row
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
        first_row=first_row,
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
        ROW_RELATIVE=ROW_RELATIVE,
        first_row=first_row,
    )


@gluon.jit(
    do_not_specialize=("num_rows", "num_requests", "width", "group_size", "plane_rows")
)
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
    plane_rows,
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
    KEY_RING: gl.constexpr = 0,
    TAIL_ROWS: gl.constexpr = 0,
    SCORER_PROGRAMS: gl.constexpr = 0,
    RIDER: gl.constexpr = False,
    rider_tiles=0,
    A=None,
    W=None,
    O=None,
    A0: gl.constexpr = 0,
    A1: gl.constexpr = 0,
    W0: gl.constexpr = 0,
    W1: gl.constexpr = 0,
    O0: gl.constexpr = 0,
    O1: gl.constexpr = 0,
    ABSORB_K: gl.constexpr = 0,
    ABSORB_N: gl.constexpr = 0,
    ABSORB_BLOCK_M: gl.constexpr = 16,
    ABSORB_BLOCK_N: gl.constexpr = 64,
    q_rope=None,
    k_nope=None,
    k_rope=None,
    q_out=None,
    kv_buffer=None,
    kv_loc=None,
    q_nope=None,
    rider_tokens=0,
    kv_write_mask=None,
    kv_loc_stride: gl.constexpr = 0,
    q_rope_stride_t: gl.constexpr = 0,
    q_rope_stride_h: gl.constexpr = 0,
    k_nope_stride_t: gl.constexpr = 0,
    k_rope_stride_t: gl.constexpr = 0,
    q_out_stride_t: gl.constexpr = 0,
    q_out_stride_h: gl.constexpr = 0,
    kv_stride_t=0,
    kv_stride_p=0,
    KV_PAGE_SIZE: gl.constexpr = 1,
    q_nope_stride_t: gl.constexpr = 0,
    q_nope_stride_h: gl.constexpr = 0,
    NUM_Q_HEADS: gl.constexpr = 0,
    NOPE_DIM: gl.constexpr = 0,
    ROPE_DIM: gl.constexpr = 0,
    ASSEMBLE_FULL_QUERY: gl.constexpr = False,
    SANITIZE: gl.constexpr = False,
    MAX_FINITE: gl.constexpr = 0.0,
    ABSORB: gl.constexpr = False,
):
    # Every program scores an equal share of all requests' key tiles, taken
    # in request order, so a share may finish one request's span and start
    # the next: a long request no longer holds the launch on its own
    # programs. Rows and pages as in _owned_rows_logits_kernel without
    # WORKSPACE. Each warp holds the whole per-request vector, so its scan
    # and sums stay within the warp. KEY_RING > 0 streams mxfp4 page tiles
    # through that many LDS slots; ``plane_rows`` counts the plane's rows of
    # one key's code bytes. With RIDER, programs past the SCORER_PROGRAMS
    # make the MLA prologue (_mla_prologue_program).
    program = gl.program_id(0)
    if RIDER:
        if program >= SCORER_PROGRAMS:
            _mla_prologue_program(
                program - SCORER_PROGRAMS,
                rider_tiles,
                A,
                W,
                O,
                A0,
                A1,
                W0,
                W1,
                O0,
                O1,
                ABSORB_K,
                ABSORB_N,
                ABSORB_BLOCK_M,
                ABSORB_BLOCK_N,
                q_rope,
                k_nope,
                k_rope,
                q_out,
                kv_buffer,
                kv_loc,
                q_nope,
                rider_tokens,
                kv_write_mask,
                kv_loc_stride,
                q_rope_stride_t,
                q_rope_stride_h,
                k_nope_stride_t,
                k_rope_stride_t,
                q_out_stride_t,
                q_out_stride_h,
                kv_stride_t,
                kv_stride_p,
                KV_PAGE_SIZE,
                q_nope_stride_t,
                q_nope_stride_h,
                NUM_Q_HEADS,
                NOPE_DIM,
                ROPE_DIM,
                ASSEMBLE_FULL_QUERY,
                SANITIZE,
                MAX_FINITE,
                ABSORB,
                NUM_WARPS,
            )
            return
    if KEY_RING > 0:
        KEY_BYTES: gl.constexpr = HEAD_DIM // 2
        SCALE_ROWS: gl.constexpr = PAGE_SIZE * (HEAD_DIM // 32) // KEY_BYTES
        code_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[KEY_BYTES, 16]], [PAGE_SIZE, KEY_BYTES], [1, 0]
        )
        scale_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        code_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=index_k_fp8,
            shape=(plane_rows, KEY_BYTES),
            strides=(KEY_BYTES, 1),
            block_shape=(PAGE_SIZE, KEY_BYTES),
            layout=code_layout,
        )
        scale_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=index_k_fp8,
            shape=(plane_rows, KEY_BYTES),
            strides=(KEY_BYTES, 1),
            block_shape=(SCALE_ROWS, KEY_BYTES),
            layout=scale_layout,
        )
        code_ring = gl.allocate_shared_memory(
            gl.uint8, [KEY_RING, PAGE_SIZE, KEY_BYTES], code_layout
        )
        scale_ring = gl.allocate_shared_memory(
            gl.uint8, [KEY_RING, SCALE_ROWS, KEY_BYTES], scale_layout
        )
    else:
        code_desc = None
        scale_desc = None
        code_ring = None
        scale_ring = None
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
    if SCORER_PROGRAMS > 0:
        share = tl.cdiv(total, SCORER_PROGRAMS)
    else:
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
                code_desc,
                scale_desc,
                code_ring,
                scale_ring,
                TAIL_ROWS,
            )
        before += (span_end + BLOCK_N - 1) // BLOCK_N


@gluon.constexpr_function
def _absorb_wmma_layout(NUM_WARPS, BLOCK_N):
    """A ``[16, BLOCK_N]`` absorbed-query tile, its 16-column blocks over the
    warps (warps past the blocks repeat them)."""
    warps = min(NUM_WARPS, BLOCK_N // 16)
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[[0, 1 << i] for i in range(warps.bit_length() - 1)]
        + [[0, 0]] * ((NUM_WARPS // warps).bit_length() - 1),
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )


@gluon.jit
def _absorb_query_tile_wmma(
    A,
    W,
    O,
    tile,
    num_tokens,
    A0: gl.constexpr,
    A1: gl.constexpr,
    W0: gl.constexpr,
    W1: gl.constexpr,
    O0: gl.constexpr,
    O1: gl.constexpr,
    HEADS: gl.constexpr,
    K: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """dsv41's ``_absorb_query_tile`` on this program's warps: output tile
    ``tile`` of ``O[t, h] = A[t, h] @ W[h].T``, each element one chain of
    16x16x32 WMMAs over K in order, rounded to ``A``'s dtype before the
    store, so its bits are that kernel's."""
    layout: gl.constexpr = _absorb_wmma_layout(NUM_WARPS, BLOCK_N)
    a_load: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NUM_WARPS, 1], [1, 0])
    w_load: gl.constexpr = gl.BlockedLayout([8, 1], [8, 4], [1, NUM_WARPS], [0, 1])
    blocks: gl.constexpr = N // BLOCK_N
    m0 = tile // (HEADS * blocks) * BLOCK_M
    h = tile // blocks % HEADS
    n0 = tile % blocks * BLOCK_N
    a_rows = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_load))
    a_k = gl.arange(0, K, layout=gl.SliceLayout(0, a_load))
    a = gl.load(
        A + a_rows[:, None] * A0 + h * A1 + a_k[None, :],
        mask=a_rows[:, None] < num_tokens,
        other=0.0,
    )
    w_k = gl.arange(0, K, layout=gl.SliceLayout(1, w_load))
    w_n = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, w_load))
    w = gl.load(W + h * W0 + w_n[None, :] * W1 + w_k[:, None])
    q = gl.amd.cdna5.wmma(
        gl.convert_layout(a, gl.DotOperandLayout(0, layout, 8)),
        gl.convert_layout(w, gl.DotOperandLayout(1, layout, 8)),
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=layout),
    )
    q = gl.convert_layout(q.to(A.dtype.element_ty), a_load)
    o_rows = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_load))
    o_n = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, a_load))
    gl.store(
        O + o_rows[:, None] * O0 + h * O1 + o_n[None, :],
        q,
        mask=o_rows[:, None] < num_tokens,
    )


@gluon.jit
def _sanitize_for_store(x, MAX_FINITE: gl.constexpr):
    """NaN -> 0 and clamp to +-MAX_FINITE, as the MLA write's sanitize."""
    x = x.to(gl.float32)
    x = gl.where(x != x, 0.0, x)
    return gl.minimum(gl.maximum(x, -MAX_FINITE), MAX_FINITE)


@gluon.jit
def _mla_nope_write_program(
    token,
    head,
    q_rope,
    k_nope,
    k_rope,
    q_out,
    kv_buffer,
    loc_ptr,
    q_nope,
    write_mask,
    loc_stride: gl.constexpr,
    q_rope_stride_t: gl.constexpr,
    q_rope_stride_h: gl.constexpr,
    k_nope_stride_t: gl.constexpr,
    k_rope_stride_t: gl.constexpr,
    q_out_stride_t: gl.constexpr,
    q_out_stride_h: gl.constexpr,
    kv_stride_t,
    kv_stride_p,
    KV_PAGE_SIZE: gl.constexpr,
    q_nope_stride_t: gl.constexpr,
    q_nope_stride_h: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    NOPE_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    ASSEMBLE_FULL_QUERY: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """A NoPE ``_mla_rope_set_kv_buffer_token`` program: query head ``head``
    below NUM_Q_HEADS (its NoPE part when assembling, then its RoPE columns,
    copied), the token's latent row at NUM_Q_HEADS (sanitized as there, then
    cast to the cache's dtype by the store)."""
    nope_layout: gl.constexpr = gl.BlockedLayout(
        [max(NOPE_DIM // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0]
    )
    rope_layout: gl.constexpr = gl.BlockedLayout(
        [max(ROPE_DIM // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0]
    )
    nope_offsets = gl.arange(0, NOPE_DIM, layout=nope_layout)
    rope_offsets = gl.arange(0, ROPE_DIM, layout=rope_layout)
    token = token.to(gl.int64)
    if head < NUM_Q_HEADS:
        out = q_out + token * q_out_stride_t + head * q_out_stride_h
        if ASSEMBLE_FULL_QUERY:
            gl.store(
                out + nope_offsets,
                gl.load(q_nope + token * q_nope_stride_t + head * q_nope_stride_h + nope_offsets),
            )
            out = out + NOPE_DIM
        gl.store(
            out + rope_offsets,
            gl.load(q_rope + token * q_rope_stride_t + head * q_rope_stride_h + rope_offsets),
        )
    else:
        loc = gl.load(loc_ptr + token * loc_stride).to(gl.int64)
        base = kv_buffer + (loc // KV_PAGE_SIZE) * kv_stride_p + (loc % KV_PAGE_SIZE) * kv_stride_t
        nope = gl.load(k_nope + token * k_nope_stride_t + nope_offsets)
        rope = gl.load(k_rope + token * k_rope_stride_t + rope_offsets)
        if SANITIZE:
            nope = _sanitize_for_store(nope, MAX_FINITE)
            rope = _sanitize_for_store(rope, MAX_FINITE)
        if write_mask is None:
            gl.store(base + nope_offsets, nope)
            gl.store(base + NOPE_DIM + rope_offsets, rope)
        else:
            owned = gl.load(write_mask + token)
            gl.store(base + nope_offsets, nope, mask=(nope_offsets < NOPE_DIM) & owned)
            gl.store(base + NOPE_DIM + rope_offsets, rope, mask=(rope_offsets < ROPE_DIM) & owned)


@gluon.jit
def _mla_prologue_program(
    rider,
    absorb_tiles,
    A,
    W,
    O,
    A0: gl.constexpr,
    A1: gl.constexpr,
    W0: gl.constexpr,
    W1: gl.constexpr,
    O0: gl.constexpr,
    O1: gl.constexpr,
    ABSORB_K: gl.constexpr,
    ABSORB_N: gl.constexpr,
    ABSORB_BLOCK_M: gl.constexpr,
    ABSORB_BLOCK_N: gl.constexpr,
    q_rope,
    k_nope,
    k_rope,
    q_out,
    kv_buffer,
    loc_ptr,
    q_nope,
    num_tokens,
    write_mask,
    loc_stride: gl.constexpr,
    q_rope_stride_t: gl.constexpr,
    q_rope_stride_h: gl.constexpr,
    k_nope_stride_t: gl.constexpr,
    k_rope_stride_t: gl.constexpr,
    q_out_stride_t: gl.constexpr,
    q_out_stride_h: gl.constexpr,
    kv_stride_t,
    kv_stride_p,
    KV_PAGE_SIZE: gl.constexpr,
    q_nope_stride_t: gl.constexpr,
    q_nope_stride_h: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    NOPE_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    ASSEMBLE_FULL_QUERY: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
    ABSORB: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Rider program ``rider`` of an index-logits launch: the absorbed MLA
    query's tiles first, then a token's NoPE query heads and latent row, the
    jobs the fused index-K write's programs make after its index work. Nothing
    in the launch reads their outputs, so no program waits."""
    if ABSORB and rider < absorb_tiles:
        _absorb_query_tile_wmma(
            A,
            W,
            O,
            rider,
            num_tokens,
            A0,
            A1,
            W0,
            W1,
            O0,
            O1,
            NUM_Q_HEADS,
            ABSORB_K,
            ABSORB_N,
            ABSORB_BLOCK_M,
            ABSORB_BLOCK_N,
            NUM_WARPS,
        )
    else:
        rider -= absorb_tiles
        _mla_nope_write_program(
            rider // (NUM_Q_HEADS + 1),
            rider % (NUM_Q_HEADS + 1),
            q_rope,
            k_nope,
            k_rope,
            q_out,
            kv_buffer,
            loc_ptr,
            q_nope,
            write_mask,
            loc_stride,
            q_rope_stride_t,
            q_rope_stride_h,
            k_nope_stride_t,
            k_rope_stride_t,
            q_out_stride_t,
            q_out_stride_h,
            kv_stride_t,
            kv_stride_p,
            KV_PAGE_SIZE,
            q_nope_stride_t,
            q_nope_stride_h,
            NUM_Q_HEADS,
            NOPE_DIM,
            ROPE_DIM,
            ASSEMBLE_FULL_QUERY,
            SANITIZE,
            MAX_FINITE,
            NUM_WARPS,
        )


@gluon.jit(do_not_specialize=("num_rows", "width", "group_size", "plane_rows"))
def _strided_rows_logits_kernel(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    lengths,
    pages,
    logits,
    num_rows,
    width,
    group_size,
    plane_rows,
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
    NUM_WARPS: gl.constexpr,
    KEY_RING: gl.constexpr,
    PROGRAMS: gl.constexpr,
    RIDER: gl.constexpr = False,
    rider_tiles=0,
    A=None,
    W=None,
    O=None,
    A0: gl.constexpr = 0,
    A1: gl.constexpr = 0,
    W0: gl.constexpr = 0,
    W1: gl.constexpr = 0,
    O0: gl.constexpr = 0,
    O1: gl.constexpr = 0,
    ABSORB_K: gl.constexpr = 0,
    ABSORB_N: gl.constexpr = 0,
    ABSORB_BLOCK_M: gl.constexpr = 16,
    ABSORB_BLOCK_N: gl.constexpr = 64,
    q_rope=None,
    k_nope=None,
    k_rope=None,
    q_out=None,
    kv_buffer=None,
    kv_loc=None,
    q_nope=None,
    rider_tokens=0,
    kv_write_mask=None,
    kv_loc_stride: gl.constexpr = 0,
    q_rope_stride_t: gl.constexpr = 0,
    q_rope_stride_h: gl.constexpr = 0,
    k_nope_stride_t: gl.constexpr = 0,
    k_rope_stride_t: gl.constexpr = 0,
    q_out_stride_t: gl.constexpr = 0,
    q_out_stride_h: gl.constexpr = 0,
    kv_stride_t=0,
    kv_stride_p=0,
    KV_PAGE_SIZE: gl.constexpr = 1,
    q_nope_stride_t: gl.constexpr = 0,
    q_nope_stride_h: gl.constexpr = 0,
    NUM_Q_HEADS: gl.constexpr = 0,
    NOPE_DIM: gl.constexpr = 0,
    ROPE_DIM: gl.constexpr = 0,
    ASSEMBLE_FULL_QUERY: gl.constexpr = False,
    SANITIZE: gl.constexpr = False,
    MAX_FINITE: gl.constexpr = 0.0,
    ABSORB: gl.constexpr = False,
):
    # One request's ROWS verify rows over mxfp4 pages streamed through a TDM
    # ring of KEY_RING slots, as _balanced_rows_logits_kernel's ring does with
    # SEQ_LENS. Program p scores key pages p, p + P, p + 2P, ... of the
    # PROGRAMS = P programs, so its first pages' ids, its queries and the
    # sequence length load together rather than one after another. With
    # RIDER, programs past them make the MLA prologue (_mla_prologue_program).
    program = gl.program_id(0)
    programs: gl.constexpr = PROGRAMS
    if RIDER:
        if program >= programs:
            _mla_prologue_program(
                program - programs,
                rider_tiles,
                A,
                W,
                O,
                A0,
                A1,
                W0,
                W1,
                O0,
                O1,
                ABSORB_K,
                ABSORB_N,
                ABSORB_BLOCK_M,
                ABSORB_BLOCK_N,
                q_rope,
                k_nope,
                k_rope,
                q_out,
                kv_buffer,
                kv_loc,
                q_nope,
                rider_tokens,
                kv_write_mask,
                kv_loc_stride,
                q_rope_stride_t,
                q_rope_stride_h,
                k_nope_stride_t,
                k_rope_stride_t,
                q_out_stride_t,
                q_out_stride_h,
                kv_stride_t,
                kv_stride_p,
                KV_PAGE_SIZE,
                q_nope_stride_t,
                q_nope_stride_h,
                NUM_Q_HEADS,
                NOPE_DIM,
                ROPE_DIM,
                ASSEMBLE_FULL_QUERY,
                SANITIZE,
                MAX_FINITE,
                ABSORB,
                NUM_WARPS,
            )
            return
    KEY_BYTES: gl.constexpr = HEAD_DIM // 2
    GROUPS: gl.constexpr = HEAD_DIM // 32
    SCALE_ROWS: gl.constexpr = PAGE_SIZE * GROUPS // KEY_BYTES
    PAGE_ROWS: gl.constexpr = PAGE_STRIDE_BYTES // KEY_BYTES
    code_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[KEY_BYTES, 16]], [PAGE_SIZE, KEY_BYTES], [1, 0]
    )
    scale_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    code_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=index_k_fp8,
        shape=(plane_rows, KEY_BYTES),
        strides=(KEY_BYTES, 1),
        block_shape=(PAGE_SIZE, KEY_BYTES),
        layout=code_layout,
    )
    scale_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=index_k_fp8,
        shape=(plane_rows, KEY_BYTES),
        strides=(KEY_BYTES, 1),
        block_shape=(SCALE_ROWS, KEY_BYTES),
        layout=scale_layout,
    )
    code_ring = gl.allocate_shared_memory(
        gl.uint8, [KEY_RING, PAGE_SIZE, KEY_BYTES], code_layout
    )
    scale_ring = gl.allocate_shared_memory(
        gl.uint8, [KEY_RING, SCALE_ROWS, KEY_BYTES], scale_layout
    )
    operand_layout: gl.constexpr = _rows_wmma_layout(NUM_WARPS, 64, ROWS)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, operand_layout, k_width=16)
    key_scale_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(
        dot_b_layout, [PAGE_SIZE, GROUPS]
    )
    out_layout: gl.constexpr = _rows_out_layout(NUM_WARPS, ROWS, PAGE_SIZE)
    row_layout: gl.constexpr = gl.SliceLayout(1, out_layout)
    columns = gl.arange(0, PAGE_SIZE, layout=gl.SliceLayout(0, out_layout))

    # The lead pages' ids load unmasked from columns clamped to the table;
    # pages past the request's span are replaced by page 0 before any load.
    last_column = width // PAGE_SIZE - 1
    lead = ()
    for ahead in gl.static_range(KEY_RING + 1):
        lead = lead + (
            gl.load(pages + gl.minimum(program + ahead * programs, last_column)),
        )
    seq_len = gl.load(lengths)
    query, query_scales, head_weights = _query_block(
        q,
        q_scales,
        weights,
        0,
        group_size,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        0,
        ROWS,
        PAGE_SIZE,
        HEAD_DIM,
        NUM_WARPS,
        True,
        CONVERT_QUERY=False,
    )
    # The group's last row sees the whole span.
    span_end = gl.minimum(gl.maximum(seq_len, 0), width)
    num_tiles = (
        gl.maximum((span_end + PAGE_SIZE - 1) // PAGE_SIZE - program, 0) + programs - 1
    ) // programs
    # Slots past the program's tiles load page 0, so every tile waits on the
    # same count of outstanding loads. They issue before the query operand's
    # layout conversion, whose barriers they would otherwise wait behind.
    for ahead in gl.static_range(KEY_RING - 1):
        _issue_key_page(
            code_desc,
            scale_desc,
            code_ring,
            scale_ring,
            ahead,
            gl.where(ahead < num_tiles, lead[ahead], 0),
            PAGE_SIZE,
            PAGE_ROWS,
        )
    next_page = gl.where(KEY_RING - 1 < num_tiles, lead[KEY_RING - 1], 0)
    later_page = gl.where(KEY_RING < num_tiles, lead[KEY_RING], 0)
    query = gl.convert_layout(query, gl.DotOperandLayout(0, operand_layout, k_width=16))
    rows = gl.arange(0, ROWS, layout=row_layout)
    row_valid = (rows < group_size) & (rows < num_rows)
    ends = gl.where(
        row_valid,
        gl.minimum(gl.maximum(seq_len - (group_size - 1) + rows, 0), width),
        0,
    )
    row_offsets = rows * logits_stride
    begins = gl.zeros_like(ends)
    for tile in range(num_tiles):
        # The slot refilled held the previous tile, already scored.
        _issue_key_page(
            code_desc,
            scale_desc,
            code_ring,
            scale_ring,
            (tile + KEY_RING - 1) % KEY_RING,
            next_page,
            PAGE_SIZE,
            PAGE_ROWS,
        )
        next_page = later_page
        later_page = gl.load(
            pages + program + (tile + KEY_RING + 1) * programs,
            mask=tile + KEY_RING + 1 < num_tiles,
            other=0,
        )
        gl.amd.cdna5.tdm.async_wait(2 * (KEY_RING - 1))
        slot = tile % KEY_RING
        key = code_ring.index(slot).permute([1, 0]).load(layout=dot_b_layout)
        key_scales = (
            scale_ring.index(slot).reshape([PAGE_SIZE, GROUPS]).load(key_scale_layout)
        )
        _store_tile_scores(
            query,
            query_scales,
            key,
            key_scales,
            head_weights,
            logits,
            row_offsets,
            row_valid,
            begins,
            ends,
            (program + tile * programs) * PAGE_SIZE + columns,
            model_scale,
            ROWS,
            PAGE_SIZE,
            NUM_WARPS,
            True,
        )
    gl.amd.cdna5.tdm.async_wait(0)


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


# The absorbed query's tiles: 16 rows of 64 columns, a 16-column block a warp.
_ABSORB_BLOCK_M = 16
_ABSORB_BLOCK_N = 64


def _rider_kwargs(mla_rope, mla_absorb):
    """The rider arguments and program count of an MLA prologue: the NoPE
    ``mla_rope_set_kv_buffer_args`` write ``mla_rope`` and, optionally, the
    ``(q_nope, w_kc, out)`` absorption of the fused index-K write."""
    if mla_rope is None:
        if mla_absorb is not None:
            raise ValueError("the MLA absorption rides with its write")
        return {}, 0
    (
        q_rope,
        k_nope,
        k_rope,
        q_out,
        kv_buffer,
        loc,
        _cos_sin_cache,
        _positions,
        q_nope,
        tokens,
        write_mask,
        loc_stride,
        q_rope_stride_t,
        q_rope_stride_h,
        k_nope_stride_t,
        k_rope_stride_t,
        q_out_stride_t,
        q_out_stride_h,
        kv_stride_t,
        kv_stride_p,
        kv_page_size,
        _cos_sin_stride,
        q_nope_stride_t,
        q_nope_stride_h,
        heads,
        nope_dim,
        rope_dim,
    ) = mla_rope.args
    constexprs = mla_rope.constexprs
    if constexprs["APPLY_ROPE"]:
        raise ValueError("the index-logits launch takes a NoPE MLA write only")
    kwargs = dict(
        RIDER=True,
        q_rope=q_rope,
        k_nope=k_nope,
        k_rope=k_rope,
        q_out=q_out,
        kv_buffer=kv_buffer,
        kv_loc=loc,
        q_nope=q_nope,
        rider_tokens=tokens,
        kv_write_mask=write_mask,
        kv_loc_stride=loc_stride,
        q_rope_stride_t=q_rope_stride_t,
        q_rope_stride_h=q_rope_stride_h,
        k_nope_stride_t=k_nope_stride_t,
        k_rope_stride_t=k_rope_stride_t,
        q_out_stride_t=q_out_stride_t,
        q_out_stride_h=q_out_stride_h,
        kv_stride_t=kv_stride_t,
        kv_stride_p=kv_stride_p,
        KV_PAGE_SIZE=kv_page_size,
        q_nope_stride_t=q_nope_stride_t,
        q_nope_stride_h=q_nope_stride_h,
        NUM_Q_HEADS=heads,
        NOPE_DIM=nope_dim,
        ROPE_DIM=rope_dim,
        ASSEMBLE_FULL_QUERY=constexprs["ASSEMBLE_FULL_QUERY"],
        SANITIZE=constexprs["SANITIZE"],
        MAX_FINITE=constexprs["MAX_FINITE"],
    )
    tiles = 0
    if mla_absorb is not None:
        a, w_kc, out = mla_absorb
        k, n = w_kc.shape[1:]
        if (
            a.shape != (tokens, heads, k)
            or out.shape != (tokens, heads, n)
            or a.dtype != torch.bfloat16
            or w_kc.dtype != torch.bfloat16
            or a.stride(2) != 1
            or w_kc.stride(1) != 1
            or out.stride(2) != 1
            or k % 32
            or n % _ABSORB_BLOCK_N
        ):
            raise ValueError(
                f"absorbing {tuple(a.shape)} by {tuple(w_kc.shape)} into "
                f"{tuple(out.shape)} does not match the write's {tokens} tokens "
                f"and {heads} heads"
            )
        weight = w_kc.transpose(1, 2)
        tiles = triton.cdiv(tokens, _ABSORB_BLOCK_M) * heads * (n // _ABSORB_BLOCK_N)
        kwargs.update(
            ABSORB=True,
            rider_tiles=tiles,
            A=a,
            W=weight,
            O=out,
            A0=a.stride(0),
            A1=a.stride(1),
            W0=weight.stride(0),
            W1=weight.stride(1),
            O0=out.stride(0),
            O1=out.stride(1),
            ABSORB_K=k,
            ABSORB_N=n,
            ABSORB_BLOCK_M=_ABSORB_BLOCK_M,
            ABSORB_BLOCK_N=_ABSORB_BLOCK_N,
        )
    return kwargs, tiles + tokens * (heads + 1)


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
    ring=None,
    mla_rope=None,
    mla_absorb=None,
):
    """``ring`` overrides the choice of the TDM page ring (mxfp4 only).
    ``mla_rope`` / ``mla_absorb``: an MLA prologue that rides the launch in
    programs of its own (:func:`_rider_kwargs`)."""
    rider, rider_programs = _rider_kwargs(mla_rope, mla_absorb)
    width = pages.shape[1] * page_size
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        if rider:
            raise ValueError("an MLA prologue rides a launch with key tiles")
        return logits
    requests = rows // group_size
    group_rows = triton.next_power_of_2(group_size)
    num_warps = min(group_rows, 4)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    operands, q_scale_strides, row_bytes, mxfp4 = _plane_inputs(
        q, q_scales, index_k_cache
    )
    if ring is None:
        ring = mxfp4 and (
            group_size == 8 or (group_size == 6 and requests >= _RING_MIN_REQUESTS)
        )
    programs = (
        _RING_PROGRAMS_PER_CU if ring else _PROGRAMS_PER_CU
    ) * _device_compute_units(device_index)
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
    if requests == 1 and not ring:
        if rider:
            raise ValueError("an MLA prologue rides the strided or balanced launch")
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
    elif ring and seq_lens and requests == 1 and group_size == group_rows:
        _strided_rows_logits_kernel[(programs + rider_programs,)](
            *inputs,
            lengths,
            pages,
            logits,
            rows,
            width,
            group_size,
            index_k_cache.numel() // (_HEAD_DIM // 2),
            *scalars,
            PAGE_SIZE=page_size,
            PAGE_STRIDE_BYTES=page_size * row_bytes,
            HEAD_DIM=_HEAD_DIM,
            ROWS=group_rows,
            NUM_WARPS=num_warps,
            KEY_RING=_KEY_RING,
            PROGRAMS=programs,
            num_warps=num_warps,
            **rider,
        )
    else:
        if ring:
            meta.update(
                BLOCK_N=page_size,
                KEY_RING=_KEY_RING,
                TAIL_ROWS=2 if group_size == 6 else 0,
            )
        if rider:
            meta.update(SCORER_PROGRAMS=programs, **rider)
        _balanced_rows_logits_kernel[(programs + rider_programs,)](
            *inputs,
            lengths,
            pages,
            logits,
            rows,
            requests,
            width,
            group_size,
            index_k_cache.numel() // (_HEAD_DIM // 2),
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
    mla_rope=None,
    mla_absorb=None,
) -> torch.Tensor:
    """Score each query row against its compact owned pages, ``query_group_size``
    consecutive rows (one request's verify rows, whose page lists are prefixes
    of the last row's) per program.

    Returns ``[rows, columns * page_size]`` FP32 logits of which only each
    row's first ``lengths`` columns are written, NaN and infinite scores as
    -inf; :func:`owned_rows_logits_supported` must hold. A NaN head score (a
    NaN query or key scale) adds zero to its row's logit, as a negative one
    does. ``mla_rope`` and ``mla_absorb``, as the fused index-K write takes
    them, make that launch's MLA query assembly, latent write and absorption
    in programs of their own, with the same bits.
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
        mla_rope=mla_rope,
        mla_absorb=mla_absorb,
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
    mla_rope=None,
    mla_absorb=None,
) -> torch.Tensor:
    """Score each request's ``q_len_per_req`` verify rows together over its
    block-table pages, verify row j seeing ``seq_len - (q_len_per_req - 1) + j``
    keys.

    Returns ``[rows, block_table columns * page_size]`` FP32 logits of which
    only each row's visible prefix is written, NaN and infinite scores as
    -inf; :func:`owned_rows_logits_supported` (``block_table`` as ``pages``)
    must hold. A NaN head score adds zero to its row's logit, as a negative
    one does. ``mla_rope`` / ``mla_absorb``: an MLA prologue in programs of
    its own, as :func:`launch_gluon_dsa_owned_rows_logits_gfx1250` takes it.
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
        mla_rope=mla_rope,
        mla_absorb=mla_absorb,
    )


# Prefill tile: sixteen rows over four warps (four rows' heads per warp) and
# 64-key tiles beat wider tiles, which spill, on MI455X.
_PREFILL_ROWS = 16
_PREFILL_WARPS = 4
_PREFILL_BLOCK_N = 64
_PREFILL_PROGRAMS_PER_CU = 8
# Up to this many row groups, where the grid above leaves each program fewer
# than _PREFILL_SHORT_RUN_TILES key tiles, one round of two programs per CU
# over longer runs beats four rounds of short ones: every program loads its
# group's queries and fills its two-tile pipeline again.
_PREFILL_FEW_GROUPS = 8
_PREFILL_SHORT_RUN_TILES = 24
_PREFILL_FEW_GROUPS_PROGRAMS_PER_CU = 2


def prefill_rows_logits_supported(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    *,
    page_size: int,
    logits_rows: int,
    logits_width: int | None = None,
) -> bool:
    """Whether :func:`launch_gluon_dsa_prefill_rows_logits_gfx1250` scores
    ``logits_rows``-row chunks of these prefill rows (into ``logits_width``
    columns, if given): FP8 queries over a packed FP8 plane or mxfp4 queries
    over an mxfp4 plane (:func:`_plane_format`), every offset (and every
    slot) within int32."""
    if _plane_format(q, q_scales, index_k_cache) is None:
        return False
    if page_size != _PAGE_SIZE:
        return False
    extents = [index_k_cache.nbytes, q.nbytes, weights.nbytes, q_scales.nbytes]
    if logits_width is None:
        extents.append(logits_rows * kv_workspace_slots.numel() * 4)
    else:
        extents += [kv_workspace_slots.nbytes, logits_rows * logits_width * 4]
    return all(nbytes < 2**31 for nbytes in extents)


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
    logits_width: int | None = None,
    group_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score prefill rows over workspace rows, ``_PREFILL_ROWS`` consecutive rows per
    program sharing every key tile of the union of their ``[row_starts,
    row_ends)`` ranges; ``kv_workspace_slots`` maps workspace rows to cache
    slots. ``group_rows`` (int32, groups + 1 ascending rows from 0 to the
    row count, at most ``_PREFILL_ROWS`` apart) names each program's rows
    instead, so a group need not hold rows of two requests.

    Returns ``[rows, workspace rows]`` FP32 logits of which only each row's
    range is written, NaN and infinite scores as -inf;
    :func:`prefill_rows_logits_supported` must hold. A NaN head score (a
    NaN query or key scale) adds zero to its row's logit, as a negative one
    does. With
    ``logits_width`` (at least the longest row) they are ``[rows,
    logits_width]`` instead, row ``r``'s column ``j`` holding workspace row
    ``row_starts[r] + j``.
    """
    rows = q.shape[0]
    width = kv_workspace_slots.numel()
    logits = torch.empty(
        (rows, width if logits_width is None else logits_width),
        dtype=torch.float32,
        device=q.device,
    )
    if rows == 0 or width == 0:
        return logits
    if group_rows is None:
        groups = triton.cdiv(rows, _PREFILL_ROWS)
    else:
        groups = group_rows.numel() - 1
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # Runs are sized by a row's range, which the logits width bounds.
    tiles = triton.cdiv(logits.shape[1], _PREFILL_BLOCK_N)
    cus = _device_compute_units(device_index)
    splits = max(1, min(triton.cdiv(_PREFILL_PROGRAMS_PER_CU * cus, groups), tiles))
    if (
        groups <= _PREFILL_FEW_GROUPS
        and triton.cdiv(tiles, splits) < _PREFILL_SHORT_RUN_TILES
    ):
        # Floor: a split past the round would wait for a whole second one.
        splits = max(1, min(_PREFILL_FEW_GROUPS_PROGRAMS_PER_CU * cus // groups, tiles))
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
        **({} if logits_width is None else {"ROW_RELATIVE": True}),
        **({} if group_rows is None else {"group_rows": group_rows}),
        num_warps=_PREFILL_WARPS,
    )
    return logits
