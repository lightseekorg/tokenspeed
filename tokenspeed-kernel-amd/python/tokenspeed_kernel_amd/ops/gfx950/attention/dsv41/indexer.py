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

"""GFX950 DeepSeek V4.1 CSA2 indexer.

Scores page-planar MXFP4 index-K with an ``mfma_scaled`` e2m1 tile.
The tokenspeed-kernel adapter owns query packing, bounded query tiling, and
selection.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

__all__ = [
    "dsv41_index_logits_gfx950",
    "launch_gluon_dsv41_index_block_select_gfx950",
    "launch_gluon_dsv41_index_topk_select_gfx950",
    "new_block_maxima",
    "select_parts_gfx950",
]

_HEAD_DIM = 128
_PACKED_DIM = gl.constexpr(_HEAD_DIM // 2)
_SCALE_DIM = gl.constexpr(_HEAD_DIM // 32)
_PAGE_SIZE = 64
_BLOCK_N = gl.constexpr(32)
_HEADS_PER_MFMA = gl.constexpr(16)
_CHUNK_N = 256


@gluon.constexpr_function
def _indexer_mfma_layouts(NUM_WARPS: gl.constexpr):
    mfma = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [_HEADS_PER_MFMA, _SCALE_DIM])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [_BLOCK_N, _SCALE_DIM])
    return mfma, dot_a, dot_b, a_scale, b_scale


@gluon.jit
def _load_query_group(
    q,
    q_scales,
    weights,
    token,
    head_base: gl.constexpr,
    stride_q_token,
    stride_q_head,
    stride_q_scale_token,
    stride_q_scale_head,
    stride_w_token,
    stride_w_head,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    a_scale_layout: gl.constexpr,
):
    heads = gl.arange(0, _HEADS_PER_MFMA, layout=gl.SliceLayout(1, dot_a_layout))[
        :, None
    ]
    packed_dims = gl.arange(0, _PACKED_DIM, layout=gl.SliceLayout(0, dot_a_layout))[
        None, :
    ]
    q_values = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            token * stride_q_token + (head_base + heads) * stride_q_head + packed_dims
        ).to(gl.int32),
        cache=".cg",
    )

    scale_heads = gl.arange(
        0, _HEADS_PER_MFMA, layout=gl.SliceLayout(1, a_scale_layout)
    )[:, None]
    scale_groups = gl.arange(0, _SCALE_DIM, layout=gl.SliceLayout(0, a_scale_layout))[
        None, :
    ]
    scales = gl.amd.cdna4.buffer_load(
        ptr=q_scales,
        offsets=(
            token * stride_q_scale_token
            + (head_base + scale_heads) * stride_q_scale_head
            + scale_groups
        ).to(gl.int32),
        cache=".cg",
    )
    weight_heads = gl.arange(0, _HEADS_PER_MFMA, layout=gl.SliceLayout(1, mfma_layout))
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights,
        offsets=(
            token * stride_w_token + (head_base + weight_heads) * stride_w_head
        ).to(gl.int32),
        cache=".cg",
    ).to(gl.float32)
    return q_values, scales, head_weights


_MFMA_HEADS = 32


@gluon.jit
def _csa2_page_rows(
    positions,
    valid,
    page_table,
    candidates,
    query,
    table_stride,
    cand_stride,
    num_pages,
    visible,
    PAGE_SIZE: gl.constexpr,
    table_width,
    CANDIDATES: gl.constexpr,
):
    if CANDIDATES >= 0:
        block = gl.amd.cdna4.buffer_load(
            ptr=candidates,
            offsets=(query * cand_stride + positions // 8).to(gl.int32),
            mask=valid,
            other=-1,
        ).to(gl.int64)
        logical = gl.where(block >= 0, block * 8 + positions % 8, -1)
        valid = valid & (logical >= 0) & (logical < visible)
    else:
        logical = positions.to(gl.int64)
        valid = valid & (logical < visible)
    logical_page = logical // PAGE_SIZE
    safe_page = gl.minimum(gl.maximum(logical_page, 0), table_width - 1)
    physical = gl.amd.cdna4.buffer_load(
        ptr=page_table,
        offsets=(query * table_stride + safe_page).to(gl.int32),
        mask=valid,
        other=-1,
    ).to(gl.int64)
    valid = valid & (physical >= 0) & (physical < num_pages)
    return gl.where(valid, physical, 0), logical % PAGE_SIZE, valid


def _index_launch_metadata(grid, kernel, args):
    """Describe the score capacity without reading device-resident lengths."""
    queries, width = args["logits"].shape
    heads = args["NUM_HEADS"]
    return {
        "name": kernel.name,
        "flops4": 2 * queries * heads * width * 128,
        "bytes": queries * width * 68
        + args["q"].numel() * args["q"].element_size() * grid[1]
        + args["logits"].numel() * args["logits"].element_size(),
    }


@gluon.jit(
    launch_metadata=_index_launch_metadata,
    do_not_specialize=(
        "table_stride",
        "table_width",
        "cand_stride",
        "logits_stride",
        "num_pages",
    ),
)
def gluon_dsv41_index_topk_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    candidates,
    logits,
    stride_q_token,
    stride_q_head,
    stride_q_scale_token,
    stride_q_scale_head,
    stride_w_token,
    stride_w_head,
    table_stride,
    cand_stride,
    logits_stride,
    page_stride_bytes,
    num_pages,
    max_candidates,
    NUM_HEADS: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    table_width,
    CANDIDATES: gl.constexpr,
    SCORE_CHUNK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    token = gl.program_id(0)
    split = gl.program_id(1)
    # Raw lengths may be int64 and exceed int32. Clamp before narrowing so
    # an oversized length cannot wrap negative and hide valid cache rows.
    vis = gl.minimum(
        gl.maximum(gl.load(visible + token).to(gl.int64), 0),
        table_width * PAGE_SIZE,
    ).to(gl.int32)
    if CANDIDATES >= 0:
        # Every candidate column is written, -inf when it maps to no row.
        width = CANDIDATES * 8
    else:
        # Block selection reads whole 8-row blocks: write -inf up to the end
        # of the last visible block.
        width = (vis + 7) // 8 * 8
    scored_end = gl.minimum(width, max_candidates)
    if split * SCORE_CHUNK >= scored_end:
        return

    layouts: gl.constexpr = _indexer_mfma_layouts(NUM_WARPS)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    query_0, query_scale_0, weight_0, query_1, query_scale_1, weight_1 = (
        _qtile_load_queries(
            q,
            q_scales,
            weights,
            token,
            stride_q_token,
            stride_q_head,
            stride_q_scale_token,
            stride_q_scale_head,
            stride_w_token,
            stride_w_head,
            mfma_layout,
            dot_a_layout,
            a_scale_layout,
        )
    )
    output_columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mfma_layout))
    table_row = page_table + token * table_stride
    # The grid is bounded independently of the row capacity: CTA ``split``
    # scores chunks split, split + splits, ... below the query's scored end.
    for candidate_start in range(
        split * SCORE_CHUNK, scored_end, gl.num_programs(1) * SCORE_CHUNK
    ):
        candidate_end = gl.minimum(scored_end, candidate_start + SCORE_CHUNK)
        _score_token_chunk(
            index_k_cache,
            table_row,
            candidates,
            logits,
            token,
            candidate_start,
            candidate_end,
            cand_stride,
            logits_stride,
            page_stride_bytes,
            num_pages,
            vis,
            table_width,
            query_0,
            query_scale_0,
            weight_0,
            query_1,
            query_scale_1,
            weight_1,
            output_columns,
            CANDIDATES,
            BLOCK_N,
            CHUNK_N,
            mfma_layout,
            dot_b_layout,
            b_scale_layout,
        )


@gluon.jit
def _score_token_chunk(
    index_k_cache,
    table_row,
    candidates,
    logits,
    token,
    candidate_start,
    candidate_end,
    cand_stride,
    logits_stride,
    page_stride_bytes,
    num_pages,
    vis,
    table_width,
    query_0,
    query_scale_0,
    weight_0,
    query_1,
    query_scale_1,
    weight_1,
    output_columns,
    CANDIDATES: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    key, key_scales, live = _token_tile_keys(
        index_k_cache,
        table_row,
        candidates,
        token,
        candidate_start,
        candidate_end,
        cand_stride,
        page_stride_bytes,
        num_pages,
        vis,
        table_width,
        CANDIDATES,
        mfma_layout,
        dot_b_layout,
        b_scale_layout,
    )
    key_1, key_scales_1, live_1 = _token_tile_keys(
        index_k_cache,
        table_row,
        candidates,
        token,
        candidate_start + BLOCK_N,
        candidate_end,
        cand_stride,
        page_stride_bytes,
        num_pages,
        vis,
        table_width,
        CANDIDATES,
        mfma_layout,
        dot_b_layout,
        b_scale_layout,
    )
    for tile_offset in range(0, CHUNK_N, BLOCK_N):
        tile_start = candidate_start + tile_offset
        # Keep two key tiles in flight: each tile's loads wait on its page
        # (and candidate) lookups. Both head groups share one key tile.
        key_2, key_scales_2, live_2 = _token_tile_keys(
            index_k_cache,
            table_row,
            candidates,
            token,
            tile_start + 2 * BLOCK_N,
            candidate_end,
            cand_stride,
            page_stride_bytes,
            num_pages,
            vis,
            table_width,
            CANDIDATES,
            mfma_layout,
            dot_b_layout,
            b_scale_layout,
        )
        scores = _qtile_score(
            query_0,
            query_scale_0,
            weight_0,
            query_1,
            query_scale_1,
            weight_1,
            key,
            key_scales,
            mfma_layout,
        )
        positions = tile_start + output_columns
        # Columns below the scored width that map to no row are written -inf,
        # so callers need not pre-fill the logits.
        gl.store(
            logits + token * logits_stride + positions,
            gl.where(live, scores, -float("inf")),
            mask=positions < candidate_end,
        )
        key = key_1
        key_scales = key_scales_1
        live = live_1
        key_1 = key_2
        key_scales_1 = key_scales_2
        live_1 = live_2


@gluon.jit
def _qtile_load_keys(
    cache,
    table,
    tile_start,
    end,
    page_stride_bytes,
    num_pages,
    table_width,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    # The live columns [tile_start, end) stay within one 64-row page, so one
    # scalar page lookup suffices: tiles are 32-aligned (shared-table scorer,
    # chunks that are a multiple of 32), or the chunk size divides 64 and
    # ``end`` is clamped to the chunk's end within that page. Do not mask by
    # anything wider than the chunk end.
    page = gl.load(table + gl.minimum(tile_start // 64, table_width - 1)).to(gl.int64)
    page_ok = (page >= 0) & (page < num_pages)
    base = cache + gl.where(page_ok, page, 0) * page_stride_bytes
    row0 = tile_start % 64
    packed_dims = gl.arange(0, _PACKED_DIM, layout=gl.SliceLayout(1, dot_b_layout))[
        :, None
    ]
    columns = gl.arange(0, _BLOCK_N, layout=gl.SliceLayout(0, dot_b_layout))[None, :]
    key = gl.load(
        base + ((row0 + columns) * _PACKED_DIM + packed_dims),
        mask=(tile_start + columns) < end,
        other=0,
    )
    scale_columns = gl.arange(0, _BLOCK_N, layout=gl.SliceLayout(1, b_scale_layout))[
        :, None
    ]
    scale_groups = gl.arange(0, _SCALE_DIM, layout=gl.SliceLayout(0, b_scale_layout))[
        None, :
    ]
    key_scales = gl.load(
        base + (64 * _PACKED_DIM + (row0 + scale_columns) * _SCALE_DIM + scale_groups),
        mask=(tile_start + scale_columns) < end,
        other=127,
    )
    return key, key_scales, page_ok


@gluon.jit
def _qtile_load_queries(
    q,
    q_scales,
    weights,
    token,
    stride_q_token,
    stride_q_head,
    stride_q_scale_token,
    stride_q_scale_head,
    stride_w_token,
    stride_w_head,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    a_scale_layout: gl.constexpr,
):
    query_0, query_scale_0, weight_0 = _load_query_group(
        q,
        q_scales,
        weights,
        token,
        0,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    query_1, query_scale_1, weight_1 = _load_query_group(
        q,
        q_scales,
        weights,
        token,
        16,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    return query_0, query_scale_0, weight_0, query_1, query_scale_1, weight_1


@gluon.jit
def _qtile_score(
    query_0,
    query_scale_0,
    weight_0,
    query_1,
    query_scale_1,
    weight_1,
    key,
    key_scales,
    mfma_layout: gl.constexpr,
):
    zero = gl.zeros([_HEADS_PER_MFMA, _BLOCK_N], dtype=gl.float32, layout=mfma_layout)
    heads_0 = gl.amd.cdna4.mfma_scaled(
        a=query_0,
        a_scale=query_scale_0,
        a_format="e2m1",
        b=key,
        b_scale=key_scales,
        b_format="e2m1",
        acc=zero,
    )
    heads_0 = gl.maximum(heads_0, 0.0, propagate_nan=tl.PropagateNan.ALL)
    scores = gl.sum(heads_0 * weight_0[:, None], axis=0)
    heads_1 = gl.amd.cdna4.mfma_scaled(
        a=query_1,
        a_scale=query_scale_1,
        a_format="e2m1",
        b=key,
        b_scale=key_scales,
        b_format="e2m1",
        acc=zero,
    )
    heads_1 = gl.maximum(heads_1, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return scores + gl.sum(heads_1 * weight_1[:, None], axis=0)


@gluon.jit
def _qtile_store(
    logits, token, logits_stride, positions, bound, limit, page_ok, scores
):
    # Write -inf up to the end of the last visible 8-row block, which block
    # selection reads whole.
    gl.store(
        logits + token * logits_stride + positions,
        gl.where(page_ok & (positions < bound), scores, -float("inf")),
        mask=(positions < (bound + 7) // 8 * 8) & (positions < limit),
    )


@gluon.jit
def _token_tile_keys(
    cache,
    table_row,
    candidates,
    token,
    tile_start,
    end,
    cand_stride,
    page_stride_bytes,
    num_pages,
    visible,
    table_width,
    CANDIDATES: gl.constexpr,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    """One query's 32-column key tile, its scales, and its live columns."""
    if CANDIDATES < 0:
        key, key_scales, page_ok = _qtile_load_keys(
            cache,
            table_row,
            tile_start,
            end,
            page_stride_bytes,
            num_pages,
            table_width,
            dot_b_layout,
            b_scale_layout,
        )
        columns = tile_start + gl.arange(
            0, _BLOCK_N, layout=gl.SliceLayout(0, mfma_layout)
        )
        live = (columns < end) & (columns < visible) & page_ok
    else:
        packed_dims = gl.arange(0, _PACKED_DIM, layout=gl.SliceLayout(1, dot_b_layout))[
            :, None
        ]
        columns = (
            tile_start
            + gl.arange(0, _BLOCK_N, layout=gl.SliceLayout(0, dot_b_layout))[None, :]
        )
        pages, page_rows, valid = _csa2_page_rows(
            columns,
            columns < end,
            table_row,
            candidates,
            token,
            0,
            cand_stride,
            num_pages,
            visible,
            64,
            table_width,
            CANDIDATES,
        )
        key = gl.load(
            cache
            + (pages * page_stride_bytes + page_rows.to(gl.int64) * _PACKED_DIM)
            + packed_dims,
            mask=valid,
            other=0,
        )
        scale_columns = (
            tile_start
            + gl.arange(0, _BLOCK_N, layout=gl.SliceLayout(1, b_scale_layout))[:, None]
        )
        scale_groups = gl.arange(
            0, _SCALE_DIM, layout=gl.SliceLayout(0, b_scale_layout)
        )[None, :]
        scale_pages, scale_rows, scale_valid = _csa2_page_rows(
            scale_columns,
            scale_columns < end,
            table_row,
            candidates,
            token,
            0,
            cand_stride,
            num_pages,
            visible,
            64,
            table_width,
            CANDIDATES,
        )
        key_scales = gl.load(
            cache
            + (
                scale_pages * page_stride_bytes
                + 64 * _PACKED_DIM
                + scale_rows.to(gl.int64) * _SCALE_DIM
            )
            + scale_groups,
            mask=scale_valid,
            other=127,
        )
        out_columns = tile_start + gl.arange(
            0, _BLOCK_N, layout=gl.SliceLayout(0, mfma_layout)
        )
        _, _, live = _csa2_page_rows(
            out_columns,
            out_columns < end,
            table_row,
            candidates,
            token,
            0,
            cand_stride,
            num_pages,
            visible,
            64,
            table_width,
            CANDIDATES,
        )
    return key, key_scales, live


def _qtile_launch_metadata(grid, kernel, args):
    queries, width = args["logits"].shape
    return {
        "name": kernel.name,
        "flops4": 2 * queries * 32 * width * 128,
        "bytes": grid[0] * width * 68 + queries * width * 4,
    }


@gluon.jit(
    launch_metadata=_qtile_launch_metadata,
    do_not_specialize=("queries", "table_width", "max_candidates"),
)
def gluon_dsv41_index_qtile_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    logits,
    queries,
    stride_q_token,
    stride_q_head,
    stride_q_scale_token,
    stride_q_scale_head,
    stride_w_token,
    stride_w_head,
    logits_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    max_candidates,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # Four consecutive queries sharing one page table row score each key tile.
    first = gl.program_id(0) * 4
    candidate_start = gl.program_id(1) * CHUNK_N
    layouts: gl.constexpr = _indexer_mfma_layouts(NUM_WARPS)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    token_0 = first
    token_1 = gl.minimum(first + 1, queries - 1)
    token_2 = gl.minimum(first + 2, queries - 1)
    token_3 = gl.minimum(first + 3, queries - 1)
    capacity = gl.minimum(table_width * 64, max_candidates)
    vis_0 = gl.minimum(
        gl.maximum(gl.load(visible + token_0).to(gl.int64), 0), capacity
    ).to(gl.int32)
    vis_1 = gl.where(
        first + 1 < queries,
        gl.minimum(gl.maximum(gl.load(visible + token_1).to(gl.int64), 0), capacity).to(
            gl.int32
        ),
        0,
    )
    vis_2 = gl.where(
        first + 2 < queries,
        gl.minimum(gl.maximum(gl.load(visible + token_2).to(gl.int64), 0), capacity).to(
            gl.int32
        ),
        0,
    )
    vis_3 = gl.where(
        first + 3 < queries,
        gl.minimum(gl.maximum(gl.load(visible + token_3).to(gl.int64), 0), capacity).to(
            gl.int32
        ),
        0,
    )
    candidate_end = gl.maximum(gl.maximum(vis_0, vis_1), gl.maximum(vis_2, vis_3))
    candidate_end = gl.minimum(candidate_end, candidate_start + CHUNK_N)
    if candidate_start >= candidate_end:
        return

    qa_0, qsa_0, wa_0, qb_0, qsb_0, wb_0 = _qtile_load_queries(
        q,
        q_scales,
        weights,
        token_0,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    qa_1, qsa_1, wa_1, qb_1, qsb_1, wb_1 = _qtile_load_queries(
        q,
        q_scales,
        weights,
        token_1,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    qa_2, qsa_2, wa_2, qb_2, qsb_2, wb_2 = _qtile_load_queries(
        q,
        q_scales,
        weights,
        token_2,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    qa_3, qsa_3, wa_3, qb_3, qsb_3, wb_3 = _qtile_load_queries(
        q,
        q_scales,
        weights,
        token_3,
        stride_q_token,
        stride_q_head,
        stride_q_scale_token,
        stride_q_scale_head,
        stride_w_token,
        stride_w_head,
        mfma_layout,
        dot_a_layout,
        a_scale_layout,
    )
    output_columns = gl.arange(0, _BLOCK_N, layout=gl.SliceLayout(0, mfma_layout))
    key, key_scales, page_ok = _qtile_load_keys(
        index_k_cache,
        page_table,
        candidate_start,
        candidate_end,
        page_stride_bytes,
        num_pages,
        table_width,
        dot_b_layout,
        b_scale_layout,
    )
    for tile_offset in range(0, CHUNK_N, _BLOCK_N):
        tile_start = candidate_start + tile_offset
        # Prefetch the next tile before this tile's MFMAs.
        next_key, next_key_scales, next_page_ok = _qtile_load_keys(
            index_k_cache,
            page_table,
            tile_start + _BLOCK_N,
            candidate_end,
            page_stride_bytes,
            num_pages,
            table_width,
            dot_b_layout,
            b_scale_layout,
        )
        positions = tile_start + output_columns
        _qtile_store(
            logits,
            token_0,
            logits_stride,
            positions,
            vis_0,
            max_candidates,
            page_ok,
            _qtile_score(
                qa_0, qsa_0, wa_0, qb_0, qsb_0, wb_0, key, key_scales, mfma_layout
            ),
        )
        _qtile_store(
            logits,
            token_1,
            logits_stride,
            positions,
            vis_1,
            max_candidates,
            page_ok,
            _qtile_score(
                qa_1, qsa_1, wa_1, qb_1, qsb_1, wb_1, key, key_scales, mfma_layout
            ),
        )
        _qtile_store(
            logits,
            token_2,
            logits_stride,
            positions,
            vis_2,
            max_candidates,
            page_ok,
            _qtile_score(
                qa_2, qsa_2, wa_2, qb_2, qsb_2, wb_2, key, key_scales, mfma_layout
            ),
        )
        _qtile_store(
            logits,
            token_3,
            logits_stride,
            positions,
            vis_3,
            max_candidates,
            page_ok,
            _qtile_score(
                qa_3, qsa_3, wa_3, qb_3, qsb_3, wb_3, key, key_scales, mfma_layout
            ),
        )
        key = next_key
        key_scales = next_key_scales
        page_ok = next_page_ok


_GROUP_ROWS = gl.constexpr(6)
_GROUP_TILE = gl.constexpr(64)
_GROUP_HEADS = gl.constexpr(32)
_GROUP_STAGES = gl.constexpr(2)
# Groups whose tile counts a program sums at a time, one a lane.
_WALK_BLOCK = gl.constexpr(64)
_WALK_LAYOUT = gl.constexpr(gl.BlockedLayout([1], [64], [1], [0]))
# Per-device resident waves of the grouped and candidate scorers. They come from
# the register and LDS use of the first compiled launch; later launches reuse
# them to size the grid.
_group_slot_cache = {}
_CAND_STAGES = gl.constexpr(3)
_candidate_slot_cache = {}
# A key's two lane-group head sums in one lane, key L in lane L.
_GROUP_OUT = gl.constexpr(gl.BlockedLayout([2, 1], [1, 64], [1, 1], [0, 1]))
# [lane group, n-tile, key]: lane 32 n + i, both lane groups in registers.
_GROUP_JOIN = gl.constexpr(
    gl.BlockedLayout([2, 1, 1], [1, 2, 32], [1, 1, 1], [2, 1, 0])
)


@gluon.constexpr_function
def _group_layouts():
    """Layouts of the grouped and candidate scorers' 32x32x64 scaled FP4 MFMA.

    Returns:
        A tuple of eight layouts, by position:
            0 mfma: the MFMA output, [32 heads, 32 keys].
            1 dot_a: the query operand (A), [32 heads, 64 packed bytes].
            2 dot_b: the key operand (B), [64 packed bytes, 32 keys].
            3 a_scale: the query scales of all 128 dims, [32 heads, 4 groups].
            4 b_scale: the key scales of all 128 dims, [64 keys, 4 groups].
            5 a_half: the query scales of one half of the dims,
                [32 heads, 2 groups].
            6 b_half: the key scales of one half of the dims, [64 keys, 2 groups].
            7 b_item: the key scales of one 32-key item and one half of the
                dims, [32 keys, 2 groups].
    """
    mfma = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=False, warps_per_cta=[1, 1]
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [_GROUP_HEADS, _SCALE_DIM])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [_GROUP_TILE, _SCALE_DIM])
    a_half = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [_GROUP_HEADS, _SCALE_DIM // 2])
    b_half = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [_GROUP_TILE, _SCALE_DIM // 2])
    b_item = gl.amd.cdna4.get_mfma_scale_layout(
        dot_b, [_GROUP_TILE // 2, _SCALE_DIM // 2]
    )
    return mfma, dot_a, dot_b, a_scale, b_scale, a_half, b_half, b_item


@gluon.jit
def _group_row_half(q, q_scales, row, half, dot_a: gl.constexpr, a_half: gl.constexpr):  # fmt: skip
    # Half ``half`` of a row's 128 dims: 32 packed bytes and 2 scale groups a head.
    heads = gl.arange(0, _GROUP_HEADS, layout=gl.SliceLayout(1, dot_a))[:, None]
    dims = gl.arange(0, _PACKED_DIM // 2, layout=gl.SliceLayout(0, dot_a))[None, :]
    values = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=row * (_GROUP_HEADS * _PACKED_DIM)
        + heads * _PACKED_DIM
        + half * (_PACKED_DIM // 2)
        + dims,
    )
    scale_heads = gl.arange(0, _GROUP_HEADS, layout=gl.SliceLayout(1, a_half))[:, None]
    groups = gl.arange(0, _SCALE_DIM // 2, layout=gl.SliceLayout(0, a_half))[None, :]
    scales = gl.amd.cdna4.buffer_load(
        ptr=q_scales,
        offsets=row * (_GROUP_HEADS * _SCALE_DIM)
        + scale_heads * _SCALE_DIM
        + half * (_SCALE_DIM // 2)
        + groups,
    )
    return values, scales


@gluon.jit
def _group_mma(query, query_scale, key, key_scales, acc):
    return gl.amd.cdna4.mfma_scaled(
        a=query, a_scale=query_scale, a_format="e2m1",
        b=key, b_scale=key_scales, b_format="e2m1", acc=acc,
    )  # fmt: skip


@gluon.jit
def _group_leaves(heads):
    # [lane group g, keys, b4, b3, b1, b0]: head 16 b4 + 8 b3 + 4 g + 2 b1 + b0.
    return gl.permute(
        gl.reshape(heads, [2, 2, 2, 2, 2, heads.shape[1]]), [2, 5, 0, 1, 3, 4]
    )


@gluon.constexpr_function
def _dpp_asm(op, q):
    return f"v_{op}_f32_dpp $0, $1, $2 row_newbcast:{q}"


@gluon.jit
def _dpp_leaf(w, x, s, Q: gl.constexpr, FIRST: gl.constexpr):
    # w broadcast from lane Q of each 16-lane row, times x, plus s unless FIRST.
    # Inline asm: Gluon has no ALU operand read from another lane. A weight per
    # MFMA output register would be 16 replicated registers a row; the DPP
    # row_newbcast operand reads a row's 16 weights from one register.
    if FIRST:
        r = gl.inline_asm_elementwise(
            _dpp_asm("mul", Q), "=v,v,v", [w, x], dtype=gl.float32, is_pure=True, pack=1
        )
    else:
        r = gl.inline_asm_elementwise(
            _dpp_asm("fmac", Q),
            "=v,v,v,0",
            [w, x, s],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )
    return r


@gluon.jit
def _dpp_1(x, w, s, Q: gl.constexpr, FIRST: gl.constexpr):
    a, b = gl.split(x)
    return _dpp_leaf(w, b, _dpp_leaf(w, a, s, Q, FIRST), Q + 8, False)


@gluon.jit
def _dpp_2(x, w, s, Q: gl.constexpr, FIRST: gl.constexpr):
    a, b = gl.split(x)
    return _dpp_1(b, w, _dpp_1(a, w, s, Q, FIRST), Q + 4, False)


@gluon.jit
def _dpp_3(x, w, s, Q: gl.constexpr, FIRST: gl.constexpr):
    a, b = gl.split(x)
    return _dpp_2(b, w, _dpp_2(a, w, s, Q, FIRST), Q + 2, False)


@gluon.jit
def _group_weight(weights, row, mfma: gl.constexpr):
    # One register a row: the lane of key k in lane group g holds the weight of
    # output register Q = k % 16 (head 8 (Q // 4) + 4 g + Q % 4), and
    # row_newbcast:Q hands it to all 16 lanes of the row.
    h = gl.arange(0, _GROUP_HEADS, layout=gl.SliceLayout(1, mfma))[:, None]
    q = gl.arange(0, _GROUP_TILE // 2, layout=gl.SliceLayout(0, mfma))[None, :] % 16
    head = 8 * (q // 4) + 4 * ((h // 4) % 2) + q % 4
    # The index tensor's leaf is register renames, so the load is one a lane.
    x = _group_leaves(head)
    x, _ = gl.split(x)
    x, _ = gl.split(x)
    x, _ = gl.split(x)
    x, _ = gl.split(x)
    return gl.amd.cdna4.buffer_load(ptr=weights, offsets=row * _GROUP_HEADS + x)


@gluon.jit
def _group_first_half(heads, weight):
    # The 4 leaves with head bits 0 and 1 clear: a short first part, so the
    # 12 after it cover the latency of the MFMA that wrote the heads.
    low, _ = gl.split(_group_leaves(heads))
    low, _ = gl.split(low)
    low = gl.maximum(low, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return _dpp_2(low, weight, 0.0, 0, True)


@gluon.jit
def _group_second_half(heads, weight, partial):
    # The other 12 leaves, in the same fma order.
    low, high = gl.split(_group_leaves(heads))
    _, low = gl.split(low)
    low = gl.maximum(low, 0.0, propagate_nan=tl.PropagateNan.ALL)
    high = gl.maximum(high, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return _dpp_3(high, weight, _dpp_2(low, weight, partial, 2, False), 1, False)


@gluon.jit
def _group_block_max(scores, block_max, base, vis, positions, live, MASKED: gl.constexpr):  # fmt: skip
    # The tile's 8 block maxima (lane L holds key L), the newest finite block
    # +inf, stored by each block's first lane at the row's maxima from base / 8:
    # one store instruction a row, as the scorer's vmcnt waits count (a buffer
    # store's mask needs no branch). Inline asm: Gluon has no ALU operand read
    # from another lane, and its reduction over 8 lanes takes several times the
    # instructions; three DPP maxima (pairs, quads, 8-lane halves of a row)
    # leave every lane its block's maximum. A DPP read of a VGPR needs 2 wait
    # states after the VALU write of it, hence the s_nops (the compiler does
    # not see the DPP read inside the asm).
    m = gl.inline_asm_elementwise(
        "s_nop 1\n"
        + "v_max_f32_dpp $0, $1, $1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        + "s_nop 1\n"
        + "v_max_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        + "s_nop 1\n"
        + "v_max_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf",
        "=&v,v",
        [scores],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    block = positions // 8
    if MASKED:
        m = gl.where((block == (vis - 1) // 8) & (m > -float("inf")), float("inf"), m)
        gl.amd.cdna4.buffer_store(
            stored_value=m,
            ptr=block_max + base // 8,
            offsets=block,
            mask=live & (positions % 8 == 0) & (block < (vis + 7) // 8),
        )
    else:
        # A tile below every row's last visible key (all rows live): whole
        # blocks, none the newest.
        gl.amd.cdna4.buffer_store(
            stored_value=m,
            ptr=block_max + base // 8,
            offsets=block,
            mask=positions % 8 == 0,
        )


@gluon.jit
def _group_store(s0, s1, ok, logits, base, live, vis, positions, width, bm, MASKED: gl.constexpr, BLOCK_MAX: gl.constexpr):  # fmt: skip
    # A row's head sums over keys 0-31 (s0) and 32-63 (s1), [lane group, key]
    # each: one permlane32 swap gives lane L both lane groups' sums of key L,
    # added locally and stored with no duplicate lanes.
    x = gl.convert_layout(gl.permute(gl.join(s0, s1), [0, 2, 1]), _GROUP_JOIN)
    scores = gl.convert_layout(
        gl.reshape(gl.sum(x, axis=0), [_GROUP_TILE]), gl.SliceLayout(0, _GROUP_OUT)
    )
    if BLOCK_MAX:
        if MASKED:
            stored = gl.where(ok & (positions < vis), scores, -float("inf"))
        else:
            stored = gl.where(ok, scores, -float("inf"))
        _group_block_max(stored, bm, base, vis, positions, live, MASKED)
    if MASKED:
        bound = gl.minimum((vis + 7) // 8 * 8, width)
        gl.store(
            logits + base + positions,
            gl.where(ok & (positions < vis), scores, -float("inf")),
            mask=live & (positions < bound),
        )
    elif ok:
        gl.amd.cdna4.buffer_store(
            stored_value=scores,
            ptr=logits + base,
            offsets=positions,
        )
    else:
        gl.amd.cdna4.buffer_store(
            stored_value=gl.full(
                scores.shape, -float("inf"), gl.float32, scores.type.layout
            ),
            ptr=logits + base,
            offsets=positions,
        )


@gluon.aggregate
class _Query:
    """A query row's MFMA A operands and head weights.

    The operands are FP4 values and E8M0 scales of dims 0-63 (a) and 64-127
    (b); w is the row's head-weight register (_group_weight).
    """

    qa: gl.tensor
    sa: gl.tensor
    qb: gl.tensor
    sb: gl.tensor
    w: gl.tensor

    @gluon.jit
    def load(q, q_scales, weights, row, mfma: gl.constexpr, dot_a: gl.constexpr, a_half: gl.constexpr):  # fmt: skip
        w = _group_weight(weights, row, mfma)
        qa, sa = _group_row_half(q, q_scales, row, 0, dot_a, a_half)
        qb, sb = _group_row_half(q, q_scales, row, 1, dot_a, a_half)
        return _Query(qa, sa, qb, sb, w)


@gluon.aggregate
class _KeyTile:
    """A 64-key tile's MFMA B operands from an LDS stage.

    The operands are keys 0-31 (n0) and 32-63 (n1), each split into dims 0-63
    (a) and 64-127 (b), with their scales.
    """

    n0a: gl.tensor
    n0a_s: gl.tensor
    n0b: gl.tensor
    n0b_s: gl.tensor
    n1a: gl.tensor
    n1a_s: gl.tensor
    n1b: gl.tensor
    n1b_s: gl.tensor

    @gluon.jit
    def load(values, scales, dot_b: gl.constexpr, b_item: gl.constexpr):
        k: gl.constexpr = _GROUP_TILE // 2
        d: gl.constexpr = _PACKED_DIM // 2
        g: gl.constexpr = _SCALE_DIM // 2
        return _KeyTile(
            values.slice(0, k, dim=0).slice(0, d, dim=1).permute([1, 0]).load(dot_b),
            scales.slice(0, k, dim=0).slice(0, g, dim=1).load(b_item),
            values.slice(0, k, dim=0).slice(d, d, dim=1).permute([1, 0]).load(dot_b),
            scales.slice(0, k, dim=0).slice(g, g, dim=1).load(b_item),
            values.slice(k, k, dim=0).slice(0, d, dim=1).permute([1, 0]).load(dot_b),
            scales.slice(k, k, dim=0).slice(0, g, dim=1).load(b_item),
            values.slice(k, k, dim=0).slice(d, d, dim=1).permute([1, 0]).load(dot_b),
            scales.slice(k, k, dim=0).slice(g, g, dim=1).load(b_item),
        )


@gluon.aggregate
class _GroupSlot:
    """A row slot of a 6-row group, before its query loads.

    It holds the row's request id (a distinct negative id when the row scores
    nothing), its visible key count clamped to capacity, whether the row is
    scored (valid), and its logits row start (base): row * stride, or with
    PACKED its packed start less the window's first element.
    """

    request: gl.tensor
    vis: gl.tensor
    valid: gl.tensor
    base: gl.tensor


@gluon.aggregate
class _GroupRow:
    """A row of a 6-row group.

    It holds the row's query, request id, visible key count, whether the
    row is scored, and where its logits row starts.
    """

    query: _Query
    request: gl.tensor
    vis: gl.tensor
    valid: gl.tensor
    base: gl.tensor


@gluon.aggregate
class _Rows:
    """Where the scorer's rows come from and where their logits go.

    rows query rows with visible key counts clamped to capacity, and request
    ids. A row's logits start at row * stride, or with PACKED at its entry of
    starts less window_lo; then only rows whose start lies in
    [window_lo, window_lo + window_elems) are scored.
    """

    visible: gl.tensor
    request_ids: gl.tensor
    starts: gl.tensor
    rows: gl.tensor
    capacity: gl.tensor
    stride: gl.tensor
    window_lo: gl.tensor
    window_elems: gl.tensor


@gluon.jit
def _group_load(q, q_scales, weights, src, first_row, mfma: gl.constexpr, dot_a: gl.constexpr, a_half: gl.constexpr, PACKED: gl.constexpr):  # fmt: skip
    # The group's 6 rows (past the last row: copies of it, not valid). Request
    # ids and visible counts first, then the query operands.
    s0 = _group_slot(first_row, src, PACKED)
    s1 = _group_slot(first_row + 1, src, PACKED)
    s2 = _group_slot(first_row + 2, src, PACKED)
    s3 = _group_slot(first_row + 3, src, PACKED)
    s4 = _group_slot(first_row + 4, src, PACKED)
    s5 = _group_slot(first_row + 5, src, PACKED)
    last = src.rows - 1
    return (
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row, last), mfma, dot_a, a_half), s0.request, s0.vis, s0.valid, s0.base),  # fmt: skip
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row + 1, last), mfma, dot_a, a_half), s1.request, s1.vis, s1.valid, s1.base),  # fmt: skip
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row + 2, last), mfma, dot_a, a_half), s2.request, s2.vis, s2.valid, s2.base),  # fmt: skip
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row + 3, last), mfma, dot_a, a_half), s3.request, s3.vis, s3.valid, s3.base),  # fmt: skip
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row + 4, last), mfma, dot_a, a_half), s4.request, s4.vis, s4.valid, s4.base),  # fmt: skip
        _GroupRow(_Query.load(q, q_scales, weights, gl.minimum(first_row + 5, last), mfma, dot_a, a_half), s5.request, s5.vis, s5.valid, s5.base),  # fmt: skip
    )


@gluon.jit
def _group_request(group, k):
    # Row k's request id (k is not a constexpr).
    r = group[_GROUP_ROWS - 1].request
    for j in gl.static_range(_GROUP_ROWS - 1):
        r = gl.where(k == _GROUP_ROWS - 2 - j, group[_GROUP_ROWS - 2 - j].request, r)
    return r


@gluon.jit
def _group_live(group, head, head_id):
    # Which rows head's run scores: valid rows from head on with its request.
    return (
        group[0].valid & (group[0].request == head_id) & (head <= 0),
        group[1].valid & (group[1].request == head_id) & (head <= 1),
        group[2].valid & (group[2].request == head_id) & (head <= 2),
        group[3].valid & (group[3].request == head_id) & (head <= 3),
        group[4].valid & (group[4].request == head_id) & (head <= 4),
        group[5].valid & (group[5].request == head_id) & (head <= 5),
    )


@gluon.jit
def _group_reach(group, live):
    # The run's widest visible count.
    v = (
        gl.where(live[0], group[0].vis, 0),
        gl.where(live[1], group[1].vis, 0),
        gl.where(live[2], group[2].vis, 0),
        gl.where(live[3], group[3].vis, 0),
        gl.where(live[4], group[4].vis, 0),
        gl.where(live[5], group[5].vis, 0),
    )
    return gl.maximum(
        gl.maximum(gl.maximum(v[0], v[1]), gl.maximum(v[2], v[3])),
        gl.maximum(v[4], v[5]),
    )


@gluon.jit
def _group_full(group, live):
    # Columns below every row's visible end (tiles ending before it need no
    # masks and hold no newest block); 0 unless the run covers the whole group.
    whole = live[0] & live[1] & live[2] & live[3] & live[4] & live[5]
    vmin = gl.minimum(
        gl.minimum(
            gl.minimum(group[0].vis, group[1].vis),
            gl.minimum(group[2].vis, group[3].vis),
        ),
        gl.minimum(group[4].vis, group[5].vis),
    )
    return gl.where(whole, vmin, 0)


@gluon.jit
def _group_step(prev, w_prev, query, k_a, ks_a, k_b, ks_b, mfma: gl.constexpr):
    # This item's two K-half MFMAs around the previous item's head-sum halves.
    zero = gl.zeros([_GROUP_HEADS, _GROUP_TILE // 2], dtype=gl.float32, layout=mfma)
    gl.amd.hint.sched_barrier()
    acc = _group_mma(query.qa, query.sa, k_a, ks_a, zero)
    gl.amd.hint.sched_barrier()
    partial = _group_first_half(prev, w_prev)
    gl.amd.hint.sched_barrier()
    acc = _group_mma(query.qb, query.sb, k_b, ks_b, acc)
    gl.amd.hint.sched_barrier()
    return acc, _group_second_half(prev, w_prev, partial)


@gluon.jit
def _group_tile(group, keys, live, ok, logits, positions, width, bm, mfma: gl.constexpr, MASKED: gl.constexpr, BLOCK_MAX: gl.constexpr):  # fmt: skip
    # Items in order: (row r, keys 0-31), (row r, keys 32-63), (row r + 1, keys
    # 0-31), ... Each item's MFMAs run under the previous item's head sum; a
    # row is stored once both its halves are summed.
    zero = gl.zeros([_GROUP_HEADS, _GROUP_TILE // 2], dtype=gl.float32, layout=mfma)
    query = group[0].query
    acc = _group_mma(query.qa, query.sa, keys.n0a, keys.n0a_s, zero)
    acc = _group_mma(query.qb, query.sb, keys.n0b, keys.n0b_s, acc)
    for r in gl.static_range(_GROUP_ROWS):
        w = group[r].query.w
        # Keys 32-63 of row r, under the sum of its keys 0-31.
        acc, sum0 = _group_step(acc, w, group[r].query, keys.n1a, keys.n1a_s, keys.n1b, keys.n1b_s, mfma)  # fmt: skip
        if r + 1 < _GROUP_ROWS:
            # Keys 0-31 of row r + 1, under the sum of row r's keys 32-63.
            acc, sum1 = _group_step(acc, w, group[r + 1].query, keys.n0a, keys.n0a_s, keys.n0b, keys.n0b_s, mfma)  # fmt: skip
        else:
            gl.amd.hint.sched_barrier()
            sum1 = _group_second_half(acc, w, _group_first_half(acc, w))
        _group_store(sum0, sum1, ok, logits, group[r].base, live[r], group[r].vis, positions, width, bm, MASKED, BLOCK_MAX)  # fmt: skip


@gluon.constexpr_function
def _vmcnt_asm(n):
    return f"s_waitcnt vmcnt({n})"


@gluon.jit
def _group_wait_vmcnt(x, N: gl.constexpr):
    # s_waitcnt vmcnt(N), returning x so that later uses keep it in place.
    # Inline asm: Gluon's wait_group counts only async copies, so it also waits
    # for the logit stores issued after the awaited copy; vmcnt counts every
    # vector memory instruction, so N is the number issued after that copy.
    return gl.inline_asm_elementwise(
        _vmcnt_asm(N), "=v,0", [x], dtype=gl.int32, is_pure=False, pack=1
    )


@gluon.jit
def _group_issue(cache, page, num_pages, page_stride_bytes, values, scales, value_layout: gl.constexpr, scale_layout: gl.constexpr):  # fmt: skip
    # One page into an LDS stage: 64 rows of 64 value bytes, then 64 x 4 scales.
    ok = (page >= 0) & (page < num_pages)
    base = cache + gl.where(ok, page, 0).to(gl.int64) * page_stride_bytes
    rows = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(1, value_layout))[:, None]
    dims = gl.arange(0, _PACKED_DIM, layout=gl.SliceLayout(0, value_layout))[None, :]
    # Nontemporal: a decode CTA reads its request's keys once.
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        values, base, rows * _PACKED_DIM + dims, cache_modifier=".cg"
    )
    scale_rows = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(1, scale_layout))[
        :, None
    ]
    groups = gl.arange(0, _SCALE_DIM, layout=gl.SliceLayout(0, scale_layout))[None, :]
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        scales, base, _GROUP_TILE * _PACKED_DIM + scale_rows * _SCALE_DIM + groups
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _row_window(row, src, PACKED: gl.constexpr):
    # Where row's logits start, and whether this launch scores it.
    if PACKED:
        base = gl.load(src.starts + row) - src.window_lo
        here = (base >= 0) & (base < src.window_elems)
    else:
        base = row.to(gl.int64) * src.stride
        here = row >= 0
    return base, here


@gluon.jit
def _group_slot(row, src, PACKED: gl.constexpr):
    safe = gl.minimum(row, src.rows - 1)
    vis = gl.load(src.visible + safe).to(gl.int64)
    vis = gl.minimum(gl.maximum(vis, 0), src.capacity).to(gl.int32)
    base, here = _row_window(safe, src, PACKED)
    live = (row < src.rows) & (vis > 0) & here
    # A row that scores nothing gets a distinct negative id, so it cannot share
    # a run, or its page table, with a live row.
    request = gl.where(live, gl.load(src.request_ids + safe), -1 - row % _GROUP_ROWS)
    return _GroupSlot(request, vis, live, base)


@gluon.jit
def _group_block_tiles(src, block, PACKED: gl.constexpr):
    # Key tiles each group of a block of _WALK_BLOCK groups scans: the tiles up to
    # its widest scored row's visible end, rounded to 8 keys as the stores pad.
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [1, 1], [1, 0])
    g = block * _WALK_BLOCK + gl.arange(
        0, _WALK_BLOCK, layout=gl.SliceLayout(1, layout)
    )
    k = gl.arange(0, 8, layout=gl.SliceLayout(0, layout))
    row = g[:, None] * _GROUP_ROWS + k[None, :]
    ok = (k[None, :] < _GROUP_ROWS) & (row < src.rows)
    vis = gl.load(src.visible + row, mask=ok, other=0).to(gl.int64)
    vis = gl.minimum(gl.maximum(vis, 0), src.capacity)
    if PACKED:
        start = gl.load(src.starts + row, mask=ok, other=0) - src.window_lo
        vis = gl.where((start >= 0) & (start < src.window_elems), vis, 0)
    reach = gl.max(vis, axis=1).to(gl.int32)
    tiles = ((reach + 7) // 8 * 8 + _GROUP_TILE - 1) // _GROUP_TILE
    return gl.convert_layout(tiles, _WALK_LAYOUT)


def _group_launch_metadata(grid, kernel, args):
    rows, width = args["rows"], args["width"]
    return {
        "name": kernel.name,
        "flops4": 2 * rows * 32 * width * 128,
        "bytes": rows * width * 68 + rows * width * 4,
    }


@gluon.jit(
    launch_metadata=_group_launch_metadata,
    do_not_specialize=(
        "rows",
        "table_stride",
        "table_width",
        "logits_stride",
        "num_pages",
        "width",
        "min_walk",
        "window",
        "window_elems",
    ),
)
def gluon_dsv41_index_grouped_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    request_ids,
    logits,
    rows,
    table_stride,
    table_width,
    logits_stride,
    page_stride_bytes,
    num_pages,
    width,
    min_walk,
    row_starts,
    window,
    window_elems,
    block_max,
    block_count,
    PACKED: gl.constexpr,
    BLOCK_MAX: gl.constexpr,
):
    """Score groups of 6 consecutive query rows against the paged FP4 index cache.

    Group g holds rows 6g..6g+5 and scans the tiles of 64 keys up to its widest
    row's visible end. The programs split the groups' tiles, in group order,
    into shares within a tile of each other, of at least min_walk tiles; a
    share can span groups.
    Consecutive rows with one request id share the first such row's page table,
    so each key tile is read once for all of them. A row
    past rows or with no visible key is scored with no other row's table. For
    every scored row the kernel stores logits[row, key] for each key below the
    row's visible count, pads with -inf up to the next multiple of 8 (capped at
    width), and writes nothing else.

    Args:
        q: Packed E2M1 query values, [rows, 32, 64] uint8.
        q_scales: E8M0 query scales, [rows, 32] int32 words viewed as uint8.
        weights: FP32 head weights, [rows, 32].
        index_k_cache: Page-planar MXFP4 key bytes, [num_pages, page bytes].
        visible: Visible key count of each row, [rows].
        page_table: Physical page ids, [rows, table_width] int32.
        request_ids: Request id of each row, [rows] int32.
        logits: FP32 destination, [rows, width]; with PACKED, flat, row r
            starting at row_starts[r] - window * window_elems.
        rows: Number of query rows.
        table_stride: Elements between page table rows.
        table_width: Logical pages a page table row holds.
        logits_stride: Elements between logits rows.
        page_stride_bytes: Bytes between cache pages.
        num_pages: Cache pages; a page id outside [0, num_pages) scores -inf.
        width: Columns of logits (keys of a row).
        min_walk: Fewest tiles a program takes.
        row_starts: With PACKED, int64 [rows]: each row's first logit in the
            packed layout of all windows.
        window, window_elems: With PACKED, the launch scores only the rows
            starting in [window * window_elems, (window + 1) * window_elems).
        block_max, block_count: With BLOCK_MAX, FP32 8-key block maxima
            (a row's at its logits start / 8; the newest finite block +inf,
            the index_block_select scores) for its blocks below
            ceil(visible / 8), and each scored row's block count; else unused.
        PACKED: Whether logits rows are packed by row_starts.
        BLOCK_MAX: Whether to write block_max and block_count.
    """
    layouts: gl.constexpr = _group_layouts()
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_half: gl.constexpr = layouts[5]
    b_item: gl.constexpr = layouts[7]
    capacity = gl.minimum(table_width.to(gl.int64) * 64, width.to(gl.int64))
    src = _Rows(
        visible, request_ids, row_starts, rows, capacity, logits_stride.to(gl.int64),
        window.to(gl.int64) * window_elems, window_elems.to(gl.int64),
    )  # fmt: skip
    columns = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(0, _GROUP_OUT))
    value_layout: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, 1], [1, 0])
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [1, 1], [1, 0])
    ring_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    value_ring = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_STAGES * _GROUP_TILE, _PACKED_DIM], ring_layout
    )
    scale_ring = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_STAGES * _GROUP_TILE, _SCALE_DIM], ring_layout
    )
    if BLOCK_MAX:
        if gl.program_id(0) == 0:
            # Every row's block count, the launch's rows only with PACKED.
            for r0 in range(0, rows, 64):
                r = r0 + gl.arange(0, 64, layout=_WALK_LAYOUT)
                vis = gl.load(visible + r, mask=r < rows, other=0).to(gl.int64)
                vis = gl.minimum(gl.maximum(vis, 0), capacity).to(gl.int32)
                here = r < rows
                if PACKED:
                    start = gl.load(row_starts + r, mask=here, other=0) - src.window_lo
                    here = here & (start >= 0) & (start < src.window_elems)
                gl.store(
                    block_count + r, gl.minimum((vis + 7) // 8, width // 8), mask=here
                )
    # This program's share [lo, hi) of all groups' tiles, in group order.
    groups = (rows + _GROUP_ROWS - 1) // _GROUP_ROWS
    blocks = (groups + _WALK_BLOCK - 1) // _WALK_BLOCK
    if PACKED:
        # Row starts ascend: a window past the last row's start has no rows.
        blocks = gl.where(gl.load(row_starts + rows - 1) < src.window_lo, 0, blocks)
    # The first block's tiles serve both walks (one block up to 384 rows).
    first = gl.where(blocks > 0, _group_block_tiles(src, 0, PACKED), 0)
    total = gl.sum(first, axis=0)
    for block in range(1, blocks):
        total += gl.sum(_group_block_tiles(src, block, PACKED), axis=0)
    # Shares within a tile of each other, over as many programs as leave each
    # at least min_walk tiles (the rest have none): a share rounded up for
    # every program left the last programs short or empty.
    progs = gl.maximum(gl.minimum(gl.num_programs(0), total // min_walk), 1)
    pid = gl.program_id(0)
    lo = gl.where(pid < progs, (pid.to(gl.int64) * total // progs).to(gl.int32), total)
    hi = gl.where(
        pid < progs, ((pid + 1).to(gl.int64) * total // progs).to(gl.int32), total
    )
    # The share's first group g: the groups before it end at or before lo, and
    # cursor counts their tiles.
    before = gl.cumsum(first, axis=0) <= lo
    g = gl.sum(before.to(gl.int32), axis=0)
    cursor = gl.sum(gl.where(before, first, 0), axis=0)
    before_block = gl.sum(first, axis=0)
    for block in range(1, blocks):
        tiles = _group_block_tiles(src, block, PACKED)
        before = before_block + gl.cumsum(tiles, axis=0) <= lo
        g += gl.sum(before.to(gl.int32), axis=0)
        cursor += gl.sum(gl.where(before, tiles, 0), axis=0)
        before_block += gl.sum(tiles, axis=0)
    while (cursor < hi) & (g < groups):
        first_row = g * _GROUP_ROWS
        # The share's tiles of this group.
        first_tile = gl.maximum(lo - cursor, 0)
        last_tile = hi - cursor
        # A decode group is one request, so the walk starts at row first_row,
        # tile first_tile: read those page ids now, beside the group's loads.
        # Their indices stay within the share and the table row; a scored
        # tile's id is the walk's own.
        bound = gl.minimum(last_tile, ((src.capacity + 63) // 64).to(gl.int32)) - 1
        table_0 = page_table + first_row.to(gl.int64) * table_stride
        early_0 = gl.load(table_0 + gl.minimum(first_tile, bound))
        early_1 = gl.load(table_0 + gl.minimum(first_tile + 1, bound))
        early_2 = gl.load(table_0 + gl.minimum(first_tile + 2, bound))
        group = _group_load(
            q, q_scales, weights, src, first_row, mfma, dot_a, a_half, PACKED
        )
        # The rows that start a run of one request id, a bit each (computed
        # once: a decode group is one request's rows, a single run); a later
        # row of the same request has nothing to score.
        heads = (first_row < rows).to(gl.int32)
        for r in gl.static_range(1, _GROUP_ROWS):
            starts_run = (first_row + r < rows) & (
                group[r].request != group[r - 1].request
            )
            heads = heads | (starts_run.to(gl.int32) << r)
        for head in range(_GROUP_ROWS):
            if ((heads >> head) & 1) != 0:
                # The run of rows with head's request id, from head on.
                head_id = _group_request(group, head)
                live = _group_live(group, head, head_id)
                reach = _group_reach(group, live)
                tiles = ((reach + 7) // 8 * 8 + _GROUP_TILE - 1) // _GROUP_TILE
                start = first_tile
                end = gl.minimum(last_tile, tiles)
                if start < end:
                    table_row = (
                        page_table + (first_row + head).to(gl.int64) * table_stride
                    )
                    # Page ids as scalars, read two tiles before their copy is issued: by
                    # then the in-order vmcnt has passed them.
                    if head == 0:
                        page_0 = early_0
                        page_1 = early_1
                        page_2 = early_2
                    else:
                        page_0 = gl.load(table_row + start)
                        page_1 = gl.load(table_row + gl.minimum(start + 1, end - 1))
                        page_2 = gl.load(table_row + gl.minimum(start + 2, end - 1))
                    full = _group_full(group, live)
                    count = end - start
                    for stage in gl.static_range(_GROUP_STAGES - 1):
                        _group_issue(
                            index_k_cache,
                            page_0,
                            num_pages,
                            page_stride_bytes,
                            value_ring.slice(stage * _GROUP_TILE, _GROUP_TILE, dim=0),
                            scale_ring.slice(stage * _GROUP_TILE, _GROUP_TILE, dim=0),
                            value_layout,
                            scale_layout,
                        )
                    for base in range(0, count, _GROUP_STAGES):
                        for stage in gl.static_range(_GROUP_STAGES):
                            i = base + stage
                            if i < count:
                                other: gl.constexpr = (
                                    stage + _GROUP_STAGES - 1
                                ) % _GROUP_STAGES
                                _group_issue(
                                    index_k_cache,
                                    page_1,
                                    num_pages,
                                    page_stride_bytes,
                                    value_ring.slice(
                                        other * _GROUP_TILE, _GROUP_TILE, dim=0
                                    ),
                                    scale_ring.slice(
                                        other * _GROUP_TILE, _GROUP_TILE, dim=0
                                    ),
                                    value_layout,
                                    scale_layout,
                                )
                                # Wait for tile i's copy. Issued after it, in the in-order
                                # vmcnt: tile i + 1's copy (5 instructions) and, past an
                                # unmasked tile, that tile's 6 buffer stores (12 with the
                                # block maxima). wait_group counts only the copies, so it
                                # would wait for the stores.
                                if (i > 0) & ((start + i) * _GROUP_TILE < full):
                                    lanes = _group_wait_vmcnt(
                                        columns, 11 + 6 * BLOCK_MAX
                                    )
                                else:
                                    lanes = _group_wait_vmcnt(columns, 5)
                                ok = (page_0 >= 0) & (page_0 < num_pages)
                                page_0 = page_1
                                page_1 = page_2
                                page_2 = gl.load(
                                    table_row + gl.minimum(start + i + 3, end - 1)
                                )
                                positions = (start + i) * _GROUP_TILE + lanes
                                stage_values = value_ring.slice(
                                    stage * _GROUP_TILE, _GROUP_TILE, dim=0
                                )
                                stage_scales = scale_ring.slice(
                                    stage * _GROUP_TILE, _GROUP_TILE, dim=0
                                )
                                keys = _KeyTile.load(
                                    stage_values, stage_scales, dot_b, b_item
                                )
                                if (start + i + 1) * _GROUP_TILE < full:
                                    _group_tile(
                                        group, keys, live, ok, logits, positions,
                                        width, block_max, mfma, False, BLOCK_MAX,
                                    )  # fmt: skip
                                else:
                                    _group_tile(
                                        group, keys, live, ok, logits, positions,
                                        width, block_max, mfma, True, BLOCK_MAX,
                                    )  # fmt: skip
                    gl.amd.cdna4.async_copy.wait_group(0)
        valid = (
            group[0].valid, group[1].valid, group[2].valid,
            group[3].valid, group[4].valid, group[5].valid,
        )  # fmt: skip
        cursor += (
            (_group_reach(group, valid) + 7) // 8 * 8 + _GROUP_TILE - 1
        ) // _GROUP_TILE
        g += 1


def _group_slots(device):
    # Waves the grouped scorer keeps resident: occupancy x SIMDs, from its register
    # count (512 VGPRs a lane a SIMD). A grid of exactly that many CTAs spreads them
    # evenly; one that fills only part of the occupancy leaves some SIMDs with more
    # waves than others.
    return _group_slot_cache.get(device, 2 * 4 * _cu_count(device))


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


class PackedLogits(NamedTuple):
    """One window of packed FP32 logits rows.

    Row r's columns start at element starts[r] of the packed layout (each row
    as long as its visible count rounded up to 64, in row order). A window is a
    flat buffer of window_elems + width elements holding the rows that start in
    [window * window_elems, (window + 1) * window_elems), at their start less
    window * window_elems; kernels given a window skip every other row.
    """

    starts: torch.Tensor  # int64 [rows]
    window: int
    window_elems: int
    width: int  # columns of a row at most


def _launch_grouped(values, scales, w, cache_2d, table, visible, request_ids, logits, packed=None, block_max=None):  # fmt: skip
    """Score the rows of logits with the request-grouped Full scorer, in place.

    Args:
        values: Packed E2M1 query values, [rows, 32, 64].
        scales: E8M0 query scales as int32 words, [rows, 32].
        w: FP32 head weights, [rows, 32].
        cache_2d: Page-planar MXFP4 bytes, [pages, page bytes], unit byte stride.
        table: Physical page ids, [rows, logical_pages].
        visible: Visible key counts, [rows].
        request_ids: Contiguous int32 [rows]; consecutive equal ids share a table.
        logits: FP32 destination, [rows, width], or a PackedLogits window's
            flat buffer with packed; written as the kernel documents.
        packed: A PackedLogits window, or None.
        block_max: None, or (maxima, counts) the kernel also writes (BLOCK_MAX).

    The grid is the resident waves (cached per device from the compiled
    kernel's registers); the programs split the rows' visible tiles on the
    device, so the grid depends on neither the rows' lengths nor the width.
    """
    grid = _group_slots(logits.device)
    if packed is None:
        rows, width = logits.shape
        stride = logits.stride(0)
    else:
        rows, width, stride = visible.shape[0], packed.width, 0
        if packed.window:
            # Later windows hold rows only past the first window's capacity
            # (rarely), and a launch with fewer programs costs less.
            grid = min(grid, _cu_count(logits.device))
    kernel = gluon_dsv41_index_grouped_gfx950[(grid,)](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        request_ids,
        logits,
        rows,
        table.stride(0),
        int(table.shape[1]),
        stride,
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        width,
        # Shares of at least 4 tiles: fewer would pay a group's query load and
        # pipeline start for little key traffic.
        4,
        logits if packed is None else packed.starts,
        0 if packed is None else packed.window,
        0 if packed is None else packed.window_elems,
        logits if block_max is None else block_max[0],
        visible if block_max is None else block_max[1],
        PACKED=packed is not None,
        BLOCK_MAX=block_max is not None,
        num_warps=1,
        enable_fp_fusion=False,
        llvm_cl_opts="vectorize-slp=false",
    )
    if logits.device not in _group_slot_cache:
        waves = 512 // max(8, triton.cdiv(kernel.n_regs, 8) * 8)
        _group_slot_cache[logits.device] = waves * 4 * _cu_count(logits.device)


@gluon.jit
def _pick3(k: gl.constexpr, a, b, c):
    if k == 0:
        return a
    elif k == 1:
        return b
    else:
        return c


@gluon.jit
def _cand_blocks(cand_row, tile, end, rows):
    # The block id of each LDS row of the tile (row R: block (R % 16) // 2). A
    # tile past the CTA's run reads the last one again; it is never stored.
    return gl.load(cand_row + gl.minimum(tile, end - 1) * 8 + (rows % 16) // 2)


@gluon.jit
def _cand_lookup(table_row, table_width, vis, block, rows):
    # LDS row R's page id and in-page row: key 2 (R // 16) + R % 2 of its
    # block, or -1 if the block is invalid (it reads table entry 0) or the key
    # is past the row's visible end.
    ok = (block >= 0) & (block // 8 < table_width)
    page = gl.load(table_row + gl.where(ok, block // 8, 0))
    key = 2 * (rows // 16) + rows % 2
    return page, gl.where(ok & (block * 8 + key < vis), (block % 8) * 8 + key, -1)


@gluon.jit
def _cand_base(page, within, num_pages, page_stride_bytes, row_bytes, plane_bytes):
    # Byte offset of a key row; an invalid block or page reads page 0.
    ok = (within >= 0) & (page >= 0) & (page < num_pages)
    base = gl.where(ok, page, 0).to(gl.int64) * page_stride_bytes + plane_bytes
    return base + gl.maximum(within, 0) * row_bytes, ok


@gluon.jit
def _cand_issue(cache, value_page, value_within, scale_page, scale_within, num_pages, page_stride_bytes, values, scales, value_layout: gl.constexpr, scale_layout: gl.constexpr):  # fmt: skip
    # The tile's 64 key rows into an LDS stage. LDS row R holds the tile's key
    # 8 ((R % 16) // 2) + 2 (R // 16) + R % 2: a lane's four 16-byte value
    # copies then all read one block. Returns which scale rows are valid.
    dims = gl.arange(0, _PACKED_DIM, layout=gl.SliceLayout(0, value_layout))[None, :]
    value_base, _ = _cand_base(
        value_page, value_within, num_pages, page_stride_bytes, _PACKED_DIM, 0
    )
    gl.amd.cdna4.async_copy.global_load_to_shared(
        values, cache + value_base[:, None] + dims
    )
    groups = gl.arange(0, _SCALE_DIM, layout=gl.SliceLayout(0, scale_layout))[None, :]
    scale_base, ok = _cand_base(
        scale_page, scale_within, num_pages, page_stride_bytes, _SCALE_DIM,
        _GROUP_TILE * _PACKED_DIM,
    )  # fmt: skip
    gl.amd.cdna4.async_copy.global_load_to_shared(
        scales, cache + scale_base[:, None] + groups
    )
    gl.amd.cdna4.async_copy.commit_group()
    return ok


@gluon.jit
def _cand_score(stage_values, stage_scales, query, mfma: gl.constexpr, dot_b: gl.constexpr, b_item: gl.constexpr):  # fmt: skip
    # The tile's 64 logits (lane L: LDS row L): keys 32-63's MFMAs under the
    # head sum of keys 0-31.
    keys = _KeyTile.load(stage_values, stage_scales, dot_b, b_item)
    zero = gl.zeros([_GROUP_HEADS, _GROUP_TILE // 2], dtype=gl.float32, layout=mfma)
    acc = _group_mma(query.qa, query.sa, keys.n0a, keys.n0a_s, zero)
    acc = _group_mma(query.qb, query.sb, keys.n0b, keys.n0b_s, acc)
    acc, sum0 = _group_step(acc, query.w, query, keys.n1a, keys.n1a_s, keys.n1b, keys.n1b_s, mfma)  # fmt: skip
    gl.amd.hint.sched_barrier()
    sum1 = _group_second_half(acc, query.w, _group_first_half(acc, query.w))
    x = gl.convert_layout(gl.permute(gl.join(sum0, sum1), [0, 2, 1]), _GROUP_JOIN)
    return gl.convert_layout(
        gl.reshape(gl.sum(x, axis=0), [_GROUP_TILE]), gl.SliceLayout(0, _GROUP_OUT)
    )


def _candidates_launch_metadata(grid, kernel, args):
    rows, width = args["logits"].shape
    return {
        "name": kernel.name,
        "flops4": 2 * rows * 32 * width * 128,
        "bytes": rows * width * 68 + rows * width * 4,
    }


@gluon.jit(
    launch_metadata=_candidates_launch_metadata,
    do_not_specialize=(
        "rows",
        "table_stride",
        "table_width",
        "cand_stride",
        "logits_stride",
        "num_pages",
        "tiles",
        "tiles_per_cta",
    ),
)
def gluon_dsv41_index_candidates_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    candidates: tl.const,
    logits,
    rows,
    table_stride,
    table_width,
    cand_stride,
    logits_stride,
    page_stride_bytes,
    num_pages,
    tiles,
    tiles_per_cta,
):
    """Score each query row's candidate blocks against the paged FP4 index cache.

    Program (r, s) scores row r over candidate tiles, from tile
    s * tiles_per_cta on. A tile is 8 consecutive candidates of the row (blocks
    of 8 keys), so logits[r, 64 * t + 8 * j + k] is key k of block
    candidates[r, 8 * t + j]. A key scores -inf if its block is negative or
    outside the page table, or if its position (block * 8 + key) is at or past
    the row's visible count. The kernel writes every logit of the row's tiles
    and nothing else.

    Args:
        q: Packed E2M1 query values, [rows, 32, 64] uint8.
        q_scales: E8M0 query scales, [rows, 32] int32 words viewed as uint8.
        weights: FP32 head weights, [rows, 32].
        index_k_cache: Page-planar MXFP4 key bytes, [num_pages, page bytes].
        visible: Visible key count of each row, [rows].
        page_table: Physical page ids, [rows, table_width] int32.
        candidates: Candidate block ids, [rows, 8 * tiles] int32.
        logits: FP32 destination, [rows, 64 * tiles].
        rows: Number of query rows.
        table_stride: Elements between page table rows.
        table_width: Logical pages a page table row holds.
        cand_stride: Elements between candidate rows.
        logits_stride: Elements between logits rows.
        page_stride_bytes: Bytes between cache pages.
        num_pages: Cache pages; a page id outside [0, num_pages) scores -inf.
        tiles: Tiles of 8 candidates a row holds.
        tiles_per_cta: Tiles a program scores.
    """
    # One query row a CTA over a run of its candidate tiles (8 blocks of 8 keys).
    # Keys are copied to LDS two tiles ahead; a tile's page ids are read two
    # tiles before its copy and its block ids two tiles before that, so the
    # in-order vmcnt has passed them when they are used.
    row = gl.program_id(0)
    start = gl.program_id(1) * tiles_per_cta
    end = gl.minimum(start + tiles_per_cta, tiles)
    layouts: gl.constexpr = _group_layouts()
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_half: gl.constexpr = layouts[5]
    b_item: gl.constexpr = layouts[7]
    vis = gl.minimum(
        gl.maximum(gl.load(visible + row).to(gl.int64), 0),
        table_width.to(gl.int64) * 64,
    ).to(gl.int32)
    query = _Query.load(q, q_scales, weights, row, mfma, dot_a, a_half)
    lanes = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(0, _GROUP_OUT))
    value_layout: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, 1], [1, 0])
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [1, 1], [1, 0])
    ring_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # Three stages, each its own allocation (shapes are powers of two).
    values_0 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _PACKED_DIM], ring_layout
    )
    values_1 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _PACKED_DIM], ring_layout
    )
    values_2 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _PACKED_DIM], ring_layout
    )
    scales_0 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _SCALE_DIM], ring_layout
    )
    scales_1 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _SCALE_DIM], ring_layout
    )
    scales_2 = gl.allocate_shared_memory(
        gl.uint8, [_GROUP_TILE, _SCALE_DIM], ring_layout
    )
    table_row = page_table + row.to(gl.int64) * table_stride
    cand_row = candidates + row.to(gl.int64) * cand_stride
    out_row = logits + row.to(gl.int64) * logits_stride
    count = end - start
    if count > 0:
        # Value rows (v) and scale rows (s; also the output lanes) of a tile:
        # block ids b, page ids p, in-page rows r, logical rows g. Every loaded
        # value is used exactly one pass (three stages) after its load, so the
        # unrolled loop never moves a register a load still writes: blocks are
        # read three tiles before their page ids, page ids three before the
        # copy, and the copy two before the scores.
        vr = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(1, value_layout))
        sr = gl.arange(0, _GROUP_TILE, layout=gl.SliceLayout(1, scale_layout))
        # The prologue's loads in the loop's order (block ids, page ids, copies):
        # the loop's waits are the tighter of its own and the prologue's.
        bv5 = _cand_blocks(cand_row, start + 5, end, vr)
        bs5 = _cand_blocks(cand_row, start + 5, end, sr)
        bv6 = _cand_blocks(cand_row, start + 6, end, vr)
        bs6 = _cand_blocks(cand_row, start + 6, end, sr)
        bv7 = _cand_blocks(cand_row, start + 7, end, vr)
        bs7 = _cand_blocks(cand_row, start + 7, end, sr)
        gl.amd.hint.sched_barrier()
        pv0, rv0 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start, end, vr), vr)  # fmt: skip
        ps0, rs0 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start, end, sr), sr)  # fmt: skip
        pv1, rv1 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 1, end, vr), vr)  # fmt: skip
        ps1, rs1 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 1, end, sr), sr)  # fmt: skip
        pv2, rv2 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 2, end, vr), vr)  # fmt: skip
        ps2, rs2 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 2, end, sr), sr)  # fmt: skip
        pv3, rv3 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 3, end, vr), vr)  # fmt: skip
        ps3, rs3 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 3, end, sr), sr)  # fmt: skip
        pv4, rv4 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 4, end, vr), vr)  # fmt: skip
        ps4, rs4 = _cand_lookup(table_row, table_width, vis, _cand_blocks(cand_row, start + 4, end, sr), sr)  # fmt: skip
        ok0 = _cand_issue(
            index_k_cache, pv0, rv0, ps0, rs0, num_pages, page_stride_bytes,
            values_0, scales_0, value_layout, scale_layout,
        )  # fmt: skip
        live0 = ok0
        ok1 = _cand_issue(
            index_k_cache, pv1, rv1, ps1, rs1, num_pages, page_stride_bytes,
            values_1, scales_1, value_layout, scale_layout,
        )  # fmt: skip
        live1 = ok1
        # Output lane L holds the logit of the tile's key 8 ((L % 16) // 2) +
        # 2 (L // 16) + L % 2.
        key = 8 * ((lanes % 16) // 2) + 2 * (lanes // 16) + lanes % 2
        # Slots by stage instead of a rotation: stage k issues the copy off page
        # slot k, refills it from block slot k, and refills that, so every loaded
        # register is read one pass after its load and never moved.
        for base in range(0, count, _CAND_STAGES):
            # Every stage runs (no branch to merge in-flight registers at); a
            # stage past the run stores nothing.
            for stage in gl.static_range(_CAND_STAGES):
                i = base + stage
                if stage == 0:
                    pv, rv, ps, rs, bv, bs = pv2, rv2, ps2, rs2, bv5, bs5
                elif stage == 1:
                    pv, rv, ps, rs, bv, bs = pv3, rv3, ps3, rs3, bv6, bs6
                else:
                    pv, rv, ps, rs, bv, bs = pv4, rv4, ps4, rs4, bv7, bs7
                ok2 = _cand_issue(
                    index_k_cache, pv, rv, ps, rs, num_pages, page_stride_bytes,
                    _pick3((stage + 2) % _CAND_STAGES, values_0, values_1, values_2),
                    _pick3((stage + 2) % _CAND_STAGES, scales_0, scales_1, scales_2),
                    value_layout, scale_layout,
                )  # fmt: skip
                live2 = ok2
                gl.amd.hint.sched_barrier()
                pv, rv = _cand_lookup(table_row, table_width, vis, bv, vr)
                ps, rs = _cand_lookup(table_row, table_width, vis, bs, sr)
                gl.amd.hint.sched_barrier()
                bv = _cand_blocks(cand_row, start + i + 8, end, vr)
                bs = _cand_blocks(cand_row, start + i + 8, end, sr)
                gl.amd.hint.sched_barrier()
                if stage == 0:
                    pv2, rv2, ps2, rs2, bv5, bs5 = pv, rv, ps, rs, bv, bs
                elif stage == 1:
                    pv3, rv3, ps3, rs3, bv6, bs6 = pv, rv, ps, rs, bv, bs
                else:
                    pv4, rv4, ps4, rs4, bv7, bs7 = pv, rv, ps, rs, bv, bs
                gl.amd.cdna4.async_copy.wait_group(_CAND_STAGES - 1)
                scores = _cand_score(
                    _pick3(stage, values_0, values_1, values_2),
                    _pick3(stage, scales_0, scales_1, scales_2),
                    query, mfma, dot_b, b_item,
                )  # fmt: skip
                gl.amd.cdna4.buffer_store(
                    stored_value=gl.where(
                        gl.convert_layout(live0, lanes.type.layout),
                        scores,
                        -float("inf"),
                    ),
                    ptr=out_row,
                    offsets=(start + i) * _GROUP_TILE + key,
                    mask=(i < count) & (key >= 0),
                )
                live0 = live1
                live1 = live2
        gl.amd.cdna4.async_copy.wait_group(0)


def _launch_candidates(values, scales, w, cache_2d, table, visible, candidates, logits):
    """Score each row's candidate blocks into logits, in place.

    Args:
        values: Packed E2M1 query values, [rows, 32, 64].
        scales: E8M0 query scales as int32 words, [rows, 32].
        w: FP32 head weights, [rows, 32].
        cache_2d: Page-planar MXFP4 bytes, [pages, page bytes], unit byte stride.
        table: Physical page ids, [rows, logical_pages]; fewer than 2**31
            logical rows (the scorer forms block * 8 + key in int32).
        visible: Visible key counts, [rows].
        candidates: Candidate block ids, [rows, blocks] int32.
        logits: FP32 destination, [rows, 8 * blocks], fully written.

    The grid is one program per row and per run of tiles of 8 candidates. The
    run length keeps the resident waves (cached per device from the compiled
    kernel's registers and LDS) busy.
    """
    rows, width = logits.shape
    # The scorer forms logical rows (block * 8 + key) in int32.
    if table.shape[1] * 64 >= 2**31:
        raise ValueError("The candidate scorer needs fewer than 2**31 logical rows")
    tiles = width // 64
    device = logits.device
    slots = _candidate_slot_cache.get(device, 3 * 4 * _cu_count(device))
    # About three programs a CU: a run of a few tiles is mostly its pipeline's
    # start, and the waves wait on key loads rather than share the VALU.
    splits = max(1, min(tiles, triton.cdiv(3 * _cu_count(device), rows)))
    # A CTA runs whole passes of the three-stage loop. With work for two rounds
    # of runs of three passes, runs are capped there: short CTAs keep every CU
    # busy to the end.
    tiles_per_cta = triton.cdiv(triton.cdiv(tiles, splits), 3) * 3
    if rows * tiles >= 2 * 9 * slots:
        tiles_per_cta = min(tiles_per_cta, 9)
    kernel = gluon_dsv41_index_candidates_gfx950[
        (rows, triton.cdiv(tiles, tiles_per_cta))
    ](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        candidates,
        logits,
        rows,
        table.stride(0),
        int(table.shape[1]),
        candidates.stride(0),
        logits.stride(0),
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        tiles,
        tiles_per_cta,
        num_warps=1,
        enable_fp_fusion=False,
        llvm_cl_opts="vectorize-slp=false",
    )
    if device not in _candidate_slot_cache:
        # Resident waves a CU: by registers (512 a SIMD lane) and by LDS (160 KB).
        waves = 4 * (512 // max(8, triton.cdiv(kernel.n_regs, 8) * 8))
        waves = min(waves, 160 * 1024 // max(1, kernel.metadata.shared))
        _candidate_slot_cache[device] = waves * _cu_count(device)


def dsv41_index_logits_gfx950(
    values,
    scales,
    w,
    cache_2d,
    table,
    visible,
    candidates,
    logits,
    score_chunk_size,
    request_ids: torch.Tensor | None,
    packed: PackedLogits | None = None,
    block_max=None,
):
    """Score prepared 32-head MXFP4 queries into caller-owned CSA2 logits.

    Args:
        values: Packed E2M1 query values shaped [T, 32, 64].
        scales: E8M0 query scales as int32 words shaped [T, 32].
        w: FP32 head weights shaped [T, 32].
        cache_2d: Page-planar MXFP4 bytes shaped [pages, 64 * 68].
        table: Physical page IDs shaped [T, logical_pages].
        visible: Visible logical row counts shaped [T].
        candidates: Optional candidate block IDs shaped [T, blocks].
        logits: FP32 destination shaped [T, scored_rows]. Every column below
            a query's visible count (all columns with candidates) is written,
            -inf where no cache row is scored; other columns are untouched.
        score_chunk_size: Positive multiple of eight: the upper bound on rows
            per CTA of the per-row and shared-table scorers. The grouped scorer
            (request_ids, no candidates) and the candidate scorer (candidates
            filling logits, a multiple of 64 columns) do not read it: they size
            their runs of 64-key tiles to fill the GPU's resident waves.
        request_ids: Contiguous int32 [T], or None. Consecutive equal IDs mark
            rows of one request with the same page table; Full scoring then
            reads each page once for the rows of a six-row group that share
            an ID.
        packed: None, or a PackedLogits window: ``logits`` is the window's flat
            buffer and only the rows starting in it are scored. Needs
            ``request_ids`` and no ``candidates``.
        block_max: None, or (maxima, counts) for
            launch_gluon_dsv41_index_block_select_gfx950: FP32 8-row block
            maxima as its block select scores them ([T, scored_rows // 8], or
            a window's flat buffer / 8 with packed) and int32 [T] block
            counts. Needs no ``candidates``.

    Returns:
        None. ``logits`` is mutated in place.
    """
    score_chunk_size = int(score_chunk_size)
    if score_chunk_size < 8 or score_chunk_size % 8:
        raise ValueError("score_chunk_size must be a positive multiple of 8")
    score_chunk_size = min(score_chunk_size, _CHUNK_N)
    chunk_n = triton.cdiv(score_chunk_size, _BLOCK_N) * _BLOCK_N
    if packed is not None:
        if candidates is not None or request_ids is None:
            raise ValueError("packed logits need request ids and no candidates")
        _launch_grouped(
            values, scales, w, cache_2d, table, visible, request_ids, logits, packed,
            block_max,
        )  # fmt: skip
        return
    queries, width = logits.shape
    if (
        candidates is None
        and request_ids is not None
        and values.is_contiguous()
        and scales.is_contiguous()
        and w.is_contiguous()
        and logits.stride(1) == 1
        # The kernel writes a row's maxima at its logits offset / 8.
        and (block_max is None or block_max[0].stride(0) * 8 == logits.stride(0))
    ):
        _launch_grouped(
            values, scales, w, cache_2d, table, visible, request_ids, logits, None,
            block_max,
        )  # fmt: skip
        return
    if block_max is not None:
        # Not the grouped scorer: score, then take the maxima apart.
        if candidates is not None:
            raise ValueError("block maxima need no candidates")
        dsv41_index_logits_gfx950(
            values, scales, w, cache_2d, table, visible, None, logits,
            score_chunk_size, request_ids,
        )  # fmt: skip
        _launch_block_max(
            logits, visible, *block_max, int(table.shape[1]) * _PAGE_SIZE, None
        )  # fmt: skip
        return
    if (
        candidates is not None
        and int(candidates.shape[1]) * 8 == width
        and width % 64 == 0
        and values.is_contiguous()
        and scales.is_contiguous()
        and w.is_contiguous()
        and logits.stride(1) == 1
    ):
        _launch_candidates(
            values, scales, w, cache_2d, table, visible, candidates, logits
        )
        return
    cand = table if candidates is None else candidates
    scale_dim = 4
    if candidates is None and table.stride(0) == 0:
        # Every query reads the same page table row: score four queries per CTA.
        grid = (triton.cdiv(queries, 4), triton.cdiv(width, chunk_n))
        gluon_dsv41_index_qtile_gfx950[grid](
            values,
            scales.view(torch.uint8).reshape(queries, _MFMA_HEADS, scale_dim),
            w,
            cache_2d,
            visible,
            table,
            logits,
            queries,
            values.stride(0),
            values.stride(1),
            scale_dim * _MFMA_HEADS,
            scale_dim,
            w.stride(0),
            w.stride(1),
            logits.stride(0),
            int(cache_2d.stride(0)),
            int(cache_2d.shape[0]),
            int(table.shape[1]),
            width,
            CHUNK_N=chunk_n,
            NUM_WARPS=2,
            num_warps=2,
            waves_per_eu=4,
            # Unfused multiply-adds keep the score bits independent of how a
            # variant's code contracts; both scorers produce the same bits.
            enable_fp_fusion=False,
        )
        return
    # A per-query CTA walks its chunk one key tile at a time; shorter chunks
    # spread the dependent page and key loads over more CTAs.
    score_chunk_size = min(score_chunk_size, 64 if queries <= 64 else 128)
    if candidates is None and score_chunk_size % 32 and 64 % score_chunk_size:
        # A Full key tile reads one 64-row page, so a chunk must not straddle
        # pages: use a multiple of 32 or a divisor of 64 within the bound.
        score_chunk_size = (
            score_chunk_size // 32 * 32
            if score_chunk_size > 32
            else 16 if score_chunk_size > 16 else 8
        )
    chunk_n = triton.cdiv(score_chunk_size, _BLOCK_N) * _BLOCK_N
    # Capacity-wide rows (decode tables) would launch mostly idle CTAs; cap
    # the grid and let each CTA stride over chunks.
    splits = min(triton.cdiv(width, score_chunk_size), max(16, 16384 // queries))
    grid = (queries, splits)
    gluon_dsv41_index_topk_gfx950[grid](
        values,
        scales.view(torch.uint8).reshape(queries, _MFMA_HEADS, scale_dim),
        w,
        cache_2d,
        visible,
        table,
        cand,
        logits,
        values.stride(0),
        values.stride(1),
        scale_dim * _MFMA_HEADS,
        scale_dim,
        w.stride(0),
        w.stride(1),
        table.stride(0),
        cand.stride(0),
        logits.stride(0),
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        width,
        NUM_HEADS=_MFMA_HEADS,
        PAGE_SIZE=_PAGE_SIZE,
        table_width=int(table.shape[1]),
        CANDIDATES=-1 if candidates is None else int(candidates.shape[1]),
        SCORE_CHUNK=score_chunk_size,
        BLOCK_N=32,
        CHUNK_N=chunk_n,
        NUM_WARPS=2,
        num_warps=2,
        waves_per_eu=4,
        enable_fp_fusion=False,
        # With the current LLVM, SLP vectorization slows this kernel.
        llvm_cl_opts="vectorize-slp=false",
    )


# Radix-select digit split of the 32-bit order key: 11 + 11 + 10 bits.
_SELECT_RADIX_BITS = 11
_SELECT_WARPS = 16
_SELECT_UNROLL = gl.constexpr(4)
_SELECT_SEGMENT = 512
# Columns a lane of the register select holds.
# The most columns of the register select (16 warps of 16 columns a lane).
_REG_PER = gl.constexpr(16384)


def _select_launch_metadata(grid, kernel, args):
    """Each pass re-reads the program's row or chunk; candidates or ids add
    one id load per pick."""
    programs = grid[0]
    width = args["width"]
    if args["SPLIT"]:
        width = args["chunk_width"] or -(-width // args["row_chunks"])
    topk = args["topk"]
    return {
        "name": kernel.name,
        "bytes": programs * (4 * width * 4 + topk * (4 + 8)),
    }


def _select_gather_launch_metadata(grid, kernel, args):
    """A program reads a chunk's picks and their logits (and candidate
    blocks) and writes them as candidates and ids."""
    return {"name": kernel.name, "bytes": grid[0] * args["topk"] * (4 + 4 + 4 + 8)}


@gluon.jit
def _select_load(ptr, offsets, mask, other, CACHE: gl.constexpr):
    """Load the selection's logits or ids.

    ``ptr[offsets]``; with ``CACHE`` a buffer load with that cache policy
    (a plain load's ``.cv`` would be volatile: one element at a time).
    """
    if CACHE == "":
        return gl.load(ptr + offsets, mask=mask, other=other)
    return gl.amd.cdna4.buffer_load(ptr, offsets, mask=mask, other=other, cache=CACHE)


@gluon.jit
def _select_store(ptr, values, mask, CACHE: gl.constexpr):
    """Store the selection's outputs.

    With ``CACHE``, the stores write through (``.wt``): a reader in the same
    launch loads them past the caches.
    """
    if CACHE == "":
        gl.store(ptr, values, mask=mask)
    else:
        gl.store(ptr, values, mask=mask, cache_modifier=".wt")


@gluon.jit
def _select_buffer(row, col, mask, CACHE: gl.constexpr):
    """``row[col]`` by a buffer load (32-bit offsets); a masked lane reads 0."""
    if CACHE == "":
        values = gl.amd.cdna4.buffer_load(ptr=row, offsets=col, mask=mask)
    else:
        values = gl.amd.cdna4.buffer_load(ptr=row, offsets=col, mask=mask, cache=CACHE)
    return values


@gluon.jit
def _select_values(row, col, mask, floor, CACHE: gl.constexpr):
    """A row's logits at ``col``: -inf when masked or below ``floor``."""
    values = _select_load(row, col, mask, -float("inf"), CACHE)
    return gl.where(values >= floor, values, -float("inf"))


@gluon.jit
def _select_order_key(values):
    # Monotone map from FP32 to uint32: larger value -> larger key.
    # Negative values flip every bit, others only the sign bit.
    bits = values.to(gl.int32, bitcast=True)
    return (bits ^ ((bits >> 31) | -0x80000000)).to(gl.uint32, bitcast=True)


@gluon.jit
def _select_radix_pass(
    row,
    width,
    take,
    prefix,
    above,
    remaining,
    hist_smem,
    ones,
    d,
    SHIFT: gl.constexpr,
    DIGIT_BITS: gl.constexpr,
    FIRST: gl.constexpr,
    BLOCK: gl.constexpr,
    BINS: gl.constexpr,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CACHE: gl.constexpr,
    floor,
):
    """Histogram one key digit of the live keys matching ``prefix``."""
    # Earlier readers of the histogram finish before it is cleared, and the
    # clear lands before any warp adds to it.
    gl.barrier()
    hist_smem.store(gl.zeros([BINS], gl.int32, layout=LBIN))
    gl.barrier()
    # Whole steps of two vectors of 4 columns a lane: their loads are in
    # flight together (more would cost the select's occupancy registers). A
    # key that does not count adds 0 at its lane's bin (no per-element
    # branch, one lane an address).
    LU: gl.constexpr = gl.BlockedLayout([8], [64], [L.warps_per_cta[0]], [0])
    STEP: gl.constexpr = BLOCK * 2
    lane = gl.arange(0, STEP, layout=LU)
    spread = (lane // 8) % 64
    full = width // STEP * STEP
    for c0 in range(0, full, STEP):
        values = _select_load(row, c0 + lane, None, None, CACHE)
        values = gl.where(values >= floor, values, -float("inf"))
        key = _select_order_key(values)
        counts = values > -float("inf")
        if not FIRST:
            counts = counts & ((key >> (SHIFT + DIGIT_BITS)) == prefix)
        digit = ((key >> SHIFT) & ((1 << DIGIT_BITS) - 1)).to(gl.int32)
        hist_smem.atomic_scatter_add(
            counts.to(gl.int32), gl.where(counts, digit, spread), axis=0
        )
    for c0 in range(full, width, BLOCK):
        col = c0 + gl.arange(0, BLOCK, layout=L)
        values = _select_values(row, col, col < width, floor, CACHE)
        key = _select_order_key(values)
        live = values > -float("inf")
        if not FIRST:
            live = live & ((key >> (SHIFT + DIGIT_BITS)) == prefix)
        digit = ((key >> SHIFT) & ((1 << DIGIT_BITS) - 1)).to(gl.int32)
        hist_smem.atomic_scatter_add(ones, digit, axis=0, mask=live)
    gl.barrier()
    hist = hist_smem.load(LBIN)
    if FIRST:
        remaining = gl.minimum(take, gl.sum(hist, 0))
    # at_or_above[d] counts keys whose digit is >= d; the K-th key's digit is
    # the largest d with at_or_above[d] >= remaining.
    at_or_above = gl.cumsum(hist, 0, reverse=True)
    pick = gl.maximum(gl.sum((at_or_above >= remaining).to(gl.int32), 0) - 1, 0)
    higher = gl.sum(gl.where(d > pick, hist, 0), 0)
    if FIRST:
        prefix = pick.to(gl.uint32)
    else:
        prefix = (prefix << DIGIT_BITS) | pick.to(gl.uint32)
    return prefix, above + higher, remaining - higher


@gluon.jit
def _select_top_digit_pass(
    row,
    width,
    take,
    copies_smem,
    d,
    SHIFT: gl.constexpr,
    BLOCK: gl.constexpr,
    BINS: gl.constexpr,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    VEC: gl.constexpr,
    CACHE: gl.constexpr,
    floor,
    COPIES: gl.constexpr,
):
    """Histogram the top key digit of the live columns; return the pivot digit."""
    # COPIES interleaved histograms (bin b, copy c at b * COPIES + c), a lane
    # adding to copy lane % COPIES: lanes hitting one bin spread over as many
    # addresses and LDS banks.
    LC: gl.constexpr = gl.BlockedLayout(
        [BINS * COPIES // (64 * L.warps_per_cta[0])], [64], [L.warps_per_cta[0]], [0]
    )
    copies_smem.store(gl.zeros([BINS * COPIES], gl.int32, layout=LC))
    gl.barrier()
    # _SELECT_UNROLL vectors of 4 columns a lane: their loads are in flight
    # together before the first is histogrammed.
    LU: gl.constexpr = gl.BlockedLayout([4 * _SELECT_UNROLL], [64], [L.warps_per_cta[0]], [0])  # fmt: skip
    STEP: gl.constexpr = BLOCK * _SELECT_UNROLL
    ones = gl.full([STEP], 1, gl.int32, layout=LU)
    lane = gl.arange(0, STEP, layout=LU)
    copy = (lane // (4 * _SELECT_UNROLL)) % COPIES
    # The order key of -inf is 0x007FFFFF: digits below SINK hold only -inf
    # and NaN keys.
    SINK: gl.constexpr = (0x007FFFFF >> SHIFT) + 1
    # Keys are added unmasked: -inf (and NaN) keys, and those below the floor
    # as -inf, all land in digits below SINK, which are cleared before the
    # pivot is chosen. They go to the lane's slot of those digits' copies, so
    # a row of mostly -inf does not pile its adds onto COPIES addresses.
    # Whole steps need no column bound; the last partial step reads -inf past
    # the width.
    sunk = (lane // (4 * _SELECT_UNROLL)) % (SINK * COPIES)
    full = width // STEP * STEP
    for c0 in range(0, full, STEP):
        values = _select_load(row, c0 + lane, None, None, CACHE)
        key = _select_order_key(gl.where(values >= floor, values, -float("inf")))
        digit = (key >> SHIFT).to(gl.int32)
        copies_smem.atomic_scatter_add(
            ones, gl.where(digit < SINK, sunk, digit * COPIES + copy), axis=0
        )
    # The tail, in single-vector steps: a short row does not pay a whole step.
    tail = gl.arange(0, BLOCK, layout=L)
    tail_ones = gl.full([BLOCK], 1, gl.int32, layout=L)
    tail_copy = (tail // 4) % COPIES
    tail_sunk = (tail // 4) % (SINK * COPIES)
    for c0 in range(full, width, BLOCK):
        col = c0 + tail
        # Masking whole 4-column groups keeps the load vectorized when the row
        # capacity is a multiple of four; the column bound masks the add.
        group = (c0 + (tail // 4) * 4) if VEC else col
        values = _select_values(row, col, group < width, floor, CACHE)
        key = _select_order_key(values)
        digit = (key >> SHIFT).to(gl.int32)
        copies_smem.atomic_scatter_add(
            tail_ones, gl.where(digit < SINK, tail_sunk, digit * COPIES + tail_copy),
            axis=0, mask=col < width,
        )  # fmt: skip
    gl.barrier()
    hist = gl.sum(gl.reshape(copies_smem.load(LC), [BINS, COPIES]), 1)
    hist = gl.where(d < SINK, 0, gl.convert_layout(hist, LBIN))
    remaining = gl.minimum(take, gl.sum(hist, 0))
    at_or_above = gl.cumsum(hist, 0, reverse=True)
    # The largest digit whose keys and those above reach remaining, packed with
    # the keys above it and its own (each < 2**26: the launcher bounds the
    # width): one reduction.
    best = gl.max(
        gl.where(
            at_or_above >= remaining,
            (d.to(gl.int64) << 52)
            | ((at_or_above - hist).to(gl.int64) << 26)
            | hist.to(gl.int64),
            0,
        ),
        0,
    )
    pick = (best >> 52).to(gl.int32)
    higher = ((best >> 26) & 0x3FFFFFF).to(gl.int32)
    pivot_size = (best & 0x3FFFFFF).to(gl.int32)
    return pick.to(gl.uint32), higher, remaining - higher, pivot_size


@gluon.jit
def _select_lds_bits(key, live, prefix, keep, hist, SHIFT: gl.constexpr, BITS: gl.constexpr, WARPS: gl.constexpr):  # fmt: skip
    """One MSD digit (BITS bits at SHIFT) of the keep-th largest register key
    whose higher bits equal prefix, histogrammed into the zeroed hist
    ([1 << BITS] bins). Returns the extended prefix and the key's rank among
    the keys sharing it."""
    match = live & ((key >> (SHIFT + BITS)) == prefix)
    digit = ((key >> SHIFT) & ((1 << BITS) - 1)).to(gl.int32)
    ones = gl.full(key.shape, 1, gl.int32, layout=key.type.layout)
    hist.atomic_scatter_add(ones, digit, axis=0, mask=match)
    gl.barrier()
    # Every warp holds the few bins whole (the layout repeats them), so each
    # finds the digit alone, with no cross-warp exchange or barrier.
    BINS: gl.constexpr = 1 << BITS
    LW: gl.constexpr = gl.BlockedLayout([max(BINS // 64, 1)], [64], [WARPS], [0])
    counts = hist.load(LW)
    d = gl.arange(0, BINS, layout=LW)
    at_or_above = gl.cumsum(counts, 0, reverse=True)
    # The largest digit whose keys and those above reach keep, packed with the
    # keys above it (the LDS slots, < 2**16): one reduction.
    best = gl.max(
        gl.where(at_or_above >= keep, (d << 16) | (at_or_above - counts), 0), 0
    )
    return (prefix << BITS) | (best >> 16).to(gl.uint32), keep - (best & 0xFFFF)


@gluon.jit(
    launch_metadata=_select_launch_metadata,
    do_not_specialize=(
        "cand_stride",
        "out_stride",
        "row_limits_stride",
        "width",
        "topk",
        "take",
        "ids_stride",
        "chunk_width",
        "row_chunks",
        "window",
        "window_elems",
        "gather_stride",
        "gather_width",
    ),
)
def gluon_dsv41_index_topk_select_gfx950(
    logits,  # [Q, width] fp32, -inf = unscored
    candidates,  # [Q, blocks] int32/int64 block ids, or logits when unused
    row_limits,  # [Q] live widths, or logits when unused
    row_out,  # [Q, TOPK] int32
    row_lens,  # [Q] int32
    logits_stride,
    cand_stride,
    out_stride,
    row_limits_stride,
    width,
    topk,  # row_out width
    take,  # min(topk, width)
    ids,  # [Q, width] int32 output ids by column (HAS_IDS), or logits when unused
    ids_stride,
    chunk_width,  # columns of a part (SPLIT), or 0: the live width split evenly
    row_chunks,  # programs a query row (SPLIT), else 1
    row_starts,  # [Q] int64 packed row starts (WINDOWED), or logits when unused
    window,
    window_elems,
    TOPK: gl.constexpr,  # power-of-two capacity >= topk, at least 512
    HAS_CANDIDATES: gl.constexpr,
    HAS_LIMITS: gl.constexpr,
    HAS_IDS: gl.constexpr,
    SPLIT: gl.constexpr,  # row_chunks programs a query row, each a part of its live width
    RADIX_BITS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    REGION: gl.constexpr,  # LDS entries per warp, a power of two
    SEGMENT: gl.constexpr,  # columns per warp per step
    VEC: gl.constexpr,  # the row capacity is a multiple of four columns
    WINDOWED: gl.constexpr,  # only rows starting in the window (not SPLIT)
    PACKED: gl.constexpr,  # logits is a flat window, row q at its start / UNIT
    UNIT: gl.constexpr,
    ORDERED: gl.constexpr,  # candidate blocks are listed in ascending order
    REGS: gl.constexpr,  # rows of at most NUM_WARPS * 1024 columns use registers (VEC)
    values_out,  # float32 [programs, out_stride] (VALUES), or logits when unused
    VALUES: gl.constexpr,  # SPLIT parts write row columns and their logits
    gather_logits,  # GATHER: the logits the selected blocks index, or logits
    gather_stride,  # GATHER: their row stride (0 with PACKED)
    gather_visible,  # GATHER: [Q] visible key counts, or logits
    gather_width,  # GATHER: columns of a logits row
    gather_out,  # GATHER: float32 [Q, topk * 8], or logits
    gather_live,  # GATHER: int32 [Q], or logits
    GATHER: gl.constexpr,  # row_out are block ids: gather their logits too
):
    """:func:`select_program` for program ``gl.program_id(0)``.

    With WINDOWED, row q is selected only when row_starts[q] lies in
    [window * window_elems, (window + 1) * window_elems); with PACKED its
    logits start at (row_starts[q] - window * window_elems) / UNIT.

    With GATHER, the picks are 8-row block ids of gather_logits (whose row q
    starts at row_starts[q] - window * window_elems with PACKED): row q of
    gather_out then holds each picked block's 8 logits in pick order (-inf for
    a padding pick and past the row's visible count), and gather_live[q] 8 per
    pick, as the block path's gather writes them.
    """
    pid = gl.program_id(0).to(gl.int64)
    row = logits
    run = True
    if WINDOWED:
        start = gl.load(row_starts + pid) - window.to(gl.int64) * window_elems
        run = (start >= 0) & (start < window_elems)
        if PACKED:
            row = logits + start // UNIT
    if run:
        _select_entry(pid, row, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK, HAS_CANDIDATES, HAS_LIMITS, HAS_IDS, SPLIT, RADIX_BITS, NUM_WARPS, REGION, SEGMENT, VEC, ORDERED, REGS, VALUES)  # fmt: skip
        if GATHER:
            # The picks' stores land before the row's other waves read them back.
            _extern.release_wait_vmem()
            gl.barrier()
            source = gather_logits + pid * gather_stride
            if PACKED:
                source = gather_logits + start
            _select_gather_blocks(pid, source, row_out + pid * out_stride, row_lens, gather_visible, gather_width, gather_out, gather_live, topk, NUM_WARPS)  # fmt: skip


@gluon.jit
def _select_gather_blocks(pid, source, picks, row_lens, visible, width, out, live, topk, NUM_WARPS: gl.constexpr):  # fmt: skip
    # Each picked block's 8 logits (a lane's 8 columns load as vectors) into
    # row pid of out; the picks are read past the caches.
    L: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [NUM_WARPS, 1], [1, 0])
    LS: gl.constexpr = gl.SliceLayout(1, L)
    k = gl.arange(0, 8, layout=gl.SliceLayout(0, L))[None, :]
    vis = gl.minimum(gl.load(visible + pid).to(gl.int64), width).to(gl.int32)
    dest = out + pid * topk * 8
    for s0 in range(0, topk, 64 * NUM_WARPS):
        s = s0 + gl.arange(0, 64 * NUM_WARPS, layout=LS)
        block = gl.amd.cdna4.buffer_load(picks, s, mask=s < topk, other=-1, cache=".cv")
        col = block[:, None] * 8 + k
        # Buffer loads and stores: 32-bit offsets, and masks with no branch.
        x = gl.amd.cdna4.buffer_load(
            source, col, mask=(block[:, None] >= 0) & (col < vis), other=-float("inf")
        )
        gl.amd.cdna4.buffer_store(
            stored_value=x, ptr=dest, offsets=s[:, None] * 8 + k, mask=s[:, None] < topk
        )
    LZ: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    zero = gl.zeros([1], gl.int32, layout=LZ)
    count = gl.amd.cdna4.buffer_load(row_lens + pid, zero, cache=".cv")
    gl.store(live + pid + zero, gl.minimum(count, topk) * 8)


@gluon.jit
def _select_regs_pass(key, lane, prefix, keep, count, hist, bins, SHIFT: gl.constexpr, FIRST: gl.constexpr, NUM_WARPS: gl.constexpr):  # fmt: skip
    # One 8-bit MSD digit (bits SHIFT..SHIFT+7) of the keep-th largest live key
    # (nonzero) among those whose higher bits equal prefix, histogrammed into
    # this pass's zeroed bins. In the first pass lane l adds to copy l % 16 of
    # each bin (bin * 16 + copy) of hist, so at most 4 lanes of a wave hit one
    # address however the keys crowd into a bin.
    if FIRST:
        match = key != 0
    else:
        match = (key != 0) & ((key >> (SHIFT + 8)) == prefix)
    digit = ((key >> SHIFT) & 255).to(gl.int32)
    if FIRST:
        # Every live key counts, and they crowd into few bins: unmasked adds
        # (0 for the dead keys) into 16 copies, summed once all have landed.
        hist.atomic_scatter_add(match.to(gl.int32), digit * 16 + lane % 16, axis=0)
        gl.barrier()
        LR: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [NUM_WARPS, 1], [1, 0])
        bins.store(gl.sum(hist.reshape([256, 16]).load(LR), 1))
    else:
        # Few keys share the prefix, spread over the digit's bins: a masked add
        # straight into this pass's zeroed bins skips a column no lane of the
        # wave matches.
        ones = gl.full(key.shape, 1, gl.int32, layout=key.type.layout)
        bins.atomic_scatter_add(ones, digit, axis=0, mask=match)
    gl.barrier()
    # Every warp holds the 256 bins whole (the layout repeats them), so each
    # picks the digit alone, with no cross-warp exchange.
    LW: gl.constexpr = gl.BlockedLayout([4], [64], [NUM_WARPS], [0])
    counts = bins.load(LW)
    if FIRST:
        count = gl.minimum(count, gl.sum(counts, 0))
        keep = count
    d = gl.arange(0, 256, layout=LW)
    at_or_above = gl.cumsum(counts, 0, reverse=True)
    # The pivot digit is the largest whose keys and those above reach keep;
    # one reduction finds it packed with the keys above it (< 2**16).
    best = gl.max(
        gl.where(at_or_above >= keep, (d << 16) | (at_or_above - counts), 0), 0
    )  # fmt: skip
    pick = best >> 16
    higher = best & 0xFFFF
    if FIRST:
        prefix = pick.to(gl.uint32)
    else:
        prefix = (prefix << 8) | pick.to(gl.uint32)
    return prefix, keep - higher, count


@gluon.jit
def _select_regs_flags(key, threshold):
    # 1 for a key above threshold, 1 << 16 for a live tie.
    tie = (key == threshold) & (key != 0)
    return (key > threshold).to(gl.int32) | (tie.to(gl.int32) << 16)


@gluon.jit
def _select_regs(pid, row, width, take, candidates, cand_stride, row_out, out_stride, row_lens, topk, ids, ids_stride, values_out, first, TOPK: gl.constexpr, HAS_CANDIDATES: gl.constexpr, HAS_IDS: gl.constexpr, NUM_WARPS: gl.constexpr, ORDERED: gl.constexpr, VALUES: gl.constexpr):  # fmt: skip
    """:func:`select_program`'s selection for a row of at most
    NUM_WARPS * 1024 live columns, from registers. With VALUES (a split's
    part starting at column first) as select_program's.

    Lane l of warp w holds PER columns from (64 w + l) * PER on, read once.
    Four 8-bit radix passes over LDS histograms find the take-th largest key
    exactly; one scan over the lanes' counts of keys above it and of its ties
    places every pick in column order, ties keeping the lowest columns.
    """
    LANES: gl.constexpr = NUM_WARPS * 64
    PER: gl.constexpr = 16
    BLOCK: gl.constexpr = LANES * PER
    L: gl.constexpr = gl.BlockedLayout([PER], [64], [NUM_WARPS], [0])
    L2: gl.constexpr = gl.BlockedLayout([1, PER], [64, 1], [NUM_WARPS, 1], [1, 0])
    LB: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    col = gl.arange(0, BLOCK, layout=L)
    # Whole 4-column groups load as vectors: the row starts 16-byte aligned and
    # its capacity is a multiple of 4 (VEC). Columns past the width are dead.
    ptrs = gl.max_contiguous(gl.multiple_of(row + col, 16), 4)
    values = gl.load(ptrs, mask=col // 4 * 4 < width)
    # Dead columns (-inf, NaN, which compares false, and past the width) get
    # key 0, a NaN's order key: no live key is 0.
    key = gl.where(
        (values > -float("inf")) & (col < width), _select_order_key(values), 0
    )
    lane = (col // PER) % 64
    # The first pass's 16 copies of 256 bins, then each pass's 256 bins, all
    # zeroed once.
    hist = gl.allocate_shared_memory(gl.int32, [256 * 16], SL)
    bins = gl.allocate_shared_memory(gl.int32, [4 * 256], SL)
    LZ: gl.constexpr = gl.BlockedLayout([256 * 16 // LANES], [64], [NUM_WARPS], [0])
    hist.store(gl.zeros([256 * 16], gl.int32, layout=LZ))
    LZB: gl.constexpr = gl.BlockedLayout([4 * 256 // LANES], [64], [NUM_WARPS], [0])
    bins.store(gl.zeros([4 * 256], gl.int32, layout=LZB))
    # Set when the row's candidate blocks may be out of order (a valid block
    # below the one before it, or after a -1): the ids then need a sort.
    unordered = gl.allocate_shared_memory(gl.int32, [1], SL)
    LF: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    unordered.store(gl.zeros([1], gl.int32, layout=LF))
    gl.barrier()
    if HAS_CANDIDATES and not ORDERED:
        # Checked while the passes run: each thread compares its two blocks
        # with the next ones.
        LK: gl.constexpr = gl.BlockedLayout([2], [64], [NUM_WARPS], [0])
        pair = gl.arange(0, 2 * LANES, layout=LK)
        blocks = (width + 7) // 8
        cand_row = candidates + pid * cand_stride
        first = gl.load(cand_row + pair, mask=pair < blocks, other=-1)
        second = gl.load(cand_row + pair + 1, mask=pair + 1 < blocks, other=-1)
        descent = (second >= 0) & ((first < 0) | (second < first))
        unordered.atomic_scatter_add(
            descent.to(gl.int32), gl.zeros([2 * LANES], gl.int32, layout=LK), axis=0,
            mask=descent,
        )  # fmt: skip
    prefix, keep, count = _select_regs_pass(key, lane, 0, 0, take, hist, bins.slice(0, 256), 24, True, NUM_WARPS)  # fmt: skip
    prefix, keep, count = _select_regs_pass(key, lane, prefix, keep, count, hist, bins.slice(256, 256), 16, False, NUM_WARPS)  # fmt: skip
    prefix, keep, count = _select_regs_pass(key, lane, prefix, keep, count, hist, bins.slice(512, 256), 8, False, NUM_WARPS)  # fmt: skip
    prefix, keep, count = _select_regs_pass(key, lane, prefix, keep, count, hist, bins.slice(768, 256), 0, False, NUM_WARPS)  # fmt: skip
    # prefix is the take-th largest key; the first keep of its ties are picked.
    # Picks go in column order: lanes in order, a lane's columns in order. A
    # column's flags (1 above prefix, 1 << 16 a live tie) are kept as int32 and
    # the key dropped; running sums of them pack both counts.
    flags = _select_regs_flags(key, prefix)
    inclusive = gl.cumsum(gl.convert_layout(gl.reshape(flags, [LANES, PER]), L2), 1)
    # A row's totals of both counts stay below 2**16 (at most 16,384 columns),
    # so one scan over the lanes' packed totals serves both.
    lane_total = gl.convert_layout(gl.max(inclusive, 1), LB)
    lanes_before = gl.convert_layout(
        gl.cumsum(lane_total, 0) - lane_total, gl.SliceLayout(1, L2)
    )
    before = gl.convert_layout(
        gl.reshape(inclusive + lanes_before[:, None], [BLOCK]), L
    ) - flags  # fmt: skip
    ties_before = before >> 16
    slot = (before & 0xFFFF) + gl.minimum(ties_before, keep)
    # 1 for a pick: above, or one of the first keep ties.
    pick = (flags & 1) | ((flags >> 16) & (ties_before < keep).to(gl.int32))
    # Picks land in their slots of an LDS table; a lane's other columns go to
    # its own spare slot past TOPK, so no two lanes of a wave write one address.
    table = gl.allocate_shared_memory(gl.int32, [2 * TOPK], SL)
    table.scatter(col, pick * slot + (1 - pick) * (TOPK + lane), axis=0)
    gl.barrier()
    LI: gl.constexpr = gl.BlockedLayout([max(TOPK // LANES, 1)], [64], [NUM_WARPS], [0])
    i = gl.arange(0, TOPK, layout=LI)
    taken = i < count
    c = table.slice(0, TOPK).load(LI)
    out = row_out + pid * out_stride
    if HAS_CANDIDATES:
        sort = False
        if not ORDERED:
            sort = gl.sum(unordered.load(LF), 0) > 0
        if sort:
            block = gl.load(
                candidates + pid * cand_stride + c // 8, mask=taken, other=-1
            )
            block_ids = (block * 8 + c % 8).to(gl.int32)
            # Ids of candidate blocks listed out of order are sorted by rank: an id
            # ranks after every smaller picked one (free slots hold the int32
            # maximum and rank after all).
            gl.barrier()
            table.slice(0, TOPK).store(gl.where(taken, block_ids, 0x7FFFFFFF))
            gl.barrier()
            LT: gl.constexpr = gl.BlockedLayout(
                [1, 64], [64, 1], [NUM_WARPS, 1], [1, 0]
            )
            LR: gl.constexpr = gl.SliceLayout(1, LT)
            LC: gl.constexpr = gl.SliceLayout(0, LT)
            j = gl.arange(0, TOPK, layout=LR)
            mine = table.slice(0, TOPK).load(LR)
            previous = gl.gather(mine, gl.maximum(j - 1, 0), axis=0)
            descents = gl.sum(
                ((j > 0) & (j < count) & (mine < previous)).to(gl.int32), 0
            )
            rank = j
            if descents > 0:
                rank = gl.zeros([TOPK], gl.int32, layout=LR)
                chunks = table.reinterpret(gl.int32, [2 * TOPK // 64, 64], SL)
                for k in range(0, gl.cdiv(count, 64)):
                    other = chunks.index(k).load(LC)
                    rank += gl.sum(
                        (other[None, :] < mine[:, None]).to(gl.int32), axis=1
                    )
            gl.store(out + rank, mine, mask=j < count)
            gl.store(
                out + j,
                gl.full([TOPK], -1, gl.int32, layout=LR),
                mask=(j >= count) & (j < topk),
            )
        else:
            # Ascending candidate blocks keep the ids in column order.
            block = gl.load(
                candidates + pid * cand_stride + c // 8, mask=taken, other=-1
            )
            block_ids = (block * 8 + c % 8).to(gl.int32)
            gl.store(out + i, gl.where(taken, block_ids, -1), mask=i < topk)
    elif HAS_IDS:
        picked = gl.load(ids + pid * ids_stride + c, mask=taken, other=-1)
        gl.store(out + i, gl.where(taken, picked, -1), mask=i < topk)
    elif VALUES:
        gl.store(out + i, gl.where(taken, first + c, -1), mask=i < topk)
        gl.store(
            values_out + pid * out_stride + i,
            gl.load(row + c, mask=taken, other=-float("inf")),
            mask=i < topk,
        )
    else:
        gl.store(out + i, gl.where(taken, c, -1), mask=i < topk)
    gl.store(row_lens + pid, count)


@gluon.jit
def _split_part(pid, q, width, row_limits, row_limits_stride, row_chunks, HAS_LIMITS: gl.constexpr):  # fmt: skip
    """Part pid % row_chunks of row q's live columns: its first column, its
    columns and the parts' width (the live width split evenly in whole
    256-column groups, so every part starts 16-byte aligned)."""
    live = width
    if HAS_LIMITS:
        limit = gl.load(row_limits + q * row_limits_stride).to(gl.int64)
        live = gl.minimum(width.to(gl.int64), gl.maximum(limit, 0)).to(gl.int32)
    chunk = gl.cdiv(gl.cdiv(live, row_chunks), 256) * 256
    first = (pid % row_chunks).to(gl.int32) * chunk
    part = gl.minimum(gl.maximum(live - first, 0), chunk)
    return first, part, chunk


@gluon.jit
def _select_entry(pid, logits, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK: gl.constexpr, HAS_CANDIDATES: gl.constexpr, HAS_LIMITS: gl.constexpr, HAS_IDS: gl.constexpr, SPLIT: gl.constexpr, RADIX_BITS: gl.constexpr, NUM_WARPS: gl.constexpr, REGION: gl.constexpr, SEGMENT: gl.constexpr, VEC: gl.constexpr, ORDERED: gl.constexpr, REGS: gl.constexpr, VALUES: gl.constexpr):  # fmt: skip
    if HAS_IDS and not REGS:
        _select_program_call(pid, logits, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK, HAS_CANDIDATES, HAS_LIMITS, HAS_IDS, SPLIT, RADIX_BITS, NUM_WARPS, REGION, SEGMENT, VEC, VALUES)  # fmt: skip
    elif SPLIT:
        # Part pid % row_chunks of row q; a part that fits the lanes'
        # registers is selected from them.
        q = pid // row_chunks
        first, part, chunk = _split_part(pid, q, width, row_limits, row_limits_stride, row_chunks, HAS_LIMITS)  # fmt: skip
        if REGS & (chunk <= NUM_WARPS * 1024):
            _select_regs(pid, logits + q * logits_stride + first, part, take, candidates, cand_stride, row_out, out_stride, row_lens, topk, ids, ids_stride, values_out, first, TOPK, False, False, NUM_WARPS, ORDERED, VALUES)  # fmt: skip
        else:
            _select_program_call(pid, logits, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK, HAS_CANDIDATES, HAS_LIMITS, HAS_IDS, SPLIT, RADIX_BITS, NUM_WARPS, REGION, SEGMENT, VEC, VALUES)  # fmt: skip
    else:
        live = width
        if HAS_LIMITS:
            limit = gl.load(row_limits + pid * row_limits_stride).to(gl.int64)
            live = gl.minimum(width.to(gl.int64), gl.maximum(limit, 0)).to(gl.int32)
        # A row that fits the lanes' registers is selected from them.
        if REGS & (live <= NUM_WARPS * 1024):
            _select_regs(pid, logits + pid * logits_stride, live, take, candidates, cand_stride, row_out, out_stride, row_lens, topk, ids, ids_stride, values_out, 0, TOPK, HAS_CANDIDATES, HAS_IDS, NUM_WARPS, ORDERED, False)  # fmt: skip
        else:
            _select_program_call(pid, logits, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK, HAS_CANDIDATES, HAS_LIMITS, HAS_IDS, SPLIT, RADIX_BITS, NUM_WARPS, REGION, SEGMENT, VEC, VALUES)  # fmt: skip


@gluon.jit
def _select_program_call(pid, logits, candidates, row_limits, row_out, row_lens, logits_stride, cand_stride, out_stride, row_limits_stride, width, topk, take, ids, ids_stride, chunk_width, row_chunks, values_out, TOPK: gl.constexpr, HAS_CANDIDATES: gl.constexpr, HAS_LIMITS: gl.constexpr, HAS_IDS: gl.constexpr, SPLIT: gl.constexpr, RADIX_BITS: gl.constexpr, NUM_WARPS: gl.constexpr, REGION: gl.constexpr, SEGMENT: gl.constexpr, VEC: gl.constexpr, VALUES: gl.constexpr):  # fmt: skip
    select_program(
        pid,
        logits,
        candidates,
        row_limits,
        row_out,
        row_lens,
        logits_stride,
        cand_stride,
        out_stride,
        row_limits_stride,
        width,
        topk,
        take,
        ids,
        ids_stride,
        chunk_width,
        row_chunks,
        TOPK,
        HAS_CANDIDATES,
        HAS_LIMITS,
        HAS_IDS,
        SPLIT,
        RADIX_BITS,
        NUM_WARPS,
        REGION,
        SEGMENT,
        VEC,
        "",
        -float("inf"),
        values_out,
        VALUES,
    )


@gluon.jit
def select_program(
    pid,
    logits,
    candidates,
    row_limits,
    row_out,
    row_lens,
    logits_stride,
    cand_stride,
    out_stride,
    row_limits_stride,
    width,
    topk,
    take,
    ids,
    ids_stride,
    chunk_width,
    row_chunks,
    TOPK: gl.constexpr,
    HAS_CANDIDATES: gl.constexpr,
    HAS_LIMITS: gl.constexpr,
    HAS_IDS: gl.constexpr,
    SPLIT: gl.constexpr,
    RADIX_BITS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    REGION: gl.constexpr,
    SEGMENT: gl.constexpr,
    VEC: gl.constexpr,
    CACHE: gl.constexpr,  # the loads' cache modifier of the logits and ids
    floor,  # logits below it count as -inf
    values_out,  # with VALUES, float32 [programs, out_stride]
    VALUES: gl.constexpr,
):
    """Top-``take`` finite logits of one query row as position-sorted ids.

    One pass histograms the top key digit and finds the pivot digit of the
    K-th largest finite logit (K = min(take, finite count)). A second pass
    lets each warp scan its own contiguous columns and append, in column
    order, every key whose top digit is at least the pivot to its LDS region.
    The regions in warp order are in column order, so the exact threshold,
    the lowest-column boundary ties, and the output order follow from LDS
    alone. A region overflow falls back to a three-pass MSD radix select
    over the row. Positions >= K are written as -1.

    With ``SPLIT``, program ``q row_chunks + s`` selects in part ``s`` of row
    ``q`` (columns ``s chunk_width ..``; with ``chunk_width`` 0, its live width
    split evenly into ``row_chunks`` parts of whole 256-column groups) and
    writes its row ``q row_chunks + s`` of ``row_out`` and ``row_lens`` with
    part-local columns. With
    ``HAS_IDS``, a picked column ``c`` is written as ``ids[q, c]``.

    Args:
        pid: The program: query row ``pid // row_chunks`` (and its chunk
            ``pid % row_chunks`` with ``SPLIT``); it writes row ``pid`` of
            ``row_out`` and ``row_lens``.
        logits: FP32 ``[Q, width]`` scores, -inf for unscored columns.
        candidates: With ``HAS_CANDIDATES``, int32 or int64 ``[Q, blocks]``
            candidate block ids (column ``c`` is logical row ``8
            candidates[q, c // 8] + c % 8``); else unused.
        row_limits: With ``HAS_LIMITS``, a row's live width (columns at or
            past it are -inf); else unused.
        row_out: Written: int32 ``[programs, out_stride]``; row ``pid`` gets
            the picks' ids (logical rows with candidates or ``ids``, else
            columns) in ascending order, then -1 up to ``topk``.
        row_lens: Written: int32 ``[programs]``, the picks of row ``pid``
            (``min(take, finite count)``).
        logits_stride, cand_stride, out_stride, row_limits_stride,
            ids_stride: Row strides of the operands, in elements.
        width: Columns of a logits row.
        topk: Columns of ``row_out`` the program fills (its picks, then -1).
        take: Picks at most, ``min(topk, width)`` for a whole row.
        ids: With ``HAS_IDS``, int32 ``[Q, width]`` the id each column
            writes; else unused.
        chunk_width: With ``SPLIT``, the columns of a part (a multiple of
            256), or 0 (above).
        values_out, VALUES: With ``VALUES`` (``SPLIT``, no candidates or
            ids), the picks are written as row columns (not part-local) and
            their logits at the same places of ``values_out`` (-inf past the
            count).
        row_chunks: With ``SPLIT``, the programs (chunks) a query row, else 1.
        TOPK: A power-of-two capacity, at least ``topk`` and 512.
        HAS_CANDIDATES, HAS_LIMITS, HAS_IDS, SPLIT: The operands above that
            are live.
        RADIX_BITS: Bits of a radix digit.
        NUM_WARPS: Warps of the program.
        REGION: LDS entries a warp holds, a power of two. A step may collect
            more hits than fit; the overflow slot takes the extra and the
            exact rewrite handles an overflowed region.
        SEGMENT: Columns a warp scans a step.
        VEC: The row capacity is a multiple of four columns (vector loads).
        CACHE: The cache modifier of the loads of ``logits`` and ``ids``
            ("" or ".cv": past the caches, for scores written in the same
            launch). With ".cv" the stores of ``row_out`` and ``row_lens``
            write through, for a reader in the same launch.
        floor: Logits below it count as -inf.
    """
    BLOCK: gl.constexpr = 4 * 64 * NUM_WARPS
    BINS: gl.constexpr = 1 << RADIX_BITS
    L: gl.constexpr = gl.BlockedLayout([4], [64], [NUM_WARPS], [0])
    LBIN: gl.constexpr = gl.BlockedLayout(
        [BINS // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    TOP: gl.constexpr = 32 - RADIX_BITS
    LOW_BITS: gl.constexpr = 32 - 2 * RADIX_BITS
    # Free picked-id slots hold the int64 maximum, so they rank after all ids.
    EMPTY_ID: gl.constexpr = 0x7FFFFFFFFFFFFFFF

    q = pid // row_chunks
    row = logits + q * logits_stride
    first = 0
    if HAS_LIMITS:
        # Columns at or past the row's live width are -inf: skip them.
        width = gl.minimum(
            width,
            gl.maximum(gl.load(row_limits + q * row_limits_stride).to(gl.int64), 0),
        ).to(gl.int32)
    if SPLIT:
        # Whole 256-column groups either way: the parts' rows stay 16-byte
        # aligned, as the vector loads need the compiler to see.
        chunk = (
            gl.where(
                chunk_width > 0,
                chunk_width // 256,
                gl.cdiv(gl.cdiv(width, row_chunks), 256),
            )
            * 256
        )
        first = (pid % row_chunks).to(gl.int32) * chunk
        row = row + first
        width = gl.minimum(gl.maximum(width - first, 0), chunk)
    hist_smem = gl.allocate_shared_memory(gl.int32, [BINS], SL)
    ones = gl.full([BLOCK], 1, gl.int32, layout=L)
    d = gl.arange(0, BINS, layout=LBIN)
    SL2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    key_smem = gl.allocate_shared_memory(gl.uint32, [NUM_WARPS, REGION], SL2)
    col_smem = gl.allocate_shared_memory(gl.int32, [NUM_WARPS, REGION], SL2)
    # The collect's key regions hold the first pass's histogram copies.
    COPIES: gl.constexpr = NUM_WARPS * REGION // BINS
    pivot, above, remaining, pivot_size = _select_top_digit_pass(
        row,
        width,
        take,
        key_smem.reinterpret(gl.int32, [BINS * COPIES], SL),
        d,
        TOP,
        BLOCK,
        BINS,
        L,
        LBIN,
        VEC,
        CACHE,
        floor,
        COPIES,
    )
    count = above + remaining
    FLAT: gl.constexpr = NUM_WARPS * REGION
    # Misses write one dump slot, the last of the flat buffer.
    FLAT_CAPACITY: gl.constexpr = FLAT - 1
    # Collect the keys whose bits from ``shift`` up are >= ``prefix``. When the
    # pivot digit is too large to collect, refine it with the next digit.
    prefix = pivot
    shift = TOP
    bin_size = pivot_size
    above_bin = above
    keep = remaining
    if above + pivot_size > FLAT_CAPACITY:
        prefix, above_bin, keep = _select_radix_pass(
            row,
            width,
            take,
            pivot,
            above,
            remaining,
            hist_smem,
            ones,
            d,
            LOW_BITS,
            RADIX_BITS,
            False,
            BLOCK,
            BINS,
            L,
            LBIN,
            CACHE,
            floor,
        )
        hist = hist_smem.load(LBIN)
        bin_size = gl.sum(gl.where(d == (prefix & (BINS - 1)).to(gl.int32), hist, 0), 0)
        shift = LOW_BITS

    # Collect: warp w scans columns [w * seg, (w + 1) * seg) in column order.
    # Lanes without a hit write the region's last slot (column -1).
    L2: gl.constexpr = gl.BlockedLayout(
        [1, SEGMENT // 64], [1, 64], [NUM_WARPS, 1], [1, 0]
    )
    LI: gl.constexpr = gl.BlockedLayout(
        [1, REGION // 64], [1, 64], [NUM_WARPS, 1], [1, 0]
    )
    CAPACITY: gl.constexpr = REGION - 1
    col_smem.store(gl.full([NUM_WARPS, REGION], -1, gl.int32, layout=LI))
    gl.barrier()
    seg = gl.cdiv(gl.cdiv(width, NUM_WARPS), 256) * 256
    warp = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, L2))[:, None]
    lane = gl.arange(0, SEGMENT, layout=gl.SliceLayout(0, L2))[None, :]
    start = warp * seg
    end = gl.minimum(start + seg, width)
    found = gl.zeros([NUM_WARPS], gl.int32, layout=gl.SliceLayout(1, L2))
    for c0 in range(0, seg, SEGMENT):
        col = start + c0 + lane
        group = (start + c0 + (lane // 4) * 4) if VEC else col
        # A masked lane reads 0; the column bound masks its hit.
        values = _select_buffer(row, col, group < end, CACHE)
        key = _select_order_key(values)
        # A -inf key never reaches the pivot digit (its digits are cleared in
        # the first pass), so the column bound and the floor mask a hit.
        hit = (col < end) & (values >= floor) & ((key >> shift) >= prefix)
        h = hit.to(gl.int32)
        slot = found[:, None] + gl.cumsum(h, 1) - h
        hit = hit & (slot < CAPACITY)
        slot = gl.where(hit, slot, CAPACITY)
        key_smem.scatter(key, slot, axis=1)
        col_smem.scatter(gl.where(hit, col, -1), slot, axis=1)
        found += gl.sum(h, 1)
    total = gl.sum(found, 0)
    overflow = gl.max(found, 0) > CAPACITY
    # A warp whose region overflowed: rewrite all collected keys contiguously
    # at exact column-ordered offsets, unless they do not fit.
    exact = overflow & (total <= FLAT_CAPACITY)
    key_flat = key_smem.reshape([FLAT])
    col_flat = col_smem.reshape([FLAT])
    if exact:
        written = gl.cumsum(found[:, None], 0) - found[:, None]
        dump = FLAT - 1
        gl.barrier()
        for c0 in range(0, seg, SEGMENT):
            col = start + c0 + lane
            group = (start + c0 + (lane // 4) * 4) if VEC else col
            # A masked lane reads 0; the column bound masks its hit.
            values = _select_buffer(row, col, group < end, CACHE)
            key = _select_order_key(values)
            hit = (col < end) & (values >= floor) & ((key >> shift) >= prefix)
            h = hit.to(gl.int32)
            slot = gl.reshape(
                gl.where(hit, written + gl.cumsum(h, 1) - h, dump),
                [NUM_WARPS * SEGMENT],
            )
            key_flat.scatter(gl.reshape(key, [NUM_WARPS * SEGMENT]), slot, axis=0)
            col_flat.scatter(gl.reshape(col, [NUM_WARPS * SEGMENT]), slot, axis=0)
            written += gl.sum(h, 1)[:, None]
    gl.barrier()

    picked_smem = gl.allocate_shared_memory(gl.int64, [2 * TOPK], SL)
    LP: gl.constexpr = gl.BlockedLayout(
        [2 * TOPK // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    out = row_out + pid * out_stride
    in_lds = (overflow == 0) | exact
    if in_lds:
        LF: gl.constexpr = gl.BlockedLayout([REGION // 64], [64], [NUM_WARPS], [0])
        key = key_flat.load(LF)
        col = col_flat.load(LF)
        # Regions mark free slots with column -1; the exact rewrite is dense.
        live = gl.where(exact, gl.arange(0, FLAT, layout=LF) < total, col >= 0)
        threshold = prefix << shift
        if keep < bin_size:
            # Resolve the K-th key inside the collected boundary bin: each of the
            # two low digits in two narrow passes, with their histograms in
            # separate LDS slices zeroed together.
            A: gl.constexpr = RADIX_BITS - RADIX_BITS // 2
            B: gl.constexpr = RADIX_BITS // 2
            C: gl.constexpr = LOW_BITS - LOW_BITS // 2
            E: gl.constexpr = LOW_BITS // 2
            LZ: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
            gl.barrier()
            hist_smem.slice(0, 256).store(gl.zeros([256], gl.int32, layout=LZ))
            gl.barrier()
            middle = prefix
            if shift == TOP:
                middle, keep = _select_lds_bits(key, live, prefix, keep, hist_smem.slice(0, 1 << A), LOW_BITS + B, A, NUM_WARPS)  # fmt: skip
                middle, keep = _select_lds_bits(key, live, middle, keep, hist_smem.slice(64, 1 << B), LOW_BITS, B, NUM_WARPS)  # fmt: skip
            threshold, keep = _select_lds_bits(key, live, middle, keep, hist_smem.slice(128, 1 << C), E, C, NUM_WARPS)  # fmt: skip
            threshold, keep = _select_lds_bits(key, live, threshold, keep, hist_smem.slice(192, 1 << E), 0, E, NUM_WARPS)  # fmt: skip
            is_above = live & (key > threshold)
            is_tie = live & (key == threshold)
        else:
            # The whole boundary bin is picked.
            is_above = live
            is_tie = col < -1
        tie = is_tie.to(gl.int32)
        pick = is_above | (is_tie & ((gl.cumsum(tie, 0) - tie) < keep))
        picked = pick.to(gl.int32)
        rank = gl.cumsum(picked, 0) - picked
        if HAS_CANDIDATES or HAS_IDS:
            if HAS_IDS:
                logical = _select_load(ids + q * ids_stride, col, pick, -1, CACHE).to(
                    gl.int64
                )
            else:
                block = gl.load(
                    candidates + q * cand_stride + col // 8, mask=pick, other=-1
                ).to(gl.int64)
                logical = block * 8 + (col % 8).to(gl.int64)
            picked_smem.store(gl.full([2 * TOPK], EMPTY_ID, gl.int64, layout=LP))
            gl.barrier()
            picked_smem.scatter(
                logical,
                gl.where(
                    pick,
                    rank,
                    TOPK + gl.arange(0, NUM_WARPS * REGION, layout=LF) % TOPK,
                ),
                axis=0,
            )
        elif VALUES:
            _select_store(out + rank, first + col, pick, CACHE)
            # 32-bit offsets off one base: no 64-bit address a column.
            gl.amd.cdna4.buffer_store(
                stored_value=_select_buffer(row, col, pick, CACHE),
                ptr=values_out + pid * out_stride,
                offsets=rank,
                mask=pick,
            )
        else:
            _select_store(out + rank, col, pick, CACHE)
    else:
        # Fallback: three-pass MSD radix select over the row. After each pass,
        # ``prefix`` holds the fixed high bits of the K-th key, ``remaining``
        # its rank among keys sharing them and ``above`` the count of larger keys.
        prefix = pivot
        prefix, above, remaining = _select_radix_pass(
            row,
            width,
            take,
            prefix,
            above,
            remaining,
            hist_smem,
            ones,
            d,
            LOW_BITS,
            RADIX_BITS,
            False,
            BLOCK,
            BINS,
            L,
            LBIN,
            CACHE,
            floor,
        )
        prefix, above, remaining = _select_radix_pass(
            row,
            width,
            take,
            prefix,
            above,
            remaining,
            hist_smem,
            ones,
            d,
            0,
            LOW_BITS,
            False,
            BLOCK,
            BINS,
            L,
            LBIN,
            CACHE,
            floor,
        )
        threshold = prefix
        # Column-order compaction: keys above the threshold plus the first
        # ``remaining`` ties (equal-score ties may pick any equivalent subset).
        picked_smem.store(gl.full([2 * TOPK], EMPTY_ID, gl.int64, layout=LP))
        gl.barrier()
        # One packed scan per chunk counts both: low 16 bits the keys above the
        # threshold, high 16 bits the ties (a chunk holds fewer than 2**16).
        n_above = 0
        n_ties = 0
        for c0 in range(0, width, BLOCK):
            col = c0 + gl.arange(0, BLOCK, layout=L)
            values = _select_values(row, col, col < width, floor, CACHE)
            key = _select_order_key(values)
            live = values > -float("inf")
            is_above = live & (key > threshold)
            is_tie = live & (key == threshold)
            packed = is_above.to(gl.int32) | (is_tie.to(gl.int32) << 16)
            before = gl.cumsum(packed, 0) - packed
            ties_before = n_ties + (before >> 16)
            take_it = is_above | (is_tie & (ties_before < remaining))
            slot = n_above + (before & 0xFFFF) + gl.minimum(ties_before, remaining)
            if HAS_IDS:
                logical = _select_load(
                    ids + q * ids_stride, col, take_it, -1, CACHE
                ).to(gl.int64)
            elif HAS_CANDIDATES:
                block = gl.load(
                    candidates + q * cand_stride + col // 8, mask=take_it, other=-1
                ).to(gl.int64)
                logical = block * 8 + (col % 8).to(gl.int64)
            else:
                logical = col.to(gl.int64)
            # Unpicked lanes write the scratch half [TOPK, 2*TOPK).
            picked_smem.scatter(
                logical, gl.where(take_it, slot, TOPK + col % TOPK), axis=0
            )
            total = gl.sum(packed, 0)
            n_above += total & 0xFFFF
            n_ties += total >> 16

    LT: gl.constexpr = gl.BlockedLayout([1, 64], [64, 1], [NUM_WARPS, 1], [1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, LT)
    LC: gl.constexpr = gl.SliceLayout(0, LT)
    i = gl.arange(0, TOPK, layout=LR)
    if HAS_CANDIDATES or HAS_IDS or not in_lds:
        # Rank sort of the picked ids: ids are unique, unpicked slots hold the
        # int64 max and rank after them.
        gl.barrier()
        mine = picked_smem.slice(0, TOPK).load(LR)
        rank = i
        # Column order already is position order without candidates, and with
        # candidate blocks listed in ascending order; sort only otherwise.
        previous = gl.gather(mine, gl.maximum(i - 1, 0), axis=0)
        descents = gl.sum(((i > 0) & (i < count) & (mine < previous)).to(gl.int32), 0)
        if descents > 0:
            rank = gl.zeros([TOPK], gl.int32, layout=LR)
            # Slots past ``count`` hold EMPTY_ID and rank no picked id, so skip
            # them.
            chunks = picked_smem.reinterpret(shape=[2 * TOPK // 64, 64], layout=SL)
            for j in range(0, gl.cdiv(count, 64)):
                other = chunks.index(j).load(LC)
                rank += gl.sum(
                    (gl.expand_dims(other, 0) < gl.expand_dims(mine, 1)).to(gl.int32),
                    axis=1,
                )
        if VALUES:
            _select_store(out + rank, first + mine.to(gl.int32), i < count, CACHE)
            _select_store(
                values_out + pid * out_stride + rank,
                _select_load(row, mine.to(gl.int32), i < count, -float("inf"), CACHE),
                i < count,
                CACHE,
            )
        else:
            _select_store(out + rank, mine.to(gl.int32), i < count, CACHE)
    if VALUES:
        _select_store(
            values_out + pid * out_stride + i,
            gl.full([TOPK], -float("inf"), gl.float32, layout=LR),
            (i >= count) & (i < topk),
            CACHE,
        )
    _select_store(
        out + i,
        gl.full([TOPK], -1, gl.int32, layout=LR),
        (i >= count) & (i < topk),
        CACHE,
    )
    _select_store(row_lens + pid, count, None, CACHE)


def launch_gluon_dsv41_index_topk_select_gfx950(
    logits,
    candidates,
    live_widths,
    topk,
    row_out,
    row_lens,
    take=None,
    window=None,
    unit=1,
    ordered=False,
    gather=None,
):
    """Select CSA2 rows from scored logits, position-sorted.

    Args:
        logits: FP32 [Q, width] scores; -inf marks unscored rows.
        candidates: None, or int32/int64 [Q, blocks] block ids whose 8-row
            blocks map logits column c to logical row
            ``candidates[q, c // 8] * 8 + c % 8``.
        live_widths: None, or strided int32/int64 [Q] counts of leading columns
            that may be finite; row q's columns at or past ``live_widths[q]`` must be
            -inf and are not read. Full selection passes the visible lengths, so
            a page-table-capacity row costs its context, not its capacity.
        topk: Selection capacity in [1, 2048]; V4.1 uses 512.
        row_out: Int32 [Q, topk] destination. Row q receives the logical ids of
            its ``min(take, width)`` largest finite logits in ascending order,
            then -1 padding. Equal-score boundary ties keep the lowest columns.
        row_lens: Int32 [Q] destination for the number of ids written.
        take: None for ``topk``, or the number of ids to select, <= topk.
        window: None, or a PackedLogits window: only the rows starting in it
            are selected. A flat ``logits`` is then the window's buffer, with
            row q's columns at its packed start / ``unit``, at most
            ``window.width // unit`` of them.
        unit: Packed elements a column stands for (8 for block maxima).
        ordered: Whether each row's candidate blocks are in ascending order
            (the ids then need no sort).
        gather: None, or the kernel's GATHER operands (logits, row stride,
            visible, width, out, live): the picks are 8-row block ids of
            logits, and out / live receive their logits as the block path's
            gather writes them.

    Returns:
        None.
    """
    if logits.dim() == 1:
        queries, width = row_out.shape[0], window.width // unit
    else:
        queries, width = logits.shape
    if not queries:
        return
    # _select_top_digit_pass packs a row's key counts in 26-bit fields.
    if width >= 1 << 26:
        raise ValueError(f"select width must be below 2**26, got {width}")
    topk = int(topk)
    if not 1 <= topk <= 2048:
        raise ValueError(f"select topk must be in [1, 2048], got {topk}")
    take = topk if take is None else int(take)
    if not 0 <= take <= topk:
        raise ValueError(f"select take must be in [0, {topk}], got {take}")
    if (
        logits.stride(-1) != 1
        or row_out.stride(1) != 1
        or row_lens.stride(0) != 1
        or (candidates is not None and candidates.stride(1) != 1)
    ):
        raise ValueError("select requires unit inner strides")
    # The kernel writes row_out[q, :topk] and row_lens[q], and reads
    # candidates[q, col // 8] for every logits column.
    if row_out.shape[0] != queries or row_out.shape[1] < topk:
        raise ValueError(f"row_out must be [{queries}, >= {topk}]")
    if row_lens.shape != (queries,):
        raise ValueError(f"row_lens must be [{queries}]")
    if candidates is not None and (
        candidates.shape[0] != queries or candidates.shape[1] * 8 < width
    ):
        raise ValueError(f"candidates must be [{queries}, >= {-(-width // 8)}]")
    if live_widths is not None and (
        live_widths.shape != (queries,)
        or live_widths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"live_widths must be int32/int64 [{queries}]")
    chunks = (
        1
        if window is not None
        else select_parts_gfx950(queries, width, topk, logits.device)
    )
    if chunks == 1:
        _launch_select(
            logits, candidates, live_widths, row_out, row_lens, topk, take, None, 1, 0,
            width, window, unit, ordered, gather=gather,
        )  # fmt: skip
        return
    # Split: each part's top-take (part-local columns), then the top-take of
    # the parts' picks. A row's top-take is among its parts' (a part cuts
    # only keys below, or ties past, take keys of its own), and the parts'
    # picks in part order are in column order, so ties and order are kept.
    chunk_width = triton.cdiv(triton.cdiv(width, chunks), 256) * 256
    local = torch.empty(
        (queries * chunks, topk), dtype=torch.int32, device=logits.device
    )
    local_lens = torch.empty(queries * chunks, dtype=torch.int32, device=logits.device)
    if candidates is None:
        # The parts write their picks as row columns and their logits, a row's
        # parts adjacent: the merge's ids and candidates as they are.
        values = torch.empty(
            (queries * chunks, topk), dtype=torch.float32, device=logits.device
        )
        _launch_select(
            logits, None, live_widths, local, local_lens, topk, take, None, chunks,
            chunk_width, width, values=values,
        )  # fmt: skip
        _launch_select(
            values.view(queries, chunks * topk), None, None, row_out, row_lens,
            topk, min(take, width), local.view(queries, chunks * topk), 1, 0,
            chunks * topk, ordered=True, widest=chunks * topk, gather=gather,
        )  # fmt: skip
        return
    _launch_select(
        logits,
        None,
        live_widths,
        local,
        local_lens,
        topk,
        take,
        None,
        chunks,
        chunk_width,
        width,
    )
    picks = torch.empty(
        (queries, chunks * topk), dtype=torch.float32, device=logits.device
    )
    ids = torch.empty((queries, chunks * topk), dtype=torch.int32, device=logits.device)
    _select_gather_gfx950[(queries * chunks,)](
        logits,
        local,
        logits if candidates is None else candidates,
        logits if live_widths is None else live_widths,
        picks,
        ids,
        logits.stride(0),
        local.stride(0),
        0 if candidates is None else candidates.stride(0),
        0 if live_widths is None else live_widths.stride(0),
        width,
        topk,
        chunks,
        HAS_CANDIDATES=candidates is not None,
        HAS_LIMITS=live_widths is not None,
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    # With the candidates in ascending order, the ids ascend by column. The
    # merge's warps hold its parts' picks: as few as hold them.
    _launch_select(
        picks, None, None, row_out, row_lens, topk, min(take, width), ids, 1, 0,
        picks.shape[1], ordered=ordered, widest=picks.shape[1], gather=gather,
    )  # fmt: skip


def select_parts_gfx950(
    queries: int, width: int, topk: int, device: torch.device
) -> int:
    """Parts a row of the select splits into, for rows wider than one register
    select: as many as the CUs hold of each row's (two 8-warp parts a CU for at
    most 512 picks, else one 16-warp part), at most 16; one when fewer than 4
    fit. Below 6 parts of 8 warps, a row takes one more: each part is long
    then, and one more shortens the longest by more than it adds to the merge."""
    if width <= _REG_PER:
        return 1
    parts = min(16, (2 if topk <= 512 else 1) * _cu_count(device) // queries)
    # The merge costs about a select of the parts' picks: more than fewer
    # parts save on rows that are not long.
    if parts < 4:
        return 1
    if topk <= 512 and parts < 6:
        parts += 1
    return parts


def _launch_select(
    logits,
    candidates,
    live_widths,
    row_out,
    row_lens,
    topk,
    take,
    ids,
    chunks,
    chunk_width,
    width,
    window=None,
    unit=1,
    ordered=False,
    widest=None,
    values=None,
    gather=None,
):
    """ordered: candidate blocks, or with ids and no candidates the ids, are in
    ascending order. widest: the most columns of the launch's rows over every
    batch (default width), which sets its warps. values: a split's parts
    write row columns and their logits there (select_program's VALUES).
    gather: (logits, row stride, visible, width, out, live) for the kernel's
    GATHER (the picks are block ids of logits), or None."""
    queries = row_out.shape[0] // chunks
    widest = width if widest is None else widest
    # Rows start 16-byte aligned (the register select's vector loads rely on
    # it) and hold whole 4-column groups.
    vec = width % 4 == 0 and (logits.dim() == 1 or logits.stride(0) % 4 == 0)
    # Ids out of order are sorted in LDS.
    ids_ordered = ids is None or (candidates is None and ordered)
    if chunks > 1:
        # A split's parts (select_parts_gfx950): parts of at most NUM_WARPS *
        # 1024 columns use registers.
        warps = 8 if topk <= 512 else 16
        regs = vec
    elif vec and ids_ordered and widest <= _REG_PER and queries < 256:
        # Rows of at most 16 columns a lane use registers, with as few warps
        # as hold them. From 256 rows 16 warps a row are slower than two
        # 8-warp LDS selects a CU.
        warps = max(4, triton.next_power_of_2(triton.cdiv(widest, 1024)))
        regs = True
    else:
        # Candidate rows and many rows take 8 warps a row: fewer collected
        # slots to scan in LDS. Rows that turn out short use registers, except
        # block maxima of rows past the register width (in LDS they measured
        # faster).
        warps = 8 if queries >= 256 or candidates is not None else _SELECT_WARPS
        regs = vec and ids_ordered and queries < 256 and unit == 1
    gluon_dsv41_index_topk_select_gfx950[(queries * chunks,)](
        logits,
        logits if candidates is None else candidates,
        logits if live_widths is None else live_widths,
        row_out,
        row_lens,
        0 if logits.dim() == 1 else logits.stride(0),
        0 if candidates is None else candidates.stride(0),
        row_out.stride(0),
        0 if live_widths is None else live_widths.stride(0),
        width,
        topk,
        min(take, width),
        logits if ids is None else ids,
        0 if ids is None else ids.stride(0),
        # A split's parts follow each row's live width (select_parts_gfx950).
        0,
        chunks,
        logits if window is None else window.starts,
        0 if window is None else window.window,
        0 if window is None else window.window_elems,
        TOPK=max(512, triton.next_power_of_2(topk)),
        HAS_CANDIDATES=candidates is not None,
        HAS_LIMITS=live_widths is not None,
        HAS_IDS=ids is not None,
        SPLIT=chunks > 1,
        RADIX_BITS=_SELECT_RADIX_BITS,
        NUM_WARPS=warps,
        REGION=512,
        SEGMENT=_SELECT_SEGMENT,
        VEC=vec,
        WINDOWED=window is not None,
        PACKED=logits.dim() == 1,
        UNIT=unit,
        ORDERED=ordered,
        REGS=regs,
        values_out=logits if values is None else values,
        VALUES=values is not None,
        gather_logits=logits if gather is None else gather[0],
        gather_stride=0 if gather is None else gather[1],
        gather_visible=logits if gather is None else gather[2],
        gather_width=0 if gather is None else gather[3],
        gather_out=logits if gather is None else gather[4],
        gather_live=logits if gather is None else gather[5],
        GATHER=gather is not None,
        num_warps=warps,
        **({} if gather is None else _extern.extern_compile_options()),
    )


@gluon.jit(
    launch_metadata=_select_gather_launch_metadata,
    do_not_specialize=("width", "topk", "chunks"),
)
def _select_gather_gfx950(
    logits,
    local,
    candidates,
    row_limits,
    picks,
    ids,
    logits_stride,
    local_stride,
    cand_stride,
    row_limits_stride,
    width,
    topk,
    chunks,
    HAS_CANDIDATES: gl.constexpr,
    HAS_LIMITS: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """A part's picks (part-local columns, -1 past its count) as row ``q``'s
    candidates of the final select: their logits (-inf when unpicked) and
    their output ids (the logical row, through ``candidates`` when given)."""
    pid = gl.program_id(0).to(gl.int64)
    q = pid // chunks
    first, part, chunk = _split_part(pid, q, width, row_limits, row_limits_stride, chunks, HAS_LIMITS)  # fmt: skip
    L: gl.constexpr = gl.BlockedLayout([4], [64], [gl.num_warps()], [0])
    j = gl.arange(0, BLOCK, layout=L)
    m = j < topk
    c = gl.load(local + pid * local_stride + j, mask=m, other=-1)
    live = c >= 0
    col = first + c
    value = gl.load(logits + q * logits_stride + col, mask=live, other=-float("inf"))
    if HAS_CANDIDATES:
        block = gl.load(candidates + q * cand_stride + col // 8, mask=live, other=-1)
        logical = (block.to(gl.int64) * 8 + col % 8).to(gl.int32)
    else:
        logical = col.to(gl.int32)
    at = pid * topk + j
    gl.store(picks + at, gl.where(live, value, -float("inf")), mask=m)
    gl.store(ids + at, gl.where(live, logical, -1), mask=m)


@gluon.jit(
    do_not_specialize=(
        "out_stride", "n_cap", "visible_capacity", "window", "window_elems"
    )
)  # fmt: skip
def gluon_dsv41_index_block_max_gfx950(
    logits,
    visible,
    block_max,
    block_count,
    logits_stride,
    out_stride,
    n_cap,
    visible_capacity,
    row_starts,
    window,
    window_elems,
    BLOCKS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PACKED: gl.constexpr,
):
    """Maxima of a row's visible 8-row blocks; the newest finite one is +inf.

    With PACKED, logits and block_max are a PackedLogits window's flat buffers
    (block maxima at a row's start / 8), and rows starting outside the window
    are skipped.
    """
    q = gl.program_id(0).to(gl.int64)
    if PACKED:
        start = gl.load(row_starts + q) - window.to(gl.int64) * window_elems
        if (start >= 0) & (start < window_elems):
            _block_max_row(logits + start, visible, block_max + start // 8, block_count, q, n_cap, visible_capacity, BLOCKS, NUM_WARPS)  # fmt: skip
    else:
        _block_max_row(logits + q * logits_stride, visible, block_max + q * out_stride, block_count, q, n_cap, visible_capacity, BLOCKS, NUM_WARPS)  # fmt: skip


@gluon.jit
def _block_max_row(row, visible, out, block_count, q, n_cap, visible_capacity, BLOCKS: gl.constexpr, NUM_WARPS: gl.constexpr):  # fmt: skip
    LB: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [NUM_WARPS, 1], [1, 0])
    LO: gl.constexpr = gl.SliceLayout(1, LB)
    seen = gl.minimum(
        gl.maximum(gl.load(visible + q).to(gl.int64), 0), visible_capacity
    ).to(gl.int32)
    n = gl.minimum(n_cap, (seen + 7) // 8)
    latest = gl.where(seen > 0, (seen - 1) // 8, -1)
    if gl.program_id(1) == 0:
        gl.store(block_count + q, n)
    lane = gl.arange(0, 8, layout=gl.SliceLayout(0, LB))[None, :]
    for j0 in range(gl.program_id(1) * BLOCKS, n, gl.num_programs(1) * BLOCKS):
        block = j0 + gl.arange(0, BLOCKS, layout=LO)
        column = block[:, None] * 8 + lane
        # Whole blocks load as vectors; columns past the visible rows are -inf.
        x = gl.load(row + column, mask=block[:, None] < n, other=-float("inf"))
        x = gl.max(gl.where(column < seen, x, -float("inf")), axis=1)
        x = gl.where((block == latest) & (x > -float("inf")), float("inf"), x)
        gl.store(out + block, x, mask=block < n)


def new_block_maxima(logits, visible, packed=None):
    """Uninitialized (maxima, counts) buffers for the block maxima of logits
    (a PackedLogits window's flat buffer with packed)."""
    if packed is None:
        maxima = torch.empty(
            (logits.shape[0], logits.shape[1] // 8),
            dtype=torch.float32,
            device=logits.device,
        )
    else:
        # A row's block maxima start at its packed start / 8 (a multiple of 8).
        maxima = torch.empty(
            logits.numel() // 8, dtype=torch.float32, device=logits.device
        )
    counts = torch.empty(visible.shape[0], dtype=torch.int32, device=logits.device)
    return maxima, counts


def launch_gluon_dsv41_index_block_select_gfx950(
    logits,
    visible,
    candidate_topk,
    block_out,
    block_lens,
    visible_capacity,
    packed=None,
    block_max=None,
    gather=None,
):
    """Select each query's best 8-row blocks, position-sorted.

    Has the ``index_block_select`` contract: block scores are 8-row block
    maxima of the logits below ``visible[q]`` (clamped to
    ``visible_capacity``), the block holding row ``visible[q] - 1`` is forced
    in when it has a finite score, row q receives its
    ``min(candidate_topk, width // 8)`` best block ids in ascending order and
    then -1, and equal-score boundary ties keep the lowest blocks.

    With ``packed`` (a PackedLogits window), ``logits`` is the window's flat
    buffer and only the rows starting in the window are selected. ``block_max``
    (maxima, counts), as dsv41_index_logits_gfx950 wrote them for these logits,
    skips computing them. ``gather`` (out, live) also fills out [Q, blocks * 8]
    with each picked block's 8 logits (-inf for padding and past the row's
    visible count) and live with 8 per pick, as the block path's gather,
    unless the select splits its rows (one program a row would then gather a
    row's blocks alone) or, outside packed windows, selects more than 64 rows
    (the gather kernel is then faster): returns whether it did.
    """
    if packed is None:
        queries, width = logits.shape
    else:
        queries, width = visible.shape[0], packed.width
    if not queries:
        return gather is not None
    k = min(int(candidate_topk), width // 8)
    if k < 1:
        block_out.fill_(-1)
        block_lens.zero_()
        if gather is not None:
            gather[0].fill_(-float("inf"))
            gather[1].zero_()
        return gather is not None
    if logits.stride(-1) != 1 or block_out.stride(1) != 1:
        raise ValueError("block select requires unit inner strides")
    if queries > 1 and visible.stride(0) != 1:
        raise ValueError("block select requires contiguous visible row counts")
    # Outside packed windows the gather kernel serves a split block select
    # (there one program a row would gather a row's blocks alone) and more than
    # 64 rows (its programs gather them faster than the select's).
    if (
        gather is not None
        and packed is None
        and (
            queries > 64
            or select_parts_gfx950(
                queries, width // 8, block_out.shape[1], logits.device
            )
            > 1
        )
    ):
        gather = None
    gathered = gather is not None
    if gather is not None:
        gather = (
            logits, logits.stride(0) if packed is None else 0, visible, width,
            gather[0], gather[1],
        )  # fmt: skip
    if block_max is None:
        block_max = new_block_maxima(logits, visible, packed)
        _launch_block_max(logits, visible, *block_max, visible_capacity, packed)
    launch_gluon_dsv41_index_topk_select_gfx950(
        block_max[0], None, block_max[1], block_out.shape[1], block_out, block_lens,
        take=k, window=packed, unit=8, gather=gather,
    )  # fmt: skip
    return gathered


def _launch_block_max(logits, visible, block_max, block_count, visible_capacity, packed):  # fmt: skip
    queries = visible.shape[0]
    blocks = (logits.shape[1] if packed is None else packed.width) // 8
    per_cta = 256
    grid = (queries, min(triton.cdiv(blocks, per_cta), max(1, 4096 // queries)))
    if packed is not None and packed.window:
        # Later windows rarely hold rows: one program a row costs less.
        grid = (queries, 1)
    gluon_dsv41_index_block_max_gfx950[grid](
        logits,
        visible,
        block_max,
        block_count,
        logits.stride(0) if packed is None else 0,
        block_max.stride(0) if packed is None else 0,
        blocks,
        int(visible_capacity),
        logits if packed is None else packed.starts,
        0 if packed is None else packed.window,
        0 if packed is None else packed.window_elems,
        BLOCKS=per_cta,
        NUM_WARPS=4,
        PACKED=packed is not None,
        num_warps=4,
    )
