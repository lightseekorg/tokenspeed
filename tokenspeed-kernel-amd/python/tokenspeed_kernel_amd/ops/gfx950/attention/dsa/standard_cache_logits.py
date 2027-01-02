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

"""GFX950 DSA logits kernels for TokenSpeed's standard cache.

The scheduling and FP8 matrix structure follow the corresponding AITER scorer
design. This implementation directly supports TokenSpeed's standard page-64
block-split cache, resolves prefill workspace indirection in the key loader,
adds native BF16 matrix computation, and evaluates 64 heads as two 32-head
reductions over one resident key tile.

The ``*_bf16_*`` scorers read an unquantized bf16 ``[slots, head_dim]`` plane
instead. They score a block of query rows per program so every gathered key
tile is shared by the block's rows (see ``_multi_row_index_k_scores_body``);
the ``*_fp8_rows_*`` scorers do the same over the standard fp8_scaled pages.
"""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.launch_cache import cached_launch

__all__ = [
    "gluon_kpool_prefill_topk_fp8_gfx950",
    "gluon_kpool_prefill_topk_fp8_plan_gfx950",
    "gluon_dsa_decode_topk_bf16_gfx950",
    "gluon_dsa_decode_topk_fp8_rows_gfx950",
    "gluon_dsa_decode_topk_standard_gfx950",
    "gluon_dsa_prefill_topk_bf16_gfx950",
    "gluon_dsa_prefill_topk_fp8_rows_gfx950",
    "gluon_dsa_prefill_topk_standard_gfx950",
]


@gluon.jit
def _relu_f32(value):
    return gl.maximum(value, 0.0, propagate_nan=tl.PropagateNan.ALL)


@gluon.constexpr_function
def _make_key_blocked_layout(
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    vector_width: gl.constexpr = 16
    head_threads: gl.constexpr = HEAD_DIM // vector_width
    return gl.BlockedLayout(
        size_per_thread=[vector_width, 1],
        threads_per_warp=[head_threads, 64 // head_threads],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )


@gluon.constexpr_function
def _make_key_shared_layout():
    return gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0, 1])


@gluon.constexpr_function
def _make_mfma_layout(
    NUM_WARPS: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    if Q_IS_FP8:
        mfma_layout = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[32, 32, 64],
            transposed=False,
            warps_per_cta=[1, NUM_WARPS],
        )
    else:
        mfma_layout = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[32, 32, 16],
            transposed=False,
            warps_per_cta=[1, NUM_WARPS],
        )
    return mfma_layout


@gluon.constexpr_function
def _make_dot_layout(
    NUM_WARPS: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
    operand_index: gl.constexpr,
):
    mfma_layout = _make_mfma_layout(NUM_WARPS, Q_IS_FP8)
    k_width: gl.constexpr = 16 if Q_IS_FP8 else 8
    return gl.DotOperandLayout(
        operand_index=operand_index,
        parent=mfma_layout,
        k_width=k_width,
    )


@gluon.constexpr_function
def _key_scale_layout(dot_b_layout, block_n, head_dim):
    """The ``mfma_scaled`` layout of a key tile's ``[block_n, head_dim / 32]``
    UE8M0 scales."""
    return gl.amd.cdna4.get_mfma_scale_layout(dot_b_layout, [block_n, head_dim // 32])


@gluon.jit
def _candidate_slots(
    positions,
    valid,
    kv_workspace_slots,
    block_table,
    request_id,
    block_table_stride,
    PAGE_SIZE: gl.constexpr,
    IS_PREFILL: gl.constexpr,
):
    if IS_PREFILL:
        return gl.amd.cdna4.buffer_load(
            ptr=kv_workspace_slots,
            offsets=positions.to(gl.int32),
            mask=valid,
            other=0,
        ).to(gl.int64)
    page_indices = positions // PAGE_SIZE
    pages = gl.amd.cdna4.buffer_load(
        ptr=block_table,
        offsets=(request_id * block_table_stride + page_indices).to(gl.int32),
        mask=valid,
        other=0,
    ).to(gl.int64)
    return pages * PAGE_SIZE + positions % PAGE_SIZE


@gluon.jit
def _load_key_tile_to_shared(
    index_k_fp8,
    key_shared,
    buffer_id,
    candidate_start,
    candidate_end,
    kv_workspace_slots,
    block_table,
    request_id,
    block_table_stride,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    IS_PREFILL: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
):
    blocked: gl.constexpr = _make_key_blocked_layout(HEAD_DIM, NUM_WARPS)
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, blocked))[:, None]
    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))[None, :]
    positions = candidate_start + columns
    valid = positions < candidate_end
    slots = _candidate_slots(
        positions,
        valid,
        kv_workspace_slots,
        block_table,
        request_id,
        block_table_stride,
        PAGE_SIZE,
        IS_PREFILL,
    )
    pages = slots // PAGE_SIZE
    page_rows = slots - pages * PAGE_SIZE
    byte_offsets = pages * PAGE_STRIDE_BYTES + page_rows * HEAD_DIM + dims
    if USE_BUFFER_LOAD:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            key_shared.index(buffer_id),
            index_k_fp8,
            byte_offsets.to(gl.int32),
            mask=valid,
        )
    else:
        gl.amd.cdna4.async_copy.global_load_to_shared(
            key_shared.index(buffer_id),
            index_k_fp8 + byte_offsets,
            mask=valid,
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _load_key_scales(
    index_k_scale,
    candidate_start,
    candidate_end,
    kv_workspace_slots,
    block_table,
    request_id,
    block_table_stride,
    output_layout: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_PREFILL: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
):
    columns = gl.arange(0, BLOCK_N, layout=output_layout)
    positions = candidate_start + columns
    valid = positions < candidate_end
    slots = _candidate_slots(
        positions,
        valid,
        kv_workspace_slots,
        block_table,
        request_id,
        block_table_stride,
        PAGE_SIZE,
        IS_PREFILL,
    )
    pages = slots // PAGE_SIZE
    page_rows = slots - pages * PAGE_SIZE
    scale_offsets = (
        pages * (PAGE_STRIDE_BYTES // 4) + (PAGE_SIZE * HEAD_DIM) // 4 + page_rows
    )
    if USE_BUFFER_LOAD:
        scales = gl.amd.cdna4.buffer_load(
            ptr=index_k_scale,
            offsets=scale_offsets.to(gl.int32),
            mask=valid,
            other=0.0,
        ).to(gl.float32)
    else:
        scales = gl.load(
            index_k_scale + scale_offsets,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
    return scales, valid


@gluon.jit
def _load_query_tile(
    q,
    weights,
    q_scales,
    row_id,
    head_offset: gl.constexpr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    layout_q: gl.constexpr,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    heads = gl.arange(0, 32, layout=gl.SliceLayout(1, layout_q))[:, None]
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, layout_q))[None, :]
    q_values = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            row_id * stride_q_row
            + (head_offset + heads) * stride_q_head
            + dims * stride_q_dim
        ).to(gl.int32),
        cache=".cg",
    )
    weight_heads = gl.arange(0, 32, layout=gl.SliceLayout(1, mfma_layout))
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights,
        offsets=(
            row_id * stride_w_row + (head_offset + weight_heads) * stride_w_head
        ).to(gl.int32),
        cache=".cg",
    ).to(gl.float32)
    if Q_IS_FP8:
        query_scales = gl.amd.cdna4.buffer_load(
            ptr=q_scales,
            offsets=(
                row_id * stride_qs_row + (head_offset + weight_heads) * stride_qs_head
            ).to(gl.int32),
            cache=".cg",
        ).to(gl.float32)
        head_weights *= query_scales
    return gl.convert_layout(q_values, dot_a_layout), head_weights


@gluon.jit
def _score_head_tile(
    query,
    key,
    head_weights,
    mfma_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    accumulator = gl.zeros([32, BLOCK_N], dtype=gl.float32, layout=mfma_layout)
    if Q_IS_FP8:
        head_scores = gl.amd.cdna4.mfma_scaled(
            a=query,
            a_scale=None,
            a_format="e4m3",
            b=key,
            b_scale=None,
            b_format="e4m3",
            acc=accumulator,
        )
    else:
        head_scores = gl.amd.cdna4.mfma(query, key, accumulator)
    head_scores = _relu_f32(head_scores)
    return gl.sum(head_scores * head_weights[:, None], axis=0)


@gluon.jit
def _fold_weighted_heads_in_logical_order(
    head_scores,
    head_weights,
    mfma_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    contributions = head_scores * head_weights[:, None]
    output_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    gather_indices = gl.zeros(
        [BLOCK_N],
        dtype=gl.int32,
        layout=output_layout,
    )[None, :]
    scores = gl.zeros([BLOCK_N], dtype=gl.float32, layout=output_layout)
    for head in gl.static_range(0, 32):
        contribution = gl.gather(contributions, gather_indices + head, axis=0)
        contribution = gl.convert_layout(
            gl.reshape(contribution, [BLOCK_N]),
            output_layout,
        )
        scores += contribution
    return scores


@gluon.jit
def _score_head_tile_ordered_head_fold(
    query,
    key,
    head_weights,
    mfma_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    accumulator = gl.zeros([32, BLOCK_N], dtype=gl.float32, layout=mfma_layout)
    if Q_IS_FP8:
        head_scores = gl.amd.cdna4.mfma_scaled(
            a=query,
            a_scale=None,
            a_format="e4m3",
            b=key,
            b_scale=None,
            b_format="e4m3",
            acc=accumulator,
        )
    else:
        head_scores = gl.amd.cdna4.mfma(query, key, accumulator)
    head_scores = _relu_f32(head_scores)
    return _fold_weighted_heads_in_logical_order(
        head_scores,
        head_weights,
        mfma_layout,
        BLOCK_N,
    )


@gluon.jit
def _score_key_tile(
    query_0,
    weight_0,
    query_1,
    weight_1,
    raw_key,
    key_scales,
    model_scale,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    # Change layout while the key is still FP8: it moves half the bytes through
    # LDS and keeps fewer registers live than converting BF16.
    key = gl.convert_layout(raw_key, dot_b_layout)
    if not Q_IS_FP8:
        key = key.to(gl.bfloat16)
    scores = _score_head_tile(
        query_0,
        key,
        weight_0,
        mfma_layout,
        BLOCK_N,
        Q_IS_FP8,
    )
    if NUM_HEADS == 64:
        scores += _score_head_tile(
            query_1,
            key,
            weight_1,
            mfma_layout,
            BLOCK_N,
            Q_IS_FP8,
        )
    return scores * key_scales * model_scale


@gluon.jit
def _score_key_tile_ordered_head_fold(
    query_0,
    weight_0,
    query_1,
    weight_1,
    raw_key,
    key_scales,
    model_scale,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
):
    # Change layout while the key is still FP8: it moves half the bytes through
    # LDS and keeps fewer registers live than converting BF16.
    key = gl.convert_layout(raw_key, dot_b_layout)
    if not Q_IS_FP8:
        key = key.to(gl.bfloat16)
    scores = _score_head_tile_ordered_head_fold(
        query_0,
        key,
        weight_0,
        mfma_layout,
        BLOCK_N,
        Q_IS_FP8,
    )
    if NUM_HEADS == 64:
        scores += _score_head_tile_ordered_head_fold(
            query_1,
            key,
            weight_1,
            mfma_layout,
            BLOCK_N,
            Q_IS_FP8,
        )
    return scores * key_scales * model_scale


@gluon.jit
def _standard_cache_logits_body(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    seq_lens,
    req_ids,
    block_table,
    logits,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_qs_row,
    stride_qs_head,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_candidates,
    q_len_per_req,
    pool_offset,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    POOL_SIZE: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
    IS_PREFILL: gl.constexpr,
    IS_KPOOL: gl.constexpr,
    ORDERED_HEAD_FOLD: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    row_id = gl.program_id(0)
    split_id = gl.program_id(1)
    if IS_KPOOL:
        if IS_PREFILL:
            request_id = 0
            workspace_start = gl.maximum(gl.load(row_starts + row_id), 0)
            workspace_end = gl.minimum(gl.load(row_ends + row_id), max_candidates)
            output_base = workspace_start + pool_offset
            candidate_start = gl.minimum(output_base, workspace_end)
            candidate_end = gl.minimum(output_base + CHUNK_N, workspace_end)
        else:
            request_id = gl.load(req_ids + row_id).to(gl.int32)
            num_pools = (
                gl.maximum(gl.load(seq_lens + row_id).to(gl.int32), 0) // POOL_SIZE
            )
            output_base = pool_offset
            candidate_start = pool_offset
            candidate_end = gl.minimum(num_pools, pool_offset + CHUNK_N)
            candidate_end = gl.minimum(candidate_end, max_candidates)
    elif IS_PREFILL:
        request_id = row_id
        output_base = 0
        candidate_start = gl.maximum(gl.load(row_starts + row_id), 0)
        candidate_end = gl.minimum(gl.load(row_ends + row_id), max_candidates)
    else:
        request_id = row_id // q_len_per_req
        output_base = 0
        q_offset = row_id - request_id * q_len_per_req
        candidate_start = split_id * CHUNK_N
        candidate_end = gl.load(seq_lens + request_id).to(gl.int32)
        if q_len_per_req != 1:
            candidate_end = candidate_end - (q_len_per_req - 1) + q_offset
        candidate_end = gl.minimum(candidate_end, candidate_start + CHUNK_N)
        candidate_end = gl.minimum(candidate_end, max_candidates)
    candidate_start = gl.minimum(candidate_start, candidate_end)

    blocked: gl.constexpr = _make_key_blocked_layout(HEAD_DIM, NUM_WARPS)
    shared_layout: gl.constexpr = _make_key_shared_layout()
    mfma_layout: gl.constexpr = _make_mfma_layout(NUM_WARPS, Q_IS_FP8)
    dot_a_layout: gl.constexpr = _make_dot_layout(NUM_WARPS, Q_IS_FP8, 0)
    dot_b_layout: gl.constexpr = _make_dot_layout(NUM_WARPS, Q_IS_FP8, 1)
    key_shared = gl.allocate_shared_memory(
        index_k_fp8.type.element_ty,
        [2, HEAD_DIM, BLOCK_N],
        layout=shared_layout,
    )
    q_groups: gl.constexpr = HEAD_DIM // 16
    layout_q: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16],
        threads_per_warp=[64 // q_groups, q_groups],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    query_0, weight_0 = _load_query_tile(
        q,
        weights,
        q_scales,
        row_id,
        0,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        layout_q,
        mfma_layout,
        dot_a_layout,
        HEAD_DIM,
        Q_IS_FP8,
    )
    if NUM_HEADS == 64:
        query_1, weight_1 = _load_query_tile(
            q,
            weights,
            q_scales,
            row_id,
            32,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            layout_q,
            mfma_layout,
            dot_a_layout,
            HEAD_DIM,
            Q_IS_FP8,
        )
    else:
        query_1 = query_0
        weight_1 = weight_0

    tile_count = tl.cdiv(candidate_end - candidate_start, BLOCK_N)
    _load_key_tile_to_shared(
        index_k_fp8,
        key_shared,
        0,
        candidate_start,
        candidate_end,
        kv_workspace_slots,
        block_table,
        request_id,
        block_table_stride,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
        BLOCK_N,
        NUM_WARPS,
        IS_PREFILL,
        USE_BUFFER_LOAD,
    )
    _load_key_tile_to_shared(
        index_k_fp8,
        key_shared,
        1,
        candidate_start + BLOCK_N,
        candidate_end,
        kv_workspace_slots,
        block_table,
        request_id,
        block_table_stride,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
        BLOCK_N,
        NUM_WARPS,
        IS_PREFILL,
        USE_BUFFER_LOAD,
    )

    output_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    output_columns = gl.arange(0, BLOCK_N, layout=output_layout)
    current_buffer: gl.int32 = 0
    for tile_id in tl.range(0, tile_count):
        tile_start = candidate_start + tile_id * BLOCK_N
        key_scales, valid = _load_key_scales(
            index_k_scale,
            tile_start,
            candidate_end,
            kv_workspace_slots,
            block_table,
            request_id,
            block_table_stride,
            output_layout,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
            BLOCK_N,
            IS_PREFILL,
            USE_BUFFER_LOAD,
        )
        if tile_id + 1 < tile_count:
            gl.amd.cdna4.async_copy.wait_group(1)
        else:
            # The final tile must be complete before it is read. This also
            # drains the speculative masked preload for a one-tile span.
            gl.amd.cdna4.async_copy.wait_group(0)
        raw_key = key_shared.index(current_buffer).load(layout=blocked)
        if tile_id + 2 < tile_count:
            _load_key_tile_to_shared(
                index_k_fp8,
                key_shared,
                current_buffer,
                tile_start + 2 * BLOCK_N,
                candidate_end,
                kv_workspace_slots,
                block_table,
                request_id,
                block_table_stride,
                PAGE_SIZE,
                PAGE_STRIDE_BYTES,
                HEAD_DIM,
                BLOCK_N,
                NUM_WARPS,
                IS_PREFILL,
                USE_BUFFER_LOAD,
            )
        if ORDERED_HEAD_FOLD:
            scores = _score_key_tile_ordered_head_fold(
                query_0,
                weight_0,
                query_1,
                weight_1,
                raw_key,
                key_scales,
                model_scale,
                mfma_layout,
                dot_b_layout,
                NUM_HEADS,
                BLOCK_N,
                Q_IS_FP8,
            )
        else:
            scores = _score_key_tile(
                query_0,
                weight_0,
                query_1,
                weight_1,
                raw_key,
                key_scales,
                model_scale,
                mfma_layout,
                dot_b_layout,
                NUM_HEADS,
                BLOCK_N,
                Q_IS_FP8,
            )
        output_column = tile_start - output_base if IS_KPOOL else tile_start
        output_offsets = (
            row_id.to(gl.int64) * logits_stride
            + output_column.to(gl.int64)
            + output_columns.to(gl.int64)
        )
        if USE_BUFFER_STORE:
            gl.amd.cdna4.buffer_store(
                scores,
                ptr=logits,
                offsets=output_offsets.to(gl.int32),
                mask=valid,
            )
        else:
            gl.store(logits + output_offsets, scores, mask=valid)
        current_buffer = 1 - current_buffer
    # Empty spans still issued two fully masked speculative preloads.
    gl.amd.cdna4.async_copy.wait_group(0)


# The logits width follows the prefix; a row tile passes slices of the row
# bounds at any row offset, and the slots may start anywhere in a history buffer.
@gluon.jit(
    do_not_specialize=("logits_stride", "workspace_rows"),
    do_not_specialize_on_alignment=(
        "kv_workspace_slots",
        "row_starts",
        "row_ends",
        "block_table",
    ),
)
def gluon_dsa_prefill_topk_standard_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    block_table,
    logits,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_qs_row,
    stride_qs_head,
    stride_w_row,
    stride_w_head,
    logits_stride,
    model_scale,
    workspace_rows,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    _standard_cache_logits_body(
        q,
        q_scales,
        index_k_fp8,
        index_k_scale,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        row_ends,
        row_ends,
        block_table,
        logits,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_qs_row,
        stride_qs_head,
        stride_w_row,
        stride_w_head,
        0,
        logits_stride,
        model_scale,
        workspace_rows,
        1,
        0,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        1,
        NUM_HEADS,
        HEAD_DIM,
        BLOCK_N,
        BLOCK_N,
        NUM_WARPS,
        Q_IS_FP8,
        True,
        False,
        False,
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
    )


@gluon.jit
def gluon_kpool_prefill_topk_fp8_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    causal_lens,
    req_ids,
    block_table,
    logits,
    row_ends,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_qs_row,
    stride_qs_head,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_candidates,
    pool_offset,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    POOL_SIZE: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WINDOW_COLS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    ORDERED_HEAD_FOLD: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    row_id = gl.program_id(0)
    num_pools = gl.maximum(gl.load(causal_lens + row_id).to(gl.int32), 0) // POOL_SIZE
    window_end = gl.minimum(num_pools, pool_offset + WINDOW_COLS)
    window_end = gl.minimum(window_end, max_candidates)
    local_end = gl.maximum(window_end - pool_offset, 0)
    gl.store(row_ends + row_id, local_end)

    _standard_cache_logits_body(
        q,
        q_scales,
        index_k_fp8,
        index_k_scale,
        weights,
        block_table,
        causal_lens,
        row_ends,
        causal_lens,
        req_ids,
        block_table,
        logits,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_qs_row,
        stride_qs_head,
        stride_w_row,
        stride_w_head,
        block_table_stride,
        logits_stride,
        model_scale,
        max_candidates,
        1,
        pool_offset,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        POOL_SIZE,
        NUM_HEADS,
        HEAD_DIM,
        BLOCK_N,
        WINDOW_COLS,
        NUM_WARPS,
        False,
        False,
        True,
        ORDERED_HEAD_FOLD,
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
    )


@gluon.constexpr_function
def _request_lanes_layout(batch_pad, num_warps):
    # One request per lane (more per lane past 64), every warp a copy.
    return gl.BlockedLayout([max(1, batch_pad // 64)], [64], [num_warps], [0])


@gluon.jit
def _shared_page_id(ids_shared, index, NUM_WARPS: gl.constexpr):
    # Every lane reads the same LDS word; the max makes it a uniform scalar.
    read_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    indices = gl.full([1], 0, gl.int32, layout=read_layout) + index
    return gl.max(ids_shared.gather(indices, axis=0), 0)


@gluon.jit
def _copy_decode_page(
    index_k_fp8,
    index_k_scale,
    key_shared,
    scale_shared,
    stage,
    page,
    valid,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Copy one page's FP8 key rows and their FP32 scales into LDS ``stage``
    as one async copy group; ``valid`` False issues an empty group."""
    # A lane copies 16 contiguous bytes of a key row; a page's rows are contiguous.
    key_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[16, 1],
        threads_per_warp=[HEAD_DIM // 16, 64 // (HEAD_DIM // 16)],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, key_layout))[:, None]
    rows = gl.arange(0, PAGE_SIZE, layout=gl.SliceLayout(0, key_layout))[None, :]
    key_offsets = rows * HEAD_DIM + dims
    scale_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    scale_offsets = gl.arange(0, PAGE_SIZE, layout=scale_layout)
    # The page base is a 64-bit scalar, so in-page offsets stay small for any plane.
    page_keys = index_k_fp8 + page.to(gl.int64) * PAGE_STRIDE_BYTES
    page_scales = index_k_scale + (
        page.to(gl.int64) * (PAGE_STRIDE_BYTES // 4) + (PAGE_SIZE * HEAD_DIM) // 4
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        key_shared.index(stage),
        page_keys,
        key_offsets,
        mask=(key_offsets >= 0) & valid,
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        scale_shared.index(stage),
        page_scales,
        scale_offsets,
        mask=(scale_offsets >= 0) & valid,
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _score_decode_request_pages(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    block_table,
    logits,
    key_shared,
    scale_shared,
    ids_shared,
    request,
    page_begin,
    page_end,
    seq_len,
    q_len_per_req,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_qs_row,
    stride_qs_head,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_candidates,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    RUN_PAGES: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score pages ``[page_begin, page_end)`` of ``request`` for all its rows:
    each page is copied once into LDS and serves every row of the request."""
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    Q_FORMAT: gl.constexpr = "fp8_e4m3" if Q_IS_FP8 else "bf16"
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64] if Q_IS_FP8 else [32, 32, 16],
        transposed=False,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    k_width: gl.constexpr = 16 if Q_IS_FP8 else 8
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=k_width
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=k_width
    )
    # The head sum's layout: scores store straight from it.
    sum_layout: gl.constexpr = gl.sum(
        gl.reshape(
            gl.zeros([ROWS * 32, PAGE_SIZE], gl.float32, layout=mfma_layout),
            [ROWS, 32, PAGE_SIZE],
        ),
        axis=1,
    ).type.layout
    local_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, sum_layout))
    columns = gl.arange(0, PAGE_SIZE, layout=gl.SliceLayout(0, sum_layout))
    # Row j of a request sees its first seq_len - (q_len - 1) + j keys.
    ends = gl.minimum(
        gl.maximum(seq_len - (q_len_per_req - 1) + local_rows, 0), max_candidates
    )
    ends = gl.where(local_rows < q_len_per_req, ends, 0)
    row_offsets = (request * q_len_per_req + local_rows).to(gl.int64) * logits_stride

    pages = block_table + request.to(gl.int64) * block_table_stride
    # Page ids reach the copies through LDS: a VMEM page-id load would share the
    # in-order vmcnt with the key copies and drain the pipeline on every wait.
    id_layout: gl.constexpr = gl.BlockedLayout(
        [RUN_PAGES // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    id_offsets = gl.arange(0, RUN_PAGES, layout=id_layout)
    for chunk_begin in range(page_begin, page_end, RUN_PAGES):
        chunk_end = gl.minimum(chunk_begin + RUN_PAGES, page_end)
        ids_shared.store(
            gl.load(
                pages + chunk_begin + id_offsets,
                mask=chunk_begin + id_offsets < chunk_end,
                other=0,
            )
        )
        count = chunk_end - chunk_begin
        for prologue in gl.static_range(NUM_STAGES - 1):
            _copy_decode_page(
                index_k_fp8,
                index_k_scale,
                key_shared,
                scale_shared,
                prologue,
                _shared_page_id(ids_shared, gl.minimum(prologue, count - 1), NUM_WARPS),
                prologue < count,
                PAGE_SIZE,
                PAGE_STRIDE_BYTES,
                HEAD_DIM,
                NUM_WARPS,
            )
        # The query loads behind the first copies, off the page-id -> key chain.
        m_local = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, mfma_layout)) // 32
        m_rows = request * q_len_per_req + m_local
        m_valid = m_local < q_len_per_req
        query_0, weight_0 = _load_query_group(
            q,
            weights,
            q_scales,
            m_rows,
            m_valid,
            0,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            mfma_layout,
            dot_a_layout,
            ROWS,
            HEAD_DIM,
            NUM_WARPS,
            Q_FORMAT,
        )
        if NUM_HEADS == 64:
            query_1, weight_1 = _load_query_group(
                q,
                weights,
                q_scales,
                m_rows,
                m_valid,
                32,
                stride_q_row,
                stride_q_head,
                stride_q_dim,
                stride_w_row,
                stride_w_head,
                stride_qs_row,
                stride_qs_head,
                mfma_layout,
                dot_a_layout,
                ROWS,
                HEAD_DIM,
                NUM_WARPS,
                Q_FORMAT,
            )
        else:
            query_1 = query_0
            weight_1 = weight_0
        for step in range(0, count):
            stage = step % NUM_STAGES
            # One copy group per iteration, empty or not, keeps NUM_STAGES - 2 in flight.
            gl.amd.cdna4.async_copy.wait_group(NUM_STAGES - 2)
            key = key_shared.index(stage).load(layout=dot_b_layout)
            key_scales = scale_shared.index(stage).load(
                layout=gl.SliceLayout(0, sum_layout)
            )
            ahead = step + NUM_STAGES - 1
            _copy_decode_page(
                index_k_fp8,
                index_k_scale,
                key_shared,
                scale_shared,
                ahead % NUM_STAGES,
                _shared_page_id(ids_shared, gl.minimum(ahead, count - 1), NUM_WARPS),
                ahead < count,
                PAGE_SIZE,
                PAGE_STRIDE_BYTES,
                HEAD_DIM,
                NUM_WARPS,
            )
            if not Q_IS_FP8:
                key = key.to(gl.bfloat16)
            scores = _score_rows_key_tile(
                query_0, weight_0, key, mfma_layout, ROWS, PAGE_SIZE, Q_FORMAT
            )
            if NUM_HEADS == 64:
                scores += _score_rows_key_tile(
                    query_1, weight_1, key, mfma_layout, ROWS, PAGE_SIZE, Q_FORMAT
                )
            # Positive key scales apply after the head sum.
            scores = scores * model_scale * key_scales[None, :]
            positions = (chunk_begin + step) * PAGE_SIZE + columns
            output_offsets = row_offsets[:, None] + positions[None, :].to(gl.int64)
            valid = positions[None, :] < ends[:, None]
            if USE_BUFFER_STORE:
                gl.amd.cdna4.buffer_store(
                    scores, ptr=logits, offsets=output_offsets.to(gl.int32), mask=valid
                )
            else:
                gl.store(logits + output_offsets, scores, mask=valid)
        # Drain the empty groups issued past the chunk.
        gl.amd.cdna4.async_copy.wait_group(0)


def _standard_decode_launch_metadata(grid, kernel, args):
    seq_lens = args["seq_lens"]
    heads = args["NUM_HEADS"]
    head_dim = args["HEAD_DIM"]
    q_len = args["q_len_per_req"]
    page_size = args["PAGE_SIZE"]
    if torch.cuda.is_current_stream_capturing():
        # Upper bound: every request fills the table.
        keys = seq_lens.numel() * args["max_candidates"]
    else:
        lengths = seq_lens.clamp(0, args["max_candidates"]).to(torch.int64)
        keys = int(((lengths + page_size - 1) // page_size).sum()) * page_size
    q_bytes = 1 if args["Q_IS_FP8"] else 2
    return {
        "name": kernel.name,
        ("flops8" if args["Q_IS_FP8"] else "flops16"): 2
        * q_len
        * keys
        * heads
        * head_dim,
        # Index keys with their scales, the logits, and every program's queries.
        "bytes": keys * (head_dim + 4)
        + q_len * keys * 4
        + grid[0] * q_len * heads * head_dim * q_bytes,
    }


@gluon.jit(
    launch_metadata=_standard_decode_launch_metadata,
    do_not_specialize=(
        "num_requests",
        "block_table_stride",
        "logits_stride",
        "max_candidates",
        "q_len_per_req",
    ),
    do_not_specialize_on_alignment=("seq_lens", "block_table"),
)
def gluon_dsa_decode_topk_standard_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    seq_lens,
    block_table,
    logits,
    num_requests,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_qs_row,
    stride_qs_head,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_candidates,
    q_len_per_req,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    RUN_PAGES: gl.constexpr,
    BATCH_PAD: gl.constexpr,
    Q_IS_FP8: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Decode scorer over the standard fp8_scaled paged plane.

    Launch on a 1-D grid sized to the GPU, ``ROWS >= q_len_per_req`` and
    ``BATCH_PAD >= num_requests`` (a power of two, at least 64). The batch's
    pages, request after request, split into one equal run per program, so a
    long request takes more programs rather than longer ones and the grid
    never follows the block table's width. A program scores its run's pages
    for every row of their request: each page (``PAGE_SIZE`` FP8 key rows,
    then their FP32 scales, ``PAGE_STRIDE_BYTES`` apart) is copied into LDS
    once and multiplied against all the rows' heads. Row ``j`` of request
    ``r`` writes ``logits[r * q_len_per_req + j, s]`` for its first
    ``seq_lens[r] - (q_len_per_req - 1) + j`` positions ``s`` only.

    ``Q_IS_FP8`` takes E4M3 ``q`` with FP32 ``q_scales[row, head]`` on the
    FP8 MFMA; otherwise ``q`` is BF16 and keys widen to BF16.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(BATCH_PAD % 64 == 0, "requests fill whole lanes")
    request_layout: gl.constexpr = _request_lanes_layout(BATCH_PAD, NUM_WARPS)
    requests = gl.arange(0, BATCH_PAD, layout=request_layout)
    request_lens = gl.load(
        seq_lens + requests, mask=requests < num_requests, other=0
    ).to(gl.int32)
    # A request's last row sees all its seq_len keys.
    request_pages = gl.cdiv(
        gl.minimum(gl.maximum(request_lens, 0), max_candidates), PAGE_SIZE
    )
    request_last = gl.associative_scan(request_pages, 0, _add_i32)
    total = gl.max(request_last, 0)
    per = gl.cdiv(total, gl.num_programs(0))
    position = gl.program_id(0) * per
    run_end = gl.minimum(position + per, total)

    key_shared = gl.allocate_shared_memory(
        index_k_fp8.type.element_ty,
        [NUM_STAGES, HEAD_DIM, PAGE_SIZE],
        # XOR-swizzled 16-byte chunks spread 16 consecutive keys over all LDS banks.
        layout=gl.SwizzledSharedLayout(
            vec=16, per_phase=1, max_phase=HEAD_DIM // 16, order=[0, 1]
        ),
    )
    scale_shared = gl.allocate_shared_memory(
        index_k_scale.type.element_ty,
        [NUM_STAGES, PAGE_SIZE],
        layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )
    ids_shared = gl.allocate_shared_memory(
        gl.int32,
        [RUN_PAGES],
        layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )
    # A run that crosses a request boundary scores each request's part in turn.
    while position < run_end:
        request = gl.sum((request_last <= position).to(gl.int32), 0)
        mine = requests == request
        last = gl.sum(gl.where(mine, request_last, 0), 0)
        first = last - gl.sum(gl.where(mine, request_pages, 0), 0)
        part_end = gl.minimum(run_end, last)
        _score_decode_request_pages(
            q,
            q_scales,
            index_k_fp8,
            index_k_scale,
            weights,
            block_table,
            logits,
            key_shared,
            scale_shared,
            ids_shared,
            request,
            position - first,
            part_end - first,
            gl.sum(gl.where(mine, request_lens, 0), 0),
            q_len_per_req,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_qs_row,
            stride_qs_head,
            stride_w_row,
            stride_w_head,
            block_table_stride,
            logits_stride,
            model_scale,
            max_candidates,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            NUM_HEADS,
            HEAD_DIM,
            ROWS,
            WARPS_M,
            WARPS_N,
            NUM_STAGES,
            RUN_PAGES,
            Q_IS_FP8,
            USE_BUFFER_STORE,
        )
        position = part_end


def _bf16_index_k_launch_metadata(grid, kernel, args):
    rows = args["num_rows"]
    heads = args["NUM_HEADS"]
    head_dim = args["HEAD_DIM"]
    cols = args["num_candidates"]
    # Upper bound: every row scores every candidate.
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * head_dim * cols,
        "bytes": grid[0] * cols * head_dim * 2
        + grid[1] * rows * heads * head_dim * 2
        + rows * cols * 4,
    }


@gluon.jit
def _load_query_group(
    q,
    weights,
    q_scales,
    m_rows,
    m_valid,
    head_offset: gl.constexpr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    ROWS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    Q_FORMAT: gl.constexpr,
):
    # Row m = query m // 32, head head_offset + m % 32; fp8_e4m3 q scales (> 0)
    # fold into w. An mxfp4 row is HEAD_DIM / 2 bytes of E2M1 codes; its
    # scales stay apart (_load_query_scales).
    q_bytes: gl.constexpr = HEAD_DIM // 2 if Q_FORMAT == "mxfp4" else HEAD_DIM
    layout_q: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16],
        threads_per_warp=[64 // (q_bytes // 16), q_bytes // 16],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, layout_q))
    dims = gl.arange(0, q_bytes, layout=gl.SliceLayout(0, layout_q))
    q_rows = gl.convert_layout(m_rows, gl.SliceLayout(1, layout_q))
    q_valid = gl.convert_layout(m_valid, gl.SliceLayout(1, layout_q))
    q_values = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            q_rows[:, None] * stride_q_row
            + (head_offset + m[:, None] % 32) * stride_q_head
            + dims[None, :] * stride_q_dim
        ).to(gl.int32),
        mask=q_valid[:, None],
        other=0.0,
        cache=".cg",
    )
    w_m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, mfma_layout))
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights,
        offsets=(m_rows * stride_w_row + (head_offset + w_m % 32) * stride_w_head).to(
            gl.int32
        ),
        mask=m_valid,
        other=0.0,
        cache=".cg",
    ).to(gl.float32)
    if Q_FORMAT == "fp8_e4m3":
        head_weights *= gl.amd.cdna4.buffer_load(
            ptr=q_scales,
            offsets=(
                m_rows * stride_qs_row + (head_offset + w_m % 32) * stride_qs_head
            ).to(gl.int32),
            mask=m_valid,
            other=0.0,
            cache=".cg",
        )
    return gl.convert_layout(q_values, dot_a_layout), head_weights


@gluon.jit
def _load_query_scales(
    q_scales,
    m_rows,
    m_valid,
    head_offset: gl.constexpr,
    stride_qs_row,
    stride_qs_head,
    dot_a_layout: gl.constexpr,
    ROWS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    # An mxfp4 query head's HEAD_DIM / 32 UE8M0 scale bytes, one int32 word.
    scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_a_layout, [ROWS * 32, HEAD_DIM // 32]
    )
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, scale_layout))
    rows = gl.convert_layout(m_rows, gl.SliceLayout(1, scale_layout))
    valid = gl.convert_layout(m_valid, gl.SliceLayout(1, scale_layout))
    words = gl.amd.cdna4.buffer_load(
        ptr=q_scales,
        offsets=(rows * stride_qs_row + (head_offset + m % 32) * stride_qs_head).to(
            gl.int32
        ),
        mask=valid,
        other=0,
        cache=".cg",
    )
    shifts = (
        gl.arange(0, HEAD_DIM // 32, layout=gl.SliceLayout(0, scale_layout))[None, :]
        * 8
    )
    return ((words[:, None] >> shifts) & 255).to(gl.uint8)


@gluon.jit
def _copy_key_tile(
    index_k,
    key_shared,
    buffer_id,
    slot_shared,
    tile_id,
    tile_start,
    candidate_end,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    KEY_FP8: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    MXFP4: gl.constexpr = False,
):
    # A lane copies 16 bytes of a key row; scaled pages put scales after the keys.
    # An mxfp4 row is HEAD_DIM / 2 bytes of nibble-packed E2M1 codes.
    vector: gl.constexpr = 16 if KEY_FP8 else 8
    key_bytes: gl.constexpr = HEAD_DIM // 2 if MXFP4 else HEAD_DIM
    blocked: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[vector, 1],
        threads_per_warp=[key_bytes // vector, 64 // (key_bytes // vector)],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    dims = gl.arange(0, key_bytes, layout=gl.SliceLayout(1, blocked))[:, None]
    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))
    valid = (tile_start + columns < candidate_end)[None, :]
    # Copies past the chunk are masked; clamp their slot reads into the slot buffer.
    slot_tile = gl.minimum(tile_id, CHUNK_N // BLOCK_N - 1)
    slots = slot_shared.gather(slot_tile * BLOCK_N + columns, axis=0)[None, :]
    if not USE_BUFFER_LOAD:
        slots = slots.to(gl.int64)
    if KEY_FP8:
        pages = slots // PAGE_SIZE
        rows = pages * PAGE_STRIDE_BYTES + (slots - pages * PAGE_SIZE) * key_bytes
    else:
        rows = slots * HEAD_DIM
    if USE_BUFFER_LOAD:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            key_shared.index(buffer_id),
            index_k,
            rows + dims,
            mask=valid,
        )
    else:
        gl.amd.cdna4.async_copy.global_load_to_shared(
            key_shared.index(buffer_id),
            index_k + (rows + dims),
            mask=valid,
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _score_rows_key_tile(
    query,
    head_weights,
    key,
    mfma_layout: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    query_scales=None,
    key_scales=None,
):
    # A 32-row MFMA block per query row: scores bitwise independent of ROWS and warps.
    accumulator = gl.zeros([ROWS * 32, BLOCK_N], dtype=gl.float32, layout=mfma_layout)
    if Q_FORMAT == "mxfp4":
        # E2M1 queries and keys, one UE8M0 scale per 32 elements each, applied
        # inside the MFMA.
        head_scores = gl.amd.cdna4.mfma_scaled(
            a=query,
            a_scale=query_scales,
            a_format="e2m1",
            b=key,
            b_scale=key_scales,
            b_format="e2m1",
            acc=accumulator,
        )
    elif Q_FORMAT == "fp8_e4m3":
        head_scores = gl.amd.cdna4.mfma_scaled(
            a=query,
            a_scale=None,
            a_format="e4m3",
            b=key,
            b_scale=None,
            b_format="e4m3",
            acc=accumulator,
        )
    else:
        head_scores = gl.amd.cdna4.mfma(query, key, accumulator)
    head_scores = _relu_f32(head_scores)
    contributions = head_scores * head_weights[:, None]
    return gl.sum(gl.reshape(contributions, [ROWS, 32, BLOCK_N]), axis=1)


@gluon.jit
def _add_f32(a, b):
    return a + b


@gluon.jit
def _score_rows_key_tile_ordered_head_fold(
    query,
    head_weights,
    key,
    mfma_layout: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    # _score_rows_key_tile with each row's 32 signed head contributions added
    # in logical head order. One thread holds a (row, key)'s 32 heads; its
    # inclusive scan accumulates them sequentially, and the last head's prefix
    # is the ordered sum. Picking it with a sum of zeros keeps it exact and
    # maps an all-zero -0.0 to +0.0, as a fold starting from zero gives.
    accumulator = gl.zeros([ROWS * 32, BLOCK_N], dtype=gl.float32, layout=mfma_layout)
    head_scores = _relu_f32(gl.amd.cdna4.mfma(query, key, accumulator))
    contributions = gl.reshape(head_scores * head_weights[:, None], [ROWS, 32, BLOCK_N])
    fold_layout: gl.constexpr = _kpool_fold_layout(gl.num_warps())
    prefixes = gl.associative_scan(
        gl.convert_layout(contributions, fold_layout), 1, _add_f32
    )
    heads = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, fold_layout)))
    return gl.sum(gl.where(heads[None, :, None] == 31, prefixes, 0.0), axis=1)


@gluon.jit
def _score_candidate_chunk(
    index_k,
    index_k_scale,
    kv_workspace_slots,
    block_table,
    logits,
    query_0,
    weight_0,
    query_1,
    weight_1,
    starts,
    ends,
    row_offsets,
    request_id,
    block_table_stride,
    model_scale,
    candidate_start,
    candidate_end,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    out_layout: gl.constexpr,
    col_layout: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    IS_DECODE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    KEY_FP8: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
    NONFINITE_TO_NEG_INF: gl.constexpr = False,
    query_scale_0=None,
    query_scale_1=None,
):
    # mxfp4 queries score mxfp4 pages: PAGE_SIZE rows of HEAD_DIM / 2 code
    # bytes, then each row's HEAD_DIM / 32 UE8M0 scale bytes as one int32 word
    # (index_k_scale).
    MXFP4: gl.constexpr = Q_FORMAT == "mxfp4"
    tl.static_assert(not MXFP4 or (KEY_FP8 and HEAD_DIM == 128))
    key_bytes: gl.constexpr = HEAD_DIM // 2 if MXFP4 else HEAD_DIM
    # Slots stay in LDS so slot reads never queue behind key copies on the shared vmcnt.
    slot_positions = candidate_start + gl.arange(
        0, CHUNK_N, layout=gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    )
    slot_valid = slot_positions < candidate_end
    if IS_DECODE:
        pages = gl.amd.cdna4.buffer_load(
            ptr=block_table,
            offsets=request_id * block_table_stride + slot_positions // PAGE_SIZE,
            mask=slot_valid,
            other=0,
        )
        slot_values = pages * PAGE_SIZE + slot_positions % PAGE_SIZE
    else:
        slot_values = gl.amd.cdna4.buffer_load(
            ptr=kv_workspace_slots,
            offsets=slot_positions,
            mask=slot_valid,
            other=0,
        ).to(gl.int32)
    slot_shared = gl.allocate_shared_memory(
        gl.int32,
        [CHUNK_N],
        layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
        value=slot_values,
    )
    if KEY_FP8:
        # A page's scales follow its PAGE_SIZE FP8 rows; the chunk's scales stay in LDS.
        scale_slots = slot_values
        if not USE_BUFFER_LOAD:
            scale_slots = scale_slots.to(gl.int64)
        scale_pages = scale_slots // PAGE_SIZE
        scale_offsets = (
            scale_pages * (PAGE_STRIDE_BYTES // 4)
            + (PAGE_SIZE * key_bytes) // 4
            + (scale_slots - scale_pages * PAGE_SIZE)
        )
        if USE_BUFFER_LOAD:
            scale_values = gl.amd.cdna4.buffer_load(
                ptr=index_k_scale, offsets=scale_offsets, mask=slot_valid, other=0
            )
        else:
            scale_values = gl.load(
                index_k_scale + scale_offsets, mask=slot_valid, other=0
            )
        scale_shared = gl.allocate_shared_memory(
            index_k_scale.type.element_ty,
            [CHUNK_N],
            layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
            value=scale_values,
        )
        # XOR-swizzled 16-byte chunks spread 16 consecutive keys over all LDS banks.
        key_layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=16, per_phase=1, max_phase=key_bytes // 16, order=[0, 1]
        )
    else:
        key_layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=HEAD_DIM // 8, order=[0, 1]
        )
    key_shared = gl.allocate_shared_memory(
        index_k.type.element_ty,
        [NUM_STAGES, key_bytes, BLOCK_N],
        layout=key_layout,
    )
    if MXFP4:
        scale_layout: gl.constexpr = _key_scale_layout(dot_b_layout, BLOCK_N, HEAD_DIM)
        scale_columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, scale_layout))
        scale_shifts = (
            gl.arange(0, HEAD_DIM // 32, layout=gl.SliceLayout(0, scale_layout))[
                None, :
            ]
            * 8
        )
    tile_count = tl.cdiv(candidate_end - candidate_start, BLOCK_N)
    for stage in gl.static_range(NUM_STAGES - 1):
        _copy_key_tile(
            index_k,
            key_shared,
            stage,
            slot_shared,
            stage,
            candidate_start + stage * BLOCK_N,
            candidate_end,
            HEAD_DIM,
            BLOCK_N,
            CHUNK_N,
            NUM_WARPS,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            KEY_FP8,
            USE_BUFFER_LOAD,
            MXFP4,
        )

    columns = gl.arange(0, BLOCK_N, layout=col_layout)
    for tile_id in tl.range(0, tile_count):
        tile_start = candidate_start + tile_id * BLOCK_N
        # One copy group per iteration, masked or not, so NUM_STAGES - 2 stay in flight.
        gl.amd.cdna4.async_copy.wait_group(NUM_STAGES - 2)
        key = key_shared.index(tile_id % NUM_STAGES).load(layout=dot_b_layout)
        if KEY_FP8 and Q_FORMAT == "bf16":
            key = key.to(gl.bfloat16)
        key_scales = None
        if MXFP4:
            words = scale_shared.gather(tile_id * BLOCK_N + scale_columns, axis=0)
            key_scales = ((words[:, None] >> scale_shifts) & 255).to(gl.uint8)
        _copy_key_tile(
            index_k,
            key_shared,
            (tile_id + NUM_STAGES - 1) % NUM_STAGES,
            slot_shared,
            tile_id + NUM_STAGES - 1,
            tile_start + (NUM_STAGES - 1) * BLOCK_N,
            candidate_end,
            HEAD_DIM,
            BLOCK_N,
            CHUNK_N,
            NUM_WARPS,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            KEY_FP8,
            USE_BUFFER_LOAD,
            MXFP4,
        )
        scores = _score_rows_key_tile(
            query_0,
            weight_0,
            key,
            mfma_layout,
            ROWS,
            BLOCK_N,
            Q_FORMAT,
            query_scale_0,
            key_scales,
        )
        if NUM_HEADS == 64:
            scores += _score_rows_key_tile(
                query_1,
                weight_1,
                key,
                mfma_layout,
                ROWS,
                BLOCK_N,
                Q_FORMAT,
                query_scale_1,
                key_scales,
            )
        scores = gl.convert_layout(scores, out_layout) * model_scale
        if KEY_FP8 and not MXFP4:
            key_scales = scale_shared.gather(tile_id * BLOCK_N + columns, axis=0)
            scores = scores * key_scales[None, :]
        if NONFINITE_TO_NEG_INF:
            finite = (scores == scores) & (gl.abs(scores) != float("inf"))
            scores = gl.where(finite, scores, -float("inf"))
        positions = tile_start + columns
        # Columns past the chunk belong to the next program.
        valid = (
            (positions[None, :] >= starts[:, None])
            & (positions[None, :] < ends[:, None])
            & (positions < candidate_end)[None, :]
        )
        output_offsets = row_offsets[:, None] + positions[None, :].to(gl.int64)
        if USE_BUFFER_STORE:
            gl.amd.cdna4.buffer_store(
                scores,
                ptr=logits,
                offsets=output_offsets.to(gl.int32),
                mask=valid,
            )
        else:
            gl.store(logits + output_offsets, scores, mask=valid)
    # Drain the masked copies issued past the span.
    gl.amd.cdna4.async_copy.wait_group(0)


@gluon.jit
def _add_i32(a, b):
    return a + b


@gluon.jit
def _decode_balanced_run(
    row_ends,
    requests,
    q_len_per_req,
    num_candidates,
    work_target,
    CHUNK_N: gl.constexpr,
    ROWS: gl.constexpr,
    BATCH_PAD: gl.constexpr,
):
    """This program's request, run of chunks and run length in keys when every
    request's span is cut into runs of one batch-wide chunk count, about
    ``work_target`` runs over the batch: a long request takes more programs
    rather than longer ones. Programs past the last run get a request past
    the batch."""
    # Requests across one warp's lanes, every warp a copy: no reduction here
    # leaves the warp.
    num_warps: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([1, ROWS], [64, 1], [1, num_warps], [1, 0])
    request = gl.arange(0, BATCH_PAD, layout=gl.SliceLayout(1, layout))
    row = gl.arange(0, ROWS, layout=gl.SliceLayout(0, layout))
    ends = gl.load(
        row_ends + request[:, None] * q_len_per_req + row[None, :],
        (request[:, None] < requests) & (row[None, :] < q_len_per_req),
        other=0,
    )
    ends = gl.minimum(gl.maximum(ends, 0), num_candidates)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    chunks = gl.convert_layout(gl.cdiv(gl.max(ends, 1), CHUNK_N), lanes)
    per = gl.maximum(gl.cdiv(gl.sum(chunks, 0), work_target), 1)
    counts = gl.cdiv(chunks, per)
    last = gl.associative_scan(counts, 0, _add_i32)
    item = gl.program_id(1) * gl.num_programs(0) + gl.program_id(0)
    owner = gl.sum((last <= item).to(gl.int32), 0)
    mine = gl.arange(0, BATCH_PAD, layout=lanes)
    first = gl.sum(gl.where(mine == owner, last - counts, 0), 0)
    return owner, item - first, per * CHUNK_N


@gluon.jit
def _multi_row_index_k_scores_body(
    q,
    q_scales,
    index_k,
    index_k_scale,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    seq_lens,
    block_table,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    block_table_stride,
    logits_stride,
    model_scale,
    num_candidates,
    q_len_per_req,
    PAGE_SIZE: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    IS_DECODE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    KEY_FP8: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
    CHUNK_LOOP: gl.constexpr,
    ROW_RELATIVE: gl.constexpr,
    EXPLICIT_ROW_LENS: gl.constexpr = False,
    NONFINITE_TO_NEG_INF: gl.constexpr = False,
    ROW_RUNS: gl.constexpr = False,
    work_target=0,
    BATCH_PAD: gl.constexpr = 0,
    RUN_CHUNK_N: gl.constexpr = 0,
    RUN_NUM_STAGES: gl.constexpr = 0,
):
    # Program (i, j): rows i on chunk j; positive key scales apply after the head sum.
    # BATCH_PAD (decode rows with explicit lengths): programs take the runs of
    # _decode_balanced_run in order, j * grid[0] + i, instead.
    # Q_FORMAT is "bf16"; "fp8_e4m3" with one FP32 q_scales per (row, head);
    # or "mxfp4", E2M1 codes with HEAD_DIM / 32 UE8M0 scales per (row, head)
    # as one int32 q_scales word, scoring mxfp4 pages.
    # NONFINITE_TO_NEG_INF stores NaN and infinite scores as -inf.
    # ROW_RUNS (prefill rows): row_starts holds each row's request and
    # block_table each row's compact pages, which start at column 0 and are a
    # prefix of a later row's of its request. Each request's rows in the block
    # score their last row's pages.
    # ROW_RELATIVE (prefill rows) stores a row's key starts + j at its logits
    # column j.
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    row_block = gl.program_id(0)
    split = gl.program_id(1)

    # fp8_e4m3 and mxfp4 queries both take the scaled MFMA.
    SCALED_MFMA: gl.constexpr = Q_FORMAT != "bf16"
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64] if SCALED_MFMA else [32, 32, 16],
        transposed=False,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    k_width: gl.constexpr = 16 if SCALED_MFMA else 8
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=k_width
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=k_width
    )
    out_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 4],
        threads_per_warp=[64 // (BLOCK_N // 4), BLOCK_N // 4],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, out_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, out_layout)
    m_layout: gl.constexpr = gl.SliceLayout(1, mfma_layout)

    local_rows = gl.arange(0, ROWS, layout=row_layout)
    m_local = gl.arange(0, ROWS * 32, layout=m_layout) // 32
    if IS_DECODE:
        if BATCH_PAD:
            tl.static_assert(EXPLICIT_ROW_LENS)
            requests = num_rows // q_len_per_req
            request_id, split, run = _decode_balanced_run(
                row_ends,
                requests,
                q_len_per_req,
                num_candidates,
                work_target,
                CHUNK_N,
                ROWS,
                BATCH_PAD,
            )
        else:
            request_id = row_block
        rows = request_id * q_len_per_req + local_rows
        row_valid = local_rows < q_len_per_req
        m_rows = request_id * q_len_per_req + m_local
        m_valid = m_local < q_len_per_req
        if BATCH_PAD:
            row_valid = row_valid & (request_id < requests)
            m_valid = m_valid & (request_id < requests)
        if EXPLICIT_ROW_LENS:
            # Compact owned contexts do not grow on a rank when the newly
            # appended token belongs to another rank. Preserve every row's
            # actual local end rather than subtracting global draft offsets.
            ends = gl.amd.cdna4.buffer_load(
                ptr=row_ends, offsets=rows, mask=row_valid, other=0
            ).to(gl.int32)
            ends = gl.minimum(gl.maximum(ends, 0), num_candidates)
        else:
            # Row j sees seq_len - (q_len - 1) + j keys in a full context.
            seq_len = gl.load(seq_lens + request_id).to(gl.int32)
            ends = gl.minimum(
                seq_len - (q_len_per_req - 1) + local_rows, num_candidates
            )
        starts = gl.zeros([ROWS], gl.int32, layout=row_layout)
    else:
        request_id = 0
        rows = row_block * ROWS + local_rows
        row_valid = rows < num_rows
        m_rows = row_block * ROWS + m_local
        m_valid = m_rows < num_rows
        if ROW_RUNS:
            row_requests = gl.amd.cdna4.buffer_load(
                ptr=row_starts, offsets=rows, mask=row_valid, other=0
            )
            starts = gl.zeros([ROWS], gl.int32, layout=row_layout)
        else:
            starts = gl.maximum(
                gl.amd.cdna4.buffer_load(
                    ptr=row_starts, offsets=rows, mask=row_valid, other=0
                ),
                0,
            )
        ends = gl.minimum(
            gl.amd.cdna4.buffer_load(
                ptr=row_ends, offsets=rows, mask=row_valid, other=0
            ),
            num_candidates,
        )
    ends = gl.where(row_valid, ends, 0)
    starts = gl.where(row_valid, starts, num_candidates)
    span_end = gl.max(ends, axis=0)
    # Static unless RUN_CHUNK_N, so launches without it never build the balanced loop.
    balanced: gl.constexpr = False
    if BATCH_PAD:
        tl.static_assert(IS_DECODE)
    elif CHUNK_LOOP:
        # Program j scans chunk run j, so the grid tracks the GPU, not max-model-len.
        run = tl.cdiv(tl.cdiv(span_end, CHUNK_N), gl.num_programs(1)) * CHUNK_N
        if RUN_CHUNK_N:
            # Past one chunk per program every program would scan a second
            # whole chunk, so the programs split the span in BLOCK_N tiles.
            balanced = run > CHUNK_N
            if balanced:
                run = tl.cdiv(tl.cdiv(span_end, BLOCK_N), gl.num_programs(1)) * BLOCK_N
    else:
        run = CHUNK_N
    # Scan the union of the rows' spans inside this program's chunks.
    candidate_start = gl.maximum(gl.min(starts, axis=0), split * run)
    candidate_end = gl.minimum(span_end, (split + 1) * run)
    candidate_start = gl.minimum(candidate_start, candidate_end)
    # Chunks past every span store nothing; skip the query and slot loads.
    if candidate_start == candidate_end:
        return

    query_0, weight_0 = _load_query_group(
        q,
        weights,
        q_scales,
        m_rows,
        m_valid,
        0,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        mfma_layout,
        dot_a_layout,
        ROWS,
        HEAD_DIM,
        NUM_WARPS,
        Q_FORMAT,
    )
    query_scale_0 = None
    if Q_FORMAT == "mxfp4":
        query_scale_0 = _load_query_scales(
            q_scales,
            m_rows,
            m_valid,
            0,
            stride_qs_row,
            stride_qs_head,
            dot_a_layout,
            ROWS,
            HEAD_DIM,
        )
    if NUM_HEADS == 64:
        query_1, weight_1 = _load_query_group(
            q,
            weights,
            q_scales,
            m_rows,
            m_valid,
            32,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            mfma_layout,
            dot_a_layout,
            ROWS,
            HEAD_DIM,
            NUM_WARPS,
            Q_FORMAT,
        )
        query_scale_1 = None
        if Q_FORMAT == "mxfp4":
            query_scale_1 = _load_query_scales(
                q_scales,
                m_rows,
                m_valid,
                32,
                stride_qs_row,
                stride_qs_head,
                dot_a_layout,
                ROWS,
                HEAD_DIM,
            )
    else:
        query_1 = query_0
        weight_1 = weight_0
        query_scale_1 = query_scale_0

    row_offsets = rows.to(gl.int64) * logits_stride
    if ROW_RELATIVE:
        tl.static_assert(not IS_DECODE and not ROW_RUNS)
        row_offsets -= starts.to(gl.int64)
    if ROW_RUNS:
        tl.static_assert(not CHUNK_LOOP and not IS_DECODE)
        no_request = 2147483647
        previous = gl.min(gl.where(row_valid, row_requests, no_request), axis=0) - 1
        # One request per pass, in ascending order; a block holds at most ROWS.
        for _ in range(0, ROWS):
            request = gl.min(
                gl.where(
                    row_valid & (row_requests > previous), row_requests, no_request
                ),
                axis=0,
            )
            in_run = row_valid & (row_requests == request)
            run_starts = gl.where(in_run, starts, num_candidates)
            run_ends = gl.where(in_run, ends, 0)
            run_start = gl.maximum(gl.min(run_starts, axis=0), candidate_start)
            run_end = gl.minimum(gl.max(run_ends, axis=0), candidate_end)
            if run_start < run_end:
                _score_candidate_chunk(
                    index_k,
                    index_k_scale,
                    kv_workspace_slots,
                    block_table,
                    logits,
                    query_0,
                    weight_0,
                    query_1,
                    weight_1,
                    run_starts,
                    run_ends,
                    row_offsets,
                    gl.max(gl.where(in_run, rows, 0), axis=0),
                    block_table_stride,
                    model_scale,
                    run_start,
                    run_end,
                    mfma_layout,
                    dot_b_layout,
                    out_layout,
                    col_layout,
                    PAGE_SIZE,
                    NUM_HEADS,
                    HEAD_DIM,
                    ROWS,
                    BLOCK_N,
                    CHUNK_N,
                    NUM_WARPS,
                    NUM_STAGES,
                    True,
                    PAGE_STRIDE_BYTES,
                    KEY_FP8,
                    Q_FORMAT,
                    USE_BUFFER_LOAD,
                    USE_BUFFER_STORE,
                    NONFINITE_TO_NEG_INF,
                    query_scale_0,
                    query_scale_1,
                )
            previous = request
    elif CHUNK_LOOP:
        if balanced:
            for chunk_start in range(candidate_start, candidate_end, RUN_CHUNK_N):
                _score_candidate_chunk(
                    index_k,
                    index_k_scale,
                    kv_workspace_slots,
                    block_table,
                    logits,
                    query_0,
                    weight_0,
                    query_1,
                    weight_1,
                    starts,
                    ends,
                    row_offsets,
                    request_id,
                    block_table_stride,
                    model_scale,
                    chunk_start,
                    gl.minimum(candidate_end, chunk_start + RUN_CHUNK_N),
                    mfma_layout,
                    dot_b_layout,
                    out_layout,
                    col_layout,
                    PAGE_SIZE,
                    NUM_HEADS,
                    HEAD_DIM,
                    ROWS,
                    BLOCK_N,
                    RUN_CHUNK_N,
                    NUM_WARPS,
                    RUN_NUM_STAGES,
                    IS_DECODE,
                    PAGE_STRIDE_BYTES,
                    KEY_FP8,
                    Q_FORMAT,
                    USE_BUFFER_LOAD,
                    USE_BUFFER_STORE,
                    NONFINITE_TO_NEG_INF,
                    query_scale_0,
                    query_scale_1,
                )
        else:
            for chunk in range(
                candidate_start // CHUNK_N, tl.cdiv(candidate_end, CHUNK_N)
            ):
                _score_candidate_chunk(
                    index_k,
                    index_k_scale,
                    kv_workspace_slots,
                    block_table,
                    logits,
                    query_0,
                    weight_0,
                    query_1,
                    weight_1,
                    starts,
                    ends,
                    row_offsets,
                    request_id,
                    block_table_stride,
                    model_scale,
                    gl.maximum(candidate_start, chunk * CHUNK_N),
                    gl.minimum(candidate_end, (chunk + 1) * CHUNK_N),
                    mfma_layout,
                    dot_b_layout,
                    out_layout,
                    col_layout,
                    PAGE_SIZE,
                    NUM_HEADS,
                    HEAD_DIM,
                    ROWS,
                    BLOCK_N,
                    CHUNK_N,
                    NUM_WARPS,
                    NUM_STAGES,
                    IS_DECODE,
                    PAGE_STRIDE_BYTES,
                    KEY_FP8,
                    Q_FORMAT,
                    USE_BUFFER_LOAD,
                    USE_BUFFER_STORE,
                    NONFINITE_TO_NEG_INF,
                    query_scale_0,
                    query_scale_1,
                )
    else:
        _score_candidate_chunk(
            index_k,
            index_k_scale,
            kv_workspace_slots,
            block_table,
            logits,
            query_0,
            weight_0,
            query_1,
            weight_1,
            starts,
            ends,
            row_offsets,
            request_id,
            block_table_stride,
            model_scale,
            candidate_start,
            candidate_end,
            mfma_layout,
            dot_b_layout,
            out_layout,
            col_layout,
            PAGE_SIZE,
            NUM_HEADS,
            HEAD_DIM,
            ROWS,
            BLOCK_N,
            CHUNK_N,
            NUM_WARPS,
            NUM_STAGES,
            IS_DECODE,
            PAGE_STRIDE_BYTES,
            KEY_FP8,
            Q_FORMAT,
            USE_BUFFER_LOAD,
            USE_BUFFER_STORE,
            NONFINITE_TO_NEG_INF,
            query_scale_0,
            query_scale_1,
        )


@gluon.jit(
    launch_metadata=_bf16_index_k_launch_metadata,
    do_not_specialize=("num_rows", "num_candidates", "logits_stride"),
    do_not_specialize_on_alignment=("row_starts", "row_ends"),
)
def gluon_dsa_prefill_topk_bf16_gfx950(
    q,
    index_k,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    logits_stride,
    model_scale,
    num_candidates,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Prefill scorer over a bf16 ``[slots, HEAD_DIM]`` plane and BF16 q.

    Launch on ``(cdiv(num_rows, ROWS), cdiv(num_candidates, CHUNK_N))``.
    Program ``(i, j)`` scores query rows ``[i * ROWS, (i + 1) * ROWS)``
    against workspace rows ``[j * CHUNK_N, (j + 1) * CHUNK_N)``; row ``t``
    writes ``logits[t, s]`` for ``row_starts[t] <= s < row_ends[t]`` only.
    Workspace rows resolve to plane slots through ``kv_workspace_slots``.
    """
    _multi_row_index_k_scores_body(
        q,
        q,
        index_k,
        index_k,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        row_ends,
        row_starts,
        logits,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        0,
        0,
        0,
        logits_stride,
        model_scale,
        num_candidates,
        1,
        1,
        NUM_HEADS,
        HEAD_DIM,
        ROWS,
        BLOCK_N,
        CHUNK_N,
        WARPS_M,
        WARPS_N,
        NUM_STAGES,
        False,
        0,
        False,
        "bf16",
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
        False,
        ROW_RELATIVE=False,
    )


@gluon.jit(
    launch_metadata=_bf16_index_k_launch_metadata,
    do_not_specialize=("num_rows", "num_candidates", "q_len_per_req"),
)
def gluon_dsa_decode_topk_bf16_gfx950(
    q,
    index_k,
    weights,
    seq_lens,
    block_table,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    num_candidates,
    q_len_per_req,
    PAGE_SIZE: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Decode scorer over a bf16 ``[slots, HEAD_DIM]`` plane and BF16 q.

    Launch on ``(requests, cdiv(num_candidates, CHUNK_N))`` with
    ``ROWS >= q_len_per_req``. Program ``(i, j)`` scores request ``i``'s
    ``q_len_per_req`` query rows against positions
    ``[j * CHUNK_N, (j + 1) * CHUNK_N)``; ``block_table`` maps each
    request's ``PAGE_SIZE``-row pages to slots of the plane. Row ``r`` of a
    request writes its first ``seq_len - (q_len_per_req - 1) + r`` positions.
    """
    _multi_row_index_k_scores_body(
        q,
        q,
        index_k,
        index_k,
        weights,
        block_table,
        seq_lens,
        seq_lens,
        seq_lens,
        block_table,
        logits,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        0,
        0,
        block_table_stride,
        logits_stride,
        model_scale,
        num_candidates,
        q_len_per_req,
        PAGE_SIZE,
        NUM_HEADS,
        HEAD_DIM,
        ROWS,
        BLOCK_N,
        CHUNK_N,
        WARPS_M,
        WARPS_N,
        NUM_STAGES,
        True,
        0,
        False,
        "bf16",
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
        False,
        ROW_RELATIVE=False,
    )


def _fp8_index_k_launch_metadata(grid, kernel, args):
    rows = args["num_rows"]
    heads = args["NUM_HEADS"]
    head_dim = args["HEAD_DIM"]
    cols = args["num_candidates"]
    q_format = args["Q_FORMAT"]
    # Bytes of a 128-element query and key row with their scales.
    q_bytes = {"bf16": 256, "fp8_e4m3": 128, "mxfp4": 68}[q_format] * head_dim // 128
    key_bytes = (68 if q_format == "mxfp4" else 132) * head_dim // 128
    flops = "flops16" if q_format == "bf16" else "flops8"
    # Upper bound: every row scores every candidate.
    return {
        "name": kernel.name,
        flops: 2 * rows * heads * head_dim * cols,
        "bytes": grid[0] * cols * key_bytes
        + grid[1] * rows * heads * q_bytes
        + rows * cols * 4,
    }


# As the one-row scorer: slots may start anywhere in a history buffer, and a row
# tile passes slices of the row bounds.
@cached_launch
@gluon.jit(
    launch_metadata=_fp8_index_k_launch_metadata,
    do_not_specialize=("num_rows", "num_candidates", "logits_stride"),
    do_not_specialize_on_alignment=("kv_workspace_slots", "row_starts", "row_ends"),
)
def gluon_dsa_prefill_topk_fp8_rows_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    logits_stride,
    model_scale,
    num_candidates,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
    ROW_RELATIVE: gl.constexpr,
):
    """Prefill scorer over a scaled (fp8_scaled or mxfp4) paged plane.

    The grid and spans are ``gluon_dsa_prefill_topk_bf16_gfx950``'s;
    ``kv_workspace_slots`` holds plane slots of ``PAGE_SIZE``-row pages
    ``PAGE_STRIDE_BYTES`` apart, each its FP8 rows then their fp32 scales.

    ``Q_FORMAT`` is ``"fp8_e4m3"`` (FP32 ``q_scales[row, head]``, keys
    multiplied as E4M3), ``"mxfp4"`` (E2M1 ``q`` code bytes and one int32
    word of UE8M0 ``q_scales[row, head]``, over mxfp4 pages) or ``"bf16"``
    (``q_scales`` unused). ``ROW_RELATIVE`` stores row ``i``'s workspace row
    ``row_starts[i] + j`` at its logits column ``j``.
    """
    _multi_row_index_k_scores_body(
        q,
        q_scales,
        index_k_fp8,
        index_k_scale,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        row_ends,
        row_starts,
        logits,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        0,
        logits_stride,
        model_scale,
        num_candidates,
        1,
        PAGE_SIZE,
        NUM_HEADS,
        HEAD_DIM,
        ROWS,
        BLOCK_N,
        CHUNK_N,
        WARPS_M,
        WARPS_N,
        NUM_STAGES,
        False,
        PAGE_STRIDE_BYTES,
        True,
        Q_FORMAT,
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
        False,
        ROW_RELATIVE=ROW_RELATIVE,
    )


@gluon.jit(
    launch_metadata=_fp8_index_k_launch_metadata,
    do_not_specialize=(
        "num_rows",
        "num_candidates",
        "block_table_stride",
        "logits_stride",
    ),
    do_not_specialize_on_alignment=("row_requests", "row_lens", "block_table"),
)
def gluon_dsa_owned_prefill_topk_fp8_rows_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    row_requests,
    row_lens,
    block_table,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    block_table_stride,
    logits_stride,
    model_scale,
    num_candidates,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Prefill scorer over compact owned pages of a scaled paged plane.

    The grid and spans are ``gluon_dsa_prefill_topk_fp8_rows_gfx950``'s;
    row ``i`` (of request ``row_requests[i]``) scores its first
    ``row_lens[i]`` slots of ``block_table[i]``'s pages, as
    ``gluon_dsa_decode_topk_fp8_rows_gfx950`` scores a one-row group, with
    the same arithmetic. NaN and infinite scores are stored as -inf.
    """
    _multi_row_index_k_scores_body(
        q,
        q_scales,
        index_k_fp8,
        index_k_scale,
        weights,
        block_table,
        row_requests,
        row_lens,
        row_lens,
        block_table,
        logits,
        num_rows,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        stride_qs_row,
        stride_qs_head,
        block_table_stride,
        logits_stride,
        model_scale,
        num_candidates,
        1,
        PAGE_SIZE,
        NUM_HEADS,
        HEAD_DIM,
        ROWS,
        BLOCK_N,
        CHUNK_N,
        WARPS_M,
        WARPS_N,
        NUM_STAGES,
        False,
        PAGE_STRIDE_BYTES,
        True,
        Q_FORMAT,
        USE_BUFFER_LOAD,
        USE_BUFFER_STORE,
        False,
        ROW_RELATIVE=False,
        EXPLICIT_ROW_LENS=False,
        NONFINITE_TO_NEG_INF=True,
        ROW_RUNS=True,
    )


@gluon.constexpr_function
def _kpool_fold_layout(num_warps):
    # One thread holds a (row, key)'s 32 heads (_score_rows_key_tile_ordered_head_fold).
    return gl.BlockedLayout(
        size_per_thread=[1, 32, 1],
        threads_per_warp=[1, 1, 64],
        warps_per_cta=[num_warps, 1, 1],
        order=[2, 1, 0],
    )


@gluon.jit
def _copy_kpool_key_tile(
    index_k_fp8,
    key_shared,
    buffer_id,
    row_shared,
    tile_id,
    tile_start,
    candidate_end,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
):
    # _copy_key_tile over the chunk's staged key-row offsets (16-byte units):
    # a lane copies 16 bytes of a row. Copies past the chunk are masked and
    # clamp their offset reads into the buffer.
    blocked: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[16, 1],
        threads_per_warp=[HEAD_DIM // 16, 64 // (HEAD_DIM // 16)],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, blocked))[:, None]
    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))
    valid = (tile_start + columns < candidate_end)[None, :]
    row_tile = gl.minimum(tile_id, CHUNK_N // BLOCK_N - 1)
    rows = row_shared.gather(row_tile * BLOCK_N + columns, axis=0)[None, :] * 16
    if USE_BUFFER_LOAD:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            key_shared.index(buffer_id), index_k_fp8, rows + dims, mask=valid
        )
    else:
        gl.amd.cdna4.async_copy.global_load_to_shared(
            key_shared.index(buffer_id), index_k_fp8 + (rows + dims), mask=valid
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _score_kpool_window_chunk(
    index_k_fp8,
    index_k_scale,
    pool_workspace_slots,
    logits,
    query,
    head_weights,
    lo,
    hi,
    row_offsets,
    model_scale,
    candidate_start,
    candidate_end,
    mfma_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    score_layout: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    ORDERED_HEAD_FOLD: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score workspace positions [candidate_start, candidate_end) for a row block.

    ``_score_candidate_chunk``'s key pipeline for BF16 KPool queries; the
    scores stay in the head reduction's ``score_layout`` (rows ``lo``,
    ``hi`` and ``row_offsets`` too), so stores need no LDS layout change.
    """
    # Row offsets and scales stay in LDS so their reads never queue behind key
    # copies on the shared vmcnt.
    slot_positions = candidate_start + gl.arange(
        0, CHUNK_N, layout=gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    )
    slot_valid = slot_positions < candidate_end
    slot_values = gl.amd.cdna4.buffer_load(
        ptr=pool_workspace_slots, offsets=slot_positions, mask=slot_valid, other=0
    ).to(gl.int32)
    flat_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )
    # Each slot's page and row, resolved once per chunk instead of per key
    # copy: the copies read the row's offset in 16-byte units (64-bit past a
    # 2 GiB view; scaling it back keeps the 16-byte alignment visible) and the
    # scale loads its FP32 offset. A page's scales follow its FP8 rows.
    tl.static_assert(PAGE_STRIDE_BYTES % 16 == 0 and HEAD_DIM % 16 == 0)
    slots = slot_values
    if not USE_BUFFER_LOAD:
        slots = slots.to(gl.int64)
    pages = slots // PAGE_SIZE
    page_rows = slots - pages * PAGE_SIZE
    key_rows = pages * (PAGE_STRIDE_BYTES // 16) + page_rows * (HEAD_DIM // 16)
    row_shared = gl.allocate_shared_memory(
        key_rows.dtype, [CHUNK_N], layout=flat_layout, value=key_rows
    )
    scale_offsets = (
        pages * (PAGE_STRIDE_BYTES // 4) + (PAGE_SIZE * HEAD_DIM) // 4 + page_rows
    )
    if USE_BUFFER_LOAD:
        scale_values = gl.amd.cdna4.buffer_load(
            ptr=index_k_scale, offsets=scale_offsets, mask=slot_valid, other=0
        )
    else:
        scale_values = gl.load(index_k_scale + scale_offsets, mask=slot_valid, other=0)
    scale_shared = gl.allocate_shared_memory(
        index_k_scale.type.element_ty, [CHUNK_N], layout=flat_layout, value=scale_values
    )
    # XOR-swizzled 16-byte chunks spread 16 consecutive keys over all LDS banks.
    key_shared = gl.allocate_shared_memory(
        index_k_fp8.type.element_ty,
        [NUM_STAGES, HEAD_DIM, BLOCK_N],
        layout=gl.SwizzledSharedLayout(
            vec=16, per_phase=1, max_phase=HEAD_DIM // 16, order=[0, 1]
        ),
    )
    tile_count = tl.cdiv(candidate_end - candidate_start, BLOCK_N)
    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, score_layout))
    for stage in gl.static_range(NUM_STAGES - 1):
        _copy_kpool_key_tile(
            index_k_fp8,
            key_shared,
            stage,
            row_shared,
            stage,
            candidate_start + stage * BLOCK_N,
            candidate_end,
            HEAD_DIM,
            BLOCK_N,
            CHUNK_N,
            NUM_WARPS,
            USE_BUFFER_LOAD,
        )

    for tile_id in tl.range(0, tile_count):
        tile_start = candidate_start + tile_id * BLOCK_N
        # One copy group per iteration, masked or not, so NUM_STAGES - 2 stay in flight.
        gl.amd.cdna4.async_copy.wait_group(NUM_STAGES - 2)
        key = key_shared.index(tile_id % NUM_STAGES).load(layout=dot_b_layout)
        key = key.to(gl.bfloat16)
        _copy_kpool_key_tile(
            index_k_fp8,
            key_shared,
            (tile_id + NUM_STAGES - 1) % NUM_STAGES,
            row_shared,
            tile_id + NUM_STAGES - 1,
            tile_start + (NUM_STAGES - 1) * BLOCK_N,
            candidate_end,
            HEAD_DIM,
            BLOCK_N,
            CHUNK_N,
            NUM_WARPS,
            USE_BUFFER_LOAD,
        )
        if ORDERED_HEAD_FOLD:
            scores = _score_rows_key_tile_ordered_head_fold(
                query, head_weights, key, mfma_layout, ROWS, BLOCK_N
            )
        else:
            scores = _score_rows_key_tile(
                query, head_weights, key, mfma_layout, ROWS, BLOCK_N, "bf16"
            )
        scores = gl.convert_layout(scores, score_layout)
        key_scales = scale_shared.gather(tile_id * BLOCK_N + columns, axis=0)
        scores = scores * key_scales[None, :] * model_scale
        positions = tile_start + columns
        valid = (
            (positions[None, :] >= lo[:, None])
            & (positions[None, :] < hi[:, None])
            & (positions < candidate_end)[None, :]
        )
        output_offsets = row_offsets[:, None] + positions[None, :].to(gl.int64)
        if USE_BUFFER_STORE:
            gl.amd.cdna4.buffer_store(
                scores, ptr=logits, offsets=output_offsets.to(gl.int32), mask=valid
            )
        else:
            gl.store(logits + output_offsets, scores, mask=valid)
    # Drain the masked copies issued past the span.
    gl.amd.cdna4.async_copy.wait_group(0)


def _kpool_plan_launch_metadata(grid, kernel, args):
    rows = args["num_rows"]
    head_dim = args["HEAD_DIM"]
    cols = args["window_cols"]
    # Upper bound: every row scores the whole window; a key row is its FP8
    # bytes and FP32 scale, read once per row block.
    return {
        "name": kernel.name,
        "flops16": 2 * rows * 32 * head_dim * cols,
        "bytes": grid[0] * cols * (head_dim + 4)
        + grid[1] * rows * 32 * head_dim * 2
        + rows * cols * 4,
    }


# The window offset and width follow the batch's prefixes, and row tiles pass
# slices of the row metadata at any row offset.
@gluon.jit(
    launch_metadata=_kpool_plan_launch_metadata,
    do_not_specialize=(
        "num_rows",
        "logits_stride",
        "workspace_rows",
        "pool_offset",
        "window_cols",
        "chunk_cols",
    ),
    do_not_specialize_on_alignment=(
        "q",
        "weights",
        "row_starts",
        "row_ends",
        "local_row_ends",
    ),
)
def gluon_kpool_prefill_topk_fp8_plan_gfx950(
    q,
    weights,
    index_k_fp8,
    index_k_scale,
    pool_workspace_slots,
    row_starts,
    row_ends,
    logits,
    local_row_ends,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    logits_stride,
    model_scale,
    workspace_rows,
    pool_offset,
    window_cols,
    chunk_cols,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    ORDERED_HEAD_FOLD: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score one window of every query row's KPool prefix with BF16 queries.

    Launch on ``(cdiv(num_rows, ROWS), splits)`` with ``WARPS_M`` warps.
    Row ``t`` sees workspace rows ``[row_starts[t], row_ends[t])`` (clamped
    to ``workspace_rows``); its window is its own pools ``[pool_offset,
    pool_offset + window_cols)``, stored at ``logits[t, 0:count]`` with
    ``local_row_ends[t] = count``. Program ``(i, j)`` scores rows
    ``[i * ROWS, (i + 1) * ROWS)`` over window chunks ``j, j + splits, ...``
    of ``chunk_cols`` columns (a multiple of ``BLOCK_N`` of at most
    ``CHUNK_N``, the staged key rows) and shares every gathered key tile
    across its rows. A score is ``(sum_h w[t, h] * relu(q[t, h] . k) * key_scale) *
    model_scale``, its heads added in the MFMA layout's tree order or, with
    ``ORDERED_HEAD_FOLD``, in logical head order.
    """
    row_block = gl.program_id(0)
    split = gl.program_id(1)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=False,
        warps_per_cta=[WARPS_M, 1],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    # The head reduction's own layout; row metadata lives there too.
    if ORDERED_HEAD_FOLD:
        score_layout: gl.constexpr = gl.SliceLayout(1, _kpool_fold_layout(WARPS_M))
    else:
        tree_probe = gl.sum(
            gl.reshape(
                gl.zeros([ROWS * 32, BLOCK_N], dtype=gl.float32, layout=mfma_layout),
                [ROWS, 32, BLOCK_N],
            ),
            axis=1,
        )
        score_layout: gl.constexpr = tree_probe.type.layout

    rows = row_block * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, score_layout))
    row_valid = rows < num_rows
    starts = gl.maximum(
        gl.amd.cdna4.buffer_load(ptr=row_starts, offsets=rows, mask=row_valid, other=0),
        0,
    )
    ends = gl.minimum(
        gl.amd.cdna4.buffer_load(ptr=row_ends, offsets=rows, mask=row_valid, other=0),
        workspace_rows,
    )
    # Row t's window holds workspace positions [lo, lo + count).
    lo = starts + pool_offset
    count = gl.minimum(gl.maximum(ends - lo, 0), window_cols)
    if split == 0:
        gl.amd.cdna4.buffer_store(
            count, ptr=local_row_ends, offsets=rows, mask=row_valid
        )
    count = gl.where(row_valid, count, 0)
    # Program j takes every splits-th chunk of the window, starting with
    # chunk j: the resident programs then sweep neighboring chunks together
    # and share their keys in L2.
    splits = gl.num_programs(1)
    # Programs whose first chunk is past every row's window store nothing.
    if gl.max(count, axis=0) <= split * chunk_cols:
        return

    m_rows = (
        row_block * ROWS
        + gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, mfma_layout)) // 32
    )
    query, head_weights = _load_query_group(
        q,
        weights,
        weights,
        m_rows,
        m_rows < num_rows,
        0,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        0,
        0,
        mfma_layout,
        dot_a_layout,
        ROWS,
        HEAD_DIM,
        WARPS_M,
        "bf16",
    )
    # Window column = workspace position - lo.
    row_offsets = rows.to(gl.int64) * logits_stride - lo.to(gl.int64)
    hi = lo + count
    no_request = 2147483647
    previous = gl.min(gl.where(row_valid, starts, no_request), axis=0) - 1
    # A request's rows share their starts. One pass per request in the block,
    # in ascending order, scans the run's windows; other rows are masked.
    for _ in range(0, ROWS):
        request = gl.min(
            gl.where(row_valid & (starts > previous), starts, no_request), axis=0
        )
        if request < no_request:
            in_run = row_valid & (starts == request)
            run_lo = request + pool_offset
            run_end = run_lo + gl.max(gl.where(in_run, count, 0), axis=0)
            for chunk_start in range(
                run_lo + split * chunk_cols, run_end, splits * chunk_cols
            ):
                _score_kpool_window_chunk(
                    index_k_fp8,
                    index_k_scale,
                    pool_workspace_slots,
                    logits,
                    query,
                    head_weights,
                    gl.where(in_run, lo, no_request),
                    gl.where(in_run, hi, 0),
                    row_offsets,
                    model_scale,
                    chunk_start,
                    gl.minimum(run_end, chunk_start + chunk_cols),
                    mfma_layout,
                    dot_b_layout,
                    score_layout,
                    PAGE_SIZE,
                    PAGE_STRIDE_BYTES,
                    HEAD_DIM,
                    ROWS,
                    BLOCK_N,
                    CHUNK_N,
                    WARPS_M,
                    NUM_STAGES,
                    ORDERED_HEAD_FOLD,
                    USE_BUFFER_LOAD,
                    USE_BUFFER_STORE,
                )
        previous = request


@gluon.jit
def _mxfp4_decode_query(
    q,
    weights,
    q_scales,
    first_row,
    num_rows,
    head_offset: gl.constexpr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    ROWS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    """A request's E2M1 query codes, head weights and UE8M0 query scales for
    heads ``head_offset ..+ 32``, each loaded in the layout the scaled MFMA
    takes it in."""
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, dot_a_layout))
    dims = gl.arange(0, HEAD_DIM // 2, layout=gl.SliceLayout(0, dot_a_layout))
    rows = first_row + m // 32
    # Every split reads the same query. Keep its operands cacheable and
    # issue the scale loads before the head weights cross the LDS barrier.
    query = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            rows[:, None] * stride_q_row
            + (head_offset + m[:, None] % 32) * stride_q_head
            + dims[None, :] * stride_q_dim
        ).to(gl.int32),
        mask=(m // 32 < num_rows)[:, None],
        other=0,
    )
    scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_a_layout, [ROWS * 32, HEAD_DIM // 32]
    )
    s_m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, scale_layout))
    s_rows = first_row + s_m // 32
    words = gl.amd.cdna4.buffer_load(
        ptr=q_scales,
        offsets=(s_rows * stride_qs_row + (head_offset + s_m % 32) * stride_qs_head).to(
            gl.int32
        ),
        mask=s_m // 32 < num_rows,
        other=0,
    )
    # Each weight loads once, then reaches the 32 lanes holding its row in
    # the MFMA's layout through LDS.
    compact: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    w_m = gl.arange(0, ROWS * 32, layout=compact)
    w_rows = first_row + w_m // 32
    head_weights = gl.convert_layout(
        gl.amd.cdna4.buffer_load(
            ptr=weights,
            offsets=(
                w_rows * stride_w_row + (head_offset + w_m % 32) * stride_w_head
            ).to(gl.int32),
            mask=w_m // 32 < num_rows,
            other=0.0,
        ).to(gl.float32),
        gl.SliceLayout(1, mfma_layout),
    )
    shifts = (
        gl.arange(0, HEAD_DIM // 32, layout=gl.SliceLayout(0, scale_layout))[None, :]
        * 8
    )
    return query, head_weights, ((words[:, None] >> shifts) & 255).to(gl.uint8)


@gluon.jit
def _mxfp4_decode_key_tile(
    index_k,
    index_k_scale,
    page,
    key_offsets,
    scale_columns,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    """One page's E2M1 key codes and UE8M0 scale words, straight into the
    scaled MFMA's operand layouts."""
    key = gl.amd.cdna4.buffer_load(
        ptr=index_k, offsets=page * PAGE_STRIDE_BYTES + key_offsets
    )
    words = gl.amd.cdna4.buffer_load(
        ptr=index_k_scale,
        offsets=page * (PAGE_STRIDE_BYTES // 4)
        + (PAGE_SIZE * HEAD_DIM // 2) // 4
        + scale_columns,
    )
    return key, words


@gluon.jit
def _mxfp4_decode_tile(
    groups,
    key,
    words,
    scale_shifts,
    logits,
    tile_start,
    model_scale,
    mfma_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NONFINITE_TO_NEG_INF: gl.constexpr,
):
    """Score one key tile and store the rows' scores inside their ends."""
    key_scales = ((words[:, None] >> scale_shifts) & 255).to(gl.uint8)
    for part in gl.static_range(len(groups)):
        heads, row_offsets, ends, columns = groups[part]
        for block in gl.static_range(len(heads)):
            query, weight, query_scale = heads[block]
            subtotal = _score_rows_key_tile(
                query,
                weight,
                key,
                mfma_layout,
                query.shape[0] // 32,
                BLOCK_N,
                "mxfp4",
                query_scale,
                key_scales,
            )
            if block == 0:
                scores = subtotal
            else:
                scores += subtotal
        scores = scores * model_scale
        if NONFINITE_TO_NEG_INF:
            finite = (scores == scores) & (gl.abs(scores) != float("inf"))
            scores = gl.where(finite, scores, -float("inf"))
        positions = tile_start + columns
        gl.amd.cdna4.buffer_store(
            scores,
            ptr=logits,
            offsets=row_offsets[:, None] + positions[None, :],
            mask=positions[None, :] < ends[:, None],
        )


@gluon.jit
def _mxfp4_query_group(
    q,
    q_scales,
    weights,
    seq_len,
    row_ends,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    logits_stride,
    num_candidates,
    request_id,
    q_len_per_req,
    start: gl.constexpr,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    EXPLICIT_ROW_LENS: gl.constexpr,
):
    """Query operands and per-row store bounds for one power-of-two row tile."""
    # The head sum's layout: scores store from it.
    sum_layout: gl.constexpr = gl.sum(
        gl.reshape(
            gl.zeros([ROWS * 32, BLOCK_N], gl.float32, layout=mfma_layout),
            [ROWS, 32, BLOCK_N],
        ),
        axis=1,
    ).type.layout

    local_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, sum_layout))
    first_row = request_id * q_len_per_req + start
    row_valid = local_rows + start < q_len_per_req
    rows = first_row + local_rows
    if EXPLICIT_ROW_LENS:
        ends = gl.amd.cdna4.buffer_load(
            ptr=row_ends, offsets=rows, mask=row_valid, other=0
        ).to(gl.int32)
        ends = gl.minimum(gl.maximum(ends, 0), num_candidates)
    else:
        ends = gl.minimum(
            seq_len - (q_len_per_req - 1) + start + local_rows, num_candidates
        )
    ends = gl.where(row_valid, ends, 0)
    heads = ()
    for head in gl.static_range(0, NUM_HEADS, 32):
        heads += (
            _mxfp4_decode_query(
                q,
                weights,
                q_scales,
                first_row,
                q_len_per_req - start,
                head,
                stride_q_row,
                stride_q_head,
                stride_q_dim,
                stride_w_row,
                stride_w_head,
                stride_qs_row,
                stride_qs_head,
                mfma_layout,
                dot_a_layout,
                ROWS,
                HEAD_DIM,
            ),
        )
    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, sum_layout))
    return heads, rows * logits_stride, ends, columns


@gluon.jit
def _mxfp4_decode_rows(
    q,
    q_scales,
    index_k,
    index_k_scale,
    weights,
    seq_lens,
    row_ends,
    block_table,
    logits,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    block_table_stride,
    logits_stride,
    model_scale,
    num_candidates,
    q_len_per_req,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    EXPLICIT_ROW_LENS: gl.constexpr,
    NONFINITE_TO_NEG_INF: gl.constexpr,
):
    """``_multi_row_index_k_scores_body``'s mxfp4 decode scores, every operand
    except the head weights loaded straight into registers. Program
    ``(i, j)`` scores request ``i``'s tiles ``j``,
    ``j + P``, ... (``P`` programs per request): its first pages are known
    before the request's length, so their keys load alongside it. A page's id
    is a scalar load two tiles ahead of its keys; past the span both re-read
    the last page, and those scores are never stored."""
    tl.static_assert(BLOCK_N == PAGE_SIZE and HEAD_DIM == 128)
    request_id = gl.program_id(0)
    split = gl.program_id(1)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64],
        transposed=False,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=16
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=16
    )
    key_offsets = (
        gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, dot_b_layout))[None, :]
        * (HEAD_DIM // 2)
        + gl.arange(0, HEAD_DIM // 2, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    )
    scale_layout: gl.constexpr = _key_scale_layout(dot_b_layout, BLOCK_N, HEAD_DIM)
    scale_columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, scale_layout))
    programs = gl.num_programs(1)
    pages = block_table + request_id * block_table_stride
    last_page = num_candidates // PAGE_SIZE - 1
    key_0, words_0 = _mxfp4_decode_key_tile(
        index_k,
        index_k_scale,
        gl.load(pages + gl.minimum(split, last_page)),
        key_offsets,
        scale_columns,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
    )
    key_1, words_1 = _mxfp4_decode_key_tile(
        index_k,
        index_k_scale,
        gl.load(pages + gl.minimum(split + programs, last_page)),
        key_offsets,
        scale_columns,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
    )
    page_2 = gl.load(pages + gl.minimum(split + 2 * programs, last_page))
    page_3 = gl.load(pages + gl.minimum(split + 3 * programs, last_page))

    if EXPLICIT_ROW_LENS:
        seq_len = 0
        # Every lane holds all the rows' ends, so their max stays in registers.
        padded: gl.constexpr = 8 if ROWS == 6 else ROWS
        own: gl.constexpr = gl.BlockedLayout([padded], [64], [WARPS_M * WARPS_N], [0])
        own_rows = gl.arange(0, padded, layout=own)
        own_ends = gl.load(
            row_ends + request_id * q_len_per_req + own_rows,
            mask=own_rows < q_len_per_req,
            other=0,
        ).to(gl.int32)
        span_end = gl.max(gl.minimum(gl.maximum(own_ends, 0), num_candidates), axis=0)
    else:
        seq_len = gl.load(seq_lens + request_id).to(gl.int32)
        span_end = gl.maximum(gl.minimum(seq_len, num_candidates), 0)

    # Four waves split each page into two 32-key halves for a six-row tile.
    # Keep the four-row and two-row MFMA operands in registers and reuse each
    # half for both. This saves scoring two padding rows on every page.
    parts: gl.constexpr = ((0, 4), (4, 2)) if ROWS == 6 else ((0, ROWS),)
    groups = ()
    for part in gl.static_range(len(parts)):
        groups += (
            _mxfp4_query_group(
                q,
                q_scales,
                weights,
                seq_len,
                row_ends,
                stride_q_row,
                stride_q_head,
                stride_q_dim,
                stride_w_row,
                stride_w_head,
                stride_qs_row,
                stride_qs_head,
                logits_stride,
                num_candidates,
                request_id,
                q_len_per_req,
                parts[part][0],
                mfma_layout,
                dot_a_layout,
                NUM_HEADS,
                HEAD_DIM,
                parts[part][1],
                BLOCK_N,
                EXPLICIT_ROW_LENS,
            ),
        )
    tile_count = tl.cdiv(tl.cdiv(span_end, BLOCK_N) - split, programs)
    if tile_count <= 0:
        return

    scale_shifts = (
        gl.arange(0, HEAD_DIM // 32, layout=gl.SliceLayout(0, scale_layout))[None, :]
        * 8
    )
    # Three tiles a trip, so the key buffers rotate without moves.
    for tile in range(0, tile_count, 3):
        key_2, words_2 = _mxfp4_decode_key_tile(
            index_k,
            index_k_scale,
            page_2,
            key_offsets,
            scale_columns,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
        )
        page_4 = gl.load(pages + gl.minimum(split + (tile + 4) * programs, last_page))
        _mxfp4_decode_tile(
            groups,
            key_0,
            words_0,
            scale_shifts,
            logits,
            (split + tile * programs) * BLOCK_N,
            model_scale,
            mfma_layout,
            BLOCK_N,
            NONFINITE_TO_NEG_INF,
        )
        key_0, words_0 = _mxfp4_decode_key_tile(
            index_k,
            index_k_scale,
            page_3,
            key_offsets,
            scale_columns,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
        )
        page_2 = gl.load(pages + gl.minimum(split + (tile + 5) * programs, last_page))
        if tile + 1 < tile_count:
            _mxfp4_decode_tile(
                groups,
                key_1,
                words_1,
                scale_shifts,
                logits,
                (split + (tile + 1) * programs) * BLOCK_N,
                model_scale,
                mfma_layout,
                BLOCK_N,
                NONFINITE_TO_NEG_INF,
            )
        key_1, words_1 = _mxfp4_decode_key_tile(
            index_k,
            index_k_scale,
            page_4,
            key_offsets,
            scale_columns,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
        )
        page_3 = gl.load(pages + gl.minimum(split + (tile + 6) * programs, last_page))
        if tile + 2 < tile_count:
            _mxfp4_decode_tile(
                groups,
                key_2,
                words_2,
                scale_shifts,
                logits,
                (split + (tile + 2) * programs) * BLOCK_N,
                model_scale,
                mfma_layout,
                BLOCK_N,
                NONFINITE_TO_NEG_INF,
            )


@gluon.jit(
    launch_metadata=_fp8_index_k_launch_metadata,
    do_not_specialize=(
        "num_rows",
        "num_candidates",
        "q_len_per_req",
        "block_table_stride",
        "logits_stride",
        "work_target",
    ),
    do_not_specialize_on_alignment=("seq_lens", "block_table", "explicit_row_lens"),
)
def gluon_dsa_decode_topk_fp8_rows_gfx950(
    q,
    q_scales,
    index_k_fp8,
    index_k_scale,
    weights,
    seq_lens,
    block_table,
    logits,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    stride_qs_row,
    stride_qs_head,
    block_table_stride,
    logits_stride,
    model_scale,
    num_candidates,
    q_len_per_req,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    NUM_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    Q_FORMAT: gl.constexpr,
    USE_BUFFER_LOAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
    CHUNK_LOOP: gl.constexpr,
    explicit_row_lens=None,
    NONFINITE_TO_NEG_INF: gl.constexpr = False,
    work_target=0,
    BATCH_PAD: gl.constexpr = 0,
    RUN_CHUNK_N: gl.constexpr = 0,
    RUN_NUM_STAGES: gl.constexpr = 0,
):
    """Decode scorer over a scaled (fp8_scaled or mxfp4) paged plane.

    The grid and spans are ``gluon_dsa_decode_topk_bf16_gfx950``'s; pages
    are ``PAGE_STRIDE_BYTES`` apart, each its FP8 rows then their fp32
    scales. With ``CHUNK_LOOP`` the grid may have fewer programs per request
    than chunks: program ``(i, j)`` then scores the ``j``-th equal run of the
    chunks request ``i``'s rows fill; with ``RUN_CHUNK_N`` too, once a run
    would span a second chunk, the ``j``-th equal run of ``BLOCK_N`` tiles,
    scanned ``RUN_CHUNK_N`` slots a pass at ``RUN_NUM_STAGES``. With
    ``BATCH_PAD`` (at least the
    request count, ``explicit_row_lens`` given) the runs are one length over
    the batch, about ``work_target`` of them, taken in program order.

    ``Q_FORMAT`` is ``"fp8_e4m3"`` (FP32 ``q_scales[row, head]``, keys
    multiplied as E4M3), ``"mxfp4"`` (E2M1 ``q`` code bytes and one int32
    word of UE8M0 ``q_scales[row, head]``, over mxfp4 pages) or ``"bf16"``
    (``q_scales`` unused).
    With ``NONFINITE_TO_NEG_INF``, NaN and infinite scores are stored as
    -inf.
    """
    if (
        Q_FORMAT == "mxfp4"
        and USE_BUFFER_LOAD
        and USE_BUFFER_STORE
        and BLOCK_N == PAGE_SIZE
        and BATCH_PAD == 0
    ):
        _mxfp4_decode_rows(
            q,
            q_scales,
            index_k_fp8,
            index_k_scale,
            weights,
            seq_lens,
            seq_lens if explicit_row_lens is None else explicit_row_lens,
            block_table,
            logits,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            block_table_stride,
            logits_stride,
            model_scale,
            num_candidates,
            q_len_per_req,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            NUM_HEADS,
            HEAD_DIM,
            ROWS,
            BLOCK_N,
            WARPS_M,
            WARPS_N,
            explicit_row_lens is not None,
            NONFINITE_TO_NEG_INF,
        )
    else:
        _multi_row_index_k_scores_body(
            q,
            q_scales,
            index_k_fp8,
            index_k_scale,
            weights,
            block_table,
            seq_lens,
            seq_lens if explicit_row_lens is None else explicit_row_lens,
            seq_lens,
            block_table,
            logits,
            num_rows,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            stride_qs_row,
            stride_qs_head,
            block_table_stride,
            logits_stride,
            model_scale,
            num_candidates,
            q_len_per_req,
            PAGE_SIZE,
            NUM_HEADS,
            HEAD_DIM,
            ROWS,
            BLOCK_N,
            CHUNK_N,
            WARPS_M,
            WARPS_N,
            NUM_STAGES,
            True,
            PAGE_STRIDE_BYTES,
            True,
            Q_FORMAT,
            USE_BUFFER_LOAD,
            USE_BUFFER_STORE,
            CHUNK_LOOP,
            ROW_RELATIVE=False,
            EXPLICIT_ROW_LENS=explicit_row_lens is not None,
            NONFINITE_TO_NEG_INF=NONFINITE_TO_NEG_INF,
            work_target=work_target,
            BATCH_PAD=BATCH_PAD,
            RUN_CHUNK_N=RUN_CHUNK_N,
            RUN_NUM_STAGES=RUN_NUM_STAGES,
        )
