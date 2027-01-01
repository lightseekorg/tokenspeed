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

"""Use the regular FP8 matrix scorer over compact owned Index-K pages."""

import torch
from tokenspeed_kernel_amd._triton import triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
    _BF16_DECODE_CHUNK_N,
    _BF16_DECODE_NUM_STAGES,
    _BF16_DECODE_NUM_WARPS,
    _BF16_PREFILL_BLOCK_N,
    _BF16_PREFILL_CHUNK_N,
    _BF16_PREFILL_NUM_STAGES,
    _BF16_PREFILL_NUM_WARPS,
    _BF16_PREFILL_ROWS,
    _BF16_PREFILL_WAVES_PER_EU,
    _FP8_ROWS_DECODE_NUM_STAGES,
    _FP8_ROWS_PREFILL_TILES,
    _MULTI_ROW_SCORES_LLVM_CL_OPTS,
    _ROWS_Q_FORMATS,
    _check_fp8_rows_scorer_inputs,
    _check_standard_decode_metadata,
    _device_compute_units,
    _fp8_rows_buffer_load,
    _fp8_rows_decode_shape,
    _fp8_rows_decode_splits,
    _rows_head_dim,
    _scaled_index_k_views,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (
    gluon_dsa_decode_topk_fp8_rows_gfx950,
    gluon_dsa_owned_prefill_topk_fp8_rows_gfx950,
)

# Below this many rows a launch is decode-sized; the one-row scorer keeps it.
_PREFILL_MIN_ROWS = 64
# Decode groups of 3 to 64 requests split their spans into runs of one length
# over the batch, as the longest context is often several times the mean.
_BALANCE_MIN_REQUESTS = 3
_BALANCE_SMALL_BATCH = 16
_BALANCE_MAX_REQUESTS = 64
# MXFP4 verify groups share two programs per CU, at least 16 per request.
_MXFP4_GROUP_PROGRAMS_PER_CU = 2
_MXFP4_GROUP_MIN_SPLITS = 16


def _scores_prefill_rows(rows: int, requests: int | None, heads: int) -> bool:
    """Whether one-row groups score through the multi-row prefill scorer.

    It shares each key tile across a block of rows, so it pays off once the
    launch's requests average at least a block of rows each; decode rows,
    one per request, keep the one-row scorer.
    """
    if requests is None or rows < _PREFILL_MIN_ROWS:
        return False
    return rows >= _BF16_PREFILL_ROWS[heads] * max(requests, 1)


def _launch_prefill_rows(
    q,
    q_scales,
    weights,
    index_k_cache,
    pages,
    lengths,
    query_requests,
    logits,
    page_size,
    softmax_scale,
    page_stride,
    index_k_format,
):
    rows, width = logits.shape
    if query_requests.shape != (rows,) or query_requests.dtype != torch.int32:
        raise ValueError("owned-page prefill rows need one int32 request per row")
    if pages.nbytes >= 2**31:
        raise ValueError("owned-page prefill pages must fit int32 offsets")
    rows_per_program = _BF16_PREFILL_ROWS[q.shape[1]]
    block_n, chunk_n = _FP8_ROWS_PREFILL_TILES.get(
        q.shape[1], (_BF16_PREFILL_BLOCK_N, _BF16_PREFILL_CHUNK_N)
    )
    grid = (triton.cdiv(rows, rows_per_program), triton.cdiv(width, chunk_n))
    gluon_dsa_owned_prefill_topk_fp8_rows_gfx950[grid](
        q,
        q_scales,
        *_scaled_index_k_views(index_k_cache, index_k_format),
        weights,
        query_requests,
        lengths,
        pages,
        logits,
        rows,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        q_scales.stride(0),
        q_scales.stride(1),
        pages.stride(0),
        logits.stride(0),
        float(softmax_scale),
        width,
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=page_stride,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=_rows_head_dim(q),
        ROWS=rows_per_program,
        BLOCK_N=block_n,
        CHUNK_N=chunk_n,
        WARPS_M=_BF16_PREFILL_NUM_WARPS,
        WARPS_N=1,
        NUM_STAGES=_BF16_PREFILL_NUM_STAGES,
        Q_FORMAT=_ROWS_Q_FORMATS[q.dtype],
        USE_BUFFER_LOAD=_fp8_rows_buffer_load(index_k_cache),
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=_BF16_PREFILL_NUM_WARPS,
        waves_per_eu=_BF16_PREFILL_WAVES_PER_EU,
        llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
    )
    return logits


def _owned_query_group_metadata(q, pages, lengths, query_group_size):
    """Validate the dense plan before forming its strided per-request view:
    every request's page list, its last row's."""
    if not 1 <= query_group_size <= 8:
        raise ValueError(
            "owned-page query groups must contain one to eight verify rows"
        )
    if q.shape[0] % query_group_size:
        raise ValueError("owned-page query groups must be complete")
    if pages.shape[0] != q.shape[0] or lengths.numel() != q.shape[0]:
        raise ValueError("owned-page metadata must cover every query row")
    _check_standard_decode_metadata(q, lengths, pages, 1)
    return pages[query_group_size - 1 :: query_group_size]


def launch_gluon_dsa_index_candidates_gfx950(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
    query_group_size: int,
    query_requests: torch.Tensor | None,
    request_count: int | None,
    index_k_format: str = "fp8_scaled",
    warm_variants: bool = False,
) -> torch.Tensor:
    """Score compact pages with the exact regular-serving native arithmetic.

    Pages and visible lengths are per query. Consecutive query groups belong
    to the same request and their compact page lists are increasing prefixes
    of the final row's list. That last list is the group's union; every row
    retains its own runtime visible length. Thus appended foreign tokens do
    not remove owned keys, and four verify rows can share each key tile.
    Only each row's valid prefix is written, NaN and infinite scores as
    -inf. The tail is uninitialized. BF16 queries take no ``q_scales``.

    ``query_requests`` (each row's request, int32) and ``request_count``
    (how many the rows may belong to) let prefill-sized one-row groups share
    key tiles across a block of rows: every row's list is a prefix of a later
    row's of its request, as causal windows' are. The scores are the same.
    ``warm_variants`` also compiles, without launching, the decode scorer's
    binaries for the other group sizes and request counts (startup warmup).
    """
    page_stride = _check_fp8_rows_scorer_inputs(
        q, q_scales, weights, index_k_cache, page_size, index_k_format
    )
    q_fp8 = q.dtype != torch.bfloat16
    if q_scales is None:
        # The head weights stand in for a BF16 query's unused scales.
        q_scales = weights
    table = _owned_query_group_metadata(q, pages, lengths, query_group_size)
    requests = table.shape[0]
    if any(value.nbytes >= 2**31 for value in (q, q_scales, weights, lengths)):
        raise ValueError("owned-page query buffers must fit int32 offsets")
    width = pages.shape[1] * page_size
    if width < 1:
        raise ValueError("owned-page metadata needs positive column capacity")
    logits = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    if not q.shape[0]:
        return logits
    if (
        query_requests is not None
        and query_group_size == 1
        and _scores_prefill_rows(q.shape[0], request_count, q.shape[1])
    ):
        return _launch_prefill_rows(
            q,
            q_scales,
            weights,
            index_k_cache,
            pages,
            lengths,
            query_requests,
            logits,
            page_size,
            softmax_scale,
            page_stride,
            index_k_format,
        )
    rows = triton.next_power_of_2(query_group_size)
    waves = _fp8_rows_decode_shape(rows, q.shape[1], q_fp8=q_fp8)[-1]
    chunks = triton.cdiv(width, _BF16_DECODE_CHUNK_N)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    mxfp4_groups = index_k_format == "mxfp4" and query_group_size > 1
    if mxfp4_groups:
        # Each program scans its share of the request's live span, so the
        # grid follows the GPU, not the compact list's width.
        # Rounding up leaves a partial third round of programs on the
        # critical path when the batch does not divide the two rounds.
        programs = _MXFP4_GROUP_PROGRAMS_PER_CU * _device_compute_units(device_index)
        splits = min(chunks, max(_MXFP4_GROUP_MIN_SPLITS, programs // requests))
    else:
        splits = _fp8_rows_decode_splits(requests, chunks, waves, q.device)
    grid, work_target, batch_pad = (requests, splits), 0, 0
    if (
        splits < chunks
        and _BALANCE_MIN_REQUESTS <= requests <= _BALANCE_MAX_REQUESTS
        and not mxfp4_groups
    ):
        # About one run per resident program, each program working out its
        # run; rounding up each request's last run adds at most one run per
        # request. One binary serves each bucket of request counts.
        work_target = _device_compute_units(device_index) * waves
        grid = (requests, triton.cdiv(work_target, requests) + 1)
        batch_pad = (
            _BALANCE_SMALL_BATCH
            if requests <= _BALANCE_SMALL_BATCH
            else _BALANCE_MAX_REQUESTS
        )
    args = (
        q,
        q_scales,
        *_scaled_index_k_views(index_k_cache, index_k_format),
        weights,
        # Request lengths, unread: explicit_row_lens bounds every row.
        lengths,
        table,
        logits,
        q.shape[0],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        q_scales.stride(0),
        q_scales.stride(1),
        table.stride(0),
        logits.stride(0),
        float(softmax_scale),
        width,
        query_group_size,
    )

    # The register scorer splits wide 32-head windows over both MFMA axes.
    # Five and six rows share a four-plus-two tile. At 64 heads its extra
    # register pressure slows short windows, so keep the normal tiles.
    use_buffer_load = _fp8_rows_buffer_load(index_k_cache)
    use_buffer_store = logits.nbytes < 2**31
    split_keys = (
        index_k_format == "mxfp4"
        and q.shape[1] == 32
        and use_buffer_load
        and use_buffer_store
    )
    if split_keys and 5 <= query_group_size <= 6:
        rows = 6

    def options(rows, chunk_loop, batch_pad):
        warps_m, warps_n, block_n, waves = _fp8_rows_decode_shape(
            rows, q.shape[1], q_fp8=q_fp8
        )
        if split_keys and rows >= 6:
            warps_m, warps_n = 2, 2
        return dict(
            PAGE_SIZE=page_size,
            PAGE_STRIDE_BYTES=page_stride,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=_rows_head_dim(q),
            ROWS=rows,
            BLOCK_N=block_n,
            CHUNK_N=_BF16_DECODE_CHUNK_N,
            WARPS_M=warps_m,
            WARPS_N=warps_n,
            NUM_STAGES=(
                _FP8_ROWS_DECODE_NUM_STAGES if q_fp8 else _BF16_DECODE_NUM_STAGES
            ),
            Q_FORMAT=_ROWS_Q_FORMATS[q.dtype],
            USE_BUFFER_LOAD=use_buffer_load,
            USE_BUFFER_STORE=use_buffer_store,
            CHUNK_LOOP=chunk_loop,
            explicit_row_lens=lengths,
            NONFINITE_TO_NEG_INF=True,
            work_target=work_target,
            BATCH_PAD=batch_pad,
            num_warps=_BF16_DECODE_NUM_WARPS,
            waves_per_eu=waves,
            llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
        )

    if warm_variants:
        balanced_pads = (_BALANCE_SMALL_BATCH, _BALANCE_MAX_REQUESTS)
        row_tiles = (1, 2, 4, 6, 8) if split_keys else (1, 2, 4, 8)
        for group_rows in row_tiles:
            # mxfp4 groups never balance runs over the batch.
            pads = () if index_k_format == "mxfp4" and group_rows > 1 else balanced_pads
            for loop, pad in ((False, 0), (True, 0), *((True, pad) for pad in pads)):
                gluon_dsa_decode_topk_fp8_rows_gfx950.warmup(
                    *args, grid=grid, **options(group_rows, loop, pad)
                )
    gluon_dsa_decode_topk_fp8_rows_gfx950[grid](
        *args, **options(rows, splits < chunks, batch_pad)
    )
    return logits
