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

"""GLM-5.3-Flash KPool decode selection for gfx950.

One launch scores every decode row of the batch against its request's pooled
index keys, the DSA decode top-k selects each row's pools from those scores,
and one launch expands the selected pools to FlatKV slots (see the AMD ops
README, "gfx950 KPool decode selection").
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
    _MULTI_CTA_BLOCK_N,
    _MULTI_CTA_MAX_ROWS,
    _MULTI_CTA_WIDE_BLOCK_N,
    _MULTI_CTA_WIDE_MIN_ROWS,
    _dsa_multi_cta_topk,
    _dsa_oneblock_topk_indices,
    _oneblock_launch_plan,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (
    _add_i32,
    _request_lanes_layout,
    _score_rows_key_tile,
)

__all__ = [
    "launch_gluon_kpool_decode_candidates_gfx950",
    "launch_gluon_kpool_decode_logits_gfx950",
    "launch_gluon_kpool_decode_topk_gfx950",
]

# Keys copied per pipeline stage, whole index pages: two 32-key MFMA columns.
_TILE_KEYS = 64
_NUM_STAGES = 4
# Page ids a program stages in LDS per pass over its run.
_RUN_PAGES = 512
_EXPAND_NUM_WARPS = 4


class _ScorerShape(NamedTuple):
    warps_m: int
    warps_n: int
    programs_per_cu: int


def _scorer_shape(rows: int) -> _ScorerShape:
    """Warps over a request's query rows (each a 32-head MFMA block) and over a
    tile's keys, and programs per CU; a warp never splits one row's heads.

    Up to four rows, four warps take two rows by two 32-key halves, two
    programs a CU. Eight rows (K5 verify pads six to eight) take eight warps of
    two rows each, one program a CU: four warps of four rows spill and run
    about twice as long.
    """
    if rows <= 4:
        warps_m = min(rows, 2)
        return _ScorerShape(warps_m, 4 // warps_m, 2)
    return _ScorerShape(4, 2, 1)


@cache
def _device_compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


@gluon.jit
def _copy_key_tile(
    index_k_fp8,
    index_k_scale,
    key_shared,
    scale_shared,
    ids_shared,
    stage,
    tile_page,
    count,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    TILE_PAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Copy the keys and FP32 scales of run pages ``[tile_page, tile_page +
    TILE_PAGES)`` into LDS ``stage`` as one async copy group.

    Pages at or past ``count`` copy the run's last page again rather than
    being masked: a masked global copy branches, so a group of masked lanes
    would issue no loads and the in-order wait counts of later groups would
    no longer cover it. Their scores are never stored.
    """
    TILE_KEYS: gl.constexpr = TILE_PAGES * PAGE_SIZE
    # A lane copies 16 contiguous bytes of one key row.
    key_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[16, 1],
        threads_per_warp=[HEAD_DIM // 16, 64 // (HEAD_DIM // 16)],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    keys = gl.arange(0, TILE_KEYS, layout=gl.SliceLayout(0, key_layout))
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, key_layout))
    pages = ids_shared.gather(
        gl.minimum(tile_page + keys // PAGE_SIZE, count - 1), axis=0
    )
    # Pages of a large arena lie past 2 GiB: 64-bit addresses per lane.
    rows = pages.to(gl.int64) * PAGE_STRIDE_BYTES + (keys % PAGE_SIZE) * HEAD_DIM
    gl.amd.cdna4.async_copy.global_load_to_shared(
        key_shared.index(stage), index_k_fp8 + (rows[None, :] + dims[:, None])
    )
    scale_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    scale_keys = gl.arange(0, TILE_KEYS, layout=scale_layout)
    scale_pages = ids_shared.gather(
        gl.minimum(tile_page + scale_keys // PAGE_SIZE, count - 1), axis=0
    )
    scale_rows = (
        scale_pages.to(gl.int64) * (PAGE_STRIDE_BYTES // 4)
        + (PAGE_SIZE * HEAD_DIM) // 4
        + scale_keys % PAGE_SIZE
    )
    gl.amd.cdna4.async_copy.global_load_to_shared(
        scale_shared.index(stage), index_k_scale + scale_rows
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _issue_request_queries(
    q,
    weights,
    request,
    q_len_per_req,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    mfma_layout: gl.constexpr,
    ROWS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Issue the loads of ``request``'s query rows (MFMA row ``m`` is query
    row ``m // 32``, head ``m % 32``) and their head weights, unconverted.

    Every program of a request reads the same rows, so the loads keep the
    default cache policy and the request's programs share them in L2.
    Padding rows (``q_len_per_req`` to ``ROWS``) read the request's last row
    rather than being masked: a masked load is followed by a select that
    waits on it, and their scores are never stored.
    """
    layout_q: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16],
        threads_per_warp=[64 // (HEAD_DIM // 16), HEAD_DIM // 16],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, layout_q))
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, layout_q))
    q_rows = request * q_len_per_req + gl.minimum(m // 32, q_len_per_req - 1)
    query = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            q_rows[:, None] * stride_q_row
            + (m[:, None] % 32) * stride_q_head
            + dims[None, :] * stride_q_dim
        ).to(gl.int32),
    )
    w_m = gl.arange(0, ROWS * 32, layout=gl.SliceLayout(1, mfma_layout))
    w_rows = request * q_len_per_req + gl.minimum(w_m // 32, q_len_per_req - 1)
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights,
        offsets=(w_rows * stride_w_row + (w_m % 32) * stride_w_head).to(gl.int32),
    )
    return query, head_weights


@gluon.jit
def _copy_first_tiles(
    index_k_fp8,
    index_k_scale,
    key_shared,
    scale_shared,
    ids_shared,
    count,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    TILE_PAGES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Start the copies of a chunk's first ``NUM_STAGES - 1`` tiles."""
    for prologue in gl.static_range(NUM_STAGES - 1):
        _copy_key_tile(
            index_k_fp8,
            index_k_scale,
            key_shared,
            scale_shared,
            ids_shared,
            prologue,
            prologue * TILE_PAGES,
            count,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
            TILE_PAGES,
            NUM_WARPS,
        )


@gluon.jit
def _score_chunk(
    query,
    head_weights,
    index_k_fp8,
    index_k_scale,
    logits,
    key_shared,
    scale_shared,
    ids_shared,
    chunk_begin,
    chunk_end,
    ends,
    row_offsets,
    model_scale,
    split_index,
    split_count,
    mfma_layout: gl.constexpr,
    sum_layout: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    TILE_PAGES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score the part pages ``[chunk_begin, chunk_end)``, whose page ids are
    in LDS and whose first ``NUM_STAGES - 1`` tile copies are in flight."""
    TILE_KEYS: gl.constexpr = TILE_PAGES * PAGE_SIZE
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    columns = gl.arange(0, TILE_KEYS, layout=gl.SliceLayout(0, sum_layout))
    count = chunk_end - chunk_begin
    tiles = gl.cdiv(count, TILE_PAGES)
    for step in range(0, tiles):
        stage = step % NUM_STAGES
        # One copy group per iteration, empty or not, keeps NUM_STAGES - 2 in flight.
        gl.amd.cdna4.async_copy.wait_group(NUM_STAGES - 2)
        key = key_shared.index(stage).load(layout=dot_b_layout)
        key_scales = scale_shared.index(stage).load(
            layout=gl.SliceLayout(0, sum_layout)
        )
        ahead = step + NUM_STAGES - 1
        _copy_key_tile(
            index_k_fp8,
            index_k_scale,
            key_shared,
            scale_shared,
            ids_shared,
            ahead % NUM_STAGES,
            ahead * TILE_PAGES,
            count,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
            TILE_PAGES,
            NUM_WARPS,
        )
        scores = _score_rows_key_tile(
            query,
            head_weights,
            key.to(gl.bfloat16),
            mfma_layout,
            ROWS,
            TILE_KEYS,
            "bf16",
        )
        # Positive key scales and the model scale apply after the head sum.
        scores = scores * model_scale * key_scales[None, :]
        # Part pool c is pool p of index page split_index + (c // PAGE_SIZE)
        # * split_count.
        part_pools = (chunk_begin + step * TILE_PAGES) * PAGE_SIZE + columns
        part_pages = part_pools // PAGE_SIZE
        pools = (split_index + part_pages * split_count) * PAGE_SIZE + (
            part_pools - part_pages * PAGE_SIZE
        )
        # Columns past the chunk hold another page's keys (see _copy_key_tile).
        in_run = part_pools < chunk_end * PAGE_SIZE
        valid = (pools[None, :] < ends[:, None]) & in_run[None, :]
        output_offsets = row_offsets[:, None] + part_pools[None, :].to(gl.int64)
        if USE_BUFFER_STORE:
            gl.amd.cdna4.buffer_store(
                scores, ptr=logits, offsets=output_offsets.to(gl.int32), mask=valid
            )
        else:
            gl.store(logits + output_offsets, scores, mask=valid)
    # Drain the empty groups issued past the chunk.
    gl.amd.cdna4.async_copy.wait_group(0)


@gluon.jit
def _score_request_pages(
    q,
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
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_pools,
    split_index,
    split_count,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    POOL_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    TILE_PAGES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    RUN_PAGES: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score the part's pages ``[page_begin, page_end)`` of ``request`` (part
    page ``i`` is index page ``split_index + i * split_count``) for all its
    rows: each page is copied once into LDS and serves every row of the
    request."""
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    TILE_KEYS: gl.constexpr = TILE_PAGES * PAGE_SIZE
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=False,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    sum_layout: gl.constexpr = gl.sum(
        gl.reshape(
            gl.zeros([ROWS * 32, TILE_KEYS], gl.float32, layout=mfma_layout),
            [ROWS, 32, TILE_KEYS],
        ),
        axis=1,
    ).type.layout
    local_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, sum_layout))
    # Row j of a request sees the complete pools of its first
    # seq_len - (q_len - 1) + j tokens.
    ends = gl.maximum(seq_len - (q_len_per_req - 1) + local_rows, 0) // POOL_SIZE
    ends = gl.minimum(ends, max_pools)
    ends = gl.where(local_rows < q_len_per_req, ends, 0)
    row_offsets = (request * q_len_per_req + local_rows).to(gl.int64) * logits_stride

    # The queries go out first and arrive while the page ids are loaded; the
    # in-order load counter then waits for neither again.
    query, head_weights = _issue_request_queries(
        q,
        weights,
        request,
        q_len_per_req,
        stride_q_row,
        stride_q_head,
        stride_q_dim,
        stride_w_row,
        stride_w_head,
        mfma_layout,
        ROWS,
        HEAD_DIM,
        NUM_WARPS,
    )
    pages = block_table + request.to(gl.int64) * block_table_stride
    # Page ids reach the copies through LDS: a VMEM page-id load would share the
    # in-order vmcnt with the key copies and drain the pipeline on every wait.
    id_layout: gl.constexpr = gl.BlockedLayout(
        [RUN_PAGES // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    id_offsets = gl.arange(0, RUN_PAGES, layout=id_layout)
    first_end = gl.minimum(page_begin + RUN_PAGES, page_end)
    ids_shared.store(
        gl.load(
            pages + split_index + (page_begin + id_offsets) * split_count,
            mask=page_begin + id_offsets < first_end,
            other=0,
        )
    )
    _copy_first_tiles(
        index_k_fp8,
        index_k_scale,
        key_shared,
        scale_shared,
        ids_shared,
        first_end - page_begin,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
        TILE_PAGES,
        NUM_STAGES,
        NUM_WARPS,
    )
    query = gl.convert_layout(query, dot_a_layout)
    head_weights = head_weights.to(gl.float32)
    _score_chunk(
        query,
        head_weights,
        index_k_fp8,
        index_k_scale,
        logits,
        key_shared,
        scale_shared,
        ids_shared,
        page_begin,
        first_end,
        ends,
        row_offsets,
        model_scale,
        split_index,
        split_count,
        mfma_layout,
        sum_layout,
        PAGE_SIZE,
        PAGE_STRIDE_BYTES,
        HEAD_DIM,
        ROWS,
        TILE_PAGES,
        NUM_STAGES,
        NUM_WARPS,
        USE_BUFFER_STORE,
    )
    # A run past one LDS buffer of page ids takes it in further chunks.
    for chunk_begin in range(first_end, page_end, RUN_PAGES):
        chunk_end = gl.minimum(chunk_begin + RUN_PAGES, page_end)
        ids_shared.store(
            gl.load(
                pages + split_index + (chunk_begin + id_offsets) * split_count,
                mask=chunk_begin + id_offsets < chunk_end,
                other=0,
            )
        )
        _copy_first_tiles(
            index_k_fp8,
            index_k_scale,
            key_shared,
            scale_shared,
            ids_shared,
            chunk_end - chunk_begin,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
            TILE_PAGES,
            NUM_STAGES,
            NUM_WARPS,
        )
        _score_chunk(
            query,
            head_weights,
            index_k_fp8,
            index_k_scale,
            logits,
            key_shared,
            scale_shared,
            ids_shared,
            chunk_begin,
            chunk_end,
            ends,
            row_offsets,
            model_scale,
            split_index,
            split_count,
            mfma_layout,
            sum_layout,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            HEAD_DIM,
            ROWS,
            TILE_PAGES,
            NUM_STAGES,
            NUM_WARPS,
            USE_BUFFER_STORE,
        )


@gluon.jit
def _part_pools(pools, split_index, split_count, PAGE_SIZE: gl.constexpr):
    """How many of a row's first ``pools`` pools lie on index pages
    ``split_index, split_index + split_count, ...``: whole pages before the
    boundary page, then its pools when the part holds it."""
    boundary = pools // PAGE_SIZE
    whole = gl.where(
        boundary > split_index, gl.cdiv(boundary - split_index, split_count), 0
    )
    holds_boundary = (boundary >= split_index) & (
        (boundary - split_index) % split_count == 0
    )
    return whole * PAGE_SIZE + gl.where(holds_boundary, pools - boundary * PAGE_SIZE, 0)


@gluon.jit
def _request_runs(request_tiles, programs):
    """Split each request's tiles into runs of one batch-wide length.

    Returns the run length in tiles and each request's run count. The length
    is the shortest whose runs fit ``programs``: each request rounds its
    last run up, so it lies between ``cdiv(total, programs)`` and
    ``cdiv(total, programs - busy)`` for ``busy`` nonempty requests, and a
    few halvings find it. A batch of more nonempty requests than programs
    takes one run a request (its longest request's tiles), and programs
    stride over the runs.
    """
    total = gl.sum(request_tiles, 0)
    busy = gl.sum((request_tiles > 0).to(gl.int32), 0)
    longest = gl.max(request_tiles, 0)
    low = gl.maximum(gl.cdiv(total, programs), 1)
    high = gl.where(
        busy < programs, gl.cdiv(total, gl.maximum(programs - busy, 1)), longest
    )
    high = gl.maximum(gl.minimum(high, longest), low)
    while low < high:
        middle = (low + high) // 2
        fits = gl.sum(gl.cdiv(request_tiles, middle), 0) <= programs
        high = gl.where(fits, middle, high)
        low = gl.where(fits, low, middle + 1)
    return low, gl.cdiv(request_tiles, low)


def _kpool_decode_launch_metadata(grid, kernel, args):
    seq_lens = args["seq_lens"]
    q_len = args["q_len_per_req"]
    pool_size = args["POOL_SIZE"]
    head_dim = args["HEAD_DIM"]
    if torch.cuda.is_current_stream_capturing():
        pools = seq_lens.numel() * args["max_pools"]
    else:
        pools = (
            int(
                (seq_lens.clamp_min(0).to(torch.int64) // pool_size)
                .clamp_max(args["max_pools"])
                .sum()
            )
            // args["split_count"]
        )
    return {
        "name": kernel.name,
        "flops16": 2 * q_len * pools * 32 * head_dim,
        # Pooled keys and scales, then the logits.
        "bytes": pools * (head_dim + 4) + q_len * pools * 4,
    }


@gluon.jit(
    launch_metadata=_kpool_decode_launch_metadata,
    do_not_specialize=(
        "num_requests",
        "block_table_stride",
        "logits_stride",
        "max_pools",
        "q_len_per_req",
        "split_index",
        "split_count",
    ),
    do_not_specialize_on_alignment=("seq_lens", "block_table"),
)
def gluon_kpool_decode_topk_gfx950(
    q,
    index_k_fp8,
    index_k_scale,
    weights,
    seq_lens,
    block_table,
    logits,
    row_pools,
    num_requests,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_w_row,
    stride_w_head,
    block_table_stride,
    logits_stride,
    model_scale,
    max_pools,
    q_len_per_req,
    split_index,
    split_count,
    PAGE_SIZE: gl.constexpr,
    PAGE_STRIDE_BYTES: gl.constexpr,
    POOL_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    TILE_PAGES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    RUN_PAGES: gl.constexpr,
    BATCH_PAD: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
):
    """Score the KPool decode rows of a batch against their requests' pages.

    Launch on a 1-D grid sized to the GPU, ``ROWS >= q_len_per_req`` and
    ``BATCH_PAD >= num_requests`` (a power of two, at least 64). Request ``r``
    has ``P = min(seq_lens[r] // POOL_SIZE, max_pools)`` complete pools; part
    ``split_index`` of ``split_count`` takes its index pages ``split_index,
    split_index + split_count, ...``, part page ``i`` holding part pools ``i *
    PAGE_SIZE ...``. Each request's part pages split into runs of one
    batch-wide length (``_request_runs``), so a long request takes more
    programs rather than longer ones and no run crosses a request; program
    ``p`` takes runs ``p, p + programs, ...``. A program copies each page (16
    FP8 key rows, then their FP32 scales, ``PAGE_STRIDE_BYTES`` apart) into
    LDS once and multiplies it against all the request's rows. Row ``j`` of request ``r``
    sees pools below ``(seq_lens[r] - (q_len_per_req - 1) + j) //
    POOL_SIZE``, a prefix of the part's pools; it writes ``logits[r *
    q_len_per_req + j, c]`` for its visible part pools ``c`` and nothing else,
    and program 0 writes its visible part pool count to ``row_pools``.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(BATCH_PAD % 64 == 0, "requests fill whole lanes")
    request_layout: gl.constexpr = _request_lanes_layout(BATCH_PAD, NUM_WARPS)
    requests = gl.arange(0, BATCH_PAD, layout=request_layout)
    request_lens = gl.load(
        seq_lens + requests, mask=requests < num_requests, other=0
    ).to(gl.int32)
    request_pools = gl.minimum(gl.maximum(request_lens, 0) // POOL_SIZE, max_pools)
    # A request's last row sees all its part's pages.
    request_pages = gl.cdiv(
        _part_pools(request_pools, split_index, split_count, PAGE_SIZE), PAGE_SIZE
    )
    run_tiles, request_runs = _request_runs(
        gl.cdiv(request_pages, TILE_PAGES), gl.num_programs(0)
    )
    request_last = gl.associative_scan(request_runs, 0, _add_i32)
    runs = gl.max(request_last, 0)

    if gl.program_id(0) == 0:
        rows_layout: gl.constexpr = gl.BlockedLayout(
            [1, ROWS], [64, 1], [NUM_WARPS, 1], [1, 0]
        )
        lane_requests = gl.arange(0, BATCH_PAD, layout=gl.SliceLayout(1, rows_layout))
        lane_rows = gl.arange(0, ROWS, layout=gl.SliceLayout(0, rows_layout))
        lens = gl.load(
            seq_lens + lane_requests, mask=lane_requests < num_requests, other=0
        ).to(gl.int32)
        row_ends = (
            gl.maximum(lens[:, None] - (q_len_per_req - 1) + lane_rows[None, :], 0)
            // POOL_SIZE
        )
        row_ends = gl.minimum(row_ends, max_pools)
        rows = lane_requests[:, None] * q_len_per_req + lane_rows[None, :]
        gl.store(
            row_pools + rows,
            _part_pools(row_ends, split_index, split_count, PAGE_SIZE),
            mask=(lane_requests[:, None] < num_requests)
            & (lane_rows[None, :] < q_len_per_req),
        )

    TILE_KEYS: gl.constexpr = TILE_PAGES * PAGE_SIZE
    key_shared = gl.allocate_shared_memory(
        index_k_fp8.type.element_ty,
        [NUM_STAGES, HEAD_DIM, TILE_KEYS],
        # XOR-swizzled 16-byte chunks spread 16 consecutive keys over all LDS banks.
        layout=gl.SwizzledSharedLayout(
            vec=16, per_phase=1, max_phase=HEAD_DIM // 16, order=[0, 1]
        ),
    )
    scale_shared = gl.allocate_shared_memory(
        index_k_scale.type.element_ty,
        [NUM_STAGES, TILE_KEYS],
        layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )
    ids_shared = gl.allocate_shared_memory(
        gl.int32,
        [RUN_PAGES],
        layout=gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )
    for run in range(gl.program_id(0), runs, gl.num_programs(0)):
        request = gl.sum((request_last <= run).to(gl.int32), 0)
        mine = requests == request
        first = gl.sum(gl.where(mine, request_last - request_runs, 0), 0)
        pages = gl.sum(gl.where(mine, request_pages, 0), 0)
        page_begin = (run - first) * run_tiles * TILE_PAGES
        _score_request_pages(
            q,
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
            gl.minimum(page_begin + run_tiles * TILE_PAGES, pages),
            gl.sum(gl.where(mine, request_lens, 0), 0),
            q_len_per_req,
            stride_q_row,
            stride_q_head,
            stride_q_dim,
            stride_w_row,
            stride_w_head,
            block_table_stride,
            logits_stride,
            model_scale,
            max_pools,
            split_index,
            split_count,
            PAGE_SIZE,
            PAGE_STRIDE_BYTES,
            POOL_SIZE,
            HEAD_DIM,
            ROWS,
            WARPS_M,
            WARPS_N,
            TILE_PAGES,
            NUM_STAGES,
            RUN_PAGES,
            USE_BUFFER_STORE,
        )


# A mixed batch's decode rows write slices of the forward's top-k workspaces
# at its first decode row; rows of the odd-width output are unaligned anyway.
@gluon.jit(
    do_not_specialize=("block_table_stride", "block_table_cols", "q_len_per_req"),
    do_not_specialize_on_alignment=("out", "lens_out", "seq_lens", "block_table"),
)
def gluon_kpool_decode_topk_expand_gfx950(
    out,
    lens_out,
    pool_indices,
    seq_lens,
    block_table,
    block_table_stride,
    block_table_cols,
    q_len_per_req,
    out_stride: gl.constexpr,
    pool_indices_stride: gl.constexpr,
    KV_PAGE_SIZE: gl.constexpr,
    POOL_SIZE: gl.constexpr,
    TOPK_POOLS: gl.constexpr,
    OUT_COLS: gl.constexpr,
    APPEND_TAIL: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Expand one decode row's selected pools to global FlatKV slots.

    Row ``r * q_len_per_req + j`` sees ``n = seq_lens[r] - (q_len_per_req - 1)
    + j`` tokens and ``P = n // POOL_SIZE`` complete pools. Column ``c`` holds
    raw token ``pool * POOL_SIZE + c % POOL_SIZE`` of rank ``c // POOL_SIZE``'s
    pool: pool ``rank`` itself when ``P <= TOPK_POOLS``, else
    ``pool_indices[row, rank]``. With ``APPEND_TAIL`` the row's last
    ``n % POOL_SIZE`` tokens follow. Invalid columns hold -1; ``lens_out``
    counts the valid ones.
    """
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    row = gl.program_id(0)
    request = row // q_len_per_req
    seq_len = gl.load(seq_lens + request).to(gl.int32)
    visible = gl.maximum(
        seq_len - (q_len_per_req - 1) + (row - request * q_len_per_req), 0
    )
    num_pools = visible // POOL_SIZE
    tail_count = visible - num_pools * POOL_SIZE
    history_len = gl.minimum(num_pools, TOPK_POOLS) * POOL_SIZE
    select_all = num_pools <= TOPK_POOLS
    table = block_table + request.to(gl.int64) * block_table_stride
    count = gl.zeros([BLOCK], gl.int32, layout=layout)
    for start in gl.static_range(0, OUT_COLS, BLOCK):
        cols = start + gl.arange(0, BLOCK, layout=layout)
        in_range = cols < OUT_COLS
        rank = cols // POOL_SIZE
        is_history = in_range & (cols < history_len)
        selected = gl.load(
            pool_indices + row * pool_indices_stride + rank,
            mask=is_history & (rank < TOPK_POOLS) & (num_pools > TOPK_POOLS),
            other=-1,
        )
        pool = gl.where(select_all, rank, selected)
        valid = is_history & (pool >= 0) & (pool < num_pools)
        raw = pool * POOL_SIZE + cols % POOL_SIZE
        if APPEND_TAIL:
            is_tail = (
                in_range & (cols >= history_len) & (cols < history_len + tail_count)
            )
            raw = gl.where(is_tail, num_pools * POOL_SIZE + cols - history_len, raw)
            valid |= is_tail
        valid &= (raw >= 0) & (raw < visible)
        page_index = raw // KV_PAGE_SIZE
        valid &= page_index < block_table_cols
        page = gl.load(table + page_index, mask=valid, other=0)
        slot = page * KV_PAGE_SIZE + (raw - page_index * KV_PAGE_SIZE)
        gl.store(
            out + row * out_stride + cols, gl.where(valid, slot, -1), mask=in_range
        )
        count += valid.to(gl.int32)
    gl.store(lens_out + row, gl.sum(count, 0))


@gluon.jit(do_not_specialize=("logits_stride", "split_index", "split_count"))
def gluon_kpool_decode_topk_candidates_gfx950(
    logits,
    positions,
    row_pools,
    pools_out,
    scores_out,
    logits_stride,
    split_index,
    split_count,
    PAGE_SIZE: gl.constexpr,
    TOPK: gl.constexpr,
):
    """One row's selected part columns as request-local pool ids with their
    scores: part column ``c`` is pool ``c % PAGE_SIZE`` of index page
    ``split_index + (c // PAGE_SIZE) * split_count``. Ranks past the row's
    selection hold -1 and -inf."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    row = gl.program_id(0)
    ranks = gl.arange(0, TOPK, layout=layout)
    column = gl.load(positions + row * TOPK + ranks)
    valid = (column >= 0) & (column < gl.load(row_pools + row))
    score = gl.load(
        logits + row.to(gl.int64) * logits_stride + column,
        mask=valid,
        other=-float("inf"),
    )
    part_page = column // PAGE_SIZE
    pool = (split_index + part_page * split_count) * PAGE_SIZE + (
        column - part_page * PAGE_SIZE
    )
    gl.store(pools_out + row * TOPK + ranks, gl.where(valid, pool, -1))
    gl.store(scores_out + row * TOPK + ranks, gl.where(valid, score, -float("inf")))


class _KPoolTopKPlan(NamedTuple):
    kind: str
    block_n: int = 0


def _kpool_topk_plan(rows: int) -> _KPoolTopKPlan:
    """The decode top-k over ``rows`` rows of pool scores. Row lengths vary
    per call, so the plan follows the row count alone: up to 32 rows the
    two-kernel split over workgroups (its wide tiles from 8 rows), more rows
    one workgroup a row. Measured on GLM-5.3-Flash verify rows of 37K-75K
    pools, the sampled split loses to the two kernels at every row count."""
    if rows <= _MULTI_CTA_MAX_ROWS:
        return _KPoolTopKPlan(
            "multi-cta",
            (
                _MULTI_CTA_WIDE_BLOCK_N
                if rows >= _MULTI_CTA_WIDE_MIN_ROWS
                else _MULTI_CTA_BLOCK_N
            ),
        )
    return _KPoolTopKPlan("oneblock")


def _select_pools(
    logits: torch.Tensor,
    row_pools: torch.Tensor,
    *,
    topk: int,
    plan: _KPoolTopKPlan,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> None:
    rows = logits.shape[0]
    # Selections emit positions (pool ids), so the block table is never read;
    # page size 4 tells the top-k that rows hold whole 4-score vectors, which
    # it loads aligned up to a row's rounded-up length.
    unused_table = row_pools.view(rows, 1)
    if plan.kind == "multi-cta":
        _dsa_multi_cta_topk(
            logits,
            unused_table,
            row_pools,
            page_size=4,
            topk=topk,
            q_len_per_req=1,
            block_n=plan.block_n,
            emit_positions=True,
            flashinfer_ties=False,
            out=out,
            lens_out=lens_out,
            compile_only=False,
        )
    else:
        _dsa_oneblock_topk_indices(
            logits,
            unused_table,
            row_pools,
            row_pools,
            block_table_cols=1,
            page_size=4,
            topk=topk,
            q_len_per_req=1,
            is_decode=True,
            emit_positions=True,
            flashinfer_ties=False,
            plan=_oneblock_launch_plan(logits.shape[1], is_decode=True),
            out=out,
            lens_out=lens_out,
            compile_only=False,
        )


def _check_index_cache(
    index_k_cache: torch.Tensor, page_size: int, head_dim: int
) -> torch.Tensor:
    """The cache as ``[pages, >= page bytes]`` uint8 with 4-byte aligned pages."""
    page_bytes = page_size * (head_dim + 4)
    if index_k_cache.dtype != torch.uint8:
        raise TypeError(f"index_k_cache must be uint8, got {index_k_cache.dtype}")
    if index_k_cache.dim() == 3:
        if tuple(index_k_cache.shape[1:]) != (page_size, head_dim + 4) or (
            index_k_cache.stride(1) != head_dim + 4 or index_k_cache.stride(2) != 1
        ):
            raise ValueError("index_k_cache pages must hold contiguous rows")
        flat = torch.as_strided(
            index_k_cache,
            (index_k_cache.shape[0], page_bytes),
            (index_k_cache.stride(0), 1),
        )
    elif index_k_cache.dim() == 2 and index_k_cache.shape[1] == page_bytes:
        flat = index_k_cache
    else:
        raise ValueError(
            f"index_k_cache must be [pages, {page_bytes}] or "
            f"[pages, {page_size}, {head_dim + 4}], got {tuple(index_k_cache.shape)}"
        )
    if (
        flat.stride(1) != 1
        or flat.stride(0) < page_bytes
        or flat.stride(0) % 4
        or flat.storage_offset() % 4
    ):
        raise ValueError(
            "index_k_cache needs byte-contiguous, non-overlapping, 4-byte aligned pages"
        )
    return flat


def launch_gluon_kpool_decode_logits_gfx950(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    softmax_scale: float,
    q_len_per_req: int,
    max_pools: int,
    split_index: int,
    split_count: int,
    logits: torch.Tensor,
    row_pools: torch.Tensor,
    warm_variants: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every decode row against one part of its request's pooled keys.

    Request ``r`` has ``P = min(seq_lens[r] // pool_size, max_pools)``
    complete pools; part ``split_index`` of ``split_count`` scores its index
    pages ``split_index, split_index + split_count, ...`` (part page ``i``
    holds part pools ``i * page_size ...``), so the parts of a request
    partition its pools. Row ``j`` of request ``r`` sees the pools below
    ``(seq_lens[r] - (q_len_per_req - 1) + j) // pool_size``, a prefix of each
    part's pools.

    Args:
        q: BF16 index queries ``[requests * q_len_per_req, 32, 128]``.
        index_k_cache: uint8 pooled index cache, ``[pages, page_size * 132]``
            or ``[pages, page_size, 132]``: each page's FP8 key rows, then
            their FP32 scales; pages may be padded.
        weights: BF16 or FP32 ``[tokens, 32]`` head weights, contiguous heads.
        seq_lens: int32 ``[requests]`` token counts after the decode window.
        index_block_table: int32 ``[requests, cols]`` index page table.
        pool_size: Tokens a pool covers.
        page_size: Pools an index page holds (a divisor of 64).
        softmax_scale: Score scale.
        q_len_per_req: Query rows per request (1 to 8).
        max_pools: Bound on any request's complete pools.
        split_index: This part, ``0 <= split_index < split_count``.
        split_count: Parts each request's index pages are dealt to.
        logits: FP32 ``[tokens, >= part pools]`` scores: row ``t`` column
            ``c`` holds the score of part pool ``c`` for each visible part
            pool and is not written elsewhere.
        row_pools: int32 ``[tokens]`` visible part pools per row.
        warm_variants: Also compile, without launching, the variants for
            every other ``q_len_per_req`` power-of-two bucket.

    Returns:
        ``(logits, row_pools)``. Each score is ``softmax_scale * key_scale *
        sum_h w[h] * relu(q[h] . k)`` with the heads added in FP32.
    """
    if q.dim() != 3 or q.dtype != torch.bfloat16 or tuple(q.shape[1:]) != (32, 128):
        raise ValueError(
            f"KPool decode scorer needs BF16 q=[tokens, 32, 128], got "
            f"{q.dtype} {tuple(q.shape)}"
        )
    if not 1 <= q_len_per_req <= 8 or q.shape[0] != seq_lens.numel() * q_len_per_req:
        raise ValueError(
            f"q rows ({q.shape[0]}) must be seq_lens rows times q_len_per_req "
            f"({q_len_per_req}, 1 to 8)"
        )
    if _TILE_KEYS % page_size:
        raise ValueError(f"page_size must divide {_TILE_KEYS}, got {page_size}")
    if not 0 <= split_index < split_count:
        raise ValueError(f"split {split_index} of {split_count} is out of range")
    if weights.shape != q.shape[:2] or weights.stride(-1) != 1:
        raise ValueError("weights must be [tokens, 32] with contiguous heads")
    for name, tensor in (
        ("seq_lens", seq_lens),
        ("index_block_table", index_block_table),
    ):
        if tensor.dtype != torch.int32 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32")
    if logits.dtype != torch.float32 or logits.stride(1) != 1:
        raise ValueError("logits must be FP32 with contiguous columns")
    flat_cache = _check_index_cache(index_k_cache, page_size, q.shape[2])
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    requests = seq_lens.numel()
    args = (
        q,
        flat_cache.view(torch.float8_e4m3fn),
        flat_cache.view(torch.float32),
        weights,
        seq_lens,
        index_block_table,
        logits,
        row_pools,
        requests,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        index_block_table.stride(0),
        logits.stride(0),
        float(softmax_scale),
        int(max_pools),
        int(q_len_per_req),
        int(split_index),
        int(split_count),
    )

    def grid(rows: int) -> tuple[int]:
        # Sized to the GPU: programs split the batch's pages in equal runs.
        return (
            _scorer_shape(rows).programs_per_cu * _device_compute_units(device_index),
        )

    def options(rows: int) -> dict:
        shape = _scorer_shape(rows)
        return dict(
            PAGE_SIZE=page_size,
            PAGE_STRIDE_BYTES=flat_cache.stride(0),
            POOL_SIZE=pool_size,
            HEAD_DIM=q.shape[2],
            ROWS=rows,
            WARPS_M=shape.warps_m,
            WARPS_N=shape.warps_n,
            TILE_PAGES=_TILE_KEYS // page_size,
            NUM_STAGES=_NUM_STAGES,
            RUN_PAGES=_RUN_PAGES,
            BATCH_PAD=max(64, _next_power_of_two(requests)),
            # Buffer stores take 32-bit offsets from the logits' base.
            USE_BUFFER_STORE=logits.shape[0] * logits.stride(0) * 4 < 2**31,
            num_warps=shape.warps_m * shape.warps_n,
            waves_per_eu=2,
        )

    rows_bucket = _next_power_of_two(q_len_per_req)
    if warm_variants:
        for rows in (1, 2, 4, 8):
            if rows != rows_bucket:
                gluon_kpool_decode_topk_gfx950.warmup(
                    *args, grid=grid(rows), **options(rows)
                )
    gluon_kpool_decode_topk_gfx950[grid(rows_bucket)](*args, **options(rows_bucket))
    return logits, row_pools


def launch_gluon_kpool_decode_topk_gfx950(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    max_pools: int,
    append_tail: bool,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    warm_variants: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select each decode row's pools and expand them to FlatKV slots.

    Args are :func:`launch_gluon_kpool_decode_logits_gfx950`'s (one split),
    plus:
        kv_block_table: int32 ``[requests, cols]`` FlatKV page table.
        kv_page_size: Tokens a FlatKV page holds.
        topk_pools: Pools selected per row (512, 1024 or 2048).
        append_tail: Append each row's incomplete pool tokens.
        out: int32 ``[tokens, topk_pools * pool_size + (pool_size - 1 if
            append_tail else 0)]`` FlatKV slots: the selected pools' tokens,
            then the tail, -1 padded. A row with at most ``topk_pools``
            pools takes them all in order.
        lens_out: int32 ``[tokens]`` valid slot counts.

    Returns:
        ``(out, lens_out)``.
    """
    tokens = q.shape[0]
    if kv_block_table.dtype != torch.int32 or not kv_block_table.is_contiguous():
        raise ValueError("kv_block_table must be contiguous int32")
    expected_cols = topk_pools * pool_size + (pool_size - 1 if append_tail else 0)
    if tuple(out.shape) != (tokens, expected_cols) or out.dtype != torch.int32:
        raise ValueError(f"out must be int32 [{tokens}, {expected_cols}]")
    if tuple(lens_out.shape) != (tokens,) or lens_out.dtype != torch.int32:
        raise ValueError(f"lens_out must be int32 [{tokens}]")
    pool_indices = torch.empty((tokens, topk_pools), dtype=torch.int32, device=q.device)
    if max_pools > topk_pools:
        # Rows hold whole 4-score vectors for the vector loads of the top-k.
        width = triton.cdiv(max_pools, 4) * 4
        logits = torch.empty((tokens, width), dtype=torch.float32, device=q.device)
        row_pools = torch.empty(tokens, dtype=torch.int32, device=q.device)
        launch_gluon_kpool_decode_logits_gfx950(
            q,
            index_k_cache,
            weights,
            seq_lens,
            index_block_table,
            pool_size=pool_size,
            page_size=page_size,
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            max_pools=max_pools,
            split_index=0,
            split_count=1,
            logits=logits,
            row_pools=row_pools,
            warm_variants=warm_variants,
        )
        _select_pools(
            logits,
            row_pools,
            topk=topk_pools,
            plan=_kpool_topk_plan(tokens),
            out=pool_indices,
            lens_out=torch.empty(tokens, dtype=torch.int32, device=q.device),
        )
    # Rows of at most topk_pools pools take them all; the expansion reads no
    # selection for them.
    gluon_kpool_decode_topk_expand_gfx950[(tokens,)](
        out,
        lens_out,
        pool_indices,
        seq_lens,
        kv_block_table,
        kv_block_table.stride(0),
        kv_block_table.shape[1],
        q_len_per_req,
        out_stride=out.stride(0),
        pool_indices_stride=pool_indices.stride(0),
        KV_PAGE_SIZE=kv_page_size,
        POOL_SIZE=pool_size,
        TOPK_POOLS=topk_pools,
        OUT_COLS=expected_cols,
        APPEND_TAIL=append_tail,
        BLOCK=1024,
        num_warps=_EXPAND_NUM_WARPS,
    )
    return out, lens_out


def launch_gluon_kpool_decode_candidates_gfx950(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    part: int,
    num_parts: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    max_pools: int,
    warm_variants: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One part of every decode row's pools: its ``topk_pools`` best with
    their scores.

    Part ``part`` of ``num_parts`` scores each request's index pages ``part,
    part + num_parts, ...`` with :func:`launch_gluon_kpool_decode_logits_gfx950`
    (each pool scored bitwise as the whole row scores it), selects each row's
    best part columns with the DSA decode top-k, and maps them to
    request-local pool ids.

    Returns:
        int32 ``[tokens, topk_pools]`` pool ids (-1 past a row's candidates)
        and their FP32 scores (-inf there), in no fixed order.
    """
    tokens = q.shape[0]
    pools = torch.empty((tokens, topk_pools), dtype=torch.int32, device=q.device)
    scores = torch.empty((tokens, topk_pools), dtype=torch.float32, device=q.device)
    if tokens == 0:
        return pools, scores
    # A part's share of the static bound, in whole pages and 4-score vectors.
    part_pools = triton.cdiv(triton.cdiv(max(max_pools, 1), page_size), num_parts)
    width = triton.cdiv(part_pools * page_size, 4) * 4
    logits = torch.empty((tokens, width), dtype=torch.float32, device=q.device)
    row_pools = torch.empty(tokens, dtype=torch.int32, device=q.device)
    launch_gluon_kpool_decode_logits_gfx950(
        q,
        index_k_cache,
        weights,
        seq_lens,
        index_block_table,
        pool_size=pool_size,
        page_size=page_size,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        max_pools=max_pools,
        split_index=part,
        split_count=num_parts,
        logits=logits,
        row_pools=row_pools,
        warm_variants=warm_variants,
    )
    positions = torch.empty((tokens, topk_pools), dtype=torch.int32, device=q.device)
    _select_pools(
        logits,
        row_pools,
        topk=topk_pools,
        plan=_kpool_topk_plan(tokens),
        out=positions,
        lens_out=torch.empty(tokens, dtype=torch.int32, device=q.device),
    )
    gluon_kpool_decode_topk_candidates_gfx950[(tokens,)](
        logits,
        positions,
        row_pools,
        pools,
        scores,
        logits.stride(0),
        part,
        num_parts,
        PAGE_SIZE=page_size,
        TOPK=topk_pools,
        num_warps=4,
    )
    return pools, scores
