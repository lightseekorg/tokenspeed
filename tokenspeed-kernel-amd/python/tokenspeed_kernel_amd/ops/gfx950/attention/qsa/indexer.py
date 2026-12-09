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

"""QSA indexer block scoring and top-k selection for GFX950.

``gluon_qsa_block_scores_gfx950`` scores compressed KV blocks for a tile of
query rows with one MFMA: the rows' index heads form the M dimension, so a
gathered key tile is shared by every row of the tile that belongs to its
request. ``gluon_qsa_block_topk_select_gfx950`` selects each row's top
blocks from the FP32 scores; small batches of long rows first list each
row's candidates over column chunks with the histogram and compaction
passes. ``launch_gluon_qsa_block_topk_stream_gfx950``
runs both over row chunks whose scores fit a scratch budget. See the "gfx950
QSA indexer" section of ``ops/README.md``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_inclusive_sum_i32
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

cdna4 = gl.amd.cdna4

__all__ = [
    "qsa_score_group_max_shape",
    "launch_gluon_qsa_block_scores_gfx950",
    "launch_gluon_qsa_block_topk_select_gfx950",
    "launch_gluon_qsa_block_topk_stream_gfx950",
]

# MFMA M rows (query rows x padded index heads) per score tile: the MFMA's
# 16 rows for small (decode) batches, so a tile rarely spans requests, and 64
# for large (prefill) ones, sharing each key tile across 16 query rows.
_SCORE_BLOCK_M = 16
_SCORE_LARGE_BLOCK_M = 64
# Batches from this many rows (prefill) use the large score tile.
_SCORE_LARGE_ROWS = 512
# Score programs targeted per launch (about four per CU).
_SCORE_TARGET_PROGRAMS = 1024
# GFX950 accelerator complex dies (each with its own L2); workgroups go to
# them round-robin by program id.
_NUM_XCDS = 8
# Compressed blocks per score tile.
_SCORE_BLOCK_N = 128
# LDS key-tile buffers per score program: one tile copies while the MFMA
# reads the other. Two 32 KiB stages keep two programs on a CU; three gain
# no copy depth (see the store ordering in the kernel) and halve that.
_SCORE_STAGES = 2
# Block tiles whose cache slots a score program stages in LDS at once.
# Decode programs own one or two tiles; prefill programs about twenty.
_SCORE_CHUNK_TILES = 4
_SCORE_LARGE_CHUNK_TILES = 16
# Consecutive scores per group maximum the score kernel can store for the
# selection of long rows: a warp's share of a score tile holds whole groups.
_SCORE_GROUP = 16
# Warps per selection program: eight cut one row's latency, four give large
# batches more rows in flight.
_SELECT_WARPS = 8
_SELECT_LARGE_WARPS = 4
# Batches from this many rows use the large-batch selection programs.
_SELECT_LARGE_ROWS = 1024
# Minimum LDS list entries for the selection candidates.
_SELECT_LIST = 4096
# Group-maximum histogram chunks per lane and iteration for batches below
# _SELECT_UNROLL_ROWS rows. One program per row then streams its scores
# alone, and four 16-byte loads a lane per iteration (a quarter of the
# iterations and LDS barriers) cut a 32K-column row by about a fifth. Larger
# batches keep one: the extra registers cost them more programs in flight.
_SELECT_GROUP_UNROLL = 4
_SELECT_UNROLL_ROWS = 256
# Chunked selection of long rows (more than _SELECT_CHUNK_MIN_COLS scores):
# programs targeted per pass (about four per CU), the fewest columns of a
# chunk, the largest batch chunked, the most chunks per row, the waves and
# columns per lane and load of the histogram and compaction programs, and the
# group-maximum histogram's bins (positive floats by their top 11 bits).
# Shorter rows are faster in one program: at 8192 columns (32k tokens) the
# passes' fixed costs dominate.
_SELECT_CHUNK_TARGET_PROGRAMS = 1024
_SELECT_CHUNK_COLS = 4096
_SELECT_CHUNK_MIN_COLS = 32768
_SELECT_CHUNKED_ROWS = 16
_SELECT_MAX_CHUNKS = 256
_SELECT_CHUNK_WARPS = 4
_SELECT_CHUNK_VEC = 16
_SELECT_BINS = 2048
# Rows longer than this take their candidates from the score kernel's group
# maxima when the caller has them (shorter rows are as fast read whole).
_SELECT_GROUP_MIN_COLS = 32768
# The lowest finite FP32 value: ``x >= _FP32_LOWEST`` excludes -inf and NaN.
_FP32_LOWEST = gl.constexpr(-3.4028234663852886e38)


def _score_metadata(grid, kernel, args):
    rows = args["query"].shape[0]
    heads = args["NUM_HEADS"]
    head_dim = args["HEAD_DIM"]
    num_blocks = args["num_blocks"]
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * head_dim * num_blocks,
        # Every row tile gathers the keys once.
        "bytes": triton.cdiv(rows, args["BLOCK_Q"]) * num_blocks * head_dim * 2
        + rows * (heads * head_dim * 2 + num_blocks * 4),
    }


def _select_metadata(grid, kernel, args):
    rows = grid[0]
    # The group and compaction passes each read the row's scores.
    return {
        "name": kernel.name,
        "bytes": rows * (2 * args["n_cols"] * 4 + args["TOPK"] * 4),
    }


@gluon.jit
def _load_tile_slots(
    page_table,
    request,
    slot_smem,
    first_tile,
    tile_step,
    frontier,
    page_size,
    stride_pt_b,
    BLOCK_N: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Cache slots of a program's next CHUNK_TILES block tiles (first_tile,
    # first_tile + tile_step, ...) into LDS; -1 at or past the run's frontier.
    # Key copies read them from LDS, so a slot read never waits on the vector
    # memory counter behind in-flight key copies.
    layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 64], [1, 64], [num_warps, 1], [1, 0]
    )
    tiles = first_tile + tile_step * gl.arange(
        0, CHUNK_TILES, layout=gl.SliceLayout(1, layout)
    )
    k_n = (
        tiles[:, None] * BLOCK_N
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))[None, :]
    )
    live = k_n < frontier
    # The host bounds the page table to 2 GiB, so live buffer offsets fit in
    # int32; key addresses stay int64.
    pages = cdna4.buffer_load(
        page_table,
        (request * stride_pt_b + k_n // page_size).to(gl.int32),
        mask=live,
        other=0,
    )
    slot_smem.reshape([CHUNK_TILES, BLOCK_N]).store(
        gl.where(live, pages * page_size + k_n % page_size, -1).to(gl.int32)
    )


@gluon.jit
def _copy_key_tile(
    key_cache,
    key_smem,
    slot_smem,
    tile,
    chunk_tiles,
    stride_k_n,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Copy the keys of chunk tile ``tile`` into stage tile % NUM_STAGES, 16
    # bytes a lane, with 64-bit addresses: the compressed cache may exceed
    # the 2 GiB reach of buffer loads. Tiles past the chunk's chunk_tiles
    # and dead slots load slot 0 into their stage; no score of theirs is
    # stored. Every call commits one copy group.
    VEC: gl.constexpr = 8
    layout: gl.constexpr = gl.BlockedLayout(
        [VEC, 1],
        [HEAD_DIM_PAD // VEC, 64 // (HEAD_DIM_PAD // VEC)],
        [1, num_warps],
        [0, 1],
    )
    cols = gl.minimum(tile, CHUNK_TILES - 1) * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, layout)
    )
    slots = slot_smem.gather(cols, axis=0)
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(1, layout))
    # The launcher checks 16-byte aligned key rows; the multiple of VEC
    # proves it to the copy's vectorization.
    stride_vecs = stride_k_n // VEC
    if HEAD_DIM == HEAD_DIM_PAD:
        # Unmasked copies keep the vector-memory wait counts static: dead
        # slots read slot 0, whose scores are never stored.
        rows = gl.maximum(slots, 0).to(gl.int64) * stride_vecs * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES), key_cache + rows[None, :] + d[:, None]
        )
    else:
        # Padded dims must read zeros: stale LDS may hold NaN.
        live = ((slots >= 0) & (tile < chunk_tiles))[None, :]
        rows = slots.to(gl.int64) * stride_vecs * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES),
            key_cache + rows[None, :] + d[:, None],
            mask=live & (d < HEAD_DIM)[:, None],
            other=0.0,
        )
    cdna4.async_copy.commit_group()


@gluon.jit
def _store_scores(scores, out_base, out_offsets, block_ids, limits):
    # Store a tile's scores below each row's limit. Buffer stores need no
    # branches for the mask, unlike masked global stores.
    cdna4.buffer_store(
        scores,
        out_base,
        out_offsets[:, None] + block_ids[None, :],
        mask=block_ids[None, :] < limits[:, None],
    )


@gluon.jit
def _group_max(
    scores, BLOCK_Q: gl.constexpr, BLOCK_N: gl.constexpr, GROUP: gl.constexpr
):
    # Maxima of GROUP consecutive scores of a tile.
    return gl.max(gl.reshape(scores, [BLOCK_Q, BLOCK_N // GROUP, GROUP]), axis=2)


@gluon.jit
def _head_sum(
    acc, BLOCK_Q: gl.constexpr, HEADS_PAD: gl.constexpr, BLOCK_N: gl.constexpr
):
    # Sum each query row's heads (MFMA rows row * HEADS_PAD + head): pairs
    # HEADS_PAD / 2 apart first, then down to one, the order of the in-lane
    # tree reduction, whatever the accumulator layout.
    if HEADS_PAD == 1:
        return gl.reshape(acc, [BLOCK_Q, BLOCK_N])
    else:
        halves = gl.sum(gl.reshape(acc, [BLOCK_Q, 2, HEADS_PAD // 2, BLOCK_N]), axis=1)
        return _head_sum(
            gl.reshape(halves, [BLOCK_Q * (HEADS_PAD // 2), BLOCK_N]),
            BLOCK_Q,
            HEADS_PAD // 2,
            BLOCK_N,
        )


@gluon.jit(
    launch_metadata=_score_metadata,
    do_not_specialize=[
        "rows",
        "num_blocks",
        "col_splits",
        "stride_g_n",
        "group_min_blocks",
    ],
    do_not_specialize_on_alignment=["request_indices", "complete_blocks"],
)
def gluon_qsa_block_scores_gfx950(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    logits,
    group_max,
    rows,
    num_blocks,
    page_size,
    col_splits,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_pt_b,
    stride_l_n,
    stride_g_n,
    group_min_blocks,
    NUM_HEADS: gl.constexpr,
    HEADS_PAD: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP: gl.constexpr,
    num_warps: gl.constexpr,
):
    # GROUP > 0 also stores, for requests with more than group_min_blocks
    # blocks to score, each row's maxima of GROUP consecutive scores in
    # ``group_max``: the selection of such long rows reads these instead of
    # the scores.
    BLOCK_M: gl.constexpr = BLOCK_Q * HEADS_PAD
    # MFMA row m = query row m // HEADS_PAD, head m % HEADS_PAD. In the
    # untransposed 16x16 layout a lane holds four consecutive M of one block,
    # so a row's heads are summed within the lane (with HEADS_PAD of 16, the
    # one-row tiles, over four lanes' zero-padded heads too).
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=False,
        # Warps split the blocks; each reads its keys of the LDS tile.
        warps_per_cta=[1, num_warps],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    meta_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])

    # A program owns BLOCK_Q query rows and every col_splits-th block tile.
    # Programs go round-robin to the XCDs; the programs of an XCD take the
    # splits congruent to it modulo NUM_XCDS, for every row tile, so the key
    # tiles they share stay in that XCD's L2.
    pid = gl.program_id(0)
    xcd_index = pid // NUM_XCDS
    row_tiles = gl.cdiv(rows, BLOCK_Q)
    row0 = (xcd_index % row_tiles) * BLOCK_Q
    split = pid % NUM_XCDS + NUM_XCDS * (xcd_index // row_tiles)
    q_idx = gl.arange(0, BLOCK_Q, layout=meta_layout)
    q_rows = row0 + q_idx
    row_mask = q_rows < rows
    requests = cdna4.buffer_load(request_indices, q_rows, mask=row_mask, other=-1).to(
        gl.int32
    )
    complete = cdna4.buffer_load(complete_blocks, q_rows, mask=row_mask, other=0)

    m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(0, q_layout))
    m_row = row0 + m // HEADS_PAD
    m_head = m % HEADS_PAD
    q_tile = cdna4.buffer_load(
        query,
        (m_row * stride_q_n + m_head * stride_q_h)[:, None] + d[None, :],
        mask=((m_row < rows) & (m_head < NUM_HEADS))[:, None] & (d < HEAD_DIM)[None, :],
        other=0.0,
    )

    # Keys stream through NUM_STAGES LDS buffers; row-major key rows with
    # their 16-byte chunks XOR-swizzled by the key index, so the MFMA operand
    # reads of consecutive keys hit distinct banks.
    key_smem = gl.allocate_shared_memory(
        key_cache.type.element_ty,
        [NUM_STAGES, HEAD_DIM_PAD, BLOCK_N],
        gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=HEAD_DIM_PAD // 8, order=[0, 1]
        ),
    )
    slot_smem = gl.allocate_shared_memory(
        gl.int32,
        [CHUNK_TILES * BLOCK_N],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )

    # Score layout: the accumulator with each row's heads summed (within
    # the lane). Traced on a dummy tile to name it ahead of the loop.
    score_layout: gl.constexpr = _head_sum(
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma), BLOCK_Q, HEADS_PAD, BLOCK_N
    ).type.layout
    score_rows: gl.constexpr = gl.SliceLayout(1, score_layout)
    score_cols: gl.constexpr = gl.SliceLayout(0, score_layout)
    s_rows = row0 + gl.arange(0, BLOCK_Q, layout=score_rows)
    s_complete = cdna4.buffer_load(complete_blocks, s_rows, mask=s_rows < rows, other=0)
    s_requests = cdna4.buffer_load(
        request_indices, s_rows, mask=s_rows < rows, other=-1
    ).to(gl.int32)
    # Scores store through buffer ops from the tile's first row: unlike
    # masked global stores they need no branches. The launcher bounds a
    # tile's rows to 2 GiB.
    out_base = logits + row0.to(gl.int64) * stride_l_n
    out_offsets = (s_rows - row0) * stride_l_n
    if GROUP > 0:
        # A chunk's group maxima wait in LDS and are stored after its last
        # tile, ahead of the next chunk's slot loads: they fill parts of
        # cache lines, and such a store between two key copies would hold
        # the later copy's wait until its line is fetched.
        NG: gl.constexpr = BLOCK_N // GROUP
        gmax_smem = gl.allocate_shared_memory(
            gl.int32,
            [CHUNK_TILES * BLOCK_Q * NG],
            gl.SwizzledSharedLayout(1, 1, 1, [0]),
        )
        # The maxima of a (tile, row) pair per lane.
        g_layout: gl.constexpr = gl.BlockedLayout([NG], [64], [num_warps], [0])
        g_index = gl.arange(0, CHUNK_TILES * BLOCK_Q * NG, layout=g_layout)
        g_tile = g_index // (BLOCK_Q * NG)
        gmax_base = group_max + row0.to(gl.int64) * stride_g_n
        gmax_offsets = (g_index // NG % BLOCK_Q) * stride_g_n

    # Rows of one request are contiguous: score one request run at a time,
    # sharing each gathered key tile across the run's rows.
    start = 0
    while start < BLOCK_Q:
        request = gl.sum(gl.where(q_idx == start, requests, 0), axis=0)
        run_end = gl.min(
            gl.where((q_idx > start) & (requests != request), q_idx, BLOCK_Q), axis=0
        )
        in_run = row_mask & (q_idx >= start) & (q_idx < run_end)
        frontier = gl.where(
            request >= 0,
            gl.minimum(gl.max(gl.where(in_run, complete, 0), axis=0), num_blocks),
            0,
        ).to(gl.int32)
        # This program's tiles of the run: split, split + col_splits, ...
        my_tiles = gl.maximum(gl.cdiv(frontier, BLOCK_N) - split, 0)
        my_tiles = gl.cdiv(my_tiles, col_splits)
        # Store the run's rows below their own complete prefix (selection
        # reads only that prefix).
        s_limit = gl.where(
            (s_rows < rows) & (s_requests == request),
            gl.minimum(s_complete, num_blocks),
            0,
        ).to(gl.int32)
        if GROUP > 0:
            with_maxima = frontier > group_min_blocks
        for chunk in range(0, my_tiles, CHUNK_TILES):
            chunk_tiles = gl.minimum(my_tiles - chunk, CHUNK_TILES)
            first_tile = split + chunk * col_splits
            _load_tile_slots(
                page_table,
                request,
                slot_smem,
                first_tile,
                col_splits,
                frontier,
                page_size,
                stride_pt_b,
                BLOCK_N,
                CHUNK_TILES,
                num_warps,
            )
            for s in gl.static_range(NUM_STAGES - 1):
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    s,
                    chunk_tiles,
                    stride_k_n,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
            # Scores are stored one iteration late, after the next tile's copy
            # wait. That wait's vector-memory count covers only the copies, so
            # a store issued between a copy and its wait would have to
            # complete with it, stalling every tile on the store.
            pending = gl.zeros([BLOCK_Q, BLOCK_N], gl.float32, score_layout)
            pending_ids = gl.full([BLOCK_N], 2147483647, gl.int32, score_cols)
            for t in range(0, chunk_tiles):
                # One copy group per iteration, so NUM_STAGES - 2 stay in flight.
                cdna4.async_copy.wait_group(NUM_STAGES - 2)
                _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
                keys = key_smem.index(t % NUM_STAGES).load(k_layout)
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    t + NUM_STAGES - 1,
                    chunk_tiles,
                    stride_k_n,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
                acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
                acc = cdna4.mfma(q_tile, keys, acc)
                pending = _head_sum(gl.maximum(acc, 0.0), BLOCK_Q, HEADS_PAD, BLOCK_N)
                pending_ids = (first_tile + t * col_splits) * BLOCK_N + gl.arange(
                    0, BLOCK_N, layout=score_cols
                )
                if GROUP > 0:
                    if with_maxima:
                        # Maxima of GROUP consecutive scores below the rows'
                        # limits: -inf for a group wholly past its row's (scores
                        # are sums of ReLUs, never -inf).
                        maxima = _group_max(
                            gl.where(
                                pending_ids[None, :] < s_limit[:, None],
                                pending,
                                float("-inf"),
                            ),
                            BLOCK_Q,
                            BLOCK_N,
                            GROUP,
                        )
                        m_layout: gl.constexpr = maxima.type.layout
                        m_slot = (
                            t * (BLOCK_Q * NG)
                            + gl.arange(0, BLOCK_Q, layout=gl.SliceLayout(1, m_layout))[
                                :, None
                            ]
                            * NG
                            + gl.arange(0, NG, layout=gl.SliceLayout(0, m_layout))[
                                None, :
                            ]
                        )
                        gmax_smem.scatter(
                            gl.reshape(
                                maxima.to(gl.int32, bitcast=True), [BLOCK_Q * NG]
                            ),
                            gl.reshape(m_slot, [BLOCK_Q * NG]),
                            0,
                        )
            _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
            cdna4.async_copy.wait_group(0)
            if GROUP > 0:
                if with_maxima:
                    # Groups wholly past a row's limit are not stored.
                    gl.barrier()
                    g_ids = (first_tile + g_tile * col_splits) * NG + g_index % NG
                    stored = gmax_smem.gather(g_index, 0).to(gl.float32, bitcast=True)
                    cdna4.buffer_store(
                        stored,
                        gmax_base,
                        gmax_offsets + g_ids,
                        mask=(g_tile < chunk_tiles) & (stored > float("-inf")),
                    )
        start = run_end


@gluon.jit
def _select_key(values):
    # Order-reversing map from FP32 to uint32: larger floats give smaller
    # keys, so ascending histogram prefix sums count the scores at least as
    # large as a bin.
    bits = values.to(gl.uint32, bitcast=True)
    return bits ^ gl.where((bits >> 31) != 0, 0, 0x7FFFFFFF).to(gl.uint32)


@gluon.jit
def _key_score(keys):
    # Inverse of _select_key.
    return (keys ^ gl.where(keys < 0x80000000, 0x7FFFFFFF, 0).to(gl.uint32)).to(
        gl.float32, bitcast=True
    )


@gluon.jit
def _chunk_scores(row_desc, start, cols, n_cols):
    # Scores [start, start + CHUNK) of a row; columns past the live prefix
    # read -inf. Unmasked loads vectorize, and the descriptor bounds them to
    # the live prefix.
    values = cdna4.buffer.load(row_desc, cols, soffset=start)
    return gl.where(start + cols < n_cols, values, float("-inf"))


@gluon.jit
def _pick_digit(hist, topk, BINS: gl.constexpr, num_warps: gl.constexpr):
    # Find the digit holding the k-th smallest counted key, with k the
    # smaller of topk and the count. Every wave reads the whole histogram,
    # lane i holding bins [i * V, (i + 1) * V), so the search stays within
    # the wave: DPP prefix sums and reductions, no LDS exchange. Returns the
    # digit, the keys before it, its own count, and the count.
    V: gl.constexpr = BINS // 64
    layout: gl.constexpr = gl.BlockedLayout([1, V], [64, 1], [num_warps, 1], [1, 0])
    counts = hist.slice(0, BINS).load(gl.BlockedLayout([V], [64], [num_warps], [0]))
    counts = gl.convert_layout(gl.reshape(counts, [64, V]), layout)
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = wave_inclusive_sum_i32(lane_total)
    total = gl.max(lane_inclusive, axis=0)
    k = gl.minimum(total, topk)
    inclusive = (lane_inclusive - lane_total)[:, None] + gl.cumsum(counts, 1)
    before = inclusive - counts
    chosen = (before < k) & (inclusive >= k)
    bins = (
        gl.arange(0, 64, layout=gl.SliceLayout(1, layout))[:, None] * V
        + gl.arange(0, V, layout=gl.SliceLayout(0, layout))[None, :]
    )
    # One bin is chosen (none without keys): a sum publishes each field.
    digit = gl.sum(gl.sum(gl.where(chosen, bins, 0), axis=1), axis=0)
    above = gl.sum(gl.sum(gl.where(chosen, before, 0), axis=1), axis=0)
    bucket = gl.sum(gl.sum(gl.where(chosen, counts, 0), axis=1), axis=0)
    return digit, above, bucket, total


@gluon.jit
def _exclusive_scan(counts, num_warps: gl.constexpr):
    # Exclusive prefix sums, in lane-major order, of [lanes, n] counts held
    # one row per lane, and their total: in-lane sums, a DPP scan of the
    # lane totals in each wave, then the wave totals across waves.
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = wave_inclusive_sum_i32(lane_total)
    waves_layout: gl.constexpr = gl.BlockedLayout(
        [1, num_warps], [64, 1], [num_warps, 1], [1, 0]
    )
    wave_total = gl.max(gl.reshape(lane_inclusive, [num_warps, 64]), axis=1)
    totals = gl.convert_layout(wave_total, gl.SliceLayout(0, waves_layout))
    waves = gl.arange(0, num_warps, layout=gl.SliceLayout(1, waves_layout))
    lower = gl.arange(0, num_warps, layout=gl.SliceLayout(0, waves_layout))
    wave_below = gl.sum(
        gl.where(lower[None, :] < waves[:, None], totals[None, :], 0), axis=1
    )
    wave_below = gl.convert_layout(wave_below, wave_total.type.layout)
    lane_below = gl.reshape(
        wave_below[:, None] + gl.reshape(lane_inclusive - lane_total, [num_warps, 64]),
        [num_warps * 64],
    )
    lane_below = gl.convert_layout(lane_below, lane_total.type.layout)
    return gl.cumsum(counts, 1) - counts + lane_below[:, None], gl.sum(totals, axis=0)


@gluon.jit
def _write_selected(
    out_row,
    ids,
    keys,
    live,
    threshold,
    remaining,
    written_above,
    equal_seen,
    num_warps: gl.constexpr,
):
    # Write the ids of the live keys below ``threshold`` (the larger scores)
    # and of the first ``remaining`` keys equal to it, in lane-major order.
    # One scan counts both: the keys below the threshold (fewer than TOPK <
    # 65536) in the low half and the ties (fewer than 65536 per call) in the
    # high half.
    above = live & (keys < threshold)
    equal = live & (keys == threshold)
    exclusive, total = _exclusive_scan(
        above.to(gl.int32) | (equal.to(gl.int32) << 16), num_warps
    )
    equal_rank = equal_seen + (exclusive >> 16)
    take = above | (equal & (equal_rank < remaining))
    position = written_above + (exclusive & 0xFFFF) + gl.minimum(equal_rank, remaining)
    gl.store(out_row + position, ids, mask=take)
    return written_above + (total & 0xFFFF), equal_seen + (total >> 16)


@gluon.jit
def _spare_slots(values, base):
    # Per-lane LDS slots base + lane % 64 for one [lanes, n] tensor row per
    # lane: masked-off lanes of an unmasked scatter write there, apart from
    # each other. Unmasked LDS ops avoid a branch per element.
    lane = gl.arange(0, values.shape[0], layout=gl.SliceLayout(1, values.type.layout))
    return base + lane[:, None] % 64


@gluon.jit
def _count_digits(hist, keys, mask, shift):
    # LDS-atomic histogram of the 8-bit digit at ``shift`` of the masked keys
    # into the 256 entries of ``hist``. Masked-off keys add zero to per-lane
    # bins, apart from each other: unmasked LDS ops avoid a branch per
    # element.
    digits = gl.where(
        mask, ((keys >> shift) & 0xFF).to(gl.int32), _spare_slots(keys, 0)
    )
    hist.atomic_scatter_add(
        gl.reshape(mask.to(gl.int32), [keys.numel]),
        gl.reshape(digits, [keys.numel]),
        0,
    )


@gluon.jit
def _radix_digits(hist_smem, keys, live, topk, num_warps: gl.constexpr):
    # Resolve the threshold key of the topk smallest live keys, 8 bits at a
    # time, stopping once the bucket holding the topk-th key is taken whole.
    # Returns the threshold's resolved high bits, their shift, and how many
    # keys equal to them are taken.
    hist = hist_smem.slice(0, 256)
    _count_digits(hist, keys, live, 24)
    digit, before, bucket, total = _pick_digit(hist, topk, 256, num_warps)
    prefix = digit.to(gl.uint32)
    remaining = gl.minimum(total, topk) - before
    shift = gl.to_tensor(24).to(gl.uint32)
    for p in gl.static_range(1, 4):
        if bucket > remaining:
            _count_digits(
                hist_smem.slice(256 * p, 256),
                keys,
                live & ((keys >> shift) == prefix),
                24 - 8 * p,
            )
            digit, before, bucket, _ = _pick_digit(
                hist_smem.slice(256 * p, 256), remaining, 256, num_warps
            )
            prefix = (prefix << 8) | digit.to(gl.uint32)
            remaining -= before
            shift = gl.to_tensor(24 - 8 * p).to(gl.uint32)
    return prefix, shift, remaining


@gluon.jit
def _select_full_rows(
    out_row,
    row_desc,
    n_cols,
    hist_smem,
    TOPK: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Recovery when the candidates overflow the LDS list, as with many equal
    # or near-equal scores: four 8-bit radix passes over the whole row, then
    # a column-order write. Returns the selected count.
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [64, 1], [num_warps, 1], [1, 0])
    CHUNK: gl.constexpr = 64 * num_warps * VEC
    lane = gl.arange(0, 64 * num_warps, layout=gl.SliceLayout(1, layout))
    cols = (
        lane[:, None] * VEC
        + gl.arange(0, VEC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    prefix = gl.to_tensor(0).to(gl.uint32)
    remaining = gl.to_tensor(TOPK)
    selected = gl.to_tensor(0)
    for p in gl.static_range(4):
        hist = hist_smem.slice(256 * (4 + p), 256)
        for start in range(0, n_cols, CHUNK):
            values = _chunk_scores(row_desc, start, cols, n_cols)
            keys = _select_key(values)
            live = values >= _FP32_LOWEST
            if p > 0:
                live = live & ((keys >> (32 - 8 * p)) == prefix)
            _count_digits(hist, keys, live, 24 - 8 * p)
        digit, before, _, total = _pick_digit(hist, remaining, 256, num_warps)
        if p == 0:
            selected = gl.minimum(total, TOPK)
            remaining = selected
        prefix = (prefix << 8) | digit.to(gl.uint32)
        remaining -= before
    written_above = gl.to_tensor(0)
    equal_seen = gl.to_tensor(0)
    for start in range(0, n_cols, CHUNK):
        values = _chunk_scores(row_desc, start, cols, n_cols)
        written_above, equal_seen = _write_selected(
            out_row,
            start + cols,
            _select_key(values),
            values >= _FP32_LOWEST,
            prefix,
            remaining,
            written_above,
            equal_seen,
            num_warps,
        )
    return selected


@gluon.jit
def _select_listed_row(
    out_row,
    row_desc,
    n_cols,
    hist_smem,
    TOPK: gl.constexpr,
    LIST_VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Steps 3 and 4 of gluon_qsa_block_topk_select_gfx950 for a row of at
    # most 64 * num_warps * LIST_VEC columns, held whole in registers in
    # column order: every finite score is a candidate. Returns the selected
    # count.
    layout: gl.constexpr = gl.BlockedLayout(
        [1, LIST_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    lane = gl.arange(0, 64 * num_warps, layout=gl.SliceLayout(1, layout))
    cols = (
        lane[:, None] * LIST_VEC
        + gl.arange(0, LIST_VEC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    values = _chunk_scores(row_desc, 0, cols, n_cols)
    keys = _select_key(values)
    live = values >= _FP32_LOWEST
    # At most TOPK columns: every finite score is selected (no live key is
    # the all-ones threshold, which only a NaN maps to).
    prefix = gl.to_tensor(0xFFFFFFFF).to(gl.uint32)
    shift = gl.to_tensor(0).to(gl.uint32)
    remaining = gl.to_tensor(0)
    if n_cols > TOPK:
        prefix, shift, remaining = _radix_digits(hist_smem, keys, live, TOPK, num_warps)
    above, equal = _write_selected(
        out_row, cols, keys >> shift, live, prefix, remaining, 0, 0, num_warps
    )
    return above + gl.minimum(equal, remaining)


@gluon.jit
def _list_row_candidates(
    row_desc,
    n_cols,
    group_hist,
    list_scores,
    list_cols,
    TOPK: gl.constexpr,
    GROUP: gl.constexpr,
    GROUP_UNROLL: gl.constexpr,
    BINS: gl.constexpr,
    LIST_CAP: gl.constexpr,
    COMPACT_VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Steps 1 and 2 of gluon_qsa_block_topk_select_gfx950 over the whole row.
    # Returns the candidate count (past LIST_CAP, the list is unused).
    THREADS: gl.constexpr = 64 * num_warps
    # Key bits below the group-histogram digit of a positive score.
    DIGIT_SHIFT: gl.constexpr = 20
    # Lanes own consecutive columns (16-byte vector loads), so lane order is
    # column order. A group is GROUP columns of a lane; compaction takes
    # COMPACT_VEC columns a lane.
    group_layout: gl.constexpr = gl.BlockedLayout(
        [GROUP_UNROLL, GROUP], [64, 1], [num_warps, 1], [1, 0]
    )
    compact_layout: gl.constexpr = gl.BlockedLayout(
        [1, COMPACT_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    # 1. Histogram the live group maxima; the next chunk loads ahead. A lane
    # takes GROUP_UNROLL consecutive groups per chunk.
    GROUP_CHUNK: gl.constexpr = THREADS * GROUP_UNROLL * GROUP
    lane = gl.arange(0, THREADS * GROUP_UNROLL, layout=gl.SliceLayout(1, group_layout))
    cols = (
        lane[:, None] * GROUP
        + gl.arange(0, GROUP, layout=gl.SliceLayout(0, group_layout))[None, :]
    )
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, GROUP_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + GROUP_CHUNK, cols, n_cols)
        group_max = gl.max(values, axis=1)
        keys = _select_key(group_max)
        # Dead groups (past the row or all -inf) add zero to per-lane bins.
        live = group_max > float("-inf")
        digits = gl.where(
            live, gl.minimum(keys >> DIGIT_SHIFT, BINS - 1).to(gl.int32), lane % 64
        )
        group_hist.atomic_scatter_add(live.to(gl.int32), digits, 0)
    bound = _candidate_bound(group_hist, TOPK, BINS, num_warps)

    # 2. Compact the candidates into the list.
    COMPACT_CHUNK: gl.constexpr = THREADS * COMPACT_VEC
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, compact_layout))
    cols = (
        lane[:, None] * COMPACT_VEC
        + gl.arange(0, COMPACT_VEC, layout=gl.SliceLayout(0, compact_layout))[None, :]
    )
    listed = gl.to_tensor(0)
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, COMPACT_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + COMPACT_CHUNK, cols, n_cols)
        keep = values >= bound
        slot, kept = _exclusive_scan(keep.to(gl.int32), num_warps)
        # Overflowing candidates only need to stay in bounds: the list is
        # then unused.
        slot = gl.where(
            keep, gl.minimum(slot + listed, LIST_CAP), _spare_slots(values, LIST_CAP)
        )
        slot = gl.reshape(slot, [COMPACT_CHUNK])
        list_scores.scatter(
            gl.reshape(values.to(gl.int32, bitcast=True), [COMPACT_CHUNK]), slot, 0
        )
        list_cols.scatter(gl.reshape(start + cols, [COMPACT_CHUNK]), slot, 0)
        listed += kept
    return listed


@gluon.jit
def _list_group_candidates(
    row_desc,
    gmax_desc,
    n_cols,
    hist_smem,
    list_scores,
    list_cols,
    TOPK: gl.constexpr,
    SCORE_GROUP: gl.constexpr,
    BINS: gl.constexpr,
    LIST_CAP: gl.constexpr,
    LIST_VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Steps 1 and 2 of gluon_qsa_block_topk_select_gfx950 from the score
    # kernel's group maxima (of SCORE_GROUP consecutive scores), reading the
    # maxima twice and the scores of about TOPK groups only:
    #  a. histogram the maxima and bound the TOPK-th largest by its bucket;
    #  b. list the groups at or above the bound (maximum and id);
    #  c. a histogram of the next eight bits of the listed maxima in that
    #     bucket tightens the bound: at least TOPK groups, so TOPK scores,
    #     are at or above it;
    #  d. the scores of those groups at or above it are the candidates.
    # Returns the candidate count, the kept-group count and the key bound.
    # The count is LIST_CAP + 1 when a list overflows or the maxima give no
    # bound, and past LIST_CAP when the candidates overflow theirs. Only then
    # is the kept-group count not -1: those groups' ids are in the group
    # histogram's storage and hold every score at or above the bound, for
    # _select_kept_groups.
    THREADS: gl.constexpr = 64 * num_warps
    DIGIT_SHIFT: gl.constexpr = 20
    # Group maxima per lane and load.
    GVEC: gl.constexpr = 8
    GCHUNK: gl.constexpr = THREADS * GVEC
    # The kept group ids take the group histogram's storage once the bound
    # is known; 64 spare slots at its end.
    KEPT_CAP: gl.constexpr = BINS - 64
    g_layout: gl.constexpr = gl.BlockedLayout(
        [1, GVEC], [64, 1], [num_warps, 1], [1, 0]
    )
    list_layout: gl.constexpr = gl.BlockedLayout(
        [1, LIST_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    s_layout: gl.constexpr = gl.BlockedLayout(
        [1, SCORE_GROUP], [64, 1], [num_warps, 1], [1, 0]
    )
    group_hist = hist_smem.slice(0, BINS)
    n_groups = gl.cdiv(n_cols, SCORE_GROUP)
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, g_layout))
    cols = (
        lane[:, None] * GVEC
        + gl.arange(0, GVEC, layout=gl.SliceLayout(0, g_layout))[None, :]
    )
    # a. Histogram the live group maxima.
    ahead = _chunk_scores(gmax_desc, 0, cols, n_groups)
    for start in range(0, n_groups, GCHUNK):
        values = ahead
        ahead = _chunk_scores(gmax_desc, start + GCHUNK, cols, n_groups)
        live = values > float("-inf")
        digits = gl.where(
            live,
            gl.minimum(_select_key(values) >> DIGIT_SHIFT, BINS - 1).to(gl.int32),
            _spare_slots(values, 0),
        )
        group_hist.atomic_scatter_add(
            gl.reshape(live.to(gl.int32), [GCHUNK]), gl.reshape(digits, [GCHUNK]), 0
        )
    gl.barrier()
    # The bound of _candidate_bound: the bucket of the TOPK-th largest
    # maximum, with more than TOPK live groups and outside the last bucket.
    digit, above, _, live_groups = _pick_digit(group_hist, TOPK, BINS, num_warps)
    bound = _key_score(((digit.to(gl.uint32) + 1) << DIGIT_SHIFT) - 1)
    listed = gl.to_tensor(LIST_CAP + 1)
    kept_groups = gl.to_tensor(-1)
    kept_bound = gl.to_tensor(0).to(gl.uint32)
    if (live_groups > TOPK) & (digit < BINS - 1):
        # b. List the groups at or above the bound, in column order.
        groups = gl.to_tensor(0)
        ahead = _chunk_scores(gmax_desc, 0, cols, n_groups)
        for start in range(0, n_groups, GCHUNK):
            values = ahead
            ahead = _chunk_scores(gmax_desc, start + GCHUNK, cols, n_groups)
            keep = values >= bound
            slot, kept = _exclusive_scan(keep.to(gl.int32), num_warps)
            slot = gl.where(
                keep,
                gl.minimum(slot + groups, LIST_CAP),
                _spare_slots(values, LIST_CAP),
            )
            slot = gl.reshape(slot, [GCHUNK])
            list_scores.scatter(
                gl.reshape(values.to(gl.int32, bitcast=True), [GCHUNK]), slot, 0
            )
            list_cols.scatter(gl.reshape(start + cols, [GCHUNK]), slot, 0)
            groups += kept
        if groups <= LIST_CAP:
            # c. Tighten the bound on the listed maxima.
            gl.barrier()
            shape: gl.constexpr = [THREADS, LIST_VEC]
            keys = _select_key(
                list_scores.reshape(shape)
                .load(list_layout)
                .to(gl.float32, bitcast=True)
            )
            ids = list_cols.reshape(shape).load(list_layout)
            list_lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, list_layout))
            index = (
                list_lane[:, None] * LIST_VEC
                + gl.arange(0, LIST_VEC, layout=gl.SliceLayout(0, list_layout))[None, :]
            )
            # The next eight bits of the TOPK-th largest maximum, among
            # the listed maxima of its bucket (the buckets above it are
            # taken whole), on one of the recovery's histograms.
            _count_digits(
                hist_smem.slice(BINS + 4 * 256, 256),
                keys,
                (index < groups) & ((keys >> DIGIT_SHIFT) == digit.to(gl.uint32)),
                DIGIT_SHIFT - 8,
            )
            gl.barrier()
            fine, _, _, _ = _pick_digit(
                hist_smem.slice(BINS + 4 * 256, 256), TOPK - above, 256, num_warps
            )
            # The largest key (smallest score) with those digits.
            key_bound = (
                (((digit.to(gl.uint32) << 8) | fine.to(gl.uint32)) + 1)
                << (DIGIT_SHIFT - 8)
            ) - 1
            top = (index < groups) & (keys <= key_bound)
            place, top_groups = _exclusive_scan(top.to(gl.int32), num_warps)
            place = gl.where(
                top, gl.minimum(place, KEPT_CAP), _spare_slots(keys, KEPT_CAP)
            )
            gl.barrier()
            group_hist.scatter(
                gl.reshape(ids, [THREADS * LIST_VEC]),
                gl.reshape(place, [THREADS * LIST_VEC]),
                0,
            )
            if top_groups <= KEPT_CAP:
                # d. The scores of those groups at or above the bound, a
                # group per lane, in column order.
                gl.barrier()
                s_lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, s_layout))
                member = gl.arange(0, SCORE_GROUP, layout=gl.SliceLayout(0, s_layout))
                listed = gl.to_tensor(0)
                for first in range(0, top_groups, THREADS):
                    entry = first + s_lane
                    group = group_hist.gather(gl.minimum(entry, BINS - 1), 0)
                    # Lanes past the last group read past the row.
                    base = gl.where(entry < top_groups, group * SCORE_GROUP, n_cols)
                    s_cols = base[:, None] + member[None, :]
                    scores = cdna4.buffer.load(row_desc, s_cols)
                    take = (
                        (s_cols < n_cols)
                        & (scores >= _FP32_LOWEST)
                        & (_select_key(scores) <= key_bound)
                    )
                    entry_slot, count = _exclusive_scan(take.to(gl.int32), num_warps)
                    entry_slot = gl.where(
                        take,
                        gl.minimum(entry_slot + listed, LIST_CAP),
                        _spare_slots(scores, LIST_CAP),
                    )
                    entry_slot = gl.reshape(entry_slot, [THREADS * SCORE_GROUP])
                    list_scores.scatter(
                        gl.reshape(
                            scores.to(gl.int32, bitcast=True),
                            [THREADS * SCORE_GROUP],
                        ),
                        entry_slot,
                        0,
                    )
                    list_cols.scatter(
                        gl.reshape(s_cols, [THREADS * SCORE_GROUP]), entry_slot, 0
                    )
                    listed += count
                if listed > LIST_CAP:
                    kept_groups = top_groups
                    kept_bound = key_bound
    return listed, kept_groups, kept_bound


@gluon.jit
def _select_kept_groups(
    out_row,
    row_desc,
    n_cols,
    kept_ids,
    kept_groups,
    key_bound,
    hist_smem,
    TOPK: gl.constexpr,
    SCORE_GROUP: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Recovery when the candidates of _list_group_candidates overflow the LDS
    # list, as with many near-equal scores in the kept groups: the selection
    # of _radix_digits and _write_selected over the scores of the kept groups
    # (``kept_ids``, in column order) with keys up to ``key_bound``, read
    # from the row once per pass. Every score at or above the TOPK-th largest
    # is one of them, so the selection is that of the whole row. Returns the
    # selected count.
    THREADS: gl.constexpr = 64 * num_warps
    layout: gl.constexpr = gl.BlockedLayout(
        [1, SCORE_GROUP], [64, 1], [num_warps, 1], [1, 0]
    )
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, layout))
    member = gl.arange(0, SCORE_GROUP, layout=gl.SliceLayout(0, layout))
    prefix = gl.to_tensor(0).to(gl.uint32)
    shift = gl.to_tensor(32).to(gl.uint32)
    remaining = gl.to_tensor(TOPK)
    bucket = gl.to_tensor(TOPK + 1)
    selected = gl.to_tensor(0)
    for p in gl.static_range(4):
        if bucket > remaining:
            hist = hist_smem.slice(256 * (4 + p), 256)
            for first in range(0, kept_groups, THREADS):
                entry = first + lane
                group = kept_ids.gather(gl.minimum(entry, kept_ids.shape[0] - 1), 0)
                # Lanes past the last group read past the row.
                base = gl.where(entry < kept_groups, group * SCORE_GROUP, n_cols)
                cols = base[:, None] + member[None, :]
                scores = cdna4.buffer.load(row_desc, cols)
                keys = _select_key(scores)
                live = (cols < n_cols) & (scores >= _FP32_LOWEST) & (keys <= key_bound)
                if p > 0:
                    live = live & ((keys >> shift) == prefix)
                _count_digits(hist, keys, live, 24 - 8 * p)
            gl.barrier()
            digit, before, bucket, total = _pick_digit(hist, remaining, 256, num_warps)
            if p == 0:
                selected = gl.minimum(total, TOPK)
                remaining = selected
            prefix = (prefix << 8) | digit.to(gl.uint32)
            remaining -= before
            shift = gl.to_tensor(24 - 8 * p).to(gl.uint32)
    written_above = gl.to_tensor(0)
    equal_seen = gl.to_tensor(0)
    for first in range(0, kept_groups, THREADS):
        entry = first + lane
        group = kept_ids.gather(gl.minimum(entry, kept_ids.shape[0] - 1), 0)
        base = gl.where(entry < kept_groups, group * SCORE_GROUP, n_cols)
        cols = base[:, None] + member[None, :]
        scores = cdna4.buffer.load(row_desc, cols)
        keys = _select_key(scores)
        written_above, equal_seen = _write_selected(
            out_row,
            cols,
            keys >> shift,
            (cols < n_cols) & (scores >= _FP32_LOWEST) & (keys <= key_bound),
            prefix,
            remaining,
            written_above,
            equal_seen,
            num_warps,
        )
    return selected


@gluon.jit
def _candidate_bound(
    group_hist, TOPK: gl.constexpr, BINS: gl.constexpr, num_warps: gl.constexpr
):
    # With more than TOPK live groups, the TOPK-th group maximum's bucket
    # bounds the selection; otherwise, or in the last bucket (which holds
    # the negative maxima), every finite score is a candidate. Group maxima
    # are never NaN, so the bucket's low edge is not either.
    DIGIT_SHIFT: gl.constexpr = 20
    digit, _, _, live_groups = _pick_digit(group_hist, TOPK, BINS, num_warps)
    return gl.where(
        (live_groups > TOPK) & (digit < BINS - 1),
        _key_score(((digit.to(gl.uint32) + 1) << DIGIT_SHIFT) - 1),
        _FP32_LOWEST,
    )


@gluon.jit
def _list_chunk_candidates(
    cand_scores,
    cand_cols,
    counts,
    row,
    chunks,
    slab,
    starts_smem,
    list_scores,
    list_cols,
    MAX_CHUNKS: gl.constexpr,
    LIST_CAP: gl.constexpr,
    LIST_VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    # The candidates gluon_qsa_block_topk_select_compact_gfx950 listed for
    # the row's chunks, concatenated in chunk (so column) order into the
    # list. Returns their count, or LIST_CAP + 1 if they do not fit.
    THREADS: gl.constexpr = 64 * num_warps
    CAP: gl.constexpr = THREADS * LIST_VEC
    chunk_layout: gl.constexpr = gl.BlockedLayout(
        [max(MAX_CHUNKS // THREADS, 1)], [64], [num_warps], [0]
    )
    flat_list: gl.constexpr = gl.BlockedLayout([LIST_VEC], [64], [num_warps], [0])
    c = gl.arange(0, MAX_CHUNKS, layout=chunk_layout)
    count = gl.load(counts + row * chunks + c, mask=c < chunks, other=0)
    first = gl.cumsum(count, axis=0) - count
    listed = gl.sum(count, axis=0)
    fits = (listed <= LIST_CAP) & (gl.max(count, axis=0) <= slab)
    # Chunks past the row start past every entry.
    starts_smem.store(gl.where(c < chunks, first, LIST_CAP + 1))
    index = gl.arange(0, CAP, layout=flat_list)
    # The chunk of each list entry: the last chunk starting at or before it.
    chunk = gl.zeros([CAP], gl.int32, flat_list)
    for b in gl.static_range(MAX_CHUNKS.bit_length() - 1):
        probe = starts_smem.gather(chunk + (MAX_CHUNKS >> (b + 1)), 0)
        chunk = gl.where(probe <= index, chunk + (MAX_CHUNKS >> (b + 1)), chunk)
    live = fits & (index < listed)
    source = (row.to(gl.int64) * chunks + chunk) * slab + (
        index - starts_smem.gather(chunk, 0)
    )
    list_scores.store(gl.load(cand_scores + source, mask=live, other=0))
    list_cols.store(gl.load(cand_cols + source, mask=live, other=0))
    return gl.where(fits, listed, LIST_CAP + 1)


@gluon.jit(
    launch_metadata=_select_metadata,
    do_not_specialize=[
        "n_cols",
        "stride_l_n",
        "stride_o_n",
        "stride_len",
        "chunks",
        "slab",
        "chunk_min_cols",
        "stride_g_n",
        "group_min_cols",
    ],
    do_not_specialize_on_alignment=["lengths"],
)
def gluon_qsa_block_topk_select_gfx950(
    logits,
    lengths,
    out,
    cand_scores,
    cand_cols,
    counts,
    group_max,
    n_cols,
    stride_l_n,
    stride_o_n,
    stride_len,
    chunks,
    slab,
    chunk_min_cols,
    stride_g_n,
    group_min_cols,
    HAS_LENGTHS: gl.constexpr,
    TOPK: gl.constexpr,
    GROUP: gl.constexpr,
    LIST_VEC: gl.constexpr,
    GROUP_UNROLL: gl.constexpr,
    CHUNKED: gl.constexpr,
    MAX_CHUNKS: gl.constexpr,
    SCORE_GROUP: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Top-TOPK selection of a row's finite scores, one program per row:
    #  1. Each lane's GROUP consecutive scores form a group. The TOPK-th
    #     largest group maximum is a lower bound of the TOPK-th largest
    #     score: a histogram of the group maxima bounds it by the low edge
    #     of its bucket. Buckets split the positive floats by their top 11
    #     bits below the sign (1/8 octave); negative maxima share the last
    #     bucket with zero and denormals.
    #  2. The scores at or above the bound are compacted, in column order,
    #     into an LDS list of at most CAP entries.
    #  3. 8-bit radix passes over the list resolve the threshold, stopping
    #     once the bucket holding the TOPK-th score is taken whole.
    #  4. The ids above the threshold and the first ones equal to it are
    #     written in increasing column order: ties keep the smallest block
    #     ids, like the portable bitonic selection.
    # Candidates overflowing the list take _select_full_rows instead, or
    # _select_kept_groups when they are the scores of the kept groups of
    # _list_group_candidates.
    # CHUNKED rows longer than chunk_min_cols take steps 1 and 2 from the
    # histogram and compaction passes over chunks (the same list). With
    # SCORE_GROUP > 0, rows longer than group_min_cols take them from the
    # score kernel's group maxima (_list_group_candidates) instead: any
    # list holding every score at or above the TOPK-th largest gives the
    # same selection.
    THREADS: gl.constexpr = 64 * num_warps
    CAP: gl.constexpr = THREADS * LIST_VEC
    BINS: gl.constexpr = 2048
    COMPACT_VEC: gl.constexpr = 32
    list_layout: gl.constexpr = gl.BlockedLayout(
        [1, LIST_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    row = gl.program_id(0)
    # The launcher checks 16-byte aligned rows.
    row_ptr = gl.multiple_of(logits + row.to(gl.int64) * stride_l_n, 16)
    out_row = out + row.to(gl.int64) * stride_o_n
    if HAS_LENGTHS:
        # Score tails may be uninitialized. Bound every pass by the live prefix.
        n_cols = gl.minimum(
            gl.maximum(gl.load(lengths + row * stride_len), 0), n_cols
        ).to(gl.int32)
    # Columns are 32-bit; the row fits the descriptor's 32-bit byte range.
    row_desc = cdna4.buffer.make_buffer_descriptor(row_ptr, n_cols * 4)

    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # The group histogram's BINS bins, then eight 256-bin histograms for the
    # 8-bit radix passes. The lists hold LIST_CAP entries and 64 spare slots
    # past their end, see _spare_slots.
    LIST_CAP: gl.constexpr = CAP - 64
    GROUP_REGION: gl.constexpr = BINS
    HIST_SIZE: gl.constexpr = GROUP_REGION + 8 * 256
    hist_smem = gl.allocate_shared_memory(gl.int32, [HIST_SIZE], smem_layout)
    list_scores = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    list_cols = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    group_hist = hist_smem.slice(0, BINS)

    if n_cols <= LIST_CAP:
        # A row that fits the list is its own candidate list: steps 3 and 4
        # run on the scores as loaded, with no histogram of group maxima and
        # no compaction.
        hist_smem.slice(GROUP_REGION, 4 * 256).store(
            gl.zeros(
                [4 * 256],
                gl.int32,
                gl.BlockedLayout([4 * 256 // THREADS], [64], [num_warps], [0]),
            )
        )
        gl.barrier()
        selected = _select_listed_row(
            out_row,
            row_desc,
            n_cols,
            hist_smem.slice(GROUP_REGION, 4 * 256),
            TOPK,
            LIST_VEC,
            num_warps,
        )
    else:
        hist_smem.store(
            gl.zeros(
                [HIST_SIZE],
                gl.int32,
                gl.BlockedLayout([HIST_SIZE // THREADS], [64], [num_warps], [0]),
            )
        )
        # Kept groups of an overflowing candidate list (_list_group_candidates).
        kept_groups = gl.to_tensor(-1)
        kept_bound = gl.to_tensor(0).to(gl.uint32)
        if SCORE_GROUP > 0:
            if n_cols > group_min_cols:
                # The launcher checks 16-byte aligned rows of group maxima.
                gmax_ptr = gl.multiple_of(group_max + row.to(gl.int64) * stride_g_n, 16)
                listed, kept_groups, kept_bound = _list_group_candidates(
                    row_desc,
                    cdna4.buffer.make_buffer_descriptor(
                        gmax_ptr, gl.cdiv(n_cols, SCORE_GROUP) * 4
                    ),
                    n_cols,
                    hist_smem,
                    list_scores,
                    list_cols,
                    TOPK,
                    SCORE_GROUP,
                    BINS,
                    LIST_CAP,
                    LIST_VEC,
                    num_warps,
                )
                if listed > LIST_CAP:
                    # The recovery's histograms held the group maxima's digits.
                    gl.barrier()
                    hist_smem.slice(GROUP_REGION + 4 * 256, 4 * 256).store(
                        gl.zeros(
                            [4 * 256],
                            gl.int32,
                            gl.BlockedLayout(
                                [4 * 256 // THREADS], [64], [num_warps], [0]
                            ),
                        )
                    )
            else:
                listed = _list_row_candidates(
                    row_desc,
                    n_cols,
                    group_hist,
                    list_scores,
                    list_cols,
                    TOPK,
                    GROUP,
                    GROUP_UNROLL,
                    BINS,
                    LIST_CAP,
                    COMPACT_VEC,
                    num_warps,
                )
        elif CHUNKED:
            if n_cols > chunk_min_cols:
                # The chunk starts reuse the group histogram's storage.
                listed = _list_chunk_candidates(
                    cand_scores,
                    cand_cols,
                    counts,
                    row,
                    chunks,
                    slab,
                    group_hist.slice(0, MAX_CHUNKS),
                    list_scores,
                    list_cols,
                    MAX_CHUNKS,
                    LIST_CAP,
                    LIST_VEC,
                    num_warps,
                )
            else:
                listed = _list_row_candidates(
                    row_desc,
                    n_cols,
                    group_hist,
                    list_scores,
                    list_cols,
                    TOPK,
                    GROUP,
                    GROUP_UNROLL,
                    BINS,
                    LIST_CAP,
                    COMPACT_VEC,
                    num_warps,
                )
        else:
            listed = _list_row_candidates(
                row_desc,
                n_cols,
                group_hist,
                list_scores,
                list_cols,
                TOPK,
                GROUP,
                GROUP_UNROLL,
                BINS,
                LIST_CAP,
                COMPACT_VEC,
                num_warps,
            )

        if listed <= LIST_CAP:
            # 3. Resolve the threshold on the list.
            shape: gl.constexpr = [THREADS, LIST_VEC]
            keys = _select_key(
                list_scores.reshape(shape)
                .load(list_layout)
                .to(gl.float32, bitcast=True)
            )
            list_lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, list_layout))
            index = (
                list_lane[:, None] * LIST_VEC
                + gl.arange(0, LIST_VEC, layout=gl.SliceLayout(0, list_layout))[None, :]
            )
            live = index < listed
            prefix, shift, remaining = _radix_digits(
                hist_smem.slice(GROUP_REGION, 8 * 256), keys, live, TOPK, num_warps
            )
            # 4. Write the selection in column order.
            _write_selected(
                out_row,
                list_cols.reshape(shape).load(list_layout),
                keys >> shift,
                live,
                prefix,
                remaining,
                0,
                0,
                num_warps,
            )
            selected = gl.minimum(listed, TOPK)
        elif kept_groups >= 0:
            selected = _select_kept_groups(
                out_row,
                row_desc,
                n_cols,
                group_hist,
                kept_groups,
                kept_bound,
                hist_smem.slice(GROUP_REGION, 8 * 256),
                TOPK,
                max(SCORE_GROUP, 1),
                num_warps,
            )
        else:
            selected = _select_full_rows(
                out_row,
                row_desc,
                n_cols,
                hist_smem.slice(GROUP_REGION, 8 * 256),
                TOPK,
                COMPACT_VEC,
                num_warps,
            )
    # Fewer than TOPK finite scores: pad with -1.
    pad = gl.arange(0, TOPK, layout=out_layout)
    gl.store(
        out_row + pad,
        gl.full([TOPK], -1, gl.int32, out_layout),
        mask=pad >= selected,
    )


def _chunked_select_metadata(grid, kernel, args):
    # The histogram and compaction passes each read the rows' scores once.
    rows = args["logits"].shape[0]
    return {
        "name": kernel.name,
        "bytes": rows * args["n_cols"] * 4 + rows * args["BINS"] * 4,
    }


@gluon.jit
def _row_chunk(
    lengths,
    row,
    chunk,
    n_cols,
    chunks,
    stride_len,
    HAS_LENGTHS: gl.constexpr,
    GRAN: gl.constexpr,
):
    # Columns [start, end) of a row's chunk: the row's live prefix split into
    # ``chunks`` spans of whole load waves (GRAN columns), on device, so the
    # grid depends only on the row count and the score width.
    if HAS_LENGTHS:
        n_cols = gl.minimum(
            gl.maximum(gl.load(lengths + row * stride_len), 0), n_cols
        ).to(gl.int32)
    span = gl.cdiv(gl.cdiv(n_cols, chunks), GRAN) * GRAN
    start = chunk * span
    return n_cols, start, gl.minimum(start + span, n_cols)


@gluon.jit(
    launch_metadata=_chunked_select_metadata,
    do_not_specialize=[
        "n_cols",
        "stride_l_n",
        "stride_len",
        "chunks",
        "chunk_min_cols",
    ],
    do_not_specialize_on_alignment=["lengths"],
)
def gluon_qsa_block_topk_select_histogram_gfx950(
    logits,
    lengths,
    hist,
    summary,
    n_cols,
    stride_l_n,
    stride_len,
    chunks,
    chunk_min_cols,
    HAS_LENGTHS: gl.constexpr,
    BINS: gl.constexpr,
    GROUP: gl.constexpr,
    VEC: gl.constexpr,
    TOPK: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Pass 1 of the chunked selection: a (row, chunk) program histograms its
    # group maxima (GROUP consecutive live scores), with the digits of
    # gluon_qsa_block_topk_select_gfx950's step 1. The row's TOPK-th group
    # maximum is at least each chunk's own TOPK-th, so its digit is at most
    # the smallest chunk's: a chunk stores only its bins from its first
    # nonzero one to its own TOPK-th digit (all of them with fewer live
    # groups), plus that band and its live group count.
    THREADS: gl.constexpr = 64 * num_warps
    CHUNK: gl.constexpr = THREADS * VEC
    DIGIT_SHIFT: gl.constexpr = 20
    layout: gl.constexpr = gl.BlockedLayout(
        [1, VEC // GROUP, GROUP], [64, 1, 1], [num_warps, 1, 1], [2, 1, 0]
    )
    flat: gl.constexpr = gl.BlockedLayout([BINS // THREADS], [64], [num_warps], [0])
    pid = gl.program_id(0)
    row = pid // chunks
    chunk = pid % chunks
    n_cols, start, end = _row_chunk(
        lengths, row, chunk, n_cols, chunks, stride_len, HAS_LENGTHS, CHUNK
    )
    hist_smem = gl.allocate_shared_memory(
        gl.int32, [BINS], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    # Rows up to chunk_min_cols are selected whole by the last pass.
    if (n_cols > chunk_min_cols) & (start < end):
        # The launcher checks 16-byte aligned rows.
        row_ptr = gl.multiple_of(logits + row.to(gl.int64) * stride_l_n, 16)
        row_desc = cdna4.buffer.make_buffer_descriptor(row_ptr, n_cols * 4)
        hist_smem.store(gl.zeros([BINS], gl.int32, flat))
        lane = gl.arange(
            0, THREADS, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout))
        )
        group = gl.arange(
            0, VEC // GROUP, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout))
        )
        member = gl.arange(
            0, GROUP, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout))
        )
        cols = (lane[:, None] * VEC + group[None, :] * GROUP)[:, :, None] + member[
            None, None, :
        ]
        ahead = _chunk_scores(row_desc, start, cols, end)
        for offset in range(start, end, CHUNK):
            values = ahead
            ahead = _chunk_scores(row_desc, offset + CHUNK, cols, end)
            group_max = gl.max(values, axis=2)
            # Dead groups (past the chunk or all -inf) add zero to per-lane
            # bins.
            live = group_max > float("-inf")
            digits = gl.where(
                live,
                gl.minimum(_select_key(group_max) >> DIGIT_SHIFT, BINS - 1).to(
                    gl.int32
                ),
                _spare_slots(group_max, 0),
            )
            hist_smem.atomic_scatter_add(
                gl.reshape(live.to(gl.int32), [CHUNK // GROUP]),
                gl.reshape(digits, [CHUNK // GROUP]),
                0,
            )
        first, _, _, live_groups = _pick_digit(hist_smem, 1, BINS, num_warps)
        last, _, _, _ = _pick_digit(hist_smem, TOPK, BINS, num_warps)
        last = gl.where(live_groups >= TOPK, last, BINS - 1)
        counts = hist_smem.load(flat)
        bins = gl.arange(0, BINS, layout=flat)
        gl.store(
            hist + pid.to(gl.int64) * BINS + bins,
            counts,
            mask=(bins >= first) & (bins <= last),
        )
        gl.store(summary + pid * 4, first)
        gl.store(summary + pid * 4 + 1, last)
        gl.store(summary + pid * 4 + 2, live_groups)


@gluon.jit(
    launch_metadata=_chunked_select_metadata,
    do_not_specialize=[
        "n_cols",
        "stride_l_n",
        "stride_len",
        "chunks",
        "slab",
        "chunk_min_cols",
    ],
    do_not_specialize_on_alignment=["lengths"],
)
def gluon_qsa_block_topk_select_compact_gfx950(
    logits,
    lengths,
    hist,
    summary,
    cand_scores,
    cand_cols,
    counts,
    n_cols,
    stride_l_n,
    stride_len,
    chunks,
    slab,
    chunk_min_cols,
    HAS_LENGTHS: gl.constexpr,
    TOPK: gl.constexpr,
    BINS: gl.constexpr,
    VEC: gl.constexpr,
    MAX_CHUNKS: gl.constexpr,
    num_warps: gl.constexpr,
):
    # Pass 2: every program finds its row's candidate bound from the row's
    # group-maximum histogram, as gluon_qsa_block_topk_select_gfx950 does,
    # and lists its chunk's scores at or above it, in column order, in the
    # chunk's slab of ``slab`` entries; a count past the slab sends the row
    # to the merge's recovery.
    THREADS: gl.constexpr = 64 * num_warps
    CHUNK: gl.constexpr = THREADS * VEC
    DIGIT_SHIFT: gl.constexpr = 20
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [64, 1], [num_warps, 1], [1, 0])
    flat: gl.constexpr = gl.BlockedLayout([BINS // THREADS], [64], [num_warps], [0])
    pid = gl.program_id(0)
    row = pid // chunks
    chunk = pid % chunks
    n_cols, start, end = _row_chunk(
        lengths, row, chunk, n_cols, chunks, stride_len, HAS_LENGTHS, CHUNK
    )
    listed = gl.to_tensor(0)
    hist_smem = gl.allocate_shared_memory(
        gl.int32, [BINS], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    # A [BAND_CHUNKS, BAND_BINS] tile of histogram bands per load.
    BAND_CHUNKS: gl.constexpr = 64
    BAND_BINS: gl.constexpr = 64
    band_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 64], [num_warps, 1], [1, 0]
    )
    chunk_layout: gl.constexpr = gl.BlockedLayout(
        [max(MAX_CHUNKS // THREADS, 1)], [64], [num_warps], [0]
    )
    # Rows up to chunk_min_cols are selected whole by the last pass.
    if (n_cols > chunk_min_cols) & (start < end):
        row_ptr = gl.multiple_of(logits + row.to(gl.int64) * stride_l_n, 16)
        row_desc = cdna4.buffer.make_buffer_descriptor(row_ptr, n_cols * 4)
        # The row histogram over the chunks' common band: the TOPK-th group
        # maximum's digit is in it.
        span = gl.cdiv(gl.cdiv(n_cols, chunks), CHUNK) * CHUNK
        active = gl.cdiv(n_cols, span)
        c = gl.arange(0, MAX_CHUNKS, layout=chunk_layout)
        on = c < active
        row_chunk = row * chunks + c
        c_first = gl.load(summary + row_chunk * 4, mask=on, other=BINS)
        c_last = gl.load(summary + row_chunk * 4 + 1, mask=on, other=BINS)
        live_groups = gl.sum(
            gl.load(summary + row_chunk * 4 + 2, mask=on, other=0), axis=0
        )
        low = gl.min(c_first, axis=0)
        high = gl.min(c_last, axis=0)
        hist_smem.store(gl.zeros([BINS], gl.int32, flat))
        # Band bins, BAND_BINS at a time, of BAND_CHUNKS chunks per load.
        band = gl.arange(0, BAND_BINS, layout=gl.SliceLayout(0, band_layout))
        band_chunk = gl.arange(0, BAND_CHUNKS, layout=gl.SliceLayout(1, band_layout))
        for b0 in range(low, high + 1, BAND_BINS):
            b = b0 + band
            sums = gl.zeros([BAND_BINS], gl.int32, gl.SliceLayout(0, band_layout))
            for c0 in range(0, active, BAND_CHUNKS):
                band_rows = row * chunks + c0 + band_chunk
                on_c = c0 + band_chunk < active
                lo_c = gl.load(summary + band_rows * 4, mask=on_c, other=BINS)
                take = (
                    on_c[:, None] & (b[None, :] >= lo_c[:, None]) & (b[None, :] <= high)
                )
                sums += gl.sum(
                    gl.load(
                        hist + band_rows.to(gl.int64)[:, None] * BINS + b[None, :],
                        mask=take,
                        other=0,
                    ),
                    axis=0,
                )
            hist_smem.atomic_scatter_add(
                sums, gl.minimum(b, BINS - 1), 0, mask=b <= high
            )
        # The candidate bound of gluon_qsa_block_topk_select_gfx950's step 1:
        # bins outside the band are zero here, but the TOPK-th group maximum
        # and every larger one are in it, and the live count is the row's.
        digit, _, _, _ = _pick_digit(hist_smem, TOPK, BINS, num_warps)
        bound = gl.where(
            (live_groups > TOPK) & (digit < BINS - 1),
            _key_score(((digit.to(gl.uint32) + 1) << DIGIT_SHIFT) - 1),
            _FP32_LOWEST,
        )
        lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, layout))
        cols = (
            lane[:, None] * VEC
            + gl.arange(0, VEC, layout=gl.SliceLayout(0, layout))[None, :]
        )
        slab_base = pid.to(gl.int64) * slab
        ahead = _chunk_scores(row_desc, start, cols, end)
        for offset in range(start, end, CHUNK):
            values = ahead
            ahead = _chunk_scores(row_desc, offset + CHUNK, cols, end)
            keep = values >= bound
            position, kept = _exclusive_scan(keep.to(gl.int32), num_warps)
            position += listed
            store = keep & (position < slab)
            gl.store(
                cand_scores + slab_base + position,
                values.to(gl.int32, bitcast=True),
                mask=store,
            )
            gl.store(cand_cols + slab_base + position, offset + cols, mask=store)
            listed += kept
    gl.store(counts + pid, listed)


def _launch_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    out: torch.Tensor | None,
    block_q: int,
    heads_pad: int,
    chunk_tiles: int,
    group_max: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> torch.Tensor:
    # launch_gluon_qsa_block_scores_gfx950 with an explicit tile: block_q
    # query rows of heads_pad (zero-padded) heads share each key tile.

    rows, num_heads, head_dim = query.shape
    num_blocks = page_table.shape[1] * page_size
    if out is None:
        out = torch.empty((rows, num_blocks), dtype=torch.float32, device=query.device)
    elif out.shape != (rows, num_blocks) or out.stride(-1) != 1:
        raise ValueError("QSA score output must be [rows, blocks] with contiguous rows")
    logits = out
    if rows == 0 or num_blocks == 0:
        return logits
    if query.stride(-1) != 1 or key_cache.stride(-1) != 1:
        raise ValueError("QSA indexer query and key head dims must be contiguous")
    # Key rows are copied to LDS in 16-byte pieces.
    if head_dim % 8 or key_cache.stride(0) % 8 or key_cache.data_ptr() % 16:
        raise ValueError("QSA indexer key rows must be 16-byte aligned")
    # Query and page-table buffer loads take 32-bit byte offsets; the key
    # cache is gathered with 64-bit pointers from 32-bit slot ids.
    for tensor in (query, page_table):
        span = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        if (span + 1) * tensor.element_size() > 1 << 31:
            raise ValueError("Gluon QSA indexer query/page table exceed 2 GiB")
    if key_cache.shape[0] >= 1 << 31:
        raise ValueError("Gluon QSA indexer key cache exceeds 2**31 slots")
    # A tile's scores are buffer-stored from its first row's base pointer.
    if ((block_q - 1) * logits.stride(0) + num_blocks) * 4 > 1 << 31:
        raise ValueError("Gluon QSA score tile rows exceed 2 GiB")
    if group_max is not None:
        # Group maxima store like the scores, from the tile's first row.
        groups = triton.cdiv(num_blocks, 4 * _SCORE_GROUP) * 4
        if (
            group_max.shape != (rows, groups)
            or group_max.dtype != torch.float32
            or group_max.stride(-1) != 1
        ):
            raise ValueError("QSA group maxima must be FP32 [rows, groups]")
        if ((block_q - 1) * group_max.stride(0) + groups) * 4 > 1 << 31:
            raise ValueError("Gluon QSA group-maximum tile rows exceed 2 GiB")
    row_tiles = triton.cdiv(rows, block_q)
    # Spread the block tiles over programs until the GPU is full.
    # Splits come in multiples of the XCD count (see the kernel); the extra
    # splits past the last tile have no work.
    col_splits = min(
        triton.cdiv(num_blocks, _SCORE_BLOCK_N),
        triton.cdiv(_SCORE_TARGET_PROGRAMS, row_tiles),
    )
    col_splits = triton.cdiv(col_splits, _NUM_XCDS) * _NUM_XCDS
    args = (
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        logits,
        logits if group_max is None else group_max,
        rows,
        num_blocks,
        page_size,
        col_splits,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        page_table.stride(0),
        logits.stride(0),
        0 if group_max is None else group_max.stride(0),
        _SELECT_GROUP_MIN_COLS,
    )
    constants = dict(
        NUM_HEADS=num_heads,
        HEADS_PAD=heads_pad,
        HEAD_DIM=head_dim,
        # The MFMA reduces 32 elements per step; padded dims load zeros.
        HEAD_DIM_PAD=max(32, triton.next_power_of_2(head_dim)),
        BLOCK_Q=block_q,
        BLOCK_N=_SCORE_BLOCK_N,
        NUM_STAGES=_SCORE_STAGES,
        CHUNK_TILES=chunk_tiles,
        NUM_XCDS=_NUM_XCDS,
        GROUP=0 if group_max is None else _SCORE_GROUP,
        num_warps=4,
    )
    if warm_variants:
        # The score width decides whether a launch stores group maxima, and
        # a prefill's width grows with its context: compile the other kind.
        other = _SCORE_GROUP - constants["GROUP"]
        compile_ahead(
            gluon_qsa_block_scores_gfx950, *args, **constants | {"GROUP": other}
        )
    gluon_qsa_block_scores_gfx950[(row_tiles * col_splits,)](*args, **constants)
    return logits


def _large_score_tile(num_heads: int) -> dict[str, int]:
    # Prefill-sized batches: 16 query rows of 4 heads share each key tile.
    heads_pad = triton.next_power_of_2(num_heads)
    return {
        "block_q": max(1, _SCORE_LARGE_BLOCK_M // heads_pad),
        "heads_pad": heads_pad,
        "chunk_tiles": _SCORE_LARGE_CHUNK_TILES,
    }


def launch_gluon_qsa_block_scores_gfx950(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int | None,
    out: torch.Tensor | None = None,
    group_max: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> torch.Tensor:
    """Score every compressed block for each query row.

    Args:
        query: Index queries shaped ``[rows, heads, head_dim]`` with a
            contiguous last dimension; row and head strides are free.
        key_cache: Compressed keys shaped ``[slots, 1, head_dim]`` with
            16-byte aligned rows.
        page_table: Compressed-cache page ids shaped ``[requests, pages]``.
        request_indices: Owning request per row; a request's rows are
            contiguous.
        complete_blocks: Fully compressed block count per row.
        page_size: Compressed rows per page.
        queries_per_request: Uniform consecutive rows per request, or
            ``None`` for ragged runs. It only picks the tile: small batches
            of one row per request score one row per tile.
        out: Optional FP32 destination shaped ``[rows, pages * page_size]``
            with a contiguous last dimension.
        group_max: Optional FP32 destination shaped
            :func:`qsa_score_group_max_shape`. Rows of a request with more
            complete blocks than the selection reads whole (32768) receive
            the maximum of each 16 consecutive scores below the row's
            ``complete_blocks``; groups wholly past it, and shorter
            requests' rows, are not written.
        warm_variants: Also compile, without launching, this tile's kernel
            for the other choice of storing group maxima.

    Returns:
        FP32 scores shaped ``[rows, pages * page_size]``: ``sum_h relu(q_h .
        k)`` below each row's ``complete_blocks``. Values outside that prefix
        are undefined. Scores do not depend on the tile.
    """

    num_heads = query.shape[1]
    if query.shape[0] >= _SCORE_LARGE_ROWS:
        tile = _large_score_tile(num_heads)
    else:
        heads_pad = triton.next_power_of_2(num_heads)
        if queries_per_request == 1:
            # One row per tile: a tile spanning requests scores each
            # request's run after the other. Zero heads fill the MFMA rows.
            tile = {"block_q": 1, "heads_pad": max(heads_pad, _SCORE_BLOCK_M)}
        else:
            tile = {
                "block_q": max(1, _SCORE_BLOCK_M // heads_pad),
                "heads_pad": heads_pad,
            }
        tile["chunk_tiles"] = _SCORE_CHUNK_TILES
    return _launch_block_scores(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        out=out,
        group_max=group_max,
        warm_variants=warm_variants,
        **tile,
    )


def qsa_score_group_max_shape(
    rows: int, cols: int, topk: int
) -> tuple[int, int] | None:
    """Shape of the group maxima that speed up selecting ``topk`` of ``cols`` scores.

    ``None`` when the selection takes no maxima: rows of at most ``cols``
    scores are selected as fast without them, and a row of fewer than
    ``topk`` groups has no bound from its maxima. Otherwise pass an FP32
    tensor of this shape as ``group_max`` to
    :func:`launch_gluon_qsa_block_scores_gfx950` and then, with the same
    valid counts and ``topk``, to
    :func:`launch_gluon_qsa_block_topk_select_gfx950`.
    """
    if cols <= _SELECT_GROUP_MIN_COLS or topk * _SCORE_GROUP > _SELECT_GROUP_MIN_COLS:
        return None
    # Whole 16-byte loads per row.
    return rows, triton.cdiv(cols, 4 * _SCORE_GROUP) * 4


def _select_chunks(rows: int, cols: int) -> int:
    """Column chunks per long row; 1 selects every row in one program.

    Batches of up to _SELECT_CHUNKED_ROWS rows spread each row longer than
    _SELECT_CHUNK_MIN_COLS over the GPU. The passes run on every call of such
    a batch, nearly empty when its rows are short (7-8 us): at 32 rows (8
    verify requests) they cost more at short contexts than they gained at
    512k tokens. Larger batches' rows are also bounded by the KV pool, and
    one program per row fills more of the GPU (512 rows: two chunks per row
    measured 8% slower). The grid follows the row count and the score width
    only.
    """
    if rows > _SELECT_CHUNKED_ROWS or cols <= _SELECT_CHUNK_MIN_COLS:
        return 1
    return min(
        _SELECT_MAX_CHUNKS,
        _SELECT_CHUNK_TARGET_PROGRAMS // rows,
        triton.cdiv(cols, _SELECT_CHUNK_COLS),
    )


def _warm_select_variants(
    logits: torch.Tensor,
    lengths: torch.Tensor | None,
    selected: torch.Tensor,
    topk: int,
) -> None:
    # Compiles the selection kernels of launch_gluon_qsa_block_topk_select_gfx950
    # for this row count at every score width: one program per row, with and
    # without group maxima, and the chunk passes of small batches. The width
    # of a prefill's scores follows its context, so startup alone reaches
    # only some of them.
    rows, cols = logits.shape
    cap = max(_SELECT_LIST, 2 * topk)
    group = cap // (2 * topk)
    has_lengths = lengths is not None
    stride_len = lengths.stride(0) if has_lengths else 0
    warps = _SELECT_LARGE_WARPS if rows >= _SELECT_LARGE_ROWS else _SELECT_WARPS
    chunked = rows <= _SELECT_CHUNKED_ROWS
    kinds = [(False, 0)]
    if topk * _SCORE_GROUP <= _SELECT_GROUP_MIN_COLS:
        kinds.append((False, _SCORE_GROUP))
    if chunked:
        kinds.append((True, 0))
    # Int32 scratch and FP32 maxima stand in by type; nothing launches.
    for is_chunked, score_group in kinds:
        compile_ahead(
            gluon_qsa_block_topk_select_gfx950,
            logits,
            lengths,
            selected,
            selected,
            selected,
            selected,
            logits if score_group else selected,
            cols,
            logits.stride(0),
            selected.stride(0),
            stride_len,
            1,
            0,
            _SELECT_CHUNK_MIN_COLS,
            logits.stride(0) if score_group else 0,
            _SELECT_GROUP_MIN_COLS,
            HAS_LENGTHS=has_lengths,
            TOPK=topk,
            GROUP=group,
            LIST_VEC=cap // (64 * warps),
            GROUP_UNROLL=_SELECT_GROUP_UNROLL if rows < _SELECT_UNROLL_ROWS else 1,
            CHUNKED=is_chunked,
            MAX_CHUNKS=_SELECT_MAX_CHUNKS,
            SCORE_GROUP=score_group,
            num_warps=warps,
            **extern_compile_options(),
        )
    if not chunked:
        return
    compile_ahead(
        gluon_qsa_block_topk_select_histogram_gfx950,
        logits,
        lengths,
        selected,
        selected,
        cols,
        logits.stride(0),
        stride_len,
        1,
        _SELECT_CHUNK_MIN_COLS,
        HAS_LENGTHS=has_lengths,
        BINS=_SELECT_BINS,
        GROUP=group,
        VEC=_SELECT_CHUNK_VEC,
        TOPK=topk,
        num_warps=_SELECT_CHUNK_WARPS,
        **extern_compile_options(),
    )
    compile_ahead(
        gluon_qsa_block_topk_select_compact_gfx950,
        logits,
        lengths,
        selected,
        selected,
        selected,
        selected,
        selected,
        cols,
        logits.stride(0),
        stride_len,
        1,
        0,
        _SELECT_CHUNK_MIN_COLS,
        HAS_LENGTHS=has_lengths,
        TOPK=topk,
        BINS=_SELECT_BINS,
        VEC=_SELECT_CHUNK_VEC,
        MAX_CHUNKS=_SELECT_MAX_CHUNKS,
        num_warps=_SELECT_CHUNK_WARPS,
        **extern_compile_options(),
    )


def launch_gluon_qsa_block_topk_select_gfx950(
    logits: torch.Tensor,
    topk: int,
    *,
    lengths: torch.Tensor | None,
    out: torch.Tensor | None = None,
    group_max: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> torch.Tensor:
    """Select each row's ``topk`` largest finite scores.

    Args:
        logits: FP32 scores shaped ``[rows, cols]`` with 16-byte aligned,
            contiguous rows; ``-inf`` and NaN entries are never selected.
        topk: Entries selected per row, a power of two below 65536.
        lengths: Per-row valid column counts, clamped to the score width.
            Pass None to scan full rows. Columns past the counts are not read.
        out: Optional int32 destination shaped ``[rows, topk]`` with a
            contiguous last dimension.
        group_max: Optional FP32 tensor shaped
            :func:`qsa_score_group_max_shape` with 16-byte aligned,
            contiguous rows; a width and ``topk`` without such a shape take
            none. For rows of more than 32768 valid columns, the
            maximum of each 16 consecutive scores below the valid count, as
            :func:`launch_gluon_qsa_block_scores_gfx950` stores them. Those
            rows then read the maxima and the scores of about ``topk`` groups
            instead of every score; the selection is the same.
        warm_variants: Also compile, without launching, the kernels that
            this row count selects for other score widths, with and without
            group maxima.

    Returns:
        Int32 column ids shaped ``[rows, topk]`` in increasing order, padded
        with ``-1`` when a row has fewer than ``topk`` finite scores. Ties at
        the threshold keep the smaller column id, like the portable selection.
    """

    rows, cols = logits.shape
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    elif out.shape != (rows, topk) or out.stride(-1) != 1:
        raise ValueError("QSA top-k output must be [rows, topk] with contiguous rows")
    selected = out
    if rows == 0:
        return selected
    if logits.stride(-1) != 1:
        raise ValueError("QSA top-k logits must be contiguous per row")
    # Rows load as 16-byte vectors.
    if logits.stride(0) % 4 or logits.data_ptr() % 16:
        raise ValueError("QSA top-k logits rows must be 16-byte aligned")
    if cols >= 1 << 29:
        raise ValueError("QSA top-k rows exceed the 2 GiB buffer-load reach")
    if topk >= 1 << 16 or topk & (topk - 1):
        raise ValueError("QSA top-k selection needs a power-of-two topk < 65536")
    # Rows of up to GROUP * topk scores list every finite score, so the
    # list must hold them: its 4096 entries keep 64 spare slots.
    cap = max(_SELECT_LIST, 2 * topk)
    group = cap // (2 * topk)
    has_lengths = lengths is not None
    stride_len = lengths.stride(0) if has_lengths else 0
    if group_max is not None:
        shape = qsa_score_group_max_shape(rows, cols, topk)
        if shape is None:
            raise ValueError(
                f"QSA selection of {topk} from {cols} scores takes no group "
                "maxima (qsa_score_group_max_shape)"
            )
        if (
            group_max.shape != shape
            or group_max.dtype != torch.float32
            or group_max.stride(-1) != 1
            or group_max.stride(0) % 4
            or group_max.data_ptr() % 16
        ):
            raise ValueError(
                "QSA group maxima must be FP32, shaped "
                "qsa_score_group_max_shape, with 16-byte aligned rows"
            )
    if warm_variants:
        _warm_select_variants(logits, lengths, selected, topk)
    # Group maxima replace the chunk passes.
    chunks = 1 if group_max is not None else _select_chunks(rows, cols)
    if chunks > 1:
        # Long rows: histogram and compaction passes over (row, chunk)
        # programs list each row's candidates for the last pass.
        gran = 64 * _SELECT_CHUNK_WARPS * _SELECT_CHUNK_VEC
        slab = min(triton.cdiv(triton.cdiv(cols, chunks), gran) * gran, cap)
        # Per-chunk histogram bands and (first bin, last bin, live groups).
        hist = torch.empty(
            (rows * chunks, _SELECT_BINS), dtype=torch.int32, device=logits.device
        )
        summary = torch.empty(
            (rows * chunks, 4), dtype=torch.int32, device=logits.device
        )
        cand_scores = torch.empty(
            (rows * chunks * slab,), dtype=torch.int32, device=logits.device
        )
        cand_cols = torch.empty_like(cand_scores)
        counts = torch.empty((rows * chunks,), dtype=torch.int32, device=logits.device)
        gluon_qsa_block_topk_select_histogram_gfx950[(rows * chunks,)](
            logits,
            lengths,
            hist,
            summary,
            cols,
            logits.stride(0),
            stride_len,
            chunks,
            _SELECT_CHUNK_MIN_COLS,
            HAS_LENGTHS=has_lengths,
            BINS=_SELECT_BINS,
            GROUP=group,
            VEC=_SELECT_CHUNK_VEC,
            TOPK=topk,
            num_warps=_SELECT_CHUNK_WARPS,
            **extern_compile_options(),
        )
        gluon_qsa_block_topk_select_compact_gfx950[(rows * chunks,)](
            logits,
            lengths,
            hist,
            summary,
            cand_scores,
            cand_cols,
            counts,
            cols,
            logits.stride(0),
            stride_len,
            chunks,
            slab,
            _SELECT_CHUNK_MIN_COLS,
            HAS_LENGTHS=has_lengths,
            TOPK=topk,
            BINS=_SELECT_BINS,
            VEC=_SELECT_CHUNK_VEC,
            MAX_CHUNKS=_SELECT_MAX_CHUNKS,
            num_warps=_SELECT_CHUNK_WARPS,
            **extern_compile_options(),
        )
    else:
        slab = 0
        cand_scores = cand_cols = counts = selected
    warps = _SELECT_LARGE_WARPS if rows >= _SELECT_LARGE_ROWS else _SELECT_WARPS
    gluon_qsa_block_topk_select_gfx950[(rows,)](
        logits,
        lengths,
        selected,
        cand_scores,
        cand_cols,
        counts,
        selected if group_max is None else group_max,
        cols,
        logits.stride(0),
        selected.stride(0),
        stride_len,
        chunks,
        slab,
        _SELECT_CHUNK_MIN_COLS,
        0 if group_max is None else group_max.stride(0),
        _SELECT_GROUP_MIN_COLS,
        HAS_LENGTHS=has_lengths,
        TOPK=topk,
        GROUP=group,
        LIST_VEC=cap // (64 * warps),
        GROUP_UNROLL=_SELECT_GROUP_UNROLL if rows < _SELECT_UNROLL_ROWS else 1,
        CHUNKED=chunks > 1,
        MAX_CHUNKS=_SELECT_MAX_CHUNKS,
        SCORE_GROUP=0 if group_max is None else _SCORE_GROUP,
        num_warps=warps,
        **extern_compile_options(),
    )
    return selected


def launch_gluon_qsa_block_topk_stream_gfx950(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    max_partial_bytes: int,
    warm_variants: bool = False,
) -> torch.Tensor:
    """Select each query row's ``block_topk`` best blocks within a score budget.

    Scores rows in chunks whose FP32 scores fit ``max_partial_bytes`` and
    selects each chunk's blocks before scoring the next, so the selection
    equals that of :func:`launch_gluon_qsa_block_scores_gfx950` followed by
    :func:`launch_gluon_qsa_block_topk_select_gfx950` over all rows.

    Args:
        query, key_cache, page_table, request_indices, complete_blocks,
            page_size: As :func:`launch_gluon_qsa_block_scores_gfx950`.
        block_topk: Blocks selected per row, a power of two below 65536.
        max_partial_bytes: Scratch budget for one chunk's scores; it must
            hold at least one row of ``pages * page_size`` FP32 scores.
        warm_variants: Also compile, without launching, the kernels that
            these row counts select at other score widths.

    Returns:
        Int32 block ids shaped ``[rows, block_topk]`` in increasing order,
        padded with ``-1`` for rows with fewer complete blocks.
    """

    rows = query.shape[0]
    num_blocks = page_table.shape[1] * page_size
    selected = torch.empty((rows, block_topk), dtype=torch.int32, device=query.device)
    if rows == 0:
        return selected
    chunk_rows = min(rows, max_partial_bytes // (4 * max(num_blocks, 1)))
    if chunk_rows == 0:
        raise ValueError(
            f"QSA streaming budget of {max_partial_bytes} bytes cannot hold one "
            f"row of {num_blocks} FP32 block scores"
        )
    scores = torch.empty(
        (chunk_rows, num_blocks), dtype=torch.float32, device=query.device
    )
    # Long rows are selected from their group maxima.
    shape = qsa_score_group_max_shape(chunk_rows, num_blocks, block_topk)
    group_max = (
        None
        if shape is None
        else torch.empty(shape, dtype=torch.float32, device=query.device)
    )
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        # Streamed chunks are prefill-sized: wide M tiles share each key tile.
        chunk = _launch_block_scores(
            query[start:end],
            key_cache,
            page_table,
            request_indices[start:end],
            complete_blocks[start:end],
            page_size=page_size,
            out=scores[: end - start],
            group_max=None if group_max is None else group_max[: end - start],
            warm_variants=warm_variants,
            **_large_score_tile(query.shape[1]),
        )
        launch_gluon_qsa_block_topk_select_gfx950(
            chunk,
            block_topk,
            lengths=complete_blocks[start:end],
            out=selected[start:end],
            group_max=None if group_max is None else group_max[: end - start],
            warm_variants=warm_variants,
        )
    return selected
