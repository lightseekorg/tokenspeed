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

"""DSA indexer logits and top-k Gluon kernels for AMD GFX1250."""

from __future__ import annotations

import collections
from collections.abc import Sequence
from functools import cache

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.indexing import (
    _check_packed_fp8_inputs,
    gluon_dsa_decode_topk_fp8_gfx1250,
    gluon_dsa_prefill_topk_fp8_gfx1250,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.standard_cache_logits import (
    gluon_dsa_decode_topk_standard_gfx1250,
    gluon_dsa_prefill_topk_standard_gfx1250,
    gluon_kpool_prefill_topk_fp8_gfx1250,
    gluon_kpool_prefill_topk_fp8_plan_gfx1250,
)

__all__ = [
    "launch_gluon_dsa_decode_topk_fp8_gfx1250",
    "launch_gluon_dsa_decode_topk_standard_gfx1250",
    "launch_gluon_dsa_owned_page_logits_gfx1250",
    "gluon_dsa_kpool_prefill_logits_gfx1250",
    "gluon_dsa_kpool_prefill_plan_logits_gfx1250",
    "gluon_dsa_logical_topk_gfx1250",
    "gluon_dsa_row_bounded_candidates_gfx1250",
    "gluon_dsa_row_bounded_candidates_supported",
    "gluon_dsa_row_bounded_logical_topk_gfx1250",
    "launch_gluon_dsa_prefill_topk_fp8_gfx1250",
    "launch_gluon_dsa_prefill_topk_standard_gfx1250",
]

_RADIX_BITS = (12, 12, 8)
_RADIX0_BITS = gl.constexpr(_RADIX_BITS[0])
_RADIX1_BITS = gl.constexpr(_RADIX_BITS[1])
_RADIX2_BITS = gl.constexpr(_RADIX_BITS[2])
_MAX_BUCKETS = gl.constexpr(1 << max(_RADIX_BITS))
_TOPK_BLOCK_N = 4096
_TOPK_NUM_WARPS = 16
# Row-bounded selection plans for its rows' lengths, not the buffer's width:
# KVP owned rows hold a few thousand columns of a table-wide buffer, so every
# pass streams the row instead of compacting the first pass's bucket, over
# tiles and warps twice the wide plan's, halving the dependent loads per pass.
_ROW_BOUNDED_TOPK_BLOCK_N = 8192
_ROW_BOUNDED_TOPK_NUM_WARPS = 32
# Two of those 32-warp programs fill a compute unit. Past this many rows per
# unit, the wide plan's tiles and warps keep twice the rows resident.
_ROW_BOUNDED_TOPK_ROWS_PER_CU = 2
# Its first pass buckets 8 bits into one histogram copy per lane, so no two
# lanes of a wave meet on an LDS word however the exponents cluster; the two
# later passes take 12 bits each.
_ROW_BOUNDED_TOPK_RADIX0_BITS = 8
_ROW_BOUNDED_TOPK_HIST_REPLICAS = 32
# The fused candidate gather stages a row's page positions in LDS, at most
# this many (64 KB); a wider row's later pages map through global memory (a
# KVP8 decode table spans --max-model-len: 16386 pages at 1048560 tokens).
_ROW_BOUNDED_CANDIDATE_MAX_PAGES = 16384
_TOPK_WAVES_PER_EU = 1
_TOPK_HIST_REPLICAS = 4
# The wide plan compacts its first pass's bucket only from this width; below
# it, rows take the row-bounded plan's per-lane first pass.
_TOPK_COMPACT_MIN_COLS = 65536
# Compacting rows walk their two sweeps on twice the warps and tiles, which
# doubles the loads in flight of a latency-bound row; the selection and its
# order are unchanged.
_TOPK_COMPACT_BLOCK_N = 8192
_TOPK_COMPACT_NUM_WARPS = 32
# From rows this long, their first pass counts only the buckets above the one
# where a sample estimates _SAMPLE_REACH * topk keys: a causal row's first
# _SAMPLE_HEAD and last _SAMPLE_TAIL keys (sinks, local context) whole, and
# _SAMPLE_RUNS runs of _SAMPLE_RUN keys evenly spaced between them.
_SAMPLE_MIN_LEN = gl.constexpr(65536)
_SAMPLE_HEAD = gl.constexpr(1024)
_SAMPLE_TAIL = gl.constexpr(4096)
_SAMPLE_RUNS = gl.constexpr(32)
_SAMPLE_RUN = gl.constexpr(256)
_SAMPLE_REACH = gl.constexpr(4)
# Wide rows up to two per compute unit split their first pass and compaction
# sweep over segments on programs of their own, at most this many: a lone
# program per row walks its latency-bound sweeps with other units idle.
# While one program per unit leaves a row at least _WIDE_SPLIT_LONE_SEGMENTS
# segments, it takes as many; more rows share units two programs each, whose
# sweeps store through branches.
_WIDE_SPLIT_MAX_SEGMENTS = 8
_WIDE_SPLIT_LONE_SEGMENTS = 3
# Prefill rows over wide workspaces score and select in launch pairs of at
# most this many rows per compute unit, whole rounds of the wide plan's two
# programs per unit: a short last round costs as much as a full one.
_PREFILL_TOPK_ROWS_PER_CU = 2
# The split plan lists a row's first-pass bucket in global memory, at most this
# many keys (larger buckets finish on one program), and ranks the list CHUNK
# keys at a time.
_WIDE_SPLIT_CANDIDATES = 16384
_WIDE_SPLIT_CHUNK = 4096
_DECODE_TOPK_BLOCK_N = 8192
_DECODE_TOPK_NUM_WARPS = 32
_DECODE_TOPK_WAVES_PER_EU = 1
_DECODE_TOPK_HIST_REPLICAS = 8
# Decode launches of at most this many rows over buffers at least this wide
# split each row over BLOCK_N-key tiles: one CTA per row serializes the whole
# radix select, while split rows run in parallel.
_SPLIT_TOPK_MAX_ROWS = 32
_SPLIT_TOPK_MIN_COLS = 16384
_SPLIT_TOPK_BLOCK_N = 4096
# Every tile scans the 4096-bin histogram; more threads shorten that scan.
_SPLIT_TOPK_NUM_WARPS = 32
# From this many rows the programs take 16 warps; fewer rows keep 32 warps,
# which the longest rows need.
_SPLIT_TOPK_MANY_ROWS = 8
_SPLIT_TOPK_MANY_ROWS_NUM_WARPS = 16
# A row's programs take its tiles in turn, as many across the rows as give each
# compute unit this many: buffers as wide as a 1M max-model-len, mostly past
# the rows' ends, would otherwise launch a program for each of their tiles.
_SPLIT_TOPK_PROGRAMS_PER_CU = 2
# The row's last tile ranks the threshold bucket's keys from a list of at most
# CANDIDATES keys, CHUNK at a time; larger buckets (heavy ties) stream the row
# again.
_SPLIT_TOPK_CANDIDATES = 16384
_SPLIT_TOPK_CHUNK = 2048
# Per row: the first-pass histogram, then the packed output counter and the
# tile arrival counter.
_SPLIT_TOPK_WORKSPACE_STRIDE = (1 << max(_RADIX_BITS)) + 32
# LDS copies of the histogram that the histogram launch counts into.
_SPLIT_TOPK_HIST_REPLICAS = 2
_STANDARD_DECODE_BLOCK_N = 32
_STANDARD_DECODE_CHUNK_N = 64
_STANDARD_DECODE_NUM_WARPS = 1
_STANDARD_DECODE_WAVES_PER_EU = 4
_STANDARD_PREFILL_BLOCK_N = 256
_STANDARD_PREFILL_NUM_WARPS = 8
_STANDARD_PREFILL_WAVES_PER_EU = 1
# Score groups of consecutive prefill rows per program over the union of their
# workspace ranges when the inputs allow it.
_GROUPED_PREFILL_SCORER = True
_KPOOL_SCORE_BLOCK_N = 128
_KPOOL_SCORE_NUM_WARPS = 4
_KPOOL_SCORE_WAVES_PER_EU = 4
_KPOOL_PLAN_PAIR_ROWS = True
_KPOOL_PLAN_PAIR_WAVES_PER_EU = 3
# Prefill and KPool scorers split each row's columns over enough programs to
# give every compute unit this many, so short batches still fill the GPU.
_SCORE_SPLIT_PROGRAMS_PER_CU = 4


@cache
def _device_compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _score_split_cols(
    rows: int,
    columns: int,
    block_n: int,
    device: torch.device,
) -> int:
    """Return the per-program column span for ``rows`` scorer rows.

    The span is a multiple of ``block_n`` and is passed as a runtime argument,
    so changing batch sizes do not recompile the scorer.
    """
    programs = _SCORE_SPLIT_PROGRAMS_PER_CU * _device_compute_units(device.index)
    splits = min(triton.cdiv(programs, rows), triton.cdiv(columns, block_n))
    return triton.cdiv(triton.cdiv(columns, max(splits, 1)), block_n) * block_n


@gluon.constexpr_function
def _vector_layout(
    NUM_WARPS: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    return gl.BlockedLayout([LOAD_ELEMS], [32], [NUM_WARPS], [0])


@gluon.jit
def _fp32_to_topk_key(x):
    """Map descending FP32 order to ascending unsigned integer order."""
    bits = x.to(gl.uint32, bitcast=True)
    sign = bits & 0x80000000
    return bits ^ gl.where(sign != 0, 0, 0x7FFFFFFF)


@gluon.jit
def _load_topk_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    """Load one tile; only the tail is masked, so full tiles keep 128-bit loads.

    These loads run inside the tile loops, where gfx1250 buffer loads lower to
    32-bit accesses, so they use global loads.
    """
    offsets = tile_start + gl.arange(0, BLOCK_N, layout=value_layout)
    offsets = gl.max_contiguous(gl.multiple_of(offsets.to(gl.int32), 4), 4)
    if IS_TAIL:
        valid = offsets < candidate_len
        values = gl.load(candidate_logits + offsets, mask=valid, other=-float("inf"))
    else:
        valid = gl.full([BLOCK_N], True, gl.int1, layout=value_layout)
        values = gl.load(candidate_logits + offsets)
    return offsets, values, valid


@gluon.jit
def _add_histogram_tile(
    values,
    valid,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    FIRST_PASS: gl.constexpr,
):
    keys = _fp32_to_topk_key(values)
    if FIRST_PASS:
        prefix_match = valid
    else:
        prefix_match = valid & ((keys >> (shift + radix_bits)) == prefix)
    slots = ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32)
    if FIRST_PASS and HIST_REPLICAS > 1:
        # Lanes of one wave that share a bucket would serialize on one LDS word;
        # spreading them over adjacent replicas puts them in different banks.
        lanes = gl.arange(0, BLOCK_N, layout=value_layout) // LOAD_ELEMS
        slots = slots * HIST_REPLICAS + (lanes & (HIST_REPLICAS - 1))
    shared_histogram.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        slots,
        axis=0,
        mask=prefix_match,
    )


@gluon.jit
def _accumulate_histogram_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    FIRST_PASS: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    _, values, valid = _load_topk_tile(
        candidate_logits, tile_start, candidate_len, value_layout, BLOCK_N, IS_TAIL
    )
    _add_histogram_tile(
        values,
        valid,
        prefix,
        shared_histogram,
        shift,
        radix_bits,
        value_layout,
        BLOCK_N,
        LOAD_ELEMS,
        HIST_REPLICAS,
        FIRST_PASS,
    )


@gluon.jit
def _accumulate_histogram_tile_pair(
    candidate_logits,
    tile_start,
    candidate_len,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    FIRST_PASS: gl.constexpr,
):
    """Issue two full tiles' loads before either tile's LDS atomics."""
    _, first_values, first_valid = _load_topk_tile(
        candidate_logits, tile_start, candidate_len, value_layout, BLOCK_N, False
    )
    _, second_values, second_valid = _load_topk_tile(
        candidate_logits,
        tile_start + BLOCK_N,
        candidate_len,
        value_layout,
        BLOCK_N,
        False,
    )
    _add_histogram_tile(
        first_values,
        first_valid,
        prefix,
        shared_histogram,
        shift,
        radix_bits,
        value_layout,
        BLOCK_N,
        LOAD_ELEMS,
        HIST_REPLICAS,
        FIRST_PASS,
    )
    _add_histogram_tile(
        second_values,
        second_valid,
        prefix,
        shared_histogram,
        shift,
        radix_bits,
        value_layout,
        BLOCK_N,
        LOAD_ELEMS,
        HIST_REPLICAS,
        FIRST_PASS,
    )


@gluon.jit
def _stream_histogram_tiles(
    candidate_logits,
    candidate_len,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    FIRST_PASS: gl.constexpr,
):
    """Count the row's full tiles, each tile's loads issued before the tile
    ahead of it is counted. Two tiles a step keep their own registers (a
    loop-carried copy would wait on the load); prefetches past the last full
    tile reload it instead of reading past the row, and are not counted."""
    num_tiles = candidate_len // BLOCK_N
    last_start = gl.maximum(num_tiles - 1, 0) * BLOCK_N
    if num_tiles > 0:
        _, values_a, valid_a = _load_topk_tile(
            candidate_logits, 0, candidate_len, value_layout, BLOCK_N, False
        )
        for tile in range(0, num_tiles, 2):
            _, values_b, valid_b = _load_topk_tile(
                candidate_logits,
                gl.minimum((tile + 1) * BLOCK_N, last_start),
                candidate_len,
                value_layout,
                BLOCK_N,
                False,
            )
            gl.amd.hint.sched_barrier()
            _add_histogram_tile(
                values_a,
                valid_a,
                prefix,
                shared_histogram,
                shift,
                radix_bits,
                value_layout,
                BLOCK_N,
                LOAD_ELEMS,
                HIST_REPLICAS,
                FIRST_PASS,
            )
            _, values_a, valid_a = _load_topk_tile(
                candidate_logits,
                gl.minimum((tile + 2) * BLOCK_N, last_start),
                candidate_len,
                value_layout,
                BLOCK_N,
                False,
            )
            gl.amd.hint.sched_barrier()
            if tile + 1 < num_tiles:
                _add_histogram_tile(
                    values_b,
                    valid_b,
                    prefix,
                    shared_histogram,
                    shift,
                    radix_bits,
                    value_layout,
                    BLOCK_N,
                    LOAD_ELEMS,
                    HIST_REPLICAS,
                    FIRST_PASS,
                )


@gluon.jit
def _candidate_positions(page, logical_offsets, values, mask, PAGE: gl.constexpr):
    """Return selected columns' logical positions, given the logical page of
    each column's page, and their scores; -1 and -inf where a score is -inf."""
    live = mask & (values > float("-inf"))
    return gl.where(live, page * PAGE + logical_offsets % PAGE, -1), gl.where(
        live, values, float("-inf")
    )


@gluon.jit
def _stage_row_positions(
    row_positions, candidate_len, PAGE: gl.constexpr, SLOTS: gl.constexpr
):
    """Copy the logical pages of a row's pages into LDS while the radix passes
    run, for the emit's last store to map its columns through."""
    layout: gl.constexpr = _vector_layout(
        gl.num_warps(), SLOTS // (32 * gl.num_warps())
    )
    shared_positions = gl.allocate_shared_memory(
        gl.int32,
        [SLOTS],
        gl.PaddedSharedLayout.with_identity_for([[SLOTS, 1]], [SLOTS], [0]),
    )
    slots = gl.arange(0, SLOTS, layout=layout)
    shared_positions.store(
        gl.amd.cdna5.buffer_load(
            row_positions,
            slots,
            mask=slots < (candidate_len + PAGE - 1) // PAGE,
            other=-1,
        )
    )
    return shared_positions


@gluon.jit
def _emit_topk_tile(
    candidate_logits,
    block_table,
    tile_start,
    candidate_len,
    candidate_start,
    threshold,
    count_greater,
    remaining,
    written_greater,
    written_equal,
    shared_output_counters,
    out,
    row,
    req,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    out_stride: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PREFIX_SHIFT: gl.constexpr,
    IS_DECODE: gl.constexpr,
    SCAN_EMIT: gl.constexpr,
    IS_TAIL: gl.constexpr,
    TOPK: gl.constexpr,
):
    """Write one tile's selected keys and return the running output counts.

    SCAN_EMIT ranks keys with an exclusive scan of the greater and equal flags
    plus the running counts, which the block carries because it walks tiles in
    order; ties keep the lowest offsets. Otherwise keys reserve positions with
    LDS atomics on two counters: lanes then serialize on one word, but each
    tile skips the block-wide scan, which suits latency-bound decode rows.
    """
    offsets, values, valid = _load_topk_tile(
        candidate_logits, tile_start, candidate_len, value_layout, BLOCK_N, IS_TAIL
    )
    keys = _fp32_to_topk_key(values)
    compared_keys = keys if PREFIX_SHIFT == 0 else keys >> PREFIX_SHIFT
    greater = valid & (compared_keys < threshold)
    equal = valid & (compared_keys == threshold)
    if SCAN_EMIT:
        gl.static_assert(
            BLOCK_N < 32768, "packed int32 tile counts need fewer than 32768 keys"
        )
        flags = greater.to(gl.int32) | (equal.to(gl.int32) << 16)
        ranks = gl.cumsum(flags, 0) - flags
        greater_position = written_greater + (ranks & 0xFFFF)
        equal_rank = written_equal + (ranks >> 16)
        tile_counts = gl.sum(flags, axis=0)
        written_greater += tile_counts & 0xFFFF
        written_equal += tile_counts >> 16
    else:
        reservation = shared_output_counters.atomic_scatter_add(
            gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
            gl.where(greater, 0, 1).to(gl.int32),
            axis=0,
            mask=greater | equal,
        )
        greater_position = reservation
        equal_rank = reservation
    write = (greater & (greater_position < count_greater)) | (
        equal & (equal_rank < remaining)
    )
    position = gl.where(greater, greater_position, count_greater + equal_rank)
    logical_offsets = candidate_start + offsets.to(gl.int32)
    if IS_DECODE:
        block_idx = logical_offsets // page_size
        block_offset = logical_offsets - block_idx * page_size
        page = gl.load(
            block_table + req * block_table_cols + block_idx,
            mask=write & (block_idx < block_table_cols),
            other=0,
        ).to(gl.int32)
        output_values = page * page_size + block_offset
    else:
        output_values = logical_offsets
    if SCAN_EMIT:
        # Unwritten keys land past the row's outputs, a lane's in its own word.
        lane_slot = offsets.to(gl.int32) // (BLOCK_N // (32 * gl.num_warps()))
        slot = gl.where(write, position, TOPK + (lane_slot & (TOPK - 1)))
        shared_output_counters.slice(0, 2 * TOPK).scatter(output_values, slot, axis=0)
    else:
        gl.store(out + row * out_stride + position, output_values, mask=write)
    return written_greater, written_equal


@gluon.jit
def _emit_topk(
    candidate_logits,
    block_table,
    candidate_len,
    candidate_start,
    threshold,
    count_greater,
    remaining,
    shared_output_counters,
    out,
    scores_out,
    shared_positions,
    scores_stride,
    row,
    req,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    out_stride: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PREFIX_SHIFT: gl.constexpr,
    IS_DECODE: gl.constexpr,
    SCAN_EMIT: gl.constexpr,
    POSITION_PAGE: gl.constexpr,
    POSITION_SLOTS: gl.constexpr,
    TOPK: gl.constexpr,
    positions=None,
    positions_stride=0,
    POSITION_TAIL: gl.constexpr = False,
):
    """Emit keys above the threshold and the remaining ties into the row's output.

    SCAN_EMIT stages the row's outputs in the histogram's LDS, idle once the
    passes end, and stores them once after the last tile: a masked global
    store per key would branch around each element. With POSITION_TAIL a
    row's pages past the POSITION_SLOTS staged in LDS map through its
    positions in global memory.
    """
    if SCAN_EMIT:
        gl.barrier()
    written_greater = gl.full([], 0, gl.int32)
    written_equal = gl.full([], 0, gl.int32)
    full_end = candidate_len & -BLOCK_N
    for tile_start in range(0, full_end, BLOCK_N):
        written_greater, written_equal = _emit_topk_tile(
            candidate_logits,
            block_table,
            tile_start,
            candidate_len,
            candidate_start,
            threshold,
            count_greater,
            remaining,
            written_greater,
            written_equal,
            shared_output_counters,
            out,
            row,
            req,
            block_table_cols,
            page_size,
            out_stride,
            value_layout,
            BLOCK_N,
            PREFIX_SHIFT,
            IS_DECODE,
            SCAN_EMIT,
            False,
            TOPK,
        )
    if full_end < candidate_len:
        _emit_topk_tile(
            candidate_logits,
            block_table,
            full_end,
            candidate_len,
            candidate_start,
            threshold,
            count_greater,
            remaining,
            written_greater,
            written_equal,
            shared_output_counters,
            out,
            row,
            req,
            block_table_cols,
            page_size,
            out_stride,
            value_layout,
            BLOCK_N,
            PREFIX_SHIFT,
            IS_DECODE,
            SCAN_EMIT,
            True,
            TOPK,
        )
    if SCAN_EMIT:
        output_layout: gl.constexpr = _vector_layout(
            gl.num_warps(), TOPK // (32 * gl.num_warps())
        )
        output_offsets = gl.arange(0, TOPK, layout=output_layout)
        gl.barrier()
        selected = shared_output_counters.slice(0, TOPK).load(output_layout)
        if scores_out is not None:
            # Every output holds a selected column of the row.
            page = shared_positions.gather(
                gl.minimum(selected // POSITION_PAGE, POSITION_SLOTS - 1), axis=0
            )
            if POSITION_TAIL:
                tail = selected // POSITION_PAGE >= POSITION_SLOTS
                page = gl.where(
                    tail,
                    gl.amd.cdna5.buffer_load(
                        positions + row * positions_stride,
                        selected // POSITION_PAGE,
                        mask=tail,
                        other=-1,
                    ),
                    page,
                )
            selected, scores = _candidate_positions(
                page,
                selected,
                gl.amd.cdna5.buffer_load(candidate_logits, selected - candidate_start),
                selected >= 0,
                POSITION_PAGE,
            )
            gl.store(scores_out + row * scores_stride + output_offsets, scores)
        gl.store(out + row * out_stride + output_offsets, selected)


@gluon.jit
def _select_bucket(
    counts,
    remaining,
    bucket_offsets,
    group_layout: gl.constexpr,
):
    """Return the bucket holding the remaining-th key, the count before it, and its count."""
    buckets: gl.constexpr = counts.shape[0]
    count_pairs = counts.reshape([buckets // 2, 2])
    count_low, count_high = gl.split(count_pairs)
    count_low = gl.convert_layout(count_low, group_layout)
    count_high = gl.convert_layout(count_high, group_layout)
    group_counts = count_low + count_high
    cumulative = gl.cumsum(group_counts, 0)
    before_group = cumulative - group_counts
    selected_group = (before_group < remaining) & (cumulative >= remaining)

    bucket_pairs = bucket_offsets.reshape([buckets // 2, 2])
    bucket_low, bucket_high = gl.split(bucket_pairs)
    bucket_low = gl.convert_layout(bucket_low, group_layout)
    bucket_high = gl.convert_layout(bucket_high, group_layout)
    select_low = before_group + count_low >= remaining
    selected_bucket = gl.where(select_low, bucket_low, bucket_high)
    selected_greater = before_group + gl.where(select_low, 0, count_low)
    selected_count = gl.where(select_low, count_low, count_high)
    # Only one group is selected, so sums publish its fields; the greater count
    # is below topk <= 2048 and fits beside the 12-bit bucket.
    packed = selected_bucket.to(gl.uint32) | (selected_greater.to(gl.uint32) << 12)
    packed = gl.sum(gl.where(selected_group, packed, 0), axis=0)
    bucket_count = gl.sum(gl.where(selected_group, selected_count, 0), axis=0)
    return packed & 0xFFF, ((packed >> 12) & 0x7FF).to(gl.int32), bucket_count


@gluon.jit
def _replica_counts(
    histogram,
    slot_layout: gl.constexpr,
    first_layout: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """The replicated first-pass histogram's bucket counts."""
    counts = histogram.load(slot_layout)
    counts = gl.sum(counts.reshape([1 << _RADIX0_BITS, HIST_REPLICAS]), axis=1)
    return gl.convert_layout(counts, first_layout)


@gluon.jit
def _sample_threshold_bucket(
    candidate_logits,
    candidate_len,
    histogram,
    slot_zeros,
    topk: gl.constexpr,
    slot_layout: gl.constexpr,
    first_layout: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """Return the first-pass bucket down to which the row likely holds
    ``_SAMPLE_REACH * topk`` keys.

    A causal row's first and last keys (sinks, local context) count whole,
    in two replicas; short runs evenly spaced between them stand for the
    rest, in the other two, each key for the share of the row it covers.
    """
    gl.static_assert(HIST_REPLICAS == 4, "the sample keeps two pairs of replicas")
    head_elems: gl.constexpr = _SAMPLE_HEAD // (32 * gl.num_warps())
    head_layout: gl.constexpr = _vector_layout(gl.num_warps(), head_elems)
    tail_elems: gl.constexpr = _SAMPLE_TAIL // (32 * gl.num_warps())
    tail_layout: gl.constexpr = _vector_layout(gl.num_warps(), tail_elems)
    sample_elems: gl.constexpr = (_SAMPLE_RUNS * _SAMPLE_RUN) // (32 * gl.num_warps())
    sample_layout: gl.constexpr = _vector_layout(gl.num_warps(), sample_elems)
    digits: gl.constexpr = 32 - _RADIX0_BITS

    head = gl.arange(0, _SAMPLE_HEAD, layout=head_layout)
    head_keys = _fp32_to_topk_key(gl.load(candidate_logits + head))
    histogram.atomic_scatter_add(
        gl.full([_SAMPLE_HEAD], 1, gl.int32, layout=head_layout),
        (head_keys >> digits).to(gl.int32) * HIST_REPLICAS
        + 2
        + ((head // head_elems) & 1),
        axis=0,
    )
    tail = gl.arange(0, _SAMPLE_TAIL, layout=tail_layout)
    tail_keys = _fp32_to_topk_key(
        gl.load(candidate_logits + (candidate_len - _SAMPLE_TAIL) + tail)
    )
    histogram.atomic_scatter_add(
        gl.full([_SAMPLE_TAIL], 1, gl.int32, layout=tail_layout),
        (tail_keys >> digits).to(gl.int32) * HIST_REPLICAS
        + 2
        + ((tail // tail_elems) & 1),
        axis=0,
    )
    interior = candidate_len - _SAMPLE_HEAD - _SAMPLE_TAIL
    spacing = interior // _SAMPLE_RUNS
    index = gl.arange(0, _SAMPLE_RUNS * _SAMPLE_RUN, layout=sample_layout)
    run_start = (
        _SAMPLE_HEAD + (index // _SAMPLE_RUN) * spacing + (spacing - _SAMPLE_RUN) // 2
    ) & -4
    run_keys = _fp32_to_topk_key(
        gl.load(candidate_logits + run_start + index % _SAMPLE_RUN)
    )
    histogram.atomic_scatter_add(
        gl.full([_SAMPLE_RUNS * _SAMPLE_RUN], 1, gl.int32, layout=sample_layout),
        (run_keys >> digits).to(gl.int32) * HIST_REPLICAS
        + ((index // sample_elems) & 1),
        axis=0,
    )
    counts = histogram.load(slot_layout).reshape([1 << _RADIX0_BITS, 2, 2])
    sampled, whole = gl.split(gl.sum(counts, axis=2))
    scale = interior.to(gl.float32) / (_SAMPLE_RUNS * _SAMPLE_RUN)
    estimate = gl.convert_layout(
        whole.to(gl.float32) + sampled.to(gl.float32) * scale, first_layout
    )
    cumulative = gl.cumsum(estimate, 0)
    high = gl.sum((cumulative < _SAMPLE_REACH * topk).to(gl.int32), axis=0)
    gl.barrier()
    histogram.store(slot_zeros)
    gl.barrier()
    return gl.minimum(high, (1 << _RADIX0_BITS) - 1)


@gluon.jit
def _add_bounded_tile(
    values,
    valid,
    histogram,
    high,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """Count a tile's keys in first-pass buckets ``[0, high]``."""
    digits = (_fp32_to_topk_key(values) >> (32 - _RADIX0_BITS)).to(gl.int32)
    lanes = gl.arange(0, BLOCK_N, layout=value_layout) // LOAD_ELEMS
    histogram.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        digits * HIST_REPLICAS + (lanes & (HIST_REPLICAS - 1)),
        axis=0,
        mask=valid & (digits <= high),
    )


@gluon.jit
def _bounded_first_pass(
    candidate_logits,
    candidate_len,
    histogram,
    high,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """Count the row's keys in first-pass buckets ``[0, high]``, each full
    tile's loads issued before the tile ahead of it is counted (as
    :func:`_stream_histogram_tiles`)."""
    full_end = candidate_len & -BLOCK_N
    num_tiles = full_end // BLOCK_N
    last_start = gl.maximum(num_tiles - 1, 0) * BLOCK_N
    if num_tiles > 0:
        _, values_a, valid_a = _load_topk_tile(
            candidate_logits, 0, candidate_len, value_layout, BLOCK_N, False
        )
        for tile in range(0, num_tiles, 2):
            _, values_b, valid_b = _load_topk_tile(
                candidate_logits,
                gl.minimum((tile + 1) * BLOCK_N, last_start),
                candidate_len,
                value_layout,
                BLOCK_N,
                False,
            )
            gl.amd.hint.sched_barrier()
            _add_bounded_tile(
                values_a,
                valid_a,
                histogram,
                high,
                value_layout,
                BLOCK_N,
                LOAD_ELEMS,
                HIST_REPLICAS,
            )
            _, values_a, valid_a = _load_topk_tile(
                candidate_logits,
                gl.minimum((tile + 2) * BLOCK_N, last_start),
                candidate_len,
                value_layout,
                BLOCK_N,
                False,
            )
            gl.amd.hint.sched_barrier()
            if tile + 1 < num_tiles:
                _add_bounded_tile(
                    values_b,
                    valid_b,
                    histogram,
                    high,
                    value_layout,
                    BLOCK_N,
                    LOAD_ELEMS,
                    HIST_REPLICAS,
                )
    if full_end < candidate_len:
        _, values, valid = _load_topk_tile(
            candidate_logits, full_end, candidate_len, value_layout, BLOCK_N, True
        )
        _add_bounded_tile(
            values,
            valid,
            histogram,
            high,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            HIST_REPLICAS,
        )


@gluon.jit
def _sampled_first_pass(
    candidate_logits,
    candidate_len,
    histogram,
    slot_zeros,
    topk: gl.constexpr,
    value_layout: gl.constexpr,
    slot_layout: gl.constexpr,
    first_layout: gl.constexpr,
    first_group_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """The wide plan's first pass, returning what :func:`_select_bucket` would
    over the full histogram.

    Exponent buckets crowd, so the full pass's LDS atomics serialize. Long
    rows count only the buckets above the one a sample of their keys places
    a few times topk keys down, a small share of the row; a row whose count
    there falls short of topk counts every bucket after all.
    """
    high = gl.full([], (1 << _RADIX0_BITS) - 1, gl.int32)
    if candidate_len >= _SAMPLE_MIN_LEN:
        high = _sample_threshold_bucket(
            candidate_logits,
            candidate_len,
            histogram,
            slot_zeros,
            topk,
            slot_layout,
            first_layout,
            HIST_REPLICAS,
        )
    _bounded_first_pass(
        candidate_logits,
        candidate_len,
        histogram,
        high,
        value_layout,
        BLOCK_N,
        LOAD_ELEMS,
        HIST_REPLICAS,
    )
    counts = _replica_counts(histogram, slot_layout, first_layout, HIST_REPLICAS)
    if gl.sum(counts, axis=0) < topk:
        gl.barrier()
        histogram.store(slot_zeros)
        gl.barrier()
        _bounded_first_pass(
            candidate_logits,
            candidate_len,
            histogram,
            gl.full([], (1 << _RADIX0_BITS) - 1, gl.int32),
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            HIST_REPLICAS,
        )
        counts = _replica_counts(histogram, slot_layout, first_layout, HIST_REPLICAS)
    return _select_bucket(
        counts,
        gl.full([], topk, gl.int32),
        gl.arange(0, 1 << _RADIX0_BITS, layout=first_layout),
        first_group_layout,
    )


@gluon.jit
def _compact_topk_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    candidate_start,
    threshold,
    written_winners,
    written_candidates,
    candidate_keys,
    candidate_offsets,
    out,
    row,
    out_stride: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    """Write keys above the first-pass bucket and stash the bucket's keys in LDS."""
    offsets, values, valid = _load_topk_tile(
        candidate_logits, tile_start, candidate_len, value_layout, BLOCK_N, IS_TAIL
    )
    return _compact_tile_values(
        offsets,
        values,
        valid,
        candidate_start,
        threshold,
        written_winners,
        written_candidates,
        candidate_keys,
        candidate_offsets,
        out,
        row,
        out_stride,
        BLOCK_N,
    )


@gluon.jit
def _compact_tile_values(
    offsets,
    values,
    valid,
    candidate_start,
    threshold,
    written_winners,
    written_candidates,
    candidate_keys,
    candidate_offsets,
    out,
    row,
    out_stride: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """:func:`_compact_topk_tile` on a loaded tile."""
    keys = _fp32_to_topk_key(values)
    high = keys >> (32 - _RADIX0_BITS)
    winner = valid & (high < threshold)
    candidate = valid & (high == threshold)
    gl.static_assert(
        BLOCK_N < 32768, "packed int32 tile counts need fewer than 32768 keys"
    )
    flags = winner.to(gl.int32) | (candidate.to(gl.int32) << 16)
    ranks = gl.cumsum(flags, 0) - flags
    candidate_position = written_candidates + (ranks >> 16)
    logical_offsets = candidate_start + offsets.to(gl.int32)
    gl.store(
        out + row * out_stride + written_winners + (ranks & 0xFFFF),
        logical_offsets,
        mask=winner,
    )
    candidate_keys.atomic_scatter_xchg(
        keys.to(gl.int32, bitcast=True), candidate_position, axis=0, mask=candidate
    )
    candidate_offsets.atomic_scatter_xchg(
        logical_offsets, candidate_position, axis=0, mask=candidate
    )
    tile_counts = gl.sum(flags, axis=0)
    return written_winners + (tile_counts & 0xFFFF), written_candidates + (
        tile_counts >> 16
    )


@gluon.jit
def _finish_from_candidates(
    candidate_logits,
    candidate_len,
    candidate_start,
    prefix,
    remaining,
    candidate_count,
    shared_histogram,
    out,
    row,
    topk: gl.constexpr,
    out_stride: gl.constexpr,
    value_layout: gl.constexpr,
    histogram_layout: gl.constexpr,
    group_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    COMPACT_CAP: gl.constexpr,
    TILES_AHEAD: gl.constexpr = False,
):
    """Finish a row whose first-pass bucket holds at most COMPACT_CAP keys.

    One more sweep writes the keys above that bucket and compacts the bucket
    into LDS, so the last two radix passes and the emit never reread the row.
    The candidates live in histogram slots past the first-pass bucket counts,
    which only the replicated first pass uses. TILES_AHEAD loads each full
    tile of the sweep before the tile ahead of it is compacted, as
    :func:`_bounded_first_pass` does; only the tiles' values stay live across
    a step, which keeps the one-program plan within two programs per CU.
    """
    candidate_keys = shared_histogram.slice(_MAX_BUCKETS, COMPACT_CAP)
    candidate_offsets = shared_histogram.slice(_MAX_BUCKETS + COMPACT_CAP, COMPACT_CAP)
    written_winners = gl.full([], 0, gl.int32)
    written_candidates = gl.full([], 0, gl.int32)
    full_end = candidate_len & -BLOCK_N
    if TILES_AHEAD:
        num_tiles = full_end // BLOCK_N
        last_start = gl.maximum(num_tiles - 1, 0) * BLOCK_N
        full = gl.full([BLOCK_N], True, gl.int1, layout=value_layout)
        tile_offsets = gl.arange(0, BLOCK_N, layout=value_layout)
        if num_tiles > 0:
            _, values_a, _ = _load_topk_tile(
                candidate_logits, 0, candidate_len, value_layout, BLOCK_N, False
            )
            for tile in range(0, num_tiles, 2):
                _, values_b, _ = _load_topk_tile(
                    candidate_logits,
                    gl.minimum((tile + 1) * BLOCK_N, last_start),
                    candidate_len,
                    value_layout,
                    BLOCK_N,
                    False,
                )
                gl.amd.hint.sched_barrier()
                written_winners, written_candidates = _compact_tile_values(
                    tile * BLOCK_N + tile_offsets,
                    values_a,
                    full,
                    candidate_start,
                    prefix,
                    written_winners,
                    written_candidates,
                    candidate_keys,
                    candidate_offsets,
                    out,
                    row,
                    out_stride,
                    BLOCK_N,
                )
                _, values_a, _ = _load_topk_tile(
                    candidate_logits,
                    gl.minimum((tile + 2) * BLOCK_N, last_start),
                    candidate_len,
                    value_layout,
                    BLOCK_N,
                    False,
                )
                gl.amd.hint.sched_barrier()
                if tile + 1 < num_tiles:
                    written_winners, written_candidates = _compact_tile_values(
                        (tile + 1) * BLOCK_N + tile_offsets,
                        values_b,
                        full,
                        candidate_start,
                        prefix,
                        written_winners,
                        written_candidates,
                        candidate_keys,
                        candidate_offsets,
                        out,
                        row,
                        out_stride,
                        BLOCK_N,
                    )
    else:
        for tile_start in range(0, full_end, BLOCK_N):
            written_winners, written_candidates = _compact_topk_tile(
                candidate_logits,
                tile_start,
                candidate_len,
                candidate_start,
                prefix,
                written_winners,
                written_candidates,
                candidate_keys,
                candidate_offsets,
                out,
                row,
                out_stride,
                value_layout,
                BLOCK_N,
                False,
            )
    if full_end < candidate_len:
        _compact_topk_tile(
            candidate_logits,
            full_end,
            candidate_len,
            candidate_start,
            prefix,
            written_winners,
            written_candidates,
            candidate_keys,
            candidate_offsets,
            out,
            row,
            out_stride,
            value_layout,
            BLOCK_N,
            True,
        )

    candidate_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), COMPACT_CAP // (32 * gl.num_warps())
    )
    positions = gl.arange(0, COMPACT_CAP, layout=candidate_layout)
    valid = positions < candidate_count
    keys = candidate_keys.load(candidate_layout).to(gl.uint32, bitcast=True)
    histogram = shared_histogram.slice(0, _MAX_BUCKETS)
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    count_greater = topk - remaining
    for pass_index in gl.static_range(1, 3):
        radix_bits = _RADIX1_BITS
        shift = 32 - _RADIX0_BITS - _RADIX1_BITS
        if pass_index == 2:
            radix_bits = _RADIX2_BITS
            shift = 0
        histogram.store(gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout))
        histogram.atomic_scatter_add(
            gl.full([COMPACT_CAP], 1, gl.int32, layout=candidate_layout),
            ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32),
            axis=0,
            mask=valid & ((keys >> (shift + radix_bits)) == prefix),
        )
        bucket, greater, _ = _select_bucket(
            histogram.load(histogram_layout), remaining, bucket_offsets, group_layout
        )
        prefix = (prefix << radix_bits) | bucket
        remaining -= greater

    logical_offsets = candidate_offsets.load(candidate_layout)
    greater = valid & (keys < prefix)
    equal = valid & (keys == prefix)
    gl.static_assert(
        COMPACT_CAP < 32768, "packed int32 counts need fewer than 32768 candidates"
    )
    flags = greater.to(gl.int32) | (equal.to(gl.int32) << 16)
    ranks = gl.cumsum(flags, 0) - flags
    equal_rank = ranks >> 16
    gl.store(
        out + row * out_stride + count_greater + (ranks & 0xFFFF),
        logical_offsets,
        mask=greater,
    )
    gl.store(
        out + row * out_stride + topk - remaining + equal_rank,
        logical_offsets,
        mask=equal & (equal_rank < remaining),
    )


@gluon.jit
def _emit_owned_single_tile(
    candidate_logits,
    keys,
    offsets,
    valid,
    prefix,
    remaining,
    shared_histogram,
    shared_positions,
    row,
    out,
    scores_out,
    out_stride: gl.constexpr,
    scores_stride,
    layout: gl.constexpr,
    SHIFT: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PAGE: gl.constexpr,
):
    """Scatter the ordered winners of one tile, with lower offsets winning ties."""
    gl.barrier()
    compared = keys if SHIFT == 0 else keys >> SHIFT
    above = valid & (compared < prefix)
    equal = valid & (compared == prefix)
    # Both exclusive ranks fit in one word. No running counts are needed.
    flags = above.to(gl.int32) | (equal.to(gl.int32) << 16)
    ranks = gl.cumsum(flags, 0) - flags
    greater_rank = ranks & 0xFFFF
    equal_rank = ranks >> 16
    count = TOPK - remaining
    write = (above & (greater_rank < count)) | (equal & (equal_rank < remaining))
    place = gl.where(above, greater_rank, count + equal_rank)
    # Reserve the second half of the scratch space for non-winners.
    lane = offsets.to(gl.int32) // (BLOCK_N // (32 * gl.num_warps()))
    slot = gl.where(write, place, TOPK + (lane & (TOPK - 1)))
    shared_histogram.slice(0, 2 * TOPK).scatter(offsets.to(gl.int32), slot, axis=0)
    gl.barrier()
    selected = shared_histogram.slice(0, TOPK).load(layout)
    # Every output names a valid column of this single tile.
    page = shared_positions.gather(selected // PAGE, axis=0)
    selected, scores = _candidate_positions(
        page,
        selected,
        gl.amd.cdna5.buffer_load(candidate_logits, selected),
        selected >= 0,
        PAGE,
    )
    dst = gl.arange(0, TOPK, layout=layout)
    gl.store(scores_out + row.to(gl.int64) * scores_stride + dst, scores)
    gl.store(out + row.to(gl.int64) * out_stride + dst, selected)


@gluon.jit
def _dsa_wave32_radix_topk_kernel(
    logits,
    block_table,
    row_starts,
    row_ends,
    out,
    lens_out,
    logits_stride: tl.int64,
    out_stride: gl.constexpr,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    SCAN_EMIT: gl.constexpr,
    COMPACT_CAP: gl.constexpr,
    RADIX0_BITS: gl.constexpr = 12,
    scores_out=None,
    positions=None,
    positions_stride=0,
    scores_stride=0,
    POSITION_PAGE: gl.constexpr = 0,
    POSITION_SLOTS: gl.constexpr = 0,
    SAMPLED_FIRST_PASS: gl.constexpr = False,
    POSITION_TAIL: gl.constexpr = False,
):
    row = gl.program_id(0)
    value_layout: gl.constexpr = _vector_layout(gl.num_warps(), LOAD_ELEMS)
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), _MAX_BUCKETS // (32 * gl.num_warps())
    )
    first_buckets: gl.constexpr = 1 << RADIX0_BITS
    histogram_slots: gl.constexpr = first_buckets * HIST_REPLICAS
    gl.static_assert(
        histogram_slots >= _MAX_BUCKETS, "the later passes reuse the first's slots"
    )
    gl.static_assert(
        COMPACT_CAP == 0 or RADIX0_BITS == _RADIX0_BITS,
        "compaction follows the default first pass",
    )
    gl.static_assert(
        not SAMPLED_FIRST_PASS or (RADIX0_BITS == _RADIX0_BITS and HIST_REPLICAS > 1),
        "the sampled first pass counts the default replicated first pass",
    )
    if scores_out is not None:
        gl.static_assert(
            COMPACT_CAP == 0 and not IS_DECODE and SCAN_EMIT,
            "positions and scores leave the streamed emit of logical columns",
        )
    if SCAN_EMIT:
        gl.static_assert(
            histogram_slots >= 2 * topk, "the emit stages outputs in the histogram"
        )
    slot_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), histogram_slots // (32 * gl.num_warps())
    )
    group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), (_MAX_BUCKETS // 2) // (32 * gl.num_warps())
    )
    first_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), max(first_buckets // (32 * gl.num_warps()), 2)
    )
    first_group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), max(first_buckets // (64 * gl.num_warps()), 1)
    )
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), topk // (32 * gl.num_warps())
    )
    histogram_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[histogram_slots, 1]],
        [histogram_slots],
        [0],
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [histogram_slots],
        histogram_shared_layout,
    )
    if SCAN_EMIT:
        shared_output_counters = shared_histogram
    else:
        counter_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[2, 1]], [2], [0]
        )
        shared_output_counters = gl.allocate_shared_memory(
            gl.int32, [2], counter_shared_layout
        )
    histogram_zeros = gl.zeros(
        [_MAX_BUCKETS],
        gl.int32,
        layout=histogram_layout,
    )
    slot_zeros = gl.zeros(
        [histogram_slots],
        gl.int32,
        layout=slot_layout,
    )

    if IS_DECODE:
        req = row // q_len_per_req
        q_offset = row - req * q_len_per_req
        candidate_start = gl.full([], 0, gl.int32)
        candidate_end = gl.load(row_ends + req).to(gl.int32)
        if q_len_per_req != 1:
            candidate_end = candidate_end - (q_len_per_req - 1) + q_offset
    else:
        req = row
        if row_starts is None:
            candidate_start = gl.full([], 0, gl.int32)
        else:
            candidate_start = gl.load(row_starts + row).to(gl.int32)
        candidate_end = gl.load(row_ends + row).to(gl.int32)

    candidate_len = gl.maximum(candidate_end - candidate_start, 0)
    selected_count = gl.minimum(candidate_len, topk).to(gl.int32)
    output_offsets = gl.arange(0, topk, layout=output_layout)
    gl.store(lens_out + row, selected_count)

    if candidate_len <= topk:
        valid = output_offsets < candidate_len
        logical_offsets = candidate_start + output_offsets.to(gl.int32)
        if IS_DECODE:
            block_idx = logical_offsets // page_size
            block_offset = logical_offsets - block_idx * page_size
            page = gl.load(
                block_table + req * block_table_cols + block_idx,
                mask=valid & (block_idx < block_table_cols),
                other=0,
            ).to(gl.int32)
            indices = page * page_size + block_offset
        elif scores_out is not None:
            values = gl.amd.cdna5.buffer_load(
                logits + row * logits_stride,
                logical_offsets,
                mask=valid,
                other=float("-inf"),
            )
            page = gl.amd.cdna5.buffer_load(
                positions + row * positions_stride,
                logical_offsets // POSITION_PAGE,
                mask=valid,
                other=-1,
            )
            indices, values = _candidate_positions(
                page, logical_offsets, values, valid, POSITION_PAGE
            )
            gl.store(scores_out + row * scores_stride + output_offsets, values)
        else:
            indices = logical_offsets
        gl.store(
            out + row * out_stride + output_offsets,
            gl.where(valid, indices, -1),
        )
        return

    if scores_out is not None:
        shared_positions = _stage_row_positions(
            positions + row * positions_stride,
            candidate_len,
            POSITION_PAGE,
            POSITION_SLOTS,
        )
    else:
        shared_positions = shared_histogram
    candidate_logits = logits + row * logits_stride + candidate_start
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], topk, gl.int32)
    if not SCAN_EMIT:
        shared_output_counters.store(
            gl.zeros([2], gl.int32, layout=_vector_layout(gl.num_warps(), 1))
        )

    # With 16 KiB of staged pages and 32 waves, an owned row often fits
    # in eight scores per lane. Keep those scores across the radix passes.
    # A separate single-tile path avoids carrying them around the streaming
    # loop. The second pass can end the search, just as in the streamed path.
    reuse_owned_tile: gl.constexpr = (
        scores_out is not None
        and topk == 2048
        and BLOCK_N == 8192
        and gl.num_warps() == 32
        and POSITION_PAGE == 64
        and POSITION_SLOTS == 4096
    )
    if reuse_owned_tile:
        if candidate_len <= BLOCK_N:
            offsets, values, valid = _load_topk_tile(
                candidate_logits, 0, candidate_len, value_layout, BLOCK_N, True
            )
            keys = _fp32_to_topk_key(values)
            for pass_index in gl.static_range(3):
                radix_bits = RADIX0_BITS
                shift = 32 - RADIX0_BITS
                histogram = shared_histogram
                if pass_index == 0:
                    histogram.store(slot_zeros)
                else:
                    histogram = shared_histogram.slice(0, _MAX_BUCKETS)
                    histogram.store(histogram_zeros)
                if pass_index == 1:
                    radix_bits = _RADIX1_BITS
                    shift = 32 - RADIX0_BITS - _RADIX1_BITS
                elif pass_index == 2:
                    radix_bits = 32 - RADIX0_BITS - _RADIX1_BITS
                    shift = 0
                _add_histogram_tile(
                    values,
                    valid,
                    prefix,
                    histogram,
                    shift,
                    radix_bits,
                    value_layout,
                    BLOCK_N,
                    LOAD_ELEMS,
                    HIST_REPLICAS,
                    pass_index == 0,
                )
                if pass_index == 0:
                    if HIST_REPLICAS > 1:
                        counts = histogram.load(slot_layout)
                        counts = gl.sum(
                            counts.reshape([first_buckets, HIST_REPLICAS]), axis=1
                        )
                        counts = gl.convert_layout(counts, first_layout)
                    else:
                        counts = histogram.load(first_layout)
                    bucket, greater, bucket_count = _select_bucket(
                        counts,
                        remaining,
                        gl.arange(0, first_buckets, layout=first_layout),
                        first_group_layout,
                    )
                else:
                    counts = histogram.load(histogram_layout)
                    bucket, greater, bucket_count = _select_bucket(
                        counts, remaining, bucket_offsets, group_layout
                    )
                prefix = (prefix << radix_bits) | bucket
                remaining -= greater
                if pass_index == 1:
                    if bucket_count == remaining:
                        _emit_owned_single_tile(
                            candidate_logits,
                            keys,
                            offsets,
                            valid,
                            prefix,
                            remaining,
                            shared_histogram,
                            shared_positions,
                            row,
                            out,
                            scores_out,
                            out_stride,
                            scores_stride,
                            output_layout,
                            shift,
                            topk,
                            BLOCK_N,
                            POSITION_PAGE,
                        )
                        return
            _emit_owned_single_tile(
                candidate_logits,
                keys,
                offsets,
                valid,
                prefix,
                remaining,
                shared_histogram,
                shared_positions,
                row,
                out,
                scores_out,
                out_stride,
                scores_stride,
                output_layout,
                0,
                topk,
                BLOCK_N,
                POSITION_PAGE,
            )
            return

        # Longer rows always have a full, aligned first tile. Only stream
        # subsequent tiles, leaving the original ordered emit intact.
        _, cached_values, cached_valid = _load_topk_tile(
            candidate_logits, 0, candidate_len, value_layout, BLOCK_N, False
        )
        stream_logits = candidate_logits + BLOCK_N
        stream_len = candidate_len - BLOCK_N
    else:
        stream_logits = candidate_logits
        stream_len = candidate_len

    # The three-pass schedule resolves the full ordered FP32 key. Only the first
    # pass replicates the histogram: its buckets are the exponent bits, where
    # nearby scores collide; later passes bucket mantissa bits.
    for pass_index in gl.static_range(3):
        radix_bits = RADIX0_BITS
        shift = 32 - RADIX0_BITS
        histogram = shared_histogram
        if pass_index == 0:
            histogram.store(slot_zeros)
        else:
            histogram = shared_histogram.slice(0, _MAX_BUCKETS)
            histogram.store(histogram_zeros)
        if pass_index == 1:
            radix_bits = _RADIX1_BITS
            shift = 32 - RADIX0_BITS - _RADIX1_BITS
        elif pass_index == 2:
            radix_bits = 32 - RADIX0_BITS - _RADIX1_BITS
            shift = 0
        if not (pass_index == 0 and SAMPLED_FIRST_PASS):
            full_end = candidate_len & -BLOCK_N
            if reuse_owned_tile:
                _add_histogram_tile(
                    cached_values,
                    cached_valid,
                    prefix,
                    histogram,
                    shift,
                    radix_bits,
                    value_layout,
                    BLOCK_N,
                    LOAD_ELEMS,
                    HIST_REPLICAS,
                    pass_index == 0,
                )
            _stream_histogram_tiles(
                stream_logits,
                stream_len,
                prefix,
                histogram,
                shift,
                radix_bits,
                value_layout,
                BLOCK_N,
                LOAD_ELEMS,
                HIST_REPLICAS,
                pass_index == 0,
            )
            if full_end < candidate_len:
                if reuse_owned_tile and candidate_len - full_end <= 4096:
                    _accumulate_histogram_tile(
                        candidate_logits,
                        full_end,
                        candidate_len,
                        prefix,
                        histogram,
                        shift,
                        radix_bits,
                        _vector_layout(32, 4),
                        4096,
                        4,
                        HIST_REPLICAS,
                        pass_index == 0,
                        True,
                    )
                else:
                    _accumulate_histogram_tile(
                        candidate_logits,
                        full_end,
                        candidate_len,
                        prefix,
                        histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        LOAD_ELEMS,
                        HIST_REPLICAS,
                        pass_index == 0,
                        True,
                    )

        if pass_index == 0 and SAMPLED_FIRST_PASS:
            bucket, greater, bucket_count = _sampled_first_pass(
                candidate_logits,
                candidate_len,
                histogram,
                slot_zeros,
                topk,
                value_layout,
                slot_layout,
                first_layout,
                first_group_layout,
                BLOCK_N,
                LOAD_ELEMS,
                HIST_REPLICAS,
            )
        elif pass_index == 0:
            if HIST_REPLICAS > 1:
                counts = histogram.load(slot_layout)
                counts = gl.sum(counts.reshape([first_buckets, HIST_REPLICAS]), axis=1)
                counts = gl.convert_layout(counts, first_layout)
            else:
                counts = histogram.load(first_layout)
            bucket, greater, bucket_count = _select_bucket(
                counts,
                remaining,
                gl.arange(0, first_buckets, layout=first_layout),
                first_group_layout,
            )
        else:
            counts = histogram.load(histogram_layout)
            bucket, greater, bucket_count = _select_bucket(
                counts, remaining, bucket_offsets, group_layout
            )
        prefix = (prefix << radix_bits) | bucket
        remaining -= greater
        if pass_index == 0 and COMPACT_CAP > 0:
            if bucket_count <= COMPACT_CAP:
                _finish_from_candidates(
                    candidate_logits,
                    candidate_len,
                    candidate_start,
                    prefix,
                    remaining,
                    bucket_count,
                    shared_histogram,
                    out,
                    row,
                    topk,
                    out_stride,
                    value_layout,
                    histogram_layout,
                    group_layout,
                    BLOCK_N,
                    COMPACT_CAP,
                    TILES_AHEAD=True,
                )
                return
        if pass_index == 1:
            if bucket_count == remaining:
                _emit_topk(
                    candidate_logits,
                    block_table,
                    candidate_len,
                    candidate_start,
                    prefix,
                    topk - remaining,
                    remaining,
                    shared_output_counters,
                    out,
                    scores_out,
                    shared_positions,
                    scores_stride,
                    row,
                    req,
                    block_table_cols,
                    page_size,
                    out_stride,
                    value_layout,
                    BLOCK_N,
                    shift,
                    IS_DECODE,
                    SCAN_EMIT,
                    POSITION_PAGE,
                    POSITION_SLOTS,
                    topk,
                    positions=positions,
                    positions_stride=positions_stride,
                    POSITION_TAIL=POSITION_TAIL,
                )
                return

    _emit_topk(
        candidate_logits,
        block_table,
        candidate_len,
        candidate_start,
        prefix,
        topk - remaining,
        remaining,
        shared_output_counters,
        out,
        scores_out,
        shared_positions,
        scores_stride,
        row,
        req,
        block_table_cols,
        page_size,
        out_stride,
        value_layout,
        BLOCK_N,
        0,
        IS_DECODE,
        SCAN_EMIT,
        POSITION_PAGE,
        POSITION_SLOTS,
        topk,
        positions=positions,
        positions_stride=positions_stride,
        POSITION_TAIL=POSITION_TAIL,
    )


@gluon.jit
def _wait_stores():
    """Wait until this wave's global stores are acknowledged."""
    gl.inline_asm_elementwise(
        asm="s_wait_storecnt 0x0",
        constraints="=v,0",
        args=[gl.arange(0, 32, gl.BlockedLayout([1], [32], [gl.num_warps()], [0]))],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _split_topk_row(
    row,
    row_starts,
    row_ends,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
):
    """Return a split row's request, first logical column, and length."""
    if IS_DECODE:
        req = row // q_len_per_req
        start = gl.full([], 0, gl.int32)
        end = gl.load(row_ends + req).to(gl.int32)
        if q_len_per_req != 1:
            end = end - (q_len_per_req - 1) + (row - req * q_len_per_req)
    else:
        req = row
        start = gl.load(row_starts + row).to(gl.int32)
        end = gl.load(row_ends + row).to(gl.int32)
    return req, start, gl.maximum(end - start, 0)


@gluon.jit
def _split_topk_slots(
    block_table,
    req,
    logical_offsets,
    mask,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    IS_DECODE: gl.constexpr,
):
    if IS_DECODE:
        block_idx = logical_offsets // page_size
        page = gl.amd.cdna5.buffer_load(
            block_table + req * block_table_cols,
            block_idx,
            mask=mask & (block_idx < block_table_cols),
            other=0,
        ).to(gl.int32)
        return page * page_size + (logical_offsets - block_idx * page_size)
    return logical_offsets


@gluon.jit
def _load_split_tile(
    row_logits, tile_start, length, value_layout: gl.constexpr, BLOCK_N: gl.constexpr
):
    """Load one tile of a split row, lanes past ``length`` as -inf.

    Buffer loads mask lanes by offset. A masked global load is split per
    element into EXEC-masked loads, and the exit of each waits for its
    address, so the row's latency-bound chain would pay them one by one.
    """
    offsets = tile_start + gl.arange(0, BLOCK_N, layout=value_layout)
    valid = offsets < length
    values = gl.amd.cdna5.buffer_load(
        row_logits, offsets, mask=valid, other=-float("inf")
    )
    return offsets, values, valid


@gluon.jit
def _dsa_split_topk_histogram_kernel(
    logits,
    row_starts,
    row_ends,
    workspace,
    logits_stride: tl.int64,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WORKSPACE_STRIDE: gl.constexpr,
    HIST_REPLICAS: gl.constexpr = 1,
):
    """Add a program's tiles' first-pass digit counts to its row's histogram.

    A row's programs take its tiles in turn, so the launch spans the widest
    row its buffer holds without a program per tile of that width. Lanes
    count into HIST_REPLICAS copies of the histogram in turn, so the lanes of
    a wave that meet on a crowded bucket spread over that many LDS words.
    """
    row = gl.program_id(0)
    tile_start = gl.program_id(1) * BLOCK_N
    tile_stride = gl.num_programs(1) * BLOCK_N
    _, start, length = _split_topk_row(
        row, row_starts, row_ends, q_len_per_req, IS_DECODE
    )
    if (length <= topk) | (tile_start >= length):
        return
    LOAD_ELEMS: gl.constexpr = BLOCK_N // (32 * gl.num_warps())
    value_layout: gl.constexpr = _vector_layout(gl.num_warps(), LOAD_ELEMS)
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), _MAX_BUCKETS // (32 * gl.num_warps())
    )
    slot_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), _MAX_BUCKETS * HIST_REPLICAS // (32 * gl.num_warps())
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [_MAX_BUCKETS * HIST_REPLICAS],
        gl.PaddedSharedLayout.with_identity_for(
            [[_MAX_BUCKETS * HIST_REPLICAS, 1]], [_MAX_BUCKETS * HIST_REPLICAS], [0]
        ),
    )
    shared_histogram.store(
        gl.zeros([_MAX_BUCKETS * HIST_REPLICAS], gl.int32, layout=slot_layout)
    )
    lanes = gl.arange(0, BLOCK_N, layout=value_layout) // LOAD_ELEMS
    row_logits = logits + row * logits_stride + start
    for tile in range(tile_start, length, tile_stride):
        _offsets, values, valid = _load_split_tile(
            row_logits, tile, length, value_layout, BLOCK_N
        )
        keys = _fp32_to_topk_key(values)
        shared_histogram.atomic_scatter_add(
            gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
            (keys >> (32 - _RADIX0_BITS)).to(gl.int32) * HIST_REPLICAS
            + (lanes & (HIST_REPLICAS - 1)),
            axis=0,
            mask=valid,
        )
    if HIST_REPLICAS > 1:
        counts = _replica_counts(
            shared_histogram, slot_layout, histogram_layout, HIST_REPLICAS
        )
    else:
        counts = shared_histogram.load(histogram_layout)
    gl.atomic_add(
        workspace
        + row * WORKSPACE_STRIDE
        + gl.arange(0, _MAX_BUCKETS, layout=histogram_layout),
        counts,
        mask=counts != 0,
        sem="relaxed",
        scope="gpu",
    )


@gluon.jit
def _load_split_candidates(row_values, positions, valid):
    return gl.amd.cdna5.buffer_load(
        row_values, positions, mask=valid, other=0, cache=".cg"
    )


@gluon.jit
def _count_split_candidates(keys, valid, prefix, shift, radix_bits, shared_histogram):
    shared_histogram.atomic_scatter_add(
        gl.full(keys.shape, 1, gl.int32, layout=keys.type.layout),
        ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32),
        axis=0,
        mask=valid & ((keys >> (shift + radix_bits)) == prefix),
    )


@gluon.jit
def _emit_split_candidates(
    keys,
    slots,
    valid,
    prefix,
    shift,
    count_greater,
    remaining,
    written,
    row_out,
    topk,
):
    """Write a chunk's selected keys, ranked on their digits above ``shift``;
    return the packed running counts."""
    above = valid & ((keys >> shift) < prefix)
    equal = valid & ((keys >> shift) == prefix)
    flags = above.to(gl.int32) | (equal.to(gl.int32) << 16)
    ranks = written + gl.cumsum(flags, 0) - flags
    equal_rank = ranks >> 16
    gl.amd.cdna5.buffer_store(
        slots, row_out, count_greater + (ranks & 0xFFFF), mask=above
    )
    gl.amd.cdna5.buffer_store(
        slots,
        row_out,
        topk - remaining + equal_rank,
        mask=equal & (equal_rank < remaining),
    )
    return written + gl.sum(flags, axis=0)


@gluon.jit
def _resolve_split_candidates(
    row_keys,
    row_slots,
    candidate_count,
    prefix,
    count_greater,
    shared_histogram,
    row_out,
    topk: gl.constexpr,
    CHUNK: gl.constexpr,
    histogram_layout: gl.constexpr,
    group_layout: gl.constexpr,
):
    """Rank the threshold bucket's listed keys on their last two digits.

    A digit pass runs only while the bucket holds more keys than remain to
    be taken; otherwise the whole bucket is taken on the digits so far. The
    first CHUNK keys stay in registers; any further ones reload per pass.
    """
    chunk_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), CHUNK // (32 * gl.num_warps())
    )
    positions = gl.arange(0, CHUNK, layout=chunk_layout)
    valid = positions < candidate_count
    keys = _load_split_candidates(row_keys, positions, valid).to(
        gl.uint32, bitcast=True
    )
    slots = _load_split_candidates(row_slots, positions, valid)
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    remaining = topk - count_greater
    bucket_count = candidate_count
    prefix_shift = gl.full([], 32 - _RADIX0_BITS, gl.int32)
    for pass_index in gl.static_range(1, 3):
        radix_bits = _RADIX1_BITS
        shift = 32 - _RADIX0_BITS - _RADIX1_BITS
        if pass_index == 2:
            radix_bits = _RADIX2_BITS
            shift = 0
        if bucket_count > remaining:
            shared_histogram.store(
                gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout)
            )
            _count_split_candidates(
                keys, valid, prefix, shift, radix_bits, shared_histogram
            )
            for chunk_start in range(CHUNK, candidate_count, CHUNK):
                more_positions = chunk_start + positions
                more_valid = more_positions < candidate_count
                _count_split_candidates(
                    _load_split_candidates(row_keys, more_positions, more_valid).to(
                        gl.uint32, bitcast=True
                    ),
                    more_valid,
                    prefix,
                    shift,
                    radix_bits,
                    shared_histogram,
                )
            bucket, greater, bucket_count = _select_bucket(
                shared_histogram.load(histogram_layout),
                remaining,
                bucket_offsets,
                group_layout,
            )
            prefix = (prefix << radix_bits) | bucket
            remaining -= greater
            prefix_shift = gl.full([], shift, gl.int32)

    written = _emit_split_candidates(
        keys,
        slots,
        valid,
        prefix,
        prefix_shift,
        count_greater,
        remaining,
        gl.full([], 0, gl.int32),
        row_out,
        topk,
    )
    for chunk_start in range(CHUNK, candidate_count, CHUNK):
        more_positions = chunk_start + positions
        more_valid = more_positions < candidate_count
        written = _emit_split_candidates(
            _load_split_candidates(row_keys, more_positions, more_valid).to(
                gl.uint32, bitcast=True
            ),
            _load_split_candidates(row_slots, more_positions, more_valid),
            more_valid,
            prefix,
            prefix_shift,
            count_greater,
            remaining,
            written,
            row_out,
            topk,
        )


@gluon.jit
def _resolve_split_row(
    row_logits,
    length,
    start,
    bucket,
    count_greater,
    shared_histogram,
    row_out,
    block_table,
    req,
    topk: gl.constexpr,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    IS_DECODE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    value_layout: gl.constexpr,
    histogram_layout: gl.constexpr,
    group_layout: gl.constexpr,
):
    """Resolve a threshold bucket too large to list by streaming the row."""
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    prefix = bucket
    remaining = topk - count_greater
    for pass_index in gl.static_range(1, 3):
        radix_bits = _RADIX1_BITS
        shift = 32 - _RADIX0_BITS - _RADIX1_BITS
        if pass_index == 2:
            radix_bits = _RADIX2_BITS
            shift = 0
        shared_histogram.store(
            gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout)
        )
        for tile_start in range(0, length, BLOCK_N):
            _accumulate_histogram_tile(
                row_logits,
                tile_start,
                length,
                prefix,
                shared_histogram,
                shift,
                radix_bits,
                value_layout,
                BLOCK_N,
                BLOCK_N // (32 * gl.num_warps()),
                1,
                False,
                True,
            )
        selected, greater, _ = _select_bucket(
            shared_histogram.load(histogram_layout),
            remaining,
            bucket_offsets,
            group_layout,
        )
        prefix = (prefix << radix_bits) | selected
        remaining -= greater

    written_greater = gl.full([], 0, gl.int32)
    written_equal = gl.full([], 0, gl.int32)
    for tile_start in range(0, length, BLOCK_N):
        offsets, values, valid = _load_topk_tile(
            row_logits, tile_start, length, value_layout, BLOCK_N, True
        )
        keys = _fp32_to_topk_key(values)
        above = valid & ((keys >> (32 - _RADIX0_BITS)) == bucket) & (keys < prefix)
        equal = valid & (keys == prefix)
        flags = above.to(gl.int32) | (equal.to(gl.int32) << 16)
        ranks = gl.cumsum(flags, 0) - flags
        equal_rank = written_equal + (ranks >> 16)
        equal_write = equal & (equal_rank < remaining)
        slots = _split_topk_slots(
            block_table,
            req,
            start + offsets.to(gl.int32),
            above | equal_write,
            block_table_cols,
            page_size,
            IS_DECODE,
        )
        gl.store(
            row_out + count_greater + written_greater + (ranks & 0xFFFF),
            slots,
            mask=above,
        )
        gl.store(row_out + topk - remaining + equal_rank, slots, mask=equal_write)
        tile_counts = gl.sum(flags, axis=0)
        written_greater += tile_counts & 0xFFFF
        written_equal += tile_counts >> 16


@gluon.jit
def _list_split_tile(
    values,
    valid,
    slots,
    bucket,
    listing,
    row_workspace,
    row_out,
    candidate_keys,
    candidate_slots,
    row,
    CANDIDATES: gl.constexpr,
):
    """Write a tile's keys above the threshold bucket and list the bucket's."""
    keys = _fp32_to_topk_key(values)
    high = keys >> (32 - _RADIX0_BITS)
    greater = valid & (high < bucket)
    listed = valid & (high == bucket) & listing
    # Fewer than topk keys rank above the bucket and at most CANDIDATES lie in
    # it, so one packed counter reserves both runs.
    gl.static_assert(CANDIDATES < 32768, "packed counters need 16-bit runs")
    flags = greater.to(gl.int32) | (listed.to(gl.int32) << 16)
    ranks = gl.cumsum(flags, 0) - flags
    base = gl.atomic_add(
        row_workspace + _MAX_BUCKETS,
        gl.sum(flags, axis=0),
        sem="relaxed",
        scope="gpu",
    )
    gl.amd.cdna5.buffer_store(
        slots, row_out, (base & 0xFFFF) + (ranks & 0xFFFF), mask=greater
    )
    listed_positions = (base >> 16) + (ranks >> 16)
    gl.amd.cdna5.buffer_store(
        keys.to(gl.int32, bitcast=True),
        candidate_keys + row * CANDIDATES,
        listed_positions,
        mask=listed,
        cache=".cg",
    )
    gl.amd.cdna5.buffer_store(
        slots,
        candidate_slots + row * CANDIDATES,
        listed_positions,
        mask=listed,
        cache=".cg",
    )


@gluon.jit
def _dsa_split_topk_select_kernel(
    logits,
    block_table,
    row_starts,
    row_ends,
    workspace,
    candidate_keys,
    candidate_slots,
    out,
    lens_out,
    logits_stride: tl.int64,
    width,
    out_stride: gl.constexpr,
    block_table_cols: gl.constexpr,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WORKSPACE_STRIDE: gl.constexpr,
    CANDIDATES: gl.constexpr,
    CHUNK: gl.constexpr,
):
    """Select a program's tiles' keys from its row's first-pass histogram.

    Keys above the threshold bucket take output slots from a per-row counter;
    the bucket's keys are listed for the row's last program to arrive, which
    ranks them on their remaining digits and rearms the row's histogram and
    counters. A row's programs take its tiles in turn.
    """
    row = gl.program_id(0)
    program = gl.program_id(1)
    value_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), BLOCK_N // (32 * gl.num_warps())
    )
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), _MAX_BUCKETS // (32 * gl.num_warps())
    )
    group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), (_MAX_BUCKETS // 2) // (32 * gl.num_warps())
    )
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), topk // (32 * gl.num_warps())
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [_MAX_BUCKETS],
        gl.PaddedSharedLayout.with_identity_for(
            [[_MAX_BUCKETS, 1]], [_MAX_BUCKETS], [0]
        ),
    )
    req, start, length = _split_topk_row(
        row, row_starts, row_ends, q_len_per_req, IS_DECODE
    )
    # The tile, its pages, and the row histogram load together, within the
    # ``width``-column buffer row and beside the row's length: the selection
    # is a chain of dependent round trips, so each one it skips counts.
    tile_start = program * BLOCK_N
    row_logits = logits + row * logits_stride + start
    offsets, values, buffered = _load_split_tile(
        row_logits, tile_start, width - start, value_layout, BLOCK_N
    )
    slots = _split_topk_slots(
        block_table,
        req,
        start + offsets.to(gl.int32),
        buffered,
        block_table_cols,
        page_size,
        IS_DECODE,
    )
    row_workspace = workspace + row * WORKSPACE_STRIDE
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    counts = gl.load(row_workspace + bucket_offsets, cache_modifier=".cg")
    row_out = out + row * out_stride
    if length <= topk:
        if program == 0:
            output_offsets = gl.arange(0, topk, layout=output_layout)
            output_valid = output_offsets < length
            output_slots = _split_topk_slots(
                block_table,
                req,
                start + output_offsets.to(gl.int32),
                output_valid,
                block_table_cols,
                page_size,
                IS_DECODE,
            )
            gl.store(row_out + output_offsets, gl.where(output_valid, output_slots, -1))
            gl.store(lens_out + row, length)
        return
    if tile_start >= length:
        return
    if program == 0:
        gl.store(lens_out + row, gl.full([], topk, gl.int32))

    valid = offsets < length
    bucket, count_greater, bucket_count = _select_bucket(
        counts, gl.full([], topk, gl.int32), bucket_offsets, group_layout
    )
    listing = bucket_count <= CANDIDATES
    _list_split_tile(
        values,
        valid,
        slots,
        bucket,
        listing,
        row_workspace,
        row_out,
        candidate_keys,
        candidate_slots,
        row,
        CANDIDATES,
    )
    tile_stride = gl.num_programs(1) * BLOCK_N
    for tile in range(tile_start + tile_stride, length, tile_stride):
        offsets, values, valid = _load_split_tile(
            row_logits, tile, length, value_layout, BLOCK_N
        )
        slots = _split_topk_slots(
            block_table,
            req,
            start + offsets.to(gl.int32),
            valid,
            block_table_cols,
            page_size,
            IS_DECODE,
        )
        _list_split_tile(
            values,
            valid,
            slots,
            bucket,
            listing,
            row_workspace,
            row_out,
            candidate_keys,
            candidate_slots,
            row,
            CANDIDATES,
        )
    # ".cg" stores and loads work at device scope, so once every wave's stores
    # are acknowledged the arrival needs no release or acquire of its own.
    _wait_stores()
    gl.barrier()
    arrived = gl.atomic_add(
        row_workspace + _MAX_BUCKETS + 1, 1, sem="relaxed", scope="gpu"
    )
    if arrived == gl.minimum(gl.num_programs(1), gl.cdiv(length, BLOCK_N)) - 1:
        gl.store(
            row_workspace + bucket_offsets,
            gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout),
        )
        gl.store(row_workspace + _MAX_BUCKETS, gl.full([], 0, gl.int32))
        gl.store(row_workspace + _MAX_BUCKETS + 1, gl.full([], 0, gl.int32))
        if listing:
            _resolve_split_candidates(
                candidate_keys + row * CANDIDATES,
                candidate_slots + row * CANDIDATES,
                bucket_count,
                bucket,
                count_greater,
                shared_histogram,
                row_out,
                topk,
                CHUNK,
                histogram_layout,
                group_layout,
            )
        else:
            _resolve_split_row(
                row_logits,
                length,
                start,
                bucket,
                count_greater,
                shared_histogram,
                row_out,
                block_table,
                req,
                topk,
                block_table_cols,
                page_size,
                IS_DECODE,
                BLOCK_N,
                value_layout,
                histogram_layout,
                group_layout,
            )


@gluon.constexpr_function
def _halving_steps(size):
    return int(size).bit_length() - 1


@gluon.jit
def _wide_split_row(
    row, row_starts, row_ends, SEGMENTS: gl.constexpr, BLOCK_N: gl.constexpr
):
    """Return a split wide row's first column, its length, and the
    tile-aligned length of each of its segments."""
    if row_starts is None:
        start = gl.full([], 0, gl.int32)
    else:
        start = gl.load(row_starts + row).to(gl.int32)
    length = gl.maximum(gl.load(row_ends + row).to(gl.int32) - start, 0)
    return start, length, gl.cdiv(gl.cdiv(length, SEGMENTS), BLOCK_N) * BLOCK_N


@gluon.jit
def _dsa_wide_topk_count_kernel(
    logits,
    row_starts,
    row_ends,
    histograms,
    logits_stride: tl.int64,
    topk: gl.constexpr,
    SEGMENTS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
):
    """Count one segment of a wide row in the first-pass buckets that
    :func:`_sampled_first_pass` bounds with a sample of the whole row."""
    row = gl.program_id(0)
    segment = gl.program_id(1)
    start, length, segment_len = _wide_split_row(
        row, row_starts, row_ends, SEGMENTS, BLOCK_N
    )
    segment_start = segment * segment_len
    if (length <= topk) | (segment_start >= length):
        return
    first_buckets: gl.constexpr = 1 << _RADIX0_BITS
    histogram_slots: gl.constexpr = first_buckets * HIST_REPLICAS
    value_layout: gl.constexpr = _vector_layout(gl.num_warps(), LOAD_ELEMS)
    slot_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), histogram_slots // (32 * gl.num_warps())
    )
    first_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), max(first_buckets // (32 * gl.num_warps()), 2)
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [histogram_slots],
        gl.PaddedSharedLayout.with_identity_for(
            [[histogram_slots, 1]], [histogram_slots], [0]
        ),
    )
    slot_zeros = gl.zeros([histogram_slots], gl.int32, layout=slot_layout)
    shared_histogram.store(slot_zeros)
    candidate_logits = logits + row * logits_stride + start
    high = gl.full([], first_buckets - 1, gl.int32)
    if length >= _SAMPLE_MIN_LEN:
        high = _sample_threshold_bucket(
            candidate_logits,
            length,
            shared_histogram,
            slot_zeros,
            topk,
            slot_layout,
            first_layout,
            HIST_REPLICAS,
        )
    _bounded_first_pass(
        candidate_logits + segment_start,
        gl.minimum(segment_len, length - segment_start),
        shared_histogram,
        high,
        value_layout,
        BLOCK_N,
        LOAD_ELEMS,
        HIST_REPLICAS,
    )
    counts = _replica_counts(shared_histogram, slot_layout, first_layout, HIST_REPLICAS)
    gl.store(
        histograms
        + (row * SEGMENTS + segment) * first_buckets
        + gl.arange(0, first_buckets, layout=first_layout),
        counts,
    )


@gluon.jit
def _list_wide_tile(
    values,
    valid,
    offsets,
    bucket,
    written,
    winner_base,
    candidate_base,
    column_start,
    row_out,
    row_keys,
    row_columns,
    GLOBAL_STORES: gl.constexpr,
):
    """Write a tile's keys above the first-pass bucket at their places in the
    row's column order and list the bucket's keys; return the packed counts.

    Few keys of a tile are written. GLOBAL_STORES branches around the stores
    of elements no lane writes, which pays once programs share compute units;
    buffer stores issue every element's store, which suits a lone program.
    """
    keys = _fp32_to_topk_key(values)
    high = keys >> (32 - _RADIX0_BITS)
    winner = valid & (high < bucket)
    candidate = valid & (high == bucket)
    flags = winner.to(gl.int32) | (candidate.to(gl.int32) << 16)
    ranks = written + gl.cumsum(flags, 0) - flags
    columns = column_start + offsets.to(gl.int32)
    positions = candidate_base + (ranks >> 16)
    if GLOBAL_STORES:
        gl.store(
            row_out + winner_base + (ranks & 0xFFFF),
            columns,
            mask=winner,
            cache_modifier=".cg",
        )
        gl.store(
            row_keys + positions,
            keys.to(gl.int32, bitcast=True),
            mask=candidate,
            cache_modifier=".cg",
        )
        gl.store(row_columns + positions, columns, mask=candidate, cache_modifier=".cg")
    else:
        gl.amd.cdna5.buffer_store(
            columns, row_out, winner_base + (ranks & 0xFFFF), mask=winner, cache=".cg"
        )
        gl.amd.cdna5.buffer_store(
            keys.to(gl.int32, bitcast=True),
            row_keys,
            positions,
            mask=candidate,
            cache=".cg",
        )
        gl.amd.cdna5.buffer_store(
            columns, row_columns, positions, mask=candidate, cache=".cg"
        )
    return written + gl.sum(flags, axis=0)


@gluon.jit
def _count_below(sorted_values, count, x, SIZE: gl.constexpr):
    """How many of the first ``count`` (< SIZE) ascending entries of
    ``sorted_values`` lie below each of ``x``."""
    below = gl.zeros_like(x)
    last = gl.maximum(count, 1) - 1
    for step in gl.static_range(_halving_steps(SIZE)):
        probe = below + (SIZE >> (step + 1))
        value = sorted_values.gather(gl.minimum(probe - 1, last), axis=0)
        below = gl.where((probe <= count) & (value < x), probe, below)
    return below


@gluon.jit
def _list_greater_candidates(
    keys,
    columns,
    valid,
    prefix,
    shift,
    remaining,
    written,
    shared_greater,
    row_out,
    topk: gl.constexpr,
):
    """List a chunk's bucket keys above the threshold in LDS, in column order,
    and write its ties; return the packed running counts."""
    above = valid & ((keys >> shift) < prefix)
    equal = valid & ((keys >> shift) == prefix)
    flags = above.to(gl.int32) | (equal.to(gl.int32) << 16)
    ranks = written + gl.cumsum(flags, 0) - flags
    equal_rank = ranks >> 16
    shared_greater.atomic_scatter_xchg(columns, ranks & 0xFFFF, axis=0, mask=above)
    gl.amd.cdna5.buffer_store(
        columns,
        row_out,
        topk - remaining + equal_rank,
        mask=equal & (equal_rank < remaining),
    )
    return written + gl.sum(flags, axis=0)


@gluon.jit
def _resolve_wide_candidates(
    row_keys,
    row_columns,
    candidate_count,
    prefix,
    count_greater,
    shared_histogram,
    row_out,
    topk: gl.constexpr,
    COMPACT_CAP: gl.constexpr,
    CHUNK: gl.constexpr,
    histogram_layout: gl.constexpr,
    group_layout: gl.constexpr,
    output_layout: gl.constexpr,
):
    """Finish a split wide row from its listed first-pass bucket, writing what
    the one-program plan writes: up to COMPACT_CAP listed keys, the order of
    :func:`_finish_from_candidates`; past it, the streamed emit's order, the
    row's keys above the threshold in column order, then its ties."""
    chunk_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), CHUNK // (32 * gl.num_warps())
    )
    positions = gl.arange(0, CHUNK, layout=chunk_layout)
    valid = positions < candidate_count
    keys = _load_split_candidates(row_keys, positions, valid).to(
        gl.uint32, bitcast=True
    )
    columns = _load_split_candidates(row_columns, positions, valid)
    histogram = shared_histogram.slice(0, _MAX_BUCKETS)
    bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
    remaining = topk - count_greater
    compact = candidate_count <= COMPACT_CAP
    histogram.store(gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout))
    _count_split_candidates(
        keys, valid, prefix, 32 - _RADIX0_BITS - _RADIX1_BITS, _RADIX1_BITS, histogram
    )
    for chunk_start in range(CHUNK, candidate_count, CHUNK):
        more_positions = chunk_start + positions
        more_valid = more_positions < candidate_count
        _count_split_candidates(
            _load_split_candidates(row_keys, more_positions, more_valid).to(
                gl.uint32, bitcast=True
            ),
            more_valid,
            prefix,
            32 - _RADIX0_BITS - _RADIX1_BITS,
            _RADIX1_BITS,
            histogram,
        )
    bucket, greater, bucket_count = _select_bucket(
        histogram.load(histogram_layout), remaining, bucket_offsets, group_layout
    )
    prefix = (prefix << _RADIX1_BITS) | bucket
    remaining -= greater
    prefix_shift = gl.full([], 32 - _RADIX0_BITS - _RADIX1_BITS, gl.int32)
    # The streamed plan takes a second-pass bucket that holds exactly the keys
    # still needed whole; the compacting plan always runs the last pass.
    if compact | (bucket_count != remaining):
        histogram.store(gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout))
        _count_split_candidates(keys, valid, prefix, 0, _RADIX2_BITS, histogram)
        for chunk_start in range(CHUNK, candidate_count, CHUNK):
            more_positions = chunk_start + positions
            more_valid = more_positions < candidate_count
            _count_split_candidates(
                _load_split_candidates(row_keys, more_positions, more_valid).to(
                    gl.uint32, bitcast=True
                ),
                more_valid,
                prefix,
                0,
                _RADIX2_BITS,
                histogram,
            )
        bucket, greater, _ = _select_bucket(
            histogram.load(histogram_layout), remaining, bucket_offsets, group_layout
        )
        prefix = (prefix << _RADIX2_BITS) | bucket
        remaining -= greater
        prefix_shift = gl.full([], 0, gl.int32)

    if compact:
        written = _emit_split_candidates(
            keys,
            columns,
            valid,
            prefix,
            prefix_shift,
            count_greater,
            remaining,
            gl.full([], 0, gl.int32),
            row_out,
            topk,
        )
        for chunk_start in range(CHUNK, candidate_count, CHUNK):
            more_positions = chunk_start + positions
            more_valid = more_positions < candidate_count
            written = _emit_split_candidates(
                _load_split_candidates(row_keys, more_positions, more_valid).to(
                    gl.uint32, bitcast=True
                ),
                _load_split_candidates(row_columns, more_positions, more_valid),
                more_valid,
                prefix,
                prefix_shift,
                count_greater,
                remaining,
                written,
                row_out,
                topk,
            )
    else:
        # The first pass's winners sit at the front of the row in column order;
        # the bucket's keys above the threshold merge in among them.
        shared_winners = shared_histogram.slice(0, topk)
        shared_greater = shared_histogram.slice(topk, topk)
        output_offsets = gl.arange(0, topk, layout=output_layout)
        winners = gl.amd.cdna5.buffer_load(
            row_out,
            output_offsets,
            mask=output_offsets < count_greater,
            other=0x7FFFFFFF,
            cache=".cg",
        )
        gl.barrier()
        shared_winners.store(winners)
        written = _list_greater_candidates(
            keys,
            columns,
            valid,
            prefix,
            prefix_shift,
            remaining,
            gl.full([], 0, gl.int32),
            shared_greater,
            row_out,
            topk,
        )
        for chunk_start in range(CHUNK, candidate_count, CHUNK):
            more_positions = chunk_start + positions
            more_valid = more_positions < candidate_count
            written = _list_greater_candidates(
                _load_split_candidates(row_keys, more_positions, more_valid).to(
                    gl.uint32, bitcast=True
                ),
                _load_split_candidates(row_columns, more_positions, more_valid),
                more_valid,
                prefix,
                prefix_shift,
                remaining,
                written,
                shared_greater,
                row_out,
                topk,
            )
        greater_count = written & 0xFFFF
        gl.barrier()
        greater_columns = shared_greater.load(output_layout)
        gl.amd.cdna5.buffer_store(
            winners,
            row_out,
            output_offsets + _count_below(shared_greater, greater_count, winners, topk),
            mask=output_offsets < count_greater,
        )
        gl.amd.cdna5.buffer_store(
            greater_columns,
            row_out,
            output_offsets
            + _count_below(shared_winners, count_greater, greater_columns, topk),
            mask=output_offsets < greater_count,
        )


@gluon.jit
def _wide_histogram_sweep(
    candidate_logits,
    candidate_len,
    prefix,
    histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    """One later radix pass over the whole row, as the one-program plan runs it."""
    full_end = candidate_len & -BLOCK_N
    paired_end = candidate_len & -(2 * BLOCK_N)
    for tile_start in range(0, paired_end, 2 * BLOCK_N):
        _accumulate_histogram_tile_pair(
            candidate_logits,
            tile_start,
            candidate_len,
            prefix,
            histogram,
            shift,
            radix_bits,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            1,
            False,
        )
    for tile_start in range(paired_end, full_end, BLOCK_N):
        _accumulate_histogram_tile(
            candidate_logits,
            tile_start,
            candidate_len,
            prefix,
            histogram,
            shift,
            radix_bits,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            1,
            False,
            False,
        )
    if full_end < candidate_len:
        _accumulate_histogram_tile(
            candidate_logits,
            full_end,
            candidate_len,
            prefix,
            histogram,
            shift,
            radix_bits,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            1,
            False,
            True,
        )


@gluon.jit
def _wide_serial_row(
    candidate_logits,
    candidate_len,
    candidate_start,
    recount,
    bucket,
    greater,
    bucket_count,
    shared_histogram,
    dummy_table,
    out,
    row,
    topk: gl.constexpr,
    out_stride: gl.constexpr,
    value_layout: gl.constexpr,
    slot_layout: gl.constexpr,
    first_layout: gl.constexpr,
    first_group_layout: gl.constexpr,
    histogram_layout: gl.constexpr,
    group_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    COMPACT_CAP: gl.constexpr,
):
    """Finish a split wide row on one program, as the one-program plan does,
    when the sample's bound fell short of topk (``recount``: count every
    bucket) or the first-pass bucket is too large to list."""
    if recount:
        shared_histogram.store(
            gl.zeros([HIST_REPLICAS << _RADIX0_BITS], gl.int32, layout=slot_layout)
        )
        _bounded_first_pass(
            candidate_logits,
            candidate_len,
            shared_histogram,
            gl.full([], (1 << _RADIX0_BITS) - 1, gl.int32),
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            HIST_REPLICAS,
        )
        bucket, greater, bucket_count = _select_bucket(
            _replica_counts(shared_histogram, slot_layout, first_layout, HIST_REPLICAS),
            gl.full([], topk, gl.int32),
            gl.arange(0, 1 << _RADIX0_BITS, layout=first_layout),
            first_group_layout,
        )
    prefix = bucket
    remaining = topk - greater
    if bucket_count <= COMPACT_CAP:
        _finish_from_candidates(
            candidate_logits,
            candidate_len,
            candidate_start,
            prefix,
            remaining,
            bucket_count,
            shared_histogram,
            out,
            row,
            topk,
            out_stride,
            value_layout,
            histogram_layout,
            group_layout,
            BLOCK_N,
            COMPACT_CAP,
        )
    else:
        histogram = shared_histogram.slice(0, _MAX_BUCKETS)
        bucket_offsets = gl.arange(0, _MAX_BUCKETS, layout=histogram_layout)
        histogram.store(gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout))
        _wide_histogram_sweep(
            candidate_logits,
            candidate_len,
            prefix,
            histogram,
            32 - _RADIX0_BITS - _RADIX1_BITS,
            _RADIX1_BITS,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
        )
        bucket, greater, bucket_count = _select_bucket(
            histogram.load(histogram_layout), remaining, bucket_offsets, group_layout
        )
        prefix = (prefix << _RADIX1_BITS) | bucket
        remaining -= greater
        if bucket_count == remaining:
            _emit_topk(
                candidate_logits,
                dummy_table,
                candidate_len,
                candidate_start,
                prefix,
                topk - remaining,
                remaining,
                shared_histogram,
                out,
                None,
                shared_histogram,
                0,
                row,
                row,
                0,
                1,
                out_stride,
                value_layout,
                BLOCK_N,
                32 - _RADIX0_BITS - _RADIX1_BITS,
                False,
                True,
                0,
                0,
                topk,
            )
        else:
            histogram.store(gl.zeros([_MAX_BUCKETS], gl.int32, layout=histogram_layout))
            _wide_histogram_sweep(
                candidate_logits,
                candidate_len,
                prefix,
                histogram,
                0,
                _RADIX2_BITS,
                value_layout,
                BLOCK_N,
                LOAD_ELEMS,
            )
            bucket, greater, _ = _select_bucket(
                histogram.load(histogram_layout),
                remaining,
                bucket_offsets,
                group_layout,
            )
            prefix = (prefix << _RADIX2_BITS) | bucket
            remaining -= greater
            _emit_topk(
                candidate_logits,
                dummy_table,
                candidate_len,
                candidate_start,
                prefix,
                topk - remaining,
                remaining,
                shared_histogram,
                out,
                None,
                shared_histogram,
                0,
                row,
                row,
                0,
                1,
                out_stride,
                value_layout,
                BLOCK_N,
                0,
                False,
                True,
                0,
                0,
                topk,
            )


@gluon.jit
def _dsa_wide_topk_select_kernel(
    logits,
    row_starts,
    row_ends,
    histograms,
    counters,
    candidate_keys,
    candidate_columns,
    out,
    lens_out,
    logits_stride: tl.int64,
    out_stride: gl.constexpr,
    topk: gl.constexpr,
    SEGMENTS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    HIST_REPLICAS: gl.constexpr,
    COMPACT_CAP: gl.constexpr,
    CANDIDATES: gl.constexpr,
    CHUNK: gl.constexpr,
    GLOBAL_STORES: gl.constexpr,
):
    """Select one segment of a wide row from its segments' first-pass counts.

    Every segment's program picks the bucket the one-program plan picks, so
    the counts of the segments before its own place its keys above that
    bucket in the row's output and its bucket keys in the row's list. The
    row's last program to arrive ranks the list on the remaining digits.
    """
    row = gl.program_id(0)
    segment = gl.program_id(1)
    first_buckets: gl.constexpr = 1 << _RADIX0_BITS
    histogram_slots: gl.constexpr = first_buckets * HIST_REPLICAS
    value_layout: gl.constexpr = _vector_layout(gl.num_warps(), LOAD_ELEMS)
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), _MAX_BUCKETS // (32 * gl.num_warps())
    )
    slot_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), histogram_slots // (32 * gl.num_warps())
    )
    group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), (_MAX_BUCKETS // 2) // (32 * gl.num_warps())
    )
    first_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), max(first_buckets // (32 * gl.num_warps()), 2)
    )
    first_group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), max(first_buckets // (64 * gl.num_warps()), 1)
    )
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), topk // (32 * gl.num_warps())
    )
    start, length, segment_len = _wide_split_row(
        row, row_starts, row_ends, SEGMENTS, BLOCK_N
    )
    row_out = out + row * out_stride
    if length <= topk:
        if segment == 0:
            output_offsets = gl.arange(0, topk, layout=output_layout)
            gl.store(
                row_out + output_offsets,
                gl.where(output_offsets < length, start + output_offsets, -1),
            )
            gl.store(lens_out + row, length)
        return
    segments = gl.cdiv(length, segment_len)
    if segment >= segments:
        return
    if segment == 0:
        gl.store(lens_out + row, gl.full([], topk, gl.int32))
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [histogram_slots],
        gl.PaddedSharedLayout.with_identity_for(
            [[histogram_slots, 1]], [histogram_slots], [0]
        ),
    )
    first_offsets = gl.arange(0, first_buckets, layout=first_layout)
    row_histograms = histograms + row * (SEGMENTS * first_buckets)
    total = gl.zeros([first_buckets], gl.int32, layout=first_layout)
    before = gl.zeros([first_buckets], gl.int32, layout=first_layout)
    for other in gl.static_range(SEGMENTS):
        counts = gl.amd.cdna5.buffer_load(
            row_histograms,
            other * first_buckets + first_offsets,
            mask=(first_offsets >= 0) & (other < segments),
            other=0,
        )
        total += counts
        before += gl.where(other < segment, counts, 0)
    candidate_logits = logits + row * logits_stride + start
    recount = gl.sum(total, axis=0) < topk
    bucket, greater, bucket_count = _select_bucket(
        total, gl.full([], topk, gl.int32), first_offsets, first_group_layout
    )
    if recount | (bucket_count > CANDIDATES):
        if segment == 0:
            _wide_serial_row(
                candidate_logits,
                length,
                start,
                recount,
                bucket,
                greater,
                bucket_count,
                shared_histogram,
                row_ends,
                out,
                row,
                topk,
                out_stride,
                value_layout,
                slot_layout,
                first_layout,
                first_group_layout,
                histogram_layout,
                group_layout,
                BLOCK_N,
                LOAD_ELEMS,
                HIST_REPLICAS,
                COMPACT_CAP,
            )
        return

    # Fewer than topk keys lie above the bucket and at most CANDIDATES in it.
    gl.static_assert(CANDIDATES < 32768, "packed counts need 15-bit bucket runs")
    split = first_offsets < bucket.to(gl.int32)
    bases = gl.sum(
        gl.where(split, before, 0)
        + gl.where(first_offsets == bucket.to(gl.int32), before << 11, 0),
        axis=0,
    )
    winner_base = bases & 0x7FF
    candidate_base = bases >> 11
    row_keys = candidate_keys + row * CANDIDATES
    row_columns = candidate_columns + row * CANDIDATES
    segment_start = segment * segment_len
    segment_end = gl.minimum(segment_start + segment_len, length)
    full_end = gl.minimum(segment_end, length & -BLOCK_N)
    paired_end = segment_start + ((full_end - segment_start) & -(2 * BLOCK_N))
    written = gl.full([], 0, gl.int32)
    for tile_start in range(segment_start, paired_end, 2 * BLOCK_N):
        first_offsets_t, first_values, first_valid = _load_topk_tile(
            candidate_logits, tile_start, length, value_layout, BLOCK_N, False
        )
        second_offsets, second_values, second_valid = _load_topk_tile(
            candidate_logits,
            tile_start + BLOCK_N,
            length,
            value_layout,
            BLOCK_N,
            False,
        )
        written = _list_wide_tile(
            first_values,
            first_valid,
            first_offsets_t,
            bucket,
            written,
            winner_base,
            candidate_base,
            start,
            row_out,
            row_keys,
            row_columns,
            GLOBAL_STORES,
        )
        written = _list_wide_tile(
            second_values,
            second_valid,
            second_offsets,
            bucket,
            written,
            winner_base,
            candidate_base,
            start,
            row_out,
            row_keys,
            row_columns,
            GLOBAL_STORES,
        )
    for tile_start in range(paired_end, full_end, BLOCK_N):
        offsets, values, valid = _load_topk_tile(
            candidate_logits, tile_start, length, value_layout, BLOCK_N, False
        )
        written = _list_wide_tile(
            values,
            valid,
            offsets,
            bucket,
            written,
            winner_base,
            candidate_base,
            start,
            row_out,
            row_keys,
            row_columns,
            GLOBAL_STORES,
        )
    if full_end < segment_end:
        offsets, values, valid = _load_topk_tile(
            candidate_logits, full_end, length, value_layout, BLOCK_N, True
        )
        written = _list_wide_tile(
            values,
            valid,
            offsets,
            bucket,
            written,
            winner_base,
            candidate_base,
            start,
            row_out,
            row_keys,
            row_columns,
            GLOBAL_STORES,
        )
    # ".cg" stores and loads work at device scope, so once every wave's stores
    # are acknowledged the arrival needs no release or acquire of its own.
    _wait_stores()
    gl.barrier()
    arrived = gl.atomic_add(counters + row, 1, sem="relaxed", scope="gpu")
    if arrived == segments - 1:
        gl.store(counters + row, gl.full([], 0, gl.int32))
        _resolve_wide_candidates(
            row_keys,
            row_columns,
            bucket_count,
            bucket,
            greater,
            shared_histogram,
            row_out,
            topk,
            COMPACT_CAP,
            CHUNK,
            histogram_layout,
            group_layout,
            output_layout,
        )


def _check_score_input_contract(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
) -> None:
    if weights.device != q.device or index_k_cache.device != q.device:
        raise ValueError("q, weights, and index_k_cache must be on the same device")
    if q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("q and weights must have contiguous innermost dimensions")
    if not index_k_cache.is_contiguous():
        raise ValueError("index_k_cache must be contiguous")


def _check_mxfp4_scorer_inputs(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
) -> None:
    """mxfp4 queries over an mxfp4 plane, as the grouped rows scorer reads
    them: E2M1 codes ``[tokens, 32, 64]`` with int32 UE8M0 scale words
    ``[tokens, 32]``, over a packed ``[slots, 68]`` plane of 64-row pages."""
    if q.dtype != torch.uint8 or q.dim() != 3 or q.shape[1:] != (32, 64):
        raise ValueError(
            "gfx1250 mxfp4 DSA scoring takes uint8 q=[tokens, 32, 64], got "
            f"{q.dtype} {tuple(q.shape)}"
        )
    if (
        q_scales is None
        or q_scales.dtype != torch.int32
        or q_scales.shape != q.shape[:2]
        or q_scales.device != q.device
    ):
        raise ValueError("mxfp4 q requires int32 UE8M0 scale words [tokens, heads]")
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"DSA weights must be BF16 or FP32, got {weights.dtype}")
    if weights.shape != q.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(q.shape[:2])}, got {tuple(weights.shape)}"
        )
    if q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("q and weights must have contiguous innermost dimensions")
    if page_size != 64:
        raise ValueError(f"mxfp4 DSA scoring requires page_size=64, got {page_size}")
    if (
        index_k_cache.dtype != torch.uint8
        or index_k_cache.dim() != 2
        or index_k_cache.shape[1] != 68
        or not index_k_cache.is_contiguous()
        or index_k_cache.shape[0] % page_size
    ):
        raise ValueError(
            "gfx1250 mxfp4 DSA scoring takes a contiguous packed uint8 "
            f"[slots, 68] plane of whole pages, got {index_k_cache.dtype} "
            f"{tuple(index_k_cache.shape)}"
        )
    if weights.device != q.device or index_k_cache.device != q.device:
        raise ValueError("q, weights, and index_k_cache must be on the same device")


def _check_standard_scorer_inputs(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
) -> tuple[int, int, bool]:
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError(
            f"standard-cache DSA scorer expects BF16 or FP8 q, got {q.dtype}"
        )
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"DSA weights must be BF16 or FP32, got {weights.dtype}")
    if q.dim() != 3 or q.shape[1] not in (32, 64) or q.shape[2] != 128:
        raise ValueError(
            "standard-cache DSA scorer requires q=[tokens, 32|64, 128], got "
            f"{tuple(q.shape)}"
        )
    if weights.shape != q.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(q.shape[:2])}, got {tuple(weights.shape)}"
        )
    if q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("q and weights must have contiguous innermost dimensions")
    if page_size != 64:
        raise ValueError(
            f"standard-cache DSA scorer requires page_size=64, got {page_size}"
        )
    if index_k_cache.dtype != torch.uint8:
        raise TypeError("index_k_cache must be a uint8 tensor")
    row_bytes = 128 + 4
    if index_k_cache.dim() != 2:
        raise ValueError(
            "index_k_cache must be a packed slot matrix or page-planar matrix, "
            f"got shape {tuple(index_k_cache.shape)}"
        )
    page_bytes = page_size * row_bytes
    if index_k_cache.shape[1] == row_bytes:
        if not index_k_cache.is_contiguous():
            raise ValueError("packed index_k_cache must be contiguous")
        if index_k_cache.shape[0] % page_size:
            raise ValueError("index_k_cache slot count must be page aligned")
        page_stride_bytes = page_bytes
    elif (
        index_k_cache.shape[1] >= page_bytes
        and index_k_cache.stride(1) == 1
        and index_k_cache.stride(0) >= page_bytes
    ):
        page_stride_bytes = index_k_cache.stride(0)
    else:
        raise ValueError(
            "index_k_cache must be contiguous [slots, row_bytes] or page-planar "
            f"[pages, at least {page_bytes} bytes], got "
            f"shape={tuple(index_k_cache.shape)}, stride={index_k_cache.stride()}"
        )
    if index_k_cache.storage_offset() % 4 or page_stride_bytes % 4:
        raise ValueError("index_k_cache page storage must be float32 aligned")
    if weights.device != q.device or index_k_cache.device != q.device:
        raise ValueError("q, weights, and index_k_cache must be on the same device")
    q_is_fp8 = q.dtype == torch.float8_e4m3fn
    if q_is_fp8:
        if q_scales is None:
            raise ValueError("FP8 q requires per-token/head q_scales")
        if (
            q_scales.dtype != torch.float32
            or q_scales.shape != q.shape[:2]
            or q_scales.device != q.device
            or q_scales.stride(-1) != 1
        ):
            raise ValueError(
                "q_scales must be FP32 [tokens, heads] with a contiguous head axis"
            )
    elif q_scales is not None:
        raise ValueError("q_scales is only valid with FP8 q")
    return row_bytes, page_stride_bytes, q_is_fp8


def _compact_cap(hist_replicas: int) -> int:
    """Return the most first-pass bucket keys that fit in the spare replica slots.

    Each candidate takes a key and an offset slot past the first
    ``1 << max(_RADIX_BITS)`` bucket counts; the cap is a power of two.
    """
    spare = (hist_replicas - 1) * (1 << max(_RADIX_BITS)) // 2
    return 1 << (spare.bit_length() - 1) if spare else 0


def _check_topk_contract(topk: int) -> None:
    if topk not in (512, 1024, 2048):
        raise ValueError(
            f"DSA Gluon top-k supports topk=512, 1024, or 2048, got {topk}"
        )


_split_topk_workspaces: dict[tuple[int, int, int], torch.Tensor] = {}


def _split_topk_workspace(rows: int, device: torch.device) -> torch.Tensor:
    """Return zero-once split top-k counters for the current stream.

    The select kernel's last tile per row rezeroes what the row used, so the
    workspace stays zero between launches on its stream; caching it per stream
    keeps graph-captured pointers alive.
    """
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device_index).cuda_stream)
    key = (device_index, stream, triton.next_power_of_2(rows))
    workspace = _split_topk_workspaces.get(key)
    if workspace is None:
        workspace = torch.zeros(
            (key[2], _SPLIT_TOPK_WORKSPACE_STRIDE), dtype=torch.int32, device=device
        )
        _split_topk_workspaces[key] = workspace
    return workspace


def _dsa_split_topk(
    logits: torch.Tensor,
    block_table: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    block_table_cols: int,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    is_decode: bool,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = logits.shape
    workspace = _split_topk_workspace(rows, logits.device)
    candidate_keys = torch.empty(
        (rows, _SPLIT_TOPK_CANDIDATES), dtype=torch.int32, device=logits.device
    )
    candidate_slots = torch.empty_like(candidate_keys)
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    programs = _SPLIT_TOPK_PROGRAMS_PER_CU * _device_compute_units(device_index)
    grid = (
        rows,
        min(
            triton.cdiv(cols, _SPLIT_TOPK_BLOCK_N), max(1, triton.cdiv(programs, rows))
        ),
    )
    common = dict(
        topk=topk,
        q_len_per_req=q_len_per_req,
        IS_DECODE=is_decode,
        BLOCK_N=_SPLIT_TOPK_BLOCK_N,
        WORKSPACE_STRIDE=_SPLIT_TOPK_WORKSPACE_STRIDE,
        num_warps=(
            _SPLIT_TOPK_MANY_ROWS_NUM_WARPS
            if rows >= _SPLIT_TOPK_MANY_ROWS
            else _SPLIT_TOPK_NUM_WARPS
        ),
    )
    _dsa_split_topk_histogram_kernel[grid](
        logits,
        row_starts,
        row_ends,
        workspace,
        logits.stride(0),
        HIST_REPLICAS=_SPLIT_TOPK_HIST_REPLICAS,
        **common,
    )
    _dsa_split_topk_select_kernel[grid](
        logits,
        block_table,
        row_starts,
        row_ends,
        workspace,
        candidate_keys,
        candidate_slots,
        out,
        lens_out,
        logits.stride(0),
        cols,
        out.stride(0),
        block_table_cols,
        page_size=int(page_size),
        CANDIDATES=_SPLIT_TOPK_CANDIDATES,
        CHUNK=_SPLIT_TOPK_CHUNK,
        **common,
    )
    return out, lens_out


_wide_split_counters: dict[tuple[int, int, int], torch.Tensor] = {}


def _wide_split_counter(rows: int, device: torch.device) -> torch.Tensor:
    """Return zero-once per-row arrival counters for the current stream; each
    row's last program to arrive rezeroes its counter."""
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device_index).cuda_stream)
    key = (device_index, stream, triton.next_power_of_2(rows))
    counters = _wide_split_counters.get(key)
    if counters is None:
        counters = torch.zeros((key[2],), dtype=torch.int32, device=device)
        _wide_split_counters[key] = counters
    return counters


def _dsa_wide_split_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    segments: int,
    global_stores: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The wide plan with each row's first pass and compaction sweep split
    over ``segments`` programs; same selection and order."""
    rows = logits.shape[0]
    num_warps = min(_TOPK_COMPACT_NUM_WARPS, topk // 32)
    histograms = torch.empty(
        (rows, segments, 1 << _RADIX_BITS[0]), dtype=torch.int32, device=logits.device
    )
    candidate_keys = torch.empty(
        (rows, _WIDE_SPLIT_CANDIDATES), dtype=torch.int32, device=logits.device
    )
    candidate_columns = torch.empty_like(candidate_keys)
    grid = (rows, segments)
    common = dict(
        topk=topk,
        SEGMENTS=segments,
        BLOCK_N=_TOPK_COMPACT_BLOCK_N,
        LOAD_ELEMS=_TOPK_COMPACT_BLOCK_N // (32 * num_warps),
        HIST_REPLICAS=_TOPK_HIST_REPLICAS,
        num_warps=num_warps,
        waves_per_eu=_TOPK_WAVES_PER_EU,
    )
    _dsa_wide_topk_count_kernel[grid](
        logits, row_starts, row_ends, histograms, logits.stride(0), **common
    )
    _dsa_wide_topk_select_kernel[grid](
        logits,
        row_starts,
        row_ends,
        histograms,
        _wide_split_counter(rows, logits.device),
        candidate_keys,
        candidate_columns,
        out,
        lens_out,
        logits.stride(0),
        out.stride(0),
        COMPACT_CAP=_compact_cap(_TOPK_HIST_REPLICAS),
        CANDIDATES=_WIDE_SPLIT_CANDIDATES,
        CHUNK=_WIDE_SPLIT_CHUNK,
        GLOBAL_STORES=global_stores,
        **common,
    )
    return out, lens_out


def _wide_split_plan(rows: int, device: torch.device) -> tuple[int, bool]:
    """Segments per row of the split wide plan (1: the one-program plan) and
    whether its sweep stores through branches (see :func:`_list_wide_tile`)."""
    if rows == 0:
        return 1, False
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    units = _device_compute_units(device_index)
    if units // rows >= _WIDE_SPLIT_LONE_SEGMENTS:
        return min(_WIDE_SPLIT_MAX_SEGMENTS, units // rows), False
    return min(_WIDE_SPLIT_MAX_SEGMENTS, 2 * units // rows), True


def _dsa_topk_indices(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    block_table: torch.Tensor | None = None,
    page_size: int = 1,
    q_len_per_req: int = 1,
    row_bounded: bool = False,
    positions: torch.Tensor | None = None,
    scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if block_table is None:
        is_decode = False
        # No block table outside decode; any int32 pointer stands in.
        block_table = row_ends
        block_table_cols = 0
    else:
        is_decode = True
        block_table_cols = block_table.shape[1]
    if (
        is_decode
        and logits.shape[0] <= _SPLIT_TOPK_MAX_ROWS
        and logits.shape[1] >= _SPLIT_TOPK_MIN_COLS
    ):
        return _dsa_split_topk(
            logits,
            block_table,
            row_starts,
            row_ends,
            block_table_cols=block_table_cols,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            is_decode=True,
            out=out,
            lens_out=lens_out,
        )
    radix0_bits = _RADIX_BITS[0]
    if is_decode:
        block_n = _DECODE_TOPK_BLOCK_N
        num_warps = min(_DECODE_TOPK_NUM_WARPS, topk // 32)
        waves_per_eu = _DECODE_TOPK_WAVES_PER_EU
        hist_replicas = _DECODE_TOPK_HIST_REPLICAS
        compact_cap = 0
    elif row_bounded:
        device_index = logits.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        rows_per_cu = logits.shape[0] / _device_compute_units(device_index)
        if rows_per_cu > _ROW_BOUNDED_TOPK_ROWS_PER_CU:
            block_n, num_warps = _TOPK_BLOCK_N, _TOPK_NUM_WARPS
        else:
            block_n, num_warps = _ROW_BOUNDED_TOPK_BLOCK_N, _ROW_BOUNDED_TOPK_NUM_WARPS
        num_warps = min(num_warps, topk // 32)
        waves_per_eu = _TOPK_WAVES_PER_EU
        hist_replicas = _ROW_BOUNDED_TOPK_HIST_REPLICAS
        compact_cap = 0
        radix0_bits = _ROW_BOUNDED_TOPK_RADIX0_BITS
    else:
        block_n = _TOPK_BLOCK_N
        num_warps = _TOPK_NUM_WARPS
        waves_per_eu = _TOPK_WAVES_PER_EU
        if logits.shape[1] >= _TOPK_COMPACT_MIN_COLS:
            segments, global_stores = _wide_split_plan(logits.shape[0], logits.device)
            if segments > 1 and scores_out is None:
                return _dsa_wide_split_topk(
                    logits,
                    row_starts,
                    row_ends,
                    topk=topk,
                    out=out,
                    lens_out=lens_out,
                    segments=segments,
                    global_stores=global_stores,
                )
            block_n = _TOPK_COMPACT_BLOCK_N
            num_warps = min(_TOPK_COMPACT_NUM_WARPS, topk // 32)
            hist_replicas = _TOPK_HIST_REPLICAS
            compact_cap = _compact_cap(hist_replicas)
        else:
            hist_replicas = _ROW_BOUNDED_TOPK_HIST_REPLICAS
            compact_cap = 0
            radix0_bits = _ROW_BOUNDED_TOPK_RADIX0_BITS
    rows = logits.shape[0]
    # Wide tables already use global lookups beyond the staged prefix.
    # Stage 16 KiB here so the owned selector can keep the first score
    # tile in registers across radix passes.
    position_limit = _ROW_BOUNDED_CANDIDATE_MAX_PAGES
    if (
        positions is not None
        and positions.shape[1] > position_limit
        and topk == 2048
        and page_size == 64
        and block_n == 8192
        and num_warps == 32
    ):
        position_limit = 4096
    _dsa_wave32_radix_topk_kernel[(rows,)](
        logits,
        block_table,
        row_starts,
        row_ends,
        out,
        lens_out,
        logits.stride(0),
        out.stride(0),
        block_table_cols,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        IS_DECODE=is_decode,
        BLOCK_N=block_n,
        LOAD_ELEMS=block_n // (32 * num_warps),
        HIST_REPLICAS=hist_replicas,
        SCAN_EMIT=not is_decode,
        COMPACT_CAP=compact_cap,
        RADIX0_BITS=radix0_bits,
        scores_out=scores_out,
        positions=positions,
        positions_stride=0 if positions is None else positions.stride(0),
        scores_stride=0 if scores_out is None else scores_out.stride(0),
        POSITION_PAGE=int(page_size) if positions is not None else 0,
        POSITION_SLOTS=(
            0
            if positions is None
            else min(
                max(triton.next_power_of_2(positions.shape[1]), 32 * num_warps),
                position_limit,
            )
        ),
        POSITION_TAIL=(
            positions is not None
            and positions.shape[1] > position_limit
        ),
        SAMPLED_FIRST_PASS=compact_cap > 0,
        num_warps=num_warps,
        waves_per_eu=waves_per_eu,
    )
    return out, lens_out


def gluon_dsa_logical_topk_gfx1250(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select logical columns from bounded FP32 rows with Wave32 radix top-k.

    Args:
        logits: Contiguous FP32 scores shaped ``[rows, columns]``.
        row_starts: Contiguous int32 inclusive bounds shaped ``[rows]``.
        row_ends: Contiguous int32 exclusive bounds shaped ``[rows]``.
        topk: Number of logical columns to select.
        out: Optional contiguous int32 output shaped ``[rows, topk]``.
        lens_out: Optional contiguous int32 valid-count output shaped ``[rows]``.

    Returns:
        Selected logical columns padded with ``-1`` and their valid counts.
    """
    topk = int(topk)
    out, lens_out = _check_logical_topk_args(
        logits, row_starts, row_ends, topk=topk, out=out, lens_out=lens_out
    )
    if logits.shape[0] == 0:
        return out, lens_out
    return _dsa_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )


def gluon_dsa_row_bounded_logical_topk_gfx1250(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gluon_dsa_logical_topk_gfx1250` for rows whose ranges are far
    narrower than ``logits``, such as KVP ranks' owned candidates in a
    max-model-len-wide buffer.

    Its plan follows the rows' lengths, not the buffer's width: every radix
    pass streams the row, without the wide plan's compacted first-pass bucket.

    Args and returns as :func:`gluon_dsa_logical_topk_gfx1250`, except that
    ``row_starts`` may be None: every row then starts at column 0, without
    a launch filling zeros to say so.
    """
    topk = int(topk)
    out, lens_out = _check_logical_topk_args(
        logits,
        row_ends if row_starts is None else row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )
    if logits.shape[0] == 0:
        return out, lens_out
    return _dsa_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
        row_bounded=True,
    )


def gluon_dsa_row_bounded_candidates_supported(positions: torch.Tensor) -> bool:
    """Whether :func:`gluon_dsa_row_bounded_candidates_gfx1250` takes
    ``positions``: int32 rows with unit stride, every page within a row's
    32-bit buffer offsets."""
    return (
        positions.dtype == torch.int32
        and positions.dim() == 2
        and positions.stride(1) == 1
        and positions.shape[1] < 1 << 29
    )


def gluon_dsa_row_bounded_candidates_gfx1250(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    positions: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    scores_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gluon_dsa_row_bounded_logical_topk_gfx1250` over rows from column
    zero, writing what ``gather_index_candidates(offsets, logits, positions,
    page_size, lengths=row_ends, scores_out=scores_out)`` makes of its offsets.

    Args:
        logits: Contiguous FP32 scores shaped ``[rows, columns]``.
        row_ends: Contiguous int32 row lengths shaped ``[rows]``.
        positions: int32 ``[rows, pages]`` logical page of each row's
            ``page_size``-column page, with contiguous rows.
            Up to ``_ROW_BOUNDED_CANDIDATE_MAX_PAGES`` are staged in LDS.
        page_size: Columns (and logical positions) per page.
        topk: Number of columns to select: 512, 1024, or 2048.
        scores_out: FP32 ``[rows, >= topk]`` with contiguous rows.

    Returns:
        int32 ``[rows, topk]`` logical positions of the selected columns and
        ``scores_out`` holding their scores, -1 and -inf past a row's
        selection and where a score is -inf.
    """
    topk = int(topk)
    out, lens_out = _check_logical_topk_args(
        logits, row_ends, row_ends, topk=topk, out=None, lens_out=None
    )
    rows = logits.shape[0]
    if (
        not gluon_dsa_row_bounded_candidates_supported(positions)
        or positions.shape[0] != rows
        or positions.device != logits.device
    ):
        raise ValueError(
            "positions must be int32 [rows, pages] with contiguous rows on "
            "logits.device, every page within 32-bit offsets"
        )
    if (
        scores_out.dtype != torch.float32
        or scores_out.dim() != 2
        or scores_out.shape[0] != rows
        or scores_out.shape[1] < topk
        or scores_out.stride(1) != 1
        or scores_out.device != logits.device
    ):
        raise ValueError(
            "scores_out must be float32 [rows, >= topk] with contiguous rows on "
            "logits.device"
        )
    if rows == 0:
        return out, scores_out
    _dsa_topk_indices(
        logits,
        None,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
        page_size=page_size,
        row_bounded=True,
        positions=positions,
        scores_out=scores_out,
    )
    return out, scores_out


def _check_logical_topk_args(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_topk_contract(topk)
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2-D, got shape={tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        raise TypeError(f"logits must be float32, got {logits.dtype}")
    if not logits.is_cuda:
        raise RuntimeError("Gluon logical top-k requires CUDA tensors")
    if not logits.is_contiguous():
        raise ValueError("logits must be contiguous")

    rows = int(logits.shape[0])
    for name, bounds in (("row_starts", row_starts), ("row_ends", row_ends)):
        if bounds.shape != (rows,):
            raise ValueError(
                f"{name} must have shape {(rows,)}, got {tuple(bounds.shape)}"
            )
        if bounds.dtype != torch.int32:
            raise TypeError(f"{name} must be int32, got {bounds.dtype}")
        if bounds.device != logits.device:
            raise ValueError(f"{name} must be on the same device as logits")
        if not bounds.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    expected_out_shape = (rows, topk)
    if out is None:
        out = torch.empty(expected_out_shape, dtype=torch.int32, device=logits.device)
    elif (
        out.shape != expected_out_shape
        or out.dtype != torch.int32
        or out.device != logits.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous int32 on logits.device with shape "
            f"{expected_out_shape}"
        )

    if lens_out is None:
        lens_out = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    elif (
        lens_out.shape != (rows,)
        or lens_out.dtype != torch.int32
        or lens_out.device != logits.device
        or not lens_out.is_contiguous()
    ):
        raise ValueError(
            "lens_out must be contiguous int32 on logits.device with shape "
            f"{(rows,)}"
        )
    return out, lens_out


def _check_kpool_score_inputs(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    ordered_head_fold: bool,
) -> int:
    if not isinstance(ordered_head_fold, bool):
        raise TypeError(
            f"ordered_head_fold must be bool, got {type(ordered_head_fold).__name__}"
        )
    if q.dtype != torch.bfloat16:
        raise TypeError(f"KPool Gluon scorer requires BF16 q, got {q.dtype}")
    if q.dim() != 3 or tuple(q.shape[1:]) != (32, 128):
        raise ValueError(
            f"KPool Gluon scorer requires q=[tokens, 32, 128], got {tuple(q.shape)}"
        )
    if q.stride(-1) != 1:
        raise ValueError("q must have a contiguous head-dimension axis")
    if not q.is_cuda:
        raise RuntimeError("KPool Gluon scorer requires CUDA tensors")
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"KPool weights must be BF16 or FP32, got {weights.dtype}")
    if weights.shape != q.shape[:2] or weights.stride(-1) != 1:
        raise ValueError("weights must match q and have a contiguous head axis")
    if pool_size != 4 or page_size != 16:
        raise ValueError(
            "KPool Gluon scorer requires pool_size=4 and page_size=16, got "
            f"pool_size={pool_size}, page_size={page_size}"
        )

    row_bytes = 128 + 4
    compact_page_bytes = page_size * row_bytes
    cache_shape_ok = (
        pooled_k_cache.dim() == 2 and pooled_k_cache.shape[1] == compact_page_bytes
    ) or (
        pooled_k_cache.dim() == 3
        and tuple(pooled_k_cache.shape[1:]) == (page_size, row_bytes)
    )
    cache_page_stride_bytes = int(pooled_k_cache.stride(0))
    packed_within_page = (
        pooled_k_cache.dim() == 2 or pooled_k_cache.stride(1) == row_bytes
    )
    if pooled_k_cache.dtype != torch.uint8:
        raise TypeError(f"pooled_k_cache must be uint8, got {pooled_k_cache.dtype}")
    if not cache_shape_ok or (
        pooled_k_cache.stride(-1) != 1
        or not packed_within_page
        or cache_page_stride_bytes < compact_page_bytes
        or cache_page_stride_bytes % 4
        or pooled_k_cache.storage_offset() % 4
    ):
        raise ValueError(
            "pooled_k_cache requires packed rows and a nonoverlapping, "
            "4-byte-aligned page stride"
        )
    if weights.device != q.device or pooled_k_cache.device != q.device:
        raise ValueError("weights and pooled_k_cache must be on the same device as q")
    return cache_page_stride_bytes


def _prepare_kpool_score_outputs(
    q: torch.Tensor,
    *,
    window_cols: int,
    out: torch.Tensor | None,
    row_ends_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_logits = (int(q.shape[0]), window_cols)
    if out is None:
        out = torch.empty(expected_logits, dtype=torch.float32, device=q.device)
    elif (
        out.shape != expected_logits
        or out.dtype != torch.float32
        or out.device != q.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous FP32 on q.device with shape "
            f"{expected_logits}, got shape={tuple(out.shape)}, dtype={out.dtype}, "
            f"device={out.device}, contiguous={out.is_contiguous()}"
        )

    expected_ends = (int(q.shape[0]),)
    if row_ends_out is None:
        row_ends_out = torch.empty(expected_ends, dtype=torch.int32, device=q.device)
    elif (
        row_ends_out.shape != expected_ends
        or row_ends_out.dtype != torch.int32
        or row_ends_out.device != q.device
        or not row_ends_out.is_contiguous()
    ):
        raise ValueError(
            "row_ends_out must be contiguous int32 on q.device with shape "
            f"{expected_ends}"
        )
    return out, row_ends_out


def gluon_dsa_kpool_prefill_logits_gfx1250(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    pool_offset: int,
    window_cols: int,
    softmax_scale: float,
    ordered_head_fold: bool,
    out: torch.Tensor | None,
    row_ends_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a request-table-addressed GLM KPool window with Wave32 WMMA.

    Args:
        q: BF16 queries shaped ``[tokens, 32, 128]``.
        pooled_k_cache: Page-major uint8 FP8 keys and FP32 row scales.
        weights: BF16 or FP32 signed head weights shaped ``[tokens, 32]``.
        causal_lens: Visible raw-token counts shaped ``[tokens]``.
        req_ids: Request-table row for each query token.
        index_block_table: Logical-pool-page to physical-page mapping.
        pool_size: Raw tokens represented by each pooled key.
        page_size: Pooled keys per physical page.
        pool_offset: First global pool represented by output column zero.
        window_cols: Output columns in the local scoring window.
        softmax_scale: Scale applied after weighted per-head ReLU reduction.
        ordered_head_fold: Whether the caller requires heads folded in
            logical order. Otherwise heads are folded with a balanced
            in-register reduction.
        out: Optional contiguous FP32 scoring workspace.
        row_ends_out: Optional contiguous int32 local exclusive bounds.

    Returns:
        Local-window scores and exclusive valid bounds.
    """
    pool_size = int(pool_size)
    page_size = int(page_size)
    pool_offset = int(pool_offset)
    window_cols = int(window_cols)
    cache_page_stride_bytes = _check_kpool_score_inputs(
        q,
        pooled_k_cache,
        weights,
        pool_size=pool_size,
        page_size=page_size,
        ordered_head_fold=ordered_head_fold,
    )
    if pool_offset < 0:
        raise ValueError(f"pool_offset must be nonnegative, got {pool_offset}")
    if window_cols <= 0:
        raise ValueError(f"window_cols must be positive, got {window_cols}")

    tokens = int(q.shape[0])
    for name, value in (("causal_lens", causal_lens), ("req_ids", req_ids)):
        if value.shape != (tokens,):
            raise ValueError(f"{name} must have shape {(tokens,)}, got {value.shape}")
        if value.dtype != torch.int32:
            raise TypeError(f"{name} must be int32, got {value.dtype}")
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if index_block_table.dim() != 2:
        raise ValueError(
            "index_block_table must be 2-D, got "
            f"shape={tuple(index_block_table.shape)}"
        )
    if index_block_table.dtype != torch.int32:
        raise TypeError(
            f"index_block_table must be int32, got {index_block_table.dtype}"
        )
    if index_block_table.device != q.device:
        raise ValueError("index_block_table must be on the same device as q")
    if index_block_table.stride(-1) != 1:
        raise ValueError("index_block_table must have contiguous page columns")
    if tokens and index_block_table.shape[0] == 0:
        raise ValueError("index_block_table must have at least one request row")

    out, row_ends_out = _prepare_kpool_score_outputs(
        q,
        window_cols=window_cols,
        out=out,
        row_ends_out=row_ends_out,
    )
    if tokens == 0:
        return out, row_ends_out

    max_candidates = int(index_block_table.shape[1]) * page_size
    if max_candidates and pooled_k_cache.shape[0] == 0:
        raise ValueError("a nonempty index_block_table requires pooled cache pages")
    if max_candidates == 0 or pool_offset >= max_candidates:
        row_ends_out.zero_()
        return out, row_ends_out

    num_warps = _KPOOL_SCORE_NUM_WARPS
    split_cols = _score_split_cols(tokens, window_cols, _KPOOL_SCORE_BLOCK_N, q.device)
    gluon_kpool_prefill_topk_fp8_gfx1250[
        (tokens, triton.cdiv(window_cols, split_cols))
    ](
        q,
        weights,
        pooled_k_cache.view(torch.float8_e4m3fn),
        pooled_k_cache.view(torch.float32),
        weights,
        causal_lens,
        req_ids,
        index_block_table,
        out,
        row_ends_out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        weights.stride(0),
        weights.stride(1),
        index_block_table.stride(0),
        out.stride(0),
        float(softmax_scale),
        max_candidates,
        pool_offset,
        split_cols,
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=cache_page_stride_bytes,
        POOL_SIZE=pool_size,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=_KPOOL_SCORE_BLOCK_N,
        WINDOW_COLS=window_cols,
        NUM_WARPS=num_warps,
        USE_BUFFER_LOAD=pooled_k_cache.untyped_storage().nbytes() < 2**31,
        USE_BUFFER_STORE=out.nbytes < 2**31,
        ORDERED_HEAD_FOLD=ordered_head_fold,
        num_warps=num_warps,
        waves_per_eu=_KPOOL_SCORE_WAVES_PER_EU,
    )
    return out, row_ends_out


def gluon_dsa_kpool_prefill_plan_logits_gfx1250(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    pool_offset: int,
    window_cols: int,
    softmax_scale: float,
    ordered_head_fold: bool,
    out: torch.Tensor | None,
    row_ends_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a physical-slot GLM KPool prefill window with Wave32 WMMA.

    Args:
        q: BF16 queries shaped ``[tokens, 32, 128]``.
        pooled_k_cache: Page-major uint8 FP8 keys and FP32 row scales.
        weights: BF16 or FP32 signed head weights shaped ``[tokens, 32]``.
        pool_workspace_slots: Physical pooled-cache slots in logical order.
        row_starts: Inclusive workspace start for each query token.
        row_ends: Exclusive workspace end for each query token.
        pool_size: Raw tokens represented by each pooled key.
        page_size: Pooled keys per physical page.
        pool_offset: First request-local pool represented by output column zero.
        window_cols: Output columns in the local scoring window.
        softmax_scale: Scale applied after weighted per-head ReLU reduction.
        ordered_head_fold: Whether the caller requires heads folded in
            logical order. Otherwise heads are folded with a balanced
            in-register reduction.
        out: Optional contiguous FP32 scoring workspace.
        row_ends_out: Optional contiguous int32 local exclusive bounds.

    Returns:
        Local-window scores and exclusive valid bounds.
    """
    pool_size = int(pool_size)
    page_size = int(page_size)
    pool_offset = int(pool_offset)
    window_cols = int(window_cols)
    cache_page_stride_bytes = _check_kpool_score_inputs(
        q,
        pooled_k_cache,
        weights,
        pool_size=pool_size,
        page_size=page_size,
        ordered_head_fold=ordered_head_fold,
    )
    if pool_offset < 0:
        raise ValueError(f"pool_offset must be nonnegative, got {pool_offset}")
    if window_cols <= 0:
        raise ValueError(f"window_cols must be positive, got {window_cols}")

    tokens = int(q.shape[0])
    if pool_workspace_slots.dim() != 1:
        raise ValueError("pool_workspace_slots must be one-dimensional")
    if pool_workspace_slots.dtype != torch.int64:
        raise TypeError(
            f"pool_workspace_slots must be int64, got {pool_workspace_slots.dtype}"
        )
    for name, value in (("row_starts", row_starts), ("row_ends", row_ends)):
        if value.shape != (tokens,):
            raise ValueError(f"{name} must have shape {(tokens,)}, got {value.shape}")
        if value.dtype != torch.int32:
            raise TypeError(f"{name} must be int32, got {value.dtype}")
    for name, value in (
        ("pool_workspace_slots", pool_workspace_slots),
        ("row_starts", row_starts),
        ("row_ends", row_ends),
    ):
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    out, row_ends_out = _prepare_kpool_score_outputs(
        q,
        window_cols=window_cols,
        out=out,
        row_ends_out=row_ends_out,
    )
    if tokens == 0:
        return out, row_ends_out
    if pool_workspace_slots.numel() and pooled_k_cache.shape[0] == 0:
        raise ValueError("a nonempty prefill plan requires pooled cache pages")

    num_warps = _KPOOL_SCORE_NUM_WARPS
    pair_rows = _KPOOL_PLAN_PAIR_ROWS
    program_rows = triton.cdiv(tokens, 2) if pair_rows else tokens
    split_cols = _score_split_cols(
        program_rows, window_cols, _KPOOL_SCORE_BLOCK_N, q.device
    )
    gluon_kpool_prefill_topk_fp8_plan_gfx1250[
        (program_rows, triton.cdiv(window_cols, split_cols))
    ](
        q,
        weights,
        pooled_k_cache.view(torch.float8_e4m3fn),
        pooled_k_cache.view(torch.float32),
        weights,
        pool_workspace_slots,
        row_starts,
        row_ends,
        out,
        row_ends_out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        weights.stride(0),
        weights.stride(1),
        out.stride(0),
        float(softmax_scale),
        int(pool_workspace_slots.numel()),
        pool_offset,
        split_cols,
        tokens,
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=cache_page_stride_bytes,
        POOL_SIZE=pool_size,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=_KPOOL_SCORE_BLOCK_N,
        WINDOW_COLS=window_cols,
        NUM_WARPS=num_warps,
        USE_BUFFER_LOAD=pooled_k_cache.untyped_storage().nbytes() < 2**31,
        USE_BUFFER_STORE=out.nbytes < 2**31,
        ORDERED_HEAD_FOLD=ordered_head_fold,
        PAIR_ROWS=pair_rows,
        num_warps=num_warps,
        waves_per_eu=(
            _KPOOL_PLAN_PAIR_WAVES_PER_EU if pair_rows else _KPOOL_SCORE_WAVES_PER_EU
        ),
    )
    return out, row_ends_out


def launch_gluon_dsa_decode_topk_fp8_gfx1250(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    index_k_cache: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del plan, seq_lens_2d
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(
            f"DSA Gluon top-k supports q_len_per_req=1..8, got {q_len_per_req}"
        )
    if index_k_cache is None:
        raise RuntimeError("Gluon DSA paged top-k requires packed FP8 index_k_cache")
    row_bytes = _check_packed_fp8_inputs(q, index_k_cache, weights, int(page_size))
    _check_score_input_contract(q, weights, index_k_cache)
    if seq_lens.dim() != 1:
        raise ValueError(
            f"seq_lens must be 1-D, got {tuple(seq_lens.shape)} for q={tuple(q.shape)}"
        )
    expected_tokens = int(seq_lens.numel()) * q_len_per_req
    if expected_tokens != q.shape[0]:
        raise ValueError(
            "q rows must equal seq_lens rows times q_len_per_req, got "
            f"q={tuple(q.shape)}, seq_lens={tuple(seq_lens.shape)}, "
            f"q_len_per_req={q_len_per_req}"
        )
    if block_table.dim() != 2 or block_table.shape[0] < seq_lens.numel():
        raise ValueError(
            "block_table must have at least one row per request, got "
            f"block_table={tuple(block_table.shape)}, q={tuple(q.shape)}"
        )
    if seq_lens.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise TypeError("seq_lens and block_table must be int32")
    if seq_lens.device != q.device or block_table.device != q.device:
        raise ValueError("decode metadata must be on the same device as q")
    if not seq_lens.is_contiguous() or not block_table.is_contiguous():
        raise ValueError("seq_lens and block_table must be contiguous")
    if q.shape[0] == 0:
        empty_out = (
            torch.empty((0, topk), dtype=torch.int32, device=q.device)
            if out is None
            else out
        )
        empty_lens = (
            torch.empty((0,), dtype=torch.int32, device=q.device)
            if lens_out is None
            else lens_out
        )
        return empty_out, empty_lens

    max_seq_len = int(block_table.shape[1]) * int(page_size)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    logits = torch.empty(
        (q.shape[0], max_seq_len),
        dtype=torch.float32,
        device=q.device,
    )
    block_n = 32
    gluon_dsa_decode_topk_fp8_gfx1250[(q.shape[0], triton.cdiv(max_seq_len, block_n))](
        q,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        seq_lens,
        block_table,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        block_table.stride(0),
        logits.stride(0),
        page_size=int(page_size),
        row_bytes=row_bytes,
        max_seq_len=max_seq_len,
        num_heads=q.shape[1],
        head_dim=q.shape[2],
        num_groups=q.shape[2] // 128,
        softmax_scale=float(softmax_scale),
        q_len_per_req=q_len_per_req,
        BLOCK_N=block_n,
        BLOCK_D=128,
        num_warps=4,
        waves_per_eu=1,
    )
    return _dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )


def launch_gluon_dsa_prefill_topk_fp8_gfx1250(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    index_k_fp8: torch.Tensor | None = None,
    index_k_scale: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del index_k_fp8, index_k_scale
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError(
            "Gluon DSA top-k requires packed FP8 index_k_cache and page_size"
        )
    row_bytes = _check_packed_fp8_inputs(q, index_k_cache, weights, int(page_size))
    _check_score_input_contract(q, weights, index_k_cache)
    if kv_workspace_slots.dim() != 1:
        raise ValueError(
            f"kv_workspace_slots must be 1-D, got {tuple(kv_workspace_slots.shape)}"
        )
    if row_starts.shape != (q.shape[0],) or row_ends.shape != (q.shape[0],):
        raise ValueError(
            "row_starts/row_ends must be [tokens], got "
            f"row_starts={tuple(row_starts.shape)}, row_ends={tuple(row_ends.shape)}, "
            f"q={tuple(q.shape)}"
        )
    if (
        kv_workspace_slots.dtype != torch.int64
        or row_starts.dtype != torch.int32
        or row_ends.dtype != torch.int32
    ):
        raise TypeError(
            "kv_workspace_slots must be int64 and row_starts/row_ends must be int32"
        )
    if (
        kv_workspace_slots.device != q.device
        or row_starts.device != q.device
        or row_ends.device != q.device
    ):
        raise ValueError("prefill metadata must be on the same device as q")
    if not (
        kv_workspace_slots.is_contiguous()
        and row_starts.is_contiguous()
        and row_ends.is_contiguous()
    ):
        raise ValueError("prefill metadata must be contiguous")
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    seq_len_sum = int(kv_workspace_slots.numel())
    if seq_len_sum == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    if max_logits_bytes is None:
        max_query_rows = q.shape[0]
    else:
        max_query_rows = max(1, int(max_logits_bytes) // (max(seq_len_sum, 1) * 4))

    block_n = 32
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = torch.empty(
            (end - start, seq_len_sum),
            dtype=torch.float32,
            device=q.device,
        )
        gluon_dsa_prefill_topk_fp8_gfx1250[
            (end - start, triton.cdiv(seq_len_sum, block_n))
        ](
            q[start:end],
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.float32),
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            seq_len_sum=seq_len_sum,
            page_size=int(page_size),
            row_bytes=row_bytes,
            num_heads=q.shape[1],
            head_dim=q.shape[2],
            num_groups=q.shape[2] // 128,
            softmax_scale=float(softmax_scale),
            BLOCK_N=block_n,
            BLOCK_D=128,
            num_warps=4,
            waves_per_eu=1,
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
        )
    return out, lens_out


def launch_gluon_dsa_decode_topk_standard_gfx1250(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    index_k_cache: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    index_k_format: str = "fp8_scaled",
    mla_rope=None,
    mla_absorb=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score standard FP8 index keys with Wave32 WMMA and return global slots.
    ``index_k_format="mxfp4"``: mxfp4 queries over an mxfp4 plane, which only
    the grouped rows scorer reads. ``mla_rope`` / ``mla_absorb``: an MLA
    prologue for the grouped rows scorer's launch to make too
    (:func:`launch_gluon_dsa_decode_rows_logits_gfx1250`)."""
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (
        launch_gluon_dsa_decode_rows_logits_gfx1250,
        owned_rows_logits_supported,
    )

    del plan, seq_lens_2d
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(
            f"DSA Gluon top-k supports q_len_per_req=1..8, got {q_len_per_req}"
        )
    if index_k_cache is None:
        raise RuntimeError("standard-cache DSA scorer requires index_k_cache")
    mxfp4 = index_k_format == "mxfp4"
    if mxfp4:
        _check_mxfp4_scorer_inputs(q, q_scales, weights, index_k_cache, int(page_size))
    else:
        _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
            q,
            q_scales,
            weights,
            index_k_cache,
            int(page_size),
        )
    if seq_lens.dim() != 1:
        raise ValueError(f"seq_lens must be 1-D, got {tuple(seq_lens.shape)}")
    expected_tokens = int(seq_lens.numel()) * q_len_per_req
    if expected_tokens != q.shape[0]:
        raise ValueError(
            "q rows must equal seq_lens rows times q_len_per_req, got "
            f"q={tuple(q.shape)}, seq_lens={tuple(seq_lens.shape)}, "
            f"q_len_per_req={q_len_per_req}"
        )
    if block_table.dim() != 2 or block_table.shape[0] < seq_lens.numel():
        raise ValueError(
            "block_table must have at least one row per request, got "
            f"{tuple(block_table.shape)}"
        )
    if seq_lens.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise TypeError("seq_lens and block_table must be int32")
    if seq_lens.device != q.device or block_table.device != q.device:
        raise ValueError("decode metadata must be on the same device as q")
    if not seq_lens.is_contiguous() or not block_table.is_contiguous():
        raise ValueError("seq_lens and block_table must be contiguous")
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    max_candidates = int(block_table.shape[1]) * int(page_size)
    rides = mla_rope is not None and owned_rows_logits_supported(
        q,
        q_scales,
        weights,
        index_k_cache,
        block_table,
        page_size=int(page_size),
        query_group_size=q_len_per_req,
    )
    if mla_rope is not None and (not rides or q.shape[0] == 0 or max_candidates == 0):
        raise ValueError("an MLA prologue rides the grouped rows scorer's launch only")
    if q.shape[0] == 0:
        return out, lens_out

    if max_candidates == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    if owned_rows_logits_supported(
        q,
        q_scales,
        weights,
        index_k_cache,
        block_table,
        page_size=int(page_size),
        query_group_size=q_len_per_req,
    ):
        # A request's verify rows share every key tile.
        logits = launch_gluon_dsa_decode_rows_logits_gfx1250(
            q,
            q_scales,
            weights,
            index_k_cache,
            block_table,
            seq_lens,
            page_size=int(page_size),
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            mla_rope=mla_rope,
            mla_absorb=mla_absorb,
        )
        return _dsa_topk_indices(
            logits,
            seq_lens,
            seq_lens,
            block_table=block_table,
            page_size=int(page_size),
            topk=topk,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
        )
    if mxfp4:
        raise ValueError("gfx1250 mxfp4 decode scoring needs every offset within int32")
    logits = torch.empty(
        (q.shape[0], max_candidates),
        dtype=torch.float32,
        device=q.device,
    )
    block_n = _STANDARD_DECODE_BLOCK_N
    chunk_n = _STANDARD_DECODE_CHUNK_N
    num_warps = _STANDARD_DECODE_NUM_WARPS
    q_scale_arg = q_scales if q_scales is not None else weights
    cache_span = (
        0
        if index_k_cache.shape[0] == 0
        else (index_k_cache.shape[0] - 1) * index_k_cache.stride(0)
        + index_k_cache.shape[1]
    )
    grid = (q.shape[0], triton.cdiv(max_candidates, chunk_n))
    gluon_dsa_decode_topk_standard_gfx1250[grid](
        q,
        q_scale_arg,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        seq_lens,
        block_table,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q_scale_arg.stride(0),
        q_scale_arg.stride(1),
        weights.stride(0),
        weights.stride(1),
        block_table.stride(0),
        logits.stride(0),
        float(softmax_scale),
        max_candidates,
        q_len_per_req,
        PAGE_SIZE=int(page_size),
        PAGE_STRIDE_BYTES=page_stride_bytes,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        CHUNK_N=chunk_n,
        NUM_WARPS=num_warps,
        Q_IS_FP8=q_is_fp8,
        USE_BUFFER_LOAD=cache_span < 2**31,
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=num_warps,
        waves_per_eu=_STANDARD_DECODE_WAVES_PER_EU,
    )
    return _dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )


def launch_gluon_dsa_owned_page_logits_gfx1250(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Score each query row against its own compact list of owned pages.

    ``pages`` is ``[rows, columns]`` int32 physical pages and ``lengths`` the
    ``[rows]`` int32 count of owned tokens they hold. Only each row's first
    ``lengths`` columns of the returned ``[rows, columns * page_size]`` FP32
    logits are written; the tail is uninitialized.
    """
    _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
        q,
        q_scales,
        weights,
        index_k_cache,
        int(page_size),
    )
    rows = q.shape[0]
    if pages.dim() != 2 or pages.shape[0] != rows:
        raise ValueError(
            f"owned pages must be [rows={rows}, columns], got {tuple(pages.shape)}"
        )
    if lengths.shape != (rows,):
        raise ValueError(
            f"owned lengths must be [rows={rows}], got {tuple(lengths.shape)}"
        )
    if pages.dtype != torch.int32 or lengths.dtype != torch.int32:
        raise TypeError("owned pages and lengths must be int32")
    if not pages.is_contiguous() or not lengths.is_contiguous():
        raise ValueError("owned pages and lengths must be contiguous")
    width = int(pages.shape[1]) * int(page_size)
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        return logits
    q_scale_arg = q_scales if q_scales is not None else weights
    cache_span = (
        0
        if index_k_cache.shape[0] == 0
        else (index_k_cache.shape[0] - 1) * index_k_cache.stride(0)
        + index_k_cache.shape[1]
    )
    chunk_n = _STANDARD_DECODE_CHUNK_N
    gluon_dsa_decode_topk_standard_gfx1250[(rows, triton.cdiv(width, chunk_n))](
        q,
        q_scale_arg,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        lengths,
        pages,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q_scale_arg.stride(0),
        q_scale_arg.stride(1),
        weights.stride(0),
        weights.stride(1),
        pages.stride(0),
        logits.stride(0),
        float(softmax_scale),
        width,
        1,
        PAGE_SIZE=int(page_size),
        PAGE_STRIDE_BYTES=page_stride_bytes,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=_STANDARD_DECODE_BLOCK_N,
        CHUNK_N=chunk_n,
        NUM_WARPS=_STANDARD_DECODE_NUM_WARPS,
        Q_IS_FP8=q_is_fp8,
        USE_BUFFER_LOAD=cache_span < 2**31,
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=_STANDARD_DECODE_NUM_WARPS,
        waves_per_eu=_STANDARD_DECODE_WAVES_PER_EU,
    )
    return logits


# Device row tables of the grouped prefill scorer by row count and request
# first rows, which every indexer layer of a forward reuses; a table a
# captured graph reads stays alive for good.
_REQUEST_GROUP_ROWS: collections.OrderedDict[tuple, torch.Tensor] = (
    collections.OrderedDict()
)
_REQUEST_GROUP_ROWS_KEPT = 64
_CAPTURED_GROUP_ROWS: list[torch.Tensor] = []


def _request_group_rows(
    request_first_rows: Sequence[int],
    start: int,
    end: int,
    group: int,
    device: torch.device,
) -> torch.Tensor | None:
    """The grouped scorer's ``group_rows`` for rows ``[start, end)``, whose
    requests' rows begin at ``request_first_rows``: groups of at most
    ``group`` rows that never hold two requests' rows, whose union span
    would cover both histories. None where every request begins on a group
    boundary, or under capture when the table is not built yet."""
    firsts = tuple(row - start for row in request_first_rows if start < row < end)
    if not any(row % group for row in firsts):
        return None
    key = (device, end - start, group, firsts)
    table = _REQUEST_GROUP_ROWS.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if table is not None:
        _REQUEST_GROUP_ROWS.move_to_end(key)
        if capturing:
            _CAPTURED_GROUP_ROWS.append(table)
        return table
    if capturing:
        return None
    bounds = [0, *sorted(firsts), end - start]
    rows = [
        row
        for begin, stop in zip(bounds, bounds[1:])
        for row in range(begin, stop, group)
    ]
    table = torch.tensor([*rows, end - start], dtype=torch.int32).pin_memory()
    table = table.to(device, non_blocking=True)
    _REQUEST_GROUP_ROWS[key] = table
    if len(_REQUEST_GROUP_ROWS) > _REQUEST_GROUP_ROWS_KEPT:
        _REQUEST_GROUP_ROWS.popitem(last=False)
    return table


@gluon.jit
def _offset_selected_rows_kernel(out, row_starts, out_stride, topk: gl.constexpr):
    """Add each row's first workspace row to its selected columns, -1 kept."""
    row = gl.program_id(0)
    layout: gl.constexpr = _vector_layout(gl.num_warps(), topk // (32 * gl.num_warps()))
    selected_ptrs = out + row * out_stride + gl.arange(0, topk, layout=layout)
    selected = gl.load(selected_ptrs)
    start = gl.load(row_starts + row)
    gl.store(selected_ptrs, gl.where(selected >= 0, selected + start, selected))


def launch_gluon_dsa_prefill_topk_standard_gfx1250(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    index_k_fp8: torch.Tensor | None = None,
    index_k_scale: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    index_k_format: str = "fp8_scaled",
    candidate_lens_cpu: torch.Tensor | None = None,
    request_first_rows: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score standard FP8 workspace keys with Wave32 WMMA and return row ids.
    ``index_k_format="mxfp4"``: mxfp4 queries over an mxfp4 plane, which only
    the grouped rows scorer reads. ``candidate_lens_cpu`` (host row lengths)
    sizes an mxfp4 scorer's logits by the longest row where that is at most
    half the workspace, as when the rows' sequences each see their own
    history: the logits cap then takes as many rows per pass as for one
    sequence. ``request_first_rows`` (the rows at which another request's
    rows begin) keeps the grouped scorer's row groups within requests."""
    del index_k_fp8, index_k_scale
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError("standard-cache DSA scorer requires cache and page_size")
    mxfp4 = index_k_format == "mxfp4"
    if mxfp4:
        _check_mxfp4_scorer_inputs(q, q_scales, weights, index_k_cache, int(page_size))
    else:
        _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
            q,
            q_scales,
            weights,
            index_k_cache,
            int(page_size),
        )
    if kv_workspace_slots.dim() != 1:
        raise ValueError(
            f"kv_workspace_slots must be 1-D, got {tuple(kv_workspace_slots.shape)}"
        )
    if row_starts.shape != (q.shape[0],) or row_ends.shape != (q.shape[0],):
        raise ValueError("row_starts and row_ends must have one element per q row")
    if (
        kv_workspace_slots.dtype != torch.int64
        or row_starts.dtype != torch.int32
        or row_ends.dtype != torch.int32
    ):
        raise TypeError(
            "kv_workspace_slots must be int64 and row_starts/row_ends must be int32"
        )
    if (
        kv_workspace_slots.device != q.device
        or row_starts.device != q.device
        or row_ends.device != q.device
    ):
        raise ValueError("prefill metadata must be on the same device as q")
    if not (
        kv_workspace_slots.is_contiguous()
        and row_starts.is_contiguous()
        and row_ends.is_contiguous()
    ):
        raise ValueError("prefill metadata must be contiguous")
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    workspace_rows = int(kv_workspace_slots.numel())
    if workspace_rows == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    # Row-relative logits stay at least as wide as the wide plan's threshold
    # when the workspace is, so the top-k keeps its plan.
    logits_width = None
    if mxfp4 and candidate_lens_cpu is not None:
        narrow = max(
            int(candidate_lens_cpu.max()), min(workspace_rows, _TOPK_COMPACT_MIN_COLS)
        )
        if 2 * narrow <= workspace_rows:
            logits_width = narrow
    if max_logits_bytes is None:
        max_query_rows = q.shape[0]
    else:
        max_query_rows = max(
            1,
            int(max_logits_bytes) // (max(logits_width or workspace_rows, 1) * 4),
        )
    if workspace_rows >= _TOPK_COMPACT_MIN_COLS:
        device_index = q.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        max_query_rows = min(
            max_query_rows,
            _PREFILL_TOPK_ROWS_PER_CU * _device_compute_units(device_index),
        )

    block_n = _STANDARD_PREFILL_BLOCK_N
    num_warps = _STANDARD_PREFILL_NUM_WARPS
    q_scale_arg = q_scales if q_scales is not None else weights
    cache_span = (
        0
        if index_k_cache.shape[0] == 0
        else (index_k_cache.shape[0] - 1) * index_k_cache.stride(0)
        + index_k_cache.shape[1]
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (
        _PREFILL_ROWS,
        launch_gluon_dsa_prefill_rows_logits_gfx1250,
        prefill_rows_logits_supported,
    )

    grouped = (mxfp4 or _GROUPED_PREFILL_SCORER) and prefill_rows_logits_supported(
        q,
        q_scales,
        weights,
        index_k_cache,
        kv_workspace_slots,
        page_size=int(page_size),
        logits_rows=min(max_query_rows, q.shape[0]),
        logits_width=logits_width,
    )
    if mxfp4 and not grouped:
        raise ValueError(
            "gfx1250 mxfp4 prefill scoring needs every offset within int32"
        )
    if logits_width is not None:
        row_lens = row_ends - row_starts
    dummy_table = row_starts
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        if grouped:
            logits = launch_gluon_dsa_prefill_rows_logits_gfx1250(
                q[start:end],
                q_scales[start:end],
                weights[start:end],
                index_k_cache,
                kv_workspace_slots,
                row_starts[start:end],
                row_ends[start:end],
                page_size=int(page_size),
                softmax_scale=softmax_scale,
                logits_width=logits_width,
                group_rows=(
                    None
                    if request_first_rows is None
                    else _request_group_rows(
                        request_first_rows, start, end, _PREFILL_ROWS, q.device
                    )
                ),
            )
            if logits_width is None:
                _dsa_topk_indices(
                    logits,
                    row_starts[start:end],
                    row_ends[start:end],
                    topk=topk,
                    out=out[start:end],
                    lens_out=lens_out[start:end],
                )
                continue
            _dsa_topk_indices(
                logits,
                None,
                row_lens[start:end],
                topk=topk,
                out=out[start:end],
                lens_out=lens_out[start:end],
            )
            _offset_selected_rows_kernel[(end - start,)](
                out[start:end],
                row_starts[start:end],
                out.stride(0),
                topk=topk,
                num_warps=4,
            )
            continue
        logits = torch.empty(
            (end - start, workspace_rows),
            dtype=torch.float32,
            device=q.device,
        )
        split_cols = _score_split_cols(end - start, workspace_rows, block_n, q.device)
        gluon_dsa_prefill_topk_standard_gfx1250[
            (end - start, triton.cdiv(workspace_rows, split_cols))
        ](
            q[start:end],
            q_scale_arg[start:end],
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.float32),
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            dummy_table,
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q_scale_arg.stride(0),
            q_scale_arg.stride(1),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            float(softmax_scale),
            workspace_rows,
            split_cols,
            PAGE_SIZE=int(page_size),
            PAGE_STRIDE_BYTES=page_stride_bytes,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_N=block_n,
            NUM_WARPS=num_warps,
            Q_IS_FP8=q_is_fp8,
            USE_BUFFER_LOAD=cache_span < 2**31,
            USE_BUFFER_STORE=logits.nbytes < 2**31,
            num_warps=num_warps,
            waves_per_eu=_STANDARD_PREFILL_WAVES_PER_EU,
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
        )
    return out, lens_out
