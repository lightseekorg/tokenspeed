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

"""DSA top-k Gluon kernels for AMD GFX950."""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import cache, lru_cache, partial
from threading import Lock
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    wait_vmem,
    wave_inclusive_sum_i32,
    wave_uniform_i32,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.indexing import (
    _check_packed_fp8_inputs,
    gluon_dsa_decode_topk_fp8_gfx950,
    gluon_dsa_prefill_topk_fp8_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (
    gluon_dsa_decode_topk_bf16_gfx950,
    gluon_dsa_decode_topk_fp8_rows_gfx950,
    gluon_dsa_decode_topk_standard_gfx950,
    gluon_dsa_prefill_topk_bf16_gfx950,
    gluon_dsa_prefill_topk_fp8_rows_gfx950,
    gluon_dsa_prefill_topk_standard_gfx950,
    gluon_kpool_prefill_topk_fp8_gfx950,
    gluon_kpool_prefill_topk_fp8_plan_gfx950,
)

_ONEBLOCK_RADIX_SCHEDULE = (12, 12, 8)
_ONEBLOCK_RADIX_BUCKETS = 1 << max(_ONEBLOCK_RADIX_SCHEDULE)
_ONEBLOCK_DECODE_SHORT_MANUAL_CONFIG = (8192, 8)
_ONEBLOCK_DECODE_LONG_MANUAL_CONFIG = (8192, 4)
_ONEBLOCK_DECODE_SHORT_MANUAL_MAX_COLS = 65536
# Logits crowd a few exponent prefixes, so pass one spreads each bucket over 4 counters.
_ONEBLOCK_DECODE_HIST_COPIES = 4
# 24-bit threshold buckets this small rank in LDS during emit, skipping a third pass.
_ONEBLOCK_DECODE_TIE_CAP = 64
_ONEBLOCK_PREFILL_RADIX_BLOCK_N = 4096
_ONEBLOCK_PREFILL_WIDE_SHORT_BLOCK_N = 8192
_ONEBLOCK_PREFILL_WIDE_LONG_BLOCK_N = 16384
_ONEBLOCK_PREFILL_WIDE_LONG_MIN_COLS = 512 * 1024
_ONEBLOCK_COMPACT_FINAL_BLOCK_N = 4096
# A grid of more rows than CUs shares each CU between two workgroups.
_ONEBLOCK_SHARED_CU_WAVES_PER_EU = 8
_TOPK2048_MIDRANGE_MAX_COLS = 256 * 1024
_ONEBLOCK_RADIX_MAX_COLS = 90000
_PREFILL_ONEBLOCK_RADIX_MIN_COLS = 98304
_PREFILL_ONEBLOCK_RADIX_MAX_COLS = 196608
_PERSISTENT_PREFILL_MIN_COLS = 128 * 1024
_PERSISTENT_PREFILL_FOUR_GROUP_MIN_COLS = 256 * 1024
_PERSISTENT_PREFILL_FILL_RESIDENCY_MIN_COLS = 1536 * 1024
_PERSISTENT_PREFILL_MIN_ROWS = 32
_TOPK2048_MIDRANGE_MAX_ROWS = 32
_PERSISTENT_GROUP_CANDIDATES = (2, 4, 8, 16, 32, 64)
_TUNED_PERSISTENT_TOPK = 2048
# One-block prefill batches this wide read each row once
# (_dsa_sampled_topk_kernel): a threshold sampled from the exact head and
# tail and a 16-key line from each of MID_BLOCKS middle strides passes about
# TARGET keys into a CAP-entry LDS list, so wider top-k keep the one-block
# plans.
_SAMPLED_TOPK_MIN_COLS = 65536
# Sample weights total up to 512 units per key in int32 (_sampled_threshold).
_SAMPLED_TOPK_MAX_COLS = (1 << 31) // 512
_SAMPLED_TOPK_HEAD = 1024
_SAMPLED_TOPK_TAIL = 4096
_SAMPLED_TOPK_MID_BLOCKS = 512
_SAMPLED_TOPK_TARGET = 3072
_SAMPLED_TOPK_CAP = 4096
_SAMPLED_TOPK_BLOCK_N = 8192
# Shorter rows skip the sample: its middle lines need 1024 keys.
_SAMPLED_TOPK_MIN_LEN = _SAMPLED_TOPK_HEAD + _SAMPLED_TOPK_TAIL + 1024
_PERSISTENT_BLOCK_N = 8192
_PERSISTENT_NUM_WARPS = 16
_PERSISTENT_NUM_BUCKETS = gl.constexpr(1 << 11)
_PERSISTENT_NUM_PASSES = gl.constexpr(3)
_PERSISTENT_COUNTER_STRIDE = gl.constexpr(32)
# Top-k workspaces kept per stream and row bucket besides those captured
# graphs replay, which stay (_persistent_topk_workspace).
_PERSISTENT_WORKSPACE_CACHE_MAXSIZE = 16
# Decode batches up to this many rows may split each row over CTAs (histogram + select).
_MULTI_CTA_MAX_ROWS = 32
# A top-2048 (GLM-5.3's, whose MTP verify batches run K+1 rows a request)
# splits up to this many rows. Over 100K-250K keys a row the split is faster
# than one CTA a row from 36 to 72 rows; at 96 it is slower at 100K and
# faster at 250K, from 128 slower. Its per-call scratch takes ~10 bytes a row
# per logits column (~220 MB at 72 rows of 300K columns).
_MULTI_CTA_TOPK2048_MAX_ROWS = 72
# The extra launch (~1.8 us) loses at or below this width; wider logits go multi-CTA.
_MULTI_CTA_ONEBLOCK_MAX_COLS = 16384
# Requests of 8 or more rows take the wide tiles; fewer rows keep the narrow ones.
_MULTI_CTA_WIDE_MIN_ROWS = 8
_MULTI_CTA_BLOCK_N = 2048
_MULTI_CTA_WIDE_BLOCK_N = 4096
# A CTA takes every n-th run of _MULTI_CTA_GRANULE columns of its row.
_MULTI_CTA_GRANULE = 64
_MULTI_CTA_NUM_WARPS = 8
_MULTI_CTA_NUM_BUCKETS = 4096
# 64 run sums, 64 finer bins and the window's starting rank and bin.
# Pad to a cache line between rows.
_MULTI_CTA_HISTOGRAM_TAIL = 160
_MULTI_CTA_ARRIVAL_STRIDE = 32
# The last CTA gathers these slots over these columns; the rest stream from overflow.
_MULTI_CTA_GATHER = 4096
_MULTI_CTA_GATHER_COLS = 65536
# Threshold prefixes shared by at most this many listed keys rank them in LDS.
_MULTI_CTA_TIE_CAP = 64
# The last CTA loads the first listed keys of up to this many tiles in one round trip.
_MULTI_CTA_SPREAD_TILES = 64
# Histogram workgroups per CU over the batch's rows (1 and 4 measured slower).
_MULTI_CTA_HISTOGRAM_CTAS_PER_CU = 2
# From this many rows the split takes one kernel (_dsa_sampled_multi_cta_topk)
# instead of the histogram and select kernels. On fewer rows the two kernels
# are faster: the one kernel's fixed latency (a sampled bound and one CTA's
# selection) outweighs a read of the logits. At this many rows the one kernel
# ties on real GLM-5.3 logits and wins on logits crowded like the decode
# traces'.
_SAMPLED_MULTI_CTA_MIN_ROWS = 12
# A row's CTAs list its keys at or below a bound sampled from it (expected
# about SAMPLE_RANK * SAMPLE_STRIDE / SAMPLE_GRANULE = 4096 keys), and its last
# CTA selects from up to LIST_CAP of them. A bound outside topk..LIST_CAP costs
# that row radix passes over the whole row, so the sample is sized for the
# spread of real rows, whose top keys cluster in position: SAMPLE_GRANULE-key
# runs every SAMPLE_STRIDE keys, the stride doubling (and the rank halving) up
# to SAMPLE_MAX_STRIDE until the runs fit SAMPLE_KEYS registers, and longer
# rows streaming the rest of the sample. On 8992 GLM-5.3 decode rows of
# 186K-910K keys from every indexer layer (natural text and random-word
# prompts), it keeps 2826-5270 keys. Doubling the stride without a cap fails on
# long rows: 4096 keys in 16-key runs kept fewer than topk on 0.4-1.8% of
# 186K-246K-key rows, and 8192 keys in 8-key runs on 5.6% of 524K-910K-key
# rows. A CTA streams BLOCK_N-key tiles, at least MIN_TILES of them, and the
# batch takes CTAS_PER_CU CTAs a CU: two a CU, or 16 waves, or 8192-key tiles
# were no faster from 16 to 64 rows, and fewer CTAs repeat the sampled bound
# less. A CTA lists up to CTA_LIST_CAP keys in LDS and the rest directly.
_SAMPLED_MULTI_CTA_BLOCK_N = 4096
_SAMPLED_MULTI_CTA_MIN_TILES = 2
_SAMPLED_MULTI_CTA_CTAS_PER_CU = 1
_SAMPLED_MULTI_CTA_LIST_CAP = 8192
_SAMPLED_MULTI_CTA_CTA_LIST_CAP = 4096
_SAMPLED_MULTI_CTA_TIE_LIST = 4096
_SAMPLED_MULTI_CTA_SAMPLE_KEYS = 8192
_SAMPLED_MULTI_CTA_SAMPLE_GRANULE = 8
_SAMPLED_MULTI_CTA_SAMPLE_STRIDE = 128
_SAMPLED_MULTI_CTA_SAMPLE_MAX_STRIDE = 256
_SAMPLED_MULTI_CTA_SAMPLE_RANK = 256
# Every CTA reads the batch's row lengths (at most this many rows).
_SAMPLED_MULTI_CTA_ROWS_PAD = 128
_GFX950_XCDS = 8
# The ascending-order pass ranks 2^18 positions per bitmap segment.
_SORT_TOPK_SEGMENT_WORDS = 8192
_SORT_TOPK_NUM_WARPS = 16
# BF16 prefill query rows per program, by head count; 64 KiB LDS fits two per CU.
_BF16_PREFILL_ROWS = {32: 8, 64: 4}
_BF16_PREFILL_BLOCK_N = 64
_BF16_PREFILL_CHUNK_N = 4096
_BF16_PREFILL_NUM_WARPS = 4
_BF16_PREFILL_WAVES_PER_EU = 2
_BF16_PREFILL_NUM_STAGES = 3
_BF16_DECODE_BLOCK_N = 64
# Short chunks keep enough programs in flight for one or a few requests.
_BF16_DECODE_CHUNK_N = 256
_BF16_DECODE_NUM_STAGES = 3
# LLVM's AMDGPU control-flow lowering folds the exec restore of a divergent
# loop that ends a divergent branch into the branch's own restore
# (amdgpu-remove-redundant-endcf). Register allocation may then place spill
# reloads between the two, where exec is zero, so they write no lane. The
# multi-row index-K scorers end each run's branch with the key-tile loop and
# spill there with tokenspeed-triton 3.9.10.post20261216: their loop-invariant
# registers keep stale scores, and the next run's page loads fault. Keep the
# loop's own restore for every scorer on that body.
_MULTI_ROW_SCORES_LLVM_CL_OPTS = "amdgpu-remove-redundant-endcf=false"
_BF16_DECODE_NUM_WARPS = 4
# Standard-cache decode scorer: LDS stages of one 64-key page each, and the
# pages a program's ids buffer holds (longer runs reload it).
_STANDARD_DECODE_NUM_STAGES = 4
_STANDARD_DECODE_RUN_PAGES = 512


class _StandardDecodeShape(NamedTuple):
    warps_m: int
    warps_n: int
    programs_per_cu: int
    waves_per_eu: int


def _standard_decode_shape(rows: int, q_fp8: bool) -> _StandardDecodeShape:
    """Warps over a request's query rows and over a page's 64 keys, programs
    per CU and waves per EU of a standard-cache decode scorer launch with
    ``rows`` (a power of two) query rows a request.

    Up to four rows, two waves take two rows each and two take the two
    32-key halves, two programs per CU; eight BF16 rows are MFMA-bound and
    take eight waves, one program per CU, while E4M3 rows take one row pair
    per wave.
    """
    if rows <= 4:
        return _StandardDecodeShape(min(rows, 2), 2, 2, 2)
    if q_fp8:
        return _StandardDecodeShape(4, 1, 2, 2)
    return _StandardDecodeShape(4, 2, 1, 2)


# FP8-query scorers: small chunks even the last wave; 4 waves/SIMD suit 32 heads only.
_FP8_ROWS_PREFILL_TILES = {32: (128, 2048)}
# mxfp4-query prefill tiles (rows, BLOCK_N, CHUNK_N, stages) by head count, the
# most work per program first: a launch takes the first whose grid gives every
# CU the two programs _BF16_PREFILL_WAVES_PER_EU keeps resident, else the last.
_MXFP4_PREFILL_TILES = {32: ((16, 64, 2048, 4), (16, 64, 1024, 4), (8, 128, 1024, 3))}
# KPool plan prefill scorer (gluon_kpool_prefill_topk_fp8_plan_gfx950): a
# program shares each 64-key tile across 8 query rows (256 BF16 MFMA rows)
# and scans column chunks of up to 1024 staged key rows.
_KPOOL_PLAN_ROWS = 8
_KPOOL_PLAN_BLOCK_N = 64
_KPOOL_PLAN_CHUNK_N = 1024
_KPOOL_PLAN_NUM_STAGES = 3
_KPOOL_PLAN_NUM_WARPS = 4
_KPOOL_PLAN_WAVES_PER_EU = 2
# Launch cost model (_kpool_plan_layout), in 64-key tile scan times, fit to
# MI355X timings: a program's start-up (row metadata and query loads) and a
# chunk's set-up (slot and scale staging, pipeline fill) take fixed times,
# and a CU running two programs at once (waves_per_eu=2) finishes them in 85%
# of their serial time.
_KPOOL_PLAN_PROGRAM_OVERHEAD_TILES = 12
_KPOOL_PLAN_CHUNK_OVERHEAD_TILES = 1
_KPOOL_PLAN_SHARED_CU_PERCENT = 85
_FP8_ROWS_DECODE_NUM_STAGES = 2
# Slots and stages a decode program takes per pass over a balanced run.
_FP8_ROWS_DECODE_RUN_CHUNK_N = 512
_FP8_ROWS_DECODE_RUN_NUM_STAGES = 3
_FP8_ROWS_DECODE_WAVES_PER_EU = 4
_FP8_ROWS_DECODE_PROGRAMS_PER_CU = 16

_persistent_topk_workspace_cache: OrderedDict[
    tuple[str, int, int, int], tuple[torch.Tensor, ...]
] = OrderedDict()
_persistent_topk_graph_workspace_keys: set[tuple[str, int, int, int]] = set()
_persistent_topk_workspace_lock = Lock()
# Allocation scope of the cached top-k workspaces (set_topk_workspace_region).
_topk_workspace_region: Callable[[], AbstractContextManager[object]] = (
    contextlib.nullcontext
)

__all__ = [
    "set_topk_workspace_region",
    "launch_gluon_dsa_decode_topk_bf16_gfx950",
    "launch_gluon_dsa_decode_topk_fp8_gfx950",
    "launch_gluon_dsa_decode_topk_fp8_rows_gfx950",
    "launch_gluon_dsa_decode_topk_standard_gfx950",
    "gluon_dsa_kpool_prefill_logits_gfx950",
    "gluon_dsa_kpool_prefill_plan_logits_gfx950",
    "gluon_dsa_logical_topk_gfx950",
    "gluon_dsa_row_bounded_logical_topk_gfx950",
    "launch_gluon_dsa_prefill_topk_bf16_gfx950",
    "launch_gluon_dsa_prefill_topk_fp8_gfx950",
    "launch_gluon_dsa_prefill_topk_fp8_rows_gfx950",
    "launch_gluon_dsa_prefill_topk_standard_gfx950",
]


@gluon.constexpr_function
def _vector_layout(
    NUM_WARPS: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    return gl.BlockedLayout([LOAD_ELEMS], [64], [NUM_WARPS], [0])


@gluon.jit
def _fp32_to_topk_key(x):
    bits = x.to(gl.uint32, bitcast=True)
    sign = bits & 0x80000000
    return bits ^ gl.where(sign != 0, 0, 0x7FFFFFFF)


@gluon.jit(noinline=True)
def _persistent_histogram_tail(
    row_logits,
    shared_histogram,
    row_start,
    row_len,
    full_tiles,
    pass_index,
    threshold_shift,
    threshold,
    shift,
    bucket_mask,
    BLOCK_N: gl.constexpr,
    value_layout: gl.constexpr,
):
    local_offsets = full_tiles * BLOCK_N + gl.arange(
        0,
        BLOCK_N,
        layout=value_layout,
    )
    local_offsets = gl.max_contiguous(
        gl.multiple_of(local_offsets.to(gl.int32), 4),
        4,
    )
    offsets = row_start + local_offsets
    valid = local_offsets < row_len
    values = gl.amd.cdna4.buffer_load(
        ptr=row_logits,
        offsets=offsets,
        mask=valid,
        other=-float("inf"),
    )
    keys = _fp32_to_topk_key(values)
    if pass_index == 0:
        prefix_match = valid
    else:
        prefix_match = valid & (
            ((keys >> threshold_shift) << threshold_shift) == threshold
        )
    buckets = (keys >> shift) & bucket_mask
    shared_histogram.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        buckets.to(gl.int32),
        axis=0,
        mask=prefix_match,
    )


@gluon.jit(noinline=True)
def _persistent_emit_tail(
    row_logits,
    shared_output_counters,
    shared_greater_offsets,
    shared_equal_offsets,
    row_start,
    row_len,
    full_tiles,
    threshold,
    TOPK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    value_layout: gl.constexpr,
):
    local_offsets = full_tiles * BLOCK_N + gl.arange(
        0,
        BLOCK_N,
        layout=value_layout,
    )
    local_offsets = gl.max_contiguous(
        gl.multiple_of(local_offsets.to(gl.int32), 4),
        4,
    )
    offsets = row_start + local_offsets
    valid = local_offsets < row_len
    values = gl.amd.cdna4.buffer_load(
        ptr=row_logits,
        offsets=offsets,
        mask=valid,
        other=-float("inf"),
    )
    keys = _fp32_to_topk_key(values)
    greater = valid & (keys < threshold)
    equal = valid & (keys == threshold)
    reservation_mask = greater | equal
    reservation_counter = gl.where(greater, 0, 1).to(gl.int32)
    reservation = shared_output_counters.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        reservation_counter,
        axis=0,
        mask=reservation_mask,
    )
    shared_greater_offsets.atomic_scatter_xchg(
        offsets.to(gl.int32),
        reservation,
        axis=0,
        mask=greater & (reservation < TOPK),
    )
    shared_equal_offsets.atomic_scatter_xchg(
        offsets.to(gl.int32),
        reservation,
        axis=0,
        mask=equal & (reservation < TOPK),
    )


@gluon.jit
def _flashinfer_tie_order(positions):
    # Tied keys fill the last places in ascending order of this value.
    # FlashInfer's deterministic top-k gives position p to thread p % 1024 and
    # collects the threads' ties in thread order: by p % 1024, then p.
    return ((positions & 1023) << 21) | (positions >> 10)


@gluon.jit
def _emit_flashinfer_ties(row_logits, candidate_len, threshold, place, need, row_out):
    # Recovery for a row with more keys equal to its threshold key than
    # places that remain: one CTA reads the row in _flashinfer_tie_order until
    # it has `need` tied keys, and emits their positions from row_out[place].
    W: gl.constexpr = gl.num_warps()
    TILE: gl.constexpr = 256 * W
    layout: gl.constexpr = _vector_layout(W, 4)
    # Step s reads position (s % 2**block_bits) * 1024 + (s >> block_bits):
    # position 0 of each 1024-key block, then position 1 of each, and so on.
    # A power-of-two block count keeps divisions out of the kernel.
    block_bits = gl.full([], 0, gl.int32)
    while ((candidate_len - 1) >> block_bits) >= 1024:
        block_bits += 1
    steps_end = 1024 << block_bits
    emitted = gl.full([], 0, gl.int32)
    tile_start = gl.full([], 0, gl.int32)
    while (emitted < need) & (tile_start < steps_end):
        steps = tile_start + gl.arange(0, TILE, layout=layout)
        offsets = ((steps & ((1 << block_bits) - 1)) << 10) | (steps >> block_bits)
        valid = (steps < steps_end) & (offsets < candidate_len)
        keys = _fp32_to_topk_key(
            gl.load(row_logits + offsets, mask=valid, other=-float("inf"))
        )
        tied = valid & (keys == threshold)
        flags = tied.to(gl.int32)
        ranks = gl.cumsum(flags, axis=0) - flags
        gl.store(
            row_out + place + emitted + ranks,
            offsets,
            mask=tied & (emitted + ranks < need),
        )
        emitted += gl.sum(flags, axis=0)
        tile_start += TILE


@gluon.jit
def _persistent_row_metadata(
    row,
    row_starts,
    row_ends,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
):
    if IS_DECODE:
        req = row // q_len_per_req
        q_offset = row - req * q_len_per_req
        row_start = gl.full([], 0, gl.int32)
        row_end = gl.load(row_ends + req).to(gl.int32) - (q_len_per_req - 1) + q_offset
    else:
        req = row
        row_start = gl.load(row_starts + row).to(gl.int32)
        row_end = gl.load(row_ends + row).to(gl.int32)
    row_end = gl.maximum(row_end, row_start)
    return req, row_start, row_end


# Prefill derives groups_per_row from the row count and slices the row
# metadata at any row, so neither specializes: one kernel serves every batch.
@gluon.jit(
    do_not_specialize=(
        "block_table",
        "row_starts",
        "row_ends",
        "lens_out",
        "logits_stride",
        "block_table_cols",
        "groups_per_row",
    ),
)
def _dsa_persistent_radix_topk_kernel(
    logits,
    histograms,
    pass_arrivals,
    pass_done,
    reset_arrivals,
    output_counters,
    block_table,
    row_starts,
    row_ends,
    out,
    lens_out,
    logits_stride,
    out_stride: gl.constexpr,
    block_table_cols,
    page_size: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
    groups_per_row,
    TOPK: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    row = gl.program_id(0)
    group = gl.program_id(1)
    value_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        BLOCK_N // (64 * gl.num_warps()),
    )
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        max(1, TOPK // (64 * gl.num_warps())),
    )
    req, row_start, row_end = _persistent_row_metadata(
        row,
        row_starts,
        row_ends,
        q_len_per_req,
        IS_DECODE,
    )
    row_len = row_end - row_start
    selected_count = gl.minimum(row_len, TOPK)
    if group == 0:
        gl.store(lens_out + row, selected_count)

    if row_len <= TOPK:
        if group == 0:
            output_offsets = gl.arange(0, TOPK, layout=output_layout)
            valid = output_offsets < row_len
            output_values = output_offsets
            if not EMIT_POSITIONS:
                output_values = row_start + output_offsets
            if IS_DECODE and not EMIT_POSITIONS:
                block_idx = output_values // page_size
                physical_page = gl.load(
                    block_table + req * block_table_cols + block_idx,
                    mask=valid & (block_idx < block_table_cols),
                    other=0,
                )
                output_values = physical_page * page_size + output_values % page_size
            gl.store(
                out + row * out_stride + output_offsets,
                gl.where(valid, output_values, -1),
            )
        return

    hist_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        _PERSISTENT_NUM_BUCKETS // (64 * gl.num_warps()),
    )
    group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        (_PERSISTENT_NUM_BUCKETS // 2) // (64 * gl.num_warps()),
    )
    hist_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[_PERSISTENT_NUM_BUCKETS, 1]],
        [_PERSISTENT_NUM_BUCKETS],
        [0],
    )
    histogram_zeros = gl.zeros(
        [_PERSISTENT_NUM_BUCKETS],
        gl.int32,
        layout=hist_layout,
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [_PERSISTENT_NUM_BUCKETS],
        hist_shared_layout,
    )
    compact_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[TOPK, 1]],
        [TOPK],
        [0],
    )
    shared_greater_offsets = gl.allocate_shared_memory(
        gl.int32,
        [TOPK],
        compact_shared_layout,
    )
    shared_equal_offsets = gl.allocate_shared_memory(
        gl.int32,
        [TOPK],
        compact_shared_layout,
    )
    output_counter_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        1,
    )
    output_counter_shared_layout: gl.constexpr = (
        gl.PaddedSharedLayout.with_identity_for(
            [[2, 1]],
            [2],
            [0],
        )
    )
    output_counter_zeros = gl.zeros([2], gl.int32, layout=output_counter_layout)
    shared_output_counters = gl.allocate_shared_memory(
        gl.int32,
        [2],
        output_counter_shared_layout,
    )
    # Initialize local state before this row's radix passes.
    shared_histogram.store(histogram_zeros)
    shared_output_counters.store(output_counter_zeros)

    bucket_offsets = gl.arange(
        0,
        _PERSISTENT_NUM_BUCKETS,
        layout=hist_layout,
    )
    row_logits = logits + row * logits_stride
    full_tiles = row_len // BLOCK_N
    tail_size = row_len - full_tiles * BLOCK_N
    tail_owner = full_tiles % groups_per_row
    threshold = gl.full([], 0, gl.uint32)
    threshold_shift = gl.full([], 32, gl.int32)
    remaining = gl.full([], TOPK, gl.int32)

    # Static passes avoid keeping the scan's lane masks live across the
    # radix loop.
    for pass_index in gl.static_range(_PERSISTENT_NUM_PASSES):
        if pass_index != 0:
            shared_histogram.store(histogram_zeros)

        shift = gl.maximum(21 - pass_index * 11, 0)
        bucket_mask = gl.where(pass_index == 2, 0x3FF, 0x7FF)

        for tile in range(group, full_tiles, groups_per_row):
            offsets = tile * BLOCK_N + gl.arange(
                0,
                BLOCK_N,
                layout=value_layout,
            )
            offsets = gl.max_contiguous(
                gl.multiple_of(offsets.to(gl.int32), 4),
                4,
            )
            offsets = row_start + offsets
            values = gl.amd.cdna4.buffer_load(
                ptr=row_logits,
                offsets=offsets,
            )
            keys = _fp32_to_topk_key(values)
            if pass_index == 0:
                prefix_match = gl.full([BLOCK_N], True, gl.int1, layout=value_layout)
            else:
                prefix_match = (
                    (keys >> threshold_shift) << threshold_shift
                ) == threshold
            buckets = (keys >> shift) & bucket_mask
            shared_histogram.atomic_scatter_add(
                gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
                buckets.to(gl.int32),
                axis=0,
                mask=prefix_match,
            )

        if (tail_size != 0) & (group == tail_owner):
            _persistent_histogram_tail(
                row_logits,
                shared_histogram,
                row_start,
                row_len,
                full_tiles,
                pass_index,
                threshold_shift,
                threshold,
                shift,
                bucket_mask,
                BLOCK_N,
                value_layout,
            )

        local_counts = shared_histogram.load(hist_layout)
        row_histogram = (
            histograms
            + (row * _PERSISTENT_NUM_PASSES + pass_index) * _PERSISTENT_NUM_BUCKETS
        )
        gl.atomic_add(
            row_histogram + bucket_offsets,
            local_counts,
            mask=local_counts != 0,
            sem="relaxed",
            scope="gpu",
        )
        # Every wave added to the row histogram, but one thread arrives for
        # the whole program, and s_barrier does not wait for memory. So each
        # wave first waits until its no-return atomics reach L2 (vmcnt counts
        # them like stores).
        wait_vmem()
        gl.barrier()

        row_pass_arrival = pass_arrivals + row * _PERSISTENT_COUNTER_STRIDE
        old = gl.atomic_add(
            row_pass_arrival,
            1,
            # Match AITER's fence-free gfx950 arrival protocol after the
            # workgroup barrier. Only pass_done publishes GPU-wide completion.
            sem="relaxed",
            scope="gpu",
        )
        generation_last_arrival = (pass_index + 1) * groups_per_row - 1
        if old == generation_last_arrival:
            # pass_done gates each generation; the counter cannot exceed
            # NUM_PASSES * groups_per_row before the final reset.
            gl.atomic_add(
                pass_done + row * _PERSISTENT_COUNTER_STRIDE,
                1,
                sem="release",
                scope="gpu",
            )
            gl.barrier()
        else:
            gl.atomic_poll(
                pass_done + row * _PERSISTENT_COUNTER_STRIDE,
                pass_index + 1,
                sem="acquire",
                scope="gpu",
            )

        total_counts = gl.load(
            row_histogram + bucket_offsets,
            volatile=True,
        )
        count_pairs = total_counts.reshape([_PERSISTENT_NUM_BUCKETS // 2, 2])
        count_low, count_high = gl.split(count_pairs)
        count_low = gl.convert_layout(count_low, group_layout)
        count_high = gl.convert_layout(count_high, group_layout)
        group_counts = count_low + count_high
        cumulative = gl.cumsum(group_counts, 0)
        before_group = cumulative - group_counts
        selected_group = (before_group < remaining) & (cumulative >= remaining)
        bucket_pairs = bucket_offsets.reshape([_PERSISTENT_NUM_BUCKETS // 2, 2])
        bucket_low, bucket_high = gl.split(bucket_pairs)
        bucket_low = gl.convert_layout(bucket_low, group_layout)
        bucket_high = gl.convert_layout(bucket_high, group_layout)
        select_low = before_group + count_low >= remaining
        group_bucket = gl.where(select_low, bucket_low, bucket_high)
        group_selected_before = before_group + gl.where(select_low, 0, count_low)
        # Exactly one pair is selected, and both fields fit in 11 bits.
        packed_selection = group_bucket.to(gl.uint32) | (
            group_selected_before.to(gl.uint32) << 11
        )
        packed_selection = gl.sum(
            gl.where(selected_group, packed_selection, 0),
            axis=0,
        )
        selected_bucket = (packed_selection & 0x7FF).to(gl.int32)
        selected_greater = ((packed_selection >> 11) & 0x7FF).to(gl.int32)
        threshold |= selected_bucket.to(gl.uint32) << shift
        threshold_shift = shift
        remaining -= selected_greater
        if FLASHINFER_TIES and pass_index == _PERSISTENT_NUM_PASSES - 1:
            # The row's keys equal to the full 32-bit threshold.
            tied = gl.sum(
                gl.where(
                    selected_group, gl.where(select_low, count_low, count_high), 0
                ),
                axis=0,
            )
    tie_places = remaining
    if FLASHINFER_TIES:
        # More ties than places: none emit here; the recovery picks them.
        tie_places = gl.where(tied > remaining, 0, remaining)

    for tile in range(group, full_tiles, groups_per_row):
        offsets = tile * BLOCK_N + gl.arange(
            0,
            BLOCK_N,
            layout=value_layout,
        )
        offsets = gl.max_contiguous(
            gl.multiple_of(offsets.to(gl.int32), 4),
            4,
        )
        offsets = row_start + offsets
        values = gl.amd.cdna4.buffer_load(
            ptr=row_logits,
            offsets=offsets,
        )
        keys = _fp32_to_topk_key(values)
        greater = keys < threshold
        equal = keys == threshold
        reservation_mask = greater | equal
        reservation_counter = gl.where(greater, 0, 1).to(gl.int32)
        reservation = shared_output_counters.atomic_scatter_add(
            gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
            reservation_counter,
            axis=0,
            mask=reservation_mask,
        )
        shared_greater_offsets.atomic_scatter_xchg(
            offsets.to(gl.int32),
            reservation,
            axis=0,
            mask=greater & (reservation < TOPK),
        )
        shared_equal_offsets.atomic_scatter_xchg(
            offsets.to(gl.int32),
            reservation,
            axis=0,
            mask=equal & (reservation < TOPK),
        )

    if (tail_size != 0) & (group == tail_owner):
        _persistent_emit_tail(
            row_logits,
            shared_output_counters,
            shared_greater_offsets,
            shared_equal_offsets,
            row_start,
            row_len,
            full_tiles,
            threshold,
            TOPK,
            BLOCK_N,
            value_layout,
        )

    output_counter_offsets = gl.arange(0, 2, layout=output_counter_layout)
    local_output_counts = shared_output_counters.load(output_counter_layout)
    local_greater = gl.sum(
        gl.where(output_counter_offsets == 0, local_output_counts, 0),
        axis=0,
    ).to(gl.int32)
    local_equal = gl.sum(
        gl.where(output_counter_offsets == 1, local_output_counts, 0),
        axis=0,
    ).to(gl.int32)
    greater_start = gl.atomic_add(
        output_counters + (row * 2) * _PERSISTENT_COUNTER_STRIDE,
        local_greater,
        sem="relaxed",
        scope="gpu",
    )
    equal_start = gl.atomic_add(
        output_counters + (row * 2 + 1) * _PERSISTENT_COUNTER_STRIDE,
        local_equal,
        sem="relaxed",
        scope="gpu",
    )
    copy_offsets = gl.arange(0, TOPK, layout=output_layout)
    greater_values = shared_greater_offsets.load(output_layout)
    equal_values = shared_equal_offsets.load(output_layout)
    greater_positions = greater_start + copy_offsets
    equal_positions = equal_start + copy_offsets
    greater_write = (copy_offsets < local_greater) & (greater_positions < TOPK)
    equal_write = (copy_offsets < local_equal) & (equal_positions < tie_places)
    if EMIT_POSITIONS:
        greater_values -= row_start
        equal_values -= row_start
    if IS_DECODE and not EMIT_POSITIONS:
        greater_block_idx = greater_values // page_size
        greater_page = gl.load(
            block_table + req * block_table_cols + greater_block_idx,
            mask=(greater_block_idx >= 0)
            & (greater_block_idx < block_table_cols)
            & greater_write,
            other=0,
        )
        greater_values = greater_page * page_size + greater_values % page_size
        equal_block_idx = equal_values // page_size
        equal_page = gl.load(
            block_table + req * block_table_cols + equal_block_idx,
            mask=(equal_block_idx >= 0)
            & (equal_block_idx < block_table_cols)
            & equal_write,
            other=0,
        )
        equal_values = equal_page * page_size + equal_values % page_size
    gl.store(
        out + row * out_stride + greater_positions,
        greater_values,
        mask=greater_write,
    )
    gl.store(
        out + row * out_stride + (TOPK - 1 - equal_positions),
        equal_values,
        mask=equal_write,
    )

    reset_old = gl.atomic_add(
        reset_arrivals + row * _PERSISTENT_COUNTER_STRIDE,
        1,
        sem="relaxed",
        scope="gpu",
    )
    if reset_old == groups_per_row - 1:
        for reset_pass in gl.static_range(_PERSISTENT_NUM_PASSES):
            gl.store(
                histograms
                + (row * _PERSISTENT_NUM_PASSES + reset_pass) * _PERSISTENT_NUM_BUCKETS
                + bucket_offsets,
                histogram_zeros,
            )
        # This is the only reset of the monotonic pass-arrival counter.
        gl.store(
            pass_arrivals + row * _PERSISTENT_COUNTER_STRIDE,
            0,
        )
        gl.store(
            pass_done + row * _PERSISTENT_COUNTER_STRIDE,
            0,
        )
        gl.store(
            output_counters + (row * 2) * _PERSISTENT_COUNTER_STRIDE,
            0,
        )
        gl.store(
            output_counters + (row * 2 + 1) * _PERSISTENT_COUNTER_STRIDE,
            0,
        )
        gl.store(
            reset_arrivals + row * _PERSISTENT_COUNTER_STRIDE,
            0,
        )
        if FLASHINFER_TIES:
            if tied > remaining:
                _emit_flashinfer_ties(
                    row_logits + row_start,
                    row_len,
                    threshold,
                    TOPK - remaining,
                    remaining,
                    out + row * out_stride,
                )


@gluon.jit(
    do_not_specialize=("block_table_cols",),
    do_not_specialize_on_alignment=(
        "block_table",
        "row_starts",
        "row_ends",
        "lens_out",
    ),
)
def _dsa_trivial_topk_kernel(
    block_table,
    row_starts,
    row_ends,
    out,
    lens_out,
    out_stride: gl.constexpr,
    block_table_cols,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    TOPK_LOAD_ELEMS: gl.constexpr,
):
    row = gl.program_id(0)
    layout: gl.constexpr = _vector_layout(gl.num_warps(), TOPK_LOAD_ELEMS)
    offsets = gl.arange(0, topk, layout=layout)

    if IS_DECODE:
        req = row // q_len_per_req
        q_offset = row - req * q_len_per_req
        candidate_len = gl.load(row_ends + req).to(gl.int32)
        if q_len_per_req != 1:
            candidate_len = candidate_len - (q_len_per_req - 1) + q_offset
        valid = offsets < candidate_len
        if EMIT_POSITIONS:
            indices = offsets.to(gl.int32)
        else:
            block_idx = offsets.to(gl.int32) // page_size
            block_offset = offsets.to(gl.int32) - block_idx * page_size
            page = gl.load(
                block_table + req * block_table_cols + block_idx,
                mask=valid & (block_idx < block_table_cols),
                other=0,
            ).to(gl.int32)
            indices = page * page_size + block_offset
    else:
        row_start = gl.load(row_starts + row).to(gl.int32)
        row_end = gl.load(row_ends + row).to(gl.int32)
        candidate_len = gl.maximum(row_end - row_start, 0)
        valid = offsets < candidate_len
        indices = offsets.to(gl.int32)
        if not EMIT_POSITIONS:
            indices += row_start

    gl.store(out + row * out_stride + offsets, gl.where(valid, indices, -1))
    gl.store(lens_out + row, gl.minimum(candidate_len, topk).to(gl.int32))


@gluon.jit
def _multi_cta_decode_row(row, row_ends, q_len_per_req: gl.constexpr):
    req = row // q_len_per_req
    candidate_len = gl.load(row_ends + req).to(gl.int32)
    if q_len_per_req != 1:
        candidate_len = (
            candidate_len - (q_len_per_req - 1) + (row - req * q_len_per_req)
        )
    return req, gl.maximum(candidate_len, 0)


@gluon.jit
def _load_multi_cta_tile(
    row_logits,
    tile,
    tiles,
    candidate_len,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRANULE: gl.constexpr,
):
    # Interleave GRANULE-column runs over tiles so crowded keys spread over every CTA.
    gl.static_assert(BLOCK_N % GRANULE == 0, "a tile holds whole granules")
    local = gl.arange(0, BLOCK_N, layout=value_layout)
    offsets = (local // GRANULE) * (tiles * GRANULE) + tile * GRANULE + local % GRANULE
    offsets = gl.max_contiguous(gl.multiple_of(offsets.to(gl.int32), 4), 4)
    # Rows hold whole pages, so rounding up to a 4-vector stays in the row.
    vector_end = gl.cdiv(candidate_len, 4) * 4
    values = gl.amd.cdna4.buffer_load(
        ptr=row_logits,
        offsets=offsets,
        mask=gl.max_constancy(offsets < vector_end, 4),
        other=-float("inf"),
    )
    return offsets, _fp32_to_topk_key(values), offsets < candidate_len


@gluon.jit
def _multi_cta_tiles(
    candidate_len,
    tile_capacity,
    BLOCK_N: gl.constexpr,
    GRANULE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
):
    # Interleave over the tiles the row fills (at least a group), not the
    # logits width (``tile_capacity`` tiles).
    tiles = gl.minimum(
        gl.maximum(gl.cdiv(candidate_len, BLOCK_N), TILE_GROUP), tile_capacity
    )
    return tiles, gl.minimum(gl.cdiv(candidate_len, GRANULE), tiles)


@gluon.jit
def _physical_slots(block_table, req, block_table_cols, logical, mask, page_size):
    # Buffer ops mask by offset; masked global ops branch and wait on earlier accesses.
    block_idx = logical // page_size
    page = gl.amd.cdna4.buffer_load(
        ptr=block_table + req.to(gl.int64) * block_table_cols,
        offsets=block_idx,
        mask=mask & (block_idx < block_table_cols),
        other=0,
    ).to(gl.int32)
    return page * page_size + (logical - block_idx * page_size)


@gluon.jit
def _selected_index(
    block_table,
    req,
    block_table_cols,
    logical,
    mask,
    page_size,
    EMIT_POSITIONS: gl.constexpr,
):
    # A decode top-k emits global slots, or the row's positions for a later
    # ascending sort to map.
    if EMIT_POSITIONS:
        index = logical
    else:
        index = _physical_slots(
            block_table, req, block_table_cols, logical, mask, page_size
        )
    return index


@gluon.constexpr_function
def _wave_bins_layout(num_warps, bins_per_lane):
    # Lane i holds bins [i * bins_per_lane, ...); every wave holds a full copy.
    return gl.BlockedLayout([1, bins_per_lane], [64, 1], [num_warps, 1], [1, 0])


@gluon.jit
def _select_bins_in_wave(counts, remaining):
    # Finds the remaining-th key's bin, keys below and in it; each wave on its own copy.
    V: gl.constexpr = counts.shape[1]
    layout: gl.constexpr = counts.type.layout
    lane_total = gl.sum(counts, axis=1)
    lane_below = wave_inclusive_sum_i32(lane_total) - lane_total
    inclusive = gl.expand_dims(lane_below, 1) + gl.cumsum(counts, 1)
    below = inclusive - counts
    selected = (below < remaining) & (inclusive >= remaining)
    bins = gl.expand_dims(
        gl.arange(0, 64, layout=gl.SliceLayout(1, layout)) * V, 1
    ) + gl.expand_dims(gl.arange(0, V, layout=gl.SliceLayout(0, layout)), 0)
    return (
        gl.sum(gl.sum(gl.where(selected, bins, 0), axis=1), axis=0),
        gl.sum(gl.sum(gl.where(selected, below, 0), axis=1), axis=0),
        gl.sum(gl.sum(gl.where(selected, counts, 0), axis=1), axis=0),
    )


@gluon.jit
def _load_wave_bins(shared_bins, V: gl.constexpr):
    # Every wave loads all 64 * V bins, lane i holding [i * V, (i + 1) * V).
    W: gl.constexpr = gl.num_warps()
    bins = shared_bins.load(gl.BlockedLayout([V], [64], [W], [0]))
    return gl.convert_layout(bins.reshape([64, V]), _wave_bins_layout(W, V))


@gluon.jit
def _select_shared_digit(shared_histogram, remaining, NUM_BUCKETS: gl.constexpr):
    # Threshold bin, keys below and in it: the 64-bin run from run sums, then the bin.
    gl.static_assert(NUM_BUCKETS == 4096, "64 runs of 64 bins")
    W: gl.constexpr = gl.num_warps()
    sum_layout: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [W, 1], [1, 0])
    run_layout: gl.constexpr = _wave_bins_layout(W, 1)
    counts = shared_histogram.slice(0, NUM_BUCKETS).load(
        gl.BlockedLayout([16], [64], [W], [0])
    )
    run_sums = gl.sum(gl.convert_layout(counts.reshape([64, 64]), sum_layout), axis=1)
    run, run_greater, _ = _select_bins_in_wave(
        gl.expand_dims(gl.convert_layout(run_sums, gl.SliceLayout(1, run_layout)), 1),
        remaining,
    )
    runs = gl.arange(0, 64, layout=gl.SliceLayout(1, run_layout))
    digit, digit_greater, digit_count = _select_bins_in_wave(
        gl.expand_dims(shared_histogram.gather(run * 64 + runs, axis=0), 1),
        remaining - run_greater,
    )
    return run * 64 + digit, run_greater + digit_greater, digit_count


@gluon.jit
def _block_exclusive_ranks(x, V: gl.constexpr):
    # x in BlockedLayout([V], [64], [W], [0]); ranks go (wave, lane, repeat, vector).
    W: gl.constexpr = gl.num_warps()
    R: gl.constexpr = x.shape[0] // (W * 64 * V)
    L4: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, V], [1, 1, 64, 1], [1, W, 1, 1], [3, 2, 1, 0]
    )
    L3: gl.constexpr = gl.BlockedLayout([1, 1, R * V], [1, 64, 1], [W, 1, 1], [2, 1, 0])
    LWW: gl.constexpr = gl.BlockedLayout([1, W], [1, 64], [W, 1], [1, 0])
    x4 = gl.convert_layout(x.reshape([R, W, 64, V]), L4)
    x3 = gl.convert_layout(gl.permute(x4, [1, 2, 0, 3]).reshape([W, 64, R * V]), L3)
    thread_total = gl.sum(x3, axis=2)
    lane_inclusive = wave_inclusive_sum_i32(thread_total)
    wave_total = gl.max(lane_inclusive, axis=1)
    totals = gl.convert_layout(wave_total, gl.SliceLayout(0, LWW))
    waves = gl.arange(0, W, layout=gl.SliceLayout(1, LWW))
    lower = gl.arange(0, W, layout=gl.SliceLayout(0, LWW))
    wave_below = gl.sum(
        gl.where(lower[None, :] < waves[:, None], totals[None, :], 0), axis=1
    )
    wave_below = gl.convert_layout(wave_below, wave_total.type.layout)
    thread_below = gl.expand_dims(wave_below, 1) + lane_inclusive - thread_total
    ranks3 = gl.expand_dims(thread_below, 2) + gl.cumsum(x3, 2) - x3
    ranks4 = gl.permute(ranks3.reshape([W, 64, R, V]), [2, 0, 1, 3])
    return (
        gl.convert_layout(ranks4.reshape([x.shape[0]]), x.type.layout),
        gl.sum(totals, axis=0),
    )


@gluon.jit
def _add_histogram_to_global(
    row_histogram, shared_histogram, NUM_BUCKETS: gl.constexpr
):
    # Adds bins, then run sums; lanes take adjacent bins (atomics serialize per line).
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    counts = shared_histogram.load(lane_layout)
    gl.atomic_add(
        row_histogram + gl.arange(0, NUM_BUCKETS, layout=lane_layout),
        counts,
        mask=counts != 0,
        sem="relaxed",
        scope="gpu",
    )
    run_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
    )
    run_sums = gl.sum(
        gl.convert_layout(counts.reshape([NUM_BUCKETS // 64, 64]), run_layout), axis=1
    )
    gl.atomic_add(
        row_histogram
        + NUM_BUCKETS
        + gl.arange(0, NUM_BUCKETS // 64, layout=gl.SliceLayout(1, run_layout)),
        run_sums,
        mask=run_sums != 0,
        sem="relaxed",
        scope="gpu",
    )


@gluon.constexpr_function
def _flat_shared_layout(size):
    return gl.PaddedSharedLayout.with_identity_for([[size, 1]], [size], [0])


def _multi_cta_scan_metadata(grid, kernel, args):
    # One pass over the scores at the row capacity. Runtime visible
    # lengths live on the GPU.
    return {"name": kernel.name, "bytes": args["logits"].nbytes}


@gluon.jit
def _fine_window_start(logits, candidate_len):
    # Sample the middle four keys in each of 64 evenly sized intervals.
    # Starting at position zero can bias the estimate towards attention sinks.
    # At 540K, top 2048 is about one key in 264. Centering on the best
    # sample changes the histogram resolution. All keys still count.
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [gl.num_warps()], [0])
    ar = gl.arange(0, 256, layout=layout)
    offset = (
        (ar // 4) * ((candidate_len // 256) * 4) + ar % 4 + (candidate_len // 512) * 4
    )
    value = gl.amd.cdna4.buffer_load(
        ptr=logits, offsets=gl.max_contiguous(gl.multiple_of(offset, 4), 4)
    )
    return gl.maximum(
        (gl.min(_fp32_to_topk_key(value), axis=0) >> 20).to(gl.int32) - 4, 0
    )


@gluon.jit(
    launch_metadata=_multi_cta_scan_metadata,
    do_not_specialize=("logits_stride", "tile_capacity"),
)
def _dsa_multi_cta_histogram_kernel(
    logits,
    row_ends,
    histograms,
    logits_stride,
    tile_capacity,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    NUM_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRANULE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    REFINE: gl.constexpr,
    HISTOGRAM_STRIDE: gl.constexpr,
):
    # Radix level 1: each CTA counts its tiles' prefixes into the row
    # histogram; a row with more tiles than CTAs gives each CTA several.
    row = gl.program_id(0)
    cta = gl.program_id(1)
    req, candidate_len = _multi_cta_decode_row(row, row_ends, q_len_per_req)
    tiles, num_tiles = _multi_cta_tiles(
        candidate_len, tile_capacity, BLOCK_N, GRANULE, TILE_GROUP
    )
    if (candidate_len <= topk) | (cta >= num_tiles):
        return
    if REFINE:
        first_bin = _fine_window_start(
            logits + gl.multiple_of(row * logits_stride, 4), candidate_len
        )
    value_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), BLOCK_N // (64 * gl.num_warps())
    )
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), NUM_BUCKETS // (64 * gl.num_warps())
    )
    bins: gl.constexpr = 2 * NUM_BUCKETS if REFINE else NUM_BUCKETS
    shared_histogram = gl.allocate_shared_memory(
        gl.int32, [bins], _flat_shared_layout(bins)
    )
    coarse_histogram = shared_histogram.slice(0, NUM_BUCKETS)
    coarse_histogram.store(gl.zeros([NUM_BUCKETS], gl.int32, layout=histogram_layout))
    if REFINE:
        fine_layout: gl.constexpr = _vector_layout(gl.num_warps(), 1)
        fine_histogram = shared_histogram.slice(NUM_BUCKETS, 64)
        fine_histogram.store(gl.zeros([64], gl.int32, layout=fine_layout))
        gl.barrier()
    for tile in range(cta, num_tiles, gl.num_programs(1)):
        offsets, keys, valid = _load_multi_cta_tile(
            logits + gl.multiple_of(row * logits_stride, 4),
            tile,
            tiles,
            candidate_len,
            value_layout,
            BLOCK_N,
            GRANULE,
        )
        offset = (keys >> 20).to(gl.int32)
        if REFINE:
            # Eight consecutive 12-bit bins each split into eight. The
            # unsigned difference wraps for keys below the window.
            fine = (keys >> 17) - (first_bin.to(gl.uint32) << 3)
            offset = gl.where(fine < 64, NUM_BUCKETS + fine.to(gl.int32), offset)
        shared_histogram.atomic_scatter_add(
            gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
            offset,
            axis=0,
            mask=valid,
        )
    row_histogram = histograms + row * HISTOGRAM_STRIDE
    if REFINE:
        gl.barrier()
        window = row_histogram + NUM_BUCKETS + 64
        fine_counts = fine_histogram.load(fine_layout)
        gl.atomic_add(
            window + gl.arange(0, 64, layout=fine_layout),
            fine_counts,
            mask=fine_counts != 0,
            sem="relaxed",
            scope="gpu",
        )
        counts = coarse_histogram.load(histogram_layout)
        indices = gl.arange(0, NUM_BUCKETS, layout=histogram_layout)
        before = gl.sum(gl.where(indices < first_bin, counts, 0), axis=0)
        gl.atomic_add(window + 64, before, sem="relaxed", scope="gpu")
        if cta == 0:
            gl.store(window + 65, first_bin)
    _add_histogram_to_global(row_histogram, coarse_histogram, NUM_BUCKETS)


@gluon.jit
def _count_multi_cta_digits(
    shared_histogram,
    keys,
    listed,
    prefix,
    PREFIX_SHIFT: gl.constexpr,
    DIGIT_SHIFT: gl.constexpr,
    DIGIT_MASK: gl.constexpr,
    SPILL: gl.constexpr,
):
    # Unmatched lanes hit distinct spill bins, so the LDS atomics need no branches.
    spill = SPILL + gl.arange(0, keys.shape[0], layout=keys.type.layout) % SPILL
    shared_histogram.atomic_scatter_add(
        gl.full(keys.shape, 1, gl.int32, layout=keys.type.layout),
        gl.where(
            listed & ((keys >> PREFIX_SHIFT) == prefix),
            ((keys >> DIGIT_SHIFT) & DIGIT_MASK).to(gl.int32),
            spill,
        ),
        axis=0,
    )


@gluon.jit
def _emit_multi_cta_listed(
    keys,
    slots,
    listed,
    threshold,
    below_start,
    equal_start,
    equal_needed,
    shared_tie_keys,
    shared_tie_slots,
    row_out,
    SHIFT: gl.constexpr,
    TIES: gl.constexpr,
):
    # Below-threshold keys emit at below_start; ties buffer or fill up to equal_needed.
    compared = keys >> SHIFT
    below = listed & (compared < threshold)
    equal = listed & (compared == threshold)
    ranks, totals = _block_exclusive_ranks(
        below.to(gl.int32) | (equal.to(gl.int32) << 16), 4
    )
    below_ranks = ranks & 0xFFFF
    equal_ranks = equal_start + (ranks >> 16)
    if TIES:
        gl.amd.cdna4.buffer_store(slots, row_out, below_start + below_ranks, mask=below)
        # Lanes holding no tie store to the spare slot past the ties.
        spare: gl.constexpr = shared_tie_keys.shape[0] // 2
        tie_slots = gl.where(equal, equal_ranks, spare)
        shared_tie_keys.scatter(keys, tie_slots, axis=0)
        shared_tie_slots.scatter(slots, tie_slots, axis=0)
    else:
        gl.amd.cdna4.buffer_store(
            slots,
            row_out,
            gl.where(below, below_start + below_ranks, equal_ranks),
            mask=below | (equal & (equal_ranks < equal_needed)),
        )
    return totals & 0xFFFF, totals >> 16


@gluon.jit
def _visit_multi_cta_listed(
    keys,
    slots,
    listed,
    shared_histogram,
    shared_tie_keys,
    shared_tie_slots,
    prefix,
    below_start,
    equal_start,
    equal_needed,
    row_out,
    PHASE: gl.constexpr,
    NUM_BUCKETS: gl.constexpr,
):
    # PHASE 0/1 count digits 2/3; 2 emits on the 32-bit prefix, 3 on 24-bit with ties.
    if PHASE == 0:
        _count_multi_cta_digits(
            shared_histogram, keys, listed, prefix, 20, 8, 0xFFF, NUM_BUCKETS
        )
        below_count = gl.full([], 0, gl.int32)
        equal_count = gl.full([], 0, gl.int32)
    elif PHASE == 1:
        _count_multi_cta_digits(
            shared_histogram, keys, listed, prefix, 8, 0, 0xFF, NUM_BUCKETS
        )
        below_count = gl.full([], 0, gl.int32)
        equal_count = gl.full([], 0, gl.int32)
    else:
        below_count, equal_count = _emit_multi_cta_listed(
            keys,
            slots,
            listed,
            prefix,
            below_start,
            equal_start,
            equal_needed,
            shared_tie_keys,
            shared_tie_slots,
            row_out,
            8 if PHASE == 3 else 0,
            PHASE == 3,
        )
    return below_count, equal_count


@gluon.jit
def _load_listed_group(
    row_counts,
    row_keys,
    row_slots,
    group_start,
    num_tiles,
    gather_layout: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    SLOTS: gl.constexpr = True,
):
    # Each tile pads to CHUNK slots; adjacent 4-key lane vectors read whole cache lines.
    flat = gl.arange(0, TILE_GROUP * CHUNK, layout=gather_layout)
    tiles = group_start + flat // CHUNK
    positions = flat % CHUNK
    in_row = gl.max_constancy(tiles < num_tiles, 4)
    counts = gl.amd.cdna4.buffer_load(
        ptr=row_counts, offsets=tiles, mask=in_row, other=0, cache=".cv"
    )
    offsets = gl.max_contiguous(gl.multiple_of(tiles * CHUNK + positions, 4), 4)
    keys = gl.amd.cdna4.buffer_load(
        ptr=row_keys, offsets=offsets, mask=in_row, other=0, cache=".cv"
    )
    slots = keys
    if SLOTS:
        slots = gl.amd.cdna4.buffer_load(
            ptr=row_slots, offsets=offsets, mask=in_row, other=0, cache=".cv"
        )
    return keys.to(gl.uint32, bitcast=True), slots, positions < counts


@gluon.jit
def _compact_listed_ends(row_counts, num_tiles, shared_ends, TILES_LOG2: gl.constexpr):
    # Tile t's listed keys take compact slots [ends[t - 1], ends[t]); returns their
    # total and the most any tile listed.
    TILES: gl.constexpr = 1 << TILES_LOG2
    W: gl.constexpr = gl.num_warps()
    tiles = gl.arange(0, TILES, layout=_vector_layout(W, TILES // (64 * W)))
    counts = gl.amd.cdna4.buffer_load(
        ptr=row_counts, offsets=tiles, mask=tiles < num_tiles, other=0, cache=".cv"
    )
    starts, total = _block_exclusive_ranks(counts, TILES // (64 * W))
    shared_ends.store(starts + counts)
    gl.barrier()
    return total, gl.max(counts, axis=0)


@gluon.jit
def _load_spread_listed(
    row_counts,
    row_keys,
    row_slots,
    num_tiles,
    gather_layout: gl.constexpr,
    CHUNK: gl.constexpr,
    SIZE: gl.constexpr,
    SPREAD_TILES: gl.constexpr,
):
    # The first SIZE // SPREAD_TILES listed keys of each tile, with their tile and rank;
    # no load waits on the tile counts.
    RANKS: gl.constexpr = SIZE // SPREAD_TILES
    flat = gl.arange(0, SIZE, layout=gather_layout)
    tiles = flat // RANKS
    ranks = flat % RANKS
    in_row = gl.max_constancy(tiles < num_tiles, 4)
    counts = gl.amd.cdna4.buffer_load(
        ptr=row_counts, offsets=tiles, mask=in_row, other=0, cache=".cv"
    )
    offsets = gl.max_contiguous(gl.multiple_of(tiles * CHUNK + ranks, 4), 4)
    keys = gl.amd.cdna4.buffer_load(
        ptr=row_keys, offsets=offsets, mask=in_row, other=0, cache=".cv"
    )
    slots = gl.amd.cdna4.buffer_load(
        ptr=row_slots, offsets=offsets, mask=in_row, other=0, cache=".cv"
    )
    return keys, slots, tiles, ranks, ranks < counts


@gluon.jit
def _compact_spread_listed(
    keys,
    slots,
    tiles,
    ranks,
    spread,
    shared_ends,
    shared_scratch,
    tile_total,
    gather_layout: gl.constexpr,
    SIZE: gl.constexpr,
):
    # Moves spread-loaded keys to their compact slots (tile order) through LDS.
    starts = gl.where(
        tiles > 0, shared_ends.gather(gl.maximum(tiles - 1, 0), axis=0), 0
    )
    compact = starts + ranks
    shared_keys = shared_scratch.slice(0, SIZE)
    shared_slots = shared_scratch.slice(SIZE, SIZE)
    # Other lanes write the last slot: it holds a key only when every slot does.
    compact = gl.where(spread, compact, SIZE - 1)
    shared_keys.scatter(keys.to(gl.int32, bitcast=True), compact, axis=0)
    shared_slots.scatter(slots, compact, axis=0)
    gl.barrier()
    gathered_keys = shared_keys.load(gather_layout).to(gl.uint32, bitcast=True)
    gathered_slots = shared_slots.load(gather_layout)
    gl.barrier()
    return (
        gathered_keys,
        gathered_slots,
        gl.arange(0, SIZE, layout=gather_layout) < tile_total,
    )


@gluon.jit
def _load_compact_listed(
    tile_total,
    overflow_count,
    row_keys,
    row_slots,
    row_overflow_keys,
    row_overflow_slots,
    shared_ends,
    gather_layout: gl.constexpr,
    TILES_LOG2: gl.constexpr,
    CHUNK: gl.constexpr,
    SIZE: gl.constexpr,
):
    # Tile-listed keys in tile order, then the overflow, packed into SIZE register slots.
    TILES: gl.constexpr = 1 << TILES_LOG2
    flat = gl.arange(0, SIZE, layout=gather_layout)
    # A slot's tile is the number of tiles ending at or before it.
    tile = gl.zeros_like(flat)
    for level in gl.static_range(TILES_LOG2):
        probe = tile + (TILES >> (level + 1))
        tile = gl.where(shared_ends.gather(probe - 1, axis=0) <= flat, probe, tile)
    tile_start = gl.where(
        tile > 0, shared_ends.gather(gl.maximum(tile - 1, 0), axis=0), 0
    )
    tile_offsets = tile * CHUNK + flat - tile_start
    in_tiles = flat < tile_total
    overflow_offsets = flat - tile_total
    in_overflow = (flat >= tile_total) & (overflow_offsets < overflow_count)
    keys = gl.where(
        in_tiles,
        gl.amd.cdna4.buffer_load(
            ptr=row_keys, offsets=tile_offsets, mask=in_tiles, other=0, cache=".cv"
        ),
        gl.amd.cdna4.buffer_load(
            ptr=row_overflow_keys,
            offsets=overflow_offsets,
            mask=in_overflow,
            other=0,
            cache=".cv",
        ),
    ).to(gl.uint32, bitcast=True)
    slots = gl.where(
        in_tiles,
        gl.amd.cdna4.buffer_load(
            ptr=row_slots, offsets=tile_offsets, mask=in_tiles, other=0, cache=".cv"
        ),
        gl.amd.cdna4.buffer_load(
            ptr=row_overflow_slots,
            offsets=overflow_offsets,
            mask=in_overflow,
            other=0,
            cache=".cv",
        ),
    )
    return keys, slots, in_tiles | in_overflow


@gluon.jit
def _load_listed_overflow(
    row_overflow_keys,
    row_overflow_slots,
    start,
    overflow_count,
    gather_layout: gl.constexpr,
    SIZE: gl.constexpr,
    SLOTS: gl.constexpr,
):
    offsets = gl.max_contiguous(
        gl.multiple_of(start + gl.arange(0, SIZE, layout=gather_layout), 4), 4
    )
    listed = offsets < overflow_count
    keys = gl.amd.cdna4.buffer_load(
        ptr=row_overflow_keys, offsets=offsets, mask=listed, other=0, cache=".cv"
    )
    slots = keys
    if SLOTS:
        slots = gl.amd.cdna4.buffer_load(
            ptr=row_overflow_slots, offsets=offsets, mask=listed, other=0, cache=".cv"
        )
    return keys.to(gl.uint32, bitcast=True), slots, listed


@gluon.jit
def _load_spilled_listed(
    source,
    extra_groups,
    row_counts,
    row_keys,
    row_slots,
    row_overflow_keys,
    row_overflow_slots,
    num_tiles,
    overflow_count,
    gather_layout: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    SLOTS: gl.constexpr,
):
    # Source i: tile group i + 1 below extra_groups, then overflow chunks, then nothing.
    if source < extra_groups:
        keys, slots, listed = _load_listed_group(
            row_counts,
            row_keys,
            row_slots,
            (source + 1) * TILE_GROUP,
            num_tiles,
            gather_layout,
            TILE_GROUP,
            CHUNK,
            SLOTS,
        )
    else:
        keys, slots, listed = _load_listed_overflow(
            row_overflow_keys,
            row_overflow_slots,
            (source - extra_groups) * (TILE_GROUP * CHUNK),
            overflow_count,
            gather_layout,
            TILE_GROUP * CHUNK,
            SLOTS,
        )
    return keys, slots, listed


@gluon.jit
def _visit_spilled_listed(
    row_counts,
    row_keys,
    row_slots,
    row_overflow_keys,
    row_overflow_slots,
    num_tiles,
    overflow_count,
    shared_histogram,
    shared_tie_keys,
    shared_tie_slots,
    prefix,
    below_start,
    equal_start,
    equal_needed,
    row_out,
    gather_layout: gl.constexpr,
    PHASE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    NUM_BUCKETS: gl.constexpr,
):
    # Later groups then overflow, each source loading while the previous one is visited.
    extra_groups = gl.cdiv(num_tiles, TILE_GROUP) - 1
    sources = extra_groups + gl.cdiv(overflow_count, TILE_GROUP * CHUNK)
    below_start += gl.full([], 0, gl.int32)
    equal_start += gl.full([], 0, gl.int32)
    if sources > 0:
        keys, slots, listed = _load_spilled_listed(
            0,
            extra_groups,
            row_counts,
            row_keys,
            row_slots,
            row_overflow_keys,
            row_overflow_slots,
            num_tiles,
            overflow_count,
            gather_layout,
            TILE_GROUP,
            CHUNK,
            PHASE >= 2,
        )
        for source in range(sources):
            next_keys, next_slots, next_listed = _load_spilled_listed(
                source + 1,
                extra_groups,
                row_counts,
                row_keys,
                row_slots,
                row_overflow_keys,
                row_overflow_slots,
                num_tiles,
                overflow_count,
                gather_layout,
                TILE_GROUP,
                CHUNK,
                PHASE >= 2,
            )
            below_count, equal_count = _visit_multi_cta_listed(
                keys,
                slots,
                listed,
                shared_histogram,
                shared_tie_keys,
                shared_tie_slots,
                prefix,
                below_start,
                equal_start,
                equal_needed,
                row_out,
                PHASE,
                NUM_BUCKETS,
            )
            below_start += below_count
            equal_start += equal_count
            keys = next_keys
            slots = next_slots
            listed = next_listed


@gluon.jit
def _select_tile_digits(row_digits, num_tiles, remaining, NUM_BUCKETS: gl.constexpr):
    # The remaining-th listed key's next digit from each tile's histogram + run sums:
    # the run from the summed run sums, then the digit from the summed run.
    W: gl.constexpr = gl.num_warps()
    tile_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [W, 1], [1, 0])
    run_layout: gl.constexpr = _wave_bins_layout(W, 1)
    tiles = gl.arange(0, 64, layout=gl.SliceLayout(1, tile_layout))
    lanes = gl.arange(0, 64, layout=gl.SliceLayout(0, tile_layout))
    run_sums = gl.zeros([64], gl.int32, layout=gl.SliceLayout(0, tile_layout))
    for first in range(0, num_tiles, 64):
        rows = first + tiles
        run_sums += gl.sum(
            gl.load(
                row_digits
                + (rows * (NUM_BUCKETS + 64) + NUM_BUCKETS)[:, None]
                + lanes[None, :],
                mask=(rows < num_tiles)[:, None],
                other=0,
                cache_modifier=".cv",
            ).to(gl.int32),
            axis=0,
        )
    run, run_greater, _ = _select_bins_in_wave(
        gl.expand_dims(gl.convert_layout(run_sums, gl.SliceLayout(1, run_layout)), 1),
        remaining,
    )
    digit_sums = gl.zeros([64], gl.int32, layout=gl.SliceLayout(0, tile_layout))
    for first in range(0, num_tiles, 64):
        rows = first + tiles
        digit_sums += gl.sum(
            gl.load(
                row_digits
                + (rows * (NUM_BUCKETS + 64) + run * 64)[:, None]
                + lanes[None, :],
                mask=(rows < num_tiles)[:, None],
                other=0,
                cache_modifier=".cv",
            ).to(gl.int32),
            axis=0,
        )
    digit, digit_greater, digit_count = _select_bins_in_wave(
        gl.expand_dims(gl.convert_layout(digit_sums, gl.SliceLayout(1, run_layout)), 1),
        remaining - run_greater,
    )
    return run * 64 + digit, run_greater + digit_greater, digit_count


@gluon.jit
def _rank_multi_cta_ties(
    shared_tie_keys,
    shared_tie_slots,
    tie_count,
    out_start,
    needed,
    row_out,
    TIE_CAP: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
):
    # Rank tied keys by key, then buffer position (or _flashinfer_tie_order of
    # their slots, which are positions), and emit the `needed` lowest.
    W: gl.constexpr = gl.num_warps()
    gl.static_assert(TIE_CAP == 64, "the tie ranking layout covers 64 keys")
    tie_layout: gl.constexpr = gl.BlockedLayout(
        [1, triton.cdiv(64, 4 * (W // 4))], [16, 4], [4, W // 4], [1, 0]
    )
    own = gl.arange(0, TIE_CAP, layout=gl.SliceLayout(1, tie_layout))
    other = gl.arange(0, TIE_CAP, layout=gl.SliceLayout(0, tie_layout))
    own_keys = shared_tie_keys.load(gl.SliceLayout(1, tie_layout))
    other_keys = shared_tie_keys.load(gl.SliceLayout(0, tie_layout))
    own_order = own
    other_order = other
    if FLASHINFER_TIES:
        own_order = _flashinfer_tie_order(
            shared_tie_slots.load(gl.SliceLayout(1, tie_layout))
        )
        other_order = _flashinfer_tie_order(
            shared_tie_slots.load(gl.SliceLayout(0, tie_layout))
        )
    ranked_before = (other[None, :] < tie_count) & (
        (other_keys[None, :] < own_keys[:, None])
        | (
            (other_keys[None, :] == own_keys[:, None])
            & (other_order[None, :] < own_order[:, None])
        )
    )
    rank = gl.sum(ranked_before.to(gl.int32), axis=1)
    gl.amd.cdna4.buffer_store(
        shared_tie_slots.load(gl.SliceLayout(1, tie_layout)),
        row_out,
        out_start + rank,
        mask=(own < tie_count) & (rank < needed),
    )


@gluon.jit
def _select_decode_bucket(
    row_histogram,
    runs,
    topk: gl.constexpr,
    NUM_BUCKETS: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    REFINE: gl.constexpr,
):
    """First digit, number of better keys, digit count and residual width."""
    if REFINE:
        window = row_histogram + NUM_BUCKETS + 64
        first_bin = gl.load(window + 65)
        before = gl.load(window + 64)
        counts = gl.load(window + runs)
        total = gl.sum(gl.sum(counts, axis=1), axis=0)
        if (before < topk) & (before + total >= topk):
            fine, greater, count = _select_bins_in_wave(counts, topk - before)
            # One list held in registers. The tile chunks double as
            # order codes, so at least one full group must fit the row.
            if (count <= NUM_BUCKETS) & (gl.num_programs(1) >= TILE_GROUP):
                return (
                    (first_bin << 3) + fine,
                    before + greater,
                    count,
                    gl.full([], 17, gl.int32),
                )
            # Reconstruct the original bucket from its eight sub-bins.
            coarse = fine >> 3
            lower = gl.sum(
                gl.sum(gl.where((runs >> 3) < coarse, counts, 0), axis=1), axis=0
            )
            same = gl.sum(
                gl.sum(gl.where((runs >> 3) == coarse, counts, 0), axis=1), axis=0
            )
            return first_bin + coarse, before + lower, same, gl.full([], 20, gl.int32)
        # The window counts were left out of the coarse histogram.
        skip = gl.where(before >= topk, 0, total)
    else:
        skip = 0
    run, run_greater, _ = _select_bins_in_wave(
        gl.load(row_histogram + NUM_BUCKETS + runs), topk - skip
    )
    bucket, greater, listed_total = _select_bins_in_wave(
        gl.load(row_histogram + run * 64 + runs), topk - skip - run_greater
    )
    return (
        bucket + run * 64,
        greater + run_greater + skip,
        listed_total,
        gl.full([], 20, gl.int32),
    )


@gluon.jit
def _list_fine_bucket(
    keys,
    slots,
    valid,
    listed,
    listed_ranks,
    listed_count,
    bucket,
    row_overflow_cursor,
    row_keys,
    row_overflow_keys,
    row_overflow_slots,
    row_counts,
    tile,
    num_tiles,
    BLOCK_N: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
):
    # The low word reserves a contiguous part of the fine list. The
    # high word reserves the original 12-bit bucket's overflow order.
    # Keep its listing positions for exact ties even though the narrower
    # bucket has removed some entries from that list.
    W: gl.constexpr = gl.num_warps()
    SIZE: gl.constexpr = TILE_GROUP * CHUNK
    coarse = valid & ((keys >> 20) == (bucket.to(gl.uint32) >> 3))
    coarse_ranks, tile_count = _block_exclusive_ranks(
        coarse.to(gl.int32), BLOCK_N // (64 * W)
    )
    spilled_keys = gl.maximum(tile_count - CHUNK, 0)
    ticket = gl.atomic_add(
        row_overflow_cursor,
        listed_count.to(gl.int64) + (spilled_keys.to(gl.int64) << 32),
        sem="relaxed",
        scope="gpu",
    )
    idx = ticket.to(gl.int32) + listed_ranks
    over_base = (ticket >> 32).to(gl.int32)
    start = gl.cdiv(num_tiles, TILE_GROUP) * SIZE
    order = gl.where(
        coarse_ranks < CHUNK,
        tile * CHUNK + coarse_ranks,
        start + over_base + coarse_ranks - CHUNK,
    )
    gl.amd.cdna4.buffer_store(order, row_keys, idx, mask=listed, cache=".wt")
    gl.amd.cdna4.buffer_store(
        keys.to(gl.int32, bitcast=True),
        row_overflow_keys,
        idx,
        mask=listed,
        cache=".wt",
    )
    gl.amd.cdna4.buffer_store(slots, row_overflow_slots, idx, mask=listed, cache=".wt")
    gl.store(row_counts + tile, gl.minimum(tile_count, CHUNK), cache_modifier=".wt")
    return spilled_keys


@gluon.jit
def _emit_fine_bucket(
    row_overflow_keys,
    row_overflow_slots,
    row_keys,
    row_counts,
    num_tiles,
    listed_total,
    overflow_count,
    greater,
    row_out,
    topk: gl.constexpr,
    SIZE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    TILES_LOG2: gl.constexpr,
):
    # Only the last CTA visits this compact list. Its 15 high bits
    # agree, leaving a 12-bit digit and five low bits.
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [W], [0])
    ids = gl.arange(0, SIZE, layout=layout)
    valid = ids < listed_total
    keys = gl.amd.cdna4.buffer_load(
        ptr=row_overflow_keys, offsets=ids, mask=valid, other=0, cache=".cv"
    ).to(gl.uint32, bitcast=True)
    slots = gl.amd.cdna4.buffer_load(
        ptr=row_overflow_slots, offsets=ids, mask=valid, other=0, cache=".cv"
    )
    hist = gl.allocate_shared_memory(gl.int32, [SIZE], _flat_shared_layout(SIZE))
    zeros = gl.zeros([SIZE], gl.int32, layout=_vector_layout(W, SIZE // (64 * W)))
    rem = topk - greater
    residual = keys & 0x1FFFF
    hist.store(zeros)
    gl.barrier()
    hist.atomic_scatter_add(
        gl.full([SIZE], 1, gl.int32, layout=layout),
        (residual >> 5).to(gl.int32),
        axis=0,
        mask=valid,
    )
    gl.barrier()
    digit, lower, total = _select_shared_digit(hist, rem, SIZE)
    gl.barrier()
    same = valid & ((residual >> 5) == digit.to(gl.uint32))
    if total <= 64:
        threshold, count, tied = _select_in_small_bucket(
            residual, same, total, rem - lower, hist, SIZE, 64
        )
    else:
        hist.store(zeros)
        gl.barrier()
        hist.atomic_scatter_add(
            gl.full([SIZE], 1, gl.int32, layout=layout),
            (residual & 31).to(gl.int32),
            axis=0,
            mask=same,
        )
        gl.barrier()
        last, count, tied = _select_bins_in_wave(
            _load_wave_bins(hist.slice(0, 64), 1), rem - lower
        )
        threshold = (digit.to(gl.uint32) << 5) | last.to(gl.uint32)
    below = lower + count
    keep = valid & (residual <= threshold)
    if tied > rem - below:
        # Same order as _emit_ties_in_listing_order. The old list packs
        # tile chunks and overflow into one group when they fit together.
        # Otherwise each group is visited separately, then the overflow.
        code = gl.amd.cdna4.buffer_load(
            ptr=row_keys, offsets=ids, mask=valid, other=0, cache=".cv"
        )
        if (num_tiles > TILE_GROUP) | (overflow_count > 0):
            shared_ends = gl.allocate_shared_memory(
                gl.int32, [1 << TILES_LOG2], _flat_shared_layout(1 << TILES_LOG2)
            )
            total, _ = _compact_listed_ends(
                row_counts, num_tiles, shared_ends, TILES_LOG2
            )
            if total + overflow_count <= SIZE:
                tile_id = gl.minimum(code // CHUNK, num_tiles - 1)
                starts = gl.where(
                    tile_id > 0,
                    shared_ends.gather(gl.maximum(tile_id - 1, 0), axis=0),
                    0,
                )
                over = code - gl.cdiv(num_tiles, TILE_GROUP) * SIZE
                code = gl.where(over >= 0, total + over, starts + code % CHUNK)
        order = (code // SIZE * SIZE + _gathered_rank(code % SIZE, SIZE, W)).to(
            gl.uint32
        )
        same = valid & (residual == threshold)
        gl.barrier()
        last, _, _ = _radix_select_candidates(
            order,
            same,
            rem - below,
            gl.max(gl.where(same, order, 0), axis=0),
            hist,
            zeros,
            layout,
            SIZE,
            SIZE,
        )
        keep = keep & (~same | (order <= last))
    ranks, _ = _block_exclusive_ranks(keep.to(gl.int32), 4)
    gl.amd.cdna4.buffer_store(slots, row_out, greater + ranks, mask=keep)


@gluon.jit(
    launch_metadata=_multi_cta_scan_metadata,
    do_not_specialize=(
        "logits_stride",
        "candidate_stride",
        "overflow_stride",
        "counts_stride",
        "block_table_cols",
    ),
)
def _dsa_multi_cta_select_kernel(
    logits,
    block_table,
    row_ends,
    histograms,
    arrivals,
    tile_counts,
    tile_digits,
    candidate_keys,
    candidate_slots,
    overflow_keys,
    overflow_slots,
    out,
    lens_out,
    logits_stride,
    candidate_stride,
    overflow_stride,
    counts_stride,
    out_stride: gl.constexpr,
    block_table_cols,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    NUM_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRANULE: gl.constexpr,
    ARRIVAL_STRIDE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    TIE_CAP: gl.constexpr,
    TILES_LOG2: gl.constexpr,
    SPREAD_TILES: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
    REFINE: gl.constexpr,
    HISTOGRAM_STRIDE: gl.constexpr,
):
    # Level 2: CTAs list bucket keys; the last to arrive resolves and re-zeroes the row.
    gl.static_assert(
        (BLOCK_N < 65536) & (TILE_GROUP * CHUNK < 65536),
        "the rank scans pack two 16-bit counts",
    )
    gl.static_assert(topk < 4096, "an arrival packs the winner count above 12 bits")
    gl.static_assert(
        TILE_GROUP * CHUNK == NUM_BUCKETS, "compacted keys fill a histogram"
    )
    row = gl.program_id(0)
    tile = gl.program_id(1)
    req, candidate_len = _multi_cta_decode_row(row, row_ends, q_len_per_req)
    if tile == 0:
        gl.store(lens_out + row, gl.minimum(candidate_len, topk))
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(), triton.cdiv(topk, 64 * gl.num_warps())
    )
    row_out = out + row * out_stride
    if candidate_len <= topk:
        if tile == 0:
            output_offsets = gl.arange(0, topk, layout=output_layout)
            valid = output_offsets < candidate_len
            gl.store(
                row_out + output_offsets,
                gl.where(
                    valid,
                    _selected_index(
                        block_table,
                        req,
                        block_table_cols,
                        output_offsets,
                        valid,
                        page_size,
                        EMIT_POSITIONS,
                    ),
                    -1,
                ),
            )
        return
    tiles, num_tiles = _multi_cta_tiles(
        candidate_len, gl.num_programs(1), BLOCK_N, GRANULE, TILE_GROUP
    )
    if tile >= num_tiles:
        return

    W: gl.constexpr = gl.num_warps()
    value_layout: gl.constexpr = _vector_layout(W, BLOCK_N // (64 * W))
    histogram_layout: gl.constexpr = _vector_layout(W, NUM_BUCKETS // (64 * W))
    counter_layout: gl.constexpr = _vector_layout(W, 1)
    run_layout: gl.constexpr = _wave_bins_layout(W, 1)

    row_histogram = histograms + row * HISTOGRAM_STRIDE
    runs = gl.expand_dims(gl.arange(0, 64, layout=gl.SliceLayout(1, run_layout)), 1)
    row_arrival = arrivals + row * ARRIVAL_STRIDE
    row_overflow_cursor = row_arrival + ARRIVAL_STRIDE // 2
    # The listed-key rows hold whole chunks, so they start 16-byte aligned.
    row_keys = candidate_keys + gl.multiple_of(row * candidate_stride, 4)
    row_slots = candidate_slots + gl.multiple_of(row * candidate_stride, 4)
    row_overflow_keys = overflow_keys + gl.multiple_of(row * overflow_stride, 4)
    row_overflow_slots = overflow_slots + gl.multiple_of(row * overflow_stride, 4)
    row_counts = tile_counts + row * counts_stride

    offsets, keys, valid = _load_multi_cta_tile(
        logits + gl.multiple_of(row * logits_stride, 4),
        tile,
        tiles,
        candidate_len,
        value_layout,
        BLOCK_N,
        GRANULE,
    )
    slots = _selected_index(
        block_table, req, block_table_cols, offsets, valid, page_size, EMIT_POSITIONS
    )
    bucket, greater, listed_total, shift = _select_decode_bucket(
        row_histogram, runs, topk, NUM_BUCKETS, TILE_GROUP, REFINE
    )
    SIZE: gl.constexpr = TILE_GROUP * CHUNK
    high = keys >> shift
    winner = valid & (high < bucket.to(gl.uint32))
    listed = valid & (high == bucket.to(gl.uint32))
    # Ranks of the tile's winners (low half) and listed keys (high half).
    ranks, totals = _block_exclusive_ranks(
        winner.to(gl.int32) | (listed.to(gl.int32) << 16), BLOCK_N // (64 * W)
    )
    listed_ranks = ranks >> 16
    listed_count = totals >> 16
    if REFINE and shift == 17:
        spilled_keys = _list_fine_bucket(
            keys,
            slots,
            valid,
            listed,
            listed_ranks,
            listed_count,
            bucket,
            row_overflow_cursor,
            row_keys,
            row_overflow_keys,
            row_overflow_slots,
            row_counts,
            tile,
            num_tiles,
            BLOCK_N,
            TILE_GROUP,
            CHUNK,
        )
    else:
        spilled_keys = gl.maximum(listed_count - CHUNK, 0)
        in_chunk = listed & (listed_ranks < CHUNK)
        gl.amd.cdna4.buffer_store(
            keys.to(gl.int32, bitcast=True),
            row_keys + tile * CHUNK,
            listed_ranks,
            mask=in_chunk,
            cache=".wt",
        )
        gl.amd.cdna4.buffer_store(
            slots, row_slots + tile * CHUNK, listed_ranks, mask=in_chunk, cache=".wt"
        )
        if listed_count > CHUNK:
            overflow_start = (
                gl.atomic_add(
                    row_overflow_cursor,
                    (listed_count - CHUNK).to(gl.int64),
                    sem="relaxed",
                    scope="gpu",
                ).to(gl.int32)
                - CHUNK
            )
            spilled = listed & (listed_ranks >= CHUNK)
            gl.amd.cdna4.buffer_store(
                keys.to(gl.int32, bitcast=True),
                row_overflow_keys,
                overflow_start + listed_ranks,
                mask=spilled,
                cache=".wt",
            )
            gl.amd.cdna4.buffer_store(
                slots,
                row_overflow_slots,
                overflow_start + listed_ranks,
                mask=spilled,
                cache=".wt",
            )
        gl.store(
            row_counts + tile, gl.minimum(listed_count, CHUNK), cache_modifier=".wt"
        )
    row_digits = tile_digits + row.to(gl.int64) * gl.num_programs(1) * (
        NUM_BUCKETS + 64
    )
    if listed_total > SIZE:
        # The row's listed keys stream past the last CTA's registers: each tile
        # writes its next-digit histogram + run sums for the last CTA to sum.
        shared_digits = gl.allocate_shared_memory(
            gl.int32, [NUM_BUCKETS], _flat_shared_layout(NUM_BUCKETS)
        )
        shared_digits.store(gl.zeros([NUM_BUCKETS], gl.int32, layout=histogram_layout))
        gl.barrier()
        shared_digits.atomic_scatter_add(
            gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
            ((keys >> 8) & 0xFFF).to(gl.int32),
            axis=0,
            mask=listed,
        )
        gl.barrier()
        digit_counts = shared_digits.load(histogram_layout)
        tile_histogram = row_digits + tile * (NUM_BUCKETS + 64)
        gl.store(
            tile_histogram + gl.arange(0, NUM_BUCKETS, layout=histogram_layout),
            digit_counts.to(gl.int16),
            cache_modifier=".wt",
        )
        sum_layout: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [W, 1], [1, 0])
        digit_runs = gl.sum(
            gl.convert_layout(digit_counts.reshape([64, 64]), sum_layout), axis=1
        )
        gl.store(
            tile_histogram
            + NUM_BUCKETS
            + gl.arange(0, 64, layout=gl.SliceLayout(1, sum_layout)),
            digit_runs.to(gl.int16),
            cache_modifier=".wt",
        )
    # Write-through stores: arrival needs no writeback, only every wave's stores done.
    wait_vmem()
    gl.barrier()
    # The arrival also sums the overflow above 32 bits, so the last CTA reads no cursor.
    arrived = gl.atomic_add(
        row_arrival,
        (1 + ((totals & 0xFFFF) << 12)).to(gl.int64)
        + (spilled_keys.to(gl.int64) << 32),
        sem="relaxed",
        scope="gpu",
    )
    gl.amd.cdna4.buffer_store(
        slots,
        row_out,
        ((arrived >> 12) & 0xFFFFF).to(gl.int32) + (ranks & 0xFFFF),
        mask=winner,
    )
    if (arrived & 0xFFF).to(gl.int32) != num_tiles - 1:
        return

    # Others have read the histogram and arrived; listed keys load past the caches.
    overflow_count = ((arrived >> 32) + spilled_keys).to(gl.int32)
    gather_layout: gl.constexpr = gl.BlockedLayout([4], [64], [W], [0])
    gl.store(row_arrival, 0)
    gl.store(row_overflow_cursor, 0)
    bucket_offsets = gl.arange(0, NUM_BUCKETS, layout=histogram_layout)
    gl.store(row_histogram + bucket_offsets, gl.zeros_like(bucket_offsets))
    gl.store(row_histogram + NUM_BUCKETS + runs, gl.zeros_like(runs))
    if REFINE:
        window = row_histogram + NUM_BUCKETS + 64
        gl.store(window + runs, gl.zeros_like(runs))
        gl.store(window + 64, 0)
        gl.store(window + 65, 0)
        if shift == 17:
            _emit_fine_bucket(
                row_overflow_keys,
                row_overflow_slots,
                row_keys,
                row_counts,
                num_tiles,
                listed_total,
                overflow_count,
                greater,
                row_out,
                topk,
                SIZE,
                TILE_GROUP,
                CHUNK,
                TILES_LOG2,
            )
            return
    # Spread loads go out before the tile counts arrive; unused unless every tile fits.
    spread_tiles_ok = (
        (num_tiles > TILE_GROUP) & (num_tiles <= SPREAD_TILES) & (listed_total <= SIZE)
    )
    spread_keys, spread_slots, spread_tiles, spread_ranks, spread_listed = (
        _load_spread_listed(
            row_counts,
            row_keys,
            row_slots,
            gl.where(spread_tiles_ok, num_tiles, 0),
            gather_layout,
            CHUNK,
            SIZE,
            SPREAD_TILES,
        )
    )
    shared_histogram = gl.allocate_shared_memory(
        gl.int32, [2 * NUM_BUCKETS], _flat_shared_layout(2 * NUM_BUCKETS)
    )
    # Twice TIE_CAP: the emits park other lanes' tie stores past the ties.
    shared_tie_keys = gl.allocate_shared_memory(
        gl.uint32, [2 * TIE_CAP], _flat_shared_layout(2 * TIE_CAP)
    )
    shared_tie_slots = gl.allocate_shared_memory(
        gl.int32, [2 * TIE_CAP], _flat_shared_layout(2 * TIE_CAP)
    )
    shared_histogram.slice(0, NUM_BUCKETS).store(
        gl.zeros([NUM_BUCKETS], gl.int32, layout=histogram_layout)
    )
    remaining = topk - greater
    shared_ends = gl.allocate_shared_memory(
        gl.int32, [1 << TILES_LOG2], _flat_shared_layout(1 << TILES_LOG2)
    )
    spilled = (num_tiles > TILE_GROUP) | (overflow_count > 0)
    tile_total = num_tiles * 0
    most_listed = num_tiles * 0
    if spilled:
        tile_total, most_listed = _compact_listed_ends(
            row_counts, num_tiles, shared_ends, TILES_LOG2
        )
    visit_tiles = num_tiles
    visit_overflow = overflow_count
    if spilled & (tile_total + overflow_count <= SIZE):
        # A long row's few listed keys pack into registers instead of streaming per level.
        if spread_tiles_ok & (most_listed <= SIZE // SPREAD_TILES):
            gathered_keys, gathered_slots, gathered = _compact_spread_listed(
                spread_keys,
                spread_slots,
                spread_tiles,
                spread_ranks,
                spread_listed,
                shared_ends,
                shared_histogram,
                tile_total,
                gather_layout,
                SIZE,
            )
            shared_histogram.slice(0, NUM_BUCKETS).store(
                gl.zeros([NUM_BUCKETS], gl.int32, layout=histogram_layout)
            )
            gl.barrier()
        else:
            gathered_keys, gathered_slots, gathered = _load_compact_listed(
                tile_total,
                overflow_count,
                row_keys,
                row_slots,
                row_overflow_keys,
                row_overflow_slots,
                shared_ends,
                gather_layout,
                TILES_LOG2,
                CHUNK,
                SIZE,
            )
        visit_tiles = gl.minimum(num_tiles, TILE_GROUP)
        visit_overflow = overflow_count * 0
    else:
        # The first tile group's keys stay in registers; the rest stream once per level.
        gathered_keys, gathered_slots, gathered = _load_listed_group(
            row_counts,
            row_keys,
            row_slots,
            0,
            num_tiles,
            gather_layout,
            TILE_GROUP,
            CHUNK,
        )
    spilled = (visit_tiles > TILE_GROUP) | (visit_overflow > 0)
    bucket_prefix = bucket.to(gl.uint32)
    if listed_total > SIZE:
        digit, digit_greater, tie_count = _select_tile_digits(
            row_digits, num_tiles, remaining, NUM_BUCKETS
        )
    else:
        # Every listed key is in registers.
        _count_multi_cta_digits(
            shared_histogram,
            gathered_keys,
            gathered,
            bucket_prefix,
            20,
            8,
            0xFFF,
            NUM_BUCKETS,
        )
        digit, digit_greater, tie_count = _select_shared_digit(
            shared_histogram, remaining, NUM_BUCKETS
        )
    prefix = (bucket_prefix << 12) | digit.to(gl.uint32)
    remaining -= digit_greater
    if tie_count <= TIE_CAP:
        # Few ties: buffer them while emitting the keys below, then rank them in LDS.
        below_count, equal_count = _emit_multi_cta_listed(
            gathered_keys,
            gathered_slots,
            gathered,
            prefix,
            greater,
            0,
            0,
            shared_tie_keys,
            shared_tie_slots,
            row_out,
            8,
            True,
        )
        if spilled:
            _visit_spilled_listed(
                row_counts,
                row_keys,
                row_slots,
                row_overflow_keys,
                row_overflow_slots,
                visit_tiles,
                visit_overflow,
                shared_histogram,
                shared_tie_keys,
                shared_tie_slots,
                prefix,
                greater + below_count,
                equal_count,
                0,
                row_out,
                gather_layout,
                3,
                TILE_GROUP,
                CHUNK,
                NUM_BUCKETS,
            )
        _rank_multi_cta_ties(
            shared_tie_keys.slice(0, TIE_CAP),
            shared_tie_slots.slice(0, TIE_CAP),
            tie_count,
            topk - remaining,
            remaining,
            row_out,
            TIE_CAP,
            FLASHINFER_TIES,
        )
    else:
        shared_histogram.slice(0, 256).store(
            gl.zeros([256], gl.int32, layout=counter_layout)
        )
        _count_multi_cta_digits(
            shared_histogram, gathered_keys, gathered, prefix, 8, 0, 0xFF, NUM_BUCKETS
        )
        _visit_spilled_listed(
            row_counts,
            row_keys,
            row_slots,
            row_overflow_keys,
            row_overflow_slots,
            visit_tiles,
            visit_overflow,
            shared_histogram,
            shared_tie_keys,
            shared_tie_slots,
            prefix,
            0,
            0,
            0,
            row_out,
            gather_layout,
            1,
            TILE_GROUP,
            CHUNK,
            NUM_BUCKETS,
        )
        last, last_greater, tied = _select_bins_in_wave(
            _load_wave_bins(shared_histogram.slice(0, 256), 4), remaining
        )
        threshold = (prefix << 8) | last.to(gl.uint32)
        remaining -= last_greater
        # Keys under the 32-bit threshold win; ties fill the last `remaining` outputs.
        ties_end = topk
        if FLASHINFER_TIES:
            # More ties than places: none emit here; the recovery picks them.
            ties_end = gl.where(tied > remaining, topk - remaining, topk)
        below_count, equal_count = _emit_multi_cta_listed(
            gathered_keys,
            gathered_slots,
            gathered,
            threshold,
            greater,
            topk - remaining,
            ties_end,
            shared_tie_keys,
            shared_tie_slots,
            row_out,
            0,
            False,
        )
        if spilled:
            _visit_spilled_listed(
                row_counts,
                row_keys,
                row_slots,
                row_overflow_keys,
                row_overflow_slots,
                visit_tiles,
                visit_overflow,
                shared_histogram,
                shared_tie_keys,
                shared_tie_slots,
                threshold,
                greater + below_count,
                topk - remaining + equal_count,
                ties_end,
                row_out,
                gather_layout,
                2,
                TILE_GROUP,
                CHUNK,
                NUM_BUCKETS,
            )
        if FLASHINFER_TIES:
            if tied > remaining:
                _emit_flashinfer_ties(
                    logits + gl.multiple_of(row.to(gl.int64) * logits_stride, 4),
                    candidate_len,
                    threshold,
                    topk - remaining,
                    remaining,
                    row_out,
                )


@gluon.jit
def _load_row_tile(
    row_logits,
    tile,
    vector_end,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    # Keys [tile * BLOCK_N, (tile + 1) * BLOCK_N) of a row holding whole pages,
    # so 4-key vector loads may run to vector_end; -inf past it.
    offsets = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=value_layout)
    offsets = gl.max_contiguous(gl.multiple_of(offsets.to(gl.int32), 4), 4)
    values = gl.amd.cdna4.buffer_load(
        ptr=row_logits,
        offsets=offsets,
        mask=gl.max_constancy(offsets < vector_end, 4),
        other=-float("inf"),
    )
    return offsets, _fp32_to_topk_key(values)


@gluon.jit
def _multi_cta_sample_batch(
    row_logits,
    ids,
    first_run,
    stride,
    candidate_len,
    vector_end,
    SAMPLE_GRANULE: gl.constexpr,
):
    # The sample's keys from run first_run on (SAMPLE_GRANULE-key runs every
    # stride keys), and which of them lie in the row.
    positions = (first_run + ids // SAMPLE_GRANULE) * stride + ids % SAMPLE_GRANULE
    positions = gl.max_contiguous(gl.multiple_of(positions, 4), 4)
    keys = _fp32_to_topk_key(
        gl.amd.cdna4.buffer_load(
            ptr=row_logits,
            offsets=positions,
            mask=gl.max_constancy(positions < vector_end, 4),
            other=-float("inf"),
        )
    )
    return keys, positions < candidate_len


@gluon.jit
def _multi_cta_sample_bound(
    row_logits,
    candidate_len,
    vector_end,
    shared_histogram,
    histogram_zeros,
    sample_layout: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
    SAMPLE_KEYS: gl.constexpr,
    SAMPLE_GRANULE: gl.constexpr,
    SAMPLE_STRIDE: gl.constexpr,
    SAMPLE_MAX_STRIDE: gl.constexpr,
    SAMPLE_RANK: gl.constexpr,
):
    # A key about SAMPLE_RANK * SAMPLE_STRIDE / SAMPLE_GRANULE keys of the row
    # lie at or below: the largest key sharing the 24-bit prefix of the
    # rank-th smallest key among SAMPLE_GRANULE-key runs every `stride` keys.
    # stride is the least SAMPLE_STRIDE << shift whose runs fit SAMPLE_KEYS
    # registers, at most SAMPLE_MAX_STRIDE, and rank SAMPLE_RANK >> shift: a
    # smaller rank would let the row's position clusters swing the bound.
    # Runs past the first SAMPLE_KEYS keys, which stay in registers, stream
    # through each histogram in batches of SAMPLE_KEYS keys. Every key
    # (0xFFFFFFFF) when the sample holds fewer than rank keys.
    RUNS: gl.constexpr = SAMPLE_KEYS // SAMPLE_GRANULE
    shift = gl.full([], 0, gl.int32)
    for level in gl.static_range(16):
        if (SAMPLE_STRIDE << level) < SAMPLE_MAX_STRIDE:
            shift += (gl.cdiv(candidate_len, SAMPLE_STRIDE << level) > RUNS).to(
                gl.int32
            )
    stride = SAMPLE_STRIDE << shift
    rank = gl.maximum(SAMPLE_RANK >> shift, 1)
    runs = gl.cdiv(candidate_len, stride)
    ids = gl.arange(0, SAMPLE_KEYS, layout=sample_layout)
    keys, valid = _multi_cta_sample_batch(
        row_logits, ids, 0, stride, candidate_len, vector_end, SAMPLE_GRANULE
    )
    ones = gl.full([SAMPLE_KEYS], 1, gl.int32, layout=sample_layout)
    shared_histogram.store(histogram_zeros)
    shared_histogram.atomic_scatter_add(
        ones, (keys >> 20).to(gl.int32), axis=0, mask=valid
    )
    for first_run in range(RUNS, runs, RUNS):
        batch_keys, batch_valid = _multi_cta_sample_batch(
            row_logits,
            ids,
            first_run,
            stride,
            candidate_len,
            vector_end,
            SAMPLE_GRANULE,
        )
        shared_histogram.atomic_scatter_add(
            ones, (batch_keys >> 20).to(gl.int32), axis=0, mask=batch_valid
        )
    high, below, high_count = _select_shared_digit(shared_histogram, rank, MAX_BUCKETS)
    gl.barrier()
    high_prefix = high.to(gl.uint32)
    shared_histogram.store(histogram_zeros)
    shared_histogram.atomic_scatter_add(
        ones,
        ((keys >> 8) & 0xFFF).to(gl.int32),
        axis=0,
        mask=valid & ((keys >> 20) == high_prefix),
    )
    for first_run in range(RUNS, runs, RUNS):
        batch_keys, batch_valid = _multi_cta_sample_batch(
            row_logits,
            ids,
            first_run,
            stride,
            candidate_len,
            vector_end,
            SAMPLE_GRANULE,
        )
        shared_histogram.atomic_scatter_add(
            ones,
            ((batch_keys >> 8) & 0xFFF).to(gl.int32),
            axis=0,
            mask=batch_valid & ((batch_keys >> 20) == high_prefix),
        )
    low, _, _ = _select_shared_digit(shared_histogram, rank - below, MAX_BUCKETS)
    gl.barrier()
    bound = (high_prefix << 20) | (low.to(gl.uint32) << 8) | 0xFF
    return gl.where(high_count > 0, bound, 0xFFFFFFFF)


@gluon.jit
def _select_in_small_bucket(
    keys,
    in_bucket,
    bucket_count,
    rank,
    shared_histogram,
    MAX_BUCKETS: gl.constexpr,
    RANK_CAP: gl.constexpr,
):
    # The rank-th smallest of the bucket_count (at most RANK_CAP) keys in the
    # bucket, the bucket's keys below it and those equal to it: the keys gather
    # in LDS and each ranks itself against the others.
    W: gl.constexpr = gl.num_warps()
    gl.static_assert(RANK_CAP == 64, "the rank layout covers 64 keys")
    key_layout: gl.constexpr = keys.type.layout
    # The last bucket counts the gathered keys; the one before takes the
    # other lanes' stores.
    tail_layout: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
    shared_histogram.slice(MAX_BUCKETS - 64, 64).store(
        gl.zeros([64], gl.int32, layout=tail_layout)
    )
    places = shared_histogram.atomic_scatter_add(
        gl.full(keys.shape, 1, gl.int32, layout=key_layout),
        gl.full(keys.shape, MAX_BUCKETS - 1, gl.int32, layout=key_layout),
        axis=0,
        mask=in_bucket,
    )
    shared_histogram.scatter(
        keys.to(gl.int32, bitcast=True),
        gl.where(in_bucket, places, MAX_BUCKETS - 2),
        axis=0,
    )
    rank_layout: gl.constexpr = gl.BlockedLayout(
        [1, triton.cdiv(RANK_CAP, 4 * (W // 4))], [16, 4], [4, W // 4], [1, 0]
    )
    own = gl.arange(0, RANK_CAP, layout=gl.SliceLayout(1, rank_layout))
    other = gl.arange(0, RANK_CAP, layout=gl.SliceLayout(0, rank_layout))
    gathered = shared_histogram.slice(0, RANK_CAP)
    own_keys = gathered.load(gl.SliceLayout(1, rank_layout)).to(gl.uint32, bitcast=True)
    other_keys = gathered.load(gl.SliceLayout(0, rank_layout)).to(
        gl.uint32, bitcast=True
    )
    others = (other < bucket_count)[None, :]
    lower = gl.sum((others & (other_keys[None, :] < own_keys[:, None])).to(gl.int32), 1)
    equal = gl.sum(
        (others & (other_keys[None, :] == own_keys[:, None])).to(gl.int32), 1
    )
    hit = (own < bucket_count) & (lower < rank) & (lower + equal >= rank)
    threshold = gl.max(gl.where(hit, own_keys, 0), axis=0)
    below = gl.max(gl.where(hit, lower, 0), axis=0)
    tied = gl.max(gl.where(hit, equal, 0), axis=0)
    gl.barrier()
    return threshold, below, tied


@gluon.jit
def _radix_select_candidates(
    keys,
    valid,
    rank,
    upper,
    shared_histogram,
    histogram_zeros,
    key_layout: gl.constexpr,
    KEY_COUNT: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
):
    # The rank-th smallest valid key (1-based), the valid keys below it and
    # those equal to it; upper is at least every valid key. The 12-bit digits
    # start at the highest bit where the least valid key and upper differ, so
    # crowded top-k candidates spread over the histogram.
    gl.static_assert(MAX_BUCKETS == 4096, "the passes take 12-bit digits")
    ones = gl.full([KEY_COUNT], 1, gl.int32, layout=key_layout)
    low = gl.min(gl.where(valid, keys, 0xFFFFFFFF), axis=0)
    # Keys between low and upper share their bits above the highest one
    # where those differ; threshold takes them.
    threshold = upper
    differ = low ^ threshold
    # Its highest set bit (-1 for none), by binary search.
    hi_bit = gl.full([], 0, gl.int32)
    for level in gl.static_range(5):
        hi_bit += gl.where((differ >> (hi_bit + (16 >> level))) != 0, 16 >> level, 0)
    hi_bit = gl.where(differ != 0, hi_bit, -1)
    remaining = rank
    below = gl.full([], 0, gl.int32)
    # Each pass counts its bucket's keys; all valid keys tie when no bit
    # differs.
    count = gl.full([], 0, gl.int32)
    if hi_bit < 0:
        count = gl.sum(valid.to(gl.int32), axis=0)
    for pass_index in gl.static_range(3):
        if (pass_index > 0) & (hi_bit >= 0) & (count <= 64):
            # Few keys share the bits found so far: rank them directly.
            in_bucket = valid & (((keys ^ threshold) >> (hi_bit + 1)) == 0)
            threshold, lower, count = _select_in_small_bucket(
                keys,
                in_bucket,
                count,
                remaining,
                shared_histogram,
                MAX_BUCKETS,
                64,
            )
            below += lower
            hi_bit = gl.full([], -1, gl.int32)
        if hi_bit >= 0:
            lo_bit = gl.maximum(hi_bit - 11, 0)
            digit_mask = (1 << (hi_bit - lo_bit + 1)) - 1
            shared_histogram.store(histogram_zeros)
            # Keys sharing the threshold's bits above hi_bit.
            above = (keys ^ threshold) >> gl.minimum(hi_bit + 1, 31)
            shared_histogram.atomic_scatter_add(
                ones,
                ((keys >> lo_bit) & digit_mask).to(gl.int32),
                axis=0,
                mask=valid & ((hi_bit == 31) | (above == 0)),
            )
            bucket, lower, count = _select_shared_digit(
                shared_histogram, remaining, MAX_BUCKETS
            )
            gl.barrier()
            field = (digit_mask << lo_bit).to(gl.uint32)
            threshold = (threshold & ~field) | (bucket.to(gl.uint32) << lo_bit)
            remaining -= lower
            below += lower
            hi_bit = lo_bit - 1
    return threshold, below, count


@gluon.jit
def _emit_threshold_split(
    keys,
    slots,
    listed,
    threshold,
    greater_start,
    equal_start,
    emit_equal,
    row_out,
    V: gl.constexpr,
):
    # Keys under the threshold at greater_start + their rank and, when
    # emit_equal, the tied ones at equal_start + theirs; returns both counts.
    greater = listed & (keys < threshold)
    equal = listed & (keys == threshold) & emit_equal
    ranks, totals = _block_exclusive_ranks(
        greater.to(gl.int32) | (equal.to(gl.int32) << 16), V
    )
    gl.amd.cdna4.buffer_store(
        slots,
        row_out,
        gl.where(
            greater, greater_start + (ranks & 0xFFFF), equal_start + (ranks >> 16)
        ),
        mask=greater | equal,
    )
    return totals & 0xFFFF, totals >> 16


@gluon.jit
def _select_multi_cta_row(
    row_logits,
    block_table,
    req,
    block_table_cols,
    candidate_len,
    vector_end,
    shared_histogram,
    histogram_zeros,
    row_out,
    value_layout: gl.constexpr,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
):
    # Recovery for a row whose sampled bound kept fewer than topk keys or more
    # than the list holds: its last CTA runs 12/12/8-bit radix passes over the
    # whole row, then emits the keys under the threshold and, when they all
    # fit, the tied ones. Returns the threshold, the keys under it and the
    # keys equal to it.
    V: gl.constexpr = BLOCK_N // (64 * gl.num_warps())
    ones = gl.full([BLOCK_N], 1, gl.int32, layout=value_layout)
    threshold = gl.full([], 0, gl.uint32)
    remaining = gl.full([], topk, gl.int32)
    below = gl.full([], 0, gl.int32)
    tied = gl.full([], 0, gl.int32)
    row_tiles = gl.cdiv(candidate_len, BLOCK_N)
    for pass_index in gl.static_range(3):
        radix_bits = 12
        shift = 20
        if pass_index == 1:
            shift = 8
        elif pass_index == 2:
            radix_bits = 8
            shift = 0
        shared_histogram.store(histogram_zeros)
        offsets, keys = _load_row_tile(row_logits, 0, vector_end, value_layout, BLOCK_N)
        for tile in range(row_tiles):
            next_offsets, next_keys = _load_row_tile(
                row_logits, tile + 1, vector_end, value_layout, BLOCK_N
            )
            match = offsets < candidate_len
            if pass_index > 0:
                match = match & ((keys >> (shift + radix_bits)) == threshold)
            shared_histogram.atomic_scatter_add(
                ones,
                ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32),
                axis=0,
                mask=match,
            )
            offsets = next_offsets
            keys = next_keys
        bucket, lower, tied = _select_shared_digit(
            shared_histogram, remaining, MAX_BUCKETS
        )
        gl.barrier()
        threshold = (threshold << radix_bits) | bucket.to(gl.uint32)
        remaining -= lower
        below += lower
    emit_equal = tied <= topk - below
    greater_start = gl.full([], 0, gl.int32)
    equal_start = below
    offsets, keys = _load_row_tile(row_logits, 0, vector_end, value_layout, BLOCK_N)
    for tile in range(row_tiles):
        next_offsets, next_keys = _load_row_tile(
            row_logits, tile + 1, vector_end, value_layout, BLOCK_N
        )
        valid = offsets < candidate_len
        emitted = valid & ((keys < threshold) | ((keys == threshold) & emit_equal))
        slots = _selected_index(
            block_table,
            req,
            block_table_cols,
            offsets,
            emitted,
            page_size,
            EMIT_POSITIONS,
        )
        greater_count, equal_count = _emit_threshold_split(
            keys,
            slots,
            valid,
            threshold,
            greater_start,
            equal_start,
            emit_equal,
            row_out,
            V,
        )
        greater_start += greater_count
        equal_start += equal_count
        offsets = next_offsets
        keys = next_keys
    return threshold, below, tied


@gluon.jit
def _gathered_rank(position, SIZE: gl.constexpr, ORDER_WARPS: gl.constexpr):
    # The rank of a list position in the order the two-kernel split's emit scans
    # visited a SIZE-key list: 4-key vectors of a BlockedLayout over
    # ORDER_WARPS waves, ranked by wave, lane, repeat, then element.
    SPAN: gl.constexpr = ORDER_WARPS * 256
    gl.static_assert(SIZE % SPAN == 0, "a list fills whole layout repeats")
    return (((position % SPAN) // 4) * (SIZE // SPAN) + position // SPAN) * 4 + (
        position % 4
    )


@gluon.jit
def _streamed_listing_order(
    ranks,
    tile,
    groups,
    overflow_start,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    ORDER_WARPS: gl.constexpr,
):
    # Where the two-kernel split visited a tile's listed key of rank `ranks` when
    # it streamed the lists: groups of TILE_GROUP tile chunks, then overflow
    # lists. With at most TILE_GROUP tiles and no overflow, this is its one
    # list of every tile's chunk.
    SIZE: gl.constexpr = TILE_GROUP * CHUNK
    overflow = overflow_start + ranks - CHUNK
    in_chunk = ranks < CHUNK
    source = gl.where(in_chunk, tile // TILE_GROUP, groups + overflow // SIZE)
    position = gl.where(in_chunk, (tile % TILE_GROUP) * CHUNK + ranks, overflow % SIZE)
    return source * SIZE + _gathered_rank(position, SIZE, ORDER_WARPS)


@gluon.jit
def _tie_flags(keys, valid, bucket, threshold):
    # Listed keys (the threshold's top-12-bit bucket) in the low half, tied
    # keys in the high half.
    return (valid & ((keys >> 20) == bucket)).to(gl.int32) | (
        (valid & (keys == threshold)).to(gl.int32) << 16
    )


@gluon.jit
def _record_tile_ties(
    flags,
    counts,
    offsets,
    tile,
    groups,
    listed_ties,
    chunk_start,
    overflow_start,
    block_table,
    req,
    block_table_cols,
    shared_tie_codes,
    shared_tie_orders,
    shared_tie_slots,
    page_size: gl.constexpr,
    V: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    ORDER_WARPS: gl.constexpr,
    TIE_LIST: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
):
    # Lists a listing tile's tied keys in LDS with both orders the two-kernel
    # split could visit them in (the compacted list's position waits for the
    # chunks' total when it overflows), and advances the listing offsets.
    OVERFLOW_FLAG: gl.constexpr = 1 << 30
    count = counts & 0xFFFF
    if counts > 0xFFFF:
        ranks, _ = _block_exclusive_ranks(flags, V)
        listed_ranks = ranks & 0xFFFF
        equal = flags > 0xFFFF
        compact_code = gl.where(
            listed_ranks < CHUNK,
            chunk_start + listed_ranks,
            OVERFLOW_FLAG | (overflow_start + listed_ranks - CHUNK),
        )
        streamed_order = _streamed_listing_order(
            listed_ranks, tile, groups, overflow_start, TILE_GROUP, CHUNK, ORDER_WARPS
        )
        slots = _selected_index(
            block_table,
            req,
            block_table_cols,
            offsets,
            equal,
            page_size,
            EMIT_POSITIONS,
        )
        # The last LDS slot takes the other lanes' stores.
        slot = gl.where(equal, listed_ties + (ranks >> 16), TIE_LIST - 1)
        shared_tie_codes.scatter(compact_code, slot, axis=0)
        shared_tie_orders.scatter(streamed_order, slot, axis=0)
        shared_tie_slots.scatter(slots, slot, axis=0)
        listed_ties += counts >> 16
    chunk_start += gl.minimum(count, CHUNK)
    overflow_start += count - gl.minimum(count, CHUNK)
    return listed_ties, chunk_start, overflow_start


@gluon.jit
def _emit_ties_in_listing_order(
    row_logits,
    block_table,
    req,
    block_table_cols,
    candidate_len,
    tile_capacity,
    threshold,
    place,
    tied,
    shared_histogram,
    histogram_zeros,
    shared_tie_codes,
    shared_tie_slots,
    row_out,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRANULE: gl.constexpr,
    TILE_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    ORDER_WARPS: gl.constexpr,
    TIE_LIST: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
):
    # Recovery for a row with more keys equal to its threshold than places
    # left (topk - place): the row's last CTA emits the tied keys the
    # two-kernel split (_dsa_multi_cta_select_kernel) picks, so selections do
    # not depend on the batch size that chose the kernel.
    #
    # That kernel lists a row's keys whose top 12 bits are the threshold's
    # (the bucket) tile by tile, a tile taking every n-th GRANULE-key run:
    # each tile its first CHUNK in column order at its chunk and the rest in
    # an overflow list (taken here in tile order; the order there follows
    # atomic arrival, so it differs from run to run). Its last CTA then
    # visits one compacted list of every tile's keys when they number at most
    # TILE_GROUP * CHUNK over more than TILE_GROUP tiles or with overflow, and
    # otherwise groups of TILE_GROUP chunks and then the overflow lists, and
    # picks the tied keys in that order. One read over its tiles records both
    # orders for the tied keys; rows with TIE_LIST or more ties take three
    # more radix reads.
    W: gl.constexpr = gl.num_warps()
    V: gl.constexpr = BLOCK_N // (64 * W)
    SIZE: gl.constexpr = TILE_GROUP * CHUNK
    # Compacted overflow positions wait for the chunks' total.
    OVERFLOW_FLAG: gl.constexpr = 1 << 30
    value_layout: gl.constexpr = _vector_layout(W, V)
    tiles, num_tiles = _multi_cta_tiles(
        candidate_len, tile_capacity, BLOCK_N, GRANULE, TILE_GROUP
    )
    bucket = threshold >> 20
    need = topk - place
    groups = gl.cdiv(num_tiles, TILE_GROUP)
    if tied < TIE_LIST:
        listed_ties = gl.full([], 0, gl.int32)
        chunk_start = gl.full([], 0, gl.int32)
        overflow_start = gl.full([], 0, gl.int32)
        offsets, keys, valid = _load_multi_cta_tile(
            row_logits, 0, tiles, candidate_len, value_layout, BLOCK_N, GRANULE
        )
        for tile in range(num_tiles):
            next_offsets, next_keys, next_valid = _load_multi_cta_tile(
                row_logits,
                tile + 1,
                tiles,
                candidate_len,
                value_layout,
                BLOCK_N,
                GRANULE,
            )
            flags = _tie_flags(keys, valid, bucket, threshold)
            listed_ties, chunk_start, overflow_start = _record_tile_ties(
                flags,
                gl.sum(flags, axis=0),
                offsets,
                tile,
                groups,
                listed_ties,
                chunk_start,
                overflow_start,
                block_table,
                req,
                block_table_cols,
                shared_tie_codes,
                shared_histogram,
                shared_tie_slots,
                page_size,
                V,
                TILE_GROUP,
                CHUNK,
                ORDER_WARPS,
                TIE_LIST,
                EMIT_POSITIONS,
            )
            offsets = next_offsets
            keys = next_keys
            valid = next_valid
        tie_layout: gl.constexpr = gl.BlockedLayout([4], [64], [W], [0])
        listed = gl.arange(0, TIE_LIST, layout=tie_layout) < tied
        codes = shared_tie_codes.load(tie_layout)
        orders = shared_histogram.load(tie_layout)
        compact = ((num_tiles > TILE_GROUP) | (overflow_start > 0)) & (
            chunk_start + overflow_start <= SIZE
        )
        if compact:
            orders = _gathered_rank(
                gl.where(
                    codes >= OVERFLOW_FLAG,
                    chunk_start + (codes - OVERFLOW_FLAG),
                    codes,
                ),
                SIZE,
                ORDER_WARPS,
            )
        gl.barrier()
        orders = orders.to(gl.uint32, bitcast=True)
        # Orders are distinct: the `need` first win.
        last_order, _, _ = _radix_select_candidates(
            orders,
            listed,
            need,
            gl.max(gl.where(listed, orders, 0), axis=0),
            shared_histogram,
            histogram_zeros,
            tie_layout,
            TIE_LIST,
            MAX_BUCKETS,
        )
        chosen = listed & (orders <= last_order)
        chosen_ranks, _ = _block_exclusive_ranks(chosen.to(gl.int32), 4)
        gl.amd.cdna4.buffer_store(
            shared_tie_slots.load(tie_layout),
            row_out,
            place + chosen_ranks,
            mask=chosen,
        )
    else:
        # Many ties: the listed keys' totals first, then the order of the
        # need-th tied key by radix reads of its bits 22..11 and 10..0 (orders
        # stay under (groups + overflow lists) * SIZE < 2^23), then the emit.
        listed_total = gl.full([], 0, gl.int32)
        chunk_total = gl.full([], 0, gl.int32)
        for tile in range(num_tiles):
            _, keys, valid = _load_multi_cta_tile(
                row_logits, tile, tiles, candidate_len, value_layout, BLOCK_N, GRANULE
            )
            count = gl.sum((valid & ((keys >> 20) == bucket)).to(gl.int32), axis=0)
            listed_total += count
            chunk_total += gl.minimum(count, CHUNK)
        compact = ((num_tiles > TILE_GROUP) | (listed_total > chunk_total)) & (
            listed_total <= SIZE
        )
        ones = gl.full([BLOCK_N], 1, gl.int32, layout=value_layout)
        streamed_last = gl.full([], 0, gl.int32)
        remaining = need
        for pass_index in gl.static_range(3):
            if pass_index < 2:
                shared_histogram.store(histogram_zeros)
            chunk_start = gl.full([], 0, gl.int32)
            overflow_start = gl.full([], 0, gl.int32)
            emitted = gl.full([], 0, gl.int32)
            for tile in range(num_tiles):
                offsets, keys, valid = _load_multi_cta_tile(
                    row_logits,
                    tile,
                    tiles,
                    candidate_len,
                    value_layout,
                    BLOCK_N,
                    GRANULE,
                )
                listed = valid & ((keys >> 20) == bucket)
                ranks, count = _block_exclusive_ranks(listed.to(gl.int32), V)
                if compact:
                    order = _gathered_rank(
                        gl.where(
                            ranks < CHUNK,
                            chunk_start + ranks,
                            chunk_total + overflow_start + ranks - CHUNK,
                        ),
                        SIZE,
                        ORDER_WARPS,
                    )
                else:
                    order = _streamed_listing_order(
                        ranks,
                        tile,
                        groups,
                        overflow_start,
                        TILE_GROUP,
                        CHUNK,
                        ORDER_WARPS,
                    )
                equal = valid & (keys == threshold)
                if pass_index == 0:
                    shared_histogram.atomic_scatter_add(
                        ones, order >> 11, axis=0, mask=equal
                    )
                elif pass_index == 1:
                    shared_histogram.atomic_scatter_add(
                        ones,
                        order & 0x7FF,
                        axis=0,
                        mask=equal & ((order >> 11) == streamed_last),
                    )
                else:
                    picked = equal & (order <= streamed_last)
                    picked_ranks, picked_count = _block_exclusive_ranks(
                        picked.to(gl.int32), V
                    )
                    slots = _selected_index(
                        block_table,
                        req,
                        block_table_cols,
                        offsets,
                        picked,
                        page_size,
                        EMIT_POSITIONS,
                    )
                    gl.amd.cdna4.buffer_store(
                        slots, row_out, place + emitted + picked_ranks, mask=picked
                    )
                    emitted += picked_count
                chunk_start += gl.minimum(count, CHUNK)
                overflow_start += count - gl.minimum(count, CHUNK)
            if pass_index < 2:
                bucket_order, lower, _ = _select_shared_digit(
                    shared_histogram, remaining, MAX_BUCKETS
                )
                gl.barrier()
                streamed_last = (streamed_last << 11) | bucket_order
                remaining -= lower


def _sampled_multi_cta_topk_launch_metadata(grid, kernel, args):
    logits = args["logits"]
    # Upper bound: every row spans the logits width, read once, its listed
    # keys and slots written and read once.
    return {
        "name": kernel.name,
        "bytes": args["rows"]
        * (logits.shape[1] * 4 + args["CAP"] * 16 + args["topk"] * 4),
    }


@gluon.jit(
    launch_metadata=_sampled_multi_cta_topk_launch_metadata,
    do_not_specialize=(
        "logits_stride",
        "block_table_cols",
        "rows",
        "cta_budget",
        "listing_tile_capacity",
    ),
)
def _dsa_sampled_multi_cta_topk_kernel(
    logits,
    block_table,
    row_ends,
    arrivals,
    candidate_keys,
    candidate_slots,
    out,
    lens_out,
    logits_stride,
    out_stride: gl.constexpr,
    block_table_cols,
    rows,
    cta_budget,
    listing_tile_capacity,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    MIN_TILES: gl.constexpr,
    ROWS_PAD: gl.constexpr,
    ARRIVAL_STRIDE: gl.constexpr,
    CAP: gl.constexpr,
    CTA_CAP: gl.constexpr,
    SAMPLE_KEYS: gl.constexpr,
    SAMPLE_GRANULE: gl.constexpr,
    SAMPLE_STRIDE: gl.constexpr,
    SAMPLE_MAX_STRIDE: gl.constexpr,
    SAMPLE_RANK: gl.constexpr,
    LISTING_BLOCK_N: gl.constexpr,
    LISTING_GRANULE: gl.constexpr,
    LISTING_TILE_GROUP: gl.constexpr,
    LISTING_CHUNK: gl.constexpr,
    LISTING_WARPS: gl.constexpr,
    TIE_LIST: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
):
    # Each CTA lists, from its tiles of a row, the keys at or below a bound
    # sampled from the row; the row's last CTA to arrive selects the top-k
    # from that list, which holds it when it numbers topk..CAP keys.
    gl.static_assert(topk <= CAP, "the list holds a row's top-k")
    gl.static_assert(CAP < 65536, "the emit scans pack two 16-bit counts")
    gl.static_assert(TIE_LIST <= CTA_CAP, "the tie recovery lists in the CTA's LDS")
    W: gl.constexpr = gl.num_warps()
    # Every CTA sizes the batch: tiles per CTA follow the batch's total, a
    # row takes CTAs in proportion to its tiles (one for a row of at most
    # topk keys), and CTA i takes the row its index falls in, so the CTAs of
    # long and short rows end together.
    # Every wave holds the whole batch, so its sums stay in the wave.
    gl.static_assert(ROWS_PAD % 64 == 0, "a wave's lanes split the batch")
    batch_layout: gl.constexpr = gl.BlockedLayout([ROWS_PAD // 64], [64], [W], [0])
    batch_rows = gl.arange(0, ROWS_PAD, layout=batch_layout)
    batch_reqs = batch_rows // q_len_per_req
    batch_lens = gl.load(row_ends + batch_reqs, mask=batch_rows < rows, other=0).to(
        gl.int32
    ) - (q_len_per_req - 1 - (batch_rows - batch_reqs * q_len_per_req))
    batch_tiles = gl.where(batch_lens > topk, gl.cdiv(batch_lens, BLOCK_N), 0)
    tiles_per_cta = gl.maximum(
        gl.cdiv(gl.sum(batch_tiles, axis=0), cta_budget), MIN_TILES
    )
    batch_ctas = gl.where(
        batch_rows < rows, gl.maximum(gl.cdiv(batch_tiles, tiles_per_cta), 1), 0
    )
    ctas_through = gl.cumsum(batch_ctas, 0)
    # Hardware gives program i to XCD i % NUM_XCDS. Each XCD takes an equal,
    # contiguous range of the batch's CTAs, so a row's CTAs share an L2 and
    # every XCD works whatever the batch's share of the grid. The block sums
    # below are uniform, but the compiler cannot tell: marked so, the row's
    # buffer descriptors live in SGPRs instead of wrapping every buffer
    # access in a readfirstlane loop.
    pid = gl.program_id(0)
    xcd_ctas = wave_uniform_i32(gl.cdiv(gl.sum(batch_ctas, axis=0), NUM_XCDS))
    if pid // NUM_XCDS >= xcd_ctas:
        return
    program = (pid % NUM_XCDS) * xcd_ctas + pid // NUM_XCDS
    row = wave_uniform_i32(gl.sum((ctas_through <= program).to(gl.int32), axis=0))
    if row >= rows:
        return
    in_row = batch_rows == row
    participants = wave_uniform_i32(gl.sum(gl.where(in_row, batch_ctas, 0), axis=0))
    cta = wave_uniform_i32(
        program - gl.sum(gl.where(in_row, ctas_through, 0), axis=0) + participants
    )
    req, candidate_len = _multi_cta_decode_row(row, row_ends, q_len_per_req)
    row_out = out + row.to(gl.int64) * out_stride
    output_layout: gl.constexpr = _vector_layout(W, triton.cdiv(topk, 64 * W))
    if candidate_len <= topk:
        gl.store(lens_out + row, candidate_len)
        output_offsets = gl.arange(0, topk, layout=output_layout)
        valid = output_offsets < candidate_len
        gl.store(
            row_out + output_offsets,
            gl.where(
                valid,
                _selected_index(
                    block_table,
                    req,
                    block_table_cols,
                    output_offsets,
                    valid,
                    page_size,
                    EMIT_POSITIONS,
                ),
                -1,
            ),
        )
        return
    if cta == 0:
        gl.store(lens_out + row, topk)
    row_tiles = gl.cdiv(candidate_len, BLOCK_N)

    V: gl.constexpr = BLOCK_N // (64 * W)
    value_layout: gl.constexpr = _vector_layout(W, V)
    histogram_layout: gl.constexpr = _vector_layout(W, MAX_BUCKETS // (64 * W))
    histogram_zeros = gl.zeros([MAX_BUCKETS], gl.int32, layout=histogram_layout)
    shared_histogram = gl.allocate_shared_memory(
        gl.int32, [MAX_BUCKETS], _flat_shared_layout(MAX_BUCKETS)
    )
    # Listed keys gather in LDS first; the tie recovery reuses it.
    shared_keys = gl.allocate_shared_memory(
        gl.int32, [CTA_CAP], _flat_shared_layout(CTA_CAP)
    )
    shared_slots = gl.allocate_shared_memory(
        gl.int32, [CTA_CAP], _flat_shared_layout(CTA_CAP)
    )
    row_logits = logits + gl.multiple_of(row.to(gl.int64) * logits_stride, 4)
    # Rows hold whole pages, so rounding up to a 4-vector stays in the row.
    vector_end = gl.cdiv(candidate_len, 4) * 4
    offsets, keys = _load_row_tile(row_logits, cta, vector_end, value_layout, BLOCK_N)
    bound = gl.full([], 0xFFFFFFFF, gl.uint32)
    if candidate_len > CAP:
        bound = _multi_cta_sample_bound(
            row_logits,
            candidate_len,
            vector_end,
            shared_histogram,
            histogram_zeros,
            _vector_layout(W, SAMPLE_KEYS // (64 * W)),
            MAX_BUCKETS,
            SAMPLE_KEYS,
            SAMPLE_GRANULE,
            SAMPLE_STRIDE,
            SAMPLE_MAX_STRIDE,
            SAMPLE_RANK,
        )
    row_arrival = arrivals + row.to(gl.int64) * ARRIVAL_STRIDE
    row_cursor = row_arrival + ARRIVAL_STRIDE // 2
    row_keys = candidate_keys + row.to(gl.int64) * CAP
    row_slots = candidate_slots + row.to(gl.int64) * CAP
    buffered = gl.full([], 0, gl.int32)
    listed_count = gl.full([], 0, gl.int32)
    for tile in range(cta, row_tiles, participants):
        next_offsets, next_keys = _load_row_tile(
            row_logits, tile + participants, vector_end, value_layout, BLOCK_N
        )
        listed = (offsets < candidate_len) & (keys <= bound)
        ranks, tile_listed = _block_exclusive_ranks(listed.to(gl.int32), V)
        if buffered + tile_listed < CTA_CAP:
            # Positions, not slots: no tile waits on a block-table gather.
            # The last LDS slot takes the other lanes' stores.
            places = gl.where(listed, buffered + ranks, CTA_CAP - 1)
            shared_keys.scatter(keys.to(gl.int32, bitcast=True), places, axis=0)
            shared_slots.scatter(offsets, places, axis=0)
            buffered += tile_listed
        else:
            # A CTA past its LDS lists the rest directly.
            start = gl.atomic_add(
                row_cursor, tile_listed.to(gl.int64), sem="relaxed", scope="gpu"
            ).to(gl.int32)
            places = start + ranks
            stored = listed & (places < CAP)
            slots = _selected_index(
                block_table,
                req,
                block_table_cols,
                offsets,
                stored,
                page_size,
                EMIT_POSITIONS,
            )
            gl.amd.cdna4.buffer_store(
                keys.to(gl.int32, bitcast=True),
                row_keys,
                places,
                mask=stored,
                cache=".wt",
            )
            gl.amd.cdna4.buffer_store(
                slots, row_slots, places, mask=stored, cache=".wt"
            )
        listed_count += tile_listed
        offsets = next_offsets
        keys = next_keys
    if buffered > 0:
        flush_layout: gl.constexpr = _vector_layout(W, CTA_CAP // (64 * W))
        flush_ids = gl.arange(0, CTA_CAP, layout=flush_layout)
        flush_keys = shared_keys.load(flush_layout)
        # One block-table gather maps the CTA's listed positions to slots,
        # issued before the atomic reserving their places so both overlap.
        flush_slots = _selected_index(
            block_table,
            req,
            block_table_cols,
            shared_slots.load(flush_layout),
            flush_ids < buffered,
            page_size,
            EMIT_POSITIONS,
        )
        start = gl.atomic_add(
            row_cursor, buffered.to(gl.int64), sem="relaxed", scope="gpu"
        ).to(gl.int32)
        flushed = (flush_ids < buffered) & (start + flush_ids < CAP)
        gl.amd.cdna4.buffer_store(
            flush_keys, row_keys, start + flush_ids, mask=flushed, cache=".wt"
        )
        gl.amd.cdna4.buffer_store(
            flush_slots, row_slots, start + flush_ids, mask=flushed, cache=".wt"
        )
    # Write-through stores: arrival needs no writeback, only every wave's stores done.
    wait_vmem()
    gl.barrier()
    # The arrival also sums the listed keys above 16 bits.
    arrived = gl.atomic_add(
        row_arrival,
        1 + (listed_count.to(gl.int64) << 16),
        sem="relaxed",
        scope="gpu",
    )
    if (arrived & 0xFFFF).to(gl.int32) != participants - 1:
        return

    # Every CTA of the row has listed its keys and reserved its places.
    candidate_count = ((arrived >> 16) + listed_count).to(gl.int32)
    gl.store(row_arrival, 0)
    gl.store(row_cursor, 0)
    if (candidate_count >= topk) & (candidate_count <= CAP):
        list_layout: gl.constexpr = gl.BlockedLayout([4], [64], [W], [0])
        ids = gl.max_contiguous(
            gl.multiple_of(gl.arange(0, CAP, layout=list_layout), 4), 4
        )
        in_list = ids < candidate_count
        # Others' listed keys load past the caches.
        list_keys = gl.amd.cdna4.buffer_load(
            ptr=row_keys, offsets=ids, mask=in_list, other=0, cache=".cv"
        ).to(gl.uint32, bitcast=True)
        list_slots = gl.amd.cdna4.buffer_load(
            ptr=row_slots, offsets=ids, mask=in_list, other=0, cache=".cv"
        )
        # Every listed key is at most the bound.
        threshold, below, tied = _radix_select_candidates(
            list_keys,
            in_list,
            gl.full([], topk, gl.int32),
            bound,
            shared_histogram,
            histogram_zeros,
            list_layout,
            CAP,
            MAX_BUCKETS,
        )
        _emit_threshold_split(
            list_keys,
            list_slots,
            in_list,
            threshold,
            0,
            below,
            tied <= topk - below,
            row_out,
            4,
        )
    else:
        threshold, below, tied = _select_multi_cta_row(
            row_logits,
            block_table,
            req,
            block_table_cols,
            candidate_len,
            vector_end,
            shared_histogram,
            histogram_zeros,
            row_out,
            value_layout,
            page_size,
            topk,
            MAX_BUCKETS,
            BLOCK_N,
            EMIT_POSITIONS,
        )
    if tied > topk - below:
        if FLASHINFER_TIES:
            _emit_flashinfer_ties(
                row_logits, candidate_len, threshold, below, topk - below, row_out
            )
        else:
            gl.barrier()
            _emit_ties_in_listing_order(
                row_logits,
                block_table,
                req,
                block_table_cols,
                candidate_len,
                listing_tile_capacity,
                threshold,
                below,
                tied,
                shared_histogram,
                histogram_zeros,
                shared_keys,
                shared_slots,
                row_out,
                page_size,
                topk,
                MAX_BUCKETS,
                LISTING_BLOCK_N,
                LISTING_GRANULE,
                LISTING_TILE_GROUP,
                LISTING_CHUNK,
                LISTING_WARPS,
                TIE_LIST,
                EMIT_POSITIONS,
            )


@gluon.jit
def _popcount_u32(x):
    # LLVM folds this form into one v_bcnt_u32_b32.
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(gl.int32)


@gluon.jit(
    do_not_specialize=("block_table_cols",),
    do_not_specialize_on_alignment=("block_table", "row_starts", "row_ends"),
)
def _dsa_sort_topk_kernel(
    out,
    block_table,
    row_starts,
    row_ends,
    out_stride: gl.constexpr,
    block_table_cols,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    SEGMENT_WORDS: gl.constexpr,
):
    # Rewrites a row's selected token positions, in place, in ascending
    # order: as global slots for decode, as request-relative positions for
    # prefill. A position's output index is the count of selected positions
    # below it, read off a bitmap of the row's candidates, SEGMENT_WORDS * 32
    # at a time; entries past the row's count stay -1.
    W: gl.constexpr = gl.num_warps()
    V: gl.constexpr = SEGMENT_WORDS // (64 * W)
    SEGMENT: gl.constexpr = SEGMENT_WORDS * 32
    gl.static_assert(V * 64 * W == SEGMENT_WORDS, "one bitmap word set per lane")
    row = gl.program_id(0)
    if IS_DECODE:
        req, candidate_len = _multi_cta_decode_row(row, row_ends, q_len_per_req)
    else:
        req = row
        if row_starts is None:
            candidate_start = gl.full([], 0, gl.int32)
        else:
            candidate_start = gl.load(row_starts + row).to(gl.int32)
        candidate_len = gl.maximum(
            gl.load(row_ends + row).to(gl.int32) - candidate_start, 0
        )
    output_layout: gl.constexpr = _vector_layout(W, triton.cdiv(topk, 64 * W))
    word_layout: gl.constexpr = _vector_layout(W, V)
    row_out = out + row * out_stride
    positions = gl.load(row_out + gl.arange(0, topk, layout=output_layout))
    valid = positions >= 0
    if IS_DECODE:
        # Used only after the ranking, so the gather's latency hides behind it.
        indices = _physical_slots(
            block_table, req, block_table_cols, positions, valid, page_size
        )
    else:
        indices = positions
    output_index = gl.zeros_like(positions)
    bits = gl.allocate_shared_memory(
        gl.int32, [SEGMENT_WORDS], _flat_shared_layout(SEGMENT_WORDS)
    )
    words_below = gl.allocate_shared_memory(
        gl.int32, [SEGMENT_WORDS], _flat_shared_layout(SEGMENT_WORDS)
    )
    zeros = gl.zeros([SEGMENT_WORDS], gl.int32, layout=word_layout)
    emitted = gl.full([], 0, gl.int32)
    for segment_start in range(0, candidate_len, SEGMENT):
        local = positions - segment_start
        member = valid & (local >= 0) & (local < SEGMENT)
        word = gl.where(member, local >> 5, 0)
        bit = local & 31
        bits.store(zeros)
        gl.barrier()
        bits.atomic_scatter_or(1 << bit, word, axis=0, mask=member)
        gl.barrier()
        # Every word's count of set bits below it, in word order.
        below, segment_count = _block_exclusive_ranks(
            _popcount_u32(bits.load(word_layout).to(gl.uint32, bitcast=True)), V
        )
        words_below.store(below)
        gl.barrier()
        lower_bits = bits.gather(word, axis=0) & ((1 << bit) - 1)
        ranks = (
            emitted
            + words_below.gather(word, axis=0)
            + _popcount_u32(lower_bits.to(gl.uint32, bitcast=True))
        )
        output_index = gl.where(member, ranks, output_index)
        emitted += segment_count
        # The next segment reuses the bitmap.
        gl.barrier()
    gl.amd.cdna4.buffer_store(indices, row_out, output_index, mask=valid)


@gluon.jit
def _load_oneblock_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    offsets = tile_start + gl.arange(0, BLOCK_N, layout=value_layout)
    offsets = gl.max_contiguous(gl.multiple_of(offsets.to(gl.int32), 4), 4)
    if IS_TAIL:
        valid = offsets < candidate_len
        vector_mask = gl.max_constancy(offsets < vector_end, 4)
        values = gl.amd.cdna4.buffer_load(
            ptr=candidate_logits,
            offsets=offsets,
            mask=vector_mask,
            other=-float("inf"),
        )
        if vector_end < candidate_len:
            tail_mask = (offsets >= vector_end) & valid
            tail_values = gl.load(
                candidate_logits + offsets,
                mask=tail_mask,
                other=-float("inf"),
            )
            values = gl.where(tail_mask, tail_values, values)
    else:
        valid = gl.full([BLOCK_N], True, gl.int1, layout=value_layout)
        values = gl.amd.cdna4.buffer_load(
            ptr=candidate_logits,
            offsets=offsets,
        )
    return offsets, values, valid


@gluon.jit
def _histogram_slots(
    buckets,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HIST_COPIES: gl.constexpr,
):
    slots = buckets.to(gl.int32)
    if HIST_COPIES > 1:
        # Per-bucket HIST_COPIES counters stop crowded buckets serializing LDS atomics.
        load_elems: gl.constexpr = BLOCK_N // (64 * gl.num_warps())
        lane = gl.arange(0, BLOCK_N, layout=value_layout) // load_elems
        slots = slots * HIST_COPIES + lane % HIST_COPIES
    return slots


@gluon.jit
def _accumulate_oneblock_histogram_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    FIRST_PASS: gl.constexpr,
    IS_TAIL: gl.constexpr,
    HIST_COPIES: gl.constexpr = 1,
):
    _, values, valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        IS_TAIL,
    )
    keys = _fp32_to_topk_key(values)
    if FIRST_PASS:
        prefix_match = valid
    else:
        prefix_match = valid & ((keys >> (shift + radix_bits)) == prefix)
    buckets = (keys >> shift) & ((1 << radix_bits) - 1)
    shared_histogram.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        _histogram_slots(buckets, value_layout, BLOCK_N, HIST_COPIES),
        axis=0,
        mask=prefix_match,
    )


@gluon.jit
def _accumulate_oneblock_histogram_tile_pair(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    prefix,
    shared_histogram,
    shift: gl.constexpr,
    radix_bits: gl.constexpr,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    FIRST_PASS: gl.constexpr,
    HIST_COPIES: gl.constexpr = 1,
):
    _, first_values, first_valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        False,
    )
    _, second_values, second_valid = _load_oneblock_tile(
        candidate_logits,
        tile_start + BLOCK_N,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        False,
    )
    first_keys = _fp32_to_topk_key(first_values)
    second_keys = _fp32_to_topk_key(second_values)
    if FIRST_PASS:
        first_match = first_valid
        second_match = second_valid
    else:
        prefix_shift = shift + radix_bits
        first_match = first_valid & ((first_keys >> prefix_shift) == prefix)
        second_match = second_valid & ((second_keys >> prefix_shift) == prefix)
    bucket_mask: gl.constexpr = (1 << radix_bits) - 1
    first_buckets = _histogram_slots(
        (first_keys >> shift) & bucket_mask, value_layout, BLOCK_N, HIST_COPIES
    )
    second_buckets = _histogram_slots(
        (second_keys >> shift) & bucket_mask, value_layout, BLOCK_N, HIST_COPIES
    )
    pair_buckets = gl.join(first_buckets, second_buckets).reshape([2 * BLOCK_N])
    pair_match = gl.join(first_match, second_match).reshape([2 * BLOCK_N])
    pair_updates = gl.join(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
    ).reshape([2 * BLOCK_N])
    shared_histogram.atomic_scatter_add(
        pair_updates,
        pair_buckets.to(gl.int32),
        axis=0,
        mask=pair_match,
    )


@gluon.jit
def _emit_oneblock_topk_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    candidate_start,
    prefix,
    count_greater,
    remaining,
    shared_output_counters,
    row_out,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PREFIX_SHIFT: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    offsets, values, valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        IS_TAIL,
    )
    keys = _fp32_to_topk_key(values)
    compared_keys = keys if PREFIX_SHIFT == 0 else keys >> PREFIX_SHIFT
    greater_mask = valid & (compared_keys < prefix)
    equal_mask = valid & (compared_keys == prefix)
    reservation_mask = greater_mask | equal_mask
    reservation_counter = gl.where(greater_mask, 0, 1).to(gl.int32)
    reservation = shared_output_counters.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        reservation_counter,
        axis=0,
        mask=reservation_mask,
    )
    greater_position = reservation
    equal_rank = reservation
    equal_position = count_greater + equal_rank
    greater_write = greater_mask
    equal_write = equal_mask & (equal_rank < remaining)
    logical_offsets = candidate_start + offsets.to(gl.int32)

    gl.store(
        row_out + greater_position,
        logical_offsets,
        mask=greater_write,
    )
    gl.store(
        row_out + equal_position,
        logical_offsets,
        mask=equal_write,
    )


@gluon.jit
def _emit_oneblock_ties_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    candidate_start,
    prefix,
    shared_output_counters,
    shared_tie_keys,
    shared_tie_offsets,
    row_out,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PREFIX_SHIFT: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    # _emit_oneblock_topk_tile, but threshold-prefix ties go to the LDS tie buffers.
    offsets, values, valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        IS_TAIL,
    )
    keys = _fp32_to_topk_key(values)
    compared_keys = keys >> PREFIX_SHIFT
    greater_mask = valid & (compared_keys < prefix)
    equal_mask = valid & (compared_keys == prefix)
    reservation = shared_output_counters.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        gl.where(greater_mask, 0, 1).to(gl.int32),
        axis=0,
        mask=greater_mask | equal_mask,
    )
    logical_offsets = candidate_start + offsets.to(gl.int32)
    gl.store(
        row_out + reservation,
        logical_offsets,
        mask=greater_mask,
    )
    shared_tie_keys.atomic_scatter_xchg(keys, reservation, axis=0, mask=equal_mask)
    shared_tie_offsets.atomic_scatter_xchg(
        logical_offsets, reservation, axis=0, mask=equal_mask
    )


@gluon.jit
def _resolve_oneblock_ties(
    shared_tie_keys,
    shared_tie_offsets,
    tie_count,
    count_greater,
    remaining,
    row_out,
    TIE_CAP: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
):
    # Rank ties by key, then buffer order (or _flashinfer_tie_order); emit
    # `remaining` of them after count_greater.
    gl.static_assert(TIE_CAP == 64, "the tie ranking layout covers 64 candidates")
    tie_layout: gl.constexpr = gl.BlockedLayout(
        [1, triton.cdiv(64, 4 * (gl.num_warps() // 4))],
        [16, 4],
        [4, gl.num_warps() // 4],
        [1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, tie_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, tie_layout)
    own = gl.arange(0, TIE_CAP, layout=row_layout)
    other = gl.arange(0, TIE_CAP, layout=col_layout)
    own_keys = shared_tie_keys.load(row_layout)
    other_keys = shared_tie_keys.load(col_layout)
    own_order = own
    other_order = other
    if FLASHINFER_TIES:
        own_order = _flashinfer_tie_order(shared_tie_offsets.load(row_layout))
        other_order = _flashinfer_tie_order(shared_tie_offsets.load(col_layout))
    ranked_before = (other[None, :] < tie_count) & (
        (other_keys[None, :] < own_keys[:, None])
        | (
            (other_keys[None, :] == own_keys[:, None])
            & (other_order[None, :] < own_order[:, None])
        )
    )
    rank = gl.sum(ranked_before.to(gl.int32), axis=1)
    gl.store(
        row_out + count_greater + rank,
        shared_tie_offsets.load(row_layout),
        mask=(own < tie_count) & (rank < remaining),
    )


@gluon.jit
def _accumulate_compact_final_histogram_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    candidate_start,
    prefix,
    shared_histogram,
    shared_output_counters,
    shared_compact_keys,
    shared_compact_offsets,
    row_out,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    RADIX_BITS: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    offsets, values, valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        IS_TAIL,
    )
    keys = _fp32_to_topk_key(values)
    high_prefix = keys >> RADIX_BITS
    prefix_match = valid & (high_prefix == prefix)
    buckets = keys & ((1 << RADIX_BITS) - 1)
    shared_histogram.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        buckets.to(gl.int32),
        axis=0,
        mask=prefix_match,
    )

    definite_winner = valid & (high_prefix < prefix)
    reservation_mask = definite_winner | prefix_match
    reservation_counter = gl.where(definite_winner, 0, 2).to(gl.int32)
    reservation = shared_output_counters.atomic_scatter_add(
        gl.full([BLOCK_N], 1, gl.int32, layout=value_layout),
        reservation_counter,
        axis=0,
        mask=reservation_mask,
    )
    logical_offsets = candidate_start + offsets.to(gl.int32)
    shared_compact_keys.atomic_scatter_xchg(
        keys,
        reservation,
        axis=0,
        mask=prefix_match,
    )
    shared_compact_offsets.atomic_scatter_xchg(
        logical_offsets,
        reservation,
        axis=0,
        mask=prefix_match,
    )

    gl.store(
        row_out + reservation,
        logical_offsets,
        mask=definite_winner,
    )


@gluon.jit
def _emit_compact_final_topk(
    shared_compact_keys,
    shared_compact_offsets,
    compact_count,
    prefix,
    count_greater,
    remaining,
    shared_output_counters,
    row_out,
    topk: gl.constexpr,
    output_layout: gl.constexpr,
):
    compact_positions = gl.arange(0, topk, layout=output_layout)
    valid = compact_positions < compact_count
    keys = shared_compact_keys.load(output_layout)
    logical_offsets = shared_compact_offsets.load(output_layout)
    greater_mask = valid & (keys < prefix)
    equal_mask = valid & (keys == prefix)
    reservation_mask = greater_mask | equal_mask
    reservation_counter = gl.where(greater_mask, 0, 1).to(gl.int32)
    reservation = shared_output_counters.atomic_scatter_add(
        gl.full([topk], 1, gl.int32, layout=output_layout),
        reservation_counter,
        axis=0,
        mask=reservation_mask,
    )
    greater_position = reservation
    equal_rank = reservation
    equal_position = count_greater + equal_rank
    greater_write = greater_mask
    equal_write = equal_mask & (equal_rank < remaining)

    gl.store(
        row_out + greater_position,
        logical_offsets,
        mask=greater_write,
    )
    gl.store(
        row_out + equal_position,
        logical_offsets,
        mask=equal_write,
    )


@gluon.jit
def _write_candidates(row_out, row, scores, score_stride, indices, positions, values):
    if scores is None:
        # Prefill exchanges packed records. Write each position and its
        # FP32 score as an interleaved pair, without a later stack.
        WIDTH: gl.constexpr = 2 * indices.shape[0]
        records = gl.join(positions, values.to(gl.int32, bitcast=True)).reshape([WIDTH])
        gl.store(row_out + gl.arange(0, WIDTH, layout=records.type.layout), records)
    else:
        gl.store(row_out + indices, positions)
        gl.store(scores + row.to(gl.int64) * score_stride + indices, values)


@gluon.jit
def _emit_oneblock_candidates(
    row_out,
    row,
    candidate_logits,
    candidate_pages,
    candidate_scores,
    candidate_page_stride,
    candidate_score_stride,
    output_layout: gl.constexpr,
    topk: gl.constexpr,
    CANDIDATE_PAGE: gl.constexpr,
):
    """Replace a row's selected offsets with their logical positions through
    the row's compact page table ``candidate_pages`` and store their scores,
    as ``gather_index_candidates`` does: ``-1`` and ``-inf`` where an offset
    is empty or its score is not above ``-inf``."""
    # ``out`` was just written by other waves: every wave's stores land
    # before any reads them back.
    wait_vmem()
    gl.barrier()
    output_offsets = gl.arange(0, topk, layout=output_layout)
    offsets = gl.load(row_out + output_offsets)
    if candidate_scores is None:
        # Writing interleaved records reuses other waves' offset storage.
        wait_vmem()
        gl.barrier()
    valid = offsets >= 0
    score = gl.load(candidate_logits + offsets, mask=valid, other=-float("inf"))
    page = gl.load(
        candidate_pages
        + row.to(gl.int64) * candidate_page_stride
        + offsets // CANDIDATE_PAGE,
        mask=valid,
        other=-1,
    )
    valid = valid & (score > -float("inf"))
    _write_candidates(
        row_out,
        row,
        candidate_scores,
        candidate_score_stride,
        output_offsets,
        gl.where(valid, page * CANDIDATE_PAGE + offsets % CANDIDATE_PAGE, -1),
        gl.where(valid, score, -float("inf")),
    )


@gluon.jit
def _load_candidate_vectors(candidate_logits, offsets, vector_end):
    # The caller checks for whole 4-vectors per row before rounding up
    # vector_end. Lanes past candidate_len never vote or enter the selection.
    return gl.amd.cdna4.buffer_load(
        ptr=candidate_logits,
        offsets=offsets,
        mask=gl.max_constancy(offsets < vector_end, 4),
        other=-float("inf"),
    )


@gluon.jit
def _try_compact_candidates(
    candidate_logits,
    candidate_len,
    vector_end,
    shared_histogram,
    counters,
    row_out,
    row,
    pages,
    scores,
    page_stride,
    score_stride,
    PAGE: gl.constexpr,
):
    """Select top-2048 candidates via a 16-bit prefix and two scans.
    Fall back to the ordinary radix passes on an ambiguous or crowded bin.
    """
    gl.static_assert(gl.num_warps() == 16, "one workgroup of 1024 threads")
    K: gl.constexpr = 2048
    BLOCK: gl.constexpr = 8192
    tile_layout: gl.constexpr = _vector_layout(gl.num_warps(), 8)
    layout: gl.constexpr = _vector_layout(gl.num_warps(), 2)
    packed = gl.allocate_shared_memory(
        gl.uint64,
        [2 * K],
        gl.PaddedSharedLayout.with_identity_for([[2 * K, 1]], [2 * K], [0]),
    )
    # Give each sign 2048 bins for the ordered keys' top 16 bits around
    # unit magnitude (128 bins per exponent). Distribute the two tails
    # over 64 bins each to spread out e.g. zeros. For every interior bin,
    # membership and the count below it are exact even after this folding.
    BASE: gl.constexpr = 0x3C00
    ones = gl.full([BLOCK], 1, gl.int32, layout=tile_layout)
    for tile in range(0, candidate_len, BLOCK):
        offsets = tile + gl.arange(0, BLOCK, layout=tile_layout)
        valid = offsets < candidate_len
        values = _load_candidate_vectors(candidate_logits, offsets, vector_end)
        key = _fp32_to_topk_key(values)
        hi = ((key >> 16) & 0x7FFF).to(gl.int32)
        lane = (offsets // 8) % 64
        bucket = gl.minimum(gl.maximum(hi - BASE, lane), 1984 + lane)
        bucket += (key >> 31).to(gl.int32) * 2048
        shared_histogram.atomic_scatter_add(
            ones, bucket * 2 + (lane % 2), axis=0, mask=valid
        )
    copies = shared_histogram.load(tile_layout).reshape([4096, 2])
    shared_histogram.slice(0, 4096).store(
        gl.convert_layout(gl.sum(copies, axis=1), _vector_layout(gl.num_warps(), 4))
    )
    selected, below, count = _select_shared_digit(shared_histogram, K, 4096)
    interior = (selected % 2048 >= 64) & (selected % 2048 < 1984)
    fits = interior & (count <= K)
    if fits:
        prefix = ((selected % 2048 + BASE) | ((selected // 2048) << 15)).to(gl.uint32)
        # First half of LDS holds guaranteed winners. The second holds the
        # threshold bin. Keep each score and its original column together.
        for tile in range(0, candidate_len, BLOCK):
            offsets = tile + gl.arange(0, BLOCK, layout=tile_layout)
            valid = offsets < candidate_len
            values = _load_candidate_vectors(candidate_logits, offsets, vector_end)
            high = _fp32_to_topk_key(values) >> 16
            keep = valid & (high <= prefix)
            half = (high == prefix).to(gl.int32)
            place = counters.atomic_scatter_add(ones, half, axis=0, mask=keep)
            bits = values.to(gl.uint32, bitcast=True)
            pairs = (bits.to(gl.uint64) << 32) | offsets.to(gl.uint64)
            packed.atomic_scatter_xchg(pairs, half * K + place, axis=0, mask=keep)

        pairs = packed.slice(K, K).load(layout)
        keys = _fp32_to_topk_key(
            (pairs >> 32).to(gl.uint32).to(gl.float32, bitcast=True)
        )
        indices = gl.arange(0, K, layout=layout)
        valid = indices < count
        # Finish the exact FP32 cutoff, eight bits per wave-local selection.
        need = K - below
        threshold = prefix
        vote = gl.full([K], 1, gl.int32, layout=layout)
        for shift in gl.static_range(8, -1, -8):
            shared_histogram.slice(0, 256).store(
                gl.zeros([256], gl.int32, layout=layout)
            )
            digit = ((keys >> shift) & 255).to(gl.int32)
            match = valid
            if shift == 0:
                match = valid & ((keys >> 8) == threshold)
            shared_histogram.atomic_scatter_add(vote, digit, axis=0, mask=match)
            winner, lower, _ = _select_bins_in_wave(
                _load_wave_bins(shared_histogram.slice(0, 256), 4), need
            )
            threshold = (threshold << 8) | winner.to(gl.uint32)
            need -= lower

        # Finish the first half with all other winners and exactly the
        # remaining quota of ties. Arrival order is unspecified for this op.
        counters.store(gl.zeros([2], gl.int32, layout=layout))
        better = valid & (keys < threshold)
        tie = valid & (keys == threshold)
        place = counters.atomic_scatter_add(
            vote, tie.to(gl.int32), axis=0, mask=better | tie
        )
        dest = gl.where(better, below + place, K - need + place)
        packed.atomic_scatter_xchg(
            pairs, dest, axis=0, mask=better | (tie & (place < need))
        )

        winners = packed.slice(0, K).load(layout)
        offsets = winners.to(gl.int32)
        score = (winners >> 32).to(gl.uint32).to(gl.float32, bitcast=True)
        page = gl.load(pages + row.to(gl.int64) * page_stride + offsets // PAGE)
        valid = score > -float("inf")
        _write_candidates(
            row_out,
            row,
            scores,
            score_stride,
            indices,
            gl.where(valid, page * PAGE + offsets % PAGE, -1),
            gl.where(valid, score, -float("inf")),
        )
    return fits


def _oneblock_topk_launch_metadata(grid, kernel, args):
    # Row lengths and whether a row needs the full radix passes are on
    # device. Report the capacity explicitly, not as bytes transferred.
    return {
        "name": (
            f"{kernel.name} [rows={grid[0]}, capacity={args['logits'].shape[1]}, "
            f"topk={args['topk']}, candidate_page={args['CANDIDATE_PAGE']}]"
        )
    }


# Prefill slices the row metadata at any row; see _dsa_persistent_radix_topk_kernel.
@gluon.jit(
    launch_metadata=_oneblock_topk_launch_metadata,
    do_not_specialize=(
        "block_table",
        "row_starts",
        "row_ends",
        "lens_out",
        "logits_stride",
        "block_table_cols",
        "candidate_page_stride",
        "candidate_score_stride",
    ),
)
def _dsa_oneblock_manual_radix_topk_kernel(
    logits,
    block_table,
    row_starts,
    row_ends,
    out,
    lens_out,
    logits_stride,
    out_stride: gl.constexpr,
    block_table_cols,
    page_size: gl.constexpr,
    topk: gl.constexpr,
    q_len_per_req: gl.constexpr,
    IS_DECODE: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
    RADIX0_BITS: gl.constexpr,
    RADIX1_BITS: gl.constexpr,
    RADIX2_BITS: gl.constexpr,
    MAX_BUCKETS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    COMPACT_FINAL_BLOCK_N: gl.constexpr,
    USE_COMPACT_FINAL: gl.constexpr,
    ALIGNED_ROWS: gl.constexpr,
    HIST_COPIES: gl.constexpr = 1,
    TIE_CAP: gl.constexpr = 0,
    # With CANDIDATE_PAGE, ``out`` ends as the selected columns' logical
    # positions through ``candidate_pages`` and ``candidate_scores`` holds
    # their scores, or out interleaves both when candidate_scores
    # is None (see _write_candidates).
    candidate_pages=None,
    candidate_scores=None,
    candidate_page_stride=0,
    candidate_score_stride=0,
    CANDIDATE_PAGE: gl.constexpr = 0,
):
    gl.static_assert(
        CANDIDATE_PAGE == 0
        or not (IS_DECODE or EMIT_POSITIONS or FLASHINFER_TIES or TIE_CAP > 0),
        "candidates map the logical columns of a row-bounded selection",
    )
    gl.static_assert(
        HIST_COPIES == 1 or not USE_COMPACT_FINAL,
        "the compact final pass keeps a single histogram copy",
    )
    gl.static_assert(
        TIE_CAP == 0 or not USE_COMPACT_FINAL,
        "the compact final pass resolves its own threshold bucket",
    )
    row = gl.program_id(0)
    # In int64: rows times the output stride can pass 2**31.
    row_out = out + row.to(gl.int64) * out_stride
    value_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        LOAD_ELEMS,
    )
    histogram_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        triton.cdiv(MAX_BUCKETS, 64 * gl.num_warps()),
    )
    group_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        triton.cdiv(MAX_BUCKETS // 2, 64 * gl.num_warps()),
    )
    output_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        triton.cdiv(topk, 64 * gl.num_warps()),
    )
    if USE_COMPACT_FINAL:
        compact_final_layout: gl.constexpr = _vector_layout(
            gl.num_warps(),
            triton.cdiv(COMPACT_FINAL_BLOCK_N, 64 * gl.num_warps()),
        )
    HIST_SLOTS: gl.constexpr = MAX_BUCKETS * HIST_COPIES
    slots_layout: gl.constexpr = _vector_layout(
        gl.num_warps(),
        triton.cdiv(HIST_SLOTS, 64 * gl.num_warps()),
    )
    shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HIST_SLOTS, 1]],
        [HIST_SLOTS],
        [0],
    )
    slot_zeros = gl.zeros([HIST_SLOTS], gl.int32, layout=slots_layout)
    histogram_zeros = gl.zeros([MAX_BUCKETS], gl.int32, layout=histogram_layout)
    shared_histogram = gl.allocate_shared_memory(
        gl.int32,
        [HIST_SLOTS],
        shared_layout,
    )
    output_counter_count: gl.constexpr = 4 if USE_COMPACT_FINAL else 2
    output_counter_layout: gl.constexpr = _vector_layout(gl.num_warps(), 1)
    output_counter_shared_layout: gl.constexpr = (
        gl.PaddedSharedLayout.with_identity_for(
            [[output_counter_count, 1]], [output_counter_count], [0]
        )
    )
    output_counter_zeros = gl.zeros(
        [output_counter_count], gl.int32, layout=output_counter_layout
    )
    shared_output_counters = gl.allocate_shared_memory(
        gl.int32,
        [output_counter_count],
        output_counter_shared_layout,
    )
    if TIE_CAP > 0:
        tie_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[TIE_CAP, 1]],
            [TIE_CAP],
            [0],
        )
        shared_tie_keys = gl.allocate_shared_memory(
            gl.uint32,
            [TIE_CAP],
            tie_shared_layout,
        )
        shared_tie_offsets = gl.allocate_shared_memory(
            gl.int32,
            [TIE_CAP],
            tie_shared_layout,
        )
    if USE_COMPACT_FINAL:
        compact_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[topk, 1]],
            [topk],
            [0],
        )
        shared_compact_keys = gl.allocate_shared_memory(
            gl.uint32,
            [topk],
            compact_shared_layout,
        )
        shared_compact_offsets = gl.allocate_shared_memory(
            gl.int32,
            [topk],
            compact_shared_layout,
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

    row_offset = row.to(gl.int64) * logits_stride
    if ALIGNED_ROWS:
        # Unspecialized logits_stride hides the 16-byte alignment dwordx4 loads need.
        row_offset = gl.multiple_of(row_offset, 4)
    candidate_logits = logits + row_offset + candidate_start
    if EMIT_POSITIONS:
        candidate_start = gl.full([], 0, gl.int32)
    if candidate_len <= topk:
        valid = output_offsets < candidate_len
        logical_offsets = candidate_start + output_offsets.to(gl.int32)
        if IS_DECODE and not EMIT_POSITIONS:
            block_idx = logical_offsets // page_size
            block_offset = logical_offsets - block_idx * page_size
            page = gl.load(
                block_table + req * block_table_cols + block_idx,
                mask=valid & (block_idx < block_table_cols),
                other=0,
            ).to(gl.int32)
            indices = page * page_size + block_offset
        else:
            indices = logical_offsets
        gl.store(
            row_out + output_offsets,
            gl.where(valid, indices, -1),
        )
        if CANDIDATE_PAGE > 0:
            _emit_oneblock_candidates(
                row_out,
                row,
                candidate_logits,
                candidate_pages,
                candidate_scores,
                candidate_page_stride,
                candidate_score_stride,
                output_layout,
                topk,
                CANDIDATE_PAGE,
            )
        return

    shared_histogram.store(slot_zeros)
    shared_output_counters.store(output_counter_zeros)

    if ALIGNED_ROWS:
        # Aligned rows hold whole pages, so rounding up to a 4-vector stays in the row.
        vector_end = gl.cdiv(candidate_len, 4) * 4
    else:
        vector_end = (candidate_len // 4) * 4
    if CANDIDATE_PAGE > 0 and topk == 2048:
        gl.static_assert(MAX_BUCKETS == 4096 and HIST_COPIES == 2)
        # Only round up the live length for aligned, whole-vector rows.
        # logits_stride is the contiguous row width here, even for one row.
        if (logits_stride % 4 == 0) & ((logits.to(gl.uint64) & 15) == 0):
            if _try_compact_candidates(
                logits + gl.multiple_of(row_offset, 4),
                candidate_len,
                gl.cdiv(candidate_len, 4) * 4,
                shared_histogram,
                shared_output_counters,
                row_out,
                row,
                candidate_pages,
                candidate_scores,
                candidate_page_stride,
                candidate_score_stride,
                CANDIDATE_PAGE,
            ):
                return
            shared_histogram.store(slot_zeros)

    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], topk, gl.int32)
    if USE_COMPACT_FINAL:
        compact_count = candidate_len
    bucket_offsets = gl.arange(0, MAX_BUCKETS, layout=histogram_layout)

    for pass_index in gl.static_range(3):
        radix_bits = RADIX0_BITS
        shift = 32 - RADIX0_BITS
        if pass_index == 1:
            radix_bits = RADIX1_BITS
            shift = 32 - RADIX0_BITS - RADIX1_BITS
        elif pass_index == 2:
            radix_bits = RADIX2_BITS
            shift = 0

        # Later passes see one bucket's spread-out digits; only pass one needs copies.
        pass_copies = HIST_COPIES if pass_index == 0 else 1
        if pass_index != 0:
            shared_histogram.slice(0, MAX_BUCKETS).store(histogram_zeros)

        full_end = candidate_len & -BLOCK_N
        if USE_COMPACT_FINAL and pass_index == 2:
            if compact_count <= topk:
                compact_full_end = candidate_len & -COMPACT_FINAL_BLOCK_N
                for tile_start in range(0, compact_full_end, COMPACT_FINAL_BLOCK_N):
                    _accumulate_compact_final_histogram_tile(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        candidate_start,
                        prefix,
                        shared_histogram,
                        shared_output_counters,
                        shared_compact_keys,
                        shared_compact_offsets,
                        row_out,
                        compact_final_layout,
                        COMPACT_FINAL_BLOCK_N,
                        radix_bits,
                        False,
                    )
                if compact_full_end < candidate_len:
                    _accumulate_compact_final_histogram_tile(
                        candidate_logits,
                        compact_full_end,
                        candidate_len,
                        vector_end,
                        candidate_start,
                        prefix,
                        shared_histogram,
                        shared_output_counters,
                        shared_compact_keys,
                        shared_compact_offsets,
                        row_out,
                        compact_final_layout,
                        COMPACT_FINAL_BLOCK_N,
                        radix_bits,
                        True,
                    )
            else:
                for tile_start in range(0, full_end, BLOCK_N):
                    _accumulate_oneblock_histogram_tile(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        prefix,
                        shared_histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        False,
                        False,
                    )
                if full_end < candidate_len:
                    _accumulate_oneblock_histogram_tile(
                        candidate_logits,
                        full_end,
                        candidate_len,
                        vector_end,
                        prefix,
                        shared_histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        False,
                        True,
                    )
        else:
            if not USE_COMPACT_FINAL:
                paired_end = candidate_len & -(2 * BLOCK_N)
                for tile_start in range(0, paired_end, 2 * BLOCK_N):
                    _accumulate_oneblock_histogram_tile_pair(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        prefix,
                        shared_histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        pass_index == 0,
                        pass_copies,
                    )
                for tile_start in range(paired_end, full_end, BLOCK_N):
                    _accumulate_oneblock_histogram_tile(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        prefix,
                        shared_histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        pass_index == 0,
                        False,
                        pass_copies,
                    )
            else:
                for tile_start in range(0, full_end, BLOCK_N):
                    _accumulate_oneblock_histogram_tile(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        prefix,
                        shared_histogram,
                        shift,
                        radix_bits,
                        value_layout,
                        BLOCK_N,
                        pass_index == 0,
                        False,
                    )
            if full_end < candidate_len:
                _accumulate_oneblock_histogram_tile(
                    candidate_logits,
                    full_end,
                    candidate_len,
                    vector_end,
                    prefix,
                    shared_histogram,
                    shift,
                    radix_bits,
                    value_layout,
                    BLOCK_N,
                    pass_index == 0,
                    True,
                    pass_copies,
                )

        if pass_copies == 1:
            counts = shared_histogram.slice(0, MAX_BUCKETS).load(histogram_layout)
        else:
            copies = shared_histogram.load(slots_layout).reshape(
                [MAX_BUCKETS, HIST_COPIES]
            )
            counts = gl.convert_layout(gl.sum(copies, axis=1), histogram_layout)
        count_pairs = counts.reshape([MAX_BUCKETS // 2, 2])
        count_low, count_high = gl.split(count_pairs)
        count_low = gl.convert_layout(count_low, group_layout)
        count_high = gl.convert_layout(count_high, group_layout)
        group_counts = count_low + count_high
        group_cumulative = gl.cumsum(group_counts, 0)
        group_greater = group_cumulative - group_counts
        selected_group = (group_greater < remaining) & (group_cumulative >= remaining)
        bucket_pairs = bucket_offsets.reshape([MAX_BUCKETS // 2, 2])
        bucket_low, bucket_high = gl.split(bucket_pairs)
        bucket_low = gl.convert_layout(bucket_low, group_layout)
        bucket_high = gl.convert_layout(bucket_high, group_layout)
        select_low = group_greater + count_low >= remaining
        group_bucket = gl.where(select_low, bucket_low, bucket_high)
        group_selected_greater = group_greater + gl.where(select_low, 0, count_low)
        if pass_index == 1 or (FLASHINFER_TIES and pass_index == 2):
            group_selected_count = gl.where(select_low, count_low, count_high)
        # Only one group is selected, so packed sums publish all fields in one reduction.
        if (pass_index == 1 and USE_COMPACT_FINAL) or (
            FLASHINFER_TIES and pass_index == 2
        ):
            packed_selection = (
                group_bucket.to(gl.uint64)
                | (group_selected_greater.to(gl.uint64) << 12)
                | (group_selected_count.to(gl.uint64) << 23)
            )
            selected = gl.sum(gl.where(selected_group, packed_selection, 0), axis=0)
            selected_bucket_count = (selected >> 23).to(gl.int32)
        else:
            packed_selection = group_bucket.to(gl.uint32) | (
                group_selected_greater.to(gl.uint32) << 12
            )
            if pass_index == 1 and not USE_COMPACT_FINAL:
                selected_bucket_complete = group_selected_count == (
                    remaining - group_selected_greater
                )
                packed_selection |= selected_bucket_complete.to(gl.uint32) << 23
            selected = gl.sum(gl.where(selected_group, packed_selection, 0), axis=0)
        selected_bucket = (selected & 0xFFF).to(gl.int32)
        selected_greater = ((selected >> 12) & 0x7FF).to(gl.int32)
        prefix = (prefix << radix_bits) | selected_bucket.to(gl.uint32)
        remaining -= selected_greater
        if not USE_COMPACT_FINAL and pass_index == 1:
            pass1_complete = ((selected >> 23) & 1) != 0
            if TIE_CAP > 0 and not pass1_complete:
                tie_count = gl.sum(
                    gl.where(bucket_offsets == selected_bucket, counts, 0), axis=0
                )
                if tie_count <= TIE_CAP:
                    # Few ties: rank them in LDS instead of a third pass over the row.
                    count_greater = topk - remaining
                    emit_full_end = candidate_len & -BLOCK_N
                    for tile_start in range(0, emit_full_end, BLOCK_N):
                        _emit_oneblock_ties_tile(
                            candidate_logits,
                            tile_start,
                            candidate_len,
                            vector_end,
                            candidate_start,
                            prefix,
                            shared_output_counters,
                            shared_tie_keys,
                            shared_tie_offsets,
                            row_out,
                            value_layout,
                            BLOCK_N,
                            shift,
                            False,
                        )
                    if emit_full_end < candidate_len:
                        _emit_oneblock_ties_tile(
                            candidate_logits,
                            emit_full_end,
                            candidate_len,
                            vector_end,
                            candidate_start,
                            prefix,
                            shared_output_counters,
                            shared_tie_keys,
                            shared_tie_offsets,
                            row_out,
                            value_layout,
                            BLOCK_N,
                            shift,
                            True,
                        )
                    _resolve_oneblock_ties(
                        shared_tie_keys,
                        shared_tie_offsets,
                        tie_count,
                        count_greater,
                        remaining,
                        row_out,
                        TIE_CAP,
                        FLASHINFER_TIES,
                    )
                    if not EMIT_POSITIONS:
                        # Other threads wrote `out`; the compiler orders only LDS hazards.
                        gl.barrier()
                        logical_offsets = gl.load(
                            row_out + output_offsets,
                        ).to(gl.int32)
                        block_idx = logical_offsets // page_size
                        block_offset = logical_offsets - block_idx * page_size
                        page = gl.load(
                            block_table + req * block_table_cols + block_idx,
                            mask=block_idx < block_table_cols,
                            other=0,
                        ).to(gl.int32)
                        gl.store(
                            row_out + output_offsets,
                            page * page_size + block_offset,
                        )
                    return
            if pass1_complete:
                count_greater = topk - remaining
                emit_full_end = candidate_len & -BLOCK_N
                for tile_start in range(0, emit_full_end, BLOCK_N):
                    _emit_oneblock_topk_tile(
                        candidate_logits,
                        tile_start,
                        candidate_len,
                        vector_end,
                        candidate_start,
                        prefix,
                        count_greater,
                        remaining,
                        shared_output_counters,
                        row_out,
                        value_layout,
                        BLOCK_N,
                        shift,
                        False,
                    )
                if emit_full_end < candidate_len:
                    _emit_oneblock_topk_tile(
                        candidate_logits,
                        emit_full_end,
                        candidate_len,
                        vector_end,
                        candidate_start,
                        prefix,
                        count_greater,
                        remaining,
                        shared_output_counters,
                        row_out,
                        value_layout,
                        BLOCK_N,
                        shift,
                        True,
                    )

                if IS_DECODE and not EMIT_POSITIONS:
                    # ``out`` was just written by other threads; the
                    # compiler only orders shared-memory hazards.
                    gl.barrier()
                    logical_offsets = gl.load(
                        row_out + output_offsets,
                    ).to(gl.int32)
                    block_idx = logical_offsets // page_size
                    block_offset = logical_offsets - block_idx * page_size
                    page = gl.load(
                        block_table + req * block_table_cols + block_idx,
                        mask=block_idx < block_table_cols,
                        other=0,
                    ).to(gl.int32)
                    gl.store(
                        row_out + output_offsets,
                        page * page_size + block_offset,
                    )
                if CANDIDATE_PAGE > 0:
                    _emit_oneblock_candidates(
                        row_out,
                        row,
                        candidate_logits,
                        candidate_pages,
                        candidate_scores,
                        candidate_page_stride,
                        candidate_score_stride,
                        output_layout,
                        topk,
                        CANDIDATE_PAGE,
                    )
                return
        if USE_COMPACT_FINAL and pass_index == 1:
            compact_count = selected_bucket_count

    count_greater = topk - remaining
    tie_places = remaining
    if FLASHINFER_TIES:
        # The last pass counted the keys equal to the 32-bit threshold. When
        # more tie than places are left, none emit here; the recovery picks them.
        tied = selected_bucket_count
        tie_places = gl.where(tied > remaining, 0, remaining)
    if USE_COMPACT_FINAL:
        if compact_count <= topk:
            _emit_compact_final_topk(
                shared_compact_keys,
                shared_compact_offsets,
                compact_count,
                prefix,
                count_greater,
                tie_places,
                shared_output_counters,
                row_out,
                topk,
                output_layout,
            )
            if FLASHINFER_TIES:
                if tied > remaining:
                    _emit_flashinfer_ties(
                        candidate_logits,
                        candidate_len,
                        prefix,
                        count_greater,
                        remaining,
                        row_out,
                    )
            if CANDIDATE_PAGE > 0:
                _emit_oneblock_candidates(
                    row_out,
                    row,
                    candidate_logits,
                    candidate_pages,
                    candidate_scores,
                    candidate_page_stride,
                    candidate_score_stride,
                    output_layout,
                    topk,
                    CANDIDATE_PAGE,
                )
            return

    full_end = candidate_len & -BLOCK_N
    for tile_start in range(0, full_end, BLOCK_N):
        _emit_oneblock_topk_tile(
            candidate_logits,
            tile_start,
            candidate_len,
            vector_end,
            candidate_start,
            prefix,
            count_greater,
            tie_places,
            shared_output_counters,
            row_out,
            value_layout,
            BLOCK_N,
            0,
            False,
        )
    if full_end < candidate_len:
        _emit_oneblock_topk_tile(
            candidate_logits,
            full_end,
            candidate_len,
            vector_end,
            candidate_start,
            prefix,
            count_greater,
            tie_places,
            shared_output_counters,
            row_out,
            value_layout,
            BLOCK_N,
            0,
            True,
        )

    if IS_DECODE and not EMIT_POSITIONS:
        # ``out`` was just written by other threads; the compiler only
        # orders shared-memory hazards.
        gl.barrier()
        logical_offsets = gl.load(
            row_out + output_offsets,
        ).to(gl.int32)
        block_idx = logical_offsets // page_size
        block_offset = logical_offsets - block_idx * page_size
        page = gl.load(
            block_table + req * block_table_cols + block_idx,
            mask=block_idx < block_table_cols,
            other=0,
        ).to(gl.int32)
        gl.store(
            row_out + output_offsets,
            page * page_size + block_offset,
        )
    if FLASHINFER_TIES:
        if tied > remaining:
            _emit_flashinfer_ties(
                candidate_logits,
                candidate_len,
                prefix,
                count_greater,
                remaining,
                row_out,
            )
    if CANDIDATE_PAGE > 0:
        _emit_oneblock_candidates(
            row_out,
            row,
            candidate_logits,
            candidate_pages,
            candidate_scores,
            candidate_page_stride,
            candidate_score_stride,
            output_layout,
            topk,
            CANDIDATE_PAGE,
        )


@gluon.jit
def _select_radix_bucket(counts, buckets, remaining):
    """The bucket holding the ``remaining``-th unit of ``counts``' weight,
    and the weight in the buckets before it."""
    cumulative = gl.cumsum(counts, 0)
    before = cumulative - counts
    hit = (before < remaining) & (cumulative >= remaining)
    return (
        gl.sum(gl.where(hit, buckets, 0), axis=0),
        gl.sum(gl.where(hit, before, 0), axis=0),
    )


@gluon.jit
def _sample_keys(candidate_logits, offsets):
    offsets = gl.max_contiguous(gl.multiple_of(offsets, 4), 4)
    return _fp32_to_topk_key(
        gl.amd.cdna4.buffer_load(ptr=candidate_logits, offsets=offsets)
    )


@gluon.jit
def _weigh_keys(
    keys,
    weight,
    prefix,
    histogram,
    shift: gl.constexpr,
    FIRST_PASS: gl.constexpr,
):
    layout: gl.constexpr = keys.type.layout
    if FIRST_PASS:
        match = gl.full(keys.shape, True, gl.int1, layout=layout)
    else:
        match = (keys >> (shift + 12)) == prefix
    histogram.atomic_scatter_add(
        gl.zeros(keys.shape, gl.int32, layout=layout) + weight,
        ((keys >> shift) & 0xFFF).to(gl.int32),
        axis=0,
        mask=match,
    )


@gluon.jit
def _sampled_threshold(
    candidate_logits,
    candidate_len,
    histogram,
    buckets,
    histogram_zeros,
    head_layout: gl.constexpr,
    tail_layout: gl.constexpr,
    middle_layout: gl.constexpr,
    HEAD: gl.constexpr,
    TAIL: gl.constexpr,
    MID_BLOCKS: gl.constexpr,
    TARGET: gl.constexpr,
):
    """Estimate a key with about ``TARGET`` of the row's keys at or under it.

    The sample is the exact head and tail of the row, where an indexer's
    highest scores gather, and one 16-key line from each of ``MID_BLOCKS``
    equal strides of the middle. A middle under ``MID_BLOCKS * 16`` keys
    overlaps its lines, sampling each key several times at a fraction of a
    key's weight; it needs at least 1024 keys."""
    # Weight units per key: a middle of 1024 keys still weighs each sample.
    WEIGHT: gl.constexpr = 512
    LINE: gl.constexpr = 16
    mid_len = candidate_len - HEAD - TAIL
    # Each middle sample stands for this many keys, in 1/WEIGHT units.
    mid_weight = mid_len * WEIGHT // (MID_BLOCKS * LINE)
    head = _sample_keys(candidate_logits, gl.arange(0, HEAD, layout=head_layout))
    tail = _sample_keys(
        candidate_logits,
        ((candidate_len - TAIL) & -4) + gl.arange(0, TAIL, layout=tail_layout),
    )
    sample = gl.arange(0, MID_BLOCKS * LINE, layout=middle_layout)
    stride = (mid_len - LINE) // (MID_BLOCKS - 1)
    middle = _sample_keys(
        candidate_logits,
        HEAD + (((sample // LINE) * stride) & -4) + sample % LINE,
    )
    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], TARGET * WEIGHT, gl.int32)
    for pass_index in gl.static_range(2):
        shift = 20
        if pass_index == 1:
            shift = 8
        histogram.store(histogram_zeros)
        _weigh_keys(head, WEIGHT, prefix, histogram, shift, pass_index == 0)
        _weigh_keys(tail, WEIGHT, prefix, histogram, shift, pass_index == 0)
        _weigh_keys(middle, mid_weight, prefix, histogram, shift, pass_index == 0)
        bucket, before = _select_radix_bucket(
            histogram.load(buckets.type.layout), buckets, remaining
        )
        prefix = (prefix << 12) | bucket.to(gl.uint32)
        remaining -= before
    return (prefix << 8) | 0xFF


@gluon.jit
def _keep_sampled_tile(
    candidate_logits,
    tile_start,
    candidate_len,
    vector_end,
    threshold,
    counters,
    list_keys,
    list_offsets,
    value_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    CAP: gl.constexpr,
    IS_TAIL: gl.constexpr,
):
    offsets, values, valid = _load_oneblock_tile(
        candidate_logits,
        tile_start,
        candidate_len,
        vector_end,
        value_layout,
        BLOCK_N,
        IS_TAIL,
    )
    keys = _fp32_to_topk_key(values)
    keep = valid & (keys <= threshold)
    # One reservation per thread for all its kept keys, ranked in registers:
    # a returning LDS atomic per key would serialize the tile.
    kept = keep.to(gl.int32).reshape([BLOCK_N // LOAD_ELEMS, LOAD_ELEMS])
    count = gl.sum(kept, axis=1)
    base = counters.atomic_scatter_add(
        count, gl.zeros_like(count), axis=0, mask=count > 0
    )
    slots = gl.expand_dims(base, 1) + gl.cumsum(kept, axis=1) - kept
    slots = gl.convert_layout(slots.reshape([BLOCK_N]), value_layout)
    write = keep & (slots < CAP)
    list_keys.atomic_scatter_xchg(
        keys.to(gl.int32, bitcast=True), slots, axis=0, mask=write
    )
    list_offsets.atomic_scatter_xchg(offsets, slots, axis=0, mask=write)


# Prefill slices the row metadata at any row; see _dsa_persistent_radix_topk_kernel.
def _sampled_topk_launch_metadata(grid, kernel, args):
    logits = args["logits"]
    return {
        "name": kernel.name,
        # One pass over each row's logits (rows the sample misjudges take
        # the exact radix and read theirs again), then its top-k and length.
        "bytes": grid[0]
        * (logits.shape[-1] * logits.element_size() + (args["topk"] + 1) * 4),
    }


@cached_launch
@gluon.jit(
    launch_metadata=_sampled_topk_launch_metadata,
    do_not_specialize=("row_starts", "row_ends", "lens_out", "logits_stride"),
)
def _dsa_sampled_topk_kernel(
    logits,
    row_starts,
    row_ends,
    out,
    lens_out,
    logits_stride,
    out_stride: gl.constexpr,
    topk: gl.constexpr,
    EMIT_POSITIONS: gl.constexpr,
    FLASHINFER_TIES: gl.constexpr,
    HEAD: gl.constexpr,
    TAIL: gl.constexpr,
    MID_BLOCKS: gl.constexpr,
    TARGET: gl.constexpr,
    CAP: gl.constexpr,
    MIN_LEN: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    """Prefill top-k reading each long row once.

    A threshold from a sample of the row (``_sampled_threshold``) should
    pass about ``TARGET`` keys; one pass over the row appends those keys and
    their offsets to an LDS list, and an exact radix select of the list
    picks the top-k. A row whose list misses ``[topk, CAP]`` takes the exact
    radix over the whole row instead, as do rows of more than ``CAP`` but
    fewer than ``MIN_LEN`` keys. Rows of at most ``CAP`` keys are their own
    list. Output order and, without ``FLASHINFER_TIES``, the choice among keys
    tied at the cutoff are unspecified, as in
    ``_dsa_oneblock_manual_radix_topk_kernel``.
    """
    NW: gl.constexpr = gl.num_warps()
    BUCKETS: gl.constexpr = 4096
    value_layout: gl.constexpr = _vector_layout(NW, LOAD_ELEMS)
    histogram_layout: gl.constexpr = _vector_layout(NW, BUCKETS // (64 * NW))
    list_layout: gl.constexpr = _vector_layout(NW, CAP // (64 * NW))
    output_layout: gl.constexpr = _vector_layout(NW, triton.cdiv(topk, 64 * NW))
    counter_layout: gl.constexpr = _vector_layout(NW, 1)
    histogram = gl.allocate_shared_memory(
        gl.int32,
        [BUCKETS],
        gl.PaddedSharedLayout.with_identity_for([[BUCKETS, 1]], [BUCKETS], [0]),
    )
    counters = gl.allocate_shared_memory(
        gl.int32, [2], gl.PaddedSharedLayout.with_identity_for([[2, 1]], [2], [0])
    )
    list_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[CAP, 1]], [CAP], [0]
    )
    list_keys = gl.allocate_shared_memory(gl.int32, [CAP], list_shared_layout)
    list_offsets = gl.allocate_shared_memory(gl.int32, [CAP], list_shared_layout)

    row = gl.program_id(0)
    # In int64: rows times the output stride can pass 2**31.
    row_out = out + row.to(gl.int64) * out_stride
    candidate_start = gl.load(row_starts + row).to(gl.int32)
    candidate_end = gl.load(row_ends + row).to(gl.int32)
    candidate_len = gl.maximum(candidate_end - candidate_start, 0)
    candidate_logits = logits + row.to(gl.int64) * logits_stride + candidate_start
    if EMIT_POSITIONS:
        candidate_start = gl.full([], 0, gl.int32)
    gl.store(lens_out + row, gl.minimum(candidate_len, topk).to(gl.int32))
    output_offsets = gl.arange(0, topk, layout=output_layout)
    if candidate_len <= topk:
        gl.store(
            row_out + output_offsets,
            gl.where(
                output_offsets < candidate_len, candidate_start + output_offsets, -1
            ),
        )
        return

    vector_end = (candidate_len // 4) * 4
    full_end = candidate_len & -BLOCK_N
    buckets = gl.arange(0, BUCKETS, layout=histogram_layout)
    histogram_zeros = gl.zeros([BUCKETS], gl.int32, layout=histogram_layout)
    counter_zeros = gl.zeros([2], gl.int32, layout=counter_layout)
    threshold = gl.full([], 0xFFFFFFFF, gl.uint32)
    if candidate_len >= MIN_LEN:
        threshold = _sampled_threshold(
            candidate_logits,
            candidate_len,
            histogram,
            buckets,
            histogram_zeros,
            _vector_layout(NW, HEAD // (64 * NW)),
            _vector_layout(NW, TAIL // (64 * NW)),
            _vector_layout(NW, MID_BLOCKS * 16 // (64 * NW)),
            HEAD,
            TAIL,
            MID_BLOCKS,
            TARGET,
        )
    # Rows between CAP and MIN_LEN keys skip the list: kept stays 0.
    listed_end = candidate_len
    if (candidate_len > CAP) & (candidate_len < MIN_LEN):
        listed_end = 0
    listed_full_end = listed_end & -BLOCK_N
    counters.store(counter_zeros)
    for tile_start in range(0, listed_full_end, BLOCK_N):
        _keep_sampled_tile(
            candidate_logits,
            tile_start,
            candidate_len,
            vector_end,
            threshold,
            counters,
            list_keys,
            list_offsets,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            CAP,
            False,
        )
    if listed_full_end < listed_end:
        _keep_sampled_tile(
            candidate_logits,
            listed_full_end,
            candidate_len,
            vector_end,
            threshold,
            counters,
            list_keys,
            list_offsets,
            value_layout,
            BLOCK_N,
            LOAD_ELEMS,
            CAP,
            True,
        )
    counter_slots = gl.arange(0, 2, layout=counter_layout)
    kept = gl.sum(gl.where(counter_slots == 0, counters.load(counter_layout), 0), 0)

    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], topk, gl.int32)
    if (kept >= topk) & (kept <= CAP):
        # Every key under the k-th is under the threshold, so in the list.
        listed = gl.arange(0, CAP, layout=list_layout) < kept
        keys = list_keys.load(list_layout).to(gl.uint32, bitcast=True)
        list_ones = gl.full([CAP], 1, gl.int32, layout=list_layout)
        for pass_index in gl.static_range(3):
            radix_bits = 12
            shift = 20
            if pass_index == 1:
                shift = 8
            elif pass_index == 2:
                radix_bits = 8
                shift = 0
            if pass_index == 0:
                match = listed
            else:
                match = listed & ((keys >> (shift + radix_bits)) == prefix)
            histogram.store(histogram_zeros)
            histogram.atomic_scatter_add(
                list_ones,
                ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32),
                axis=0,
                mask=match,
            )
            counts = histogram.load(histogram_layout)
            bucket, before = _select_radix_bucket(counts, buckets, remaining)
            prefix = (prefix << radix_bits) | bucket.to(gl.uint32)
            remaining -= before
        greater = listed & (keys < prefix)
        equal = listed & (keys == prefix)
        if FLASHINFER_TIES:
            # Every key at the cutoff is in the list. When more tie than places
            # are left, none emit here; the recovery picks them.
            tied = gl.sum(gl.where(buckets == bucket, counts, 0), axis=0)
            equal = equal & (tied <= remaining)
        # The keys under the cutoff, then those at it, in list order, which
        # follows the row tile by tile: neighbouring rows, which select mostly
        # the same keys, emit them in about the same order, which keeps their
        # slot lookups cache friendly. One scan ranks both (CAP < 2**16).
        flags = greater.to(gl.int32) | (equal.to(gl.int32) << 16)
        ranks = gl.cumsum(flags, axis=0) - flags
        equal_rank = ranks >> 16
        selected = candidate_start + list_offsets.load(list_layout)
        gl.store(row_out + (ranks & 0xFFFF), selected, mask=greater)
        gl.store(
            row_out + (topk - remaining) + equal_rank,
            selected,
            mask=equal & (equal_rank < remaining),
        )
        if FLASHINFER_TIES:
            if tied > remaining:
                _emit_flashinfer_ties(
                    candidate_logits,
                    candidate_len,
                    prefix,
                    topk - remaining,
                    remaining,
                    row_out,
                )
        return

    for pass_index in gl.static_range(3):
        radix_bits = 12
        shift = 20
        if pass_index == 1:
            shift = 8
        elif pass_index == 2:
            radix_bits = 8
            shift = 0
        histogram.store(histogram_zeros)
        for tile_start in range(0, full_end, BLOCK_N):
            _accumulate_oneblock_histogram_tile(
                candidate_logits,
                tile_start,
                candidate_len,
                vector_end,
                prefix,
                histogram,
                shift,
                radix_bits,
                value_layout,
                BLOCK_N,
                pass_index == 0,
                False,
            )
        if full_end < candidate_len:
            _accumulate_oneblock_histogram_tile(
                candidate_logits,
                full_end,
                candidate_len,
                vector_end,
                prefix,
                histogram,
                shift,
                radix_bits,
                value_layout,
                BLOCK_N,
                pass_index == 0,
                True,
            )
        counts = histogram.load(histogram_layout)
        bucket, before = _select_radix_bucket(counts, buckets, remaining)
        prefix = (prefix << radix_bits) | bucket.to(gl.uint32)
        remaining -= before
    tie_places = remaining
    if FLASHINFER_TIES:
        tied = gl.sum(gl.where(buckets == bucket, counts, 0), axis=0)
        tie_places = gl.where(tied > remaining, 0, remaining)
    counters.store(counter_zeros)
    for tile_start in range(0, full_end, BLOCK_N):
        _emit_oneblock_topk_tile(
            candidate_logits,
            tile_start,
            candidate_len,
            vector_end,
            candidate_start,
            prefix,
            topk - remaining,
            tie_places,
            counters,
            row_out,
            value_layout,
            BLOCK_N,
            0,
            False,
        )
    if full_end < candidate_len:
        _emit_oneblock_topk_tile(
            candidate_logits,
            full_end,
            candidate_len,
            vector_end,
            candidate_start,
            prefix,
            topk - remaining,
            tie_places,
            counters,
            row_out,
            value_layout,
            BLOCK_N,
            0,
            True,
        )
    if FLASHINFER_TIES:
        if tied > remaining:
            _emit_flashinfer_ties(
                candidate_logits,
                candidate_len,
                prefix,
                topk - remaining,
                remaining,
                row_out,
            )


def _load_elems(block: int, num_warps: int) -> int:
    return max(1, triton.cdiv(int(block), 64 * int(num_warps)))


def _check_score_input_contract(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
) -> None:
    if weights.device != q.device or index_k_cache.device != q.device:
        raise ValueError("q, weights, and index_k_cache must be on the same device")
    if not q.is_contiguous() or not weights.is_contiguous():
        raise ValueError("q and weights must be contiguous")
    if index_k_cache.stride(-1) != 1:
        raise ValueError("index_k_cache pages must contain contiguous bytes")


def _check_topk_contract(topk: int) -> None:
    if topk not in (512, 1024, 2048):
        raise ValueError(
            f"DSA Gluon top-k supports topk=512, 1024, or 2048, got {topk}"
        )


@cache
def _device_compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


class _TopKLaunchPlan(NamedTuple):
    kind: str
    groups_per_row: int = 0
    block_n: int = 0
    load_elems: int = 0
    use_compact_final: bool = False


def _tuned_prefill_topk2048_groups(
    rows: int,
    cols: int,
    topk: int,
    device: torch.device,
) -> int | None:
    if (
        rows < _PERSISTENT_PREFILL_MIN_ROWS
        or topk != _TUNED_PERSISTENT_TOPK
        or cols < _PERSISTENT_PREFILL_MIN_COLS
    ):
        return None
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    max_groups = _device_compute_units(device_index) // rows
    if cols >= _PERSISTENT_PREFILL_FILL_RESIDENCY_MIN_COLS:
        return max_groups if max_groups >= 2 else None
    target_groups = 2 if cols < _PERSISTENT_PREFILL_FOUR_GROUP_MIN_COLS else 4
    if max_groups >= target_groups:
        return target_groups
    if target_groups == 4 and max_groups >= 2:
        return 2
    return None


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _oneblock_launch_plan(cols: int, *, is_decode: bool) -> _TopKLaunchPlan:
    if is_decode:
        block_n, load_elems = (
            _ONEBLOCK_DECODE_SHORT_MANUAL_CONFIG
            if cols <= _ONEBLOCK_DECODE_SHORT_MANUAL_MAX_COLS
            else _ONEBLOCK_DECODE_LONG_MANUAL_CONFIG
        )
        return _TopKLaunchPlan("oneblock", block_n=block_n, load_elems=load_elems)

    if cols <= _ONEBLOCK_RADIX_MAX_COLS:
        block_n = _ONEBLOCK_PREFILL_RADIX_BLOCK_N
        use_compact_final = False
    elif _PREFILL_ONEBLOCK_RADIX_MIN_COLS <= cols <= _PREFILL_ONEBLOCK_RADIX_MAX_COLS:
        block_n = _ONEBLOCK_PREFILL_RADIX_BLOCK_N
        use_compact_final = True
    elif cols < _ONEBLOCK_PREFILL_WIDE_LONG_MIN_COLS:
        block_n = _ONEBLOCK_PREFILL_WIDE_SHORT_BLOCK_N
        use_compact_final = True
    else:
        block_n = _ONEBLOCK_PREFILL_WIDE_LONG_BLOCK_N
        use_compact_final = True
    return _TopKLaunchPlan(
        "oneblock",
        block_n=block_n,
        load_elems=_load_elems(block_n, 16),
        use_compact_final=use_compact_final,
    )


# Row-bounded selection plans for its rows' lengths, not the buffer's width:
# a KVP owned row holds a small fraction of a wide buffer's columns, so it
# takes the short-row tiles rather than the wide ones with the compact final pass.
_ROW_BOUNDED_ONEBLOCK_PLAN = _oneblock_launch_plan(
    _ONEBLOCK_RADIX_MAX_COLS, is_decode=False
)
# Every prefill plan, one logits width from each of its ranges.
_ONEBLOCK_PREFILL_PLANS = tuple(
    dict.fromkeys(
        _oneblock_launch_plan(cols, is_decode=False)
        for cols in (
            _ONEBLOCK_RADIX_MAX_COLS,
            _PREFILL_ONEBLOCK_RADIX_MIN_COLS,
            _PREFILL_ONEBLOCK_RADIX_MAX_COLS + 1,
            _ONEBLOCK_PREFILL_WIDE_LONG_MIN_COLS,
        )
    )
)


def _residency_safe_homogeneous_groups(
    rows: int,
    cols: int,
    device: torch.device,
) -> int | None:
    if rows <= 0:
        return None
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    resident_groups = _device_compute_units(device_index) // rows
    width_groups = _next_power_of_two(triton.cdiv(int(cols), _PERSISTENT_BLOCK_N))
    viable = tuple(
        groups
        for groups in _PERSISTENT_GROUP_CANDIDATES
        if groups <= resident_groups and groups <= width_groups
    )
    return max(viable) if viable else None


def _whole_page_rows(logits: torch.Tensor, page_size: int) -> bool:
    # Aligned whole-page rows let tiles load dwordx4 up to the rounded-up row length.
    return (
        page_size % 4 == 0
        and logits.shape[1] % 4 == 0
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
    )


def _dsa_topk_plan(
    rows: int,
    cols: int,
    topk: int,
    device: torch.device,
    *,
    is_decode: bool,
) -> _TopKLaunchPlan:
    if cols <= topk:
        return _TopKLaunchPlan("trivial")

    max_rows = (
        _MULTI_CTA_TOPK2048_MAX_ROWS
        if topk == _TUNED_PERSISTENT_TOPK
        else _MULTI_CTA_MAX_ROWS
    )
    if is_decode and rows <= max_rows and cols > _MULTI_CTA_ONEBLOCK_MAX_COLS:
        # block_n: the two-kernel split's listing tiles, whose order the
        # sampled split's tie recovery follows.
        return _TopKLaunchPlan(
            (
                "multi-cta-sampled"
                if rows >= _SAMPLED_MULTI_CTA_MIN_ROWS
                else "multi-cta"
            ),
            block_n=(
                _MULTI_CTA_WIDE_BLOCK_N
                if rows >= _MULTI_CTA_WIDE_MIN_ROWS
                else _MULTI_CTA_BLOCK_N
            ),
        )

    if cols <= _ONEBLOCK_RADIX_MAX_COLS:
        return _oneblock_launch_plan(cols, is_decode=is_decode)

    # One-block decode cost follows context, the persistent kernel's the logits width.
    if (
        topk == _TUNED_PERSISTENT_TOPK
        and (is_decode or cols <= _TOPK2048_MIDRANGE_MAX_COLS)
        and rows > _TOPK2048_MIDRANGE_MAX_ROWS
    ):
        return _oneblock_launch_plan(cols, is_decode=is_decode)

    if not is_decode:
        groups = _tuned_prefill_topk2048_groups(rows, cols, topk, device)
        if groups is not None:
            return _TopKLaunchPlan(
                "persistent-homogeneous",
                groups_per_row=groups,
                block_n=_PERSISTENT_BLOCK_N,
            )

    groups = _residency_safe_homogeneous_groups(rows, cols, device)
    if groups is not None:
        return _TopKLaunchPlan(
            "persistent-homogeneous",
            groups_per_row=groups,
            block_n=_PERSISTENT_BLOCK_N,
        )
    return _oneblock_launch_plan(cols, is_decode=is_decode)


def _allocate_persistent_topk_workspace(
    row_bucket: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(
            (
                row_bucket,
                _PERSISTENT_NUM_PASSES,
                _PERSISTENT_NUM_BUCKETS,
            ),
            dtype=torch.int32,
            device=device,
        ),
        torch.zeros(
            (row_bucket, _PERSISTENT_COUNTER_STRIDE),
            dtype=torch.int32,
            device=device,
        ),
        torch.zeros(
            (row_bucket, _PERSISTENT_COUNTER_STRIDE),
            dtype=torch.int32,
            device=device,
        ),
        torch.zeros(
            (row_bucket, _PERSISTENT_COUNTER_STRIDE),
            dtype=torch.int32,
            device=device,
        ),
        torch.zeros(
            (row_bucket, 2, _PERSISTENT_COUNTER_STRIDE),
            dtype=torch.int32,
            device=device,
        ),
    )


def _allocate_multi_cta_topk_workspace(
    row_bucket: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    # Per row: histogram + run sums, then arrival and overflow counters on own lines.
    return (
        torch.zeros(
            (row_bucket, _MULTI_CTA_NUM_BUCKETS + _MULTI_CTA_HISTOGRAM_TAIL),
            dtype=torch.int32,
            device=device,
        ),
        torch.zeros(
            (row_bucket, _MULTI_CTA_ARRIVAL_STRIDE), dtype=torch.int64, device=device
        ),
    )


def set_topk_workspace_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate later cached top-k workspaces inside ``region()``.

    The workspaces outlive the launches that use them, and graphs captured
    with them replay their addresses, so a runtime that releases memory
    passes a scope that keeps their storage, addresses and zeros across a
    release (``tokenspeed_kernel.workspace`` forwards its zeroed-state
    region). Workspaces allocated earlier keep their placement.

    Args:
        region: Factory of the allocation scope entered around each new
            cached workspace.
    """
    global _topk_workspace_region
    _topk_workspace_region = region


def _persistent_topk_workspace(
    rows: int,
    device: torch.device,
    allocate=_allocate_persistent_topk_workspace,
) -> tuple[torch.Tensor, ...]:
    """Return zero-once scratch owned by the current stream and size bucket.

    The kernels leave what they use zeroed again. Eager launches allocate it
    on first use, inside the registered region, and share it; a graph
    captured on the stream replays its addresses, so it then stays cached.
    A capture that finds none (no eager launch on its stream first) gets
    one from the graph's pool, zeroed inside the graph, and does not cache
    it: the stream's eager launches must not use storage the graph owns.
    """
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device_index).cuda_stream)
    row_bucket = _next_power_of_two(rows)
    key = (allocate.__name__, device_index, stream_id, row_bucket)
    capturing = torch.cuda.is_current_stream_capturing()
    with _persistent_topk_workspace_lock:
        workspace = _persistent_topk_workspace_cache.get(key)
        if workspace is not None:
            _persistent_topk_workspace_cache.move_to_end(key)
            if capturing:
                _persistent_topk_graph_workspace_keys.add(key)
            return workspace
    if capturing:
        return allocate(row_bucket, device)

    with _topk_workspace_region():
        workspace = allocate(row_bucket, device)
    with _persistent_topk_workspace_lock:
        existing = _persistent_topk_workspace_cache.get(key)
        if existing is not None:
            _persistent_topk_workspace_cache.move_to_end(key)
            return existing
        # Graphs replay the workspaces they captured; the rest go oldest first.
        evictable = [
            cached_key
            for cached_key in _persistent_topk_workspace_cache
            if cached_key not in _persistent_topk_graph_workspace_keys
        ]
        if len(evictable) >= _PERSISTENT_WORKSPACE_CACHE_MAXSIZE:
            del _persistent_topk_workspace_cache[evictable[0]]
        _persistent_topk_workspace_cache[key] = workspace
        return workspace


def _dsa_persistent_radix_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    groups: int,
    block_n: int,
    workspace: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    lens_out: torch.Tensor,
    block_table: torch.Tensor | None = None,
    page_size: int = 1,
    q_len_per_req: int = 1,
    is_decode: bool = False,
    emit_positions: bool,
    flashinfer_ties: bool,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = logits.shape[0]
    histograms, pass_arrivals, pass_done, reset_arrivals, output_counters = workspace
    if flashinfer_ties:
        # These selections emit positions only and take no table arguments.
        block_table = block_table_cols = None
    elif block_table is None:
        block_table = row_starts
        block_table_cols = 0
    else:
        block_table_cols = block_table.shape[1]
    grid = (rows, groups)
    launch = (
        partial(_dsa_persistent_radix_topk_kernel.warmup, grid=grid)
        if compile_only
        else _dsa_persistent_radix_topk_kernel[grid]
    )
    launch(
        logits,
        histograms,
        pass_arrivals,
        pass_done,
        reset_arrivals,
        output_counters,
        block_table,
        row_starts,
        row_ends,
        out,
        lens_out,
        logits.stride(0),
        out.stride(0),
        block_table_cols=block_table_cols,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        IS_DECODE=is_decode,
        EMIT_POSITIONS=emit_positions,
        FLASHINFER_TIES=flashinfer_ties,
        groups_per_row=groups,
        TOPK=topk,
        BLOCK_N=block_n,
        num_warps=_PERSISTENT_NUM_WARPS,
        **extern_compile_options(),
    )
    return out, lens_out


def _multi_cta_tiles_log2(tiles: int) -> int:
    # The tile-count scan gives every lane of the block at least one tile.
    return max(tiles - 1, 64 * _MULTI_CTA_NUM_WARPS - 1).bit_length()


def _dsa_multi_cta_topk(
    logits: torch.Tensor,
    block_table: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    block_n: int,
    emit_positions: bool,
    flashinfer_ties: bool,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = logits.shape
    tiles = triton.cdiv(cols, block_n)
    tile_group = _MULTI_CTA_GATHER_COLS // block_n
    chunk = _MULTI_CTA_GATHER // tile_group
    candidate_stride = tiles * chunk
    overflow_stride = triton.cdiv(cols, 4) * 4
    grid = (rows, tiles)
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # Fewer histogram CTAs than tiles at larger batches: each flushes its
    # LDS histogram to the row's once, so CTAs past a GPU's worth only add
    # global atomics.
    histogram_ctas = min(
        tiles,
        triton.cdiv(
            _MULTI_CTA_HISTOGRAM_CTAS_PER_CU * _device_compute_units(device_index),
            rows,
        ),
    )
    histogram_grid = (rows, histogram_ctas)
    if compile_only:
        # Warmup needs only pointer types and alignment. It never reads scratch.
        histograms = tile_counts = candidate_keys = candidate_slots = out
        overflow_keys = overflow_slots = out
        arrivals = out.view(torch.int64)
        tile_digits = out.view(torch.int16)
        histogram = partial(_dsa_multi_cta_histogram_kernel.warmup, grid=histogram_grid)
        select = partial(_dsa_multi_cta_select_kernel.warmup, grid=grid)
    else:
        histograms, arrivals = _persistent_topk_workspace(
            rows, logits.device, _allocate_multi_cta_topk_workspace
        )
        candidate_keys = torch.empty(
            (rows, candidate_stride), dtype=torch.int32, device=logits.device
        )
        candidate_slots = torch.empty_like(candidate_keys)
        overflow_keys = torch.empty(
            (rows, overflow_stride), dtype=torch.int32, device=logits.device
        )
        overflow_slots = torch.empty_like(overflow_keys)
        tile_counts = torch.empty(
            (rows, tiles), dtype=torch.int32, device=logits.device
        )
        # A tile counts at most BLOCK_N keys, so 16 bits hold any of its digit
        # counts.
        tile_digits = torch.empty(
            (rows, tiles, _MULTI_CTA_NUM_BUCKETS + 64),
            dtype=torch.int16,
            device=logits.device,
        )
        histogram = _dsa_multi_cta_histogram_kernel[histogram_grid]
        select = _dsa_multi_cta_select_kernel[grid]
    # A single eight-row verify request. FlashInfer owns its tie policy.
    # The 4096-element fine list and its tile metadata reuse the original
    # int32-indexed per-row scratch. Its offsets fit the 12-bit tile limit.
    refine = topk == 2048 and q_len_per_req == 8 and not flashinfer_ties
    histogram_stride = _MULTI_CTA_NUM_BUCKETS + _MULTI_CTA_HISTOGRAM_TAIL
    histogram(
        logits,
        row_ends,
        histograms,
        logits.stride(0),
        tiles,
        topk=topk,
        q_len_per_req=q_len_per_req,
        NUM_BUCKETS=_MULTI_CTA_NUM_BUCKETS,
        BLOCK_N=block_n,
        GRANULE=_MULTI_CTA_GRANULE,
        TILE_GROUP=tile_group,
        REFINE=refine,
        HISTOGRAM_STRIDE=histogram_stride,
        num_warps=_MULTI_CTA_NUM_WARPS,
    )
    select(
        logits,
        block_table,
        row_ends,
        histograms,
        arrivals,
        tile_counts,
        tile_digits,
        candidate_keys,
        candidate_slots,
        overflow_keys,
        overflow_slots,
        out,
        lens_out,
        logits.stride(0),
        candidate_stride,
        overflow_stride,
        tiles,
        out.stride(0),
        None if block_table is None else block_table.shape[1],
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        NUM_BUCKETS=_MULTI_CTA_NUM_BUCKETS,
        BLOCK_N=block_n,
        GRANULE=_MULTI_CTA_GRANULE,
        ARRIVAL_STRIDE=_MULTI_CTA_ARRIVAL_STRIDE,
        TILE_GROUP=tile_group,
        CHUNK=chunk,
        TIE_CAP=_MULTI_CTA_TIE_CAP,
        TILES_LOG2=_multi_cta_tiles_log2(tiles),
        SPREAD_TILES=_MULTI_CTA_SPREAD_TILES,
        EMIT_POSITIONS=emit_positions,
        FLASHINFER_TIES=flashinfer_ties,
        num_warps=_MULTI_CTA_NUM_WARPS,
        REFINE=refine,
        HISTOGRAM_STRIDE=histogram_stride,
        **extern_compile_options(),
    )
    return out, lens_out


def _dsa_sampled_multi_cta_topk(
    logits: torch.Tensor,
    block_table: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    listing_block_n: int,
    emit_positions: bool,
    flashinfer_ties: bool,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = logits.shape
    if rows > _SAMPLED_MULTI_CTA_ROWS_PAD:
        raise ValueError(
            f"sampled multi-CTA top-k sizes at most {_SAMPLED_MULTI_CTA_ROWS_PAD} "
            f"rows, got {rows}"
        )
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # The batch's CTAs (at most cta_budget + rows, one a CU) stay resident at once.
    cta_budget = (
        _SAMPLED_MULTI_CTA_CTAS_PER_CU * _device_compute_units(device_index) - rows
    )
    # Every XCD's range of CTAs needs its programs: whole rounds of XCDs.
    grid = triton.cdiv(cta_budget + rows, _GFX950_XCDS) * _GFX950_XCDS
    if compile_only:
        arrivals = out.view(torch.int64)
        candidate_keys = candidate_slots = out
        launch = partial(_dsa_sampled_multi_cta_topk_kernel.warmup, grid=(grid,))
    else:
        # The two-kernel top-k's zero-once workspace: its arrival and list
        # cursor counters, which this kernel also leaves at zero.
        _, arrivals = _persistent_topk_workspace(
            rows, logits.device, _allocate_multi_cta_topk_workspace
        )
        candidate_keys = torch.empty(
            (rows * _SAMPLED_MULTI_CTA_LIST_CAP,),
            dtype=torch.int32,
            device=logits.device,
        )
        candidate_slots = torch.empty_like(candidate_keys)
        launch = _dsa_sampled_multi_cta_topk_kernel[(grid,)]
    launch(
        logits,
        block_table,
        row_ends,
        arrivals,
        candidate_keys,
        candidate_slots,
        out,
        lens_out,
        logits.stride(0),
        out.stride(0),
        None if block_table is None else block_table.shape[1],
        rows,
        cta_budget,
        None if flashinfer_ties else triton.cdiv(cols, listing_block_n),
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        MAX_BUCKETS=_MULTI_CTA_NUM_BUCKETS,
        BLOCK_N=_SAMPLED_MULTI_CTA_BLOCK_N,
        MIN_TILES=_SAMPLED_MULTI_CTA_MIN_TILES,
        ROWS_PAD=_SAMPLED_MULTI_CTA_ROWS_PAD,
        ARRIVAL_STRIDE=_MULTI_CTA_ARRIVAL_STRIDE,
        CAP=_SAMPLED_MULTI_CTA_LIST_CAP,
        CTA_CAP=_SAMPLED_MULTI_CTA_CTA_LIST_CAP,
        SAMPLE_KEYS=_SAMPLED_MULTI_CTA_SAMPLE_KEYS,
        SAMPLE_GRANULE=_SAMPLED_MULTI_CTA_SAMPLE_GRANULE,
        SAMPLE_STRIDE=_SAMPLED_MULTI_CTA_SAMPLE_STRIDE,
        SAMPLE_MAX_STRIDE=_SAMPLED_MULTI_CTA_SAMPLE_MAX_STRIDE,
        SAMPLE_RANK=_SAMPLED_MULTI_CTA_SAMPLE_RANK,
        LISTING_BLOCK_N=listing_block_n,
        LISTING_GRANULE=_MULTI_CTA_GRANULE,
        LISTING_TILE_GROUP=_MULTI_CTA_GATHER_COLS // listing_block_n,
        LISTING_CHUNK=_MULTI_CTA_GATHER * listing_block_n // _MULTI_CTA_GATHER_COLS,
        LISTING_WARPS=_MULTI_CTA_NUM_WARPS,
        TIE_LIST=_SAMPLED_MULTI_CTA_TIE_LIST,
        NUM_XCDS=_GFX950_XCDS,
        EMIT_POSITIONS=emit_positions,
        FLASHINFER_TIES=flashinfer_ties,
        num_warps=_MULTI_CTA_NUM_WARPS,
        **extern_compile_options(),
    )
    return out, lens_out


def _dsa_oneblock_topk_indices(
    logits: torch.Tensor,
    block_table: torch.Tensor | None,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    block_table_cols: int | None,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    is_decode: bool,
    emit_positions: bool,
    flashinfer_ties: bool,
    plan: _TopKLaunchPlan,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    compile_only: bool,
    waves_per_eu: int | None = None,
    candidates: tuple[torch.Tensor, torch.Tensor | None, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``candidates``, ``(pages, scores_out, page_size)``, turns ``out``
    into the selected columns' logical positions through each row's compact
    ``pages`` and writes their scores into ``scores_out`` in the same launch.
    With ``scores_out=None``, ``out`` holds interleaved positions and scores."""
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if waves_per_eu is None:
        # Preserve two resident workgroups only when the grid can use them.
        # Decode is not warmed (``_warm_prefill_topk``) and a launch option
        # keys the compile cache, so decode keeps them whatever its rows:
        # grids of at most one workgroup per CU lose little to the register
        # bound.
        waves_per_eu = (
            _ONEBLOCK_SHARED_CU_WAVES_PER_EU
            if is_decode or logits.shape[0] > _device_compute_units(device_index)
            else 0
        )
    # Fixed per decode call site; prefill rows start at runtime row_starts, unaligned.
    aligned_rows = (
        is_decode
        and page_size % 4 == 0
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
    )
    grid = (logits.shape[0],)
    launch = (
        partial(_dsa_oneblock_manual_radix_topk_kernel.warmup, grid=grid)
        if compile_only
        else _dsa_oneblock_manual_radix_topk_kernel[grid]
    )
    launch(
        logits,
        block_table,
        row_starts,
        row_ends,
        out,
        lens_out,
        # Candidate logits are contiguous. For a single row PyTorch
        # allows a stride beyond storage, so use the actual row width
        # when deciding whether a rounded vector load is safe.
        logits.shape[1] if candidates is not None else logits.stride(0),
        out.stride(0),
        block_table_cols,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        IS_DECODE=is_decode,
        EMIT_POSITIONS=emit_positions,
        FLASHINFER_TIES=flashinfer_ties,
        RADIX0_BITS=_ONEBLOCK_RADIX_SCHEDULE[0],
        RADIX1_BITS=_ONEBLOCK_RADIX_SCHEDULE[1],
        RADIX2_BITS=_ONEBLOCK_RADIX_SCHEDULE[2],
        MAX_BUCKETS=_ONEBLOCK_RADIX_BUCKETS,
        BLOCK_N=plan.block_n,
        LOAD_ELEMS=plan.load_elems,
        COMPACT_FINAL_BLOCK_N=_ONEBLOCK_COMPACT_FINAL_BLOCK_N,
        USE_COMPACT_FINAL=plan.use_compact_final,
        ALIGNED_ROWS=aligned_rows,
        HIST_COPIES=(
            _ONEBLOCK_DECODE_HIST_COPIES
            if is_decode and not plan.use_compact_final
            else (2 if candidates is not None and topk == 2048 else 1)
        ),
        TIE_CAP=(
            _ONEBLOCK_DECODE_TIE_CAP if is_decode and not plan.use_compact_final else 0
        ),
        **(
            {}
            if candidates is None
            else {
                "candidate_pages": candidates[0],
                "candidate_scores": candidates[1],
                "candidate_page_stride": candidates[0].stride(0),
                "candidate_score_stride": (
                    0 if candidates[1] is None else candidates[1].stride(0)
                ),
                "CANDIDATE_PAGE": candidates[2],
                **extern_compile_options(),
            }
        ),
        num_warps=16,
        waves_per_eu=waves_per_eu,
    )
    return out, lens_out


def _dsa_sampled_topk_indices(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    emit_positions: bool,
    flashinfer_ties: bool,
    compile_only: bool,
    waves_per_eu: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if waves_per_eu is None:
        waves_per_eu = (
            _ONEBLOCK_SHARED_CU_WAVES_PER_EU
            if logits.shape[0] > _device_compute_units(device_index)
            else 0
        )
    grid = (logits.shape[0],)
    launch = (
        partial(_dsa_sampled_topk_kernel.warmup, grid=grid)
        if compile_only
        else _dsa_sampled_topk_kernel[grid]
    )
    launch(
        logits,
        row_starts,
        row_ends,
        out,
        lens_out,
        logits.stride(0),
        out.stride(0),
        topk=topk,
        EMIT_POSITIONS=emit_positions,
        FLASHINFER_TIES=flashinfer_ties,
        HEAD=_SAMPLED_TOPK_HEAD,
        TAIL=_SAMPLED_TOPK_TAIL,
        MID_BLOCKS=_SAMPLED_TOPK_MID_BLOCKS,
        TARGET=_SAMPLED_TOPK_TARGET,
        CAP=_SAMPLED_TOPK_CAP,
        MIN_LEN=_SAMPLED_TOPK_MIN_LEN,
        BLOCK_N=_SAMPLED_TOPK_BLOCK_N,
        LOAD_ELEMS=_load_elems(_SAMPLED_TOPK_BLOCK_N, 16),
        num_warps=16,
        waves_per_eu=waves_per_eu,
    )
    return out, lens_out


def _warm_prefill_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    page_size: int,
    q_len_per_req: int,
    emit_positions: bool,
    flashinfer_ties: bool,
) -> None:
    """Compile, without launching, the selection kernels other prefill
    batches pick around these arguments: every one-block plan and the
    sampled kernel at both residencies, and the persistent kernel."""
    sampled_residencies = (
        (0, _ONEBLOCK_SHARED_CU_WAVES_PER_EU) if topk <= _SAMPLED_TOPK_TARGET else ()
    )
    for waves_per_eu in sampled_residencies:
        _dsa_sampled_topk_indices(
            logits,
            row_starts,
            row_ends,
            topk=topk,
            out=out,
            lens_out=lens_out,
            emit_positions=emit_positions,
            flashinfer_ties=flashinfer_ties,
            compile_only=True,
            waves_per_eu=waves_per_eu,
        )
    # The tie order takes no table, and None has its own type in the compile key.
    block_table, block_table_cols = (None, None) if flashinfer_ties else (row_starts, 0)
    for plan in _ONEBLOCK_PREFILL_PLANS:
        for waves_per_eu in (0, _ONEBLOCK_SHARED_CU_WAVES_PER_EU):
            _dsa_oneblock_topk_indices(
                logits,
                block_table,
                row_starts,
                row_ends,
                block_table_cols=block_table_cols,
                page_size=page_size,
                topk=topk,
                q_len_per_req=q_len_per_req,
                is_decode=False,
                emit_positions=emit_positions,
                flashinfer_ties=flashinfer_ties,
                plan=plan,
                out=out,
                lens_out=lens_out,
                compile_only=True,
                waves_per_eu=waves_per_eu,
            )
    _dsa_persistent_radix_topk(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        groups=1,
        block_n=_PERSISTENT_BLOCK_N,
        workspace=_allocate_persistent_topk_workspace(1, logits.device),
        out=out,
        lens_out=lens_out,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        emit_positions=emit_positions,
        flashinfer_ties=flashinfer_ties,
        compile_only=True,
    )


def _launch_dsa_topk_plan(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    block_table: torch.Tensor | None,
    block_table_cols: int | None,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    is_decode: bool,
    emit_positions: bool,
    flashinfer_ties: bool,
    plan: _TopKLaunchPlan,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch, or with ``compile_only`` only compile, the plan's kernels.

    ``flashinfer_ties`` fills the last places from the keys tied at the k-th
    score in FlashInfer's order; it needs ``emit_positions`` and no table.
    """
    rows, cols = logits.shape
    if (
        not is_decode
        and plan.kind == "oneblock"
        and topk <= _SAMPLED_TOPK_TARGET
        and _SAMPLED_TOPK_MIN_COLS <= cols < _SAMPLED_TOPK_MAX_COLS
    ):
        return _dsa_sampled_topk_indices(
            logits,
            row_starts,
            row_ends,
            topk=topk,
            out=out,
            lens_out=lens_out,
            emit_positions=emit_positions,
            flashinfer_ties=flashinfer_ties,
            compile_only=compile_only,
        )
    if plan.kind == "trivial":
        grid = (rows,)
        launch = (
            partial(_dsa_trivial_topk_kernel.warmup, grid=grid)
            if compile_only
            else _dsa_trivial_topk_kernel[grid]
        )
        launch(
            block_table,
            row_starts,
            row_ends,
            out,
            lens_out,
            out.stride(0),
            block_table_cols,
            page_size=int(page_size),
            topk=topk,
            q_len_per_req=q_len_per_req,
            IS_DECODE=is_decode,
            EMIT_POSITIONS=emit_positions,
            TOPK_LOAD_ELEMS=_load_elems(topk, 8),
            num_warps=8,
        )
        return out, lens_out

    if plan.kind == "multi-cta":
        return _dsa_multi_cta_topk(
            logits,
            block_table,
            row_ends,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            block_n=plan.block_n,
            emit_positions=emit_positions,
            flashinfer_ties=flashinfer_ties,
            out=out,
            lens_out=lens_out,
            compile_only=compile_only,
        )

    if plan.kind == "multi-cta-sampled":
        return _dsa_sampled_multi_cta_topk(
            logits,
            block_table,
            row_ends,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            listing_block_n=plan.block_n,
            emit_positions=emit_positions,
            flashinfer_ties=flashinfer_ties,
            out=out,
            lens_out=lens_out,
            compile_only=compile_only,
        )

    if plan.kind == "persistent-homogeneous":
        # Warmup needs only pointer types and alignment. It never reads scratch.
        workspace = (
            (out,) * 5
            if compile_only
            else _persistent_topk_workspace(rows, logits.device)
        )
        return _dsa_persistent_radix_topk(
            logits,
            row_starts,
            row_ends,
            topk=topk,
            groups=plan.groups_per_row,
            block_n=plan.block_n,
            workspace=workspace,
            out=out,
            lens_out=lens_out,
            block_table=block_table if is_decode else None,
            page_size=page_size,
            q_len_per_req=q_len_per_req,
            is_decode=is_decode,
            emit_positions=emit_positions,
            flashinfer_ties=flashinfer_ties,
            compile_only=compile_only,
        )

    return _dsa_oneblock_topk_indices(
        logits,
        block_table,
        row_starts,
        row_ends,
        block_table_cols=block_table_cols,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=is_decode,
        emit_positions=emit_positions,
        flashinfer_ties=flashinfer_ties,
        plan=plan,
        out=out,
        lens_out=lens_out,
        compile_only=compile_only,
    )


def _dsa_topk_indices(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    emit_positions: bool,
    block_table: torch.Tensor | None = None,
    page_size: int = 1,
    q_len_per_req: int = 1,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select request-relative positions, logit columns, or physical decode slots."""
    if block_table is None:
        is_decode = False
        block_table = row_starts
        block_table_cols = 0
    else:
        is_decode = True
        block_table_cols = block_table.shape[1]
    if warm_variants and not is_decode:
        _warm_prefill_topk(
            logits,
            row_starts,
            row_ends,
            topk=topk,
            out=out,
            lens_out=lens_out,
            page_size=page_size,
            q_len_per_req=q_len_per_req,
            emit_positions=emit_positions,
            flashinfer_ties=False,
        )

    rows, cols = logits.shape
    plan = _dsa_topk_plan(
        rows,
        cols,
        topk,
        logits.device,
        is_decode=is_decode,
    )
    if plan.kind in ("multi-cta", "multi-cta-sampled") and not _whole_page_rows(
        logits, page_size
    ):
        plan = _oneblock_launch_plan(cols, is_decode=is_decode)
    return _launch_dsa_topk_plan(
        logits,
        row_starts,
        row_ends,
        block_table=block_table,
        block_table_cols=block_table_cols,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=is_decode,
        emit_positions=emit_positions,
        flashinfer_ties=False,
        plan=plan,
        out=out,
        lens_out=lens_out,
        compile_only=False,
    )


def _dsa_decode_sorted_topk_slots(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode top-k emitting each row's global slots in ascending position order.

    A row of at most ``topk`` candidates selects them all, in position
    order; a longer row's selection emits positions, which one more launch
    orders and maps to slots.
    """
    if logits.shape[1] <= topk:
        return _dsa_topk_indices(
            logits,
            seq_lens,
            seq_lens,
            block_table=block_table,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
            emit_positions=False,
        )
    _dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        topk=topk,
        out=out,
        lens_out=lens_out,
        block_table=block_table,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        emit_positions=True,
        warm_variants=False,
    )
    _sort_topk_rows(
        out,
        block_table,
        seq_lens,
        seq_lens,
        block_table_cols=block_table.shape[1],
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=True,
        compile_only=False,
    )
    return out, lens_out


def _check_slot_order(slot_order: str) -> None:
    if slot_order not in ("selection", "sorted"):
        raise ValueError(
            f"slot_order must be 'selection' or 'sorted', got {slot_order!r}"
        )


def _sort_topk_rows(
    out: torch.Tensor,
    block_table: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    block_table_cols: int,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    is_decode: bool,
    compile_only: bool,
) -> None:
    """Order each row of a positions-emitting selection in place, ascending.

    Decode rows become global slots through ``block_table``; prefill rows
    keep their logical offsets.
    """
    if out.shape[0] == 0:
        return
    grid = (out.shape[0],)
    launch = (
        partial(_dsa_sort_topk_kernel.warmup, grid=grid)
        if compile_only
        else _dsa_sort_topk_kernel[grid]
    )
    launch(
        out,
        block_table,
        row_starts,
        row_ends,
        out.stride(0),
        block_table_cols,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        IS_DECODE=is_decode,
        SEGMENT_WORDS=_SORT_TOPK_SEGMENT_WORDS,
        num_warps=_SORT_TOPK_NUM_WARPS,
        **extern_compile_options(),
    )


def gluon_dsa_logical_topk_gfx950(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the largest values from independent logical FP32 rows.

    ``row_starts`` and ``row_ends`` describe an inclusive/exclusive candidate
    range in every logits row. Returned indices are logical columns in
    ``logits``; this entry point never performs DSA page-table remapping.
    Callers must provide bounds satisfying ``0 <= start <= end <= cols``.

    Args:
        logits: Contiguous CUDA FP32 scores shaped ``[rows, cols]``.
        row_starts: Contiguous CUDA int32 inclusive bounds shaped ``[rows]``.
        row_ends: Contiguous CUDA int32 exclusive bounds shaped ``[rows]``.
        topk: Number of candidates to select per row.
        out: Optional contiguous CUDA int32 destination shaped ``[rows, topk]``.
        lens_out: Optional contiguous CUDA int32 destination shaped ``[rows]``.
        warm_variants: Also compile, without launching, the selection kernels
            other row and column counts pick (``_warm_prefill_topk``), for
            startup warmup.

    Returns:
        Logical column indices padded with ``-1`` and valid counts per row.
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
        emit_positions=False,
        warm_variants=warm_variants,
    )


def gluon_dsa_row_bounded_logical_topk_gfx950(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    ascending: bool = False,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gluon_dsa_logical_topk_gfx950` for rows whose ranges are far
    narrower than ``logits``, such as KVP ranks' owned candidates in a
    max-model-len-wide buffer.

    One workgroup selects each row over its own range, so the cost follows
    the rows' lengths, not the buffer's width; the width-planned kernels
    scan the whole width. For very long rows the persistent kernel's split
    rows are faster.

    Args and returns as :func:`gluon_dsa_logical_topk_gfx950`, except that
    ``row_starts`` may be None: every row then starts at column 0, without
    a launch filling zeros to say so. Without ``ascending`` the order of a
    row's columns and the choice among scores that tie at the cutoff can
    differ from launch to launch. With it the columns ascend and the tied ones
    follow FlashInfer's order, for one more launch; it needs ``row_starts``
    None. ``warm_variants`` also compiles, without launching, what another row
    count or width picks.
    """
    if ascending and row_starts is not None:
        raise ValueError("ascending row-bounded top-k needs rows from column 0")
    topk = int(topk)
    out, lens_out = _check_logical_topk_args(
        logits,
        row_ends if row_starts is None else row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )
    rows, cols = logits.shape
    if rows == 0:
        return out, lens_out
    select = partial(
        _dsa_oneblock_topk_indices,
        logits,
        # No block table outside decode; any int32 pointer stands in.
        row_ends,
        row_starts,
        row_ends,
        block_table_cols=0,
        page_size=1,
        topk=topk,
        q_len_per_req=1,
        is_decode=False,
        emit_positions=False,
        flashinfer_ties=ascending,
        plan=_ROW_BOUNDED_ONEBLOCK_PLAN,
        out=out,
        lens_out=lens_out,
    )
    sort = partial(
        _sort_topk_rows,
        out,
        row_ends,
        row_starts,
        row_ends,
        block_table_cols=0,
        page_size=1,
        topk=topk,
        q_len_per_req=1,
        is_decode=False,
    )
    if warm_variants:
        for waves_per_eu in (0, _ONEBLOCK_SHARED_CU_WAVES_PER_EU):
            select(compile_only=True, waves_per_eu=waves_per_eu)
        if ascending:
            sort(compile_only=True)
        _launch_dsa_topk_plan(
            logits,
            row_ends,
            row_ends,
            block_table=row_ends,
            block_table_cols=0,
            page_size=1,
            topk=topk,
            q_len_per_req=1,
            is_decode=False,
            emit_positions=False,
            flashinfer_ties=False,
            plan=_TopKLaunchPlan("trivial"),
            out=out,
            lens_out=lens_out,
            compile_only=True,
        )
    if cols <= topk:
        return _dsa_topk_indices(
            logits,
            torch.zeros_like(row_ends) if row_starts is None else row_starts,
            row_ends,
            topk=topk,
            out=out,
            lens_out=lens_out,
            emit_positions=False,
        )
    select(compile_only=False)
    if ascending:
        sort(compile_only=False)
    return out, lens_out


def row_bounded_candidates_supported(logits: torch.Tensor, topk: int) -> bool:
    """Whether :func:`gluon_dsa_row_bounded_candidates_gfx950` serves
    ``logits``' rows: wider than ``topk``, which the one-workgroup radix
    selection needs. Host values only."""
    return logits.shape[1] > int(topk)


def gluon_dsa_row_bounded_candidates_gfx950(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    pages: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    scores_out: torch.Tensor | None,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gluon_dsa_row_bounded_logical_topk_gfx950` over rows from
    column 0, then its selection as ``gather_index_candidates`` returns it,
    in one launch.

    Args:
        logits: FP32 ``[rows, cols]`` scores, each row's first ``row_ends``
            columns live, ``cols`` wider than ``topk``
            (:func:`row_bounded_candidates_supported`).
        row_ends: int32 ``[rows]`` live columns of each row.
        pages: int32 ``[rows, page_cols]`` logical page of each row's
            ``page_size`` columns, rows contiguous.
        page_size: Columns of a page.
        topk: Candidates a row selects.
        scores_out: FP32 ``[rows, topk]`` (unit inner stride) that receives
            the selected scores, or None for packed position/score records.
        warm_variants: Also compile, without launching, the variant another
            row count picks.

    Returns:
        int32 ``[rows, topk]`` logical positions (``page * page_size +``
        the column within its page; ``-1`` empty or where the score is not
        above ``-inf``) and FP32 scores (``-inf`` there). Without ``scores_out``
        both are views into interleaved records. The order within
        a row, and the choice among scores that tie at the cutoff, can differ
        from launch to launch.
    """
    topk = int(topk)
    if not row_bounded_candidates_supported(logits, topk):
        raise ValueError(
            f"row-bounded candidates need rows wider than {topk}, got "
            f"{logits.shape[1]}"
        )
    out, lens_out = _check_logical_topk_args(
        logits,
        row_ends,
        row_ends,
        topk=topk,
        out=None,
        lens_out=None,
        pack_records=scores_out is None,
    )
    rows = logits.shape[0]
    if pages.dtype != torch.int32 or pages.shape[0] != rows or pages.stride(1) != 1:
        raise ValueError("candidate pages need int32 [rows, pages], rows contiguous")
    if scores_out is not None and (
        scores_out.dtype != torch.float32
        or scores_out.shape != (rows, topk)
        or scores_out.stride(1) != 1
    ):
        raise ValueError(f"candidate scores need FP32 [{rows}, {topk}] rows")
    result = (
        (out[..., 0], out[..., 1].view(torch.float32))
        if scores_out is None
        else (out, scores_out)
    )
    if rows == 0:
        return result
    select = partial(
        _dsa_oneblock_topk_indices,
        logits,
        # No block table outside decode; any int32 pointer stands in.
        row_ends,
        None,
        row_ends,
        block_table_cols=0,
        page_size=1,
        topk=topk,
        q_len_per_req=1,
        is_decode=False,
        emit_positions=False,
        flashinfer_ties=False,
        plan=_ROW_BOUNDED_ONEBLOCK_PLAN,
        out=out,
        lens_out=lens_out,
        candidates=(pages, scores_out, int(page_size)),
    )
    if warm_variants:
        for waves_per_eu in (0, _ONEBLOCK_SHARED_CU_WAVES_PER_EU):
            select(compile_only=True, waves_per_eu=waves_per_eu)
    select(compile_only=False)
    return result


def _check_logical_topk_args(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    pack_records: bool = False,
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

    expected_out_shape = (rows, topk, 2) if pack_records else (rows, topk)
    if out is None:
        out = torch.empty(expected_out_shape, dtype=torch.int32, device=logits.device)
    else:
        if out.shape != expected_out_shape:
            raise ValueError(
                f"out must have shape {expected_out_shape}, got {tuple(out.shape)}"
            )
        if out.dtype != torch.int32:
            raise TypeError(f"out must be int32, got {out.dtype}")
        if out.device != logits.device:
            raise ValueError("out must be on the same device as logits")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    expected_lens_shape = (rows,)
    if lens_out is None:
        lens_out = torch.empty(
            expected_lens_shape, dtype=torch.int32, device=logits.device
        )
    else:
        if lens_out.shape != expected_lens_shape:
            raise ValueError(
                "lens_out must have shape "
                f"{expected_lens_shape}, got {tuple(lens_out.shape)}"
            )
        if lens_out.dtype != torch.int32:
            raise TypeError(f"lens_out must be int32, got {lens_out.dtype}")
        if lens_out.device != logits.device:
            raise ValueError("lens_out must be on the same device as logits")
        if not lens_out.is_contiguous():
            raise ValueError("lens_out must be contiguous")
    return out, lens_out


def gluon_dsa_kpool_prefill_logits_gfx950(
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
    ordered_head_fold: bool = False,
    out: torch.Tensor | None = None,
    row_ends_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a local GLM KPool prefill window with the GFX950 Gluon scorer.

    Each output column represents the global pool ``pool_offset + column``.
    Only complete pools visible at each query row are written. ``row_ends``
    returns the exclusive local bound for every row, so a length-aware top-k
    can ignore untouched output capacity.

    Args:
        q: BF16 queries shaped ``[tokens, 32, 128]``.
        pooled_k_cache: Page-major scaled-FP8 pooled keys. Each page stores all
            FP8 key rows followed by one FP32 scale per row. Padded page strides
            are supported.
        weights: BF16 or FP32 signed head weights shaped ``[tokens, 32]``.
        causal_lens: Int32 visible raw-token counts shaped ``[tokens]``.
        req_ids: Int32 request row for each query token.
        index_block_table: Int32 logical-pool to physical-page mapping.
        pool_size: Raw tokens represented by a pooled key. Must be ``4``.
        page_size: Pooled keys per physical page. Must be ``16``.
        pool_offset: First global pool represented by output column zero.
        window_cols: Number of local output columns.
        softmax_scale: Model scale applied after the weighted per-head ReLU
            reduction.
        ordered_head_fold: When true, accumulate the 32 signed head
            contributions from logical head zero through 31 instead of using
            the MFMA layout's tree reduction.
        out: Optional contiguous FP32 destination ``[tokens, window_cols]``.
        row_ends_out: Optional contiguous int32 destination ``[tokens]``.

    Returns:
        ``(logits, row_ends)`` with local-window logits and exclusive valid
        bounds. The default valid scores equal
        ``softmax_scale * sum(weights * relu(query @ pooled_key))``.
    """
    pool_size = int(pool_size)
    page_size = int(page_size)
    pool_offset = int(pool_offset)
    window_cols = int(window_cols)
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
    if weights.shape != q.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(q.shape[:2])}, got {tuple(weights.shape)}"
        )
    if weights.stride(-1) != 1:
        raise ValueError("weights must have a contiguous head axis")
    if pool_size != 4 or page_size != 16:
        raise ValueError(
            "KPool Gluon scorer requires pool_size=4 and page_size=16, got "
            f"pool_size={pool_size}, page_size={page_size}"
        )
    if pool_offset < 0:
        raise ValueError(f"pool_offset must be nonnegative, got {pool_offset}")
    if window_cols <= 0:
        raise ValueError(f"window_cols must be positive, got {window_cols}")

    row_bytes = 128 + 4
    compact_page_bytes = page_size * row_bytes
    cache_shape_ok = (
        pooled_k_cache.dim() == 2 and pooled_k_cache.shape[1] == compact_page_bytes
    ) or (
        pooled_k_cache.dim() == 3
        and tuple(pooled_k_cache.shape[1:]) == (page_size, row_bytes)
    )
    if not cache_shape_ok:
        raise ValueError(
            "pooled_k_cache must have shape "
            f"[pages, {compact_page_bytes}] or [pages, {page_size}, {row_bytes}], "
            f"got {tuple(pooled_k_cache.shape)}"
        )
    if pooled_k_cache.dtype != torch.uint8:
        raise TypeError(f"pooled_k_cache must be uint8, got {pooled_k_cache.dtype}")
    cache_page_stride_bytes = int(pooled_k_cache.stride(0))
    packed_within_page = (
        pooled_k_cache.dim() == 2 or pooled_k_cache.stride(1) == row_bytes
    )
    if (
        pooled_k_cache.stride(-1) != 1
        or not packed_within_page
        or cache_page_stride_bytes < compact_page_bytes
        or cache_page_stride_bytes % 4
        or pooled_k_cache.storage_offset() % 4
    ):
        raise ValueError(
            "pooled_k_cache requires byte-contiguous rows and a nonoverlapping, "
            "4-byte-aligned page stride"
        )

    tokens = int(q.shape[0])
    for name, value in (("causal_lens", causal_lens), ("req_ids", req_ids)):
        if value.shape != (tokens,):
            raise ValueError(f"{name} must have shape {(tokens,)}, got {value.shape}")
        if value.dtype != torch.int32:
            raise TypeError(f"{name} must be int32, got {value.dtype}")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if index_block_table.dim() != 2:
        raise ValueError(
            f"index_block_table must be 2-D, got shape={tuple(index_block_table.shape)}"
        )
    if index_block_table.dtype != torch.int32:
        raise TypeError(
            f"index_block_table must be int32, got {index_block_table.dtype}"
        )
    if index_block_table.stride(-1) != 1:
        raise ValueError("index_block_table must have contiguous page columns")
    if tokens and index_block_table.shape[0] == 0:
        raise ValueError("index_block_table must have at least one request row")
    for name, value in (
        ("weights", weights),
        ("pooled_k_cache", pooled_k_cache),
        ("causal_lens", causal_lens),
        ("req_ids", req_ids),
        ("index_block_table", index_block_table),
    ):
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")

    expected_logits = (tokens, window_cols)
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
    if row_ends_out is None:
        row_ends_out = torch.empty((tokens,), dtype=torch.int32, device=q.device)
    elif (
        row_ends_out.shape != (tokens,)
        or row_ends_out.dtype != torch.int32
        or row_ends_out.device != q.device
        or not row_ends_out.is_contiguous()
    ):
        raise ValueError(
            "row_ends_out must be contiguous int32 on q.device with shape "
            f"{(tokens,)}, got shape={tuple(row_ends_out.shape)}, "
            f"dtype={row_ends_out.dtype}, device={row_ends_out.device}, "
            f"contiguous={row_ends_out.is_contiguous()}"
        )
    if tokens == 0:
        return out, row_ends_out

    max_candidates = int(index_block_table.shape[1]) * page_size
    if max_candidates and pooled_k_cache.shape[0] == 0:
        raise ValueError("a nonempty index_block_table requires pooled cache pages")
    if max_candidates == 0 or pool_offset >= max_candidates:
        row_ends_out.zero_()
        return out, row_ends_out

    block_n = 128
    num_warps = 4
    gluon_kpool_prefill_topk_fp8_gfx950[(tokens, 1)](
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
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=cache_page_stride_bytes,
        POOL_SIZE=pool_size,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        WINDOW_COLS=window_cols,
        NUM_WARPS=num_warps,
        ORDERED_HEAD_FOLD=ordered_head_fold,
        USE_BUFFER_LOAD=pooled_k_cache.untyped_storage().nbytes() < 2**31,
        USE_BUFFER_STORE=out.nbytes < 2**31,
        num_warps=num_warps,
        waves_per_eu=4,
    )
    return out, row_ends_out


# A pure function of a few launch sizes; memoized so every prefill layer of a
# batch reuses the first layer's choice.
@lru_cache(maxsize=4096)
def _kpool_plan_layout(
    row_blocks: int, cols: int, compute_units: int
) -> tuple[int, int]:
    """Chunk width and column splits of a KPool plan scorer launch.

    Chunk widths are power-of-two multiples of the 64-key tile up to the
    1024 staged key rows. A launch of ``row_blocks * splits`` programs puts
    ``cdiv(programs, compute_units)`` on each CU, and a program scans
    ``cdiv(chunks, splits)`` chunks of ``chunk_cols`` of the ``cols`` columns,
    costed by the ``_KPOOL_PLAN_*`` model. Narrow chunks let a few row blocks
    over a short window occupy every CU; wide chunks amortize the set-up over
    long windows. Take the layout of the fewest modeled tile times: the
    widest chunks, then the fewest splits, on ties.
    """
    best = None
    chunk_cols = _KPOOL_PLAN_CHUNK_N
    while chunk_cols >= _KPOOL_PLAN_BLOCK_N:
        chunks = triton.cdiv(cols, chunk_cols)
        chunk_time = (
            chunk_cols // _KPOOL_PLAN_BLOCK_N + _KPOOL_PLAN_CHUNK_OVERHEAD_TILES
        )
        splits = 1
        while splits <= chunks:
            program_chunks = triton.cdiv(chunks, splits)
            programs = row_blocks * splits
            program_time = (
                _KPOOL_PLAN_PROGRAM_OVERHEAD_TILES + program_chunks * chunk_time
            )
            percent = _KPOOL_PLAN_SHARED_CU_PERCENT if programs > compute_units else 100
            time = triton.cdiv(programs, compute_units) * program_time * percent
            if best is None or time < best[0]:
                best = (time, chunk_cols, splits)
            # Split counts short of the next one that gives each program fewer
            # chunks only add programs.
            splits = (
                triton.cdiv(chunks, program_chunks - 1)
                if program_chunks > 1
                else chunks + 1
            )
        chunk_cols //= 2
    return best[1], best[2]


def gluon_dsa_kpool_prefill_plan_logits_gfx950(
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
    ordered_head_fold: bool = False,
    out: torch.Tensor | None = None,
    row_ends_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a KPool window through the current physical-slot prefill plan.

    ``pool_workspace_slots`` stores physical pooled-cache rows in request-local
    logical order. ``row_starts`` and ``row_ends`` select the visible prefix for
    every query row. Output columns remain request-local pool ids beginning at
    ``pool_offset``; ``out`` rows may be any stride apart (a window of a wider
    logits buffer) and only each row's first ``row_ends_out`` columns are
    written. See ``gluon_kpool_prefill_topk_fp8_plan_gfx950``.
    """
    pool_size = int(pool_size)
    page_size = int(page_size)
    pool_offset = int(pool_offset)
    window_cols = int(window_cols)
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
    if pool_offset < 0:
        raise ValueError(f"pool_offset must be nonnegative, got {pool_offset}")
    if window_cols <= 0:
        raise ValueError(f"window_cols must be positive, got {window_cols}")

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
        ("weights", weights),
        ("pooled_k_cache", pooled_k_cache),
        ("pool_workspace_slots", pool_workspace_slots),
        ("row_starts", row_starts),
        ("row_ends", row_ends),
    ):
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
    for name, value in (
        ("pool_workspace_slots", pool_workspace_slots),
        ("row_starts", row_starts),
        ("row_ends", row_ends),
    ):
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    expected_logits = (tokens, window_cols)
    if out is None:
        out = torch.empty(expected_logits, dtype=torch.float32, device=q.device)
    elif (
        out.shape != expected_logits
        or out.dtype != torch.float32
        or out.device != q.device
        or out.stride(1) != 1
        or (tokens > 1 and out.stride(0) < window_cols)
    ):
        raise ValueError(
            "out must be FP32 rows of contiguous columns on q.device with shape "
            f"{expected_logits}, got shape={tuple(out.shape)}, dtype={out.dtype}, "
            f"device={out.device}, strides={out.stride()}"
        )
    if row_ends_out is None:
        row_ends_out = torch.empty((tokens,), dtype=torch.int32, device=q.device)
    elif (
        row_ends_out.shape != (tokens,)
        or row_ends_out.dtype != torch.int32
        or row_ends_out.device != q.device
        or not row_ends_out.is_contiguous()
    ):
        raise ValueError("row_ends_out must be contiguous int32 on q.device")
    if tokens == 0:
        return out, row_ends_out
    workspace_rows = int(pool_workspace_slots.numel())
    if workspace_rows and pooled_k_cache.shape[0] == 0:
        raise ValueError("a nonempty prefill plan requires pooled cache pages")
    # The query and workspace-slot loads take 32-bit buffer offsets.
    if tokens * q.stride(0) * q.element_size() >= 2**31:
        raise ValueError("KPool plan scorer requires fewer than 2**30 query elements")
    if workspace_rows * pool_workspace_slots.element_size() >= 2**31:
        raise ValueError("KPool plan scorer requires fewer than 2**28 workspace rows")

    # No row's window extends past the workspace, so chunks and splits divide
    # only the columns some row can reach.
    scored_cols = max(min(window_cols, workspace_rows - pool_offset), 1)
    row_blocks = triton.cdiv(tokens, _KPOOL_PLAN_ROWS)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    chunk_cols, splits = _kpool_plan_layout(
        row_blocks, scored_cols, _device_compute_units(device_index)
    )
    gluon_kpool_prefill_topk_fp8_plan_gfx950[(row_blocks, splits)](
        q,
        weights,
        pooled_k_cache.view(torch.float8_e4m3fn),
        pooled_k_cache.view(torch.float32),
        pool_workspace_slots,
        row_starts,
        row_ends,
        out,
        row_ends_out,
        tokens,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        out.stride(0),
        float(softmax_scale),
        workspace_rows,
        pool_offset,
        scored_cols,
        chunk_cols,
        PAGE_SIZE=page_size,
        PAGE_STRIDE_BYTES=cache_page_stride_bytes,
        HEAD_DIM=q.shape[2],
        ROWS=_KPOOL_PLAN_ROWS,
        BLOCK_N=_KPOOL_PLAN_BLOCK_N,
        CHUNK_N=_KPOOL_PLAN_CHUNK_N,
        WARPS_M=_KPOOL_PLAN_NUM_WARPS,
        NUM_STAGES=_KPOOL_PLAN_NUM_STAGES,
        ORDERED_HEAD_FOLD=ordered_head_fold,
        # Buffer loads take 32-bit byte offsets from the view's first page.
        USE_BUFFER_LOAD=(pooled_k_cache.shape[0] - 1) * cache_page_stride_bytes
        + compact_page_bytes
        < 2**31,
        USE_BUFFER_STORE=((tokens - 1) * out.stride(0) + window_cols)
        * out.element_size()
        < 2**31,
        num_warps=_KPOOL_PLAN_NUM_WARPS,
        waves_per_eu=_KPOOL_PLAN_WAVES_PER_EU,
        # Within two waves' 256 VGPRs, the default scheduler spills;
        # iterative-ilp does not.
        llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp",
    )
    return out, row_ends_out


def launch_gluon_dsa_decode_topk_fp8_gfx950(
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
        raise RuntimeError("Gluon DSA paged top-k requires an FP8 index_k_cache")
    _, page_stride_bytes = _check_packed_fp8_inputs(
        q, index_k_cache, weights, int(page_size)
    )
    if not weights.is_contiguous():
        weights = weights.contiguous()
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
            torch.empty((0, int(topk)), dtype=torch.int32, device=q.device)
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
        (q.shape[0], max_seq_len), dtype=torch.float32, device=q.device
    )
    block_n = 32
    score_grid = (q.shape[0], triton.cdiv(max_seq_len, block_n))
    gluon_dsa_decode_topk_fp8_gfx950[score_grid](
        q,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        seq_lens,
        block_table,
        logits,
        block_table.stride(0),
        logits.stride(0),
        page_size=int(page_size),
        page_stride_bytes=page_stride_bytes,
        max_seq_len=max_seq_len,
        num_heads=q.shape[1],
        head_dim=q.shape[2],
        num_groups=q.shape[2] // 128,
        softmax_scale=float(softmax_scale),
        q_len_per_req=q_len_per_req,
        BLOCK_N=block_n,
        BLOCK_D=128,
        num_warps=4,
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
        emit_positions=False,
    )


def launch_gluon_dsa_prefill_topk_fp8_gfx950(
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
            "Gluon DSA top-k requires an FP8 index_k_cache and page_size"
        )
    _, page_stride_bytes = _check_packed_fp8_inputs(
        q, index_k_cache, weights, int(page_size)
    )
    if not weights.is_contiguous():
        weights = weights.contiguous()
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
            (end - start, seq_len_sum), dtype=torch.float32, device=q.device
        )
        gluon_dsa_prefill_topk_fp8_gfx950[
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
            logits.stride(0),
            seq_len_sum=seq_len_sum,
            page_size=int(page_size),
            page_stride_bytes=page_stride_bytes,
            num_heads=q.shape[1],
            head_dim=q.shape[2],
            num_groups=q.shape[2] // 128,
            softmax_scale=float(softmax_scale),
            BLOCK_N=block_n,
            BLOCK_D=128,
            num_warps=4,
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
            emit_positions=True,
        )
    return out, lens_out


def _scaled_plane_page_stride(
    index_k_cache: torch.Tensor, page_size: int, row_bytes: int
) -> int:
    """Validate a packed or page-planar index-K plane of ``row_bytes`` rows;
    return its page stride in bytes."""
    if page_size != 64:
        raise ValueError(
            f"standard-cache DSA scorer requires page_size=64, got {page_size}"
        )
    if index_k_cache.dtype != torch.uint8:
        raise TypeError("index_k_cache must be a uint8 tensor")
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
    return page_stride_bytes


def _check_standard_scorer_inputs(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
    row_bytes: int = 128 + 4,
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
    page_stride_bytes = _scaled_plane_page_stride(index_k_cache, page_size, row_bytes)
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


def _check_standard_decode_metadata(
    q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    q_len_per_req: int,
) -> None:
    if seq_lens.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise TypeError("seq_lens and block_table must be int32")
    if not seq_lens.is_contiguous() or not block_table.is_contiguous():
        raise ValueError("seq_lens and block_table must be contiguous")
    if seq_lens.device != q.device or block_table.device != q.device:
        raise ValueError("decode metadata must be on the same device as q")
    if q.shape[0] != seq_lens.numel() * q_len_per_req:
        raise ValueError("q rows must equal seq_lens rows times q_len_per_req")
    if block_table.dim() != 2 or block_table.shape[0] < seq_lens.numel():
        raise ValueError("block_table must have at least one row per request")


def _check_standard_prefill_metadata(
    q: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> None:
    if (
        kv_workspace_slots.dtype != torch.int64
        or row_starts.dtype != torch.int32
        or row_ends.dtype != torch.int32
    ):
        raise TypeError("workspace slots must be int64 and row bounds must be int32")
    if (
        kv_workspace_slots.shape != (kv_workspace_slots.numel(),)
        or row_starts.shape != (q.shape[0],)
        or row_ends.shape != (q.shape[0],)
    ):
        raise ValueError("workspace slots must be 1-D and row bounds must be [tokens]")
    if not (
        kv_workspace_slots.is_contiguous()
        and row_starts.is_contiguous()
        and row_ends.is_contiguous()
    ):
        raise ValueError("prefill metadata must be contiguous")
    if not (
        kv_workspace_slots.device == row_starts.device == row_ends.device == q.device
    ):
        raise ValueError("prefill metadata must be on the same device as q")


def _check_bf16_scorer_inputs(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
) -> None:
    """Validate BF16 queries against a bf16 ``[slots, 128]`` index-K plane."""
    if q.dtype != torch.bfloat16:
        raise TypeError(f"bf16 index-K scorer expects BF16 q, got {q.dtype}")
    if q_scales is not None:
        raise ValueError("bf16 index-K scorer takes no q_scales")
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"DSA weights must be BF16 or FP32, got {weights.dtype}")
    if q.dim() != 3 or q.shape[1] not in (32, 64) or q.shape[2] != 128:
        raise ValueError(
            "bf16 index-K scorer requires q=[tokens, 32|64, 128], got "
            f"{tuple(q.shape)}"
        )
    if weights.shape != q.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(q.shape[:2])}, got {tuple(weights.shape)}"
        )
    if q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("q and weights must have contiguous innermost dimensions")
    if page_size != 64:
        raise ValueError(f"bf16 index-K scorer requires page_size=64, got {page_size}")
    if (
        index_k_cache.dtype != torch.bfloat16
        or index_k_cache.dim() != 2
        or index_k_cache.shape[1] != q.shape[2]
    ):
        raise TypeError(
            f"index_k_cache must be a bf16 [slots, {q.shape[2]}] plane, got "
            f"{index_k_cache.dtype} {tuple(index_k_cache.shape)}"
        )
    if not index_k_cache.is_contiguous():
        raise ValueError("bf16 index_k_cache must be contiguous")
    if weights.device != q.device or index_k_cache.device != q.device:
        raise ValueError("q, weights, and index_k_cache must be on the same device")


def _standard_decode_logits(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    page_stride_bytes: int,
    q_is_fp8: bool,
    softmax_scale: float,
    q_len_per_req: int,
) -> torch.Tensor:
    """Score every token of each row's pages in the standard paged cache."""
    max_candidates = int(block_table.shape[1]) * int(page_size)
    logits = torch.empty(
        (q.shape[0], max_candidates), dtype=torch.float32, device=q.device
    )
    rows = _next_power_of_two(q_len_per_req)
    shape = _standard_decode_shape(rows, q_is_fp8)
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # Sized to the GPU: programs split the batch's pages in equal runs.
    grid = (shape.programs_per_cu * _device_compute_units(device_index),)
    q_scale_arg = q_scales if q_scales is not None else weights
    gluon_dsa_decode_topk_standard_gfx950[grid](
        q,
        q_scale_arg,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        seq_lens,
        block_table,
        logits,
        seq_lens.numel(),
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
        ROWS=rows,
        WARPS_M=shape.warps_m,
        WARPS_N=shape.warps_n,
        NUM_STAGES=_STANDARD_DECODE_NUM_STAGES,
        RUN_PAGES=_STANDARD_DECODE_RUN_PAGES,
        BATCH_PAD=max(64, _next_power_of_two(seq_lens.numel())),
        Q_IS_FP8=q_is_fp8,
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=shape.warps_m * shape.warps_n,
        waves_per_eu=shape.waves_per_eu,
    )
    return logits


def launch_gluon_dsa_decode_topk_standard_gfx950(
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
    slot_order: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the standard paged cache and return global top-k slots.

    ``slot_order`` is ``"selection"`` (the selection's own order) or
    ``"sorted"`` (each row's slots in ascending token position order).
    """
    del plan, seq_lens_2d
    _check_slot_order(slot_order)
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(f"q_len_per_req must be in 1..8, got {q_len_per_req}")
    if index_k_cache is None:
        raise RuntimeError("standard-cache DSA scorer requires index_k_cache")
    _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size)
    )
    _check_standard_decode_metadata(q, seq_lens, block_table, q_len_per_req)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    max_candidates = int(block_table.shape[1]) * int(page_size)
    if max_candidates == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    logits = _standard_decode_logits(
        q,
        q_scales,
        index_k_cache,
        weights,
        seq_lens,
        block_table,
        page_size=int(page_size),
        page_stride_bytes=page_stride_bytes,
        q_is_fp8=q_is_fp8,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
    )
    if slot_order == "sorted":
        return _dsa_decode_sorted_topk_slots(
            logits,
            seq_lens,
            block_table,
            page_size=int(page_size),
            topk=topk,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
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
        emit_positions=False,
    )


def _standard_prefill_logits(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    page_size: int,
    page_stride_bytes: int,
    q_is_fp8: bool,
    softmax_scale: float,
) -> torch.Tensor:
    """Score the workspace slots of each row in the standard cache."""
    rows = q.shape[0]
    workspace_rows = int(kv_workspace_slots.numel())
    q_scale_arg = q_scales if q_scales is not None else weights
    block_n = 128
    num_warps = 4
    waves_per_eu = 4 if q.shape[1] == 32 else 2
    logits = torch.empty((rows, workspace_rows), dtype=torch.float32, device=q.device)
    gluon_dsa_prefill_topk_standard_gfx950[(rows, 1)](
        q,
        q_scale_arg,
        index_k_cache.view(torch.float8_e4m3fn),
        index_k_cache.view(torch.float32),
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        row_starts,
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
        PAGE_SIZE=int(page_size),
        PAGE_STRIDE_BYTES=page_stride_bytes,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        NUM_WARPS=num_warps,
        Q_IS_FP8=q_is_fp8,
        USE_BUFFER_LOAD=(
            (index_k_cache.shape[0] - 1) * index_k_cache.stride(0)
            + index_k_cache.shape[1]
            < 2**31
        ),
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=num_warps,
        waves_per_eu=waves_per_eu,
    )
    return logits


def launch_gluon_dsa_prefill_topk_standard_gfx950(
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
    slot_order: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score workspace slots and return request-relative top-k positions.

    ``slot_order`` is ``"selection"`` (the selection's own order) or
    ``"sorted"`` (each row's ids ascending).
    """
    del index_k_fp8, index_k_scale
    _check_slot_order(slot_order)
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError("standard-cache DSA scorer requires cache and page_size")
    _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size)
    )
    _check_standard_prefill_metadata(q, kv_workspace_slots, row_starts, row_ends)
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

    max_query_rows = q.shape[0]
    if max_logits_bytes is not None:
        max_query_rows = max(1, int(max_logits_bytes) // (max(workspace_rows, 1) * 4))
    dummy_table = row_starts
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = _standard_prefill_logits(
            q[start:end],
            None if q_scales is None else q_scales[start:end],
            index_k_cache,
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            page_size=int(page_size),
            page_stride_bytes=page_stride_bytes,
            q_is_fp8=q_is_fp8,
            softmax_scale=softmax_scale,
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
            emit_positions=True,
        )
        if slot_order == "sorted" and workspace_rows > topk:
            # A row of at most topk candidates already selects them in order.
            _sort_topk_rows(
                out[start:end],
                dummy_table,
                row_starts[start:end],
                row_ends[start:end],
                block_table_cols=0,
                page_size=1,
                topk=topk,
                q_len_per_req=1,
                is_decode=False,
                compile_only=False,
            )
    return out, lens_out


def launch_gluon_dsa_decode_topk_bf16_gfx950(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a bf16 paged index-K plane and return global top-k slots.

    Args:
        q: BF16 ``[tokens, 32|64, 128]`` index queries, ``q_len_per_req``
            consecutive rows per request.
        weights: BF16 or FP32 ``[tokens, heads]`` head weights; the row
            stride may be padded.
        seq_lens: int32 ``[requests]`` full KV lengths; row ``j`` of a request
            scores the first ``seq_lens - (q_len_per_req - 1) + j`` positions.
        block_table: int32 ``[requests, max_pages]`` pages of ``page_size``
            rows of the plane.
        page_size: Rows per page; 64.
        topk: Slots to select; 512, 1024, or 2048.
        softmax_scale: Positive scale applied to every score.
        q_len_per_req: Query rows per request, 1..8.
        index_k_cache: Contiguous bf16 ``[slots, 128]`` plane.
        q_scales: Must be ``None``; BF16 queries carry no scales.
        seq_lens_2d: Unused; per-row bounds derive from ``seq_lens``.
        plan: Unused.
        out: Optional int32 ``[tokens, topk]`` output.
        lens_out: Optional int32 ``[tokens]`` output.

    Returns:
        ``(slots, lens)``: selected global slots padded with ``-1`` and the
        count of valid slots per query row.
    """
    del plan, seq_lens_2d
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(f"q_len_per_req must be in 1..8, got {q_len_per_req}")
    if index_k_cache is None:
        raise RuntimeError("bf16 index-K scorer requires index_k_cache")
    _check_bf16_scorer_inputs(q, q_scales, weights, index_k_cache, int(page_size))
    _check_standard_decode_metadata(q, seq_lens, block_table, q_len_per_req)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    max_candidates = int(block_table.shape[1]) * int(page_size)
    if max_candidates == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    logits = torch.empty(
        (q.shape[0], max_candidates), dtype=torch.float32, device=q.device
    )
    # One program per request; bucket its rows so q_len_per_req stays runtime.
    rows = _next_power_of_two(q_len_per_req)
    warps_m = min(rows, _BF16_DECODE_NUM_WARPS)
    warps_n = _BF16_DECODE_NUM_WARPS // warps_m
    block_n = max(_BF16_DECODE_BLOCK_N, 32 * warps_n)
    grid = (
        seq_lens.numel(),
        triton.cdiv(max_candidates, _BF16_DECODE_CHUNK_N),
    )
    gluon_dsa_decode_topk_bf16_gfx950[grid](
        q,
        index_k_cache,
        weights,
        seq_lens,
        block_table,
        logits,
        q.shape[0],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        block_table.stride(0),
        logits.stride(0),
        float(softmax_scale),
        max_candidates,
        q_len_per_req,
        PAGE_SIZE=int(page_size),
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        ROWS=rows,
        BLOCK_N=block_n,
        CHUNK_N=_BF16_DECODE_CHUNK_N,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_STAGES=_BF16_DECODE_NUM_STAGES,
        USE_BUFFER_LOAD=index_k_cache.nbytes < 2**31,
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        num_warps=_BF16_DECODE_NUM_WARPS,
        # Eight rows of 64 heads need the registers of a single wave per SIMD.
        waves_per_eu=1 if rows * q.shape[1] > 256 else 2,
        llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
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
        emit_positions=False,
    )


def launch_gluon_dsa_prefill_topk_bf16_gfx950(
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
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a bf16 index-K plane and return request-relative top-k positions.

    Args:
        q: BF16 ``[tokens, 32|64, 128]`` index queries.
        weights: BF16 or FP32 ``[tokens, heads]`` head weights; the row
            stride may be padded.
        kv_workspace_slots: int64 ``[workspace_rows]`` plane slot of every
            workspace row.
        row_starts: int32 ``[tokens]`` inclusive first workspace row.
        row_ends: int32 ``[tokens]`` exclusive last workspace row.
        topk: Rows to select; 512, 1024, or 2048.
        softmax_scale: Positive scale applied to every score.
        index_k_cache: Contiguous bf16 ``[slots, 128]`` plane.
        page_size: The plane's page size; 64. Slots address the plane
            directly, so it only validates the cache geometry.
        q_scales: Must be ``None``; BF16 queries carry no scales.
        max_logits_bytes: Optional cap on the temporary logits; query rows
            are scored in chunks that fit it.
        out: Optional int32 ``[tokens, topk]`` output.
        lens_out: Optional int32 ``[tokens]`` output.

    Returns:
        ``(rows, lens)``: selected positions relative to each row's start, padded with
        ``-1`` and the count of valid rows per query.
    """
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError("bf16 index-K scorer requires cache and page_size")
    _check_bf16_scorer_inputs(q, q_scales, weights, index_k_cache, int(page_size))
    _check_standard_prefill_metadata(q, kv_workspace_slots, row_starts, row_ends)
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

    max_query_rows = q.shape[0]
    if max_logits_bytes is not None:
        max_query_rows = max(1, int(max_logits_bytes) // (workspace_rows * 4))
    rows_per_program = _BF16_PREFILL_ROWS[q.shape[1]]
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = torch.empty(
            (end - start, workspace_rows), dtype=torch.float32, device=q.device
        )
        grid = (
            triton.cdiv(end - start, rows_per_program),
            triton.cdiv(workspace_rows, _BF16_PREFILL_CHUNK_N),
        )
        gluon_dsa_prefill_topk_bf16_gfx950[grid](
            q[start:end],
            index_k_cache,
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            logits,
            end - start,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            float(softmax_scale),
            workspace_rows,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            ROWS=rows_per_program,
            BLOCK_N=_BF16_PREFILL_BLOCK_N,
            CHUNK_N=_BF16_PREFILL_CHUNK_N,
            WARPS_M=_BF16_PREFILL_NUM_WARPS,
            WARPS_N=1,
            NUM_STAGES=_BF16_PREFILL_NUM_STAGES,
            USE_BUFFER_LOAD=index_k_cache.nbytes < 2**31,
            USE_BUFFER_STORE=logits.nbytes < 2**31,
            num_warps=_BF16_PREFILL_NUM_WARPS,
            waves_per_eu=_BF16_PREFILL_WAVES_PER_EU,
            llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
            emit_positions=True,
        )
    return out, lens_out


# Bytes of one 128-element index-K row of each scaled page format.
_SCALED_INDEX_K_ROW_BYTES = {"fp8_scaled": 128 + 4, "mxfp4": 64 + 4}


def _check_fp8_rows_scorer_inputs(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
    index_k_format: str = "fp8_scaled",
) -> int:
    """Validate queries against fp8_scaled or mxfp4 pages; return the page
    stride. fp8_scaled pages take BF16 or E4M3 queries; mxfp4 pages take
    only mxfp4 queries: uint8 ``[tokens, heads, 64]`` E2M1 codes and int32
    ``[tokens, heads]`` words of four UE8M0 scales."""
    if index_k_format not in _SCALED_INDEX_K_ROW_BYTES:
        raise ValueError(f"no multi-row scorer for index_k_format={index_k_format!r}")
    row_bytes = _SCALED_INDEX_K_ROW_BYTES[index_k_format]
    if (index_k_format == "mxfp4") != (q.dtype == torch.uint8):
        raise TypeError(
            "mxfp4 index keys score mxfp4 (uint8) queries, and only them, "
            f"got {q.dtype} queries for {index_k_format!r} keys"
        )
    if index_k_format != "mxfp4":
        _, page_stride_bytes, _ = _check_standard_scorer_inputs(
            q, q_scales, weights, index_k_cache, page_size, row_bytes
        )
        return page_stride_bytes
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"DSA weights must be BF16 or FP32, got {weights.dtype}")
    if q.dim() != 3 or q.shape[1] not in (32, 64) or q.shape[2] != 64:
        raise ValueError(
            "mxfp4 index queries must be uint8 [tokens, 32|64, 64], got "
            f"{tuple(q.shape)}"
        )
    if weights.shape != q.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(q.shape[:2])}, got {tuple(weights.shape)}"
        )
    if q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("q and weights must have contiguous innermost dimensions")
    if (
        q_scales is None
        or q_scales.dtype != torch.int32
        or q_scales.shape != q.shape[:2]
        or q_scales.stride(-1) != 1
    ):
        raise ValueError(
            "mxfp4 queries need int32 [tokens, heads] UE8M0 scale words with a "
            "contiguous head axis"
        )
    if any(t.device != q.device for t in (q_scales, weights, index_k_cache)):
        raise ValueError("q, q_scales, weights and index_k_cache must share a device")
    return _scaled_plane_page_stride(index_k_cache, page_size, row_bytes)


# The multi-row scorers' Q_FORMAT of each index-query dtype.
_ROWS_Q_FORMATS = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.uint8: "mxfp4",
}


def _rows_head_dim(q: torch.Tensor) -> int:
    """Elements per query head: an mxfp4 byte packs two."""
    return 2 * q.shape[2] if q.dtype == torch.uint8 else q.shape[2]


def _scaled_index_k_views(
    index_k_cache: torch.Tensor, index_k_format: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The key and scale pointers a multi-row scorer reads a scaled plane by:
    FP8 keys with fp32 scales, or E2M1 code bytes with each row's UE8M0
    scales as one int32 word."""
    if index_k_format == "mxfp4":
        return index_k_cache, index_k_cache.view(torch.int32)
    return index_k_cache.view(torch.float8_e4m3fn), index_k_cache.view(torch.float32)


def _fp8_rows_buffer_load(index_k_cache: torch.Tensor) -> bool:
    return (index_k_cache.shape[0] - 1) * index_k_cache.stride(0) + index_k_cache.shape[
        1
    ] < 2**31


def _fp8_rows_prefill_tile(
    tiles: tuple[tuple[int, int, int, int], ...],
    rows: int,
    cols: int,
    device: torch.device,
) -> tuple[int, int, int, int]:
    """The first of ``tiles`` whose grid gives every CU two programs, else the last."""
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    programs = 2 * _device_compute_units(device_index)
    for tile in tiles[:-1]:
        if triton.cdiv(rows, tile[0]) * triton.cdiv(cols, tile[2]) >= programs:
            return tile
    return tiles[-1]


def _fp8_rows_decode_splits(
    requests: int, chunks: int, waves_per_eu: int, device: torch.device
) -> int:
    # Programs per request: requests share one residency wave, two past 32 chunks each.
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    units = _device_compute_units(device_index)
    if requests * chunks <= _FP8_ROWS_DECODE_PROGRAMS_PER_CU * units:
        return chunks
    splits = max(1, triton.cdiv(waves_per_eu * units, requests))
    splits = min(max(splits, triton.cdiv(chunks, 32)), 2 * splits)
    return min(splits, chunks)


def _fp8_rows_decode_shape(
    rows: int, heads: int, *, q_fp8: bool
) -> tuple[int, int, int, int]:
    """Warps over rows and over keys, key block and waves per EU of a
    decode-row scorer launch with ``rows`` query rows per program."""
    warps_m = min(rows, _BF16_DECODE_NUM_WARPS)
    warps_n = _BF16_DECODE_NUM_WARPS // warps_m
    block_n = max(_BF16_DECODE_BLOCK_N, 32 * warps_n)
    waves_per_eu = 1 if rows * heads > 256 else 2
    if q_fp8 and heads == 32 and rows <= 4:
        waves_per_eu = _FP8_ROWS_DECODE_WAVES_PER_EU
    return warps_m, warps_n, block_n, waves_per_eu


def launch_gluon_dsa_decode_topk_fp8_rows_gfx950(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score fp8_scaled paged index keys and return global top-k slots.

    ``launch_gluon_dsa_decode_topk_bf16_gfx950``'s contract over the
    standard fp8_scaled pages (``launch_gluon_dsa_decode_topk_standard_gfx950``
    ``index_k_cache``) with BF16 queries, or E4M3 queries with FP32
    ``q_scales[token, head]`` on the FP8 MFMA: one program covers a request's
    rows, so each gathered key tile serves all of them. ``index_k_format``
    ``"mxfp4"`` pages take mxfp4 queries (``_check_fp8_rows_scorer_inputs``)
    on the E2M1 scaled MFMA.
    """
    del plan, seq_lens_2d
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(f"q_len_per_req must be in 1..8, got {q_len_per_req}")
    if index_k_cache is None:
        raise RuntimeError("fp8_scaled multi-row scorer requires index_k_cache")
    page_stride_bytes = _check_fp8_rows_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size), index_k_format
    )
    _check_standard_decode_metadata(q, seq_lens, block_table, q_len_per_req)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    max_candidates = int(block_table.shape[1]) * int(page_size)
    if max_candidates == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    logits = torch.empty(
        (q.shape[0], max_candidates), dtype=torch.float32, device=q.device
    )
    rows = _next_power_of_two(q_len_per_req)
    warps_m, warps_n, block_n, waves_per_eu = _fp8_rows_decode_shape(
        rows, q.shape[1], q_fp8=q_scales is not None
    )
    num_stages = (
        _BF16_DECODE_NUM_STAGES if q_scales is None else _FP8_ROWS_DECODE_NUM_STAGES
    )
    chunks = triton.cdiv(max_candidates, _BF16_DECODE_CHUNK_N)
    grid = (
        seq_lens.numel(),
        _fp8_rows_decode_splits(seq_lens.numel(), chunks, waves_per_eu, q.device),
    )
    # The head weights stand in for a BF16 query's unused scales.
    q_rows_scales = q_scales if q_scales is not None else weights
    gluon_dsa_decode_topk_fp8_rows_gfx950[grid](
        q,
        q_rows_scales,
        *_scaled_index_k_views(index_k_cache, index_k_format),
        weights,
        seq_lens,
        block_table,
        logits,
        q.shape[0],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        q_rows_scales.stride(0),
        q_rows_scales.stride(1),
        block_table.stride(0),
        logits.stride(0),
        float(softmax_scale),
        max_candidates,
        q_len_per_req,
        PAGE_SIZE=int(page_size),
        PAGE_STRIDE_BYTES=page_stride_bytes,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=_rows_head_dim(q),
        ROWS=rows,
        BLOCK_N=block_n,
        CHUNK_N=_BF16_DECODE_CHUNK_N,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_STAGES=num_stages,
        Q_FORMAT=_ROWS_Q_FORMATS[q.dtype],
        USE_BUFFER_LOAD=_fp8_rows_buffer_load(index_k_cache),
        USE_BUFFER_STORE=logits.nbytes < 2**31,
        CHUNK_LOOP=grid[1] < chunks,
        RUN_CHUNK_N=_FP8_ROWS_DECODE_RUN_CHUNK_N if grid[1] < chunks else 0,
        RUN_NUM_STAGES=_FP8_ROWS_DECODE_RUN_NUM_STAGES,
        num_warps=_BF16_DECODE_NUM_WARPS,
        waves_per_eu=waves_per_eu,
        llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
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
        emit_positions=False,
    )


def _fp8_rows_prefill_logits(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    index_k_format: str,
    page_size: int,
    page_stride_bytes: int,
    softmax_scale: float,
    logits_width: int,
    warm_relative: tuple[bool, ...],
) -> torch.Tensor:
    """Score the workspace slots of each row, a block of rows per program.

    A ``logits_width`` below the workspace stores each row's scores from its
    first workspace row. ``warm_relative`` also compiles, without launching,
    every tile with these values of ``ROW_RELATIVE`` (startup warmup).
    """
    rows, workspace_rows = q.shape[0], int(kv_workspace_slots.numel())
    rows_per_program = _BF16_PREFILL_ROWS[q.shape[1]]
    block_n, chunk_n = (_BF16_PREFILL_BLOCK_N, _BF16_PREFILL_CHUNK_N)
    if q_scales is not None:
        block_n, chunk_n = _FP8_ROWS_PREFILL_TILES.get(q.shape[1], (block_n, chunk_n))
    tiles = ((rows_per_program, block_n, chunk_n, _BF16_PREFILL_NUM_STAGES),)
    if index_k_format == "mxfp4":
        tiles = _MXFP4_PREFILL_TILES.get(q.shape[1], tiles)
    # The head weights stand in for a BF16 query's unused scales.
    q_rows_scales = q_scales if q_scales is not None else weights
    logits = torch.empty((rows, logits_width), dtype=torch.float32, device=q.device)
    served = (
        _fp8_rows_prefill_tile(tiles, rows, workspace_rows, q.device),
        logits_width < workspace_rows,
    )
    warmed = {(tile, relative) for tile in tiles for relative in warm_relative}
    for variant in (served, *sorted(warmed - {served})):
        (rows_per_program, block_n, chunk_n, num_stages), relative = variant
        grid = (
            triton.cdiv(rows, rows_per_program),
            triton.cdiv(workspace_rows, chunk_n),
        )
        launch = (
            gluon_dsa_prefill_topk_fp8_rows_gfx950[grid]
            if variant == served
            else partial(gluon_dsa_prefill_topk_fp8_rows_gfx950.warmup, grid=grid)
        )
        launch(
            q,
            q_rows_scales,
            *_scaled_index_k_views(index_k_cache, index_k_format),
            weights,
            kv_workspace_slots,
            row_starts,
            row_ends,
            logits,
            rows,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            weights.stride(0),
            weights.stride(1),
            q_rows_scales.stride(0),
            q_rows_scales.stride(1),
            logits.stride(0),
            float(softmax_scale),
            workspace_rows,
            PAGE_SIZE=page_size,
            PAGE_STRIDE_BYTES=page_stride_bytes,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=_rows_head_dim(q),
            ROWS=rows_per_program,
            BLOCK_N=block_n,
            CHUNK_N=chunk_n,
            WARPS_M=_BF16_PREFILL_NUM_WARPS,
            WARPS_N=1,
            NUM_STAGES=num_stages,
            Q_FORMAT=_ROWS_Q_FORMATS[q.dtype],
            USE_BUFFER_LOAD=_fp8_rows_buffer_load(index_k_cache),
            USE_BUFFER_STORE=logits.nbytes < 2**31,
            ROW_RELATIVE=relative,
            num_warps=_BF16_PREFILL_NUM_WARPS,
            waves_per_eu=_BF16_PREFILL_WAVES_PER_EU,
            llvm_cl_opts=_MULTI_ROW_SCORES_LLVM_CL_OPTS,
        )
    return logits


def launch_gluon_dsa_prefill_topk_fp8_rows_gfx950(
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
    warm_variants: bool = False,
    slot_order: str,
    candidate_lens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score scaled index-K pages and return request-relative top-k positions.

    ``launch_gluon_dsa_prefill_topk_bf16_gfx950``'s contract over the
    standard fp8_scaled pages with BF16 queries, or E4M3 queries with FP32
    ``q_scales[token, head]`` on the FP8 MFMA: ``kv_workspace_slots``
    holds plane slots, and a program shares each key tile across its
    block of query rows. ``index_k_format`` ``"mxfp4"`` pages take mxfp4
    queries (``_check_fp8_rows_scorer_inputs``) on the E2M1 scaled MFMA.
    ``warm_variants`` also compiles, without launching, the scorer tiles
    and selection kernels other prefill batches pick (startup warmup).
    ``slot_order`` is ``"selection"`` (the selection's own order) or
    ``"sorted"`` (each row's ids ascending). ``candidate_lens_cpu``, the
    host copy of ``row_ends - row_starts``, narrows the logits to the
    longest row where that is at most half the workspace, as when the rows'
    sequences each see their own history: ``max_logits_bytes`` then takes
    as many rows per launch as for one sequence.
    """
    del index_k_fp8, index_k_scale
    _check_slot_order(slot_order)
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError("fp8_scaled multi-row scorer requires cache and page_size")
    page_stride_bytes = _check_fp8_rows_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size), index_k_format
    )
    _check_standard_prefill_metadata(q, kv_workspace_slots, row_starts, row_ends)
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

    # Row-relative logits store each row's scores from its first workspace row.
    logits_width = workspace_rows
    if candidate_lens_cpu is not None:
        longest = int(candidate_lens_cpu.max())
        if 0 < longest and 2 * longest <= workspace_rows:
            logits_width = longest
    row_relative = logits_width < workspace_rows
    topk_starts, topk_ends = row_starts, row_ends
    if row_relative:
        topk_starts, topk_ends = torch.zeros_like(row_starts), row_ends - row_starts
    max_query_rows = q.shape[0]
    if max_logits_bytes is not None:
        max_query_rows = max(1, int(max_logits_bytes) // (logits_width * 4))
        # Even launches, not full ones and a remainder too short to fill the GPU.
        max_query_rows = triton.cdiv(
            q.shape[0], triton.cdiv(q.shape[0], max_query_rows)
        )
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = _fp8_rows_prefill_logits(
            q[start:end],
            None if q_scales is None else q_scales[start:end],
            index_k_cache,
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            index_k_format=index_k_format,
            page_size=int(page_size),
            page_stride_bytes=page_stride_bytes,
            softmax_scale=softmax_scale,
            logits_width=logits_width,
            warm_relative=(False, True) if warm_variants else (),
        )
        _dsa_topk_indices(
            logits,
            topk_starts[start:end],
            topk_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
            emit_positions=True,
            warm_variants=warm_variants,
        )
        if slot_order == "sorted" and workspace_rows > topk:
            # A row of at most topk candidates already selects them in order.
            _sort_topk_rows(
                out[start:end],
                row_starts[start:end],
                row_starts[start:end],
                row_ends[start:end],
                block_table_cols=0,
                page_size=1,
                topk=topk,
                q_len_per_req=1,
                is_decode=False,
                compile_only=False,
            )
    return out, lens_out
