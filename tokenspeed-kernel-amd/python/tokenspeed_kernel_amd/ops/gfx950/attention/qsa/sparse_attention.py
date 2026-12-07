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

"""QSA sparse attention over per-row selected KV-cache slots for GFX950.

A one-wave workgroup owns one query row (or two consecutive rows for groups of
up to 8 heads and large batches), up to 16 query heads of one KV head's GQA
group (the MFMA M dimension) and a share of the row's selected slots. The
row's valid slots are first compacted in LDS, so invalid columns cost no
gathers whatever their order; a row pair gathers the prefix its two compacted
lists share once for both rows. Each 16-slot tile is gathered one tile ahead of
the compute as whole cache rows into registers, then passes through LDS into
the MFMA operand layouts (K as is, V transposed). Small batches split the
compacted slots over workgroups and merge the partial softmax states in a
companion kernel. See the "gfx950 QSA sparse attention" section of
``ops/README.md``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_qsa_sparse_attention_gfx950"]

_LOG2E = 1.4426950408889634
_GFX950_CU_COUNT = 256
# Selected slots per tile.
_BLOCK_N = 16
# Split target: four workgroups per CU. VGPRs keep eight of these one-wave
# workgroups (17 to 34 KB of LDS each) resident, but splitting further
# measured slower: the merge, each split's slot compaction and its FP32
# partials cost more than the extra gathers in flight gain.
_RESIDENT_WORKGROUPS = 4 * _GFX950_CU_COUNT
_MAX_SPLITS = 32
# Row pairs need at least two (row, KV head) programs per CU before pairing.
# Pairing halves the programs and doubles each one's prologue, and the
# gathers of a pair's second row no longer overlap in time with its
# neighbours' (L2 sharing). Both measured slower than separate rows below
# this size, where latency rather than gathered bytes bounds the kernel.
_PAIR_MIN_PROGRAMS = 2 * _GFX950_CU_COUNT
# Most rows of one request for non-temporal gathers. Rows of a request select
# overlapping slots, so a request with more rows re-reads the cache rows it
# gathers, and non-temporal loads keep them out of the caches the later rows
# would hit. Measured on MI350X (per-row kernel, 20k-token contexts,
# cold-cache HIP-graph replays), non-temporal against cached gathers by rows
# per request: 1.13-1.66x faster at 1, 1.05-1.5x at 4, the same at 16, then
# 6-10% slower at 64, 12-19% at 256 and 20-37% from 1024, whatever the number
# of requests (256 to 4096 rows in all).
_GATHER_NT_MAX_REQUEST_ROWS = 16


def _attention_metadata(grid, kernel, args):
    # Capacity bound without reading slots: every selected slot is valid.
    rows = args["q"].shape[0]
    heads = args["q"].shape[1]
    kv_heads = args["k_cache"].shape[1]
    width = args["WIDTH"]
    head_dim = args["HEAD_DIM"]
    value_dim = args["VALUE_DIM"]
    kv_bytes = args["k_cache"].element_size()
    splits = args["num_splits"]
    out_bytes = heads * value_dim * (2 if splits == 1 else 4 * splits)
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * width * (head_dim + value_dim),
        "bytes": rows
        * (
            width * 4
            + kv_heads * width * (head_dim + value_dim) * kv_bytes
            + heads * head_dim * 2
            + out_bytes
        ),
    }


def _merge_metadata(grid, kernel, args):
    rows_heads = grid[0] * grid[1]
    value_dim = args["VALUE_DIM"]
    splits = args["num_splits"]
    return {
        "name": kernel.name,
        "bytes": rows_heads * (splits * (value_dim + 1) * 4 + value_dim * 2),
    }


@gluon.jit
def _compact_slots(
    slot_row,
    slots_smem,
    tail_smem,
    head_base,
    tail_base,
    WIDTH: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Compact the row's valid (positive) slots to the front, in LDS. The row is
    # read as a power-of-two head plus a short tail (2048 + 3 for QSA), each
    # compacted in its own list at ``head_base`` / ``tail_base``; invalid
    # entries fill the positions after the valid ones, so each scatter writes
    # a permutation of its list. Returns the head's and the row's valid counts.
    head_layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    tail_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    head_cols = gl.arange(0, WIDTH_HEAD, layout=head_layout)
    head = cdna4.buffer_load(slot_row, head_cols)
    head_valid = (head > 0).to(gl.int32)
    head_before = gl.cumsum(head_valid, axis=0) - head_valid
    num_head_valid = gl.sum(head_valid, axis=0)
    num_valid = num_head_valid
    if WIDTH_TAIL > 0:
        tail_cols = gl.arange(0, WIDTH_TAIL, layout=tail_layout)
        tail = cdna4.buffer_load(
            slot_row,
            WIDTH_HEAD + tail_cols,
            mask=WIDTH_HEAD + tail_cols < WIDTH,
            other=-1,
        )
        tail_valid = (tail > 0).to(gl.int32)
        tail_before = gl.cumsum(tail_valid, axis=0) - tail_valid
        num_tail_valid = gl.sum(tail_valid, axis=0)
        num_valid = num_head_valid + num_tail_valid
        tail_pos = gl.where(
            tail_valid > 0, tail_before, num_tail_valid + tail_cols - tail_before
        )
        tail_smem.scatter(tail, tail_base + tail_pos, 0)
    head_pos = gl.where(
        head_valid > 0, head_before, num_head_valid + head_cols - head_before
    )
    slots_smem.scatter(head, head_base + head_pos, 0)
    return num_head_valid, num_valid


@gluon.jit
def _compacted_slot(
    head_smem,
    tail_smem,
    position,
    head_base,
    tail_base,
    num_head_valid,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Compacted slot list: the head's valid slots, then the tail's.
    slot = head_smem.gather(head_base + gl.minimum(position, WIDTH_HEAD - 1), 0)
    if WIDTH_TAIL > 0:
        tail = tail_smem.gather(
            tail_base
            + gl.minimum(gl.maximum(position - num_head_valid, 0), WIDTH_TAIL - 1),
            0,
        )
        slot = gl.where(position < num_head_valid, slot, tail)
    return slot


@gluon.jit
def _gather_rows(
    cache_words,
    slots,
    head_words,
    row_words,
    layout: gl.constexpr,
    DIM_WORDS: gl.constexpr,
    NONTEMPORAL: gl.constexpr,
):
    # The cache rows of one head at ``slots`` as 32-bit words, 16 bytes a
    # lane with consecutive lanes on one row, so every load instruction
    # reads whole cache lines. Words keep FP8 values packed across the loop.
    # 64-bit addressing: per-layer caches exceed the 2 GiB reach of buffer
    # loads. ``NONTEMPORAL`` (``.cg``) skips the vector L1 and keeps the rows
    # out of the caches: for launches whose rows gather a cache row about once
    # (see ``_GATHER_NT_MAX_REQUEST_ROWS``), where L1 tag handling halved the
    # gather rate.
    CACHE: gl.constexpr = ".cg" if NONTEMPORAL else ""
    d = gl.arange(0, DIM_WORDS, layout=gl.SliceLayout(0, layout))
    return gl.load(
        cache_words + head_words + slots.to(gl.int64)[:, None] * row_words + d[None, :],
        cache_modifier=CACHE,
    )


@gluon.jit
def _tile_source(
    tile,
    shared_tiles,
    a_tiles,
    b_tiles,
    shared_len,
    num_valid_a,
    num_valid_b,
    head_valid_a,
    head_valid_b,
    PAIR: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Where tile ``tile`` of the workgroup's schedule reads its slots: the first
    # compacted position and the end of its list, the list's bases in the LDS
    # buffers and its head count, and the tile kind. A single row's schedule is
    # its compacted list. A row pair's runs the tiles of the slots both rows
    # share (kind 0), then the tiles of row A's other slots (kind 1) and row
    # B's (kind 2) alternately, so the two rows' gathers stay at the same
    # position in their lists as other rows' workgroups do, which keeps rows
    # that overlap sharing L2 lines; the longer row's rest comes last.
    if PAIR:
        own = tile - shared_tiles
        paired = gl.minimum(a_tiles, b_tiles) * 2
        alternating = own < paired
        kind = gl.where(
            tile < shared_tiles,
            0,
            gl.where(alternating, 1 + own % 2, gl.where(a_tiles > b_tiles, 1, 2)),
        )
        own_index = gl.where(alternating, own // 2, own - paired // 2)
        start = gl.where(
            tile < shared_tiles,
            tile * BLOCK_N,
            shared_len + own_index * BLOCK_N,
        )
        is_a = kind == 1
        is_b = kind == 2
        end = gl.where(kind == 0, shared_len, gl.where(is_a, num_valid_a, num_valid_b))
        head_base = gl.where(is_b, WIDTH_HEAD, 0)
        tail_base = gl.where(is_b, WIDTH_TAIL, 0)
        head_valid = gl.where(is_b, head_valid_b, head_valid_a)
    else:
        kind = tile * 0
        start = tile * BLOCK_N
        end = num_valid_a
        head_base = kind
        tail_base = kind
        head_valid = head_valid_a
    return start, end, kind, head_base, tail_base, head_valid


@gluon.jit
def _load_tile(
    slots_smem,
    tail_smem,
    start,
    end,
    head_base,
    tail_base,
    num_head_valid,
    k_words,
    v_words,
    active,
    k_head,
    v_head,
    k_row_words,
    v_row_words,
    k_load: gl.constexpr,
    v_load: gl.constexpr,
    s_layout: gl.constexpr,
    K_WORDS: gl.constexpr,
    V_WORDS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    GATHER_NT: gl.constexpr,
):
    # Slot ids come from LDS: a global load here would wait for the in-order
    # gathers still in flight.
    k_n = start + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, k_load))
    v_n = start + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, v_load))
    s_n = start + gl.arange(0, BLOCK_N, layout=s_layout)
    # Lanes past the list's valid slots read slot 1, the finite masked-read
    # target, so the gathers need no predication.
    k_slots = gl.where(
        (k_n < end) & active,
        _compacted_slot(
            slots_smem,
            tail_smem,
            k_n,
            head_base,
            tail_base,
            num_head_valid,
            WIDTH_HEAD,
            WIDTH_TAIL,
        ),
        1,
    )
    v_slots = gl.where(
        (v_n < end) & active,
        _compacted_slot(
            slots_smem,
            tail_smem,
            v_n,
            head_base,
            tail_base,
            num_head_valid,
            WIDTH_HEAD,
            WIDTH_TAIL,
        ),
        1,
    )
    keys = _gather_rows(
        k_words, k_slots, k_head, k_row_words, k_load, K_WORDS, GATHER_NT
    )
    values = _gather_rows(
        v_words, v_slots, v_head, v_row_words, v_load, V_WORDS, GATHER_NT
    )
    return keys, values, s_n < end


@gluon.jit
def _store_tile(k_tile, v_tile, k_word_smem, v_word_smem):
    # A gathered tile goes to LDS as soon as it is consumed, before the next
    # tile's gathers are issued: the gathered registers are then free for
    # those loads, so no copy of the tile in flight (and no wait for it)
    # sits at the end of the iteration, and the gathers stay in flight for
    # the whole tile compute.
    k_word_smem.store(k_tile)
    v_word_smem.store(v_tile)


@gluon.jit
def _attend_tile(
    q_op,
    valid,
    m_i,
    l_i,
    acc,
    qk_scale,
    k_smem,
    v_smem,
    qk_mma: gl.constexpr,
    k_layout: gl.constexpr,
    pv_mma: gl.constexpr,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
):
    # One online-softmax step over the tile ``_store_tile`` left in LDS;
    # ``valid`` [BLOCK_M, BLOCK_N] marks the slots each query head attends.
    # The slot-major K rows reach the MFMA B-operand layout (head_dim
    # contiguous per lane) through LDS.
    keys = k_smem.permute([1, 0]).load(k_layout)
    if IS_FP8:
        keys = keys.to(q_op.dtype)
    scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    scores = gl.where(valid, scores * qk_scale, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    # Heads without a valid slot so far keep m = -inf; avoid -inf - -inf.
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    # V was transposed through LDS: vector stores, then transposed reads.
    v_op = v_smem.load(v_layout)
    if IS_FP8:
        v_op = v_op.to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.jit
def _sigmoid_gated(out, gate_logits):
    # ``out`` rounded to its stored dtype, times sigmoid(gate) in FP32: the
    # bits of the separate ``x *= sigmoid(gate)`` pass over the stored output.
    gate = 1 / (1 + gl.exp(-gate_logits.to(gl.float32)))
    return out.to(gate_logits.dtype).to(gl.float32) * gate


@gluon.constexpr_function
def _tile_layouts(dim, block_n, element_bits):
    # A [block_n, dim] cache-dtype LDS tile padded by 16 elements a row, and
    # the same memory as [block_n, dim words] 32-bit words.
    words = dim * element_bits // 32
    pad_words = 16 * element_bits // 32
    return (
        gl.PaddedSharedLayout.with_identity_for([[dim, 16]], [block_n, dim], [1, 0]),
        gl.PaddedSharedLayout.with_identity_for(
            [[words, pad_words]], [block_n, words], [1, 0]
        ),
    )


@gluon.constexpr_function
def _word_load_layout(dim, element_bits):
    # Four words (16 bytes) a lane, consecutive lanes along a cache row.
    lanes = dim * element_bits // 128
    return gl.BlockedLayout([1, 4], [64 // lanes, lanes], [1, 1], [1, 0])


@gluon.jit(
    launch_metadata=_attention_metadata,
    do_not_specialize=["num_rows", "num_splits", "stride_g_n", "stride_g_h"],
)
def gluon_qsa_sparse_attention_gfx950(
    q,
    k_cache,
    v_cache,
    selected_slots,
    output,
    partial_out,
    partial_lse,
    output_gate,
    scale_log2,
    k_scale,
    v_scale,
    num_rows,
    num_splits,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_s_n,
    stride_o_n,
    stride_o_h,
    stride_g_n,
    stride_g_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT: gl.constexpr,
    PAIR: gl.constexpr,
    GATHER_NT: gl.constexpr,
    GATE: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16
    # A row pair stacks its two rows' query heads in the MFMA M dimension.
    ROWS: gl.constexpr = 2 if PAIR else 1
    ROW_HEADS: gl.constexpr = BLOCK_M // ROWS
    HEAD_BLOCKS: gl.constexpr = (GROUP + ROW_HEADS - 1) // ROW_HEADS
    gl.static_assert(num_warps == 1)
    gl.static_assert(BLOCK_N == 16)
    gl.static_assert(not PAIR or HEAD_BLOCKS == 1)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    IS_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
    # One wave per workgroup: no softmax state or LDS buffer crosses waves,
    # so the compiler's LDS barriers cost nothing.
    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 1]
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 1]
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32
    k_load: gl.constexpr = _word_load_layout(HEAD_DIM, KV_BITS)
    v_load: gl.constexpr = _word_load_layout(VALUE_DIM, KV_BITS)
    s_layout: gl.constexpr = gl.SliceLayout(0, qk_mma)
    slots_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    work = gl.program_id(0)
    split = work % num_splits
    row_head = work // num_splits
    head_block = row_head % HEAD_BLOCKS
    kv_head = row_head // HEAD_BLOCKS % NUM_KV_HEADS
    row_a = row_head // (HEAD_BLOCKS * NUM_KV_HEADS) * ROWS
    # First query head of this workgroup's block of the GQA group.
    group_start = head_block * ROW_HEADS

    # The rows' compacted slot lists, one after the other in LDS.
    slots_smem = gl.allocate_shared_memory(gl.int32, [ROWS * WIDTH_HEAD], slots_layout)
    tail_smem = slots_smem
    if WIDTH_TAIL > 0:
        tail_smem = gl.allocate_shared_memory(
            gl.int32, [ROWS * WIDTH_TAIL], slots_layout
        )
    head_valid_a, num_valid_a = _compact_slots(
        selected_slots + row_a.to(gl.int64) * stride_s_n,
        slots_smem,
        tail_smem,
        0,
        0,
        WIDTH,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    head_valid_b = head_valid_a
    num_valid_b = num_valid_a
    shared_len = num_valid_a
    shared_tiles = num_valid_a
    a_tiles = num_valid_a
    b_tiles = num_valid_a
    if PAIR:
        # An odd row count leaves the last pair's row B empty.
        has_b = row_a + 1 < num_rows
        head_valid_b, num_valid_b = _compact_slots(
            selected_slots
            + gl.minimum(row_a + 1, num_rows - 1).to(gl.int64) * stride_s_n,
            slots_smem,
            tail_smem,
            WIDTH_HEAD,
            WIDTH_TAIL,
            WIDTH,
            WIDTH_HEAD,
            WIDTH_TAIL,
        )
        num_valid_b = gl.where(has_b, num_valid_b, 0)
        # The two lists' common prefix is gathered once for both rows.
        # Consecutive rows of a request select the same slots up to their
        # causal tails.
        both = gl.minimum(num_valid_a, num_valid_b)
        shared_len = both
        pos_layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
        for chunk in range(0, gl.cdiv(both, 256)):
            pos = chunk * 256 + gl.arange(0, 256, layout=pos_layout)
            slot_a = _compacted_slot(
                slots_smem, tail_smem, pos, 0, 0, head_valid_a, WIDTH_HEAD, WIDTH_TAIL
            )
            slot_b = _compacted_slot(
                slots_smem,
                tail_smem,
                pos,
                WIDTH_HEAD,
                WIDTH_TAIL,
                head_valid_b,
                WIDTH_HEAD,
                WIDTH_TAIL,
            )
            first_diff = gl.min(
                gl.where((slot_a != slot_b) & (pos < both), pos, both), 0
            )
            shared_len = gl.minimum(shared_len, first_diff)
        shared_tiles = gl.cdiv(shared_len, BLOCK_N)
        a_tiles = gl.cdiv(num_valid_a - shared_len, BLOCK_N)
        b_tiles = gl.cdiv(num_valid_b - shared_len, BLOCK_N)
        num_tiles = shared_tiles + a_tiles + b_tiles
    else:
        num_tiles = gl.cdiv(num_valid_a, BLOCK_N)
    per_split = gl.cdiv(num_tiles, num_splits)
    first = split * per_split
    last = gl.minimum(first + per_split, num_tiles)

    # A block of the GQA group's query heads per row, padded to the MFMA M
    # size with zeros, held in registers as the QK A operand.
    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    q_row = row_a + q_m // ROW_HEADS
    q_head = group_start + q_m % ROW_HEADS
    q_offsets = (
        q_row.to(gl.int64)[:, None] * stride_q_n
        + ((kv_head * GROUP + q_head) * stride_q_h)[:, None]
        + q_d[None, :]
    )
    q_op = gl.load(
        q + q_offsets, mask=((q_head < GROUP) & (q_row < num_rows))[:, None], other=0.0
    )
    # Per-wave K and V tiles, written as words and read in the cache dtype.
    k_tile_layout: gl.constexpr = _tile_layouts(HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, HEAD_DIM], k_tile_layout[0])
    k_word_smem = k_smem.reinterpret(gl.int32, [BLOCK_N, K_WORDS], k_tile_layout[1])
    v_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, VALUE_DIM], v_tile_layout[0])
    v_word_smem = v_smem.reinterpret(gl.int32, [BLOCK_N, V_WORDS], v_tile_layout[1])

    # Caches as 32-bit words; the launcher checks 16-byte aligned rows and
    # heads.
    ELEMS_PER_WORD: gl.constexpr = 32 // KV_BITS
    k_words = k_cache.to(gl.pointer_type(gl.int32))
    v_words = v_cache.to(gl.pointer_type(gl.int32))
    k_head = kv_head * (stride_k_h // ELEMS_PER_WORD)
    v_head = kv_head * (stride_v_h // ELEMS_PER_WORD)
    k_row_words = stride_k_n // ELEMS_PER_WORD
    v_row_words = stride_v_n // ELEMS_PER_WORD
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l_i = gl.zeros([BLOCK_M], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([BLOCK_M, VALUE_DIM], gl.float32, pv_mma)
    qk_scale = scale_log2 * k_scale

    # Gathers run one tile ahead: each iteration stores its tile to LDS,
    # issues the next tile's gathers into the registers that frees, and
    # computes from LDS while they are in flight.
    start, end, kind, head_base, tail_base, num_head_valid = _tile_source(
        first,
        shared_tiles,
        a_tiles,
        b_tiles,
        shared_len,
        num_valid_a,
        num_valid_b,
        head_valid_a,
        head_valid_b,
        PAIR,
        BLOCK_N,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    k_tile, v_tile, s_cur = _load_tile(
        slots_smem,
        tail_smem,
        start,
        end,
        head_base,
        tail_base,
        num_head_valid,
        k_words,
        v_words,
        first < last,
        k_head,
        v_head,
        k_row_words,
        v_row_words,
        k_load,
        v_load,
        s_layout,
        K_WORDS,
        V_WORDS,
        BLOCK_N,
        WIDTH_HEAD,
        WIDTH_TAIL,
        GATHER_NT,
    )
    for i in range(first, last):
        _store_tile(k_tile, v_tile, k_word_smem, v_word_smem)
        start, end, kind_nxt, head_base, tail_base, num_head_valid = _tile_source(
            i + 1,
            shared_tiles,
            a_tiles,
            b_tiles,
            shared_len,
            num_valid_a,
            num_valid_b,
            head_valid_a,
            head_valid_b,
            PAIR,
            BLOCK_N,
            WIDTH_HEAD,
            WIDTH_TAIL,
        )
        k_tile, v_tile, s_nxt = _load_tile(
            slots_smem,
            tail_smem,
            start,
            end,
            head_base,
            tail_base,
            num_head_valid,
            k_words,
            v_words,
            i + 1 < last,
            k_head,
            v_head,
            k_row_words,
            v_row_words,
            k_load,
            v_load,
            s_layout,
            K_WORDS,
            V_WORDS,
            BLOCK_N,
            WIDTH_HEAD,
            WIDTH_TAIL,
            GATHER_NT,
        )
        valid = s_cur[None, :]
        if PAIR:
            # A row pair's tile of one row's slots masks the other row's
            # heads.
            m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, qk_mma))
            valid = valid & ((kind == 0) | (m // ROW_HEADS == kind - 1))[:, None]
        m_i, l_i, acc = _attend_tile(
            q_op,
            valid,
            m_i,
            l_i,
            acc,
            qk_scale,
            k_smem,
            v_smem,
            qk_mma,
            k_layout,
            pv_mma,
            p_layout,
            v_layout,
            BLOCK_M,
            BLOCK_N,
            IS_FP8,
        )
        s_cur = s_nxt
        kind = kind_nxt

    l_i = gl.convert_layout(l_i, gl.SliceLayout(1, pv_mma))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(1, pv_mma))
    # Heads without any valid slot produce zeros.
    out = acc * (v_scale / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_row = row_a + o_m // ROW_HEADS
    o_head = group_start + o_m % ROW_HEADS
    o_heads = kv_head * GROUP + o_head
    o_valid = (o_head < GROUP) & (o_row < num_rows)
    head_mask = o_valid[:, None]
    if SPLIT:
        part = (
            o_row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_heads
        ) * num_splits + split
        # Heads without a valid slot in this split (padding rows, splits past
        # a short row) store no partial: the merge reads only the partials
        # whose log-sum-exp is finite.
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :],
            out,
            mask=(o_valid & (l_i > 0))[:, None],
        )
        # Base-2 log-sum-exp; -inf marks a split without valid slots.
        lse = gl.where(l_i > 0, m_i + gl.log2(l_i), float("-inf"))
        gl.store(partial_lse + part, lse, mask=o_valid)
    else:
        o_offsets = (
            o_row.to(gl.int64)[:, None] * stride_o_n
            + o_heads[:, None].to(gl.int64) * stride_o_h
            + o_d[None, :]
        )
        if GATE:
            # An unsplit launch gates in its own store (the merge otherwise).
            g_offsets = (
                o_row.to(gl.int64)[:, None] * stride_g_n
                + o_heads[:, None].to(gl.int64) * stride_g_h
                + o_d[None, :]
            )
            out = _sigmoid_gated(
                out, gl.load(output_gate + g_offsets, mask=head_mask, other=0.0)
            )
        gl.store(output + o_offsets, out.to(output.dtype.element_ty), mask=head_mask)


@gluon.jit(
    launch_metadata=_merge_metadata,
    do_not_specialize=["num_splits", "stride_g_n", "stride_g_h"],
)
def gluon_qsa_sparse_attention_merge_gfx950(
    partial_out,
    partial_lse,
    output,
    output_gate,
    num_splits,
    stride_o_n,
    stride_o_h,
    stride_g_n,
    stride_g_h,
    NUM_HEADS: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    GATE: gl.constexpr,
    num_warps: gl.constexpr,
):
    # One program merges every split of one (row, head) in a single pass.
    # With GATE it stores the merged head times sigmoid(output_gate).
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [num_warps, 1], [1, 0])
    row = gl.program_id(0)
    head = gl.program_id(1)
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, layout))
    dv = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, layout))
    split_mask = splits < num_splits
    base = (row.to(gl.int64) * NUM_HEADS + head) * num_splits
    lse = gl.load(partial_lse + base + splits, mask=split_mask, other=float("-inf"))
    # A split without valid slots (lse of -inf) weighs zero and stored no
    # partial: its row is not read.
    parts = gl.load(
        partial_out + (base + splits)[:, None] * VALUE_DIM + dv[None, :],
        mask=(lse > float("-inf"))[:, None],
        other=0.0,
    )
    lse_max = gl.max(lse, axis=0)
    lse_max = gl.where(lse_max == float("-inf"), 0.0, lse_max)
    # Splits without valid slots carry lse = -inf and weigh zero.
    weights = gl.exp2(lse - lse_max)
    total = gl.sum(weights, axis=0)
    acc = gl.sum(parts * weights[:, None], axis=0)
    acc = acc / gl.where(total > 0, total, 1.0)
    if GATE:
        acc = _sigmoid_gated(
            acc,
            gl.load(
                output_gate + row.to(gl.int64) * stride_g_n + head * stride_g_h + dv
            ),
        )
    gl.store(
        output + row.to(gl.int64) * stride_o_n + head * stride_o_h + dv,
        acc.to(output.dtype.element_ty),
    )


def _scalar_descale(scale: float | torch.Tensor | None, name: str) -> float:
    if scale is None:
        return 1.0
    if isinstance(scale, torch.Tensor):
        raise TypeError(f"Gluon QSA sparse attention expects a float {name}")
    return float(scale)


def _check_output_gate(output_gate: torch.Tensor | None, output: torch.Tensor) -> None:
    """Reject a gate the stores cannot read as ``output``'s heads."""
    if output_gate is None:
        return
    if (
        output_gate.shape != output.shape
        or output_gate.dtype != output.dtype
        or output_gate.stride(-1) != 1
    ):
        raise ValueError(
            "QSA output gate must match the output's [rows, heads, value_dim] "
            "and dtype, with contiguous heads"
        )


def _launch_merge(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    num_splits: int,
) -> None:
    """Merge the splits' partials into ``output``, gated when given a gate."""
    rows, num_heads, value_dim = output.shape
    gated = output_gate is not None
    gluon_qsa_sparse_attention_merge_gfx950[(rows, num_heads)](
        partial_out,
        partial_lse,
        output,
        output_gate if gated else output,
        num_splits,
        output.stride(0),
        output.stride(1),
        output_gate.stride(0) if gated else 0,
        output_gate.stride(1) if gated else 0,
        NUM_HEADS=num_heads,
        VALUE_DIM=value_dim,
        MAX_SPLITS=triton.next_power_of_2(num_splits),
        GATE=gated,
        num_warps=2,
    )


def _num_splits(programs: int, width: int) -> int:
    """Splits per (row, KV head, head block) so small batches fill the GPU.

    Rounded down: the grid stays within one round of resident workgroups.
    A second, partial round (48 or 80 decode requests with 4 rows each)
    leaves most CUs idle while it runs and cost up to 25%.
    """
    max_splits = min(_MAX_SPLITS, triton.cdiv(width, _BLOCK_N))
    return max(1, min(max_splits, _RESIDENT_WORKGROUPS // programs))


def _gather_nt(rows: int, max_seqlen_q: int | None) -> bool:
    """Whether a launch gathers cache rows non-temporally.

    The rows of one request are bounded by ``max_seqlen_q`` on decode calls
    and by the row count on prefill calls (``max_seqlen_q`` None), whose
    request bounds only the device reads.
    """
    request_rows = rows if max_seqlen_q is None else max_seqlen_q
    return request_rows <= _GATHER_NT_MAX_REQUEST_ROWS


def launch_gluon_qsa_sparse_attention_gfx950(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int | None,
    metadata_capacity_rows: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """QSA sparse attention on GFX950; see ``qsa_sparse_attention``.

    Every query row attends independently to its own selected slots, so
    ``max_seqlen_q`` (the rows of each decode request; None for prefill) does
    not change the result: decode requests of several rows allow row pairs
    (consecutive rows that may share slots), and the rows a request may have
    pick the gathers' cache hint (``_gather_nt``). The kernels keep no
    metadata workspace sized by ``metadata_capacity_rows``.

    ``output_gate`` (``[rows, q_heads, value_dim]`` logits in ``q``'s dtype,
    contiguous heads, any row and head strides) returns the output times
    ``sigmoid(output_gate)``, with the bits of that product taken in FP32 on
    the ungated output: the kernel that stores the output (the merge, or the
    attention kernel of an unsplit launch) applies it.
    """

    del metadata_capacity_rows
    rows, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    width = selected_slots.shape[1]
    if num_heads % num_kv_heads:
        raise ValueError("QSA query heads must be a multiple of KV heads")
    group = num_heads // num_kv_heads
    if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    if selected_slots.stride(-1) != 1 or selected_slots.dtype != torch.int32:
        raise ValueError("QSA selected slots must be contiguous int32 rows")
    # K/V rows are gathered as 16-byte words.
    for cache in (k_cache, v_cache):
        row_bytes = [
            size * cache.element_size()
            for size in (cache.stride(0), cache.stride(1), cache.shape[-1])
        ]
        if cache.data_ptr() % 16 or any(nbytes % 16 for nbytes in row_bytes):
            raise ValueError("QSA K/V cache rows and heads must be 16-byte aligned")
    output = q.new_empty((rows, num_heads, value_dim))
    _check_output_gate(output_gate, output)
    if rows == 0:
        return output
    gated = output_gate is not None
    # A workgroup owns the 16 query heads of one row, or of two consecutive rows
    # when the GQA group has at most 8 heads, a decode request has several rows
    # and there are enough workgroups to keep the GPU's memory system busy even
    # when each walks two rows (see ``_PAIR_MIN_PROGRAMS``).
    pair_rows = (
        group * 2 <= 16
        and max_seqlen_q is not None
        and max_seqlen_q != 1
        and rows * num_kv_heads >= _PAIR_MIN_PROGRAMS
    )
    rows_per_workgroup = 2 if pair_rows else 1
    head_blocks = triton.cdiv(group, 16 // rows_per_workgroup)
    num_groups = triton.cdiv(rows, rows_per_workgroup)
    num_splits = _num_splits(num_groups * num_kv_heads * head_blocks, width)
    use_split = num_splits > 1
    if use_split:
        partial_out = torch.empty(
            (rows, num_heads, num_splits, value_dim),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (rows, num_heads, num_splits), dtype=torch.float32, device=q.device
        )
    else:
        partial_out = partial_lse = output
    # A power-of-two head and a padded tail cover the selected width.
    width_head = 1 << (width.bit_length() - 1)
    width_tail = (
        0 if width == width_head else triton.next_power_of_2(width - width_head)
    )
    gluon_qsa_sparse_attention_gfx950[
        (num_groups * num_kv_heads * head_blocks * num_splits,)
    ](
        q,
        k_cache,
        v_cache,
        selected_slots,
        output,
        partial_out,
        partial_lse,
        output_gate if gated else output,
        scale * _LOG2E,
        _scalar_descale(k_scale, "k_scale"),
        _scalar_descale(v_scale, "v_scale"),
        rows,
        num_splits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        selected_slots.stride(0),
        output.stride(0),
        output.stride(1),
        output_gate.stride(0) if gated else 0,
        output_gate.stride(1) if gated else 0,
        GROUP=group,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        WIDTH=width,
        WIDTH_HEAD=width_head,
        WIDTH_TAIL=width_tail,
        BLOCK_N=_BLOCK_N,
        SPLIT=use_split,
        PAIR=pair_rows,
        GATHER_NT=_gather_nt(rows, max_seqlen_q),
        # The merge gates a split launch.
        GATE=gated and not use_split,
        num_warps=1,
    )
    if use_split:
        _launch_merge(partial_out, partial_lse, output, output_gate, num_splits)
    return output
