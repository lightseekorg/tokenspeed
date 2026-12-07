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

"""QSA sparse attention for speculative decode rows on GFX950.

A verify step attends several consecutive query rows of each request (the
draft tokens), whose selected KV blocks overlap heavily. A workgroup serves
all rows of one request for one KV head: it builds the union of the rows'
selected blocks in LDS from their logical block lists (a binary search of each
block in the earlier rows' sorted lists, skipped when the lists nest, as they
do while the context is within the selection budget), gathers every union
block once, and masks each row's query heads to the blocks that row selected.
Small batches split the union over workgroups and merge the partial softmax
states with the per-row kernel's merge. See the "gfx950 QSA sparse attention
for decode rows" section of ``ops/README.md``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (
    _attend_tile,
    _check_output_gate,
    _gather_rows,
    _launch_merge,
    _scalar_descale,
    _sigmoid_gated,
    _store_tile,
    _tile_layouts,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention_prefill import (
    _word_load_layout,
)

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_qsa_sparse_attention_decode_gfx950"]

_LOG2E = 1.4426950408889634
_GFX950_CU_COUNT = 256
# Union blocks gathered per tile (``_BLOCKS_PER_TILE * block_size`` slots).
_BLOCKS_PER_TILE = 8
# Split target: workgroups resident in one round (two per CU).
_RESIDENT_WORKGROUPS = 2 * _GFX950_CU_COUNT
_MAX_SPLITS = 32
# Waves of the union-building program (one per request).
_UNION_WARPS = 8


def _decode_metadata(grid, kernel, args):
    # Capacity bound: every row gathers its full width (the union gathers less).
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
            + args["NUM_BLOCKS"] * 4
            + kv_heads * width * (head_dim + value_dim) * kv_bytes
            + heads * head_dim * 2
            + out_bytes
        ),
    }


@gluon.jit
def _tile_slots(
    union_slot_smem,
    union_mask_smem,
    tail_slot_smem,
    tail_mask_smem,
    tile,
    num_union,
    union_tiles,
    last,
    layout: gl.constexpr,
    BLOCKS_PER_TILE: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
):
    # Slots and row masks of tile ``tile`` (``layout`` distributes its
    # slots): union tiles first, then the rows' private tail tile. Lanes of
    # dead tiles or past the union read slot 1 with an empty mask.
    BLOCK_N: gl.constexpr = BLOCKS_PER_TILE * BLOCK_SIZE
    n = gl.arange(0, BLOCK_N, layout=layout)
    entry = tile * BLOCKS_PER_TILE + n // BLOCK_SIZE
    live = (entry < num_union) & (tile < union_tiles)
    safe = gl.maximum(gl.minimum(entry, num_union - 1), 0)
    is_tail = (tile == union_tiles) & (tile < last)
    slots = gl.where(
        is_tail,
        tail_slot_smem.gather(n, 0),
        gl.where(live, union_slot_smem.gather(safe, 0) + n % BLOCK_SIZE, 1),
    )
    masks = gl.where(
        is_tail,
        tail_mask_smem.gather(n, 0),
        gl.where(live, union_mask_smem.gather(safe, 0), 0),
    )
    return slots, masks


def _union_metadata(grid, kernel, args):
    rows = args["num_rows"]
    elems = args["QUERY_ROWS"] * args["NUM_BLOCKS"]
    return {
        "name": kernel.name,
        # Block ids and first slots in; union slots and masks out.
        "bytes": rows * args["NUM_BLOCKS"] * 8 + grid[0] * (elems * 8 + 4),
    }


@gluon.jit(launch_metadata=_union_metadata, do_not_specialize=["num_rows"])
def gluon_qsa_sparse_attention_decode_union_gfx950(
    selected_slots,
    selected_blocks,
    union_slots,
    union_masks,
    union_counts,
    num_rows,
    stride_s_n,
    stride_b_n,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    QUERY_ROWS: gl.constexpr,
    num_warps: gl.constexpr,
):
    # One program per request: the union of its rows' selected blocks, as
    # each union block's first slot and the mask of the rows that selected
    # it, in row-major order of first appearance.
    ELEMS: gl.constexpr = QUERY_ROWS * NUM_BLOCKS
    SEARCH_STEPS: gl.constexpr = NUM_BLOCKS.bit_length() - 1
    NO_BLOCK: gl.constexpr = 2147483647
    gl.static_assert(NUM_BLOCKS & (NUM_BLOCKS - 1) == 0)
    gl.static_assert(ELEMS % (64 * num_warps) == 0)
    flat_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # Consecutive lanes take consecutive list entries: the searches of
    # neighbouring entries probe neighbouring LDS words (distinct banks).
    elem_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    group = gl.program_id(0)
    row_first = group * QUERY_ROWS

    # The rows' lists in LDS: logical block ids (the search keys; missing
    # entries sort last) and the blocks' first slots.
    keys_smem = gl.allocate_shared_memory(gl.int32, [ELEMS], flat_layout)
    slots_smem = gl.allocate_shared_memory(gl.int32, [ELEMS], flat_layout)
    e = gl.arange(0, ELEMS, layout=elem_layout)
    e_row = e // NUM_BLOCKS
    e_col = e % NUM_BLOCKS
    live_row = row_first + e_row < num_rows
    block = gl.load(
        selected_blocks
        + row_first.to(gl.int64) * stride_b_n
        + e_row * stride_b_n
        + e_col,
        mask=live_row,
        other=-1,
    )
    slot = gl.load(
        selected_slots
        + row_first.to(gl.int64) * stride_s_n
        + e_row * stride_s_n
        + e_col * BLOCK_SIZE,
        mask=live_row,
        other=0,
    )
    # The slots are the source of truth: a block is valid when its slots are.
    valid = slot > 0
    key = gl.where(block >= 0, block, NO_BLOCK)
    flags_smem = gl.allocate_shared_memory(gl.int32, [ELEMS], flat_layout)
    keys_smem.store(key)
    slots_smem.store(slot)
    flags_smem.store(gl.zeros([ELEMS], gl.int32, elem_layout))

    # Each block looks itself up in the other rows: a binary search of its
    # logical id, then the same slot. A block found in an earlier row belongs
    # to that row's union entry; one found in none owns an entry whose mask
    # holds its row and the later rows holding it. The searches need
    # increasing ids within each row; if any row is out of order, every
    # block owns its own entry (exact, without sharing).
    next_key = keys_smem.gather(gl.minimum(e + 1, ELEMS - 1), 0)
    in_order = (e_col == NUM_BLOCKS - 1) | (key < next_key) | (next_key == NO_BLOCK)
    # Per entry: EARLIER when an earlier row holds the block, and the later
    # rows holding it in the low bits.
    EARLIER: gl.constexpr = 1 << 16
    # Nested lists need no search. When every row is a prefix of the next
    # (the same ids and slots, column for column), a block is held earlier
    # exactly when the row above has an entry in its column, and by every
    # later row: what the searches would find. Requests whose context is
    # within the selection budget attend every block, so their rows nest;
    # padding requests are empty. Ids and slots must agree on which entries
    # exist, as the searches match both.
    has_key = block >= 0
    below = gl.minimum(e + NUM_BLOCKS, ELEMS - 1)
    prefix_of_next = (
        (e_row == QUERY_ROWS - 1)
        | ~has_key
        | ((keys_smem.gather(below, 0) == key) & (slots_smem.gather(below, 0) == slot))
    )
    nests = prefix_of_next & (has_key == valid)
    # One reduction counts both kinds of exceptions.
    COUNT_BITS: gl.constexpr = ELEMS.bit_length()
    exceptions = gl.sum(
        (~in_order).to(gl.int32) + ((~nests).to(gl.int32) << COUNT_BITS), axis=0
    )
    sorted_rows = ((exceptions & ((1 << COUNT_BITS) - 1)) == 0).to(gl.int32)
    if exceptions == 0:
        above_key = keys_smem.gather(gl.maximum(e - NUM_BLOCKS, 0), 0)
        held_above = (e_row > 0) & (above_key != NO_BLOCK)
        later_rows = ((1 << QUERY_ROWS) - 1) & ~((2 << e_row) - 1)
        flags_smem.store(gl.where(held_above, EARLIER, 0) | later_rows)
    else:
        # Every block of row r searches each earlier row s: all (r, s) pairs
        # run as one tensor, so independent LDS chains overlap their
        # latencies. A hit marks the block as held earlier and adds row r to
        # the mask of the earlier copy; the first row holding a block keeps a
        # mask of every later row holding it (other copies are not emitted).
        PAIRS: gl.constexpr = QUERY_ROWS * (QUERY_ROWS - 1) // 2
        PAIRS_PAD: gl.constexpr = 1 << (PAIRS - 1).bit_length()
        pair_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
        t = gl.arange(0, PAIRS_PAD * NUM_BLOCKS, layout=pair_layout)
        pair = t // NUM_BLOCKS
        # Pair p is (r, s) with p = r (r - 1) / 2 + s, s < r.
        t_row = gl.full([PAIRS_PAD * NUM_BLOCKS], 1, gl.int32, pair_layout)
        for k in gl.static_range(2, QUERY_ROWS + 1):
            t_row += (pair >= k * (k - 1) // 2).to(gl.int32)
        t_list = pair - t_row * (t_row - 1) // 2
        t_elem = gl.minimum(t_row, QUERY_ROWS - 1) * NUM_BLOCKS + t % NUM_BLOCKS
        t_key = keys_smem.gather(t_elem, 0)
        t_slot = slots_smem.gather(t_elem, 0)
        base = t_list * NUM_BLOCKS
        pos = gl.zeros([PAIRS_PAD * NUM_BLOCKS], gl.int32, pair_layout)
        for b in gl.static_range(SEARCH_STEPS):
            probe = keys_smem.gather(base + pos + ((NUM_BLOCKS >> (b + 1)) - 1), 0)
            pos = gl.where(probe < t_key, pos + (NUM_BLOCKS >> (b + 1)), pos)
        hit = (
            (pair < PAIRS)
            & (keys_smem.gather(base + pos, 0) == t_key)
            & (slots_smem.gather(base + pos, 0) == t_slot)
        )
        flags_smem.atomic_scatter_or(
            gl.full([PAIRS_PAD * NUM_BLOCKS], EARLIER, gl.int32, pair_layout),
            t_elem,
            0,
            mask=hit,
        )
        flags_smem.atomic_scatter_or(1 << t_row, base + pos, 0, mask=hit)
    flags = flags_smem.load(elem_layout)
    owns = (valid & (((flags & EARLIER) == 0) | (sorted_rows == 0))).to(gl.int32)
    entry_mask = (1 << e_row) | gl.where(sorted_rows > 0, flags & (EARLIER - 1), 0)

    # Compact the owned entries, in row-major order.
    rank = gl.cumsum(owns, axis=0) - owns
    out = group.to(gl.int64) * ELEMS
    gl.store(union_slots + out + rank, slot, mask=owns > 0)
    gl.store(union_masks + out + rank, entry_mask, mask=owns > 0)
    gl.store(union_counts + group, gl.sum(owns, axis=0))


@gluon.jit(
    launch_metadata=_decode_metadata,
    do_not_specialize=["num_rows", "num_splits", "stride_g_n", "stride_g_h"],
)
def gluon_qsa_sparse_attention_decode_gfx950(
    q,
    k_cache,
    v_cache,
    selected_slots,
    union_slots,
    union_masks,
    union_counts,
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
    NUM_BLOCKS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    QUERY_ROWS: gl.constexpr,
    BLOCKS_PER_TILE: gl.constexpr,
    SPLIT: gl.constexpr,
    GATE: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16 * num_warps
    BLOCK_N: gl.constexpr = BLOCKS_PER_TILE * BLOCK_SIZE
    TAIL: gl.constexpr = WIDTH - NUM_BLOCKS * BLOCK_SIZE
    ELEMS: gl.constexpr = QUERY_ROWS * NUM_BLOCKS
    # Union entries copied to LDS per pass.
    COPY: gl.constexpr = 64 * num_warps * 2
    gl.static_assert(QUERY_ROWS * GROUP == BLOCK_M)
    gl.static_assert(QUERY_ROWS * TAIL <= BLOCK_N)
    gl.static_assert(ELEMS % COPY == 0)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    IS_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32

    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1],
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 8)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 8)
    k_word_load: gl.constexpr = _word_load_layout(HEAD_DIM, KV_BITS, num_warps)
    v_word_load: gl.constexpr = _word_load_layout(VALUE_DIM, KV_BITS, num_warps)
    s_layout: gl.constexpr = gl.SliceLayout(0, qk_mma)
    flat_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    copy_layout: gl.constexpr = gl.BlockedLayout([2], [64], [num_warps], [0])

    work = gl.program_id(0)
    # The KV heads of a split are neighbours: their gathers read the two
    # halves of the same cache rows at about the same time.
    kv_head = work % NUM_KV_HEADS
    split = work // NUM_KV_HEADS % num_splits
    group = work // (num_splits * NUM_KV_HEADS)
    row_first = group * QUERY_ROWS

    # The rows' tail slots (their in-progress groups) are private: one tile.
    # Their load is issued first, with the union count's: it depends on
    # neither the count nor the union copy, so it does not wait behind them.
    t_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_N // (64 * num_warps)] if BLOCK_N >= 64 * num_warps else [1],
        [64],
        [num_warps],
        [0],
    )
    t = gl.arange(0, BLOCK_N, layout=t_layout)
    t_row_local = t // TAIL
    t_ok = (t < QUERY_ROWS * TAIL) & (row_first + t_row_local < num_rows)
    t_slot = gl.load(
        selected_slots
        + row_first.to(gl.int64) * stride_s_n
        + t_row_local * stride_s_n
        + NUM_BLOCKS * BLOCK_SIZE
        + t % TAIL,
        mask=t_ok,
        other=0,
    )

    # The split's share of the tiles: union tiles, then the tail tile.
    num_union = gl.load(union_counts + group)
    union_tiles = gl.cdiv(num_union, BLOCKS_PER_TILE)
    num_tiles = union_tiles + 1
    per_split = gl.cdiv(num_tiles, num_splits)
    first = split * per_split
    last = gl.minimum(first + per_split, num_tiles)

    # The split's union entries in LDS, from its first tile on: slot ids for
    # the gathers come from LDS, as a global load would wait for the in-order
    # gathers still in flight.
    union_slot_smem = gl.allocate_shared_memory(gl.int32, [ELEMS], flat_layout)
    union_mask_smem = gl.allocate_shared_memory(gl.int32, [ELEMS], flat_layout)
    entry_first = first * BLOCKS_PER_TILE
    entry_count = gl.minimum(last, union_tiles) * BLOCKS_PER_TILE - entry_first
    union_base = group.to(gl.int64) * ELEMS + entry_first
    c = gl.arange(0, COPY, layout=copy_layout)
    for chunk in range(0, entry_count, COPY):
        live = chunk + c < entry_count
        union_slot_smem.scatter(
            gl.load(union_slots + union_base + chunk + c, mask=live, other=1),
            chunk + c,
            0,
        )
        union_mask_smem.scatter(
            gl.load(union_masks + union_base + chunk + c, mask=live, other=0),
            chunk + c,
            0,
        )
    # Entries are indexed from the split's first tile.
    num_union = num_union - entry_first
    union_tiles = union_tiles - first
    num_tiles = num_tiles - first
    last = last - first
    first = 0

    # The tail tile, from the slots loaded before the union copy.
    tail_slot_smem = gl.allocate_shared_memory(gl.int32, [BLOCK_N], flat_layout)
    tail_mask_smem = gl.allocate_shared_memory(gl.int32, [BLOCK_N], flat_layout)
    t_live = t_slot > 0
    tail_slot_smem.store(gl.where(t_live, t_slot, 1))
    tail_mask_smem.store(gl.where(t_live, 1 << t_row_local, 0))

    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    q_row = row_first + q_m // GROUP
    q_head = kv_head * GROUP + q_m % GROUP
    q_op = gl.load(
        q
        + q_row.to(gl.int64)[:, None] * stride_q_n
        + (q_head * stride_q_h)[:, None]
        + q_d[None, :],
        mask=(q_row < num_rows)[:, None],
        other=0.0,
    )
    s_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, qk_mma))
    row_bits = s_m // GROUP

    k_tile_layout: gl.constexpr = _tile_layouts(HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, HEAD_DIM], k_tile_layout[0])
    k_word_smem = k_smem.reinterpret(gl.int32, [BLOCK_N, K_WORDS], k_tile_layout[1])
    v_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, VALUE_DIM], v_tile_layout[0])
    v_word_smem = v_smem.reinterpret(gl.int32, [BLOCK_N, V_WORDS], v_tile_layout[1])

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

    k_n: gl.constexpr = gl.SliceLayout(1, k_word_load)
    v_n: gl.constexpr = gl.SliceLayout(1, v_word_load)
    # Gathers run one tile ahead of the compute: each iteration stores its
    # tile to LDS, issues the next tile's gathers into the registers that
    # frees, and computes from LDS while they are in flight.
    k_slots, k_unused = _tile_slots(
        union_slot_smem,
        union_mask_smem,
        tail_slot_smem,
        tail_mask_smem,
        first,
        num_union,
        union_tiles,
        last,
        k_n,
        BLOCKS_PER_TILE,
        BLOCK_SIZE,
    )
    v_slots, v_unused = _tile_slots(
        union_slot_smem,
        union_mask_smem,
        tail_slot_smem,
        tail_mask_smem,
        first,
        num_union,
        union_tiles,
        last,
        v_n,
        BLOCKS_PER_TILE,
        BLOCK_SIZE,
    )
    # Non-temporal gathers: a workgroup gathers its request's union once and
    # requests share no slots, so no cache row is read twice (1.37-1.5x
    # faster than cached gathers at 90k-token contexts on MI350X).
    GATHER_NT: gl.constexpr = True
    k_tile = _gather_rows(
        k_words, k_slots, k_head, k_row_words, k_word_load, K_WORDS, GATHER_NT
    )
    v_tile = _gather_rows(
        v_words, v_slots, v_head, v_row_words, v_word_load, V_WORDS, GATHER_NT
    )
    for tile in range(first, last):
        _store_tile(k_tile, v_tile, k_word_smem, v_word_smem)
        nxt = gl.where(tile + 1 < last, tile + 1, num_tiles)
        k_slots, k_unused = _tile_slots(
            union_slot_smem,
            union_mask_smem,
            tail_slot_smem,
            tail_mask_smem,
            nxt,
            num_union,
            union_tiles,
            last,
            k_n,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        )
        v_slots, v_unused = _tile_slots(
            union_slot_smem,
            union_mask_smem,
            tail_slot_smem,
            tail_mask_smem,
            nxt,
            num_union,
            union_tiles,
            last,
            v_n,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        )
        k_tile = _gather_rows(
            k_words, k_slots, k_head, k_row_words, k_word_load, K_WORDS, GATHER_NT
        )
        v_tile = _gather_rows(
            v_words, v_slots, v_head, v_row_words, v_word_load, V_WORDS, GATHER_NT
        )
        s_unused, tile_masks = _tile_slots(
            union_slot_smem,
            union_mask_smem,
            tail_slot_smem,
            tail_mask_smem,
            tile,
            num_union,
            union_tiles,
            last,
            s_layout,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        )
        # A head attends the slots its row selected.
        valid = ((tile_masks[None, :] >> row_bits[:, None]) & 1) != 0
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

    l_i = gl.convert_layout(l_i, gl.SliceLayout(1, pv_mma))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(1, pv_mma))
    # Heads without any valid slot produce zeros.
    out = acc * (v_scale / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_row = row_first + o_m // GROUP
    o_head = kv_head * GROUP + o_m % GROUP
    o_valid = o_row < num_rows
    if SPLIT:
        part = (
            o_row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_head
        ) * num_splits + split
        # Heads without a valid slot in this split (padding requests, splits
        # past a short union) store no partial: the merge reads only the
        # partials whose log-sum-exp is finite.
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :],
            out,
            mask=(o_valid & (l_i > 0))[:, None],
        )
        # Base-2 log-sum-exp; -inf marks a split without valid slots.
        lse = gl.where(l_i > 0, m_i + gl.log2(l_i), float("-inf"))
        gl.store(partial_lse + part, lse, mask=o_valid)
    else:
        if GATE:
            # An unsplit launch gates in its own store (the merge otherwise).
            out = _sigmoid_gated(
                out,
                gl.load(
                    output_gate
                    + o_row.to(gl.int64)[:, None] * stride_g_n
                    + o_head[:, None].to(gl.int64) * stride_g_h
                    + o_d[None, :],
                    mask=o_valid[:, None],
                    other=0.0,
                ),
            )
        gl.store(
            output
            + o_row.to(gl.int64)[:, None] * stride_o_n
            + o_head[:, None].to(gl.int64) * stride_o_h
            + o_d[None, :],
            out.to(output.dtype.element_ty),
            mask=o_valid[:, None],
        )


def _num_splits(programs: int, max_tiles: int) -> int:
    """Splits of each (request, KV head) union so small batches fill the GPU.

    Rounded down: the grid stays within one round of resident workgroups.
    """
    return max(1, min(_MAX_SPLITS, max_tiles, _RESIDENT_WORKGROUPS // programs))


def launch_gluon_qsa_sparse_attention_decode_gfx950(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    selected_blocks: torch.Tensor,
    *,
    scale: float,
    query_rows: int,
    block_size: int,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """QSA sparse attention of uniform decode rows on GFX950.

    Args:
        q: BF16 queries ``[rows, q_heads, head_dim]``; ``rows`` is a multiple
            of ``query_rows`` and each run of ``query_rows`` consecutive rows
            belongs to one request.
        k_cache: BF16 or FP8 E4M3 keys ``[slots, kv_heads, head_dim]``.
        v_cache: Values shaped like ``k_cache``.
        selected_slots: Int32 ``[rows, width]``: ``width // block_size``
            blocks of ``block_size`` consecutive slots (a block is entirely
            valid, its first slot positive, or entirely ``<= 0``), then
            ``block_size - 1`` single tail slots; ``<= 0`` is padding. The
            slots of a row are distinct.
        selected_blocks: Int32 ``[rows, width // block_size]`` logical block
            ids of the same blocks, column for column. They only find the
            blocks a request's rows share: increasing ids within each row's
            valid prefix find all of them, other orders stay exact but share
            nothing.
        scale: Softmax scale applied to query-key scores.
        query_rows: Consecutive rows per request (the decode query width).
        block_size: Slots per block (the indexer's compression ratio).
        k_scale: Optional scalar FP8 key descale.
        v_scale: Optional scalar FP8 value descale.
        output_gate: Optional gate logits ``[rows, q_heads, value_dim]`` in
            ``q``'s dtype with contiguous heads. The output is then the
            attention output times ``sigmoid(output_gate)``, as
            :func:`launch_gluon_qsa_sparse_attention_gfx950` gates it.

    Returns:
        Attention output ``[rows, q_heads, value_dim]`` in ``q``'s dtype.
    """

    rows, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    width = selected_slots.shape[1]
    num_blocks = width // block_size
    if num_heads % num_kv_heads:
        raise ValueError("QSA query heads must be a multiple of KV heads")
    group = num_heads // num_kv_heads
    if (query_rows * group) % 16 or query_rows * group > 64:
        raise ValueError("QSA decode groups need query_rows * GQA group in 16..64")
    if rows % query_rows:
        raise ValueError("QSA decode rows must be a multiple of query_rows")
    if width != num_blocks * block_size + block_size - 1:
        raise ValueError("QSA selected slots must end with the in-progress group")
    if num_blocks & (num_blocks - 1) or query_rows * num_blocks < 512:
        raise ValueError("QSA decode groups need a power-of-two block count")
    if selected_blocks.shape != (rows, num_blocks):
        raise ValueError("QSA selected blocks must match the selected slots")
    if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    for table in (selected_slots, selected_blocks):
        if table.stride(-1) != 1 or table.dtype != torch.int32:
            raise ValueError("QSA selected slots and blocks must be int32 rows")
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
    num_warps = query_rows * group // 16
    num_groups = rows // query_rows
    elems = query_rows * num_blocks
    union_slots = torch.empty((num_groups, elems), dtype=torch.int32, device=q.device)
    union_masks = torch.empty_like(union_slots)
    union_counts = torch.empty((num_groups,), dtype=torch.int32, device=q.device)
    gluon_qsa_sparse_attention_decode_union_gfx950[(num_groups,)](
        selected_slots,
        selected_blocks,
        union_slots,
        union_masks,
        union_counts,
        rows,
        selected_slots.stride(0),
        selected_blocks.stride(0),
        NUM_BLOCKS=num_blocks,
        BLOCK_SIZE=block_size,
        QUERY_ROWS=query_rows,
        num_warps=_UNION_WARPS,
    )
    # FP8 tiles take twice the blocks: the same bytes per gather.
    blocks_per_tile = _BLOCKS_PER_TILE * 2 // k_cache.element_size()
    max_tiles = triton.cdiv(elems, blocks_per_tile) + 1
    num_splits = _num_splits(num_groups * num_kv_heads, max_tiles)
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
    gluon_qsa_sparse_attention_decode_gfx950[(num_groups * num_kv_heads * num_splits,)](
        q,
        k_cache,
        v_cache,
        selected_slots,
        union_slots,
        union_masks,
        union_counts,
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
        NUM_BLOCKS=num_blocks,
        BLOCK_SIZE=block_size,
        QUERY_ROWS=query_rows,
        BLOCKS_PER_TILE=blocks_per_tile,
        SPLIT=use_split,
        # The merge gates a split launch.
        GATE=gated and not use_split,
        num_warps=num_warps,
    )
    if use_split:
        _launch_merge(partial_out, partial_lse, output, output_gate, num_splits)
    return output
