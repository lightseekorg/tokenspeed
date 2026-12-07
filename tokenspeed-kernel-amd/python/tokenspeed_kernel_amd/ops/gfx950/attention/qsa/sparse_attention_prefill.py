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

"""QSA sparse attention for prefill rows on GFX950: one workgroup, many rows.

Adjacent prefill rows select heavily overlapping KV blocks. A workgroup of
``num_warps`` waves serves ``num_warps * 16 / GROUP`` consecutive query rows
of one KV head (GROUP query heads per row fill the 16 MFMA rows of a wave). It
gathers the union of the rows' selected blocks once, tile by tile, and masks
each row's heads to the blocks that row selected. See the "gfx950 QSA sparse
attention for prefill rows" section of ``ops/README.md``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (
    _gather_rows,
    _scalar_descale,
    _tile_layouts,
)

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_qsa_sparse_attention_prefill_gfx950"]

_LOG2E = 1.4426950408889634
# Union blocks gathered per tile (``_BLOCKS_PER_TILE * block_size`` slots).
# Measured on real selections: tiles of 16 blocks, or 16 or 4 rows a workgroup
# (the table then needs 128 KB, or the gathers shrink less), ran slower.
_BLOCKS_PER_TILE = 8
# Waves per workgroup: each takes the heads of two rows (16 MFMA rows).
_NUM_WARPS = 4
# Selected blocks of a row group, a power of two: the hash table holds twice as
# many entries, its build spreads the blocks evenly over the workgroup's lanes,
# and the next power of two (16384) fills the whole 160 KB of LDS.
_MIN_GROUP_BLOCKS = 64 * _NUM_WARPS
_MAX_GROUP_BLOCKS = 8192


def _prefill_metadata(grid, kernel, args):
    # Capacity bound: every row gathers its full width (the union gathers less).
    rows = args["q"].shape[0]
    heads = args["q"].shape[1]
    kv_heads = args["k_cache"].shape[1]
    width = args["WIDTH"]
    head_dim = args["HEAD_DIM"]
    value_dim = args["VALUE_DIM"]
    kv_bytes = args["k_cache"].element_size()
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * width * (head_dim + value_dim),
        "bytes": rows
        * (
            width * 4
            + kv_heads * width * (head_dim + value_dim) * kv_bytes
            + heads * head_dim * 2
            + heads * value_dim * 2
        ),
    }


@gluon.constexpr_function
def _word_load_layout(dim, element_bits, num_warps):
    # Four words (16 bytes) a lane, consecutive lanes along a cache row; waves
    # take consecutive rows.
    lanes = dim * element_bits // 128
    return gl.BlockedLayout([1, 4], [64 // lanes, lanes], [num_warps, 1], [1, 0])


@gluon.jit
def _union_tile_slots(
    lslot_smem,
    lmask_smem,
    tile,
    num_union,
    layout: gl.constexpr,
    BLOCKS_PER_TILE: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
):
    # Slots (``layout`` is a 1D distribution over the tile's slots) and row
    # masks of union tile ``tile``; lanes past the union read slot 1.
    n = gl.arange(0, BLOCKS_PER_TILE * BLOCK_SIZE, layout=layout)
    entry = tile * BLOCKS_PER_TILE + n // BLOCK_SIZE
    live = entry < num_union
    safe = gl.maximum(gl.minimum(entry, num_union - 1), 0)
    slots = gl.where(live, lslot_smem.gather(safe, 0) + n % BLOCK_SIZE, 1)
    masks = gl.where(live, lmask_smem.gather(safe, 0), 0)
    return slots, masks


@gluon.jit
def _gather_tile_slots(
    lslot_smem,
    lmask_smem,
    tail_slot_smem,
    tile,
    num_union,
    num_tiles,
    layout: gl.constexpr,
    BLOCKS_PER_TILE: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
):
    # Slots to gather for tile ``tile``: a union tile, or the tail tile once
    # the union tiles are done (at once when the rows select no complete block).
    slots, masks_unused = _union_tile_slots(
        lslot_smem, lmask_smem, tile, num_union, layout, BLOCKS_PER_TILE, BLOCK_SIZE
    )
    n = gl.arange(0, BLOCKS_PER_TILE * BLOCK_SIZE, layout=layout)
    return gl.where(tile >= num_tiles, tail_slot_smem.gather(n, 0), slots)


@gluon.jit
def _attend(
    q_op,
    k_tile,
    v_tile,
    row_bits,
    slot_masks,
    m_i,
    l_i,
    acc,
    qk_scale,
    k_word_smem,
    k_smem,
    v_word_smem,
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
    k_word_smem.store(k_tile)
    keys = k_smem.permute([1, 0]).load(k_layout)
    if IS_FP8:
        keys = keys.to(q_op.dtype)
    scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    # A head attends the slots its row selected.
    valid = ((slot_masks[None, :] >> row_bits[:, None]) & 1) != 0
    scores = gl.where(valid, scores * qk_scale, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    v_word_smem.store(v_tile)
    v_op = v_smem.load(v_layout)
    if IS_FP8:
        v_op = v_op.to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.jit(launch_metadata=_prefill_metadata, do_not_specialize=["num_rows"])
def gluon_qsa_sparse_attention_prefill_gfx950(
    q,
    k_cache,
    v_cache,
    selected_slots,
    output,
    scale_log2,
    k_scale,
    v_scale,
    num_rows,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_s_n,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    BLOCKS_PER_TILE: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16 * num_warps
    ROWS: gl.constexpr = BLOCK_M // GROUP
    BLOCK_N: gl.constexpr = BLOCKS_PER_TILE * BLOCK_SIZE
    # A row's bit in the 8-bit mask of a union entry; four entries to a word.
    MASK_BITS: gl.constexpr = 8
    PER_WORD: gl.constexpr = 4
    NUM_BLOCKS: gl.constexpr = WIDTH // BLOCK_SIZE
    TAIL: gl.constexpr = WIDTH - NUM_BLOCKS * BLOCK_SIZE
    ELEMS: gl.constexpr = ROWS * NUM_BLOCKS
    TABLE: gl.constexpr = 2 * ELEMS
    TABLE_BITS: gl.constexpr = TABLE.bit_length() - 1
    EMPTY: gl.constexpr = 2147483647
    gl.static_assert(ROWS <= MASK_BITS)
    gl.static_assert(ROWS * TAIL <= BLOCK_N)
    gl.static_assert(TABLE & (TABLE - 1) == 0)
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
    elem_layout: gl.constexpr = gl.BlockedLayout(
        [ELEMS // (64 * num_warps)], [64], [num_warps], [0]
    )
    table_layout: gl.constexpr = gl.BlockedLayout(
        [TABLE // (64 * num_warps)], [64], [num_warps], [0]
    )

    kv_head = gl.program_id(0) % NUM_KV_HEADS
    row_first = gl.program_id(0) // NUM_KV_HEADS * ROWS

    # Union of the rows' selected blocks: open-addressed hash set keyed by the
    # block's first slot, one row-mask word per entry.
    table_key = gl.allocate_shared_memory(gl.int32, [TABLE], flat_layout)
    # Row masks of four consecutive entries share a word.
    table_mask = gl.allocate_shared_memory(gl.int32, [TABLE // PER_WORD], flat_layout)
    table_key.store(gl.full([TABLE], EMPTY, gl.int32, table_layout))
    table_mask.store(
        gl.zeros(
            [TABLE // PER_WORD], gl.int32, gl.BlockedLayout([1], [64], [num_warps], [0])
        )
    )

    e = gl.arange(0, ELEMS, layout=elem_layout)
    e_row = row_first + e // NUM_BLOCKS
    e_bit = e // NUM_BLOCKS
    key = gl.load(
        selected_slots
        + e_row.to(gl.int64) * stride_s_n
        + (e % NUM_BLOCKS) * BLOCK_SIZE,
        mask=e_row < num_rows,
        other=0,
    )
    active = key > 0
    # Multiplicative hash of the block's first slot (golden-ratio constant).
    hashed = key.to(gl.uint32) * gl.full([ELEMS], 2654435761, gl.uint32, elem_layout)
    pos = (hashed >> (32 - TABLE_BITS)).to(gl.int32)
    placed = pos
    live_count = gl.sum(active.to(gl.int32), axis=0)
    while live_count > 0:
        current = table_key.gather(pos, 0)
        # Only entries empty before this round are claimed. The smallest key of
        # an entry's claimants wins whatever the arrival order, which makes
        # the table, and so the tile order, reproducible; the others probe on.
        table_key.atomic_scatter_min(key, pos, 0, mask=active & (current == EMPTY))
        stored = table_key.gather(pos, 0)
        hit = active & (stored == key)
        placed = gl.where(hit, pos, placed)
        active = active & (stored != key)
        pos = (pos + 1) & (TABLE - 1)
        live_count = gl.sum(active.to(gl.int32), axis=0)
    table_mask.atomic_scatter_or(
        (gl.full([ELEMS], 1, gl.int32, elem_layout) << e_bit)
        << ((placed % PER_WORD) * MASK_BITS),
        placed // PER_WORD,
        0,
        mask=key > 0,
    )

    # Compact the occupied entries, in table order, to lists that reuse the
    # key table's storage.
    t_idx = gl.arange(0, TABLE, layout=table_layout)
    entry_key = table_key.load(table_layout)
    entry_mask = (
        table_mask.gather(t_idx // PER_WORD, 0) >> ((t_idx % PER_WORD) * MASK_BITS)
    ) & ((1 << MASK_BITS) - 1)
    occupied = (entry_key != EMPTY).to(gl.int32)
    rank = gl.cumsum(occupied, axis=0) - occupied
    num_union = gl.sum(occupied, axis=0)
    lslot_smem = table_key.slice(0, ELEMS)
    lmask_smem = table_key.slice(ELEMS, ELEMS)
    table_key.store(gl.zeros([TABLE], gl.int32, table_layout))
    # Occupied entries have distinct ranks: OR into the zeroed lists.
    lslot_smem.atomic_scatter_or(entry_key, rank, 0, mask=occupied > 0)
    lmask_smem.atomic_scatter_or(entry_mask, rank, 0, mask=occupied > 0)

    # Tail slots (the row's in-progress group) are private: one tile.
    tail_slot_smem = gl.allocate_shared_memory(gl.int32, [BLOCK_N], flat_layout)
    tail_mask_smem = gl.allocate_shared_memory(gl.int32, [BLOCK_N], flat_layout)
    t_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_N // (64 * num_warps)] if BLOCK_N >= 64 * num_warps else [1],
        [64],
        [num_warps],
        [0],
    )
    t = gl.arange(0, BLOCK_N, layout=t_layout)
    t_row_local = t // TAIL
    t_row = row_first + t_row_local
    t_ok = (t < ROWS * TAIL) & (t_row < num_rows)
    t_slot = gl.load(
        selected_slots
        + t_row.to(gl.int64) * stride_s_n
        + NUM_BLOCKS * BLOCK_SIZE
        + t % TAIL,
        mask=t_ok,
        other=0,
    )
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

    num_tiles = gl.cdiv(num_union, BLOCKS_PER_TILE)
    k_n: gl.constexpr = gl.SliceLayout(1, k_word_load)
    v_n: gl.constexpr = gl.SliceLayout(1, v_word_load)
    # Cached gathers: the rows of a prefill request are many and select
    # overlapping blocks, so later row groups re-read what earlier ones
    # gathered. Non-temporal gathers measured 9-25% slower here (MI350X,
    # 8192-row chunks at 8k-60k tokens, 4 x 1024 rows at 90k, 32 x 500).
    GATHER_NT: gl.constexpr = False
    # The first tile; each iteration below gathers the next tile while it
    # attends the current one, and the tail tile is attended last.
    k_cur = _gather_rows(
        k_words,
        _gather_tile_slots(
            lslot_smem,
            lmask_smem,
            tail_slot_smem,
            0,
            num_union,
            num_tiles,
            k_n,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        ),
        k_head,
        k_row_words,
        k_word_load,
        K_WORDS,
        GATHER_NT,
    )
    v_cur = _gather_rows(
        v_words,
        _gather_tile_slots(
            lslot_smem,
            lmask_smem,
            tail_slot_smem,
            0,
            num_union,
            num_tiles,
            v_n,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        ),
        v_head,
        v_row_words,
        v_word_load,
        V_WORDS,
        GATHER_NT,
    )
    for tile in range(0, num_tiles):
        k_nxt = _gather_rows(
            k_words,
            _gather_tile_slots(
                lslot_smem,
                lmask_smem,
                tail_slot_smem,
                tile + 1,
                num_union,
                num_tiles,
                k_n,
                BLOCKS_PER_TILE,
                BLOCK_SIZE,
            ),
            k_head,
            k_row_words,
            k_word_load,
            K_WORDS,
            GATHER_NT,
        )
        v_nxt = _gather_rows(
            v_words,
            _gather_tile_slots(
                lslot_smem,
                lmask_smem,
                tail_slot_smem,
                tile + 1,
                num_union,
                num_tiles,
                v_n,
                BLOCKS_PER_TILE,
                BLOCK_SIZE,
            ),
            v_head,
            v_row_words,
            v_word_load,
            V_WORDS,
            GATHER_NT,
        )
        s_slots_unused, tile_masks = _union_tile_slots(
            lslot_smem,
            lmask_smem,
            tile,
            num_union,
            s_layout,
            BLOCKS_PER_TILE,
            BLOCK_SIZE,
        )
        m_i, l_i, acc = _attend(
            q_op,
            k_cur,
            v_cur,
            row_bits,
            tile_masks,
            m_i,
            l_i,
            acc,
            qk_scale,
            k_word_smem,
            k_smem,
            v_word_smem,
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
        k_cur = k_nxt
        v_cur = v_nxt
    # The tail tile.
    sn = gl.arange(0, BLOCK_N, layout=s_layout)
    m_i, l_i, acc = _attend(
        q_op,
        k_cur,
        v_cur,
        row_bits,
        tail_mask_smem.gather(sn, 0),
        m_i,
        l_i,
        acc,
        qk_scale,
        k_word_smem,
        k_smem,
        v_word_smem,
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
    out = acc * (v_scale / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_row = row_first + o_m // GROUP
    o_head = kv_head * GROUP + o_m % GROUP
    gl.store(
        output
        + o_row.to(gl.int64)[:, None] * stride_o_n
        + o_head[:, None].to(gl.int64) * stride_o_h
        + o_d[None, :],
        out.to(output.dtype.element_ty),
        mask=(o_row < num_rows)[:, None],
    )


def launch_gluon_qsa_sparse_attention_prefill_gfx950(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    block_size: int,
    page_size: int,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
) -> torch.Tensor:
    """QSA sparse attention of prefill rows on GFX950; see ``qsa_sparse_attention``.

    Args:
        q: BF16 queries ``[rows, q_heads, head_dim]``.
        k_cache: BF16 or FP8 E4M3 keys ``[slots, kv_heads, head_dim]``.
        v_cache: Values shaped like ``k_cache``.
        selected_slots: Int32 ``[rows, width]``. Columns ``[0, width - width %
            block_size)`` hold blocks of ``block_size`` consecutive slots
            (a block is entirely valid, its first slot positive, or entirely
            ``<= 0``), the remaining columns single slots; ``<= 0`` is
            padding. The slots of a row are distinct. The block count
            ``width // block_size`` is a power of two, 256 to 8192 blocks
            over the rows of a group.
        scale: Softmax scale applied to query-key scores.
        block_size: Slots per block (the indexer's compression ratio).
        page_size: Slots per cache page; blocks do not cross pages.
        k_scale: Optional scalar FP8 key descale.
        v_scale: Optional scalar FP8 value descale.

    Returns:
        Attention output ``[rows, q_heads, value_dim]`` in ``q``'s dtype.
    """

    rows, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    width = selected_slots.shape[1]
    if num_heads % num_kv_heads:
        raise ValueError("QSA query heads must be a multiple of KV heads")
    group = num_heads // num_kv_heads
    rows_per_group = _NUM_WARPS * 16 // group
    if rows_per_group * group != _NUM_WARPS * 16:
        raise ValueError("QSA row groups need a GQA group size dividing 64")
    if page_size % block_size:
        raise ValueError("QSA blocks must not cross cache pages")
    if width % block_size == 0:
        raise ValueError("QSA selected slots must end with the in-progress group")
    num_blocks = width // block_size
    group_blocks = rows_per_group * num_blocks
    if (
        num_blocks & (num_blocks - 1)
        or not _MIN_GROUP_BLOCKS <= group_blocks <= _MAX_GROUP_BLOCKS
    ):
        raise ValueError(
            "QSA prefill groups need a power-of-two block count, "
            f"{_MIN_GROUP_BLOCKS} to {_MAX_GROUP_BLOCKS} blocks a group"
        )
    if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    if selected_slots.stride(-1) != 1 or selected_slots.dtype != torch.int32:
        raise ValueError("QSA selected slots must be contiguous int32 rows")
    for cache in (k_cache, v_cache):
        row_bytes = [
            size * cache.element_size()
            for size in (cache.stride(0), cache.stride(1), cache.shape[-1])
        ]
        if cache.data_ptr() % 16 or any(nbytes % 16 for nbytes in row_bytes):
            raise ValueError("QSA K/V cache rows and heads must be 16-byte aligned")
    output = q.new_empty((rows, num_heads, value_dim))
    if rows == 0:
        return output
    num_groups = triton.cdiv(rows, rows_per_group)
    gluon_qsa_sparse_attention_prefill_gfx950[(num_groups * num_kv_heads,)](
        q,
        k_cache,
        v_cache,
        selected_slots,
        output,
        scale * _LOG2E,
        _scalar_descale(k_scale, "k_scale"),
        _scalar_descale(v_scale, "v_scale"),
        rows,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        selected_slots.stride(0),
        output.stride(0),
        output.stride(1),
        GROUP=group,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        WIDTH=width,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_TILE=_BLOCKS_PER_TILE,
        num_warps=_NUM_WARPS,
    )
    return output
