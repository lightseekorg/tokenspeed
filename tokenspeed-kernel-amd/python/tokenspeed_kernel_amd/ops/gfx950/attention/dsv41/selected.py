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

"""Fused two-reader DeepSeek V4.1 selected attention for GFX950.

Reads page-planar SWA (E4M3/E8M0, 528B) and global (E2M1/E4M3, 288B) caches
directly. One online softmax includes both segments and a single sink. This
replaces the portable gather-then-``dsv41_dense_prefill`` path.

A workgroup owns one query row, up to 64 heads and a contiguous share of the
row's selected tiles, so each selected row is loaded and dequantized once per
16-head group. Small batches split the selected
tiles over workgroups and merge the partial softmax states in a reduce kernel.
See the "DeepSeek V4.1 selected attention" section of ``ops/README.md``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from tokenspeed_kernel_amd import _scratch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
    dense_prefill,
    dense_prefill_sparse,
)

__all__ = ["launch_gluon_dsv41_selected_attention_gfx950"]

_SWA_ROW_BYTES = 528
_GLOBAL_ROW_BYTES = 288
_PAGE_ROWS = 64
_HEAD_DIM = 512
_BLOCK_H = 16
_TILE_K = 64
# The main kernel keeps one workgroup per CU (VGPR-bound occupancy), so rows
# are split over workgroups only while the grid still fits the 256 CUs once.
_TARGET_CTAS = 256
_MAX_SPLITS = 16
# The reduce splits head dims over workgroups too: one workgroup per token and
# 16-head group alone is too few to stream a small batch's partials.
_REDUCE_DIM_BLOCK = 64
# One workgroup covers at most 64 query heads (four 16-head groups).
_HEAD_GROUPS_PER_CTA = 4


@gluon.jit
def _load_slots(slots, slot_row, positions, width):
    """Raw slots at the selection positions of a query row.

    The load does not wait for the length. Positions past the width read the
    buffer's out-of-bounds zero with no select; the length (at most the
    width) marks them invalid. The result is checked only where it is used
    (_slot_valid): loads complete in issue order, so checking it at once
    would also wait for every load issued before it.
    """
    return gl.amd.cdna4.buffer_load(slots + slot_row, positions, mask=positions < width)


@gluon.jit
def _slot_valid(slot, positions, length, capacity):
    """Positions below the length whose slot is in [0, capacity), one unsigned compare."""
    return (slot.to(gl.uint32, bitcast=True) < capacity.to(gl.uint32)) & (
        positions < length
    )


@gluon.jit
def _page_row(slot, page_stride):
    """Byte offset of a slot's page and its row in it.

    Unsigned 32-bit math with one 32 x 32 -> 64 multiply: valid slots and
    page strides (below 2^31) never need sign handling.
    """
    slot = slot.to(gl.uint32, bitcast=True)
    stride = page_stride.to(gl.uint32, bitcast=True).to(gl.uint64)
    return (slot >> 6).to(gl.uint64) * stride, slot & 63


@gluon.jit
def _swa_rows(cache, zero_row, slot, valid, page_stride):
    """Value and scale row pointers of SWA rows (64 x 512 E4M3 bytes, then 64 x 16 E8M0).

    Invalid rows read the zero row instead of their slot, which may hold NaN
    codes: P is zero there, but 0 x NaN is not.
    """
    page_base, row = _page_row(slot, page_stride)
    values = gl.where(valid, cache + (page_base + row * 512), zero_row)
    scales = gl.where(valid, cache + (page_base + 64 * 512 + row * 16), zero_row)
    return values, scales


@gluon.jit
def _global_rows(cache, zero_row, slot, valid, page_stride):
    """Value and scale row pointers of global rows (64 x 256 E2M1 bytes, then 64 x 32 E4M3)."""
    page_base, row = _page_row(slot, page_stride)
    values = gl.where(valid, cache + (page_base + row * 256), zero_row)
    scales = gl.where(valid, cache + (page_base + 64 * 256 + row * 32), zero_row)
    return values, scales


@gluon.jit
def _load_swa_chunk(rows, CHUNK: gl.constexpr, RAW_LAYOUT: gl.constexpr):
    """E4M3 bytes [TILE_K, 4, 32] of 128-dim chunk CHUNK of a tile's SWA rows.

    Lane group g of a row's lanes owns dims 128g + 32 CHUNK + [0, 32), one
    E8M0 block.
    """
    groups = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, RAW_LAYOUT)))
    lanes = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, RAW_LAYOUT)))
    return gl.load(
        rows[:, None, None]
        + (groups * 128 + 32 * CHUNK)[None, :, None]
        + lanes[None, None, :]
    )


@gluon.jit
def _load_swa_scales(rows, RAW_LAYOUT: gl.constexpr):
    """The E8M0 bytes 4g + [0, 4) of lane group g (chunks 0-3) as one int32 [TILE_K, 4]."""
    groups = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, RAW_LAYOUT)))
    return gl.load(rows.to(gl.pointer_type(gl.int32))[:, None] + groups[None, :])


@gluon.jit
def _swa_scale(scales, CHUNK: gl.constexpr):
    """E8M0 scale bytes [TILE_K, 4] of chunk CHUNK."""
    return ((scales >> (8 * CHUNK)) & 0xFF).to(gl.uint8)


@gluon.jit
def _dequant_swa_chunk(values, scales):
    """E4M3 times E8M0 scale into BF16 [TILE_K, 4, 32]."""
    scales, values = gl.broadcast(scales[:, :, None], values)
    return gl.amd.cdna4.scaled_upcast(
        values.to(gl.float8e4nv, bitcast=True), scales, gl.bfloat16
    )


@gluon.jit
def _load_global_chunk(rows, CHUNK: gl.constexpr, RAW_LAYOUT: gl.constexpr):
    """E2M1 words [TILE_K, 4, 4] of 128-dim chunk CHUNK of a tile's global rows.

    Lane group g owns dims 128g + 32 CHUNK + [0, 32) (16 bytes).
    """
    groups = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, RAW_LAYOUT)))
    words = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, RAW_LAYOUT)))
    return gl.load(
        rows.to(gl.pointer_type(gl.int32))[:, None, None]
        + (groups * 16 + 4 * CHUNK)[None, :, None]
        + words[None, None, :]
    )


@gluon.jit
def _load_global_scales(rows, RAW_LAYOUT: gl.constexpr):
    """The E4M3 bytes 8g + [0, 8) of lane group g as two int32 [TILE_K, 4]."""
    groups = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, RAW_LAYOUT)))
    words = rows.to(gl.pointer_type(gl.int32))[:, None] + 2 * groups[None, :]
    return gl.load(words), gl.load(words + 1)


@gluon.jit
def _global_scale(low, high, CHUNK: gl.constexpr):
    """Return chunk CHUNK's FP32 scales [TILE_K, 4] as an int64 pair.

    The low half is E4M3 byte 2 CHUNK (words 0-1), the high half byte
    2 CHUNK + 1 (words 2-3).

    One v_cvt_pk_f32_fp8 converts the two bytes (SDWA picks the high word).
    """
    if CHUNK < 2:
        scales = low
    else:
        scales = high
    if CHUNK % 2 == 0:
        pair = gl.inline_asm_elementwise(
            "v_cvt_pk_f32_fp8 $0, $1",
            "=v,v",
            [scales],
            dtype=gl.int64,
            is_pure=True,
            pack=1,
        )
    else:
        pair = gl.inline_asm_elementwise(
            "v_cvt_pk_f32_fp8_sdwa $0, $1 src0_sel:WORD_1",
            "=v,v",
            [scales],
            dtype=gl.int64,
            is_pure=True,
            pack=1,
        )
    return pair


@gluon.jit
def _f32_pair(pair):
    """Split an FP32 pair held in an int64 into (low, high) FP32."""
    low = (pair & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True)
    high = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True)
    return low, high


@gluon.jit
def _dequant_global_chunk(values, scales):
    """Dequantize E2M1 words by their _global_scale pair into BF16.

    values are E2M1 words [TILE_K, 4, 4] (even dim in the low nibble); the
    result is BF16 [TILE_K, 4, 32].

    Both factors convert exactly to FP32, so their product is exact before the
    single BF16 rounding.
    """
    rows: gl.constexpr = values.shape[0]
    # [rows, g, w // 2, w % 2] -> [rows, g, w % 2, w // 2]: split by scale.
    first, second = values.reshape([rows, 4, 2, 2]).permute([0, 1, 3, 2]).split()
    pair = gl.convert_layout(scales, gl.SliceLayout(2, first.type.layout))[:, :, None]
    # Each v_cvt_scalef32_pk_f32_fp4 turns one byte (op_sel picks it from the
    # word) into an FP32 pair at unit scale, and one v_pk_mul_f32 scales the
    # pair by one half of the scale pair: op_sel_hi:[1,0] reads its low half
    # for both products (words 0-1); with the pair as the first operand,
    # op_sel:[1,0] reads its high half (words 2-3).
    # Results return as int64. Inline asm because Gluon has no FP4 dtype and
    # its scaled upcast yields only BF16/FP16, which would need unpacking to
    # FP32 for the E4M3 multiply.
    first0, first1, first2, first3 = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $4, 1.0\n"
        "v_cvt_scalef32_pk_f32_fp4 $1, $4, 1.0 op_sel:[1,0,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $2, $4, 1.0 op_sel:[0,1,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $3, $4, 1.0 op_sel:[1,1,0]\n"
        "v_pk_mul_f32 $0, $0, $5 op_sel_hi:[1,0]\n"
        "v_pk_mul_f32 $1, $1, $5 op_sel_hi:[1,0]\n"
        "v_pk_mul_f32 $2, $2, $5 op_sel_hi:[1,0]\n"
        "v_pk_mul_f32 $3, $3, $5 op_sel_hi:[1,0]",
        "=&v,=&v,=&v,=&v,v,v",
        [first, pair],
        dtype=(gl.int64, gl.int64, gl.int64, gl.int64),
        is_pure=True,
        pack=1,
    )
    second0, second1, second2, second3 = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $4, 1.0\n"
        "v_cvt_scalef32_pk_f32_fp4 $1, $4, 1.0 op_sel:[1,0,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $2, $4, 1.0 op_sel:[0,1,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $3, $4, 1.0 op_sel:[1,1,0]\n"
        "v_pk_mul_f32 $0, $5, $0 op_sel:[1,0]\n"
        "v_pk_mul_f32 $1, $5, $1 op_sel:[1,0]\n"
        "v_pk_mul_f32 $2, $5, $2 op_sel:[1,0]\n"
        "v_pk_mul_f32 $3, $5, $3 op_sel:[1,0]",
        "=&v,=&v,=&v,=&v,v,v",
        [second, pair],
        dtype=(gl.int64, gl.int64, gl.int64, gl.int64),
        is_pure=True,
        pack=1,
    )
    # Back to [rows, g, w] per byte.
    byte0 = gl.join(first0, second0).permute([0, 1, 3, 2]).reshape([rows, 4, 4])
    byte1 = gl.join(first1, second1).permute([0, 1, 3, 2]).reshape([rows, 4, 4])
    byte2 = gl.join(first2, second2).permute([0, 1, 3, 2]).reshape([rows, 4, 4])
    byte3 = gl.join(first3, second3).permute([0, 1, 3, 2]).reshape([rows, 4, 4])
    low0, high0 = _f32_pair(byte0)
    low1, high1 = _f32_pair(byte1)
    low2, high2 = _f32_pair(byte2)
    low3, high3 = _f32_pair(byte3)
    # Join in FP32 and round last, so each BF16 pack takes two adjacent dims.
    low = gl.join(gl.join(low0, low2), gl.join(low1, low3))
    high = gl.join(gl.join(high0, high2), gl.join(high1, high3))
    kv = gl.join(low, high)
    return kv.reshape([kv.shape[0], 4, 32]).to(gl.bfloat16)


@gluon.jit
def _query_chunks(q_tile, q_smem, READ_LAYOUT: gl.constexpr, DOT_LAYOUT: gl.constexpr):
    """The four Q chunks [BLOCK_H, 128] in QK operand order, staged through LDS.

    q_tile [BLOCK_H, 512] is a coalesced load. Operand dim 32t + 8g + j of
    chunk c is head dim 128g + 32c + 8t + j, the order in which _key_operand
    lays out a chunk's K: a lane of group g then holds K dims it loaded
    itself, and the dot product is unchanged. Each lane reads the 256 bytes
    of head dims 128g + [0, 128) it holds over all four chunks.
    """
    rows: gl.constexpr = q_tile.shape[0]
    q_smem.store(q_tile)
    q = q_smem.load(READ_LAYOUT).reshape([rows, 4, 2, 2, 4, 8])
    # [rows, g, c // 2, c % 2, t, j] -> [rows, t, g, j, c // 2, c % 2]
    even, odd = q.permute([0, 4, 1, 5, 2, 3]).split()
    q0, q2 = even.split()
    q1, q3 = odd.split()
    return (
        gl.convert_layout(q0.reshape([rows, 128]), DOT_LAYOUT),
        gl.convert_layout(q1.reshape([rows, 128]), DOT_LAYOUT),
        gl.convert_layout(q2.reshape([rows, 128]), DOT_LAYOUT),
        gl.convert_layout(q3.reshape([rows, 128]), DOT_LAYOUT),
    )


@gluon.jit
def _query_rope_tables(q_tile, cos_sin_row, ROPE_DIM: gl.constexpr):
    """Cosine and sine [1, pairs] for the (even, odd) dim pairs of q_tile [BLOCK_H, 512].

    The loads are unmasked: pairs outside the RoPE tail read some table pair
    and _rope_query leaves them unrotated.
    """
    rows: gl.constexpr = q_tile.shape[0]
    pairs: gl.constexpr = q_tile.shape[1] // 2
    even, odd = gl.split(gl.reshape(q_tile, [rows, pairs, 2]))
    pair = gl.arange(0, pairs, layout=gl.SliceLayout(0, even.type.layout))
    table = pair % (ROPE_DIM // 2)
    cosine = gl.load(cos_sin_row + table)[None, :]
    sine = gl.load(cos_sin_row + ROPE_DIM // 2 + table)[None, :]
    return cosine, sine


@gluon.jit
def _rope_query(q_tile, cosine, sine, ROPE_DIM: gl.constexpr, LAYOUT: gl.constexpr):
    """Rotate the RoPE tail of a BF16 q_tile [BLOCK_H, 512] as rope_pad_query does.

    A lane holds 8 adjacent dims, so each (even, odd) pair stays in its
    registers. The result is BF16 in LAYOUT.
    """
    rows: gl.constexpr = q_tile.shape[0]
    pairs: gl.constexpr = q_tile.shape[1] // 2
    even, odd = gl.split(gl.reshape(q_tile.to(gl.float32), [rows, pairs, 2]))
    pair = gl.arange(0, pairs, layout=gl.SliceLayout(0, even.type.layout))
    tail = (pair >= pairs - ROPE_DIM // 2)[None, :]
    rotated = dense_prefill._rotate(even, odd, cosine, sine, tail)
    return gl.convert_layout(gl.reshape(rotated, [rows, 2 * pairs]), LAYOUT)


@gluon.jit
def _key_operand(kv, LAYOUT: gl.constexpr):
    """K^T [128, TILE_K] of a chunk [TILE_K, 4, 32] in the order of _query_chunks."""
    rows: gl.constexpr = kv.shape[0]
    kt = kv.reshape([rows, 4, 4, 8]).permute([0, 2, 1, 3]).reshape([rows, 128])
    return gl.convert_layout(kt.permute([1, 0]), LAYOUT)


@gluon.jit
def _chunk_scores(kv, kv_chunk, q_chunk, scores, LAYOUT: gl.constexpr):
    """Store a dequantized chunk [TILE_K, 4, 32] for PV and add its Q.K^T."""
    kv_chunk.store(kv.reshape([kv.shape[0], 128]))
    return gl.amd.cdna4.mfma(q_chunk, _key_operand(kv, LAYOUT), scores)


@gluon.jit
def _softmax_pv(
    scores,
    score_valid,
    valid_heads,
    scale_log2,
    max_value,
    partial_sum,
    acc0,
    acc1,
    acc2,
    acc3,
    kv0,
    kv1,
    kv2,
    kv3,
    MFMA_LAYOUT: gl.constexpr,
):
    """Fold a tile's scores into the base-2 online softmax and O += P.V per chunk.

    partial_sum [BLOCK_H, TILE_K] keeps each lane's share of the denominator,
    reduced once after the last tile, so a tile needs no cross-wave sum.

    Returns:
        A tuple (next_max, partial_sum, acc0, acc1, acc2, acc3) of the running
        row max in the scaled base-2 domain, the updated per-lane partial sum,
        and the four output accumulators, one per 128-dim chunk i of the V tile (the
        head dims of _chunk_rope), each rescaled by the change of the running
        max and then updated with this tile's P.V.
    """
    p_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=MFMA_LAYOUT, k_width=8
    )
    v_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=MFMA_LAYOUT, k_width=8
    )
    scores = gl.where(
        valid_heads[:, None] & score_valid[None, :],
        scores * scale_log2,
        -float("inf"),
    )
    next_max = gl.maximum(max_value, gl.max(scores, axis=1))
    safe_max = gl.where(next_max > -float("inf"), next_max, 0.0)
    alpha = gl.exp2(max_value - safe_max)
    probabilities = gl.exp2(scores - safe_max[:, None])
    partial_sum = partial_sum * alpha[:, None] + probabilities
    p_dot = gl.convert_layout(probabilities.to(gl.bfloat16), p_dot_layout)
    acc0 = gl.amd.cdna4.mfma(p_dot, kv0.load(v_dot_layout), acc0 * alpha[:, None])
    acc1 = gl.amd.cdna4.mfma(p_dot, kv1.load(v_dot_layout), acc1 * alpha[:, None])
    acc2 = gl.amd.cdna4.mfma(p_dot, kv2.load(v_dot_layout), acc2 * alpha[:, None])
    acc3 = gl.amd.cdna4.mfma(p_dot, kv3.load(v_dot_layout), acc3 * alpha[:, None])
    return next_max, partial_sum, acc0, acc1, acc2, acc3


@gluon.jit
def _chunk_rope(
    rope_row, CHUNK: gl.constexpr, ROPE_DIM: gl.constexpr, LAYOUT: gl.constexpr
):
    """Return the inverse cos/sin [64] of a chunk's column pairs.

    The pairs are those of chunk CHUNK's [BLOCK_H, 128] tile. In LAYOUT,
    column n is head dim 128 (n // 32) + 32 CHUNK + n % 32, and pair p is
    columns 2p, 2p + 1. Pairs below the RoPE tail get (1, 0); no
    load is masked.
    """
    even, odd = (
        gl.zeros([16, 128], gl.float32, layout=LAYOUT).reshape([16, 64, 2]).split()
    )
    pairs = gl.arange(0, 64, layout=gl.SliceLayout(0, even.type.layout))
    dims = 128 * (pairs // 16) + 32 * CHUNK + 2 * (pairs % 16)
    cosine, sine = _rope_tables(rope_row, dims, ROPE_DIM)
    rope = dims >= 512 - ROPE_DIM
    return gl.where(rope, cosine, 1.0), gl.where(rope, sine, 0.0)


@gluon.jit
def _rope_chunk(values, cosine, sine):
    """Apply inverse RoPE to an FP32 chunk using its cosine and sine tables.

    values is a chunk tile [BLOCK_H, 128]; cosine and sine come from
    _chunk_rope.
    """
    rows: gl.constexpr = values.shape[0]
    even, odd = values.reshape([rows, 64, 2]).split()
    cosine = cosine[None, :]
    sine = sine[None, :]
    rotated = gl.join(even * cosine - odd * sine, odd * cosine + even * sine)
    return rotated.reshape([rows, 128])


@gluon.jit
def _store_chunk(
    values,
    scale,
    CHUNK: gl.constexpr,
    base,
    row_offsets,
    mask,
    cosine,
    sine,
    ROPE_DIM: gl.constexpr,
    LAYOUT: gl.constexpr,
    scale_base=None,
    quant_heads=None,
    stride_h=None,
    QUANT_OUT: gl.constexpr = False,
):
    """Store a scaled chunk tile as BF16.

    The tile [BLOCK_H, 128] times scale [BLOCK_H] goes to base + row_offsets
    + head dim. base is the scalar base (output or split partials), row_offsets the
    [BLOCK_H, 1] element offsets of the heads and mask [BLOCK_H] the stored
    heads; a buffer store masks without a branch. RoPE rotates the chunk by
    its _chunk_rope tables (cosine, sine) if it holds rope dims.
    """
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, LAYOUT))
    dims = 128 * (cols // 32) + 32 * CHUNK + cols % 32
    values = (values * scale[:, None]).to(gl.bfloat16)
    if ROPE_DIM > 0:
        if 3 * 128 + 32 * CHUNK + 31 >= 512 - ROPE_DIM:
            values = _rope_chunk(values.to(gl.float32), cosine, sine)
            values = gl.convert_layout(values.to(gl.bfloat16), LAYOUT)
    offsets = row_offsets + dims[None, :]
    if QUANT_OUT:
        # Columns 32 s + r hold dims 128 s + 32 CHUNK + r: group 4 s + CHUNK.
        _store_fp8_groups(
            values,
            base,
            quant_heads,
            stride_h,
            mask,
            32 * CHUNK,
            128,
            scale_base,
            stride_h // 32,
            4,
        )
    else:
        gl.amd.cdna4.buffer_store(
            values, base, offsets, mask=gl.broadcast(mask[:, None], offsets)[0]
        )


@gluon.jit
def _store_fp8_groups(
    values,
    base,
    heads,
    stride_h,
    mask,
    dim0,
    SEG_STRIDE: gl.constexpr,
    scale_base,
    scale_stride_h,
    GROUPS: gl.constexpr,
):
    """Store a BF16 [heads, 32 GROUPS] tile as group-32 E4M3 codes and UE8M0
    exponents, rounded as ``quantize_fp8(granularity="token_group",
    group_size=32, scale_encoding="ue8m0")`` would.

    Column 32 s + r holds head dim SEG_STRIDE s + dim0 + r, so every 32
    columns are one group. Codes go to ``base + heads * stride_h + dim``,
    exponents to ``scale_base + heads * scale_stride_h + dim / 32``; ``mask``
    [heads] selects the stored heads. Offsets are formed in the quantizing
    layout, so only the values change layout.
    """
    rows: gl.constexpr = values.shape[0]
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // (4 * GROUPS), 4 * GROUPS], [4, 1], [1, 0]
    )
    groups = gl.reshape(
        gl.convert_layout(values, layout).to(gl.float32), [rows, GROUPS, 32]
    )
    amax = gl.maximum(gl.max(gl.abs(groups), 2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.convert_layout(
        gl.reshape(
            (groups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv),
            [rows, 32 * GROUPS],
        ),
        layout,
    )
    cols = gl.arange(0, 32 * GROUPS, layout=gl.SliceLayout(0, layout))
    offsets = (gl.convert_layout(heads, gl.SliceLayout(1, layout)) * stride_h).to(
        gl.int32
    )[:, None] + (SEG_STRIDE * (cols // 32) + dim0 + cols % 32)[None, :]
    code_mask = gl.convert_layout(mask, gl.SliceLayout(1, layout))[:, None]
    gl.amd.cdna4.buffer_store(
        codes, base, offsets, mask=gl.broadcast(code_mask, offsets)[0]
    )
    scale_layout: gl.constexpr = exponent.type.layout
    segments = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, scale_layout))
    scale_offsets = (
        gl.convert_layout(heads, gl.SliceLayout(1, scale_layout)) * scale_stride_h
    ).to(gl.int32)[:, None] + ((SEG_STRIDE // 32) * segments + dim0 // 32)[None, :]
    scale_mask = gl.convert_layout(mask, gl.SliceLayout(1, scale_layout))[:, None]
    gl.amd.cdna4.buffer_store(
        exponent.to(gl.uint8),
        scale_base,
        scale_offsets,
        mask=gl.broadcast(scale_mask, scale_offsets)[0],
    )


@gluon.jit
def _rope_tables(rope_row, dims, ROPE_DIM: gl.constexpr):
    """Inverse cos/sin of head dims [n] from the token's table row rope_row.

    Dims below the RoPE tail read pair 0, in bounds, so no load is masked;
    _inverse_rope keeps them unrotated.
    """
    start: gl.constexpr = 512 - ROPE_DIM
    pair = gl.where(dims >= start, (dims - start) // 2, 0)
    return gl.load(rope_row + pair), gl.load(rope_row + ROPE_DIM // 2 + pair)


@gluon.jit
def _inverse_rope(values, dims, rows, cosine, sine, dim_base, ROPE_DIM: gl.constexpr):
    """Rotate the interleaved RoPE tail of BF16 [rows, dims] output tiles.

    dims are absolute head dims; dim_base localizes the gather to the tile.
    Only the last ROPE_DIM of 512 rotate, by the _rope_tables of dims.
    """
    rope = dims >= 512 - ROPE_DIM
    value = values.to(gl.float32)
    partner = gl.gather(
        value, ((dims - dim_base) ^ 1)[None, :] + rows[:, None] * 0, axis=1
    )
    first = value * cosine[None, :]
    second = partner * sine[None, :]
    rotated = gl.where(((dims & 1) != 0)[None, :], first + second, first - second)
    return gl.where(rope[None, :], rotated, value).to(gl.bfloat16)


def _selected_attention_metadata(grid, kernel, args):
    # Capacity bound without reading device lengths: every selected slot is
    # valid and every head is computed. Split partials are BF16 [heads, 512].
    tokens = args["q"].shape[0]
    heads = args["num_heads"]
    splits = grid[1]
    swa_width = args["swa_width"]
    global_width = args["global_width"] if args["HAS_GLOBAL"] else 0
    return {
        "name": kernel.name,
        "flops16": 4 * tokens * heads * (swa_width + global_width) * _HEAD_DIM,
        "bytes": tokens
        * (
            swa_width * (_SWA_ROW_BYTES + 4)
            + global_width * (_GLOBAL_ROW_BYTES + 4)
            + heads * _HEAD_DIM * 2 * (1 + splits)
        ),
    }


def _selected_attention_reduce_metadata(grid, kernel, args):
    tokens, heads = grid[0], args["num_heads"]
    return {
        "name": kernel.name,
        "bytes": tokens * heads * _HEAD_DIM * 2 * (args["num_splits"] + 1),
    }


@gluon.jit(launch_metadata=_selected_attention_metadata)
def gluon_dsv41_selected_attention_gfx950(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    out,
    part_stats,
    part_acc,
    zero_row,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    swa_page_stride,
    swa_slot_stride: tl.int64,
    swa_width,
    global_page_stride,
    global_slot_stride: tl.int64,
    global_width,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    softmax_scale: tl.float32,
    swa_capacity,
    global_capacity,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    query_cos_sin,
    stride_query_rope: tl.int64,
    HAS_GLOBAL: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    QUERY_ROPE_DIM: gl.constexpr,
    out_scales,
    QUANT_OUT: gl.constexpr,
):
    # Program (t, s, b) covers query row t, the s-th contiguous share of its
    # selected tiles (SWA tiles first, then global tiles) and head block b.
    # Shares follow the slot widths, so the first slot loads need not wait for
    # the lengths. With one split it adds the sink and writes the output;
    # otherwise it writes partial softmax state for the reduce kernel.
    # Each wave owns 16 rows of a 64-row tile: a lane loads a quarter of its
    # row (128 SWA bytes, 64 global bytes), and per 128-dim chunk dequantizes
    # it, runs QK on it from registers and stores it to LDS, from which every
    # wave reads V for its head dims.
    mfma: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=8
    )
    k_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma, k_width=8
    )
    q_layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
    swa_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 32], [16, 4, 1], [4, 1, 1], [2, 0, 1]
    )
    global_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [16, 4, 1], [4, 1, 1], [2, 0, 1]
    )
    swa_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, swa_raw_layout))
    global_row_layout: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, global_raw_layout)
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    # A chunk row is 256 bytes; 16 bytes of padding per row put the 16 rows of a
    # store phase on distinct banks.
    kv_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[128, 8]], [TILE_K, 128], [1, 0]
    )
    # Q staging (in kv0's LDS before the first tile, so with its padding):
    # lane h + 16g of every wave reads head h's dims 128g + [0, 128).
    q_read_layout: gl.constexpr = gl.BlockedLayout([1, 128], [16, 4], [4, 1], [0, 1])
    q_smem_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[128, 8]], [BLOCK_H, HEAD_DIM], [1, 0]
    )

    token_idx = gl.program_id(axis=0)
    split_idx = gl.program_id(axis=1)
    num_splits = gl.num_programs(axis=1)
    head_block = gl.program_id(axis=2)
    head_base = head_block * (HEAD_GROUPS * BLOCK_H)
    single = num_splits == 1
    swa_len = gl.minimum(gl.maximum(gl.load(swa_lens + token_idx), 0), swa_width)
    swa_tiles = gl.cdiv(swa_width, TILE_K)
    swa_row = token_idx.to(tl.int64) * swa_slot_stride
    if HAS_GLOBAL:
        global_len = gl.minimum(
            gl.maximum(gl.load(global_lens + token_idx), 0), global_width
        )
        global_row = token_idx.to(tl.int64) * global_slot_stride
        total_tiles = swa_tiles + gl.cdiv(global_width, TILE_K)
    else:
        global_len = 0
        global_row = token_idx.to(tl.int64) * 0
        total_tiles = swa_tiles
    tile_begin = split_idx * total_tiles // num_splits
    tile_end = (split_idx + 1) * total_tiles // num_splits
    # This split's SWA tiles [swa_first, swa_stop) and global tiles
    # [global_first, global_stop); the loops end at the last tile with a row
    # below the length.
    swa_first = gl.minimum(tile_begin, swa_tiles)
    swa_stop = gl.minimum(gl.minimum(tile_end, swa_tiles), gl.cdiv(swa_len, TILE_K))
    global_first = gl.maximum(tile_begin, swa_tiles) - swa_tiles
    global_stop = gl.minimum(
        gl.maximum(tile_end, swa_tiles) - swa_tiles, gl.cdiv(global_len, TILE_K)
    )
    # Rows are valid below these limits: an empty segment and the tile after
    # the split's last read the zero row, not another split's rows.
    swa_limit = gl.minimum(swa_len, swa_stop * TILE_K)
    global_limit = gl.minimum(global_len, global_stop * TILE_K)

    # The tile's four 128-dim chunks [TILE_K, 128].
    kv0 = gl.allocate_shared_memory(gl.bfloat16, [TILE_K, 128], layout=kv_shared_layout)
    kv1 = gl.allocate_shared_memory(gl.bfloat16, [TILE_K, 128], layout=kv_shared_layout)
    kv2 = gl.allocate_shared_memory(gl.bfloat16, [TILE_K, 128], layout=kv_shared_layout)
    kv3 = gl.allocate_shared_memory(gl.bfloat16, [TILE_K, 128], layout=kv_shared_layout)

    swa_ids = gl.arange(0, TILE_K, layout=swa_row_layout)
    global_ids = gl.arange(0, TILE_K, layout=global_row_layout)
    score_ids = gl.arange(0, TILE_K, layout=score_row_layout)
    q_heads = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, q_layout))
    q_dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    # With ROPE_DIM > 0 the single-split epilogue applies the inverse RoPE.
    # With QUERY_ROPE_DIM > 0 the query's RoPE tail is rotated before the QK
    # products. Both read the token's row of their table.
    rope_row = rope_cos_sin
    query_row = query_cos_sin
    if ROPE_DIM > 0 or QUERY_ROPE_DIM > 0:
        position = gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
        if ROPE_DIM > 0:
            rope_row += position * stride_rope
        if QUERY_ROPE_DIM > 0:
            query_row += position * stride_query_rope
    # Partial rows are [token, split, head].
    part_row = (token_idx * num_splits + split_idx).to(tl.int64)
    log2e: gl.constexpr = 1.4426950408889634
    scale_log2 = softmax_scale * log2e

    for group in range(HEAD_GROUPS):
        heads = head_base + group * BLOCK_H + q_heads
        score_heads = (
            head_base + group * BLOCK_H + gl.arange(0, BLOCK_H, layout=head_layout)
        )
        valid_heads = score_heads < num_heads
        # One split starts from the sink (logit sink, weight 1); split
        # partials start empty and the reduce kernel adds the sink once.
        sink = gl.load(attn_sink + score_heads, mask=valid_heads, other=0.0).to(
            gl.float32
        )
        max_value = gl.where(single, sink * log2e, -float("inf"))
        partial_sum = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma)
        acc0 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma)
        acc1 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma)
        acc2 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma)
        acc3 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma)

        q_tile = gl.load(
            q
            + token_idx.to(tl.int64) * stride_q_t
            + heads[:, None].to(tl.int64) * stride_q_h
            + q_dims[None, :],
            mask=(heads < num_heads)[:, None],
            other=0.0,
        )
        if QUERY_ROPE_DIM > 0:
            # Issued with q, before the slot and row loads, so the rotation
            # before the Q staging waits for none of those.
            q_cos, q_sin = _query_rope_tables(q_tile, query_row, QUERY_ROPE_DIM)
        # Software pipeline: raw slots are fetched two tiles ahead and rows
        # one tile ahead of the tile being dequantized and attended. Both
        # segments' first tiles are issued before the SWA loop, SWA first, in
        # the order the tiles run. Loaded values
        # are checked only where they are used, so no wait covers loads
        # issued after them.
        s_ids = swa_first * TILE_K + swa_ids
        s_slot = _load_slots(swa_slots, swa_row, s_ids, swa_width)
        s_score = _load_slots(
            swa_slots, swa_row, swa_first * TILE_K + score_ids, swa_width
        )
        s_rows, s_scale_rows = _swa_rows(
            swa_cache,
            zero_row,
            s_slot,
            _slot_valid(s_slot, s_ids, swa_limit, swa_capacity),
            swa_page_stride,
        )
        sv0 = _load_swa_chunk(s_rows, 0, swa_raw_layout)
        sv1 = _load_swa_chunk(s_rows, 1, swa_raw_layout)
        sv2 = _load_swa_chunk(s_rows, 2, swa_raw_layout)
        sv3 = _load_swa_chunk(s_rows, 3, swa_raw_layout)
        s_scales = _load_swa_scales(s_scale_rows, swa_raw_layout)
        s_next = _load_slots(swa_slots, swa_row, s_ids + TILE_K, swa_width)
        s_next_score = _load_slots(
            swa_slots, swa_row, (swa_first + 1) * TILE_K + score_ids, swa_width
        )
        if HAS_GLOBAL:
            g_ids = global_first * TILE_K + global_ids
            g_slot = _load_slots(global_slots, global_row, g_ids, global_width)
            g_score = _load_slots(
                global_slots,
                global_row,
                global_first * TILE_K + score_ids,
                global_width,
            )
            g_rows, g_scale_rows = _global_rows(
                global_cache,
                zero_row,
                g_slot,
                _slot_valid(g_slot, g_ids, global_limit, global_capacity),
                global_page_stride,
            )
            gv0 = _load_global_chunk(g_rows, 0, global_raw_layout)
            gv1 = _load_global_chunk(g_rows, 1, global_raw_layout)
            gv2 = _load_global_chunk(g_rows, 2, global_raw_layout)
            gv3 = _load_global_chunk(g_rows, 3, global_raw_layout)
            g_low, g_high = _load_global_scales(g_scale_rows, global_raw_layout)
            g_next = _load_slots(global_slots, global_row, g_ids + TILE_K, global_width)
            g_next_score = _load_slots(
                global_slots,
                global_row,
                (global_first + 1) * TILE_K + score_ids,
                global_width,
            )
        if QUERY_ROPE_DIM > 0:
            q_tile = _rope_query(q_tile, q_cos, q_sin, QUERY_ROPE_DIM, q_layout)
        q0, q1, q2, q3 = _query_chunks(
            q_tile,
            kv0.reinterpret(gl.bfloat16, [BLOCK_H, HEAD_DIM], q_smem_layout),
            q_read_layout,
            q_dot_layout,
        )
        for tile in range(swa_first, swa_stop):
            s_after = _load_slots(
                swa_slots, swa_row, (tile + 2) * TILE_K + swa_ids, swa_width
            )
            s_after_score = _load_slots(
                swa_slots, swa_row, (tile + 2) * TILE_K + score_ids, swa_width
            )
            n_rows, n_scale_rows = _swa_rows(
                swa_cache,
                zero_row,
                s_next,
                _slot_valid(
                    s_next, (tile + 1) * TILE_K + swa_ids, swa_limit, swa_capacity
                ),
                swa_page_stride,
            )
            sc0 = _swa_scale(s_scales, 0)
            sc1 = _swa_scale(s_scales, 1)
            sc2 = _swa_scale(s_scales, 2)
            sc3 = _swa_scale(s_scales, 3)
            s_scales = _load_swa_scales(n_scale_rows, swa_raw_layout)
            # Each chunk of the next tile loads as soon as this tile's chunk
            # is dequantized: same registers, nearly a tile of lead time.
            scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma)
            kv = _dequant_swa_chunk(sv0, sc0)
            sv0 = _load_swa_chunk(n_rows, 0, swa_raw_layout)
            scores = _chunk_scores(kv, kv0, q0, scores, k_dot_layout)
            kv = _dequant_swa_chunk(sv1, sc1)
            sv1 = _load_swa_chunk(n_rows, 1, swa_raw_layout)
            scores = _chunk_scores(kv, kv1, q1, scores, k_dot_layout)
            kv = _dequant_swa_chunk(sv2, sc2)
            sv2 = _load_swa_chunk(n_rows, 2, swa_raw_layout)
            scores = _chunk_scores(kv, kv2, q2, scores, k_dot_layout)
            kv = _dequant_swa_chunk(sv3, sc3)
            sv3 = _load_swa_chunk(n_rows, 3, swa_raw_layout)
            scores = _chunk_scores(kv, kv3, q3, scores, k_dot_layout)
            score_valid = _slot_valid(
                s_score, tile * TILE_K + score_ids, swa_limit, swa_capacity
            )
            max_value, partial_sum, acc0, acc1, acc2, acc3 = _softmax_pv(
                scores,
                score_valid,
                valid_heads,
                scale_log2,
                max_value,
                partial_sum,
                acc0,
                acc1,
                acc2,
                acc3,
                kv0,
                kv1,
                kv2,
                kv3,
                mfma,
            )
            s_score, s_next_score = s_next_score, s_after_score
            s_next = s_after
        if HAS_GLOBAL:
            for tile in range(global_first, global_stop):
                g_after = _load_slots(
                    global_slots,
                    global_row,
                    (tile + 2) * TILE_K + global_ids,
                    global_width,
                )
                g_after_score = _load_slots(
                    global_slots,
                    global_row,
                    (tile + 2) * TILE_K + score_ids,
                    global_width,
                )
                n_rows, n_scale_rows = _global_rows(
                    global_cache,
                    zero_row,
                    g_next,
                    _slot_valid(
                        g_next,
                        (tile + 1) * TILE_K + global_ids,
                        global_limit,
                        global_capacity,
                    ),
                    global_page_stride,
                )
                gc0 = _global_scale(g_low, g_high, 0)
                gc1 = _global_scale(g_low, g_high, 1)
                gc2 = _global_scale(g_low, g_high, 2)
                gc3 = _global_scale(g_low, g_high, 3)
                g_low, g_high = _load_global_scales(n_scale_rows, global_raw_layout)
                scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma)
                kv = _dequant_global_chunk(gv0, gc0)
                gv0 = _load_global_chunk(n_rows, 0, global_raw_layout)
                scores = _chunk_scores(kv, kv0, q0, scores, k_dot_layout)
                kv = _dequant_global_chunk(gv1, gc1)
                gv1 = _load_global_chunk(n_rows, 1, global_raw_layout)
                scores = _chunk_scores(kv, kv1, q1, scores, k_dot_layout)
                kv = _dequant_global_chunk(gv2, gc2)
                gv2 = _load_global_chunk(n_rows, 2, global_raw_layout)
                scores = _chunk_scores(kv, kv2, q2, scores, k_dot_layout)
                kv = _dequant_global_chunk(gv3, gc3)
                gv3 = _load_global_chunk(n_rows, 3, global_raw_layout)
                scores = _chunk_scores(kv, kv3, q3, scores, k_dot_layout)
                score_valid = _slot_valid(
                    g_score, tile * TILE_K + score_ids, global_limit, global_capacity
                )
                max_value, partial_sum, acc0, acc1, acc2, acc3 = _softmax_pv(
                    scores,
                    score_valid,
                    valid_heads,
                    scale_log2,
                    max_value,
                    partial_sum,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    kv0,
                    kv1,
                    kv2,
                    kv3,
                    mfma,
                )
                g_score, g_next_score = g_next_score, g_after_score
                g_next = g_after

        if single:
            # The RoPE tail is at most 64 dims, in chunks 2 and 3. Their tables
            # load first, so the chunk 0 and 1 stores cover the latency.
            rope_cos2 = sink
            rope_sin2 = sink
            rope_cos3 = sink
            rope_sin3 = sink
            if ROPE_DIM > 0:
                rope_cos2, rope_sin2 = _chunk_rope(rope_row, 2, ROPE_DIM, mfma)
                rope_cos3, rope_sin3 = _chunk_rope(rope_row, 3, ROPE_DIM, mfma)
            denominator = gl.sum(partial_sum, axis=1)
            denominator += gl.exp2(sink * log2e - max_value)
            scale = gl.where(denominator > 0.0, 1.0 / denominator, 0.0)
            base = out + token_idx.to(tl.int64) * stride_o_t
            row_offsets = (score_heads * stride_o_h).to(gl.int32)[:, None]
            # With QUANT_OUT, out holds E4M3 codes and out_scales each row's
            # HEAD_DIM / 32 exponents a head.
            scale_base = out_scales + token_idx.to(tl.int64) * (stride_o_t // 32)
            _store_chunk(
                acc0,
                scale,
                0,
                base,
                row_offsets,
                valid_heads,
                None,
                None,
                ROPE_DIM,
                mfma,
                scale_base,
                score_heads,
                stride_o_h,
                QUANT_OUT,
            )
            _store_chunk(
                acc1,
                scale,
                1,
                base,
                row_offsets,
                valid_heads,
                None,
                None,
                ROPE_DIM,
                mfma,
                scale_base,
                score_heads,
                stride_o_h,
                QUANT_OUT,
            )
            _store_chunk(
                acc2,
                scale,
                2,
                base,
                row_offsets,
                valid_heads,
                rope_cos2,
                rope_sin2,
                ROPE_DIM,
                mfma,
                scale_base,
                score_heads,
                stride_o_h,
                QUANT_OUT,
            )
            _store_chunk(
                acc3,
                scale,
                3,
                base,
                row_offsets,
                valid_heads,
                rope_cos3,
                rope_sin3,
                ROPE_DIM,
                mfma,
                scale_base,
                score_heads,
                stride_o_h,
                QUANT_OUT,
            )
        else:
            denominator = gl.sum(partial_sum, axis=1)
            # Partial maxima are stored in base-2 units.
            part_base = part_row * num_heads
            stats = part_stats + part_base * 2
            gl.amd.cdna4.buffer_store(
                max_value, stats, score_heads * 2, mask=valid_heads
            )
            gl.amd.cdna4.buffer_store(
                denominator, stats, score_heads * 2 + 1, mask=valid_heads
            )
            one = gl.full([BLOCK_H], 1.0, dtype=gl.float32, layout=head_layout)
            part_out = part_acc + part_base * HEAD_DIM
            part_offsets = score_heads[:, None] * HEAD_DIM
            _store_chunk(
                acc0, one, 0, part_out, part_offsets, valid_heads, None, None, 0, mfma
            )
            _store_chunk(
                acc1, one, 1, part_out, part_offsets, valid_heads, None, None, 0, mfma
            )
            _store_chunk(
                acc2, one, 2, part_out, part_offsets, valid_heads, None, None, 0, mfma
            )
            _store_chunk(
                acc3, one, 3, part_out, part_offsets, valid_heads, None, None, 0, mfma
            )


@gluon.jit
def _merge_splits(
    part_stats,
    part_acc,
    token_idx,
    num_splits,
    heads,
    num_heads,
    sink_log2,
    dim_base,
    HEAD_DIM: gl.constexpr,
    DIM_BLOCK: gl.constexpr,
    WIDTH: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """(total weight, weighted sum [BLOCK_H, DIM_BLOCK]) of up to WIDTH splits.

    Maxima and the sink are in base-2 units. Splits past num_splits re-read
    the last split with zero weight, so no load is masked (a masked load is a
    branch per split).
    """
    stat_layout: gl.constexpr = gl.SliceLayout(2, LAYOUT)
    splits = gl.arange(0, WIDTH, layout=gl.SliceLayout(1, stat_layout))
    rows = token_idx * num_splits + gl.minimum(splits, num_splits - 1)
    stats = part_stats + (rows[:, None].to(tl.int64) * num_heads + heads[None, :]) * 2
    split_max = gl.load(stats)
    split_sum = gl.load(stats + 1)
    split_dims = dim_base + gl.arange(
        0, DIM_BLOCK, layout=gl.SliceLayout(0, gl.SliceLayout(1, LAYOUT))
    )
    values = gl.load(
        part_acc
        + (rows[:, None, None].to(tl.int64) * num_heads + heads[None, :, None])
        * HEAD_DIM
        + split_dims[None, None, :]
    ).to(gl.float32)
    split_max = gl.where((splits < num_splits)[:, None], split_max, -float("inf"))
    frame = gl.maximum(gl.max(split_max, axis=0), sink_log2)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    weight = gl.exp2(split_max - frame[None, :])
    total = gl.exp2(sink_log2 - frame) + gl.sum(split_sum * weight, axis=0)
    merged = gl.sum(values * weight[:, :, None], axis=0)
    return total, merged


@gluon.jit(launch_metadata=_selected_attention_reduce_metadata)
def gluon_dsv41_selected_attention_reduce_gfx950(
    part_stats,
    part_acc,
    attn_sink,
    out,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    num_heads,
    num_splits,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    BLOCK_H: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    DIM_BLOCK: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    out_scales,
    QUANT_OUT: gl.constexpr,
):
    """Merge one token's split partials for 16 heads and ``DIM_BLOCK`` dims,
    adding the sink once.

    All splits merge in one pass, so their loads are in flight together; the
    pass is the narrowest of MAX_SPLITS, MAX_SPLITS / 2, MAX_SPLITS / 4 and
    MAX_SPLITS / 8 splits that holds them, picked at run time (no per-batch
    constexpr).
    """
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 64 // (DIM_BLOCK // 4), DIM_BLOCK // 4], [1, 4, 1], [2, 1, 0]
    )
    stat_layout: gl.constexpr = gl.SliceLayout(2, layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, layout)
    token_idx = gl.program_id(axis=0)
    group_idx = gl.program_id(axis=1)
    dim_base = gl.program_id(axis=2) * DIM_BLOCK
    # Heads past num_heads read the last head; only the store is masked.
    heads = gl.minimum(
        group_idx * BLOCK_H
        + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(0, stat_layout)),
        num_heads - 1,
    )
    log2e: gl.constexpr = 1.4426950408889634
    sink_log2 = gl.load(attn_sink + heads).to(gl.float32) * log2e
    out_heads = group_idx * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, out_layout)
    )
    dims = dim_base + gl.arange(0, DIM_BLOCK, layout=gl.SliceLayout(0, out_layout))
    if ROPE_DIM > 0:
        # Issued before the partial loads, so the merge covers their latency.
        cosine, sine = _rope_tables(
            rope_cos_sin
            + gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
            * stride_rope,
            dims,
            ROPE_DIM,
        )
    if num_splits > MAX_SPLITS // 2:
        total, merged = _merge_splits(
            part_stats,
            part_acc,
            token_idx,
            num_splits,
            heads,
            num_heads,
            sink_log2,
            dim_base,
            HEAD_DIM,
            DIM_BLOCK,
            MAX_SPLITS,
            layout,
        )
    elif num_splits > MAX_SPLITS // 4:
        total, merged = _merge_splits(
            part_stats,
            part_acc,
            token_idx,
            num_splits,
            heads,
            num_heads,
            sink_log2,
            dim_base,
            HEAD_DIM,
            DIM_BLOCK,
            MAX_SPLITS // 2,
            layout,
        )
    elif num_splits > MAX_SPLITS // 8:
        total, merged = _merge_splits(
            part_stats,
            part_acc,
            token_idx,
            num_splits,
            heads,
            num_heads,
            sink_log2,
            dim_base,
            HEAD_DIM,
            DIM_BLOCK,
            MAX_SPLITS // 4,
            layout,
        )
    else:
        total, merged = _merge_splits(
            part_stats,
            part_acc,
            token_idx,
            num_splits,
            heads,
            num_heads,
            sink_log2,
            dim_base,
            HEAD_DIM,
            DIM_BLOCK,
            MAX_SPLITS // 8,
            layout,
        )
    scale = gl.convert_layout(
        gl.where(total > 0.0, 1.0 / total, 0.0), gl.SliceLayout(1, out_layout)
    )
    result = (merged * scale[:, None]).to(gl.bfloat16)
    if ROPE_DIM > 0:
        if dim_base + DIM_BLOCK > HEAD_DIM - ROPE_DIM:
            result = _inverse_rope(
                result, dims, out_heads, cosine, sine, dim_base, ROPE_DIM
            )
    if QUANT_OUT:
        # out holds E4M3 codes and out_scales each row's HEAD_DIM / 32
        # exponents a head.
        _store_fp8_groups(
            result,
            out + token_idx.to(tl.int64) * stride_o_t,
            out_heads,
            stride_o_h,
            out_heads < num_heads,
            dim_base,
            32,
            out_scales + token_idx.to(tl.int64) * (stride_o_t // 32),
            stride_o_h // 32,
            DIM_BLOCK // 32,
        )
    else:
        gl.store(
            out
            + token_idx.to(tl.int64) * stride_o_t
            + out_heads[:, None].to(tl.int64) * stride_o_h
            + dims[None, :],
            result,
            mask=(out_heads < num_heads)[:, None],
        )


def _output(out, shape, dtype, device):
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if (
        out.shape != shape
        or out.dtype != dtype
        or out.device != device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must have the specified shape, dtype, device and be contiguous"
        )
    return out


def _cache(cache, row_bytes, name):
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[1:] != (64, row_bytes)
    ):
        raise ValueError(f"{name} cache must be uint8 [pages, 64, {row_bytes}]")
    # Native reads need contiguous page bytes and 16-byte aligned pages less
    # than 2 GiB apart.
    if (
        cache.stride(2) != 1
        or cache.stride(1) != row_bytes
        or cache.stride(0) % 16 != 0
        or not 0 <= cache.stride(0) < 2**31
        or cache.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"{name} cache pages must be contiguous, 16-byte aligned and < 2 GiB apart"
        )


def _integers(x, shape, name):
    if x.shape != shape or x.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32/int64 with shape {shape}")


def launch_gluon_dsv41_selected_attention_gfx950(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    softmax_scale,
    out,
    query_chunk_size,
    schedule,
    prefill_kv,
    prefill_indices,
    rope_positions=None,
    rope_cos_sin=None,
    query_cos_sin=None,
    out_scales=None,
):
    """Fused SWA+global selected attention over V4.1 page-planar caches.

    With ``rope_positions`` [tokens] and an FP32 ``rope_cos_sin`` table
    [positions, rope_dim] (inverse signs), the output tail is also rotated, as
    ``rope_inplace`` would do afterwards. With ``rope_positions`` and an FP32
    ``query_cos_sin`` table [positions, rope_dim], q's tail is not yet rotated:
    the kernel rotates it, as ``rope_pad_query`` would do before, and leaves q
    unchanged. Paged decode inputs only.

    With ``out_scales`` (uint8 [tokens, heads * 16]), ``out`` (E4M3, q's
    shape, contiguous) receives the group-32 E4M3 codes of the BF16 output and
    ``out_scales`` their UE8M0 exponents, as ``quantize_fp8`` would round
    them. Paged decode inputs only.
    """
    attn_sink = attn_sink[: q.shape[1]]
    quant_out = out_scales is not None
    if quant_out and (
        prefill_kv is not None
        or out is None
        or out.shape != q.shape
        or out.dtype != torch.float8_e4m3fn
        or not out.is_contiguous()
        or out.device != q.device
        or out_scales.shape != (q.shape[0], q.shape[1] * (_HEAD_DIM // 32))
        or out_scales.dtype != torch.uint8
        or not out_scales.is_contiguous()
        or out_scales.device != q.device
    ):
        raise ValueError(
            "FP8 output needs paged inputs, contiguous E4M3 out of q's shape "
            "and uint8 [tokens, heads * 16] out_scales"
        )
    if prefill_kv is not None:
        if prefill_indices is None:
            raise ValueError("prefill_kv requires prefill_indices")
        if rope_cos_sin is not None or query_cos_sin is not None:
            raise ValueError("in-kernel RoPE needs paged decode inputs")
        from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

        out = _output(out, q.shape, q.dtype, q.device)
        lengths = torch.full(
            (q.shape[0],),
            prefill_indices.shape[-1],
            dtype=torch.int32,
            device=q.device,
        )
        width = prefill_indices.shape[-1]
        if (
            prefill_kv.dtype == torch.bfloat16
            and q.shape[1] in (64, 128)
            and width > 128
            and width % 32 != 0
        ):
            # The dense-workspace kernel needs whole 32-row tiles, so this width
            # (the DSpark window plus its block, 133) would take the portable
            # Triton kernel, one program per head. Pad to whole 64-row tiles
            # past the lengths and mask the selection's -1 rows instead. An
            # E4M3 workspace takes its FP8 kernel at any width.
            padded = triton.cdiv(width, 64) * 64
            return dense_prefill_sparse.gluon_dsv41_dense_prefill_sparse_gfx950(
                q=q.contiguous(),
                kv=prefill_kv,
                indices=F.pad(prefill_indices, (0, padded - width), value=-1),
                lens=lengths,
                attn_sink=attn_sink.contiguous(),
                softmax_scale=softmax_scale,
                out=out,
            )
        dense_prefill(
            q=q.contiguous(),
            kv=prefill_kv,
            indices=prefill_indices,
            lens=lengths,
            attn_sink=attn_sink.contiguous(),
            softmax_scale=softmax_scale,
            out=out,
            lse=None,
            override=None,
            solution=None,
        )
        return out
    if prefill_indices is not None:
        raise ValueError("prefill_indices requires prefill_kv")
    rope = rope_cos_sin is not None
    query_rope = query_cos_sin is not None
    for name, table in (
        ("rope_cos_sin", rope_cos_sin),
        ("query_cos_sin", query_cos_sin),
    ):
        if table is not None and (
            table.ndim != 2
            or table.dtype != torch.float32
            or table.stride(1) != 1
            or table.shape[1] not in (2, 4, 8, 16, 32, 64)
        ):
            raise ValueError(f"{name} must be FP32 [positions, rope_dim]")
    if rope or query_rope:
        _integers(rope_positions, (q.shape[0],), "rope_positions")
    elif rope_positions is not None:
        raise ValueError("rope_positions requires a RoPE table")
    if q.ndim != 3 or q.shape[-1] != 512 or q.dtype != torch.bfloat16 or q.shape[1] < 1:
        raise ValueError("q must be BF16 [tokens, heads, 512]")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    extras = (
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        out,
    )
    if not q.is_cuda or any(t.device != q.device for t in extras if t is not None):
        raise ValueError("all tensors must share a CUDA/ROCm device")
    if attn_sink.shape != (q.shape[1],) or attn_sink.dtype != torch.float32:
        raise ValueError("attn_sink must be FP32 [heads]")
    _cache(swa_cache, _SWA_ROW_BYTES, "swa")
    if swa_slots.ndim != 2 or swa_slots.shape[0] != q.shape[0]:
        raise ValueError("slots must have one row per query")
    _integers(swa_slots, swa_slots.shape, "slots")
    _integers(swa_lens, (q.shape[0],), "lens")
    has_global = global_cache is not None
    if not has_global:
        if global_slots is not None or global_lens is not None:
            raise ValueError(
                "absent global cache requires None global slots and lengths"
            )
    else:
        if global_slots is None or global_lens is None:
            raise ValueError("global cache requires global slots and lengths")
        _cache(global_cache, _GLOBAL_ROW_BYTES, "global")
        if global_slots.ndim != 2 or global_slots.shape[0] != q.shape[0]:
            raise ValueError("slots must have one row per query")
        _integers(global_slots, global_slots.shape, "slots")
        _integers(global_lens, (q.shape[0],), "lens")
    if not quant_out:
        out = _output(out, q.shape, q.dtype, q.device)
    width = swa_slots.shape[1] + (global_slots.shape[1] if has_global else 0)
    if q.shape[0] == 0 or width == 0:
        if quant_out:
            out_scales.zero_()
        return out.zero_()

    scale = float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")

    q = q.contiguous()
    sink = attn_sink.contiguous()
    swa_slots_i = swa_slots.to(torch.int32).contiguous()
    swa_lens_i = swa_lens.to(torch.int32).contiguous()
    if has_global:
        global_slots_i = global_slots.to(torch.int32).contiguous()
        global_lens_i = global_lens.to(torch.int32).contiguous()
        global_cache_u8 = global_cache
        global_width = global_slots_i.shape[1]
        global_capacity = global_cache.shape[0] * _PAGE_ROWS
        global_page_stride = global_cache.stride(0)
        global_slot_stride = global_slots_i.stride(0)
    else:
        global_slots_i = swa_slots_i
        global_lens_i = swa_lens_i
        global_cache_u8 = swa_cache
        global_width = 0
        global_capacity = 0
        global_page_stride = 0
        global_slot_stride = 0

    head_groups = min(_HEAD_GROUPS_PER_CTA, triton.cdiv(q.shape[1], _BLOCK_H))
    head_blocks = triton.cdiv(q.shape[1], head_groups * _BLOCK_H)
    tokens = q.shape[0]
    # Split each row's selected tiles over workgroups so small batches still
    # fill the GPU. The split count depends only on shapes, never on lengths.
    max_tiles = triton.cdiv(swa_slots_i.shape[1], _TILE_K) + triton.cdiv(
        global_width, _TILE_K
    )
    splits = max(
        1,
        min(
            _MAX_SPLITS,
            max_tiles,
            _TARGET_CTAS // (tokens * head_blocks),
        ),
    )
    if splits > 1:
        heads = q.shape[1]
        part_stats = torch.empty(
            (tokens, splits, heads, 2), dtype=torch.float32, device=q.device
        )
        part_acc = torch.empty(
            (tokens, splits, heads, _HEAD_DIM), dtype=torch.bfloat16, device=q.device
        )
    else:
        part_stats = sink
        # Unused with one split; a BF16 placeholder even when out holds codes.
        part_acc = q if quant_out else out
    # Invalid selected rows read these zeros instead of their slot.
    zero_row = _scratch.device_constant(
        ("dsv41_zero_row",),
        q.device,
        lambda: torch.zeros(1024, dtype=torch.uint8, device=q.device),
    )
    gluon_dsv41_selected_attention_gfx950[(tokens, splits, head_blocks)](
        q,
        swa_cache,
        swa_slots_i,
        swa_lens_i,
        global_cache_u8,
        global_slots_i,
        global_lens_i,
        sink,
        out,
        part_stats,
        part_acc,
        zero_row,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_slots_i.stride(0),
        swa_slots_i.shape[1],
        global_page_stride,
        global_slot_stride,
        global_width,
        out.stride(0),
        out.stride(1),
        scale,
        swa_cache.shape[0] * _PAGE_ROWS,
        global_capacity,
        q.shape[1],
        rope_positions if rope or query_rope else swa_lens_i,
        rope_cos_sin if rope else sink,
        rope_cos_sin.stride(0) if rope else 0,
        query_cos_sin if query_rope else sink,
        query_cos_sin.stride(0) if query_rope else 0,
        HAS_GLOBAL=has_global,
        HEAD_GROUPS=head_groups,
        BLOCK_H=_BLOCK_H,
        TILE_K=_TILE_K,
        HEAD_DIM=_HEAD_DIM,
        ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
        QUERY_ROPE_DIM=query_cos_sin.shape[1] if query_rope else 0,
        out_scales=out_scales if quant_out else sink,
        QUANT_OUT=quant_out,
        num_warps=4,
        num_stages=1,
    )
    if splits > 1:
        gluon_dsv41_selected_attention_reduce_gfx950[
            (tokens, triton.cdiv(q.shape[1], _BLOCK_H), _HEAD_DIM // _REDUCE_DIM_BLOCK)
        ](
            part_stats,
            part_acc,
            sink,
            out,
            out.stride(0),
            out.stride(1),
            q.shape[1],
            splits,
            rope_positions if rope else swa_lens_i,
            rope_cos_sin if rope else sink,
            rope_cos_sin.stride(0) if rope else 0,
            BLOCK_H=_BLOCK_H,
            MAX_SPLITS=_MAX_SPLITS,
            HEAD_DIM=_HEAD_DIM,
            DIM_BLOCK=_REDUCE_DIM_BLOCK,
            ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
            out_scales=out_scales if quant_out else sink,
            QUANT_OUT=quant_out,
            num_warps=4,
        )
    return out
