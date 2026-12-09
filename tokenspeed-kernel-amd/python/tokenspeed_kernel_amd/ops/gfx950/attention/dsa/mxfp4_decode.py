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

"""Sparse MLA decode over MXFP4 latent cache rows on GFX950.

Each 128-key tile runs the MXFP4 prefill kernel's products
(``_mxfp4_sparse_prefill_kernel``): the latent ``q . k`` on the block-scaled
``v_mfma_scale_f32_16x16x128_f8f6f4`` (MXFP8 query x the cache's E2M1 codes
and UE8M0 exponents, straight from the cache bytes), the RoPE ``q . k`` on a
BF16 MFMA, an online softmax, and ``p . v`` on the same block-scaled MFMA
(the probabilities as an E4M3 head and residual against the cache's codes),
so no value is upcast through registers and LDS. Around it, for a few query
rows:

- one launch for the attention: each CTA quantizes its 16 heads' query to
  MXFP8 in registers (the Triton kernel's in-kernel quantization), so no
  separate query kernel runs ahead of it -- or reads the packed MXFP8 query
  the MLA prologue already quantized (``quantize_store_mla_latent_mxfp4``
  with ``query_mxfp8``), so the key splits do not each quantize it again;
- one LDS stage: a second (100 KB of LDS) measured slower at every split
  count, as it leaves one CTA a CU;
- the top-k range is split across CTAs so a batch of a few rows fills the
  GPU, then the FP8 kernel's split-KV reduce merges the splits.

This is the arithmetic of ``mxfp4_sparse_mla_attention`` with
``qk_format="mxfp8"``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
    _GFX950_COMPUTE_UNITS,
    _GFX950_XCDS,
    _dsa_dense_mfma_reduce_kernel,
    _dsa_dense_mfma_reduce_project_kernel,
    _dsa_online_softmax,
    _load_selected,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_prefill import (
    _row_offset,
)

__all__ = [
    "gluon_mxfp4_sparse_mla_decode_projected_value_supported_gfx950",
    "launch_gluon_mxfp4_sparse_mla_decode_gfx950",
    "launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950",
    "mxfp4_sparse_mla_decode_num_kv_splits",
]

_KV_LORA_RANK = 512
_ROPE_DIM = 64
_CODE_BYTES = _KV_LORA_RANK // 2
_GROUPS = _KV_LORA_RANK // 32
_ROW_BYTES = _CODE_BYTES + _GROUPS + 2 * _ROPE_DIM
_BLOCK_H = 16
_TILE_K = 128
_MAX_SPLITS = 64
# A packed MXFP8 decode query row: 512 E4M3 codes, 16 UE8M0 exponents, then
# the 64 BF16 RoPE channels (``mla_mxfp8_query_bytes``).
_Q_PACKED_BYTES = _KV_LORA_RANK + _GROUPS + 2 * _ROPE_DIM


@gluon.jit
def _tile_slots(
    topk_indices,
    idx_row,
    tile,
    TOPK: gl.constexpr,
    TILE_K: gl.constexpr,
    blk_scales: gl.constexpr,
):
    """``tile``'s selected slots (one load; ``_issue_tile`` masks them)."""
    LAST_TILE: gl.constexpr = (TOPK + TILE_K - 1) // TILE_K - 1
    local_s = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_scales))
    return _load_selected(
        topk_indices, idx_row, gl.minimum(tile, LAST_TILE) * TILE_K + local_s, TOPK
    )


@gluon.jit
def _issue_tile(
    idx,
    tile,
    tile_end,
    valid_len,
    kv,
    kv_rope,
    page_size,
    page_stride,
    dst_codes,
    dst_scales,
    dst_krope,
    TOPK: gl.constexpr,
    TILE_K: gl.constexpr,
    ROW_BYTES: gl.constexpr,
    blk_codes: gl.constexpr,
    blk_scales: gl.constexpr,
    blk_krope: gl.constexpr,
):
    """Start the async copies of ``tile``'s selected rows into LDS:
    E2M1 codes (group-major), UE8M0 exponents and the BF16 RoPE key. Keys
    past the split's end, past ``valid_len`` or at -1 slots copy in as zero
    bytes. Returns the keys' row offsets, -1 where masked, which the tile's
    softmax mask reuses."""
    D_V: gl.constexpr = 512
    D_ROPE: gl.constexpr = 64
    CODE_BYTES: gl.constexpr = D_V // 2
    GROUPS: gl.constexpr = D_V // 32
    ROPE_START: gl.constexpr = (CODE_BYTES + GROUPS) // 2
    live = tile < tile_end
    local_s = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_scales))
    valid = live & ((tile * TILE_K + local_s) < valid_len) & (idx >= 0)
    row = gl.where(
        valid,
        _row_offset(gl.where(valid, idx, 0), page_size, page_stride, ROW_BYTES),
        -1,
    )
    row_c = gl.convert_layout(row, gl.SliceLayout(0, gl.SliceLayout(2, blk_codes)))
    row_r = gl.convert_layout(row, gl.SliceLayout(0, blk_krope))
    valid_s = row >= 0
    valid_c = row_c >= 0
    valid_r = row_r >= 0
    row_s = gl.multiple_of(gl.maximum(row, 0), [16])
    row_c = gl.multiple_of(gl.maximum(row_c, 0), [16])
    # The BF16 view's element offset; page strides are even.
    row_r = gl.multiple_of(gl.maximum(row_r, 0), [16]) // 2
    offs_g_c = gl.arange(
        0, GROUPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, blk_codes))
    )
    offs_b_c = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, blk_codes)))
    offs_codes = offs_g_c[:, None, None] * 16 + offs_b_c[None, None, :]
    offs_g = gl.arange(0, GROUPS, layout=gl.SliceLayout(1, blk_scales))
    offs_r = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=dst_codes,
        ptr=kv,
        offsets=row_c[None, :, None] + offs_codes,
        mask=valid_c[None, :, None],
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=dst_scales,
        ptr=kv,
        offsets=row_s[None, :] + (CODE_BYTES + offs_g[:, None]),
        mask=valid_s[None, :],
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=dst_krope,
        ptr=kv_rope,
        offsets=row_r[None, :] + (ROPE_START + offs_r[:, None]),
        mask=valid_r[None, :],
    )
    gl.amd.cdna4.async_copy.commit_group()
    return row


@gluon.jit
def _attend_tile(
    q_lat,
    q_exp,
    q_rope_dot,
    codes,
    scales,
    krope,
    valid_mma,
    mask_h_mma,
    m_i,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    scale,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    mfma_qk: gl.constexpr,
    mfma_rope: gl.constexpr,
    mfma_pv: gl.constexpr,
):
    """One staged tile: the scores, the online softmax and ``p . v`` on the
    block-scaled MFMA, as ``_mxfp4_sparse_prefill_kernel`` runs them."""
    D_V: gl.constexpr = 512
    CODE_BYTES: gl.constexpr = D_V // 2
    GROUPS: gl.constexpr = D_V // 32
    KB: gl.constexpr = TILE_K // 32
    PASS_G: gl.constexpr = 4
    dot_codes_b: gl.constexpr = gl.DotOperandLayout(1, mfma_qk, 16)
    k_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_codes_b, [TILE_K, GROUPS]
    )
    dot_krope_b: gl.constexpr = gl.DotOperandLayout(1, mfma_rope, 8)
    dot_p_a: gl.constexpr = gl.DotOperandLayout(0, mfma_pv, 16)
    dot_v_b: gl.constexpr = gl.DotOperandLayout(1, mfma_pv, 16)
    p_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_p_a, [PASS_G, BLOCK_H, KB]
    )
    acc_h_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, mfma_pv))
    blk_exp: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [4, 1], [1, 0])

    scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma_qk)
    scores = gl.amd.cdna4.mfma_scaled(
        q_lat,
        q_exp,
        "e4m3",
        codes.permute([0, 2, 1]).reshape([CODE_BYTES, TILE_K]).load(dot_codes_b),
        scales.permute([1, 0]).load(k_scale_layout),
        "e2m1",
        scores,
    )
    rope_scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma_rope)
    rope_scores = gl.amd.cdna4.mfma(q_rope_dot, krope.load(dot_krope_b), rope_scores)
    scores += gl.convert_layout(rope_scores, mfma_qk, assert_trivial=True)
    probs, alpha, m_i, l_i = _dsa_online_softmax(
        scores, valid_mma, mask_h_mma, m_i, l_i, scale
    )

    # P * 256 as an E4M3 head and its residual times 16; folding a power of
    # two into either keeps it exact in E4M3. emax is the 32-key block's
    # largest exponent, floored at 12 so the residual's MX exponent
    # (emax - 12) stays non-negative.
    p256 = probs.to(gl.float16) * 256.0
    p_hi = p256.to(gl.float8e4nv).to(gl.float16)
    hi_dot = gl.convert_layout(p_hi, gl.SliceLayout(0, dot_p_a))[None, :, :]
    lo_dot = gl.convert_layout((p256 - p_hi) * 16.0, gl.SliceLayout(0, dot_p_a))[
        None, :, :
    ]
    alpha_acc = gl.convert_layout(alpha, acc_h_layout)[None, :, None]
    for pidx in gl.static_range(4):
        exps = gl.reshape(
            scales.slice(pidx * PASS_G, PASS_G, 0).load(blk_exp).to(gl.int32),
            [PASS_G, KB, 32],
        )
        emax = gl.maximum(gl.max(exps, axis=2), 12)
        fold = gl.reshape(
            gl.exp2((exps - emax[:, :, None]).to(gl.float32)), [PASS_G, TILE_K]
        ).to(gl.float16)
        fold_dot = gl.convert_layout(fold, gl.SliceLayout(1, dot_p_a))[:, None, :]
        probs_hi = (fold_dot * hi_dot).to(gl.float8e4nv)
        probs_lo = (fold_dot * lo_dot).to(gl.float8e4nv)
        # MX exponent emax restores the fold and the 8 undoes the 256; the
        # residual's is another 4 down.
        exp_hi = gl.convert_layout(
            (emax - 8).to(gl.uint8), gl.SliceLayout(1, p_scale_layout)
        )[:, None, :] + gl.zeros([PASS_G, BLOCK_H, KB], gl.uint8, layout=p_scale_layout)
        exp_lo = exp_hi - 4
        values = gl.amd.cdna4.load_shared_fp4_repacked(
            codes.slice(pidx * PASS_G, PASS_G, 0), dot_v_b
        )
        if pidx == 0:
            acc0 = gl.amd.cdna4.mfma_scaled(
                probs_hi, exp_hi, "e4m3", values, None, "e2m1", acc0 * alpha_acc
            )
            acc0 = gl.amd.cdna4.mfma_scaled(
                probs_lo, exp_lo, "e4m3", values, None, "e2m1", acc0
            )
        elif pidx == 1:
            acc1 = gl.amd.cdna4.mfma_scaled(
                probs_hi, exp_hi, "e4m3", values, None, "e2m1", acc1 * alpha_acc
            )
            acc1 = gl.amd.cdna4.mfma_scaled(
                probs_lo, exp_lo, "e4m3", values, None, "e2m1", acc1
            )
        elif pidx == 2:
            acc2 = gl.amd.cdna4.mfma_scaled(
                probs_hi, exp_hi, "e4m3", values, None, "e2m1", acc2 * alpha_acc
            )
            acc2 = gl.amd.cdna4.mfma_scaled(
                probs_lo, exp_lo, "e4m3", values, None, "e2m1", acc2
            )
        else:
            acc3 = gl.amd.cdna4.mfma_scaled(
                probs_hi, exp_hi, "e4m3", values, None, "e2m1", acc3 * alpha_acc
            )
            acc3 = gl.amd.cdna4.mfma_scaled(
                probs_lo, exp_lo, "e4m3", values, None, "e2m1", acc3
            )
    return m_i, l_i, acc0, acc1, acc2, acc3


@gluon.jit(
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
    )
)
def _mxfp4_sparse_decode_kernel(
    q,  # bf16 [tokens, heads, 576], or uint8 packed MXFP8 rows (Q_PACKED)
    q_bf16,  # bf16 view of q (its RoPE channels)
    kv,  # uint8 rows
    kv_rope,  # bf16 view of the same bytes
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_qr_t: tl.int64,
    stride_qr_h: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_o_s: tl.int64,
    stride_lse_t: tl.int64,
    stride_lse_h: tl.int64,
    stride_lse_s: tl.int64,
    stride_topk_t: tl.int64,
    page_size: gl.constexpr,
    page_stride: tl.int64,
    scale: tl.float32,
    num_heads: tl.int32,
    num_kv_splits: tl.int32,
    TOPK: gl.constexpr,
    ROW_BYTES: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    SPLIT_KV: gl.constexpr,
    STORE_LSE: gl.constexpr,
    Q_PACKED: gl.constexpr,
):
    D_V: gl.constexpr = 512
    D_ROPE: gl.constexpr = 64
    GROUPS: gl.constexpr = D_V // 32
    PASS_G: gl.constexpr = 4

    # Scores: block-scaled 16x16x128 for the latent, BF16 16x16x32 for RoPE;
    # both accumulate in the same 16x16 register tile.
    mfma_qk: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, 4]
    )
    mfma_rope: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    mfma_s: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[4, 1]
    )
    # p . v: per 32-channel group, the folded probabilities as E4M3 with an
    # MX exponent along the keys, against the E2M1 codes.
    mfma_pv: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[4, 1, 1],
    )
    softmax_layout: gl.constexpr = mfma_qk
    softmax_scalar_layout: gl.constexpr = gl.SliceLayout(1, softmax_layout)
    acc_h_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, mfma_pv))

    dot_q_a: gl.constexpr = gl.DotOperandLayout(0, mfma_qk, 16)
    q_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_q_a, [BLOCK_H, GROUPS]
    )
    dot_qrope_a: gl.constexpr = gl.DotOperandLayout(0, mfma_rope, 8)

    # The query, a row per (head, 32-channel group): a lane holds a group.
    blk_q: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [4, 1], [1, 0])
    blk_qrope: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    # Async row copies: 16 code bytes, 4 exponent bytes, 8 RoPE values a lane.
    blk_codes: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [1, 64, 1], [2, 2, 1], [2, 1, 0]
    )
    blk_scales: gl.constexpr = gl.BlockedLayout([4, 1], [4, 16], [1, 4], [0, 1])
    blk_krope: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, 4], [0, 1])

    # Group-major codes: each group's [TILE_K, 16] bytes are contiguous, as
    # the transposed fp4 load of the value operand needs. The scale and RoPE
    # copies write each warp's rows contiguously; the padding between those
    # chunks rotates the reads through the banks.
    sh_codes: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    sh_scales: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[16 * GROUPS, 4]], [GROUPS, TILE_K], [0, 1]
    )
    sh_krope: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[8 * D_ROPE, 8]], [D_ROPE, TILE_K], [0, 1]
    )

    token_idx = gl.program_id(axis=0)
    hg_idx = gl.program_id(axis=1)
    if SPLIT_KV:
        split_idx = gl.program_id(axis=2)
    else:
        split_idx: gl.constexpr = 0
    hg_offset = hg_idx * BLOCK_H
    valid_len = gl.load(topk_lens + token_idx).to(tl.int32)
    q_base = token_idx.to(tl.int64) * stride_q_t
    idx_row = (token_idx.to(tl.int64) * stride_topk_t).to(tl.int32)
    total_tiles = gl.cdiv(gl.minimum(gl.maximum(valid_len, 0), TOPK), TILE_K)
    if SPLIT_KV:
        tile_start = (split_idx * total_tiles) // num_kv_splits
        tile_end = ((split_idx + 1) * total_tiles) // num_kv_splits
        num_tiles = gl.maximum(tile_end - tile_start, 1)
    else:
        tile_start: gl.constexpr = 0
        tile_end = total_tiles
        num_tiles = gl.maximum(total_tiles, 1)

    smem_codes = gl.allocate_shared_memory(
        gl.uint8, [GROUPS, TILE_K, 16], layout=sh_codes
    )
    smem_scales = gl.allocate_shared_memory(
        gl.uint8, [GROUPS, TILE_K], layout=sh_scales
    )
    smem_krope = gl.allocate_shared_memory(
        gl.bfloat16, [D_ROPE, TILE_K], layout=sh_krope
    )
    # The query loads first so its latency overlaps the slots' and rows'.
    q_row = gl.arange(0, BLOCK_H * GROUPS, layout=gl.SliceLayout(1, blk_q))
    offs_e_q = gl.arange(0, 32, layout=gl.SliceLayout(0, blk_q))
    offs_h_q = hg_offset + q_row // GROUPS
    q_head_base = q_base + offs_h_q.to(tl.int64) * stride_q_h
    q_offs = q_head_base[:, None] + (
        (q_row % GROUPS)[:, None] * 32 + offs_e_q[None, :]
    ).to(tl.int64)
    if Q_PACKED:
        # Quantized by the prologue to these codes and exponents already.
        q_codes = gl.amd.cdna4.buffer_load(
            ptr=q,
            offsets=q_offs.to(tl.int32),
            mask=(offs_h_q < num_heads)[:, None],
            other=0,
        ).to(gl.float8e4nv, bitcast=True)
        q_exponent = gl.amd.cdna4.buffer_load(
            ptr=q,
            offsets=(q_head_base + D_V + (q_row % GROUPS)).to(tl.int32),
            mask=offs_h_q < num_heads,
            other=127,
        ).to(gl.int32)
    else:
        q_groups = gl.amd.cdna4.buffer_load(
            ptr=q,
            offsets=q_offs.to(tl.int32),
            mask=(offs_h_q < num_heads)[:, None],
            other=0.0,
        ).to(gl.float32)

    offs_h_qr = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, blk_qrope))
    offs_r_qr = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, blk_qrope))
    # BF16 channels: after the latent (576-channel query) or after the codes
    # and exponents (packed rows).
    Q_ROPE_START: gl.constexpr = (D_V + GROUPS) // 2 if Q_PACKED else D_V
    q_rope = gl.amd.cdna4.buffer_load(
        ptr=q_bf16,
        offsets=(
            token_idx.to(tl.int64) * stride_qr_t
            + offs_h_qr[:, None].to(tl.int64) * stride_qr_h
            + (Q_ROPE_START + offs_r_qr[None, :]).to(tl.int64)
        ).to(tl.int32),
        mask=(offs_h_qr < num_heads)[:, None],
        other=0.0,
    )
    # The first tile's slots and rows load behind the query.
    idx_next = _tile_slots(topk_indices, idx_row, tile_start, TOPK, TILE_K, blk_scales)
    row_tile = _issue_tile(
        idx_next,
        tile_start,
        tile_end,
        valid_len,
        kv,
        kv_rope,
        page_size,
        page_stride,
        smem_codes,
        smem_scales,
        smem_krope,
        TOPK,
        TILE_K,
        ROW_BYTES,
        blk_codes,
        blk_scales,
        blk_krope,
    )

    if not Q_PACKED:
        # The latent query as MXFP8, in registers for the whole row: per 32
        # channels the smallest power of two that brings the amax within
        # E4M3's 448 (floored so the scale stays normal), as the Triton
        # kernel does.
        amax = gl.max(gl.abs(q_groups), axis=1)
        scaled_max = gl.div_rn(gl.maximum(amax, 448.0 * 1.1754943508222875e-38), 448.0)
        bits = scaled_max.to(gl.int32, bitcast=True)
        q_exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        q_exponent = gl.minimum(q_exponent, 254)
        q_group_scale = (q_exponent << 23).to(gl.float32, bitcast=True)
        q_codes = gl.div_rn(q_groups, q_group_scale[:, None]).to(gl.float8e4nv)
    q_lat = gl.convert_layout(gl.reshape(q_codes, [BLOCK_H, D_V]), dot_q_a)
    q_exp = gl.convert_layout(
        gl.reshape(q_exponent.to(gl.uint8), [BLOCK_H, GROUPS]), q_scale_layout
    )
    q_rope_dot = gl.convert_layout(q_rope.to(gl.bfloat16), dot_qrope_a)

    offs_h_mma = hg_offset + gl.arange(0, BLOCK_H, layout=softmax_scalar_layout)
    mask_h_mma = offs_h_mma < num_heads
    m_i = gl.full(
        [BLOCK_H], float("-inf"), dtype=gl.float32, layout=softmax_scalar_layout
    )
    l_i = gl.full([BLOCK_H], 0.0, dtype=gl.float32, layout=softmax_scalar_layout)
    acc0 = gl.zeros([PASS_G, BLOCK_H, 32], dtype=gl.float32, layout=mfma_pv)
    acc1 = gl.zeros([PASS_G, BLOCK_H, 32], dtype=gl.float32, layout=mfma_pv)
    acc2 = gl.zeros([PASS_G, BLOCK_H, 32], dtype=gl.float32, layout=mfma_pv)
    acc3 = gl.zeros([PASS_G, BLOCK_H, 32], dtype=gl.float32, layout=mfma_pv)
    for i in range(num_tiles):
        tile = tile_start + i
        if i > 0:
            row_tile = _issue_tile(
                idx_next,
                tile,
                tile_end,
                valid_len,
                kv,
                kv_rope,
                page_size,
                page_stride,
                smem_codes,
                smem_scales,
                smem_krope,
                TOPK,
                TILE_K,
                ROW_BYTES,
                blk_codes,
                blk_scales,
                blk_krope,
            )
        valid_mma = gl.convert_layout(row_tile, gl.SliceLayout(0, softmax_layout)) >= 0
        # The next tile's slots load while this tile's rows land.
        idx_next = _tile_slots(
            topk_indices, idx_row, tile + 1, TOPK, TILE_K, blk_scales
        )
        gl.amd.cdna4.async_copy.wait_group(0)
        m_i, l_i, acc0, acc1, acc2, acc3 = _attend_tile(
            q_lat,
            q_exp,
            q_rope_dot,
            smem_codes,
            smem_scales,
            smem_krope,
            valid_mma,
            mask_h_mma,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            scale,
            BLOCK_H,
            TILE_K,
            mfma_qk,
            mfma_rope,
            mfma_pv,
        )
    gl.amd.cdna4.async_copy.wait_group(0)

    if SPLIT_KV:
        o_base = (
            token_idx.to(tl.int64) * stride_o_t + split_idx.to(tl.int64) * stride_o_s
        )
    else:
        o_base = token_idx.to(tl.int64) * stride_o_t
    l_acc = gl.convert_layout(l_i, acc_h_layout)
    inv_l = gl.where(l_acc > 0.0, 1.0 / gl.where(l_acc > 0.0, l_acc, 1.0), 0.0)
    offs_h_o = hg_offset + gl.arange(0, BLOCK_H, layout=acc_h_layout)
    offs_g_o = gl.arange(
        0, PASS_G, layout=gl.SliceLayout(1, gl.SliceLayout(2, mfma_pv))
    )
    offs_n_o = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, mfma_pv)))
    offs_o = (
        o_base
        + offs_h_o[None, :, None].to(tl.int64) * stride_o_h
        + (offs_g_o[:, None, None] * 32 + offs_n_o[None, None, :]).to(tl.int64)
    ).to(tl.int32)
    mask_o = (offs_h_o < num_heads)[None, :, None]
    gl.amd.cdna4.buffer_store(
        stored_value=(acc0 * inv_l[None, :, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=offs_o + 0,
        mask=mask_o,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc1 * inv_l[None, :, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=offs_o + 128,
        mask=mask_o,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc2 * inv_l[None, :, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=offs_o + 256,
        mask=mask_o,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc3 * inv_l[None, :, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=offs_o + 384,
        mask=mask_o,
    )
    if SPLIT_KV or STORE_LSE:
        lse = gl.where(l_i > 0.0, m_i + gl.log(l_i), -float("inf"))
        lse = gl.convert_layout(lse, gl.SliceLayout(1, mfma_s))
        offs_h_lse = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, mfma_s))
        lse_offsets = (
            token_idx.to(tl.int64) * stride_lse_t
            + offs_h_lse.to(tl.int64) * stride_lse_h
        )
        if SPLIT_KV:
            lse_offsets += split_idx.to(tl.int64) * stride_lse_s
        gl.amd.cdna4.buffer_store(
            stored_value=lse,
            ptr=partial_lse,
            offsets=lse_offsets.to(tl.int32),
            mask=offs_h_lse < num_heads,
        )


def mxfp4_sparse_mla_decode_num_kv_splits(tokens: int, heads: int, topk: int) -> int:
    """Key splits per row of a decode launch, at least one 128-key tile a
    split. The CTA budget is one a CU for the smallest grids, two (the
    kernel's LDS occupancy) once 32 head groups share the merge's cost; a
    split costs its tile count, so of the split counts within the budget the
    fewest that reach the smallest ``ceil(tiles / splits)`` win (more splits
    only add partials to merge). At Kimi TP8 (12 heads a rank, top-k 2048)
    on MI355X: 16 splits at 1, 16 and 32 rows, 8 at 24 and 48-64, 4 at
    96-128, 3 at 160, 2 at 192-256, 1 past 256."""
    tiles = triton.cdiv(topk, _TILE_K)
    base_ctas = tokens * triton.cdiv(heads, _BLOCK_H)
    target_ctas = (
        2 * _GFX950_COMPUTE_UNITS if base_ctas >= 32 else _GFX950_COMPUTE_UNITS
    )
    budget = max(1, min(tiles, _MAX_SPLITS, target_ctas // max(base_ctas, 1)))
    return triton.cdiv(tiles, triton.cdiv(tiles, budget))


def _check_decode_inputs(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    page_size: int,
    page_stride: int,
    row_stride: int,
) -> tuple[int, int]:
    """Validate a decode launch's query, cache view and top-k rows; returns
    ``(tokens, heads)``."""
    tokens, heads, head_dim = q.shape
    if (q.dtype, head_dim) not in (
        (torch.bfloat16, _KV_LORA_RANK + _ROPE_DIM),
        (torch.uint8, _Q_PACKED_BYTES),
    ):
        raise ValueError(
            f"q must be BF16 [tokens, heads, {_KV_LORA_RANK + _ROPE_DIM}] or packed "
            f"MXFP8 uint8 [tokens, heads, {_Q_PACKED_BYTES}], got "
            f"{tuple(q.shape)} {q.dtype}"
        )
    if q.stride(-1) != 1:
        raise ValueError("q needs unit channel stride")
    if (
        row_stride != _ROW_BYTES
        or page_stride < page_size * row_stride
        or page_stride % 16
        or kv_cache.data_ptr() % 16
    ):
        raise ValueError(
            f"the gfx950 MXFP4 decode kernel reads 16-byte aligned pages of dense "
            f"{_ROW_BYTES}-byte rows, got page_size={page_size} page_stride={page_stride} "
            f"row_stride={row_stride}"
        )
    span = (kv_cache.shape[0] - 1) * page_stride + page_size * row_stride
    if span >= 2**31:
        raise ValueError(
            f"the MXFP4 cache view ({span} bytes) exceeds the kernel's 32-bit "
            "buffer offsets"
        )
    if topk_slots.dtype != torch.int32 or topk_slots.dim() != 2:
        raise ValueError("topk_slots must be int32 [tokens, topk]")
    if topk_slots.shape[0] != tokens or topk_slots.stride(1) != 1:
        raise ValueError(
            f"topk_slots {tuple(topk_slots.shape)} is not a dense [{tokens}, topk]"
        )
    if topk_lens.dtype != torch.int32 or topk_lens.shape != (tokens,):
        raise ValueError(f"topk_lens must be int32 [{tokens}]")
    if tokens * heads * head_dim >= 2**31:
        raise ValueError("the query exceeds the kernel's 32-bit buffer offsets")
    return tokens, heads


def _launch_decode_core(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    stage_out: torch.Tensor,
    stage_strides: tuple[int, int, int],
    partial_lse: torch.Tensor,
    lse_strides: tuple[int, int, int],
    *,
    page_size: int,
    page_stride: int,
    softmax_scale: float,
    num_kv_splits: int,
    store_lse: bool,
    waves_per_eu: int,
) -> None:
    tokens, heads = q.shape[:2]
    topk = topk_slots.shape[1]
    q_bf16 = q.view(torch.bfloat16)
    _mxfp4_sparse_decode_kernel[(tokens, triton.cdiv(heads, _BLOCK_H), num_kv_splits)](
        q,
        q_bf16,
        kv_cache,
        kv_cache.view(torch.bfloat16),
        topk_slots,
        topk_lens,
        stage_out,
        partial_lse,
        q.stride(0),
        q.stride(1),
        q_bf16.stride(0),
        q_bf16.stride(1),
        *stage_strides,
        *lse_strides,
        topk_slots.stride(0),
        page_size,
        page_stride,
        float(softmax_scale),
        heads,
        num_kv_splits,
        TOPK=topk,
        ROW_BYTES=_ROW_BYTES,
        BLOCK_H=_BLOCK_H,
        TILE_K=_TILE_K,
        SPLIT_KV=num_kv_splits > 1,
        STORE_LSE=store_lse,
        Q_PACKED=q.dtype == torch.uint8,
        num_warps=4,
        waves_per_eu=waves_per_eu,
    )


def _launch_decode_partials(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    page_size: int,
    page_stride: int,
    softmax_scale: float,
    num_kv_splits: int,
    waves_per_eu: int,
    partial_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decode core over ``num_kv_splits > 1`` key splits: the normalized
    split partials ``[tokens, heads, splits, 512]`` and their FP32 LSEs
    ``[tokens, heads, splits]``."""
    tokens, heads = q.shape[:2]
    stage_out = torch.empty(
        (tokens, heads, num_kv_splits, _KV_LORA_RANK),
        dtype=partial_dtype,
        device=q.device,
    )
    partial_lse = torch.empty(
        (tokens, heads, num_kv_splits), dtype=torch.float32, device=q.device
    )
    _launch_decode_core(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        stage_out,
        stage_out.stride()[:3],
        partial_lse,
        partial_lse.stride(),
        page_size=page_size,
        page_stride=page_stride,
        softmax_scale=softmax_scale,
        num_kv_splits=num_kv_splits,
        store_lse=False,
        waves_per_eu=waves_per_eu,
    )
    return stage_out, partial_lse


def launch_gluon_mxfp4_sparse_mla_decode_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    page_size: int,
    page_stride: int,
    row_stride: int,
    softmax_scale: float,
    out: torch.Tensor,
    lse: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
    waves_per_eu: int = 2,
) -> torch.Tensor:
    """Sparse MLA over MXFP4 latent rows for decode rows on gfx950.

    Args:
        q: ``[tokens, heads, 576]`` BF16 absorbed query (512 latent + 64 RoPE
            channels), or the MLA prologue's packed MXFP8 decode query, uint8
            ``[tokens, heads, 656]`` (512 E4M3 codes, 16 UE8M0 exponents, 64
            BF16 RoPE channels; ``quantize_store_mla_latent_mxfp4``'s
            ``query_mxfp8``), which the kernel reads as quantized; unit
            channel stride.
        kv_cache: the uint8 cache view, ``(page_size, page_stride,
            row_stride)`` its ``mla_latent_mxfp4_geometry``; a page's rows
            must be dense (``row_stride == 400``).
        topk_slots: ``[tokens, topk]`` int32 cache slots; -1 is no key.
        topk_lens: ``[tokens]`` int32 live leading entries per row.
        softmax_scale: scale of ``q . k`` before the softmax.
        out: ``[tokens, heads, 512]`` BF16 output, unit channel stride.
        lse: optional ``[tokens, heads]`` FP32 natural-log LSE output.
        num_kv_splits: key splits per row; default
            ``mxfp4_sparse_mla_decode_num_kv_splits``.
        waves_per_eu: the compiler's occupancy target.

    Returns:
        ``out``.
    """
    tokens, heads = _check_decode_inputs(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        page_size=page_size,
        page_stride=page_stride,
        row_stride=row_stride,
    )
    if (
        out.shape != (tokens, heads, _KV_LORA_RANK)
        or out.dtype != torch.bfloat16
        or out.stride(-1) != 1
    ):
        raise ValueError(
            f"out {tuple(out.shape)} {out.dtype} is not [{tokens}, {heads}, "
            f"{_KV_LORA_RANK}] BF16 with dense channels"
        )
    if lse is not None and (lse.shape != (tokens, heads) or lse.dtype != torch.float32):
        raise ValueError(f"lse must be FP32 [{tokens}, {heads}]")
    if tokens == 0:
        return out

    topk = topk_slots.shape[1]
    if num_kv_splits is None:
        num_kv_splits = mxfp4_sparse_mla_decode_num_kv_splits(tokens, heads, topk)
    if not 1 <= num_kv_splits <= _MAX_SPLITS:
        raise ValueError(f"num_kv_splits must be in [1, {_MAX_SPLITS}]")
    if num_kv_splits == 1:
        _launch_decode_core(
            q,
            kv_cache,
            topk_slots,
            topk_lens,
            out,
            (out.stride(0), out.stride(1), 0),
            out if lse is None else lse,
            (0, 0, 0) if lse is None else (*lse.stride(), 0),
            page_size=page_size,
            page_stride=page_stride,
            softmax_scale=softmax_scale,
            num_kv_splits=1,
            store_lse=lse is not None,
            waves_per_eu=waves_per_eu,
        )
        return out
    stage_out, partial_lse = _launch_decode_partials(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        page_size=page_size,
        page_stride=page_stride,
        softmax_scale=softmax_scale,
        num_kv_splits=num_kv_splits,
        waves_per_eu=waves_per_eu,
    )
    _dsa_dense_mfma_reduce_kernel[(tokens, heads)](
        stage_out,
        partial_lse,
        out,
        out if lse is None else lse,
        stage_out.stride(0),
        stage_out.stride(1),
        stage_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        out.stride(0),
        out.stride(1),
        0 if lse is None else lse.stride(0),
        0 if lse is None else lse.stride(1),
        num_kv_splits,
        D_V=_KV_LORA_RANK,
        MAX_SPLITS=triton.next_power_of_2(num_kv_splits),
        STORE_LSE=lse is not None,
        num_warps=4,
    )
    return out


# The projected reduction's LDS: the split partials of its tokens, a value
# column block and the 16-row BF16 latent tile, within gfx950's 160 KiB.
_PROJECT_LDS_BYTES = 160 * 1024
_PROJECT_HEADS = 12
_PROJECT_VALUE_DIM = 128


def _projected_value_block(
    tokens: int, max_splits: int, partial_bytes: int
) -> tuple[int, int] | None:
    """``(BLOCK_T, BLOCK_N)`` of the projected reduction: the FP8 path's
    choice (a token a program with the narrowest value block whose programs
    fit one a CU, else two tokens a program) restricted to the blocks whose
    staged partials fit the LDS with at least four partial rows a program
    (one a warp). None when no block fits.

    From 32 tokens the widest token block that keeps eight token blocks a
    head (192 programs) goes first: a program stages its head's 64 value
    columns (64 KB) once for all its tokens, and with one or two tokens a
    program those re-reads dominated the merge (14.0 us vs 6.6 us at 128
    rows, 8.2 vs 5.5 at 64, 6.6 vs 5.0 at 32 on MI355X)."""
    candidates = [(block_t, 64) for block_t in (16, 8, 4) if tokens >= 8 * block_t]
    for block_n in (32, 64):
        if _PROJECT_HEADS * tokens * (_PROJECT_VALUE_DIM // block_n) <= (
            _GFX950_COMPUTE_UNITS
        ):
            candidates.append((1, block_n))
    candidates += [(2, 64), (1, 64), (1, 32)]
    for block_t, block_n in candidates:
        lds = (
            max_splits * block_t * _KV_LORA_RANK * partial_bytes
            + _KV_LORA_RANK * block_n * 2
            + 16 * _KV_LORA_RANK * 2
            + max_splits * block_t * 4
        )
        if max_splits * block_t >= 4 and lds <= _PROJECT_LDS_BYTES:
            return block_t, block_n
    return None


def gluon_mxfp4_sparse_mla_decode_projected_value_supported_gfx950(
    *,
    tokens: int,
    heads: int,
    topk: int,
    kv_lora_rank: int,
    value_head_dim: int,
) -> bool:
    """Whether :func:`launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950`
    serves a decode of this size: Kimi TP8's value projection (12 heads of
    128 values over the 512-channel latent) after at least two key splits
    whose BF16 partials fit the projected reduction's LDS. With the wide
    token blocks of ``_projected_value_block`` the fused launch beats the
    unfused reduce + GEMM at every split count it takes on MI355X (74 us vs
    83 us at 256 rows, 2 splits). Host values only."""
    if (
        tokens < 1
        or (heads, value_head_dim, kv_lora_rank)
        != (_PROJECT_HEADS, _PROJECT_VALUE_DIM, _KV_LORA_RANK)
        or topk < 1
    ):
        return False
    splits = mxfp4_sparse_mla_decode_num_kv_splits(tokens, heads, topk)
    return (
        splits >= 2
        and _projected_value_block(tokens, triton.next_power_of_2(splits), 2)
        is not None
    )


def launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    page_size: int,
    page_stride: int,
    row_stride: int,
    softmax_scale: float,
    value_weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    out: torch.Tensor,
    num_kv_splits: int | None = None,
    waves_per_eu: int = 2,
    partial_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """:func:`launch_gluon_mxfp4_sparse_mla_decode_gfx950`, then the gated
    value projection ``out[:, h] = (latent[:, h] @ W_UV[h]) * sigmoid(gate)``
    with the split reduction and the projection in one launch: the FP8 path's
    projected reduction (``_dsa_dense_mfma_reduce_project_kernel``) over the
    MXFP4 core's split partials. The partials are staged in BF16 as the FP8
    path stages them and the merge is all-FMA, so ``out`` matches the unfused
    reduce (FP32 partials) + value GEMM to BF16 rounding, not bit for bit.

    ``value_weight`` is the K-major ``[heads, 512, value_head_dim]`` view of a
    contiguous ``[heads, value_head_dim, 512]`` BF16 weight; ``gate`` (raw, or
    None) and ``out`` (contiguous) are BF16 ``[tokens, heads *
    value_head_dim]`` with unit inner stride. ``partial_dtype`` is the split
    partials' staging type (BF16, or FP32 where the LDS holds them). Returns
    ``out``. Raises ``ValueError`` for a size
    :func:`gluon_mxfp4_sparse_mla_decode_projected_value_supported_gfx950`
    refuses."""
    tokens, heads = _check_decode_inputs(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        page_size=page_size,
        page_stride=page_stride,
        row_stride=row_stride,
    )
    weight = value_weight.transpose(1, 2)
    value = weight.shape[1]
    rows = (tokens, heads * value)
    if (
        tuple(value_weight.shape) != (heads, _KV_LORA_RANK, value)
        or (heads, value) != (_PROJECT_HEADS, _PROJECT_VALUE_DIM)
        or not weight.is_contiguous()
        or value_weight.dtype != torch.bfloat16
        or tuple(out.shape) != rows
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (
            gate is not None
            and (
                tuple(gate.shape) != rows
                or gate.dtype != out.dtype
                or gate.stride(1) != 1
            )
        )
    ):
        raise ValueError(
            "MXFP4 projected decode needs a K-major BF16 value weight "
            f"[{_PROJECT_HEADS}, {_KV_LORA_RANK}, {_PROJECT_VALUE_DIM}] and BF16 "
            f"{rows} gate and out rows with unit inner stride"
        )
    if partial_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"partial_dtype must be FP32 or BF16, got {partial_dtype}")
    if tokens == 0:
        return out
    topk = topk_slots.shape[1]
    if num_kv_splits is None:
        num_kv_splits = mxfp4_sparse_mla_decode_num_kv_splits(tokens, heads, topk)
    max_splits = triton.next_power_of_2(num_kv_splits)
    block = _projected_value_block(tokens, max_splits, partial_dtype.itemsize)
    if not 1 < num_kv_splits <= _MAX_SPLITS or block is None:
        raise ValueError(
            f"MXFP4 projected decode needs 2..{_MAX_SPLITS} key splits whose "
            f"partials fit the LDS, got {num_kv_splits} "
            "(check gluon_mxfp4_sparse_mla_decode_projected_value_supported_gfx950 "
            "first)"
        )
    stage_out, partial_lse = _launch_decode_partials(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        page_size=page_size,
        page_stride=page_stride,
        softmax_scale=softmax_scale,
        num_kv_splits=num_kv_splits,
        waves_per_eu=waves_per_eu,
        partial_dtype=partial_dtype,
    )
    block_t, block_n = block
    _dsa_dense_mfma_reduce_project_kernel[
        (heads * triton.cdiv(tokens, block_t) * (value // block_n),)
    ](
        stage_out,
        partial_lse,
        weight,
        out if gate is None else gate,
        out,
        tokens,
        stage_out.stride(0),
        stage_out.stride(1),
        stage_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        weight.stride(0),
        weight.stride(1),
        0 if gate is None else gate.stride(0),
        out.stride(0),
        num_kv_splits,
        # No FP8 output groups: the trailing FP8 arguments are placeholders.
        out,
        out,
        0,
        0,
        HEADS=heads,
        D_V=_KV_LORA_RANK,
        N=value,
        BLOCK_T=block_t,
        BLOCK_N=block_n,
        MAX_SPLITS=max_splits,
        ROUNDED_EVEN=0,
        ROUNDED_ODD=0,
        GATE=gate is not None,
        FP8_OUT=False,
        NUM_XCDS=_GFX950_XCDS,
        num_warps=4,
    )
    return out
