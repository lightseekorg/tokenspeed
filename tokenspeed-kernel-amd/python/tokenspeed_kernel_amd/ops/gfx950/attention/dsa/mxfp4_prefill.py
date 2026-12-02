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

"""Sparse MLA prefill over MXFP4 latent cache rows on GFX950.

The rows are ``tokenspeed_kernel.ops.kvcache.mla_mxfp4``'s: 256 bytes of
nibble-packed E2M1 codes (even element in the low nibble), 16 UE8M0
exponents (one per 32 latent values), then the 64-wide BF16 RoPE key. The
kernel follows ``_dsa_sparse_prefill_fp8_kernel``: one CTA per (token, 16
heads, split), one 128-key tile at a time, the selected rows copied
asynchronously into LDS, an online softmax across the tile. Per tile:

- latent ``q . k``: the MXFP8 query (E4M3 with a UE8M0 scale per 32
  channels, quantized once per launch exactly as the Triton kernel does)
  times the cache's codes and exponents on the block-scaled
  ``v_mfma_scale_f32_16x16x128_f8f6f4``, straight from the cache bytes;
- RoPE ``q . k``: a BF16 MFMA;
- ``p . v``: the E2M1 codes straight from LDS on the block-scaled MFMA, one
  32-channel group a warp. The latent's exponents run along the key axis
  there, so they fold into the probabilities instead: per group ``g`` and
  32-key block ``kb``, ``P * 2**(e[k, g] - emax[g, kb])`` goes in as E4M3
  with MX exponent ``emax`` along the keys. ``P * 256`` is split into an E4M3
  head and its residual (times 16), two MFMAs; the folds are powers of two,
  so the pair carries P to about BF16 precision.

This is the Triton kernel's arithmetic (``mxfp4_sparse_mla_attention`` with
``qk_format="mxfp8"``) on a gfx950 schedule.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention._common import select_kv_splits
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
    _GFX950_COMPUTE_UNITS,
    _dsa_dense_mfma_reduce_kernel,
    _dsa_online_softmax,
    _load_selected,
)

__all__ = ["launch_gluon_mxfp4_sparse_mla_prefill_gfx950"]

_KV_LORA_RANK = 512
_ROPE_DIM = 64
_CODE_BYTES = _KV_LORA_RANK // 2
_GROUPS = _KV_LORA_RANK // 32
_ROW_BYTES = _CODE_BYTES + _GROUPS + 2 * _ROPE_DIM
_BLOCK_H = 16
_TILE_K = 128


@triton.jit
def _mxfp8_query_kernel(
    q,
    q_fp8,
    q_scale,
    stride_q_t,
    stride_q_h,
    num_heads,
    kv_lora_rank: tl.constexpr,
):
    """One head's latent query as MXFP8: per 32 channels the smallest power
    of two that brings the amax within E4M3's 448 (floored so the scale stays
    normal); the Triton MXFP4 kernel's in-kernel quantization."""
    row = tl.program_id(0)
    token = (row // num_heads).to(tl.int64)
    head = (row % num_heads).to(tl.int64)
    groups: tl.constexpr = kv_lora_rank // 32
    values = tl.load(
        q + token * stride_q_t + head * stride_q_h + tl.arange(0, kv_lora_rank)
    ).to(tl.float32)
    values = tl.reshape(values, (groups, 32))
    amax = tl.max(tl.abs(values), 1)
    scaled_max = tl.div_rn(tl.maximum(amax, 448.0 * 1.1754943508222875e-38), 448.0)
    bits = scaled_max.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.minimum(exponent, 254)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    codes = tl.reshape(tl.div_rn(values, scale[:, None]), (kv_lora_rank,))
    tl.store(
        q_fp8 + row.to(tl.int64) * kv_lora_rank + tl.arange(0, kv_lora_rank),
        codes.to(tl.float8e4nv),
    )
    tl.store(
        q_scale + row.to(tl.int64) * groups + tl.arange(0, groups),
        exponent.to(tl.uint8),
    )


@gluon.jit
def _row_offset(slots, page_size, page_stride, ROW_BYTES: gl.constexpr):
    """Byte offset of cache slot ``slots`` within the cache view; 16-byte
    aligned (the launcher checks the page stride), which the 16-byte async
    copies need. 32-bit: the launchers bound the view below 2**31 bytes."""
    offset = (slots // page_size) * page_stride.to(tl.int32) + (
        slots % page_size
    ) * ROW_BYTES
    return gl.multiple_of(offset, [16])


@gluon.jit(
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
    )
)
def _mxfp4_sparse_prefill_kernel(
    q,  # bf16 [tokens, heads, 576]; only the RoPE part is read
    q_fp8,  # e4m3 [tokens * heads, 512]
    q_scale,  # uint8 [tokens * heads, 16]
    kv,  # uint8 rows
    kv_rope,  # bf16 view of the same bytes
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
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
):
    D_V: gl.constexpr = 512
    D_ROPE: gl.constexpr = 64
    CODE_BYTES: gl.constexpr = D_V // 2
    GROUPS: gl.constexpr = D_V // 32
    KB: gl.constexpr = TILE_K // 32
    # p . v runs four passes of four groups, one group a warp.
    PASS_G: gl.constexpr = 4
    # The RoPE key's BF16 element offset within a row.
    ROPE_START: gl.constexpr = (CODE_BYTES + GROUPS) // 2
    LAST_TILE: gl.constexpr = (TOPK + TILE_K - 1) // TILE_K - 1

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

    dot_q_a: gl.constexpr = gl.DotOperandLayout(0, mfma_qk, 16)
    dot_codes_b: gl.constexpr = gl.DotOperandLayout(1, mfma_qk, 16)
    q_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_q_a, [BLOCK_H, GROUPS]
    )
    k_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_codes_b, [TILE_K, GROUPS]
    )
    dot_qrope_a: gl.constexpr = gl.DotOperandLayout(0, mfma_rope, 8)
    dot_krope_b: gl.constexpr = gl.DotOperandLayout(1, mfma_rope, 8)
    dot_p_a: gl.constexpr = gl.DotOperandLayout(0, mfma_pv, 16)
    dot_v_b: gl.constexpr = gl.DotOperandLayout(1, mfma_pv, 16)
    p_scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        dot_p_a, [PASS_G, BLOCK_H, KB]
    )
    acc_h_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, mfma_pv))

    # Async row copies: 16 code bytes, 4 exponent bytes, 8 RoPE values a lane.
    blk_codes: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [1, 64, 1], [2, 2, 1], [2, 1, 0]
    )
    blk_scales: gl.constexpr = gl.BlockedLayout([4, 1], [4, 16], [1, 4], [0, 1])
    blk_krope: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, 4], [0, 1])
    blk_qrope: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    blk_exp: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [4, 1], [1, 0])
    # The scale and RoPE copies write each warp's rows contiguously; the
    # padding between those chunks rotates the reads through the banks.
    # Group-major codes: each group's [TILE_K, 16] bytes are contiguous, as
    # the transposed fp4 load of the value operand needs.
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

    # The latent query and its exponents, in registers for the whole row.
    offs_h_qa = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, dot_q_a))
    offs_c_qa = gl.arange(0, D_V, layout=gl.SliceLayout(0, dot_q_a))
    q_rows_a = (token_idx * num_heads + offs_h_qa).to(tl.int64)
    q_lat = gl.amd.cdna4.buffer_load(
        ptr=q_fp8,
        offsets=(q_rows_a[:, None] * D_V + offs_c_qa[None, :]).to(tl.int32),
        mask=(offs_h_qa < num_heads)[:, None],
        other=0.0,
    )
    offs_h_qs = hg_offset + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, q_scale_layout)
    )
    offs_g_qs = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, q_scale_layout))
    q_rows_s = (token_idx * num_heads + offs_h_qs).to(tl.int64)
    q_exp = gl.amd.cdna4.buffer_load(
        ptr=q_scale,
        offsets=(q_rows_s[:, None] * GROUPS + offs_g_qs[None, :]).to(tl.int32),
        mask=(offs_h_qs < num_heads)[:, None],
        other=127,
    )
    offs_h_qr = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, blk_qrope))
    offs_r_qr = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, blk_qrope))
    q_rope = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(
            q_base
            + offs_h_qr[:, None].to(tl.int64) * stride_q_h
            + (D_V + offs_r_qr[None, :]).to(tl.int64)
        ).to(tl.int32),
        mask=(offs_h_qr < num_heads)[:, None],
        other=0.0,
    )
    q_rope_dot = gl.convert_layout(q_rope.to(gl.bfloat16), dot_qrope_a)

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

    local_offs_scales = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_scales))
    offs_g_codes = gl.arange(
        0, GROUPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, blk_codes))
    )
    offs_b_codes = gl.arange(
        0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, blk_codes))
    )
    offs_codes = offs_g_codes[:, None, None] * 16 + offs_b_codes[None, None, :]
    offs_g_scales = gl.arange(0, GROUPS, layout=gl.SliceLayout(1, blk_scales))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))

    smem_codes = gl.allocate_shared_memory(
        gl.uint8, [GROUPS, TILE_K, 16], layout=sh_codes
    )
    smem_scales = gl.allocate_shared_memory(
        gl.uint8, [GROUPS, TILE_K], layout=sh_scales
    )
    smem_krope = gl.allocate_shared_memory(
        gl.bfloat16, [D_ROPE, TILE_K], layout=sh_krope
    )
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
        live = tile < tile_end
        # An empty split still runs one fully masked tile.
        idx_base = gl.minimum(tile, LAST_TILE) * TILE_K
        # One index load and one address per key, shared by the three copies
        # and the softmax mask; -1 marks a masked key. Masked keys copy in as
        # zero bytes (buffer loads' out-of-bounds value): zero scores the
        # softmax drops and zero values.
        idx = _load_selected(topk_indices, idx_row, idx_base + local_offs_scales, TOPK)
        valid = live & ((tile * TILE_K + local_offs_scales) < valid_len) & (idx >= 0)
        row = gl.where(
            valid,
            _row_offset(gl.where(valid, idx, 0), page_size, page_stride, ROW_BYTES),
            -1,
        )
        row_s = row
        row_c = gl.convert_layout(row, gl.SliceLayout(0, gl.SliceLayout(2, blk_codes)))
        row_r = gl.convert_layout(row, gl.SliceLayout(0, blk_krope))
        valid_s = row_s >= 0
        valid_c = row_c >= 0
        valid_r = row_r >= 0
        row_s = gl.multiple_of(gl.maximum(row_s, 0), [16])
        row_c = gl.multiple_of(gl.maximum(row_c, 0), [16])
        # The BF16 view's element offset; page strides are even.
        row_r = gl.multiple_of(gl.maximum(row_r, 0), [16]) // 2
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_codes,
            ptr=kv,
            offsets=row_c[None, :, None] + offs_codes,
            mask=valid_c[None, :, None],
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_scales,
            ptr=kv,
            offsets=row_s[None, :] + (CODE_BYTES + offs_g_scales[:, None]),
            mask=valid_s[None, :],
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_krope,
            ptr=kv_rope,
            offsets=row_r[None, :] + (ROPE_START + offs_r_krope[:, None]),
            mask=valid_r[None, :],
        )
        gl.amd.cdna4.async_copy.commit_group()
        valid_mma = gl.convert_layout(row, gl.SliceLayout(0, softmax_layout)) >= 0
        gl.amd.cdna4.async_copy.wait_group(0)

        scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma_qk)
        scores = gl.amd.cdna4.mfma_scaled(
            q_lat,
            q_exp,
            "e4m3",
            smem_codes.permute([0, 2, 1])
            .reshape([CODE_BYTES, TILE_K])
            .load(dot_codes_b),
            smem_scales.permute([1, 0]).load(k_scale_layout),
            "e2m1",
            scores,
        )
        rope_scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma_rope)
        rope_scores = gl.amd.cdna4.mfma(
            q_rope_dot, smem_krope.load(dot_krope_b), rope_scores
        )
        scores += gl.convert_layout(rope_scores, mfma_qk, assert_trivial=True)
        probs, alpha, m_i, l_i = _dsa_online_softmax(
            scores, valid_mma, mask_h_mma, m_i, l_i, scale
        )

        # P * 256 as an E4M3 head and its residual times 16; folding a power
        # of two into either keeps it exact in E4M3. emax is the 32-key
        # block's largest exponent, floored at 12 so the residual's MX
        # exponent (emax - 12) stays non-negative.
        p256 = probs.to(gl.float16) * 256.0
        p_hi = p256.to(gl.float8e4nv).to(gl.float16)
        hi_dot = gl.convert_layout(p_hi, gl.SliceLayout(0, dot_p_a))[None, :, :]
        lo_dot = gl.convert_layout((p256 - p_hi) * 16.0, gl.SliceLayout(0, dot_p_a))[
            None, :, :
        ]
        alpha_acc = gl.convert_layout(alpha, acc_h_layout)[None, :, None]
        for pidx in gl.static_range(4):
            exps = gl.reshape(
                smem_scales.slice(pidx * PASS_G, PASS_G, 0).load(blk_exp).to(gl.int32),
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
            )[:, None, :] + gl.zeros(
                [PASS_G, BLOCK_H, KB], gl.uint8, layout=p_scale_layout
            )
            exp_lo = exp_hi - 4
            values = gl.amd.cdna4.load_shared_fp4_repacked(
                smem_codes.slice(pidx * PASS_G, PASS_G, 0), dot_v_b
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


def _num_kv_splits(tokens: int, heads: int, topk: int) -> int:
    base_ctas = tokens * triton.cdiv(heads, _BLOCK_H)
    work_tiles = triton.cdiv(topk, 32)
    # Prefill grids that already fill the GPU twice over keep one split and
    # skip the merge, as the FP8 prefill kernel does.
    if work_tiles <= 8 or base_ctas >= 2 * _GFX950_COMPUTE_UNITS:
        return 1
    return select_kv_splits(
        base_ctas=base_ctas, num_pages=work_tiles, sm_count=_GFX950_COMPUTE_UNITS
    )


def launch_gluon_mxfp4_sparse_mla_prefill_gfx950(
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
) -> torch.Tensor:
    """Sparse MLA over MXFP4 latent rows for prefill rows on gfx950.

    Args:
        q: ``[tokens, heads, 576]`` BF16 absorbed query (512 latent + 64 RoPE
            channels), unit channel stride.
        kv_cache: the uint8 cache view, ``(page_size, page_stride,
            row_stride)`` its ``mla_latent_mxfp4_geometry``; a page's rows
            must be dense (``row_stride == 400``).
        topk_slots: ``[tokens, topk]`` int32 cache slots; -1 is no key.
        topk_lens: ``[tokens]`` int32 live leading entries per row.
        softmax_scale: scale of ``q . k`` before the softmax.
        out: dense ``[tokens, heads, 512]`` output in ``q``'s dtype.
        lse: optional ``[tokens, heads]`` FP32 natural-log LSE output.

    Returns:
        ``out``.
    """
    tokens, heads, head_dim = q.shape
    if q.dtype != torch.bfloat16 or head_dim != _KV_LORA_RANK + _ROPE_DIM:
        raise ValueError(
            f"q must be BF16 [tokens, heads, {_KV_LORA_RANK + _ROPE_DIM}], got "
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
            f"the gfx950 MXFP4 prefill kernel reads 16-byte aligned pages of dense "
            f"{_ROW_BYTES}-byte rows, got page_size={page_size} page_stride={page_stride} "
            f"row_stride={row_stride}"
        )
    # Pages of a [pages, page_size, 1, row] view, slots of a [slots, 1, row] one.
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
    if (
        out.shape != (tokens, heads, _KV_LORA_RANK)
        or out.dtype != q.dtype
        or out.stride(-1) != 1
    ):
        raise ValueError(
            f"out {tuple(out.shape)} {out.dtype} is not [{tokens}, {heads}, "
            f"{_KV_LORA_RANK}] {q.dtype} with dense channels"
        )
    if lse is not None and (lse.shape != (tokens, heads) or lse.dtype != torch.float32):
        raise ValueError(f"lse must be FP32 [{tokens}, {heads}]")
    if tokens == 0:
        return out
    if tokens * heads * (_KV_LORA_RANK + _ROPE_DIM) >= 2**31:
        raise ValueError("the query exceeds the kernel's 32-bit buffer offsets")

    q_fp8 = torch.empty(
        (tokens * heads, _KV_LORA_RANK), dtype=torch.float8_e4m3fn, device=q.device
    )
    q_scale = torch.empty((tokens * heads, _GROUPS), dtype=torch.uint8, device=q.device)
    _mxfp8_query_kernel[(tokens * heads,)](
        q,
        q_fp8,
        q_scale,
        q.stride(0),
        q.stride(1),
        heads,
        kv_lora_rank=_KV_LORA_RANK,
        num_warps=1,
    )

    topk = topk_slots.shape[1]
    num_kv_splits = _num_kv_splits(tokens, heads, topk)
    if num_kv_splits == 1:
        stage_out = out
        stride_o_t, stride_o_h, stride_o_s = out.stride(0), out.stride(1), 0
        partial_lse = out if lse is None else lse
        stride_lse_t, stride_lse_h = (0, 0) if lse is None else lse.stride()
        stride_lse_s = 0
    else:
        stage_out = torch.empty(
            (tokens, heads, num_kv_splits, _KV_LORA_RANK),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (tokens, heads, num_kv_splits), dtype=torch.float32, device=q.device
        )
        stride_o_t, stride_o_h, stride_o_s = stage_out.stride()[:3]
        stride_lse_t, stride_lse_h, stride_lse_s = partial_lse.stride()

    _mxfp4_sparse_prefill_kernel[(tokens, triton.cdiv(heads, _BLOCK_H), num_kv_splits)](
        q,
        q_fp8,
        q_scale,
        kv_cache,
        kv_cache.view(torch.bfloat16),
        topk_slots,
        topk_lens,
        stage_out,
        partial_lse,
        q.stride(0),
        q.stride(1),
        stride_o_t,
        stride_o_h,
        stride_o_s,
        stride_lse_t,
        stride_lse_h,
        stride_lse_s,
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
        STORE_LSE=lse is not None and num_kv_splits == 1,
        num_warps=4,
        # Three CTAs per CU: 168 VGPRs, no spills; 420 us against 424 us at two
        # for 2048 rows over a 128K context on MI350X.
        waves_per_eu=3,
    )
    if num_kv_splits > 1:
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
