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

"""One-launch attention prologues."""

from __future__ import annotations

from dataclasses import replace

import torch
from tokenspeed_kernel._triton import gl, gluon, tl, triton
from tokenspeed_kernel.ops.attention.prologue.types import (
    BOOLS,
    ROPE_STYLES,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    LatentKVCache,
    MLAPrologueOutput,
    RelativeHeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import apply_rope_mla_set_kv_buffer_triton
from tokenspeed_kernel.ops.kvcache.triton import (
    _fp4_value_scale_offset,
    _quantize_fp4_kv_rows,
)
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import _mxfp4_encode_rows
from tokenspeed_kernel.platform import (
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

# On NVIDIA the one-launch write loses to the composite above this (measured
# at 16-64 heads). On AMD it wins at every size measured (1-16K tokens x 8-64
# heads), so a prefill chunk takes it too.
_MLA_MAX_TOKEN_HEADS = 2048 * 16 if current_platform().is_nvidia else 2**31 - 1


@triton.jit
def _rope_tables(
    cos_sin_ptr,
    positions_ptr,
    tokens,
    row_mask,
    cos_sin_stride,
    positions_stride,
    half_rotary: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    MROPE_ROWS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """cos/sin per (token, rotary pair); multimodal RoPE takes each pair's
    position from the T, H or W row its section names."""
    half = tl.arange(0, HALF_BLOCK)
    mask = row_mask[:, None] & (half < half_rotary)[None, :]
    if MROPE_ROWS:
        if INTERLEAVED:
            row = tl.where((half % 3 == 1) & (half < 3 * S1), 1, 0)
            row = tl.where((half % 3 == 2) & (half < 3 * S2), 2, row)
        else:
            row = tl.where(half < S0, 0, tl.where(half < S0 + S1, 1, 2))
        position = tl.load(
            positions_ptr
            + row[None, :].to(tl.int64) * positions_stride
            + tokens[:, None],
            mask=mask,
            other=0,
        )
    else:
        position = tl.load(positions_ptr + tokens, mask=row_mask, other=0)[:, None]
    base = cos_sin_ptr + position.to(tl.int64) * cos_sin_stride + half[None, :]
    cos = tl.load(base, mask=mask, other=0.0)
    sin = tl.load(base + half_rotary, mask=mask, other=0.0)
    return cos, sin


@triton.jit
def _row_inv_rms(
    head_ptr,
    first_token,
    num_tokens,
    token_stride,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Each token's ``rsqrt(mean(x^2) + eps)`` over one head, summed from a 1D
    row as ``qk_rmsnorm``'s kernel sums it (the same reduction order), so a
    head normalized and rounded here has its bytes."""
    offs = tl.arange(0, BLOCK)
    slot = tl.arange(0, BLOCK_T)
    inv_rms = tl.zeros([BLOCK_T], tl.float32)
    for t in tl.static_range(BLOCK_T):
        token = first_token + t
        x = tl.load(
            head_ptr + token * token_stride + offs,
            mask=(offs < head_dim) & (token < num_tokens),
            other=0.0,
        ).to(tl.float32)
        var = tl.sum(x * x, axis=0) / head_dim
        inv_rms = tl.where(slot == t, tl.rsqrt(var + eps), inv_rms)
    return inv_rms


@triton.jit
def _amd_fma_to_fp16(x, scale, addend):
    return tl.inline_asm_elementwise(
        "v_fma_mixlo_f16 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[x, scale, addend],
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    ).to(tl.float32)


@triton.jit
def _gqa_prologue_tile(
    src,
    weight_ptr,
    cos,
    sin,
    row_mask,
    row_inv_rms,
    head_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    weight_offset: tl.constexpr,
    eps: tl.constexpr,
    HAS_NORM: tl.constexpr,
    ROUND_BEFORE_ROPE: tl.constexpr,
    DIRECT_FP16_ROUNDING: tl.constexpr,
    IS_NEOX: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    """A block of one head's fp32 rows and their rotated pairs: (rows, first
    half, second half). With ROUND_BEFORE_ROPE the rows normalize by
    ``row_inv_rms`` and round to the input dtype before rotation."""
    offs = tl.arange(0, BLOCK)
    mask = row_mask[:, None] & (offs < head_dim)[None, :]
    rows = tl.load(src[:, None] + offs[None, :], mask=mask, other=0.0).to(tl.float32)
    half = tl.arange(0, HALF_BLOCK)
    half_mask = half < half_rotary
    pair_mask = row_mask[:, None] & half_mask[None, :]
    if IS_NEOX:
        i1 = half
        i2 = half + half_rotary
    else:
        i1 = 2 * half
        i2 = 2 * half + 1
    x1 = tl.load(src[:, None] + i1[None, :], mask=pair_mask, other=0.0).to(tl.float32)
    x2 = tl.load(src[:, None] + i2[None, :], mask=pair_mask, other=0.0).to(tl.float32)
    if HAS_NORM:
        if ROUND_BEFORE_ROPE:
            inv_rms = row_inv_rms
        else:
            inv_rms = tl.rsqrt(tl.sum(rows * rows, axis=1) / head_dim + eps)
        w = tl.load(weight_ptr + offs, mask=offs < head_dim, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + i1, mask=half_mask, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + i2, mask=half_mask, other=0.0).to(tl.float32)
        # Adding +0.0 would turn a -0.0 weight into +0.0.
        if weight_offset != 0.0:
            w, w1, w2 = w + weight_offset, w1 + weight_offset, w2 + weight_offset
        rows = rows * inv_rms[:, None]
        x1 = x1 * inv_rms[:, None]
        x2 = x2 * inv_rms[:, None]
        if ROUND_BEFORE_ROPE and DIRECT_FP16_ROUNDING:
            # On gfx950, qk_rmsnorm rounds the final multiply directly to
            # FP16. Use its negative-zero addend to preserve signed zero.
            rows = _amd_fma_to_fp16(rows, w[None, :], -0.0)
            x1 = _amd_fma_to_fp16(x1, w1[None, :], -0.0)
            x2 = _amd_fma_to_fp16(x2, w2[None, :], -0.0)
        else:
            rows = rows * w[None, :]
            x1 = x1 * w1[None, :]
            x2 = x2 * w2[None, :]
            if ROUND_BEFORE_ROPE:
                dtype = src.dtype.element_ty
                rows = rows.to(dtype).to(tl.float32)
                x1 = x1.to(dtype).to(tl.float32)
                x2 = x2.to(dtype).to(tl.float32)
    if half_rotary > 0 and DIRECT_FP16_ROUNDING:
        # On gfx950, embedding.rope rounds the FMA directly to FP16.
        # Fusing more token rows can otherwise introduce an FP32 rounding.
        cos = cos.to(tl.float32)
        o1 = _amd_fma_to_fp16(x1, cos, -x2 * sin)
        o2 = _amd_fma_to_fp16(x2, cos, x1 * sin)
    else:
        # The association the CUDA embedding.rope kernel compiles to.
        o1 = tl.fma(x1, cos, -x2 * sin)
        o2 = tl.fma(x2, cos, x1 * sin)
    return rows, o1, o2, i1, i2, half_mask


@triton.jit
def _gqa_store_tile(
    dst,
    rows,
    o1,
    o2,
    i1,
    i2,
    row_mask,
    half_mask,
    inv_scale,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALED: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    dtype = dst.dtype.element_ty
    if SCALED:
        # A per-tensor scaled FP8 cache holds x / scale, saturated to e4m3's range.
        rows = tl.clamp(rows.to(tl.float32) * inv_scale, -448.0, 448.0)
        o1 = tl.clamp(o1.to(tl.float32) * inv_scale, -448.0, 448.0)
        o2 = tl.clamp(o2.to(tl.float32) * inv_scale, -448.0, 448.0)
    tl.store(
        dst[:, None] + offs[None, :],
        rows.to(dtype),
        mask=row_mask[:, None] & ((offs >= rotary_dim) & (offs < head_dim))[None, :],
    )
    pair_mask = row_mask[:, None] & half_mask[None, :]
    tl.store(dst[:, None] + i1[None, :], o1.to(dtype), mask=pair_mask)
    tl.store(dst[:, None] + i2[None, :], o2.to(dtype), mask=pair_mask)


@triton.jit
def _gqa_rotated_rows(
    rows,
    o1,
    o2,
    half_rotary: tl.constexpr,
    IS_NEOX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    # FP4 scales reduce over consecutive channels of the rotated head.
    if half_rotary > 0:
        pairs = tl.join(o1, o2)
        if IS_NEOX:
            pairs = tl.trans(pairs, (0, 2, 1))
        rotated = pairs.reshape(BLOCK_T, HALF_BLOCK * 2)
        if half_rotary * 2 != BLOCK:
            channels = tl.arange(0, BLOCK)
            source = channels
            if IS_NEOX and half_rotary != HALF_BLOCK:
                source = tl.where(
                    channels < half_rotary,
                    channels,
                    channels + HALF_BLOCK - half_rotary,
                )
            source = tl.broadcast_to(
                (source % (HALF_BLOCK * 2))[None, :], (BLOCK_T, BLOCK)
            )
            rotated = tl.gather(rotated, source, axis=1)
            rotated = tl.where(channels[None, :] < 2 * half_rotary, rotated, rows)
        return rotated
    return rows


@triton.jit
def _gqa_store_fp4_tile(
    rows,
    cache_ptr,
    scale_ptr,
    slot,
    head,
    cache_stride_s,
    cache_stride_h,
    scale_stride_s,
    scale_stride_h,
    head_dim: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
    INLINE_SCALES: tl.constexpr,
    INTERLEAVE_SCALES: tl.constexpr,
):
    packed, scales = _quantize_fp4_kv_rows(rows, BLOCK_T, BLOCK)
    payload = cache_ptr + slot * cache_stride_s + head * cache_stride_h
    payload_columns = tl.arange(0, BLOCK // 2)
    scale_columns = tl.arange(0, BLOCK // 16)
    if INLINE_SCALES:
        scale_dst = payload[:, None] + head_dim // 2 + scale_columns[None, :]
    else:
        scale_head = scale_ptr + head * scale_stride_h
        if INTERLEAVE_SCALES:
            scale_dst = scale_head + _fp4_value_scale_offset(
                slot[:, None], scale_columns[None, :], scale_stride_s, head_dim // 16
            )
        else:
            scale_dst = (
                scale_head + slot[:, None] * scale_stride_s + scale_columns[None, :]
            )
    live = (slot > 0)[:, None]
    tl.store(
        payload[:, None] + payload_columns[None, :],
        packed,
        mask=live & (payload_columns[None, :] < head_dim // 2),
    )
    tl.store(scale_dst, scales, mask=live & (scale_columns[None, :] < head_dim // 16))


# A cache row's alignment in bytes, which vectorizes its writes; the request
# check refuses a cache off it (prologue/checks.py, _misaligned).
_CACHE_ROW_ALIGN_BYTES = tl.constexpr(16)


@triton.jit
def _mxfp4_store_rows(
    data_rows,
    scale_rows,
    x,
    row_mask,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Quantize fp32 rows [BLOCK_T, BLOCK] to MXFP4 and store the packed
    E2M1 bytes and the UE8M0 exponents at their rows."""
    packed, exponent = _mxfp4_encode_rows(x, BLOCK_T, BLOCK)
    offs = tl.arange(0, BLOCK // 2)
    tl.store(data_rows[:, None] + offs[None, :], packed, mask=row_mask[:, None])
    groups = tl.arange(0, BLOCK // 32)
    tl.store(
        scale_rows[:, None] + groups[None, :],
        exponent.to(tl.uint8),
        mask=row_mask[:, None],
    )


# The KV cache pointers are not specialized: Triton keys a binary on whether a
# tensor's storage fits in 2 GB, and the KV arena is sized after startup's
# warm-up (a small probe arena, then the full one). Cache rows are addressed
# from int64 slot offsets, so one binary serves both.
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_rows",
        "positions_stride",
        "k_cache_ptr",
        "v_cache_ptr",
        "k_scale_ptr",
        "v_scale_ptr",
    ],
    do_not_specialize_on_alignment=["positions_ptr", "slots_ptr"],
)
def _gqa_prologue_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    slots_ptr,
    num_tokens,
    num_rows,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    v_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    cos_sin_stride,
    positions_stride,
    k_inv_scale,
    v_inv_scale,
    k_cache_stride_s,
    k_cache_stride_h,
    v_cache_stride_s,
    v_cache_stride_h,
    k_scale_stride_s,
    k_scale_stride_h,
    v_scale_stride_s,
    v_scale_stride_h,
    cache_page_size,
    k_cache_stride_p,
    v_cache_stride_p,
    num_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    weight_offset: tl.constexpr,
    eps: tl.constexpr,
    HAS_NORM: tl.constexpr,
    ROUND_BEFORE_ROPE: tl.constexpr,
    DIRECT_FP16_ROUNDING: tl.constexpr,
    IS_NEOX: tl.constexpr,
    MROPE_ROWS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    RETURN_K: tl.constexpr,
    KV_SCALED: tl.constexpr,
    KV_FP4: tl.constexpr,
    INLINE_FP4_SCALES: tl.constexpr,
    KV_MXFP4: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(
        tl.int64
    )
    row_mask = tokens < num_tokens
    head = tl.program_id(1).to(tl.int64)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    cos = 0.0
    sin = 0.0
    if half_rotary > 0:
        cos, sin = _rope_tables(
            cos_sin_ptr,
            positions_ptr,
            tokens,
            row_mask,
            cos_sin_stride,
            positions_stride,
            half_rotary,
            HALF_BLOCK,
            MROPE_ROWS,
            INTERLEAVED,
            S0,
            S1,
            S2,
        )
    # A pointer tensor yielded from a runtime branch fails to lower on AMD; each head kind builds its own.
    first_token = tl.program_id(0).to(tl.int64) * BLOCK_T
    if head < num_q_heads:
        row_inv_rms = 0.0
        if HAS_NORM and ROUND_BEFORE_ROPE:
            row_inv_rms = _row_inv_rms(
                q_ptr + head * q_stride_h,
                first_token,
                num_tokens,
                q_stride_t,
                head_dim,
                eps,
                BLOCK_T,
                BLOCK,
            )
        rows, o1, o2, i1, i2, half_mask = _gqa_prologue_tile(
            q_ptr + tokens * q_stride_t + head * q_stride_h,
            q_weight_ptr,
            cos,
            sin,
            row_mask,
            row_inv_rms,
            head_dim,
            half_rotary,
            weight_offset,
            eps,
            HAS_NORM,
            ROUND_BEFORE_ROPE,
            DIRECT_FP16_ROUNDING,
            IS_NEOX,
            BLOCK,
            HALF_BLOCK,
        )
        if KV_FP4 and q_out_ptr.dtype.element_ty != q_ptr.dtype.element_ty:
            # Match the activation rounding of the FP4 composite path,
            # before casting to the FP8 reader's query dtype.
            dtype = q_ptr.dtype.element_ty
            rows = rows.to(dtype).to(tl.float32)
            o1 = o1.to(dtype).to(tl.float32)
            o2 = o2.to(dtype).to(tl.float32)
        _gqa_store_tile(
            q_out_ptr + tokens * q_out_stride_t + head * head_dim,
            rows,
            o1,
            o2,
            i1,
            i2,
            row_mask,
            half_mask,
            1.0,
            head_dim,
            2 * half_rotary,
            BLOCK,
            False,
        )
    else:
        kv_head = head - num_q_heads
        row_inv_rms = 0.0
        if HAS_NORM and ROUND_BEFORE_ROPE:
            row_inv_rms = _row_inv_rms(
                k_ptr + kv_head * head_dim,
                first_token,
                num_tokens,
                k_stride_t,
                head_dim,
                eps,
                BLOCK_T,
                BLOCK,
            )
        rows, o1, o2, i1, i2, half_mask = _gqa_prologue_tile(
            k_ptr + tokens * k_stride_t + kv_head * head_dim,
            k_weight_ptr,
            cos,
            sin,
            row_mask,
            row_inv_rms,
            head_dim,
            half_rotary,
            weight_offset,
            eps,
            HAS_NORM,
            ROUND_BEFORE_ROPE,
            DIRECT_FP16_ROUNDING,
            IS_NEOX,
            BLOCK,
            HALF_BLOCK,
        )
        if RETURN_K:
            _gqa_store_tile(
                k_out_ptr + tokens * k_out_stride_t + kv_head * head_dim,
                rows,
                o1,
                o2,
                i1,
                i2,
                row_mask,
                half_mask,
                1.0,
                head_dim,
                2 * half_rotary,
                BLOCK,
                False,
            )
        write_mask = tokens < num_rows
        slot = tl.load(slots_ptr + tokens, mask=write_mask, other=0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = write_mask[:, None] & (offs < head_dim)[None, :]
        value = tl.load(
            v_ptr + (tokens * v_stride_t + kv_head * head_dim)[:, None] + offs[None, :],
            mask=mask,
            other=0,
        )
        if KV_FP4:
            keys = _gqa_rotated_rows(
                rows, o1, o2, half_rotary, IS_NEOX, BLOCK_T, BLOCK, HALF_BLOCK
            )
            _gqa_store_fp4_tile(
                keys.to(k_ptr.dtype.element_ty),
                k_cache_ptr,
                k_scale_ptr,
                slot,
                kv_head,
                k_cache_stride_s,
                k_cache_stride_h,
                k_scale_stride_s,
                k_scale_stride_h,
                head_dim,
                BLOCK_T,
                BLOCK,
                INLINE_FP4_SCALES,
                False,
            )
            _gqa_store_fp4_tile(
                value,
                v_cache_ptr,
                v_scale_ptr,
                slot,
                kv_head,
                v_cache_stride_s,
                v_cache_stride_h,
                v_scale_stride_s,
                v_scale_stride_h,
                head_dim,
                BLOCK_T,
                BLOCK,
                INLINE_FP4_SCALES,
                True,
            )
        elif KV_MXFP4:
            # Whole rotated rows, rounded to the input dtype as an unfused
            # cache write would hold them, then quantized per 32 channels.
            keys = _gqa_rotated_rows(
                rows, o1, o2, half_rotary, IS_NEOX, BLOCK_T, BLOCK, HALF_BLOCK
            )
            page = slot // cache_page_size
            row = slot % cache_page_size
            _mxfp4_store_rows(
                tl.multiple_of(
                    k_cache_ptr
                    + page * k_cache_stride_p
                    + row * k_cache_stride_s
                    + kv_head * k_cache_stride_h,
                    _CACHE_ROW_ALIGN_BYTES,
                ),
                k_scale_ptr
                + page * k_cache_stride_p
                + row * k_scale_stride_s
                + kv_head * k_scale_stride_h,
                keys.to(k_ptr.dtype.element_ty).to(tl.float32),
                write_mask,
                BLOCK_T,
                BLOCK,
            )
            _mxfp4_store_rows(
                tl.multiple_of(
                    v_cache_ptr
                    + page * v_cache_stride_p
                    + row * v_cache_stride_s
                    + kv_head * v_cache_stride_h,
                    _CACHE_ROW_ALIGN_BYTES,
                ),
                v_scale_ptr
                + page * v_cache_stride_p
                + row * v_scale_stride_s
                + kv_head * v_scale_stride_h,
                value.to(tl.float32),
                write_mask,
                BLOCK_T,
                BLOCK,
            )
        else:
            # The request check aligns each dense cache row. State that
            # alignment explicitly because the cache pointers do not specialize.
            k_rows = tl.multiple_of(
                k_cache_ptr
                + (slot // cache_page_size) * k_cache_stride_p
                + (slot % cache_page_size) * k_cache_stride_s
                + kv_head * k_cache_stride_h,
                _CACHE_ROW_ALIGN_BYTES,
            )
            _gqa_store_tile(
                k_rows,
                rows,
                o1,
                o2,
                i1,
                i2,
                write_mask,
                half_mask,
                k_inv_scale,
                head_dim,
                2 * half_rotary,
                BLOCK,
                KV_SCALED,
            )
            v_rows = tl.multiple_of(
                v_cache_ptr
                + (slot // cache_page_size) * v_cache_stride_p
                + (slot % cache_page_size) * v_cache_stride_s
                + kv_head * v_cache_stride_h,
                _CACHE_ROW_ALIGN_BYTES,
            )
            dst = v_rows[:, None] + offs[None, :]
            if KV_SCALED:
                value = tl.clamp(value.to(tl.float32) * v_inv_scale, -448.0, 448.0)
            tl.store(dst, value.to(dst.dtype.element_ty), mask=mask)


@gluon.jit
def _gqa_fp4_norm_rotate(
    src,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    tokens,
    ch,
    live,
    cos_sin_stride,
    positions_stride,
    HEAD_DIM: gl.constexpr,
    BLOCK_T: gl.constexpr,
    HALF_ROTARY: gl.constexpr,
    WEIGHT_OFFSET: gl.constexpr,
    EPS: gl.constexpr,
    IS_NEOX: gl.constexpr,
    MROPE_ROWS: gl.constexpr,
    INTERLEAVED: gl.constexpr,
    S0: gl.constexpr,
    S1: gl.constexpr,
    S2: gl.constexpr,
):
    x = gl.load(src[:, None] + ch[None, :], mask=live[:, None], other=0).to(gl.float32)
    w = gl.load(weight_ptr + ch).to(gl.float32)
    if WEIGHT_OFFSET != 0.0:
        w += WEIGHT_OFFSET
    # The reference first sums pairs within lanes, then reduces lanes in
    # four independent warp groups. Here those groups live in registers.
    a, b = gl.split(gl.reshape(x * x, (BLOCK_T, 4, 32, 2)))
    warp_sums = gl.sum(a + b, 2)
    even, odd = gl.split(gl.reshape(warp_sums, (BLOCK_T, 2, 2)))
    norm_sum = gl.convert_layout(gl.sum(even, 1) + gl.sum(odd, 1), live.type.layout)
    inv_rms = gl.rsqrt(norm_sum / HEAD_DIM + EPS)
    dtype: gl.constexpr = src.dtype.element_ty
    normalized = (x * inv_rms[:, None] * w[None, :]).to(dtype)
    if HALF_ROTARY > 0:
        if IS_NEOX:
            pair = ch % HALF_ROTARY
            first = ch < HALF_ROTARY
            partner = gl.where(first, ch + HALF_ROTARY, ch - HALF_ROTARY)
        else:
            pair = ch // 2
            first = ch % 2 == 0
            partner = ch ^ 1
        rotary_mask = ch < 2 * HALF_ROTARY
        other = gl.load(
            src[:, None] + partner[None, :],
            mask=live[:, None] & rotary_mask[None, :],
            other=0,
        ).to(gl.float32)
        other_weight = gl.load(weight_ptr + partner, mask=rotary_mask, other=0).to(
            gl.float32
        )
        if WEIGHT_OFFSET != 0.0:
            other_weight += WEIGHT_OFFSET
        other = (
            (other * inv_rms[:, None] * other_weight[None, :]).to(dtype).to(gl.float32)
        )
        mask = live[:, None] & rotary_mask[None, :]
        if MROPE_ROWS:
            if INTERLEAVED:
                row = gl.where((pair % 3 == 1) & (pair < 3 * S1), 1, 0)
                row = gl.where((pair % 3 == 2) & (pair < 3 * S2), 2, row)
            else:
                row = gl.where(pair < S0, 0, gl.where(pair < S0 + S1, 1, 2))
            position = gl.load(
                positions_ptr
                + row[None, :].to(gl.int64) * positions_stride
                + tokens[:, None],
                mask=mask,
                other=0,
            )
        else:
            position = gl.load(positions_ptr + tokens, mask=live, other=0)[:, None]
        trig = cos_sin_ptr + position.to(gl.int64) * cos_sin_stride + pair[None, :]
        cos = gl.load(trig, mask=mask, other=0)
        sin = gl.load(trig + HALF_ROTARY, mask=mask, other=0)
        term = other * sin
        rotated = gl.fma(
            normalized.to(gl.float32), cos, gl.where(first[None, :], -term, term)
        )
        return gl.where(rotary_mask[None, :], rotated.to(dtype), normalized)
    return normalized


@gluon.jit
def _gqa_fp4_quantize_store(
    x,
    cache_ptr,
    scale_ptr,
    slot,
    head,
    cache_stride_s,
    cache_stride_h,
    scale_stride_s,
    scale_stride_h,
    L: gl.constexpr,
    BLOCK_T: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    INLINE_SCALES: gl.constexpr,
    INTERLEAVE_SCALES: gl.constexpr,
):
    blocks = gl.reshape(x.to(gl.float32), (BLOCK_T * (HEAD_DIM // 16), 16))
    absolute = gl.abs(blocks)
    amax = gl.max(gl.where(absolute == absolute, absolute, float("inf")), 1)
    scale = gl.minimum(gl.maximum(gl.div_rn(amax, 6.0), 2**-9), 448).to(gl.float8e4nv)
    scale_byte = gl.where(
        amax < float("inf"), scale.to(gl.uint8, bitcast=True), 127
    ).to(gl.uint8)
    normalized = gl.div_rn(blocks, scale.to(gl.float32)[:, None])
    lo, hi = gl.split(gl.reshape(normalized, (BLOCK_T, HEAD_DIM // 2, 2)))
    packed = gl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
        "=r,f,f",
        [lo, hi],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )
    # The software codec keeps only the normalized sign for a NaN channel.
    lo_bits = lo.to(gl.int32, bitcast=True)
    hi_bits = hi.to(gl.int32, bitcast=True)
    packed = gl.where(lo == lo, packed, (packed & 0xF0) | ((lo_bits >> 28) & 8))
    packed = gl.where(hi == hi, packed, (packed & 0x0F) | ((hi_bits >> 24) & 0x80))
    payload = cache_ptr + slot * cache_stride_s + head * cache_stride_h
    payload_ch = gl.arange(0, HEAD_DIM // 2, layout=gl.SliceLayout(0, L))
    gl.store(
        payload[:, None] + payload_ch[None, :],
        gl.convert_layout(packed.to(gl.uint8), L),
        mask=(slot > 0)[:, None],
    )
    scales = gl.convert_layout(gl.reshape(scale_byte, (BLOCK_T, HEAD_DIM // 16)), L)
    scale_ch = gl.arange(0, HEAD_DIM // 16, layout=gl.SliceLayout(0, L))
    if INLINE_SCALES:
        dst = payload[:, None] + HEAD_DIM // 2 + scale_ch[None, :]
    else:
        if INTERLEAVE_SCALES:
            group_byte = scale_ch[None, :] * 4 + slot[:, None] % 4
            scale_offset = (
                slot[:, None] // 4 * 4 + group_byte // (HEAD_DIM // 16)
            ) * scale_stride_s + group_byte % (HEAD_DIM // 16)
        else:
            scale_offset = slot[:, None] * scale_stride_s + scale_ch[None, :]
        dst = scale_ptr + head * scale_stride_h + scale_offset
    gl.store(dst, scales, mask=(slot > 0)[:, None])


@gluon.jit(
    do_not_specialize=[
        "num_tokens",
        "num_rows",
        "positions_stride",
        "k_cache_ptr",
        "v_cache_ptr",
        "k_scale_ptr",
        "v_scale_ptr",
    ],
    do_not_specialize_on_alignment=["positions_ptr", "slots_ptr"],
)
def _gqa_prologue_fp4_parallel_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    slots_ptr,
    num_tokens,
    num_rows,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    v_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    cos_sin_stride,
    positions_stride,
    k_inv_scale,
    v_inv_scale,
    k_cache_stride_s,
    k_cache_stride_h,
    v_cache_stride_s,
    v_cache_stride_h,
    k_scale_stride_s,
    k_scale_stride_h,
    v_scale_stride_s,
    v_scale_stride_h,
    cache_page_size,
    k_cache_stride_p,
    v_cache_stride_p,
    num_q_heads: gl.constexpr,
    head_dim: gl.constexpr,
    half_rotary: gl.constexpr,
    weight_offset: gl.constexpr,
    eps: gl.constexpr,
    HAS_NORM: gl.constexpr,
    ROUND_BEFORE_ROPE: gl.constexpr,
    IS_NEOX: gl.constexpr,
    MROPE_ROWS: gl.constexpr,
    INTERLEAVED: gl.constexpr,
    S0: gl.constexpr,
    S1: gl.constexpr,
    S2: gl.constexpr,
    RETURN_K: gl.constexpr,
    KV_SCALED: gl.constexpr,
    KV_FP4: gl.constexpr,
    INLINE_FP4_SCALES: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK: gl.constexpr,
    HALF_BLOCK: gl.constexpr,
    ENABLE_PDL: gl.constexpr,
):
    # Each warp handles independent token rows. Groups of 64 channels
    # stay within the warp, with the reference inter-group order in registers.
    L: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
    tokens = gl.program_id(0).to(gl.int64) * BLOCK_T + gl.arange(
        0, BLOCK_T, layout=gl.SliceLayout(1, L)
    )
    ch = gl.arange(0, head_dim, layout=gl.SliceLayout(0, L))
    live = tokens < num_tokens
    head = gl.program_id(1).to(gl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if head < num_q_heads:
        q = _gqa_fp4_norm_rotate(
            q_ptr + tokens * q_stride_t + head * q_stride_h,
            q_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            tokens,
            ch,
            live,
            cos_sin_stride,
            positions_stride,
            head_dim,
            BLOCK_T,
            half_rotary,
            weight_offset,
            eps,
            IS_NEOX,
            MROPE_ROWS,
            INTERLEAVED,
            S0,
            S1,
            S2,
        )
        dst = q_out_ptr + tokens * q_out_stride_t + head * head_dim
        gl.store(dst[:, None] + ch[None, :], q, mask=live[:, None])
    else:
        kv_head = head - num_q_heads
        k = _gqa_fp4_norm_rotate(
            k_ptr + tokens * k_stride_t + kv_head * head_dim,
            k_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            tokens,
            ch,
            live,
            cos_sin_stride,
            positions_stride,
            head_dim,
            BLOCK_T,
            half_rotary,
            weight_offset,
            eps,
            IS_NEOX,
            MROPE_ROWS,
            INTERLEAVED,
            S0,
            S1,
            S2,
        )
        if RETURN_K:
            dst = k_out_ptr + tokens * k_out_stride_t + kv_head * head_dim
            gl.store(dst[:, None] + ch[None, :], k, mask=live[:, None])
        write = tokens < num_rows
        slot = gl.load(slots_ptr + tokens, mask=write, other=0).to(gl.int64)
        v = gl.load(
            v_ptr + (tokens * v_stride_t + kv_head * head_dim)[:, None] + ch[None, :],
            mask=write[:, None],
            other=0,
        )
        _gqa_fp4_quantize_store(
            k,
            k_cache_ptr,
            k_scale_ptr,
            slot,
            kv_head,
            k_cache_stride_s,
            k_cache_stride_h,
            k_scale_stride_s,
            k_scale_stride_h,
            L,
            BLOCK_T,
            head_dim,
            INLINE_FP4_SCALES,
            False,
        )
        _gqa_fp4_quantize_store(
            v,
            v_cache_ptr,
            v_scale_ptr,
            slot,
            kv_head,
            v_cache_stride_s,
            v_cache_stride_h,
            v_scale_stride_s,
            v_scale_stride_h,
            L,
            BLOCK_T,
            head_dim,
            INLINE_FP4_SCALES,
            True,
        )


def _block_tokens(num_tokens: int, block: int) -> int:
    """Tokens per program: at least four; 512 elements at decode sizes, 2048 past 256 tokens."""
    elements = 512 if num_tokens <= 64 else 1024 if num_tokens <= 256 else 2048
    return max(4, elements // block)


@register_kernel(
    "attention",
    "gqa_prologue",
    name="triton_gqa_prologue",
    solution="triton",
    features=frozenset({"materialized_qk_norm"}),
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    traits={
        "has_norm": BOOLS,
        "relative_norm": frozenset({False}),
        "kv_conv": frozenset({"none"}),
        "kv_format": frozenset({"native", "fp8", "fp8_per_tensor", "fp4"}),
        "kv_convert": BOOLS,
        "mrope": BOOLS,
        "partial_rotary": BOOLS,
        "return_kv": BOOLS,
        "rope_style": ROPE_STYLES,
    },
)
def triton_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    return _triton_gqa_prologue(
        q, k, v, norm, rotary, cache, query_dtype, return_kv, enable_pdl
    )


@register_kernel(
    "attention",
    "gqa_prologue",
    name="triton_mxfp4_gqa_prologue",
    solution="triton",
    features=frozenset({"materialized_qk_norm"}),
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    traits={
        "has_norm": BOOLS,
        "relative_norm": frozenset({False}),
        "kv_conv": frozenset({"none"}),
        "kv_format": frozenset({"mxfp4"}),
        "kv_convert": frozenset({False}),
        "mrope": BOOLS,
        # Whole rows quantize in one block; a partially rotated row is not
        # assembled.
        "partial_rotary": frozenset({False}),
        "return_kv": BOOLS,
        "rope_style": ROPE_STYLES,
    },
)
def triton_mxfp4_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    """The prologue with the MXFP4 quantization of its K/V rows fused into
    the cache write: the bytes of the unfused prologue's rows quantized."""
    return _triton_gqa_prologue(
        q, k, v, norm, rotary, cache, query_dtype, return_kv, enable_pdl
    )


def _triton_gqa_prologue(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    cache_format = cache.format
    fp4 = cache_format is KVCacheFormat.FP4
    mxfp4 = cache_format is KVCacheFormat.MXFP4
    platform = current_platform()
    # A query to convert takes the copying path even when prepared.
    prepared = (
        platform.is_cdna4
        and not fp4
        and norm is None
        and rotary is None
        and query_dtype == q.dtype
    )
    num_tokens = q.shape[0]
    num_kv_heads, head_dim = cache.k_cache.shape[-2], cache.head_dim
    num_q_heads = q.shape[1:].numel() // head_dim
    q_out = (
        q.flatten(1)
        if prepared
        else torch.empty(
            (num_tokens, num_q_heads * head_dim), dtype=query_dtype, device=q.device
        )
    )
    k_out = (
        k
        if prepared
        else (
            torch.empty(
                (num_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
            )
            if return_kv
            else q_out
        )
    )
    if prepared:
        # Prepared rows with flat heads need no Q/K copy. Only the slotted
        # KV heads need a cache write.
        num_q_heads = 0
        num_tokens = cache.slots.numel()
    if num_tokens > 0:
        half_rotary = 0 if rotary is None else rotary.rotary_dim // 2
        positions = cache.slots if rotary is None else rotary.positions
        mrope = None if rotary is None else rotary.mrope
        mrope_rows = positions.ndim == 2
        s0, s1, s2 = mrope.section if mrope_rows else (0, 0, 0)
        block_t = _block_tokens(num_tokens, triton.next_power_of_2(head_dim))
        scales = cache.scales if cache_format is KVCacheFormat.FP8_PER_TENSOR else None
        # FP4 and MXFP4 caches carry separate scale planes (inline FP4 rows
        # have none).
        scaled_planes = (fp4 or mxfp4) and cache.scales is not None
        k_scale = cache.scales.k if scaled_planes else None
        v_scale = cache.scales.v if scaled_planes else None
        # The warp reduction reproduces the four 64-channel groups of the
        # aligned D256 reference RMSNorm. At prefill widths, each lane can
        # reuse its pairs across steps without serial CTA reductions.
        parallel = (
            fp4
            and norm is not None
            and num_tokens > 256
            and head_dim == 256
            and query_dtype == q.dtype
            and platform.is_nvidia
            and platform.arch_version.major == 10
            and all(x.data_ptr() % 4 == 0 and x.stride(0) % 2 == 0 for x in (q, k))
            and (q.dim() != 3 or q.stride(1) % 2 == 0)
        )
        kernel = _gqa_prologue_fp4_parallel_kernel if parallel else _gqa_prologue_kernel
        launch_options = {"launch_pdl": True} if enable_pdl else {}
        if not parallel:
            launch_options["DIRECT_FP16_ROUNDING"] = (
                fp4 and platform.is_cdna4 and q.dtype == torch.float16
            )
            launch_options["KV_MXFP4"] = mxfp4
        kernel_launcher(
            kernel,
            (triton.cdiv(num_tokens, block_t), num_q_heads + num_kv_heads),
        )(
            q,
            k,
            v,
            q_out,
            k_out,
            q if norm is None else norm.q_weight,
            k if norm is None else norm.k_weight,
            q if rotary is None else rotary.cos_sin_cache,
            positions,
            cache.k_cache,
            cache.v_cache,
            k_scale,
            v_scale,
            cache.slots,
            num_tokens,
            cache.slots.numel(),
            q.stride(0),
            q.stride(1) if q.dim() == 3 else head_dim,
            k.stride(0),
            v.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            0 if rotary is None else rotary.cos_sin_cache.stride(0),
            positions.stride(0) if mrope_rows else 0,
            1.0 if scales is None else 1.0 / scales.k,
            1.0 if scales is None else 1.0 / scales.v,
            cache.k_cache.stride(-3),
            cache.k_cache.stride(-2),
            cache.v_cache.stride(-3),
            cache.v_cache.stride(-2),
            k_scale.stride(-3) if k_scale is not None else 0,
            k_scale.stride(-2) if k_scale is not None else 0,
            v_scale.stride(-3) if v_scale is not None else 0,
            v_scale.stride(-2) if v_scale is not None else 0,
            cache.k_cache.shape[1] if cache.k_cache.ndim == 4 else 1,
            cache.k_cache.stride(0),
            cache.v_cache.stride(0),
            num_q_heads,
            head_dim,
            half_rotary,
            0.0 if norm is None else norm.weight_offset,
            0.0 if norm is None else norm.eps,
            HAS_NORM=norm is not None,
            ROUND_BEFORE_ROPE=norm is not None and (norm.round_before_rope or fp4),
            IS_NEOX=rotary is not None and rotary.style is RopeStyle.NEOX,
            MROPE_ROWS=mrope_rows,
            INTERLEAVED=mrope_rows and mrope.interleaved,
            S0=s0,
            S1=s1,
            S2=s2,
            RETURN_K=return_kv and not prepared,
            KV_SCALED=scales is not None,
            KV_FP4=fp4,
            INLINE_FP4_SCALES=fp4 and k_scale is None,
            BLOCK_T=block_t,
            BLOCK=triton.next_power_of_2(head_dim),
            HALF_BLOCK=max(triton.next_power_of_2(half_rotary), 1),
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **launch_options,
        )
    return GQAPrologueOutput(
        q=q_out, k=k_out if return_kv else None, v=v if return_kv else None
    )


@register_kernel(
    "attention",
    "mla_prologue",
    name="triton_mla_prologue",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("query",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    traits={
        "token_heads_max": frozenset({_MLA_MAX_TOKEN_HEADS}),
        "expanded": frozenset({False}),
        "full_write": frozenset({True}),
        "kv_format": frozenset({"native", "fp8"}),
        "kv_convert": BOOLS,
        "rope_style": ROPE_STYLES,
        "sanitize": BOOLS,
        # The fused kernel writes the cache; the store-less form is the
        # composite's.
        "store": frozenset({True}),
    },
)
def triton_mla_prologue(
    *,
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    expanded: None,
    rotary: Rotary | None,
    cache: LatentKVCache,
    enable_pdl: bool,
) -> MLAPrologueOutput:
    del expanded
    rank = latent_cache.shape[-1] - q_pe.shape[-1]
    latent = latent_cache.unsqueeze(1)
    cos_sin_cache = None if rotary is None else rotary.cos_sin_cache
    is_neox = rotary is not None and rotary.style is RopeStyle.NEOX
    fp8 = cache.format is KVCacheFormat.FP8
    out = (
        torch.empty(query.shape, dtype=torch.float8_e4m3fn, device=query.device)
        if fp8
        else query
    )
    apply_rope_mla_set_kv_buffer_triton(
        # NoPE never reads positions; the launch only takes their length and dtype.
        positions=cache.slots if rotary is None else rotary.positions,
        q_rope=q_pe,
        k_rope=latent[..., rank:],
        cos_sin_cache=cos_sin_cache,
        is_neox=is_neox,
        fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
            k_nope=latent[..., :rank],
            kv_buffer=cache.kv_cache.squeeze(-2),
            cache_loc=cache.slots,
            q_nope=query[..., :rank] if fp8 else None,
            sanitize=cache.sanitize,
            write_mask=cache.write_mask,
        ),
        q_rope_out=out if fp8 else query[..., rank:],
        enable_pdl=enable_pdl,
    )
    return MLAPrologueOutput(query=out, key=None, value=None)


@register_kernel(
    "attention",
    "mla_prologue",
    name="triton_fp8_nope_mla_prologue",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("query",), "dense", {torch.float8_e4m3fn}),
    priority=Priority.PERFORMANT,
    traits={
        "expanded": frozenset({False}),
        "full_write": BOOLS,
        "kv_format": frozenset({"fp8"}),
        "kv_convert": BOOLS,
        "rope_style": frozenset({"none"}),
        "sanitize": BOOLS,
        "store": frozenset({True}),
    },
)
def triton_fp8_nope_mla_prologue(
    *,
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    expanded: None,
    rotary: None,
    cache: LatentKVCache,
    enable_pdl: bool,
) -> MLAPrologueOutput:
    """Complete the FP8 query tail and write latent KV in one row-parallel launch."""
    from tokenspeed_kernel.ops.attention.prologue._triton.mla_nope import (
        complete_query_and_store,
    )

    query = complete_query_and_store(
        query, q_pe, latent_cache, cache, enable_pdl=enable_pdl
    )
    return MLAPrologueOutput(query=query, key=None, value=None)


@register_kernel(
    "attention",
    "gqa_prologue",
    name="triton_relative_gqa_prologue",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    traits={
        "has_norm": frozenset({False}),
        "relative_norm": frozenset({True}),
        "kv_conv": frozenset({"none", "decode"}),
        "kv_format": frozenset({"native", "mxfp8"}),
        "kv_convert": frozenset({False}),
        "mrope": frozenset({False}),
        "partial_rotary": frozenset({False}),
        "return_kv": BOOLS,
        "rope_style": frozenset({"none"}),
    },
)
def triton_relative_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: RelativeHeadNorm,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    """Relative attention's head steps and the K/V store in one launch
    (``rel_mha_head_norms``'s kernel): the bits of the composite's head
    steps followed by its cache store. The query is stored in ``q``'s dtype;
    another ``query_dtype`` is converted after the launch."""
    # The relative-attention kernels import the prologue's types.
    from tokenspeed_kernel.ops.attention.rmha._triton.head_norms import (
        relative_head_prologue,
    )

    assert rotary is None and enable_pdl == pdl_enabled()
    out = relative_head_prologue(q, k, v, norm, cache, return_kv)
    if query_dtype != out.q.dtype:
        out = replace(out, q=out.q.to(query_dtype))
    return out


def _gqa_warmup_variants(args):
    """BLOCK_T warmup buckets mirroring _block_tokens' element sizes, for both RETURN_K values."""
    block_tokens = tuple(
        sorted({max(4, elements // args["BLOCK"]) for elements in (512, 1024, 2048)})
    )
    return ({"BLOCK_T": block_tokens, "RETURN_K": (False, True)},)


register_triton_warmup(_gqa_prologue_kernel, variants=_gqa_warmup_variants)


def _gqa_fp4_parallel_warmup_variants(args):
    """Compile both query-only and K/V-returning calls for the prefill tile."""
    return ({"RETURN_K": (False, True)},)


register_triton_warmup(
    _gqa_prologue_fp4_parallel_kernel, variants=_gqa_fp4_parallel_warmup_variants
)
