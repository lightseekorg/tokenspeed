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

"""Activation quantization: per-tensor FP8 and dynamic MXFP4 with
CDNA4-swizzled e8m0 block scales (optionally fused with routed gather)."""

from __future__ import annotations

from typing import Any, Optional

import torch
from tokenspeed_kernel_amd._triton import tl, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch
from tokenspeed_kernel_amd.ops.gfx950.moe._common import (
    RaggedTensorMetadata,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
    _ALIGN_K_SCALE_SWIZZLE,
    _NON_K_PRESHUFFLE_BLOCK_SIZE,
    _as_int32,
    _make_dummy,
    _ragged_scale_block_offs,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
    MXFP4_BLOCK,
    empty_swizzled_cdna4_mxfp4_scale,
    is_swizzled_cdna4_mxfp4_scale,
)

_MXFP4_QUANT_TILED_MIN_ROWS = 128


_MXFP4_QUANT_TILED_BLOCK_M = 32


_MXFP4_QUANT_TILED_BLOCK_K_SCALE = 32


@triton.jit
def _mxfp4_quantize_block(x):
    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1
    amax = tl.max(tl.abs(x), axis=0)
    amax = amax.to(tl.int32, bitcast=True)
    amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(tl.float32, bitcast=True)
    scale_e8m0_unbiased = tl.log2(amax).floor() - 2
    scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)
    # Add the bias before narrowing: the unbiased exponent is negative for
    # small blocks, and converting a negative float to uint8 is undefined.
    scale_byte = (scale_e8m0_unbiased + 127).to(tl.uint8)
    qx = x * tl.exp2(-scale_e8m0_unbiased)
    qx = qx.to(tl.uint32, bitcast=True)

    sign = qx & 0x80000000
    qx = qx ^ sign
    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    denorm_exp: tl.constexpr = (127 - 1) + (23 - 1) + 1
    denorm_mask_int: tl.constexpr = denorm_exp << 23
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)
    denormal_x = qx_fp32 + denorm_mask_float
    denormal_x = denormal_x.to(tl.uint32, bitcast=True)
    denormal_x -= denorm_mask_int
    denormal_x = denormal_x.to(tl.uint8)

    normal_x = qx
    mant_odd = (normal_x >> (23 - 1)) & 1
    normal_x += 0xC11FFFFF
    normal_x += mant_odd
    normal_x = normal_x >> (23 - 1)
    normal_x = normal_x.to(tl.uint8)

    e2m1 = tl.full(x.shape, 0x7, dtype=tl.uint8)
    e2m1 = tl.where(normal_mask, normal_x, e2m1)
    e2m1 = tl.where(denormal_mask, denormal_x, e2m1)
    sign_lp = sign >> (23 + 8 - 1 - 2)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1 = e2m1 | sign_lp
    e2m1 = tl.reshape(e2m1, [16, 2])
    evens, odds = tl.split(e2m1)
    return evens | (odds << 4), scale_byte


@triton.jit
def _mxfp4_quantize_blocks(x):
    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1
    amax = tl.max(tl.abs(x), axis=2)
    amax = amax.to(tl.int32, bitcast=True)
    amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(tl.float32, bitcast=True)
    scale_e8m0_unbiased = tl.log2(amax).floor() - 2
    scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)
    # Add the bias before narrowing: the unbiased exponent is negative for
    # small blocks, and converting a negative float to uint8 is undefined.
    scale_byte = (scale_e8m0_unbiased + 127).to(tl.uint8)
    qx = x * tl.expand_dims(tl.exp2(-scale_e8m0_unbiased), 2)
    qx = qx.to(tl.uint32, bitcast=True)

    sign = qx & 0x80000000
    qx = qx ^ sign
    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    denorm_exp: tl.constexpr = (127 - 1) + (23 - 1) + 1
    denorm_mask_int: tl.constexpr = denorm_exp << 23
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)
    denormal_x = qx_fp32 + denorm_mask_float
    denormal_x = denormal_x.to(tl.uint32, bitcast=True)
    denormal_x -= denorm_mask_int
    denormal_x = denormal_x.to(tl.uint8)

    normal_x = qx
    mant_odd = (normal_x >> (23 - 1)) & 1
    normal_x += 0xC11FFFFF
    normal_x += mant_odd
    normal_x = normal_x >> (23 - 1)
    normal_x = normal_x.to(tl.uint8)

    e2m1 = tl.full(x.shape, 0x7, dtype=tl.uint8)
    e2m1 = tl.where(normal_mask, normal_x, e2m1)
    e2m1 = tl.where(denormal_mask, denormal_x, e2m1)
    sign_lp = sign >> (23 + 8 - 1 - 2)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1 = e2m1 | sign_lp
    e2m1 = tl.reshape(e2m1, [x.shape[0], x.shape[1], 16, 2])
    evens, odds = tl.split(e2m1)
    return evens | (odds << 4), scale_byte


@triton.jit
def _mxfp4_quantize_cdna4_scale_kernel(
    x_ptr,
    gather_ptr,
    slice_offs_ptr,
    scale_block_offs_ptr,
    out_ptr,
    scale_ptr,
    x_row_stride,
    out_row_stride,
    scale_stride_kswizzled,
    scale_stride_mblock,
    # The token row count follows the batch; runtime so every batch shape
    # shares one binary.
    M,
    K_SCALE: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    HAS_PADDED_SCALE_ROWS: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    EXPERT_SEARCH_STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    M_SWIZZLE: tl.constexpr,
    K_SWIZZLE: tl.constexpr,
):
    out_m = tl.program_id(0)
    k_group = tl.program_id(1)
    row_in_range = out_m < M
    if HAS_PADDED_SCALE_ROWS:
        # Under HIP/CUDA-graph replay the grid is captured for the padded row
        # count M, but the route kernel only writes gather indices + ragged
        # metadata for gates that map to a valid expert (mask=valid). The final
        # slice_offs entry is that valid row count; rows at/after it are padding
        # whose gather index and scale are never consumed downstream. Their
        # metadata is uninitialised, so the expert binary search overshoots and
        # produces an out-of-bounds scale store. Skip them.
        n_valid_rows = tl.load(slice_offs_ptr + N_EXPERTS)
        row_in_range = row_in_range & (out_m < n_valid_rows)
    valid = row_in_range & (k_group < K_SCALE)
    src_m = out_m
    if HAS_GATHER:
        src_m = tl.load(gather_ptr + out_m, mask=row_in_range, other=0)

    offs_k = k_group * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(
        x_ptr + src_m * x_row_stride + offs_k,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    packed, scale_byte = _mxfp4_quantize_block(x)
    scale_byte = tl.where(valid, scale_byte, 0)

    pack_idx = tl.arange(0, 16)
    tl.store(
        out_ptr + out_m * out_row_stride + k_group * 16 + pack_idx,
        packed,
        mask=valid,
    )

    scale_m = out_m
    if HAS_PADDED_SCALE_ROWS:
        search_m = tl.minimum(out_m, M - 1)
        lo = tl.full((), 0, tl.int32)
        hi = tl.full((), N_EXPERTS, tl.int32)
        for _ in range(EXPERT_SEARCH_STEPS):
            mid = (lo + hi) // 2
            end = tl.load(slice_offs_ptr + mid + 1)
            go_left = search_m < end
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        # Clamp to a valid expert index. For in-range rows the search never
        # exceeds N_EXPERTS-1; the clamp only guards padding rows (masked off
        # above) against an out-of-bounds slice_offs/scale_block_offs read.
        expert = tl.minimum(lo, N_EXPERTS - 1)
        compact_base = tl.load(slice_offs_ptr + expert)
        scale_block_base = tl.load(scale_block_offs_ptr + expert)
        scale_m = scale_block_base * M_SWIZZLE + (out_m - compact_base)

    m_in_block = scale_m % M_SWIZZLE
    m_hi = m_in_block // 16
    m_lo = m_in_block % 16
    k_block = k_group // K_SWIZZLE
    k_in_block = k_group % K_SWIZZLE
    k_hi = k_in_block // 4
    k_lo = k_in_block % 4
    swizzled_k = (((k_block * 4 + k_lo) * 16 + m_lo) * 2 + k_hi) * 2 + m_hi
    m_block = scale_m // M_SWIZZLE
    tl.store(
        scale_ptr + swizzled_k * scale_stride_kswizzled + m_block * scale_stride_mblock,
        scale_byte,
        mask=valid,
    )


@cached_launch
@triton.jit
def _mxfp4_quantize_cdna4_scale_tiled_kernel(
    x_ptr,
    gather_ptr,
    slice_offs_ptr,
    scale_block_offs_ptr,
    out_ptr,
    scale_ptr,
    x_row_stride,
    out_row_stride,
    scale_stride_kswizzled,
    scale_stride_mblock,
    # The token row count follows the batch; runtime so every batch shape
    # shares one binary.
    M,
    K_SCALE: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    HAS_PADDED_SCALE_ROWS: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    EXPERT_SEARCH_STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    M_SWIZZLE: tl.constexpr,
    K_SWIZZLE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K_SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_ks = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_ks = pid_ks * BLOCK_K_SCALE + tl.arange(0, BLOCK_K_SCALE)
    offs_block = tl.arange(0, BLOCK_SIZE)
    valid_m = offs_m < M
    if HAS_PADDED_SCALE_ROWS:
        # See scalar kernel: skip padded rows beyond the valid routed-row count
        # (slice_offs[N_EXPERTS]); their gather index / metadata are
        # uninitialised under graph-replay and drive out-of-bounds stores.
        n_valid_rows = tl.load(slice_offs_ptr + N_EXPERTS)
        valid_m = valid_m & (offs_m < n_valid_rows)
    valid_ks = offs_ks < K_SCALE

    src_m = offs_m
    if HAS_GATHER:
        src_m = tl.load(gather_ptr + offs_m, mask=valid_m, other=0)

    src_m_e = tl.expand_dims(tl.expand_dims(src_m, 1), 2)
    offs_ks_e = tl.expand_dims(tl.expand_dims(offs_ks, 0), 2)
    offs_block_e = tl.expand_dims(tl.expand_dims(offs_block, 0), 0)
    valid = tl.expand_dims(tl.expand_dims(valid_m, 1), 2) & tl.expand_dims(
        tl.expand_dims(valid_ks, 0), 2
    )
    x = tl.load(
        x_ptr + src_m_e * x_row_stride + offs_ks_e * BLOCK_SIZE + offs_block_e,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    packed, scale_byte = _mxfp4_quantize_blocks(x)

    pack_idx = tl.arange(0, 16)
    out_m_e = tl.expand_dims(tl.expand_dims(offs_m, 1), 2)
    out_ks_e = tl.expand_dims(tl.expand_dims(offs_ks, 0), 2)
    pack_idx_e = tl.expand_dims(tl.expand_dims(pack_idx, 0), 0)
    out_mask = tl.expand_dims(tl.expand_dims(valid_m, 1), 2) & tl.expand_dims(
        tl.expand_dims(valid_ks, 0), 2
    )
    tl.store(
        out_ptr + out_m_e * out_row_stride + out_ks_e * 16 + pack_idx_e,
        packed,
        mask=out_mask,
    )

    scale_m = offs_m
    if HAS_PADDED_SCALE_ROWS:
        search_m = tl.minimum(offs_m, M - 1)
        lo = tl.full((BLOCK_M,), 0, tl.int32)
        hi = tl.full((BLOCK_M,), N_EXPERTS, tl.int32)
        for _ in range(EXPERT_SEARCH_STEPS):
            mid = (lo + hi) // 2
            end = tl.load(slice_offs_ptr + mid + 1)
            go_left = search_m < end
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        # Clamp to a valid expert index (guards padding rows masked off above).
        expert = tl.minimum(lo, N_EXPERTS - 1)
        compact_base = tl.load(slice_offs_ptr + expert)
        scale_block_base = tl.load(scale_block_offs_ptr + expert)
        scale_m = scale_block_base * M_SWIZZLE + (offs_m - compact_base)

    m_in_block = scale_m % M_SWIZZLE
    m_hi = m_in_block // 16
    m_lo = m_in_block % 16
    k_block = offs_ks // K_SWIZZLE
    k_in_block = offs_ks % K_SWIZZLE
    k_hi = k_in_block // 4
    k_lo = k_in_block % 4
    swizzled_k = (
        ((k_block * 4 + k_lo) * 16 + tl.expand_dims(m_lo, 1)) * 2 + k_hi
    ) * 2 + tl.expand_dims(m_hi, 1)
    m_block = scale_m // M_SWIZZLE
    scale_mask = tl.expand_dims(valid_m, 1) & tl.expand_dims(valid_ks, 0)
    tl.store(
        scale_ptr
        + swizzled_k * scale_stride_kswizzled
        + tl.expand_dims(m_block, 1) * scale_stride_mblock,
        scale_byte,
        mask=scale_mask,
    )


def _sorted_scale_launch_metadata(grid, kernel, args):
    """Report the sorted-scale quantize's traffic to Proton.

    Token rows are read once and written as E2M1 codes; every route reads its
    rank and writes one row of scales; ZERO_OUT also writes the output rows.
    """
    m = args["M"]
    k = args["K_SCALE"] * 32
    row_bytes = k * args["x_ptr"].element_size()
    routes = m * args["TOPK"]
    return {
        "name": kernel.name,
        "bytes": m * (row_bytes + k // 2)
        + routes * (4 + k // 32)
        + (m * row_bytes if args["ZERO_OUT"] else 0),
    }


@triton.jit(
    launch_metadata=_sorted_scale_launch_metadata,
    do_not_specialize=["M", "token_programs", "ZERO_OUT"],
)
def _mxfp4_quantize_sorted_scale_kernel(
    x_ptr,
    out_ptr,
    route_rank_ptr,
    sorted_ids_ptr,
    num_valid_ids_ptr,
    scale_ptr,
    zero_ptr,
    x_row_stride,
    out_row_stride,
    zero_row_stride,
    scale_mblock_stride,
    # The token row count follows the batch; runtime so every batch shape
    # shares one binary.
    M,
    token_programs,
    # Whether to zero zero_ptr; follows the batch's stage 2 reduction.
    ZERO_OUT,
    K_SCALE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K_SCALE: tl.constexpr,
    PAD_ROWS: tl.constexpr,
):
    """Quantize token rows to E2M1 and write their scales in sorted-route order.

    Token programs quantize ``BLOCK_M`` rows as the tiled quantizer does,
    store the token-order codes, and write each row's scales at the sorted
    slot of every one of its routes (``route_rank``, -1 for none). The other
    programs write 127 (2^0) to the scales of padding slots, as
    ``_gather_package_cdna4_scale_kernel`` does. With ``ZERO_OUT``, token
    programs also zero their tile of ``zero_ptr`` (the atomic stage 2 output).
    The scale byte of sorted row ``r`` and scale ``k`` sits at
    ``(r // 32) * scale_mblock_stride + (k // 8) * 256 + (k % 4) * 64 +
    (r % 16) * 4 + (k % 8 // 4) * 2 + r % 32 // 16``.
    """
    pid_m = tl.program_id(0)
    pid_ks = tl.program_id(1)
    offs_ks = pid_ks * BLOCK_K_SCALE + tl.arange(0, BLOCK_K_SCALE)
    valid_ks = offs_ks < K_SCALE
    k_part = (offs_ks // 8) * 256 + (offs_ks % 4) * 64 + (offs_ks % 8 // 4) * 2
    if pid_m < token_programs:
        # Row and route bases in int64; offsets within the tile stay int32.
        row0 = pid_m.to(tl.int64) * BLOCK_M
        local_m = tl.arange(0, BLOCK_M)
        offs_block = tl.arange(0, BLOCK_SIZE)
        valid_m = row0 + local_m < M
        m_e = tl.expand_dims(tl.expand_dims(local_m, 1), 2)
        ks_e = tl.expand_dims(tl.expand_dims(offs_ks, 0), 2)
        block_e = tl.expand_dims(tl.expand_dims(offs_block, 0), 0)
        valid = tl.expand_dims(tl.expand_dims(valid_m, 1), 2) & tl.expand_dims(
            tl.expand_dims(valid_ks, 0), 2
        )
        x = tl.load(
            x_ptr
            + row0 * x_row_stride
            + m_e * x_row_stride
            + ks_e * BLOCK_SIZE
            + block_e,
            mask=valid,
            other=0.0,
        )
        packed, scale_byte = _mxfp4_quantize_blocks(x.to(tl.float32))
        pack_e = tl.expand_dims(tl.expand_dims(tl.arange(0, 16), 0), 0)
        tl.store(
            out_ptr + row0 * out_row_stride + m_e * out_row_stride + ks_e * 16 + pack_e,
            packed,
            mask=tl.expand_dims(tl.expand_dims(valid_m, 1), 2)
            & tl.expand_dims(tl.expand_dims(valid_ks, 0), 2),
        )
        route_base = route_rank_ptr + row0 * TOPK
        for slot in tl.static_range(TOPK):
            rank = tl.load(route_base + local_m * TOPK + slot, mask=valid_m, other=-1)
            row_part = (
                (rank.to(tl.int64) // 32) * scale_mblock_stride
                + (rank % 16) * 4
                + (rank % 32) // 16
            )
            tl.store(
                scale_ptr + tl.expand_dims(row_part, 1) + tl.expand_dims(k_part, 0),
                scale_byte,
                mask=tl.expand_dims(rank >= 0, 1) & tl.expand_dims(valid_ks, 0),
            )
        if ZERO_OUT:
            tl.store(
                zero_ptr
                + row0 * zero_row_stride
                + m_e * zero_row_stride
                + ks_e * BLOCK_SIZE
                + block_e,
                tl.zeros(x.shape, x.dtype),
                mask=valid,
            )
    else:
        # PAD_ROWS is a multiple of 32, so the tile's scale rows start at a
        # 32-row block.
        pad0 = (pid_m - token_programs).to(tl.int64) * PAD_ROWS
        local = tl.arange(0, PAD_ROWS)
        in_range = pad0 + local < tl.load(num_valid_ids_ptr)
        token = (
            tl.load(sorted_ids_ptr + pad0 + local, mask=in_range, other=0) & 0xFFFFFF
        )
        padding = in_range & (token >= M)
        pad_part = (
            (local // 32) * scale_mblock_stride + (local % 16) * 4 + (local % 32) // 16
        )
        tl.store(
            scale_ptr
            + (pad0 // 32) * scale_mblock_stride
            + tl.expand_dims(pad_part, 1)
            + tl.expand_dims(k_part, 0),
            tl.full([PAD_ROWS, BLOCK_K_SCALE], 127, tl.uint8),
            mask=tl.expand_dims(padding, 1) & tl.expand_dims(valid_ks, 0),
        )


def quantize_mxfp4_sorted_scale(
    activations: torch.Tensor,
    route_rank: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    top_k: int,
    zero_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to E2M1 with their scales gathered into sorted-route order.

    One launch replaces ``_quantize_mxfp4_activation`` followed by
    ``gather_package_cdna4_scale(..., flatten_topk=False)`` and writes the
    same bytes for every valid and padding slot.

    Args:
        activations: BF16/FP16 ``[M, K]`` with unit inner stride.
        route_rank: int32 ``[M * top_k]`` sorted slot of each route, -1 when
            not local (``gluon_moe_sorting(route_rank=...)``).
        sorted_ids: the sort's ``(slot << 24) | token`` slots.
        num_valid_ids: the sort's device valid extent.
        top_k: routes per token.
        zero_out: optional ``[M, K]`` tensor in the activations' dtype with
            unit inner stride, zeroed by the same launch.

    Returns:
        Token-order E2M1 codes ``[M, K // 2]`` and the sorted-route CDNA4
        scales ``[rows_pad, K // 32]``.
    """
    rows, k = activations.shape
    k_scale = k // MXFP4_BLOCK
    if (
        activations.dtype not in (torch.bfloat16, torch.float16)
        or activations.stride(1) != 1
        or k % MXFP4_BLOCK
        or k_scale % _ALIGN_K_SCALE_SWIZZLE
    ):
        raise ValueError(
            "sorted-scale MXFP4 quantize needs 16-bit [M, K] rows with unit inner "
            f"stride and K/32 divisible by {_ALIGN_K_SCALE_SWIZZLE}"
        )
    if route_rank.shape != (rows * top_k,) or route_rank.dtype != torch.int32:
        raise ValueError("route_rank must be int32 [M * top_k]")
    if zero_out is not None and (
        zero_out.shape != activations.shape
        or zero_out.dtype != activations.dtype
        or zero_out.stride(1) != 1
    ):
        raise ValueError("zero_out must match the activations with unit inner stride")
    sorted_rows = int(sorted_ids.shape[0])
    rows_pad = triton.cdiv(sorted_rows, _NON_K_PRESHUFFLE_BLOCK_SIZE) * (
        _NON_K_PRESHUFFLE_BLOCK_SIZE
    )
    codes = torch.empty((rows, k // 2), dtype=torch.uint8, device=activations.device)
    scale = torch.empty(
        (rows_pad, k_scale), dtype=torch.uint8, device=activations.device
    )
    if rows == 0 or sorted_rows == 0:
        return codes, scale
    # Token programs take 4 rows and 16 scale columns; padding programs
    # take 256 sorted rows.
    block_m, block_k_scale, pad_rows = 4, 16, 256
    token_programs = triton.cdiv(rows, block_m)
    grid = (
        token_programs + triton.cdiv(sorted_rows, pad_rows),
        triton.cdiv(k_scale, block_k_scale),
    )
    _mxfp4_quantize_sorted_scale_kernel[grid](
        activations,
        codes,
        route_rank,
        sorted_ids,
        num_valid_ids,
        scale,
        activations if zero_out is None else zero_out,
        activations.stride(0),
        codes.stride(0),
        activations.stride(0) if zero_out is None else zero_out.stride(0),
        k_scale * _NON_K_PRESHUFFLE_BLOCK_SIZE,
        rows,
        token_programs,
        int(zero_out is not None),
        K_SCALE=k_scale,
        TOPK=top_k,
        BLOCK_SIZE=MXFP4_BLOCK,
        BLOCK_M=block_m,
        BLOCK_K_SCALE=block_k_scale,
        PAD_ROWS=pad_rows,
        num_warps=4,
    )
    return codes, scale


def _as_gather_tensor(gather_indx: Any | None) -> torch.Tensor | None:
    if gather_indx is None:
        return None
    return gather_indx.src_indx if hasattr(gather_indx, "src_indx") else gather_indx


def _quantize_mxfp4_activation(
    activations: torch.Tensor,
    gather_indx: Any | None = None,
    ragged_metadata: Any | None = None,
    *,
    _force_scalar: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to packed E2M1 data and CDNA4-swizzled E8M0 scales.

    ``out`` optionally supplies the ``(data, scale)`` destinations: contiguous
    uint8 ``[rows, k // 2]`` data and a swizzled ``[k_scale_pad * 32,
    rows // 32]`` scale view, so ungathered rows can be written in place.
    """
    if activations.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            "MXFP4 activation quantization requires bf16/fp16 input, "
            f"got {activations.dtype}"
        )
    if activations.ndim != 2:
        raise ValueError(
            "MXFP4 activation quantization expects a rank-2 tensor, "
            f"got shape={tuple(activations.shape)}"
        )
    if activations.shape[-1] % MXFP4_BLOCK != 0:
        raise ValueError(
            "MXFP4 activation quantization requires the last dimension to be "
            f"divisible by {MXFP4_BLOCK}, got {activations.shape[-1]}"
        )

    x = activations.contiguous()
    gather_tensor = _as_gather_tensor(gather_indx)
    rows = int(gather_tensor.shape[0]) if gather_tensor is not None else int(x.shape[0])
    k = int(x.shape[1])
    k_scale = k // MXFP4_BLOCK
    destinations = out
    out = (
        torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
        if destinations is None
        else destinations[0]
    )
    if ragged_metadata is not None:
        n_slices = int(ragged_metadata.slice_sizes.shape[0])
        scale_rows = (
            RaggedTensorMetadata.n_blocks(
                n_slices,
                rows,
                _NON_K_PRESHUFFLE_BLOCK_SIZE,
            )
            * _NON_K_PRESHUFFLE_BLOCK_SIZE
        )
        slice_offs = _as_int32(ragged_metadata.slice_offs)
        scale_block_offs = _as_int32(_ragged_scale_block_offs(ragged_metadata))
        expert_search_steps = (n_slices + 1).bit_length()
    else:
        n_slices = 0
        scale_rows = rows
        slice_offs = _make_dummy(x.device, torch.int32)
        scale_block_offs = _make_dummy(x.device, torch.int32)
        expert_search_steps = 0
    if destinations is None:
        scale = empty_swizzled_cdna4_mxfp4_scale(scale_rows, k_scale, device=x.device)
    else:
        scale = destinations[1]
        k_blocks = triton.cdiv(k_scale, _ALIGN_K_SCALE_SWIZZLE)
        if (
            ragged_metadata is not None
            or out.shape != (rows, k // 2)
            or out.dtype != torch.uint8
            or not out.is_contiguous()
            or scale.dtype != torch.uint8
            or scale.shape
            != (
                k_blocks * _ALIGN_K_SCALE_SWIZZLE * _NON_K_PRESHUFFLE_BLOCK_SIZE,
                triton.cdiv(rows, _NON_K_PRESHUFFLE_BLOCK_SIZE),
            )
            or not is_swizzled_cdna4_mxfp4_scale(scale)
        ):
            raise ValueError(
                "MXFP4 quantize destinations must be contiguous [rows, k // 2] "
                "data and a complete swizzled scale view"
            )
    if rows == 0:
        return out, scale

    k_scale_pad = (
        (k_scale + _ALIGN_K_SCALE_SWIZZLE - 1)
        // _ALIGN_K_SCALE_SWIZZLE
        * _ALIGN_K_SCALE_SWIZZLE
    )
    rows_pad = (
        (rows + _NON_K_PRESHUFFLE_BLOCK_SIZE - 1)
        // _NON_K_PRESHUFFLE_BLOCK_SIZE
        * _NON_K_PRESHUFFLE_BLOCK_SIZE
    )
    gather = (
        _as_int32(gather_tensor).contiguous()
        if gather_tensor is not None
        else _make_dummy(x.device, torch.int32)
    )
    if not _force_scalar and rows >= _MXFP4_QUANT_TILED_MIN_ROWS:
        block_m = _MXFP4_QUANT_TILED_BLOCK_M
        block_k_scale = _MXFP4_QUANT_TILED_BLOCK_K_SCALE
        grid = (
            triton.cdiv(rows_pad, block_m),
            triton.cdiv(k_scale_pad, block_k_scale),
        )
        _mxfp4_quantize_cdna4_scale_tiled_kernel[grid](
            x,
            gather,
            slice_offs,
            scale_block_offs,
            out,
            scale,
            x.stride(0),
            out.stride(0),
            scale.stride(0),
            scale.stride(1),
            M=rows,
            K_SCALE=k_scale,
            HAS_GATHER=gather_tensor is not None,
            HAS_PADDED_SCALE_ROWS=ragged_metadata is not None,
            N_EXPERTS=n_slices,
            EXPERT_SEARCH_STEPS=expert_search_steps,
            BLOCK_SIZE=MXFP4_BLOCK,
            M_SWIZZLE=_NON_K_PRESHUFFLE_BLOCK_SIZE,
            K_SWIZZLE=_ALIGN_K_SCALE_SWIZZLE,
            BLOCK_M=block_m,
            BLOCK_K_SCALE=block_k_scale,
            num_warps=4,
        )
    else:
        grid_rows = rows if rows * k_scale_pad >= 256 else rows_pad
        _mxfp4_quantize_cdna4_scale_kernel[(grid_rows, k_scale_pad)](
            x,
            gather,
            slice_offs,
            scale_block_offs,
            out,
            scale,
            x.stride(0),
            out.stride(0),
            scale.stride(0),
            scale.stride(1),
            M=rows,
            K_SCALE=k_scale,
            HAS_GATHER=gather_tensor is not None,
            HAS_PADDED_SCALE_ROWS=ragged_metadata is not None,
            N_EXPERTS=n_slices,
            EXPERT_SEARCH_STEPS=expert_search_steps,
            BLOCK_SIZE=MXFP4_BLOCK,
            M_SWIZZLE=_NON_K_PRESHUFFLE_BLOCK_SIZE,
            K_SWIZZLE=_ALIGN_K_SCALE_SWIZZLE,
            num_warps=1,
        )
    return out, scale


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale,
    M,
    N,
    x_row_stride,
    out_row_stride,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    FP8_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SCALE_TENSOR: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    n_idx = tl.arange(0, BLOCK_N)

    if EVEN_N:
        load_mask = m_mask[:, None]
    else:
        load_mask = m_mask[:, None] & (n_idx[None, :] < N)

    x_off = m_idx[:, None] * x_row_stride + n_idx[None, :]
    x = tl.load(x_ptr + x_off, mask=load_mask)

    x = x.to(tl.float32)
    if HAS_SCALE:
        if HAS_SCALE_TENSOR:
            scale = tl.load(scale)
        x = x * (1.0 / scale)
    x_fp8 = x.to(FP8_DTYPE)

    out_off = m_idx[:, None] * out_row_stride + n_idx[None, :]
    tl.store(out_ptr + out_off, x_fp8, mask=load_mask)


# Per-program element counts for the dynamic FP8 quantizer. The amax pass and
# the apply pass are separate launches because the scale is a property of the
# whole tensor, so every element must be seen before any element is scaled.
_DYNAMIC_FP8_BLOCK = 8192
# Upper bound on the partial-amax count, so the combine stays a single small
# workgroup. When a tensor would exceed it the amax block grows instead.
_DYNAMIC_FP8_MAX_PARTIALS = 4096
_DYNAMIC_FP8_E4M3_MAX = 448.0
_DYNAMIC_FP8_MIN_AMAX = 1.0e-12
# Largest padded element count still handled by one workgroup in one launch.
#
# Below this the single launch is the cheapest option: the two-pass reduction
# needs a second launch, and at these sizes the launch -- not the arithmetic --
# is the whole cost; under graph replay (~2 us a launch) two-pass wins from 32,768.
#
# One workgroup fails to dispatch past ~344k elements; the limit moves with load.
#
# Beware when re-tuning: a tensor whose length is well under its power of two
# looks artificially good, because the compiler can drop the masked tail. At
# 114,688 elements the one-workgroup form measures 16 us, but 129,024 elements
# -- the same padded size -- costs 33 us. Tune against padded size, not numel.
_DYNAMIC_FP8_SINGLE_PASS_MAX_ELEMENTS = 1 << 14


def _dynamic_fp8_use_single_pass(numel: int) -> bool:
    """Whether ``numel`` elements still fit the one-launch quantizer."""
    return triton.next_power_of_2(numel) <= _DYNAMIC_FP8_SINGLE_PASS_MAX_ELEMENTS


@triton.jit
def _dynamic_fp8_single_pass_kernel(
    x_ptr, out_ptr, scale_ptr, N, min_amax, fp8_max, BLOCK: tl.constexpr
):
    """Reduce and quantize in one launch, for tensors one workgroup can hold."""
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x)), min_amax) / fp8_max
    tl.store(scale_ptr, scale)
    tl.store(out_ptr + offsets, (x / scale).to(tl.float8e4nv), mask=mask)


@triton.jit
def _dynamic_fp8_amax_partial_kernel(x_ptr, partial_ptr, N, BLOCK: tl.constexpr):
    """Reduce |x| to one partial amax per program."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets, mask=offsets < N, other=0.0).to(tl.float32)
    tl.store(partial_ptr + pid, tl.max(tl.abs(x)))


@triton.jit
def _dynamic_fp8_apply_scale_kernel(
    x_ptr,
    out_ptr,
    partial_ptr,
    scale_ptr,
    N,
    num_partials,
    min_amax,
    fp8_max,
    BLOCK: tl.constexpr,
    PARTIAL_BLOCK: tl.constexpr,
):
    """Combine the partial amaxes, then scale and downcast this program's block.

    Every program repeats the combine rather than reading a scale a third
    kernel wrote. The partial count is bounded by
    ``_DYNAMIC_FP8_MAX_PARTIALS``, so the repeated reduction is a few thousand
    floats at worst, which is far cheaper than the extra launch it replaces --
    at Kimi-K3 decode widths the launches, not the arithmetic, are the cost.
    """
    partial_offsets = tl.arange(0, PARTIAL_BLOCK)
    partials = tl.load(
        partial_ptr + partial_offsets, mask=partial_offsets < num_partials, other=0.0
    )
    scale = tl.maximum(tl.max(partials), min_amax) / fp8_max

    pid = tl.program_id(0)
    if pid == 0:
        tl.store(scale_ptr, scale)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, (x / scale).to(tl.float8e4nv), mask=mask)


def _dynamic_fp8_amax_block(numel: int) -> int:
    """Smallest block that keeps the partial count inside one combine workgroup."""
    block = _DYNAMIC_FP8_BLOCK
    while triton.cdiv(numel, block) > _DYNAMIC_FP8_MAX_PARTIALS:
        block *= 2
    return block


def _dynamic_fp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` to FP8 E4M3 with a dynamic per-tensor scale.

    Args:
        x: BF16/FP16 activation tensor of any shape.

    Returns:
        ``(out, scale)`` -- the FP8 tensor and its scalar FP32 scale, such that
        ``out * scale`` recovers ``x``.

    Small tensors reduce and quantize in a single launch; larger ones reduce
    over a grid first. The split is on padded element count rather than on any
    caller-visible notion of batch size, because what bounds the one-launch form
    is how much a single workgroup can hold -- see
    ``_DYNAMIC_FP8_SINGLE_PASS_MAX_ELEMENTS``.

    The grid form exists because the one-launch form used to be applied at every
    size: it spilled hard as the tensor grew (18.4 us at 131,072 padded elements
    against 903 us at 262,144) and then failed to dispatch past roughly 344k
    with ``HSA_STATUS_ERROR_OUT_OF_RESOURCES``, which capped the Kimi-K3 decode
    MoE gate below the widths speculative decoding produces. Taking ``N`` as a
    runtime argument rather than a ``constexpr`` also stops the JIT recompiling
    per distinct token count.
    """
    if not x.is_contiguous():
        x = x.contiguous()
    numel = x.numel()
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, dtype=torch.float32, device=x.device)

    if _dynamic_fp8_use_single_pass(numel):
        _dynamic_fp8_single_pass_kernel[(1,)](
            x,
            out,
            scale,
            numel,
            _DYNAMIC_FP8_MIN_AMAX,
            _DYNAMIC_FP8_E4M3_MAX,
            BLOCK=triton.next_power_of_2(numel),
            num_warps=8,
        )
        return out, scale

    amax_block = _dynamic_fp8_amax_block(numel)
    num_partials = triton.cdiv(numel, amax_block)
    partials = torch.empty(num_partials, dtype=torch.float32, device=x.device)

    _dynamic_fp8_amax_partial_kernel[(num_partials,)](
        x,
        partials,
        numel,
        BLOCK=amax_block,
        num_warps=8,
    )
    _dynamic_fp8_apply_scale_kernel[(triton.cdiv(numel, _DYNAMIC_FP8_BLOCK),)](
        x,
        out,
        partials,
        scale,
        numel,
        num_partials,
        _DYNAMIC_FP8_MIN_AMAX,
        _DYNAMIC_FP8_E4M3_MAX,
        BLOCK=_DYNAMIC_FP8_BLOCK,
        PARTIAL_BLOCK=triton.next_power_of_2(num_partials),
        num_warps=8,
    )
    return out, scale


def _flatten_to_2d(x: torch.Tensor):
    assert x.stride(-1) == 1, f"expected stride-1 inner dim, got stride={x.stride(-1)}"
    N = x.shape[-1]
    if x.ndim == 1:
        return 1, N, N
    M = x.numel() // N
    row_stride = x.stride(-2)
    # Validate that every leading dim packs onto the next.
    for d in range(x.ndim - 2):
        expected = x.shape[d + 1] * x.stride(d + 1)
        if x.stride(d) != expected:
            raise ValueError(
                f"cannot flatten dim {d}: stride={x.stride(d)} but expected "
                f"shape[{d+1}]*stride[{d+1}]={expected}. Tensor shape={tuple(x.shape)}, "
                f"stride={tuple(x.stride())}."
            )
    return M, N, row_stride


def fp8_quantize(
    x: torch.Tensor,
    scale: float | torch.Tensor | None = None,
    out: Optional[torch.Tensor] = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"fp8_quantize input must be bf16/fp16, got {x.dtype}"
    assert fp8_dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
    ), f"fp8_quantize unsupported fp8 dtype: {fp8_dtype}"
    has_scale = scale is not None
    has_scale_tensor = isinstance(scale, torch.Tensor)
    if has_scale_tensor:
        assert scale.numel() == 1, "scale tensor must be scalar"
        scale = scale.contiguous()

    M, N, x_row_stride = _flatten_to_2d(x)

    if out is None:
        out = torch.empty(x.shape, dtype=fp8_dtype, device=x.device)
    else:
        assert out.shape == x.shape and out.dtype == fp8_dtype
    out_M, _, out_row_stride = _flatten_to_2d(out)
    assert out_M == M

    if fp8_dtype is torch.float8_e4m3fn:
        fp8_dtype_const = tl.float8e4nv
    elif fp8_dtype is torch.float8_e5m2:
        fp8_dtype_const = tl.float8e5
    else:
        fp8_dtype_const = tl.float8e4b8

    if M <= 2048:
        block_m = 4
    elif M <= 16384:
        block_m = 16
    else:
        block_m = 32
    num_warps = 4
    num_stages = 2

    grid = (triton.cdiv(M, block_m),)

    block_n = max(1, triton.next_power_of_2(N))
    even_n = block_n == N

    _fp8_quantize_kernel[grid](
        x,
        out,
        1.0 if scale is None else scale,
        M,
        N,
        x_row_stride,
        out_row_stride,
        BLOCK_N=block_n,
        EVEN_N=even_n,
        FP8_DTYPE=fp8_dtype_const,
        BLOCK_M=block_m,
        HAS_SCALE=has_scale,
        HAS_SCALE_TENSOR=has_scale_tensor,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
