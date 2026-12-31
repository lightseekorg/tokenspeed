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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Hy4-flash compressed indexer 4:1 gated pooling, M-RoPE, and index-K store ops."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    decode_index_k_scale,
    encode_index_k_scale,
    index_k_scale_ue8m0,
    index_k_scale_value,
    index_k_scale_word,
    round_index_k_scale,
)


def apply_interleaved_rope_last_dim(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved (even/odd pair) RoPE in FP32 to ``x``.

    Matches ``HYV4FlashRotaryEmbedding`` + ``apply_rotary_pos_emb``:
    ``rotate_half`` maps ``(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)``.
    ``cos`` and ``sin`` have shape ``[..., rope_dim // 2]`` (one entry per pair)
    or ``[..., rope_dim]`` (duplicated halves ``[c, c]``).
    """
    orig_dtype = x.dtype
    rope_dim = x.shape[-1]
    half = rope_dim // 2
    if cos.shape[-1] == rope_dim:
        cos_half = cos[..., :half]
        sin_half = sin[..., :half]
    elif cos.shape[-1] == half:
        cos_half = cos
        sin_half = sin
    else:
        raise ValueError(
            f"cos/sin last dim ({cos.shape[-1]}) incompatible with rope_dim={rope_dim}"
        )
    xf = x.float()
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    cf = cos_half.float()
    sf = sin_half.float()
    out_even = x_even * cf - x_odd * sf
    out_odd = x_odd * cf + x_even * sf
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


def compute_hy4_mrope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int] | list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 interleaved 3D M-RoPE ``(cos, sin)`` of shape ``[T, half]``.

    Args:
        positions: ``[T]`` (1D text) or ``[3, T]`` (3D T/H/W M-RoPE).
        inv_freq: ``[half]`` inverse frequencies on the target device.
        mrope_section: Three counts ``(s0, s1, s2)`` summing to ``half``.

    Returns:
        ``(cos, sin)`` in FP32 with shape ``[T, half]``.
    """
    if positions.ndim == 1:
        pos_3d = positions.unsqueeze(0).expand(3, -1)
    elif positions.ndim == 2 and positions.shape[0] == 3:
        pos_3d = positions
    else:
        raise ValueError(
            f"positions must have shape [T] or [3, T], got {tuple(positions.shape)}"
        )
    freqs = pos_3d.float().unsqueeze(-1) * inv_freq.to(
        device=positions.device, dtype=torch.float32
    ).view(1, 1, -1)
    cos_3d = freqs.cos()
    sin_3d = freqs.sin()

    cos = cos_3d[0].clone()
    sin = sin_3d[0].clone()
    for dim_idx, offset in ((1, 1), (2, 2)):
        length = int(mrope_section[dim_idx]) * 3
        sl = slice(offset, length, 3)
        cos[..., sl] = cos_3d[dim_idx, ..., sl]
        sin[..., sl] = sin_3d[dim_idx, ..., sl]
    return cos, sin


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "index_num_pages",
        "stride_iv_page",
        "stride_is_page",
    ]
)
def _hy4_index_k_quantize_scatter_kernel(
    keys_ptr,
    write_slots_ptr,
    index_values_ptr,
    index_scales_ptr,
    num_rows,
    index_num_pages,
    stride_kr,
    stride_iv_page,
    stride_iv_row,
    stride_is_page,
    stride_is_row,
    INDEX_ROWS_PER_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    UE8M0: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM
    x = tl.load(keys_ptr + row * stride_kr + offs, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    scale, word = index_k_scale_word(absmax / 448.0, UE8M0)
    quantized = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)

    slot = tl.load(write_slots_ptr + row).to(tl.int64)
    page = slot // INDEX_ROWS_PER_PAGE
    index_row = slot % INDEX_ROWS_PER_PAGE
    valid = (slot >= 0) & (page < index_num_pages)
    value_base = page * stride_iv_page + index_row * stride_iv_row
    scale_base = page * stride_is_page + index_row * stride_is_row
    tl.store(
        index_values_ptr + value_base + offs,
        quantized.to(index_values_ptr.dtype.element_ty),
        mask=mask & valid,
    )
    tl.store(index_scales_ptr + scale_base, word, mask=valid)


def hy4_pool_group_keys(
    grouped_token_keys: torch.Tensor,
    key_value_weight: torch.Tensor,
    key_gate_weight: torch.Tensor,
    intra_group_ape: torch.Tensor,
    key_norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Pool ``[G, K, D]`` normalized token keys into ``[G, D]`` group keys.

    Exact match to ``HYV4FlashCompressedIndexer.pool_groups``:
    values and gates are projected in FP32, ``intra_group_ape`` is added to the
    gates, softmax is computed along the intra-group axis in FP32, and the
    weighted sum is cast back to ``grouped_token_keys.dtype`` before RMSNorm
    (``key_norm``).
    """
    orig_dtype = grouped_token_keys.dtype
    group_f = grouped_token_keys.float()
    values = F.linear(group_f, key_value_weight.float())
    gates = F.linear(
        group_f, key_gate_weight.float()
    ) + intra_group_ape.float().unsqueeze(0)
    weights = F.softmax(gates, dim=1)
    pooled = (values * weights).sum(dim=1).to(orig_dtype)
    pooled_f = pooled.float()
    normed = (
        pooled_f * torch.rsqrt(pooled_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    ).to(orig_dtype)
    return key_norm_weight.to(orig_dtype) * normed


def hy4_quantize_and_store_index_k(
    group_keys: torch.Tensor,
    write_slots: torch.Tensor,
    index_values: torch.Tensor,
    index_scales: torch.Tensor,
) -> None:
    """Quantize ``[G, 128]`` Hy4-flash pooled group keys to FP8+scale and scatter."""
    num_rows, head_dim = group_keys.shape
    if num_rows == 0:
        return
    if head_dim != 128:
        raise ValueError(
            f"hy4_quantize_and_store_index_k expects head_dim=128, got {head_dim}"
        )
    if not group_keys.is_cuda:
        rows_per_page = index_values.shape[1]
        num_pages = index_values.shape[0]
        xf = group_keys.float()
        absmax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        scale = round_index_k_scale(absmax / 448.0)
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        encoded = encode_index_k_scale(scale)
        slots = write_slots.to(torch.int64)
        valid = slots >= 0
        pages = torch.div(slots, rows_per_page, rounding_mode="floor")
        row_ids = torch.remainder(slots, rows_per_page)
        valid = valid & (pages < num_pages)
        if bool(valid.any()):
            vp = pages[valid]
            vr = row_ids[valid]
            index_values.view(torch.uint8)[vp, vr] = q.view(torch.uint8)[valid]
            index_scales.view(torch.int32)[vp, vr, 0] = encoded.view(torch.int32)[
                valid, 0
            ]
        return

    keys_contig = group_keys.contiguous()
    slots_contig = write_slots.contiguous()
    # `index_k_scale_word` emits raw int32 scale bit patterns; view `index_scales`
    # as int32 so Triton stores raw bits instead of int-to-float casting on SM90.
    scales_i32 = index_scales.view(torch.int32)
    _hy4_index_k_quantize_scatter_kernel[(num_rows,)](
        keys_contig,
        slots_contig,
        index_values,
        scales_i32,
        num_rows,
        index_values.shape[0],
        keys_contig.stride(0),
        index_values.stride(0),
        index_values.stride(1),
        scales_i32.stride(0),
        scales_i32.stride(1),
        INDEX_ROWS_PER_PAGE=index_values.shape[1],
        HEAD_DIM=head_dim,
        UE8M0=index_k_scale_ue8m0(),
        BLOCK_D=128,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "out_stride",
        "pool_indices_stride",
        "index_table_stride",
        "index_table_cols",
        "kv_table_stride",
        "kv_table_cols",
    ],
    do_not_specialize_on_alignment=[
        "out",
        "lens",
        "index_block_table",
        "kv_block_table",
    ],
)
def _hy4_expand_511_plus_current_kernel(
    out,
    out_stride,
    lens,
    q,
    pooled_k_fp8,
    pooled_k_scale,
    weights,
    pool_indices,
    pool_indices_stride,
    causal_lens,
    req_ids,
    index_block_table,
    index_table_stride,
    index_table_cols,
    kv_block_table,
    kv_table_stride,
    kv_table_cols,
    cache_page_stride_bytes: tl.constexpr,
    index_page_size: tl.constexpr,
    kv_page_size: tl.constexpr,
    pool_size: tl.constexpr,
    group_topk: tl.constexpr,
    out_cols: tl.constexpr,
    num_heads: tl.constexpr,
    softmax_scale: tl.constexpr,
    APPLY_RELU: tl.constexpr,
    UE8M0: tl.constexpr,
    HAS_POOL_INDICES: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    token = tl.program_id(0)
    req = tl.load(req_ids + token).to(tl.int32)
    seq_len = tl.maximum(tl.load(causal_lens + token).to(tl.int32), 0)
    hist_pools = tl.where(seq_len > 0, (seq_len - 1) // pool_size, 0)

    count = tl.zeros((), dtype=tl.int32)
    if hist_pools < group_topk:
        for start in range(0, out_cols, BLOCK_OUT):
            cols = start + tl.arange(0, BLOCK_OUT)
            in_range = cols < out_cols
            valid = in_range & (cols < seq_len)
            raw_slot = cols
            page_idx = raw_slot // kv_page_size
            valid &= page_idx < kv_table_cols
            page = tl.load(
                kv_block_table + req.to(tl.int64) * kv_table_stride + page_idx,
                mask=valid,
                other=0,
            ).to(tl.int32)
            global_slot = page * kv_page_size + (raw_slot - page_idx * kv_page_size)
            tl.store(
                out + token.to(tl.int64) * out_stride + cols,
                tl.where(valid, global_slot, -1),
                mask=in_range,
            )
            count += tl.sum(valid.to(tl.int32), axis=0)
        tl.store(lens + token, count)
        return

    dims = tl.arange(0, 128)
    heads = tl.arange(0, BLOCK_H)
    q_tile = tl.load(
        q + (token.to(tl.int64) * num_heads + heads[:, None]) * 128 + dims[None, :],
        mask=heads[:, None] < num_heads,
        other=0.0,
    ).to(tl.bfloat16)
    head_weights = tl.load(
        weights + token.to(tl.int64) * num_heads + heads,
        mask=heads < num_heads,
        other=0.0,
    ).to(tl.float32)

    best_min_score = float("inf")
    best_drop_pool = tl.full((), -1, dtype=tl.int32)
    best_drop_rank = tl.full((), group_topk - 1, dtype=tl.int32)

    for tile_start in range(0, group_topk, TILE_M):
        r = tile_start + tl.arange(0, TILE_M)
        in_topk = r < group_topk
        if HAS_POOL_INDICES and hist_pools > group_topk:
            cand = tl.load(
                pool_indices + token.to(tl.int64) * pool_indices_stride + r,
                mask=in_topk,
                other=-1,
            ).to(tl.int32)
        else:
            cand = r.to(tl.int32)
        valid_cand = in_topk & (cand >= 0) & (cand < hist_pools)
        idx_page_col = cand // index_page_size
        valid_cand &= idx_page_col < index_table_cols
        idx_page = tl.load(
            index_block_table + req.to(tl.int64) * index_table_stride + idx_page_col,
            mask=valid_cand,
            other=0,
        ).to(tl.int64)
        idx_offset = (cand - idx_page_col * index_page_size).to(tl.int64)
        fp8_base = idx_page * cache_page_stride_bytes + idx_offset * 128
        scale_base = (
            idx_page * (cache_page_stride_bytes // 4)
            + (index_page_size * 128) // 4
            + idx_offset
        )
        k_tile = tl.load(
            pooled_k_fp8 + fp8_base[:, None] + dims[None, :],
            mask=valid_cand[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        k_scale = index_k_scale_value(
            tl.load(pooled_k_scale + scale_base, mask=valid_cand, other=0),
            UE8M0,
        )
        head_scores = tl.dot(k_tile, tl.trans(q_tile), out_dtype=tl.float32) * (
            k_scale[:, None] * softmax_scale
        )
        if APPLY_RELU:
            head_scores = tl.maximum(head_scores, 0.0)
        raw_scores = tl.sum(head_scores * head_weights[None, :], axis=1)

        cand_scores = tl.where(
            in_topk,
            tl.where(valid_cand, raw_scores, -float("inf")),
            float("inf"),
        )
        cand_key = tl.where(valid_cand, cand, 2147483647)
        tile_min = tl.min(cand_scores, axis=0)
        is_min = in_topk & (cand_scores == tile_min)
        tile_worst_pool = tl.max(tl.where(is_min, cand_key, -1), axis=0)
        tile_drop_rank = tl.max(
            tl.where(
                is_min & (cand_key == tile_worst_pool),
                r.to(tl.int32),
                -1,
            ),
            axis=0,
        )
        better_drop = (tile_min < best_min_score) | (
            (tile_min == best_min_score) & (tile_worst_pool > best_drop_pool)
        )
        best_min_score = tl.where(better_drop, tile_min, best_min_score)
        best_drop_pool = tl.where(better_drop, tile_worst_pool, best_drop_pool)
        best_drop_rank = tl.where(better_drop, tile_drop_rank, best_drop_rank)

    hist_cols = (group_topk - 1) * pool_size
    tail_base = hist_pools * pool_size
    tail_count = seq_len - tail_base

    for start in range(0, out_cols, BLOCK_OUT):
        cols = start + tl.arange(0, BLOCK_OUT)
        in_range = cols < out_cols
        is_hist = in_range & (cols < hist_cols)
        out_group = cols // pool_size
        pool_slot = cols - out_group * pool_size
        src_rank = out_group + tl.where(out_group >= best_drop_rank, 1, 0)
        if HAS_POOL_INDICES and hist_pools > group_topk:
            sel_pool = tl.load(
                pool_indices + token.to(tl.int64) * pool_indices_stride + src_rank,
                mask=is_hist,
                other=-1,
            ).to(tl.int32)
        else:
            sel_pool = src_rank.to(tl.int32)
        valid_hist = is_hist & (sel_pool >= 0) & (sel_pool < hist_pools)
        hist_raw_slot = sel_pool * pool_size + pool_slot

        tail_offset = cols - hist_cols
        is_tail = in_range & (cols >= hist_cols) & (tail_offset < tail_count)
        raw_slot = tl.where(is_tail, tail_base + tail_offset, hist_raw_slot)
        valid = (valid_hist | is_tail) & (raw_slot >= 0) & (raw_slot < seq_len)

        page_idx = raw_slot // kv_page_size
        valid &= page_idx < kv_table_cols
        page = tl.load(
            kv_block_table + req.to(tl.int64) * kv_table_stride + page_idx,
            mask=valid,
            other=0,
        ).to(tl.int32)
        global_slot = page * kv_page_size + (raw_slot - page_idx * kv_page_size)
        tl.store(
            out + token.to(tl.int64) * out_stride + cols,
            tl.where(valid, global_slot, -1),
            mask=in_range,
        )
        count += tl.sum(valid.to(tl.int32), axis=0)

    tl.store(lens + token, count)


def _hy4_kpool_cache_views_cpu(
    pooled_k_cache: torch.Tensor, page_size: int, head_dim: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    page_stride = pooled_k_cache.stride(0)
    values = torch.as_strided(
        pooled_k_cache,
        (pooled_k_cache.shape[0], page_size, head_dim),
        (page_stride, head_dim, 1),
    ).view(torch.float8_e4m3fn)
    scales = torch.as_strided(
        pooled_k_cache,
        (pooled_k_cache.shape[0], page_size, 4),
        (page_stride, 4, 1),
        pooled_k_cache.storage_offset() + page_size * head_dim,
    ).view(torch.int32)
    return values, decode_index_k_scale(scales)


def _hy4_select_and_expand_cpu(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_indices: torch.Tensor | None,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    group_topk: int,
    softmax_scale: float,
    apply_relu: bool,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, _, head_dim = q.shape
    out.fill_(-1)
    lens_out.zero_()
    if num_tokens == 0:
        return out, lens_out

    values_fp8, scales_fp32 = _hy4_kpool_cache_views_cpu(
        pooled_k_cache, page_size=page_size, head_dim=head_dim
    )
    for tok in range(num_tokens):
        seq_len = max(int(causal_lens[tok].item()), 0)
        if seq_len == 0:
            continue
        req = int(req_ids[tok].item())
        hist_pools = (seq_len - 1) // pool_size
        if hist_pools < group_topk:
            raw_slots = list(range(seq_len))
        elif pool_indices is not None and hist_pools > group_topk:
            cands = pool_indices[tok, :group_topk].to(torch.int64)
            valid = (cands >= 0) & (cands < hist_pools)
            safe_cands = torch.where(valid, cands, 0)
            idx_pages = index_block_table[req, safe_cands // page_size].to(torch.int64)
            idx_offs = safe_cands % page_size
            keys = (
                values_fp8.view(torch.uint8)[idx_pages, idx_offs]
                .view(torch.float8_e4m3fn)
                .float()
                * scales_fp32[idx_pages, idx_offs]
            )
            head_scores = torch.matmul(q[tok].float(), keys.t()) * float(softmax_scale)
            if apply_relu:
                head_scores = F.relu(head_scores)
            logits = torch.matmul(weights[tok].float(), head_scores)
            logits = torch.where(valid, logits, torch.full_like(logits, -float("inf")))
            min_val = float(logits.min().item())
            cand_keys = torch.where(valid, cands, torch.full_like(cands, 2**31 - 1))
            tie_mask = logits == min_val
            worst_pool = int(cand_keys[tie_mask].max().item())
            drop_rank = int(
                torch.nonzero(tie_mask & (cand_keys == worst_pool), as_tuple=False)[
                    -1, 0
                ].item()
            )
            chosen_pools = [
                int(cands[g + (1 if g >= drop_rank else 0)].item())
                for g in range(group_topk - 1)
            ]
            raw_slots = [
                p * pool_size + off
                for p in chosen_pools
                if 0 <= p < hist_pools
                for off in range(pool_size)
            ]
            raw_slots.extend(range(hist_pools * pool_size, seq_len))
        else:
            pool_ids = torch.arange(hist_pools, dtype=torch.int64)
            idx_pages = index_block_table[req, pool_ids // page_size].to(torch.int64)
            idx_offs = pool_ids % page_size
            keys = (
                values_fp8.view(torch.uint8)[idx_pages, idx_offs]
                .view(torch.float8_e4m3fn)
                .float()
                * scales_fp32[idx_pages, idx_offs]
            )
            head_scores = torch.matmul(q[tok].float(), keys.t()) * float(softmax_scale)
            if apply_relu:
                head_scores = F.relu(head_scores)
            logits = torch.matmul(weights[tok].float(), head_scores)
            if hist_pools == group_topk:
                min_val = float(logits.min().item())
                drop_rank = int(
                    torch.nonzero(logits == min_val, as_tuple=False)[-1, 0].item()
                )
                chosen_pools = [
                    g + (1 if g >= drop_rank else 0) for g in range(group_topk - 1)
                ]
            else:
                chosen_pools = torch.topk(
                    logits, k=group_topk - 1, dim=-1
                ).indices.tolist()
            raw_slots = [
                p * pool_size + off for p in chosen_pools for off in range(pool_size)
            ]
            raw_slots.extend(range(hist_pools * pool_size, seq_len))

        count = 0
        for col, raw_slot in enumerate(raw_slots):
            kv_page_col = raw_slot // kv_page_size
            if kv_page_col >= kv_block_table.shape[1]:
                continue
            kv_page = int(kv_block_table[req, kv_page_col].item())
            out[tok, col] = kv_page * kv_page_size + (raw_slot % kv_page_size)
            count += 1
        lens_out[tok] = count
    return out, lens_out


def hy4_expand_511_plus_current(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_indices: torch.Tensor | None,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    group_topk: int,
    softmax_scale: float = 1.0,
    apply_relu: bool = True,
    max_hist_pools: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand at most ``group_topk - 1`` closed history pools plus the query's own group.

    Matches ``HYV4FlashCompressedIndexer``: a query only scores groups that closed
    strictly before its own group (``pool_id < (causal_len - 1) // pool_size``) and
    unconditionally recalls the visible tokens of its own group, capping total
    recalled tokens at ``group_topk * pool_size`` (2048).

    When ``pool_indices`` is supplied, it must be a 2D tensor with one row per query
    token and at least ``group_topk`` candidate columns; when closed history exceeds
    ``group_topk - 1`` pools, the kernel drops the lowest-scoring candidate among the
    first ``group_topk`` columns to reserve one slot for the query's current group.
    """
    num_tokens, num_heads, head_dim = q.shape
    if head_dim != 128:
        raise ValueError(
            f"hy4_expand_511_plus_current expects head_dim=128, got {head_dim}"
        )
    if pool_indices is not None and (
        pool_indices.ndim != 2
        or pool_indices.shape[0] != num_tokens
        or pool_indices.shape[1] < int(group_topk)
    ):
        raise ValueError(
            "pool_indices must be a 2D tensor with shape "
            f"[{num_tokens}, >= {int(group_topk)}], got {tuple(pool_indices.shape)}"
        )
    out_cols = int(group_topk) * int(pool_size)
    if out is None:
        out = torch.empty((num_tokens, out_cols), dtype=torch.int32, device=q.device)
    elif (
        tuple(out.shape) != (num_tokens, out_cols)
        or out.dtype != torch.int32
        or out.device != q.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be row-contiguous int32 {(num_tokens, out_cols)} on {q.device}"
        )
    if lens_out is None:
        lens_out = torch.empty((num_tokens,), dtype=torch.int32, device=q.device)
    elif (
        tuple(lens_out.shape) != (num_tokens,)
        or lens_out.dtype != torch.int32
        or lens_out.device != q.device
        or lens_out.stride(0) != 1
    ):
        raise ValueError(
            f"lens_out must be contiguous int32 {(num_tokens,)} on {q.device}"
        )
    if num_tokens == 0:
        return out, lens_out
    if not q.is_cuda:
        return _hy4_select_and_expand_cpu(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            pool_indices=pool_indices,
            causal_lens=causal_lens,
            req_ids=req_ids,
            index_block_table=index_block_table,
            kv_block_table=kv_block_table,
            pool_size=int(pool_size),
            page_size=int(page_size),
            kv_page_size=int(kv_page_size),
            group_topk=int(group_topk),
            softmax_scale=float(softmax_scale),
            apply_relu=bool(apply_relu),
            out=out,
            lens_out=lens_out,
        )

    q_contig = q.to(torch.bfloat16).contiguous()
    w_contig = weights.contiguous()
    causal_i32 = causal_lens.to(device=q.device, dtype=torch.int32).contiguous()
    req_i32 = req_ids.to(device=q.device, dtype=torch.int32).contiguous()
    idx_table_i32 = index_block_table.to(
        device=q.device, dtype=torch.int32
    ).contiguous()
    kv_table_i32 = kv_block_table.to(device=q.device, dtype=torch.int32).contiguous()

    # If a direct caller omits candidate pool_indices on CUDA when the table capacity
    # (or explicit ``max_hist_pools``) exceeds ``group_topk`` pools, preselect
    # top-``group_topk`` across closed history pools so CUDA matches CPU without
    # silent truncation and keeps eager warmup / CUDA graph capture shapes identical.
    max_table_pools = idx_table_i32.shape[1] * int(page_size)
    if pool_indices is None:
        hist_causal_lens = (causal_i32 - 1).clamp_min(0)
        if max_hist_pools is not None:
            if int(max_hist_pools) < 0:
                raise ValueError(
                    f"max_hist_pools must be non-negative, got {max_hist_pools}"
                )
            hist_bound = min(int(max_hist_pools), max_table_pools)
        else:
            hist_bound = max_table_pools
        if hist_bound > int(group_topk):
            selector = _hy4_decode_selector(int(group_topk))
            pool_indices = _select_hy4_hist_pools(
                q_contig,
                pooled_k_cache,
                w_contig,
                hist_causal_lens,
                req_i32,
                idx_table_i32,
                pool_size=int(pool_size),
                page_size=int(page_size),
                topk_pools=int(group_topk),
                softmax_scale=float(softmax_scale),
                apply_relu=bool(apply_relu),
                unpadded_max_num_pools=hist_bound,
                selector=selector,
            )

    has_pool_indices = pool_indices is not None
    pool_idx_arg = (
        pool_indices.to(device=q.device, dtype=torch.int32).contiguous()
        if has_pool_indices
        else out.new_empty((1, 1))
    )

    tile_m = max(16, min(64, triton.next_power_of_2(int(group_topk))))
    block_h = max(16, triton.next_power_of_2(int(num_heads)))
    block_out = min(triton.next_power_of_2(out_cols), 1024)
    _hy4_expand_511_plus_current_kernel[(num_tokens,)](
        out,
        out.stride(0),
        lens_out,
        q_contig,
        pooled_k_cache.view(torch.float8_e4m3fn),
        pooled_k_cache.view(torch.int32),
        w_contig,
        pool_idx_arg,
        pool_idx_arg.stride(0),
        causal_i32,
        req_i32,
        idx_table_i32,
        idx_table_i32.stride(0),
        idx_table_i32.shape[1],
        kv_table_i32,
        kv_table_i32.stride(0),
        kv_table_i32.shape[1],
        cache_page_stride_bytes=pooled_k_cache.stride(0),
        index_page_size=int(page_size),
        kv_page_size=int(kv_page_size),
        pool_size=int(pool_size),
        group_topk=int(group_topk),
        out_cols=out_cols,
        num_heads=int(num_heads),
        softmax_scale=float(softmax_scale),
        APPLY_RELU=bool(apply_relu),
        UE8M0=index_k_scale_ue8m0(),
        HAS_POOL_INDICES=has_pool_indices,
        TILE_M=tile_m,
        BLOCK_H=block_h,
        BLOCK_OUT=block_out,
        num_warps=8,
        num_stages=1,
    )
    return out, lens_out


def hy4_kpool_prefill_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    req_ids: torch.Tensor,
    causal_lens: torch.Tensor,
    pool_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    max_seq_len: int,
    apply_relu: bool = True,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to ``topk_pools - 1`` closed history pools plus the current group in prefill."""
    pool_size = int(pool_size)
    topk_pools = int(topk_pools)
    hist_max_num_pools = max((int(max_seq_len) - 1) // pool_size, 0)
    pool_indices: torch.Tensor | None = None
    if q.is_cuda and q.shape[0] > 0:
        if hist_max_num_pools > topk_pools:
            from tokenspeed_kernel.ops.attention.kpool import kpool_prefill_select_pools

            hist_causal_lens = (
                causal_lens.to(device=q.device, dtype=torch.int32) - 1
            ).clamp_min(0)
            hist_row_ends = row_starts.to(
                device=q.device, dtype=torch.int32
            ) + torch.div(hist_causal_lens, pool_size, rounding_mode="floor")
            pool_indices = kpool_prefill_select_pools(
                q.to(torch.bfloat16).contiguous(),
                pooled_k_cache,
                weights.contiguous(),
                index_block_table,
                req_ids=req_ids,
                causal_lens=hist_causal_lens,
                pool_workspace_slots=pool_workspace_slots,
                row_starts=row_starts,
                row_ends=hist_row_ends,
                max_num_pools=hist_max_num_pools,
                pool_size=pool_size,
                page_size=int(page_size),
                topk_pools=topk_pools,
                softmax_scale=softmax_scale,
                apply_relu=apply_relu,
                max_logits_bytes=max_logits_bytes,
            )

    return hy4_expand_511_plus_current(
        q=q,
        pooled_k_cache=pooled_k_cache,
        weights=weights,
        pool_indices=pool_indices,
        causal_lens=causal_lens,
        req_ids=req_ids,
        index_block_table=index_block_table,
        kv_block_table=kv_block_table,
        pool_size=pool_size,
        page_size=int(page_size),
        kv_page_size=int(kv_page_size),
        group_topk=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_hist_pools=hist_max_num_pools,
        out=out,
        lens_out=lens_out,
    )


_HY4_PERSISTENT_TOPK_POOLS = frozenset({512, 1024, 2048})
_MAX_HY4_DENSE_LOGITS_BYTES = 64 * 1024 * 1024


def _hy4_decode_selector(topk_pools: int) -> Literal["gvr", "persistent", "torch"]:
    """Pick the decode history-pool selector without coupling to kpool.triton internals."""
    from tokenspeed_kernel.ops.attention.dsa.cuda import has_ragged_decode_topk
    from tokenspeed_kernel.ops.attention.dsa.gvr_topk import has_gvr_topk
    from tokenspeed_kernel.platform import current_platform

    topk_pools = int(topk_pools)
    if topk_pools % 4 == 0 and has_gvr_topk():
        return "gvr"
    if (
        current_platform().is_hopper_plus
        and topk_pools in _HY4_PERSISTENT_TOPK_POOLS
        and has_ragged_decode_topk()
    ):
        return "persistent"
    return "torch"


def hy4_decode_uses_bounded_topk(topk_pools: int) -> bool:
    """Return whether decode KPool selection uses a length-aware bounded top-k kernel."""
    return _hy4_decode_selector(topk_pools) != "torch"


def _select_hy4_hist_pools(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    hist_causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool,
    unpadded_max_num_pools: int,
    selector: Literal["gvr", "persistent", "torch"],
) -> torch.Tensor | None:
    """Score visible closed history pools densely and select top-``topk_pools`` ids."""
    if unpadded_max_num_pools <= topk_pools:
        return None

    from tokenspeed_kernel.ops.attention.kpool._triton.score import score_kpool_dense

    bounded_topk = selector != "torch"
    max_num_pools = (
        -(-unpadded_max_num_pools // 4) * 4 if bounded_topk else unpadded_max_num_pools
    )
    num_tokens = q.shape[0]
    row_bytes = max_num_pools * torch.float32.itemsize
    rows_per_tile = min(num_tokens, max(1, _MAX_HY4_DENSE_LOGITS_BYTES // row_bytes))
    pool_indices = (
        torch.empty(
            (num_tokens, topk_pools),
            dtype=torch.int32 if bounded_topk else torch.int64,
            device=q.device,
        )
        if bounded_topk or rows_per_tile < num_tokens
        else None
    )
    logits_workspace = torch.empty(
        (rows_per_tile, max_num_pools), dtype=torch.float32, device=q.device
    )
    pool_lens = (
        torch.div(hist_causal_lens, pool_size, rounding_mode="floor")
        .clamp_(0, unpadded_max_num_pools)
        .to(torch.int32)
        if bounded_topk
        else None
    )

    for start in range(0, num_tokens, rows_per_tile):
        end = min(start + rows_per_tile, num_tokens)
        logits = score_kpool_dense(
            q[start:end],
            pooled_k_cache,
            weights[start:end],
            hist_causal_lens[start:end],
            req_ids[start:end],
            index_block_table,
            pool_size=pool_size,
            page_size=page_size,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            max_num_pools=max_num_pools,
            out=logits_workspace[: end - start],
            length_masked_consumer=bounded_topk,
        )
        if selector == "gvr":
            assert pool_indices is not None and pool_lens is not None
            from tokenspeed_kernel.ops.attention.dsa.gvr_topk import gvr_decode_topk

            gvr_decode_topk(
                logits,
                pool_lens[start:end],
                q_len_per_req=1,
                max_seq_len=max_num_pools,
                out=pool_indices[start:end],
                deterministic=False,
            )
        elif selector == "persistent":
            assert pool_indices is not None and pool_lens is not None
            from tokenspeed_kernel.ops.attention.dsa.cuda import ragged_decode_topk
            from tokenspeed_kernel.platform import pdl_enabled

            ragged_decode_topk(
                logits,
                pool_indices[start:end],
                topk_pools,
                lengths=pool_lens[start:end],
                max_seq_len=max_num_pools,
                q_len_per_req=1,
                enable_pdl=pdl_enabled(),
            )
        else:
            selected = torch.topk(logits, k=topk_pools, dim=-1, sorted=False).indices
            if pool_indices is None:
                return selected
            pool_indices[start:end].copy_(selected)
    assert pool_indices is not None
    return pool_indices


def hy4_kpool_decode_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    apply_relu: bool = True,
    max_seq_len: int | None = None,
    live_max_seq_len: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to ``topk_pools - 1`` closed history pools plus the current group in decode."""
    pool_size = int(pool_size)
    topk_pools = int(topk_pools)
    q_len_per_req = int(q_len_per_req)
    num_tokens = q.shape[0]
    if q_len_per_req < 1 or num_tokens % q_len_per_req:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={num_tokens}"
        )
    if num_tokens == 0:
        return hy4_expand_511_plus_current(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            pool_indices=None,
            causal_lens=q.new_empty((0,), dtype=torch.int32),
            req_ids=q.new_empty((0,), dtype=torch.int32),
            index_block_table=index_block_table,
            kv_block_table=kv_block_table,
            pool_size=pool_size,
            page_size=int(page_size),
            kv_page_size=int(kv_page_size),
            group_topk=topk_pools,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            out=out,
            lens_out=lens_out,
        )

    if not q.is_cuda:
        num_reqs = num_tokens // q_len_per_req
        req_ids = torch.arange(
            num_reqs, dtype=torch.int32, device=q.device
        ).repeat_interleave(q_len_per_req)
        q_offsets = torch.arange(
            q_len_per_req, dtype=torch.int32, device=q.device
        ).repeat(num_reqs)
        base_lens = seq_lens[:num_reqs].to(device=q.device, dtype=torch.int32)
        causal_lens = (
            base_lens.repeat_interleave(q_len_per_req) - (q_len_per_req - 1) + q_offsets
        ).clamp_min(0)
        return hy4_expand_511_plus_current(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            pool_indices=None,
            causal_lens=causal_lens,
            req_ids=req_ids,
            index_block_table=index_block_table,
            kv_block_table=kv_block_table,
            pool_size=pool_size,
            page_size=int(page_size),
            kv_page_size=int(kv_page_size),
            group_topk=topk_pools,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            out=out,
            lens_out=lens_out,
        )

    from tokenspeed_kernel.ops.attention.kpool.triton import (
        _prepare_kpool_decode_metadata,
    )

    device = q.device
    seq_lens_dev = seq_lens.to(device=device).contiguous()
    req_ids, causal_lens = _prepare_kpool_decode_metadata(
        seq_lens_dev, num_tokens, q_len_per_req
    )
    hist_causal_lens = (causal_lens - 1).clamp_min(0)
    selector = _hy4_decode_selector(topk_pools)
    bounded_topk = selector != "torch"
    table_capacity_pools = max(index_block_table.shape[1] * int(page_size), 1)
    if bounded_topk or torch.cuda.is_current_stream_capturing():
        unpadded_max_num_pools = table_capacity_pools
        if max_seq_len is not None:
            if int(max_seq_len) < 0:
                raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
            unpadded_max_num_pools = min(
                unpadded_max_num_pools,
                max((int(max_seq_len) - 1) // pool_size, 1),
            )
    elif live_max_seq_len is not None:
        if int(live_max_seq_len) < 0:
            raise ValueError(
                f"live_max_seq_len must be non-negative, got {live_max_seq_len}"
            )
        unpadded_max_num_pools = min(
            table_capacity_pools,
            max((int(live_max_seq_len) - 1) // pool_size, 1),
        )
    else:
        unpadded_max_num_pools = min(
            table_capacity_pools,
            max(int(hist_causal_lens.max().item()) // pool_size, 1),
        )

    pool_indices = _select_hy4_hist_pools(
        q.to(torch.bfloat16).contiguous(),
        pooled_k_cache,
        weights.contiguous(),
        hist_causal_lens,
        req_ids,
        index_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=pool_size,
        page_size=int(page_size),
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        unpadded_max_num_pools=unpadded_max_num_pools,
        selector=selector,
    )

    return hy4_expand_511_plus_current(
        q=q,
        pooled_k_cache=pooled_k_cache,
        weights=weights,
        pool_indices=pool_indices,
        causal_lens=causal_lens,
        req_ids=req_ids,
        index_block_table=index_block_table,
        kv_block_table=kv_block_table,
        pool_size=pool_size,
        page_size=int(page_size),
        kv_page_size=int(kv_page_size),
        group_topk=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_hist_pools=unpadded_max_num_pools,
        out=out,
        lens_out=lens_out,
    )


__all__ = [
    "apply_interleaved_rope_last_dim",
    "compute_hy4_mrope_cos_sin",
    "hy4_decode_uses_bounded_topk",
    "hy4_expand_511_plus_current",
    "hy4_kpool_decode_topk",
    "hy4_kpool_prefill_topk",
    "hy4_pool_group_keys",
    "hy4_quantize_and_store_index_k",
]
