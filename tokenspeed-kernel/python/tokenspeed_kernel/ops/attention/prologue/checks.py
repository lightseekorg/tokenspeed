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

"""What the prologue entries accept: the request checks run before selecting a
kernel."""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from tokenspeed_kernel.ops.attention.prologue.types import (
    CUDA_ROPE_HEAD_DIMS,
    ConvStream,
    FP4BlockScales,
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    KVShortConv,
    LatentKVCache,
    MLAExpandedKV,
    MXFP4Scales,
    MXFP8Scales,
    PackedMXFP8Rows,
    RelativeHeadNorm,
    Rotary,
    packed_mxfp8_row_bytes,
)
from tokenspeed_kernel.ops.kvcache import valid_fp4_kv_layout


def _strides(x: torch.Tensor) -> list[int]:
    """The strides that place elements: those of dimensions longer than one."""
    return [s for n, s in zip(x.shape, x.stride()) if n > 1]


@lru_cache(maxsize=4096)
def _misaligned_strides(
    shape: torch.Size, stride: tuple[int, ...], element_size: int
) -> bool:
    return any(s * element_size % 16 for n, s in zip(shape[:-1], stride[:-1]) if n > 1)


def _misaligned(x: torch.Tensor) -> bool:
    """A row or head of ``x`` starts off a 16-byte boundary, which the CUDA kernels read in vectors."""
    return bool(x.numel()) and (
        bool(x.data_ptr() % 16)
        or _misaligned_strides(x.shape, x.stride(), x.element_size())
    )


@lru_cache(maxsize=4096)
def _overlapping_layout(shape: torch.Size, stride: tuple[int, ...]) -> bool:
    span = 1
    for size, step in sorted(
        ((n, s) for n, s in zip(shape, stride) if n > 1), key=lambda d: d[1]
    ):
        if step < span:
            return True
        span += (size - 1) * step
    return False


def _overlapping(x: torch.Tensor) -> bool:
    """A stride of ``x`` falls short of the span of the dimensions below it."""
    return _overlapping_layout(x.shape, x.stride())


def _layout(x: torch.Tensor) -> tuple:
    return (x.shape, x.stride(), x.dtype, x.data_ptr() % 16, x.storage_offset() % 4)


def _rotary_key(rotary: Rotary | None) -> tuple | None:
    if rotary is None:
        return None
    return (
        _layout(rotary.cos_sin_cache),
        _layout(rotary.positions),
        rotary.style,
        rotary.mrope,
    )


def _cache_key(cache: HeadKVCache | LatentKVCache) -> tuple:
    if isinstance(cache, HeadKVCache):
        scales = cache.scales
        if isinstance(scales, MXFP8Scales):
            planes = (_layout(scales.k), _layout(scales.v), scales.page_tokens)
        elif isinstance(scales, (FP4BlockScales, MXFP4Scales)):
            planes = (type(scales), _layout(scales.k), _layout(scales.v))
        else:
            planes = type(scales)
        return (
            _layout(cache.k_cache),
            _layout(cache.v_cache),
            planes,
            _layout(cache.slots),
        )
    kv = cache.kv_cache
    if isinstance(kv, torch.Tensor):
        kv_key = _layout(kv)
    elif isinstance(kv, PackedMXFP8Rows):
        kv_key = (PackedMXFP8Rows, _layout(kv.rows))
    else:
        kv_key = (_layout(kv.latent), _layout(kv.scale), _layout(kv.rope))
    mask = None if cache.write_mask is None else _layout(cache.write_mask)
    return (kv_key, cache.sanitize, _layout(cache.slots), mask)


_checked: set[tuple] = set()


def _once(key: tuple, check, *args) -> None:
    """Run a metadata check once per layout: requests repeat layouts, so the checks need not."""
    if key in _checked:
        return
    check(*args)
    if len(_checked) >= 4096:
        _checked.clear()
    _checked.add(key)


def check_gqa_request(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
) -> None:
    """Reject a GQA request any solution would misread; metadata only."""
    if isinstance(norm, RelativeHeadNorm):
        norm_key = (
            "relative",
            *(
                None if x is None else _layout(x)
                for x in (
                    norm.relative,
                    norm.projection,
                    norm.q_scale,
                    norm.k_scale,
                    norm.rel_scale,
                    norm.q_output_scale,
                )
            ),
            _kv_conv_key(norm.kv_conv),
        )
    else:
        norm_key = (
            None if norm is None else (_layout(norm.q_weight), _layout(norm.k_weight))
        )
    key = (
        "gqa",
        _layout(q),
        _layout(k),
        _layout(v),
        norm_key,
        _rotary_key(rotary),
        _cache_key(cache),
    )
    _once(key, _check_gqa_request, q, k, v, norm, rotary, cache)


def _kv_conv_key(conv: KVShortConv | None) -> tuple | None:
    if conv is None:
        return None
    batch = conv.batch
    return (
        *(
            None if x is None else _layout(x)
            for stream in (conv.k, conv.v)
            for x in (
                stream.weight,
                stream.dynamic_weights,
                stream.ring,
                stream.checkpoint,
            )
        ),
        *(
            _layout(x)
            for x in (
                batch.cu_seqlens,
                batch.seq_idx,
                batch.cache_indices,
                batch.has_initial_state,
                batch.seq_lens,
                batch.block_table,
            )
        ),
        batch.num_extends > 0,
        conv.output_scale,
    )


def _check_kv_conv(
    conv: KVShortConv, num_tokens: int, channels: int, dtype: torch.dtype
) -> None:
    taps = conv.k.weight.shape[-1]

    def bad_stream(stream: ConvStream) -> bool:
        dynamic = stream.dynamic_weights
        return (
            stream.weight.shape != (channels, taps)
            or stream.weight.dtype != dtype
            or stream.ring.dim() != 3
            or stream.ring.shape[2] != channels
            or stream.ring.shape[1] < taps
            or stream.ring.stride(-1) != 1
            or stream.checkpoint.dim() != 3
            or stream.checkpoint.shape[1:] != (taps - 1, channels)
            or stream.checkpoint.stride(-1) != 1
            or (
                dynamic is not None
                and (
                    dynamic.dim() != 3
                    or dynamic.shape[0] != num_tokens
                    or dynamic.shape[2] != taps
                    or channels % dynamic.shape[1]
                    or not dynamic.is_floating_point()
                )
            )
        )

    if taps < 2 or any(bad_stream(s) for s in (conv.k, conv.v)):
        raise ValueError(
            "K/V convolution streams need [kv_channels, W >= 2] taps of the row "
            "dtype, [slots, R >= W, kv_channels] rings, [pages, W - 1, "
            "kv_channels] checkpoints, and [tokens, heads, W] coefficients"
        )
    k, v = conv.k, conv.v
    if (
        k.weight.stride() != v.weight.stride()
        or k.ring.shape[:2] != v.ring.shape[:2]
        or k.ring.stride() != v.ring.stride()
        or k.checkpoint.stride() != v.checkpoint.stride()
        or (k.dynamic_weights is None) != (v.dynamic_weights is None)
        or (
            k.dynamic_weights is not None
            and (
                k.dynamic_weights.shape != v.dynamic_weights.shape
                or k.dynamic_weights.stride() != v.dynamic_weights.stride()
            )
        )
    ):
        raise ValueError("K and V convolution streams must share one layout")
    batch = conv.batch
    num_requests = batch.cache_indices.shape[0]
    # Graph buckets may pass longer index buffers; the kernels read the first rows.
    if (
        batch.block_table.dim() != 2
        or batch.block_table.shape[1] < 2
        or batch.seq_idx.dim() != 1
        or batch.seq_idx.shape[0] < num_tokens
    ):
        raise ValueError(
            "the convolution batch needs a sequence index per token and an "
            "input and a live block per request"
        )
    if (
        batch.num_extends == 0
        and num_tokens
        and (
            num_requests == 0
            or num_tokens % num_requests
            or num_tokens // num_requests > k.ring.shape[1] - (taps - 1)
        )
    ):
        raise ValueError(
            "a decode convolution needs uniform chunks of at most R - (W - 1) rows"
        )
    if not math.isfinite(conv.output_scale):
        raise ValueError("the convolution needs a finite output scale")


def _check_relative_norm(
    norm: RelativeHeadNorm, num_tokens: int, num_q_heads: int, dtype: torch.dtype
) -> None:
    rel = norm.relative
    if (
        rel.dim() != 3
        or rel.shape[:2] != (num_tokens, num_q_heads)
        or rel.stride(2) != 1
        or rel.stride(1) != rel.shape[2]
        or rel.dtype != dtype
    ):
        raise ValueError(
            f"relative heads {tuple(rel.shape)} are not [tokens, q_heads, rel_dim] "
            "packed heads of the query dtype"
        )
    projection = norm.projection
    if (
        projection.dim() != 2
        or projection.shape[0] != rel.shape[2]
        or not projection.is_contiguous()
        or projection.dtype != dtype
    ):
        raise ValueError(
            "the relative projection must be a contiguous [rel_dim, extent] "
            "weight of the query dtype"
        )
    scale = norm.q_output_scale
    if scale is not None and (
        scale.shape != (num_tokens,)
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        raise ValueError("the query output scale must be a dense fp32 [tokens] vector")


def check_mla_request(
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
) -> None:
    """Reject an MLA request any solution would misread; metadata only.

    ``cache=None`` is the store-less form: the prologue returns the rotated
    latent for :func:`latent_store` and the cache checks do not apply.
    """
    expanded_key = (
        None
        if expanded is None
        else (_layout(expanded.k_nope), _layout(expanded.value))
    )
    key = (
        "mla",
        _layout(query),
        _layout(q_pe),
        q_pe.data_ptr() - query.data_ptr(),
        _layout(latent_cache),
        expanded_key,
        _rotary_key(rotary),
        None if cache is None else _cache_key(cache),
    )
    _once(key, _check_mla_request, query, q_pe, latent_cache, expanded, rotary, cache)


def _check_slots(cache: HeadKVCache | LatentKVCache, num_tokens: int) -> None:
    slots = cache.slots
    if (
        slots.dim() != 1
        or slots.stride(0) != 1
        or slots.numel() > num_tokens
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"cache slots {tuple(slots.shape)} are not a dense vector (int32 or int64) "
            f"of at most {num_tokens}"
        )


def _check_write_mask(cache: LatentKVCache) -> None:
    mask = cache.write_mask
    if mask is None:
        return
    if (
        mask.shape != cache.slots.shape
        or mask.dtype != torch.bool
        or mask.stride(0) != 1
        or mask.device != cache.slots.device
    ):
        raise ValueError(
            f"write mask {tuple(mask.shape)} is not a dense bool vector over "
            f"the {cache.slots.numel()} slots"
        )
    if cache.format is KVCacheFormat.FP8_PER_TOKEN_HEAD:
        raise ValueError("per-token-head planes take no write mask")


def _check_rotary(rotary: Rotary, num_tokens: int) -> None:
    positions = rotary.positions
    if (
        positions.ndim not in (1, 2)
        or positions.shape[-1] != num_tokens
        or positions.stride(-1) != 1
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"positions {tuple(positions.shape)} are not {num_tokens} dense rows "
            f"of int32 or int64"
        )
    table = rotary.cos_sin_cache
    if table.dtype != torch.float32 or table.dim() != 2 or not table.is_contiguous():
        raise ValueError("the cos/sin cache is dense fp32 rows")
    if rotary.rotary_dim % 2:
        raise ValueError(f"rotary width {rotary.rotary_dim} is odd")
    if positions.ndim == 2 and (
        rotary.mrope is None
        or positions.shape[0] != 3
        or len(rotary.mrope.section) != 3
        or min(rotary.mrope.section) < 0
        or sum(rotary.mrope.section) != rotary.rotary_dim // 2
    ):
        raise ValueError(
            "2-D positions are T/H/W rows whose M-RoPE sections split the rotary pairs"
        )


def _check_mxfp8_scales(cache: HeadKVCache, num_kv_heads: int, head_dim: int) -> None:
    if cache.k_cache.dtype != torch.float8_e4m3fn or head_dim != 128:
        raise ValueError("MXFP8 caches store 128-wide FP8 heads")
    page_tokens = cache.scales.page_tokens
    if page_tokens <= 0 or page_tokens % 128:
        raise ValueError(
            f"MXFP8 scale pages span a positive multiple of 128 tokens, not {page_tokens}"
        )
    pages = -(-cache.k_cache.shape[0] // page_tokens)
    scales_needed = pages * page_tokens * num_kv_heads * head_dim // 32
    if any(
        plane.dtype != torch.float8_e8m0fnu
        or plane.storage_offset() % 4
        or plane.numel() % 4
        or not plane.is_contiguous()
        or plane.numel() < scales_needed
        for plane in (cache.scales.k, cache.scales.v)
    ):
        raise ValueError(
            "MXFP8 scale planes are dense e8m0, one scale per 32 channels of every row"
        )


def _check_fp4_scales(cache: HeadKVCache, head_dim: int) -> None:
    scales = cache.scales
    if not valid_fp4_kv_layout(
        cache.k_cache,
        cache.v_cache,
        None if scales is None else scales.k,
        None if scales is None else scales.v,
        head_dim=head_dim,
    ):
        raise ValueError(
            "FP4 KV requires matching uint8 payload rows and inline or separate scales"
        )


def _check_mxfp4_scales(cache: HeadKVCache, head_dim: int) -> None:
    if cache.k_cache.dtype != torch.uint8 or cache.k_cache.dim() != 4:
        raise ValueError(
            "MXFP4 caches are [pages, rows, heads, head_dim // 2] packed E2M1 bytes"
        )
    if head_dim % 32 or head_dim & (head_dim - 1):
        raise ValueError(
            f"MXFP4 caches store power-of-two heads of 32-channel blocks, not {head_dim}"
        )
    pages, rows, heads, _ = cache.k_cache.shape
    shape = (pages, rows, heads, head_dim // 32)
    if any(
        plane.dtype != torch.uint8
        or plane.shape != shape
        or plane.stride()[1:] != (heads * head_dim // 32, head_dim // 32, 1)
        or plane.stride(0) != data.stride(0)
        for plane, data in (
            (cache.scales.k, cache.k_cache),
            (cache.scales.v, cache.v_cache),
        )
    ):
        raise ValueError(
            "MXFP4 scale planes are dense uint8 rows of one exponent per 32 "
            "channels, paged with their E2M1 planes"
        )


def _check_gqa_request(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
) -> None:
    """Reject a GQA request any solution would misread; metadata only."""
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"q is {q.dtype}; the prologue takes fp16 or bf16")
    if q.dim() not in (2, 3):
        raise ValueError(
            f"q {tuple(q.shape)} is not [tokens, heads * head_dim] or [tokens, heads, head_dim]"
        )
    num_tokens = q.shape[0]
    if cache.k_cache.dim() not in (3, 4):
        raise ValueError(
            f"key cache {tuple(cache.k_cache.shape)} is not [slots, heads, head_dim] "
            "rows or [pages, rows, heads, head_dim] pages"
        )
    num_kv_heads, cache_width = cache.k_cache.shape[-2:]
    head_dim = cache.head_dim
    cache_format = cache.format
    if (
        cache.v_cache.shape != cache.k_cache.shape
        or cache.v_cache.dtype != cache.k_cache.dtype
        or any(
            x.stride(-1) != 1 or (num_kv_heads > 1 and x.stride(-2) != cache_width)
            for x in (cache.k_cache, cache.v_cache)
        )
    ):
        raise ValueError(
            "key and value caches must be dense rows of one geometry and dtype"
        )
    if (
        q.stride(-1) != 1
        or q.shape[1:].numel() % head_dim
        or (q.dim() == 3 and q.shape[2] != head_dim)
    ):
        raise ValueError(f"q {tuple(q.shape)} is not dense {head_dim}-wide heads")
    if any(
        x.dim() != 2 or x.shape[1] != num_kv_heads * head_dim or x.stride(-1) != 1
        for x in (k, v)
    ):
        raise ValueError(
            f"k {tuple(k.shape)} / v {tuple(v.shape)} are not dense rows of the cache heads"
        )
    if not k.shape[0] == v.shape[0] == num_tokens:
        raise ValueError("q, k and v must have the same number of rows")
    if not k.dtype == v.dtype == q.dtype:
        raise ValueError("q, k and v must share a dtype")
    if any(_overlapping(x) for x in (q, k, v, cache.k_cache, cache.v_cache)):
        raise ValueError("q, k, v and the caches must not share addresses")
    # FP4 stores accept byte-aligned cache rows.
    aligned_rows = (
        (q, k, v)
        if cache_format is KVCacheFormat.FP4
        else (q, k, v, cache.k_cache, cache.v_cache)
    )
    if any(_misaligned(x) for x in aligned_rows):
        raise ValueError("q, k, v and the caches must start rows on 16-byte boundaries")
    if isinstance(norm, HeadNorm) and any(
        w.shape != (head_dim,) or w.stride(-1) != 1
        for w in (norm.q_weight, norm.k_weight)
    ):
        raise ValueError(f"norm weights are not dense [{head_dim}]")
    if isinstance(norm, RelativeHeadNorm):
        _check_relative_norm(norm, num_tokens, q.shape[1:].numel() // head_dim, q.dtype)
        if norm.kv_conv is not None:
            _check_kv_conv(norm.kv_conv, num_tokens, num_kv_heads * head_dim, q.dtype)
    if rotary is not None:
        _check_rotary(rotary, num_tokens)
        if rotary.rotary_dim > head_dim:
            raise ValueError(f"rotary width {rotary.rotary_dim} exceeds the head")
    _check_slots(cache, num_tokens)
    if isinstance(cache.scales, MXFP8Scales):
        _check_mxfp8_scales(cache, num_kv_heads, head_dim)
    if cache_format is KVCacheFormat.FP4:
        _check_fp4_scales(cache, head_dim)
    if isinstance(cache.scales, MXFP4Scales):
        _check_mxfp4_scales(cache, head_dim)
    if (
        cache_format is KVCacheFormat.FP8_PER_TENSOR
        and cache.k_cache.dtype != torch.float8_e4m3fn
    ):
        raise ValueError("per-tensor KV scales apply to an FP8 cache only")
    if cache_format is KVCacheFormat.NATIVE and cache.k_cache.dtype not in (
        q.dtype,
        torch.bfloat16,
    ):
        raise ValueError(
            f"a native cache holds {q.dtype} or bf16 rows, not {cache.k_cache.dtype}"
        )


def _check_mla_request(
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
) -> None:
    """Reject an MLA request any solution would misread; metadata only."""
    if query.dim() != 3:
        raise ValueError(f"query {tuple(query.shape)} is not [tokens, heads, channels]")
    prepared_fp8 = query.dtype is torch.float8_e4m3fn
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(
            f"query is {query.dtype}; the prologue takes fp16, bf16 or a prepared FP8 prefix"
        )
    if prepared_fp8 and (
        expanded is not None
        or rotary is not None
        or cache is None
        or cache.format is not KVCacheFormat.FP8
    ):
        raise ValueError(
            "a prepared FP8 query requires absorbed NoPE attention with an FP8 cache"
        )
    if q_pe.dim() != 3 or latent_cache.dim() != 2:
        raise ValueError(
            f"q_pe {tuple(q_pe.shape)} and latent_cache {tuple(latent_cache.shape)} are "
            f"not [tokens, heads, rope] and [tokens, rank + rope]"
        )
    num_tokens, num_heads, width = query.shape
    rope_dim = q_pe.shape[-1]
    kv_lora_rank = latent_cache.shape[-1] - rope_dim
    if latent_cache.shape[0] != num_tokens or kv_lora_rank <= 0:
        raise ValueError(
            f"latent_cache {tuple(latent_cache.shape)} is not [{num_tokens}, rank + {rope_dim}]"
        )
    if q_pe.shape != (num_tokens, num_heads, rope_dim):
        raise ValueError(
            f"q_pe {tuple(q_pe.shape)} does not match query {tuple(query.shape)}"
        )
    if prepared_fp8:
        if q_pe.dtype != latent_cache.dtype or q_pe.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                "a prepared FP8 query takes fp16/bf16 tail and latent rows"
            )
    elif not q_pe.dtype == latent_cache.dtype == query.dtype:
        raise ValueError("query, q_pe and latent_cache must share a dtype")
    if any(x.stride(-1) != 1 for x in (query, q_pe, latent_cache)):
        raise ValueError("query, q_pe and latent_cache must be dense channels")
    if any(_overlapping(x) for x in (query, q_pe, latent_cache)):
        raise ValueError("query, q_pe and latent_cache must not share addresses")
    if any(_misaligned(x) for x in (query, q_pe, latent_cache)):
        raise ValueError(
            "query, q_pe and latent_cache must start rows on 16-byte boundaries"
        )
    rope_view = query[..., width - rope_dim :]
    if (
        q_pe.numel()
        and q_pe.data_ptr() == rope_view.data_ptr()
        and _strides(q_pe) != _strides(rope_view)
    ):
        raise ValueError("q_pe at the query's RoPE channels must be that view")
    if rope_dim and rope_dim not in CUDA_ROPE_HEAD_DIMS:
        raise ValueError(
            f"MLA RoPE is 64, 128, 256 or 512 channels wide, or absent, not {rope_dim}"
        )
    if cache is None:
        if expanded is not None:
            raise ValueError("the store-less MLA prologue serves absorbed attention")
    else:
        _check_latent_cache(cache, query, num_tokens, kv_lora_rank, rope_dim)
    if rotary is not None:
        if rotary.mrope is not None:
            raise ValueError("MLA does not take multimodal RoPE")
        _check_rotary(rotary, num_tokens)
        if rotary.rotary_dim != rope_dim:
            raise ValueError(
                f"rotary width {rotary.rotary_dim} is not the {rope_dim} RoPE channels"
            )
    if expanded is None and width - rope_dim != kv_lora_rank:
        raise ValueError("an absorbed query's non-RoPE part is kv_lora_rank wide")
    if expanded is not None and (
        expanded.k_nope.shape != (num_tokens, num_heads, width - rope_dim)
        or expanded.value.dim() != 3
        or expanded.value.shape[:2] != (num_tokens, num_heads)
        or not expanded.k_nope.dtype == expanded.value.dtype == query.dtype
        or expanded.k_nope.stride(-1) != 1
        or expanded.value.stride(-1) != 1
        or _overlapping(expanded.k_nope)
        or _overlapping(expanded.value)
    ):
        raise ValueError(
            f"expanded k_nope {tuple(expanded.k_nope.shape)} / value "
            f"{tuple(expanded.value.shape)} are not dense heads of query {tuple(query.shape)}"
        )


def check_latent_store(latent: torch.Tensor, cache: LatentKVCache) -> None:
    """Reject a latent store any solution would misread; metadata only.

    Args:
        latent: Rotated latent rows ``[num_tokens, kv_lora_rank + rope_dim]``
            in the activation dtype, as :func:`mla_prologue` returns them
            without a cache.
        cache: Latent cache destination, native or packed MXFP8 rows.
    """
    if latent.dim() != 2 or latent.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"latent {tuple(latent.shape)} {latent.dtype} is not fp16/bf16 "
            "[tokens, rank + rope]"
        )
    if latent.stride(-1) != 1 or _overlapping(latent) or _misaligned(latent):
        raise ValueError("latent rows must be dense, 16-byte aligned and non-aliasing")
    if cache.format not in (KVCacheFormat.NATIVE, KVCacheFormat.MXFP8_PACKED):
        raise ValueError(
            "latent_store writes native or packed MXFP8 latent caches only"
        )
    _check_latent_cache(cache, latent, latent.shape[0], 0, latent.shape[-1])


def _check_latent_cache(
    cache: LatentKVCache,
    activation: torch.Tensor,
    num_tokens: int,
    kv_lora_rank: int,
    rope_dim: int,
) -> None:
    _check_slots(cache, num_tokens)
    _check_write_mask(cache)
    if cache.format is KVCacheFormat.MXFP8_PACKED:
        width = kv_lora_rank + rope_dim
        rows = cache.kv_cache.rows
        record_bytes = packed_mxfp8_row_bytes(width)
        if (
            rows.dtype != torch.uint8
            or rows.dim() != 3
            or rows.shape[1:] != (1, record_bytes)
            or rows.stride(-1) != 1
            or _overlapping(rows)
        ):
            raise ValueError(
                f"packed MXFP8 needs uint8 [slots, 1, {record_bytes}] cache rows"
            )
        return
    if cache.format is KVCacheFormat.FP8_PER_TOKEN_HEAD:
        planes = cache.kv_cache
        rows = (
            (planes.latent, kv_lora_rank),
            (planes.scale, 1),
            (planes.rope, rope_dim),
        )
        malformed = (
            f"per-token-head planes are not dense [slots, 1, ·] of {kv_lora_rank} "
            f"latent, 1 scale and {rope_dim} RoPE channels"
        )
    else:
        rows = ((cache.kv_cache, kv_lora_rank + rope_dim),)
        malformed = (
            f"latent cache rows require [slots, 1, {kv_lora_rank + rope_dim}] "
            "or [pages, page_size, 1, width]"
        )
    cache_dims = (3,) if cache.format is KVCacheFormat.FP8_PER_TOKEN_HEAD else (3, 4)
    if any(
        p.dim() not in cache_dims
        or p.shape[-2] != 1
        or p.shape[-1] != channels
        or p.stride(-1) != 1
        or _overlapping(p)
        for p, channels in rows
    ):
        raise ValueError(malformed)
    if cache.format is KVCacheFormat.FP8_PER_TOKEN_HEAD and (
        planes.scale.dtype != torch.float32
        or not planes.latent.shape[0] == planes.scale.shape[0] == planes.rope.shape[0]
    ):
        raise ValueError(
            "per-token-head planes share one row count and hold fp32 scales"
        )
    if cache.format is KVCacheFormat.NATIVE and cache.kv_cache.dtype not in (
        activation.dtype,
        torch.bfloat16,
    ):
        raise ValueError(
            f"a native cache holds {activation.dtype} or bf16 rows, not "
            f"{cache.kv_cache.dtype}"
        )
