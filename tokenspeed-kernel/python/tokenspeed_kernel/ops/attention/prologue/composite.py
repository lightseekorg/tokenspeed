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

"""Step-by-step attention prologues: the portable path that chains the step kernels."""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel.ops.attention.prologue.types import (
    BOOLS,
    KV_CONVS,
    ROPE_STYLES,
    ConvStream,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    KVShortConv,
    LatentKVCache,
    MLAExpandedKV,
    MLAPrologueOutput,
    MRope,
    RelativeHeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.embedding import apply_rope, apply_rope_mla
from tokenspeed_kernel.ops.kvcache._triton.fp8_packed_latent import (
    store_fp8_packed_latent,
)
from tokenspeed_kernel.ops.kvcache._triton.mxfp8_latent import store_mxfp8_latent
from tokenspeed_kernel.ops.kvcache.per_token_head import store_latent_per_token_head
from tokenspeed_kernel.ops.kvcache.triton import (
    fused_fp8_set_kv_buffer,
    quantize_store_kv_fp4,
    quantize_store_kv_mxfp8,
    set_mla_kv_buffer_triton,
    store_kv_cache,
)
from tokenspeed_kernel.ops.layernorm import qk_rmsnorm
from tokenspeed_kernel.ops.quantization.triton import fp8_quantize
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@lru_cache
def _mrope_rows(mrope: MRope, device: torch.device) -> torch.Tensor:
    """The T/H/W position row that drives each rotary pair."""
    rows = torch.repeat_interleave(torch.arange(3), torch.tensor(mrope.section))
    if mrope.interleaved:
        pair = torch.arange(sum(mrope.section))
        rows = torch.zeros_like(pair)
        rows[(pair % 3 == 1) & (pair < 3 * mrope.section[1])] = 1
        rows[(pair % 3 == 2) & (pair < 3 * mrope.section[2])] = 2
    return rows.to(device)


def _rope_table(rotary: Rotary) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and cos/sin table for ``embedding.rope``; multimodal RoPE
    gathers each rotary pair's row, so the rotation itself is plain RoPE."""
    positions = rotary.positions
    if positions.ndim == 1:
        return positions, rotary.cos_sin_cache
    rows = _mrope_rows(rotary.mrope, positions.device).repeat(2)
    pairs = torch.arange(rotary.rotary_dim, device=positions.device)
    table = rotary.cos_sin_cache[positions][rows, :, pairs].transpose(0, 1)
    return (
        torch.arange(positions.shape[-1], device=positions.device),
        table.contiguous(),
    )


def _write_kv(
    cache: HeadKVCache, k: torch.Tensor, v: torch.Tensor, enable_pdl: bool
) -> None:
    rows = cache.slots.numel()
    if rows == 0:
        return
    k = k[:rows].view(rows, cache.k_cache.shape[-2], cache.head_dim)
    v = v[:rows].view(rows, cache.v_cache.shape[-2], cache.head_dim)
    if cache.format is KVCacheFormat.NATIVE:
        store_kv_cache(
            k, v, cache.k_cache, cache.v_cache, cache.slots, enable_pdl=enable_pdl
        )
    elif cache.format is KVCacheFormat.FP8:
        fused_fp8_set_kv_buffer(
            k,
            v,
            cache.k_cache,
            cache.v_cache,
            cache.slots,
            page_size=cache.k_cache.shape[1] if cache.k_cache.ndim == 4 else 1,
            enable_pdl=enable_pdl,
        )
    elif cache.format is KVCacheFormat.FP4:
        scales = cache.scales
        quantize_store_kv_fp4(
            k,
            v,
            cache.k_cache,
            cache.v_cache,
            None if scales is None else scales.k,
            None if scales is None else scales.v,
            cache.slots,
            enable_pdl=enable_pdl,
        )
    else:
        quantize_store_kv_mxfp8(
            k,
            v,
            cache.k_cache,
            cache.v_cache,
            cache.scales.k,
            cache.scales.v,
            cache.slots,
            page_tokens=cache.scales.page_tokens,
            enable_pdl=enable_pdl,
        )


@register_kernel(
    "attention",
    "gqa_prologue",
    name="composite_gqa_prologue",
    solution="composite",
    features=frozenset({"materialized_qk_norm"}),
    capability=CapabilityRequirement(vendors=frozenset({"amd", "ascend", "nvidia"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PORTABLE,
    traits={
        "has_norm": BOOLS,
        "relative_norm": BOOLS,
        "kv_conv": KV_CONVS,
        "kv_format": frozenset({"native", "fp8", "mxfp8", "fp4"}),
        "kv_convert": BOOLS,
        "mrope": BOOLS,
        "partial_rotary": BOOLS,
        "return_kv": BOOLS,
        "rope_style": ROPE_STYLES,
    },
)
def composite_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    if isinstance(norm, RelativeHeadNorm):
        return _relative_prologue(q, k, v, norm, rotary, cache, return_kv, enable_pdl)
    q = q.flatten(1)
    if norm is not None:
        q, k = qk_rmsnorm(
            q,
            k,
            norm.q_weight,
            norm.k_weight,
            norm.eps,
            weight_offset=norm.weight_offset,
        )
    if rotary is not None:
        positions, table = _rope_table(rotary)
        q, k = apply_rope(
            positions,
            q,
            k,
            cache.head_dim,
            table,
            is_neox=rotary.style is RopeStyle.NEOX,
        )
    _write_kv(cache, k, v, enable_pdl)
    return GQAPrologueOutput(
        q=q.to(query_dtype),
        k=k if return_kv else None,
        v=v if return_kv else None,
    )


def _relative_prologue(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: RelativeHeadNorm,
    rotary: Rotary | None,
    cache: HeadKVCache,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    """The K/V convolution, ``rel_mha_head_norms``, then the cache store of
    its K/V rows."""
    # The relative-attention kernels import the prologue's types.
    from tokenspeed_kernel.ops.attention.rmha._triton.head_norms import (
        rel_mha_head_norms,
    )

    if rotary is not None:
        raise ValueError("relative head steps take no rotary embedding")
    kv_heads, head_dim = cache.k_cache.shape[-2], cache.head_dim
    tokens = q.shape[0]
    if norm.kv_conv is not None:
        k = _convolve(k, norm.kv_conv.k, norm.kv_conv)
        v = _convolve(v, norm.kv_conv.v, norm.kv_conv)
    q, k, v, rel_logits = rel_mha_head_norms(
        q.view(tokens, -1, head_dim),
        k.view(tokens, kv_heads, head_dim),
        v.view(tokens, kv_heads, head_dim),
        norm.relative,
        q_scale=norm.q_scale,
        k_scale=norm.k_scale,
        rel_scale=norm.rel_scale,
        output_scale=norm.q_output_scale,
        q_threshold=norm.q_threshold,
        k_threshold=norm.k_threshold,
        rel_threshold=norm.rel_threshold,
        clip_eps=norm.clip_eps,
        value_norm_eps=norm.value_norm_eps,
        rel_projection=norm.projection,
    )
    k, v = k.flatten(1), v.flatten(1)
    _write_kv(cache, k, v, enable_pdl)
    return GQAPrologueOutput(
        q=q.flatten(1),
        k=k if return_kv else None,
        v=v if return_kv else None,
        rel_logits=rel_logits,
    )


def _convolve(x: torch.Tensor, stream: ConvStream, conv: KVShortConv) -> torch.Tensor:
    # The conv kernels import the attention package.
    from tokenspeed_kernel.ops.conv import inkling_ring_sconv

    batch = conv.batch
    return inkling_ring_sconv(
        x,
        stream.weight,
        stream.ring,
        batch.cu_seqlens,
        batch.seq_idx,
        batch.cache_indices,
        batch.has_initial_state,
        batch.seq_lens,
        batch.block_table,
        stream.checkpoint,
        None,
        num_extends=batch.num_extends,
        publish_live=batch.publish_live,
        dynamic_weights=stream.dynamic_weights,
        output_scale=conv.output_scale,
        token_range=None,
    )


def _rope_quantize(
    rotary: Rotary | None,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_mla(
        positions=None if rotary is None else rotary.positions,
        q_rope=q_pe,
        k_rope=k_pe,
        q_nope=q_nope,
        k_nope=k_nope,
        cos_sin_cache=None if rotary is None else rotary.cos_sin_cache,
        is_neox=rotary is not None and rotary.style is RopeStyle.NEOX,
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
    )


def composite_latent_store(
    latent: torch.Tensor, *, kv_lora_rank: int, cache: LatentKVCache, enable_pdl: bool
) -> None:
    """Store rotated latent rows into a native or packed MXFP8 latent cache.

    The composite prologue's own store step, for rows ``mla_prologue(cache=None)``
    rotated (and a caller may have gathered from other ranks since): the
    leading ``cache.slots.numel()`` rows land at their slots, split at
    ``kv_lora_rank`` into the latent and RoPE parts the store kernel takes.
    """
    rows = cache.slots.numel()
    latent_rows = latent[:rows].unsqueeze(1)
    _write_latent(
        cache,
        latent_rows[..., :kv_lora_rank],
        latent_rows[..., kv_lora_rank:],
        enable_pdl,
    )


def _rotate_absorbed(
    query: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    rotary: Rotary | None,
    q_nope_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    """Assemble the query's RoPE channels from ``q_pe`` and rotate them with
    the key RoPE rows in the activation dtype; returns the rotated key rows
    (``k_pe`` itself when the kernel rotated in place)."""
    q_rope = query[..., q_nope_dim:]
    if q_pe.data_ptr() != q_rope.data_ptr():
        q_rope.copy_(q_pe)
    if rotary is None:
        return k_pe
    q_rot, k_rot = apply_rope(
        rotary.positions,
        q_rope,
        k_pe,
        rope_dim,
        rotary.cos_sin_cache,
        is_neox=rotary.style is RopeStyle.NEOX,
    )
    if q_rot.data_ptr() != q_rope.data_ptr():
        q_rope.copy_(q_rot)
    return k_rot


def _write_latent(
    cache: LatentKVCache, k_nope: torch.Tensor, k_rope: torch.Tensor, enable_pdl: bool
) -> None:
    if cache.slots.numel() == 0:
        return
    if cache.format is KVCacheFormat.FP8_PACKED:
        packed = cache.kv_cache
        store_fp8_packed_latent(
            packed.rows,
            cache.slots,
            k_nope,
            k_rope,
            scale_floor=packed.scale_floor,
            sanitize=cache.sanitize,
            write_mask=cache.write_mask,
            enable_pdl=enable_pdl,
        )
        return
    if cache.format is KVCacheFormat.MXFP8_PACKED:
        store_mxfp8_latent(
            cache.kv_cache.rows,
            cache.slots,
            k_nope,
            k_rope,
            sanitize=cache.sanitize,
            write_mask=cache.write_mask,
        )
        return
    if cache.format is KVCacheFormat.FP8_PER_TOKEN_HEAD:
        planes = cache.kv_cache
        store_latent_per_token_head(
            planes.latent,
            planes.scale,
            planes.rope,
            cache.slots,
            k_nope,
            k_rope,
            sanitize=cache.sanitize,
        )
        return
    set_mla_kv_buffer_triton(
        cache.kv_cache,
        cache.slots,
        k_nope,
        k_rope,
        enable_pdl=enable_pdl,
        sanitize=cache.sanitize,
        write_mask=cache.write_mask,
        warm_variants=is_warming_up(),
    )


@register_kernel(
    "attention",
    "mla_prologue",
    name="ascend_composite_mla_prologue",
    solution="composite",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(("query",), "dense", {torch.bfloat16}),
    priority=Priority.PORTABLE,
    traits={
        "expanded": BOOLS,
        "full_write": BOOLS,
        "kv_format": frozenset({"native"}),
        "kv_convert": frozenset({False}),
        "rope_style": ROPE_STYLES,
        "sanitize": BOOLS,
        "store": BOOLS,
    },
)
@register_kernel(
    "attention",
    "mla_prologue",
    name="composite_mla_prologue",
    solution="composite",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(("query",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PORTABLE,
    traits={
        "expanded": BOOLS,
        "full_write": BOOLS,
        "kv_format": frozenset(
            {"native", "fp8", "fp8_packed", "fp8_per_token_head", "mxfp8_packed"}
        ),
        "kv_convert": BOOLS,
        "rope_style": ROPE_STYLES,
        "sanitize": BOOLS,
        "store": BOOLS,
    },
)
def composite_mla_prologue(
    *,
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
    enable_pdl: bool,
) -> MLAPrologueOutput:
    num_heads, rope_dim = q_pe.shape[1:]
    q_nope_dim = query.shape[-1] - rope_dim
    rank = latent_cache.shape[-1] - rope_dim
    latent = latent_cache.unsqueeze(1)
    k_nope, k_pe = latent[..., :rank], latent[..., rank:]
    key = value = None
    if cache is None:
        # The store-less form: the native arm's rotation with the rotated
        # key rows left in the latent for ``latent_store`` -- the same bytes
        # the native-cache path below writes, since both round the rotation
        # once.
        k_rot = _rotate_absorbed(query, q_pe, k_pe, rotary, q_nope_dim, rope_dim)
        if k_rot.data_ptr() != k_pe.data_ptr():
            k_pe.copy_(k_rot)
        return MLAPrologueOutput(query=query, key=None, value=None, latent=latent_cache)
    rows = cache.slots.numel()
    if cache.format is KVCacheFormat.FP8:
        if expanded is None:
            query, latent = _rope_quantize(
                rotary, query[..., :q_nope_dim], q_pe, k_nope, k_pe
            )
            k_nope, k_pe = latent[..., :rank], latent[..., rank:]
        else:
            k_rope = k_pe.expand(-1, num_heads, -1)
            query, key = _rope_quantize(
                rotary, query[..., :q_nope_dim], q_pe, expanded.k_nope, k_rope
            )
            value = expanded.value
            value = fp8_quantize(value.reshape(-1, value.shape[-1])).view(value.shape)
            k_pe = key[:, :1, q_nope_dim:]
    else:
        if expanded is not None:
            # Fresh outputs: a graph segment runs this ahead of a break that reads the inputs.
            query, k_pe = query.clone(), k_pe.clone()
        k_pe = _rotate_absorbed(query, q_pe, k_pe, rotary, q_nope_dim, rope_dim)
        if expanded is not None:
            key = torch.cat((expanded.k_nope, k_pe.expand(-1, num_heads, -1)), dim=-1)
            value = expanded.value
    _write_latent(cache, k_nope[:rows], k_pe[:rows], enable_pdl)
    return MLAPrologueOutput(query=query, key=key, value=value)
