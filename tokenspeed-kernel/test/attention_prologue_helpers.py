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

"""Shared inputs and fp64 checks for the attention prologue tests.

``ops/attention/test_attention_prologue.py`` covers the portable solutions and
``nvidia/ops/attention/test_fused_attention_prologue.py`` the NVIDIA ones; both
check "rounded once" against the same fp64 norm and rotation.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.numerics.torch.attention.prologue import (
    torch_head_norm_rope,
)
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    LatentKVCache,
    MRope,
    RopeStyle,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.platform import current_platform

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
POISON = 0x5A
# (explicit mantissa bits, smallest normal exponent) of each output dtype.
_FLOAT_FORMATS = {torch.float16: (10, -14), BF16: (7, -126), FP8: (3, -6)}


def cos_sin_cache(rotary_dim: int, max_pos: int = 4096) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).cuda()


def poisoned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    width = shape[-1] * torch.empty((), dtype=dtype).element_size()
    raw = torch.full((*shape[:-1], width), POISON, dtype=torch.uint8, device="cuda")
    return raw.view(dtype)


def gqa_cache(
    slots: int, heads: int, dim: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    return poisoned((slots, heads, dim), dtype), poisoned((slots, heads, dim), dtype)


def qkv(
    tokens: int, hq: int, hkv: int, dim: int, seed: int, dtype: torch.dtype = BF16
) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        tokens, (hq + 2 * hkv) * dim, dtype=dtype, device="cuda", generator=g
    )


def split(qkv: torch.Tensor, hq: int, hkv: int, dim: int):
    return qkv.split([hq * dim, hkv * dim, hkv * dim], dim=-1)


def slots(tokens: int, total: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randperm(total, device="cuda", generator=g)[:tokens].to(torch.int64)


def bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _byte_mismatch_message(a: torch.Tensor, b: torch.Tensor, name: str) -> str:
    """Describe the first 16 differences in flattened contiguous logical bytes."""
    description = (
        f"{name}: a(dtype={a.dtype}, shape={tuple(a.shape)}), "
        f"b(dtype={b.dtype}, shape={tuple(b.shape)})"
    )
    if a.shape != b.shape or a.dtype != b.dtype:
        return (
            f"{description}; shape/dtype mismatch; mismatch_byte_count=not comparable"
        )
    a_bytes = a.contiguous().view(torch.uint8).flatten()
    b_bytes = b.contiguous().view(torch.uint8).flatten()
    different = (a_bytes != b_bytes).nonzero().flatten()
    first = different[:16]
    return (
        f"{description}; mismatch_byte_count={different.numel()}; "
        f"byte_offsets={first.tolist()}; "
        f"a_uint8={a_bytes[first].tolist()}; b_uint8={b_bytes[first].tolist()}"
    )


def assert_bytes_equal(a: torch.Tensor, b: torch.Tensor, *, name: str) -> None:
    """Keep the byte predicate unchanged; gather diagnostics only on failure.

    Offsets address flattened contiguous logical bytes, not gaps in a strided
    tensor's storage. Incompatible shape/dtype metadata is reported without
    trying to broadcast different byte layouts.
    """
    assert bytes_equal(a, b), _byte_mismatch_message(a, b, name)


def assert_agree(a: torch.Tensor, b: torch.Tensor) -> None:
    """Byte-equal; on AMD two solutions' fp16 results are allowed one ulp apart."""
    if bytes_equal(a, b):
        return
    assert current_platform().is_amd and a.dtype is torch.float16, "bytes differ"
    differ = (a != b).float().mean().item()
    gap = (a.float() - b.float()).abs().max().item()
    assert torch.allclose(
        a.float(), b.float(), rtol=2**-10, atol=2**-14
    ), f"{differ:.1%} of the fp16 values differ, by up to {gap}"


def head_norm(head_dim: int, weight_offset: float, seed: int) -> HeadNorm:
    """Random weights around what a model of this offset stores."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def weight() -> torch.Tensor:
        w = torch.rand(head_dim, device="cuda", generator=g) - 0.5
        return (w if weight_offset else w + 1.0).to(BF16)

    return HeadNorm(
        weight(),
        weight(),
        weight_offset,
        1e-6,
        round_before_rope=False,
        batch_invariant=False,
    )


def run_gqa(
    solution: str | None,
    qkv: torch.Tensor,
    hq: int,
    hkv: int,
    head_dim: int,
    *,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    fmt: KVCacheFormat,
    return_kv: bool,
    slots: torch.Tensor,
    total: int,
    strided_q: bool = False,
) -> list[torch.Tensor]:
    """Query, key cache, value cache, then the returned key and value."""
    q, k, v = split(qkv.clone(), hq, hkv, head_dim)
    if strided_q:
        q = torch.stack(
            (q.view(-1, hq, head_dim), torch.zeros_like(q).view(-1, hq, head_dim)),
            dim=2,
        ).unbind(2)[0]
    k_cache, v_cache = gqa_cache(
        total, hkv, head_dim, qkv.dtype if fmt is KVCacheFormat.NATIVE else FP8
    )
    out = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=HeadKVCache(k_cache=k_cache, v_cache=v_cache, scales=None, slots=slots),
        query_dtype=q.dtype,
        return_kv=return_kv,
        solution=solution,
        override=None,
    )
    assert (out.k is not None) == (out.v is not None) == return_kv
    return [out.q.flatten(1), k_cache, v_cache] + (
        [out.k.flatten(1), out.v.flatten(1)] if return_kv else []
    )


def mla_inputs(tokens: int, heads: int, rank: int, rope: int, seed: int):
    """Absorbed query's non-RoPE part, its RoPE part, and the latent rows."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_nope = torch.randn(tokens, heads, rank, dtype=BF16, device="cuda", generator=g)
    q_pe = torch.randn(tokens, heads, rope, dtype=BF16, device="cuda", generator=g)
    latent = torch.randn(tokens, rank + rope, dtype=BF16, device="cuda", generator=g)
    return q_nope, q_pe, latent


def mla_query(q_nope: torch.Tensor, rope: int) -> torch.Tensor:
    tokens, heads, rank = q_nope.shape
    query = q_nope.new_empty(tokens, heads, rank + rope)
    query[..., :rank] = q_nope
    return query


def poisoned_latent(total: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    return poisoned((total, 1, width), dtype)


def latent_target(
    kv_cache,
    slots: torch.Tensor,
    sanitize: bool = False,
    write_mask: torch.Tensor | None = None,
) -> LatentKVCache:
    return LatentKVCache(
        kv_cache=kv_cache, sanitize=sanitize, slots=slots, write_mask=write_mask
    )


def reference_heads(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`torch_head_norm_rope` of ``[num_tokens, heads * head_dim]`` rows
    under a prologue's norm and rotary configuration."""
    return torch_head_norm_rope(
        x,
        head_dim,
        norm_weight=None if norm is None else weight,
        norm_weight_offset=0.0 if norm is None else norm.weight_offset,
        norm_eps=0.0 if norm is None else norm.eps,
        cos_sin_cache=None if rotary is None else rotary.cos_sin_cache,
        positions=None if rotary is None else rotary.positions,
        neox=rotary is not None and rotary.style is RopeStyle.NEOX,
        mrope_section=(
            None if rotary is None or rotary.mrope is None else rotary.mrope.section
        ),
        mrope_interleaved=rotary is not None
        and rotary.mrope is not None
        and rotary.mrope.interleaved,
    )


def assert_rounded_once(
    out: torch.Tensor, ref: torch.Tensor, magnitude: torch.Tensor
) -> None:
    """``out`` is ``ref`` rounded once to its dtype: within half a unit in the
    last place, plus fp32 noise on the ``magnitude`` of the terms it sums."""
    if ref.numel() == 0:
        return
    mantissa_bits, min_exponent = _FLOAT_FORMATS[out.dtype]
    mantissa, exponent = torch.frexp(ref)
    half_ulp = torch.ldexp(
        torch.ones_like(ref), exponent.clamp(min=min_exponent + 1) - mantissa_bits - 2
    )
    # Below a normal power of two the spacing halves, so a result there gets half.
    below = (
        (mantissa.abs() == 0.5)
        & (exponent > min_exponent + 1)
        & (out.double().abs() < ref.abs())
    )
    half_ulp = torch.where(below, half_ulp / 2, half_ulp)
    allowed = torch.where(ref == 0, 0.0, half_ulp) + 2.0**-20 * magnitude
    error = (out.double() - ref).abs()
    worst = int((error - allowed).argmax())
    assert (
        error.flatten()[worst] <= allowed.flatten()[worst]
    ), f"{out.flatten()[worst]} is not {ref.flatten()[worst]} rounded once"


def assert_gqa_rounds_once(
    solution: str,
    head_dim: int,
    rotary_dim: int,
    style: RopeStyle | None,
    weight_offset: float | None,
    mrope: MRope | None,
    fmt: KVCacheFormat,
    dtype: torch.dtype,
) -> None:
    """Query, returned key and value, and both cache rows are the fp64 norm and
    rotation rounded once; 65 tokens span more than one Triton tile."""
    hq, hkv, tokens = 8, 2, 65
    inputs = qkv(tokens, hq, hkv, head_dim, seed=head_dim + rotary_dim, dtype=dtype)
    g = torch.Generator(device="cuda").manual_seed(1)
    norm = None if weight_offset is None else head_norm(head_dim, weight_offset, 2)
    rotary = None
    if style is not None:
        shape = (tokens,) if mrope is None else (3, tokens)
        positions = torch.randint(0, 4096, shape, device="cuda", generator=g)
        rotary = Rotary(cos_sin_cache(rotary_dim), positions, style, mrope)
    q_out, k_cache, v_cache, k_out, v_out = run_gqa(
        solution,
        inputs,
        hq,
        hkv,
        head_dim,
        norm=norm,
        rotary=rotary,
        fmt=fmt,
        return_kv=True,
        slots=torch.arange(tokens, device="cuda"),
        total=tokens,
    )
    q, k, v = split(inputs, hq, hkv, head_dim)
    q_weight = None if norm is None else norm.q_weight
    k_weight = None if norm is None else norm.k_weight
    ref_k = reference_heads(k, k_weight, norm, rotary, head_dim)
    assert_rounded_once(q_out, *reference_heads(q, q_weight, norm, rotary, head_dim))
    assert_rounded_once(k_out, *ref_k)
    assert_rounded_once(k_cache.flatten(1), *ref_k)
    assert_rounded_once(v_out, v.double(), v.double().abs())
    assert_rounded_once(v_cache.flatten(1), v.double(), v.double().abs())
