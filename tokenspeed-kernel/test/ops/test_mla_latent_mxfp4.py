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

"""MXFP4 MLA latent rows: the store's bytes against an independent codec, the
gather's decode, the MLA prologue's write, and sparse MLA over the packed rows
against an FP32 reference."""

from __future__ import annotations

import pytest
import torch
from attention_prologue_helpers import latent_target, mla_inputs, mla_query
from tokenspeed_kernel.ops.attention.dsa.mxfp4 import (
    mxfp4_sparse_mla_attention,
    mxfp4_sparse_mla_decode,
    mxfp4_sparse_mla_prefill,
)
from tokenspeed_kernel.ops.attention.prologue import (
    KVCacheFormat,
    mla_prologue,
)
from tokenspeed_kernel.ops.kvcache.mla_mxfp4 import (
    dequant_gather_mla_latent_mxfp4,
    mla_mxfp4_row_bytes,
    mla_mxfp8_query_bytes,
    quantize_store_mla_latent_mxfp4,
)
from tokenspeed_kernel.platform import current_platform

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

RANK, ROPE = 512, 64
ROW = mla_mxfp4_row_bytes(RANK, ROPE)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FLT_MIN = torch.finfo(torch.float32).tiny
_BF16_MAX = torch.finfo(torch.bfloat16).max
_QK_FORMATS = [
    "bf16",
    pytest.param(
        "mxfp8",
        marks=pytest.mark.skipif(
            not current_platform().is_cdna4, reason="block-scaled MFMA is gfx950's"
        ),
    ),
]


def _pow2_exponent_at_least(x: torch.Tensor) -> torch.Tensor:
    """Biased exponent of the smallest power of two >= x (x > 0, FP32)."""
    mantissa, exponent = torch.frexp(x)
    return exponent - 1 + (mantissa != 0.5).to(exponent.dtype) + 127


def _encode_e2m1(y: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 code, ties to the even code, sign in bit 3."""
    table = torch.tensor(_E2M1, device=y.device)
    dist = (y.abs().clamp(max=6.0)[..., None] - table).abs()
    nearest = dist == dist.amin(-1, keepdim=True)
    even = torch.arange(8, device=y.device) % 2 == 0
    # Two nearest codes are neighbours, one of them even.
    code = torch.where(
        nearest.sum(-1) > 1,
        (nearest & even).to(torch.int32).argmax(-1),
        nearest.to(torch.int32).argmax(-1),
    )
    return code | (torch.signbit(y).to(torch.int32) << 3)


def _reference_rows(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """The uint8 MXFP4 rows of ``latent`` and ``rope``, by the OCP MX rule."""
    n = latent.shape[0]
    groups = latent.float().view(n, RANK // 32, 32)
    amax = groups.abs().amax(-1).clamp(min=6.0 * _FLT_MIN)
    exponent = _pow2_exponent_at_least(amax / 6.0).clamp(max=254)
    scale = torch.ldexp(torch.ones_like(amax), exponent - 127)
    codes = _encode_e2m1(groups / scale[..., None]).view(n, RANK)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    rope_bytes = rope.to(torch.bfloat16).contiguous().view(torch.uint8)
    return torch.cat([packed, exponent.to(torch.uint8), rope_bytes], dim=1)


def _decode_rows(rows: torch.Tensor) -> torch.Tensor:
    """FP32 ``[n, RANK + ROPE]`` values of uint8 MXFP4 rows."""
    n = rows.shape[0]
    packed = rows[:, : RANK // 2].to(torch.int32)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(n, RANK)
    table = torch.tensor(_E2M1, device=rows.device)
    values = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    exponent = rows[:, RANK // 2 : RANK // 2 + RANK // 32].to(torch.int32)
    scale = torch.ldexp(torch.ones(exponent.shape, device=rows.device), exponent - 127)
    latent = (values.view(n, -1, 32) * scale[..., None]).view(n, RANK)
    rope = rows[:, RANK // 2 + RANK // 32 :].contiguous().view(torch.bfloat16)
    return torch.cat([latent, rope.float()], dim=1)


def _cache(slots: int, paged: bool) -> torch.Tensor:
    """A zeroed uint8 cache view: ``[slots, 1, ROW]``, or pages of 64 rows
    whose page stride is padded past the rows, as an arena field's is."""
    if not paged:
        return torch.zeros(slots, 1, ROW, dtype=torch.uint8, device="cuda")
    pages = -(-slots // 64)
    backing = torch.zeros(pages, 64 * ROW + 256, dtype=torch.uint8, device="cuda")
    return backing[:, : 64 * ROW].view(pages, 64, 1, ROW)


def _rows(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    if cache.dim() == 3:
        return cache[slots, 0]
    return cache[slots // 64, slots % 64, 0]


def _latent(tokens: int, seed: int, dtype=torch.bfloat16) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, RANK + ROPE, device="cuda", generator=g)
    # Groups across a wide range of magnitudes, a zero group and exact ties.
    x[:, :RANK] *= torch.logspace(-30, 30, RANK // 32, base=2.0, device="cuda")[
        None
    ].repeat_interleave(32, dim=1)
    x[0, :32] = 0
    x[0, 32:64] = torch.tensor(
        [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] * 4, device="cuda"
    )
    return x.to(dtype)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("tokens", [1, 37])
def test_store_writes_the_reference_codec_bytes(paged, tokens):
    latent = _latent(tokens, seed=1)
    cache = _cache(256, paged)
    slots = torch.randperm(256, device="cuda")[:tokens]
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        slots,
        write_mask=None,
        sanitize=False,
    )
    expected = _reference_rows(latent[:, :RANK], latent[:, RANK:])
    assert torch.equal(_rows(cache, slots), expected)
    untouched = torch.ones(256, dtype=torch.bool, device="cuda")
    untouched[slots] = False
    assert not _rows(cache, untouched.nonzero().squeeze(1)).any()


def test_store_writes_only_masked_in_leading_rows():
    tokens, written = 9, 6
    latent = _latent(tokens, seed=2)
    cache = _cache(64, paged=False)
    slots = torch.arange(10, 10 + written, device="cuda")
    mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.bool, device="cuda")
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        slots,
        write_mask=mask,
        sanitize=False,
    )
    expected = _reference_rows(latent[:written, :RANK], latent[:written, RANK:])
    assert torch.equal(_rows(cache, slots[mask]), expected[mask])
    assert not _rows(cache, slots[~mask]).any()
    assert int(cache.count_nonzero()) == int(expected[mask].count_nonzero())


def test_sanitized_store_writes_nan_as_zero_and_inf_as_bf16_max():
    latent = _latent(2, seed=3, dtype=torch.float32)
    latent[0, 100] = float("nan")
    latent[0, 200] = float("inf")
    latent[1, RANK + 3] = float("-inf")
    latent[1, RANK + 4] = float("nan")
    cache = _cache(8, paged=True)
    slots = torch.tensor([5, 2], device="cuda")
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        slots,
        write_mask=None,
        sanitize=True,
    )
    clean = latent.nan_to_num(nan=0.0, posinf=_BF16_MAX, neginf=-_BF16_MAX)
    assert torch.equal(
        _rows(cache, slots), _reference_rows(clean[:, :RANK], clean[:, RANK:])
    )


@pytest.mark.parametrize("paged", [False, True])
def test_gather_decodes_the_rows_and_zeroes_negative_slots(paged):
    latent = _latent(20, seed=4)
    cache = _cache(128, paged)
    slots = torch.randperm(128, device="cuda")[:20]
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        slots,
        write_mask=None,
        sanitize=False,
    )
    read = torch.cat([slots[:7], torch.tensor([-1], device="cuda"), slots[7:]])
    out = torch.full((21, RANK + ROPE), float("nan"), device="cuda")
    dequant_gather_mla_latent_mxfp4(cache, read, out, kv_lora_rank=RANK)
    expected = _decode_rows(_reference_rows(latent[:, :RANK], latent[:, RANK:]))
    assert torch.equal(out[:7], expected[:7])
    assert torch.equal(out[8:], expected[7:])
    assert not out[7].any()


def test_prologue_stores_mxfp4_rows_and_assembles_the_query():
    tokens, heads = 7, 12
    q_nope, q_pe, latent = mla_inputs(tokens, heads, RANK, ROPE, seed=5)
    cache = _cache(64, paged=True)
    slots = torch.randperm(64, device="cuda")[: tokens - 2]
    target = latent_target(cache, slots, sanitize=True)
    assert target.format is KVCacheFormat.MXFP4
    out = mla_prologue(
        mla_query(q_nope, ROPE),
        q_pe,
        latent.clone(),
        expanded=None,
        rotary=None,
        cache=target,
        solution=None,
        override=None,
    )
    # Every row's query, the leading ones' latent rows.
    assert torch.equal(out.query[..., :RANK], q_nope)
    assert torch.equal(out.query[..., RANK:], q_pe)
    written = tokens - 2
    assert torch.equal(
        _rows(cache, slots),
        _reference_rows(latent[:written, :RANK], latent[:written, RANK:]),
    )


def _reference_attention(q, rows, topk_slots, topk_lens, scale):
    """FP32 sparse MLA of ``q`` over the decoded ``rows`` (slot-indexed)."""
    kv = _decode_rows(rows)
    out = torch.zeros(q.shape[0], q.shape[1], RANK, device=q.device)
    for t in range(q.shape[0]):
        selected = topk_slots[t, : int(topk_lens[t])]
        selected = selected[selected >= 0]
        keys = kv[selected]
        probs = torch.softmax(q[t].float() @ keys.T * scale, dim=-1)
        out[t] = probs @ keys[:, :RANK]
    return out


@pytest.mark.parametrize("qk_format", _QK_FORMATS)
@pytest.mark.parametrize(
    "tokens,heads,topk",
    [(1, 12, 2048), (5, 12, 256), (64, 16, 64), (3, 20, 96)],
)
@pytest.mark.parametrize("paged", [False, True])
def test_sparse_attention_matches_fp32_over_the_decoded_rows(
    qk_format, tokens, heads, topk, paged
):
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, topk, paged
    )
    out = mxfp4_sparse_mla_attention(
        q,
        cache,
        topk_slots,
        topk_lens,
        kv_lora_rank=RANK,
        softmax_scale=scale,
        qk_format=qk_format,
    )
    ref = _reference_attention(
        q, _rows(cache, _all_slots()), topk_slots, topk_lens, scale
    )
    assert out.shape == (tokens, heads, RANK) and out.dtype is torch.bfloat16
    # bf16: BF16 rounding of the output and P only; mxfp8 adds the query's
    # E4M3 rounding to the scores.
    tol = 2e-2 if qk_format == "bf16" else 6e-2
    err = (out.float() - ref).abs().max().item()
    assert err <= tol * ref.abs().max().item(), err


_NUM_SLOTS = 4096


def _all_slots() -> torch.Tensor:
    return torch.arange(_NUM_SLOTS, device="cuda")


def _attention_inputs(tokens, heads, topk, paged, seed=6):
    """A cache of ``_NUM_SLOTS`` random rows, a BF16 query and each row's
    selection: row 0 short, -1 padding inside the last row's live entries."""
    num_slots = _NUM_SLOTS
    g = torch.Generator(device="cuda").manual_seed(seed)
    latent = torch.randn(num_slots, RANK + ROPE, device="cuda", generator=g)
    cache = _cache(num_slots, paged)
    all_slots = torch.arange(num_slots, device="cuda")
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        all_slots,
        write_mask=None,
        sanitize=False,
    )
    q = torch.randn(
        tokens, heads, RANK + ROPE, device="cuda", generator=g, dtype=torch.bfloat16
    )
    topk_slots = torch.stack(
        [
            torch.randperm(num_slots, device="cuda", generator=g)[:topk]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    # Short rows, and -1 padding inside a row's live entries.
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device="cuda")
    topk_lens[0] = max(1, topk // 3)
    topk_slots[-1, 1::7] = -1
    scale = (RANK + ROPE) ** -0.5
    return cache, q, topk_slots, topk_lens, scale


_gfx950 = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the Gluon kernels are gfx950's"
)


@_gfx950
@pytest.mark.parametrize(
    "tokens,heads,topk",
    # Split rows (few tokens), one split per row, a partial last tile, a
    # width under one tile and a head group past the last head.
    [(1, 12, 2048), (5, 12, 256), (600, 12, 2048), (3, 20, 96), (64, 16, 40)],
)
@pytest.mark.parametrize("paged", [False, True])
def test_gluon_prefill_matches_fp32_and_the_triton_kernel(tokens, heads, topk, paged):
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, topk, paged
    )
    if tokens > 2:
        topk_lens[1] = 0  # a row with no key attends to nothing
    out = mxfp4_sparse_mla_prefill(
        q, cache, topk_slots, topk_lens, kv_lora_rank=RANK, softmax_scale=scale
    )
    assert out.shape == (tokens, heads, RANK) and out.dtype is torch.bfloat16
    checked = torch.arange(tokens, device="cuda")[: min(tokens, 24)]
    ref = _reference_attention(
        q[checked],
        _rows(cache, _all_slots()),
        topk_slots[checked],
        topk_lens[checked],
        scale,
    )
    err = (out[checked].float() - ref).abs().max().item()
    assert err <= 6e-2 * ref.abs().max().item(), err
    if tokens > 2:
        assert not out[1].any()
    # The Triton kernel's arithmetic: equal up to accumulation order.
    triton_out = mxfp4_sparse_mla_attention(
        q,
        cache,
        topk_slots,
        topk_lens,
        kv_lora_rank=RANK,
        softmax_scale=scale,
        qk_format="mxfp8",
    )
    diff = (out.float() - triton_out.float()).abs().max().item()
    assert diff <= 1e-2 * triton_out.float().abs().max().item(), diff


@_gfx950
def test_gluon_prefill_writes_into_a_strided_out():
    tokens, heads = 9, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(tokens, heads, 128, True)
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=scale)
    expected = mxfp4_sparse_mla_prefill(q, cache, topk_slots, topk_lens, **kwargs)
    backing = torch.zeros(tokens, heads, RANK + 32, dtype=torch.bfloat16, device="cuda")
    out = backing[..., :RANK]
    returned = mxfp4_sparse_mla_prefill(
        q, cache, topk_slots, topk_lens, out=out, **kwargs
    )
    assert returned is out
    assert torch.equal(out, expected)
    assert not backing[..., RANK:].any()


@_gfx950
def test_gluon_prefill_refuses_other_geometries():
    tokens, heads = 2, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(tokens, heads, 64, False)
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=scale)
    with pytest.raises(ValueError, match="BF16"):
        mxfp4_sparse_mla_prefill(q.half(), cache, topk_slots, topk_lens, **kwargs)
    padded = torch.zeros(_NUM_SLOTS, ROW + 16, dtype=torch.uint8, device="cuda")
    padded = padded[:, :ROW].view(_NUM_SLOTS, 1, ROW)
    with pytest.raises(ValueError, match="dense"):
        mxfp4_sparse_mla_prefill(q, padded, topk_slots, topk_lens, **kwargs)


def _check_against_fp32_and_triton(out, q, cache, topk_slots, topk_lens, scale):
    tokens = q.shape[0]
    checked = torch.arange(tokens, device="cuda")[: min(tokens, 24)]
    ref = _reference_attention(
        q[checked],
        _rows(cache, _all_slots()),
        topk_slots[checked],
        topk_lens[checked],
        scale,
    )
    err = (out[checked].float() - ref).abs().max().item()
    assert err <= 6e-2 * ref.abs().max().item(), err
    # The Triton kernel's arithmetic: equal up to accumulation order.
    triton_out = mxfp4_sparse_mla_attention(
        q,
        cache,
        topk_slots,
        topk_lens,
        kv_lora_rank=RANK,
        softmax_scale=scale,
        qk_format="mxfp8",
    )
    diff = (out.float() - triton_out.float()).abs().max().item()
    assert diff <= 1e-2 * triton_out.float().abs().max().item(), diff


@_gfx950
@pytest.mark.parametrize(
    "tokens,heads,topk",
    # Kimi TP8 decode batches (12 heads a rank, top-k 2048), a partial last
    # tile, a width under one tile and a head group past the last head.
    [
        (1, 12, 2048),
        (4, 12, 2048),
        (16, 12, 2048),
        (64, 12, 2048),
        (3, 20, 96),
        (5, 16, 40),
    ],
)
@pytest.mark.parametrize("paged", [False, True])
def test_gluon_decode_matches_fp32_and_the_triton_kernel(tokens, heads, topk, paged):
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, topk, paged
    )
    if tokens > 2:
        topk_lens[1] = 0  # a row with no key attends to nothing
    out = mxfp4_sparse_mla_decode(
        q, cache, topk_slots, topk_lens, kv_lora_rank=RANK, softmax_scale=scale
    )
    assert out.shape == (tokens, heads, RANK) and out.dtype is torch.bfloat16
    if tokens > 2:
        assert not out[1].any()
    _check_against_fp32_and_triton(out, q, cache, topk_slots, topk_lens, scale)


@_gfx950
@pytest.mark.parametrize("num_kv_splits", [1, 3, 32, 64])
def test_gluon_decode_split_counts_agree(num_kv_splits):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_decode import (
        launch_gluon_mxfp4_sparse_mla_decode_gfx950,
    )

    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    topk_lens[1] = 0
    topk_lens[2] = 70  # fewer tiles than splits: some splits are empty
    out = torch.empty(tokens, heads, RANK, dtype=torch.bfloat16, device="cuda")
    lse = torch.empty(tokens, heads, dtype=torch.float32, device="cuda")
    launch_gluon_mxfp4_sparse_mla_decode_gfx950(
        q,
        cache,
        topk_slots,
        topk_lens,
        page_size=64,
        page_stride=cache.stride(0),
        row_stride=ROW,
        softmax_scale=scale,
        out=out,
        lse=lse,
        num_kv_splits=num_kv_splits,
    )
    assert not out[1].any() and torch.isneginf(lse[1]).all()
    _check_against_fp32_and_triton(out, q, cache, topk_slots, topk_lens, scale)
    # The LSE of the scaled scores, over the decoded keys.
    kv = _decode_rows(_rows(cache, _all_slots()))
    for t in (0, 2, 3):
        selected = topk_slots[t, : int(topk_lens[t])]
        selected = selected[selected >= 0]
        expected = torch.logsumexp(q[t].float() @ kv[selected].T * scale, dim=-1)
        assert torch.allclose(lse[t], expected, atol=5e-2, rtol=0)


@_gfx950
def test_gluon_decode_writes_into_a_strided_out_from_a_strided_query():
    tokens, heads = 9, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(tokens, heads, 512, True)
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=scale)
    expected = mxfp4_sparse_mla_decode(q, cache, topk_slots, topk_lens, **kwargs)
    q_backing = torch.zeros(
        tokens, heads, RANK + ROPE + 64, dtype=torch.bfloat16, device="cuda"
    )
    q_backing[..., : RANK + ROPE] = q
    backing = torch.zeros(tokens, heads, RANK + 32, dtype=torch.bfloat16, device="cuda")
    out = backing[..., :RANK]
    returned = mxfp4_sparse_mla_decode(
        q_backing[..., : RANK + ROPE], cache, topk_slots, topk_lens, out=out, **kwargs
    )
    assert returned is out
    assert torch.equal(out, expected)
    assert not backing[..., RANK:].any()


@_gfx950
def test_gluon_decode_replays_in_a_cuda_graph():
    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=scale)
    out = torch.empty(tokens, heads, RANK, dtype=torch.bfloat16, device="cuda")
    mxfp4_sparse_mla_decode(q, cache, topk_slots, topk_lens, out=out, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mxfp4_sparse_mla_decode(q, cache, topk_slots, topk_lens, out=out, **kwargs)
    _, q2, slots2, lens2, _ = _attention_inputs(tokens, heads, 2048, True, seed=9)
    q.copy_(q2)
    topk_slots.copy_(slots2)
    topk_lens.copy_(lens2)
    graph.replay()
    torch.cuda.synchronize()
    expected = mxfp4_sparse_mla_decode(q, cache, topk_slots, topk_lens, **kwargs)
    assert torch.equal(out, expected)


@_gfx950
def test_gluon_decode_refuses_other_geometries():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_decode import (
        launch_gluon_mxfp4_sparse_mla_decode_gfx950,
    )

    tokens, heads = 2, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(tokens, heads, 64, False)
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=scale)
    with pytest.raises(ValueError, match="BF16"):
        mxfp4_sparse_mla_decode(q.half(), cache, topk_slots, topk_lens, **kwargs)
    padded = torch.zeros(_NUM_SLOTS, ROW + 16, dtype=torch.uint8, device="cuda")
    padded = padded[:, :ROW].view(_NUM_SLOTS, 1, ROW)
    with pytest.raises(ValueError, match="dense"):
        mxfp4_sparse_mla_decode(q, padded, topk_slots, topk_lens, **kwargs)
    out = torch.empty(tokens, heads, RANK, dtype=torch.bfloat16, device="cuda")
    launch = dict(
        page_size=1,
        page_stride=ROW,
        row_stride=ROW,
        softmax_scale=scale,
        out=out,
    )
    with pytest.raises(ValueError, match="num_kv_splits"):
        launch_gluon_mxfp4_sparse_mla_decode_gfx950(
            q, cache, topk_slots, topk_lens, num_kv_splits=65, **launch
        )
    with pytest.raises(ValueError, match="topk_lens"):
        launch_gluon_mxfp4_sparse_mla_decode_gfx950(
            q, cache, topk_slots, topk_lens.long(), **launch
        )
    with pytest.raises(ValueError, match="topk_slots"):
        launch_gluon_mxfp4_sparse_mla_decode_gfx950(
            q, cache, topk_slots.t().contiguous().t(), topk_lens, **launch
        )


_VALUE = 128


def _value_weight(heads: int, seed: int) -> torch.Tensor:
    """W_UV as the projected decode reads it: the K-major ``[heads, 512,
    128]`` view of a contiguous ``[heads, 128, 512]`` BF16 weight."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(heads, _VALUE, RANK, device="cuda", generator=g) * 0.05
    return weight.to(torch.bfloat16).transpose(1, 2)


def _gate(tokens: int, heads: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(tokens, heads * _VALUE, device="cuda", generator=g).to(
        torch.bfloat16
    )


def _project_fp32(latent, weight, gate):
    """FP32 ``(latent @ W_UV[h]) * sigmoid(gate)`` rows."""
    out = torch.einsum("thr,hrv->thv", latent.float(), weight.float())
    out = out.reshape(latent.shape[0], -1)
    return out if gate is None else out * torch.sigmoid(gate.float())


def _check_projected(out, q, cache, topk_slots, topk_lens, scale, weight, gate):
    """``out`` against the unfused decode + value GEMM (the path it replaces)
    and against FP32 attention over the decoded rows projected in FP32."""
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    tokens, heads = q.shape[:2]
    latent = mxfp4_sparse_mla_decode(
        q, cache, topk_slots, topk_lens, kv_lora_rank=RANK, softmax_scale=scale
    )
    unfused = mla_project_value(latent, weight, gate=gate)
    # Same products; the fused merge reads BF16 partials and its order and
    # FMA contraction differ, so the BF16 latent can round an ulp or two apart.
    diff = (out.float() - unfused.float()).abs().max().item()
    assert diff <= 1e-2 * unfused.float().abs().max().item(), diff
    checked = torch.arange(tokens, device="cuda")[: min(tokens, 24)]
    ref_latent = _reference_attention(
        q[checked],
        _rows(cache, _all_slots()),
        topk_slots[checked],
        topk_lens[checked],
        scale,
    )
    ref = _project_fp32(ref_latent, weight, None if gate is None else gate[checked])
    err = (out[checked].float() - ref).abs().max().item()
    assert err <= 6e-2 * ref.abs().max().item(), err


@_gfx950
@pytest.mark.parametrize("tokens", [1, 4, 16, 32, 64, 128, 200, 256])
@pytest.mark.parametrize("gated", [False, True])
def test_gluon_decode_projected_value_matches_unfused_and_fp32(tokens, gated):
    from tokenspeed_kernel.ops.attention.dsa.mxfp4 import (
        mxfp4_sparse_mla_decode_projected_value,
        mxfp4_sparse_mla_decode_projected_value_supported,
    )

    heads, topk = 12, 2048
    assert mxfp4_sparse_mla_decode_projected_value_supported(
        tokens=tokens, heads=heads, topk=topk, kv_lora_rank=RANK, value_head_dim=_VALUE
    )
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, topk, True
    )
    if tokens > 2:
        topk_lens[1] = 0  # a row with no key projects to zero
    weight = _value_weight(heads, 31 + tokens)
    gate = _gate(tokens, heads, 77 + tokens) if gated else None
    out = torch.full(
        (tokens, heads * _VALUE), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    returned = mxfp4_sparse_mla_decode_projected_value(
        q,
        cache,
        topk_slots,
        topk_lens,
        weight,
        kv_lora_rank=RANK,
        softmax_scale=scale,
        gate=gate,
        out=out,
    )
    assert returned is out
    if tokens > 2:
        assert not out[1].any()
    _check_projected(out, q, cache, topk_slots, topk_lens, scale, weight, gate)


@_gfx950
@pytest.mark.parametrize(
    "num_kv_splits,partial_dtype",
    [
        (2, torch.bfloat16),
        (3, torch.bfloat16),
        (16, torch.bfloat16),
        (32, torch.bfloat16),
        (64, torch.bfloat16),
        (3, torch.float32),
        (32, torch.float32),
    ],
)
def test_gluon_decode_projected_value_split_counts_agree(num_kv_splits, partial_dtype):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_decode import (
        launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950,
    )

    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    topk_lens[1] = 0
    topk_lens[2] = 70  # fewer tiles than splits: some splits are empty
    weight = _value_weight(heads, 5)
    gate = _gate(tokens, heads, 6)
    out = torch.empty(tokens, heads * _VALUE, dtype=torch.bfloat16, device="cuda")
    launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950(
        q,
        cache,
        topk_slots,
        topk_lens,
        page_size=64,
        page_stride=cache.stride(0),
        row_stride=ROW,
        softmax_scale=scale,
        value_weight=weight,
        gate=gate,
        out=out,
        num_kv_splits=num_kv_splits,
        partial_dtype=partial_dtype,
    )
    assert not out[1].any()
    _check_projected(out, q, cache, topk_slots, topk_lens, scale, weight, gate)


@_gfx950
def test_gluon_decode_projected_value_replays_in_a_cuda_graph():
    from tokenspeed_kernel.ops.attention.dsa.mxfp4 import (
        mxfp4_sparse_mla_decode_projected_value,
    )

    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    weight = _value_weight(heads, 8)
    gate = _gate(tokens, heads, 9)
    out = torch.empty(tokens, heads * _VALUE, dtype=torch.bfloat16, device="cuda")

    def run(o):
        return mxfp4_sparse_mla_decode_projected_value(
            q,
            cache,
            topk_slots,
            topk_lens,
            weight,
            kv_lora_rank=RANK,
            softmax_scale=scale,
            gate=gate,
            out=o,
        )

    run(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    _, q2, slots2, lens2, _ = _attention_inputs(tokens, heads, 2048, True, seed=9)
    q.copy_(q2)
    topk_slots.copy_(slots2)
    topk_lens.copy_(lens2)
    gate.copy_(_gate(tokens, heads, 10))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(torch.empty_like(out)))


@_gfx950
def test_gluon_decode_projected_value_refuses_other_sizes():
    from tokenspeed_kernel.ops.attention.dsa.mxfp4 import (
        mxfp4_sparse_mla_decode_projected_value_supported,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_decode import (
        launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950,
    )

    def supported(tokens=4, heads=12, topk=2048, value=_VALUE):
        return mxfp4_sparse_mla_decode_projected_value_supported(
            tokens=tokens,
            heads=heads,
            topk=topk,
            kv_lora_rank=RANK,
            value_head_dim=value,
        )

    assert supported()
    assert not supported(heads=16)  # not Kimi TP8's projection
    assert not supported(value=64)
    assert supported(tokens=128)  # four key splits
    assert supported(tokens=256)  # two key splits
    assert not supported(tokens=600)  # one key split: nothing to merge
    assert not supported(topk=64)  # one tile: one split

    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    weight = _value_weight(heads, 1)
    out = torch.empty(tokens, heads * _VALUE, dtype=torch.bfloat16, device="cuda")
    launch = dict(
        page_size=64,
        page_stride=cache.stride(0),
        row_stride=ROW,
        softmax_scale=scale,
    )
    # Nothing to merge; FP32 partials of 64 splits past the LDS.
    for splits, partial_dtype in ((1, torch.bfloat16), (64, torch.float32)):
        with pytest.raises(ValueError, match="key splits"):
            launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950(
                q,
                cache,
                topk_slots,
                topk_lens,
                value_weight=weight,
                out=out,
                num_kv_splits=splits,
                partial_dtype=partial_dtype,
                **launch,
            )
    for bad in (
        dict(value_weight=weight.contiguous(), out=out),  # not K-major
        dict(value_weight=weight, out=out[:, :-1]),
        dict(value_weight=weight, out=out.float()),
        dict(value_weight=weight, out=out, gate=out.float()),
    ):
        with pytest.raises(ValueError, match="K-major"):
            launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950(
                q, cache, topk_slots, topk_lens, **bad, **launch
            )


def _packed_query_reference(query: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
    """``[T, heads, 656]`` bytes of the packed MXFP8 decode query: per 32
    latent channels the smallest power-of-two scale bringing the amax within
    448 (floored at 2**-126), E4M3 codes, then UE8M0 exponents, then ``q_pe``
    as BF16."""
    t, heads, _ = query.shape
    groups = query[..., :RANK].float().reshape(t, heads, RANK // 32, 32)
    scaled = torch.clamp(groups.abs().amax(-1), min=448.0 * _FLT_MIN) / 448.0
    bits = scaled.view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = exponent.clamp(max=254)
    scale = (exponent << 23).view(torch.float32)
    codes = (groups / scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = q_pe.to(torch.bfloat16).contiguous().view(torch.uint8)
    return torch.cat(
        [codes.reshape(t, heads, RANK), exponent.to(torch.uint8), rope], dim=-1
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens,heads,slots", [(1, 12, 1), (7, 12, 5), (3, 21, 0)])
def test_store_packs_the_mxfp8_decode_query(tokens, heads, slots, dtype):
    cache = _cache(64, True)
    latent = _latent(tokens, 3)
    g = torch.Generator(device="cuda").manual_seed(4)
    query = torch.randn(tokens, heads, RANK + ROPE, device="cuda", generator=g).to(
        dtype
    )
    query[0, 0, :32] = 0  # an all-zero group takes the floored scale
    query[-1, -1, 32:64] *= 1e4
    q_pe = torch.randn(tokens, heads, ROPE, device="cuda", generator=g).to(dtype)
    assert mla_mxfp8_query_bytes(RANK, ROPE) == 656
    packed = torch.full((tokens, heads, 656), 0xAA, dtype=torch.uint8, device="cuda")
    unchanged = query.clone()
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        torch.arange(slots, device="cuda"),
        write_mask=None,
        sanitize=False,
        q_pe=q_pe,
        query=query,
        query_mxfp8=packed,
    )
    assert torch.equal(query, unchanged)
    assert torch.equal(packed, _packed_query_reference(query, q_pe))
    stored = torch.arange(slots, device="cuda")
    assert torch.equal(
        _rows(cache, stored),
        _reference_rows(latent[:slots, :RANK], latent[:slots, RANK:]),
    )


def test_store_refuses_a_packed_query_without_q_pe():
    cache = _cache(64, True)
    latent = _latent(2, 3)
    query = torch.zeros(2, 12, RANK + ROPE, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(2, 12, 656, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="q_pe"):
        quantize_store_mla_latent_mxfp4(
            latent[:, :RANK],
            latent[:, RANK:],
            cache,
            torch.arange(2, device="cuda"),
            write_mask=None,
            sanitize=False,
            query=query,
            query_mxfp8=packed,
        )
    with pytest.raises(ValueError, match="query_mxfp8 must be"):
        quantize_store_mla_latent_mxfp4(
            latent[:, :RANK],
            latent[:, RANK:],
            cache,
            torch.arange(2, device="cuda"),
            write_mask=None,
            sanitize=False,
            q_pe=query[..., RANK:],
            query=query,
            query_mxfp8=packed[..., :528],
        )


@_gfx950
@pytest.mark.parametrize("tokens", [1, 4, 64, 600])
@pytest.mark.parametrize("projected", [False, True])
def test_gluon_decode_reads_the_packed_mxfp8_query(tokens, projected):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.mxfp4_decode import (
        launch_gluon_mxfp4_sparse_mla_decode_gfx950,
        launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950,
    )

    if projected and tokens == 600:
        pytest.skip("one key split: no projected merge")
    heads = 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    packed = _packed_query_reference(q, q[..., RANK:])
    geo = dict(
        page_size=64, page_stride=cache.stride(0), row_stride=ROW, softmax_scale=scale
    )
    if projected:
        weight = _value_weight(heads, 2)
        gate = _gate(tokens, heads, 3)
        outs = [
            torch.empty(tokens, heads * _VALUE, dtype=torch.bfloat16, device="cuda")
            for _ in range(2)
        ]
        for out, query in zip(outs, (q, packed)):
            launch_gluon_mxfp4_sparse_mla_decode_projected_value_gfx950(
                query,
                cache,
                topk_slots,
                topk_lens,
                value_weight=weight,
                gate=gate,
                out=out,
                **geo,
            )
    else:
        outs = [
            torch.empty(tokens, heads, RANK, dtype=torch.bfloat16, device="cuda")
            for _ in range(2)
        ]
        for out, query in zip(outs, (q, packed)):
            launch_gluon_mxfp4_sparse_mla_decode_gfx950(
                query, cache, topk_slots, topk_lens, out=out, **geo
            )
    # The in-kernel quantization's codes and exponents: the same products,
    # bit for bit.
    assert torch.equal(outs[0], outs[1])


@_gfx950
def test_mxfp4_decode_wrappers_take_the_packed_query():
    tokens, heads = 4, 12
    cache, q, topk_slots, topk_lens, scale = _attention_inputs(
        tokens, heads, 2048, True
    )
    packed = _packed_query_reference(q, q[..., RANK:])
    expected = mxfp4_sparse_mla_decode(
        q, cache, topk_slots, topk_lens, kv_lora_rank=RANK, softmax_scale=scale
    )
    out = mxfp4_sparse_mla_decode(
        packed, cache, topk_slots, topk_lens, kv_lora_rank=RANK, softmax_scale=scale
    )
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)


def test_sparse_attention_writes_into_a_strided_out():
    num_slots, tokens, heads = 256, 4, 12
    g = torch.Generator(device="cuda").manual_seed(7)
    latent = torch.randn(num_slots, RANK + ROPE, device="cuda", generator=g)
    cache = _cache(num_slots, paged=True)
    quantize_store_mla_latent_mxfp4(
        latent[:, :RANK],
        latent[:, RANK:],
        cache,
        torch.arange(num_slots, device="cuda"),
        write_mask=None,
        sanitize=False,
    )
    q = torch.randn(
        tokens, heads, RANK + ROPE, device="cuda", generator=g, dtype=torch.bfloat16
    )
    topk_slots = torch.randint(
        0, num_slots, (tokens, 64), device="cuda", generator=g, dtype=torch.int32
    )
    kwargs = dict(kv_lora_rank=RANK, softmax_scale=0.05, qk_format="bf16")
    expected = mxfp4_sparse_mla_attention(q, cache, topk_slots, None, **kwargs)
    backing = torch.zeros(tokens, heads, RANK + 32, dtype=torch.bfloat16, device="cuda")
    out = backing[..., :RANK]
    returned = mxfp4_sparse_mla_attention(q, cache, topk_slots, None, out=out, **kwargs)
    assert returned is out
    assert torch.equal(out, expected)
    assert not backing[..., RANK:].any()
