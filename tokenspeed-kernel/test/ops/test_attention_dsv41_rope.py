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

"""Fused RoPE preserves BF16 rounding and the packed KV cache layout."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsv41 import dsv41_key_norm_rope
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import (
    index_key_norm_rope,
    index_query_rope_weights,
)
from tokenspeed_kernel.ops.attention.dsv41._triton.rope import (
    _index_query_rope_quant,
    _index_query_rope_weights,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _rope_pad_query,
    _rope_pad_query_swa_insert,
    pack_index_inputs,
    rope_inplace,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from utils import assert_no_triton_compile, assert_warmup_covers

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _key_inputs(tokens, rotary_dim, strided):
    torch.manual_seed(321)
    width = 256 if strided else 128
    values = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16)
    if strided:
        values = values[:, 1::2]
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(tokens * 2, device="cuda", dtype=torch.int64)[::2] - 3
    angles = (
        torch.arange(16384, device="cuda")[:, None].float()
        * torch.exp(-torch.arange(rotary_dim // 2, device="cuda").float() / 4)[None, :]
    )
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return values, weight, positions, cache


def _key_reference(values, weight, positions, cache, eps, round_normalized):
    return dsv41_key_norm_rope(
        values, weight, positions, cache, eps, round_normalized=round_normalized
    )


@pytest.mark.parametrize(
    "tokens,rotary_dim,strided",
    [
        (0, 64, False),
        (1, 64, False),
        (7, 128, True),
        (129, 64, True),
        (8192, 64, False),
    ],
)
def test_index_key_norm_rope_reference(tokens, rotary_dim, strided):
    values, weight, positions, cache = _key_inputs(tokens, rotary_dim, strided)
    before = values.clone()
    actual = index_key_norm_rope(values, weight, positions, cache, 1e-6)
    expected = _key_reference(values, weight, positions, cache, 1e-6, True)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=8e-3)
    torch.testing.assert_close(values, before, rtol=0, atol=0)
    if tokens:
        error = (actual.float() - expected.float()).square().mean().sqrt()
        assert error < 1e-4


def test_index_key_norm_rope_retains_intermediate_bf16_rounding():
    values, weight, positions, cache = _key_inputs(7, 64, False)
    rounded = _key_reference(values, weight, positions, cache, 1e-6, True)
    unrounded = _key_reference(values, weight, positions, cache, 1e-6, False)
    assert torch.count_nonzero(rounded != unrounded) > 50
    actual = index_key_norm_rope(values, weight, positions, cache, 1e-6)
    torch.testing.assert_close(actual, rounded, rtol=0, atol=0)


def test_index_key_norm_rope_graph_refresh():
    values, weight, positions, cache = _key_inputs(17, 64, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        index_key_norm_rope(values, weight, positions, cache, 1e-5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = index_key_norm_rope(values, weight, positions, cache, 1e-5)
    torch.cuda.current_stream().wait_stream(stream)
    for shift in (127, -512, 2048):
        values.normal_()
        weight.normal_()
        positions.add_(shift)
        expected = _key_reference(values, weight, positions, cache, 1e-5, True)
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=8e-3)


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    return torch.device("cuda:0")


def _table(device):
    angle = (
        torch.arange(257, device=device).float()[:, None]
        * torch.linspace(0.0001, 1, 32, device=device)[None, :]
    )
    return torch.cat((angle.cos(), angle.sin()), dim=-1)


def _assert_bits(actual, expected):
    dtype = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    torch.testing.assert_close(actual.view(dtype), expected.view(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 1, 3, 33, 257])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_index_query_rope_quant_matches_separate_packing(tokens, strided, output_dtype):
    torch.manual_seed(881)
    q = torch.randn(tokens, 32, 256 if strided else 128, device="cuda").bfloat16()
    if strided:
        q = q[..., 1::2]
    weights = torch.randn(1 if strided else tokens, 32, device="cuda").bfloat16()
    if strided:
        weights = weights.expand(tokens, -1)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) - 1
    table = _table("cuda")
    before = q.clone(), weights.clone()
    rotated = rope_inplace(q.contiguous().clone(), positions, table)
    packed, expected_weights = pack_index_inputs(
        rotated, weights * 0.023456789, output_dtype
    )
    actual, actual_weights = dsv41.index_query_rope_quant(
        q, weights, positions, table, 0.023456789, output_dtype
    )
    for got, expected in zip(actual, packed, strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    _assert_bits(actual_weights, expected_weights)
    _assert_bits(q, before[0])
    _assert_bits(weights, before[1])


@pytest.mark.parametrize(
    "tokens,rotary_dim,page_stride",
    [
        (0, 64, 4608),
        (1, 64, 4608),
        (2, 64, 4608),  # Both slots are invalid.
        (17, 32, 4608),
        (17, 64, 23040),
        (17, 128, 71680),
        (257, 64, 71680),
    ],
)
def test_index_key_norm_rope_scatter_matches_separate_cache_write(
    tokens, rotary_dim, page_stride
):
    values, weight, positions, table = _key_inputs(tokens, rotary_dim, True)
    slots = torch.arange(tokens, device="cuda", dtype=torch.int64) + 64
    if tokens > 1:
        slots[0] = -1
        slots[-1] = 8 * 64
    actual = torch.full((8, page_stride), 0xA7, device="cuda", dtype=torch.uint8)
    expected = actual.clone()
    cache = actual.as_strided((8, 64, 68), (page_stride, 68, 1))
    reference_cache = expected.as_strided((8, 64, 68), (page_stride, 68, 1))
    normalized = index_key_norm_rope(values, weight, positions, table, 1e-6)
    dsv41.cache_scatter(normalized, reference_cache, slots, "index")
    before = values.clone()
    dsv41.index_key_norm_rope_scatter(
        values, weight, positions, table, 1e-6, cache, slots
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _assert_bits(values, before)


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_fused_index_preprocessing_graph_refresh(output_dtype):
    values, norm_weight, positions, table = _key_inputs(17, 64, True)
    q = torch.randn(17, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(17, 32, device="cuda", dtype=torch.bfloat16)
    storage = torch.zeros(8, 23040, device="cuda", dtype=torch.uint8)
    cache = storage.as_strided((8, 64, 68), (23040, 68, 1))
    slots = torch.arange(17, device="cuda", dtype=torch.int64) + 64

    def run():
        dsv41.index_key_norm_rope_scatter(
            values, norm_weight, positions, table, 1e-6, cache, slots
        )
        return dsv41.index_query_rope_quant(
            q, weights, positions, table, 0.023456789, output_dtype
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual, actual_weights = run()
    torch.cuda.current_stream().wait_stream(stream)
    for offset in (0, 127, 3072):
        values.normal_()
        norm_weight.normal_()
        q.normal_()
        weights.normal_()
        positions.copy_(torch.arange(17, device="cuda") + offset)
        slots.copy_(torch.arange(17, device="cuda") + 64 + offset % 128)
        slots[0], slots[-1] = -1, 8 * 64
        storage.fill_(0xA7)
        reference = storage.clone()
        normalized = index_key_norm_rope(values, norm_weight, positions, table, 1e-6)
        dsv41.cache_scatter(
            normalized,
            reference.as_strided(cache.shape, cache.stride()),
            slots,
            "index",
        )
        packed, expected_weights = pack_index_inputs(
            rope_inplace(q.clone(), positions, table),
            weights * 0.023456789,
            output_dtype,
        )
        graph.replay()
        torch.testing.assert_close(storage, reference, rtol=0, atol=0)
        for got, expected in zip(actual, packed, strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        _assert_bits(actual_weights, expected_weights)


@pytest.mark.parametrize(
    "tokens,heads,layout,scale",
    [
        (0, 32, "contiguous", 0.023456789),
        (1, 4, "contiguous", 128**-0.5 * 32**-0.5),
        (3, 7, "broadcast_weights", 0.023456789),
        (33, 32, "strided", 0.023456789),
        (257, 32, "contiguous", 0.023456789),
    ],
)
def test_index_query_rope_weights_exact(device, tokens, heads, layout, scale):
    torch.manual_seed(413)
    q_storage = torch.randn((tokens, heads * 2, 256), device=device).bfloat16()
    query = q_storage[:, ::2, 1::2]
    w_storage = torch.randn((tokens, heads * 2), device=device).bfloat16()
    weights = w_storage[:, 1::2]
    if layout == "contiguous":
        query = query.contiguous()
        weights = weights.contiguous()
    elif layout == "broadcast_weights":
        weights = torch.randn((heads,), device=device).bfloat16().expand(tokens, -1)
    positions = torch.arange(tokens * 2, device=device, dtype=torch.int64)[::2] % 257
    if tokens:
        positions[0] = -1
        if tokens > 1:
            positions[-1] = 256
    cache_storage = torch.empty((257, 128), device=device)
    cache = cache_storage[:, :64]
    cache.copy_(_table(device))
    q_before, w_before = query.clone(), weights.clone()
    full_before = q_storage.clone()
    expected_q = rope_inplace(query.contiguous().clone(), positions, cache)
    expected_weights = weights * scale
    q_result, output = index_query_rope_weights(query, weights, positions, cache, scale)
    assert q_result is query
    _assert_bits(query, expected_q)
    _assert_bits(output, expected_weights)
    _assert_bits(query[..., :64], q_before[..., :64])
    _assert_bits(weights, w_before)
    if layout != "contiguous":
        _assert_bits(q_storage[:, 1::2], full_before[:, 1::2])
        _assert_bits(q_storage[:, ::2, ::2], full_before[:, ::2, ::2])


def test_index_query_rope_weights_graph_replay(device):
    torch.manual_seed(414)
    tokens, heads = 19, 32
    query = torch.randn((tokens, heads, 128), device=device).bfloat16()
    weights = torch.randn((tokens, heads), device=device).bfloat16()
    positions = torch.arange(tokens, device=device, dtype=torch.int32)
    table = _table(device)
    scale = 0.023456789
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        index_query_rope_weights(query, weights, positions, table, scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _, output = index_query_rope_weights(
                query, weights, positions, table, scale
            )
    torch.cuda.current_stream().wait_stream(stream)
    for offset in (0, 17, 101):
        query.normal_()
        weights.normal_()
        positions.copy_(torch.arange(tokens, device=device, dtype=torch.int32) + offset)
        positions[0] = -1
        expected_q = rope_inplace(query.clone(), positions, table)
        expected_weights = weights * scale
        graph.replay()
        _assert_bits(query, expected_q)
        _assert_bits(output, expected_weights)


def test_index_weight_rounding_edges(device):
    # Cover subnormal weights, signed zeros, saturation and ordinary BF16
    # values against Torch's BF16 scalar multiplication, independent of RoPE.
    raw = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-133,
            -(2.0**-133),
            2.0**-126,
            0.5,
            -0.5,
            3.3895313892515355e38,
        ],
        device=device,
        dtype=torch.bfloat16,
    )
    weights = raw.repeat(4)[None, :]
    query = torch.zeros((1, 32, 128), device=device, dtype=torch.bfloat16)
    positions = torch.zeros(1, device=device, dtype=torch.int64)
    for scale in (0.015625, 0.3333333333, 1.0, 4.0):
        _, output = index_query_rope_weights(
            query, weights, positions, _table(device), scale
        )
        _assert_bits(output, weights * scale)


def _global_inputs(tokens, strided, mode):
    torch.manual_seed(43)
    values = torch.randn(
        tokens, 1024 if strided else 512, device="cuda", dtype=torch.bfloat16
    )
    if strided:
        values = values[:, 1::2]
    if mode == "tiny":
        values.mul_(1e-6)
    elif mode == "large":
        values.clamp_(-2, 2).mul_(512)
    elif mode == "ties":
        ties = torch.tensor(
            [
                -6,
                -5,
                -3.5,
                -2.5,
                -1.75,
                -1.25,
                -0.75,
                -0.25,
                -0.0,
                0.0,
                0.25,
                0.75,
                1.25,
                1.75,
                3.5,
                6,
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        values.copy_(ties.repeat(32)[None, :])
    elif mode == "zero":
        values.zero_()
        values[:, ::2] = -0.0
    positions = torch.randint(-8, 32768, (tokens * 2,), device="cuda")[::2]
    if mode == "ties":
        positions.zero_()
    angles = (
        torch.arange(32768, device="cuda")[:, None].float()
        * torch.exp(-torch.arange(32, device="cuda").float() / 4)[None, :]
    )
    rope_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    pages = (2 * tokens + 63) // 64 + 2
    slots = torch.arange(tokens * 2, device="cuda")[::2] + 64
    if tokens > 1:
        slots[::11] = -1
    slots[2::13] = pages * 64
    slots[3::19] = -64
    return values, positions, rope_cache, slots, pages


def _global_cache(pages, strided):
    if strided:
        storage = torch.full((pages, 65, 600), 165, device="cuda", dtype=torch.uint8)
        return storage, storage[:, :64, :576:2]
    storage = torch.full((pages, 64, 288), 165, device="cuda", dtype=torch.uint8)
    return storage, storage


def _global_reference(values, positions, rope_cache, cache, slots):
    # contiguous() may retain unusual strides on an empty tensor.
    rotated = torch.empty(values.shape, device=values.device, dtype=values.dtype)
    rotated.copy_(values)
    dsv41.rope_inplace(rotated, positions, rope_cache, None)
    dsv41.cache_scatter(rotated, cache, slots, "global")


@pytest.mark.parametrize(
    "tokens,strided,mode",
    [
        (0, False, "normal"),
        (1, False, "normal"),
        (4, True, "ties"),
        (129, True, "tiny"),
        (2048, False, "large"),
        (8192, True, "zero"),
    ],
)
def test_global_rope_scatter_matches_materialized_path(tokens, strided, mode):
    values, positions, rope_cache, slots, pages = _global_inputs(tokens, strided, mode)
    original = values.clone()
    reference_storage, reference_cache = _global_cache(pages, strided)
    actual_storage, actual_cache = _global_cache(pages, strided)
    _global_reference(values, positions, rope_cache, reference_cache, slots)
    dsv41.global_rope_scatter(values, positions, rope_cache, actual_cache, slots)
    torch.testing.assert_close(actual_storage, reference_storage, rtol=0, atol=0)
    torch.testing.assert_close(values, original, rtol=0, atol=0)
    # Runtime null-page addresses reach the codec as negative slots.
    assert torch.all(actual_cache[0] == 165)


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_global_rope_scatter_graph_refresh_and_raw_slot_zero(strided, dtype):
    values, positions, rope_cache, slots, pages = _global_inputs(17, strided, "normal")
    positions = positions.to(dtype)
    slots = slots.to(dtype)
    actual_storage, actual_cache = _global_cache(pages, strided)
    reference_storage, reference_cache = _global_cache(pages, strided)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsv41.global_rope_scatter(values, positions, rope_cache, actual_cache, slots)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dsv41.global_rope_scatter(
                values, positions, rope_cache, actual_cache, slots
            )
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (0, 17, 123):
        torch.manual_seed(seed)
        values.normal_()
        positions.random_(-8, 32768)
        positions[0] = -1
        positions[1] = -8
        slots.copy_(torch.randperm(pages * 64, device="cuda")[:17])
        # Raw codec slot zero is valid, matching generic cache_scatter; runtime
        # cache_slots translates reserved null pages to -1 before this boundary.
        slots[slots == 0] = -1
        slots[0] = 0
        slots[1] = -1
        slots[2] = pages * 64
        actual_storage.fill_(165)
        reference_storage.fill_(165)
        _global_reference(values, positions, rope_cache, reference_cache, slots)
        graph.replay()
        torch.testing.assert_close(actual_storage, reference_storage, rtol=0, atol=0)


def test_fused_rope_launches_reuse_compilation_across_token_counts():
    from tokenspeed_kernel.ops.attention.dsv41._triton import rope
    from utils import assert_no_triton_compile

    def keys(tokens):
        values, weight, positions, cache = _key_inputs(tokens, 64, True)
        index_key_norm_rope(values, weight, positions, cache, 1e-6)

    def global_keys(tokens):
        values, positions, rope_cache, slots, pages = _global_inputs(
            tokens, True, "normal"
        )
        _, cache = _global_cache(pages, True)
        dsv41.global_rope_scatter(values, positions, rope_cache, cache, slots)

    keys(17)
    global_keys(17)
    # Token counts and cache page counts change every batch; neither may key
    # a new binary, including token counts past 512.
    with assert_no_triton_compile(rope._index_key_norm_rope):
        with assert_no_triton_compile(rope._global_rope_scatter):
            for tokens in (1, 3, 64, 129, 500, 1024):
                keys(tokens)
                global_keys(tokens)


def test_index_query_rope_reuses_compilation_across_weight_strides():
    """Verify strided and unaligned weight slices reuse the warm binary.

    Fused wkv/weights projections pass strided weight slices; stride W0 and
    unaligned weight views must reuse the warm kernel specialization.
    """
    from tokenspeed_kernel.ops.attention.dsv41._triton import rope
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_no_triton_compile

    torch.manual_seed(883)
    table = _table("cuda")
    scale = 0.023456789

    def make_weights(tokens, layout):
        if layout == "contiguous":
            return torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16)
        if layout == "fused":
            return torch.randn(tokens, 544, device="cuda", dtype=torch.bfloat16)[
                :, 512:
            ]
        if layout == "unaligned":
            return torch.randn(tokens, 64, device="cuda", dtype=torch.bfloat16)[
                :, 31:63
            ]
        return torch.randn(1, 32, device="cuda", dtype=torch.bfloat16).expand(
            tokens, -1
        )

    q_warm = torch.randn(17, 32, 128, device="cuda", dtype=torch.bfloat16)
    pos_warm = torch.arange(17, device="cuda", dtype=torch.int32)
    w_warm = make_weights(17, "contiguous")
    with kernel_warmup(enabled=True):
        for output_dtype in (torch.bfloat16, torch.float32):
            dsv41.index_query_rope_quant(
                q_warm, w_warm, pos_warm, table, scale, output_dtype
            )
        index_query_rope_weights(q_warm.clone(), w_warm, pos_warm, table, scale)

    with assert_no_triton_compile(
        rope._index_query_rope_quant, rope._index_query_rope_weights
    ):
        for tokens in (1, 33, 257, 383, 384, 385):
            q = torch.randn(tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
            pos.remainder_(table.shape[0])
            for layout in ("contiguous", "fused", "unaligned", "broadcast"):
                weights = make_weights(tokens, layout)
                for output_dtype in (torch.bfloat16, torch.float32):
                    packed_q, actual_w = dsv41.index_query_rope_quant(
                        q, weights, pos, table, scale, output_dtype
                    )
                    expected_q, expected_w = pack_index_inputs(
                        rope_inplace(q.clone(), pos, table),
                        weights * scale,
                        output_dtype,
                    )
                    for got, want in zip(packed_q, expected_q, strict=True):
                        torch.testing.assert_close(got, want, rtol=0, atol=0)
                    _assert_bits(actual_w, expected_w)
                q_rw = q.clone()
                _, actual_rw = index_query_rope_weights(
                    q_rw, weights, pos, table, scale
                )
                _assert_bits(q_rw, rope_inplace(q.clone(), pos, table))
                _assert_bits(actual_rw, weights * scale)


def _rope_reference(values, positions, cache):
    rotary_dim = cache.shape[1]
    x = values.float()
    pairs = x[..., -rotary_dim:].unflatten(-1, (-1, 2))
    cosine, sine = cache[positions.clamp_min(0)].chunk(2, dim=-1)
    if values.ndim == 3:
        cosine, sine = cosine[:, None], sine[:, None]
    even = pairs[..., 0] * cosine - pairs[..., 1] * sine
    odd = pairs[..., 1] * cosine + pairs[..., 0] * sine
    rotated = torch.stack((even, odd), dim=-1).flatten(-2)
    return torch.cat((x[..., :-rotary_dim], rotated), dim=-1).to(values.dtype)


@pytest.mark.parametrize(
    "heads,dim",
    [(None, 512), (1, 512), (3, 512), (13, 128), (64, 512), (128, 512)],
)
@pytest.mark.parametrize("strided", [False, True])
def test_rope_inplace_rotates_every_head_tail_exactly(heads, dim, strided):
    """Heads are grouped per program; a partial last group must neither skip
    nor touch heads past the end, and NoPE channels stay as they were."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation
    from utils import assert_no_triton_compile

    torch.manual_seed(97)
    rows = 1 if heads is None else heads
    storage = torch.randn(
        300, rows * (2 if strided else 1), dim, device="cuda", dtype=torch.bfloat16
    )
    values = storage[:, ::2] if strided else storage
    if heads is None:
        values = values[:, 0]
    gaps = storage[:, 1::2].clone() if strided else None
    positions = torch.arange(300, device="cuda", dtype=torch.int64) * 7 - 5
    angles = torch.randn(4096, 32, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    expected = _rope_reference(values, positions, cache)

    assert rope_inplace(values, positions, cache) is values
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    if gaps is not None:
        torch.testing.assert_close(storage[:, 1::2], gaps, rtol=0, atol=0)
    # Token counts change every batch and must not key a new binary.
    with assert_no_triton_compile(implementation._rope_inplace_kernel):
        for tokens in (1, 64, 129):
            rope_inplace(values[:tokens], positions[:tokens], cache)


def test_global_rope_scatter_warmup_covers_token_counts_and_strides():
    """Warmup covers global RoPE scatter token counts and strided inputs.

    One warmup covers both sides of the Blackwell warp threshold and
    strided input/cache views without Triton recompilation.
    """
    from tokenspeed_kernel.ops.attention.dsv41._triton import rope
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_no_triton_compile

    values, positions, rope_cache, slots, pages = _global_inputs(17, False, "normal")
    _, warm_cache = _global_cache(pages, False)
    with kernel_warmup(enabled=True):
        dsv41.global_rope_scatter(values, positions, rope_cache, warm_cache, slots)

    with assert_no_triton_compile(rope._global_rope_scatter):
        for tokens in (1, 17, 500, 513, 1024, 4095, 4096, 4097):
            torch.manual_seed(400 + tokens)
            val_storage = torch.randn(tokens, 768, device="cuda", dtype=torch.bfloat16)
            vals = val_storage[:, :512]
            pos = torch.randint(-4, 4096, (tokens * 3,), device="cuda")[::3]
            cos_sin = torch.randn(32768, 128, device="cuda")[:, :64]
            pages_count = (tokens + 63) // 64 + 3
            slt = torch.arange(tokens * 5, device="cuda")[::5] + 64
            slt[::17] = -1
            slt[1::23] = pages_count * 64
            actual_storage = torch.full(
                (pages_count, 72, 320), 165, device="cuda", dtype=torch.uint8
            )
            actual_cache = actual_storage[:, :64, :288]
            ref_storage = actual_storage.clone()
            _global_reference(vals, pos, cos_sin, ref_storage[:, :64, :288], slt)
            dsv41.global_rope_scatter(vals, pos, cos_sin, actual_cache, slt)
            torch.testing.assert_close(actual_storage, ref_storage, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 3, 7, 16, 32, 64])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_index_query_rope_quant_head_counts_and_live_rows(heads, output_dtype):
    """Verify index_query_rope_quant across head counts and live-row bounds."""
    torch.manual_seed(913 + heads)
    tokens, live_count = 19, 11
    q = torch.randn(tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(tokens, heads, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) - 1
    table = _table("cuda")
    scale = 0.023456789
    num_live = torch.tensor([live_count], device="cuda", dtype=torch.int64)

    (got_data, got_scales), got_weights = dsv41.index_query_rope_quant(
        q, weights, positions, table, scale, output_dtype, num_live
    )
    rotated = rope_inplace(q[:live_count].clone(), positions[:live_count], table)
    (want_data, want_scales), want_weights = pack_index_inputs(
        rotated, weights[:live_count] * scale, output_dtype
    )
    torch.testing.assert_close(got_data[:live_count], want_data, rtol=0, atol=0)
    torch.testing.assert_close(got_scales[:live_count], want_scales, rtol=0, atol=0)
    _assert_bits(got_weights[:live_count], want_weights)
    assert torch.all(got_data[live_count:] == 0)
    assert torch.all(got_scales[live_count:] == 0x01010101)
    assert torch.all(got_weights[live_count:] == 0)


def test_rope_scatter_writes_far_pages_past_int32_bytes():
    """Verify global and index RoPE scatters address pages past 2**31 bytes."""
    global_page_bytes = 64 * 288
    global_first = 2**31 // global_page_bytes + 1
    index_page_bytes = 64 * 68
    index_first = 2**31 // index_page_bytes + 1
    needed = (global_first + 3) * global_page_bytes + (256 << 20)
    if torch.cuda.mem_get_info("cuda")[0] < needed:
        pytest.skip("requires 2.5 GiB of free device memory")

    # Global cache scatter past 2**31 bytes.
    tokens = 17
    g_cache = torch.empty((global_first + 3, 64, 288), dtype=torch.uint8, device="cuda")
    g_far = g_cache[global_first - 1 :]
    g_far.fill_(165)
    g_ref = g_far.clone()
    vals, pos, rope_cache, _, _ = _global_inputs(tokens, False, "normal")
    rel_slots = torch.arange(tokens, device="cuda", dtype=torch.int64) + 64
    far_slots = rel_slots + (global_first - 1) * 64
    assert int(far_slots.max()) * 288 > 2**31
    _global_reference(vals, pos, rope_cache, g_ref, rel_slots)
    dsv41.global_rope_scatter(vals, pos, rope_cache, g_cache, far_slots)
    torch.testing.assert_close(g_far, g_ref, rtol=0, atol=0)
    assert torch.all(g_far[0] == 165)
    del g_cache, g_far, g_ref

    # Index cache scatter past 2**31 bytes.
    i_cache = torch.empty((index_first + 3, 64, 68), dtype=torch.uint8, device="cuda")
    i_far = i_cache[index_first - 1 :]
    i_far.fill_(0xA7)
    i_ref = i_far.clone()
    k_vals, k_weight, k_pos, k_table = _key_inputs(tokens, 64, False)
    i_far_slots = rel_slots + (index_first - 1) * 64
    assert int(i_far_slots.max()) * 68 > 2**31
    normalized = index_key_norm_rope(k_vals, k_weight, k_pos, k_table, 1e-6)
    dsv41.cache_scatter(normalized, i_ref, rel_slots, "index")
    dsv41.index_key_norm_rope_scatter(
        k_vals, k_weight, k_pos, k_table, 1e-6, i_cache, i_far_slots
    )
    torch.testing.assert_close(i_far, i_ref, rtol=0, atol=0)
    assert torch.all(i_far[0] == 0xA7)


@pytest.mark.parametrize("heads", [13, 48, 64, 96])
@pytest.mark.parametrize("strided", [False, True])
def test_rope_pad_query_coarsened_matches_reference_without_recompiling(heads, strided):
    """Verify bit-exact RoPE padding and zero recompiles across CTA buckets."""
    torch.manual_seed(613)
    hp = 64 if heads <= 64 else 128
    angles = torch.randn(4096, 32, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)

    def run(tokens):
        storage = torch.randn(
            tokens,
            heads * (2 if strided else 1),
            512,
            device="cuda",
            dtype=torch.bfloat16,
        )
        values = storage[:, ::2] if strided else storage
        positions = torch.arange(tokens, device="cuda", dtype=torch.int64) * 3 - 2
        actual = dsv41.rope_pad_query(values, positions, cache, None)
        expected = torch.zeros((tokens, hp, 512), device="cuda", dtype=torch.bfloat16)
        expected[:, :heads] = _rope_reference(values, positions, cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def warm():
        with kernel_warmup(enabled=True):
            run(1)

    assert_warmup_covers([_rope_pad_query], warm, run, (1, 16, 186, 744))


def test_rope_pad_query_swa_scatter_warmup_covers_coarsen_buckets():
    """Verify fused query RoPE + SWA scatter warms both CTA coarsen buckets."""
    torch.manual_seed(617)
    heads, hp, pages = 48, 64, 16
    angles = torch.randn(4096, 32, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    norm_weight = torch.randn(512, device="cuda", dtype=torch.bfloat16)

    def run(tokens):
        values = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(tokens, device="cuda", dtype=torch.int32) - 1
        swa = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
        slots = (torch.arange(tokens, device="cuda", dtype=torch.int32) % 512) + 64
        swa_cache = torch.zeros((pages, 64, 528), device="cuda", dtype=torch.uint8)
        ref_cache = swa_cache.clone()
        want = dsv41.rope_pad_query(values, positions, cache, None)
        dsv41.swa_rope_scatter(
            swa, positions, cache, ref_cache, slots, "swa", None, norm_weight, 1e-6
        )
        got = dsv41.rope_pad_query_swa_scatter(
            values,
            positions,
            cache,
            swa,
            positions,
            cache,
            swa_cache,
            slots,
            "swa",
            norm_weight,
            1e-6,
            hp,
            None,
        )
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(swa_cache, ref_cache, rtol=0, atol=0)

    def warm():
        with kernel_warmup(enabled=True):
            run(1)

    assert_warmup_covers(
        [_rope_pad_query, _rope_pad_query_swa_insert], warm, run, (1, 16, 186, 512)
    )


def test_rope_pad_query_large_offset():
    """Verify 64-bit output element offsets past 2**31 in rope_pad_query."""
    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("large-offset test requires 6 GiB free")
    torch.manual_seed(619)
    tokens, heads = 65_600, 48
    angles = torch.randn(256, 32, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    out = None
    try:
        # Broadcast one token row (stride 0) so the test only allocates the
        # 4.3 GiB output tensor while crossing 2**31 elements at the last row.
        row = torch.randn(1, heads, 512, device="cuda", dtype=torch.bfloat16)
        values = row.expand(tokens, heads, 512)
        positions = torch.zeros(tokens, device="cuda", dtype=torch.int32)
        positions[-1] = 17
        out = dsv41.rope_pad_query(values, positions, cache, None)
        expected_last = _rope_reference(row, positions[-1:], cache)[0]
        torch.testing.assert_close(out[-1, :heads], expected_last, rtol=0, atol=0)
        assert torch.count_nonzero(out[-1, heads:]) == 0
    finally:
        del out
        torch.cuda.empty_cache()


def test_index_query_rope_quant_warmup_covers_strided_query():
    """Verify dense warmup covers strided joint-Q index query quantization."""
    torch.manual_seed(623)
    heads = 32
    scale = 0.023456789
    table = _table("cuda")

    def run(case):
        tokens, strided_q, strided_w = case
        q_width = 64 * 512 + heads * 128 if strided_q else heads * 128
        q_parent = torch.randn(tokens, q_width, device="cuda", dtype=torch.bfloat16)
        q = q_parent[:, -heads * 128 :].unflatten(-1, (heads, 128))
        w_parent = torch.randn(
            tokens, 512 + heads if strided_w else heads, device="cuda"
        ).bfloat16()
        weights = w_parent[:, -heads:]
        positions = (
            torch.arange(tokens, device="cuda", dtype=torch.int32) % table.shape[0] - 1
        )
        rotated = rope_inplace(q.contiguous().clone(), positions, table)
        want, want_w = pack_index_inputs(rotated, weights * scale, torch.bfloat16)
        got, got_w = dsv41.index_query_rope_quant(
            q, weights, positions, table, scale, torch.bfloat16
        )
        for actual, expected in zip(got, want, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_bits(got_w, want_w)

    def warm():
        with kernel_warmup(enabled=True):
            run((1, False, False))

    cases = (
        (1, True, False),
        (16, True, True),
        (64, False, True),
        (400, True, False),
        (400, False, False),
    )
    assert_warmup_covers([_index_query_rope_quant], warm, run, cases)


def test_index_query_rope_weights_strided_query_does_not_recompile(device):
    """Verify query row strides do not recompile index_query_rope_weights."""
    torch.manual_seed(629)
    heads = 8
    scale = 0.023456789
    table = _table(device)

    def run(tokens, q_width, w_width):
        q_parent = torch.randn(tokens, q_width, device=device, dtype=torch.bfloat16)
        query = q_parent[:, -heads * 128 :].unflatten(-1, (heads, 128))
        w_parent = torch.randn(tokens, w_width, device=device, dtype=torch.bfloat16)
        weights = w_parent[:, -heads:]
        positions = torch.arange(tokens, device=device, dtype=torch.int32) % 257
        want_q = rope_inplace(query.contiguous().clone(), positions, table)
        want_w = weights * scale
        got_q, got_w = index_query_rope_weights(query, weights, positions, table, scale)
        assert got_q is query
        _assert_bits(got_q, want_q)
        _assert_bits(got_w, want_w)

    run(4, heads * 128, heads)
    with assert_no_triton_compile(_index_query_rope_weights):
        run(7, 64 * 512 + heads * 128, heads)
        run(16, 64 * 512 + heads * 128, 512 + heads)
        run(19, heads * 128 + 128, heads + 8)
