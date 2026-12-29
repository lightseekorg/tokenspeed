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

"""Ascend GQA rotary, normalization, and cache stores through the public entry."""

import pytest
import torch

pytest.importorskip("torch_npu")
import tokenspeed_kernel.ops.attention.prologue.ascend as ascend_prologue
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
    gqa_prologue,
)

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an Ascend NPU"
)


def _prepare(q, k, v, cache, norm, rotary, *, return_kv):
    return gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=q.dtype,
        return_kv=return_kv,
        solution=None,
        override=None,
    )


def _reference_heads(x, heads, dim, weight, norm, rotary):
    dtype = x.dtype
    values = x.float().reshape(x.shape[0], heads, dim)
    if norm is not None:
        multiplier = (weight + norm.weight_offset).float()
        rms = torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.eps)
        values = values * rms * multiplier
        if norm.round_before_rope:
            values = values.to(dtype).float()
    if rotary is not None:
        cos, sin = rotary.cos_sin_cache[rotary.positions].to(dtype).float().chunk(2, -1)
        cos, sin = cos[:, None, :], sin[:, None, :]
        half = cos.shape[-1]
        if rotary.style is RopeStyle.NEOX:
            first, second = slice(half), slice(half, 2 * half)
        else:
            first, second = slice(0, 2 * half, 2), slice(1, 2 * half, 2)
        a, b = values[..., first].clone(), values[..., second].clone()
        values[..., first] = a * cos - b * sin
        values[..., second] = b * cos + a * sin
    return values.flatten(1).to(dtype)


@pytest.mark.parametrize(
    (
        "dtype,cache_dtype,q_layout,page_size,style,rotary_dim,weight_offset,"
        "round_before_rope,return_kv,slot_dtype"
    ),
    [
        (
            torch.bfloat16,
            torch.bfloat16,
            "flat",
            None,
            None,
            0,
            None,
            False,
            False,
            torch.int64,
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            "flat",
            64,
            RopeStyle.NEOX,
            96,
            0.0,
            False,
            True,
            torch.int64,
        ),
        (
            torch.float16,
            torch.bfloat16,
            "strided",
            100,
            RopeStyle.NEOX,
            64,
            1.0,
            True,
            True,
            torch.int32,
        ),
        (
            torch.float16,
            torch.float16,
            "strided",
            1,
            RopeStyle.GPTJ,
            64,
            None,
            False,
            False,
            torch.int32,
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            "empty",
            64,
            RopeStyle.GPTJ,
            96,
            1.0,
            True,
            True,
            torch.int64,
        ),
    ],
    ids=["nope", "neox-full", "neox-partial", "gptj-partial", "key-only"],
)
def test_ascend_gqa_reads_strided_projections_and_writes_live_slots(
    dtype,
    cache_dtype,
    q_layout,
    page_size,
    style,
    rotary_dim,
    weight_offset,
    round_before_rope,
    return_kv,
    slot_dtype,
):
    generator = torch.Generator().manual_seed(711)
    tokens, q_heads, kv_heads, dim = 7, 4, 2, 96
    packed_q_heads = {"flat": q_heads, "strided": 2 * q_heads, "empty": 0}[q_layout]
    qkv = torch.randn(
        (tokens, (packed_q_heads + 2 * kv_heads) * dim),
        generator=generator,
        dtype=dtype,
    )

    def split(rows):
        q, k, v = rows.split(
            [packed_q_heads * dim, kv_heads * dim, kv_heads * dim], dim=1
        )
        if q_layout == "strided":
            q = q.view(tokens, packed_q_heads, dim)[:, ::2, :]
        return q, k, v

    q, k, v = split(qkv.npu())
    q_cpu, k_cpu, v_cpu = split(qkv)
    norm = norm_cpu = None
    if weight_offset is not None:
        weights = (torch.rand((2, dim), generator=generator) - 0.5).to(dtype)
        norm_cpu = HeadNorm(*weights, weight_offset, 1e-6, round_before_rope)
        norm = HeadNorm(*weights.npu(), weight_offset, 1e-6, round_before_rope)

    rotary = rotary_cpu = None
    if style is not None:
        # Distinct position rows and per-pair angles expose stale/wrong indexing.
        angles = torch.randn((12, rotary_dim // 2), generator=generator)
        table = torch.cat((angles.cos(), angles.sin()), dim=-1)
        positions = torch.tensor([5, 1, 7, 2, 0, 6, 3], dtype=slot_dtype)
        rotary_cpu = Rotary(table, positions, style, None)
        rotary = Rotary(table.npu(), positions.npu(), style, None)

    if page_size is None:
        k_backing = torch.full((12, kv_heads + 1, dim), -9, dtype=cache_dtype).npu()
        v_backing = torch.full((12, kv_heads + 2, dim), -9, dtype=cache_dtype).npu()
        k_cache, v_cache = k_backing[:, :kv_heads], v_backing[:, :kv_heads]
        locations = torch.tensor([4, -1, 1, 7, 3], dtype=slot_dtype)
        address = (locations[locations >= 0].long(),)
    else:
        # Use distinct page strides and sentinel rows in the gaps.
        k_backing = torch.full(
            (6, page_size + 1, kv_heads, dim), -9, dtype=cache_dtype
        ).npu()
        v_backing = torch.full(
            (6, page_size + 2, kv_heads, dim), -9, dtype=cache_dtype
        ).npu()
        k_cache, v_cache = k_backing[:, :page_size], v_backing[:, :page_size]
        locations = torch.tensor(
            [page_size - 1, -1, page_size, 5 * page_size, 3 * page_size],
            dtype=slot_dtype,
        )
        valid = locations[locations >= 0].long()
        address = (valid // page_size, valid % page_size)
    cache = HeadKVCache(k_cache, v_cache, None, locations.npu())
    result = _prepare(q, k, v, cache, norm, rotary, return_kv=return_kv)

    q_ref = _reference_heads(
        q_cpu,
        q_cpu.shape[1:].numel() // dim,
        dim,
        None if norm_cpu is None else norm_cpu.q_weight,
        norm_cpu,
        rotary_cpu,
    )
    k_ref = _reference_heads(
        k_cpu,
        kv_heads,
        dim,
        None if norm_cpu is None else norm_cpu.k_weight,
        norm_cpu,
        rotary_cpu,
    )
    expected_k = torch.full(k_backing.shape, -9, dtype=cache_dtype)
    expected_v = torch.full(v_backing.shape, -9, dtype=cache_dtype)
    rows = (locations >= 0).nonzero().flatten()
    expected_k[(*address, slice(kv_heads))] = (
        k_ref[rows].view(-1, kv_heads, dim).to(cache_dtype)
    )
    expected_v[(*address, slice(kv_heads))] = (
        v_cpu[rows].view(-1, kv_heads, dim).to(cache_dtype)
    )

    torch.testing.assert_close(
        result.q.cpu(), q_ref, atol=8e-5, rtol=torch.finfo(dtype).eps
    )
    torch.testing.assert_close(
        k_backing.cpu(), expected_k, atol=8e-5, rtol=torch.finfo(cache_dtype).eps
    )
    torch.testing.assert_close(v_backing.cpu(), expected_v, atol=0, rtol=0)
    if return_kv:
        torch.testing.assert_close(
            result.k.cpu(), k_ref, atol=8e-5, rtol=torch.finfo(dtype).eps
        )
        torch.testing.assert_close(result.v.cpu(), v_cpu, atol=0, rtol=0)
    else:
        assert result.k is result.v is None


def test_ascend_gqa_rounds_normalized_heads_before_rotation():
    dtype, dim = torch.bfloat16, 64
    activations = torch.ones((1, dim), dtype=dtype)
    activations[:, dim // 2] = 1.5
    weight = torch.ones(dim, dtype=dtype)
    weight[0], weight[dim // 2] = 0.5, 0.333984375
    q, k, v = activations.npu(), activations.npu(), activations.npu()
    norm = HeadNorm(weight.npu(), weight.npu(), 0.0, 1e-6, True)
    rotary = Rotary(
        torch.full((1, dim), 0.70710678).npu(),
        torch.zeros(1, dtype=torch.int64).npu(),
        RopeStyle.NEOX,
        None,
    )
    # No cache write when every token is graph padding.
    padding = torch.full((1, 1, dim), -9, dtype=dtype).npu()
    cache = HeadKVCache(padding.clone(), padding.clone(), None, rotary.positions[:0])
    result = _prepare(q, k, v, cache, norm, rotary, return_kv=True)
    # The two exact normalized inputs differ but round to the same BF16 value.
    assert abs(float(result.q.cpu()[0, 0])) < 2e-7
    assert abs(float(result.k.cpu()[0, 0])) < 2e-7
    torch.testing.assert_close(cache.k_cache.cpu(), padding.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(cache.v_cache.cpu(), padding.cpu(), atol=0, rtol=0)


def test_ascend_gqa_batch_sizes_do_not_recompile():
    assert not hasattr(ascend_prologue, "_ascend_gqa_prologue_kernel")
    assert not hasattr(ascend_prologue, "triton")

    dtype, dim = torch.bfloat16, 64
    qkv = torch.empty((79, 5 * dim), dtype=dtype, device="npu").zero_()
    cos_sin = torch.empty((79, dim), dtype=torch.float32, device="npu").zero_()
    positions = torch.zeros(79, dtype=torch.int64, device="npu")
    locations = torch.arange(79, dtype=torch.int64, device="npu")
    k_cache = torch.empty((79, 1, dim), dtype=dtype, device="npu")
    v_cache = torch.empty_like(k_cache)

    def run(tokens, live_slots, *, query_dtype=dtype):
        q, k, v = qkv[:tokens].split([3 * dim, dim, dim], dim=1)
        rotary = Rotary(cos_sin, positions[:tokens], RopeStyle.NEOX, None)
        return gqa_prologue(
            q,
            k,
            v,
            norm=None,
            rotary=rotary,
            cache=HeadKVCache(k_cache, v_cache, None, locations[:live_slots]),
            query_dtype=query_dtype,
            return_kv=False,
            solution=None,
            override=None,
        )

    assert run(3, 0).q.shape == (3, 3 * dim)
    for tokens, live_slots in ((5, 5), (17, 7), (79, 79)):
        out = run(tokens, live_slots, query_dtype=dtype)
        assert out.q.shape == (tokens, 3 * dim)
        assert out.q.dtype == dtype


def test_ascend_gqa_cache_write_beyond_signed_int32_element_offset():
    dtype, page_size, dim = torch.bfloat16, 64, 512
    page_stride = 2 * page_size * dim
    far_page = (1 << 31) // page_stride + 1
    pages = far_page + 1
    if torch.npu.mem_get_info()[0] < 2 * pages * page_stride + (256 << 20):
        pytest.skip("requires 4 GiB of free Ascend memory for a far cache slot")

    backing = torch.empty((pages, 2, page_size, 1, dim), dtype=dtype, device="npu")
    backing[-1, :, :2].zero_()
    k_cache, v_cache = backing[:, 0], backing[:, 1]
    q, k, v = [
        torch.full((1, dim), value, dtype=dtype, device="npu") for value in range(1, 4)
    ]
    locations = torch.tensor(
        [far_page * page_size + 1], dtype=torch.int64, device="npu"
    )
    cache = HeadKVCache(k_cache, v_cache, None, locations)
    result = _prepare(q, k, v, cache, None, None, return_kv=False)
    torch.testing.assert_close(result.q.cpu(), q.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(k_cache[far_page, 1].cpu(), k.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(v_cache[far_page, 1].cpu(), v.cpu(), atol=0, rtol=0)
    assert not backing[-1, :, 0].cpu().any()


def test_ascend_gqa_graph_replay_reads_updated_positions_and_slots():
    dtype, dim = torch.float16, 64
    q, k, v = [torch.ones((2, dim), dtype=dtype, device="npu") for _ in range(3)]
    table = torch.tensor(
        [
            [1.0] * (dim // 2) + [0.0] * (dim // 2),
            [0.0] * (dim // 2) + [1.0] * (dim // 2),
        ]
    ).npu()
    positions = torch.zeros(2, dtype=torch.int64, device="npu")
    slots = torch.tensor([1, -1], dtype=torch.int64, device="npu")
    k_cache = torch.zeros((4, 1, dim), dtype=dtype, device="npu")
    v_cache = torch.zeros_like(k_cache)
    rotary = Rotary(table, positions, RopeStyle.NEOX, None)
    cache = HeadKVCache(k_cache, v_cache, None, slots)
    _prepare(q, k, v, cache, None, rotary, return_kv=False)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = _prepare(q, k, v, cache, None, rotary, return_kv=False)
    positions.fill_(1)
    slots[0] = 2
    graph.replay()
    expected = torch.ones((2, dim), dtype=dtype)
    expected[:, : dim // 2] = -1
    torch.testing.assert_close(result.q.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(k_cache.cpu()[2, 0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(v_cache.cpu()[2, 0], v.cpu()[0], atol=0, rtol=0)
