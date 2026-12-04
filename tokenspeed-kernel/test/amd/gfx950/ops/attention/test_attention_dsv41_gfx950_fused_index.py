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

"""gfx950 fused DSv4.1 index/global preprocessing matches the unfused path."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import IndexQueryInput
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="requires a gfx950 GPU",
)

# Runtime LCM pages put each field at a byte stride larger than its rows.
_INDEX_PAGE_STRIDE = 1_382_400
_GLOBAL_PAGE_STRIDE = 3_225_600


def _table(rows=32768):
    angles = (
        torch.arange(rows, device="cuda")[:, None].float()
        * torch.exp(-torch.arange(32, device="cuda").float() / 4)[None, :]
    )
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def _slots(tokens, pages):
    slots = torch.randperm(pages * 64, device="cuda")[:tokens]
    if tokens > 2:
        slots[1] = -1
    return slots


@pytest.mark.parametrize("tokens", [1, 6, 48, 192, 8192])
def test_index_key_norm_rope_scatter_bit_exact(tokens):
    torch.manual_seed(tokens)
    values = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32768, (tokens,), device="cuda")
    table = _table()
    pages = (tokens + 63) // 64 + 1
    slots = _slots(tokens, pages)
    actual = torch.full(
        (pages, _INDEX_PAGE_STRIDE), 0xA5, device="cuda", dtype=torch.uint8
    )
    expected = actual.clone()
    view = (pages, 64, 68), (_INDEX_PAGE_STRIDE, 68, 1)
    normalized = dsv41.index_key_norm_rope(values, weight, positions, table, 1e-6)
    dsv41.cache_scatter(normalized, expected.as_strided(*view), slots, "index")
    dsv41.index_key_norm_rope_scatter(
        values, weight, positions, table, 1e-6, actual.as_strided(*view), slots
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def index_key_runtime_divergence(tokens, seed=0):
    """Fused index-K bytes vs the pre-B1 AMD runtime (RMSNorm, rope, scatter).

    Returns (mismatched row bytes, written row bytes, max |dequant diff| and
    that difference in units of the larger 32-value block scale).
    """
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    torch.manual_seed(seed + tokens)
    values = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32768, (tokens,), device="cuda")
    table = _table()
    pages = (tokens + 63) // 64 + 1
    slots = torch.randperm(pages * 64, device="cuda")[:tokens]
    storages = [
        torch.zeros(pages, _INDEX_PAGE_STRIDE, device="cuda", dtype=torch.uint8)
        for _ in range(2)
    ]
    view = (pages, 64, 68), (_INDEX_PAGE_STRIDE, 68, 1)
    caches = [storage.as_strided(*view) for storage in storages]
    # DeepseekV41Indexer.key before B1 on AMD: RMSNorm module -> apply_owned.
    normalized = rmsnorm(values, weight, 1e-6)
    dsv41.rope_inplace(normalized, positions, table, None)
    dsv41.cache_scatter(normalized, caches[0], slots, "index")
    dsv41.index_key_norm_rope_scatter(
        values, weight, positions, table, 1e-6, caches[1], slots
    )
    rows = [
        dsv41.cache_gather(
            cache,
            slots[None],
            "index",
            torch.empty(1, tokens, 128, device="cuda", dtype=torch.float32),
        )[0]
        for cache in caches
    ]
    # Row bytes per slot: 64 E2M1 code bytes, then 4 E8M0 scale bytes.
    page, row = (slots // 64).long(), (slots % 64).long()
    offsets = (
        torch.cat(
            (
                (row * 64)[:, None] + torch.arange(64, device="cuda"),
                (row * 4 + 64 * 64)[:, None] + torch.arange(4, device="cuda"),
            ),
            dim=1,
        )
        + (page * _INDEX_PAGE_STRIDE)[:, None]
    )
    plane = [storage.view(-1)[offsets] for storage in storages]
    mismatched = int((plane[0] != plane[1]).sum())
    scale = torch.maximum(plane[0][:, 64:], plane[1][:, 64:]).int() - 127
    step = torch.exp2(scale.float()).repeat_interleave(32, dim=1)
    diff = (rows[0] - rows[1]).abs()
    return mismatched, plane[0].numel(), float(diff.max()), float((diff / step).max())


@pytest.mark.parametrize("tokens", [1, 6, 48, 192, 8192])
def test_index_key_fused_vs_runtime_rmsnorm_path(tokens):
    """B1 changes AMD index-K numerics: one FP32 norm+rope rounding vs two.

    Not bit exact by design; bound the drift to rare one-step FP4 code flips.
    """
    mismatched, total, max_diff, max_steps = index_key_runtime_divergence(tokens)
    print(
        f"index_k T={tokens}: {mismatched}/{total} bytes differ, "
        f"max dequant diff {max_diff:.4g} ({max_steps:.3g} block scales)"
    )
    assert mismatched <= max(4, total // 20)
    # The largest E2M1 step (4 -> 6) is two block-scale units; allow the
    # small BF16 input difference on top.
    assert max_steps <= 2.1


@pytest.mark.parametrize("tokens", [1, 6, 48, 192, 8192])
def test_global_rope_scatter_bit_exact(tokens):
    torch.manual_seed(tokens + 1)
    values = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32768, (tokens,), device="cuda")
    table = _table()
    pages = (tokens + 63) // 64 + 1
    slots = _slots(tokens, pages)
    actual = torch.full(
        (pages, _GLOBAL_PAGE_STRIDE), 0xA5, device="cuda", dtype=torch.uint8
    )
    expected = actual.clone()
    view = (pages, 64, 288), (_GLOBAL_PAGE_STRIDE, 288, 1)
    rotated = values.clone()
    dsv41.rope_inplace(rotated, positions, table, None)
    dsv41.cache_scatter(rotated, expected.as_strided(*view), slots, "global")
    before = values.clone()
    dsv41.global_rope_scatter(values, positions, table, actual.as_strided(*view), slots)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(values, before, rtol=0, atol=0)


def _query(tokens):
    torch.manual_seed(tokens + 2)
    q = torch.randn(tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32768, (tokens,), device="cuda")
    return q, weights, positions, _table(), 128**-0.5 * 32**-0.5


def _runtime_rotated(q, weights, positions, table, scale):
    """Pre-B1 CDNA4 index-Q path (DeepseekV41Indexer.query_from_projections)."""
    return dsv41.rope_weights_inplace(
        q.clone(), positions, table, weights.clone(), scale, None
    )


@pytest.mark.parametrize("tokens", [1, 6, 48, 192, 8192])
def test_index_query_rope_quant_matches_gluon_pack(tokens):
    from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import _pack_index_q

    q, weights, positions, table, scale = _query(tokens)
    expected = _pack_index_q(*_runtime_rotated(q, weights, positions, table, scale))
    (data, scales), folded = dsv41.index_query_rope_quant(
        q, weights, positions, table, scale, torch.float32
    )
    for got, want in zip((data, scales, folded), expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def _index_cache(rows, pages):
    storage = torch.zeros(pages, _INDEX_PAGE_STRIDE, device="cuda", dtype=torch.uint8)
    cache = storage.as_strided((pages, 64, 68), (_INDEX_PAGE_STRIDE, 68, 1))
    keys = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
    dsv41.cache_scatter(keys, cache, torch.arange(rows, device="cuda"), "index")
    return cache


def test_gfx950_scorer_advertises_fused_query_inputs():
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    cache = _index_cache(64, 2)
    kernel = select_kernel(
        "attention",
        "dsv41_index_topk",
        format_signature(x=dense_tensor_format(torch.bfloat16)),
        traits=dsv41._index_topk_traits(32, True, cache, None),
    )
    assert kernel.name == "gluon_dsv41_index_topk_gfx950"
    traits = KernelRegistry.get().get_by_name(kernel.name).traits
    assert True in traits["supports_index_query_input"]
    assert True in traits["supports_prepared_index_query"]


@pytest.mark.parametrize(
    "tokens,visible,candidate_topk",
    [(1, 700, 0), (6, 5000, 0), (48, 20000, 0), (192, 3000, 2048), (300, 9000, 64)],
)
def test_index_topk_fused_query_matches_rotated(tokens, visible, candidate_topk):
    q, weights, positions, table, scale = _query(tokens)
    pages = (visible + 63) // 64
    cache = _index_cache(pages * 64, pages)
    page_table = torch.arange(pages, device="cuda", dtype=torch.int32)
    page_table = page_table.unsqueeze(0).expand(tokens, -1).contiguous()
    lens = visible - torch.arange(tokens, device="cuda", dtype=torch.int32).flip(0)
    lens.clamp_(min=0)

    def topk(index_q, w):
        return dsv41.index_topk(
            index_q,
            w,
            cache,
            page_table,
            lens,
            None,
            512,
            candidate_topk,
            8,
            256,
            256,
            None,
            None,
            None,
        )

    rotated, scaled = _runtime_rotated(q, weights, positions, table, scale)
    expected = topk(rotated, scaled)
    query = IndexQueryInput(q, positions, table, scale)
    before = q.clone()
    deferred = topk(query, weights)
    prepared = topk(
        *dsv41.prepare_index_query(
            query,
            weights,
            cache,
            candidate_consumer=bool(candidate_topk),
            num_live_rows=None,
        )
    )
    torch.testing.assert_close(q, before, rtol=0, atol=0)
    for result in (deferred, prepared):
        for got, want in zip(result, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def _topk_case(tokens, visible, candidate_topk):
    pages = (visible + 63) // 64
    cache = _index_cache(pages * 64, pages)
    page_table = torch.arange(pages, device="cuda", dtype=torch.int32)
    page_table = page_table.unsqueeze(0).expand(tokens, -1).contiguous()
    lens = visible - torch.arange(tokens, device="cuda", dtype=torch.int32).flip(0)
    lens.clamp_(min=0)

    def topk(index_q, w, table=page_table, visible_lens=lens):
        return dsv41.index_topk(
            index_q,
            w,
            cache,
            table,
            visible_lens,
            None,
            512,
            candidate_topk,
            8,
            256,
            256,
            None,
            None,
            None,
        )

    return cache, page_table, lens, topk


@pytest.mark.parametrize("candidate_topk", [0, 64])
def test_index_topk_row_strided_prepared_query(candidate_topk):
    # An interleaved query partition hands the scorer PreparedIndexQuery[::2],
    # whose E8M0 scale rows are strided; it must score like the dense rows.
    tokens = 96
    q, weights, positions, table, scale = _query(tokens)
    cache, page_table, lens, topk = _topk_case(tokens, 5000, candidate_topk)
    prepared, folded = dsv41.prepare_index_query(
        IndexQueryInput(q, positions, table, scale),
        weights,
        cache,
        candidate_consumer=bool(candidate_topk),
        num_live_rows=None,
    )
    assert isinstance(prepared, dsv41.PreparedIndexQuery)
    strided = prepared[::2]
    assert not strided.scales.is_contiguous()
    sub_table, sub_lens = page_table[::2].contiguous(), lens[::2].contiguous()
    actual = topk(strided, folded[::2], sub_table, sub_lens)
    rotated, scaled = _runtime_rotated(q, weights, positions, table, scale)
    expected = topk(
        rotated[::2].contiguous(), scaled[::2].contiguous(), sub_table, sub_lens
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("candidate_topk", [0, 64])
def test_index_topk_deferred_query_graph_replay(candidate_topk):
    # Decode captures index_topk; the deferred path launches rope_quant and
    # zero_() inside it, so a replay must refresh both from the live inputs.
    tokens = 48
    q, weights, positions, table, scale = _query(tokens)
    _, _, _, topk = _topk_case(tokens, 6000, candidate_topk)
    query = IndexQueryInput(q, positions, table, scale)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        topk(query, weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = topk(query, weights)
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        q.copy_(torch.randn_like(q))
        weights.copy_(torch.randn_like(weights))
        positions.copy_(torch.randint_like(positions, 0, 32768))
        graph.replay()
        torch.cuda.synchronize()
        expected = topk(IndexQueryInput(q.clone(), positions, table, scale), weights)
        for got, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
