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

"""GFX1250 MLA decode with query blocks on the query axis."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.mla import torch_mla_paged_attention
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required for Gluon MLA tests", allow_module_level=True)

from tokenspeed_kernel.ops.attention.mla import (  # noqa: E402
    mla_decode_with_kvcache,
    supports_mla_decode_query_blocks,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (  # noqa: E402
    _mla_decode_fwd_kernel,
    _mla_decode_fwd_reduce_kernel,
    _query_block_shape,
    _select_num_kv_splits,
    _window_block_shape,
)

_KV_LORA_RANK = 512
_ROPE_DIM = 64
_QK_DIM = _KV_LORA_RANK + _ROPE_DIM
_PAGE_SIZE = 64
_SOFTMAX_SCALE = 192**-0.5


def _make_inputs(cache_lengths, heads, queries, dtype=torch.float8_e4m3fn, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_request = [math.ceil(length / _PAGE_SIZE) for length in cache_lengths]
    num_pages = sum(pages_per_request)
    cache = (
        torch.randn(num_pages + 1, _PAGE_SIZE, 1, _QK_DIM, generator=gen, device="cuda")
        * 0.25
    ).to(dtype)
    permutation = torch.randperm(num_pages, generator=gen, device="cuda")
    # Unused table entries name the spare page, which no request owns.
    table = torch.full(
        (len(cache_lengths), max(pages_per_request)),
        num_pages,
        device="cuda",
        dtype=torch.int32,
    )
    offset = 0
    for request, pages in enumerate(pages_per_request):
        table[request, :pages] = permutation[offset : offset + pages]
        offset += pages
    q = (
        torch.randn(
            len(cache_lengths), queries, heads, _QK_DIM, generator=gen, device="cuda"
        )
        * 0.25
    ).to(dtype)
    lengths = torch.tensor(cache_lengths, device="cuda", dtype=torch.int32)
    return q, cache, table, lengths


def _reference(q, cache, table, lengths, softmax_scale=_SOFTMAX_SCALE):
    return torch_mla_paged_attention(
        q,
        cache,
        table,
        lengths,
        kv_lora_rank=_KV_LORA_RANK,
        softmax_scale=softmax_scale,
    )


def _decode(q, cache, table, lengths, **kwargs):
    return mla_decode_with_kvcache(
        q=q,
        kv_cache=cache,
        page_table=table,
        cache_seqlens=lengths,
        qk_nope_head_dim=128,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE_DIM,
        softmax_scale=_SOFTMAX_SCALE,
        solution="gluon",
        **kwargs,
    )


def _relative_error(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize(
    "heads,queries,cache_lengths,dtype",
    [
        # Kimi-K3 verify at TP8: one 64-row block per request, with lengths
        # on both sides of page and split boundaries.
        pytest.param(
            12,
            4,
            [4, 5, 63, 64, 65, 1025, 4095, 4096, 4097, 16385],
            torch.float8_e4m3fn,
            id="k3-tp8-fp8",
        ),
        # One request takes the 128-split cap, two or three pages per split,
        # in two 32-row query blocks whose warps split the keys.
        pytest.param(12, 4, [16385], torch.float8_e4m3fn, id="k3-tp8-fp8-128-splits"),
        # One long request in two-query halves, as in Kimi K3's c1 decode.
        pytest.param(12, 4, [50_250], torch.float8_e4m3fn, id="k3-tp8-fp8-c1-50k"),
        pytest.param(12, 4, [129, 4097], torch.bfloat16, id="k3-tp8-bf16"),
        # 16 and 32 rows per block.
        pytest.param(4, 4, [4, 1025, 4097], torch.float8_e4m3fn, id="rows16"),
        pytest.param(8, 4, [4, 2049], torch.float8_e4m3fn, id="rows32"),
        # Several query blocks per request, the last one partial.
        pytest.param(16, 15, [15, 1025], torch.float8_e4m3fn, id="partial-block"),
        # Head blocks.
        pytest.param(128, 4, [1025, 4], torch.bfloat16, id="head-blocks"),
        # Single-query EAGLE3 draft at TP8, one and sixteen requests: one
        # 16-row block per request, its four warps splitting the keys.
        pytest.param(8, 1, [50_250], torch.float8_e4m3fn, id="draft-c1"),
        pytest.param(
            8,
            1,
            [50_250 - 13 * i for i in range(16)],
            torch.float8_e4m3fn,
            id="draft-c16",
        ),
        # Lengths below a page and on page boundaries, with more splits than
        # the shortest request has pages.
        pytest.param(
            12, 1, [1, 63, 64, 65, 4097], torch.float8_e4m3fn, id="draft-short"
        ),
        pytest.param(32, 1, [4097, 129], torch.float8_e4m3fn, id="draft-head-blocks"),
    ],
)
def test_query_block_mla_matches_reference(heads, queries, cache_lengths, dtype):
    q, cache, table, lengths = _make_inputs(cache_lengths, heads, queries, dtype)
    output = torch.empty(
        *q.shape[:-1], _KV_LORA_RANK, device="cuda", dtype=torch.bfloat16
    )
    result, lse = _decode(
        q,
        cache,
        table,
        lengths,
        max_seqlen_k=max(cache_lengths),
        return_lse=True,
        out=output,
    )
    reference, reference_lse = _reference(q, cache, table, lengths)
    assert result.data_ptr() == output.data_ptr()
    assert torch.isfinite(output).all()
    assert _relative_error(output, reference) < 0.05
    torch.testing.assert_close(lse, reference_lse, atol=2e-3, rtol=2e-4)


def test_query_block_mla_graph_replay_follows_pages_and_lengths():
    batch_size, heads, queries = 8, 12, 4
    q, cache, table, lengths = _make_inputs([20_000] * batch_size, heads, queries)
    output = torch.empty(
        *q.shape[:-1], _KV_LORA_RANK, device="cuda", dtype=torch.bfloat16
    )

    def run():
        return _decode(q, cache, table, lengths, max_seqlen_k=65_536, out=output)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for history in ([4, 4096, 4097, 20_000] * 2, [20_000, 65, 64, 4095] * 2):
        lengths.copy_(torch.tensor(history, device="cuda", dtype=torch.int32))
        table.copy_(table.roll(1, 0))
        output.fill_(float("nan"))
        graph.replay()
        reference, _ = _reference(q, cache, table, lengths)
        assert result.data_ptr() == output.data_ptr()
        assert torch.isfinite(output).all()
        assert _relative_error(output, reference) < 0.05


def test_query_block_mla_reuses_binaries_across_batch_and_table_width():
    heads, queries = 12, 4
    q, cache, table, lengths = _make_inputs([4097] * 8, heads, queries)
    spare = cache.shape[0] - 1

    def run(batch_size, table_width):
        padding = table_width - table.shape[1]
        padded = torch.nn.functional.pad(table[:batch_size], (0, padding), value=spare)
        result = _decode(
            q[:batch_size],
            cache,
            padded,
            lengths[:batch_size],
            max_seqlen_k=65_536,
        )
        reference, _ = _reference(q[:batch_size], cache, padded, lengths[:batch_size])
        assert _relative_error(result, reference) < 0.05

    sweep = ((5, 72), (6, 80), (7, 96))
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    # Each request is one program, so the batch size sets the KV split count.
    splits = {
        _select_num_kv_splits(
            num_sms=num_sms,
            num_q_programs=batch_size,
            max_seqlen_k=65_536,
            tile_size=_PAGE_SIZE,
            two_per_cu=False,
        )
        for batch_size in (8, 5, 6, 7)
    }
    assert len(splits) == 1, f"batches 5 to 8 need one split count, got {splits}"

    run(8, 65)
    with assert_no_triton_compile(
        _mla_decode_fwd_kernel, _mla_decode_fwd_reduce_kernel
    ):
        for batch_size, table_width in sweep:
            run(batch_size, table_width)


def test_query_block_mla_split_count_fills_cus():
    def splits(programs, two_per_cu):
        return _select_num_kv_splits(
            num_sms=256,
            num_q_programs=programs,
            max_seqlen_k=65_536,
            tile_size=_PAGE_SIZE,
            two_per_cu=two_per_cu,
        )

    # 64-row FP8 programs take one CU each, up to 128 splits.
    assert [splits(n, False) for n in (1, 2, 4, 8, 16)] == [128, 128, 64, 32, 16]
    # Smaller blocks double up to two programs per CU while every split keeps
    # at least 12 pages.
    assert [splits(n, True) for n in (1, 2, 4, 8, 16)] == [128, 128, 64, 64, 32]


def test_query_block_shape_halves_blocks_for_idle_cus():
    # Kimi K3 verify at TP8: 4 queries of 12 heads. One request at the
    # 128-split cap fills only half of 256 CUs, so it runs as two halves of
    # two queries each; two requests already fill them.
    assert _query_block_shape(12, 4, requests=1, num_sms=256) == (32, 2, 1)
    assert _query_block_shape(12, 4, requests=2, num_sms=256) == (64, 5, 1)
    assert _query_block_shape(12, 4) == (64, 5, 1)
    # Halving stops at one query per block and never splits heads.
    assert _query_block_shape(16, 2, requests=1, num_sms=256) == (16, 1, 1)
    assert _query_block_shape(128, 4, requests=1, num_sms=256) == (64, 1, 2)
    assert _query_block_shape(48, 4, requests=1, num_sms=256) == (64, 1, 1)


def test_window_block_shape_holds_one_query_until_the_cus_fill():
    # The DFlash2 draft at TP8: blocks of 5-8 queries of 12 heads. One query
    # per program through c32's 160 queries; c48's 288 pair up.
    assert _window_block_shape(12, 8, requests=1, num_sms=256) == (16, 1, 1)
    assert _window_block_shape(12, 5, requests=32, num_sms=256) == (16, 1, 1)
    assert _window_block_shape(12, 6, requests=48, num_sms=256) == (32, 2, 1)
    assert _window_block_shape(16, 8, requests=48, num_sms=256) == (32, 2, 1)
    # Heads past 64 rows split by head.
    assert _window_block_shape(128, 8, requests=1, num_sms=256) == (64, 1, 2)


def test_query_block_mla_projected_value_composes_on_query_axis():
    batch_size, heads, queries, value_dim = 4, 12, 4, 128
    q, cache, table, lengths = _make_inputs([4097] * batch_size, heads, queries)
    weights = torch.randn(
        heads, _KV_LORA_RANK, value_dim, device="cuda", dtype=torch.bfloat16
    ) / math.sqrt(_KV_LORA_RANK)
    gate = torch.randn(
        batch_size * queries, heads * value_dim, device="cuda", dtype=torch.bfloat16
    )
    output = torch.empty_like(gate)
    _decode(
        q,
        cache,
        table,
        lengths,
        max_seqlen_k=65_536,
        value_weight=weights,
        gate=gate,
        out=output,
    )
    reference, _ = _reference(q, cache, table, lengths)
    projected = torch.einsum("bqhd,hdv->bqhv", reference, weights.float())
    expected = projected.reshape_as(output) * torch.sigmoid(gate.float())
    assert _relative_error(output, expected) < 0.05


def test_query_block_support_on_cdna5():
    common = dict(
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        page_size=_PAGE_SIZE,
        num_q_heads=12,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE_DIM,
        noncausal_block_size=1,
    )
    assert supports_mla_decode_query_blocks(q_len=4, sliding_window=False, **common)
    assert supports_mla_decode_query_blocks(q_len=16, sliding_window=False, **common)
    assert not supports_mla_decode_query_blocks(
        q_len=17, sliding_window=False, **common
    )
    assert not supports_mla_decode_query_blocks(
        q_len=4, sliding_window=False, **{**common, "noncausal_block_size": 4}
    )
    # A windowed block may be causal (Kimi-K3.1's DFlash2 draft) or a proposal
    # over all its queries.
    for dtype in (torch.float8_e4m3fn, torch.bfloat16):
        windowed = {**common, "q_dtype": dtype, "kv_dtype": dtype}
        for q_len in (2, 8, 16):
            for block in (1, q_len):
                assert supports_mla_decode_query_blocks(
                    q_len=q_len,
                    sliding_window=True,
                    **{**windowed, "noncausal_block_size": block},
                )
    for block in (1, 17):
        assert not supports_mla_decode_query_blocks(
            q_len=17, sliding_window=True, **{**common, "noncausal_block_size": block}
        )


# Kimi K3 verify at one request and 128 splits over a 50k context, and four
# requests at 64 splits. The gate only scales the final store, so each split
# count runs with or without it once.
@pytest.mark.parametrize(
    "batch_size,cache_length,use_gate",
    [
        pytest.param(1, 50_250, True, id="c1-50k-gate"),
        pytest.param(4, 4097, False, id="c4-4k-no-gate"),
    ],
)
def test_query_block_projected_value_fuses_merge_and_projection(
    batch_size: int, cache_length: int, use_gate: bool
) -> None:
    from tokenspeed_kernel.workspace import capture_session
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        launch_gluon_mla_decode_query_blocks_projected_value_gfx1250,
    )

    heads, queries, value_dim = 12, 4, 128
    q, cache, table, lengths = _make_inputs(
        [cache_length + 31 * i for i in range(batch_size)], heads, queries
    )
    gen = torch.Generator(device="cuda").manual_seed(1)
    weights = (
        torch.randn(heads, _KV_LORA_RANK, value_dim, generator=gen, device="cuda")
        / math.sqrt(_KV_LORA_RANK)
    ).to(torch.bfloat16)
    gate = (
        torch.randn(
            batch_size * queries, heads * value_dim, generator=gen, device="cuda"
        ).to(torch.bfloat16)
        if use_gate
        else None
    )
    common = dict(
        q=q,
        kv_cache=cache,
        page_table=table,
        cache_seqlens=lengths,
        max_seqlen_k=65_536,
        qk_nope_head_dim=128,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE_DIM,
        softmax_scale=_SOFTMAX_SCALE,
        value_weight=weights,
        gate=gate,
    )
    shape = (batch_size * queries, heads * value_dim)
    direct = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    launch_gluon_mla_decode_query_blocks_projected_value_gfx1250(**common, out=direct)
    dispatched = torch.empty_like(direct)
    mla_decode_with_kvcache(**common, out=dispatched)
    # A solution pin keeps the unfused latent decode, merge and projection.
    composed = torch.empty_like(direct)
    mla_decode_with_kvcache(**common, out=composed, solution="gluon")

    torch.testing.assert_close(dispatched, direct, atol=0, rtol=0)
    # Only the order of the FP32 projection sum differs from the composition,
    # which can move a BF16 rounding by one step.
    torch.testing.assert_close(direct, composed, atol=1e-5, rtol=2**-7)
    reference, _ = _reference(q, cache, table, lengths)
    projected = torch.einsum("bqhd,hdv->bqhv", reference, weights.float())
    expected = projected.reshape(shape)
    if gate is not None:
        expected = expected * torch.sigmoid(gate.float())
    assert _relative_error(direct, expected) < 0.05

    # Replays reuse the arrival counters, which each launch leaves zeroed.
    graph = torch.cuda.CUDAGraph()
    replayed = torch.empty_like(direct)
    with capture_session(graph), torch.cuda.graph(graph):
        mla_decode_with_kvcache(**common, out=replayed)
    for _ in range(3):
        replayed.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(replayed, direct, atol=0, rtol=0)
