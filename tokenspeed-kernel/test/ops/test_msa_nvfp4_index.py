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

"""Packed MiniMax index rows: codec, sparse selection and graph replay."""

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.msa import torch_msa_select_blocks
from tokenspeed_kernel.ops.attention.msa import msa_decode_scores
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _prefill_block_score_kernel,
    _store_index_k_kernel,
    minimax_indexer,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize(
    "layout,error",
    [
        ("table", "Block table"),
        ("cache", "Cache must contain"),
        ("lengths", "Sequence lengths"),
    ],
)
def test_portable_decode_rejects_nonunit_inner_strides(layout, error):
    query = torch.ones((2, 1, 128), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((4, 128, 72), dtype=torch.uint8, device="cuda")
    table = torch.arange(4, dtype=torch.int32, device="cuda").view(2, 2)
    lengths = torch.full((2,), 129, dtype=torch.int32, device="cuda")
    scores = torch.full((2, 1, 2), -torch.inf, device="cuda")
    if layout == "table":
        table = table.repeat_interleave(2, dim=-1)[:, ::2]
    elif layout == "cache":
        cache = cache.repeat_interleave(2, dim=-1)[..., ::2]
    else:
        lengths = lengths.repeat_interleave(2)[::2]

    with pytest.raises(ValueError, match=error):
        msa_decode_scores(
            query,
            cache,
            scores,
            table,
            lengths,
            decode_query_len=1,
            scale=1.0,
            init_blocks=0,
            local_blocks=0,
            solution="triton",
        )


@pytest.mark.parametrize("column_stride", [2, 3])
@pytest.mark.parametrize("query_len", [1, 4])
def test_portable_decode_writes_interleaved_score_columns(column_stride, query_len):
    torch.manual_seed(61)
    batch, heads, pages = 2, 3, 4
    query = torch.randn(
        (batch * query_len, heads, 128), dtype=torch.bfloat16, device="cuda"
    )
    keys = torch.randn((batch * pages * 128, 128), device="cuda", dtype=torch.bfloat16)
    cache = _reference(keys)[0].view(batch * pages, 128, 72)
    table = torch.arange(batch * pages, dtype=torch.int32, device="cuda").view(
        batch, pages
    )
    lengths = torch.tensor([129, 381], dtype=torch.int32, device="cuda")
    expected = torch.full((batch * query_len, heads, pages), -torch.inf, device="cuda")
    storage = torch.full(
        (batch * query_len, heads, pages * column_stride + 1),
        12345.0,
        device="cuda",
    )
    scores = storage[..., 1::column_stride]
    scores.fill_(-torch.inf)
    for output in (expected, scores):
        msa_decode_scores(
            query,
            cache,
            output,
            table,
            lengths,
            decode_query_len=query_len,
            scale=128**-0.5,
            init_blocks=0,
            local_blocks=0,
            solution="triton",
        )
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    untouched = torch.ones(storage.shape[-1], dtype=torch.bool, device="cuda")
    untouched[1::column_stride] = False
    assert (storage[..., untouched] == 12345.0).all().item()


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("query_len", [2, 4])
@pytest.mark.parametrize("local_blocks", [0, 1])
def test_forced_leading_blocks_remain_causal(mode, query_len, local_blocks):
    # The last query sees token 128; all earlier queries must keep block 1
    # masked, even though both blocks are inside the forced leading range.
    heads, dim, length = 2, 128, 129
    query = torch.ones((query_len, heads, dim), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((2, 128, 72), dtype=torch.uint8, device="cuda")
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
    scores = torch.full((query_len, heads, 2), -torch.inf, device="cuda")
    if mode == "decode":
        msa_decode_scores(
            query,
            cache,
            scores,
            table,
            lengths,
            decode_query_len=query_len,
            scale=dim**-0.5,
            init_blocks=2,
            local_blocks=local_blocks,
            solution="triton",
        )
    else:
        cu = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
        prefix = lengths - query_len
        _prefill_block_score_kernel[(1, heads, 64)](
            query,
            cache,
            scores,
            table,
            cu,
            lengths,
            prefix,
            heads,
            dim**-0.5,
            init_blocks=2,
            local_blocks=local_blocks,
            stride_q_n=query.stride(0),
            stride_q_h=query.stride(1),
            stride_q_d=query.stride(2),
            stride_k_page=cache.stride(0),
            stride_k_pos=cache.stride(1),
            stride_k_d=cache.stride(2),
            stride_s_n=scores.stride(0),
            stride_s_h=scores.stride(1),
            stride_s_b=scores.stride(2),
            stride_bt_b=table.stride(0),
            head_dim=dim,
            max_blocks=scores.shape[-1],
            FP4=True,
            MXFP4=False,
            BLOCK_Q=64,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )
    expected = torch.full_like(scores, torch.inf)
    expected[:-1, :, 1] = -torch.inf
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)


@pytest.mark.parametrize("length", [129, 8195, 131071])
def test_prefill_key_partitions_preserve_ragged_scores(length):
    torch.manual_seed(198)
    heads, dim, query_len = 2, 128, 67
    pages = (length + 127) // 128
    keys = torch.randn(pages * 128, dim, device="cuda", dtype=torch.bfloat16)
    cache = _reference(keys)[0].view(pages, 128, 72)
    queries = torch.randn(
        2 * query_len, heads, dim, device="cuda", dtype=torch.bfloat16
    )
    table = torch.stack(
        [
            torch.randperm(pages, device="cuda", dtype=torch.int32),
            torch.randperm(pages, device="cuda", dtype=torch.int32),
        ]
    )
    cu = torch.tensor([0, query_len, 2 * query_len], device="cuda", dtype=torch.int32)
    seq = torch.tensor([query_len, length], device="cuda", dtype=torch.int32)
    prefix = seq - query_len

    def score(chunks):
        scores = torch.full((2 * query_len, heads, pages), -float("inf"), device="cuda")
        _prefill_block_score_kernel[(2, 2 * heads, chunks)](
            queries,
            cache,
            scores,
            table,
            cu,
            seq,
            prefix,
            heads,
            dim**-0.5,
            init_blocks=1,
            local_blocks=2,
            stride_q_n=queries.stride(0),
            stride_q_h=queries.stride(1),
            stride_q_d=queries.stride(2),
            stride_k_page=cache.stride(0),
            stride_k_pos=cache.stride(1),
            stride_k_d=cache.stride(2),
            stride_s_n=scores.stride(0),
            stride_s_h=scores.stride(1),
            stride_s_b=scores.stride(2),
            stride_bt_b=table.stride(0),
            head_dim=dim,
            max_blocks=scores.shape[-1],
            FP4=True,
            MXFP4=False,
            BLOCK_Q=64,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )
        return scores

    expected = score(1)
    torch.testing.assert_close(score(64), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = score(64)
    queries.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(replayed, score(1), rtol=0, atol=0)


def _reference(x):
    blocks = x.float().reshape(-1, 8, 16)
    scales = (blocks.abs().amax(-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    values = blocks / scales.float().unsqueeze(-1)
    a = values.abs().clamp_max(6)
    code = sum(
        test.to(torch.uint8)
        for test in (
            a > 0.25,
            a >= 0.75,
            a > 1.25,
            a >= 1.75,
            a > 2.5,
            a >= 3.5,
            a > 5,
        )
    ) | (torch.signbit(values).to(torch.uint8) << 3)
    code = code.reshape(-1, 128)
    packed = torch.cat(
        (code[:, ::2] | (code[:, 1::2] << 4), scales.view(torch.uint8)), -1
    )
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    decoded = levels[(code & 7).long()] * torch.where((code & 8) != 0, -1.0, 1.0)
    decoded = (decoded.reshape(-1, 8, 16) * scales.float().unsqueeze(-1)).reshape(
        -1, 128
    )
    return packed, decoded.to(torch.bfloat16)


def _store(keys, cache, slots):
    _store_index_k_kernel[(keys.shape[0],)](
        keys,
        cache,
        slots,
        keys.stride(0),
        keys.stride(1),
        cache.stride(0),
        cache.stride(1),
        head_dim=128,
        BLOCK_D=128,
        ENABLE_PDL=False,
        FP4=True,
        num_warps=4,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_nvfp4_direct_store_matches_reference(dtype):
    torch.manual_seed(41)
    source = (torch.randn(17, 128, device="cuda") * 2).to(dtype)
    source[0].zero_()
    cache = torch.full((128, 72), 0xAB, dtype=torch.uint8, device="cuda")
    slots = torch.arange(17, device="cuda") * 3 + 1
    _store(source, cache, slots)
    expected, _ = _reference(source)
    torch.testing.assert_close(cache[slots], expected, rtol=0, atol=0)
    untouched = torch.ones(128, dtype=torch.bool, device="cuda")
    untouched[slots] = False
    assert (cache[untouched] == 0xAB).all().item()


def test_nvfp4_store_uses_64bit_offsets():
    # Just over 2 GiB of address space; only the far row is initialized/touched.
    slot = (2**31 // 72) + 9
    cache = torch.empty((slot + 1, 72), dtype=torch.uint8, device="cuda")
    source = torch.randn(1, 128, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([slot], dtype=torch.int64, device="cuda")
    _store(source, cache, slots)
    torch.testing.assert_close(cache[-1:], _reference(source)[0], rtol=0, atol=0)


def test_nvfp4_store_reuses_compilation_across_batch_sizes():
    from utils import assert_no_triton_compile

    source = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    cache = torch.empty(128, 72, dtype=torch.uint8, device="cuda")
    slots = torch.arange(64, device="cuda") + 1
    _store(source, cache, slots)
    with assert_no_triton_compile(_store_index_k_kernel):
        for rows in (1, 4, 13, 32):
            _store(source[:rows], cache, slots[:rows])
    torch.testing.assert_close(cache[slots], _reference(source)[0], rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("query_len", [1, 4])
def test_nvfp4_index_prefill_and_decode_graph(heads, query_len):
    torch.manual_seed(91)
    length, dim, topk = 4093, 128, 16
    pages = (length + 127) // 128
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)[None] + 1
    positions = torch.arange(length, device="cuda")
    slots = table[0, positions // 128].long() * 128 + positions % 128
    keys = torch.randn(length, dim, dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((pages + 1) * 128, 72, dtype=torch.uint8, device="cuda")
    queries = torch.randn(length, heads, dim, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
    seq = torch.tensor([length], dtype=torch.int32, device="cuda")
    prefix = torch.zeros(1, dtype=torch.int32, device="cuda")
    kw = dict(
        topk=topk, scale=dim**-0.5, init_blocks=0, local_blocks=1, max_blocks=pages
    )
    selected = minimax_indexer(
        queries,
        keys,
        cache,
        slots,
        table,
        seq,
        cu_seqlens_q=cu,
        prefix_lens=prefix,
        max_query_len=length,
        **kw
    )
    packed, reference = _reference(keys)
    torch.testing.assert_close(cache[slots], packed, rtol=0, atol=0)
    for pos in (127, 128, 2047, 2048, length - 1):
        for h in range(heads):
            expected = torch_msa_select_blocks(
                queries[pos, h], reference, pos, block_size=128, topk=topk
            )
            assert set(selected[pos, h, : expected.numel()].tolist()) == set(
                expected.tolist()
            )

    def decode():
        return minimax_indexer(
            queries[-query_len:],
            keys[-query_len:],
            cache,
            slots[-query_len:],
            torch.cat((table, table), dim=0),
            seq,
            decode_query_len=query_len,
            **kw
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = decode()
    for _ in range(3):
        queries[-query_len:].normal_()
        graph.replay()
        for row in range(query_len):
            pos = length - query_len + row
            for h in range(heads):
                expected = torch_msa_select_blocks(
                    queries[pos, h], reference, pos, block_size=128, topk=topk
                )
                assert set(output[row, h, : expected.numel()].tolist()) == set(
                    expected.tolist()
                )


@pytest.mark.parametrize("heads,width", [(1, 1), (3, 4)])
def test_decode_score_window_bounds(heads, width):
    # Backing storage contains guard columns so an out-of-window access is
    # detected without reading or writing beyond the physical allocation.
    query = torch.ones((width, heads, 128), dtype=torch.bfloat16, device="cuda")
    cache = torch.full((4, 128, 72), 0x22, dtype=torch.uint8, device="cuda")
    cache[..., 64:] = 0x38  # E4M3 scale 1, E2M1 key 1.
    table = torch.arange(4, dtype=torch.int32, device="cuda")[None, :]
    lengths = torch.tensor([4 * 128], dtype=torch.int32, device="cuda")
    storage = torch.full((width, heads, 4), -12345.0, device="cuda")
    scores = storage[..., :2]
    scores.fill_(-torch.inf)
    msa_decode_scores(
        query,
        cache,
        scores,
        table[:, :2],
        lengths,
        decode_query_len=width,
        scale=1.0,
        init_blocks=0,
        local_blocks=0,
        solution="triton",
    )
    torch.testing.assert_close(scores, torch.full_like(scores, 128.0), rtol=0, atol=0)
    torch.testing.assert_close(
        storage[..., 2:], torch.full_like(storage[..., 2:], -12345.0), rtol=0, atol=0
    )
