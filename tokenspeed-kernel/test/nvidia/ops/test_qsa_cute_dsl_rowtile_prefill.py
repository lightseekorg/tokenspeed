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

"""Exercise packed row-tile prefill on paged FP8 caches."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa._cute_dsl.rowtile_prefill import (
    cute_dsl_qsa_rowtile_prefill,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia
    or current_platform().arch_version != ArchVersion(10, 7),
    reason="requires SM107 sparse prefill",
)


def _i32(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _run(q, k, v, blocks, pos, pages, fresh, total, out):
    cu_q = [0]
    for rows in fresh:
        cu_q.append(cu_q[-1] + rows)
    return cute_dsl_qsa_rowtile_prefill(
        q,
        k,
        v,
        blocks,
        pos,
        pages,
        _i32(cu_q),
        seq_lens=_i32(total),
        host_seq_lens=total,
        extend_lens=fresh,
        page_size=16,
        scale=1 / 16,
        out=out,
    )


def test_rowtile_ragged_membership_and_dynamic_lengths():
    generator = torch.Generator(device="cuda").manual_seed(146)
    k, v = (
        torch.randn((144, 2, 256), device="cuda", generator=generator).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    )
    mappings = ([4, 0, 3, 6], [8, 6, 3, 1], [2, 5, 8, 7])
    pages = _i32(mappings)
    keys, values = k.double(), v.double()

    def check(fresh, total):
        selected, positions, visible = [], [], []
        for row_pages, rows, length in zip(mappings, fresh, total, strict=True):
            for pos in range(length - rows, length):
                ids = [pos % 7, 1, 1, 3, 5, -1, 4, 20]
                if pos % 8 == 3:
                    ids = [-1] * len(ids)
                selected.append(ids)
                positions.append(pos)
                # Enumerate logical tokens independently of the kernel's union construction.
                visible.append(
                    [
                        row_pages[t // 16] * 16 + t % 16
                        for t in range(pos + 1)
                        if row_pages[t // 16] > 0
                        and (t // 4 in ids or t >= ((pos + 1) // 4) * 4)
                    ]
                )
        q = torch.randn(
            (len(positions), 24, 256),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        out = torch.full_like(q, float("nan"))
        result = _run(
            q, k, v, _i32(selected), _i32(positions), pages, fresh, total, out
        )
        assert result.data_ptr() == out.data_ptr()
        expected = torch.zeros_like(q, dtype=torch.float64)
        for row, slots in enumerate(visible):
            if slots:
                grouped_q = q[row].double().reshape(2, 12, 256)
                scores = torch.einsum("hgd,shd->hgs", grouped_q, keys[slots])
                expected[row] = torch.einsum(
                    "hgs,shd->hgd", (scores / 16).softmax(-1), values[slots]
                ).reshape_as(q[row])
        torch.testing.assert_close(out.double(), expected, atol=0.012, rtol=0.02)

    check((13, 0, 7), (56, 0, 31))
    with assert_no_cute_compile():
        check((9, 7, 0), (63, 30, 0))


def test_rowtile_ignores_masked_extrema():
    # Rows in one tile select disjoint blocks with a score difference of 512.
    # A third row selects nothing and has no causal tail.
    q = torch.ones((3, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((32, 2, 256), device="cuda", dtype=torch.float8_e4m3fn)
    v = torch.zeros_like(k)
    k[16:20].fill_(-16)
    k[20:24].fill_(16)
    v[16:20].fill_(3)
    v[20:24].fill_(5)
    out = torch.full_like(q, float("nan"))
    _run(q, k, v, _i32([[0], [1], [-1]]), _i32([7, 7, 7]), _i32([[1]]), (3,), (8,), out)
    expected = torch.tensor([3, 5, 0], device="cuda", dtype=q.dtype)
    torch.testing.assert_close(
        out, expected[:, None, None].expand_as(q), atol=0, rtol=0
    )


def test_rowtile_vector_pack_large_physical_offset():
    # Only the addressed page is touched. Its byte offset exceeds signed int32.
    first = 2**31 // (2 * 256) + 16
    kv = torch.empty((first + 16, 2, 256), device="cuda", dtype=torch.float8_e4m3fn)
    kv[first : first + 4].fill_(7)
    q = torch.zeros((1, 24, 256), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    _run(q, kv, kv, _i32([[0]]), _i32([3]), _i32([[first // 16]]), (1,), (4,), out)
    torch.testing.assert_close(out, torch.full_like(q, 7), atol=0, rtol=0)


def test_rowtile_selection_handles_in_place_queries():
    from tokenspeed_kernel.ops.attention.qsa import qsa_block_prefill_if_supported
    from tokenspeed_kernel.ops.attention.qsa.metadata import (
        QSASparseMetadata,
        QSAWorkspace,
    )
    from tokenspeed_kernel.selection import kernel_override

    # The original prefill contract allows out to reuse Q. The packed consumer
    # requires disjoint Q/out, so this call must keep the direct-cache behavior.
    q = torch.zeros((1, 24, 256), dtype=torch.bfloat16, device="cuda")
    cache = torch.full((32, 2, 256), 3, dtype=torch.float8_e4m3fn, device="cuda")
    metadata = QSASparseMetadata(
        selected_blocks=_i32([[0]]),
        block_table=_i32([[1]]),
        token_to_request=_i32([0]),
        query_positions=_i32([3]),
        query_start_loc=(0, 1),
        page_size=16,
        block_size=4,
        workspace=QSAWorkspace(),
        seq_lens=_i32([4]),
        cu_query_lens=_i32([0, 1]),
    )
    with kernel_override(
        "attention", "qsa_block_prefill", "cute_dsl_qsa_rowtile_prefill"
    ):
        result = qsa_block_prefill_if_supported(
            q,
            cache,
            cache,
            metadata,
            max_seq_len=4,
            scale=1 / 16,
            out=q,
            host_seq_lens=(4,),
        )
    assert result.data_ptr() == q.data_ptr()
    torch.testing.assert_close(result, torch.full_like(q, 3), rtol=0, atol=0)


def test_rowtile_rebinds_inputs_and_captures_on_current_stream():
    q = torch.ones((1, 24, 256), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((32, 2, 256), dtype=torch.float8_e4m3fn, device="cuda")
    k[16:18].fill_(1)
    k[18:20].fill_(-1)
    v = k.clone()
    # All four selected tokens are in the prefix, before this query at position 7.
    blocks, pos, pages = _i32([[0]]), _i32([7]), _i32([[1]])
    cu, lengths = _i32([0, 1]), _i32([8])

    def attend(q, k, v, out):
        result = cute_dsl_qsa_rowtile_prefill(
            q,
            k,
            v,
            blocks,
            pos,
            pages,
            cu,
            seq_lens=lengths,
            host_seq_lens=(8,),
            extend_lens=(1,),
            page_size=16,
            scale=1 / 16,
            out=out,
        )
        assert result is out

    first = torch.empty_like(q)
    attend(q, k, v, first)
    # Keep the first tensors alive so the next call cannot reuse their addresses.
    new_q = q.neg()
    new_k = k.float().neg().to(k.dtype)
    new_v = (3 * v.float()).to(v.dtype)
    out = torch.empty_like(q)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), assert_no_cute_compile():
        with torch.cuda.graph(graph, stream=stream):
            attend(new_q, new_k, new_v, out)
        out.fill_(float("nan"))
        graph.replay()
        negative_query = out.clone()
        new_q.fill_(1)
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(first, torch.ones_like(first), atol=0, rtol=0)
    torch.testing.assert_close(negative_query, torch.full_like(out, 3), atol=0, rtol=0)
    torch.testing.assert_close(out, torch.full_like(out, -3), atol=0, rtol=0)
