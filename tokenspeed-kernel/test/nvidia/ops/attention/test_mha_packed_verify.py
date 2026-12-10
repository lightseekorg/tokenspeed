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

"""Exercise prewritten-cache CSR replay with changing interval boundaries."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.mha import (
    mha_decode_with_kvcache,
    mha_extend_with_kvcache,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
def test_fa3_packed_verify_replay():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90 FA3")
    torch.manual_seed(42)
    bs, width, capacity = 2, 8, 12
    device = "cuda"
    q = torch.randn(bs * width, 4, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(7, 64, 2, 128, dtype=q.dtype, device=device)
    v = torch.randn_like(k)
    tables = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=device)
    seq = torch.tensor([65, 130], dtype=torch.int32, device=device)
    native = mha_decode_with_kvcache(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=tables,
        cache_seqlens=seq,
        max_seqlen_k=192,
        max_seqlen_q=width,
        block_draft=False,
        batch_invariant=False,
        solution="fa3",
    )
    packed = torch.zeros(capacity, 4, 128, dtype=q.dtype, device=device)
    indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    cu_kv = torch.zeros_like(indptr)
    lengths = torch.empty_like(seq)

    def fill(counts):
        rows = [row * width + j for row, n in enumerate(counts) for j in range(n)]
        packed.zero_()
        packed[: len(rows)].copy_(q[rows])
        indptr.copy_(
            torch.tensor([0, counts[0], sum(counts)], dtype=torch.int32, device=device)
        )
        lengths.copy_(seq - width + indptr.diff())
        cu_kv[1:].copy_(lengths.cumsum(0))
        return rows

    def run():
        return mha_extend_with_kvcache(
            q=packed,
            cu_seqlens_q=indptr,
            cu_seqlens_kv=cu_kv,
            k_cache=k,
            v_cache=v,
            page_table=tables,
            cache_seqlens=lengths,
            max_seqlen_q=width,
            max_seqlen_k=192,
            is_causal=True,
            solution="fa3",
        )

    fill((3, 8))
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for counts in ((3, 8), (7, 1), (3, 0)):
        rows = fill(counts)
        graph.replay()
        torch.testing.assert_close(
            output[: len(rows)], native[rows], atol=2e-2, rtol=2e-2
        )
