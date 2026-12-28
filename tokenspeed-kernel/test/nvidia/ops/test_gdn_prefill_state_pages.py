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


from itertools import accumulate

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnPrefillStatePages,
    GdnStateCheckpoints,
    gdn_chunk_prefill,
    gdn_chunk_prefill_supports_state_pages,
)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("write_checkpoints", [False, True])
def test_prefill_state_pages_replay(state_dtype, index_dtype, write_checkpoints):
    heads, value_heads, dim = 2, 6, 128
    if not gdn_chunk_prefill_supports_state_pages(
        torch.bfloat16,
        state_dtype=state_dtype,
        head_dim=dim,
        value_head_dim=dim,
        num_q_heads=heads,
        num_v_heads=value_heads,
        qk_l2norm=True,
        state_checkpoints=write_checkpoints,
        num_householder=1,
        decay_lower_bound=None,
    ):
        pytest.skip("requires a GDN prefill scan with indexed state")

    tokens, interval = 2048, 256
    torch.manual_seed(31)
    q = torch.randn(1, tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(1, tokens, value_heads, dim, device="cuda", dtype=q.dtype)
    g = -torch.rand(1, tokens, value_heads, device="cuda")
    beta = torch.rand_like(g)

    # Actual state pages can have padding between rows. The null page is
    # poisoned so reading it for a fresh request cannot pass by accident.
    page_elements = value_heads * dim**2
    storage = torch.randn(8, page_elements + 32, device="cuda", dtype=state_dtype)
    pool = storage[:, :page_elements].view(8, value_heads, dim, dim)
    pool[0].fill_(float("nan"))
    initial = pool.clone()

    def device_indices(values, dtype):
        return torch.tensor(values, dtype=dtype, device="cuda")

    offsets = device_indices([0, tokens, tokens, tokens, tokens], torch.int32)
    reads = device_indices([-1, -1, -1, -1], index_dtype)
    writes = device_indices([3, -1, -1, -1], index_dtype)
    checkpoint_offsets = device_indices(
        [0, tokens // interval] + [tokens // interval] * 3, torch.int32
    )
    checkpoint_states = pool.new_empty((tokens // interval, value_heads, dim, dim))
    checkpoints = (
        GdnStateCheckpoints(interval, checkpoint_states, checkpoint_offsets)
        if write_checkpoints
        else None
    )

    def forward(initial_state, state_checkpoints):
        return gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=dim**-0.5,
            initial_state=initial_state,
            cu_seqlens=offsets,
            qk_l2norm=True,
            output_final_state=True,
            output_h=False,
            state_checkpoints=state_checkpoints,
            num_householder=1,
            decay_lower_bound=None,
        )

    paged = GdnPrefillStatePages(pool, reads, writes)
    forward(paged, checkpoints)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexed = forward(paged, checkpoints)

    for lengths, read_pages, write_pages in (
        ((2048, 0, 0, 0), (-1, -1, -1, -1), (3, -1, -1, -1)),
        ((1590, 257, 200, 1), (2, 2, 6, -1), (3, 4, 6, -1)),
    ):
        offsets.copy_(
            device_indices(list(accumulate(lengths, initial=0)), offsets.dtype)
        )
        reads.copy_(device_indices(read_pages, reads.dtype))
        writes.copy_(device_indices(write_pages, writes.dtype))
        counts = [length // interval for length in lengths]
        checkpoint_offsets.copy_(
            device_indices(
                list(accumulate(counts, initial=0)), checkpoint_offsets.dtype
            )
        )

        dense = initial.new_zeros((len(lengths), value_heads, dim, dim)).float()
        for row, page in enumerate(read_pages):
            if page >= 0:
                dense[row].copy_(initial[page])
        reference_checkpoints = (
            GdnStateCheckpoints(
                interval,
                torch.empty_like(checkpoint_states, dtype=torch.float32),
                checkpoint_offsets,
            )
            if write_checkpoints
            else None
        )
        reference = forward(dense, reference_checkpoints)
        expected_pool = initial.clone()
        for row, page in enumerate(write_pages):
            if page >= 0:
                expected_pool[page].copy_(reference.final_state[row])

        pool.copy_(initial)
        graph.replay()

        assert indexed.final_state.data_ptr() == pool.data_ptr()
        torch.testing.assert_close(indexed.out, reference.out, rtol=0, atol=0)
        torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0, equal_nan=True)
        if write_checkpoints:
            torch.testing.assert_close(
                checkpoint_states[: sum(counts)],
                reference_checkpoints.states[: sum(counts)].to(state_dtype),
                rtol=0,
                atol=0,
            )
