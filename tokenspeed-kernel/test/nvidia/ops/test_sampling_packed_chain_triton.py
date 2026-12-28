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

import pytest
import torch
from utils import assert_no_triton_compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("route", ["no_filter", "top_k_top_p", "greedy"])
@pytest.mark.parametrize("vocab", [512, 151936])
@pytest.mark.parametrize("missing_q", [False, True])
def test_packed_native_row_decisions_and_graph_replay(route, vocab, missing_q):
    from tokenspeed_kernel.ops.sampling.triton import packed_rejection, packed_topk_topp
    from tokenspeed_kernel.ops.sampling.triton.packed_chain import (
        _packed_chain_from_row_decisions,
        packed_chain_from_row_decisions,
    )
    from tokenspeed_kernel.ops.sampling.triton.rejection import (
        _rejection_no_filter_stage1_kernel,
        _rejection_no_filter_stage2_kernel,
        verify_rows_no_filter_from_pools,
        verify_rows_no_filter_scratch_shape,
    )
    from tokenspeed_kernel.ops.sampling.triton.topk_topp import (
        _top_k_top_p_candidates_stage1_kernel,
        _top_k_top_p_gumbel_stage2_kernel,
        verify_rows_top_k_top_p_from_pools,
    )

    device = "cuda"
    torch.manual_seed(44)
    bs, width, support = 4, 8, 8
    capacity = 14
    slots = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=device)
    temperature = (
        torch.zeros(bs, device=device)
        if route == "greedy"
        else torch.ones(bs, device=device)
    )
    top_k = torch.full(
        (bs,), 1 if route == "greedy" else 20, dtype=torch.int32, device=device
    )
    top_p = torch.full((bs,), 1.0 if route != "top_k_top_p" else 0.95, device=device)
    seeds = torch.arange(bs, dtype=torch.int64, device=device) + 37
    offsets = torch.arange(bs, dtype=torch.int64, device=device) + 19
    q = torch.softmax(torch.randn(bs, width - 1, support, device=device), -1)
    ids = torch.arange(support, device=device, dtype=torch.int32)[
        None, None, :
    ] + support * torch.arange(bs * (width - 1), device=device, dtype=torch.int32).view(
        bs, width - 1, 1
    )
    pos = torch.zeros(bs, width, dtype=torch.int32, device=device)
    slot = torch.arange(width, dtype=torch.int32, device=device).repeat(bs, 1) - 1
    if route == "greedy":
        slot.fill_(-1)
    candidates = torch.zeros(bs, width, dtype=torch.int32, device=device)
    candidates[:, 1:] = ids[slots.long(), :, 0]
    if missing_q:
        # Poison unused support with a point mass at token 0: slot=-1 must
        # ignore it, including at shortened bonus boundaries and idle rows.
        slot.fill_(-1)
        q.zero_()
        q[:, :, 0] = 1
        ids.zero_()
    native = torch.randn(bs * width, vocab, device=device, dtype=torch.bfloat16)
    for r in range(bs):
        for j in range(width - 1):
            native[r * width + j, candidates[r, j + 1].long()] = (
                12 if j % 2 == 0 else -12
            )

    packed = torch.empty(capacity, vocab, device=device, dtype=native.dtype)
    indptr = torch.empty(bs + 1, dtype=torch.int64, device=device)
    owners = torch.empty(capacity, dtype=torch.int64, device=device)
    ref_slot = slot.clone()
    native_accept = torch.empty(bs * width, dtype=torch.int32, device=device)
    native_token = torch.empty_like(native_accept)
    packed_accept = torch.empty(capacity, dtype=torch.int32, device=device)
    packed_token = torch.empty_like(packed_accept)
    if route == "no_filter":
        score_shape, id_shape = verify_rows_no_filter_scratch_shape(bs * width, vocab)
        scores = torch.empty(score_shape, device=device, dtype=torch.float32)
        scratch_ids = torch.empty(id_shape, device=device, dtype=torch.int32)
        kernels = (
            _rejection_no_filter_stage1_kernel,
            _rejection_no_filter_stage2_kernel,
            packed_rejection._rejection_no_filter_stage1_kernel,
            packed_rejection._rejection_no_filter_stage2_kernel,
        )
    else:
        n = ((vocab + 1023) // 1024) * 128
        scores = torch.empty(bs * width, n, device=device, dtype=torch.float32)
        scratch_ids = torch.empty(bs * width, n, device=device, dtype=torch.int32)
        kernels = (
            _top_k_top_p_candidates_stage1_kernel,
            _top_k_top_p_gumbel_stage2_kernel,
            packed_topk_topp._top_k_top_p_candidates_stage1_kernel,
            packed_topk_topp._top_k_top_p_gumbel_stage2_kernel,
        )

    def verify(logits, table, accept, token, *, packed_layout):
        kwargs = dict(num_tokens_per_req=width)
        if packed_layout:
            kwargs.update(row_owners=owners, query_start_loc=indptr)
        if route == "no_filter":
            verify_rows = (
                packed_rejection.verify_rows_no_filter_from_pools
                if packed_layout
                else verify_rows_no_filter_from_pools
            )
            verify_rows(
                logits,
                slots,
                temperature,
                seeds,
                offsets,
                candidates,
                q,
                ids,
                table,
                pos,
                scores,
                scratch_ids,
                accept,
                token,
                **kwargs,
            )
        else:
            verify_rows = (
                packed_topk_topp.verify_rows_top_k_top_p_from_pools
                if packed_layout
                else verify_rows_top_k_top_p_from_pools
            )
            verify_rows(
                logits,
                slots,
                temperature,
                top_k,
                top_p,
                seeds,
                offsets,
                scratch_ids,
                scores,
                candidates,
                q,
                ids,
                table,
                pos,
                accept,
                token,
                block_size=1024,
                top_k_pad=128,
                **kwargs,
            )

    predict = torch.empty(bs * width, device=device, dtype=torch.int32)
    indices = torch.empty_like(candidates)
    lengths = torch.empty(bs, device=device, dtype=torch.int32)

    def run():
        verify(packed, slot, packed_accept, packed_token, packed_layout=True)
        packed_chain_from_row_decisions(
            packed_token,
            packed_accept,
            candidates,
            indptr,
            predict,
            indices,
            lengths,
        )

    def prepare(counts):
        source = [r * width + j for r, n in enumerate(counts) for j in range(n)]
        indptr.copy_(
            torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device=device)
        )
        owners.copy_(
            torch.searchsorted(
                indptr[1:], torch.arange(capacity, device=device), right=True
            ).clamp_max(bs - 1)
        )
        packed.zero_()
        packed[: len(source)].copy_(native[source])
        ref_slot.copy_(slot)
        for r, n in enumerate(counts):
            if 0 < n < width:
                ref_slot[slots[r].long(), n] = -1
        verify(native, ref_slot, native_accept, native_token, packed_layout=False)
        return source

    def check(counts, source):
        n = len(source)
        torch.testing.assert_close(
            packed_token[:n], native_token[source], atol=0, rtol=0
        )
        expected_accept = native_accept[source].clone()
        cursor = 0
        for count in counts:
            if count:
                expected_accept[cursor + count - 1] = 0
                cursor += count
        torch.testing.assert_close(packed_accept[:n], expected_accept, atol=0, rtol=0)
        cursor = 0
        for r, count in enumerate(counts):
            expected = []
            for j in range(count):
                accept = bool(expected_accept[cursor + j])
                expected.append(
                    int(candidates[r, j + 1])
                    if accept
                    else int(native_token[source[cursor + j]])
                )
                if not accept:
                    break
            assert int(lengths[r]) == len(expected)
            assert predict.view(bs, width)[r, : len(expected)].tolist() == expected
            assert indices[r].tolist() == list(
                range(r * width, r * width + len(expected))
            ) + [-1] * (width - len(expected))
            cursor += count

    counts = [1, 4, 7, 0]
    source = prepare(counts)
    run()
    check(counts, source)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with assert_no_triton_compile(
        *kernels, _packed_chain_from_row_decisions
    ), torch.cuda.graph(graph):
        run()
    graph.replay()
    check(counts, source)
    counts = [7, 0, 4, 1]
    source = prepare(counts)
    with assert_no_triton_compile(*kernels, _packed_chain_from_row_decisions):
        run()
    graph.replay()
    check(counts, source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_row_chain_writer_uses_truncated_boundary_as_bonus():
    from tokenspeed_kernel.ops.sampling.triton.packed_chain import (
        packed_chain_from_row_decisions,
    )

    device = "cuda"
    candidates = torch.tensor([[0, 2, 3, 4]], device=device, dtype=torch.int32)
    row_token = torch.tensor([8, 7], device=device, dtype=torch.int32)
    row_accept = torch.ones(2, device=device, dtype=torch.int32)
    indptr = torch.tensor([0, 2], device=device, dtype=torch.int64)
    predicts = torch.empty(4, device=device, dtype=torch.int32)
    indices = torch.empty_like(candidates)
    lengths = torch.empty(1, device=device, dtype=torch.int32)
    packed_chain_from_row_decisions(
        row_token, row_accept, candidates, indptr, predicts, indices, lengths
    )
    assert predicts.tolist() == [2, 7, 0, 0]
    assert lengths.tolist() == [2]
    assert indices.tolist() == [[0, 1, -1, -1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_proposal_row_maxima_far_slot_and_batch_changes():
    from tokenspeed_kernel.ops.sampling.packed_verify import proposal_row_maxima
    from tokenspeed_kernel.ops.sampling.triton.packed_chain import _proposal_row_maxima

    vocab = 131072
    # Last slot starts at element 2**31. No need to touch intermediate slots.
    q = torch.empty((8193, 2, vocab), device="cuda", dtype=torch.float32)
    q[0, 0].fill_(0.125)
    q[-1, 0].fill_(0.25)
    first = torch.tensor([8192], device="cuda", dtype=torch.int64)
    both = torch.tensor([0, 8192], device="cuda", dtype=torch.int64)
    assert proposal_row_maxima(q, first).tolist() == [[0.25]]
    tokens = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    maxima, selected = proposal_row_maxima(q, both, tokens)
    assert maxima.tolist() == selected.tolist() == [[0.125], [0.25]]
    with assert_no_triton_compile(_proposal_row_maxima):
        assert proposal_row_maxima(q, both).tolist() == [[0.125], [0.25]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_proposal_statistics_selected_tokens_without_recompile():
    from tokenspeed_kernel.ops.sampling.packed_verify import proposal_row_maxima
    from tokenspeed_kernel.ops.sampling.triton.packed_chain import _proposal_row_maxima

    q = torch.rand((4, 5, 8193), device="cuda")
    slots = torch.tensor([3, 1], device="cuda")
    tokens = torch.tensor(
        [[0, 8192, 7, 8], [100, 200, 300, 400]], device="cuda", dtype=torch.int32
    )
    maxima, selected = proposal_row_maxima(q, slots, tokens)
    torch.testing.assert_close(maxima, q[slots, :-1].amax(-1))
    torch.testing.assert_close(
        selected,
        q[slots[:, None], torch.arange(4, device="cuda")[None, :], tokens.long()],
    )
    # Changing batch/slot count does not specialize a new kernel.
    with assert_no_triton_compile(_proposal_row_maxima):
        proposal_row_maxima(q, slots[:1], tokens[:1])


@pytest.mark.parametrize("route", ["no_filter", "top_k_top_p"])
def test_native_and_packed_row_wrapper_arguments(route):
    from inspect import signature

    from tokenspeed_kernel.ops.sampling.triton import (
        packed_rejection,
        packed_topk_topp,
        rejection,
        topk_topp,
    )

    native, packed = (
        (
            rejection.verify_rows_no_filter_from_pools,
            packed_rejection.verify_rows_no_filter_from_pools,
        )
        if route == "no_filter"
        else (
            topk_topp.verify_rows_top_k_top_p_from_pools,
            packed_topk_topp.verify_rows_top_k_top_p_from_pools,
        )
    )
    # Bind the complete native call, then add CSR arguments only for packed.
    native_signature = signature(native)
    arguments = {
        name: None
        for name, parameter in native_signature.parameters.items()
        if parameter.default is parameter.empty
    }
    native_signature.bind(**arguments)
    owners, starts = object(), object()
    bound = signature(packed).bind(
        **arguments, row_owners=owners, query_start_loc=starts
    )
    assert bound.arguments["row_owners"] is owners
    assert bound.arguments["query_start_loc"] is starts
