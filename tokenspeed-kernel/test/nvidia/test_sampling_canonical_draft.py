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

"""Exact draft tokens/q against the unfused numerical recipe, eager and graph."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    argmax,
    draft_sample_and_record,
    draft_sample_workspace,
)
from tokenspeed_kernel.ops.sampling.flashinfer import softmax
from tokenspeed_kernel.ops.sampling.triton import (
    DRAFT_SAMPLE_OFFSET_SALT,
    gumbel_sample_from_pools,
    gumbel_scratch_shape,
)


def _reference(
    logits,
    slots,
    writes,
    temperatures,
    top_k,
    seeds,
    positions,
    rounds,
    q,
    scratch,
    *,
    step,
    width,
    inverse_map,
    bias,
    out
):
    if bias is not None:
        logits = logits + bias.to(logits.dtype)
    logits = logits.contiguous()
    greedy = (top_k[slots] == 1)[:, None]
    probs = softmax(logits, temperature=temperatures[slots, None])
    invalid = ~torch.isfinite(probs).all(1, keepdim=True)
    canonical = argmax(logits).long().clamp_min_(0)[:, None]
    row_max = logits.gather(1, canonical).squeeze(1).to(torch.float32).contiguous()
    probs.masked_fill_(greedy, 0)
    probs.scatter_add_(1, canonical, greedy.float())
    probs.masked_fill_(invalid, 3.0)
    offsets, local_ids, local_scores, sampled = scratch
    if rounds is None:
        torch.add(
            positions.long() * width, DRAFT_SAMPLE_OFFSET_SALT + step, out=offsets
        )
    else:
        offsets.index_copy_(0, writes, rounds + step)
    gumbel_sample_from_pools(
        logits,
        slots.int(),
        temperatures,
        seeds,
        offsets,
        local_ids,
        local_scores,
        sampled,
        row_max=row_max,
    )
    sampled.clamp_(0, logits.shape[1] - 1)
    out.copy_(torch.where(greedy[:, 0], canonical[:, 0].int(), sampled))
    if inverse_map is not None:
        # Fixed-shape indexing keeps the independent assembly capture-safe.
        full = probs[:, inverse_map.clamp_min(0).long()]
        probs = torch.where(inverse_map[None, :] >= 0, full, 0.0)
    q[:, step].index_copy_(0, writes, probs)


@pytest.mark.parametrize("rows,vocab", [(1, 257), (3, 2051), (8, 32768), (16, 163840)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("per_request", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_canonical_draft_is_byte_exact(
    device, rows, vocab, dtype, per_request, mapped, mixed
):
    if device != "cuda" or torch.version.hip is not None:
        pytest.skip("compares the NVIDIA softmax recipe")
    width, pool = 8, rows + 3
    torch.manual_seed(419)
    logits = torch.randn((rows, vocab * 2), dtype=dtype, device=device)[:, ::2]
    bias = torch.randn_like(logits) * 0.1
    logits[0, 3] = logits[0, 4] = 50
    bias[0].zero_()
    if rows >= 8:
        logits[1].fill_(torch.nan)
        logits[2].fill_(-torch.inf)
        logits[3, 2] = torch.inf
    slots = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
    writes = slots.clone()
    if rows > 1:
        slots[-1] = 0
        writes[-1] = pool - 1
    temperatures = torch.linspace(0.3, 1.4, pool, device=device)
    top_k = torch.full((pool,), -1, dtype=torch.int32, device=device)
    if mixed:
        top_k[1::3] = 1
    seeds = torch.arange(pool, dtype=torch.int64, device=device) * 7919
    positions = torch.arange(pool, dtype=torch.int32, device=device) * 1023
    rounds = (
        positions[slots].long() * width + DRAFT_SAMPLE_OFFSET_SALT
        if per_request
        else None
    )
    inverse = None
    if mapped:
        inverse = torch.full((vocab + 17,), -1, dtype=torch.int32, device=device)
        inverse[7 : 7 + vocab] = torch.arange(
            vocab - 1, -1, -1, device=device, dtype=torch.int32
        )
    record_vocab = vocab if inverse is None else len(inverse)
    q = [torch.full((pool, width, record_vocab), 3.0, device=device) for _ in range(2)]
    out = [
        torch.full((rows, width), -1, dtype=torch.int64, device=device)
        for _ in range(2)
    ]
    shape = gumbel_scratch_shape(rows, vocab)
    scratch = (
        torch.zeros(pool, dtype=torch.int64, device=device),
        torch.empty(shape, dtype=torch.int32, device=device),
        torch.empty(shape, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
    )
    workspace = draft_sample_workspace(
        rows, vocab, device, probability_order="canonical", pool_rows=pool
    )

    def run(which):
        for step in range(width - 1):
            if which == 0:
                _reference(
                    logits,
                    slots,
                    writes,
                    temperatures,
                    top_k,
                    seeds,
                    positions,
                    rounds,
                    q[0],
                    scratch,
                    step=step,
                    width=width,
                    inverse_map=inverse,
                    bias=bias,
                    out=out[0][:, step],
                )
            else:
                draft_sample_and_record(
                    logits,
                    slots,
                    writes,
                    temperatures,
                    top_k,
                    seeds,
                    positions,
                    rounds,
                    q[1],
                    workspace,
                    step=step,
                    offset_scale=width,
                    sentinel=3.0,
                    inverse_vocab_map=inverse,
                    bias=bias,
                    out=out[1][:, step],
                )

    def check():
        assert torch.equal(out[0], out[1])
        assert torch.equal(q[0].view(torch.int32), q[1].view(torch.int32))
        assert torch.equal(scratch[0], workspace.canonical.offsets)
        if rows >= 8:
            # Fully masked sampled rows must record the invalid sentinel.
            mapped_cols = slice(None) if inverse is None else (inverse >= 0)
            assert (q[1][writes[2], :, mapped_cols] == 3.0).all()
            if not mixed:
                assert (q[1][writes[3], :, mapped_cols] == 3.0).all()

    run(0)
    run(1)
    check()
    graphs = []
    for which in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(which)
        graphs.append(graph)
    for _ in range(2):
        for graph in graphs:
            graph.replay()
        check()

    # A request keeps its complete q and token stream when its co-batch leaves.
    # Reuse the maximum-batch workspace, as an eager smaller batch does.
    for step in range(width - 1):
        draft_sample_and_record(
            logits[:1],
            slots[:1],
            writes[:1],
            temperatures,
            top_k,
            seeds,
            positions,
            None if rounds is None else rounds[:1],
            q[1],
            workspace,
            step=step,
            offset_scale=width,
            sentinel=3.0,
            inverse_vocab_map=inverse,
            bias=bias[:1],
            out=out[1][:1, step],
        )
    check()
