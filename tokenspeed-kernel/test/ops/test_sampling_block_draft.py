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

"""Independent block proposals preserve serial tokens and probability bits."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    draft_sample_and_record,
    draft_sample_workspace,
)
from tokenspeed_kernel.ops.sampling.triton import DRAFT_SAMPLE_OFFSET_SALT
from utils import assert_no_triton_compile


def _block_case(rows, vocab, steps, per_request, mapped, dtype):
    index = [torch.bfloat16, torch.float32].index(dtype)
    return pytest.param(
        rows,
        vocab,
        steps,
        per_request,
        mapped,
        dtype,
        id=f"dtype{index}-{mapped}-{per_request}-{rows}-{vocab}-{steps}",
    )


# Each shape runs twice with opposite per-request offsets, vocabulary map and
# logits dtype; across the shapes every pair of those settings appears, and
# both probability orders take every case.
@pytest.mark.parametrize("probability_order", ["canonical", "tiled"])
@pytest.mark.parametrize(
    "rows,vocab,steps,per_request,mapped,dtype",
    [
        _block_case(4, 163840, 7, True, True, torch.bfloat16),
        _block_case(4, 163840, 7, False, False, torch.float32),
        _block_case(8, 2051, 3, True, False, torch.float32),
        _block_case(8, 2051, 3, False, True, torch.bfloat16),
        _block_case(8, 2051, 7, True, True, torch.float32),
        _block_case(8, 2051, 7, False, False, torch.bfloat16),
        _block_case(1, 4096, 1, True, False, torch.bfloat16),
        _block_case(1, 4096, 1, False, True, torch.float32),
        _block_case(32, 32768, 7, True, True, torch.bfloat16),
        _block_case(32, 32768, 7, False, False, torch.float32),
        _block_case(129, 24576, 2, True, False, torch.float32),
        _block_case(129, 24576, 2, False, True, torch.bfloat16),
    ],
)
def test_block_matches_serial(
    device, probability_order, rows, vocab, steps, per_request, mapped, dtype
):
    torch.manual_seed(451)
    width, pool = steps + 2, rows + 3
    logits = torch.randn(steps, rows, vocab * 2, device=device, dtype=dtype)[..., ::2]
    bias = torch.randn_like(logits) * 0.1
    logits[:, 0, 3:5] = 50
    bias[:, 0].zero_()
    if rows > 4:
        logits[0, 1] = torch.nan
        logits[1, 2] = -torch.inf
        logits[-1, 3, 2] = torch.inf
    slots = torch.arange(1, rows + 1, device=device, dtype=torch.int64)
    writes = slots.clone()
    if rows > 1:
        slots[-1] = 0
        writes[-1] = pool - 1
    temperature = torch.linspace(0.3, 1.4, pool, device=device)
    top_k = torch.full((pool,), -1, device=device, dtype=torch.int32)
    top_k[1::3] = 1
    seeds = torch.arange(pool, device=device, dtype=torch.int64) * 7919
    positions = torch.arange(pool, device=device, dtype=torch.int32) * 1023
    rounds = (
        positions[slots].long() * width + DRAFT_SAMPLE_OFFSET_SALT
        if per_request
        else None
    )
    inverse = None
    if mapped:
        inverse = torch.full((vocab + 17,), -1, device=device, dtype=torch.int32)
        inverse[7 : 7 + vocab] = torch.arange(
            vocab - 1, -1, -1, device=device, dtype=torch.int32
        )
    record_vocab = vocab if inverse is None else len(inverse)
    q = [torch.full((pool, width, record_vocab), -7.0, device=device) for _ in range(2)]
    backing = [
        torch.full((rows, steps * 2 + 2), -1, device=device, dtype=torch.int64)
        for _ in range(2)
    ]
    out = [t[:, 1 : 2 * steps + 1 : 2] for t in backing]
    work = [
        draft_sample_workspace(
            rows * steps,
            vocab,
            device,
            probability_order=probability_order,
            pool_rows=pool,
        )
        for _ in range(2)
    ]

    # DSpark slices one step from [batch, steps, vocab], with a separate
    # [batch, vocab] bias. Compare with the strided block bit for bit.
    serial = logits
    if probability_order == "tiled":
        serial = logits.transpose(0, 1).contiguous().transpose(0, 1)

    def run(which, count):
        common = dict(offset_scale=width, sentinel=3.0, inverse_vocab_map=inverse)
        if which == 0:
            for s in range(steps):
                draft_sample_and_record(
                    serial[s, :count],
                    slots[:count],
                    writes[:count],
                    temperature,
                    top_k,
                    seeds,
                    positions,
                    None if rounds is None else rounds[:count],
                    q[which],
                    work[which],
                    step=s + 1,
                    bias=bias[s, :count],
                    out=out[which][:count, s],
                    **common,
                )
        else:
            draft_sample_and_record(
                logits[:, :count],
                slots[:count],
                writes[:count],
                temperature,
                top_k,
                seeds,
                positions,
                None if rounds is None else rounds[:count],
                q[which],
                work[which],
                step=1,
                bias=bias[:, :count],
                out=out[which][:count],
                **common,
            )

    def check():
        assert torch.equal(backing[0], backing[1])
        assert torch.equal(q[0].view(torch.int32), q[1].view(torch.int32))

    for i in (0, 1):
        run(i, rows)
    check()
    graphs = []
    for i in (0, 1):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(i, rows)
        graphs.append(graph)
    for _ in range(2):
        seeds.add_(17)
        positions.add_(31)
        if rounds is not None:
            rounds.add_(13)
        for graph in graphs:
            graph.replay()
        check()
    if probability_order == "canonical":
        from tokenspeed_kernel.ops.sampling.triton.canonical_draft import (
            _finish_tokens,
            _prepare,
            _record_q,
        )

        kernels = (_prepare, _record_q, _finish_tokens)
    else:
        from tokenspeed_kernel.ops.sampling.triton.draft import (
            _draft_sample_partials,
            _draft_sample_record,
            _draft_sample_reduce,
        )

        kernels = (_draft_sample_partials, _draft_sample_reduce, _draft_sample_record)
    with assert_no_triton_compile(*kernels):
        for count in (1, min(2, rows), min(3, rows), rows):
            run(0, count)
            run(1, count)
            check()


@pytest.mark.parametrize("probability_order", ["canonical", "tiled"])
def test_block_bias_rejects_broadcasting(probability_order):
    rows, steps, vocab = 2, 3, 16
    logits = torch.zeros(steps, rows, vocab)
    slots = torch.arange(rows, dtype=torch.int32)
    workspace = draft_sample_workspace(
        rows * steps, vocab, "cpu", probability_order=probability_order, pool_rows=rows
    )
    with pytest.raises(ValueError, match="same shape"):
        draft_sample_and_record(
            logits,
            slots,
            slots,
            torch.ones(rows),
            torch.ones(rows, dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int64),
            torch.zeros(rows, dtype=torch.int32),
            None,
            torch.empty(rows, steps, vocab),
            workspace,
            step=0,
            offset_scale=steps,
            sentinel=3.0,
            inverse_vocab_map=None,
            bias=torch.zeros(rows, vocab),
            out=torch.empty(rows, steps, dtype=torch.int64),
        )
