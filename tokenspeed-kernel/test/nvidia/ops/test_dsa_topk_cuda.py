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
from tokenspeed_kernel.ops.attention.dsa.cuda import (
    has_ragged_decode_topk,
    ragged_decode_topk,
)
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import has_gvr_topk
from tokenspeed_kernel.ops.attention.dsa.paged_topk import (
    DETERMINISTIC_DECODE_DTYPES,
    decode_topk_from_logits,
)
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_hopper_plus,
    reason="CUDA persistent top-k requires NVIDIA SM90+",
)


@pytest.mark.parametrize("cols", [4096, 65536])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("q_len_per_req", [1, 4])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
def test_ragged_decode_topk_preserves_causal_prefixes_and_strides(
    cols, topk, q_len_per_req, length_dtype
):
    if not has_ragged_decode_topk():
        pytest.skip("CUDA persistent top-k is unavailable")
    torch.manual_seed(437)
    requests = 4
    rows = requests * q_len_per_req
    lengths = torch.empty((requests, 2), device="cuda", dtype=length_dtype)[:, :1]
    lengths[:, 0] = torch.tensor([0, 1, topk - 1, cols], device="cuda")
    effective_lengths = (
        lengths[:, 0].repeat_interleave(q_len_per_req)
        - (q_len_per_req - 1)
        + torch.arange(q_len_per_req, device="cuda").repeat(requests)
    ).clamp_min(0)
    columns = torch.arange(cols, device="cuda")
    valid = columns[None, :] < effective_lengths[:, None]
    logits = torch.empty((rows, cols * 2), device="cuda")[:, ::2]
    logits.copy_(
        torch.where(valid, torch.randn(rows, cols, device="cuda"), float("nan"))
    )
    output = torch.full((rows, topk), -77, dtype=torch.int32, device="cuda")

    ragged_decode_topk(
        logits,
        output,
        topk,
        lengths=lengths,
        max_seq_len=cols,
        q_len_per_req=q_len_per_req,
        enable_pdl=False,
    )

    live = output >= 0
    torch.testing.assert_close(
        live.sum(dim=1), effective_lengths.clamp_max(topk).long()
    )
    assert torch.all((output < effective_lengths[:, None]) | ~live)
    assert torch.all(live | (output == -1))
    ordered = output.sort(dim=1).values
    assert not torch.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0))
    selected_scores = logits.gather(1, output.clamp_min(0).long()).masked_fill(
        ~live, -float("inf")
    )
    reference = torch.topk(logits.masked_fill(~valid, -float("inf")), topk).values
    torch.testing.assert_close(
        selected_scores.sort(dim=1).values,
        reference.sort(dim=1).values,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("slot_order", ["selection", "sorted"])
@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("initial,local", [(0, 0), (2, 3)])
def test_paged_decode_topk_maps_exact_slots_over_padded_rows(
    dtype, batch_invariant, initial, local, slot_order
):
    if (
        batch_invariant or slot_order == "sorted"
    ) and dtype not in DETERMINISTIC_DECODE_DTYPES:
        pytest.skip("requires deterministic decode top-k")
    if not batch_invariant and not (
        has_gvr_topk()
        or (dtype == torch.float32 and has_ragged_decode_topk())
        or dtype in DETERMINISTIC_DECODE_DTYPES
    ):
        pytest.skip("no decode top-k selector available")
    width, page_size, pages, k = 4, 64, 11, 512
    lengths = [0, 2, 512, 700]
    rows = len(lengths) * width
    table = (
        torch.arange(len(lengths) * pages, dtype=torch.int32).view(-1, pages).flip(1)
    )
    # Poison both the invisible suffix and the allocation padding. The long
    # rows have exactly k winners only after the mandatory windows are marked.
    scores = torch.full((rows, 768), float("inf"), dtype=dtype)
    expected = torch.full((rows, k), -1, dtype=torch.int32)
    counts = []
    for row in range(rows):
        req, offset = divmod(row, width)
        end = max(0, lengths[req] - width + 1 + offset)
        scores[row, :end] = 0
        if end <= k:
            columns = list(range(end))
        else:
            mid = range(64, 64 + k - initial - local)
            scores[row, mid.start : mid.stop] = 1
            columns = [*range(initial), *mid, *range(end - local, end)]
        counts.append(len(columns))
        cols = torch.tensor(columns, dtype=torch.int32)
        expected[row, : len(cols)] = (
            table[req, cols // page_size] * page_size + cols % page_size
        )

    storage = torch.full((rows, k + 8), -99, dtype=torch.int32, device="cuda")
    out = storage[:, :k]
    lens_out = torch.empty(rows, dtype=torch.int32, device="cuda")
    slots, lens = decode_topk_from_logits(
        scores.cuda(),
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        table.cuda(),
        page_size=page_size,
        topk=k,
        q_len_per_req=width,
        max_seq_len=pages * page_size,
        out=out,
        lens_out=lens_out,
        initial_tokens=initial,
        local_tokens=local,
        slot_order=slot_order,
        batch_invariant=batch_invariant,
    )
    assert slots is out and lens is lens_out
    assert lens.tolist() == counts
    assert (storage[:, k:] == -99).all()
    if slot_order == "sorted" or (
        batch_invariant and dtype == torch.float32 and has_gvr_topk()
    ):
        torch.testing.assert_close(slots.cpu(), expected)
    else:
        torch.testing.assert_close(slots.cpu().sort(1).values, expected.sort(1).values)
