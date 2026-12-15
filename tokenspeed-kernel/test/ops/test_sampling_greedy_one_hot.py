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

"""Greedy rows become one-hot at their canonical argmax; other rows stay."""

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.sampling import greedy_one_hot
from tokenspeed_kernel.ops.sampling.triton.greedy_one_hot import _greedy_one_hot

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

# Left in every row that is not greedy: the kernel must not touch them.
_SENTINEL = 7.0
_DISABLED = 1 << 30


def _special_rows(vocab: int, dtype: torch.dtype) -> tuple[torch.Tensor, list[int]]:
    """Logits whose greedy rows exercise ties, NaN and infinities.

    Returns:
        ``(logits, expected)``: CPU ``[6, vocab]`` logits and each row's
        expected one-hot column, ``-1`` for a row without a non-NaN logit.
    """
    generator = torch.Generator().manual_seed(vocab)
    logits = torch.randn(6, vocab, generator=generator)
    logits[0, vocab - 2] = 9.0
    # An exact tie between the first and the last vocabulary block.
    logits[1] = -1.0
    logits[1, [3, vocab - 1]] = 4.0
    # NaN at the largest position never wins, and -inf still competes.
    logits[2] = float("-inf")
    logits[2, [0, 5]] = float("nan")
    logits[3] = float("nan")
    logits[4] = float("-inf")
    logits[5, 1] = 9.0
    return logits.to(dtype), [vocab - 2, 3, 1, -1, 0, 1]


def _expected_rows(expected: list[int], greedy: list[bool], vocab: int) -> torch.Tensor:
    """One-hot rows at ``expected`` where ``greedy``, sentinel elsewhere."""
    rows = torch.full((len(expected), vocab), _SENTINEL)
    for row, (column, is_greedy) in enumerate(zip(expected, greedy)):
        if is_greedy:
            rows[row] = 0.0
            if column >= 0:
                rows[row, column] = 1.0
    return rows


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab", [37, 4099])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=requires_cuda)],
)
def test_greedy_rows_take_the_lowest_index_maximum(device, vocab, dtype):
    """Greedy rows match the canonical argmax contract on either leaf.

    The 4099-token vocabulary spans two kernel blocks, so the tie in row 1
    crosses blocks; row 5 is not greedy and keeps its sentinel values.
    """
    logits, expected = _special_rows(vocab, dtype)
    top_ks = torch.tensor([1, 1, 1, 1, 1, _DISABLED], dtype=torch.int32)
    out = torch.full((6, vocab), _SENTINEL, device=device)
    greedy_one_hot(logits.to(device), top_ks.to(device), out)
    reference = _expected_rows(expected, [k == 1 for k in top_ks.tolist()], vocab)
    assert torch.equal(out.cpu(), reference)


@requires_cuda
def test_row_counts_and_view_strides_reuse_one_kernel():
    """Row counts, padded strides and offset views need no recompilation.

    The warm call covers one aligned, contiguous shape; every later launch
    varies the row count, both row strides, and the views' start offsets
    (including starts that are not 16-byte aligned).
    """
    vocab = 1031
    generator = torch.Generator().manual_seed(11)
    logits_store = torch.randn(70, vocab + 9, generator=generator).cuda()
    out_store = torch.full((70, vocab + 5), _SENTINEL, device="cuda")
    top_ks_store = torch.randint(1, 3, (70,), dtype=torch.int32, generator=generator)
    top_ks_store = top_ks_store.cuda()
    greedy_one_hot(
        logits_store[:64, :vocab].contiguous(),
        top_ks_store[:64],
        out_store[:64, :vocab].contiguous(),
    )
    with assert_no_triton_compile(_greedy_one_hot):
        for rows, first, column in ((1, 0, 0), (3, 1, 1), (16, 2, 3), (64, 5, 2)):
            logits = logits_store[first : first + rows, column : column + vocab]
            out = out_store[first : first + rows, column : column + vocab]
            top_ks = top_ks_store[first : first + rows]
            expected = out.clone()
            values = logits.float().cpu()
            for row in range(rows):
                if int(top_ks[row]) == 1:
                    expected[row] = 0.0
                    expected[row, int(values[row].argmax())] = 1.0
            greedy_one_hot(logits, top_ks, out)
            assert torch.equal(out, expected)


@requires_cuda
@pytest.mark.parametrize("far", ["logits", "out"])
def test_far_rows_use_int64_offsets(far):
    """A row past 2**31 elements is read and written at its true address.

    Only the far end of the large tensor is touched, so its preceding rows
    need no initialization.
    """
    vocab = 7
    stride = (1 << 31) + 1024
    # The view spans stride + vocab elements; only its far row is touched.
    big = torch.empty(
        stride + vocab,
        device="cuda",
        dtype=torch.float16 if far == "logits" else None,
    )
    big = big.as_strided((2, vocab), (stride, 1))
    if far == "logits":
        logits, out = big, torch.full((2, vocab), _SENTINEL, device="cuda")
    else:
        logits = torch.empty(2, vocab, device="cuda")
        out = big
        out.fill_(_SENTINEL)
    logits.fill_(0.0)
    logits[1, 6] = 1.0
    greedy_one_hot(logits, torch.tensor([2, 1], dtype=torch.int32, device="cuda"), out)
    assert out[1].tolist() == [0.0] * 6 + [1.0]
    assert out[0].eq(_SENTINEL).all()


@requires_cuda
def test_graph_replay_reads_the_current_rows():
    """A captured launch follows later top-k and logits values."""
    vocab = 2053
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(8, vocab, generator=generator).cuda()
    top_ks = torch.tensor([1, 2, 1, _DISABLED] * 2, dtype=torch.int32).cuda()
    out = torch.full((8, vocab), _SENTINEL, device="cuda")
    greedy_one_hot(logits, top_ks, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        greedy_one_hot(logits, top_ks, out)
    logits.copy_(torch.randn(8, vocab, generator=generator))
    top_ks.copy_(torch.tensor([2, 1, 1, 1, _DISABLED, 1, 2, 1], dtype=torch.int32))
    out.fill_(_SENTINEL)
    graph.replay()
    expected = torch.full((8, vocab), _SENTINEL, device="cuda")
    greedy_one_hot(logits, top_ks, expected)
    assert torch.equal(out, expected)
    winners = logits.argmax(dim=-1)[top_ks == 1]
    assert torch.equal(out[top_ks == 1].argmax(dim=-1), winners)
    assert out[top_ks != 1].eq(_SENTINEL).all()
