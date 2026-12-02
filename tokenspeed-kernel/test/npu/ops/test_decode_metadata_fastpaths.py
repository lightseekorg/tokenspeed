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

"""Decode metadata on Ascend must follow current request state during graph replay."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import (
    broadcast_block_lengths,
    expand_k_row_lengths,
    expand_k_row_requests,
    gather_last_accepted_rows,
)


@pytest.fixture
def npu():
    if not pytest.importorskip("torch_npu").npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64]
)
def test_gather_strided_verify_rows(npu, dtype):
    wide = torch.arange(10 * 20, device=npu).reshape(10, 20).to(dtype)
    out = torch.full((3, 17), -1, device=npu, dtype=dtype)
    accepted = torch.tensor([-1, 3, 20], device=npu, dtype=torch.int64)
    result = gather_last_accepted_rows(
        wide[:, 1:17], accepted, rows_per_request=4, out=out[:, :16]
    )
    torch.testing.assert_close(
        result.cpu(), wide.cpu()[[0, 6, 9], 1:17], atol=0, rtol=0
    )
    assert out[:, -1].tolist() == [-1] * 3


def test_gather_clamps_logical_verify_rows_above_int32(npu):
    rows = torch.arange(4, dtype=torch.int32, device=npu).view(4, 1)
    accepted = torch.ones(3, dtype=torch.int32, device=npu)
    result = gather_last_accepted_rows(rows, accepted, rows_per_request=1 << 30)
    assert result.tolist() == [[0], [3], [3]]


@pytest.mark.parametrize("causal", [False, True])
def test_metadata_replay(causal, npu):
    lengths = torch.tensor([15, 27], dtype=torch.int64, device=npu)
    rows = torch.empty(2, dtype=torch.int32, device=npu)
    blocked = torch.empty((2, 3), dtype=torch.int32, device=npu)
    context = torch.empty(8, dtype=torch.int64, device=npu)
    causal_rows = torch.empty(8, dtype=torch.int32, device=npu) if causal else None
    requests = torch.empty(7, dtype=torch.int32, device=npu)
    ends = torch.empty_like(requests)
    hidden = torch.arange(8 * 3, device=npu).reshape(8, 3)
    gathered = torch.empty((2, 3), device=npu, dtype=hidden.dtype)

    def prepare():
        broadcast_block_lengths(
            lengths, 3, 20, causal=causal, rows_out=rows, entries_out=blocked
        )
        expand_k_row_lengths(
            lengths,
            lengths if causal else None,
            k=4,
            context_out=context,
            causal_out=causal_rows,
        )
        expand_k_row_requests(lengths, k=4, requests_out=requests, ends_out=ends)
        gather_last_accepted_rows(hidden, lengths, rows_per_request=4, out=gathered)

    prepare()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        prepare()
    lengths.copy_(torch.tensor([1, 5], dtype=torch.int64, device=npu))
    graph.replay()
    assert rows.tolist() == [3, 5]
    assert blocked.tolist() == (
        [[1, 2, 3], [3, 4, 5]] if causal else [[3] * 3, [5] * 3]
    )
    assert context.tolist() == [1] * 4 + [5] * 4
    if causal:
        assert causal_rows.tolist() == [0, 0, 0, 1, 2, 3, 4, 5]
    assert requests.tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert ends.tolist() == [-2, -1, 0, 1, 2, 3, 4]
    assert gathered.tolist() == [[0, 1, 2], [21, 22, 23]]
