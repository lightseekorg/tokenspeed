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

"""Softmax top-k graph replay, batch-size specialization and 64-bit offsets."""

import pytest
import torch
from ops.moe.test_softmax_topk import (
    _assert_valid_topk,
    _softmax_topk,
    needs_fused_softmax_topk,
)
from tokenspeed_kernel.ops.moe._triton.softmax_topk import _softmax_topk_kernel
from utils import assert_no_triton_compile


@needs_fused_softmax_topk
@pytest.mark.parametrize("tokens,experts,topk", [(1, 256, 8), (8, 512, 10)])
def test_softmax_topk_graph_refreshes_logits(tokens, experts, topk) -> None:
    logits = torch.randn(tokens, experts, dtype=torch.bfloat16, device="cuda")

    def route():
        return _softmax_topk(
            logits,
            topk,
            topk_indices_dtype=torch.int64,
            renormalize=True,
            routed_scaling_factor=1.0,
            solution=None,
        )

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = route()
    for _ in range(2):
        logits.normal_()
        graph.replay()
        torch.cuda.synchronize()
        _assert_valid_topk(logits, weights, ids, topk, True, 1.0)


@needs_fused_softmax_topk
def test_changing_batch_size_reuses_compilation() -> None:
    storage = torch.randn(513, 512, dtype=torch.bfloat16, device="cuda")

    def route(rows):
        return _softmax_topk(
            storage[:rows],
            10,
            topk_indices_dtype=torch.int64,
            renormalize=True,
            routed_scaling_factor=1.0,
            solution="triton",
        )

    route(1)
    with assert_no_triton_compile(_softmax_topk_kernel):
        for rows in (3, 16, 33, 128, 257, 513):
            weights, ids = route(rows)
            _assert_valid_topk(storage[:rows], weights, ids, 10, True, 1.0)


@needs_fused_softmax_topk
def test_row_offsets_exceed_int32() -> None:
    stride = (1 << 30) + 16
    storage = torch.empty(2 * stride + 32, dtype=torch.bfloat16, device="cuda")
    logits = storage.as_strided((3, 32), (stride, 1))
    logits.copy_(torch.randn(3, 32, dtype=logits.dtype, device=logits.device))
    weights, ids = _softmax_topk(
        logits,
        3,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=1.0,
        solution="triton",
    )
    _assert_valid_topk(logits, weights, ids, 3, True, 1.0)
