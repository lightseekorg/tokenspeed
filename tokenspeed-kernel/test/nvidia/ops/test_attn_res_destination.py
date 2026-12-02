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

"""Attention-residual producers honor caller-owned output storage."""

import pytest
import torch
from tokenspeed_kernel.ops.residual import attn_res_fwd
from tokenspeed_kernel.ops.residual.torch import torch_attn_res_fwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [0, 1, 32, 96])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("backend", ["selected", "torch"])
@torch.no_grad()
def test_attn_res_destination(rows, normalized, backend):
    torch.manual_seed(71)
    inputs = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
    blocks = torch.randn(2, rows, 7168, device="cuda", dtype=torch.bfloat16)
    weights = [
        torch.randn(7168, device="cuda", dtype=torch.bfloat16) * 0.01 for _ in range(3)
    ]
    op = attn_res_fwd if backend == "selected" else torch_attn_res_fwd
    kwargs = dict(
        layer_residual=inputs,
        block_residual=blocks,
        res_weight=weights[0],
        rms_weight=weights[1],
        eps=1e-6,
        out_norm_weight=weights[2] if normalized else None,
    )
    expected = op(**kwargs)
    storage = torch.empty(rows + 32, 7168, device="cuda", dtype=torch.bfloat16)
    destination = storage[32:]
    actual = op(**kwargs, out=destination)
    assert actual.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op(**kwargs, out=destination)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
