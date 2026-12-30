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
"""BLAS GEMMs beside concurrent work leave it SMs, with unchanged results."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm import gemms_beside_concurrent_work
from tokenspeed_kernel.platform import current_platform

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"),
    pytest.mark.usefixtures("process_sm_carveout"),
]


@pytest.fixture
def process_sm_carveout():
    """Give each test the process-wide SM target back, even when it fails."""
    previous = torch._C._get_sm_carveout_experimental()
    yield
    torch._C._set_sm_carveout_experimental(previous)


@pytest.mark.parametrize("previous", [None, 3])
def test_the_scope_leaves_half_the_sms_and_restores_the_target(previous):
    torch._C._set_sm_carveout_experimental(previous)
    with gemms_beside_concurrent_work():
        assert (
            torch._C._get_sm_carveout_experimental() == current_platform().sm_count // 2
        )
    assert torch._C._get_sm_carveout_experimental() == previous


# Decode-sized BF16 projections, wide and narrow.
@pytest.mark.parametrize("rows", [256, 512, 1024])
@pytest.mark.parametrize("n,k", [(1536, 7168), (7168, 768)])
def test_gemms_in_the_scope_match_the_reference_eagerly_and_captured(rows, n, k):
    torch.manual_seed(rows + n)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    reference = (x.float() @ w.float().T).bfloat16()
    before = torch._C._get_sm_carveout_experimental()
    with gemms_beside_concurrent_work():
        eager = torch.mm(x, w.T)
    torch.testing.assert_close(eager, reference, atol=2e-2, rtol=1.6e-2)

    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), gemms_beside_concurrent_work():
        torch.mm(x, w.T, out=out)
        with torch.cuda.graph(graph, stream=stream):
            torch.mm(x, w.T, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    assert torch._C._get_sm_carveout_experimental() == before
