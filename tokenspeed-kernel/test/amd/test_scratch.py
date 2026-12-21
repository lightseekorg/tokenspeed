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

"""Cached AMD kernel buffers are allocated in the registered scratch region."""

from contextlib import contextmanager

import pytest
import torch
from utils import is_amd

if not is_amd():
    pytest.skip("AMD GPU is required", allow_module_level=True)

from tokenspeed_kernel_amd import _scratch  # noqa: E402


@pytest.mark.parametrize(
    "helper", [_scratch.warmed_stream_scratch, _scratch.device_constant]
)
def test_cached_buffer_is_allocated_once_in_the_region(helper, monkeypatch):
    inside = False
    allocated_inside = []

    @contextmanager
    def region():
        nonlocal inside
        inside = True
        yield
        inside = False

    monkeypatch.setattr(_scratch, "_buffers", {})
    monkeypatch.setattr(_scratch, "_REGION", region)
    device = torch.device("cuda", torch.cuda.current_device())

    def allocate():
        allocated_inside.append(inside)
        return torch.zeros(4, device=device)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        warm = helper(("warm",), device, allocate)
        assert helper(("warm",), device, allocate) is warm
    assert allocated_inside == [True]

    # A capture reuses the warm buffer. A cold one comes from the graph's own
    # pool, outside the region, and is not kept for eager launches.
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        assert helper(("warm",), device, allocate) is warm
        helper(("cold",), device, allocate)
    assert allocated_inside == [True, False]
    with torch.cuda.stream(stream):
        helper(("cold",), device, allocate)
    assert allocated_inside == [True, False, True]
