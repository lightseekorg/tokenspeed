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

"""Captured work replays only while its device flag holds."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.utils.graph_conditional import replay_if  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def test_eager_call_always_runs_the_body():
    """Outside capture the body runs whatever the flag holds."""
    counter = torch.zeros(1, device="cuda")
    replay_if(torch.tensor(False, device="cuda"), lambda: counter.add_(1.0))
    replay_if(torch.tensor(True, device="cuda"), lambda: counter.add_(1.0))
    assert counter.item() == 2.0


def test_graph_replays_the_body_only_while_the_flag_holds():
    """Each replay reads the flag: false skips the body, true runs it.

    The body sits between work that always replays, which keeps its order.
    """
    flag = torch.zeros((), dtype=torch.bool, device="cuda")
    values = torch.ones(4, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values.add_(1.0)
            replay_if(flag, lambda: values.mul_(10.0))
            values.add_(1.0)
        values.fill_(1.0)
        graph.replay()
        after_skip = values.clone()
        flag.fill_(True)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert after_skip.tolist() == [3.0] * 4
    assert values.tolist() == [41.0] * 4
