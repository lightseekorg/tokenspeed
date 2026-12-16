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

from tokenspeed.runtime.utils.graph_conditional import (  # noqa: E402
    conditional_capture_supported,
    replay_if,
)

register_cuda_ci(est_time=10, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

requires_conditional_nodes = pytest.mark.skipif(
    torch.version.hip is not None,
    reason="HIP graphs have no conditional nodes in the supported builds",
)


def _capture_and_replay_twice(flag: torch.Tensor) -> tuple[list[float], list[float]]:
    """Capture ``add 1; replay_if(flag, mul 10); add 1`` and replay it twice.

    Args:
        flag: Condition, false for the first replay and true for the second.

    Returns:
        The values after the first replay and after the second, each replay
        starting from ones for the first and from the first's result next.
    """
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
        flag.fill_(False)
        graph.replay()
        after_false = values.clone()
        flag.fill_(True)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    return after_false.tolist(), values.tolist()


def test_eager_call_always_runs_the_body():
    """Outside capture the body runs whatever the flag holds."""
    counter = torch.zeros(1, device="cuda")
    replay_if(torch.tensor(False, device="cuda"), lambda: counter.add_(1.0))
    replay_if(torch.tensor(True, device="cuda"), lambda: counter.add_(1.0))
    assert counter.item() == 2.0


@requires_conditional_nodes
def test_graph_replays_the_body_only_while_the_flag_holds():
    """Each replay reads the flag: false skips the body, true runs it.

    The body sits between work that always replays, which keeps its order.
    """
    assert conditional_capture_supported()
    flag = torch.zeros((), dtype=torch.bool, device="cuda")
    after_false, after_true = _capture_and_replay_twice(flag)
    assert after_false == [3.0] * 4
    assert after_true == [41.0] * 4


@requires_conditional_nodes
def test_stream_reuse_allocator_captures_the_body_unconditionally():
    """With captured-stream block reuse, every replay runs the body.

    PyTorch rejects conditional nodes under that allocator setting, so the
    body is captured into the enclosing graph instead.
    """
    torch.cuda.memory._set_allocator_settings("graph_capture_record_stream_reuse:True")
    conditional_capture_supported.cache_clear()
    try:
        assert not conditional_capture_supported()
        flag = torch.zeros((), dtype=torch.bool, device="cuda")
        after_false, after_true = _capture_and_replay_twice(flag)
    finally:
        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:False"
        )
        conditional_capture_supported.cache_clear()
    assert after_false == [21.0] * 4
    assert after_true == [221.0] * 4
