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

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.utils.graph_conditional import (  # noqa: E402
    conditional_capture_supported,
    replay_if,
    replay_if_else,
)

register_cuda_ci(est_time=20, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

requires_conditional_nodes = pytest.mark.skipif(
    torch.version.hip is not None,
    reason="HIP graphs have no conditional nodes in the supported builds",
)

_ALLOCATOR_ENV_NAMES = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)


def _replay_report() -> dict[str, object]:
    """Capture ``add 1; replay_if(flag, mul 10); add 1`` and replay it twice.

    The first replay runs with the flag false, the second with it true; the
    values start from ones and carry over between replays.

    Returns:
        ``supported`` (whether captures hold conditional nodes) and the
        values after the first and the second replay.
    """
    supported = conditional_capture_supported()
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
        after_false = values.clone()
        flag.fill_(True)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    return {
        "supported": supported,
        "after_false": after_false.tolist(),
        "after_true": values.tolist(),
    }


def _replay_report_in_fresh_process(stream_reuse: bool) -> dict[str, object]:
    """Run ``_replay_report`` under a native allocator with ``stream_reuse``.

    Args:
        stream_reuse: The ``graph_capture_record_stream_reuse`` setting of the
            child process; this process's allocator is left untouched.

    Returns:
        The child's report.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in _ALLOCATOR_ENV_NAMES
    }
    config = f"backend:native,graph_capture_record_stream_reuse:{stream_reuse}"
    env["PYTORCH_ALLOC_CONF"] = config
    env["PYTORCH_CUDA_ALLOC_CONF"] = config
    code = (
        "import json, runpy; "
        f"ns = runpy.run_path({str(Path(__file__).resolve())!r}); "
        "print(json.dumps(ns['_replay_report']()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout
    return json.loads(result.stdout.strip().splitlines()[-1])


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
    report = _replay_report_in_fresh_process(stream_reuse=False)
    assert report == {
        "supported": True,
        "after_false": [3.0] * 4,
        "after_true": [41.0] * 4,
    }


@requires_conditional_nodes
def test_stream_reuse_allocator_captures_the_body_unconditionally():
    """With captured-stream block reuse, every replay runs the body.

    PyTorch rejects conditional nodes under that allocator setting, so the
    body is captured into the enclosing graph instead.
    """
    report = _replay_report_in_fresh_process(stream_reuse=True)
    assert report == {
        "supported": False,
        "after_false": [21.0] * 4,
        "after_true": [221.0] * 4,
    }


def test_replay_if_else_selects_branch_under_capture_and_true_eager():
    """Eager replay_if_else runs if_true; captured replay selects by flag."""
    values = torch.zeros(4, device="cuda")
    replay_if_else(
        torch.tensor(False, device="cuda"),
        lambda: values.add_(10.0),
        lambda: values.add_(1.0),
    )
    assert values.tolist() == [10.0] * 4
    if not conditional_capture_supported():
        return
    flag = torch.zeros((), dtype=torch.bool, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay_if_else(
                flag,
                lambda: values.add_(10.0),
                lambda: values.add_(1.0),
            )
        values.zero_()
        graph.replay()
        after_false = values.clone()
        flag.fill_(True)
        graph.replay()
        after_true = values.clone()
    torch.cuda.current_stream().wait_stream(stream)
    assert after_false.tolist() == [1.0] * 4
    assert after_true.tolist() == [11.0] * 4
