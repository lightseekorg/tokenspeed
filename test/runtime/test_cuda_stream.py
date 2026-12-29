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

"""Stream-fork staging orders event generations without host synchronization."""

import os
import sys
from contextlib import contextmanager

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.utils import cuda_stream


@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_staged_branch_event_generations(monkeypatch, enable, overlap):
    calls = []
    events = []

    class Event:
        def __init__(self):
            self.name = len(events)
            self.generation = 0
            events.append(self)

        def record(self, stream):
            self.generation += 1
            calls.append(("record", self.name, self.generation, stream))

        def wait(self, stream):
            calls.append(("wait", self.name, self.generation, stream))

    @contextmanager
    def stream_context(stream):
        assert stream == "aux"
        yield

    monkeypatch.setattr(cuda_stream.torch.cuda, "Event", Event)
    monkeypatch.setattr(cuda_stream.torch.cuda, "current_stream", lambda: "main")
    monkeypatch.setattr(cuda_stream.torch.cuda, "stream", stream_context)
    fork = cuda_stream.StreamFork("aux")
    for _ in range(2):
        with fork.scope(enable=enable, overlap=overlap):
            assert fork.overlap_enabled == (enable and overlap)
            with fork.branch():
                fork.record_checkpoint()
            fork.join_checkpoint()
            fork.join()
            with fork.branch_after_main():
                pass
            fork.join()
    assert not fork.overlap_enabled
    assert not fork._active
    if not enable:
        assert calls == []
        return
    # Main waits once per branch; a closing join after an explicit one is a no-op.
    expected = []
    for checkpoint_generation, generation in enumerate((1, 3), start=1):
        expected.extend(
            [
                ("record", 0, generation, "main"),
                ("wait", 0, generation, "aux"),
                ("record", 2, checkpoint_generation, "aux"),
                ("record", 1, generation, "aux"),
            ]
        )
        if not overlap:
            expected.append(("wait", 1, generation, "main"))
        expected.append(("wait", 2, checkpoint_generation, "main"))
        if overlap:
            expected.append(("wait", 1, generation, "main"))
        expected.extend(
            [
                ("record", 0, generation + 1, "main"),
                ("wait", 0, generation + 1, "aux"),
                ("record", 1, generation + 1, "aux"),
                ("wait", 1, generation + 1, "main"),
            ]
        )
    assert calls == expected


@pytest.mark.parametrize("aux", [None, "aux"])
@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_branches_overlap_main_only_inside_an_enabled_overlapping_scope(
    monkeypatch, aux, enable, overlap
):
    class Event:
        def record(self, stream):
            pass

        def wait(self, stream):
            pass

    monkeypatch.setattr(cuda_stream.torch.cuda, "Event", Event)
    monkeypatch.setattr(cuda_stream.torch.cuda, "current_stream", lambda: "main")
    fork = cuda_stream.StreamFork(aux)
    assert not fork.overlaps
    with fork.scope(enable=enable, overlap=overlap):
        assert fork.overlaps == (aux is not None and enable and overlap)
    assert not fork.overlaps


@pytest.mark.parametrize("fork_in_hip_graph", [False, True])
@pytest.mark.parametrize(
    "hip, capturing",
    [(None, False), ("7.0", False), (None, True), ("7.0", True)],
    ids=["eager", "eager-hip", "cuda-graph", "hip-graph"],
)
def test_hip_graph_capture_keeps_branches_on_main_unless_asked(
    monkeypatch, fork_in_hip_graph, hip, capturing
):
    """Only a HIP graph capture folds a branch onto the capturing stream, and
    only when the scope does not ask to fork in HIP graphs too."""
    streams = ["main"]
    branch_streams = []

    @contextmanager
    def stream_context(stream):
        streams.append(stream)
        try:
            yield
        finally:
            streams.pop()

    class Event:
        def record(self, stream):
            pass

        def wait(self, stream):
            pass

    monkeypatch.setattr(cuda_stream.torch.cuda, "Event", Event)
    monkeypatch.setattr(cuda_stream.torch.cuda, "current_stream", lambda: streams[-1])
    monkeypatch.setattr(cuda_stream.torch.cuda, "stream", stream_context)
    monkeypatch.setattr(cuda_stream.torch.version, "hip", hip)
    monkeypatch.setattr(
        cuda_stream.torch.cuda, "is_current_stream_capturing", lambda: capturing
    )
    fork = cuda_stream.StreamFork("aux")
    with fork.scope(enable=True, fork_in_hip_graph=fork_in_hip_graph):
        overlap = fork.overlap_enabled
        with fork.branch():
            branch_streams.append(streams[-1])
    folded = hip is not None and capturing and not fork_in_hip_graph
    assert overlap == (not folded)
    assert branch_streams == ["main" if folded else "aux"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("explicit_join", [False, True])
def test_captured_join_leaves_main_one_dependency(explicit_join):
    """After a branch is joined, main's next kernel is its only capture dependency.

    A second wait on the joined branch would add the branch's last node as a
    second dependency, and a kernel with two dependencies cannot launch early
    through programmatic dependent launch.
    """
    driver = pytest.importorskip("cuda.bindings.driver")
    main, aux = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.zeros(16, device="cuda")
    y = torch.zeros(16, device="cuda")
    fork = cuda_stream.StreamFork(aux)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main):
        with fork.scope(enable=True):
            fork.join()  # nothing to join yet
            with fork.branch():
                x.add_(1)
            if explicit_join:
                fork.join()
                y.add_(1)
        if not explicit_join:
            y.add_(1)
        info = driver.cuStreamGetCaptureInfo(driver.CUstream(main.cuda_stream))
        assert info[0] == driver.CUresult.CUDA_SUCCESS
        assert info[-1] == 1
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(x, torch.ones_like(x))
    assert torch.equal(y, torch.ones_like(y))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fork_in_hip_graph", [False, True])
def test_captured_branch_stream_follows_platform(fork_in_hip_graph):
    """A captured branch runs on the auxiliary stream, except on HIP, whose
    graphs with concurrent branches pay cross-queue synchronization on every
    launch; there it stays on the capturing stream unless the scope asks to
    fork in HIP graphs too. Either way the captured work replays in order."""
    main, aux = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.zeros(16, device="cuda")
    y = torch.zeros(16, device="cuda")
    fork = cuda_stream.StreamFork(aux)
    branch_streams = []
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main):
        with fork.scope(enable=True, fork_in_hip_graph=fork_in_hip_graph):
            with fork.branch():
                branch_streams.append(torch.cuda.current_stream())
                x.add_(1)
            y.add_(2)
        y.add_(x)
    folded = torch.version.hip is not None and not fork_in_hip_graph
    assert branch_streams == [main if folded else aux]
    for replays in (1, 2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(x, torch.full_like(x, replays))
        # Each replay adds 2 and then the branch's x.
        expected = 2 * replays + replays * (replays + 1) // 2
        assert torch.equal(y, torch.full_like(y, expected))
    # Outside a capture the branch keeps the auxiliary stream on every platform.
    x.zero_()
    with fork.scope(enable=True, fork_in_hip_graph=fork_in_hip_graph):
        with fork.branch():
            assert torch.cuda.current_stream() == aux
            x.add_(1)
    torch.cuda.synchronize()
    assert torch.equal(x, torch.ones_like(x))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
