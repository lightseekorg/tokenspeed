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

from contextlib import contextmanager

import torch


def _hip_graph_capture() -> bool:
    """Whether the current stream is capturing a HIP graph.

    AMD GPUs have no hardware graph scheduler: the HIP runtime replays a graph
    with concurrent branches by spreading its linear segments over several
    in-order hardware queues, ordered by completion signals and barrier
    packets. Every fork and join adds that cross-queue synchronization to each
    launch, and the runtime folds a graph back onto one queue only when its
    dependency depth is small, which a fork per layer exceeds. The
    synchronization costs far more than the branch overlap recovers, so a
    stream fork keeps its branches on the capturing stream unless its scope
    asks to fork in HIP graphs too.
    """
    return torch.version.hip is not None and torch.cuda.is_current_stream_capturing()


def graph_branches_overlap() -> bool:
    """Whether stream-fork branches captured in a graph overlap the main stream.

    False on HIP, whose captures keep branches on the capturing stream (see
    ``_hip_graph_capture``).
    """
    return torch.version.hip is None


class StreamFork:
    def __init__(self, aux_stream: torch.cuda.Stream | None):
        self.aux_stream = aux_stream
        self.fork_event = torch.cuda.Event() if aux_stream is not None else None
        self.join_event = torch.cuda.Event() if aux_stream is not None else None
        self.checkpoint_event = torch.cuda.Event() if aux_stream is not None else None
        self._active = False
        self._overlap = True
        self._current: torch.cuda.Stream | None = None
        # Whether main is ordered after every branch so far in this scope.
        self._joined = True

    @property
    def overlap_enabled(self) -> bool:
        """Whether this scope lets a branch run concurrently with main."""
        return self._active and self._overlap and self.aux_stream != self._current

    @contextmanager
    def scope(
        self, *, enable: bool, overlap: bool = True, fork_in_hip_graph: bool = False
    ):
        """Configure auxiliary-stream execution for work in this scope.

        Args:
            enable: Whether calls to ``branch()`` use the auxiliary stream.
            overlap: Whether the main stream may overlap with auxiliary-stream
                work. If false, the main stream waits after each branch.
            fork_in_hip_graph: Whether branches keep the auxiliary stream under
                a HIP graph capture too. If false, they stay on the capturing
                stream there (see ``_hip_graph_capture``); set it only for a
                branch whose overlap repays the cross-queue synchronization
                it adds to every replay.

        Yields:
            This stream fork, ready to create branches with ``branch()``.
        """
        self._active = (
            enable
            and self.aux_stream is not None
            and (fork_in_hip_graph or not _hip_graph_capture())
        )
        self._overlap = overlap
        if self._active:
            assert self.aux_stream is not None
            assert self.fork_event is not None
            self._current = torch.cuda.current_stream()
            self.fork_event.record(self._current)
            self._joined = True
        try:
            yield self
        finally:
            if self._active:
                self.join()
                self._active = False
                self._overlap = True
                self._current = None

    @property
    def overlaps(self) -> bool:
        """Whether branches of the current scope run beside the main stream."""
        return self._active and self._overlap

    def join(self):
        """Order the main stream after the latest branch without closing the scope.

        Main waits only for branch work it has not joined yet. A repeated wait
        would add a second dependency to main's next kernel, and a kernel with
        two dependencies loses its programmatic (PDL) launch.
        """
        if self._active and not self._joined:
            assert self.join_event is not None
            self.join_event.wait(self._current)
            self._joined = True

    def record_checkpoint(self):
        """Mark an intermediate point inside a branch on the auxiliary stream.

        There is one reusable checkpoint per fork. Record it before calling
        join_checkpoint in each scope; later branch work is not part of it.
        """
        if self._active:
            assert self.aux_stream is not None
            assert self.checkpoint_event is not None
            self.checkpoint_event.record(self.aux_stream)

    def join_checkpoint(self):
        """Order main after the recorded checkpoint, not the whole branch."""
        if self._active:
            assert self.checkpoint_event is not None
            self.checkpoint_event.wait(self._current)

    @contextmanager
    def branch_after_main(self):
        """Continue auxiliary work after everything currently enqueued on main.

        Re-record the fork event before creating the branch. Earlier branch
        waits keep their original event generation, including under capture.
        A subsequent join waits for this branch's new completion generation.
        """
        if self._active:
            assert self.fork_event is not None
            self.fork_event.record(self._current)
        with self.branch():
            yield

    @contextmanager
    def branch(self):
        if not self._active:
            yield
            return
        assert self.aux_stream is not None
        assert self.fork_event is not None
        assert self.join_event is not None
        with torch.cuda.stream(self.aux_stream):
            self.fork_event.wait(self.aux_stream)
            yield
            self.join_event.record(self.aux_stream)
        self._joined = False
        if not self._overlap:
            self.join()
