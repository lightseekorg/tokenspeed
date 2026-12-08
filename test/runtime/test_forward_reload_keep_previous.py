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

"""The forward reload with ``keep_previous``: a reload of the previous version's sources switches back to it."""

import os
import sys
import time
import uuid

import psutil
import pytest

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed_kernel import compile_monitor  # noqa: E402
from tokenspeed_kernel.registry import KernelRegistry  # noqa: E402

from tokenspeed.runtime.execution import forward_reload  # noqa: E402
from tokenspeed.runtime.execution.forward_reload import ForwardReloader  # noqa: E402

MODEL = """
def forward(x):
    return x + 1
"""


class Graphs:
    """The executor's graphs without a GPU: a capture records the result the model's code gave."""

    def __init__(self, model) -> None:
        self.model = model
        self.attached: tuple | None = ("captured", model.forward(0))
        self.captures = 0
        self.recaptures = 0
        self.fail_capture = False
        self.moved_reason: str | None = None

    def recapture(self) -> None:
        self.recaptures += 1
        self.attached = ("captured", self.model.forward(0))

    def detach(self) -> tuple | None:
        detached, self.attached = self.attached, None
        return detached

    def capture(self) -> None:
        self.captures += 1
        self.attached = ("partial", self.model.forward(0))
        if self.fail_capture:
            raise RuntimeError("capture failed")
        self.attached = ("captured", self.model.forward(0))

    def attach(self, graphs: tuple) -> None:
        self.attached = graphs

    def moved(self, graphs: tuple) -> str | None:
        return self.moved_reason


class Server:
    """A model module under a reloadable package, and the reloader of one rank."""

    def __init__(self, root, monkeypatch, *, keep_previous: bool) -> None:
        self.package = f"forward_reload_{uuid.uuid4().hex[:8]}"
        (root / self.package).mkdir()
        (root / self.package / "__init__.py").write_text("")
        self.path = root / self.package / "model.py"
        self.path.write_text(MODEL)
        # The tracker counts edits after the process started; the sources predate them.
        started = int(psutil.Process().create_time() * 1e9) - 10_000_000_000
        for path in (root / self.package / "__init__.py", self.path):
            os.utime(path, ns=(started, started))
        monkeypatch.syspath_prepend(str(root))
        monkeypatch.setattr(forward_reload, "RELOADABLE_PACKAGES", (self.package,))
        monkeypatch.setattr(forward_reload, "TRACKED_PACKAGES", (self.package,))
        # The test process's heap is not a server's startup heap.
        monkeypatch.setattr(forward_reload, "freeze_startup_heap", lambda: None)
        monkeypatch.setattr(compile_monitor, "_serving", compile_monitor.is_serving())
        __import__(f"{self.package}.model")
        self.model = sys.modules[f"{self.package}.model"]
        self.forward = self.model.forward
        self.graphs = Graphs(self.model)
        self.warms = 0
        self.reloader = ForwardReloader(
            group=None, planner_rank=0, is_planner=True, keep_previous=keep_previous
        )

    def write(self, source: str) -> None:
        self.path.write_text(source)
        # Newer than every earlier write, whatever the filesystem's clock granularity.
        stamp = time.time_ns() + 2_000_000_000
        os.utime(self.path, ns=(stamp, stamp))

    def edit(self, old: str, new: str) -> None:
        self.write(self.path.read_text().replace(old, new))

    def reload(self, modules=None) -> tuple[bool, str]:
        def warm() -> None:
            self.warms += 1

        return self.reloader.reload(modules, warm=warm, graphs=self.graphs)

    def forget(self) -> None:
        for name in [name for name in sys.modules if name.startswith(self.package)]:
            del sys.modules[name]


@pytest.fixture
def server(tmp_path, monkeypatch):
    registered = KernelRegistry.get().snapshot()
    server = Server(tmp_path, monkeypatch, keep_previous=True)
    yield server
    KernelRegistry.get().restore(registered)
    server.forget()


def test_reloading_the_previous_sources_switches_back_without_a_capture(server):
    startup = server.graphs.attached
    server.edit("x + 1", "x + 100")
    ok, message = server.reload()
    assert ok, message
    assert "stays resident" in message
    edited = server.graphs.attached
    assert (server.forward(0), edited, server.graphs.captures) == (
        100,
        ("captured", 100),
        1,
    )

    for source, value, graphs in [(MODEL, 1, startup), (None, 100, edited)] * 2:
        server.write(source or MODEL.replace("x + 1", "x + 100"))
        ok, message = server.reload()
        assert ok, message
        assert "switched to the previous version" in message
        # The same function object and the very graphs captured for that code serve it.
        assert server.model.forward is server.forward
        assert server.forward(0) == value
        assert server.graphs.attached is graphs
    assert (server.graphs.captures, server.warms, server.graphs.recaptures) == (1, 1, 0)


def test_a_failed_capture_leaves_the_old_graphs_serving_without_a_recapture(server):
    startup = server.graphs.attached
    server.graphs.fail_capture = True
    server.edit("x + 1", "x + 100")

    ok, message = server.reload()

    assert not ok
    assert "the previous code serves on with its graphs" in message
    assert server.graphs.attached is startup
    assert server.forward(0) == 1
    assert server.graphs.recaptures == 0


def test_graphs_reading_moved_metadata_are_dropped_and_the_edit_reloads_back(server):
    server.graphs.moved_reason = "the target metadata tensor moved"
    server.edit("x + 1", "x + 100")
    ok, message = server.reload()
    assert ok, message
    assert "were dropped: the target metadata tensor moved" in message

    server.write(MODEL)
    ok, message = server.reload()

    assert ok, message
    assert "switched" not in message
    assert (server.forward(0), server.graphs.captures) == (1, 2)


def test_naming_the_module_reloads_it_instead_of_switching(server):
    server.edit("x + 1", "x + 100")
    assert server.reload()[0]
    server.write(MODEL)

    ok, message = server.reload(modules=[server.model.__name__])

    assert ok, message
    assert "switched" not in message
    assert (server.forward(0), server.graphs.captures) == (1, 2)


def test_a_reload_that_changes_no_code_keeps_the_previous_version(server):
    startup = server.graphs.attached
    server.edit("x + 1", "x + 100")
    assert server.reload()[0]
    ok, message = server.reload(modules=[server.model.__name__])
    assert ok, message
    assert "previous version stays resident" in message

    server.write(MODEL)
    ok, message = server.reload()

    assert ok, message
    assert "switched" in message
    assert server.graphs.attached is startup
    assert server.forward(0) == 1


def test_without_keep_previous_every_reload_recaptures(tmp_path, monkeypatch):
    registered = KernelRegistry.get().snapshot()
    server = Server(tmp_path, monkeypatch, keep_previous=False)
    try:
        server.edit("x + 1", "x + 100")
        assert server.reload()[0]
        server.write(MODEL)
        ok, message = server.reload()
        assert ok, message
        assert "switched" not in message
        assert (server.forward(0), server.graphs.recaptures) == (1, 2)
        assert server.graphs.captures == 0
    finally:
        KernelRegistry.get().restore(registered)
        server.forget()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
