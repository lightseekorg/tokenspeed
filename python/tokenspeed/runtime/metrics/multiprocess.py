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

"""Collect independently owned Python and Rust multiprocess metric files.

Keep imports of prometheus_client lazy: the launcher imports its process
wrapper before selecting the multiprocess directory.
"""

from __future__ import annotations

import re
from pathlib import Path

_RUST_WRITER = re.compile(r"([1-9][0-9]*)-([0-9]+)")


def _rust_writers(path: Path, pid: int | None = None):
    for writer in sorted((path / "rust").glob("*")):
        identity = _RUST_WRITER.fullmatch(writer.name)
        if (
            identity is not None
            and (pid is None or int(identity[1]) == pid)
            and not writer.is_symlink()
            and writer.is_dir()
        ):
            yield writer


class MultiProcessCollector:
    """Merge root Python files and each Rust Exporter's private leaf once."""

    def __init__(self, registry, path: str | Path) -> None:
        if not path:
            raise ValueError("Prometheus multiprocess path must be a directory")
        self._path = Path(path)
        if not self._path.is_dir():
            raise ValueError("Prometheus multiprocess path must be a directory")
        if registry is not None:
            registry.register(self)

    def collect(self):
        """Discover lazy files on every scrape and apply standard aggregation."""
        from prometheus_client.multiprocess import MultiProcessCollector

        files = sorted(self._path.glob("*.db"))
        for writer in _rust_writers(self._path):
            files.extend(sorted(writer.glob("*.db")))
        return MultiProcessCollector.merge(files, accumulate=True)


def mark_process_dead(pid: int, path: str | Path) -> None:
    """Remove only live gauges after the owner has confirmed this PID exited.

    Counters and histograms remain available for cumulative aggregation.
    Neither process liveness nor death is inferred by the collector.
    """
    from prometheus_client.multiprocess import mark_process_dead

    if pid <= 0:
        raise ValueError("A confirmed child PID must be positive")
    path = Path(path)
    mark_process_dead(pid, path=path)
    for writer in _rust_writers(path, pid):
        mark_process_dead(pid, path=writer)
