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

"""Collect serving startup time for a CI task's result.json.

``TaskTimer`` is the one entry the pipeline uses: it times the task, each
command and each wait for a server to become ready, and reads the servers'
startup phases back out of their logs.

Servers started with ``TOKENSPEED_STARTUP_TIMING=1`` log one ``startup_timing``
JSON record at the start and end of each startup phase on each rank (see
``docs/guides/startup-timing.md``).
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List

STARTUP_TIMING_ENV = "TOKENSPEED_STARTUP_TIMING"

# Log prefixes (rank labels from `srun --label`, timestamps, colors) come
# before the marker. Records are flat JSON objects, so excluding braces stops a
# match at its own record: a record cut by another write cannot swallow the
# whole record that follows it on the same line, nor text on later lines.
_STARTUP_RECORD = re.compile(r"startup_timing (\{[^{}\n]*\})")

# Fields kept from each end record; start records add nothing an end record
# lacks except the start time, which is end time minus duration.
_SPAN_FIELDS = (
    "phase",
    "pid",
    "rank",
    "role",
    "span_id",
    "parent_id",
    "duration_s",
    "status",
    "error_type",
    "jit_compiles",
    "jit_compile_s",
    "wall_time_ns",
)


def _utc_timestamp(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    )


@dataclass(frozen=True)
class _Start:
    """When an interval began: wall time to report, monotonic time to measure.

    Like the runtime's ``startup_phase``, durations come from
    ``perf_counter`` so a clock adjustment cannot distort them.
    """

    wall_s: float
    perf_s: float

    @classmethod
    def now(cls) -> "_Start":
        return cls(time.time(), time.perf_counter())

    def interval(self) -> Dict[str, Any]:
        """Start time (UTC) and duration from this start until now."""
        return {
            "started_at": _utc_timestamp(self.wall_s),
            "duration_s": round(time.perf_counter() - self.perf_s, 3),
        }


class TaskTimer:
    """Time one CI task: its commands, its server waits and its total.

    Create it when the task starts and call ``result_fields`` when building
    result.json. Server waits accumulate across attempts, since a retried
    server's startup is time the task spent too.
    """

    def __init__(self) -> None:
        self.started: _Start = _Start.now()
        self.server_waits: List[Dict[str, Any]] = []

    @staticmethod
    def timed(
        run: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        """Call ``run`` and return its command result with its interval added."""
        started = _Start.now()
        command_result = run(*args, **kwargs)
        return {**command_result, **started.interval()}

    @contextmanager
    def server_wait(self, attempt: int) -> Iterator[None]:
        """Record the wait from server launch (or first poll) to readiness.

        The wait is recorded whether readiness is reached or the body raises.
        """
        started = _Start.now()
        ready = False
        try:
            yield
            ready = True
        finally:
            self.server_waits.append(
                {"attempt": attempt, **started.interval(), "ready": ready}
            )

    def result_fields(
        self, server_log_path: Path | None, command_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Return the task's timing fields for result.json.

        Startup spans come from the server's log (the managed server's, or
        the multi-node server step's teed output) and from every command's
        output, where servers that tests or serve-only steps start log. Like
        ``command_results``, they cover the last attempt.
        """
        spans = collect_startup_spans(server_log_path, command_results)
        return {
            **self.started.interval(),
            "serving_startup": {
                "waits": self.server_waits,
                "phases": summarize_startup_phases(spans),
                "spans": spans,
            },
        }


def parse_startup_spans(text: str, source: str) -> List[Dict[str, Any]]:
    """Return the finished startup spans logged in ``text``.

    Args:
        text: Captured server output, possibly from several servers and ranks.
        source: Where the text came from (a log name or command index); kept
            on each span so spans from different servers stay distinguishable.

    Returns:
        One dict per ``end`` record, in log order, with the ``_SPAN_FIELDS``
        of the record plus ``source``.
    """
    spans: List[Dict[str, Any]] = []
    for match in _STARTUP_RECORD.finditer(text):
        # Ranks share one output pipe, so a record can be cut by another
        # rank's write or by the process being killed mid-line, and two
        # fragments can even join into valid JSON. Skip any record that is
        # not a complete end record: one lost span must not drop the task's
        # other spans or its result.json.
        try:
            record = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not _is_end_record(record):
            continue
        span = {field: record.get(field) for field in _SPAN_FIELDS}
        span["source"] = source
        spans.append(span)
    return spans


def _is_number(value: Any, types: tuple[type, ...]) -> bool:
    return isinstance(value, types) and not isinstance(value, bool)


def _is_end_record(record: Dict[str, Any]) -> bool:
    """Whether ``record`` is an end record with the fields the summary reads."""
    jit_compiles = record.get("jit_compiles")
    jit_compile_s = record.get("jit_compile_s")
    return (
        record.get("event") == "end"
        and isinstance(record.get("phase"), str)
        and _is_number(record.get("duration_s"), (int, float))
        and (jit_compiles is None or _is_number(jit_compiles, (int,)))
        and (jit_compile_s is None or _is_number(jit_compile_s, (int, float)))
    )


def summarize_startup_phases(
    spans: Iterable[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Summarize spans per phase name across ranks and servers.

    Ranks run their phases in parallel, so the slowest rank's duration is the
    time the phase held up readiness; ``max_duration_s`` reports it.
    ``total_duration_s`` adds every rank and server, for cost-style totals.

    Returns:
        ``{phase: {"spans", "errors", "max_duration_s", "total_duration_s",
        "jit_compiles", "max_jit_compile_s"}}`` in first-seen phase order.
        JIT fields are None when no span of the phase reported them.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    for span in spans:
        entry = summary.setdefault(
            span["phase"],
            {
                "spans": 0,
                "errors": 0,
                "max_duration_s": 0.0,
                "total_duration_s": 0.0,
                "jit_compiles": None,
                "max_jit_compile_s": None,
            },
        )
        duration_s = float(span["duration_s"])
        entry["spans"] += 1
        entry["errors"] += span["status"] == "error"
        entry["max_duration_s"] = max(entry["max_duration_s"], duration_s)
        entry["total_duration_s"] += duration_s
        if span["jit_compiles"] is not None:
            entry["jit_compiles"] = (entry["jit_compiles"] or 0) + int(
                span["jit_compiles"]
            )
        if span["jit_compile_s"] is not None:
            entry["max_jit_compile_s"] = max(
                entry["max_jit_compile_s"] or 0.0, float(span["jit_compile_s"])
            )
    for entry in summary.values():
        entry["max_duration_s"] = round(entry["max_duration_s"], 3)
        entry["total_duration_s"] = round(entry["total_duration_s"], 3)
        if entry["max_jit_compile_s"] is not None:
            entry["max_jit_compile_s"] = round(entry["max_jit_compile_s"], 3)
    return summary


def collect_startup_spans(
    server_log_path: Path | None, command_results: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Read startup spans from the managed server's log and every command."""
    spans: List[Dict[str, Any]] = []
    if server_log_path is not None and server_log_path.exists():
        spans.extend(
            parse_startup_spans(
                server_log_path.read_text(errors="replace"), "server.log"
            )
        )
    for index, command_result in enumerate(command_results):
        spans.extend(
            parse_startup_spans(
                str(command_result.get("output", "")), f"command_results[{index}]"
            )
        )
    return spans
