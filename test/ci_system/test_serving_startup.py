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

import json

import pytest
from serving_startup import TaskTimer, parse_startup_spans, summarize_startup_phases


def startup_line(prefix: str, **record) -> str:
    """Format a record the way startup_timing.py logs it."""
    return f"{prefix}startup_timing {json.dumps(record, separators=(',', ':'))}"


def end_record(phase, rank, duration_s, *, span_id, **fields):
    record = {
        "phase": phase,
        "pid": 100 + rank,
        "rank": rank,
        "role": None,
        "span_id": span_id,
        "parent_id": None,
        "event": "end",
        "wall_time_ns": 1_766_000_000_000_000_000,
        "duration_s": duration_s,
        "status": "ok",
        "error_type": None,
        "jit_compiles": None,
        "jit_compile_s": None,
    }
    record.update(fields)
    return record


def test_parse_keeps_end_records_from_prefixed_interleaved_output():
    weights_end = end_record("weights.target", 1, 41.5, span_id=3)
    log = "\n".join(
        [
            "0: [2026-12-18 10:00:00 ATTN TP RANK 0] INFO ordinary line",
            startup_line(
                "0: [2026-12-18 10:00:00 ATTN TP RANK 0] INFO ",
                phase="weights.target",
                event="start",
                span_id=3,
            ),
            startup_line(
                "1: [2026-12-18 10:00:41 ATTN TP RANK 1] INFO ", **weights_end
            ),
            # A record cut off by another rank's write is skipped, not fatal.
            '0: INFO startup_timing {"phase":"graph.capture","event":"en',
        ]
    )

    spans = parse_startup_spans(log, "server.log")

    assert spans == [
        {
            "phase": "weights.target",
            "pid": 101,
            "rank": 1,
            "role": None,
            "span_id": 3,
            "parent_id": None,
            "duration_s": 41.5,
            "status": "ok",
            "error_type": None,
            "jit_compiles": None,
            "jit_compile_s": None,
            "wall_time_ns": 1_766_000_000_000_000_000,
            "source": "server.log",
        }
    ]


def test_parse_skips_glued_fragments_and_keeps_the_whole_record_after_them():
    whole = end_record("kv.build", 0, 2.0, span_id=5)
    log = "\n".join(
        [
            # Two cut writes that happen to join into valid JSON without a
            # duration must not reach the summary.
            'startup_timing {"phase":"a","event":"end","wall_time_ns":1' + "5}",
            # A cut record followed by a whole one on the same line.
            'startup_timing {"phase":"graph.capture","event":"en'
            + startup_line("", **whole),
        ]
    )

    spans = parse_startup_spans(log, "server.log")

    assert [(span["phase"], span["duration_s"]) for span in spans] == [
        ("kv.build", 2.0)
    ]
    assert summarize_startup_phases(spans)["kv.build"]["max_duration_s"] == 2.0


@pytest.mark.parametrize(
    "cut_fields",
    [{"jit_compiles": "ok"}, {"jit_compiles": 1.5}, {"jit_compile_s": "ok"}],
)
def test_parse_skips_glued_fragments_with_non_numeric_jit_fields(cut_fields):
    # A record cut after '"jit_compiles":' and joined to the tail of another
    # record ('"ok"}') parses as JSON with a string where the count belongs.
    glued = end_record("graph.capture", 0, 3.0, span_id=7, **cut_fields)
    whole = end_record("kv.build", 0, 2.0, span_id=5, jit_compiles=4)
    log = "\n".join([startup_line("", **glued), startup_line("", **whole)])

    spans = parse_startup_spans(log, "server.log")

    assert [span["phase"] for span in spans] == ["kv.build"]
    assert summarize_startup_phases(spans)["kv.build"]["jit_compiles"] == 4


def test_summary_reports_slowest_rank_and_sums_compiles():
    log = "\n".join(
        startup_line("", **record)
        for record in [
            end_record(
                "graph.capture", 0, 30.0, span_id=1, jit_compiles=4, jit_compile_s=9.5
            ),
            end_record(
                "graph.capture", 1, 42.25, span_id=1, jit_compiles=6, jit_compile_s=12.0
            ),
            end_record(
                "kv.build",
                0,
                3.0,
                span_id=2,
                status="error",
                error_type="RuntimeError",
            ),
        ]
    )

    summary = summarize_startup_phases(parse_startup_spans(log, "command_results[0]"))

    assert summary == {
        "graph.capture": {
            "spans": 2,
            "errors": 0,
            "max_duration_s": 42.25,
            "total_duration_s": 72.25,
            "jit_compiles": 10,
            "max_jit_compile_s": 12.0,
        },
        "kv.build": {
            "spans": 1,
            "errors": 1,
            "max_duration_s": 3.0,
            "total_duration_s": 3.0,
            "jit_compiles": None,
            "max_jit_compile_s": None,
        },
    }


def test_output_without_startup_records_yields_no_spans():
    assert parse_startup_spans("collected 3 items\n3 passed in 1.2s\n", "x") == []
    assert summarize_startup_phases([]) == {}


def test_task_timer_records_failed_and_ready_waits_and_command_intervals(tmp_path):
    timer = TaskTimer()
    with pytest.raises(RuntimeError):
        with timer.server_wait(1):
            raise RuntimeError("server exited before readiness")
    with timer.server_wait(2):
        pass
    command_result = timer.timed(lambda command: {"command": command}, "pytest")
    (tmp_path / "server.log").write_text(
        startup_line("", **end_record("kv.build", 0, 1.5, span_id=0)) + "\n"
    )

    fields = timer.result_fields(tmp_path / "server.log", [command_result])

    assert [(w["attempt"], w["ready"]) for w in fields["serving_startup"]["waits"]] == [
        (1, False),
        (2, True),
    ]
    assert command_result["command"] == "pytest"
    assert command_result["started_at"] >= fields["started_at"]
    assert fields["duration_s"] >= command_result["duration_s"] >= 0
    assert fields["serving_startup"]["phases"]["kv.build"]["max_duration_s"] == 1.5
