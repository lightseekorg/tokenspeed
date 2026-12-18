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
from serving_startup import (
    TaskTimer,
    collect_startup_spans,
    parse_startup_spans,
    summarize_startup_phases,
)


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
    [
        {"jit_compiles": "ok"},
        {"jit_compiles": 1.5},
        {"jit_compile_s": "ok"},
        {"pid": []},
    ],
)
def test_parse_skips_glued_fragments_with_invalid_field_types(cut_fields):
    # A record cut after a field key and joined to another fragment (such as
    # '"ok"}' or '[]}') parses as JSON with a wrong type.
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


def test_summary_sums_repeated_spans_per_process_before_taking_max():
    log = "\n".join(
        startup_line("", **record)
        for record in [
            # Rank 0 runs graph.capture.prefill twice (probe + final).
            end_record(
                "graph.capture.prefill",
                0,
                21.5,
                span_id=1,
                jit_compiles=2,
                jit_compile_s=3.0,
            ),
            end_record(
                "graph.capture.prefill",
                0,
                90.7,
                span_id=2,
                jit_compiles=4,
                jit_compile_s=5.0,
            ),
            # Rank 1 runs it twice as well, faster overall.
            end_record(
                "graph.capture.prefill",
                1,
                20.0,
                span_id=1,
                jit_compiles=1,
                jit_compile_s=2.0,
            ),
            end_record(
                "graph.capture.prefill",
                1,
                85.0,
                span_id=2,
                jit_compiles=3,
                jit_compile_s=4.0,
            ),
            # Multi-node containers can reuse the same PID on different ranks;
            # they must not be summed together.
            end_record("weights.target", 0, 30.0, span_id=3, pid=42),
            end_record("weights.target", 4, 35.0, span_id=3, pid=42),
        ]
    )

    summary = summarize_startup_phases(parse_startup_spans(log, "server.log"))

    assert summary["graph.capture.prefill"] == {
        "spans": 4,
        "errors": 0,
        "max_duration_s": 112.2,
        "total_duration_s": 217.2,
        "jit_compiles": 10,
        "max_jit_compile_s": 8.0,
    }
    assert summary["weights.target"]["max_duration_s"] == 35.0
    assert summary["weights.target"]["total_duration_s"] == 65.0


def test_summary_takes_slowest_node_when_launchers_share_a_pid():
    # Every node of a multi-node server runs a launcher with rank=None and
    # the same span ids; container pids can coincide across nodes.
    log = "\n".join(
        startup_line(
            f"{node}: ",
            **{
                **end_record(
                    "launcher.ranks",
                    0,
                    duration_s,
                    span_id=1,
                    pid=42,
                    role="launcher",
                    jit_compile_s=jit_compile_s,
                ),
                "rank": None,
            },
        )
        for node, duration_s, jit_compile_s in [
            (0, 300.0, 1.0),
            (1, 305.0, 2.0),
            (2, 310.0, 3.0),
        ]
    )

    summary = summarize_startup_phases(parse_startup_spans(log, "server.log"))

    assert summary["launcher.ranks"]["max_duration_s"] == 310.0
    assert summary["launcher.ranks"]["total_duration_s"] == 915.0
    assert summary["launcher.ranks"]["max_jit_compile_s"] == 3.0


def test_collect_reads_disaggregated_role_logs_and_deduplicates_tailed_spans(tmp_path):
    artifacts = tmp_path / ".ci-artifacts"
    role_dir = artifacts / "epd-qwen35-122b-1e1p2d"
    role_dir.mkdir(parents=True)
    encode_span = end_record(
        "weights.target", 0, 12.5, span_id=1, pid=200, role="encode"
    )
    prefill_span = end_record(
        "graph.capture", 0, 30.0, span_id=2, pid=201, role="prefill"
    )
    (role_dir / "encode.log").write_text(startup_line("", **encode_span) + "\n")
    (role_dir / "prefill.log").write_text(startup_line("", **prefill_span) + "\n")
    # Unannounced logs in the artifacts tree and logs outside it are ignored.
    (role_dir / "stale.log").write_text(
        startup_line("", **end_record("stale.phase", 0, 9.0, span_id=3, pid=202)) + "\n"
    )
    (tmp_path / "outside.log").write_text(
        startup_line("", **end_record("outside.phase", 0, 9.0, span_id=4, pid=203))
        + "\n"
    )
    server_log = artifacts / "server.log"
    server_log.write_text(
        "\n".join(
            [
                "[epd-1e1p2d] starting encode (mode=encode): gpus=0 log=.ci-artifacts/epd-qwen35-122b-1e1p2d/encode.log",
                "[epd-1e1p2d] starting prefill (mode=prefill): gpus=1 log=.ci-artifacts/epd-qwen35-122b-1e1p2d/prefill.log",
                "[epd-1e1p2d] ignoring log=outside.log",
                # Simulated crash tail dumped into server.log by report_exited_workers.
                startup_line("", **encode_span),
            ]
        )
        + "\n"
    )

    spans = collect_startup_spans(server_log, [], artifacts_dir=artifacts)

    assert [(s["phase"], s["source"]) for s in spans] == [
        ("weights.target", "epd-qwen35-122b-1e1p2d/encode.log"),
        ("graph.capture", "epd-qwen35-122b-1e1p2d/prefill.log"),
    ]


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


def test_collect_skips_announced_log_paths_with_nul_bytes(tmp_path):
    # A torn read of a log under write can return unwritten bytes as NULs.
    artifacts = tmp_path / ".ci-artifacts"
    artifacts.mkdir()
    output = "\n".join(
        [
            "prefill log=.ci-art\x00\x00ifacts/prefill.log",
            startup_line("", **end_record("kv.build", 0, 2.0, span_id=5)),
        ]
    )

    spans = collect_startup_spans(None, [{"output": output}], artifacts_dir=artifacts)

    assert [span["phase"] for span in spans] == ["kv.build"]
