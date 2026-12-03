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

"""Only actual device kernel events can contribute to the profile summary."""

import gzip
import json
from pathlib import Path

import pytest
from minimax_amd_profile import check_profile_started, read_trace, summarize_kernels


def test_profile_start_accepts_the_gateway_engine_acknowledgement():
    check_profile_started(
        {"status": "success", "total_workers": 1, "workers_profiled": 1}
    )


@pytest.mark.parametrize(
    "response",
    [
        {"status": "error", "total_workers": 0, "workers_profiled": 0},
        {
            "status": "partial_success",
            "total_workers": 1,
            "workers_profiled": 0,
            "successful": [],
            "failed": [{"worker": "engine", "error": "rejected"}],
        },
        {"status": "success", "total_workers": 2, "workers_profiled": 2},
    ],
)
def test_profile_start_rejects_missing_failed_or_extra_engines(response):
    with pytest.raises(RuntimeError, match="did not start"):
        check_profile_started(response)


def trace(root: Path, rank: int, events: list[dict]) -> Path:
    p = root / f"minimax-TP{rank}.trace.json.gz"
    with gzip.open(p, "wt") as file:
        json.dump({"traceEvents": events}, file)
    return p


def event(name, category, duration):
    return {"name": name, "cat": category, "ph": "X", "dur": duration}


def test_summary_combines_ranks_and_excludes_cpu_and_copies(tmp_path):
    paths = [
        trace(
            tmp_path,
            0,
            [
                event("gemm", "kernel", 1000),
                event("CPU GEMM wrapper", "cpu_op", 90000),
                event("copy", "gpu_memcpy", 4000),
            ],
        ),
        trace(
            tmp_path,
            1,
            [event("gemm", "kernel", 2000), event("attention", "kernel", 1000)],
        ),
    ]
    result = summarize_kernels(paths, expected_ranks=2, expected_stages=("",))
    assert result["total_kernel_ms"] == 4
    assert result["top_10"][0] == {
        "kernel": "gemm",
        "calls": 2,
        "total_ms": 3,
        "mean_us": 1500,
        "percent_kernel_time": 75,
    }
    assert len(result["all_kernels"]) == 2


def test_cpu_only_capture_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("aten::mm", "cpu_op", 1000)])
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([path], expected_ranks=1, expected_stages=("",))


def broken_annotation_trace(root: Path, extra_event: dict) -> Path:
    path = root / "minimax-TP0.trace.json.gz"
    raw = (
        '{"traceEvents":[{\n'
        '"name": "tokenspeed.forward.v1:{"mode":"DECODE"}",\n'
        '"cat":"user_annotation","ph":"X","dur":10000},'
        + json.dumps(extra_event)
        + "]}"
    )
    with gzip.open(path, "wt") as file:
        file.write(raw)
    return path


def test_annotation_repair_preserves_raw_trace_and_kernel_measurements(tmp_path):
    path = broken_annotation_trace(tmp_path, event("gemm", "kernel", 1000))
    original = path.read_bytes()
    events, count = read_trace(path)
    assert count == 1
    assert events[0]["name"] == 'tokenspeed.forward.v1:{"mode":"DECODE"}'
    assert path.read_bytes() == original
    with gzip.open(path.parent / "repaired" / path.name, "rt") as file:
        assert json.load(file)["traceEvents"] == events
    summary = summarize_kernels([path], expected_ranks=1, expected_stages=("",))
    assert summary["total_kernel_ms"] == 1
    assert summary["repaired_annotation_counts"] == {path.name: 1}


def test_annotation_repair_does_not_accept_cpu_only_trace(tmp_path):
    path = broken_annotation_trace(tmp_path, event("aten::mm", "cpu_op", 1000))
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([path], expected_ranks=1, expected_stages=("",))


def test_unrelated_trace_corruption_is_not_repaired(tmp_path):
    path = broken_annotation_trace(tmp_path, event("gemm", "kernel", 1000))
    with gzip.open(path, "rt") as file:
        raw = file.read()
    with gzip.open(path, "wt") as file:
        file.write(raw[:-1])
    with pytest.raises(json.JSONDecodeError):
        read_trace(path)
    assert not (path.parent / "repaired").exists()


def test_missing_rank_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    with pytest.raises(ValueError, match="Expected TP ranks"):
        summarize_kernels([path], expected_ranks=2, expected_stages=("",))


def test_duplicate_rank_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    with pytest.raises(ValueError, match="duplicate TP trace"):
        summarize_kernels([path, path], expected_ranks=2, expected_stages=("",))


def test_stage_capture_requires_prefill_and_decode_for_every_rank(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    prefill = path.with_name("minimax-TP0-EXTEND.trace.json.gz")
    path.rename(prefill)
    with pytest.raises(ValueError, match="Expected TP ranks and stages"):
        summarize_kernels(
            [prefill], expected_ranks=1, expected_stages=("EXTEND", "DECODE")
        )
    decode = tmp_path / "minimax-TP0-DECODE.trace.json.gz"
    decode.write_bytes(prefill.read_bytes())
    summary = summarize_kernels(
        [prefill, decode], expected_ranks=1, expected_stages=("EXTEND", "DECODE")
    )
    assert summary["total_kernel_ms"] == 2
    assert summary["tp_ranks"] == [0]
