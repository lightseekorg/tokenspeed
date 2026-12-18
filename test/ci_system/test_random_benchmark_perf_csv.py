import json
import subprocess
import sys
from pathlib import Path

import pytest
from pipeline import check_perf_reference, extract_perf_summary_rows


def test_random_benchmark_output_can_be_gated(tmp_path):
    run_dir = tmp_path / "input_4k" / "parallel_8"
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "Concurrency": 8,
                "Failed Requests": 0,
                "TPOT (ms)": 10.0,
                "Output Throughput (tok/s)": 4000.0,
                "KV Cache Hit Rate (%)": 0.0,
                "Decoded Tok/Iter": 1.0,
            }
        )
    )

    collector = (
        Path(__file__).resolve().parents[1]
        / "random_benchmark"
        / "tokenspeed"
        / "collect_outputs.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            collector,
            tmp_path,
            "--num-gpus",
            "8",
            "--emit-csv",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    rows = extract_perf_summary_rows(result.stdout)
    assert rows[0]["Conc."] == "8"
    assert rows[0]["Latency (tps/user)"] == "100.0"
    assert rows[0]["Throughput (tps/gpu)"] == "500.0"

    check = check_perf_reference(
        {"perf_threshold": 0.9, "perf_reference": {8: [100, 500]}},
        [{"perf_summary_rows": rows}],
        ["perf"],
    )
    assert check["passed"]


def test_random_benchmark_accepts_evalscope_1_10_metric_names(tmp_path):
    run_dir = tmp_path / "input_4k" / "parallel_1"
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "Concurrency": 1,
                "Failed Requests": 0,
                "Avg TPOT (ms)": 25.0,
                "Output Throughput (tok/s)": 32.0,
                "KV Cache Hit Rate (%)": 0.0,
                "Avg Decoded Tok/Iter": 2.0,
            }
        )
    )

    collector = (
        Path(__file__).resolve().parents[1]
        / "random_benchmark"
        / "tokenspeed"
        / "collect_outputs.py"
    )
    result = subprocess.run(
        [sys.executable, collector, tmp_path, "--num-gpus", "8", "--emit-csv"],
        capture_output=True,
        text=True,
        check=True,
    )

    rows = extract_perf_summary_rows(result.stdout)
    assert rows[0]["Latency (tps/user)"] == "40.0"
    assert rows[0]["Throughput (tps/gpu)"] == "4.0"
    assert rows[0]["Decoded Tok/Iter"] == "2.0"


@pytest.mark.parametrize(
    "field,value",
    [
        ("Failed Requests", 1),
        ("Failed Requests", -1),
        ("Failed Requests", "nan"),
        ("Failed Requests", False),
        ("Failed Requests", None),
        ("Avg TPOT (ms)", None),
        ("Avg TPOT (ms)", 0),
        ("Avg TPOT (ms)", -1),
        ("Avg TPOT (ms)", "nan"),
        ("Avg TPOT (ms)", "inf"),
        ("Avg TPOT (ms)", "invalid"),
        ("Avg TPOT (ms)", 5e-324),
        ("Output Throughput (tok/s)", None),
        ("Output Throughput (tok/s)", "nan"),
        ("Output Throughput (tok/s)", "inf"),
        ("Output Throughput (tok/s)", -1),
        ("Concurrency", None),
        ("Concurrency", 0),
        ("Concurrency", 1.5),
        ("Concurrency", True),
        ("Concurrency", "inf"),
    ],
)
def test_random_benchmark_rejects_invalid_summary(tmp_path, field, value):
    summary = {
        "Concurrency": 8,
        "Failed Requests": 0,
        "Avg TPOT (ms)": 10.0,
        "Output Throughput (tok/s)": 4000.0,
    }
    if value is None:
        del summary[field]
    else:
        summary[field] = value
    # A valid old spelling must not conceal a corrupt preferred metric.
    summary["TPOT (ms)"] = 10.0
    if field == "Avg TPOT (ms)" and value is None:
        del summary["TPOT (ms)"]
    run_dir = tmp_path / "input_4k" / "parallel_8"
    run_dir.mkdir(parents=True)
    summary_path = run_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary))
    result = _run_collector(tmp_path)
    assert result.returncode != 0
    assert str(summary_path) in result.stderr
    assert field in result.stderr
    assert not extract_perf_summary_rows(result.stdout)


def _run_collector(sweep_dir):
    collector = (
        Path(__file__).resolve().parents[1]
        / "random_benchmark/tokenspeed/collect_outputs.py"
    )
    return subprocess.run(
        [sys.executable, collector, sweep_dir, "--emit-csv"],
        capture_output=True,
        text=True,
    )


def test_random_benchmark_rejects_partial_sweep(tmp_path):
    for concurrency, content in [
        (
            1,
            json.dumps(
                {
                    "Concurrency": 1,
                    "Failed Requests": 0,
                    "TPOT (ms)": 10,
                    "Output Throughput (tok/s)": 100,
                }
            ),
        ),
        (8, "{broken json"),
    ]:
        run_dir = tmp_path / "input_4k" / f"parallel_{concurrency}"
        run_dir.mkdir(parents=True)
        (run_dir / "benchmark_summary.json").write_text(content)
    result = _run_collector(tmp_path)
    assert result.returncode != 0
    assert "parallel_8/benchmark_summary.json" in result.stderr
    assert not extract_perf_summary_rows(result.stdout)


def test_random_benchmark_accepts_zero_throughput_and_optional_metrics_absent(tmp_path):
    run_dir = tmp_path / "input_4k" / "parallel_1"
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "Concurrency": 1,
                "Failed Requests": 0,
                "TPOT (ms)": 10,
                "Output Throughput (tok/s)": 0,
            }
        )
    )
    result = _run_collector(tmp_path)
    assert result.returncode == 0, result.stderr
    rows = extract_perf_summary_rows(result.stdout)
    assert rows[0]["Throughput (tps/gpu)"] == "0.0"
    assert rows[0]["Approx Cache Hit"] == "0.0"
    assert rows[0]["Decoded Tok/Iter"] == "0.0"


@pytest.mark.parametrize("payload", ["null", "[]"])
def test_random_benchmark_rejects_invalid_json_shape(tmp_path, payload):
    run_dir = tmp_path / "input_4k" / "parallel_1"
    run_dir.mkdir(parents=True)
    summary_path = run_dir / "benchmark_summary.json"
    summary_path.write_text(payload)
    result = _run_collector(tmp_path)
    assert result.returncode != 0
    assert str(summary_path) in result.stderr
    assert "Traceback" not in result.stderr
    assert not extract_perf_summary_rows(result.stdout)


def test_random_benchmark_rejects_null_concurrency(tmp_path):
    run_dir = tmp_path / "input_4k" / "parallel_1"
    run_dir.mkdir(parents=True)
    summary_path = run_dir / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "Concurrency": None,
                "Failed Requests": 0,
                "Avg TPOT (ms)": 10.0,
                "Output Throughput (tok/s)": 100.0,
                "KV Cache Hit Rate (%)": 0.0,
                "Avg Decoded Tok/Iter": 1.0,
            }
        )
    )
    result = _run_collector(tmp_path)
    assert result.returncode != 0
    assert str(summary_path) in result.stderr
    assert "Concurrency must be a finite number" in result.stderr
    assert "Traceback" not in result.stderr
    assert not extract_perf_summary_rows(result.stdout)


def test_random_benchmark_rejects_empty_sweep(tmp_path):
    assert _run_collector(tmp_path).returncode != 0


def test_random_benchmark_prefers_new_tpot_metric(tmp_path):
    run_dir = tmp_path / "input_4k" / "parallel_1"
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "Concurrency": 1,
                "Failed Requests": 0,
                "Avg TPOT (ms)": 20,
                "TPOT (ms)": 10,
                "Output Throughput (tok/s)": 100,
            }
        )
    )
    result = _run_collector(tmp_path)
    assert result.returncode == 0, result.stderr
    assert extract_perf_summary_rows(result.stdout)[0]["Latency (tps/user)"] == "50.0"
