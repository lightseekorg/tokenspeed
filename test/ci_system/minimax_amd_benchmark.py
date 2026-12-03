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

"""Run the stock EvalScope client for a fixed-length throughput sweep."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import time
import urllib.request
from pathlib import Path

CONCURRENCIES = (1, 8, 16, 32, 64)
INPUT_TOKENS = 8192
OUTPUT_TOKENS = 1024
PREFIX_TOKENS = 5734
DURATION_SECONDS = 300


def parse_concurrencies(value: str) -> tuple[int, ...]:
    """Select unique points from the validated C1/8/16/32/64 sweep."""
    selected = tuple(int(item) for item in value.split(","))
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(item not in CONCURRENCIES for item in selected)
    ):
        raise ValueError("Select unique benchmark concurrencies from 1,8,16,32,64")
    return selected


def cache_counters(metrics: str) -> dict[str, float]:
    """Sum admission counters; hit series appear only after a positive hit."""
    counters = {}
    for name in ("prompt", "device_hit", "host_hit", "peer_hit"):
        pattern = re.compile(
            rf"^tokenspeed:prefix_{name}_tokens(?:_total)?(?:\{{[^\n]*\}})?\s+(\S+)",
            re.MULTILINE,
        )
        values = [float(match[1]) for match in pattern.finditer(metrics)]
        # The engine records prompts on every admission, but creates each
        # hit series only when that cache tier first serves positive tokens.
        if (name == "prompt" and not values) or any(
            not math.isfinite(v) or v < 0 for v in values
        ):
            raise ValueError(f"Missing or invalid prefix {name} counter")
        counters[name] = sum(values)
    return counters


def cache_hit_percent(before: dict, after: dict) -> float:
    delta = {name: after[name] - before[name] for name in before}
    if any(value < 0 for value in delta.values()) or delta["prompt"] <= 0:
        raise ValueError("Prefix counters reset or no prompts were admitted")
    hits = sum(delta[name] for name in ("device_hit", "host_hit", "peer_hit"))
    if hits > delta["prompt"]:
        raise ValueError("Prefix hits exceed admitted prompt tokens")
    return 100 * hits / delta["prompt"]


def benchmark_row(
    summary: dict, *, concurrency: int, cache_percent: float, tp: int
) -> dict:
    """Reject incomplete or wrong-length workloads before reporting throughput."""
    if tp not in (4, 8):
        raise ValueError("MiniMax AMD validation supports TP4 and TP8")
    if summary["Concurrency"] != concurrency:
        raise ValueError("Unexpected concurrency in client result")
    if summary["Success Requests"] <= 0 or summary["Failed Requests"] != 0:
        raise ValueError("Benchmark requests failed or none completed")
    if summary["Avg Input Tokens"] != INPUT_TOKENS:
        raise ValueError("Benchmark did not preserve the 8192-token input length")
    if summary["Avg Output Tokens"] != OUTPUT_TOKENS:
        raise ValueError("Benchmark did not generate 1024 tokens per request")
    duration = float(summary["Test Duration (s)"])
    output_tps = float(summary["Output Throughput (tok/s)"])
    tpot = float(summary["Avg TPOT (ms)"])
    if not all(math.isfinite(v) and v > 0 for v in (duration, output_tps, tpot)):
        raise ValueError("Invalid benchmark timing or throughput")
    if duration < DURATION_SECONDS:
        raise ValueError("Request-count limit ended the benchmark before five minutes")
    return {
        "concurrency": concurrency,
        "completed_requests": summary["Success Requests"],
        "elapsed_seconds": duration,
        "input_tokens_per_second": INPUT_TOKENS
        * summary["Success Requests"]
        / duration,
        "output_tokens_per_second": output_tps,
        "output_tokens_per_second_per_gpu": output_tps / tp,
        "decode_tokens_per_second_per_user": 1000 / tpot,
        "mean_ttft_ms": summary["Avg TTFT (ms)"],
        "mean_tpot_ms": tpot,
        "prefix_cache_hit_percent": cache_percent,
    }


def benchmark_server(
    base: str,
    output: Path,
    model_path: Path,
    *,
    hardware: str,
    concurrencies: tuple[int, ...],
    execution_mode: str,
    tp: int,
) -> None:
    """Submit for five minutes per point, then drain complete 1K outputs."""
    client = "/runner-env/evalscope/bin/evalscope"
    common = [
        client,
        "perf",
        "--model",
        "minimax-m3.1-flash",
        "--url",
        f"{base}/v1/completions",
        "--api",
        "openai",
        "--dataset",
        "random",
        "--tokenizer-path",
        str(model_path),
        "--tokenize-prompt",
        "--prefix-length",
        str(PREFIX_TOKENS),
        "--seed",
        "42",
        "--stream",
        "--temperature",
        "0",
        "--extra-args",
        '{"ignore_eos": true}',
        "--connect-timeout",
        "10",
        "--read-timeout",
        "300",
        "--total-timeout",
        "900",
        "--no-test-connection",
        "--no-timestamp",
    ]
    plan = {
        "hardware": hardware,
        "tp": tp,
        "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "shared_prefix_tokens": PREFIX_TOKENS,
        "shared_prefix_percent": 100 * PREFIX_TOKENS / INPUT_TOKENS,
        "concurrencies": concurrencies,
        "execution_mode": execution_mode,
        "submission_seconds_per_point": DURATION_SECONDS,
        "scope": "Synthetic token-ID throughput; not an accuracy measurement. Duration includes drain; input throughput includes cached tokens.",
    }
    (output / "benchmark-plan.json").write_text(json.dumps(plan, indent=2))

    # A prefix-only request warms the same seeded prefix without caching any
    # measured suffix. One output token keeps warm-up outside the timed runs short.
    warmup = common + [
        "--parallel",
        "1",
        "--number",
        "1",
        "--min-prompt-length",
        "0",
        "--max-prompt-length",
        "0",
        "--max-tokens",
        "1",
        "--min-tokens",
        "1",
        "--outputs-dir",
        str(output / "benchmark-warmup"),
    ]
    (output / "benchmark-warmup-command.json").write_text(json.dumps(warmup, indent=2))
    with (output / "benchmark-warmup.log").open("w") as log:
        subprocess.run(
            warmup, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1000
        )
    warmup_summaries = list(
        (output / "benchmark-warmup").rglob("benchmark_summary.json")
    )
    if len(warmup_summaries) != 1:
        raise ValueError("Missing unique warm-up summary")
    warmup_result = json.loads(warmup_summaries[0].read_text())
    if warmup_result["Success Requests"] != 1 or warmup_result["Failed Requests"] != 0:
        raise ValueError("Prefix warm-up failed")

    def metrics(path: Path) -> dict:
        with urllib.request.urlopen(
            "http://127.0.0.1:8081/metrics", timeout=15
        ) as response:
            text = response.read().decode()
        path.write_text(text)
        return cache_counters(text)

    rows = []
    for concurrency in concurrencies:
        directory = output / f"benchmark-c{concurrency}"
        directory.mkdir()
        command = common + [
            "--parallel",
            str(concurrency),
            "--number",
            "4096",
            "--duration",
            str(DURATION_SECONDS),
            "--min-prompt-length",
            str(INPUT_TOKENS - PREFIX_TOKENS),
            "--max-prompt-length",
            str(INPUT_TOKENS - PREFIX_TOKENS),
            "--max-tokens",
            str(OUTPUT_TOKENS),
            "--min-tokens",
            str(OUTPUT_TOKENS),
            "--dataset-offset",
            str(concurrency * 10000),
            "--outputs-dir",
            str(directory / "client"),
        ]
        (directory / "command.json").write_text(json.dumps(command, indent=2))
        # Allow the final warm-up/preceding request's metrics relay to settle.
        time.sleep(2)
        before = metrics(directory / "metrics-before.txt")
        print(
            f"Benchmark C{concurrency}: submitting for 300 seconds, then draining",
            flush=True,
        )
        with (output / f"benchmark-c{concurrency}.log").open("w") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1250
            )
        time.sleep(2)
        after = metrics(directory / "metrics-after.txt")
        summaries = list(directory.rglob("benchmark_summary.json"))
        if len(summaries) != 1:
            raise ValueError(f"Expected one C{concurrency} client summary")
        summary = json.loads(summaries[0].read_text())
        row = benchmark_row(
            summary,
            concurrency=concurrency,
            cache_percent=cache_hit_percent(before, after),
            tp=tp,
        )
        rows.append(row)
        (output / "benchmark-summary.json").write_text(
            json.dumps({**plan, "results": rows}, indent=2)
        )
        with (output / "benchmark-summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row), flush=True)
