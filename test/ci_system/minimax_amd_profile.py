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

"""Capture prefill and decode kernels for the 8K shared-prefix workload."""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def check_profile_started(response: dict) -> None:
    """Require the gateway to start profiling on our one engine replica."""
    if (
        response["status"] != "success"
        or response["total_workers"] != 1
        or response["workers_profiled"] != 1
    ):
        raise RuntimeError(f"Profiler did not start on the engine: {response}")


def read_trace(path: Path) -> tuple[list[dict], int]:
    """Read events, repairing only ROCm's unescaped forward annotation in a copy."""
    with gzip.open(path, "rt") as source:
        raw = source.read()
    try:
        return json.loads(raw)["traceEvents"], 0
    except json.JSONDecodeError:
        # This image's Kineto exporter writes embedded metadata quotes without
        # escaping them. Validate that metadata before changing its JSON string.
        pattern = re.compile(
            r'^(\s*"name": )"(tokenspeed\.forward\.v1:.*)",$', re.MULTILINE
        )

        def escape_annotation(match: re.Match) -> str:
            metadata = json.loads(match[2].removeprefix("tokenspeed.forward.v1:"))
            if not isinstance(metadata, dict):
                raise ValueError("Forward annotation metadata must be an object")
            return f"{match[1]}{json.dumps(match[2])},"

        repaired, count = pattern.subn(escape_annotation, raw)
        if not count:
            raise
        # Unrelated corruption still fails; never reinterpret CPU spans as GPU
        # kernels or manufacture missing trace events.
        events = json.loads(repaired)["traceEvents"]
        destination = path.parent / "repaired" / path.name
        destination.parent.mkdir(exist_ok=True)
        with gzip.open(destination, "wt") as sink:
            sink.write(repaired)
        return events, count


def summarize_kernels(
    paths: list[Path], *, expected_ranks: int, expected_stages: tuple[str, ...]
) -> dict:
    """Sum device kernel durations across ranks, excluding CPU and copy events."""
    totals = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    captures = set()
    repaired_traces = {}
    for path in paths:
        match = re.search(r"-TP(\d+)(?:-(EXTEND|DECODE))?\.trace\.json\.gz$", path.name)
        if match is None or (int(match[1]), match[2] or "") in captures:
            raise ValueError(f"Unexpected or duplicate TP trace: {path}")
        captures.add((int(match[1]), match[2] or ""))
        events, repaired_annotations = read_trace(path)
        if repaired_annotations:
            repaired_traces[path.name] = repaired_annotations
        kernels = [
            e
            for e in events
            if e.get("cat") == "kernel" and e.get("ph") == "X" and e.get("dur", 0) > 0
        ]
        if not kernels:
            raise ValueError(
                f"No GPU kernel events in {path}; CPU spans are insufficient"
            )
        for kernel in kernels:
            item = totals[kernel["name"]]
            item["calls"] += 1
            item["total_us"] += kernel["dur"]
    expected = {
        (rank, stage) for rank in range(expected_ranks) for stage in expected_stages
    }
    if captures != expected:
        raise ValueError(
            f"Expected TP ranks and stages {sorted(expected)}, got {sorted(captures)}"
        )
    total = sum(v["total_us"] for v in totals.values())
    rows = [
        {
            "kernel": name,
            "calls": value["calls"],
            "total_ms": value["total_us"] / 1000,
            "mean_us": value["total_us"] / value["calls"],
            "percent_kernel_time": 100 * value["total_us"] / total,
        }
        for name, value in sorted(totals.items(), key=lambda kv: -kv[1]["total_us"])
    ]
    return {
        "scope": "Summed GPU kernel durations across TP ranks; not wall time.",
        "tp_ranks": sorted({rank for rank, _ in captures}),
        "stages": list(expected_stages),
        "repaired_annotation_counts": repaired_traces,
        "total_kernel_ms": total / 1000,
        "top_10": rows[:10],
        "all_kernels": rows,
    }


def profile_server(
    base: str, output: Path, model_path: Path, *, hardware: str, tp: int
) -> None:
    from test.ci_system.minimax_amd_benchmark import INPUT_TOKENS, PREFIX_TOKENS
    from test.ci_system.minimax_amd_smoke import request_json

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    rng = random.Random(42)
    prefix = rng.choices(allowed, k=PREFIX_TOKENS)
    plan = {
        "hardware": hardware,
        "tp": tp,
        "concurrency": 64,
        "input_tokens": INPUT_TOKENS,
        "shared_prefix_tokens": PREFIX_TOKENS,
        "profile_output_tokens": 32,
        "scope": "12 prefill and 12 decode forwards; sampled kernel time, not benchmark throughput.",
    }
    (output / "profile-workload.json").write_text(json.dumps(plan, indent=2))

    def send(prompt: list[int], max_tokens: int) -> dict:
        before = time.monotonic()
        response = request_json(
            f"{base}/v1/completions",
            {
                "model": "minimax-m3.1-flash",
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": max_tokens,
                "min_tokens": max_tokens,
                "ignore_eos": True,
            },
            timeout=900,
        )
        if (
            response["usage"]["prompt_tokens"] != len(prompt)
            or response["usage"]["completion_tokens"] != max_tokens
        ):
            raise ValueError("Profile request did not preserve token lengths")
        return {"elapsed_seconds": time.monotonic() - before, "response": response}

    def workload(max_tokens: int) -> list[dict]:
        prompts = [
            prefix + rng.choices(allowed, k=INPUT_TOKENS - PREFIX_TOKENS)
            for _ in range(64)
        ]
        with ThreadPoolExecutor(max_workers=64) as pool:
            return list(pool.map(lambda prompt: send(prompt, max_tokens), prompts))

    # Warm the common prefix and high-concurrency kernels outside the capture.
    send(prefix, 1)
    warmup = workload(16)
    (output / "profile-warmup.json").write_text(json.dumps(warmup, indent=2))
    trace_dir = output / "traces"
    capture = {
        "output_dir": str(trace_dir),
        "activities": ["CPU", "GPU"],
        "num_steps": 12,
        "profile_by_stage": True,
        "with_stack": False,
        "record_shapes": True,
    }
    (output / "profile-command.json").write_text(json.dumps(capture, indent=2))
    response = request_json(f"{base}/start_profile", capture, timeout=120)
    (output / "profile-start.json").write_text(json.dumps(response, indent=2))
    check_profile_started(response)
    results = workload(32)
    (output / "profile-requests.json").write_text(json.dumps(results, indent=2))
    paths = sorted(trace_dir.glob("*.trace.json.gz"))
    summary = summarize_kernels(
        paths, expected_ranks=tp, expected_stages=("EXTEND", "DECODE")
    )
    summary.update(plan)
    summary["by_stage"] = {
        stage: summarize_kernels(
            [p for p in paths if p.name.endswith(f"-{stage}.trace.json.gz")],
            expected_ranks=tp,
            expected_stages=(stage,),
        )
        for stage in ("EXTEND", "DECODE")
    }
    (output / "kernel-summary.json").write_text(json.dumps(summary, indent=2))
    for suffix, report in [
        ("", summary),
        *[
            (f"-{stage.lower()}", report)
            for stage, report in summary["by_stage"].items()
        ],
    ]:
        with (output / f"top-10-kernels{suffix}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(report["top_10"][0]))
            writer.writeheader()
            writer.writerows(report["top_10"])
    print(
        json.dumps({"top_10": summary["top_10"], "by_stage": summary["by_stage"]}),
        flush=True,
    )
