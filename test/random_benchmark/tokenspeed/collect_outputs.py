#!/usr/bin/env python3
"""Collect random perf sweeps into one CI summary table."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

COLUMNS = [
    "config",
    "Conc.",
    "Latency (tps/user)",
    "Output Throughput (tps/gpu)",
    "Approx Cache Hit",
    "Decoded Tok/Iter",
]

# `pipeline.py` gates a perf task's `perf_reference` on this exact CSV header,
# so the throughput column drops the "Output " prefix used by the human table.
CSV_COLUMNS = [
    "config",
    "Conc.",
    "Latency (tps/user)",
    "Throughput (tps/gpu)",
    "Approx Cache Hit",
    "Decoded Tok/Iter",
]
CSV_SOURCE_COLUMNS = {"Throughput (tps/gpu)": "Output Throughput (tps/gpu)"}

INPUT_ORDER = {
    "input_1k": 1024,
    "input_2k": 2048,
    "input_4k": 4096,
    "input_8k": 8192,
}


def _config_from_path(sweep_dir: Path, summary_path: Path) -> str | None:
    try:
        rel_parts = summary_path.relative_to(sweep_dir).parts
    except ValueError:
        return None
    for part in rel_parts:
        if part.startswith("input_"):
            return part
    return None


def _sort_key(row: dict) -> tuple[int, int]:
    config = row["config"]
    return (INPUT_ORDER.get(config, 0), int(row["Conc."]))


def _float(summary: dict, *keys: str) -> float:
    for key in keys:
        value = summary.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _required_float(summary: dict, *keys: str) -> float:
    for key in keys:
        if key not in summary:
            continue
        value = summary[key]
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a finite number, got {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} must be a finite number, got {value!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number, got {value!r}")
        return number
    raise ValueError(f"missing required metric: {' or '.join(keys)}")


def _summary_row(summary: dict, config: str, num_gpus: int) -> dict:
    if not isinstance(summary, dict):
        raise ValueError("benchmark summary must be a JSON object")
    if _required_float(summary, "Failed Requests") != 0:
        raise ValueError("Failed Requests must be zero")
    concurrency = _required_float(summary, "Concurrency")
    if concurrency <= 0 or not concurrency.is_integer():
        raise ValueError("Concurrency must be a positive integer")
    # EvalScope 1.10 renamed TPOT. Only an absent key selects the old spelling;
    # a present but invalid preferred metric must fail the sweep.
    tpot_ms = _required_float(summary, "Avg TPOT (ms)", "TPOT (ms)")
    if tpot_ms <= 0:
        raise ValueError("Avg TPOT (ms) / TPOT (ms) must be positive")
    tps_user = 1000.0 / tpot_ms
    if not math.isfinite(tps_user):
        raise ValueError("Avg TPOT (ms) / TPOT (ms) produces non-finite tokens/s")
    output_tps = _required_float(summary, "Output Throughput (tok/s)")
    if output_tps < 0:
        raise ValueError("Output Throughput (tok/s) must be non-negative")
    # These diagnostic metrics are optional and do not gate performance.
    cache_hit = _float(summary, "KV Cache Hit Rate (%)")
    decoded_per_iter = _float(
        summary,
        "Avg Decoded Tok/Iter",
        "Decoded Tok/Iter",
        "Avg Decoded Tokens/Iter",
    )
    return {
        "config": config,
        "Conc.": int(concurrency),
        "Latency (tps/user)": round(tps_user, 2),
        "Output Throughput (tps/gpu)": round(output_tps / num_gpus, 2),
        "Approx Cache Hit": round(cache_hit, 2),
        "Decoded Tok/Iter": round(decoded_per_iter, 4),
    }


def collect(sweep_dir: Path, num_gpus: int):
    rows = []
    for summary_path in sorted(sweep_dir.rglob("benchmark_summary.json")):
        config = _config_from_path(sweep_dir, summary_path)
        if config is None:
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append(_summary_row(summary, config, num_gpus))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{summary_path}: {exc}") from exc
    rows.sort(key=_sort_key)
    return rows


def print_table(rows):
    # The CI pipeline recognizes this marker and adds the following block to
    # the GitHub step summary.
    print("\nOverall perf table:")
    widths = {
        column: max((len(column), *(len(str(row[column])) for row in rows)))
        for column in COLUMNS
    }
    header = "  ".join(column.rjust(widths[column]) for column in COLUMNS)
    sep = "  ".join("-" * widths[column] for column in COLUMNS)
    print(header)
    print(sep)
    for row in rows:
        print("  ".join(str(row[column]).rjust(widths[column]) for column in COLUMNS))


def print_csv(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                column: row[CSV_SOURCE_COLUMNS.get(column, column)]
                for column in CSV_COLUMNS
            }
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument(
        "--emit-csv",
        action="store_true",
        help="Also print the CSV block that a task's perf_reference gate reads.",
    )
    args = parser.parse_args()

    if not args.sweep_dir.is_dir():
        sys.exit(f"Not a directory: {args.sweep_dir}")
    if args.num_gpus <= 0:
        sys.exit("--num-gpus must be positive")

    try:
        rows = collect(args.sweep_dir, args.num_gpus)
    except ValueError as exc:
        sys.exit(str(exc))
    print_table(rows)
    if args.emit_csv:
        print()
        print_csv(rows)
    if not rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
