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
"""Compare FutureTensor CPU timings and a fixed read plan in two Release builds."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

MIB = 1 << 20
REPETITIONS = 5


def measure(build, samples):
    command = [
        build / "futuretensor_benchmarks", "--benchmark_format=json", "--benchmark_time_unit=ns",
        "--benchmark_enable_random_interleaving=true", "--benchmark_min_time=0.1s",
        f"--benchmark_repetitions={REPETITIONS}"
    ]
    rows = json.loads(subprocess.check_output(command))["benchmarks"]
    for row in rows:
        if row.get("error_occurred") or row.get("skipped"):
            raise RuntimeError(f"Benchmark did not finish in {build}: {row}")
        if row["run_type"] != "iteration":
            continue
        name = row["run_name"]
        elapsed = row["real_time" if "/real_time" in name else "cpu_time"]
        if row["time_unit"] != "ns" or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid timing in {build}: {row}")
        samples[name].append(elapsed)


def simulate(build):
    # Mix shared and rank-local tensors across files with enough work to recycle staging.
    tensors = "".join(f"{file} {size} {targets}\n" for file in range(8) for rank in range(4)
                      for size, targets in [(MIB, "0,1,2,3"), (MIB, "0,1,2,3"), (16 * MIB, rank)])
    # Four ranks, equal staging and device buffers, eight concurrent reads per rank.
    settings = (4, 64 * MIB, 64 * MIB, 2 * MIB, 8, 8 * MIB)
    command = [build / "futuretensor_read_plan_simulation", *map(str, settings)]
    result = json.loads(subprocess.check_output(command, input=tensors, text=True))
    metrics = {
        "Simulated seconds": result["seconds"],
        "Peak staging bytes": result["staging_used"],
        "Max / mean read bytes": result["imbalance"]
    }
    if any(not math.isfinite(value) or value <= 0 for value in metrics.values()):
        raise ValueError(f"Invalid read plan in {build}: {metrics}")
    return metrics


def medians(samples):
    if not samples or any(len(values) != 2 * REPETITIONS for values in samples.values()):
        raise RuntimeError("Incomplete benchmark results")
    return {name: median(values) for name, values in samples.items()}


def report(title, base, head):
    print(f"## {title}\n")
    print("| Case | Base | Head | Change |")
    print("|---|---:|---:|---:|")
    for name in sorted(base.keys() | head.keys()):
        if name not in base or name not in head:
            print(f"| `{name}` | | | {'Added' if name in head else 'Removed'} |")
        else:
            before, after = base[name], head[name]
            print(f"| `{name}` | {before:,.8g} | {after:,.8g} | {after / before - 1:+.2%} |")
    print()


def compare(base, head):
    report("Read plan", simulate(base), simulate(head))
    baseline, candidate = defaultdict(list), defaultdict(list)
    # Reverse the order halfway through to reduce sensitivity to runner drift.
    for build, samples in [(base, baseline), (head, candidate), (head, candidate), (base, baseline)]:
        measure(build, samples)
    report("Median time (ns)", medians(baseline), medians(candidate))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
