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

"""Compare the time spent loading target weights across fresh ts serve runs."""

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import time
from contextlib import suppress
from datetime import timedelta
from pathlib import Path
from test.ci_system.serving_startup import STARTUP_TIMING_ENV, parse_startup_spans

import torch
import torch.distributed as dist


def schedule(formats: list[str], rounds: int):
    for index in range(rounds):
        start = index % len(formats)
        for fmt in formats[start:] + formats[:start]:
            yield index + 1, fmt


def read_weights(process, log: Path, ranks: range, timeout: int) -> dict[int, float]:
    deadline = time.monotonic() + timeout
    timings = {}
    pending = b""
    with log.open("rb") as stream:
        while time.monotonic() < deadline:
            chunk = stream.read()
            if chunk:
                *lines, pending = (pending + chunk).split(b"\n")
                for span in parse_startup_spans(
                    b"\n".join(lines).decode(errors="replace"), str(log)
                ):
                    if span["phase"] != "weights.target":
                        continue
                    rank = span["rank"]
                    elapsed = span["duration_s"]
                    if (
                        span["status"] != "ok"
                        or rank not in ranks
                        or rank in timings
                        or not math.isfinite(elapsed)
                        or elapsed < 0
                    ):
                        raise RuntimeError(f"Invalid target span in {log}: {span}")
                    timings[rank] = elapsed
            if len(timings) == len(ranks):
                return timings
            if process.poll() is not None:
                raise RuntimeError(f"Server exited before loading all ranks, see {log}")
            time.sleep(0.1)
    raise TimeoutError(f"Missing ranks {sorted(set(ranks) - timings.keys())} in {log}")


def check_backend(log: Path, fmt: str, ranks: range) -> None:
    expected = {"futuretensor": "URING", "mooncake": "MOONCAKE"}
    if fmt not in expected:
        return
    seen = set()
    with log.open(errors="replace") as stream:
        for line in stream:
            _, marker, record = line.partition("FUTURETENSOR_LOAD ")
            if marker:
                report, _ = json.JSONDecoder().raw_decode(record)
                if report["backend"] != expected[fmt]:
                    raise RuntimeError(
                        f"Unexpected backend {report['backend']} in {log}"
                    )
                seen.add(report["rank"])
    if seen != set(ranks):
        raise RuntimeError(f"Incomplete backend reports in {log}")


def stop_server(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)
    # A worker can outlive the launcher.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run_once(args, fmt: str, log: Path) -> list[float]:
    first = args.node_rank * args.nprocs_per_node
    ranks = range(first, first + args.nprocs_per_node)
    command = [
        "ts",
        "serve",
        args.model,
        "--nnodes",
        str(args.nnodes),
        "--node-rank",
        str(args.node_rank),
        "--nprocs-per-node",
        str(args.nprocs_per_node),
        "--world-size",
        str(args.nnodes * args.nprocs_per_node),
        "--load-format",
        fmt,
        *args.serve_args,
    ]
    with log.open("xb") as output:
        dist.barrier()
        process = subprocess.Popen(
            command,
            env={**os.environ, STARTUP_TIMING_ENV: "1", "FUTURETENSOR_DEBUG": "1"},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            local = read_weights(process, log, ranks, args.timeout)
            check_backend(log, fmt, ranks)
            # Do not stop a fast node while another rank still needs its weights.
            values = torch.tensor([local[r] for r in ranks], dtype=torch.float64)
            results = [torch.empty_like(values) for _ in range(args.nnodes)]
            dist.all_gather(results, values)
        finally:
            stop_server(process)
    return torch.cat(results).tolist()


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=True)
    samples = {fmt: [] for fmt in args.formats}
    launches = []
    for number, fmt in schedule(args.formats, args.rounds):
        log = args.output / f"round-{number}-{fmt}-node-{args.node_rank}.log"
        times = run_once(args, fmt, log)
        duration = max(times)
        samples[fmt].append(duration)
        launches.append(
            dict(round=number, format=fmt, rank_seconds=times, seconds=duration)
        )
        if args.node_rank == 0:
            print(f"Round {number} {fmt}: {duration:.3f} s", flush=True)
    if args.node_rank == 0:
        summary = {
            fmt: dict(
                mean=statistics.mean(values),
                median=statistics.median(values),
                min=min(values),
                max=max(values),
            )
            for fmt, values in samples.items()
        }
        with (args.output / "results.json").open("x") as output:
            json.dump(
                dict(launches=launches, summary_seconds=summary), output, indent=2
            )
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--formats",
        nargs="+",
        required=True,
        choices=["safetensors", "futuretensor", "mooncake"],
    )
    parser.add_argument("--rounds", required=True, type=int)
    parser.add_argument("--nnodes", required=True, type=int)
    parser.add_argument("--node-rank", required=True, type=int)
    parser.add_argument("--nprocs-per-node", required=True, type=int)
    parser.add_argument(
        "--rendezvous", required=True, help="Gloo host:port for the benchmark drivers"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=1200, help="Seconds per launch")
    parser.add_argument("serve_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(args.rounds, args.nnodes, args.nprocs_per_node, args.timeout) < 1:
        parser.error("Rounds, node count, ranks per node and timeout must be positive")
    if not 0 <= args.node_rank < args.nnodes:
        parser.error("Node rank must be in [0, nnodes)")
    if len(set(args.formats)) != len(args.formats):
        parser.error("Specify each format once")
    if args.serve_args:
        if args.serve_args[0] != "--":
            parser.error("Separate ts serve arguments with --")
        args.serve_args = args.serve_args[1:]
    managed = {
        "--nnodes",
        "--node-rank",
        "--world-size",
        "--nprocs-per-node",
        "--load-format",
    }
    for arg in args.serve_args:
        if arg.split("=")[0] in managed:
            parser.error(f"The benchmark sets {arg}")
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://{args.rendezvous}",
        rank=args.node_rank,
        world_size=args.nnodes,
        timeout=timedelta(seconds=args.timeout),
    )
    try:
        benchmark(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
