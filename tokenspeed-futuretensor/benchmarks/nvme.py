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
"""Measure read-once loading of three local checkpoints on one four-GPU host."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open


def checkpoint(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    paths = sorted({directory / name for name in weights.values()})
    return paths, weights.keys(), int(index["metadata"]["total_size"])


def read_bytes(counter):
    # Linux block statistics count sectors in 512-byte units, even on 4K drives.
    return int(counter.read_text().split()[2]) * 512


def fio_baseline(paths, repeat):
    """Sweep sequential read concurrency on distinct shards of the same volume."""
    shards = sorted(paths, key=lambda path: path.stat().st_size, reverse=True)
    samples = {}
    for jobs, block_mib in [(1, 1), (2, 1), (4, 1), (4, 8)]:
        readers = min(jobs, len(shards))
        key = f"{readers}x{block_mib}MiB"
        if key in samples:
            continue
        command = [
            "fio", "--readonly", "--allow_file_create=0", "--invalidate=0", "--rw=read", "--direct=1",
            "--ioengine=io_uring", f"--bs={block_mib}M", "--iodepth=32", "--time_based", "--ramp_time=1", "--runtime=5",
            "--group_reporting", "--output-format=json"
        ]
        for i, path in enumerate(shards[:readers]):
            command.extend([f"--name=reader{i}", f"--filename={path}"])
        result = json.loads(subprocess.check_output(command))["jobs"][0]
        if result["error"] or not result["read"]["bw_bytes"]:
            raise RuntimeError(f"Fail to measure read bandwidth with fio, error={result['error']}")
        samples[key] = result["read"]["bw_bytes"]
    print(json.dumps({"repeat": repeat, "fio_Bps": samples}), flush=True)
    return max(samples.values())


def load(group, files, counter):
    paths, names, size = files
    device = torch.cuda.current_device()
    torch.cuda.empty_cache()
    before = read_bytes(counter)
    dist.barrier(group=group, device_ids=[device])
    start = perf_counter_ns()
    loader = safe_open(paths, device, group, backend=Backend.URING, load_now=False, copy=True)
    prepared = perf_counter_ns()
    with loader:
        opened = perf_counter_ns()
        tensors = dict(loader.tensors())
        loaded = perf_counter_ns()
    torch.cuda.synchronize()
    closed = perf_counter_ns()
    after = read_bytes(counter)

    if loader.backend != Backend.URING or tensors.keys() != names or sum(t.nbytes for t in tensors.values()) != size:
        raise RuntimeError(f"Fail to load the full checkpoint with URING on rank={dist.get_rank()}")
    stats = loader.load_stats()
    return {
        "times": (start, prepared, opened, loaded, closed),
        "before": before,
        "after": after,
        "read_bytes": stats["read_bytes"],
        "put_bytes": stats["put_bytes"],
        "native_ms": {
            name: stats[f"{name}_ns"] / 1e6
            for name in ("open_files", "allocate_staging", "allocate_device", "register_window", "destroy_buffers")
        },
    }


def summarize(rows, baseline):
    # One host shares a monotonic clock. Use the last rank to reach each milestone.
    start = min(row["times"][0] for row in rows)
    prepared, opened, loaded, closed = (max(row["times"][i] for row in rows) for i in range(1, 5))
    elapsed = closed - start
    disk = max(row["after"] for row in rows) - min(row["before"] for row in rows)
    reads = [row["read_bytes"] for row in rows]
    # Reads start during __enter__, before the iterator becomes available.
    pipeline = loaded - min(row["times"][1] for row in rows)
    if disk <= 0 or not sum(reads):
        raise RuntimeError("No reads recorded on the checkpoint device")
    return {
        "prepare_ms": (prepared - start) / 1e6,
        "open_ms": (opened - prepared) / 1e6,
        "iterate_ms": (loaded - opened) / 1e6,
        "close_ms": (closed - loaded) / 1e6,
        "total_ms": elapsed / 1e6,
        "native_max_ms": {
            name: max(row["native_ms"][name] for row in rows) for name in rows[0]["native_ms"]
        },
        "read_bytes_by_rank": reads,
        "pipeline_GBps": sum(reads) / pipeline,
        "pipeline_fio_pct": 100 * sum(reads) / pipeline * 1e9 / baseline,
        "put_bytes": sum(row["put_bytes"] for row in rows),
        "disk_bytes": disk,
        "disk_GBps": disk / elapsed,
        "fio_pct": 100 * disk / elapsed * 1e9 / baseline,
    }


def run(models, repeat):
    devices = {path.stat().st_dev for paths, _, _ in models.values() for path in paths}
    if len(devices) != 1:
        raise ValueError("Checkpoints must share one block device")
    device = devices.pop()
    counter = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}/stat")
    rank = dist.get_rank()
    if rank == 0:
        baseline = fio_baseline(models["bf16"][0], repeat)
    for ranks in (1, 2, 4):
        group = dist.new_group(list(range(ranks)), backend="nccl")
        if rank < ranks:
            dist.barrier(group=group, device_ids=[rank])
        for name, files in models.items():
            row = load(group, files, counter) if rank < ranks else None
            rows = [None] * dist.get_world_size() if rank == 0 else None
            dist.gather_object(row, rows, dst=0)
            if rank == 0:
                result = {"model": name, "ranks": ranks, "repeat": repeat, "payload_bytes": files[2]}
                print(json.dumps(result | summarize(rows[:ranks], baseline)), flush=True)
        if rank < ranks:
            dist.destroy_process_group(group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--fp8", type=Path, required=True)
    parser.add_argument("--nvfp4", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if os.environ.get("LOCAL_WORLD_SIZE") != "4" or os.environ.get("WORLD_SIZE") != "4":
        parser.error("Use torchrun --standalone --nproc-per-node=4")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    try:
        models = {"bf16": checkpoint(args.bf16), "fp8": checkpoint(args.fp8), "nvfp4": checkpoint(args.nvfp4)}
        for repeat in range(1, args.repeats + 1):
            run(models, repeat)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
