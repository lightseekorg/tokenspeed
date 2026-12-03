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

"""Validate bounded ROCprofiler attachment before profiling the full server."""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def workload(output: Path) -> None:
    import torch
    from minimax_amd_profiler_workload import add

    if torch.cuda.device_count() != 8:
        raise RuntimeError("Expected the reserved eight-GPU host")
    for rank in range(8):
        free, total = torch.cuda.mem_get_info(rank)
        if total - free >= 2 * 1024**3:
            raise RuntimeError(f"GPU {rank} is occupied; refusing the probe")
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn_like(a)
    torch.testing.assert_close(add(a, b), a + b)
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    (output / "ready").write_text(str(os.getpid()))
    deadline = time.monotonic() + 90
    while running and time.monotonic() < deadline:
        for _ in range(20):
            torch.mm(a, b)
            add(a, b)
        torch.cuda.synchronize()
        time.sleep(0.01)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.child:
        workload(args.output)
        return
    ready = args.output / "ready"
    ready.unlink(missing_ok=True)
    with (args.output / "workload.log").open("w") as log:
        child = subprocess.Popen(
            [sys.executable, __file__, "--child", "--output", str(args.output)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, ROCP_TOOL_ATTACH="1"),
        )
        try:
            deadline = time.monotonic() + 60
            while not ready.exists():
                if child.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Probe workload failed or never became ready")
                time.sleep(0.2)
            command = [
                "rocprofv3",
                "--kernel-trace",
                "--output-format",
                "csv",
                "--output-directory",
                str(args.output / "capture"),
                "--pid",
                str(child.pid),
                "--attach-duration-msec",
                "5000",
                "--attach-sync-output",
                "true",
            ]
            print(json.dumps({"command": command}), flush=True)
            subprocess.run(command, check=True, timeout=30)
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
    rows = []
    paths = sorted((args.output / "capture").rglob("*kernel*trace.csv"))
    for path in paths:
        with path.open() as file:
            rows.extend(csv.DictReader(file))
    report = {
        "files": [str(p) for p in paths],
        "kernel_rows": len(rows),
        "examples": rows[:2],
    }
    (args.output / "attach-probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if not rows:
        raise RuntimeError("ROCprofiler attachment captured no GPU kernel rows")


if __name__ == "__main__":
    main()
