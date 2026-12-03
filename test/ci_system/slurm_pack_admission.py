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

"""Bound opportunistic GB300 packs across all dispatcher jobs."""

import contextlib
import fcntl
import re
import signal
import subprocess
import time
from pathlib import Path

BORROW_COMMENT = "tokenspeed-ut-pack-gb300"
BORROW_NODE_LIMIT = 2


@contextlib.contextmanager
def gb300_pack_slot(artifact_root: Path):
    # Every GB300 dispatcher uses the same shared artifact root. Keep admission
    # locked through sbatch acknowledgement; pending and completing jobs count
    # too, including jobs whose dispatcher exited unexpectedly.
    artifact_root.mkdir(parents=True, exist_ok=True)
    with (artifact_root / "ut-pack-gb300.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = subprocess.run(
            ["squeue", "--noheader", "--states=all", "--format=%k|%D|%T"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        nodes = 0
        for row in rows:
            comment, count, state = row.strip().split("|", 2)
            if comment == BORROW_COMMENT and state not in {
                "BOOT_FAIL",
                "CANCELLED",
                "COMPLETED",
                "DEADLINE",
                "FAILED",
                "NODE_FAIL",
                "OUT_OF_MEMORY",
                "PREEMPTED",
                "TIMEOUT",
            }:
                nodes += int(count)
        yield nodes < BORROW_NODE_LIMIT


def job_state(job_id: str) -> str:
    result = subprocess.run(
        ["scontrol", "show", "job", "-o", job_id],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"(?:^|\s)JobState=(\S+)", result.stdout)
    if match is None:
        raise ValueError(f"missing state for Slurm job {job_id}")
    return match[1]


def pack_started(job_id: str, run_root: Path, *, timeout: float) -> bool:
    """Withdraw only a never-started borrow if idle capacity was lost in a race."""
    previous_handlers = {}

    def cancel(signum, _frame):
        subprocess.run(["scancel", job_id], check=False)
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, cancel)
    try:
        deadline = time.monotonic() + timeout
        while job_state(job_id) == "PENDING":
            if time.monotonic() >= deadline:
                # Slurm applies this state filter atomically. If the job started
                # meanwhile, leave it running and never execute it on GB200 too.
                subprocess.run(["scancel", "--state=PENDING", job_id], check=True)
                state = job_state(job_id)
                if state == "CANCELLED":
                    return (run_root / job_id / "started").exists()
                if state == "PENDING":
                    raise ValueError(
                        f"Slurm job {job_id} is still pending after cancellation"
                    )
                return True
            time.sleep(1)
        return True
    except Exception:
        # A failed scheduler query must not strand an unobserved borrowed job.
        subprocess.run(["scancel", job_id], check=False)
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
