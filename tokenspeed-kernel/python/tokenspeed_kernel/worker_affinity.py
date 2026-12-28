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

"""Linux thread affinity utilities for worker launch."""

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

AFFINITY_SWITCH = "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY"


def affinity_enabled(name: str) -> bool:
    """Read the named worker affinity switch, which defaults to enabled."""
    raw = os.getenv(name, "true").lower()
    if raw in ("false", "0", "no", "n"):
        return False
    if raw not in ("true", "1", "yes", "y"):
        warnings.warn(
            f'Invalid value for {name}: "{raw}" is not a valid boolean value, using default "True"',
            stacklevel=2,
        )
    return True


def parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux CPU list such as ``0-3,8``; an empty list is an empty set."""
    cpus = set()
    for span in filter(None, text.strip().split(",")):
        first, _, last = span.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def _wait_for_probe(
    probe: subprocess.Popen, stop_requested: Callable[[], bool] | None
) -> int:
    timeout_s = 60
    if stop_requested is None:
        return probe.wait(timeout=timeout_s)
    deadline = time.monotonic() + timeout_s
    while True:
        if stop_requested():
            raise InterruptedError("GPU affinity probe cancelled by launcher shutdown")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(probe.args, timeout_s)
        try:
            return probe.wait(timeout=min(0.1, remaining))
        except subprocess.TimeoutExpired:
            continue


def run_device_probe(
    module: str,
    device_ids: tuple[int, ...],
    *,
    stop_requested: Callable[[], bool] | None = None,
):
    """Run ``python -m module RESULT_PATH DEVICE_ID...`` and return its JSON result,
    or None when the probe fails.

    A new interpreter sees the same device order as the upcoming exec, even
    if an embedding launcher initialized the GPU runtime under a different
    environment.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="tokenspeed-gpu-affinity-") as tmp:
            result = Path(tmp) / "result.json"
            command = [sys.executable, "-m", module, str(result), *map(str, device_ids)]
            with subprocess.Popen(command) as probe:
                try:
                    status = _wait_for_probe(probe, stop_requested)
                except BaseException:
                    probe.kill()
                    raise  # Popen.__exit__ reaps the child before propagating.
                if status:
                    raise subprocess.CalledProcessError(status, command)
            return json.loads(result.read_text())
    except InterruptedError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"GPU worker affinity probe unavailable: {exc}")
        return None


@contextmanager
def affinity_for_spawn(cpus: tuple[int, ...]):
    """Narrow only the launching thread; fork/exec and new threads inherit it.

    Restore the launcher even when starting a child fails. No post-fork Python
    callback or rebinding of unrelated launcher threads is required.
    """
    previous = os.sched_getaffinity(0)
    if not cpus or not set(cpus).issubset(previous):
        raise RuntimeError(
            "Planned worker CPUs are no longer allowed by the launcher cpuset"
        )
    try:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != set(cpus):
            raise RuntimeError(
                "Kernel did not apply the complete worker CPU affinity mask"
            )
        yield
    finally:
        os.sched_setaffinity(0, previous)
        if os.sched_getaffinity(0) != previous:
            raise RuntimeError("Failed to restore launcher CPU affinity")
