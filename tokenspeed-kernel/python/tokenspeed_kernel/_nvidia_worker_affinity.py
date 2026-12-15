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

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from tokenspeed_kernel.worker_affinity import (
    AFFINITY_SWITCH,
    affinity_enabled,
    affinity_for_spawn,
)

logger = logging.getLogger(__name__)


def _wait_for_probe(
    probe: subprocess.Popen, stop_requested: Callable[[], bool] | None
) -> int:
    timeout_s = 60
    if stop_requested is None:
        return probe.wait(timeout=timeout_s)
    deadline = time.monotonic() + timeout_s
    while True:
        if stop_requested():
            raise InterruptedError("CUDA affinity probe cancelled by launcher shutdown")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(probe.args, timeout_s)
        try:
            return probe.wait(timeout=min(0.1, remaining))
        except subprocess.TimeoutExpired:
            continue


def _read_masks(
    device_ids: tuple[int, ...], *, stop_requested: Callable[[], bool] | None = None
) -> dict[int, tuple[int, ...]]:
    # A new interpreter sees the same device order as the upcoming exec, even
    # if an embedding launcher initialized CUDA under a different environment.
    try:
        with tempfile.TemporaryDirectory(prefix="tokenspeed-cuda-affinity-") as tmp:
            result = Path(tmp) / "cpus.json"
            command = [
                sys.executable,
                "-m",
                "tokenspeed_kernel._nvidia_worker_affinity",
                str(result),
                *map(str, device_ids),
            ]
            with subprocess.Popen(command) as probe:
                try:
                    status = _wait_for_probe(probe, stop_requested)
                except BaseException:
                    probe.kill()
                    raise  # Popen.__exit__ reaps the child before propagating.
                if status:
                    raise subprocess.CalledProcessError(status, command)
            masks = json.loads(result.read_text())
    except InterruptedError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"CUDA worker affinity probe unavailable: {exc}")
        return {}
    if not masks:
        return {}
    return {i: tuple(cpus) for i, cpus in zip(device_ids, masks, strict=True) if cpus}


def _online_cpus() -> set[int]:
    try:
        online = set()
        for span in (
            Path("/sys/devices/system/cpu/online").read_text().strip().split(",")
        ):
            first, _, last = span.partition("-")
            online.update(range(int(first), int(last or first) + 1))
        return online
    except (OSError, ValueError):
        # Preserve inherited placement when the host CPU set is unavailable.
        return set()


def prepare_nvidia_worker_affinity(
    device_ids: tuple[int, ...], *, stop_requested: Callable[[], bool] | None = None
) -> Callable[[int], AbstractContextManager[None]] | None:
    if not affinity_enabled(AFFINITY_SWITCH):
        return None
    # Keep the historical NVIDIA opt-out for a taskset or cpuset restriction.
    count = os.cpu_count()
    if count is None or not hasattr(os, "sched_getaffinity"):
        return None
    all_cpus = set(range(count))
    # musl can report the thread's allowed CPU count for _SC_NPROCESSORS_ONLN.
    # A taskset such as 0-1 must not look like an unrestricted two-CPU host.
    if os.sched_getaffinity(0) != all_cpus or all_cpus != _online_cpus():
        return None
    masks = _read_masks(device_ids, stop_requested=stop_requested)
    if not masks:
        return None

    @contextmanager
    def bind(device_id: int):
        cpus = masks.get(device_id)
        previous = os.sched_getaffinity(0)
        if not cpus or previous != all_cpus or not previous.issuperset(cpus):
            yield
            return
        with affinity_for_spawn(cpus):
            logger.info(
                f"Launching worker for GPU {device_id} on NUMA-local CPUs {cpus}"
            )
            yield

    return bind


if __name__ == "__main__":
    from tokenspeed_kernel.platform import _detect_cuda_numa_cpu_affinity

    device_ids = tuple(map(int, sys.argv[2:]))
    Path(sys.argv[1]).write_text(json.dumps(_detect_cuda_numa_cpu_affinity(device_ids)))
