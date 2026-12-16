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
from typing import NamedTuple

from tokenspeed_kernel.worker_affinity import (
    AFFINITY_SWITCH,
    affinity_enabled,
    affinity_for_spawn,
)

logger = logging.getLogger(__name__)


class WorkerPlacement(NamedTuple):
    """A device's NUMA-local CPUs and host NUMA node (None when it reports
    none), as the worker's own device order sees them."""

    cpus: tuple[int, ...]
    numa_node: int | None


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


def _read_placements(
    device_ids: tuple[int, ...], *, stop_requested: Callable[[], bool] | None = None
) -> dict[int, WorkerPlacement]:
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
            probed = json.loads(result.read_text())
    except InterruptedError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"CUDA worker affinity probe unavailable: {exc}")
        return {}
    if not probed["cpus"]:
        return {}
    return {
        i: WorkerPlacement(tuple(cpus), node)
        for i, cpus, node in zip(
            device_ids, probed["cpus"], probed["nodes"], strict=True
        )
        if cpus
    }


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


def launcher_cpus_unrestricted() -> bool:
    """Whether this thread may run on every online CPU: no taskset or cpuset
    restricts the launcher."""
    count = os.cpu_count()
    if count is None or not hasattr(os, "sched_getaffinity"):
        return False
    all_cpus = set(range(count))
    # musl can report the thread's allowed CPU count for _SC_NPROCESSORS_ONLN.
    # A taskset such as 0-1 must not look like an unrestricted two-CPU host.
    return os.sched_getaffinity(0) == all_cpus and all_cpus == _online_cpus()


def prepare_nvidia_worker_affinity(
    device_ids: tuple[int, ...], *, stop_requested: Callable[[], bool] | None = None
) -> Callable[[int], AbstractContextManager[int | None]] | None:
    if not affinity_enabled(AFFINITY_SWITCH):
        return None
    # Keep the historical NVIDIA opt-out for a taskset or cpuset restriction.
    if not launcher_cpus_unrestricted():
        return None
    all_cpus = set(range(os.cpu_count()))
    placements = _read_placements(device_ids, stop_requested=stop_requested)
    if not placements:
        return None
    unknown = [i for i, placement in placements.items() if placement.numa_node is None]
    if unknown:
        logger.info(
            f"GPUs {unknown} report no host NUMA node: their workers start on "
            "NUMA-local CPUs without a memory bind"
        )

    @contextmanager
    def bind(device_id: int):
        # Yields the device's host NUMA node for the spawn's memory policy, or None.
        placement = placements.get(device_id)
        previous = os.sched_getaffinity(0)
        if (
            placement is None
            or previous != all_cpus
            or not previous.issuperset(placement.cpus)
        ):
            yield None
            return
        with affinity_for_spawn(placement.cpus):
            logger.info(
                f"Launching worker for GPU {device_id} on NUMA-local CPUs {placement.cpus}"
            )
            yield placement.numa_node

    return bind


if __name__ == "__main__":
    from tokenspeed_kernel.host_memory import host_numa_node
    from tokenspeed_kernel.platform import _detect_cuda_numa_cpu_affinity

    device_ids = tuple(map(int, sys.argv[2:]))
    cpus = _detect_cuda_numa_cpu_affinity(device_ids)
    # One enumeration under the worker's device order: CPUs and node agree.
    nodes = [host_numa_node(i) if mask else None for i, mask in zip(device_ids, cpus)]
    Path(sys.argv[1]).write_text(json.dumps({"cpus": cpus, "nodes": nodes}))
