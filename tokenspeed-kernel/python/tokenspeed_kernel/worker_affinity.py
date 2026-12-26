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
import threading
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

AFFINITY_SWITCH = "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY"
# Off by default: gives each rank's forward thread a physical core of its own.
FORWARD_CORE_SWITCH = "TOKENSPEED_EXCLUSIVE_FORWARD_CORE"

_CPU_ROOT = Path("/sys/devices/system/cpu")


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


def physical_cores(cpus: set[int]) -> list[tuple[int, ...]]:
    """Group ``cpus`` by physical core, in the order of each core's first CPU."""
    cores = set()
    for cpu in cpus:
        siblings = _CPU_ROOT / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        cores.add(tuple(sorted(parse_cpu_list(siblings.read_text()) & cpus)))
    return sorted(cores)


def claim_forward_core(worker_index: int) -> tuple[int, ...] | None:
    """Give the calling thread a physical core no other thread of this process uses.

    A rank's forward thread issues every kernel of an eager forward, so its
    speed bounds a host-bound prefill and, through the collectives, every
    other rank; a busy SMT sibling slows a Python thread about 1.7x. With
    ``TOKENSPEED_EXCLUSIVE_FORWARD_CORE`` on, the calling thread takes core
    ``worker_index`` (modulo the count) of its allowed CPUs (the rank's CPU
    slice), and every other thread of the process drops that core from its
    mask, so the threads they start later stay off it too.

    Args:
        worker_index: The worker's local device index; workers that share one
            CPU mask take different cores.

    Returns:
        The CPUs of the claimed core, or None when the switch is off or the
        calling thread may run on fewer than two physical cores.
    """
    raw = os.getenv(FORWARD_CORE_SWITCH, "false").lower()
    if raw not in ("true", "1", "yes", "y"):
        if raw not in ("false", "0", "no", "n"):
            warnings.warn(
                f'Invalid value for {FORWARD_CORE_SWITCH}: "{raw}" is not a valid '
                'boolean value, using default "False"',
                stacklevel=2,
            )
        return None
    cores = physical_cores(os.sched_getaffinity(0))
    if len(cores) < 2:
        logger.warning(
            f"The forward thread may run on {len(cores)} physical core(s); "
            "it shares them with the worker's other threads"
        )
        return None
    core = set(cores[worker_index % len(cores)])
    me = threading.get_native_id()
    for task in os.listdir("/proc/self/task"):
        thread = int(task)
        if thread == me:
            continue
        try:
            mask = os.sched_getaffinity(thread)
            # A thread pinned inside the core keeps its own placement.
            if mask - core and mask & core:
                os.sched_setaffinity(thread, mask - core)
        except ProcessLookupError:
            continue  # The thread exited meanwhile.
    os.sched_setaffinity(0, core)
    logger.info(
        f"Forward thread of worker {worker_index} runs alone on CPUs {sorted(core)}"
    )
    return tuple(sorted(core))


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
