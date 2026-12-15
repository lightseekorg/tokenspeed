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

"""Linux thread affinity shared by the accelerator launch policies."""

import os
import warnings
from contextlib import contextmanager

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
