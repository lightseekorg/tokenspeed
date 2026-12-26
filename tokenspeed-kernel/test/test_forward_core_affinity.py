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

"""A forward thread claims a physical core that the process's other threads leave."""

import os
import sys
import threading

import pytest
from tokenspeed_kernel import worker_affinity

if not sys.platform.startswith("linux"):
    pytest.skip("Linux thread affinity is required", allow_module_level=True)


@pytest.fixture
def restored_affinity():
    """Run in a thread whose mask, and its process's main mask, are restored."""
    allowed = os.sched_getaffinity(0)
    yield allowed
    os.sched_setaffinity(0, allowed)


def _in_thread(fn):
    result = []
    thread = threading.Thread(target=lambda: result.append(fn()))
    thread.start()
    thread.join()
    return result[0]


def test_forward_thread_runs_alone_on_its_core(monkeypatch, restored_affinity):
    cores = worker_affinity.physical_cores(restored_affinity)
    if len(cores) < 2:
        pytest.skip("two physical cores are required")
    monkeypatch.setenv(worker_affinity.FORWARD_CORE_SWITCH, "true")
    stop = threading.Event()
    started = threading.Event()
    helper_ids = []

    def helper():
        helper_ids.append(threading.get_native_id())
        started.set()
        stop.wait()

    helper_thread = threading.Thread(target=helper)
    helper_thread.start()
    started.wait()
    try:
        claimed, forward_mask = _in_thread(
            lambda: (
                worker_affinity.claim_forward_core(1),
                os.sched_getaffinity(0),
            )
        )
        core = set(cores[1])
        assert set(claimed) == core and forward_mask == core
        # Threads that existed, and threads they start later, leave the core.
        assert not os.sched_getaffinity(0) & core
        assert not os.sched_getaffinity(helper_ids[0]) & core
        assert not _in_thread(lambda: os.sched_getaffinity(0)) & core
        assert os.sched_getaffinity(0) == restored_affinity - core
    finally:
        stop.set()
        helper_thread.join()


def test_forward_core_switch_defaults_off(monkeypatch, restored_affinity):
    monkeypatch.delenv(worker_affinity.FORWARD_CORE_SWITCH, raising=False)
    claimed, mask = _in_thread(
        lambda: (worker_affinity.claim_forward_core(0), os.sched_getaffinity(0))
    )
    assert claimed is None
    assert mask == restored_affinity
    assert os.sched_getaffinity(0) == restored_affinity
