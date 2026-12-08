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

import os
import signal
import subprocess
import sys
import time

# CI registration is parsed without importing the test module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=3, suite="runtime-1gpu")

from tokenspeed.runtime.entrypoints.process_shutdown import (  # noqa: E402
    SchedulerShutdown,
)


def _worker():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(30)"],
        start_new_session=True,
    )
    return process


class _Process:
    """Adapt a real subprocess to the launcher process interface."""

    def __init__(self, process):
        self.process = process

    @property
    def pid(self):
        return self.process.pid

    def is_alive(self):
        return self.process.poll() is None

    def terminate(self):
        self.process.terminate()


def test_failure_signal_reentry_does_not_repeat_shutdown_or_lose_failure():
    process = _worker()
    managed = _Process(process)

    def clock():
        for _ in range(3):
            signal.raise_signal(signal.SIGUSR1)
        return 17.0

    shutdown = SchedulerShutdown([managed], [], clock=clock)
    previous = signal.signal(signal.SIGUSR1, shutdown)
    try:
        # Child-failure notifications reenter an ordinary termination request.
        shutdown(signal.SIGTERM, None)
        process.wait(timeout=3)
        assert shutdown.child_failed
        assert shutdown.terminate_requested_at == [17.0]
    finally:
        signal.signal(signal.SIGUSR1, previous)
        if process.poll() is None:
            process.kill()
        process.wait(timeout=3)


def test_later_cleanup_stops_a_rank_added_after_the_first_signal():
    processes = []
    shutdown = SchedulerShutdown(processes, [], clock=time.monotonic)
    shutdown(signal.SIGTERM, None)
    first_request = list(shutdown.terminate_requested_at)
    process = _worker()
    processes.append(_Process(process))
    try:
        shutdown.terminate()
        process.wait(timeout=3)
        assert not shutdown.child_failed
        assert shutdown.terminate_requested_at == first_request
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=3)


def test_a_later_failure_is_retained_after_normal_termination():
    shutdown = SchedulerShutdown([], [], clock=time.monotonic)
    shutdown(signal.SIGINT, None)
    first_request = list(shutdown.terminate_requested_at)
    shutdown(signal.SIGUSR1, None)
    assert shutdown.child_failed
    assert shutdown.terminate_requested_at == first_request
