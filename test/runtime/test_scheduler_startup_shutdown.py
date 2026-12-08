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

import multiprocessing as mp
import os
import signal
import sys
import time

import pytest

# CI registration is parsed without importing the test module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=3, suite="runtime-1gpu")

from tokenspeed.runtime.entrypoints.process_shutdown import (  # noqa: E402
    SchedulerShutdown,
)
from tokenspeed.runtime.entrypoints.ready_messages import (  # noqa: E402
    receive_ready_messages_checked,
)


def _blocked_initialization(started, writer):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    started.set()
    time.sleep(30)


def _delayed_ready(writer):
    time.sleep(0.2)
    writer.send({"status": "ready"})
    time.sleep(30)


def test_termination_grace_applies_before_any_rank_reports_ready():
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    started = context.Event()
    process = context.Process(target=_blocked_initialization, args=(started, writer))
    process.start()
    writer.close()
    try:
        assert started.wait(5)
        shutdown = SchedulerShutdown([process], [], clock=time.monotonic)
        shutdown.terminate()
        before = time.monotonic()
        with pytest.raises(RuntimeError, match="shutdown grace"):
            receive_ready_messages_checked(
                [reader],
                [process],
                check_wait=lambda: shutdown.check_wait(exit_grace_s=0.1),
            )
        assert time.monotonic() - before < 1
        assert (
            process.is_alive()
        )  # The launcher retains process-tree cleanup ownership.
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=3)
        reader.close()


def test_startup_without_a_stop_is_not_limited_by_shutdown_grace():
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_delayed_ready, args=(writer,))
    process.start()
    writer.close()
    try:
        shutdown = SchedulerShutdown([process], [], clock=time.monotonic)
        messages = receive_ready_messages_checked(
            [reader],
            [process],
            check_wait=lambda: shutdown.check_wait(exit_grace_s=0.05),
        )
        assert messages == [{"status": "ready"}]
        assert shutdown.terminate_requested_at == []
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=3)
        reader.close()
