# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
#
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

"""Real socket backpressure without loading a GPU runtime."""

import fcntl
import os
import resource
import threading
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from test.ci_system.ci_register import register_cuda_ci

import pytest

from tokenspeed.runtime.engine.bootstrap_pipe import send_bootstrap

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.parametrize("size", [10, 4 * 1024 * 1024])
def test_bootstrap_roundtrips_connection_wire_and_keeps_reply_channel(size):
    parent, child = Pipe()
    value = ("a" * size, {"rank": 1})

    def peer():
        assert child.recv() == value
        child.send({"status": "ready"})

    worker = threading.Thread(target=peer)
    worker.start()
    try:
        send_bootstrap(
            parent, ForkingPickler.dumps(value), timeout_s=5, stop_requested=None
        )
        assert parent.poll(5)
        assert parent.recv() == {"status": "ready"}
        assert os.get_blocking(parent.fileno())
    finally:
        parent.close()
        child.close()
        worker.join(timeout=5)
    assert not worker.is_alive()


@pytest.mark.parametrize("cancel", [False, True])
def test_stalled_bootstrap_is_bounded_and_interruptible(cancel):
    parent, child = Pipe()
    started = time.monotonic()
    try:
        with pytest.raises(InterruptedError if cancel else TimeoutError):
            send_bootstrap(
                parent,
                ForkingPickler.dumps("x" * (4 * 1024 * 1024)),
                timeout_s=0.2,
                stop_requested=(
                    (lambda: time.monotonic() - started >= 0.05) if cancel else None
                ),
            )
        assert time.monotonic() - started < 1
        assert os.get_blocking(parent.fileno())
    finally:
        parent.close()
        child.close()


def test_exited_bootstrap_reader_breaks_the_send():
    parent, child = Pipe()
    child.close()
    try:
        with pytest.raises(BrokenPipeError):
            send_bootstrap(parent, b"x", timeout_s=1, stop_requested=None)
    finally:
        parent.close()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected_without_writing(timeout):
    parent, child = Pipe()
    try:
        with pytest.raises(ValueError):
            send_bootstrap(parent, b"x", timeout_s=timeout, stop_requested=None)
        assert not child.poll()
    finally:
        parent.close()
        child.close()


@pytest.mark.parametrize("stalled", [False, True])
def test_bootstrap_supports_descriptors_above_select_limit(stalled):
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 1100:
        pytest.skip("requires descriptors above FD_SETSIZE")
    parent, child = Pipe()
    with Connection(fcntl.fcntl(parent.fileno(), fcntl.F_DUPFD, 1024)) as high:
        parent.close()
        try:
            if stalled:
                with pytest.raises(TimeoutError):
                    send_bootstrap(
                        high,
                        b"x" * (4 * 1024 * 1024),
                        timeout_s=0.1,
                        stop_requested=None,
                    )
            else:
                send_bootstrap(
                    high, memoryview(b"hello"), timeout_s=1, stop_requested=None
                )
                assert child.poll(1)
                assert child.recv_bytes() == b"hello"
            assert os.get_blocking(high.fileno())
        finally:
            child.close()
