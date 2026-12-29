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

"""Interruptible transfer of multiprocessing bootstrap frames on POSIX sockets."""

import os
import selectors
import socket
import struct
import time
from collections.abc import Callable
from multiprocessing.connection import Connection


def send_bootstrap(
    connection: Connection,
    payload: bytes | memoryview,
    *,
    timeout_s: float,
    stop_requested: Callable[[], bool] | None,
) -> None:
    """Send a serialized launch message with a deadline and optional cancellation.

    The payload uses Connection.send_bytes framing so the child can use recv().
    No other reader or writer may use this connection until this call returns.
    The original descriptor remains owned by the caller and returns to blocking
    mode even after a partial send fails; that failed connection must be closed.
    """
    if not 0 < timeout_s < float("inf"):
        raise ValueError("bootstrap send timeout must be finite and positive")
    size = len(payload)
    header = (
        struct.pack("!i", size) if size <= 0x7FFFFFFF else struct.pack("!iQ", -1, size)
    )
    deadline = time.monotonic() + timeout_s
    # Duplicating owns the socket wrapper without transferring the Connection's fd.
    with (
        socket.socket(fileno=os.dup(connection.fileno())) as writer,
        selectors.DefaultSelector() as selector,
    ):
        selector.register(writer, selectors.EVENT_WRITE)
        writer.setblocking(False)
        try:
            for frame in (header, payload):
                pending = memoryview(frame)
                while pending:
                    if stop_requested is not None and stop_requested():
                        raise InterruptedError(
                            "rank bootstrap cancelled by launcher shutdown"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"rank did not read bootstrap within {timeout_s:g}s"
                        )
                    if not selector.select(min(remaining, 0.1)):
                        continue
                    try:
                        sent = writer.send(pending)
                    except BlockingIOError:
                        continue
                    if sent == 0:
                        raise BrokenPipeError("rank closed its bootstrap socket")
                    pending = pending[sent:]
        finally:
            writer.setblocking(True)
