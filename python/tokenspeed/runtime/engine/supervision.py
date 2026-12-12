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

"""Bounded supervision of the native rank processes owned by a launcher."""

import logging
import time
from collections.abc import Callable
from multiprocessing.connection import wait
from typing import Protocol

logger = logging.getLogger(__name__)


class SupervisedProcess(Protocol):
    """The process handle shared by Python children and native host children."""

    @property
    def pid(self) -> int | None: ...

    @property
    def exitcode(self) -> int | None: ...

    @property
    def sentinel(self) -> int: ...

    def join(self, timeout: float | None = None) -> None: ...


def join_processes(procs: list[SupervisedProcess], *, timeout_s: float) -> None:
    """Reap the owned processes using one total wait budget."""
    deadline = time.monotonic() + timeout_s
    for proc in procs:
        proc.join(timeout=max(0.0, deadline - time.monotonic()))


def supervise_schedulers(
    procs: list[SupervisedProcess],
    terminate: Callable[[], None],
    terminate_requested_at: list[float],
    *,
    exit_grace_s: float,
) -> bool:
    """Watch all ranks together; leave overdue processes for the owner's kill.

    A failed rank requests termination of its peers. The grace period starts
    at the first termination request, including a request made by a signal
    handler while waiting for an exit.
    """
    failed = False
    alive = list(procs)
    while alive:
        for proc in list(alive):
            code = proc.exitcode
            if code is None:
                continue
            proc.join(timeout=0)
            alive.remove(proc)
            if code == 0:
                logger.info("scheduler %s exited with code %s", proc.pid, code)
            else:
                logger.error(
                    "scheduler %s exited with code %s; terminating the remaining "
                    "scheduler(s)",
                    proc.pid,
                    code,
                )
                failed = True
                terminate()
        if not alive:
            break
        # The signal handler can set the timestamp during wait(). A short
        # shared poll bounds that reaction without a wait per rank.
        timeout = 0.1
        if terminate_requested_at:
            remaining = terminate_requested_at[0] + exit_grace_s - time.monotonic()
            if remaining <= 0:
                logger.error(
                    "%s scheduler(s) still running %gs after termination; killing them",
                    len(alive),
                    exit_grace_s,
                )
                return True
            timeout = min(timeout, remaining)
        wait([proc.sentinel for proc in alive], timeout=timeout)
    return failed
