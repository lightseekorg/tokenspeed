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

"""Signal-safe state and reentry control for a node's scheduler shutdown."""

import contextlib
import signal
from collections.abc import Callable, Sequence
from types import FrameType
from typing import Protocol

import psutil


class _ManagedProcess(Protocol):
    @property
    def pid(self) -> int: ...

    def is_alive(self) -> bool: ...

    def terminate(self) -> None: ...


class SchedulerShutdown:
    def __init__(
        self,
        processes: Sequence[_ManagedProcess],
        descendants: list[psutil.Process],
        *,
        clock: Callable[[], float],
    ) -> None:
        self._processes = processes
        self._descendants = descendants
        self._clock = clock
        self._forwarding = False
        self.child_failed = False
        self.terminate_requested_at: list[float] = []

    def __call__(self, signum: int, _frame: FrameType | None) -> None:
        # Signals run on the interrupted Python thread. Event.set() can take
        # the very lock an earlier failure notification is holding.
        if signum == signal.SIGUSR1:
            self.child_failed = True
        self.terminate()

    def terminate(self) -> None:
        """Forward shutdown once at a time, retaining every failure notice.

        A later explicit cleanup still visits ranks added after the first
        signal; only a notification reentering this operation is deferred.
        """
        if self._forwarding:
            return
        self._forwarding = True
        try:
            if not self.terminate_requested_at:
                self.terminate_requested_at.append(self._clock())
            for process in self._processes:
                if process.is_alive():
                    with contextlib.suppress(psutil.NoSuchProcess):
                        self._descendants.extend(
                            psutil.Process(process.pid).children(recursive=True)
                        )
                    process.terminate()
        finally:
            self._forwarding = False

    def check_wait(self, *, exit_grace_s: float) -> None:
        """Hand startup back to its owner once requested shutdown expires."""
        if (
            self.terminate_requested_at
            and self._clock() - self.terminate_requested_at[0] > exit_grace_s
        ):
            raise RuntimeError(
                "Scheduler shutdown grace expired before startup completed"
            )
