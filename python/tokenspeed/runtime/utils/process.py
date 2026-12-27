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

"""Process and signal helpers."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from multiprocessing import connection
from multiprocessing.connection import Connection
from typing import Any

import psutil

_process_shutdown_started = False

_PR_SET_PDEATHSIG = 1
_PR_SET_THP_DISABLE = 41
_PR_GET_THP_DISABLE = 42

if sys.platform.startswith("linux"):
    # Bound once so a post-fork child (a ``preexec_fn``) only calls prctl.
    _libc = ctypes.CDLL(None, use_errno=True)


def begin_process_shutdown() -> bool:
    """Latch owner cleanup, returning whether this is the first shutdown request.

    Failure and termination callbacks share this latch so a second worker's
    notification cannot interrupt cleanup already unwinding the process.
    """
    global _process_shutdown_started
    if _process_shutdown_started:
        return False
    _process_shutdown_started = True
    return True


def register_child_failure_signals():
    """Unwind once to the launcher that owns cleanup after a child failure."""
    global _process_shutdown_started
    _process_shutdown_started = False

    def signal_handler(sig, frame):
        if begin_process_shutdown():
            raise SystemExit(1)

    signal.signal(signal.SIGUSR1, signal_handler)
    signal.signal(signal.SIGQUIT, signal_handler)


def kill_process_tree(
    parent_pid, include_parent: bool = True, skip_pid: int | None = None
):
    """Kill the target process and all of its child processes."""
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)

    if parent_pid is None:
        parent_pid = os.getpid()
        include_parent = False

    try:
        itself = psutil.Process(parent_pid)
    except psutil.NoSuchProcess:
        return

    children = itself.children(recursive=True)
    for child in children:
        if child.pid == skip_pid:
            continue
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass

    if include_parent:
        try:
            if parent_pid == os.getpid():
                itself.kill()
                sys.exit(0)

            itself.kill()
            itself.send_signal(signal.SIGQUIT)
        except psutil.NoSuchProcess:
            pass


def set_thp_disabled(state: int) -> int:
    """Set whether the kernel gives this process no new transparent huge pages.

    Applies to all threads. Existing huge pages stay. Linux only.

    Args:
        state: 0 for no limit, 1 to disable them, or a returned state.

    Returns:
        The previous state. Linux 6.18+ adds flags to it above bit 0.
    """
    previous = _libc.prctl(_PR_GET_THP_DISABLE, 0, 0, 0, 0)
    if (
        previous < 0
        or _libc.prctl(_PR_SET_THP_DISABLE, state & 1, state & ~1, 0, 0) != 0
    ):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return previous


def set_parent_death_signal(parent_pid: int) -> None:
    """Ask the kernel to SIGKILL this process when ``parent_pid`` dies.

    The kernel sends SIGKILL even when the parent itself was SIGKILLed.
    Linux only; elsewhere this does nothing. The signal follows the parent
    *thread* this process was started from, so start the process from a
    thread that lives as long as the parent needs it.
    """
    if not sys.platform.startswith("linux"):
        return
    if _libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    # The parent may have died before the signal was set up.
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def run_with_parent_death_signal(parent_pid: int, target: Callable, *args):
    """Run ``target(*args)`` in a process that is killed when its parent dies.

    Meant as a ``multiprocessing.Process`` target, with ``parent_pid`` the
    parent's ``os.getpid()``; see ``set_parent_death_signal``. Elsewhere
    than Linux ``target`` just runs.
    """
    set_parent_death_signal(parent_pid)
    return target(*args)


def start_process_with_ready_pipe(
    target: Callable[..., None],
    args: tuple,
    start_context: AbstractContextManager,
) -> tuple[mp.Process, Connection]:
    """Start ``target(*args, writer)`` and return it with the pipe's read end.

    The child reports readiness by sending on ``writer``. The parent closes
    its own copy of ``writer`` once the child has started, so ``recv()`` on
    the returned reader raises ``EOFError`` if the child dies first (e.g. it
    is OOM-killed) instead of blocking forever.

    Args:
        target: The child process entry point.
        args: Positional arguments passed before ``writer``.
        start_context: Entered around ``Process.start()``.

    Returns:
        The started process and the read end of its pipe.
    """
    reader, writer = mp.Pipe(duplex=False)
    proc = mp.Process(target=target, args=(*args, writer))
    with start_context:
        proc.start()
    writer.close()
    return proc, reader


_READY_WAIT_POLL_S = 0.2


def receive_ready_messages(
    readers: Sequence[Connection],
    procs: Sequence[mp.Process],
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> list[Any]:
    """Receive one message per reader, failing when any child exits or closes its pipe.

    ``readers[i]`` is the ready pipe of ``procs[i]``. Waiting on every pipe
    and every process at once matters with several ranks: when one rank is
    killed, the others can block in a collective and never report, so
    waiting on their pipes alone would hang.

    Detection never waits for cleanup or terminates workers. The launcher
    owns shutdown of the process tree.

    Args:
        readers: The read ends from ``start_process_with_ready_pipe``.
        procs: The processes, in the same order.
        stop_requested: Optional predicate checked while waiting. Returning
            True interrupts readiness detection and leaves cleanup to the
            caller.

    Returns:
        The messages, in the order of ``readers``.

    Raises:
        InterruptedError: ``stop_requested`` returned True during startup.
        RuntimeError: A process exited before every reader got its message,
            including one that had already reported, or closed its pipe
            while cleanup still runs: its peers may be waiting on it.
    """
    messages: list[Any] = [None] * len(readers)
    reader_indices = {reader: index for index, reader in enumerate(readers)}
    pending = set(readers)
    sentinels = {proc.sentinel: index for index, proc in enumerate(procs)}
    waitables: list[Connection | int] = [*reader_indices, *sentinels]
    poll_timeout = _READY_WAIT_POLL_S if stop_requested is not None else None
    while True:
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Scheduler startup interrupted by shutdown request")
        if not pending:
            return messages
        ready = connection.wait(waitables, timeout=poll_timeout)
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Scheduler startup interrupted by shutdown request")
        for reader in ready:
            if not isinstance(reader, Connection):
                continue
            index = reader_indices[reader]
            try:
                message = reader.recv()
            except EOFError:
                _raise_process_died(procs, index)
            if reader not in pending:
                raise RuntimeError(
                    f"Scheduler process {index} reported readiness twice"
                )
            messages[index] = message
            pending.remove(reader)
        for obj in ready:
            if isinstance(obj, int):
                _raise_process_died(procs, sentinels[obj])


def _raise_process_died(procs: Sequence[mp.Process], index: int) -> None:
    proc = procs[index]
    raise RuntimeError(
        f"Scheduler process {index} (pid {proc.pid}) exited or closed its "
        f"ready pipe before startup finished (exit code {proc.exitcode}). "
        "Please check if there are relevant logs."
    )
