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

import multiprocessing as mp
from collections.abc import Callable, Sequence
from multiprocessing import connection
from multiprocessing.connection import Connection
from typing import Any


def receive_ready_messages(
    readers: Sequence[Connection], procs: Sequence[mp.Process]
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

    Returns:
        The messages, in the order of ``readers``.

    Raises:
        RuntimeError: A process exited before every reader got its message,
            including one that had already reported, or closed its pipe
            while cleanup still runs: its peers may be waiting on it.
    """
    return _receive_ready_messages(readers, procs, check_wait=None)


def receive_ready_messages_checked(
    readers: Sequence[Connection],
    procs: Sequence[mp.Process],
    *,
    check_wait: Callable[[], None],
) -> list[Any]:
    """Receive startup messages, checking cancellation at most 0.1s apart.

    The check may raise to hand cleanup back to the launcher. It never
    terminates a process or changes a readiness message.
    """
    return _receive_ready_messages(readers, procs, check_wait=check_wait)


def _receive_ready_messages(
    readers: Sequence[Connection],
    procs: Sequence[mp.Process],
    *,
    check_wait: Callable[[], None] | None,
) -> list[Any]:
    messages: list[Any] = [None] * len(readers)
    reader_indices = {reader: index for index, reader in enumerate(readers)}
    pending = set(readers)
    sentinels = {proc.sentinel: index for index, proc in enumerate(procs)}
    while True:
        if check_wait is not None:
            check_wait()
        if not pending:
            return messages
        ready = connection.wait(
            [*reader_indices, *sentinels],
            timeout=0.1 if check_wait is not None else None,
        )
        if check_wait is not None:
            check_wait()
        for reader in [obj for obj in ready if obj in reader_indices]:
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
        for index in [sentinels[obj] for obj in ready if obj in sentinels]:
            _raise_process_died(procs, index)


def _raise_process_died(procs: Sequence[mp.Process], index: int) -> None:
    proc = procs[index]
    raise RuntimeError(
        f"Scheduler process {index} (pid {proc.pid}) exited or closed its "
        f"ready pipe before startup finished (exit code {proc.exitcode}). "
        "Please check if there are relevant logs."
    )
