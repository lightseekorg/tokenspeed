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

"""Rank processes that stay up across a test module's cases.

Starting ranks costs seconds before a case runs: the interpreter, runtime
imports, CUDA contexts, the process group, and compiling or loading every
kernel the case launches. Cases that share one process-group setup start their
ranks once and run on them in turn. A case with another world size, or after a
failed case, starts new ranks: after a failure a peer may still wait in a
collective.
"""

import atexit
import gc
import pickle
import queue
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.multiprocessing as mp


def file_rendezvous() -> str:
    """Returns a fresh ``file://`` init method for one group of spawned ranks.

    A TCP port probed and released before the ranks start can be taken by
    another process first; a new file cannot.
    """
    path = tempfile.mkdtemp(prefix="rendezvous-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return f"file://{path}/store"


def _serve(
    rank: int, world_size: int, setup: Callable, rendezvous: str, inbox, outbox
) -> None:
    try:
        setup(rank, world_size, rendezvous)
    except BaseException:
        outbox.put((rank, traceback.format_exc()))
        return
    outbox.put((rank, None))
    while (task := inbox.get()) is not None:
        case, args = task
        try:
            case(rank, *args)
            gc.collect()
        except BaseException:
            outbox.put((rank, traceback.format_exc()))
            return
        outbox.put((rank, None))
    dist.destroy_process_group()


class RankWorkers:
    """Runs test cases on rank processes kept between cases.

    ``setup(rank, world_size, rendezvous)`` runs first on each new rank and
    initializes the process group from the ``file://`` rendezvous it is given.
    ``run(world_size, case, *args)`` calls ``case(rank, *args)`` on every rank
    and raises with each failed rank's traceback. ``setup`` and cases must be
    module-level functions, as for ``mp.spawn``.
    """

    def __init__(
        self,
        setup: Callable[[int, int, str], None],
        rendezvous_dir: Path,
        *,
        timeout_s: float,
    ):
        self.setup = setup
        self.rendezvous_dir = rendezvous_dir
        self.timeout_s = timeout_s
        self.starts = 0
        self.processes: list = []
        self.inboxes: list = []
        self.outbox = None

    def run(self, world_size: int, case: Callable, *args: Any) -> None:
        if self.processes and len(self.processes) != world_size:
            self.close()
        # Pickle here: the queue's feeder thread drops what fails to pickle.
        pickle.dumps((case, args))
        if not self.processes:
            self._start(world_size)
        for inbox in self.inboxes:
            inbox.put((case, args))
        self._wait(case.__name__)

    def close(self) -> None:
        for inbox in self.inboxes:
            inbox.put(None)
        for process in self.processes:
            process.join(timeout=60)
        self._stop()

    def _start(self, world_size: int) -> None:
        context = mp.get_context("spawn")
        self.starts += 1
        rendezvous = f"file://{self.rendezvous_dir / f'rendezvous-{self.starts}'}"
        self.outbox = context.Queue()
        self.inboxes = [context.Queue() for _ in range(world_size)]
        self.processes = [
            context.Process(
                target=_serve,
                args=(rank, world_size, self.setup, rendezvous, inbox, self.outbox),
            )
            for rank, inbox in enumerate(self.inboxes)
        ]
        for process in self.processes:
            process.start()
        self._wait(self.setup.__name__)

    def _wait(self, step: str) -> None:
        deadline = time.monotonic() + self.timeout_s
        pending = set(range(len(self.processes)))
        failures = {}
        while pending and not failures:
            try:
                rank, failure = self.outbox.get(timeout=1)
            except queue.Empty:
                exited = [
                    rank for rank in pending if not self.processes[rank].is_alive()
                ]
                for rank in exited:
                    failures[rank] = f"exited with code {self.processes[rank].exitcode}"
                if not exited and time.monotonic() > deadline:
                    failures = {rank: "timed out" for rank in pending}
                continue
            pending.discard(rank)
            if failure is not None:
                failures[rank] = failure
        if failures:
            # A peer may still wait in a collective the failed rank left.
            self._stop()
            raise AssertionError(
                "\n".join(
                    f"rank {rank} failed in {step}:\n{failure}"
                    for rank, failure in sorted(failures.items())
                )
            )

    def _stop(self) -> None:
        if self.outbox is None:
            return
        for process in self.processes:
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
        for channel in [*self.inboxes, self.outbox]:
            channel.close()
            # A killed rank leaves its inbox unread; exiting must not wait to flush it.
            channel.cancel_join_thread()
        self.processes, self.inboxes, self.outbox = [], [], None
