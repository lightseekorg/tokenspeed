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

"""Real CPU child processes exercise detection and shared shutdown budgets."""

import multiprocessing as mp
import signal
import time
from contextlib import contextmanager
from test.ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.engine.supervision import join_processes, supervise_schedulers

register_cuda_ci(est_time=10, suite="runtime-1gpu", exclusive_group="process-groups")


def _child(ready, exit_code):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.send(True)
    ready.close()
    if exit_code is not None:
        raise SystemExit(exit_code)
    time.sleep(60)


@contextmanager
def _ranks(codes):
    ctx = mp.get_context("spawn")
    procs = []
    try:
        for code in codes:
            receiver, sender = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_child, args=(sender, code))
            proc.start()
            procs.append(proc)
            sender.close()
            try:
                assert receiver.poll(15), "rank did not start"
                assert receiver.recv()
            finally:
                receiver.close()
        yield procs
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
        join_processes(procs, timeout_s=5)
        for proc in procs:
            proc.close()


def test_failed_last_rank_is_not_delayed_by_healthy_ranks():
    with _ranks([None] * 4 + [7]) as procs:
        procs[-1].join(timeout=5)
        requested = []

        def terminate():
            if not requested:
                requested.append(time.monotonic())
            for proc in procs:
                if proc.is_alive():
                    proc.kill()

        started = time.monotonic()
        assert supervise_schedulers(procs, terminate, requested, exit_grace_s=1)
        assert requested[0] - started < 1.5
        assert all(not proc.is_alive() for proc in procs)


def test_termination_grace_is_shared_by_all_live_ranks():
    with _ranks([None] * 4) as procs:
        requested = [time.monotonic()]
        for proc in procs:
            proc.terminate()
        assert supervise_schedulers(procs, lambda: None, requested, exit_grace_s=0.2)
        assert time.monotonic() - requested[0] < 1.5
        assert all(proc.is_alive() for proc in procs)


def test_cleanup_join_budget_is_not_multiplied_by_rank_count():
    with _ranks([None] * 4) as procs:
        started = time.monotonic()
        join_processes(procs, timeout_s=0.2)
        assert time.monotonic() - started < 0.65
        assert all(proc.is_alive() for proc in procs)


def test_clean_exits_do_not_request_recovery():
    with _ranks([0, 0]) as procs:

        def unexpected_termination():
            raise AssertionError("clean ranks must not trigger recovery")

        assert not supervise_schedulers(
            procs, unexpected_termination, [], exit_grace_s=1
        )
