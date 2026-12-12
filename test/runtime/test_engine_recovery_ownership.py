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

"""A failed launch must release only the ranks it owns before replacement."""

import contextlib
import errno
import multiprocessing
import os
import resource
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from tokenspeed.runtime.engine.rust_host import start_rust_host
from tokenspeed.runtime.entrypoints import engine
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="runtime-1gpu")


def _host(path):
    path.write_text(f"#!{sys.executable}\n" + """
import sys,time
from multiprocessing.connection import Connection
args=dict(zip(sys.argv[1::2],sys.argv[2::2]))
connection=Connection(int(args['--control-fd']))
connection.recv()
connection.send({'status':'ready'})
time.sleep(60)
""")
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize("encode", [False, True])
def test_partial_launch_closes_prior_rank_and_pipe(tmp_path, monkeypatch, encode):
    binary = _host(tmp_path / "host")
    monkeypatch.setattr(engine, "host_binary", lambda: binary)
    owned = []

    def start(binary, args, *rest, **kwargs):
        # Real child and control pipe; only GPU execution is substituted.
        if args.mapping.rank == 1:
            binary = str(tmp_path / "missing-host")
        proc, pipe = start_rust_host(binary, args, *rest, **kwargs)
        owned.append((proc, pipe))
        return proc, pipe

    monkeypatch.setattr(engine, "start_rust_host", start)
    args = ServerArgs(
        model="unused",
        device="cpu",
        world_size=2,
        nprocs_per_node=2,
        attn_tp_size=2,
        disaggregation_mode="encode" if encode else "null",
    )
    healthy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        launch = engine._start_encode_ranks if encode else engine._start_ranks
        with pytest.raises(FileNotFoundError):
            launch(args, PortArgs.init_new(args), None, True)
        assert len(owned) == 1
        assert not owned[0][0].is_alive()
        assert owned[0][1].closed
        assert healthy.poll() is None
    finally:
        healthy.terminate()
        healthy.wait(timeout=5)
        for proc, pipe in owned:
            proc.kill()
            proc.join(timeout=5)
            pipe.close()


def test_failed_spawn_does_not_leak_descriptors(tmp_path):
    args = ServerArgs(model="unused", device="cpu")
    args.mapping.rank = 0
    ports = PortArgs.init_new(args)
    before = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(8):
        with pytest.raises(FileNotFoundError):
            start_rust_host(
                str(tmp_path / "missing"),
                args,
                ports,
                contextlib.nullcontext(),
                None,
                True,
            )
    assert len(list(Path("/proc/self/fd").iterdir())) == before


def test_failed_bootstrap_serialization_leaves_no_child(tmp_path):
    args = ServerArgs(model="unused", device="cpu")
    args.mapping.rank = 0
    ports = PortArgs.init_new(args)
    children = {p.pid for p in psutil.Process().children()}
    before = len(list(Path("/proc/self/fd").iterdir()))
    with pytest.raises((AttributeError, TypeError)):
        start_rust_host(
            _host(tmp_path / "host"),
            args,
            ports,
            contextlib.nullcontext(),
            lambda: None,
            True,
        )
    assert {p.pid for p in psutil.Process().children()} == children
    assert len(list(Path("/proc/self/fd").iterdir())) == before


def _check_bootstrap_peer_exit(args, ports):
    before = len(list(Path("/proc/self/fd").iterdir()))
    children = {p.pid for p in psutil.Process().children()}
    with pytest.raises(BrokenPipeError):
        start_rust_host(
            "/bin/false",
            args,
            ports,
            contextlib.nullcontext(),
            "x" * (4 * 1024 * 1024),
            True,
        )
    assert {p.pid for p in psutil.Process().children()} == children
    assert len(list(Path("/proc/self/fd").iterdir())) == before


def _check_sentinel_pipe_exhaustion(args, ports):
    before = len(list(Path("/proc/self/fd").iterdir()))
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = max(int(p.name) for p in Path("/proc/self/fd").iterdir()) + 32
    if limits[1] != resource.RLIM_INFINITY:
        limit = min(limit, limits[1])
    held = []
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, limits[1]))
        while True:
            try:
                held.append(os.open(os.devnull, os.O_RDONLY))
            except OSError as error:
                assert error.errno == errno.EMFILE
                break
        # Allow the control socketpair, but not the two sentinel descriptors.
        os.close(held.pop())
        os.close(held.pop())
        with pytest.raises(OSError) as error:
            start_rust_host(
                "/bin/false", args, ports, contextlib.nullcontext(), None, True
            )
        assert error.value.errno == errno.EMFILE
        # Retain the exception/traceback until after the descriptor check so GC
        # cannot disguise missing explicit cleanup of the socketpair.
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        for descriptor in held:
            os.close(descriptor)
    assert len(list(Path("/proc/self/fd").iterdir())) == before


@pytest.mark.parametrize(
    "check", [_check_bootstrap_peer_exit, _check_sentinel_pipe_exhaustion]
)
def test_bootstrap_failures_are_bounded_and_release_resources(check):
    # Isolate the descriptor limit and bound a regression that blocks send().
    # These checks use only real CPU processes/pipes and never initialize CUDA.
    # Build the arguments before forking: ServerArgs may query GPU memory
    # through torch, which fails in a child forked after CUDA init.
    args = ServerArgs(model="unused", device="cpu")
    args.mapping.rank = 0
    ports = PortArgs.init_new(args)
    child = multiprocessing.get_context("fork").Process(
        target=check, args=(args, ports)
    )
    child.start()
    try:
        child.join(timeout=10)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
        child.join(timeout=5)
        child.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_bootstrap_backpressure_reaps_the_partial_rank(tmp_path, cancel):
    import time

    binary = tmp_path / "silent-host"
    binary.write_text(f"#!{sys.executable}\nimport time; time.sleep(60)\n")
    binary.chmod(0o755)
    args = ServerArgs(model="unused", device="cpu", bootstrap_send_timeout_seconds=0.2)
    args.mapping.rank = 0
    ports = PortArgs.init_new(args)
    before = {proc.pid for proc in psutil.Process().children()}
    started = time.monotonic()
    with pytest.raises(InterruptedError if cancel else TimeoutError):
        start_rust_host(
            str(binary),
            args,
            ports,
            contextlib.nullcontext(),
            "x" * (4 * 1024 * 1024),
            False,
            stop_requested=(
                (lambda: time.monotonic() - started >= 0.05) if cancel else None
            ),
        )
    assert time.monotonic() - started < 3
    assert {proc.pid for proc in psutil.Process().children()} == before
