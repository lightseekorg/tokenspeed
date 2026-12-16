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

"""Launcher cleanup after real worker failures and termination signals.

The headless launcher (``launch_scheduler_headless``) owns its ranks'
process tree. These tests replace only the ranks it starts with real child
processes and check that a rank's failure signal, repeated signals, and a
normal exit each leave nothing running behind it.
"""

import contextlib
import io
import json
import logging
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time

import psutil
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.utils.network import (  # noqa: E402
    get_free_port,
    is_port_available,
)
from tokenspeed.runtime.utils.process import (  # noqa: E402
    register_child_failure_signals,
    start_process_with_ready_pipe,
)

_TIMEOUT_S = 60


@pytest.fixture(scope="module", autouse=True)
def _spawn_start_method():
    """Run this module's children on production's spawn start method.

    Several children import the engine stack inside the child; a forked child
    cannot re-initialize a parent's CUDA state on that import path, which is
    why production sets spawn in ``_set_envs_and_config``. These tests bypass
    that entry point, so set the same method here for the processes and events
    created in this module.
    Restore the previous method so other modules are unaffected.
    """
    previous = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    try:
        yield
    finally:
        mp.set_start_method(previous, force=True)


def _wait_for_termination(_launcher_ready, writer):
    writer.send({"status": "ready"})
    threading.Event().wait(_TIMEOUT_S * 10)


def _hold_port_until_terminated(port, _launcher_ready, writer):
    terminated = False

    def stop(signum, frame):
        nonlocal terminated
        terminated = True

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        signal.signal(signal.SIGTERM, stop)
        writer.send({"status": "ready"})
        deadline = time.monotonic() + _TIMEOUT_S * 3
        while not terminated and time.monotonic() < deadline:
            time.sleep(0.01)
        assert terminated, "the launcher did not send SIGTERM"


def _hold_port_before_ready(port, shutdown_signal, launcher_waiting, writer):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        assert launcher_waiting.wait(_TIMEOUT_S)
        os.kill(os.getppid(), shutdown_signal)
        # Keep both the listener and ready pipe open during cleanup.
        threading.Event().wait(_TIMEOUT_S * 10)


def _listen_on_restart(port, launcher_ready, writer):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        _report_and_exit(launcher_ready, writer)


def _report_and_exit(launcher_ready, writer):
    writer.send({"status": "ready"})
    assert launcher_ready.wait(_TIMEOUT_S)


def _raise_nested_failure_signal(proc):
    """Deliver a second SIGUSR1 while the first handler is still on the stack."""
    event_set = threading.Event.set.__code__
    notify_all = threading.Condition.notify_all.__code__
    terminate = type(proc).terminate.__code__
    delivered = False

    def deliver_second_signal(frame, event, arg):
        nonlocal delivered
        if delivered or event != "call":
            return
        # The old handler reached notify_all with Event.set's lock held.
        # With the bool, deliver at the rank's terminate call instead.
        event_lock_held = (
            frame.f_code is notify_all
            and frame.f_back is not None
            and frame.f_back.f_code is event_set
        )
        if event_lock_held or frame.f_code is terminate:
            delivered = True
            signal.raise_signal(signal.SIGUSR1)

    previous_profile = sys.getprofile()
    sys.setprofile(deliver_second_signal)
    try:
        signal.raise_signal(signal.SIGUSR1)
    finally:
        sys.setprofile(previous_profile)
    assert delivered, "the first SIGUSR1 handler never reached the injection point"


def _fail_after_ready(signals, launcher_ready, writer):
    """A rank that, once the launcher has read all readiness messages, fails the way
    ``ts-host`` does: it signals its launcher (SIGUSR1; SIGQUIT from its
    process-tree cleanup)."""
    writer.send({"status": "ready"})
    assert launcher_ready.wait(_TIMEOUT_S)
    for sig in signals:
        os.kill(os.getppid(), sig)
    threading.Event().wait(_TIMEOUT_S * 10)


class _SignalOnWrite(io.RawIOBase):
    """Deliver a real signal while BufferedWriter holds its non-reentrant lock."""

    def __init__(self, signum):
        super().__init__()
        self.signum = signum
        self.armed = False
        self.delivered = False

    def writable(self):
        return True

    def write(self, data):
        if self.armed and not self.delivered:
            self.delivered = True
            os.kill(os.getpid(), self.signum)
        return len(data)


def _run_launcher(
    workers,
    server_args,
    path,
    logging_signal,
    reenter_signal,
    during_startup,
    exit_grace_s,
    writer,
):
    """Run the headless launcher with its ranks replaced by ``workers``
    (``(target, args)`` each), with ``path`` first on ``sys.path``, and
    report how it ended and what of them it left running."""
    # Spawned processes and standalone relay subprocesses inherit this path.
    if path:
        sys.path[:0] = path
        existing = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [*path, existing] if existing else path
        )
    from tokenspeed.runtime.entrypoints import engine as engine_module
    from tokenspeed.runtime.utils.server_args import ServerArgs

    started = []
    launcher_ready = mp.Event()
    log_output = _SignalOnWrite(logging_signal) if logging_signal is not None else None
    supervise_schedulers = engine_module._supervise_schedulers
    receive_ready_messages = engine_module.receive_ready_messages

    def start_without_model(
        server_args, port_args, metrics_relay, parent_death_signal, *, stop_requested
    ):
        # Replace GPU/model loading only: the launcher's supervision, signal
        # handlers and process-tree shutdown are the real implementation.
        for target, args in workers:
            started.append(
                start_process_with_ready_pipe(
                    target, (*args, launcher_ready), contextlib.nullcontext()
                )
            )
        if log_output is not None:
            # Logger setup and signal registration are complete; interrupt the
            # next launcher log, while it reports its workers' readiness.
            log_output.armed = True
        return [proc for proc, _ in started], [reader for _, reader in started]

    def supervise_ready_workers(procs, *args, **kwargs):
        # The launcher has consumed every readiness message at this point.
        launcher_ready.set()
        if reenter_signal:
            _raise_nested_failure_signal(procs[0])
        return supervise_schedulers(procs, *args, **kwargs)

    def receive_starting_workers(*args, **kwargs):
        if during_startup:
            launcher_ready.set()
        return receive_ready_messages(*args, **kwargs)

    try:
        with contextlib.ExitStack() as resources, pytest.MonkeyPatch.context() as patch:
            if log_output is not None:
                stream = resources.enter_context(
                    io.TextIOWrapper(io.BufferedWriter(log_output), line_buffering=True)
                )
                patch.setattr(sys, "stderr", stream)
                for handler in engine_module.logger.handlers:
                    if isinstance(handler, logging.StreamHandler):
                        previous_stream = handler.setStream(stream)
                        resources.callback(handler.setStream, previous_stream)
            patch.setattr(engine_module, "_start_ranks", start_without_model)
            patch.setattr(
                engine_module, "_supervise_schedulers", supervise_ready_workers
            )
            patch.setattr(
                engine_module,
                "receive_ready_messages",
                receive_starting_workers,
            )
            if exit_grace_s is not None:
                patch.setattr(engine_module, "_SCHEDULER_EXIT_GRACE_S", exit_grace_s)
                patch.setattr(engine_module, "_SCHEDULER_CLEANUP_JOIN_S", exit_grace_s)
            status = 0
            startup_error = None
            try:
                engine_module.launch_scheduler_headless(
                    ServerArgs(
                        model="unused",
                        device="cpu",
                        world_size=1,
                        nprocs_per_node=1,
                        **server_args,
                    )
                )
            except SystemExit as exc:
                status = exc.code
            except RuntimeError as exc:
                if not during_startup:
                    raise
                startup_error = str(exc)
                status = 1
        for proc, _ in started:
            proc.join(_TIMEOUT_S)
        writer.send(
            {
                "status": status,
                "alive": [proc.is_alive() for proc, _ in started],
                "exitcodes": [proc.exitcode for proc, _ in started],
                "startup_error": startup_error,
                "logging_signal_delivered": (
                    log_output is not None and log_output.delivered
                ),
            }
        )
    finally:
        for proc, reader in started:
            if proc.is_alive():
                proc.kill()
            proc.join(_TIMEOUT_S)
            reader.close()
        writer.close()


def _launch(
    workers,
    server_args=None,
    path=(),
    *,
    logging_signal=None,
    reenter_signal=False,
    during_startup=False,
    exit_grace_s=None,
):
    """The launcher's report, from a child process that runs it."""
    proc, reader = start_process_with_ready_pipe(
        _run_launcher,
        (
            workers,
            server_args or {},
            list(path),
            logging_signal,
            reenter_signal,
            during_startup,
            exit_grace_s,
        ),
        contextlib.nullcontext(),
    )
    try:
        # The child imports the engine stack and waits on its workers with
        # their own _TIMEOUT_S budgets.
        assert reader.poll(_TIMEOUT_S * 3), "the launcher did not finish"
        result = reader.recv()
        proc.join(_TIMEOUT_S)
        assert proc.exitcode == 0
        return result
    finally:
        _stop_supervisor(proc)
        reader.close()


def _stop_supervisor(proc):
    if proc.is_alive():
        # Test-only fallback must stop descendants if the regression hangs.
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
        proc.kill()
    proc.join(_TIMEOUT_S)


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGQUIT])
def test_a_rank_failure_signal_takes_every_rank_down(sig):
    result = _launch(
        [
            (_fail_after_ready, ((sig,),)),
            (_wait_for_termination, ()),
        ]
    )
    assert result["status"] == 1
    assert result["alive"] == [False, False]


def test_a_failure_signal_during_logging_still_reports_failure():
    # This signal arrives before supervision releases the startup gate. Keep
    # the rank off that gate so terminating it cannot strand Event.set().
    result = _launch([(_wait_for_termination, ())], logging_signal=signal.SIGUSR1)
    assert result["logging_signal_delivered"]
    assert result["status"] == 1
    assert result["alive"] == [False]


def test_repeated_failure_signals_cannot_interrupt_cleanup():
    # Both kinds, twice: the first asks the launcher to stop; none of the others
    # may cut its cleanup short.
    signals = (signal.SIGUSR1, signal.SIGQUIT, signal.SIGUSR1, signal.SIGQUIT)
    result = _launch(
        [
            (_fail_after_ready, (signals,)),
            (_wait_for_termination, ()),
        ]
    )
    assert result["status"] == 1
    assert result["alive"] == [False, False]


def test_nested_failure_signals_allow_restart_on_the_same_port():
    port = get_free_port()
    result = _launch([(_hold_port_until_terminated, (port,))], reenter_signal=True)
    assert result["status"] == 1
    assert result["alive"] == [False]
    # The rank exited normally, so the launcher had to record the SIGUSR1.
    assert result["exitcodes"] == [0]
    assert is_port_available(port)

    # Start another launcher, not just a bind probe, on the previous port.
    restarted = _launch([(_listen_on_restart, (port,))])
    assert restarted["status"] == 0
    assert restarted["alive"] == [False]
    assert is_port_available(port)


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_shutdown_before_ready_allows_restart_on_the_same_port(sig):
    port = get_free_port()
    result = _launch(
        [(_hold_port_before_ready, (port, sig))],
        during_startup=True,
        exit_grace_s=1.0,
    )
    assert result["status"] == 1
    assert result["alive"] == [False]
    assert result["exitcodes"] == [-signal.SIGKILL]
    assert result["startup_error"] == (
        "Scheduler shutdown grace expired before startup completed"
    )
    assert is_port_available(port)

    restarted = _launch([(_listen_on_restart, (port,))])
    assert restarted["status"] == 0
    assert restarted["alive"] == [False]
    assert restarted["exitcodes"] == [0]
    assert is_port_available(port)


def test_a_launcher_installed_after_a_failure_receives_its_own():
    # A launcher started after a failed one in the same process must receive
    # its own first failure, even after the earlier one latched the shutdown.
    exitcodes = []
    for _ in range(2):
        register_child_failure_signals()
        try:
            os.kill(os.getpid(), signal.SIGUSR1)
        except SystemExit as exc:
            exitcodes.append(exc.code)
    assert exitcodes == [1, 1]


# A metric reporter plugin whose sink records that it was closed.
_RELAY_PROBE = """
import pathlib

from tokenspeed.runtime.metrics.registry import register_metric_reporter


class _Sink:
    def __init__(self, path):
        self._path = pathlib.Path(path)

    def emit(self, event):
        pass

    def close(self, timeout):
        self._path.write_text("closed")


def register():
    register_metric_reporter(
        "relay-probe",
        validate=lambda config: config,
        create_sink=lambda config: _Sink(config["path"]),
        start_node=None,
        override=False,
    )
"""


def _install_relay_probe(directory):
    """Install the probe plugin as a distribution on ``directory``."""
    (directory / "relay_probe.py").write_text(_RELAY_PROBE)
    dist = directory / "relay_probe-0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: relay-probe\nVersion: 0.0\n"
    )
    (dist / "entry_points.txt").write_text(
        "[tokenspeed.plugins]\nrelay-probe = relay_probe:register\n"
    )


def test_the_launcher_lets_the_metrics_relay_flush(tmp_path):
    # The relay closes its sinks on a stop; killed with the process tree, it
    # would drop what they still buffer.
    _install_relay_probe(tmp_path)
    marker = tmp_path / "closed"
    config = tmp_path / "reporters.json"
    config.write_text(json.dumps({"relay-probe": {"path": str(marker)}}))
    result = _launch(
        [(_report_and_exit, ())],
        {
            "enable_metrics": True,
            "metrics_reporters": ["relay-probe"],
            "metrics_reporter_config": str(config),
        },
        path=[str(tmp_path)],
    )
    assert result["status"] == 0
    assert marker.read_text() == "closed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
