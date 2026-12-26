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

"""The native frontend keeps diagnostics aligned while joining output chunks."""

import asyncio
import sys
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.entrypoints import wire_driver
from tokenspeed.runtime.entrypoints.wire_driver import (
    Completion,
    WireDriver,
    generate_request,
)


def _chunk(ids, logprobs, cumulative_probs, reason, reasoning_tokens=0):
    return {
        "output_ids": ids,
        "output_token_logprobs": logprobs,
        "output_full_vocab_topk": b"",
        "output_token_cumulative_probs": cumulative_probs,
        "finish_reason": reason,
        "finish_details": None if reason is None else {"type": reason},
        "prompt_tokens": 3,
        "completion_tokens": 3,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": 0,
        "input_token_logprobs": None,
        "input_token_ids_logprobs": None,
        "spec_verify_ct": None,
        "accept_draft_tokens": None,
    }


def test_completion_joins_diagnostics_with_their_tokens_and_logprobs():
    completion = Completion()
    completion.add(_chunk([4, 9], [-0.2, -2.0], [0.8, 0.99], None, reasoning_tokens=2))
    completion.add(_chunk([2], [-0.4], [0.9], "stop", reasoning_tokens=5))
    assert completion.output_ids == [4, 9, 2]
    assert completion.output_token_logprobs == [-0.2, -2.0, -0.4]
    assert completion.output_token_cumulative_probs == [0.8, 0.99, 0.9]
    assert completion.reasoning_tokens == 5
    assert completion.finish_reason == "stop"


def test_empty_finish_chunk_does_not_repeat_diagnostics():
    completion = Completion()
    completion.add(_chunk([4], [-0.2], [0.8], None))
    completion.add(_chunk([], [], [], "length"))
    assert completion.output_ids == [4]
    assert completion.output_token_logprobs == [-0.2]
    assert completion.output_token_cumulative_probs == [0.8]
    assert completion.finish_reason == "length"


def test_completion_keeps_the_token_id_logprobs_of_the_chunk_that_carries_them():
    completion = Completion()
    scored = _chunk([], [], [], None)
    scored["input_token_ids_logprobs"] = [None, [-1.25, -7.5], None]
    completion.add(scored)
    completion.add(_chunk([], [], [], "length"))
    assert completion.input_token_ids_logprobs == [None, [-1.25, -7.5], None]
    assert Completion().input_token_ids_logprobs is None


def test_completion_without_diagnostics_keeps_the_column_empty():
    completion = Completion()
    completion.add(_chunk([4], [-0.2], [], "length"))
    assert completion.output_token_cumulative_probs == []


def test_completion_preserves_packed_score_bits_across_chunks():
    import struct

    completion = Completion()
    rows = [struct.pack("<iIif", token, 0x80000000, token, -0.0) for token in (4, 9)]
    for token, row in zip((4, 9), rows):
        chunk = _chunk([token], [-0.0], [], None)
        chunk["output_full_vocab_topk"] = row
        completion.add(chunk)
    completion.add(_chunk([], [], [], "length"))
    assert completion.output_ids == [4, 9]
    assert completion.output_full_vocab_topk == b"".join(rows)


@pytest.mark.parametrize("logprobs,probs", [([-0.2], [0.8, 0.9]), ([], [0.8])])
def test_completion_rejects_misaligned_diagnostics_before_adding_tokens(
    logprobs, probs
):
    completion = Completion()
    with pytest.raises(ValueError, match="must match"):
        completion.add(_chunk([4], logprobs, probs, "length"))
    assert completion.output_ids == []
    assert completion.output_token_logprobs == []
    assert completion.output_token_cumulative_probs == []


def test_completion_preserves_terminal_request_timing():
    import msgspec

    from tokenspeed.runtime.engine.io_struct import BatchTokenIDOutSlim, MsgpackDecoder

    fixture = (
        Path(__file__).resolve().parents[2]
        / "tokenspeed-engine/crates/ts-wire/tests/fixtures/output_slim_timing.hex"
    )
    batch = MsgpackDecoder(BatchTokenIDOutSlim).decode(
        [bytes.fromhex(line) for line in fixture.read_text().splitlines()]
    )
    completion = Completion()
    completion.add(_chunk([7], [], [], None))
    assert completion.request_timing is None
    terminal = _chunk([], [], [], "stop")
    terminal["request_timing"] = msgspec.to_builtins(batch.request_timing[0])
    completion.add(terminal)
    assert completion.request_timing == batch.request_timing[0]
    assert completion.output_ids == [7]
    assert completion.finish_reason == "stop"


@pytest.fixture
def driver(monkeypatch):
    # Replace only the engine process and network connection; use the real driver.
    frontend = MagicMock()
    frontend.generate = AsyncMock()
    frontend.next_outputs = AsyncMock()
    listener = MagicMock()
    listener.handshake_address = "tcp://127.0.0.1:12345"
    listener.accept.return_value.wait.return_value = frontend
    monkeypatch.setattr(
        wire_driver, "FrontendListener", MagicMock(bind=lambda **kwargs: listener)
    )
    process = MagicMock()
    process.poll.return_value = None
    monkeypatch.setattr(
        wire_driver.subprocess, "Popen", lambda *args, **kwargs: process
    )
    return WireDriver([], num_engines=1, routing="round_robin", startup_timeout_s=5)


@pytest.mark.parametrize("reason", ["stop", "length", "abort"])
@pytest.mark.parametrize("k", [1, 128])
@pytest.mark.parametrize("byte_delta", [None, -1, 0, 1])
def test_driver_validates_binary_bytes_for_delivered_tokens(
    driver, reason, k, byte_delta
):
    request = generate_request(
        [1, 2, 3],
        {"max_new_tokens": 100},
        return_full_vocab_topk=True,
        return_logprob=True,
        top_logprobs_num=k,
    )
    row_bytes = 4 * (2 + 2 * k)
    first = _chunk([4], [-0.2], [], None)
    first["output_full_vocab_topk"] = (
        b"" if byte_delta is None else bytes(row_bytes + byte_delta)
    )
    # On abort the server's counter may exceed the tokens delivered to this client.
    terminal = _chunk([], [], [], reason)
    driver.frontend.next_outputs.side_effect = [
        [(request.rid, first)],
        [(request.rid, terminal)],
    ]
    if byte_delta == 0:
        completion = driver.generate([request])[0]
        assert completion.output_ids == [4]
        assert completion.output_full_vocab_topk == bytes(row_bytes)
    else:
        with pytest.raises(ValueError, match="full-vocabulary output has"):
            driver.generate([request])


@pytest.mark.parametrize("opted_in", [False, True])
def test_driver_accepts_empty_abort_without_binary_rows(driver, opted_in):
    request = generate_request(
        [1],
        {"max_new_tokens": 100},
        return_full_vocab_topk=opted_in,
        return_logprob=opted_in,
        top_logprobs_num=128,
    )
    driver.frontend.next_outputs.return_value = [
        (request.rid, _chunk([], [], [], "abort"))
    ]
    assert driver.generate([request])[0].output_full_vocab_topk == b""


def test_async_generation_can_cancel_a_blocked_receive(driver):
    async def run():
        receiving = asyncio.Event()
        stopped = asyncio.Event()

        async def wait_for_peer():
            receiving.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        driver.frontend.next_outputs.side_effect = wait_for_peer
        request = generate_request([1], {"max_new_tokens": 1})
        task = asyncio.create_task(driver.generate_async([request]))
        await asyncio.wait_for(receiving.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    asyncio.run(run())


def test_driver_keeps_ordinary_output_without_binary_rows(driver):
    request = generate_request([1], {"max_new_tokens": 100})
    driver.frontend.next_outputs.return_value = [
        (request.rid, _chunk([4], [], [], "stop"))
    ]
    assert driver.generate([request])[0].output_ids == [4]


def test_completion_preserves_many_binary_chunks():
    completion = Completion()
    row = bytes(range(256)) * 4 + bytes(8)
    for token in range(4096):
        chunk = _chunk([token], [], [], None)
        chunk["output_full_vocab_topk"] = row
        completion.add(chunk)
    completion.add(_chunk([], [], [], "length"))
    assert completion.output_full_vocab_topk == row * 4096


def _launch(monkeypatch, server_args: list[str]) -> tuple[WireDriver, list[str]]:
    """A real driver over a stand-in engine, and the command it started."""
    listener = MagicMock()
    listener.handshake_address = "tcp://127.0.0.1:12345"
    monkeypatch.setattr(
        wire_driver, "FrontendListener", MagicMock(bind=lambda **kwargs: listener)
    )
    process = MagicMock()
    process.poll.return_value = None
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return process

    monkeypatch.setattr(wire_driver.subprocess, "Popen", popen)
    driver = WireDriver(
        server_args, num_engines=1, routing="round_robin", startup_timeout_s=5
    )
    return driver, commands[0]


def test_driver_gives_an_engine_without_a_port_a_free_one(monkeypatch):
    driver, command = _launch(monkeypatch, ["--model", "m"])

    assert command.count("--port") == 1
    port = int(command[command.index("--port") + 1])
    assert 0 < port < 65536
    assert driver.server_args == ["--model", "m"]


@pytest.mark.parametrize("port", [["--port", "4321"], ["--port=4321"]])
def test_driver_keeps_an_explicit_port(monkeypatch, port):
    server_args = ["--model", "m", *port]
    driver, command = _launch(monkeypatch, server_args)

    assert [a for a in command if a.startswith("--port")] == port[:1]
    assert command[3 : 3 + len(server_args)] == server_args
    assert driver.server_args == server_args


def test_spawn_failure_releases_listener_with_live_traceback():
    def fail_spawn():
        # Popen rejects the embedded NUL before starting a child.
        with pytest.raises(ValueError, match="embedded null") as error:
            WireDriver(
                ["bad\0arg"], num_engines=1, routing="round_robin", startup_timeout_s=60
            )
        return error.value

    process = psutil.Process()
    errors = [fail_spawn()]  # Initialize the native runtime before counting.
    initial = process.num_fds()
    errors.extend(fail_spawn() for _ in range(3))
    deadline = time.monotonic() + 5
    while process.num_fds() > initial and time.monotonic() < deadline:
        time.sleep(0.01)
    assert process.num_fds() <= initial


@pytest.mark.parametrize("interrupt_shutdown", [False, True])
def test_launcher_exit_reaps_pending_registration(tmp_path, interrupt_shutdown):
    from tokenspeed_engine import PendingFrontend

    # Wheels released before handshake cancellation only have a timeout.
    try:
        _ = PendingFrontend.cancel
    except AttributeError:
        pytest.skip("requires the matching native frontend")

    # Fail the launcher in the interpreter, while the real listener waits.
    (tmp_path / "sitecustomize.py").write_text("import os\nos._exit(73)\n")

    class InterruptedDriver(WireDriver):
        def _stop_process(self):
            super()._stop_process()
            raise KeyboardInterrupt("shutdown interrupted")

    driver = InterruptedDriver if interrupt_shutdown else WireDriver
    failure, message = (
        (KeyboardInterrupt, "shutdown interrupted")
        if interrupt_shutdown
        else (RuntimeError, "rc=73")
    )
    initial = set(threading.enumerate())
    for _ in range(2):
        with pytest.raises(failure, match=message):
            driver(
                [],
                num_engines=1,
                routing="round_robin",
                startup_timeout_s=60,
                env={"PYTHONPATH": str(tmp_path)},
            )
        assert not set(threading.enumerate()) - initial
