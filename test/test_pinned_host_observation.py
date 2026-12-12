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

import json

import pytest

from tokenspeed.runtime.utils import pinned_host_observation as observation


def test_uninitialized_observation_does_not_initialize_cuda(monkeypatch):
    monkeypatch.setattr(observation.torch.version, "cuda", "test")
    monkeypatch.setattr(observation.torch.cuda, "is_initialized", lambda: False)
    assert observation.pinned_host_observation() == {"status": "cuda_not_initialized"}


def test_allocation_failure_is_preserved_and_not_reported_as_success(
    monkeypatch, caplog
):
    monkeypatch.setattr(observation.torch.version, "cuda", "test")
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(observation.torch.cuda, "is_initialized", lambda: False)
    with caplog.at_level("INFO"), pytest.raises(
        MemoryError, match="allocation refused"
    ), observation.trace_pinned_host_allocation("prefix_l2", 4096):
        raise MemoryError("allocation refused")
    row = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert not row["allocation_succeeded"]
    assert row["owner"] == "prefix_l2"
    assert row["payload_bytes"] == 4096
    assert row["before"] == row["after"] == {"status": "cuda_not_initialized"}


def test_diagnostic_error_does_not_prevent_allocation(monkeypatch, caplog):
    monkeypatch.setattr(observation.torch.version, "cuda", "test")
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(observation.torch.cuda, "is_initialized", lambda: True)

    def unavailable():
        raise RuntimeError("statistics unavailable")

    monkeypatch.setattr(observation.torch.cuda.memory, "host_memory_stats", unavailable)
    with (
        caplog.at_level("INFO"),
        observation.trace_pinned_host_allocation("snapshot_slot_state", 4),
    ):
        buffer = bytearray(b"data")
    assert buffer == b"data"
    row = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert row["allocation_succeeded"]
    assert row["after"] == {
        "status": "error",
        "error": "RuntimeError: statistics unavailable",
    }


def test_disabled_observation_keeps_allocation_result_and_emits_nothing(
    monkeypatch, caplog
):
    monkeypatch.delenv("TOKENSPEED_MEMORY_SAVER_TRACE", raising=False)
    with (
        caplog.at_level("INFO"),
        observation.trace_pinned_host_allocation("prefix_l2", 4),
    ):
        buffer = bytearray(b"data")
    assert buffer == b"data"
    assert not caplog.records


@pytest.mark.parametrize("cuda,hip", [("test", None), (None, "test")])
def test_pinned_allocator_statistics_support_cuda_and_rocm(monkeypatch, cuda, hip):
    monkeypatch.setattr(observation.torch.version, "cuda", cuda)
    monkeypatch.setattr(observation.torch.version, "hip", hip)
    monkeypatch.setattr(observation.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        observation.torch.cuda.memory,
        "host_memory_stats",
        lambda: {"allocated_bytes.all.current": 4096},
    )
    assert observation.pinned_host_observation() == {
        "status": "ok",
        "stats": {"allocated_bytes.all.current": 4096},
    }


def test_non_json_pinned_statistics_preserve_allocation_exception(monkeypatch, caplog):
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(observation.torch.version, "cuda", "test")
    monkeypatch.setattr(observation.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        observation.torch.cuda.memory,
        "host_memory_stats",
        lambda: {"device": observation.torch.device("cuda:0")},
    )
    with caplog.at_level("INFO"), pytest.raises(
        MemoryError, match="allocation refused"
    ), observation.trace_pinned_host_allocation("prefix_l2", 4096):
        raise MemoryError("allocation refused")
    row = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert row["event"] == "observation_error" and "TypeError" in row["error"]


def test_unavailable_diagnostic_sink_does_not_raise():
    import logging

    class FailingSink(logging.Handler):
        def emit(self, record):
            raise OSError("log sink unavailable")

    log = logging.Logger("unavailable-host-observation", level=logging.INFO)
    log.addHandler(FailingSink())
    observation.emit_host_observation(
        log, "TOKENSPEED_PINNED_HOST", {"event": "allocation"}
    )
