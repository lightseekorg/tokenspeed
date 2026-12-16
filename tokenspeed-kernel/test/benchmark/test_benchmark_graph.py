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

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.benchmark.graph import (
    GraphBenchmarkConfig,
    GraphBenchmarkError,
    GraphTimer,
    PreparedInvocation,
)


@dataclass
class _FakeEvent:
    index: int


@dataclass
class _FakeGraph:
    index: int


class _FakeBackend:
    def __init__(self, elapsed_times_ms: list[float] | None = None) -> None:
        self.elapsed_times_ms = elapsed_times_ms or [1.0, 2.0, 3.0]
        self.log: list[str] = []
        self._event_count = 0
        self._graph_count = 0
        self._cache_clear_buffer_count = 0
        self._elapsed_index = 0
        self._clock = 0.0
        self.fail_cleanup = False
        self.fail_replay = False

    def ensure_available(self) -> None:
        self.log.append("available")

    def monotonic(self) -> float:
        current = self._clock
        self._clock += 0.001
        return current

    def current_stream(self) -> object:
        self.log.append("current_stream")
        return "default"

    def measurement_stream(self) -> object:
        self.log.append("measurement_stream")
        return "benchmark"

    @contextmanager
    def use_stream(self, stream: object):
        self.log.append(f"stream_enter:{stream}")
        try:
            yield
        finally:
            self.log.append(f"stream_exit:{stream}")

    def wait_stream(self, stream: object, other: object) -> None:
        self.log.append(f"wait:{stream}:{other}")

    def synchronize_stream(self, stream: object) -> None:
        self.log.append(f"sync:{stream}")

    def new_graph(self) -> object:
        graph = _FakeGraph(self._graph_count)
        self._graph_count += 1
        self.log.append(f"new_graph:{graph.index}")
        return graph

    @contextmanager
    def capture(
        self,
        graph: object,
        stream: object,
        *,
        capture_error_mode: str,
    ):
        self.log.append(f"capture_enter:{graph.index}:{stream}:{capture_error_mode}")
        try:
            yield
        finally:
            self.log.append(f"capture_exit:{graph.index}")

    def replay(self, graph: object) -> None:
        self.log.append(f"replay:{graph.index}")
        if self.fail_replay:
            raise RuntimeError("replay broke")

    def cleanup_graph(self, graph: object) -> None:
        self.log.append(f"cleanup:{graph.index}")
        if self.fail_cleanup:
            raise RuntimeError("cleanup broke")

    def new_event(self) -> object:
        event = _FakeEvent(self._event_count)
        self._event_count += 1
        self.log.append(f"new_event:{event.index}")
        return event

    def record_event(self, event: object, stream: object) -> None:
        self.log.append(f"record:{event.index}:{stream}")

    def elapsed_time_ms(self, start: object, end: object) -> float:
        self.log.append(f"elapsed:{start.index}:{end.index}")
        elapsed = self.elapsed_times_ms[self._elapsed_index]
        self._elapsed_index += 1
        return elapsed

    def new_cache_clear_buffer(self) -> object:
        buffer = f"cache:{self._cache_clear_buffer_count}"
        self._cache_clear_buffer_count += 1
        self.log.append(f"new_cache_clear_buffer:{buffer}")
        return buffer

    def clear_cache(self, buffer: object) -> None:
        self.log.append(f"clear_cache:{buffer}")


def _positions(log: list[str], prefix: str) -> list[int]:
    return [index for index, item in enumerate(log) if item.startswith(prefix)]


def test_measure_captures_one_invocation_and_reports_statistics() -> None:
    backend = _FakeBackend([1.0, 3.0, 2.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=2,
        replay_warmup_iterations=2,
    )
    calls: list[str] = []

    def invoke() -> object:
        assert not torch.is_grad_enabled()
        value = object()
        calls.append("invoke")
        return value

    measurement = GraphTimer(config, backend=backend).measure(
        PreparedInvocation(invoke),
        cold_cache=False,
        measurement_blocks=3,
    )

    assert len(calls) == 3
    assert measurement.samples_us == (1000.0, 3000.0, 2000.0)
    assert measurement.median_us == 2000.0
    assert measurement.p90_us == pytest.approx(2800.0)
    assert measurement.min_us == 1000.0
    assert measurement.max_us == 3000.0
    assert measurement.relative_mad == 0.5
    assert measurement.eager_warmup_iterations == 2
    assert measurement.replay_warmup_iterations == 2
    assert measurement.warmup_time_ms == pytest.approx(1.0)
    assert measurement.capture_time_ms == pytest.approx(1.0)
    assert measurement.first_replay_time_ms == pytest.approx(1.0)
    assert measurement.measurement_time_ms == pytest.approx(1.0)

    assert "wait:benchmark:default" in backend.log
    assert "capture_enter:0:benchmark:global" in backend.log
    assert not _positions(backend.log, "new_cache_clear_buffer:")
    assert not _positions(backend.log, "clear_cache:")
    assert len(_positions(backend.log, "replay:")) == 1 + 2 + 3
    assert backend.log[-1] == "cleanup:0"


@pytest.mark.parametrize("cold_cache", [False, True])
def test_profiler_uses_final_eager_warmup_and_measured_replays(
    cold_cache: bool,
) -> None:
    backend = _FakeBackend([1.0, 2.0])

    @contextmanager
    def profile(phase, index):
        backend.log.append(f"profile_enter:{phase}:{index}")
        yield
        backend.log.append(f"profile_exit:{phase}:{index}")

    def invoke():
        backend.log.append("invoke")

    GraphTimer(
        GraphBenchmarkConfig(
            eager_warmup_iterations=2,
            replay_warmup_iterations=1,
        ),
        backend=backend,
    ).measure(
        PreparedInvocation(invoke),
        cold_cache=cold_cache,
        measurement_blocks=2,
        profile_invocation=profile,
    )

    assert [item for item in backend.log if item.startswith("profile_")] == [
        "profile_enter:eager_metadata:1",
        "profile_exit:eager_metadata:1",
        "profile_enter:measurement:None",
        "profile_enter:graph_replay:0",
        "profile_exit:graph_replay:0",
        "profile_enter:graph_replay:1",
        "profile_exit:graph_replay:1",
        "profile_exit:measurement:None",
    ]
    for index in range(2):
        enter = backend.log.index(f"profile_enter:graph_replay:{index}")
        exit = backend.log.index(f"profile_exit:graph_replay:{index}")
        assert backend.log[enter + 1].startswith("record:")
        assert backend.log[enter + 2] == "replay:0"
        assert backend.log[enter + 3].startswith("record:")
        assert exit == enter + 4

    measurement_sync = max(_positions(backend.log, "sync:benchmark"))
    assert measurement_sync < backend.log.index("profile_exit:measurement:None")


def test_events_are_primed_before_capture_and_reused_for_measurement() -> None:
    backend = _FakeBackend([1.0, 1.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    GraphTimer(config, backend=backend).measure(
        PreparedInvocation(lambda: None),
        cold_cache=False,
        measurement_blocks=2,
    )

    capture_index = _positions(backend.log, "capture_enter:")[0]
    record_positions = _positions(backend.log, "record:")
    assert len(record_positions) == 8
    assert all(index < capture_index for index in record_positions[:4])
    assert all(index > capture_index for index in record_positions[4:])
    assert backend._event_count == 4


def test_reset_is_outside_each_timed_interval() -> None:
    backend = _FakeBackend([1.0, 1.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=1,
    )

    def reset() -> None:
        backend.log.append("reset")

    GraphTimer(config, backend=backend).measure(
        PreparedInvocation(lambda: None, reset=reset),
        cold_cache=False,
        measurement_blocks=2,
    )

    measurement_records = _positions(backend.log, "record:")[-4:]
    measurement_resets = _positions(backend.log, "reset")[-2:]
    assert measurement_resets[0] < measurement_records[0]
    assert measurement_records[1] < measurement_resets[1] < measurement_records[2]


def test_cold_cache_resets_and_clears_before_each_timed_replay() -> None:
    backend = _FakeBackend([2.0, 5.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=2,
        replay_warmup_iterations=1,
    )

    def reset() -> None:
        backend.log.append("reset")

    def invoke() -> None:
        backend.log.append("invoke")

    measurement = GraphTimer(config, backend=backend).measure(
        PreparedInvocation(invoke, reset=reset),
        cold_cache=True,
        measurement_blocks=2,
    )

    assert measurement.samples_us == (2000.0, 5000.0)
    assert measurement.median_us == 3500.0
    assert backend._event_count == 2
    assert backend.log.count("new_cache_clear_buffer:cache:0") == 1

    capture_start = _positions(backend.log, "capture_enter:")[0] + 1
    capture_end = _positions(backend.log, "capture_exit:")[0]
    assert backend.log[capture_start:capture_end] == ["invoke"]

    measurement_replays = _positions(backend.log, "replay:")[-2:]
    for replay_index in measurement_replays:
        assert backend.log[replay_index - 3] == "reset"
        assert backend.log[replay_index - 2 : replay_index] == [
            "clear_cache:cache:0",
            "record:0:benchmark",
        ]
        assert backend.log[replay_index + 1] == "record:1:benchmark"

    capture_reset = _positions(backend.log[: capture_start - 1], "reset")[-1]
    assert capture_reset < capture_start


def test_cold_cache_reuses_its_buffer_across_measurements() -> None:
    backend = _FakeBackend([1.0, 2.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )
    timer = GraphTimer(config, backend=backend)

    timer.measure(
        PreparedInvocation(lambda: None), cold_cache=True, measurement_blocks=1
    )
    timer.measure(
        PreparedInvocation(lambda: None), cold_cache=True, measurement_blocks=1
    )

    assert backend.log.count("new_cache_clear_buffer:cache:0") == 1
    assert backend._cache_clear_buffer_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_measurements_share_one_device_stream() -> None:
    # Kernel state cached per stream for the graphs captured on it must not
    # grow with the number of measured cases, as it does not in serving.
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )
    timer = GraphTimer(config)
    counter = torch.zeros(1, device="cuda")
    streams: set[int] = set()

    def invoke() -> None:
        streams.add(torch.cuda.current_stream().cuda_stream)
        counter.add_(1)

    for _ in range(2):
        timer.measure(
            PreparedInvocation(invoke), cold_cache=False, measurement_blocks=1
        )

    assert len(streams) == 1
    assert streams != {torch.cuda.default_stream().cuda_stream}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("eager_warmup_iterations", 0),
        ("replay_warmup_iterations", -1),
    ],
)
def test_config_rejects_invalid_counts(field: str, value: object) -> None:
    values = {
        "eager_warmup_iterations": 1,
        "replay_warmup_iterations": 0,
    }
    values[field] = value
    with pytest.raises(ValueError, match=field):
        GraphBenchmarkConfig(**values)


def test_timer_requires_explicit_configuration() -> None:
    with pytest.raises(TypeError):
        GraphBenchmarkConfig()
    with pytest.raises(TypeError):
        GraphTimer()


def test_measure_requires_explicit_options() -> None:
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(TypeError):
        GraphTimer(config, backend=_FakeBackend()).measure(
            PreparedInvocation(lambda: None)
        )


@pytest.mark.parametrize("measurement_blocks", [0, -1, 1.5])
def test_measure_rejects_invalid_measurement_blocks(
    measurement_blocks: object,
) -> None:
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(GraphBenchmarkError, match="measurement_blocks") as raised:
        GraphTimer(config, backend=_FakeBackend([1.0])).measure(
            PreparedInvocation(lambda: None),
            cold_cache=False,
            measurement_blocks=measurement_blocks,
        )

    assert raised.value.phase == "configuration"
    assert isinstance(raised.value.cause, ValueError)


def test_unavailable_device_is_an_environment_error() -> None:
    class _UnavailableBackend(_FakeBackend):
        def ensure_available(self) -> None:
            raise RuntimeError("no device")

    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(GraphBenchmarkError) as raised:
        GraphTimer(config, backend=_UnavailableBackend()).measure(
            PreparedInvocation(lambda: None),
            cold_cache=False,
            measurement_blocks=1,
        )

    assert raised.value.phase == "environment"
    assert isinstance(raised.value.cause, RuntimeError)


@pytest.mark.parametrize("cold_cache", [False, True])
@pytest.mark.parametrize("sample", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_event_sample_is_a_measurement_error(
    sample: float,
    cold_cache: bool,
) -> None:
    backend = _FakeBackend([sample])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(GraphBenchmarkError) as raised:
        GraphTimer(config, backend=backend).measure(
            PreparedInvocation(lambda: None),
            cold_cache=cold_cache,
            measurement_blocks=1,
        )

    assert raised.value.phase == "measurement"
    assert isinstance(raised.value.cause, ValueError)
    assert backend.log[-1] == "cleanup:0"


def test_capture_failure_is_typed_and_partial_graph_is_cleaned() -> None:
    backend = _FakeBackend([1.0])
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )
    invocation_count = 0

    def invoke() -> None:
        nonlocal invocation_count
        invocation_count += 1
        if invocation_count == 2:
            raise RuntimeError("capture broke")

    with pytest.raises(GraphBenchmarkError) as raised:
        GraphTimer(config, backend=backend).measure(
            PreparedInvocation(invoke),
            cold_cache=False,
            measurement_blocks=1,
        )

    assert raised.value.phase == "capture"
    assert isinstance(raised.value.cause, RuntimeError)
    assert backend.log[-1] == "cleanup:0"


def test_first_replay_failure_is_typed_and_graph_is_cleaned() -> None:
    backend = _FakeBackend([1.0])
    backend.fail_replay = True
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(GraphBenchmarkError) as raised:
        GraphTimer(config, backend=backend).measure(
            PreparedInvocation(lambda: None),
            cold_cache=False,
            measurement_blocks=1,
        )

    assert raised.value.phase == "first_replay"
    assert isinstance(raised.value.cause, RuntimeError)
    assert raised.value.__cause__ is raised.value.cause
    assert backend.log[-1] == "cleanup:0"


def test_cleanup_failure_is_typed() -> None:
    backend = _FakeBackend([1.0])
    backend.fail_cleanup = True
    config = GraphBenchmarkConfig(
        eager_warmup_iterations=1,
        replay_warmup_iterations=0,
    )

    with pytest.raises(GraphBenchmarkError) as raised:
        GraphTimer(config, backend=backend).measure(
            PreparedInvocation(lambda: None),
            cold_cache=False,
            measurement_blocks=1,
        )

    assert raised.value.phase == "cleanup"
    assert isinstance(raised.value.cause, RuntimeError)
