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

import hashlib
import json
import os
import struct
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.op_profile import (
    CostRegistry,
    OpProfile,
    ProfileSession,
    profiled,
    wrap_op_for_profiling,
)
from tokenspeed_kernel.profile_costs import DenseMatmulCost
from tokenspeed_kernel.profile_nvtx import (
    GraphCapture,
    GraphReplayCollector,
    IntegerSnapshot,
    MetadataSlotPool,
    ProfileStep,
)
from tokenspeed_kernel.profile_utilization import HardwareProfile
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, register_kernel
from tokenspeed_kernel.selection import SelectedKernel


def _profiled_kernel(family, mode, *, name, rule):
    return register_kernel(
        family,
        mode,
        name=name,
        solution="reference",
        signatures=frozenset(),
        profile=OpProfile(cost_rule=rule),
    )


@pytest.fixture
def mm(fresh_registry):
    def matmul(a, b, *, out=None):
        return torch.mm(a, b, out=out)

    registry = KernelRegistry.get()
    spec = KernelSpec(
        name="profile_test_mm", family="gemm", mode="mm", solution="reference"
    )
    result = registry.register(spec, matmul, profile=OpProfile(cost_rule="dense_mm"))
    assert result is None
    return registry.get_impl(spec.name)


class Layer:
    def __init__(self, op):
        self.op = op

    @profiled(level="layer")
    def forward(self, a, b, *, out=None):
        return self.op(a, b, out=out)


def session_for(*layers):
    session = ProfileSession(run_id="test", model_id="target", rank=2, backend="none")
    for i, layer in enumerate(layers):
        session.bind_layer(layer, layer_id=i)
    return session


def test_selected_host_arguments_include_defaults_without_reading_tensors():
    def add_one(x, *, ranks=(0, 1), group_name=None):
        return x + 1

    registry = KernelRegistry()
    registry.register(
        KernelSpec(
            name="profile_host_args",
            family="test",
            mode="add",
            traits={
                "ranks": frozenset({(0, 1), (3, 7)}),
                "group_name": frozenset({None, "named"}),
            },
        ),
        add_one,
        profile=OpProfile(cost_rule=None, scalar_args=("ranks",)),
    )
    fn = registry.get_impl("profile_host_args")
    session = session_for()
    with session.iteration(iter_id=0):
        result = fn(torch.ones(2), ranks=(3, 7))
    torch.testing.assert_close(result, torch.full((2,), 2.0))
    first = session.ops[0].scalar_args
    assert first["ranks"] == (3, 7)
    assert first["group_name"] is None
    assert tuple(session.ops[0].inputs) == ("x",)
    with session.iteration(iter_id=1):
        fn(torch.ones(2), group_name="named")
        # Automatic trait collection skips tensors without reading their values.
        fn(torch.ones(2), group_name=torch.ones(2))
        with pytest.raises(TypeError, match="host scalars"):
            fn(torch.ones(2), ranks=torch.tensor([3, 7]))
    second = session.ops[1].scalar_args
    assert second["ranks"] == (0, 1)
    assert second["group_name"] == "named"
    third = session.ops[2].scalar_args
    assert third["ranks"] == (0, 1)
    assert "group_name" not in third


def costs():
    registry = CostRegistry()
    registry.register("dense_mm", DenseMatmulCost(lhs="a", rhs="b", output="return"))
    return registry


def test_declared_integer_metadata_capacity_preserves_eager_route_values():
    def op(routes):
        return routes

    registry = KernelRegistry()
    for name, limit in (("default", 4096), ("grouped", 8192)):
        registry.register(
            KernelSpec(name=name, family="test", mode="routes"),
            op,
            profile=OpProfile(
                cost_rule=None,
                integer_tensor_args=("routes",),
                integer_tensor_max_elements=limit,
            ),
        )
    routes = torch.arange(472 * 12, dtype=torch.int32).reshape(472, 12)
    session = session_for()
    with session.iteration(iter_id=0):
        assert registry.get_impl("default")(routes) is routes
        assert registry.get_impl("grouped")(routes) is routes
    assert session.ops[0].tensor_values["routes"] is None
    assert session.ops[1].tensor_values["routes"] == tuple(range(routes.numel()))


def test_repeated_layers_iterations_and_selected_call(mm, tmp_path):
    layer = Layer(SelectedKernel("profile_test_mm", mm))
    session = session_for(layer)
    a, b = torch.ones(2, 3), torch.ones(3, 4)
    out = torch.empty(2, 4)
    assert layer.forward(a, b, out=out) is out
    assert session.ops == []
    with session.iteration(iter_id=10):
        assert layer.forward(a, b, out=out) is out
        layer.forward(a=a, b=b)
    with session.iteration(iter_id=11):
        layer.forward(a, b)
    torch.testing.assert_close(out, torch.full((2, 4), 3.0))
    assert [(op.iter_id, op.inner_id, op.occurrence) for op in session.ops] == [
        (10, 0, 0),
        (10, 1, 1),
        (11, 0, 0),
    ]
    assert session.ops[0].inputs["a"].shape == (2, 3)
    assert session.ops[0].outputs["return"].logical_bytes == 32
    path = tmp_path / "result.json"
    session.export(path, costs=costs())
    report = json.loads(path.read_text())
    summary = report["analysis"]["layers"][0]
    assert summary["complete_cost"] == dict(
        useful_flops=96,
        executed_flops=96,
        logical_read_bytes=144,
        logical_write_bytes=64,
    )
    assert summary["covered_op_count"] == summary["op_count"] == 2
    assert summary["mfu"] is None and summary["estimated_mbu"] is None


def test_exception_restores_layer_and_session(mm):
    layer = Layer(mm)
    session = session_for(layer)
    a, b = torch.ones(2, 3), torch.ones(3, 4)
    with session.iteration(iter_id=0):
        with pytest.raises(RuntimeError):
            layer.forward(a, torch.ones(5, 4))
        mm(a, b)
        layer.forward(a, b)
    assert [op.layer_id for op in session.ops] == [0, None, 0]
    assert [op.inner_id for op in session.ops] == [0, 0, 1]
    summary = costs().analyze(session)["layers"][0]
    assert summary["complete_cost"] is None
    assert summary["covered_op_count"] == 1
    assert session.layers[0].error == "RuntimeError"
    with pytest.raises(ValueError, match="already recorded"):
        with session.iteration(iter_id=0):
            pass
    mm(a, b)
    assert len(session.ops) == 3


def test_nested_layers_restore_parent(mm):
    child = Layer(mm)

    class Parent:
        @profiled(level="layer")
        def forward(self, a, b):
            mm(a, b)
            child.forward(a, b)
            return mm(a, b)

    parent = Parent()
    session = session_for(parent, child)
    with session.iteration(iter_id=0):
        parent.forward(torch.ones(2, 3), torch.ones(3, 4))
    assert [(op.layer_id, op.inner_id) for op in session.ops] == [
        (0, 0),
        (1, 0),
        (0, 1),
    ]
    assert [row["op_count"] for row in costs().analyze(session)["layers"]] == [2, 1]


def test_missing_cost_and_unbound_identity(mm):
    layer = Layer(mm)
    session = ProfileSession(run_id="test", model_id="target", rank=0, backend="none")
    with session.iteration(iter_id=0):
        with pytest.raises(ValueError, match="Bind the layer"):
            layer.forward(torch.ones(2, 3), torch.ones(3, 4))
        mm(torch.ones(2, 3), torch.ones(3, 4))
    result = CostRegistry().analyze(session)
    assert result["ops"][0]["cost"] is None
    assert result["layers"][0]["complete_cost"] is None


def test_noncontiguous_mixed_storage_and_output_roles(fresh_registry):
    default_weight = torch.ones(3, 4, dtype=torch.float32)

    @_profiled_kernel("test", "cast_mm", name="cast_mm", rule="dense_mm")
    def cast_mm(a, b=default_weight):
        return (a.float() @ b.float()).half()

    a = torch.ones(3, 2, dtype=torch.float16).t()
    b = torch.full((3, 5), 2.0, dtype=torch.float32)
    session = session_for()
    with session.iteration(iter_id=0):
        default_result = cast_mm(a)
        explicit_result = cast_mm(a, b=b)
    torch.testing.assert_close(default_result, (a.float() @ default_weight).half())
    torch.testing.assert_close(explicit_result, (a.float() @ b).half())
    assert session.ops[0].inputs["a"].stride == (1, 2)
    assert [op.inputs["b"].shape for op in session.ops] == [(3, 4), (3, 5)]
    for row, columns in zip(costs().analyze(session)["ops"], (4, 5), strict=True):
        cost = row["cost"]
        assert cost["useful_flops"] == 2 * 2 * 3 * columns
        assert cost["logical_read_bytes"] == 12 + 3 * columns * 4
        assert cost["logical_write_bytes"] == 2 * columns * 2
        assert cost["estimated_hbm_bytes"] is None


def test_registration_without_profile_preserves_behavior(fresh_registry):
    def function(x, *, scale):
        return x * scale

    registered = register_kernel(
        "test", "plain", name="plain", solution="reference", signatures=frozenset()
    )(function)
    assert registered(3, scale=4) == 12
    session = session_for()
    with session.iteration(iter_id=0):
        assert registered(5, scale=2) == 10
    assert session.ops == []


def test_stateful_registration_explicitly_rejects_profile(fresh_registry):
    class Stateful:
        def __call__(self, x):
            return x

    with pytest.raises(TypeError, match="synchronous registered functions"):
        _profiled_kernel("test", "stateful", name="stateful", rule=None)(Stateful)
    assert KernelRegistry.get().get_by_name("stateful") is None

    registry = KernelRegistry.get()
    spec = KernelSpec(name="stateful", family="test", mode="stateful")
    registry.register(spec, lambda x: x + 1)
    with pytest.raises(TypeError, match="synchronous registered functions"):
        registry.register(spec, Stateful, profile=OpProfile(cost_rule=None))
    assert registry.get_impl("stateful")(2) == 3


def test_nested_session_rejected_and_recovery(mm):
    first, second = session_for(), session_for()
    with first.iteration(iter_id=0):
        with pytest.raises(RuntimeError, match="Nested"):
            with second.iteration(iter_id=0):
                pass
        mm(torch.ones(2, 3), torch.ones(3, 4))
    with second.iteration(iter_id=0):
        mm(torch.ones(2, 3), torch.ones(3, 4))
    assert len(first.ops) == len(second.ops) == 1


def test_composite_registration_records_outer_call_once(mm):
    @_profiled_kernel("gemm", "mm", name="composite", rule="dense_mm")
    def composite(a, b):
        return mm(a, b)

    session = session_for()
    with session.iteration(iter_id=0):
        composite(torch.ones(2, 3), torch.ones(3, 4))
        mm(torch.ones(2, 3), torch.ones(3, 4))
    assert [op.implementation for op in session.ops] == ["composite", "profile_test_mm"]
    assert costs().analyze(session)["layers"][0]["complete_cost"]["useful_flops"] == 96


def test_supplied_arguments_are_not_discarded(mm):
    layer = Layer(mm)
    session = session_for(layer)
    with session.iteration(iter_id=0):
        with pytest.raises(TypeError):
            mm(torch.ones(2, 3), torch.ones(3, 4), unsupported=True)
        layer.forward(torch.ones(2, 3), torch.ones(3, 4))
    assert len(session.ops) == 1


def test_profiler_labels_show_operator_and_layer_before_serialized_identity(
    mm, tmp_path
):
    layer = Layer(mm)
    session = ProfileSession(
        run_id='run/"quoted"', model_id="target", rank=2, backend="torch"
    )
    session.bind_layer(layer, layer_id=7)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profiler:
        with session.iteration(iter_id=3):
            result = layer.forward(torch.ones(2, 3), torch.ones(3, 4))
    torch.testing.assert_close(result, torch.full((2, 4), 3.0))
    path = tmp_path / "readable.json"
    profiler.export_chrome_trace(str(path))
    names = {event["name"] for event in json.loads(path.read_text())["traceEvents"]}
    assert session.ops[0].trace_label in names
    assert session.layers[0].trace_label in names
    assert session.ops[0].trace_label.startswith(
        "layer=7 | op=gemm.mm | rank=2 iter=3 call=0 | "
    )
    assert session.layers[0].trace_label.startswith(
        "layer=7 | Layer.forward | rank=2 iter=3 call=0 | "
    )


# Module observation and graph replay.
def _graph_session(run_id):
    return ProfileSession(run_id=run_id, model_id="fixture", rank=0, backend="none")


def _collector(output, *, slots, steps):
    return GraphReplayCollector(
        output=output, metadata_slots=slots, max_metadata_bytes=64, max_steps=steps
    )


def test_slot_generations_event_fence_and_duplicate_identity():
    pool = MetadataSlotPool(1, identity_capacity=3)
    first, reason = pool.reserve("first")
    assert reason is None
    assert pool.reserve("second")[1] == "ring_full"
    assert pool.reserve("first")[1] == "duplicate_step_identity"
    event = object()
    pool.queue(first, event)
    with pytest.raises(ValueError, match="exact synchronized"):
        pool.ready_after_sync(first, object())
    with pytest.raises(ValueError, match="Persist ready"):
        pool.release(first)
    pool.ready_after_sync(first, event)
    pool.release(first)
    latest, reason = pool.reserve("third")
    assert reason is None and latest.generation == first.generation + 1
    with pytest.raises(ValueError, match="Stale"):
        pool.queue(first, event)
    assert pool.reserve("fourth")[1] == "step_identity_capacity"


class Observer:
    def __init__(self):
        self.scopes = []

    @contextmanager
    def record_func(self, label, *, display_name):
        self.scopes.append(("enter", label))
        try:
            yield
        finally:
            self.scopes.append(("exit", label))

    def snapshot_integer_values(self, source, target, name):
        target[name] = tuple(source.tolist())


def _observe(fn, name, mode, **fields):
    spec = KernelSpec(name=name, family="test", mode=mode)
    return wrap_op_for_profiling(
        fn, spec=spec, profile=OpProfile(cost_rule=None, **fields)
    )


def test_public_module_observer_preserves_forward_and_records_real_parent_scope():
    def operation(x):
        return x + 1

    operation = _observe(operation, "leaf", "add")

    class Layer(torch.nn.Module):
        def forward(self, x):
            return operation(x)

    module = Layer()
    original = module.forward.__func__
    session = _graph_session("observer")
    observer = Observer()
    with session.watch_module(module, layer_id=3, name="layer3"), session.observe(
        observer
    ):
        assert session.observed_by(observer)
        with session.iteration(iter_id=1, metadata={"logical_batch": 1}):
            result = module(torch.tensor([2]))
    assert result.item() == 3 and module.forward.__func__ is original
    assert session.ops[0].layer_id == session.layers[0].layer_id == 3
    assert session.ops[0].scalar_args["logical_batch"] == 1
    assert len(observer.scopes) == 4
    assert ProfileSession.current() is None and not session.observed_by(observer)
    assert module(torch.tensor([3])).item() == 4 and len(session.ops) == 1


def test_module_exception_is_not_swallowed_and_context_recovers():
    error = ValueError("original")

    class Broken(torch.nn.Module):
        def forward(self, x):
            raise error

    model = Broken()
    session = _graph_session("exception")
    with session.watch_module(model, layer_id=0, name="broken"):
        with pytest.raises(ValueError) as caught:
            with session.iteration(iter_id=1):
                model(torch.tensor([1]))
    assert caught.value is error
    assert session.layers[0].error == "ValueError"
    assert ProfileSession.current() is None
    with session.iteration(iter_id=2):
        assert ProfileSession.current() is session


def test_explicit_dotted_paths_and_integer_matrix_preserve_arguments():
    from dataclasses import dataclass

    @dataclass
    class Metadata:
        indices: torch.Tensor
        scale: int

    calls = []

    def fn(x, meta):
        calls.append((x, meta))
        return x * meta.scale

    wrapped = _observe(
        fn,
        "paths",
        "paths",
        scalar_args=("meta.scale",),
        integer_tensor_args=("meta.indices",),
        tensor_args=("meta.absent",),
    )
    matrix = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    metadata = Metadata(matrix, 3)
    session = _graph_session("paths")
    x = torch.tensor([2])
    with session.iteration(iter_id=1):
        result = wrapped(x, metadata)
    assert calls[0][0] is x and calls[0][1] is metadata and result.item() == 6
    assert session.ops[0].tensor_values["meta.indices"] == (1, 2, 3, 4)
    assert session.ops[0].scalar_args["meta.scale"] == 3
    assert "meta.absent" not in session.ops[0].inputs
    assert metadata.indices.data_ptr() == matrix.data_ptr()
    with session.iteration(iter_id=2):
        wrapped(x, Metadata(matrix.T, 3))
    assert session.ops[1].tensor_values["meta.indices"] is None


@pytest.fixture
def cpu_gpu_allocations(monkeypatch):
    # Only GPU/pinned allocation unavailable on this CPU host is replaced.
    def on_cpu(factory):
        def allocate(*args, **kwargs):
            kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(torch, "empty", on_cpu(torch.empty))
    monkeypatch.setattr(torch, "zeros", on_cpu(torch.zeros))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def captured(tmp_path):
    cap = GraphCapture(
        session=_graph_session("capture"),
        costs=CostRegistry(),
        hardware=HardwareProfile("fixture", {}, None, "unit test"),
        capture_id="capture",
        graph_key=("default", 1),
        nodes=None,
        max_metadata_bytes=64,
        max_scopes=4,
        metadata={"run_id": "test"},
        output=tmp_path / "capture.json",
        modules=[],
    )
    cap.used = 16
    cap.snapshots = [IntegerSnapshot("op", "routes", 0, 4, "torch.int32")]
    return cap


def test_index_rows_are_visible_in_order_and_output_is_exclusive(
    tmp_path, cpu_gpu_allocations
):
    output = tmp_path / "replays.jsonl"
    collector = _collector(output, slots=1, steps=1)
    expected = b""
    try:
        with pytest.raises(ValueError, match="already exists"):
            _collector(output, slots=1, steps=1)
        for row in ({"event": "first", "name": "层"}, {"event": "second", "step": 2}):
            collector.emit(row)
            expected += (json.dumps(row, allow_nan=False) + "\n").encode("utf-8")
            assert output.read_bytes() == expected
    finally:
        collector.close()
    collector.close()
    assert output.read_bytes() == expected
    with pytest.raises(ValueError, match="closed file"):
        collector.emit({"event": "after_close"})


def _step(collector, number):
    return ProfileStep(
        owner=collector,
        run_id="test",
        rank=0,
        serving_step=number,
        request_ids=("request",),
        pool_indices=(7,),
    )


def _captured_step(collector, tmp_path, number):
    step = _step(collector, number)
    step.capture = captured(tmp_path)
    step.lease, reason = collector.slots.reserve(step.step_id)
    assert reason is None
    return step


@pytest.fixture
def pending_capture(tmp_path, cpu_gpu_allocations):
    collector = _collector(tmp_path / "replays.jsonl", slots=1, steps=2)
    try:
        yield collector, _captured_step(collector, tmp_path, 1)
    finally:
        collector.close()


def test_ready_result_writer_persists_binary_before_slot_reuse(
    tmp_path, pending_capture
):
    collector, step = pending_capture
    collector.host_buffers[0][:16].view(torch.int32).copy_(
        torch.tensor([9, 10, 11, 12], dtype=torch.int32)
    )
    event = object()
    step.bind_result_event(event)
    step.bind_forward_id(42)
    with pytest.raises(ValueError, match="exact result"):
        step.device_results_ready(object())
    step.device_results_ready(event)
    state = collector.flush_ready()
    assert state["writer_error"] is None and state["persisted_payloads"] == 1
    row = json.loads((tmp_path / "replays.jsonl").read_text())
    payload = Path(row["binary_payload"]["path"]).read_bytes()
    assert struct.unpack("4i", payload) == (9, 10, 11, 12)
    assert row["binary_payload"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert (
        row["forward_id"] == 42
        and row["completion_identity_state"] == "completion_identity_unavailable"
    )
    assert "integer_values" not in row
    replacement, reason = collector.slots.reserve("another")
    assert reason is None and replacement.generation == step.lease.generation + 1
    with pytest.raises(ValueError, match="exact result"):
        step.device_results_ready(event)
    collector.close()
    collector.close()


def test_eager_reservation_is_bounded_and_independent_of_graph_slots(
    tmp_path, cpu_gpu_allocations
):
    collector = _collector(tmp_path / "replays.jsonl", slots=1, steps=3)

    try:
        first, second, third = (_step(collector, number) for number in (1, 2, 3))
        with pytest.raises(RuntimeError, match="forward failed"):
            with collector.reserve_eager_metadata(first) as reserved:
                assert reserved
                assert collector.slots.reserve("graph")[0] is not None
                with collector.reserve_eager_metadata(second) as overflow:
                    assert not overflow
                event = object()
                second.bind_result_event(event)
                second.device_results_ready(event)
                raise RuntimeError("forward failed")
        with collector.reserve_eager_metadata(third) as reserved:
            assert reserved
        state = collector.flush_ready()
        row = json.loads(collector.output.read_text())
        assert row["step_id"] == second.step_id and row["device_ready_sequence"] == 1
        assert row["unavailable_reason"] == "metadata_dropped:eager_postwindow_capacity"
        assert state["dropped_metadata"] == 1 and state["persisted_eager"] == 0
    finally:
        collector.close()


def test_failed_persistence_retains_lease_and_reports_missing(
    tmp_path, pending_capture
):
    collector, step = pending_capture
    (tmp_path / "rank-0.step-1.metadata.bin").write_bytes(b"previous evidence")
    event = object()
    step.bind_result_event(event)
    step.device_results_ready(event)
    collector.close()
    row = json.loads((tmp_path / "replays.jsonl").read_text())
    assert "persistence_failed" in row["unavailable_reason"]
    assert collector.slots.reserve("second")[1] == "ring_full"
    assert (
        tmp_path / "rank-0.step-1.metadata.bin"
    ).read_bytes() == b"previous evidence"


def test_index_flush_failure_retains_slots_and_does_not_hang(
    tmp_path, cpu_gpu_allocations
):
    import threading

    collector = _collector(tmp_path / "index.jsonl", slots=2, steps=3)

    # Keep a real descriptor open, but make writes fail at the OS boundary.
    # TextIOWrapper buffers write(), so only a per-row flush exposes this error.
    readonly = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(readonly, collector._index_stream.fileno())
    finally:
        os.close(readonly)
    for index in range(2):
        step = _captured_step(collector, tmp_path, index + 1)
        event = object()
        step.bind_result_event(event)
        step.device_results_ready(event)
    result = {}

    def flush():
        result.update(collector.flush_ready())

    waiter = threading.Thread(target=flush, daemon=True)
    waiter.start()
    waiter.join(timeout=2)
    assert not waiter.is_alive()
    assert "failure index unavailable" in result["writer_error"]
    assert result["persisted_payloads"] == 0
    assert result["dropped_metadata"] == 2
    assert result["slot_states"]["ready"] == 2
    assert collector.slots.reserve("third")[1] == "ring_full"
    assert collector.output.read_bytes() == b""
    with pytest.raises(OSError):
        collector.close()
    collector.close()


def test_window_is_relative_to_profile_start_not_warmup():
    from tokenspeed_kernel.profile_nvtx import ProfileWindow

    window = ProfileWindow(start_step=2, num_steps=2)
    for _ in range(20):
        assert not window.select()
    assert window.observed == window.selected == 0
    window.start()
    assert [window.select() for _ in range(5)] == [False, True, True, False, False]
    window.stop()
    assert not window.select() and window.observed == 5
    with pytest.raises(ValueError, match="one window"):
        window.start()


def test_declared_paths_skip_properties_and_snapshot_namedtuple_matrix():
    from typing import NamedTuple

    class Routes(NamedTuple):
        topk_ids: torch.Tensor

    class Metadata:
        @property
        def forbidden(self):
            raise AssertionError("metadata must not execute properties")

    def fn(meta, routes):
        return routes.topk_ids

    wrapped = _observe(
        fn,
        "paths",
        "paths",
        scalar_args=("meta.forbidden",),
        integer_tensor_args=("routes.topk_ids",),
    )
    matrix = torch.tensor([[1, 2]], dtype=torch.int32)
    session = _graph_session("declared")
    with session.iteration(iter_id=1):
        assert wrapped(Metadata(), Routes(matrix)) is matrix
    assert session.ops[0].scalar_args["meta.forbidden"] is None
    assert session.ops[0].tensor_values["routes.topk_ids"] == (1, 2)


def test_graph_observer_never_reuses_capture_time_cpu_lengths(
    tmp_path, cpu_gpu_allocations
):
    cap = captured(tmp_path)
    target = {}
    cap.snapshot_integer_values(torch.tensor([7], dtype=torch.int32), target, "lengths")
    assert target["lengths"] is None
    assert (
        cap.unavailable[-1]["reason"]
        == "cpu_integer_argument_not_dynamic_capture_bound"
    )
    assert cap.unavailable[-1]["trace_label"] == str(id(target))
