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

import copy
import hashlib
import json
import os
import sqlite3
import struct
import subprocess
import sys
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
from tokenspeed_kernel.profile_graph_analysis import (
    _read_native_index,
    analyze_graph_replays,
    decode_replay,
    default_cost_registry,
    file_source,
)
from tokenspeed_kernel.profile_native_report import audit_nvtx_locators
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
    from typing import NamedTuple

    class Routes(NamedTuple):
        topk_ids: torch.Tensor

    @dataclass
    class Metadata:
        indices: torch.Tensor
        scale: int

        @property
        def forbidden(self):
            raise AssertionError("metadata must not execute properties")

    x = torch.tensor([2])
    matrix = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    routes = Routes(matrix[:1])
    session = _graph_session("paths")

    def fn(value, metadata, route):
        assert value is x and metadata is meta and route is routes
        return value * metadata.scale, route.topk_ids

    wrapped = _observe(
        fn,
        "paths",
        "paths",
        scalar_args=("metadata.scale", "metadata.forbidden"),
        integer_tensor_args=("metadata.indices", "route.topk_ids"),
        tensor_args=("metadata.absent",),
    )
    for i, indices in enumerate((matrix, matrix.T)):
        meta = Metadata(indices, 3)

        with session.iteration(iter_id=i):
            result, ids = wrapped(x, meta, routes)
        assert result.item() == 6 and ids is routes.topk_ids
        op = session.ops[i]
        expected = (1, 2, 3, 4) if indices.is_contiguous() else None
        assert op.tensor_values["metadata.indices"] == expected
        assert op.tensor_values["route.topk_ids"] == (1, 2)
        assert op.scalar_args["metadata.scale"] == 3
        assert op.scalar_args["metadata.forbidden"] is None
        assert "metadata.absent" not in op.inputs
        assert meta.indices.data_ptr() == matrix.data_ptr()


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


# --- Graph analysis ---

_SYNTHETIC_CAPTURE_JSON = '{"schema_version": 1, "run_id": "synthetic-cpu-graph-v1", "model_id": "synthetic-small-geometry", "rank": 0, "timing_kind": "cpu_scope", "backend": "none", "execution_mode": "cuda_graph_capture", "ops": [{"iter_id": 0, "layer_id": 0, "occurrence": 0, "inner_id": 0, "op_name": "attention.mla", "implementation": "synthetic-unproven", "cost_rule": "mla_decode.v2", "inputs": {"q": {"shape": [1, 1, 2, 6], "dtype": "torch.bfloat16", "stride": [12, 12, 6, 1], "device": "cuda:0", "logical_bytes": 24}, "kv_cache": {"shape": [8, 4, 1, 6], "dtype": "torch.bfloat16", "stride": [24, 6, 6, 1], "device": "cuda:0", "logical_bytes": 384}, "page_table": {"shape": [1, 4], "dtype": "torch.int32", "stride": [4, 1], "device": "cuda:0", "logical_bytes": 16}, "cache_seqlens": {"shape": [1], "dtype": "torch.int32", "stride": [1], "device": "cuda:0", "logical_bytes": 4}}, "outputs": {"return": {"shape": [1, 1, 2, 4], "dtype": "torch.bfloat16", "stride": [8, 8, 4, 1], "device": "cuda:0", "logical_bytes": 16}}, "cpu_start_ns": 0, "cpu_duration_ns": 100, "error": null, "trace_label": "layer=0 | op=attention.mla | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/0", "autocast_enabled": false, "scalar_args": {"run_id": "synthetic-cpu-graph-v1", "logical_batch": 1, "query_width": 1, "attention_tp_size": 8, "dcp_size": 1, "expert_tp_size": 1, "expert_ep_size": 4, "moe_group_count": 1, "moe_route_policy": "global_expert_id", "moe_expert_placement": "trivial", "moe_enable_eplb": false, "kv_lora_rank": 4, "qk_rope_head_dim": 2, "window_left": -1, "noncausal_block_size": 1, "return_lse": false}, "tensor_values": {"cache_seqlens": null}, "static_traits": {}}, {"iter_id": 0, "layer_id": 0, "occurrence": 0, "inner_id": 1, "op_name": "moe.experts", "implementation": "synthetic-unproven", "cost_rule": "grouped_experts.v2", "inputs": {"hidden_states": {"shape": [1, 4], "dtype": "torch.bfloat16", "stride": [4, 1], "device": "cuda:0", "logical_bytes": 8}, "topk_output.topk_ids": {"shape": [1, 2], "dtype": "torch.int32", "stride": [2, 1], "device": "cuda:0", "logical_bytes": 8}, "topk_output.topk_weights": {"shape": [1, 2], "dtype": "torch.float32", "stride": [2, 1], "device": "cuda:0", "logical_bytes": 8}, "self.w13_weight": {"shape": [2, 16, 4], "dtype": "torch.float8_e4m3fn", "stride": [64, 4, 1], "device": "cuda:0", "logical_bytes": 128}, "self.w2_weight": {"shape": [2, 4, 8], "dtype": "torch.float8_e4m3fn", "stride": [32, 8, 1], "device": "cuda:0", "logical_bytes": 64}, "self.w13_weight_scale_inv": {"shape": [2, 4, 1], "dtype": "torch.float32", "stride": [4, 1, 1], "device": "cuda:0", "logical_bytes": 32}, "self.w2_weight_scale_inv": {"shape": [2, 1, 2], "dtype": "torch.float32", "stride": [2, 2, 1], "device": "cuda:0", "logical_bytes": 16}}, "outputs": {"return": {"shape": [1, 4], "dtype": "torch.bfloat16", "stride": [4, 1], "device": "cuda:0", "logical_bytes": 8}}, "cpu_start_ns": 0, "cpu_duration_ns": 100, "error": null, "trace_label": "layer=0 | op=moe.experts | rank=0 iter=0 call=1 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/1", "autocast_enabled": false, "scalar_args": {"run_id": "synthetic-cpu-graph-v1", "logical_batch": 1, "query_width": 1, "attention_tp_size": 8, "dcp_size": 1, "expert_tp_size": 1, "expert_ep_size": 4, "moe_group_count": 1, "moe_route_policy": "global_expert_id", "moe_expert_placement": "trivial", "moe_enable_eplb": false, "self.hidden_size": 4, "self.profile_useful_intermediate_size": 6, "self.num_experts": 8, "self.num_local_experts": 2, "self.ep_rank": 1, "self.ep_size": 4, "self.tp_size": 1, "self.zero_expert_num": 0, "self.ep_num_redundant_experts": 0, "self._quant_kind": "fp8", "self.profile_scale_block_shape": [4, 4], "self.plan.supports_all_to_all_ep": false, "do_finalize": true}, "tensor_values": {"topk_output.topk_ids": null}, "static_traits": {}}], "layers": [{"iter_id": 0, "layer_id": null, "occurrence": 0, "cpu_start_ns": 0, "cpu_duration_ns": 100, "error": null, "trace_label": "layer=None | Model | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/layer/0/None/0/None"}, {"iter_id": 0, "layer_id": 0, "occurrence": 0, "cpu_start_ns": 0, "cpu_duration_ns": 100, "error": null, "trace_label": "layer=0 | decoder0 | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/layer/0/0/0/None"}], "analysis": {"coverage_scope": "opted_in_registered_calls", "ops": [{"iter_id": 0, "layer_id": 0, "inner_id": 0, "cost": null, "missing_reason": "Actual per-call MLA visible lengths unavailable; warmup values cannot be reused"}, {"iter_id": 0, "layer_id": 0, "inner_id": 1, "cost": null, "missing_reason": "Actual per-call routing IDs unavailable; warmup values cannot be reused"}], "layers": [{"iter_id": 0, "layer_id": 0, "op_count": 2, "covered_op_count": 0, "covered_cost": {"useful_flops": 0, "executed_flops": 0, "logical_read_bytes": 0, "logical_write_bytes": 0}, "complete_cost": null, "mfu": null, "estimated_mbu": null, "utilization_missing_reason": "device timing and matched hardware peaks unavailable"}]}, "capture_id": "synthetic-cpu-graph-v1:r0:c1", "graph_key": ["default", 1], "session_id": "synthetic-cpu-graph-v1:capture1", "process_id": 51620, "thread_id": 26589019, "hardware": {"name": "synthetic legacy fixture", "compute_flops_per_second": {"fp32_simt": 1000000000000.0}, "hbm_bytes_per_second": 1000000000000.0, "source": "synthetic-only", "schema_version": 1, "device": null, "units": null, "compute_metadata": null, "sources": null, "bandwidth_source_id": null, "input_snapshot": null, "selection": null}, "graph_scopes": [{"scope_id": 0, "parent_scope_id": null, "trace_label": "layer=None | Model | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/layer/0/None/0/None", "display_name": "Model", "graph_id": 100, "graph_node_ids": [101, 201]}, {"scope_id": 1, "parent_scope_id": 0, "trace_label": "layer=0 | decoder0 | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/layer/0/0/0/None", "display_name": "decoder0", "graph_id": 100, "graph_node_ids": [101, 201]}, {"scope_id": 2, "parent_scope_id": 1, "trace_label": "layer=0 | op=attention.mla | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/0", "display_name": "attention.mla", "graph_id": 100, "graph_node_ids": [101]}, {"scope_id": 3, "parent_scope_id": 1, "trace_label": "layer=0 | op=moe.experts | rank=0 iter=0 call=1 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/1", "display_name": "moe.experts", "graph_id": 100, "graph_node_ids": [201]}], "observer_graph_node_ids": [102, 202], "integer_snapshots": [{"trace_label": "layer=0 | op=attention.mla | rank=0 iter=0 call=0 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/0", "name": "cache_seqlens", "offset": 0, "count": 1, "dtype": "torch.int32"}, {"trace_label": "layer=0 | op=moe.experts | rank=0 iter=0 call=1 | ts.profile/synthetic-cpu-graph-v1%3Acapture1/synthetic-small-geometry/0/op/0/0/0/1", "name": "topk_output.topk_ids", "offset": 8, "count": 2, "dtype": "torch.int32"}], "integer_metadata_bytes": 16, "unavailable_integer_metadata": [], "static_metadata": {"run_id": "synthetic-cpu-graph-v1", "logical_batch": 1, "query_width": 1, "attention_tp_size": 8, "dcp_size": 1, "expert_tp_size": 1, "expert_ep_size": 4, "moe_group_count": 1, "moe_route_policy": "global_expert_id", "moe_expert_placement": "trivial", "moe_enable_eplb": false}}'


def test_nsight_masked_device_identity():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        CREATE TABLE TARGET_INFO_GPU(id INTEGER,cuDevice INTEGER,uuid TEXT);
        INSERT INTO TARGET_INFO_GPU VALUES (0,0,hex(zeroblob(16))), (1,1,'11111111111111111111111111111111');
        CREATE TABLE META_DATA_CAPTURE(name TEXT,value TEXT);
        INSERT INTO META_DATA_CAPTURE VALUES ('PROCESS_0:ENVIRONMENT_VARIABLE','CUDA_VISIBLE_DEVICES="1"');
        CREATE TABLE TARGET_INFO_CUDA_CONTEXT_INFO(processId INTEGER,deviceId INTEGER);
        INSERT INTO TARGET_INFO_CUDA_CONTEXT_INFO VALUES (42,0);
        """)
        assert _read_native_index(db, []).device_uuids[0]["uuid"] == "1" * 32
        db.execute("INSERT INTO TARGET_INFO_CUDA_CONTEXT_INFO VALUES (43,0)")
        assert _read_native_index(db, []).device_uuids[0]["uuid"] == "0" * 32


@pytest.fixture
def graph_case(tmp_path):
    capture = json.loads(_SYNTHETIC_CAPTURE_JSON)
    # The collector's original CPU fixture records useful FLOPs but deliberately
    # has no proven compute engine. Tests retain that missing normalization.
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(capture))
    payload = tmp_path / "metadata.bin"
    payload.write_bytes(struct.pack("<i4xii", 7, 2, 2))
    step_id = f"{capture['run_id']}:r0:s42"
    row = dict(
        run_id=capture["run_id"],
        rank=0,
        step_id=step_id,
        serving_step=42,
        forward_id=900,
        event="device_results_ready",
        process_id=capture["process_id"],
        replay_thread_id=12345,
        capture_id=capture["capture_id"],
        capture_file=str(capture_path),
        replay_nvtx_label=f"tokenspeed.profile.replay | {step_id}",
        metadata_lease=dict(slot=0, generation=1, step_id=step_id),
        binary_payload={**file_source(payload), "bytes": 16},
        unavailable_reason=None,
    )
    index = tmp_path / "replays.jsonl"
    index.write_text(json.dumps(row) + "\n")
    window = tmp_path / "window.json"
    window.write_text(
        json.dumps(
            dict(
                schema="tokenspeed.profile_window/v1",
                run_id=capture["run_id"],
                rank=0,
                writer_flushed=True,
                writer_error=None,
                unresolved_result_metadata=0,
                dropped_metadata=0,
                selected_steps=1,
                device_results_ready=1,
                persisted_payloads=1,
            )
        )
    )
    report = tmp_path / "synthetic.nsys-rep"
    report.write_bytes(b"synthetic fixture, not an Nsight GPU capture")
    database = tmp_path / "synthetic.sqlite"
    pid = capture["process_id"] << 24
    tid = pid | 12345
    with sqlite3.connect(database) as db:
        db.executescript("""
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
        CREATE TABLE NVTX_EVENTS(eventId INTEGER PRIMARY KEY,start INTEGER,end INTEGER,
            globalTid INTEGER,endGlobalTid INTEGER,textId INTEGER,text TEXT,uint64Value INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,
            nameId INTEGER,correlationId INTEGER);
        CREATE TABLE CUDA_GRAPH_NODE_EVENTS(graphNodeId INTEGER,originalGraphNodeId INTEGER,globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,graphNodeId INTEGER,
            correlationId INTEGER,globalPid INTEGER);
        """)
        db.executemany(
            "INSERT INTO StringIds VALUES (?,?)",
            [(1, row["replay_nvtx_label"]), (2, "cudaGraphLaunch_v10000")],
        )
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1,10,20,?,?,1,NULL,42)", (tid, tid))
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (11,19,?,2,5)", (tid,)
        )
        db.executemany(
            "INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (?,?,?)",
            [(1101, 101, tid), (1102, 102, tid), (1201, 201, tid), (1202, 202, tid)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)",
            [
                (100, 130, 1101, 5, pid),
                (120, 125, 1102, 5, pid),
                (140, 180, 1201, 5, pid),
                (170, 175, 1202, 5, pid),
            ],
        )
    return dict(
        capture=capture,
        row=row,
        payload=payload,
        capture_path=capture_path,
        database=database,
        report=report,
        replays=index,
        window=window,
    )


def analyze(case, registry=None):
    return analyze_graph_replays(
        database=case["database"],
        report=case["report"],
        replays=case["replays"],
        window=case["window"],
        registry=(
            default_cost_registry(hbm_policy="logical_io_once")
            if registry is None
            else registry
        ),
        hardware=None,
        evidence_kind="synthetic_cpu_fixture",
        eager_projection=case.get("projection"),
    )


def test_actual_replay_values_costs_and_exact_nodes(graph_case):
    result = analyze(graph_case)
    step = result["steps"][0]
    assert step["graph_node_ids"] == [101, 201]
    assert step["observer_graph_node_ids"] == [102, 202]
    assert [row["cost"]["useful_flops"] for row in step["replay_analysis"]["ops"]] == [
        280,
        288,
    ]
    assert step["attributed_scope_ids"] == [0, 1, 2, 3]
    assert step["attributed_layer_ids"] == [0]
    model = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 0
    )
    assert (
        model["gpu_duration_ns"],
        model["gpu_activity_sum_ns"],
        model["gpu_activity_union_ns"],
    ) == (80, 70, 70)
    assert model["mfu_total"] is None  # synthetic engine identity is unproven
    assert "compute_normalization_unavailable" in model["critical_unknowns"]
    assert result["quantity_scope"] == "per_rank"


def test_dynamic_values_are_not_capture_time_values(graph_case):
    first = analyze(graph_case)["steps"][0]["replay_analysis"]["ops"][0]["cost"][
        "useful_flops"
    ]
    graph_case["payload"].write_bytes(
        struct.pack("<i", 3) + bytes(4) + struct.pack("<ii", 2, 2)
    )
    graph_case["row"]["binary_payload"].update(file_source(graph_case["payload"]))
    graph_case["replays"].write_text(json.dumps(graph_case["row"]) + "\n")
    second = analyze(graph_case)["steps"][0]["replay_analysis"]["ops"][0]["cost"][
        "useful_flops"
    ]
    assert (first, second) == (280, 120)


@pytest.mark.parametrize("problem", ["sha", "bounds", "generation", "overlap"])
def test_malformed_binary_or_lease_rejected(graph_case, problem):
    capture, row = copy.deepcopy(graph_case["capture"]), copy.deepcopy(
        graph_case["row"]
    )
    if problem == "sha":
        row["binary_payload"]["sha256"] = "0" * 64
    if problem == "bounds":
        capture["integer_snapshots"][0]["offset"] = 32
    if problem == "generation":
        row["metadata_lease"]["generation"] = 0
    if problem == "overlap":
        capture["integer_snapshots"][1]["offset"] = 0
    with pytest.raises(ValueError):
        decode_replay(capture, row, payload_path=graph_case["payload"])


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (
            "DROP TABLE CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_native_sqlite_provenance_tables",
        ),
        (
            "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_or_ambiguous_exact_cudaGraphLaunch",
        ),
        (
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_or_ambiguous_exact_cudaGraphLaunch",
        ),
        (
            "UPDATE NVTX_EVENTS SET globalTid=globalTid+1",
            "missing_or_ambiguous_exact_replay_nvtx",
        ),
        (
            "DELETE FROM CUDA_GRAPH_NODE_EVENTS WHERE graphNodeId=1101",
            "correlated_nodes_outside_capture_scopes",
        ),
    ],
)
def test_missing_ambiguous_and_wrong_thread_stay_partial(graph_case, mutation, reason):
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute(mutation)
    result = analyze(graph_case)
    assert reason in result["steps"][0]["critical_unknowns"]
    model = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 0
    )
    assert model["mfu_total"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        "INSERT INTO CUDA_GRAPH_NODE_EVENTS SELECT 1101,999,globalTid FROM CUDA_GRAPH_NODE_EVENTS LIMIT 1",
        "INSERT INTO CUDA_GRAPH_NODE_EVENTS SELECT 101,1101,globalTid FROM CUDA_GRAPH_NODE_EVENTS LIMIT 1",
    ],
)
def test_ambiguous_or_cyclic_clone_rejected(graph_case, mutation):
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute(mutation)
    with pytest.raises(ValueError, match="clone"):
        analyze(graph_case)


def test_unknown_cost_rule_is_explicit(graph_case):
    result = analyze(graph_case, CostRegistry())
    assert all(
        row["cost"] is None for row in result["steps"][0]["replay_analysis"]["ops"]
    )
    assert any(
        "cost_coverage_incomplete" in problem
        for problem in result["steps"][0]["critical_unknowns"]
    )


def test_nvtx_event_id_only_rekey_preserves_full_payload(tmp_path):
    connections = [sqlite3.connect(":memory:") for _ in range(2)]
    try:
        for db in connections:
            db.executescript(
                "CREATE TABLE StringIds(id INTEGER,value TEXT); INSERT INTO StringIds VALUES (7,'original');"
                "CREATE TABLE NVTX_EVENTS(eventId INTEGER PRIMARY KEY,start INTEGER,end INTEGER,textId INTEGER,payload INTEGER);"
                "INSERT INTO NVTX_EVENTS VALUES (1,10,20,7,99);"
            )
        connections[1].execute("UPDATE NVTX_EVENTS SET eventId=88")
        assert audit_nvtx_locators(*connections)["changed_locator_group_count"] == 1
        connections[1].execute("UPDATE NVTX_EVENTS SET payload=100")
        with pytest.raises(ValueError, match="multiset"):
            audit_nvtx_locators(*connections)
    finally:
        for db in connections:
            db.close()


def test_public_cli_import_without_cuda_or_triton():
    code = "import sys, torch; import tokenspeed_kernel.profile_nsys; import tokenspeed_kernel.profile_graph_analysis; assert not torch.cuda.is_initialized(); assert not any(x.startswith(('triton','tokenspeed_triton','tokenspeed_kernel._triton')) for x in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_replay_binds_communication_to_capture_run(graph_case, tmp_path):
    snapshot = tmp_path / "rank-0.communication.json"
    receipt = dict(
        schema="tokenspeed.communication_evidence/v1",
        run_id=graph_case["capture"]["run_id"],
        rank=0,
        config_sha256="b" * 64,
    )
    snapshot.write_text(json.dumps(receipt))
    result = analyze(graph_case)
    assert result["provenance"]["sealed_communication_sources"] == [
        dict(**file_source(snapshot), bytes=snapshot.stat().st_size)
    ]

    snapshot.write_text(json.dumps(dict(receipt, run_id="another-run")))
    with pytest.raises(
        ValueError, match="Communication receipt run/rank/config identity mismatch"
    ):
        analyze(graph_case)


def test_serialized_pure_and_fused_collectives_preserve_bandwidth(graph_case):
    capture = graph_case["capture"]

    # A single four-element row and its RMSNorm weight.
    row = dict(
        shape=[1, 4],
        stride=[4, 1],
        dtype="torch.bfloat16",
        device="cuda:0",
        logical_bytes=8,
    )
    weight = dict(row, shape=[4], stride=[1])
    common = dict(ranks=[0, 1], group_name="attention_tp")
    pure, fused = capture["ops"]
    pure.update(
        cost_rule="nccl_all_reduce_sum.v1",
        op_name="all_reduce",
        inputs={"tensor": row},
        outputs={"return": row},
        scalar_args={**common, "is_sum": True},
        tensor_values={},
    )
    fused.update(
        cost_rule="all_reduce_residual_rmsnorm.v1",
        op_name="all_reduce_rmsnorm",
        inputs={
            "input_tensor": row,
            "residual": row,
            "weight": weight,
        },
        outputs={"return[0]": row, "return[1]": row},
        scalar_args={**common, "fused": True},
        tensor_values={},
    )
    capture.update(integer_snapshots=[], integer_metadata_bytes=0)
    graph_case["capture_path"].write_text(json.dumps(capture))
    graph_case["payload"].write_bytes(b"")
    graph_case["row"]["binary_payload"] = {
        **file_source(graph_case["payload"]),
        "bytes": 0,
    }
    graph_case["replays"].write_text(json.dumps(graph_case["row"]) + "\n")
    result = analyze(graph_case)
    rows = [row for row in result["device_analysis"]["scopes"] if row["kind"] == "op"]
    assert len(rows) == 2
    for row in rows:
        assert row["collective_count"] == 1
        assert row["communication_world_size"] == 2
        assert row["algbw_bytes_per_second"] > 0
        assert row["busbw_bytes_per_second"] > 0
        assert row["busbw_missing_reason"] is None
    assert rows[0]["useful_flops"] == 0
    assert rows[1]["useful_flops"] > 0


@pytest.mark.parametrize("node_type", [5, 6, 7, 0, None, 4])
def test_typed_dependency_nodes_preserve_full_ownership_and_engine_join(
    graph_case, node_type
):
    capture = graph_case["capture"]
    for scope in capture["graph_scopes"]:
        if 101 in scope["graph_node_ids"]:
            scope["graph_node_ids"].append(301)
    capture["graph_node_type_api"] = "cudaGraphNodeGetType"
    capture["graph_node_types"] = [
        dict(
            graph_node_id=301,
            graph_id=100,
            cuda_graph_node_type=node_type,
            unavailable_reason=None,
        )
    ]
    graph_case["capture_path"].write_text(json.dumps(capture))
    tid = (capture["process_id"] << 24) | 12345
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute("INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (1301,301,?)", (tid,))
    contexts = {}
    registry = default_cost_registry(hbm_policy="logical_io_once")

    def resolver(op, cost, context):
        contexts[op.trace_label] = context
        return None

    registry.register_engine_resolver(resolver)
    result = analyze(graph_case, registry)
    row = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 2
    )
    context = contexts[capture["ops"][0]["trace_label"]]
    assert row["owned_graph_node_ids"] == context["source_node_ids"] == [101, 301]
    assert context["join_evidence"]["clone_relations"]["1301"] == 301
    dependency = node_type in {5, 6, 7}
    assert context["complete_join"] is dependency
    assert row["missing_graph_node_ids"] == ([] if dependency else [301])
    assert row["dependency_graph_node_ids"] == ([301] if dependency else [])
    assert row["graph_node_ids"] == [101]


@pytest.fixture
def mixed_case(graph_case, tmp_path):
    import csv

    case = graph_case
    graph = case["row"]
    graph.update(request_ids=["rid"], request_pool_indices=[0])
    config_sha256 = "a" * 64
    index = json.loads(case["window"].read_text())
    index.update(
        selected_steps=2,
        device_results_ready=2,
        persisted_eager=1,
        profile_config_sha256=config_sha256,
    )
    case["window"].write_text(json.dumps(index))
    fields = dict(
        run_id=graph["run_id"],
        rank=0,
        step_id=f"{graph['run_id']}:r0:s43",
        serving_step=43,
        request_ids=["rid"],
        request_pool_indices=[0],
        forward_id=None,
    )
    eager = dict(
        **fields,
        event="device_results_ready",
        execution_mode="eager",
        process_id=graph["process_id"],
    )
    capture = case["capture"]
    cost = analyze(case)["steps"][0]["replay_analysis"]["ops"][0]
    assert cost["cost"] is not None
    cost["cost"]["compute_type"] = "fp32_simt"
    cost["iter_id"] = 43
    op = dict(capture["ops"][0], iter_id=43, trace_label="op")
    op["tensor_values"] = {**op["tensor_values"], "cache_seqlens": [7]}
    report = {
        "schema_version": 1,
        "run_id": f"{graph['run_id']}:eager:43",
        "rank": 0,
        "model_id": capture["model_id"],
        "hardware": capture["hardware"],
        "eager_step": dict(
            **fields,
            profile_config_sha256=config_sha256,
            schema="tokenspeed.profile_eager_step/v1",
        ),
        "layers": [
            dict(layer, iter_id=43, trace_label=label)
            for layer, label in zip(capture["layers"], ("model", "layer"), strict=True)
        ],
        "ops": [op],
        "analysis": {"ops": [cost]},
    }
    id_base = (1 << 53) + 1
    labels = ["Model", "L0", "attention.mla"]
    report["device_analysis"] = dict(
        timing_kind="pending_nsight",
        nvtx_payload_type="int64",
        process_id=graph["process_id"],
        thread_id=12345,
        device="cuda:0",
        scopes=[
            dict(trace_label=key, nvtx_label=label, nvtx_id=id_base + offset)
            for offset, (key, label) in enumerate(zip(("model", "layer", "op"), labels))
        ],
    )
    binding = dict(fields, forward_id=901, event="forward_identity_bound")
    case.update(sidecar=tmp_path / "eager.json", eager=eager, binding=binding)
    _write_sidecar(case, report)
    tid = (graph["process_id"] << 24) | 12345
    ranges = [(30, 50), (32, 45), (34, 37)]
    with sqlite3.connect(case["database"]) as db:
        db.executescript("""
            ALTER TABLE NVTX_EVENTS ADD COLUMN domainId INTEGER;
            ALTER TABLE NVTX_EVENTS ADD COLUMN eventType INTEGER;
            ALTER TABLE NVTX_EVENTS ADD COLUMN int64Value INTEGER;
            ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME ADD COLUMN callchainId INTEGER;
        """)
        db.execute(
            "INSERT INTO NVTX_EVENTS(start,globalTid,text,domainId,eventType) VALUES(0,?,'TokenSpeed',4,75)",
            (tid,),
        )
        db.execute("INSERT INTO StringIds VALUES(3,'cudaLaunchKernel')")
        for offset, ((start, end), label) in enumerate(zip(ranges, labels)):
            db.execute(
                """
                INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
                VALUES(?,?,?,?,?,4,59,?)
                """,
                (start, end, tid, tid, label, id_base + offset),
            )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId,correlationId) VALUES(?,?,?,3,?)",
            [(35, 36, tid, 6), (38, 39, tid, 7)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,NULL,?,?)",
            [(120, 135, 6, tid & ~0xFFFFFF), (175, 200, 7, tid & ~0xFFFFFF)],
        )
        db.execute(
            "INSERT INTO NVTX_EVENTS(start,globalTid,text,domainId,eventType) VALUES(0,?,'Foreign',8,75)",
            (tid,),
        )
        db.execute("""
            INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
            SELECT start,end,globalTid,endGlobalTid,text,8,59,int64Value
            FROM NVTX_EVENTS WHERE eventId=3
            """)
    projection = tmp_path / "projection.csv"
    rows = [
        {
            "RangeId": 3 + offset,
            "Name": f"TokenSpeed:{label}",
            "Orig Start (ns)": start,
            "Orig Duration (ns)": end - start,
            "PID": graph["process_id"],
            "TID": 12345,
            "Projected Start (ns)": 120,
            "Projected Duration (ns)": 80 if offset < 2 else 15,
            "NumGPUOps": 2 if offset < 2 else 1,
        }
        for offset, ((start, end), label) in enumerate(zip(ranges, labels))
    ]
    with projection.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    case["projection"] = projection
    return case


def _write_replays(case):
    rows = (case["row"], case["binding"], case["eager"])
    case["replays"].write_text("".join(json.dumps(row) + "\n" for row in rows))


def _write_sidecar(case, report):
    path = case["sidecar"]
    path.write_text(json.dumps(report))
    case["eager"]["eager_sidecar"] = dict(
        **file_source(path), bytes=path.stat().st_size
    )
    _write_replays(case)


@pytest.mark.parametrize("copy_kind", [2, 1])
def test_mixed_eager_keeps_profiler_d2h_outside_model_activity(mixed_case, copy_kind):
    import csv

    from tokenspeed_kernel.profile_nvtx import PROFILE_METADATA_COPY_LABEL

    case = mixed_case
    sidecar = json.loads(case["sidecar"].read_text())
    process = sidecar["device_analysis"]["process_id"]
    tid = (process << 24) | 12345
    scope_id = (1 << 53) + 10
    sidecar["device_analysis"].update(
        metadata_snapshot_bytes=16,
        metadata_copy_scopes=[
            {
                "trace_label": f"profiler.metadata_copy/{scope_id}",
                "nvtx_label": PROFILE_METADATA_COPY_LABEL,
                "nvtx_id": scope_id,
                "bytes": 16,
            }
        ],
    )
    _write_sidecar(case, sidecar)
    with sqlite3.connect(case["database"]) as db:
        db.execute("INSERT INTO StringIds VALUES(4,'cudaMemcpyAsync')")
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId,correlationId) VALUES(32,33,?,4,8)",
            (tid,),
        )
        observer = db.execute(
            """
            INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
            VALUES(32,34,?,?,?,4,59,?)
            """,
            (tid, tid, PROFILE_METADATA_COPY_LABEL, scope_id),
        ).lastrowid
        db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
                start INTEGER, end INTEGER, graphNodeId INTEGER, correlationId INTEGER,
                globalPid INTEGER, copyKind INTEGER, bytes INTEGER
            )
            """)
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(95,110,NULL,8,?,?,16)",
            (tid & ~0xFFFFFF, copy_kind),
        )
    with case["projection"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows[:2]:
        row.update(
            {"Projected Start (ns)": 95, "Projected Duration (ns)": 105, "NumGPUOps": 3}
        )
    rows.append(
        {
            "RangeId": observer,
            "Name": f"TokenSpeed:{PROFILE_METADATA_COPY_LABEL}",
            "Orig Start (ns)": 32,
            "Orig Duration (ns)": 2,
            "PID": process,
            "TID": 12345,
            "Projected Start (ns)": 95,
            "Projected Duration (ns)": 15,
            "NumGPUOps": 1,
        }
    )
    with case["projection"].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if copy_kind != 2:
        with pytest.raises(ValueError, match="differs from its metadata copy"):
            analyze(case)
        return
    result = analyze(case)
    eager = result["steps"][1]
    evidence = eager["eager_native_timing"]
    (copy,) = evidence["metadata_copy_activities"]
    assert copy["nvtx_id"] == scope_id and copy["memory"]["bytes"] == 16
    assert {item["correlationId"] for item in evidence["activities"]} == {6, 7}
    model = next(
        row
        for row in result["device_analysis"]["scopes"]
        if row["trace_label"] == "model"
    )
    assert (
        model["gpu_start_ns"],
        model["gpu_end_ns"],
        model["gpu_activity_count"],
    ) == (120, 200, 2)
    assert "eager_model_activity_outside_costed_ops" in eager["critical_unknowns"]


def test_mixed_native_ranges(mixed_case, tmp_path):
    from tokenspeed_kernel.profile_native_report import _nvtxt_ranges, _write_ranges

    rows = analyze(mixed_case)["device_analysis"]["scopes"]
    path, _, _ = _write_ranges(rows, 0, 1, tmp_path / "derived.nsys-rep")
    ranges = _nvtxt_ranges(path)
    assert ranges.total() == len(rows)
    for row in rows:
        assert any(
            (start, end) == (row["gpu_start_ns"], row["gpu_end_ns"])
            and label.startswith(row["native_nvtx_label"] + " | ")
            and f"step={row['step_id']} ForwardId={row['forward_id']}" in label
            for start, end, label in ranges
        )


def test_mixed_scope_ownership(mixed_case):
    case = mixed_case
    result = analyze(case)
    graph, eager = result["steps"]
    assert graph["attribution_mode"] == "cuda_graph_node_ids"
    assert eager["attribution_mode"] == "eager_nvtx_gpu_projection"
    assert eager["forward_id"] == 901
    assert eager["scope_kinds"] == ["layer", "model", "op"]
    assert eager["attributed_layer_ids"] == [0]
    assert eager["attributed_scope_ids"] == list(range((1 << 53) + 1, (1 << 53) + 4))
    assert result["collector_window"]["dropped_steps"] == []
    assert result["device_analysis"]["timing_kind"] == "nsight_mixed_graph_eager"
    model, layer, op = result["device_analysis"]["scopes"][-3:]
    assert [item["gpu_duration_ns"] for item in (model, layer, op)] == [80, 80, 15]
    assert op["parent_scope_id"] == layer["scope_id"]
    assert op["mfu"] is None and op["useful_flops"] > 0
    assert len(op["native_activity_rows"]) == 1


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("domain", "closed same-thread TokenSpeed push/pop range"),
        ("graph", "graph-owned eager GPU activity"),
        ("projection", "disagree with the official projection"),
        ("binding", "Late ForwardId binding mismatch"),
        ("sidecar", "Eager sidecar hash or size mismatch"),
    ],
)
def test_mixed_eager_rejects_wrong_native_evidence(mixed_case, failure, reason):
    case = mixed_case
    mutations = {
        "domain": "UPDATE NVTX_EVENTS SET domainId=99 WHERE eventId=3",
        "graph": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=10 WHERE correlationId=6",
        "projection": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=136 WHERE correlationId=6",
    }
    if failure in mutations:
        with sqlite3.connect(case["database"]) as db:
            db.execute(mutations[failure])
    elif failure == "binding":
        case["binding"]["request_ids"] = ["wrong"]
        _write_replays(case)
    else:
        with case["sidecar"].open("a") as stream:
            stream.write("\n")
    with pytest.raises(ValueError, match=reason):
        analyze(case)


@pytest.mark.parametrize("rows", [0, 512])
def test_decode_empty_or_large_route_matrix(graph_case, rows):
    from tokenspeed_kernel.profile_graph_analysis import decode_replay

    capture, row, payload = (graph_case[key] for key in ("capture", "row", "payload"))
    item = capture["integer_snapshots"][0]
    capture["integer_snapshots"] = [item]
    op = next(op for op in capture["ops"] if op["trace_label"] == item["trace_label"])
    count = rows * 16
    item.update(offset=0, count=count, dtype="torch.int32")
    op["inputs"][item["name"]].update(
        shape=[rows, 16], logical_bytes=count * 4, dtype=item["dtype"]
    )
    payload.write_bytes(struct.pack(f"<{count}i", *range(count)))
    capture["integer_metadata_bytes"] = count * 4
    row["binary_payload"] = dict(**file_source(payload), bytes=count * 4)
    decoded = decode_replay(capture, row, payload_path=payload)
    actual = next(
        op for op in decoded["ops"] if op["trace_label"] == item["trace_label"]
    )
    assert actual["tensor_values"][item["name"]] == tuple(range(count))


def test_long_capture_uses_bounded_sql_parameters(graph_case):
    from tokenspeed_kernel.profile_graph_analysis import _read_native_index

    with sqlite3.connect(graph_case["database"]) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
        second = dict(graph_case["row"], process_id=graph_case["row"]["process_id"] + 1)
        result = _read_native_index(db, [graph_case["row"], second])
        assert len(result.activities[(graph_case["row"]["process_id"], 5)]) == 4


def test_graph_only_rejects_orphaned_binding_and_duplicate_activity_claims(graph_case):
    orphan_binding = {
        "event": "forward_identity_bound",
        "run_id": graph_case["row"]["run_id"],
        "rank": 0,
        "step_id": "missing-step",
        "serving_step": 99,
        "forward_id": 999,
        "request_ids": ["r99"],
        "pool_indices": [0],
    }
    graph_case["replays"].write_text(
        json.dumps(graph_case["row"]) + "\n" + json.dumps(orphan_binding) + "\n"
    )
    with pytest.raises(ValueError, match="Late ForwardId binding lacks"):
        analyze(graph_case)

    next_serving_step = graph_case["row"]["serving_step"] + 1
    next_step_id = f"{graph_case['row']['run_id']}:r0:s{next_serving_step}"
    second = dict(
        graph_case["row"],
        step_id=next_step_id,
        serving_step=next_serving_step,
        forward_id=graph_case["row"]["forward_id"] + 1,
        device_ready_sequence=2,
        metadata_lease={
            **graph_case["row"]["metadata_lease"],
            "step_id": next_step_id,
            "generation": graph_case["row"]["metadata_lease"]["generation"] + 1,
        },
        replay_nvtx_label=f"tokenspeed.profile.replay | {next_step_id}",
    )
    with sqlite3.connect(graph_case["database"]) as db:
        pid, tid = second["process_id"], second["replay_thread_id"]
        global_tid = (pid << 24) | tid
        db.execute(
            "INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text) VALUES (1,100,?,?,?)",
            (global_tid, global_tid, second["replay_nvtx_label"]),
        )
    graph_case["window"].write_text(
        json.dumps(
            {
                **json.loads(graph_case["window"].read_text()),
                "selected_steps": 2,
                "device_results_ready": 2,
                "persisted_payloads": 2,
            }
        )
    )
    graph_case["replays"].write_text(
        json.dumps(graph_case["row"]) + "\n" + json.dumps(second) + "\n"
    )
    with pytest.raises(ValueError, match="belongs to multiple serving steps"):
        analyze(graph_case)


def test_graph_iter_gpu_activities_validates_graph_node_id_column(tmp_path):
    from tokenspeed_kernel.profile_nsys import iter_gpu_activities

    db_path = tmp_path / "no_graph_node.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT, end INT, globalPid INT, correlationId INT)"
        )
        with pytest.raises(ValueError, match="Graph GPU projection table lacks fields"):
            list(iter_gpu_activities(db, {1}, pids=[100]))


def test_native_report_next_pid_scans_all_tables_and_stages_unverified_output(
    graph_case, tmp_path, monkeypatch
):
    from tokenspeed_kernel import profile_native_report as native_report

    db_path = tmp_path / "trace.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE NVTX_EVENTS(globalTid INT)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?)", (10 << 24,))
        db.execute("CREATE TABLE OSRT_API(globalTid INT)")
        db.execute("INSERT INTO OSRT_API VALUES (?)", (500 << 24,))
        db.execute("CREATE TABLE ThreadNames(processId INT)")
        db.execute("INSERT INTO ThreadNames VALUES (777)")
        assert native_report._next_process_id(db) == 778

    importer = tmp_path / "ImportNvtxt"
    importer.write_bytes(b"#!/bin/sh\n")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(analyze(graph_case)))
    output = tmp_path / "annotated.nsys-rep"

    def fake_export(_nsys, _rep, dest):
        dest.write_bytes(db_path.read_bytes())
        return dest

    def fake_run(cmd, check):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"merged")

    monkeypatch.setattr(native_report, "export_sqlite", fake_export)
    monkeypatch.setattr(native_report.subprocess, "run", fake_run)
    monkeypatch.setattr(
        native_report,
        "_verify_annotation",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("audit failed")),
    )
    with pytest.raises(RuntimeError, match="audit failed"):
        native_report.annotate_report(
            report=graph_case["report"],
            metrics=metrics,
            output=output,
            importer=importer,
            target_id="0:0",
            nsys="nsys",
        )
    assert not output.exists()
    assert not output.with_suffix(".nvtxt").exists()
    assert not output.with_suffix(".verification.json").exists()
