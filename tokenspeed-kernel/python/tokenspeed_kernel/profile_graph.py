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

"""CUDA Graph capture metadata and bounded serving-window state for utilization profiling."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from tokenspeed_kernel.op_profile import CostRegistry, ProfileSession
from tokenspeed_kernel.profile_utilization import HardwareProfile

_current_graph_capture: ContextVar[GraphCapture | None] = ContextVar(
    "tokenspeed_graph_capture", default=None
)


class ProfileWindow:
    """Bounded serving-step selection window."""

    def __init__(self, *, start_step: int, num_steps: int):
        self.start_step, self.num_steps = start_step, num_steps
        self.active = self._started = False
        self.observed = self.selected = 0

    def start(self) -> None:
        if self._started:
            raise ValueError(
                "A utilization run has one window; choose a new run/output to profile again"
            )
        self._started = self.active = True

    def select(self) -> bool:
        if not self.active:
            return False
        self.observed += 1
        if self.start_step <= self.observed < self.start_step + self.num_steps:
            self.selected += 1
            return True
        return False

    def stop(self) -> None:
        self.active = False


@dataclass(frozen=True)
class IntegerSnapshot:
    trace_label: str
    name: str
    offset: int
    count: int
    dtype: str


class GraphCapture:
    """Capture CUDA Graph node-to-scope ownership; observer nodes are tracked separately."""

    def __init__(
        self,
        *,
        session: ProfileSession,
        costs: CostRegistry,
        hardware: HardwareProfile,
        capture_id: str,
        graph_key: tuple,
        nodes: Any,
        max_metadata_bytes: int,
        max_scopes: int,
        metadata: dict,
        output: Path,
        modules: list,
    ):
        self.session, self.costs, self.hardware = session, costs, hardware
        self.capture_id, self.graph_key, self.nodes = capture_id, graph_key, nodes
        self.max_metadata_bytes, self.max_scopes = max_metadata_bytes, max_scopes
        self.metadata, self.output, self.modules = metadata, output, modules
        self.storage = torch.zeros(
            max_metadata_bytes, dtype=torch.uint8, device=torch.cuda.current_device()
        )
        self.used = 0
        self.snapshots: list[IntegerSnapshot] = []
        self.scopes: list[dict] = []
        self.observer_nodes: set[int] = set()
        self.unavailable: list[dict] = []
        self._stack: list[int] = []
        self._observer_depth = 0
        self._capture_token = None
        self._thread = threading.get_native_id()
        self._contexts = ExitStack()

    @staticmethod
    def current() -> GraphCapture | None:
        return _current_graph_capture.get()

    def _diff(self, before: tuple[int, set[int]], error: str) -> tuple[int, set[int]]:
        graph, after = self.nodes.snapshot()
        if graph != before[0] or not before[1] <= after:
            raise RuntimeError(error)
        return graph, after - before[1]

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        """Mark all CUDA Graph nodes added inside this block as profiler observer overhead."""
        self._observer_depth += 1
        before = self.nodes.snapshot() if self._observer_depth == 1 else None
        try:
            yield
        finally:
            try:
                if self._observer_depth == 1 and before is not None:
                    self.observer_nodes.update(
                        self._diff(
                            before, "Observer scope changed capture graph identity"
                        )[1]
                    )
            finally:
                self._observer_depth -= 1

    def __enter__(self) -> GraphCapture:
        self._capture_token = _current_graph_capture.set(self)
        try:
            with ExitStack() as ctxs:
                for entry in self.modules:
                    if len(entry) == 4:
                        mod, lid, name, model_name = entry
                    else:
                        mod, lid, name = entry
                        model_name = None
                    ctxs.enter_context(
                        self.session.watch_module(
                            mod, layer_id=lid, name=name, model_name=model_name
                        )
                    )
                ctxs.enter_context(self.session.observe(self))
                ctxs.enter_context(
                    self.session.iteration(iter_id=0, metadata=self.metadata)
                )
                self._contexts = ctxs.pop_all()
        except BaseException:
            _current_graph_capture.reset(self._capture_token)
            self._capture_token = None
            raise
        return self

    def __exit__(self, kind, error, traceback) -> None:
        try:
            self._contexts.__exit__(kind, error, traceback)
        finally:
            if self._capture_token is not None:
                _current_graph_capture.reset(self._capture_token)
                self._capture_token = None
        if error is not None:
            return
        targets = {str(id(op.tensor_values)): op.trace_label for op in self.session.ops}
        self.snapshots = [
            replace(i, trace_label=targets[i.trace_label]) for i in self.snapshots
        ]
        for i in self.unavailable:
            i["trace_label"] = targets[i["trace_label"]]
        for s in self.scopes:
            s["graph_node_ids"] = sorted(set(s["graph_node_ids"]) - self.observer_nodes)
        all_nodes = self.observer_nodes.union(
            *(set(s["graph_node_ids"]) for s in self.scopes)
        )
        report = {
            **self.session.report(costs=self.costs),
            "execution_mode": "cuda_graph_capture",
            "capture_id": self.capture_id,
            "graph_key": self.graph_key,
            "session_id": self.session.run_id,
            "run_id": self.metadata["run_id"],
            "process_id": os.getpid(),
            "thread_id": self._thread,
            "hardware": asdict(self.hardware),
            "graph_scopes": self.scopes,
            "graph_node_types": [self.nodes.node_types[n] for n in sorted(all_nodes)],
            "graph_node_type_api": "cudaGraphNodeGetType",
            "observer_graph_node_ids": sorted(self.observer_nodes),
            "integer_snapshots": [asdict(i) for i in self.snapshots],
            "integer_metadata_bytes": self.used,
            "unavailable_integer_metadata": self.unavailable,
            "static_metadata": self.metadata,
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("x") as stream:
            json.dump(report, stream, allow_nan=False)
            stream.write("\n")

    def snapshot_integer_selection(self, producer, target, inputs, name) -> None:
        from tokenspeed_kernel.op_profile import _snapshot_selection

        with self.observer_scope():
            _snapshot_selection(self, producer, target, inputs, name)

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        target[name] = None
        start = (self.used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        reason = (
            "cpu_integer_argument_not_dynamic_capture_bound"
            if source.device.type != "cuda"
            else (
                "integer_argument_on_other_device"
                if source.device.index != torch.cuda.current_device()
                else (
                    "capture_metadata_byte_capacity"
                    if end > self.max_metadata_bytes
                    else None
                )
            )
        )
        if reason:
            self.unavailable.append(
                {"trace_label": str(id(target)), "name": name, "reason": reason}
            )
            return
        with self.observer_scope():
            self.storage[start:end].view(source.dtype).copy_(source, non_blocking=True)
        self.snapshots.append(
            IntegerSnapshot(
                str(id(target)), name, start, source.numel(), str(source.dtype)
            )
        )
        self.used = end

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        if threading.get_native_id() != self._thread:
            raise RuntimeError("Graph capture must remain on its execution thread")
        if len(self.scopes) >= self.max_scopes:
            raise RuntimeError("Graph profile max_scopes exhausted")
        scope = {
            "scope_id": len(self.scopes),
            "parent_scope_id": self._stack[-1] if self._stack else None,
            "trace_label": label,
            "display_name": display_name,
        }
        before = self.nodes.snapshot()
        self.scopes.append(scope)
        self._stack.append(scope["scope_id"])
        try:
            yield
            graph, added = self._diff(
                before, "Capture graph identity changed or nodes were removed"
            )
            scope.update(graph_id=graph, graph_node_ids=sorted(added))
        except BaseException:
            del self.scopes[scope["scope_id"] :]
            raise
        finally:
            self._stack.pop()


class ProfileStep:
    """Per-step serving identity bound to one forward execution and its copy event."""

    def __init__(
        self,
        *,
        owner: GraphReplayCollector,
        run_id: str,
        rank: int,
        serving_step: int,
        request_ids: tuple[str, ...],
        pool_indices: tuple[int, ...],
    ):
        self.owner, self.run_id, self.rank, self.serving_step = (
            owner,
            run_id,
            rank,
            serving_step,
        )
        self.step_id = f"{run_id}:r{rank}:s{serving_step}"
        self.request_ids, self.pool_indices = request_ids, pool_indices
        self.capture = self.shared_eager_backend = self.unavailable_reason = None
        self._event = self.device_ready_sequence = None
        self._ready, self.geometry = False, {}
        self.owner.selected_steps += 1

    def identity(self) -> dict:
        return {
            "run_id": self.run_id,
            "rank": self.rank,
            "step_id": self.step_id,
            "serving_step": self.serving_step,
            "request_ids": self.request_ids,
            "request_pool_indices": self.pool_indices,
        }

    def unavailable(self, reason: str) -> None:
        self.unavailable_reason = reason

    def bind_shared_eager(self, backend: str) -> None:
        if self.capture is not None:
            raise ValueError("A serving step must have one execution path")
        self.shared_eager_backend = backend

    def bind_result_event(self, event: Any) -> None:
        if self._event is not None:
            raise ValueError("Bind the result-copy event exactly once")
        self._event = event
        if (
            self.shared_eager_backend is None
            and self.capture is None
            and self.unavailable_reason is None
        ):
            self.unavailable("no_graph_metadata_for_step")

    def device_results_ready(self, event: Any) -> None:
        if self._ready or self._event is not event or event is None:
            raise ValueError(
                "Profile metadata requires its exact result synchronization"
            )
        self._ready = True
        self.owner.persist_ready(self)

    def ready_record(self) -> dict:
        record = {
            **self.identity(),
            "event": "device_results_ready",
            "device_ready_sequence": self.device_ready_sequence,
            "process_id": os.getpid(),
            "capture_id": self.capture.capture_id if self.capture is not None else None,
            "capture_file": (
                str(self.capture.output) if self.capture is not None else None
            ),
            "unavailable_reason": self.unavailable_reason,
            "geometry": self.geometry,
        }
        if self.shared_eager_backend is not None:
            record["execution_mode"] = "shared_eager"
            record["shared_eager_backend"] = self.shared_eager_backend
        return record


class GraphReplayCollector:
    """Append-only step manifest for a rank's profiling window."""

    def __init__(
        self,
        *,
        output: Path,
        metadata_slots: int = 8,
        max_metadata_bytes: int = 1 << 20,
        max_steps: int = 1,
        profile_config_sha256: str | None = None,
    ):
        del metadata_slots, max_metadata_bytes, max_steps
        if output.exists():
            raise ValueError("Profile replay output already exists; choose a new run")
        self.output, self._profile_config_sha256 = output, profile_config_sha256
        self._write_lock = threading.Lock()
        self.selected_steps = self.device_ready_steps = self.shared_eager_steps = (
            self.dropped_metadata
        ) = 0
        self._writer_error: str | None = None
        self._closed = False
        output.parent.mkdir(parents=True, exist_ok=True)
        self._index_stream = output.open("x", encoding="utf-8")

    def persist_ready(self, step: ProfileStep) -> None:
        self.device_ready_steps += 1
        step.device_ready_sequence = self.device_ready_steps
        row = step.ready_record()
        try:
            self.emit(row)
            if (
                step.shared_eager_backend is not None
                and row.get("unavailable_reason") is None
            ):
                self.shared_eager_steps += 1
        except Exception as error:
            self._writer_error = f"Ready identity index unavailable: {error}"

    def flush_ready(self) -> dict:
        return {
            "selected_steps": self.selected_steps,
            "device_results_ready": self.device_ready_steps,
            "shared_eager_steps": self.shared_eager_steps,
            "profile_config_sha256": self._profile_config_sha256,
            "dropped_metadata": self.dropped_metadata,
            "unresolved_result_metadata": self.selected_steps - self.device_ready_steps,
            "writer_flushed": True,
            "writer_error": self._writer_error,
        }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with self._write_lock:
                self._index_stream.close()

    def emit(self, row: dict) -> None:
        with self._write_lock:
            self._index_stream.write(json.dumps(row, allow_nan=False) + "\n")
            if (
                row.get("event") == "device_results_ready"
                and row.get("unavailable_reason") is not None
            ):
                self.dropped_metadata += 1
            self._index_stream.flush()
