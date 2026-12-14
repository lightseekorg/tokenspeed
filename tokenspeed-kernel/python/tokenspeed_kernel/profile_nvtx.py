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

"""Record NVTX scopes and CUDA graph metadata for Nsight Systems."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import queue
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import torch
from tokenspeed_kernel.op_profile import CostRegistry, ProfileSession
from tokenspeed_kernel.profile_utilization import HardwareProfile

if TYPE_CHECKING:
    from nvtx import Domain

_scope_ids = count(1)
PROFILE_METADATA_COPY_LABEL = "Profiler integer metadata D2H"


def _next_scope_id() -> int:
    scope_id = next(_scope_ids)
    if not 0 <= scope_id < (1 << 63):
        raise OverflowError("Native NVTX scope_id must be in [0, 2**63 - 1]")
    return scope_id


class NvtxUnavailableError(RuntimeError):
    """Eager profiling cannot emit native NVTX ranges in this process."""


@cache
def _nvtx_domain() -> Domain:
    try:
        import nvtx
    except ModuleNotFoundError as error:
        if error.name != "nvtx":
            raise
        raise NvtxUnavailableError(
            "Eager native profiling requires NVIDIA nvtx==0.2.17"
        ) from error
    try:
        installed = version("nvtx")
    except PackageNotFoundError:
        installed = None
    if installed != "0.2.17":
        raise NvtxUnavailableError(
            f"Eager native profiling requires NVIDIA nvtx==0.2.17 (found {installed})"
        )
    domain = nvtx.get_domain("TokenSpeed") if nvtx.enabled() else None
    if not isinstance(domain, nvtx.Domain):
        raise NvtxUnavailableError(
            "TokenSpeed NVTX domain is inactive; run under Nsight Systems "
            "2026.5+ with --trace=cuda,nvtx and without NVTX_DISABLE"
        )
    return domain


@dataclass(frozen=True)
class _RecordedScope:
    trace_label: str
    nvtx_label: str
    nvtx_id: int


@dataclass(frozen=True)
class _MetadataCopyScope(_RecordedScope):
    bytes: int


@dataclass
class _IntegerSnapshot:
    target: dict[str, tuple[int, ...] | None]
    name: str
    host: torch.Tensor


class NvtxTimeline:
    """Record native NVTX identities and costs without measuring GPU time.

    Nsight timestamps ranges and CUDA activities. After capture, profile_nsys
    joins its GPU projection to these identities and calculates utilization.

    Args:
        session: An unused ProfileSession with backend='nvtx'.
        costs: Explicit implementation cost rules; missing costs remain N/A.
        hardware: Per-device peaks with matching compute types and source.
        stream: The execution stream, also used for explicit metadata snapshots.
        max_scopes: Maximum number of op and layer calls together.
        output: Cost metadata accompanying nsys-rep; GPU metrics are pending.
        max_metadata_bytes: Pinned-host capacity for explicitly requested integer
            tensor snapshots, allocated before collection. Exhaustion raises.
        eager_step: Serving step identity and config hash. Its existing
            result event gates CPU-side finalization instead of a stream wait.
    """

    def __init__(
        self,
        session: ProfileSession,
        *,
        costs: CostRegistry,
        hardware: HardwareProfile,
        stream: torch.cuda.Stream,
        max_scopes: int,
        output: Path,
        max_metadata_bytes: int = 1 << 20,
        eager_step: dict | None = None,
    ) -> None:
        if session.backend != "nvtx":
            raise ValueError("Native timeline requires backend='nvtx'")
        if max_scopes < 1:
            raise ValueError("max_scopes must be positive")
        if type(max_metadata_bytes) is not int or max_metadata_bytes < 1:
            raise ValueError("max_metadata_bytes must be a positive integer")
        self.session = session
        self.costs = costs
        self.hardware = (
            hardware.validate_cuda_device(stream.device)
            if hardware.schema_version == 2
            else hardware
        )
        self.stream = stream
        self.max_scopes = max_scopes
        self.output = output
        self.max_metadata_bytes = max_metadata_bytes
        self.eager_step = eager_step
        self._device_name: str | None = None
        self._stream_id: int | None = None
        self._deferred = False
        self._domain: Domain | None = None
        self._thread: int | None = None
        self._scopes: list[_RecordedScope] = []
        self._metadata_copy_scopes: list[_MetadataCopyScope] = []
        self._snapshots: list[_IntegerSnapshot] = []
        self._unavailable_snapshots: list[tuple[int, str, str]] = []
        self._metadata_buffer: torch.Tensor | None = None
        self._metadata_used = 0
        self._entered = False
        self._finished = False
        self._observer_context = None

    def _check_context(self) -> None:
        if threading.get_native_id() != self._thread:
            raise RuntimeError("Native timeline must stay on its execution thread")
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Native timeline requires its declared current stream")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Native timeline supports eager execution, not CUDA graphs"
            )

    def __enter__(self) -> NvtxTimeline:
        if self._entered:
            raise RuntimeError("Nested or reused native timeline is unsupported")
        if self.session.ops or self.session.layers:
            raise ValueError("Native timeline requires an unused ProfileSession")
        self._entered = True
        self._thread = threading.get_native_id()
        self._check_context()
        self._domain = _nvtx_domain()
        try:
            self._device_name = torch.cuda.get_device_name(self.stream.device)
            self._stream_id = self.stream.cuda_stream
            self._metadata_buffer = torch.empty(
                self.max_metadata_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )
            self._observer_context = self.session.observe(self)
            self._observer_context.__enter__()
        except BaseException:
            self._metadata_buffer = None
            self._observer_context = None
            self._domain = None
            raise
        return self

    def snapshot_integer_selection(self, producer, target, inputs, name):
        from tokenspeed_kernel.op_profile import _snapshot_selection

        _snapshot_selection(self, producer, target, inputs, name)

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict[str, tuple[int, ...] | None], name: str
    ) -> None:
        """Queue a validated integer vector before the op window; never wait here."""
        self._check_context()
        if source.device.type == "cpu":
            target[name] = tuple(source.tolist())
            return
        if self._finished or self._metadata_buffer is None:
            raise RuntimeError("Native timeline is not collecting")
        if source.device != self.stream.device:
            if self.eager_step is not None:
                self._unavailable_snapshots.append(
                    (id(target), name, "integer_argument_on_other_device")
                )
            return  # Do not copy unordered metadata from another device.
        start = (self._metadata_used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        if end > self.max_metadata_bytes:
            if self.eager_step is None:
                raise RuntimeError("Native timeline max_metadata_bytes exhausted")
            self._unavailable_snapshots.append(
                (id(target), name, "eager_metadata_byte_capacity")
            )
            return
        host = self._metadata_buffer[start:end].view(source.dtype)
        if self.eager_step is None or start == end:
            host.copy_(source, non_blocking=True)
        else:
            domain = self._domain
            if domain is None:
                raise RuntimeError(
                    "Eager metadata copy requires its active NVTX domain"
                )
            scope_id = _next_scope_id()
            domain.push_range(message=PROFILE_METADATA_COPY_LABEL, payload=scope_id)
            try:
                host.copy_(source, non_blocking=True)
            finally:
                domain.pop_range()
            self._metadata_copy_scopes.append(
                _MetadataCopyScope(
                    f"profiler.metadata_copy/{scope_id}",
                    PROFILE_METADATA_COPY_LABEL,
                    scope_id,
                    end - start,
                )
            )
        source.record_stream(self.stream)
        self._metadata_used = end
        self._snapshots.append(_IntegerSnapshot(target, name, host))

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        """Record one scope without synchronizing or calculating costs."""
        self._check_context()
        domain = self._domain
        if self._finished or domain is None:
            raise RuntimeError("Native timeline is not collecting")
        if len(self._scopes) >= self.max_scopes:
            raise RuntimeError("Native timeline max_scopes exhausted")
        # A native numeric payload joins to the full identity in the sidecar;
        # repeated calls need no extra text on the visible timeline.
        scope_id = _next_scope_id()
        domain.push_range(message=display_name, payload=scope_id)
        error = None
        try:
            self._scopes.append(_RecordedScope(label, display_name, scope_id))
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                if threading.get_native_id() != self._thread:
                    raise RuntimeError(
                        "Native NVTX range must close on its execution thread"
                    )
                domain.pop_range()
            except BaseException as close_error:
                if error is None:
                    raise
                error.add_note(f"Native NVTX range close failed: {close_error}")
        self._check_context()

    def finish(self) -> None:
        """Resolve optional metadata snapshots and save costs exactly once."""
        if self._finished:
            return
        if self.eager_step is not None:
            raise RuntimeError("Serving eager metadata must await the result event")
        if (
            not self._entered
            or ProfileSession.current() is self.session
            or self._domain is None
            or not self.session.observed_by(self)
        ):
            raise RuntimeError(
                "Finish outside iteration windows while capture is active"
            )
        self._check_context()
        if self._snapshots:
            self.stream.synchronize()
        self._write_report()

    def verify_result_stream(self) -> None:
        """Require the existing serving result event to follow the queued copies."""
        if not self._deferred or self._finished:
            raise RuntimeError("Eager timeline did not defer metadata finalization")
        self._check_context()

    def finish_after_results(self) -> None:
        """Resolve pinned data after the result owner's existing synchronization."""
        if not self._deferred or self._finished:
            raise RuntimeError("Eager timeline is not awaiting ready results")
        try:
            self._write_report()
        finally:
            self._snapshots.clear()
            self._metadata_buffer = None
            self._deferred = False

    def _write_report(self) -> None:
        if not self._scopes:
            raise RuntimeError(
                "No op/layer scopes were recorded; native timeline is empty"
            )
        for snapshot in self._snapshots:
            snapshot.target[snapshot.name] = tuple(snapshot.host.tolist())
        self._snapshots.clear()
        report = self.session.report(costs=self.costs)
        hardware = self.hardware
        if hardware.schema_version == 1 and hardware.selection is None:
            hardware = hardware.validate_device({"name": self._device_name})
        report["hardware"] = asdict(hardware)
        report["device_analysis"] = {
            "timing_kind": "pending_nsight",
            "nvtx_payload_type": "int64",
            "process_id": os.getpid(),
            "thread_id": self._thread,
            "device": str(self.stream.device),
            "device_name": self._device_name,
            "stream": self._stream_id,
            "metadata_snapshot_bytes": self._metadata_used,
            "scopes": [asdict(scope) for scope in self._scopes],
        }
        if self.eager_step is not None:
            targets = {id(op.tensor_values): op.trace_label for op in self.session.ops}
            report["device_analysis"]["metadata_copy_scopes"] = [
                asdict(scope) for scope in self._metadata_copy_scopes
            ]
            report["device_analysis"]["unavailable_integer_metadata"] = [
                {"trace_label": targets[key], "name": name, "reason": reason}
                for key, name, reason in self._unavailable_snapshots
            ]
            report["eager_step"] = {
                **self.eager_step,
                "schema": "tokenspeed.profile_eager_step/v1",
            }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        mode = "x" if self.eager_step is not None else "w"
        with self.output.open(mode) as output:
            output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        self._finished = True

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self.eager_step is None:
                self.finish()
            elif exc is None:
                self._check_context()
                self._deferred = True
        except BaseException as error:
            if exc is None:
                raise
            exc.add_note(f"Native timeline finalization failed: {error}")
        finally:
            if self._observer_context is not None:
                self._observer_context.__exit__(exc_type, exc, traceback)
                self._observer_context = None
            if not self._deferred:
                self._snapshots.clear()
                self._metadata_buffer = None
            self._domain = None


# Capture graph identities and collect bounded per-replay integer metadata.
class ProfileWindow:
    """A finite serving window started by the existing profiling request."""

    def __init__(self, *, start_step: int, num_steps: int):
        self.start_step, self.num_steps = start_step, num_steps
        self.active = False
        self.observed = 0
        self.selected = 0
        self._started = False

    def start(self):
        if self._started:
            raise ValueError(
                "A utilization run has one window; choose a new run/output to profile again"
            )
        self._started, self.active = True, True

    def select(self) -> bool:
        if not self.active:
            return False
        self.observed += 1
        if self.start_step <= self.observed < self.start_step + self.num_steps:
            self.selected += 1
            return True
        return False

    def stop(self):
        self.active = False


@dataclass(frozen=True)
class MetadataLease:
    slot: int
    generation: int
    step_id: str


@dataclass
class _MetadataSlot:
    generation: int = 0
    state: str = "free"
    step_id: str | None = None
    event: Any = None


class MetadataSlotPool:
    """Host-only generation ownership; a queued slot is never overwritten."""

    def __init__(self, capacity: int, *, identity_capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Metadata slot capacity must be positive")
        if type(identity_capacity) is not int or identity_capacity < 1:
            raise ValueError("Metadata identity capacity must be positive")
        self.identity_capacity = identity_capacity
        self._slots = [_MetadataSlot() for _ in range(capacity)]
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def reserve(self, step_id: str) -> tuple[MetadataLease | None, str | None]:
        with self._lock:
            if step_id in self._seen:
                return None, "duplicate_step_identity"
            if len(self._seen) >= self.identity_capacity:
                return None, "step_identity_capacity"
            self._seen.add(step_id)
            for index, slot in enumerate(self._slots):
                if slot.state == "free":
                    slot.generation += 1
                    slot.state, slot.step_id, slot.event = "reserved", step_id, None
                    return MetadataLease(index, slot.generation, step_id), None
            return None, "ring_full"

    def _owned(self, lease: MetadataLease) -> _MetadataSlot:
        slot = self._slots[lease.slot]
        if (slot.generation, slot.step_id) != (lease.generation, lease.step_id):
            raise ValueError("Stale or mismatched metadata generation")
        return slot

    def queue(self, lease: MetadataLease, event: Any) -> None:
        with self._lock:
            slot = self._owned(lease)
            if slot.state != "reserved" or event is None:
                raise ValueError("Queue metadata exactly once with its result event")
            slot.state, slot.event = "queued", event

    def ready_after_sync(self, lease: MetadataLease, event: Any) -> None:
        with self._lock:
            slot = self._owned(lease)
            if slot.state != "queued" or slot.event is not event:
                raise ValueError("Metadata needs its exact synchronized result event")
            slot.state = "ready"

    def cancel(self, lease: MetadataLease) -> None:
        """Return a failed reservation after any attempted copy has drained."""
        with self._lock:
            slot = self._owned(lease)
            if slot.state != "reserved":
                raise ValueError("Cannot cancel submitted metadata")
            slot.state, slot.step_id = "free", None

    def release(self, lease: MetadataLease) -> None:
        with self._lock:
            slot = self._owned(lease)
            if slot.state != "ready":
                raise ValueError("Persist ready metadata before releasing its slot")
            slot.state, slot.step_id, slot.event = "free", None, None

    def status(self) -> dict[str, int]:
        with self._lock:
            return {
                state: sum(slot.state == state for slot in self._slots)
                for state in ("free", "reserved", "queued", "ready")
            }


class GraphNodes:
    """Read capture node IDs from the exact CUPTI instance used by Nsight."""

    def __init__(self, *, cuda_runtime_library: str, cupti_library: str):
        runtime, cupti = (
            Path(path).resolve(strict=True)
            for path in (cuda_runtime_library, cupti_library)
        )
        loaded = {
            str(Path(line.split()[-1]).resolve())
            for line in Path("/proc/self/maps").read_text().splitlines()
            if line.split()[-1].startswith("/")
        }
        if str(cupti) not in loaded:
            raise ValueError(
                "Configured CUPTI must already be loaded by the external profiler"
            )
        self.runtime, self.cupti = C.CDLL(str(runtime)), C.CDLL(str(cupti))
        self.capture = self.runtime.cudaStreamGetCaptureInfo_v2
        self.capture.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_int),
            C.POINTER(C.c_ulonglong),
            C.POINTER(C.c_void_p),
            C.c_void_p,
            C.c_void_p,
        ]
        self.nodes = self.runtime.cudaGraphGetNodes
        self.nodes.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_size_t)]
        self.node_id = self.cupti.cuptiGetGraphNodeId
        self.node_id.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        self.graph_id = self.cupti.cuptiGetGraphId
        self.graph_id.argtypes = [C.c_void_p, C.POINTER(C.c_uint32)]
        self.node_type = self.runtime.cudaGraphNodeGetType
        self.node_type.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        self._cached: dict[tuple[int, int], int] = {}
        self.node_types: dict[int, dict] = {}

    @staticmethod
    def _check(code, name):
        if code:
            raise RuntimeError(f"{name} returned {code}")

    def snapshot(self) -> tuple[int, set[int]]:
        status, sequence, graph = C.c_int(), C.c_ulonglong(), C.c_void_p()
        self._check(
            self.capture(
                torch.cuda.current_stream().cuda_stream,
                C.byref(status),
                C.byref(sequence),
                C.byref(graph),
                None,
                None,
            ),
            "cudaStreamGetCaptureInfo_v2",
        )
        if status.value != 1 or not graph.value:
            raise RuntimeError("Graph scope observation requires active capture")
        identity = C.c_uint32()
        self._check(self.graph_id(graph, C.byref(identity)), "cuptiGetGraphId")
        count = C.c_size_t()
        self._check(self.nodes(graph, None, C.byref(count)), "cudaGraphGetNodes(count)")
        if not count.value:
            return identity.value, set()
        handles = (C.c_void_p * count.value)()
        self._check(self.nodes(graph, handles, C.byref(count)), "cudaGraphGetNodes")
        result = set()
        for handle in handles[: count.value]:
            key = identity.value, handle
            if key not in self._cached:
                node = C.c_uint64()
                self._check(self.node_id(handle, C.byref(node)), "cuptiGetGraphNodeId")
                self._cached[key] = node.value
                kind = C.c_int()
                code = self.node_type(handle, C.byref(kind))
                self.node_types[node.value] = dict(
                    graph_node_id=node.value,
                    graph_id=identity.value,
                    cuda_graph_node_type=kind.value if code == 0 else None,
                    unavailable_reason=(
                        None if code == 0 else f"cudaGraphNodeGetType returned {code}"
                    ),
                )
            result.add(self._cached[key])
        return identity.value, result


@dataclass(frozen=True)
class IntegerSnapshot:
    trace_label: str
    name: str
    offset: int
    count: int
    dtype: str


class GraphCapture:
    """Capture once; metadata copies have distinct observer node identities."""

    def __init__(
        self,
        *,
        session: ProfileSession,
        costs: CostRegistry,
        hardware: HardwareProfile,
        capture_id: str,
        graph_key: tuple,
        nodes: GraphNodes,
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
        self._thread = threading.get_native_id()
        self._contexts = ExitStack()

    def __enter__(self):
        with ExitStack() as contexts:
            for module, layer_id, name in self.modules:
                contexts.enter_context(
                    self.session.watch_module(module, layer_id=layer_id, name=name)
                )
            contexts.enter_context(self.session.observe(self))
            contexts.enter_context(
                self.session.iteration(iter_id=0, metadata=self.metadata)
            )
            self._contexts = contexts.pop_all()
        return self

    def __exit__(self, kind, error, traceback):
        self._contexts.__exit__(kind, error, traceback)
        if error is None:
            targets = {
                str(id(op.tensor_values)): op.trace_label for op in self.session.ops
            }
            self.snapshots = [
                replace(item, trace_label=targets[item.trace_label])
                for item in self.snapshots
            ]
            for item in self.unavailable:
                item["trace_label"] = targets[item["trace_label"]]
            for scope in self.scopes:
                scope["graph_node_ids"] = sorted(
                    set(scope["graph_node_ids"]) - self.observer_nodes
                )
            report = self.session.report(costs=self.costs)
            report.update(
                execution_mode="cuda_graph_capture",
                capture_id=self.capture_id,
                graph_key=self.graph_key,
                session_id=self.session.run_id,
                run_id=self.metadata["run_id"],
                process_id=os.getpid(),
                thread_id=self._thread,
                hardware=asdict(self.hardware),
                graph_scopes=self.scopes,
                graph_node_types=[
                    self.nodes.node_types[node]
                    for node in sorted(
                        self.observer_nodes.union(
                            *(set(scope["graph_node_ids"]) for scope in self.scopes)
                        )
                    )
                ],
                graph_node_type_api="cudaGraphNodeGetType",
                observer_graph_node_ids=sorted(self.observer_nodes),
                integer_snapshots=[asdict(item) for item in self.snapshots],
                integer_metadata_bytes=self.used,
                unavailable_integer_metadata=self.unavailable,
                static_metadata=self.metadata,
            )
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("x") as stream:
                json.dump(report, stream, allow_nan=False)
                stream.write("\n")

    def snapshot_integer_selection(self, producer, target, inputs, name):
        from tokenspeed_kernel.op_profile import _snapshot_selection

        before = self.nodes.snapshot()
        _snapshot_selection(self, producer, target, inputs, name)
        graph, after = self.nodes.snapshot()
        if graph != before[0] or not before[1] <= after:
            raise RuntimeError("Metadata selection changed capture graph identity")
        self.observer_nodes.update(after - before[1])

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        target[name] = None
        start = (self.used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        if source.device.type != "cuda":
            reason = "cpu_integer_argument_not_dynamic_capture_bound"
        elif source.device.index != torch.cuda.current_device():
            reason = "integer_argument_on_other_device"
        elif end > self.max_metadata_bytes:
            reason = "capture_metadata_byte_capacity"
        else:
            reason = None
        if reason:
            self.unavailable.append(
                dict(trace_label=str(id(target)), name=name, reason=reason)
            )
            return
        before = self.nodes.snapshot()
        self.storage[start:end].view(source.dtype).copy_(source, non_blocking=True)
        graph, after = self.nodes.snapshot()
        if graph != before[0] or not before[1] <= after:
            raise RuntimeError("Metadata copy changed capture graph identity")
        self.observer_nodes.update(after - before[1])
        # target identity is resolved to its real OpRecord after collection.
        self.snapshots.append(
            IntegerSnapshot(
                str(id(target)), name, start, source.numel(), str(source.dtype)
            )
        )
        self.used = end

    @contextmanager
    def record_func(self, label: str, *, display_name: str):
        if threading.get_native_id() != self._thread:
            raise RuntimeError("Graph capture must remain on its execution thread")
        if len(self.scopes) >= self.max_scopes:
            raise RuntimeError("Graph profile max_scopes exhausted")
        parent = self._stack[-1] if self._stack else None
        scope = dict(
            scope_id=len(self.scopes),
            parent_scope_id=parent,
            trace_label=label,
            display_name=display_name,
        )
        before = self.nodes.snapshot()
        self.scopes.append(scope)
        self._stack.append(scope["scope_id"])
        try:
            yield
            graph, after = self.nodes.snapshot()
            if graph != before[0] or not before[1] <= after:
                raise RuntimeError(
                    "Capture graph identity changed or nodes were removed"
                )
            scope.update(graph_id=graph, graph_node_ids=sorted(after - before[1]))
        except BaseException:
            del self.scopes[scope["scope_id"] :]
            raise
        finally:
            self._stack.pop()


class ProfileStep:
    """Exact optional result identity; device readiness does not prove commit."""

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
        self.owner, self.run_id, self.rank = owner, run_id, rank
        self.serving_step = serving_step
        self.step_id = f"{run_id}:r{rank}:s{serving_step}"
        self.request_ids, self.pool_indices = request_ids, pool_indices
        self.forward_id: int | None = None
        self.capture: GraphCapture | None = None
        self.lease: MetadataLease | None = None
        self.eager_timeline: NvtxTimeline | None = None
        self.unavailable_reason: str | None = None
        self._event: Any = None
        self._ready = False
        self.device_ready_sequence: int | None = None
        self.replay_thread_id: int | None = None
        self.replay_stream: int | None = None
        self.geometry: dict = {}
        self.owner.selected_steps += 1

    @property
    def nvtx_label(self) -> str:
        return f"tokenspeed.profile.replay | {self.step_id}"

    def bind_forward_id(self, forward_id: int) -> None:
        if type(forward_id) is not int or forward_id < 0:
            raise ValueError("ForwardId must be a nonnegative integer")
        if self.forward_id is not None and self.forward_id != forward_id:
            raise ValueError("One profile result cannot bind two ForwardIds")
        if self.forward_id == forward_id:
            return
        self.forward_id = forward_id
        if self._ready:
            try:
                self.owner.emit({**self.identity(), "event": "forward_identity_bound"})
            except Exception as error:
                self.owner._writer_error = (
                    f"Forward identity index unavailable: {error}"
                )

    def identity(self) -> dict:
        return dict(
            run_id=self.run_id,
            rank=self.rank,
            step_id=self.step_id,
            serving_step=self.serving_step,
            forward_id=self.forward_id,
            request_ids=self.request_ids,
            request_pool_indices=self.pool_indices,
        )

    def unavailable(self, reason: str) -> None:
        self.unavailable_reason = reason

    def bind_eager_timeline(self, timeline: NvtxTimeline) -> None:
        if self.eager_timeline is not None or self.replay_thread_id is not None:
            raise ValueError("A serving step must have one native execution path")
        self.eager_timeline = timeline

    def bind_result_event(self, event: Any) -> None:
        if self._event is not None:
            raise ValueError("Bind the result-copy event exactly once")
        self._event = event
        if self.eager_timeline is not None:
            self.eager_timeline.verify_result_stream()
        elif self.capture is None and self.unavailable_reason is None:
            self.unavailable("no_graph_metadata_for_step")
        if self.lease is not None:
            self.owner.slots.queue(self.lease, event)

    def device_results_ready(self, event: Any) -> None:
        """Called only after the result owner's existing exact-once sync gate."""
        if self._ready or self._event is not event or event is None:
            raise ValueError(
                "Profile metadata requires its exact result synchronization"
            )
        self._ready = True
        if self.lease is not None:
            self.owner.slots.ready_after_sync(self.lease, event)
        self.owner.persist_ready(self)

    def ready_record(self) -> dict:
        return {
            **self.identity(),
            "event": "device_results_ready",
            "device_ready_sequence": self.device_ready_sequence,
            "process_id": os.getpid(),
            "replay_thread_id": self.replay_thread_id,
            "replay_stream": self.replay_stream,
            "replay_nvtx_label": self.nvtx_label,
            "capture_id": self.capture.capture_id if self.capture is not None else None,
            "capture_file": (
                str(self.capture.output) if self.capture is not None else None
            ),
            "metadata_lease": asdict(self.lease) if self.lease is not None else None,
            "unavailable_reason": self.unavailable_reason,
            "geometry": self.geometry,
            "completion_identity_state": "completion_identity_unavailable",
        }


class GraphReplayCollector:
    """One rank's bounded pinned slots, paired to exact async results.

    Graph rows are flushed before reusing their slots. Eager sidecars retain
    independently bounded reservations until the profiling window stops.
    """

    def __init__(
        self,
        *,
        output: Path,
        metadata_slots: int,
        max_metadata_bytes: int,
        max_steps: int,
        profile_config_sha256: str | None = None,
    ):
        self.output = output
        self._profile_config_sha256 = profile_config_sha256
        self.slots = MetadataSlotPool(metadata_slots, identity_capacity=max_steps)
        self.host_buffers = [
            torch.empty(max_metadata_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(metadata_slots)
        ]
        self._write_lock = threading.Lock()
        self.selected_steps = 0
        self.device_ready_steps = 0
        self.persisted_payloads = 0
        self.persisted_eager = 0
        self.dropped_metadata = 0
        if output.exists():
            raise ValueError("Profile replay output already exists; choose a new run")
        output.parent.mkdir(parents=True, exist_ok=True)
        self._ready_queue = queue.Queue(maxsize=metadata_slots)
        self._eager_capacity = metadata_slots
        self._eager_lock = threading.Lock()
        self._eager_pending: dict[str, tuple[ProfileStep, dict] | None] = {}
        self._writer_error: str | None = None
        self._closed = False
        self._index_stream = output.open("x", encoding="utf-8")
        self._writer = threading.Thread(
            target=self._drain, name="profile-metadata-writer", daemon=True
        )
        self._writer.start()

    @contextmanager
    def reserve_eager_metadata(self, step: ProfileStep):
        """Reserve a bounded serving eager capture before allocating its buffer."""
        with self._eager_lock:
            if self._closed or step.step_id in self._eager_pending:
                raise ValueError("Eager metadata reservation is closed or duplicated")
            reserved = len(self._eager_pending) < self._eager_capacity
            if reserved:
                self._eager_pending[step.step_id] = None
        if not reserved:
            step.unavailable("metadata_dropped:eager_postwindow_capacity")
        try:
            yield reserved
        finally:
            if reserved and step.eager_timeline is None:
                with self._eager_lock:
                    self._eager_pending.pop(step.step_id, None)

    def persist_ready(self, step: ProfileStep) -> None:
        self.device_ready_steps += 1
        step.device_ready_sequence = self.device_ready_steps
        if step.eager_timeline is not None:
            with self._eager_lock:
                if (
                    step.step_id not in self._eager_pending
                    or self._eager_pending[step.step_id] is not None
                ):
                    raise ValueError(
                        "Ready eager metadata requires its one reservation"
                    )
                self._eager_pending[step.step_id] = (step, step.ready_record())
            return
        if step.lease is None:
            try:
                self.emit(step.ready_record())
            except Exception as error:
                self._writer_error = f"Ready identity index unavailable: {error}"
            return
        # Exactly one queue entry per owned slot; no CUDA calls or value reads.
        try:
            self._ready_queue.put_nowait(step)
        except queue.Full:
            step.unavailable("metadata_dropped:persistence_queue_full")
            try:
                self.emit(step.ready_record())
            except Exception as error:
                self._writer_error = f"Dropped identity index unavailable: {error}"
            if step.lease is not None:
                self.slots.release(step.lease)

    def _drain(self) -> None:
        while True:
            step = self._ready_queue.get()
            try:
                if step is None:
                    return
                row = step.ready_record()
                if step.unavailable_reason is None and step.capture is not None:
                    host = self.host_buffers[step.lease.slot]
                    if host.device.type != "cpu":
                        raise RuntimeError(
                            "Metadata writer accepts ready host memory only"
                        )
                    payload = C.string_at(host.data_ptr(), step.capture.used)
                    path = self.output.with_name(
                        f"rank-{step.rank}.step-{step.serving_step}.metadata.bin"
                    )
                    with path.open("xb") as stream:
                        stream.write(payload)
                    row["binary_payload"] = dict(
                        path=str(path),
                        bytes=len(payload),
                        sha256=hashlib.sha256(payload).hexdigest(),
                    )
                self.emit(row)
                if "binary_payload" in row:
                    self.persisted_payloads += 1
                if step.lease is not None:
                    self.slots.release(step.lease)
            except BaseException as error:
                # Keep its slot owned: failed persistence cannot expose old bytes
                # to a new generation. Future captures explicitly drop on capacity.
                self._writer_error = f"{type(error).__name__}: {error}"
                if step is not None:
                    step.unavailable(
                        f"metadata_persistence_failed:{self._writer_error}"
                    )
                    try:
                        self.emit(step.ready_record())
                    except BaseException as emit_error:
                        # Failure reporting may fail for the same filesystem.
                        # Retain the owned slot/error, but always acknowledge
                        # this CPU queue item so stop/flush cannot deadlock.
                        self._writer_error += f"; failure index unavailable: {type(emit_error).__name__}: {emit_error}"
            finally:
                self._ready_queue.task_done()

    def _flush_eager_ready(self) -> None:
        with self._eager_lock:
            pending = [
                record for record in self._eager_pending.values() if record is not None
            ]
            for step, row in sorted(
                pending, key=lambda record: record[1]["device_ready_sequence"]
            ):
                timeline = step.eager_timeline
                try:
                    timeline.finish_after_results()
                    with timeline.output.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        size = os.fstat(stream.fileno()).st_size
                    self.emit(
                        {
                            **row,
                            "execution_mode": "eager",
                            "eager_sidecar": dict(
                                path=str(timeline.output.resolve()),
                                bytes=size,
                                sha256=digest,
                            ),
                        }
                    )
                    self.persisted_eager += 1
                except Exception as error:
                    self._writer_error = f"{type(error).__name__}: {error}"
                    step.unavailable(
                        f"metadata_persistence_failed:{self._writer_error}"
                    )
                    try:
                        self.emit(
                            {**row, "unavailable_reason": step.unavailable_reason}
                        )
                    except Exception as emit_error:
                        self._writer_error += f"; failure index unavailable: {type(emit_error).__name__}: {emit_error}"
                finally:
                    step.eager_timeline = None
                    del self._eager_pending[step.step_id]

    def flush_ready(self) -> dict:
        """Drain only CPU-ready work; never query or wait for a CUDA event."""
        self._ready_queue.join()
        self._flush_eager_ready()
        return dict(
            selected_steps=self.selected_steps,
            device_results_ready=self.device_ready_steps,
            persisted_payloads=self.persisted_payloads,
            persisted_eager=self.persisted_eager,
            profile_config_sha256=self._profile_config_sha256,
            dropped_metadata=self.dropped_metadata,
            unresolved_result_metadata=self.selected_steps - self.device_ready_steps,
            writer_flushed=True,
            writer_error=self._writer_error,
            slot_states=self.slots.status(),
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ready_queue.join()
            self._ready_queue.put(None)
            self._writer.join()
            self._flush_eager_ready()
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

    @contextmanager
    def replay(
        self, step: ProfileStep, capture: GraphCapture | None, *, geometry: dict
    ):
        if step.eager_timeline is not None:
            raise ValueError("A serving step must have one native execution path")
        if step.capture is not None or step.lease is not None:
            step.unavailable("multiple_graph_launches_for_step")
        else:
            step.capture, step.geometry = capture, geometry
            if capture is None:
                step.unavailable("same_run_graph_capture_unavailable")
            elif (
                geometry.get("batch_size") != 1
                or geometry.get("padded_batch_size") != 1
            ):
                step.unavailable("padding_or_batch_geometry_unsupported")
            elif geometry.get("query_shard"):
                step.unavailable("query_shard_unsupported")
        step.replay_thread_id = threading.get_native_id()
        stream = torch.cuda.current_stream()
        step.replay_stream = stream.cuda_stream
        lease = None
        try:
            with torch.cuda.nvtx.range(step.nvtx_label):
                yield
                if step.unavailable_reason is not None:
                    return
                # The graph owns its device buffer. Host storage is only needed
                # when the launch succeeded and the D2H copy is about to start.
                lease, reason = self.slots.reserve(step.step_id)
                if reason:
                    step.unavailable(f"metadata_dropped:{reason}")
                    return
                step.lease = lease
                capture.storage.record_stream(stream)
                self.host_buffers[lease.slot][: capture.used].copy_(
                    capture.storage[: capture.used], non_blocking=True
                )
        except BaseException as error:
            step.unavailable("replay_failed")
            if lease is not None:
                # Never return a pinned buffer while a failed copy may be in flight.
                try:
                    stream.synchronize()
                except RuntimeError as sync_error:
                    error.add_note(f"Failed to drain metadata copy: {sync_error}")
                else:
                    self.slots.cancel(lease)
                    step.lease = None
            raise
