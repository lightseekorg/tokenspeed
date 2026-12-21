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
from typing import TYPE_CHECKING, Any
from collections.abc import Iterator

import torch
from tokenspeed_kernel.op_profile import (
    PROFILE_METADATA_COPY_LABEL,
    CostRegistry,
    ProfileSession,
    _IntegerSnapshot,
)
from tokenspeed_kernel.profile_utilization import HardwareProfile

if TYPE_CHECKING:
    from nvtx import Domain

_scope_ids = count(1)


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
            "TokenSpeed NVTX domain is inactive; run under Nsight Systems 2026.5+ with --trace=cuda,nvtx and without NVTX_DISABLE"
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


class NvtxTimeline:
    """Record native NVTX identities and costs without measuring GPU time."""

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
        serving: bool = False,
    ) -> None:
        if session.backend != "nvtx":
            raise ValueError("Native timeline requires backend='nvtx'")
        if max_scopes < 1:
            raise ValueError("max_scopes must be positive")
        if type(max_metadata_bytes) is not int or max_metadata_bytes < 1:
            raise ValueError("max_metadata_bytes must be a positive integer")
        self.session, self.costs = session, costs
        self.hardware = (
            hardware
            if hardware.schema_version != 2
            or hardware.matches_validated_cuda_device(stream.device)
            else hardware.validate_cuda_device(stream.device)
        )
        self.stream, self.max_scopes, self.output = stream, max_scopes, output
        self.max_metadata_bytes, self.eager_step = max_metadata_bytes, eager_step
        self.serving = serving or eager_step is not None
        self._device_name: str | None = None
        self._stream_id = self._thread = self._domain = self._metadata_buffer = (
            self._observer_context
        ) = None
        self._deferred = self._entered = self._finished = False
        self._scopes: list[_RecordedScope] = []
        self._metadata_copy_scopes: list[_MetadataCopyScope] = []
        self._snapshots: list[_IntegerSnapshot] = []
        self._unavailable_snapshots: list[tuple[int, str, str]] = []
        self._metadata_used = 0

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
        self._entered, self._thread = True, threading.get_native_id()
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
            self._metadata_buffer = self._observer_context = self._domain = None
            raise
        return self

    def snapshot_integer_selection(self, producer, target, inputs, name):
        from tokenspeed_kernel.op_profile import _snapshot_selection

        _snapshot_selection(self, producer, target, inputs, name)

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict[str, tuple[int, ...] | None], name: str
    ) -> None:
        self._check_context()
        if source.device.type == "cpu":
            target[name] = tuple(source.tolist())
            return
        if self._finished or self._metadata_buffer is None:
            raise RuntimeError("Native timeline is not collecting")
        if source.device != self.stream.device:
            if self.serving:
                self._unavailable_snapshots.append(
                    (id(target), name, "integer_argument_on_other_device")
                )
            return
        start = (self._metadata_used + 7) // 8 * 8
        end = start + source.numel() * source.element_size()
        if end > self.max_metadata_bytes:
            if not self.serving:
                raise RuntimeError("Native timeline max_metadata_bytes exhausted")
            self._unavailable_snapshots.append(
                (id(target), name, "eager_metadata_byte_capacity")
            )
            return
        host = self._metadata_buffer[start:end].view(source.dtype)
        if start == end:
            host.copy_(source, non_blocking=True)
        else:
            if self._domain is None:
                raise RuntimeError(
                    "Eager metadata copy requires its active NVTX domain"
                )
            sid = _next_scope_id()
            self._domain.push_range(message=PROFILE_METADATA_COPY_LABEL, payload=sid)
            try:
                host.copy_(source, non_blocking=True)
            finally:
                self._domain.pop_range()
            self._metadata_copy_scopes.append(
                _MetadataCopyScope(
                    f"profiler.metadata_copy/{sid}",
                    PROFILE_METADATA_COPY_LABEL,
                    sid,
                    end - start,
                )
            )
        source.record_stream(self.stream)
        self._metadata_used = end
        self._snapshots.append(_IntegerSnapshot(target, name, host))

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        self._check_context()
        domain = self._domain
        if self._finished or domain is None:
            raise RuntimeError("Native timeline is not collecting")
        if len(self._scopes) >= self.max_scopes:
            raise RuntimeError("Native timeline max_scopes exhausted")
        sid = _next_scope_id()
        domain.push_range(message=display_name, payload=sid)
        error = None
        try:
            self._scopes.append(_RecordedScope(label, display_name, sid))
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
        if not self._deferred or self._finished:
            raise RuntimeError("Eager timeline did not defer metadata finalization")
        self._check_context()

    def finish_after_results(self) -> None:
        if not self._deferred or self._finished:
            raise RuntimeError("Eager timeline is not awaiting ready results")
        try:
            self._write_report()
        finally:
            self._snapshots.clear()
            self._metadata_buffer, self._deferred = None, False

    def _write_report(self) -> None:
        if not self._scopes:
            raise RuntimeError(
                "No op/layer scopes were recorded; native timeline is empty"
            )
        for snap in self._snapshots:
            snap.resolve()
        self._snapshots.clear()
        report = self.session.report(costs=self.costs)
        hw = (
            self.hardware.validate_device({"name": self._device_name})
            if self.hardware.schema_version == 1 and self.hardware.selection is None
            else self.hardware
        )
        report["hardware"] = asdict(hw)
        report["device_analysis"] = {
            "timing_kind": "pending_nsight",
            "nvtx_payload_type": "int64",
            "process_id": os.getpid(),
            "thread_id": self._thread,
            "device": str(self.stream.device),
            "device_name": self._device_name,
            "stream": self._stream_id,
            "metadata_snapshot_bytes": self._metadata_used,
            "scopes": [asdict(s) for s in self._scopes],
            "metadata_copy_scopes": [asdict(s) for s in self._metadata_copy_scopes],
        }
        if self.serving or self._unavailable_snapshots:
            targets = {id(op.tensor_values): op.trace_label for op in self.session.ops}
            report["device_analysis"]["unavailable_integer_metadata"] = [
                {"trace_label": targets[k], "name": n, "reason": r}
                for k, n, r in self._unavailable_snapshots
                if k in targets
            ]
        if self.eager_step is not None:
            report["eager_step"] = {
                **self.eager_step,
                "schema": "tokenspeed.profile_eager_step/v1",
            }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        mode = "x" if (self.serving or self.eager_step is not None) else "w"
        with self.output.open(mode) as out:
            out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        self._finished = True

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self.eager_step is None:
                if exc is None:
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


class ProfileWindow:
    def __init__(self, *, start_step: int, num_steps: int):
        self.start_step, self.num_steps = start_step, num_steps
        self.active = self._started = False
        self.observed = self.selected = 0

    def start(self):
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
            for idx, slot in enumerate(self._slots):
                if slot.state == "free":
                    slot.generation += 1
                    slot.state, slot.step_id, slot.event = "reserved", step_id, None
                    return MetadataLease(idx, slot.generation, step_id), None
            return None, "ring_full"

    def _transition(
        self,
        lease: MetadataLease,
        expected: str,
        new: str,
        msg: str,
        *,
        event=None,
        match_event=None,
        clear=False,
    ):
        with self._lock:
            slot = self._slots[lease.slot]
            if (slot.generation, slot.step_id) != (lease.generation, lease.step_id):
                raise ValueError("Stale or mismatched metadata generation")
            if slot.state != expected or (
                match_event is not None and slot.event is not match_event
            ):
                raise ValueError(msg)
            slot.state = new
            if event is not None:
                slot.event = event
            if clear:
                slot.step_id, slot.event = None, None

    def queue(self, lease: MetadataLease, event: Any) -> None:
        if event is None:
            raise ValueError("Queue metadata exactly once with its result event")
        self._transition(
            lease,
            "reserved",
            "queued",
            "Queue metadata exactly once with its result event",
            event=event,
        )

    def ready_after_sync(self, lease: MetadataLease, event: Any) -> None:
        self._transition(
            lease,
            "queued",
            "ready",
            "Metadata needs its exact synchronized result event",
            match_event=event,
        )

    def cancel(self, lease: MetadataLease) -> None:
        self._transition(
            lease, "reserved", "free", "Cannot cancel submitted metadata", clear=True
        )

    def release(self, lease: MetadataLease) -> None:
        self._transition(
            lease,
            "ready",
            "free",
            "Persist ready metadata before releasing its slot",
            clear=True,
        )

    def status(self) -> dict[str, int]:
        with self._lock:
            return {
                s: sum(slot.state == s for slot in self._slots)
                for s in ("free", "reserved", "queued", "ready")
            }


class GraphNodes:
    """Read capture node IDs from the exact CUPTI instance used by Nsight."""

    def __init__(self, *, cuda_runtime_library: str, cupti_library: str):
        runtime, cupti = (
            Path(p).resolve(strict=True) for p in (cuda_runtime_library, cupti_library)
        )
        loaded = {
            str(Path(ln.split()[-1]).resolve())
            for ln in Path("/proc/self/maps").read_text().splitlines()
            if ln.split()[-1].startswith("/")
        }
        if str(cupti) not in loaded:
            raise ValueError(
                "Configured CUPTI must already be loaded by the external profiler"
            )
        self.runtime, self.cupti = C.CDLL(str(runtime)), C.CDLL(str(cupti))
        for attr, lib, sym, argtypes in (
            (
                "capture",
                self.runtime,
                "cudaStreamGetCaptureInfo_v2",
                [
                    C.c_void_p,
                    C.POINTER(C.c_int),
                    C.POINTER(C.c_ulonglong),
                    C.POINTER(C.c_void_p),
                    C.c_void_p,
                    C.c_void_p,
                ],
            ),
            (
                "nodes",
                self.runtime,
                "cudaGraphGetNodes",
                [C.c_void_p, C.c_void_p, C.POINTER(C.c_size_t)],
            ),
            (
                "node_id",
                self.cupti,
                "cuptiGetGraphNodeId",
                [C.c_void_p, C.POINTER(C.c_uint64)],
            ),
            (
                "graph_id",
                self.cupti,
                "cuptiGetGraphId",
                [C.c_void_p, C.POINTER(C.c_uint32)],
            ),
            (
                "node_type",
                self.runtime,
                "cudaGraphNodeGetType",
                [C.c_void_p, C.POINTER(C.c_int)],
            ),
        ):
            fn = getattr(lib, sym)
            fn.argtypes = argtypes
            setattr(self, attr, fn)
        self._cached: dict[tuple[int, int], int] = {}
        self.node_types: dict[int, dict] = {}

    @staticmethod
    def _check(code, name):
        if code:
            raise RuntimeError(f"{name} returned {code}")

    def snapshot(self) -> tuple[int, set[int]]:
        status, seq, graph = C.c_int(), C.c_ulonglong(), C.c_void_p()
        self._check(
            self.capture(
                torch.cuda.current_stream().cuda_stream,
                C.byref(status),
                C.byref(seq),
                C.byref(graph),
                None,
                None,
            ),
            "cudaStreamGetCaptureInfo_v2",
        )
        if status.value != 1 or not graph.value:
            raise RuntimeError("Graph scope observation requires active capture")
        ident, cnt = C.c_uint32(), C.c_size_t()
        self._check(self.graph_id(graph, C.byref(ident)), "cuptiGetGraphId")
        self._check(self.nodes(graph, None, C.byref(cnt)), "cudaGraphGetNodes(count)")
        if not cnt.value:
            return ident.value, set()
        handles = (C.c_void_p * cnt.value)()
        self._check(self.nodes(graph, handles, C.byref(cnt)), "cudaGraphGetNodes")
        result = set()
        for h in handles[: cnt.value]:
            key = (ident.value, h)
            if key not in self._cached:
                node, kind = C.c_uint64(), C.c_int()
                self._check(self.node_id(h, C.byref(node)), "cuptiGetGraphNodeId")
                self._cached[key] = node.value
                code = self.node_type(h, C.byref(kind))
                self.node_types[node.value] = {
                    "graph_node_id": node.value,
                    "graph_id": ident.value,
                    "cuda_graph_node_type": kind.value if code == 0 else None,
                    "unavailable_reason": (
                        None if code == 0 else f"cudaGraphNodeGetType returned {code}"
                    ),
                }
            result.add(self._cached[key])
        return ident.value, result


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

    def _diff(self, before: tuple[int, set[int]], error: str) -> tuple[int, set[int]]:
        graph, after = self.nodes.snapshot()
        if graph != before[0] or not before[1] <= after:
            raise RuntimeError(error)
        return graph, after - before[1]

    def __enter__(self):
        with ExitStack() as ctxs:
            for mod, lid, name in self.modules:
                ctxs.enter_context(
                    self.session.watch_module(mod, layer_id=lid, name=name)
                )
            ctxs.enter_context(self.session.observe(self))
            ctxs.enter_context(
                self.session.iteration(iter_id=0, metadata=self.metadata)
            )
            self._contexts = ctxs.pop_all()
        return self

    def __exit__(self, kind, error, traceback):
        self._contexts.__exit__(kind, error, traceback)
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

    def snapshot_integer_selection(self, producer, target, inputs, name):
        from tokenspeed_kernel.op_profile import _snapshot_selection

        before = self.nodes.snapshot()
        _snapshot_selection(self, producer, target, inputs, name)
        self.observer_nodes.update(
            self._diff(before, "Metadata selection changed capture graph identity")[1]
        )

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
        before = self.nodes.snapshot()
        self.storage[start:end].view(source.dtype).copy_(source, non_blocking=True)
        self.observer_nodes.update(
            self._diff(before, "Metadata copy changed capture graph identity")[1]
        )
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
        self.forward_id = self.capture = self.lease = self.eager_timeline = (
            self.shared_eager_backend
        ) = self.unavailable_reason = None
        self._event = self.device_ready_sequence = self.replay_thread_id = (
            self.replay_stream
        ) = None
        self._ready, self.geometry = False, {}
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
        return {
            "run_id": self.run_id,
            "rank": self.rank,
            "step_id": self.step_id,
            "serving_step": self.serving_step,
            "forward_id": self.forward_id,
            "request_ids": self.request_ids,
            "request_pool_indices": self.pool_indices,
        }

    def unavailable(self, reason: str) -> None:
        self.unavailable_reason = reason

    def bind_eager_timeline(self, timeline: NvtxTimeline) -> None:
        if (
            self.eager_timeline is not None
            or self.shared_eager_backend is not None
            or self.replay_thread_id is not None
        ):
            raise ValueError("A serving step must have one native execution path")
        self.eager_timeline = timeline

    def bind_shared_eager(self, backend: str) -> None:
        if (
            self.eager_timeline is not None
            or self.replay_thread_id is not None
            or self.capture is not None
        ):
            raise ValueError("A serving step must have one native execution path")
        self.shared_eager_backend = backend

    def bind_result_event(self, event: Any) -> None:
        if self._event is not None:
            raise ValueError("Bind the result-copy event exactly once")
        self._event = event
        if self.eager_timeline is not None:
            self.eager_timeline.verify_result_stream()
        elif self.shared_eager_backend is not None:
            pass
        elif self.capture is None and self.unavailable_reason is None:
            self.unavailable("no_graph_metadata_for_step")
        if self.lease is not None:
            self.owner.slots.queue(self.lease, event)

    def device_results_ready(self, event: Any) -> None:
        if self._ready or self._event is not event or event is None:
            raise ValueError(
                "Profile metadata requires its exact result synchronization"
            )
        self._ready = True
        if self.lease is not None:
            self.owner.slots.ready_after_sync(self.lease, event)
        self.owner.persist_ready(self)

    def ready_record(self) -> dict:
        record = {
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
        if self.shared_eager_backend is not None:
            record["execution_mode"] = "shared_eager"
            record["shared_eager_backend"] = self.shared_eager_backend
        return record


class GraphReplayCollector:
    """One rank's bounded pinned slots, paired to exact async results."""

    def __init__(
        self,
        *,
        output: Path,
        metadata_slots: int,
        max_metadata_bytes: int,
        max_steps: int,
        profile_config_sha256: str | None = None,
    ):
        if output.exists():
            raise ValueError("Profile replay output already exists; choose a new run")
        self.output, self._profile_config_sha256 = output, profile_config_sha256
        self.slots = MetadataSlotPool(metadata_slots, identity_capacity=max_steps)
        self.host_buffers = [
            torch.empty(max_metadata_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(metadata_slots)
        ]
        self._write_lock, self._eager_lock = threading.Lock(), threading.Lock()
        self.selected_steps = self.device_ready_steps = self.persisted_payloads = (
            self.persisted_eager
        ) = self.shared_eager_steps = self.dropped_metadata = 0
        self._ready_queue: queue.Queue = queue.Queue(maxsize=metadata_slots)
        self._eager_capacity, self._eager_pending = metadata_slots, {}
        self._writer_error, self._closed = None, False
        output.parent.mkdir(parents=True, exist_ok=True)
        self._index_stream = output.open("x", encoding="utf-8")
        self._writer = threading.Thread(
            target=self._drain, name="profile-metadata-writer", daemon=True
        )
        self._writer.start()

    @contextmanager
    def reserve_eager_metadata(self, step: ProfileStep):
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

    def _record_persistence_failure(
        self, step: ProfileStep | None, error: BaseException, row: dict | None = None
    ) -> None:
        self._writer_error = f"{type(error).__name__}: {error}"
        if step is None:
            return
        step.unavailable(f"metadata_persistence_failed:{self._writer_error}")
        try:
            self.emit(
                step.ready_record()
                if row is None
                else {**row, "unavailable_reason": step.unavailable_reason}
            )
        except BaseException as emit_error:
            self._writer_error += f"; failure index unavailable: {type(emit_error).__name__}: {emit_error}"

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
            return
        try:
            self._ready_queue.put_nowait(step)
        except queue.Full:
            step.unavailable("metadata_dropped:persistence_queue_full")
            try:
                self.emit(step.ready_record())
            except Exception as error:
                self._writer_error = f"Dropped identity index unavailable: {error}"
            self.slots.release(step.lease)

    def _process_ready_step(self, step: ProfileStep) -> None:
        row = step.ready_record()
        if step.unavailable_reason is None and step.capture is not None:
            host = self.host_buffers[step.lease.slot]
            if host.device.type != "cpu":
                raise RuntimeError("Metadata writer accepts ready host memory only")
            payload = C.string_at(host.data_ptr(), step.capture.used)
            path = self.output.with_name(
                f"rank-{step.rank}.step-{step.serving_step}.metadata.bin"
            )
            with path.open("xb") as stream:
                stream.write(payload)
            row["binary_payload"] = {
                "path": str(path),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        self.emit(row)
        if "binary_payload" in row:
            self.persisted_payloads += 1
        if step.lease is not None:
            self.slots.release(step.lease)

    def _drain(self) -> None:
        while True:
            step = self._ready_queue.get()
            try:
                if step is None:
                    return
                self._process_ready_step(step)
            except BaseException as error:
                self._record_persistence_failure(step, error)
            finally:
                step = None
                self._ready_queue.task_done()

    def _flush_eager_ready(self) -> None:
        with self._eager_lock:
            pending = [r for r in self._eager_pending.values() if r is not None]
            for step, row in sorted(
                pending, key=lambda r: r[1]["device_ready_sequence"]
            ):
                timeline = step.eager_timeline
                try:
                    if (
                        reason := step.unavailable_reason
                        or row.get("unavailable_reason")
                    ) is not None:
                        self.emit({**row, "unavailable_reason": reason})
                        continue
                    timeline.finish_after_results()
                    with timeline.output.open("rb") as stream:
                        digest, size = (
                            hashlib.file_digest(stream, "sha256").hexdigest(),
                            os.fstat(stream.fileno()).st_size,
                        )
                    self.emit(
                        {
                            **row,
                            "execution_mode": "eager",
                            "eager_sidecar": {
                                "path": str(timeline.output.resolve()),
                                "bytes": size,
                                "sha256": digest,
                            },
                        }
                    )
                    self.persisted_eager += 1
                except Exception as error:
                    self._record_persistence_failure(step, error, row)
                finally:
                    step.eager_timeline = None
                    del self._eager_pending[step.step_id]

    def flush_ready(self) -> dict:
        self._ready_queue.join()
        self._flush_eager_ready()
        return {
            "selected_steps": self.selected_steps,
            "device_results_ready": self.device_ready_steps,
            "persisted_payloads": self.persisted_payloads,
            "persisted_eager": self.persisted_eager,
            "shared_eager_steps": self.shared_eager_steps,
            "profile_config_sha256": self._profile_config_sha256,
            "dropped_metadata": self.dropped_metadata,
            "unresolved_result_metadata": self.selected_steps - self.device_ready_steps,
            "writer_flushed": True,
            "writer_error": self._writer_error,
            "slot_states": self.slots.status(),
        }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ready_queue.join()
            self._ready_queue.put(None)
            self._writer.join()
            self._flush_eager_ready()
            with self._eager_lock:
                self._eager_pending.clear()
            with self._write_lock:
                self._index_stream.close()
            self.host_buffers.clear()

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
        step.replay_thread_id, stream = (
            threading.get_native_id(),
            torch.cuda.current_stream(),
        )
        step.replay_stream = stream.cuda_stream
        lease = None
        try:
            with torch.cuda.nvtx.range(step.nvtx_label):
                yield
                if step.unavailable_reason is not None:
                    return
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
                try:
                    stream.synchronize()
                except RuntimeError as sync_error:
                    error.add_note(f"Failed to drain metadata copy: {sync_error}")
                else:
                    self.slots.cancel(lease)
                    step.lease = None
            raise
