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

"""Zero-idle-overhead Ascend NPU utilization collector via aclprof + static task map.

Ascend CANN does not expose CUDA's capture-time graph node enumeration or
``GRAPHNODE_CLONED`` callbacks, and inserting stream MSTX ranges into an
``NPUGraph`` bakes marker tasks into every idle replay. Instead, this backend:

1. Keeps ``NPUGraph`` capture 100% clean (host-only scope recording, zero extra
   device ops or MSTX tasks inside the graph).
2. Runs a single post-capture calibration burst before serving traffic
   (1x eager dry-run with ``record_function`` + 1x clean ``NPUGraph.replay()``
   under ``torch_npu.profiler``), aligns the two kernel streams into a static
   ``(Model ID, Stream ID, Task ID) -> (Op, Layer)`` map (``NpuTaskMap``), and
   immediately calls ``aclprofFinalize()`` via ``profiler.stop()``.
3. Runs idle serving with zero profiler callbacks, zero module hooks, and zero
   in-graph instrumentation.
4. On ``/start_profile``, arms ``torch_npu.profiler`` with ``analyse_flag=False``
   so ``/stop_profile`` returns immediately to zero-overhead idle serving while
   offline parsing, task-map attribution, MFU/Est.MBU computation, and Perfetto
   trace export execute asynchronously.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import shutil
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch

from tokenspeed_kernel.op_profile import (
    CostRegistry,
    ProfileSession,
    _snapshot_selection,
)
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    _torch_trace_args,
    analyze_utilization,
    compute_concurrent_overlap_ns,
)

EAGER_MODEL_ID = 4294967295  # UINT32_MAX used by CANN aclprof for eager tasks
REPLAY_MARKER_PREFIX = "__ts_npu_replay__:"
CAL_EAGER_MARKER = "__ts_npu_cal_eager__"
CAL_REPLAY_MARKER = "__ts_npu_cal_replay__"

_HCOM_REPLAY_SUFFIX_RE = re.compile(r"^(hcom_[A-Za-z0-9]+__\d+_\d+)_\d+$")
_PMU_RATIO_COLUMNS: tuple[tuple[str, str], ...] = (
    ("aic_mac_ratio", "aic_mac_ratio"),
    ("aic_scalar_ratio", "aic_scalar_ratio"),
    ("aic_mte1_ratio", "aic_mte1_ratio"),
    ("aic_mte2_ratio", "aic_mte2_ratio"),
    ("aic_fixpipe_ratio", "aic_fixpipe_ratio"),
    ("aiv_vec_ratio", "aiv_vec_ratio"),
    ("aiv_scalar_ratio", "aiv_scalar_ratio"),
    ("aiv_mte2_ratio", "aiv_mte2_ratio"),
    ("aiv_mte3_ratio", "aiv_mte3_ratio"),
    ("cube_utilization(%)", "cube_utilization_pct"),
)
_PMU_CYCLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("aic_total_cycles", "aic_total_cycles"),
    ("aiv_total_cycles", "aiv_total_cycles"),
)


def normalize_npu_kernel_name(name: str) -> str:
    """Normalize per-replay incrementing suffixes on HCCL collective kernel names."""
    return _HCOM_REPLAY_SUFFIX_RE.sub(r"\1", name.strip())


def _parse_int(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _us_to_ns(raw: Any) -> int | None:
    """Convert microsecond timestamp/duration to exact integer nanoseconds.

    Ascend traces emit 16-digit microsecond epoch timestamps (e.g.
    ``1798381204066774.484\\t``) which lose precision in IEEE-754 float64.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return int((Decimal(text) * Decimal(1000)).to_integral_value())
    except InvalidOperation:
        return None


def _merged_span(intervals: list[tuple[int, int]]) -> tuple[int, int, int] | None:
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return None
    ordered = sorted(valid)
    lo, hi = ordered[0]
    total = 0
    for s, e in ordered[1:]:
        if s <= hi:
            hi = max(hi, e)
        else:
            total += hi - lo
            lo, hi = s, e
    return ordered[0][0], max(e for _, e in ordered), total + (hi - lo)


_COMPUTE_CORE_TYPES = frozenset({"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"})


def _filter_aux_aicpu_coordinators(
    events: list[NpuKernelEvent],
) -> list[NpuKernelEvent]:
    """Exclude off-stream AI_CPU coordinator kernels when the same op ran compute kernels.

    CANN MC2 ops (e.g. ``AllGatherMatmul``) enqueue an auxiliary ``AI_CPU``
    coordinator on a separate stream that stays blocked waiting for earlier
    layers on the compute stream. Standalone or same-stream ``AI_CPU`` kernels
    are preserved.
    """
    compute_streams = {
        e.stream_id
        for e in events
        if e.accelerator_core.upper() in _COMPUTE_CORE_TYPES
    }
    if not compute_streams:
        return events
    filtered = [
        e
        for e in events
        if not (
            e.accelerator_core.upper() == "AI_CPU"
            and e.stream_id not in compute_streams
        )
    ]
    return filtered or events


@dataclass(frozen=True)
class NpuKernelEvent:
    """Normalized NPU device task parsed from Ascend profiler outputs."""

    device_id: int
    model_id: int
    stream_id: int
    task_id: int
    name: str
    normalized_name: str
    op_type: str
    op_state: str
    accelerator_core: str
    start_ns: int
    end_ns: int
    duration_ns: float
    input_shapes: str = ""
    hardware_pmu: dict[str, float] | None = None
    connection_id: int | None = None
    is_summary_row: bool = False

    def task_key(self) -> tuple[int, int, int]:
        return (self.model_id, self.stream_id, self.task_id)

    def to_gpu_event_dict(self) -> dict[str, Any]:
        return {
            "cat": "communication" if self.op_type.startswith("hcom_") else "kernel",
            "name": self.name,
            "device": self.device_id,
            "stream": self.stream_id,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "model_id": self.model_id,
            "task_id": self.task_id,
            "op_type": self.op_type,
            "accelerator_core": self.accelerator_core,
            "connection_id": self.connection_id,
            "args": {
                "device": self.device_id,
                "stream": self.stream_id,
                "model_id": self.model_id,
                "task_id": self.task_id,
                "op_type": self.op_type,
                "op_state": self.op_state,
                "accelerator_core": self.accelerator_core,
                **(
                    {"connection_id": self.connection_id}
                    if self.connection_id is not None
                    else {}
                ),
                **(self.hardware_pmu or {}),
            },
        }


@dataclass(frozen=True)
class CpuRangeEvent:
    """CPU-side record_function or AscendCL range event from ``trace_view.json``."""

    name: str
    cat: str
    pid: int
    tid: int
    start_ns: int
    end_ns: int
    connection_id: int | None = None


@dataclass(frozen=True)
class ModelExecuteEvent:
    """Device-side ``MODEL_EXECUTE`` marker for a single ``NPUGraph`` replay."""

    model_id: int
    stream_id: int
    task_id: int
    start_ns: int
    end_ns: int
    connection_id: int | None = None


@dataclass
class AscendParsedTrace:
    """Parsed Ascend profiler artifacts for one collection window."""

    kernels: list[NpuKernelEvent]
    summary_comm_rows: list[NpuKernelEvent]
    cpu_ranges: list[CpuRangeEvent]
    model_executes: list[ModelExecuteEvent]
    cpu_launch_links: list[tuple[int, int, int]]  # (tid, cpu_ts_ns, connection_id)
    conn_to_device_keys: dict[int, list[tuple[int, int, int, int]]]


def _parse_pmu(row: dict[str, str]) -> dict[str, float] | None:
    pmu: dict[str, float] = {}
    for col, key in _PMU_RATIO_COLUMNS:
        val = _parse_float(row.get(col))
        if val is not None:
            pmu[key] = val
    for col, key in _PMU_CYCLE_COLUMNS:
        val = _parse_float(row.get(col))
        if val is not None:
            pmu[key] = val
    return pmu or None


def _load_trace_events(trace_json_path: Path) -> list[dict[str, Any]]:
    if not trace_json_path.is_file():
        return []
    raw = json.loads(trace_json_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        evs = raw.get("traceEvents")
        if isinstance(evs, list):
            return evs
    return []


def parse_ascend_profiler_output(ascend_output_dir: str | Path) -> AscendParsedTrace:
    """Parse ``ASCEND_PROFILER_OUTPUT/{kernel_details.csv,trace_view.json}``."""
    out_dir = Path(ascend_output_dir)
    if (out_dir / "ASCEND_PROFILER_OUTPUT").is_dir():
        out_dir = out_dir / "ASCEND_PROFILER_OUTPUT"

    trace_events = _load_trace_events(out_dir / "trace_view.json")
    cpu_ranges: list[CpuRangeEvent] = []
    model_executes: list[ModelExecuteEvent] = []
    cpu_launch_links: list[tuple[int, int, int]] = []
    # Map (model_id, stream_id, task_id) -> deque of (start_ns, connection_id)
    # for linking trace_view.json connection_id back onto kernel_details.csv rows.
    dev_conn_by_key: dict[tuple[int, int, int], deque[tuple[int, int]]] = defaultdict(
        deque
    )
    conn_to_device_keys: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    # Map (dev_pid, dev_tid, start_ns) -> list of (mid, sid, task_id, conn_id)
    # so async_npu (torch_to_npu) and HostToDevice flow end events can resolve
    # directly onto the device task even when AscendCL runs on a separate ACL
    # dispatch thread (TASK_QUEUE_ENABLE=1).
    dev_events_by_loc: dict[tuple[int, int, int], list[tuple[int, int, int, int | None]]] = (
        defaultdict(list)
    )
    async_flow_starts: dict[str, tuple[int, int]] = {}  # id -> (cpu_tid, cpu_ts_ns)
    async_flow_ends: dict[str, list[tuple[int, int, int]]] = defaultdict(
        list
    )  # id -> [(dev_pid, dev_tid, dev_ts_ns)]
    h2d_flow_starts: dict[str, tuple[int, int]] = {}  # id -> (tid, ts_ns)
    h2d_flow_ends: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    trace_hccl_events: list[tuple[int, int, int, int, str, str, int, int, int | None]] = (
        []
    )  # (dev_id, mid, sid, task_id, name, op_type, start_ns, end_ns, conn_id)
    next_hccl_task_id = -1000000

    for ev in trace_events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        cat = str(ev.get("cat") or "")
        name = str(ev.get("name") or "")
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}

        if ph == "s" and cat == "async_npu":
            fid = str(ev.get("id", ""))
            ts_ns = _us_to_ns(ev.get("ts"))
            tid = _parse_int(ev.get("tid"))
            if fid and ts_ns is not None and tid is not None:
                async_flow_starts[fid] = (tid, ts_ns)
            continue
        if ph == "f" and cat == "async_npu":
            fid = str(ev.get("id", ""))
            ts_ns = _us_to_ns(ev.get("ts"))
            pid = _parse_int(ev.get("pid"))
            tid = _parse_int(ev.get("tid"))
            if fid and ts_ns is not None and pid is not None and tid is not None:
                async_flow_ends[fid].append((pid, tid, ts_ns))
            continue

        if ph == "s" and cat == "HostToDevice":
            fid = str(ev.get("id", ""))
            ts_ns = _us_to_ns(ev.get("ts"))
            tid = _parse_int(ev.get("tid"))
            if fid and ts_ns is not None and tid is not None:
                h2d_flow_starts[fid] = (tid, ts_ns)
            continue
        if ph == "f" and cat == "HostToDevice":
            fid = str(ev.get("id", ""))
            ts_ns = _us_to_ns(ev.get("ts"))
            pid = _parse_int(ev.get("pid"))
            tid = _parse_int(ev.get("tid"))
            if fid and ts_ns is not None and pid is not None and tid is not None:
                h2d_flow_ends[fid].append((pid, tid, ts_ns))
            continue

        if ph != "X":
            continue
        start_ns = _us_to_ns(ev.get("ts"))
        dur_ns = _us_to_ns(ev.get("dur"))
        if start_ns is None or dur_ns is None:
            continue
        end_ns = start_ns + max(0, dur_ns)
        conn_id = _parse_int(args.get("connection_id"))
        pid_i = _parse_int(ev.get("pid")) or 0
        tid_i = _parse_int(ev.get("tid")) or 0

        # Top-level device-side HCCL collective ops in trace_view.json (e.g.,
        # hcom_allGather__, hcom_broadcast__) omit Task Type and use lowercase
        # "model id". Match only top-level hcom_* spans so low-level HCCL sub-tasks
        # (Notify_Wait, Notify_Record, Memcpy) carrying group/transport args are
        # never double-counted as separate kernels.
        if name.startswith("hcom_") and not (
            cat in ("cpu_op", "user_annotation", "Operator")
            or name.startswith(("AscendCL@", "Node@", "__ts_npu_", "tokenspeed."))
        ):
            mid_h = _parse_int(args.get("Model Id"))
            if mid_h is None:
                mid_h = _parse_int(args.get("model id"))
            if mid_h is None:
                mid_h = EAGER_MODEL_ID
            sid_h = _parse_int(args.get("Physic Stream Id"))
            if sid_h is None:
                sid_h = _parse_int(args.get("Stream Id"))
            if sid_h is None:
                sid_h = -1
            tid_h = _parse_int(args.get("Task Id"))
            if tid_h is None:
                tid_h = next_hccl_task_id
                next_hccl_task_id -= 1
            dev_h = _parse_int(args.get("Device Id")) or 0
            op_type_h = str(args.get("Task Type") or "COMMUNICATION").strip() or "COMMUNICATION"
            dev_events_by_loc[(pid_i, tid_i, start_ns)].append(
                (mid_h, sid_h, tid_h, conn_id)
            )
            if conn_id is not None:
                dev_conn_by_key[(mid_h, sid_h, tid_h)].append((start_ns, conn_id))
                conn_to_device_keys[conn_id].append((mid_h, sid_h, tid_h, start_ns))
            trace_hccl_events.append(
                (dev_h, mid_h, sid_h, tid_h, name, op_type_h, start_ns, end_ns, conn_id)
            )
            continue

        # Device-side tasks carry Model Id / Task Type in Ascend trace_view.json.
        if "Model Id" in args and "Task Type" in args:
            mid = _parse_int(args.get("Model Id"))
            sid = _parse_int(args.get("Physic Stream Id"))
            task_id = _parse_int(args.get("Task Id"))
            task_type = str(args.get("Task Type") or "")
            if task_type == "MODEL_EXECUTE" and mid is not None:
                model_executes.append(
                    ModelExecuteEvent(
                        model_id=mid,
                        stream_id=sid if sid is not None else -1,
                        task_id=task_id if task_id is not None else -1,
                        start_ns=start_ns,
                        end_ns=end_ns,
                        connection_id=conn_id,
                    )
                )
                dev_events_by_loc[(pid_i, tid_i, start_ns)].append(
                    (
                        mid,
                        sid if sid is not None else -1,
                        task_id if task_id is not None else -1,
                        conn_id,
                    )
                )
            elif mid is not None and sid is not None and task_id is not None:
                dev_events_by_loc[(pid_i, tid_i, start_ns)].append(
                    (mid, sid, task_id, conn_id)
                )
                if conn_id is not None:
                    dev_conn_by_key[(mid, sid, task_id)].append((start_ns, conn_id))
                    conn_to_device_keys[conn_id].append((mid, sid, task_id, start_ns))
            continue

        # Host-side CPU ops, PyTorch record_function user annotations, and AscendCL API calls.
        if (
            cat in ("cpu_op", "user_annotation", "Operator")
            or name.startswith(("AscendCL@", "Node@", "__ts_npu_", "tokenspeed."))
        ):
            cpu_ranges.append(
                CpuRangeEvent(
                    name=name,
                    cat=cat or "ascend_cl",
                    pid=pid_i,
                    tid=tid_i,
                    start_ns=start_ns,
                    end_ns=end_ns,
                    connection_id=conn_id,
                )
            )
            if conn_id is not None:
                host_tid = _parse_int(args.get("Thread Id")) or tid_i
                cpu_launch_links.append((host_tid, start_ns, conn_id))

    # Resolve async_npu (torch_to_npu) and HostToDevice flows into (cpu_tid, cpu_ts_ns, conn_id).
    # Synthetic negative connection IDs are minted only when a flow-linked device task
    # carries no explicit connection_id in trace_view.json.
    next_synth_conn = -1
    for flow_starts, flow_ends in (
        (async_flow_starts, async_flow_ends),
        (h2d_flow_starts, h2d_flow_ends),
    ):
        for fid, (cpu_tid, cpu_ts_ns) in flow_starts.items():
            for loc in flow_ends.get(fid, ()):
                for mid, sid, task_id, dev_conn in dev_events_by_loc.get(loc, ()):
                    cid = dev_conn
                    if cid is None:
                        cid = next_synth_conn
                        next_synth_conn -= 1
                        dev_conn_by_key[(mid, sid, task_id)].append((loc[2], cid))
                        conn_to_device_keys[cid].append((mid, sid, task_id, loc[2]))
                    cpu_launch_links.append((cpu_tid, cpu_ts_ns, cid))

    kernels: list[NpuKernelEvent] = []
    summary_comm_rows: list[NpuKernelEvent] = []
    kcsv = out_dir / "kernel_details.csv"
    if kcsv.is_file():
        with kcsv.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                name = str(row.get("Name") or "").strip()
                op_type = str(row.get("Type") or "").strip()
                core = str(row.get("Accelerator Core") or "").strip()
                mid = _parse_int(row.get("Model ID"))
                start_ns = _us_to_ns(row.get("Start Time(us)"))
                dur_us = _parse_float(row.get("Duration(us)"))
                if mid is None and (
                    core.upper() in ("HCCL", "COMMUNICATION")
                    or name.startswith("hcom_")
                    or op_type.lower().startswith("hcom_")
                ):
                    mid = EAGER_MODEL_ID
                if mid is None or start_ns is None or dur_us is None:
                    continue
                dur_ns = max(0.0, dur_us * 1000.0)
                end_ns = start_ns + int(round(dur_ns))
                dev_id = _parse_int(row.get("Device_id")) or 0
                sid = _parse_int(row.get("Stream ID"))
                tid = _parse_int(row.get("Task ID"))
                op_state = str(row.get("OP State") or "").strip()
                shapes = str(row.get("Input Shapes") or "").strip()
                is_summary = sid is None or tid is None
                conn_id: int | None = None
                if not is_summary:
                    candidates = dev_conn_by_key.get((mid, sid, tid))
                    if candidates:
                        # Match closest timestamp within 50 us; otherwise consume FIFO.
                        best_idx = 0
                        best_delta = abs(candidates[0][0] - start_ns)
                        for idx, (cand_ts, _) in enumerate(candidates):
                            delta = abs(cand_ts - start_ns)
                            if delta < best_delta:
                                best_delta = delta
                                best_idx = idx
                        if best_delta <= 50_000:
                            cand_list = list(candidates)
                            _, conn_id = cand_list.pop(best_idx)
                            dev_conn_by_key[(mid, sid, tid)] = deque(cand_list)
                ev_obj = NpuKernelEvent(
                    device_id=dev_id,
                    model_id=mid,
                    stream_id=sid if sid is not None else -1,
                    task_id=tid if tid is not None else -1,
                    name=name,
                    normalized_name=normalize_npu_kernel_name(name),
                    op_type=op_type,
                    op_state=op_state,
                    accelerator_core=core,
                    start_ns=start_ns,
                    end_ns=end_ns,
                    duration_ns=dur_ns,
                    input_shapes=shapes,
                    hardware_pmu=_parse_pmu(row),
                    connection_id=conn_id,
                    is_summary_row=is_summary,
                )
                if is_summary:
                    summary_comm_rows.append(ev_obj)
                else:
                    kernels.append(ev_obj)

    # Merge HCCL collective events observed in trace_view.json (e.g., hcom_allGather__,
    # hcom_broadcast__) that were omitted from kernel_details.csv or only appeared as
    # Stream/Task-less summary rows, preserving async_npu flow connection_ids.
    if trace_hccl_events:
        existing_by_name: dict[str, list[int]] = defaultdict(list)
        for k in kernels:
            existing_by_name[k.name].append(k.start_ns)
        for (
            dev_h,
            mid_h,
            sid_h,
            tid_h,
            name_h,
            op_type_h,
            start_h,
            end_h,
            orig_conn_h,
        ) in trace_hccl_events:
            # Avoid injecting synthetic negative task IDs into captured graph
            # model IDs whose static task maps require stable (model, stream, task) keys.
            if mid_h != EAGER_MODEL_ID and (sid_h < 0 or tid_h < 0):
                continue
            if any(abs(ts - start_h) <= 50_000 for ts in existing_by_name.get(name_h, ())):
                continue
            conn_h = orig_conn_h
            if conn_h is None:
                cands = dev_conn_by_key.get((mid_h, sid_h, tid_h))
                if cands:
                    cand_list = list(cands)
                    _, conn_h = cand_list.pop(0)
                    dev_conn_by_key[(mid_h, sid_h, tid_h)] = deque(cand_list)
            kernels.append(
                NpuKernelEvent(
                    device_id=dev_h,
                    model_id=mid_h,
                    stream_id=sid_h,
                    task_id=tid_h,
                    name=name_h,
                    normalized_name=normalize_npu_kernel_name(name_h),
                    op_type=op_type_h,
                    op_state="dynamic",
                    accelerator_core="COMMUNICATION",
                    start_ns=start_h,
                    end_ns=end_h,
                    duration_ns=float(max(0, end_h - start_h)),
                    input_shapes="",
                    hardware_pmu=None,
                    connection_id=conn_h,
                    is_summary_row=False,
                )
            )
            existing_by_name[name_h].append(start_h)

    kernels.sort(key=lambda k: (k.start_ns, k.stream_id, k.task_id))
    model_executes.sort(key=lambda m: m.start_ns)
    cpu_ranges.sort(key=lambda c: (c.start_ns, -(c.end_ns - c.start_ns)))
    return AscendParsedTrace(
        kernels=kernels,
        summary_comm_rows=summary_comm_rows,
        cpu_ranges=cpu_ranges,
        model_executes=model_executes,
        cpu_launch_links=cpu_launch_links,
        conn_to_device_keys=dict(conn_to_device_keys),
    )


def segment_graph_replays(
    parsed: AscendParsedTrace, *, model_id: int | None = None
) -> list[tuple[ModelExecuteEvent | None, list[NpuKernelEvent]]]:
    """Split graph-mode ``NpuKernelEvent`` rows into individual replay chunks.

    On Ascend CANN ``NPUGraph`` (``aclmdlRI``), standard ``aclnn``/``atb`` tasks
    carry the graph's ``Model ID`` (``!= EAGER_MODEL_ID``), whereas direct custom
    Ascend C kernels (``rtKernelLaunch`` / ``flash_ops``) replayed inside the
    same graph carry ``Model ID == EAGER_MODEL_ID`` (``0xFFFFFFFF``) and
    ``connection_id is None`` on the graph's stream(s) with deterministic
    per-graph ``Task ID``s. Real eager launches always carry a non-None
    ``connection_id``. Both task classes are grouped into their enclosing replay
    chunk here.
    """
    graph_kernels = [
        k
        for k in parsed.kernels
        if k.model_id != EAGER_MODEL_ID
        and (model_id is None or k.model_id == model_id)
    ]
    if not graph_kernels:
        return []

    unlinked_custom = [
        k
        for k in parsed.kernels
        if k.model_id == EAGER_MODEL_ID and k.connection_id is None
    ]
    model_graph_streams: dict[int, set[int]] = defaultdict(set)
    for k in parsed.kernels:
        if k.model_id != EAGER_MODEL_ID:
            model_graph_streams[k.model_id].add(k.stream_id)

    all_execs = sorted(parsed.model_executes, key=lambda x: x.start_ns)
    if all_execs:
        by_model_kernels: dict[int, list[NpuKernelEvent]] = defaultdict(list)
        for k in graph_kernels:
            by_model_kernels[k.model_id].append(k)
        for m_ks in by_model_kernels.values():
            m_ks.sort(key=lambda k: k.start_ns)

        chunks: list[tuple[ModelExecuteEvent | None, list[NpuKernelEvent]]] = []
        used_custom_ids: set[int] = set()
        prev_replay_end_ns = 0
        for idx, m_exec in enumerate(all_execs):
            lo = m_exec.start_ns
            hi = all_execs[idx + 1].start_ns if idx + 1 < len(all_execs) else None
            if model_id is not None and m_exec.model_id != model_id:
                prev_replay_end_ns = max(prev_replay_end_ns, m_exec.end_ns)
                continue
            explicit = [
                k
                for k in by_model_kernels.get(m_exec.model_id, ())
                if k.start_ns >= lo and (hi is None or k.start_ns < hi)
            ]
            streams = {k.stream_id for k in explicit} or model_graph_streams.get(
                m_exec.model_id, set()
            )
            min_explicit_tid_by_stream: dict[int, int] = {}
            for k in explicit:
                cur_min = min_explicit_tid_by_stream.get(k.stream_id)
                if cur_min is None or k.task_id < cur_min:
                    min_explicit_tid_by_stream[k.stream_id] = k.task_id

            custom: list[NpuKernelEvent] = []
            if unlinked_custom and streams:
                for k in unlinked_custom:
                    if id(k) in used_custom_ids or k.stream_id not in streams:
                        continue
                    in_window = k.start_ns >= lo and (hi is None or k.start_ns < hi)
                    # Guard for leading custom task_id=1 emitted just before
                    # MODEL_EXECUTE's recorded start_ns on the same stream.
                    min_tid = min_explicit_tid_by_stream.get(k.stream_id)
                    leading_custom = (
                        not in_window
                        and min_tid is not None
                        and k.task_id < min_tid
                        and prev_replay_end_ns <= k.start_ns < lo
                        and (lo - k.start_ns) <= 1_000_000
                    )
                    if in_window or leading_custom:
                        custom.append(k)
                        used_custom_ids.add(id(k))

            bucket = sorted(
                (*explicit, *custom),
                key=lambda k: (k.start_ns, k.stream_id, k.task_id),
            )
            if bucket:
                prev_replay_end_ns = max(
                    prev_replay_end_ns, max(k.end_ns for k in bucket)
                )
            else:
                prev_replay_end_ns = max(prev_replay_end_ns, m_exec.end_ns)
            chunks.append((m_exec, bucket))
        return chunks

    # Fallback when MODEL_EXECUTE events are absent (e.g., CSV-only traces):
    # detect replay boundaries per model_id whenever an already-seen
    # (stream_id, task_id) repeats, then absorb unlinked custom graph tasks
    # falling within each replay chunk's timestamp span on the graph's streams.
    by_model: dict[int, list[NpuKernelEvent]] = defaultdict(list)
    for k in graph_kernels:
        by_model[k.model_id].append(k)
    chunks = []
    for mid, m_kernels in sorted(by_model.items()):
        seen_keys: set[tuple[int, int]] = set()
        cur: list[NpuKernelEvent] = []
        for k in m_kernels:
            sk = (k.stream_id, k.task_id)
            if sk in seen_keys and cur:
                chunks.append((None, cur))
                cur = []
                seen_keys.clear()
            cur.append(k)
            seen_keys.add(sk)
        if cur:
            chunks.append((None, cur))
    chunks.sort(key=lambda item: item[1][0].start_ns if item[1] else 0)
    if unlinked_custom and chunks:
        used_custom_ids = set()
        for idx, (_, bucket) in enumerate(chunks):
            if not bucket:
                continue
            streams = {k.stream_id for k in bucket}
            lo = bucket[0].start_ns
            hi = bucket[-1].end_ns
            added = [
                k
                for k in unlinked_custom
                if id(k) not in used_custom_ids
                and k.stream_id in streams
                and lo <= k.start_ns <= hi
            ]
            if added:
                for k in added:
                    used_custom_ids.add(id(k))
                bucket.extend(added)
                bucket.sort(key=lambda k: (k.start_ns, k.stream_id, k.task_id))
    return chunks


def _enclosing_replay_marker(
    parsed: AscendParsedTrace, m_exec: ModelExecuteEvent | None
) -> str | None:
    """Resolve ``__ts_npu_replay__:<ext_id>`` enclosing ``m_exec`` via connection_id."""
    if m_exec is None or m_exec.connection_id is None:
        return None
    launch_points = [
        (tid, ts)
        for tid, ts, cid in parsed.cpu_launch_links
        if cid == m_exec.connection_id
    ]
    if not launch_points:
        return None
    markers = [
        c for c in parsed.cpu_ranges if c.name.startswith(REPLAY_MARKER_PREFIX)
    ]
    for tid, ts in launch_points:
        matching = [
            c
            for c in markers
            if c.tid == tid and c.start_ns <= ts <= c.end_ns
        ]
        if matching:
            matching.sort(key=lambda c: c.end_ns - c.start_ns)
            return matching[0].name
    return None


def attribute_eager_kernels(
    parsed: AscendParsedTrace,
    scope_labels: set[str],
    *,
    enclosing_marker: str | None = None,
) -> dict[str, list[NpuKernelEvent]]:
    """Attribute eager NPU kernels to ``record_function`` scope labels via ``connection_id``."""
    marker_windows: list[tuple[int, int, int]] = []  # (tid, start_ns, end_ns)
    if enclosing_marker is not None:
        marker_windows = [
            (c.tid, c.start_ns, c.end_ns)
            for c in parsed.cpu_ranges
            if c.name == enclosing_marker
        ]

    def _in_marker(c: CpuRangeEvent) -> bool:
        if enclosing_marker is None:
            return True
        return any(
            tid == c.tid and lo <= c.start_ns and c.end_ns <= hi
            for tid, lo, hi in marker_windows
        )

    target_ranges = [
        c for c in parsed.cpu_ranges if c.name in scope_labels and _in_marker(c)
    ]
    eager_kernels = [k for k in parsed.kernels if k.model_id == EAGER_MODEL_ID]
    by_conn: dict[int, list[NpuKernelEvent]] = defaultdict(list)
    for k in eager_kernels:
        if k.connection_id is not None:
            by_conn[k.connection_id].append(k)

    # Map each connection_id to its innermost enclosing target scope on the same thread.
    result: dict[str, list[NpuKernelEvent]] = defaultdict(list)
    assigned_kernel_ids: set[int] = set()
    by_tid_ranges: dict[int, list[CpuRangeEvent]] = defaultdict(list)
    for r in target_ranges:
        by_tid_ranges[r.tid].append(r)

    for tid, ts_ns, conn_id in parsed.cpu_launch_links:
        matched_kernels = by_conn.get(conn_id)
        if not matched_kernels:
            continue
        enclosing = [
            r
            for r in by_tid_ranges.get(tid, ())
            if r.start_ns <= ts_ns <= r.end_ns
        ]
        if not enclosing:
            continue
        # Assign to innermost scope; parent layers aggregate via descendant_ops.
        enclosing.sort(key=lambda r: (r.end_ns - r.start_ns, -r.start_ns))
        owner = enclosing[0].name
        for k in matched_kernels:
            if id(k) not in assigned_kernel_ids:
                assigned_kernel_ids.add(id(k))
                result[owner].append(k)

    # Secondary fallback:
    # (a) When HCCL collectives (either in kernels or summary_comm_rows) lacked an
    #     explicit async_npu flow link, match them to an unmatched target scope whose
    #     CPU span overlaps or launches immediately before the collective.
    # (b) In minimal synthetic CSV-only fixtures with no connection_ids at all,
    #     fall back to enclosing CPU span overlap.
    unassigned_hccl: list[NpuKernelEvent] = [
        k
        for k in eager_kernels
        if id(k) not in assigned_kernel_ids
        and (
            k.accelerator_core.upper() in ("HCCL", "COMMUNICATION")
            or k.name.startswith("hcom_")
        )
    ]
    hccl_existing_spans = [(k.name, k.start_ns) for k in eager_kernels]
    for sc in parsed.summary_comm_rows:
        if (
            sc.model_id == EAGER_MODEL_ID
            and sc.name.startswith("hcom_")
            and not any(
                nm == sc.name and abs(ts - sc.start_ns) <= 50_000
                for nm, ts in hccl_existing_spans
            )
        ):
            unassigned_hccl.append(sc)
    if unassigned_hccl:
        unmatched_ranges = [r for r in target_ranges if r.name not in result]
        for k in unassigned_hccl:
            cands = [
                r
                for r in unmatched_ranges
                if r.start_ns - 50_000 <= k.start_ns <= r.end_ns + 5_000_000
                and k.end_ns >= r.start_ns
            ]
            if not cands:
                continue
            cands.sort(
                key=lambda r: (
                    0 if r.start_ns <= k.start_ns <= r.end_ns else 1,
                    abs(k.start_ns - r.start_ns),
                    r.end_ns - r.start_ns,
                )
            )
            owner = cands[0].name
            assigned_kernel_ids.add(id(k))
            result[owner].append(k)

    unassigned = [k for k in eager_kernels if id(k) not in assigned_kernel_ids]
    if unassigned and not by_conn:
        for k in unassigned:
            cands = [
                r for r in target_ranges if r.start_ns <= k.start_ns <= r.end_ns
            ]
            if cands:
                cands.sort(key=lambda r: (r.end_ns - r.start_ns, -r.start_ns))
                result[cands[0].name].append(k)

    for lbl in list(result):
        result[lbl].sort(key=lambda k: (k.start_ns, k.stream_id, k.task_id))
    return dict(result)


@dataclass(frozen=True)
class NpuTaskMap:
    """Static ``(Model ID, Stream ID, Task ID) -> Op`` mapping built at startup."""

    model_id: int
    task_to_op: dict[tuple[int, int, int], str]
    op_to_tasks: dict[str, tuple[tuple[int, int, int], ...]]
    ordered_signature_map: tuple[tuple[str, str, str], ...]
    total_graph_tasks: int
    matched_graph_tasks: int
    unmatched_graph_tasks: tuple[tuple[int, int, str, str], ...]
    attribution_granularity: str

    @property
    def coverage(self) -> float:
        if self.total_graph_tasks <= 0:
            return 0.0
        return self.matched_graph_tasks / self.total_graph_tasks

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "total_graph_tasks": self.total_graph_tasks,
            "matched_graph_tasks": self.matched_graph_tasks,
            "coverage": self.coverage,
            "attribution_granularity": self.attribution_granularity,
            "task_to_op": [
                {
                    "model_id": mid,
                    "stream_id": sid,
                    "task_id": tid,
                    "trace_label": op_lbl,
                }
                for (mid, sid, tid), op_lbl in sorted(self.task_to_op.items())
            ],
            "unmatched_graph_tasks": [
                {
                    "stream_id": sid,
                    "task_id": tid,
                    "name": name,
                    "op_type": op_type,
                }
                for sid, tid, name, op_type in self.unmatched_graph_tasks
            ],
        }


def _lcs_align(
    eager_seq: list[tuple[str, str, str]],
    graph_seq: list[NpuKernelEvent],
    *,
    key_fn: Callable[[str, str], Any],
) -> list[tuple[int, int]]:
    """Order-preserving LCS alignment returning matched ``(eager_idx, graph_idx)``."""
    n, m = len(eager_seq), len(graph_seq)
    if n == 0 or m == 0:
        return []
    # Keep O(n*m) bounded; for very large graphs fall back to greedy indexed match.
    if n * m > 4_000_000:
        buckets: dict[Any, deque[int]] = defaultdict(deque)
        for j, gk in enumerate(graph_seq):
            buckets[key_fn(gk.normalized_name, gk.op_type)].append(j)
        pairs: list[tuple[int, int]] = []
        last_j = -1
        for i, (_, ename, etype) in enumerate(eager_seq):
            q = buckets.get(key_fn(ename, etype))
            while q and q[0] <= last_j:
                q.popleft()
            if q:
                j = q.popleft()
                pairs.append((i, j))
                last_j = j
        return pairs

    e_keys = [key_fn(ename, etype) for _, ename, etype in eager_seq]
    g_keys = [key_fn(gk.normalized_name, gk.op_type) for gk in graph_seq]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row = dp[i]
        nxt = dp[i + 1]
        ek = e_keys[i]
        for j in range(m - 1, -1, -1):
            if ek == g_keys[j]:
                row[j] = 1 + nxt[j + 1]
            else:
                row[j] = nxt[j] if nxt[j] >= row[j + 1] else row[j + 1]
    pairs = []
    i = j = 0
    while i < n and j < m:
        if e_keys[i] == g_keys[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def build_npu_task_map(
    capture_report: dict[str, Any],
    cal_parsed: AscendParsedTrace,
    *,
    eager_marker: str | None = CAL_EAGER_MARKER,
    replay_marker: str | None = CAL_REPLAY_MARKER,
) -> NpuTaskMap:
    """Build deterministic ``NpuTaskMap`` aligning eager Op kernels to ``NPUGraph`` tasks."""
    op_records = capture_report.get("ops") or ()
    op_labels = {op["trace_label"] for op in op_records}
    has_eager_marker = eager_marker is not None and any(
        c.name == eager_marker for c in cal_parsed.cpu_ranges
    )
    eager_by_op = attribute_eager_kernels(
        cal_parsed,
        op_labels,
        enclosing_marker=eager_marker if has_eager_marker else None,
    )

    # Preserve exact capture Op execution order for deterministic alignment.
    eager_seq: list[tuple[str, str, str]] = []
    for op in op_records:
        lbl = op["trace_label"]
        for k in eager_by_op.get(lbl, ()):
            eager_seq.append((lbl, k.normalized_name, k.op_type))

    chunks = segment_graph_replays(cal_parsed)
    if not chunks:
        raise RuntimeError(
            "Calibration trace contains no NPUGraph tasks (Model ID != 4294967295)"
        )

    # Prefer the chunk enclosed by CAL_REPLAY_MARKER if present; otherwise take the
    # last non-empty graph replay chunk.
    selected_chunk: list[NpuKernelEvent] | None = None
    if replay_marker is not None:
        for m_exec, bucket in chunks:
            if not bucket or m_exec is None or m_exec.connection_id is None:
                continue
            launch_points = [
                (tid, ts)
                for tid, ts, cid in cal_parsed.cpu_launch_links
                if cid == m_exec.connection_id
            ]
            if any(
                c.name == replay_marker
                and c.tid == tid
                and c.start_ns <= ts <= c.end_ns
                for c in cal_parsed.cpu_ranges
                for tid, ts in launch_points
            ):
                selected_chunk = bucket
                break
    if selected_chunk is None:
        non_empty = [bucket for _, bucket in chunks if bucket]
        if not non_empty:
            raise RuntimeError("Calibration replay chunk is empty")
        selected_chunk = non_empty[-1]

    graph_seq = sorted(selected_chunk, key=lambda k: (k.start_ns, k.stream_id, k.task_id))
    model_id = next(
        (k.model_id for k in graph_seq if k.model_id != EAGER_MODEL_ID),
        graph_seq[0].model_id,
    )

    task_to_op: dict[tuple[int, int, int], str] = {}
    matched_e: set[int] = set()
    matched_g: set[int] = set()

    # Pass 1: Order-preserving LCS on exact (normalized_name, op_type).
    for ei, gi in _lcs_align(eager_seq, graph_seq, key_fn=lambda n, t: (n, t)):
        task_to_op[graph_seq[gi].task_key()] = eager_seq[ei][0]
        matched_e.add(ei)
        matched_g.add(gi)

    # Pass 2: Multi-stream reordering tolerance via FIFO matching on (normalized_name, op_type).
    rem_e_by_exact: dict[tuple[str, str], deque[int]] = defaultdict(deque)
    for ei, (_, ename, etype) in enumerate(eager_seq):
        if ei not in matched_e:
            rem_e_by_exact[(ename, etype)].append(ei)
    for gi, gk in enumerate(graph_seq):
        if gi in matched_g:
            continue
        q = rem_e_by_exact.get((gk.normalized_name, gk.op_type))
        if q:
            ei = q.popleft()
            task_to_op[gk.task_key()] = eager_seq[ei][0]
            matched_e.add(ei)
            matched_g.add(gi)

    # Pass 3: Fallback LCS on op_type alone (handles static-graph kernel renaming
    # when CANN specializes dynamic aclnn names into static graph kernels).
    rem_e_indices = [i for i in range(len(eager_seq)) if i not in matched_e]
    rem_g_indices = [j for j in range(len(graph_seq)) if j not in matched_g]
    if rem_e_indices and rem_g_indices:
        sub_e = [eager_seq[i] for i in rem_e_indices]
        sub_g = [graph_seq[j] for j in rem_g_indices]
        for sei, sgi in _lcs_align(sub_e, sub_g, key_fn=lambda _n, t: t):
            ei = rem_e_indices[sei]
            gi = rem_g_indices[sgi]
            if graph_seq[gi].op_type:
                task_to_op[graph_seq[gi].task_key()] = eager_seq[ei][0]
                matched_e.add(ei)
                matched_g.add(gi)

    op_to_tasks_mut: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ordered_sig: list[tuple[str, str, str]] = []
    unmatched: list[tuple[int, int, str, str]] = []
    for gi, gk in enumerate(graph_seq):
        tk = gk.task_key()
        owner = task_to_op.get(tk)
        if owner is not None:
            op_to_tasks_mut[owner].append(tk)
            ordered_sig.append((gk.normalized_name, gk.op_type, owner))
        else:
            unmatched.append((gk.stream_id, gk.task_id, gk.name, gk.op_type))

    total = len(graph_seq)
    matched = len(task_to_op)
    granularity = (
        "op_and_layer" if (total > 0 and matched / total >= 0.5) else "layer_only"
    )
    return NpuTaskMap(
        model_id=model_id,
        task_to_op=task_to_op,
        op_to_tasks={k: tuple(v) for k, v in op_to_tasks_mut.items()},
        ordered_signature_map=tuple(ordered_sig),
        total_graph_tasks=total,
        matched_graph_tasks=matched,
        unmatched_graph_tasks=tuple(unmatched),
        attribution_granularity=granularity,
    )


def _aggregate_hardware_pmu(
    events: list[NpuKernelEvent],
) -> dict[str, Any] | None:
    """Duration-weighted aggregate of CANN AI Core/Vector PMU ratios for a scope."""
    ratio_num: dict[str, float] = defaultdict(float)
    ratio_den: dict[str, float] = defaultdict(float)
    cycle_sum: dict[str, float] = defaultdict(float)
    for ev in events:
        if not ev.hardware_pmu:
            continue
        w = max(ev.duration_ns, 0.0)
        for _, key in _PMU_RATIO_COLUMNS:
            val = ev.hardware_pmu.get(key)
            if val is not None and w > 0:
                ratio_num[key] += val * w
                ratio_den[key] += w
        for _, key in _PMU_CYCLE_COLUMNS:
            val = ev.hardware_pmu.get(key)
            if val is not None:
                cycle_sum[key] += val
    out: dict[str, Any] = {}
    for key, num in ratio_num.items():
        den = ratio_den[key]
        if den > 0:
            out[key] = round(num / den, 6)
    for key, val in cycle_sum.items():
        out[key] = int(round(val))
    return out or None


class NpuGraphCapture:
    """Host-only graph scope recorder for ``NPUGraph`` capture (zero graph intrusion)."""

    def __init__(
        self,
        *,
        session: ProfileSession,
        costs: CostRegistry,
        hardware: HardwareProfile,
        capture_id: str,
        graph_key: tuple,
        max_metadata_bytes: int,
        max_scopes: int,
        metadata: dict[str, Any],
        modules: list,
    ) -> None:
        self.session = session
        self.costs = costs
        self.hardware = hardware
        self.capture_id = capture_id
        self.graph_key = graph_key
        self.max_metadata_bytes = max_metadata_bytes
        self.max_scopes = max_scopes
        self.metadata = metadata
        self.modules = modules
        self.scopes: list[dict[str, Any]] = []
        self._stack: list[int] = []
        self._contexts = ExitStack()
        self.report: dict[str, Any] | None = None
        self.task_map: NpuTaskMap | None = None
        # Zero in-graph metadata storage: no extra device ops inside NPUGraph.
        self.used = 0
        self.storage = None

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        yield

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        if len(self.scopes) >= self.max_scopes:
            raise RuntimeError(
                f"NPU graph capture exceeded max_scopes={self.max_scopes}"
            )
        scope_id = len(self.scopes)
        parent = self._stack[-1] if self._stack else None
        self.scopes.append(
            {
                "scope_id": scope_id,
                "parent_scope_id": parent,
                "trace_label": label,
                "display_name": display_name,
            }
        )
        self._stack.append(scope_id)
        try:
            yield
        finally:
            self._stack.pop()

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        if source.device.type == "cpu":
            target[name] = tuple(int(v) for v in source.tolist())
        else:
            # Never emit in-graph D2H/copy nodes inside NPUGraph; live dynamic
            # lengths are captured outside the graph during replay_scope().
            target[name] = None

    def snapshot_integer_selection(
        self, producer, target: dict, inputs: dict, name: str
    ) -> None:
        target[name] = None

    def __enter__(self) -> NpuGraphCapture:
        with ExitStack() as ctxs:
            ctxs.enter_context(self.session.watch_module_hierarchy(self.modules))
            ctxs.enter_context(self.session.observe(self))
            ctxs.enter_context(self.session.iteration(iter_id=0, metadata=self.metadata))
            self._contexts = ctxs.pop_all()
        return self

    def __exit__(self, kind, error, traceback) -> None:
        self._contexts.__exit__(kind, error, traceback)
        if error is not None:
            return
        report = self.session.report(costs=self.costs)
        report["hardware"] = asdict(self.hardware)
        report["graph_capture"] = {
            "capture_id": self.capture_id,
            "graph_key": list(self.graph_key)
            if isinstance(self.graph_key, tuple)
            else self.graph_key,
            "batch_size": self.metadata.get("logical_batch"),
            "query_width": self.metadata.get("query_width"),
        }
        report["graph_scopes"] = list(self.scopes)
        report["static_metadata"] = dict(self.metadata)
        self.report = report


class _NpuEagerObserver:
    """Implements ``EagerProfileObserver`` using ``record_function`` + async NPU D2H."""

    def __init__(
        self,
        *,
        max_metadata_bytes: int | None = None,
    ) -> None:
        self.max_metadata_bytes = max_metadata_bytes
        self.scopes: list[dict[str, Any]] = []
        self._stack: list[int] = []
        self._pending: list[tuple[dict, str, torch.Tensor, Any | None]] = []
        self._pending_bytes = 0
        self._discarded = False

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        yield

    @contextmanager
    def record_func(self, label: str, *, display_name: str) -> Iterator[None]:
        scope_id = len(self.scopes)
        parent = self._stack[-1] if self._stack else None
        self.scopes.append(
            {
                "scope_id": scope_id,
                "parent_scope_id": parent,
                "trace_label": label,
                "display_name": display_name,
            }
        )
        self._stack.append(scope_id)
        try:
            with torch.profiler.record_function(label):
                yield
        finally:
            self._stack.pop()

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict[str, Any], name: str
    ) -> None:
        if source.device.type == "cpu":
            target[name] = tuple(int(v) for v in source.tolist())
            return
        nbytes = source.numel() * source.element_size()
        if (
            self.max_metadata_bytes is not None
            and self._pending_bytes + nbytes > self.max_metadata_bytes
        ):
            target[name] = None
            return
        host = torch.empty_like(source, device="cpu", pin_memory=True)
        ev = None
        if source.device.type == "npu" and hasattr(torch, "npu"):
            stream = torch.npu.current_stream(source.device)
            host.copy_(source, non_blocking=True)
            source.record_stream(stream)
            ev = torch.npu.Event()
            ev.record(stream)
        else:
            host.copy_(source, non_blocking=True)
        self._pending_bytes += nbytes
        self._pending.append((target, name, host, ev))

    def snapshot_integer_selection(
        self, producer, target: dict[str, Any], inputs: dict[str, Any], name: str
    ) -> None:
        _snapshot_selection(self, producer, target, inputs, name)

    def resolve_pending(self) -> None:
        if self._discarded:
            self._pending.clear()
            self._pending_bytes = 0
            return
        for target, name, host, ev in self._pending:
            if ev is not None:
                ev.synchronize()
            target[name] = tuple(int(v) for v in host.tolist())
        self._pending.clear()
        self._pending_bytes = 0

    def discard(self) -> None:
        self._discarded = True
        self._pending.clear()
        self._pending_bytes = 0


def _default_profiler_factory(
    *,
    raw_dir: Path,
    worker_name: str,
    profiler_level: str,
    aic_metrics: str,
):
    import torch_npu.profiler as npu_prof

    level = getattr(
        npu_prof.ProfilerLevel, profiler_level, npu_prof.ProfilerLevel.Level1
    )
    metrics = getattr(
        npu_prof.AiCMetrics, aic_metrics, npu_prof.AiCMetrics.PipeUtilization
    )
    return npu_prof.profile(
        activities=[
            npu_prof.ProfilerActivity.CPU,
            npu_prof.ProfilerActivity.NPU,
        ],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=npu_prof.tensorboard_trace_handler(
            str(raw_dir),
            worker_name=worker_name,
            analyse_flag=False,
        ),
        experimental_config=npu_prof._ExperimentalConfig(
            profiler_level=level,
            aic_metrics=metrics,
        ),
    )


def _default_analyse_fn(raw_pt_dir: Path) -> Path:
    import torch_npu.profiler as npu_prof

    npu_prof.profiler.analyse(str(raw_pt_dir))
    return raw_pt_dir / "ASCEND_PROFILER_OUTPUT"


def _locate_ascend_pt_dir(raw_root: Path, prof_obj: Any = None) -> Path | None:
    prof_path = getattr(getattr(prof_obj, "prof_if", None), "prof_path", None)
    if prof_path and Path(prof_path).is_dir():
        return Path(prof_path)
    candidates = sorted(
        raw_root.glob("*_ascend_pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    if (raw_root / "ASCEND_PROFILER_OUTPUT").is_dir() or (
        raw_root / "kernel_details.csv"
    ).is_file():
        return raw_root
    return None


def _descendant_ops(
    root_id: int,
    children: dict[int, list[int]],
    id_to_label: dict[int, str],
    op_labels: set[str],
) -> list[str]:
    found: list[str] = []
    for cid in children.get(root_id, ()):
        clbl = id_to_label.get(cid)
        if clbl in op_labels:
            found.append(clbl)
        found.extend(_descendant_ops(cid, children, id_to_label, op_labels))
    return found


class NpuAclprofTimelineSession:
    """Ascend NPU ``TimelineBackend`` using ``aclprof`` + post-capture ``NpuTaskMap``.

    Satisfies ``TimelineBackend`` and ``EagerTimelineBackend`` with strictly zero
    idle overhead between ``/start_profile`` windows.
    """

    def __init__(
        self,
        *,
        run_id: str,
        rank: int,
        hardware: HardwareProfile,
        costs: CostRegistry,
        max_metadata_bytes: int = 1 << 20,
        metadata_slots: int = 8,
        output_dir: str | Path | None = None,
        profiler_level: str | None = None,
        aic_metrics: str | None = None,
        keep_raw: bool = False,
        profiler_factory: Callable[..., Any] | None = None,
        analyse_fn: Callable[[Path], Path] | None = None,
    ) -> None:
        self.run_id = run_id
        self.rank = rank
        self.hardware = hardware
        self.costs = costs
        self.max_metadata_bytes = max_metadata_bytes
        self.metadata_slots = metadata_slots
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self.profiler_level = profiler_level or os.environ.get(
            "TOKENSPEED_NPU_PROFILER_LEVEL", "Level1"
        )
        self.aic_metrics = aic_metrics or os.environ.get(
            "TOKENSPEED_NPU_AIC_METRICS", "PipeUtilization"
        )
        self.keep_raw = keep_raw or os.environ.get("TOKENSPEED_NPU_KEEP_RAW") == "1"
        self._profiler_factory = profiler_factory or _default_profiler_factory
        self._analyse_fn = analyse_fn or _default_analyse_fn

        self._active = False
        self._profiler: Any | None = None
        self._raw_root: Path | None = None
        self._window_counter = 0
        self._next_ext_id = 1
        self._replays: list[dict[str, Any]] = []
        self._pending_eager: list[tuple[ProfileSession, _NpuEagerObserver]] = []
        self._eager_sessions: list[dict[str, Any]] = []
        self._export_thread: threading.Thread | None = None
        self._export_result: dict[str, Any] | None = None
        self._export_error: BaseException | None = None
        self._metadata_lock = threading.Lock()
        self._outstanding_replays: dict[str, dict[str, Any]] = {}

    def set_hardware(self, hardware: HardwareProfile) -> None:
        self.hardware = hardware

    def on_capture_begin(self) -> None:
        """No-op: keep NPUGraph capture 100% free of aclprof / MSTX intrusion."""

    def on_capture_complete(self) -> None:
        """Ensure no profiler session remains active after capture."""
        if self._active:
            self.abort()

    def make_capture(
        self,
        *,
        session: ProfileSession,
        costs: CostRegistry,
        hardware: HardwareProfile,
        capture_id: str,
        graph_key: tuple,
        max_metadata_bytes: int,
        max_scopes: int,
        metadata: dict[str, Any],
        modules: list,
    ) -> NpuGraphCapture:
        return NpuGraphCapture(
            session=session,
            costs=costs,
            hardware=hardware,
            capture_id=capture_id,
            graph_key=graph_key,
            max_metadata_bytes=max_metadata_bytes,
            max_scopes=max_scopes,
            metadata=metadata,
            modules=modules,
        )

    def calibrate_graph(
        self,
        capture: NpuGraphCapture,
        *,
        run_eager: Callable[[], Any],
        replay_graph: Callable[[], Any],
        synchronize: Callable[[], None],
    ) -> NpuTaskMap:
        """Run one-shot post-capture calibration and finalize aclprof before serving."""
        if capture.report is None:
            raise RuntimeError("Cannot calibrate NPUGraph before capture completes")
        base_dir = self._output_dir or Path.cwd()
        cal_root = base_dir / f".npu_aclprof_cal_r{self.rank}_{int(time.time_ns())}"
        cal_root.mkdir(parents=True, exist_ok=True)
        prof = self._profiler_factory(
            raw_dir=cal_root,
            worker_name=f"cal-r{self.rank}",
            profiler_level="Level1",
            aic_metrics="AiCoreNone",
        )
        cal_session = ProfileSession(
            run_id=capture.session.run_id,
            model_id=capture.session.model_id,
            rank=self.rank,
            backend="torch",
            max_metadata_bytes=self.max_metadata_bytes,
        )
        synchronize()
        prof.start()
        try:
            with ExitStack() as stack:
                stack.enter_context(cal_session.watch_module_hierarchy(capture.modules))
                stack.enter_context(
                    cal_session.iteration(iter_id=0, metadata=capture.metadata)
                )
                with torch.profiler.record_function(CAL_EAGER_MARKER):
                    run_eager()
            synchronize()
            with torch.profiler.record_function(CAL_REPLAY_MARKER):
                replay_graph()
            synchronize()
        finally:
            prof.stop()

        try:
            raw_pt = _locate_ascend_pt_dir(cal_root, prof)
            if raw_pt is None:
                raise RuntimeError(
                    f"Ascend calibration produced no raw profile directory under {cal_root}"
                )
            parsed_dir = self._analyse_fn(raw_pt)
            cal_parsed = parse_ascend_profiler_output(parsed_dir)
            task_map = build_npu_task_map(capture.report, cal_parsed)
            capture.task_map = task_map
            capture.report["npu_task_map"] = task_map.to_dict()
            return task_map
        finally:
            if not self.keep_raw:
                shutil.rmtree(cal_root, ignore_errors=True)

    def start(self) -> None:
        self.wait_export()
        if self._active:
            raise RuntimeError("NPU aclprof utilization window is already active")
        self._reset_window_state()
        self._window_counter += 1
        base_dir = self._output_dir or Path.cwd()
        raw_root = (
            base_dir
            / f".npu_aclprof_raw_r{self.rank}_w{self._window_counter}_{int(time.time_ns())}"
        )
        raw_root.mkdir(parents=True, exist_ok=True)
        prof = self._profiler_factory(
            raw_dir=raw_root,
            worker_name=f"win-r{self.rank}-w{self._window_counter}",
            profiler_level=self.profiler_level,
            aic_metrics=self.aic_metrics,
        )
        prof.start()
        self._profiler = prof
        self._raw_root = raw_root
        self._active = True

    def abort(self) -> None:
        prof, self._profiler = self._profiler, None
        raw_root, self._raw_root = self._raw_root, None
        self._active = False
        if prof is not None:
            try:
                prof.stop()
            except Exception:
                pass
        for _, obs in self._pending_eager:
            obs.discard()
        self._reset_window_state()
        if raw_root is not None and not self.keep_raw:
            shutil.rmtree(raw_root, ignore_errors=True)

    def wait_export(self) -> dict[str, Any] | None:
        thread = self._export_thread
        if thread is not None:
            thread.join()
            self._export_thread = None
        if self._export_error is not None:
            err, self._export_error = self._export_error, None
            raise err
        return self._export_result

    def make_eager_observer(
        self, *, max_metadata_bytes: int | None = None
    ) -> _NpuEagerObserver:
        return _NpuEagerObserver(
            max_metadata_bytes=(
                max_metadata_bytes
                if max_metadata_bytes is not None
                else self.max_metadata_bytes
            )
        )

    def register_pending_eager(
        self, session: ProfileSession, observer: _NpuEagerObserver
    ) -> None:
        self._pending_eager.append((session, observer))

    def finalize_replay_metadata(self, step_id: str) -> None:
        with self._metadata_lock:
            replay = self._outstanding_replays.pop(step_id, None)
        if replay is None:
            return
        self._resolve_replay_seq_lens(replay)

    @staticmethod
    def _resolve_replay_seq_lens(replay: dict[str, Any]) -> None:
        host_buf = replay.get("seq_lens_buf")
        if host_buf is None:
            return
        ev = replay.get("seq_lens_event")
        if ev is not None:
            ev.synchronize()
        replay["geometry"]["step_seq_lens"] = [int(v) for v in host_buf.tolist()]
        replay["seq_lens_buf"] = None
        replay["seq_lens_event"] = None

    @contextmanager
    def replay_scope(
        self,
        *,
        step_id: str,
        iter_id: int,
        capture: Any,
        geometry: dict[str, Any] | None = None,
        seq_lens: Any = None,
    ) -> Iterator[None]:
        if not self._active:
            yield
            return
        ext_id = self._next_ext_id
        self._next_ext_id += 1
        marker = f"{REPLAY_MARKER_PREFIX}{ext_id}"
        geom_copy = dict(geometry) if geometry is not None else {}

        # Copy dynamic seq_lens asynchronously outside the graph (zero host sync).
        seq_lens_buf = None
        seq_lens_ev = None
        if isinstance(seq_lens, torch.Tensor) and seq_lens.numel() > 0:
            flat = seq_lens.detach().reshape(-1)
            if flat.device.type == "cpu":
                geom_copy["step_seq_lens"] = [int(v) for v in flat.tolist()]
            else:
                seq_lens_buf = torch.empty_like(flat, device="cpu", pin_memory=True)
                if flat.device.type == "npu" and hasattr(torch, "npu"):
                    stream = torch.npu.current_stream(flat.device)
                    seq_lens_buf.copy_(flat, non_blocking=True)
                    flat.record_stream(stream)
                    seq_lens_ev = torch.npu.Event()
                    seq_lens_ev.record(stream)
                else:
                    seq_lens_buf.copy_(flat, non_blocking=True)

        cpu_start_ns = time.time_ns()
        with torch.profiler.record_function(marker):
            yield
        cpu_end_ns = time.time_ns()

        replay = {
            "ext_id": ext_id,
            "marker": marker,
            "step_id": step_id,
            "iter_id": iter_id,
            "capture_report": getattr(capture, "report", None),
            "task_map": getattr(capture, "task_map", None),
            "geometry": geom_copy,
            "seq_lens_buf": seq_lens_buf,
            "seq_lens_event": seq_lens_ev,
            "cpu_start_ns": cpu_start_ns,
            "cpu_end_ns": cpu_end_ns,
        }
        self._replays.append(replay)
        if seq_lens_buf is not None:
            with self._metadata_lock:
                self._outstanding_replays[step_id] = replay

    def _reset_window_state(self) -> None:
        self._replays.clear()
        self._pending_eager.clear()
        self._eager_sessions.clear()
        with self._metadata_lock:
            self._outstanding_replays.clear()

    def _flush_window_snapshot(self) -> dict[str, Any]:
        prof, self._profiler = self._profiler, None
        raw_root, self._raw_root = self._raw_root, None
        self._active = False
        raw_pt: Path | None = None
        if prof is not None:
            prof.stop()
            if raw_root is not None:
                raw_pt = _locate_ascend_pt_dir(raw_root, prof)

        for session, observer in self._pending_eager:
            observer.resolve_pending()
            if session.ops or session.layers:
                erep = session.report(costs=self.costs)
                if getattr(observer, "scopes", None):
                    erep["eager_scopes"] = list(observer.scopes)
                self._eager_sessions.append(erep)
        self._pending_eager.clear()

        for replay in self._replays:
            self._resolve_replay_seq_lens(replay)
        snapshot = {
            "raw_root": raw_root,
            "raw_pt": raw_pt,
            "replays": list(self._replays),
            "eager_sessions": list(self._eager_sessions),
        }
        self._reset_window_state()
        return snapshot

    def stop_and_export(
        self,
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
        async_export: bool = False,
    ) -> dict[str, Any] | None:
        """Finalize ``aclprof`` immediately (analyse_flag=False), export sync or async."""
        self.wait_export()
        snapshot = self._flush_window_snapshot()
        if async_export:
            self._export_result = None
            self._export_error = None

            def _worker() -> None:
                try:
                    self._export_result = self._build_and_write_export(
                        snapshot, trace_path=trace_path, summary_path=summary_path
                    )
                except BaseException as exc:
                    self._export_error = exc

            thread = threading.Thread(
                target=_worker,
                name=f"tokenspeed-npu-aclprof-export-r{self.rank}",
                daemon=True,
            )
            self._export_thread = thread
            thread.start()
            return None
        result = self._build_and_write_export(
            snapshot, trace_path=trace_path, summary_path=summary_path
        )
        self._export_result = result
        return result

    def _attribute_replay_events(
        self,
        replay: dict[str, Any],
        replay_kernels: list[NpuKernelEvent],
    ) -> tuple[
        dict[str, list[NpuKernelEvent]],
        set[int],
        str,
        list[NpuKernelEvent],
    ]:
        task_map: NpuTaskMap | None = replay.get("task_map")
        op_events: dict[str, list[NpuKernelEvent]] = defaultdict(list)
        covered_ids: set[int] = set()
        unmatched: list[NpuKernelEvent] = []
        if task_map is None:
            return {}, set(), "layer_only", list(replay_kernels)

        remaining: list[NpuKernelEvent] = []
        for k in replay_kernels:
            owner = task_map.task_to_op.get(k.task_key())
            if owner is not None:
                op_events[owner].append(k)
                covered_ids.add(id(k))
            else:
                remaining.append(k)

        # Fallback by deterministic normalized signature queue if graph.update
        # shifted a Task ID without altering kernel order.
        if remaining and task_map.ordered_signature_map:
            sig_queues: dict[tuple[str, str], deque[str]] = defaultdict(deque)
            for norm_name, op_type, owner in task_map.ordered_signature_map:
                sig_queues[(norm_name, op_type)].append(owner)
            for k in remaining:
                q = sig_queues.get((k.normalized_name, k.op_type))
                if q:
                    owner = q.popleft()
                    op_events[owner].append(k)
                    covered_ids.add(id(k))
                else:
                    unmatched.append(k)
        else:
            unmatched = remaining

        return dict(op_events), covered_ids, task_map.attribution_granularity, unmatched

    def _build_and_write_export(
        self,
        snapshot: dict[str, Any],
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
    ) -> dict[str, Any]:
        raw_root: Path | None = snapshot["raw_root"]
        raw_pt: Path | None = snapshot["raw_pt"]
        replays: list[dict[str, Any]] = snapshot["replays"]
        eager_sessions: list[dict[str, Any]] = snapshot["eager_sessions"]

        try:
            if raw_pt is not None:
                parsed_dir = self._analyse_fn(raw_pt)
                parsed = parse_ascend_profiler_output(parsed_dir)
            else:
                parsed = AscendParsedTrace([], [], [], [], [], {})
        finally:
            if raw_root is not None and not self.keep_raw:
                shutil.rmtree(raw_root, ignore_errors=True)

        return self.export_from_parsed(
            parsed,
            replays=replays,
            eager_sessions=eager_sessions,
            trace_path=trace_path,
            summary_path=summary_path,
        )

    def export_from_parsed(
        self,
        parsed: AscendParsedTrace,
        *,
        replays: list[dict[str, Any]],
        eager_sessions: list[dict[str, Any]],
        trace_path: str | Path,
        summary_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Attribute a parsed Ascend trace to Op/Layer/Model scopes and write outputs."""
        all_rows: list[dict[str, Any]] = []
        tokenspeed_events: list[dict[str, Any]] = []
        replay_cpu_events: list[dict[str, Any]] = []
        covered_event_ids: set[int] = set()
        uncovered_kernels: list[dict[str, Any]] = []
        reported_uncovered_ids: set[int] = set()

        all_ts = [k.start_ns for k in parsed.kernels] + [
            r["cpu_start_ns"] for r in replays
        ]
        t0_ns = min(all_ts) if all_ts else 0

        def _x_event(
            cat: str,
            name: str,
            pid: str,
            tid: str,
            start_ns: int,
            end_ns: int,
            args: dict[str, Any],
            *,
            min_dur: float = 0.001,
        ) -> dict[str, Any]:
            return {
                "ph": "X",
                "cat": cat,
                "name": name,
                "pid": pid,
                "tid": tid,
                "ts": (start_ns - t0_ns) / 1000.0,
                "dur": max(min_dur, (end_ns - start_ns) / 1000.0),
                "args": args,
            }

        def _make_scope_timing(
            lbl: str,
            evs_for_scope: list[NpuKernelEvent],
            scope_spans: dict[str, tuple[int, int, int]],
            *,
            granularity: str,
            empty_reason: str,
        ) -> ScopeTiming:
            ivs = [(e.start_ns, e.end_ns) for e in evs_for_scope]
            merged = _merged_span(ivs)
            if merged is None:
                return ScopeTiming(
                    lbl,
                    0,
                    0,
                    0,
                    unavailable_reason=empty_reason,
                    attribution_granularity=granularity,
                )
            s_ns, e_ns, active_ns = merged
            scope_spans[lbl] = (s_ns, e_ns, active_ns)
            gpu_ev_dicts = tuple(e.to_gpu_event_dict() for e in evs_for_scope)
            return ScopeTiming(
                lbl,
                s_ns,
                e_ns,
                float(e_ns - s_ns),
                concurrent_overlap_ns=compute_concurrent_overlap_ns(list(gpu_ev_dicts)),
                gpu_events=gpu_ev_dicts,
                attribution_granularity=granularity,
                hardware_pmu=_aggregate_hardware_pmu(evs_for_scope),
            )

        def _emit_scope_rows(
            rows: list[dict[str, Any]],
            scope_spans: dict[str, tuple[int, int, int]],
            *,
            mode: str,
            step_id: str | None = None,
        ) -> None:
            for row in rows:
                if step_id is not None:
                    row["step_id"] = step_id
                row["execution_mode"] = mode
                lbl = row["trace_label"]
                if lbl in scope_spans:
                    row["gpu_active_ns"] = scope_spans[lbl][2]
                all_rows.append(row)
                if lbl not in scope_spans:
                    continue
                s_ns, e_ns, _ = scope_spans[lbl]
                tid = (
                    "Model"
                    if row["kind"] == "layer" and row["layer_id"] is None
                    else ("Layer" if row["kind"] == "layer" else "Op")
                )
                extra: dict[str, Any] = {"execution_mode": mode}
                if step_id is not None:
                    extra["step_id"] = step_id
                tokenspeed_events.append(
                    _x_event(
                        "tokenspeed",
                        row["nvtx_label"],
                        f"Rank {self.rank} TokenSpeed",
                        tid,
                        s_ns,
                        e_ns,
                        {**_torch_trace_args(row), **extra},
                    )
                )

        # 1. Match segmented graph replay chunks to recorded replay_scope() calls.
        raw_chunks = segment_graph_replays(parsed)
        chunk_by_marker: dict[str, list[NpuKernelEvent]] = {}
        chunks_by_model: dict[int, deque[list[NpuKernelEvent]]] = defaultdict(deque)
        unmatched_chunks: deque[list[NpuKernelEvent]] = deque()
        for m_exec, bucket in raw_chunks:
            if not bucket:
                continue
            marker = _enclosing_replay_marker(parsed, m_exec)
            if marker is not None and marker not in chunk_by_marker:
                chunk_by_marker[marker] = bucket
            else:
                chunk_mid = (
                    m_exec.model_id
                    if m_exec is not None
                    else next(
                        (k.model_id for k in bucket if k.model_id != EAGER_MODEL_ID),
                        bucket[0].model_id,
                    )
                )
                chunks_by_model[chunk_mid].append(bucket)
                unmatched_chunks.append(bucket)

        for replay in replays:
            cap = replay.get("capture_report")
            if cap is None:
                continue
            task_map: NpuTaskMap | None = replay.get("task_map")
            replay_evs = chunk_by_marker.pop(replay["marker"], None)
            if replay_evs is None and task_map is not None:
                q = chunks_by_model.get(task_map.model_id)
                if q:
                    replay_evs = q.popleft()
            if replay_evs is None and unmatched_chunks:
                replay_evs = unmatched_chunks.popleft()
            replay_evs = replay_evs or []

            step_iter = replay["iter_id"]
            replay_cpu_events.append(
                _x_event(
                    "cpu_op",
                    f"aclmdlRIExecuteAsync | {replay['step_id']}",
                    f"Rank {self.rank} CPU",
                    "Graph Replay",
                    replay["cpu_start_ns"],
                    replay["cpu_end_ns"],
                    {
                        "step_id": replay["step_id"],
                        "iter_id": step_iter,
                        "npu_events": len(replay_evs),
                        **(replay.get("geometry") or {}),
                    },
                    min_dur=0.0,
                )
            )

            replay_geom = replay.get("geometry") or {}
            padded_batch = replay_geom.get("padded_batch_size")
            if type(padded_batch) is not int:
                padded_batch = (cap.get("graph_capture") or {}).get("batch_size")
            live_batch = replay_geom.get("batch_size")
            padded_replay = (
                (
                    type(padded_batch) is int
                    and type(live_batch) is int
                    and live_batch != padded_batch
                )
                or bool(replay_geom.get("query_shard"))
                or bool(replay_geom.get("query_sharded"))
            )
            step_ops = []
            for op in cap["ops"]:
                op_copy = dict(op)
                op_copy["iter_id"] = step_iter
                if replay_geom:
                    sa = dict(op.get("scalar_args") or {})
                    if live_batch is not None:
                        sa["logical_batch"] = live_batch
                    if replay_geom.get("query_width") is not None:
                        sa["query_width"] = replay_geom["query_width"]
                    if replay_geom.get("step_seq_lens") is not None:
                        sa["step_seq_lens"] = list(replay_geom["step_seq_lens"])
                    op_copy["scalar_args"] = sa
                step_ops.append(op_copy)
            step_layers = [{**ly, "iter_id": step_iter} for ly in cap["layers"]]
            step_report = {**cap, "ops": step_ops, "layers": step_layers}
            step_report["analysis"] = self.costs.analyze_recorded(step_report)
            if padded_replay:
                for entry in step_report["analysis"]["ops"]:
                    if entry.get("cost") is not None:
                        entry["cost"] = None
                        entry["missing_reason"] = (
                            "padded or query-sharded graph replay cannot separate live rows from bucket capacity"
                        )

            op_evs, cov_ids, granularity, rem_unmatched = self._attribute_replay_events(
                replay, replay_evs
            )
            covered_event_ids.update(cov_ids)
            for uk in rem_unmatched:
                reported_uncovered_ids.add(id(uk))
                uncovered_kernels.append(
                    {
                        "name": uk.name,
                        "device": uk.device_id,
                        "stream": uk.stream_id,
                        "model_id": uk.model_id,
                        "task_id": uk.task_id,
                        "gpu_duration_ns": uk.duration_ns,
                    }
                )

            graph_scopes_raw = cap.get("graph_scopes", ())
            gs_id_to_label = {
                s["scope_id"]: s["trace_label"]
                for s in graph_scopes_raw
                if "scope_id" in s
            }
            gs_children: dict[int, list[int]] = defaultdict(list)
            for s in graph_scopes_raw:
                pid = s.get("parent_scope_id")
                if pid is not None and "scope_id" in s:
                    gs_children[pid].append(s["scope_id"])
            op_labels = {op["trace_label"] for op in step_ops}
            graph_descendants = {
                s["trace_label"]: _descendant_ops(
                    s["scope_id"], gs_children, gs_id_to_label, op_labels
                )
                for s in graph_scopes_raw
                if "scope_id" in s
            }

            op_evs_eff = {
                lbl: _filter_aux_aicpu_coordinators(evs)
                for lbl, evs in op_evs.items()
            }
            timings: list[ScopeTiming] = []
            scope_spans: dict[str, tuple[int, int, int]] = {}
            for op in step_ops:
                lbl = op["trace_label"]
                evs_for_scope = op_evs_eff.get(lbl, [])
                timings.append(
                    _make_scope_timing(
                        lbl,
                        evs_for_scope,
                        scope_spans,
                        granularity=granularity,
                        empty_reason="no NPU task matched calibrated npu_task_map",
                    )
                )
            for ly in step_layers:
                lbl = ly["trace_label"]
                desc = graph_descendants.get(lbl, ())
                evs_for_scope: list[NpuKernelEvent] = []
                seen_ev: set[int] = set()
                for op_lbl in desc:
                    for ev in op_evs_eff.get(op_lbl, ()):
                        if id(ev) not in seen_ev:
                            seen_ev.add(id(ev))
                            evs_for_scope.append(ev)
                # Root Model scope degrades cleanly to all replay tasks when layer_only.
                if not evs_for_scope and ly.get("layer_id") is None and replay_evs:
                    evs_for_scope = list(replay_evs)
                timings.append(
                    _make_scope_timing(
                        lbl,
                        evs_for_scope,
                        scope_spans,
                        granularity=granularity,
                        empty_reason="no NPU task matched layer descendants",
                    )
                )

            rows = analyze_utilization(
                step_report, timings, self.hardware, descendant_ops=graph_descendants
            )
            _emit_scope_rows(
                rows, scope_spans, mode="npu_graph_replay", step_id=replay["step_id"]
            )

        # 2. Attribute eager sessions recorded in the same aclprof window.
        eager_spans: list[tuple[int, int]] = []
        for erep in eager_sessions:
            e_op_labels = {op["trace_label"] for op in erep["ops"]}
            eager_op_evs = attribute_eager_kernels(parsed, e_op_labels)
            for ev_list in eager_op_evs.values():
                covered_event_ids.update(id(e) for e in ev_list)
            eager_op_evs_eff = {
                lbl: _filter_aux_aicpu_coordinators(evs)
                for lbl, evs in eager_op_evs.items()
            }
            session_evs: list[NpuKernelEvent] = [
                e for ev_list in eager_op_evs_eff.values() for e in ev_list
            ]
            if session_evs:
                eager_spans.append(
                    (
                        min(e.start_ns for e in session_evs),
                        max(e.end_ns for e in session_evs),
                    )
                )

            # Map layer/model -> descendant ops using the recorded eager scope tree
            # (separating target vs draft models cleanly); fall back to
            # (iter_id, layer_id, occurrence) only for fixtures without eager_scopes.
            layer_desc: dict[str, list[str]] = {}
            eager_scopes_raw = erep.get("eager_scopes") or ()
            if eager_scopes_raw:
                es_id_to_label = {
                    s["scope_id"]: s["trace_label"]
                    for s in eager_scopes_raw
                    if "scope_id" in s
                }
                es_children: dict[int, list[int]] = defaultdict(list)
                for s in eager_scopes_raw:
                    pid = s.get("parent_scope_id")
                    if pid is not None and "scope_id" in s:
                        es_children[pid].append(s["scope_id"])
                for s in eager_scopes_raw:
                    if "scope_id" in s:
                        layer_desc[s["trace_label"]] = _descendant_ops(
                            s["scope_id"], es_children, es_id_to_label, e_op_labels
                        )
            for ly in erep["layers"]:
                ly_lbl = ly["trace_label"]
                if ly_lbl in layer_desc:
                    continue
                if ly.get("layer_id") is None:
                    layer_desc[ly_lbl] = [
                        op["trace_label"]
                        for op in erep["ops"]
                        if op.get("iter_id") == ly.get("iter_id")
                    ]
                else:
                    layer_desc[ly_lbl] = [
                        op["trace_label"]
                        for op in erep["ops"]
                        if op.get("iter_id") == ly.get("iter_id")
                        and op.get("layer_id") == ly.get("layer_id")
                        and op.get("occurrence") == ly.get("occurrence")
                    ]

            timings = []
            scope_spans = {}
            for op in erep["ops"]:
                lbl = op["trace_label"]
                timings.append(
                    _make_scope_timing(
                        lbl,
                        eager_op_evs_eff.get(lbl, []),
                        scope_spans,
                        granularity="op_and_layer",
                        empty_reason="no NPU eager task matched record_function scope",
                    )
                )
            for ly in erep["layers"]:
                lbl = ly["trace_label"]
                evs_for_scope = [
                    ev
                    for op_lbl in layer_desc.get(lbl, ())
                    for ev in eager_op_evs_eff.get(op_lbl, ())
                ]
                timings.append(
                    _make_scope_timing(
                        lbl,
                        evs_for_scope,
                        scope_spans,
                        granularity="op_and_layer",
                        empty_reason="no NPU eager task matched layer scope",
                    )
                )
            rows = analyze_utilization(
                erep, timings, self.hardware, descendant_ops=layer_desc
            )
            _emit_scope_rows(rows, scope_spans, mode="eager")

        # Report eager kernels that executed inside recorded eager step spans
        # but were not attributed to any OpProfile scope (exposes uninstrumented ops).
        if eager_spans:
            for k in parsed.kernels:
                if (
                    k.model_id != EAGER_MODEL_ID
                    or id(k) in covered_event_ids
                    or id(k) in reported_uncovered_ids
                ):
                    continue
                if any(s_ns <= k.start_ns and k.end_ns <= e_ns for s_ns, e_ns in eager_spans):
                    reported_uncovered_ids.add(id(k))
                    uncovered_kernels.append(
                        {
                            "name": k.name,
                            "device": k.device_id,
                            "stream": k.stream_id,
                            "model_id": k.model_id,
                            "task_id": k.task_id,
                            "gpu_duration_ns": k.duration_ns,
                        }
                    )

        # 3. Export Perfetto Chrome trace + utilization summary JSON.
        trace_events: list[dict[str, Any]] = []
        for k in parsed.kernels:
            ev_dict = k.to_gpu_event_dict()
            trace_events.append(
                _x_event(
                    ev_dict["cat"],
                    k.name,
                    f"Rank {self.rank} NPU {k.device_id}",
                    f"stream {k.stream_id}",
                    k.start_ns,
                    k.end_ns,
                    ev_dict["args"],
                )
            )
        trace_events.extend(tokenspeed_events)
        trace_events.extend(replay_cpu_events)

        trace_obj = {
            "schemaVersion": 1,
            "displayTimeUnit": "ms",
            "traceEvents": trace_events,
        }
        out_trace = Path(trace_path)
        out_trace.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(trace_obj, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        summary = {
            "schema": "tokenspeed.npu_aclprof_utilization/v1",
            "run_id": self.run_id,
            "rank": self.rank,
            "hardware": asdict(self.hardware),
            "trace": str(out_trace),
            "replays": len(replays),
            "npu_events": len(parsed.kernels),
            "observer_overhead_count": 0,
            "observer_overhead_ns": 0,
            "uncovered_kernel_count": len(uncovered_kernels),
            "uncovered_gpu_duration_ns": sum(
                k["gpu_duration_ns"] for k in uncovered_kernels
            ),
            "uncovered_kernels": uncovered_kernels,
            "scopes": all_rows,
        }
        created: list[Path] = []
        try:
            with out_trace.open("xb") as raw_fp:
                created.append(out_trace)
                if out_trace.suffix == ".gz":
                    with gzip.GzipFile(fileobj=raw_fp, mode="wb") as gz:
                        gz.write(payload)
                else:
                    raw_fp.write(payload)
            if summary_path is not None:
                out_sum = Path(summary_path)
                out_sum.parent.mkdir(parents=True, exist_ok=True)
                with out_sum.open("x", encoding="utf-8") as sum_fp:
                    created.append(out_sum)
                    sum_fp.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        except BaseException:
            for p in created:
                p.unlink(missing_ok=True)
            raise
        return summary
