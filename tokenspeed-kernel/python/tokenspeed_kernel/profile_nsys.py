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

"""Join recorded op costs to GPU timestamps exported by Nsight Systems."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import re
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from tokenspeed_kernel.op_profile import CostRegistry
from tokenspeed_kernel.profile_costs import _eager_host_control_input, launch_signature
from tokenspeed_kernel.profile_native_report import (
    export_sqlite,
    file_source,
    fingerprint_file,
    open_trace,
)
from tokenspeed_kernel.profile_nvtx import PROFILE_METADATA_COPY_LABEL
from tokenspeed_kernel.profile_torch import annotate_torch_trace as annotate_torch_trace
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    analyze_utilization,
    hardware_for_analysis,
    integer,
    scope_records,
)


def _read_projection(path: Path) -> dict[int, dict[str, str]]:
    """Index the official projection CSV by its Nsight range ID."""
    projected = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            range_id = int(row["RangeId"])
            if range_id in projected:
                raise ValueError("Duplicate Nsight projection range")
            projected[range_id] = row
    return projected


def _read_nvtx_ranges(
    database: Path,
    *,
    capture: dict[str, Any],
    scopes: dict[int | str, dict],
    payload_type: str | None,
) -> dict[int | str, sqlite3.Row]:
    """Read this session's ranges, excluding other processes and threads."""
    ranges = {}
    labels = {scope["nvtx_label"] for scope in scopes.values()}
    process_id = capture.get("process_id")
    payload_column = {"int64": "n.int64Value", "uint64": "n.uint64Value", None: "NULL"}[
        payload_type
    ]
    with open_trace(database) as db:
        domain_join = signed_range = ""
        if payload_type == "int64":
            if type(process_id) is not int or not 0 < process_id < (1 << 24):
                raise ValueError("Signed TokenSpeed NVTX capture requires an exact PID")
            columns = {
                column[1] for column in db.execute("PRAGMA table_info(NVTX_EVENTS)")
            }
            if not {"domainId", "eventType", "int64Value"} <= columns:
                raise ValueError(
                    "Signed NVTX export lacks TokenSpeed domain or push/pop evidence"
                )
            # Domain IDs are process-local. Use the full packed process key
            # for the declaration, including any Nsight namespace bits.
            domain_join = """
            JOIN (
                SELECT d.domainId, (d.globalTid >> 24) AS process_key
                FROM NVTX_EVENTS d LEFT JOIN StringIds ds ON d.textId = ds.id
                WHERE d.eventType = 75
                GROUP BY d.domainId, process_key
                HAVING COUNT(*) = 1 AND MAX(COALESCE(ds.value, d.text)) = 'TokenSpeed'
            ) domains ON domains.domainId = n.domainId
                      AND domains.process_key = (n.globalTid >> 24)
            """
            signed_range = """
                AND n.eventType = 59
                AND typeof(n.start) = 'integer' AND typeof(n.end) = 'integer'
                AND n.end >= n.start
                AND (n.endGlobalTid IS NULL OR n.endGlobalTid = n.globalTid)
            """
        # Nsight packs PID/TID into 24-bit fields within globalTid.
        for row in db.execute(
            f"""
            SELECT n.rowid AS range_id, n.start, n.end, n.globalTid, n.endGlobalTid,
                   ((n.globalTid >> 24) & 0xFFFFFF) AS pid,
                   COALESCE(s.value, n.text) AS nvtx_label,
                   {payload_column} AS nvtx_id
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            {domain_join}
            WHERE (n.globalTid & 0xFFFFFF) = ?
              AND (? IS NULL OR ((n.globalTid >> 24) & 0xFFFFFF) = ?)
            {signed_range}
            """,
            (capture["thread_id"], process_id, process_id),
        ):
            label = row["nvtx_label"]
            if label not in labels:
                continue
            scope_id = label
            if payload_type is not None:
                scope_id = row["nvtx_id"]
                if type(scope_id) is not int:
                    continue
                # SQLite stores the unsigned payload's bits in a signed INTEGER.
                if payload_type == "uint64" and scope_id < 0:
                    scope_id += 1 << 64
            if scope_id not in scopes:
                continue
            if scope_id in ranges:
                raise ValueError(f"Ambiguous NVTX range for {label}")
            if (
                row["end"] is None
                or row["end"] < row["start"]
                or row["endGlobalTid"] not in (None, row["globalTid"])
            ):
                raise ValueError(f"Incomplete or cross-thread NVTX range for {label}")
            ranges[scope_id] = row
    return ranges


def _join_nsight_projection(
    report: dict[str, Any], *, database: Path, projection: Path, observers=()
) -> tuple[list[ScopeTiming], dict[str, dict[str, Any]]]:
    """Join signed/legacy NVTX identities to original native scope boundaries."""
    capture = report["device_analysis"]
    recorded = [*capture["scopes"], *observers]
    if len({scope["trace_label"] for scope in recorded}) != len(recorded):
        raise ValueError("Duplicate metadata scope identity")
    # Python NVTX uses signed payloads. C sidecars have unsigned IDs and no type.
    # The oldest captures identify ranges by unique labels.
    payload_type = capture.get("nvtx_payload_type")
    if payload_type is None and any("nvtx_id" in scope for scope in recorded):
        payload_type = "uint64"
    if payload_type not in (None, "int64", "uint64"):
        raise ValueError(f"Unsupported NVTX payload type: {payload_type!r}")
    identity_field = "nvtx_label"
    if payload_type is not None:
        limit = 1 << (63 if payload_type == "int64" else 64)
        if any(
            type(scope.get("nvtx_id")) is not int or not 0 <= scope["nvtx_id"] < limit
            for scope in recorded
        ):
            raise ValueError(f"Expected exact {payload_type} NVTX scope IDs")
        identity_field = "nvtx_id"
    scopes = {scope[identity_field]: scope for scope in recorded}
    if len(scopes) != len(recorded):
        raise ValueError("NVTX identities must uniquely identify calls in this session")
    projected = _read_projection(projection)
    ranges = _read_nvtx_ranges(
        database, capture=capture, scopes=scopes, payload_type=payload_type
    )
    timings = []
    evidence = {}
    ops = {op["trace_label"]: op for op in report["ops"]}
    for scope_id, scope in scopes.items():
        trace_label, label = scope["trace_label"], scope["nvtx_label"]
        if scope_id not in ranges:
            detail = (
                " (expected a closed same-thread TokenSpeed push/pop range)"
                if payload_type == "int64"
                else ""
            )
            raise ValueError(f"NVTX range missing from Nsight capture: {label}{detail}")
        native = ranges[scope_id]
        if native["nvtx_label"] != label:
            raise ValueError("NVTX payload identity has an unexpected label")
        start, end = native["start"], native["end"]
        gpu = projected.get(native["range_id"])
        duration = 0
        gpu_start = None
        count = 0
        reason = "no GPU activity correlated by Nsight to this NVTX range"
        if gpu is not None:
            projection_name = gpu["Name"]
            name_matches = (
                projection_name == f"TokenSpeed:{label}"
                if payload_type == "int64"
                else projection_name.split(":", 1)[-1] == label
            )
            if (
                int(gpu["Orig Start (ns)"]) != start
                or int(gpu["Orig Duration (ns)"]) != end - start
                or int(gpu["PID"]) != native["pid"]
                or int(gpu["TID"]) != capture["thread_id"]
                or not name_matches
            ):
                raise ValueError("Nsight projection and NVTX capture do not match")
            duration = int(gpu["Projected Duration (ns)"])
            gpu_start = int(gpu["Projected Start (ns)"])
            count = int(gpu["NumGPUOps"])
            if duration <= 0 or count <= 0 or gpu_start < 0:
                raise ValueError("Invalid Nsight GPU projection")
            reason = None
            if trace_label in ops and "device" in capture:
                op = ops[trace_label]
                devices = {
                    tensor["device"]
                    for tensor in [*op["inputs"].values(), *op["outputs"].values()]
                    if tensor["device"].startswith("cuda:")
                }
                if devices != {capture["device"]}:
                    reason = "op tensor metadata does not establish work on the declared CUDA device"
        timings.append(ScopeTiming(trace_label, start, end, duration, reason))
        evidence[trace_label] = {
            "native_nvtx_label": label,
            "nsight_range_id": native["range_id"],
            "global_tid": native["globalTid"],
            "cpu_start_ns": start,
            "cpu_end_ns": end,
            "gpu_start_ns": gpu_start,
            "gpu_end_ns": None if gpu_start is None else gpu_start + duration,
            "gpu_activity_count": count,
        }
    return timings, evidence


GPU_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "memcpy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
    "CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS": "mem_decompress",
}


def engine_evidence(row, hardware, uuids, config_sha256):
    return dict(
        run_id=row["run_id"],
        rank=row["rank"],
        hardware={"device": hardware.device, "selection": hardware.selection},
        native_device_uuids=uuids,
        profile_config_sha256=config_sha256,
    )


def scope_coverage(rows, attributed, unknowns):
    """Count a scope only after its mode-specific evidence has been checked."""
    kinds, layers = set(), set()
    unknowns = set(unknowns)
    for row in rows:
        identity = row["scope_id"]
        unknowns.update(
            f"scope={identity}:{reason}" for reason in row["critical_unknowns"]
        )
        if identity in attributed:
            kind = row["kind"]
            if kind == "layer":
                if row["layer_id"] is None and row["parent_scope_id"] is None:
                    kind = "model"
                elif type(row["layer_id"]) is int:
                    layers.add(row["layer_id"])
            kinds.add(kind)
    return dict(
        scope_kinds=sorted(kinds),
        expected_scope_ids=sorted(row["scope_id"] for row in rows),
        attributed_scope_ids=sorted(attributed),
        attributed_layer_ids=sorted(layers),
        critical_unknowns=sorted(unknowns),
    )


def activity_projection(activities, *, by_correlation):
    """Nsight counts launches in eager projections and individual Graph activities."""
    start = min((a["start"] for a in activities), default=None)
    end = max((a["end"] for a in activities), default=None)
    count = (
        len({a["correlationId"] for a in activities})
        if by_correlation
        else len(activities)
    )
    return dict(gpu_start_ns=start, gpu_end_ns=end, gpu_activity_count=count)


def step_identity(row):
    return dict(
        step_id=row["step_id"],
        forward_id=row.get("forward_id"),
        capture_id=row.get("capture_id"),
    )


def union_duration(intervals):
    total = 0
    last = None
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("GPU activity ends before it starts")
        if last is None or start > last:
            last = start
        if end > last:
            total += end - last
            last = end
    return total


def index_correlations(db: sqlite3.Connection, correlations: Iterable[int]) -> None:
    """Bound SQL parameter count independently of the length of the trace."""
    db.execute(
        "CREATE TEMP TABLE IF NOT EXISTS profile_correlations(id INTEGER PRIMARY KEY)"
    )
    db.execute("DELETE FROM temp.profile_correlations")
    db.executemany(
        "INSERT OR IGNORE INTO temp.profile_correlations VALUES (?)",
        ((value,) for value in correlations if value is not None),
    )


_COMMON = ("deviceId", "contextId", "streamId")
_KERNEL = _COMMON + (
    "mangledName",
    "demangledName",
    "shortName",
    "registersPerThread",
    "staticSharedMemory",
    "dynamicSharedMemory",
    "graphId",
    "launchType",
    *(f"{dim}{axis}" for dim in ("grid", "block", "cluster") for axis in "XYZ"),
)
_MEMORY = _COMMON + (
    "bytes",
    "copyKind",
    "srcKind",
    "dstKind",
    "srcDeviceId",
    "dstDeviceId",
)


def iter_gpu_activities(db, correlations, *, pids=None, process_key=None):
    """Join runtime launches to native rows, retaining absent optional fields."""
    index_correlations(db, correlations)
    eager = process_key is not None
    if eager:
        condition, args = "globalPid=?", (process_key << 24,)
    else:
        placeholders = ",".join("?" for _ in pids)
        condition, args = f"((globalPid >> 24)&16777215) IN ({placeholders})", pids
    for table, kind in GPU_TABLES.items():
        if not eager and kind == "mem_decompress":
            continue
        columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        if not columns:
            continue
        if eager and not {"start", "end", "globalPid", "correlationId"} <= columns:
            raise ValueError(f"Eager GPU projection table lacks fields: {table}")
        node = (
            "graphNodeId"
            if not eager or "graphNodeId" in columns
            else "NULL AS graphNodeId"
        )
        fields = _KERNEL if kind == "kernel" else _MEMORY
        extra = ",".join(
            name if name in columns else f"NULL AS {name}" for name in fields
        )
        strings = (
            dict(db.execute("SELECT id,value FROM StringIds"))
            if kind == "kernel"
            else {}
        )
        for row in db.execute(
            f"""SELECT rowid AS source_rowid,start,end,{node},correlationId,globalPid,{extra}
            FROM {table} WHERE {condition}
            AND correlationId IN (SELECT id FROM temp.profile_correlations)""",
            args,
        ):
            kernel, memory = decode_activity_resources(table, fields, row[6:], strings)
            activity = dict(
                table=table,
                source_rowid=row[0],
                start=row[1],
                end=row[2],
                kernel=kernel,
                memory=memory,
            )
            yield row[5] >> 24, row[4], row[3], activity


def decode_activity_resources(table, columns, values, strings):
    """Return kernel or memory fields with absent native values kept as None."""
    data = dict(zip(columns, values, strict=True))
    kernel = memory = None
    if table == "CUPTI_ACTIVITY_KIND_KERNEL":
        for name in ("mangledName", "demangledName", "shortName"):
            value = data[name]
            data[name] = value if isinstance(value, str) else strings.get(value)
        kernel = dict(
            name=data["mangledName"],
            demangled_name=data["demangledName"],
            short_name=data["shortName"],
            grid=[data[f"grid{axis}"] for axis in "XYZ"],
            block=[data[f"block{axis}"] for axis in "XYZ"],
            cluster=[data[f"cluster{axis}"] for axis in "XYZ"],
            registers_per_thread=data["registersPerThread"],
            static_shared_memory=data["staticSharedMemory"],
            dynamic_shared_memory=data["dynamicSharedMemory"],
            device_id=data["deviceId"],
            context_id=data["contextId"],
            stream_id=data["streamId"],
            graph_id=data["graphId"],
            launch_type=data["launchType"],
        )
    else:
        memory = dict(
            bytes=data["bytes"],
            device_id=data["deviceId"],
            context_id=data["contextId"],
            stream_id=data["streamId"],
            copy_kind=data["copyKind"],
            source_kind=data["srcKind"],
            destination_kind=data["dstKind"],
            source_device_id=data["srcDeviceId"],
            destination_device_id=data["dstDeviceId"],
        )
    return kernel, memory


STEP_FIELDS = (
    "run_id",
    "rank",
    "step_id",
    "serving_step",
    "request_ids",
    "request_pool_indices",
)

STEP_SUPPORT_OPS = {"sampling.broadcast_verify", "sampling.apply_stop_conditions"}
CUPTI_MEMCPY_DTOH = 2


def merge_forward_binding(row: dict, binding: dict) -> None:
    """Resolve a late ForwardId while preserving the ready step's identity."""
    forward_id = binding.get("forward_id")
    if (
        not integer(forward_id)
        or row.get("forward_id") not in (None, forward_id)
        or any(
            row.get(key) != binding.get(key)
            for key in STEP_FIELDS
            if key in binding or row.get("eager_sidecar") is not None
        )
    ):
        raise ValueError("Late ForwardId binding mismatch")
    row["forward_id"] = forward_id


def read_eager_sidecar(row: dict, *, config_sha256: str) -> dict:
    """Validate the sidecar against the exact device-ready collector record."""
    source = row["eager_sidecar"]
    if (
        row.get("event") != "device_results_ready"
        or row.get("execution_mode") != "eager"
        or any(
            row.get(key) is not None
            for key in (
                "capture_id",
                "capture_file",
                "binary_payload",
                "metadata_lease",
                "replay_thread_id",
                "replay_stream",
                "unavailable_reason",
            )
        )
        or not integer(row.get("serving_step"))
        or type(row.get("rank")) is not int
        or row["step_id"] != f"{row['run_id']}:r{row['rank']}:s{row['serving_step']}"
        or not isinstance(row.get("request_ids"), list)
        or not row["request_ids"]
        or any(not isinstance(rid, str) or not rid for rid in row["request_ids"])
        or not isinstance(row.get("request_pool_indices"), list)
        or len(row["request_ids"]) != len(row["request_pool_indices"])
        or not all(map(integer, row["request_pool_indices"]))
        or (row.get("forward_id") is not None and not integer(row["forward_id"]))
        or not isinstance(config_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", config_sha256) is None
    ):
        raise ValueError("Invalid eager device-ready ownership")
    path = Path(source["path"]).resolve(strict=True)
    raw = path.read_bytes()
    if (
        str(path) != source["path"]
        or len(raw) != source["bytes"]
        or hashlib.sha256(raw).hexdigest() != source["sha256"]
    ):
        raise ValueError("Eager sidecar hash or size mismatch")
    report = json.loads(raw)
    identity = report["eager_step"]
    analysis = report["device_analysis"]
    scopes = analysis["scopes"]
    records = report["layers"] + report["ops"]
    if (
        report.get("schema_version") != 1
        or report.get("run_id") != f"{row['run_id']}:eager:{row['serving_step']}"
        or report.get("rank") != row["rank"]
        or identity.get("schema") != "tokenspeed.profile_eager_step/v1"
        or any(identity.get(key) != row.get(key) for key in STEP_FIELDS)
        or identity.get("profile_config_sha256") != config_sha256
        or identity.get("forward_id") not in (None, row.get("forward_id"))
        or analysis.get("timing_kind") != "pending_nsight"
        or analysis.get("nvtx_payload_type") != "int64"
        or not integer(analysis.get("process_id"), minimum=1)
        or analysis["process_id"] != row.get("process_id")
        or not integer(analysis.get("thread_id"), minimum=1)
        or not scopes
        or len(scopes) != len(records)
        or {scope["trace_label"] for scope in scopes}
        != {record["trace_label"] for record in records}
        or any(record["iter_id"] != row["serving_step"] for record in records)
        or any(
            type(scope.get("nvtx_id")) is not int or not 0 <= scope["nvtx_id"] < 1 << 63
            for scope in scopes
        )
        or len({scope["nvtx_id"] for scope in scopes}) != len(scopes)
    ):
        raise ValueError("Eager sidecar run/rank/step/config/payload identity mismatch")
    observer_scopes = analysis.get("metadata_copy_scopes", [])
    if not isinstance(observer_scopes, list) or any(
        not isinstance(scope, dict)
        or scope.get("nvtx_label") != PROFILE_METADATA_COPY_LABEL
        or type(scope.get("nvtx_id")) is not int
        or not 0 <= scope["nvtx_id"] < 1 << 63
        or scope.get("trace_label") != f"profiler.metadata_copy/{scope['nvtx_id']}"
        or not integer(scope.get("bytes"), minimum=1)
        for scope in observer_scopes
    ):
        raise ValueError("Invalid eager integer metadata copy scopes")
    if observer_scopes and (
        len({scope["nvtx_id"] for scope in scopes + observer_scopes})
        != len(scopes) + len(observer_scopes)
        or type(analysis.get("metadata_snapshot_bytes")) is not int
        or sum(scope["bytes"] for scope in observer_scopes)
        > analysis["metadata_snapshot_bytes"]
    ):
        raise ValueError("Eager metadata copy scope identity or size mismatch")
    return report


def _activity_rows(db, ranges, global_tid):
    # Match the Nsight GPU projection contract for enclosed same-thread Runtime
    # calls. Match globalPid with the entire packed process key.
    start = min(item["cpu_start_ns"] for item in ranges)
    end = max(item["cpu_end_ns"] for item in ranges)
    launches = {}
    for row in db.execute(
        """
        SELECT r.correlationId, r.start, r.end, s.value AS name, r.rowid AS runtime_rowid
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON r.nameId=s.id
        WHERE r.globalTid=? AND r.start>=? AND r.end<=? AND r.callchainId IS NULL
          AND r.correlationId IS NOT NULL
        """,
        (global_tid, start, end),
    ):
        launches.setdefault(row["correlationId"], []).append(tuple(row)[1:])
    process_key = global_tid >> 24
    activities = []
    for _, correlation, node, item in iter_gpu_activities(
        db, launches, process_key=process_key
    ):
        entries = launches[correlation]
        if len(entries) != 1:
            raise ValueError("Ambiguous eager runtime correlation")
        cpu_start, cpu_end, name, runtime_rowid = entries[0]
        if (
            type(item["start"]) is not int
            or type(item["end"]) is not int
            or item["end"] <= item["start"]
            or node not in (None, 0)
            or not isinstance(name, str)
            or name.startswith("cudaGraphLaunch")
        ):
            raise ValueError("Invalid or graph-owned eager GPU activity")
        resource = item["kernel"] or item["memory"]
        item.update(
            correlationId=correlation,
            kind=GPU_TABLES[item["table"]],
            process_key=process_key,
            process_id=(global_tid >> 24) & 0xFFFFFF,
            thread_id=global_tid & 0xFFFFFF,
            runtime_rowid=runtime_rowid,
            runtime_api=name,
            cpu_start=cpu_start,
            cpu_end=cpu_end,
            deviceId=resource["device_id"],
            contextId=resource["context_id"],
            streamId=resource["stream_id"],
        )
        activities.append(item)
    return activities


def _engine_context(common, scope, op, selected, owners, expected_uuid):
    scope_id = scope["scope_id"]
    owned = [item for item in selected if owners[_activity_key(item)] == scope_id]
    capture = common["eager_step_identity"]
    config_sha256 = common["profile_config_sha256"]
    devices = {item["deviceId"] for item in owned}
    contexts = {item["contextId"] for item in owned}
    tensor_devices = {
        tensor["device"]
        for name, tensor in op["inputs"].items()
        if not _eager_host_control_input(
            op["op_name"],
            op["implementation"],
            op["scalar_args"].get("profile_source_sha256"),
            name,
            tensor,
        )
    } | {tensor["device"] for tensor in op["outputs"].values()}
    reason = None
    if not owned or not any(item["kernel"] is not None for item in owned):
        reason = "eager Op has no exactly owned native kernel"
    elif len(owned) != len(selected):
        reason = "eager Op projection includes descendant Op activity"
    elif (
        len(devices) != 1
        or None in devices
        or len(contexts) != 1
        or None in contexts
        or not expected_uuid
        or common["native_device_uuids"].get(next(iter(devices)), {}).get("uuid")
        != expected_uuid
        or tensor_devices != {capture["device"]}
    ):
        reason = "eager Op device, CUDA context or captured tensor device unproven"
    elif any(
        item["kernel"] is not None and launch_signature(item["kernel"]) is None
        for item in owned
    ):
        reason = "eager kernel symbol or native launch resource metadata unavailable"
    elif type(capture.get("forward_id")) is not int:
        reason = "eager Op lacks an exact serving ForwardId"
    elif (
        re.fullmatch(
            r"[0-9a-f]{64}", op["scalar_args"].get("profile_source_sha256") or ""
        )
        is None
    ):
        reason = "eager Op implementation source SHA unavailable"
    elif op["scalar_args"].get("profile_config_sha256", config_sha256) != config_sha256:
        reason = "eager Op configuration provenance mismatch"
    return dict(
        **common,
        complete_join=reason is None,
        incomplete_join_reason=reason,
        scope_identity={
            "scope_id": scope_id,
            "trace_label": scope["trace_label"],
            "nsight_range_id": scope["nsight_range_id"],
            "nvtx_domain": "TokenSpeed",
            "nvtx_payload_type": "int64",
            "cpu_start_ns": scope["cpu_start_ns"],
            "cpu_end_ns": scope["cpu_end_ns"],
        },
        activity_bindings=owned,
    )


def _activity_key(item):
    return item["table"], item["source_rowid"]


def _matches_projection(scope, activities):
    expected = activity_projection(activities, by_correlation=True)
    return all(scope[k] == value for k, value in expected.items())


def _resolve_costs(report, registry, engine_context):
    """Prefer a verified offline rule and retain unbound runtime quantities only."""
    runtime_costs = report["analysis"]["ops"]
    report["analysis"] = registry.analyze_recorded(
        report, engine_context=engine_context
    )
    costs = {}
    for op, runtime, offline in zip(
        report["ops"], runtime_costs, report["analysis"]["ops"], strict=True
    ):
        if any(
            op.get(key) != runtime.get(key)
            for key in ("iter_id", "layer_id", "inner_id")
        ):
            raise ValueError("Eager runtime cost and OpRecord identities differ")
        offline["cost_provenance"] = "trusted_offline_registry"
        if (
            offline["missing_reason"] == "cost rule unavailable"
            and runtime.get("cost") is not None
        ):
            cost = runtime["cost"]
            # A runtime-only rule can retain accounting. Its engine claim has
            # no reviewed offline binding.
            if cost["useful_flops"] > 0:
                cost.update(
                    compute_type=None,
                    compute_components=[
                        {
                            "useful_flops": cost["useful_flops"],
                            "compute_type": None,
                            "missing_reason": "eager runtime cost has no trusted offline engine rule",
                        }
                    ],
                )
            offline.update(
                cost=cost, missing_reason=None, cost_provenance="recorded_runtime_rule"
            )
        costs[op["trace_label"]] = offline
    return costs


def analyze_eager_step(
    row,
    *,
    config_sha256,
    database,
    projection,
    hardware,
    device_uuids,
    registry,
    source_report_sha256,
    sealed_communication_artifacts=None,
):
    """Bind complete CPU scope nesting and official projection to native row IDs."""
    from tokenspeed_kernel.profile_communication import bind_capture_communication

    report = read_eager_sidecar(row, config_sha256=config_sha256)
    capture = report["device_analysis"]
    if capture["process_id"] >= 1 << 24 or capture["thread_id"] >= 1 << 24:
        raise ValueError("Eager process/thread exceeds Nsight's packed identity width")
    selected_hardware = hardware_for_analysis(report["hardware"], hardware)
    report["hardware"] = asdict(selected_hardware)
    observer_scopes = capture.get("metadata_copy_scopes", [])
    timings, evidence = _join_nsight_projection(
        report, database=database, projection=projection, observers=observer_scopes
    )
    observers = [
        {**scope, **evidence.pop(scope["trace_label"])} for scope in observer_scopes
    ]
    timings = {
        timing.trace_label: timing
        for timing in timings
        if timing.trace_label in evidence
    }
    by_label = {item["trace_label"]: item["nvtx_id"] for item in capture["scopes"]}
    rows = [
        {
            "kind": kind,
            **{key: record[key] for key in ("trace_label", "layer_id", "iter_id")},
            **evidence[record["trace_label"]],
        }
        for kind, record in scope_records(report)
    ]
    with open_trace(database) as db:
        tids = {scope.pop("global_tid") for scope in rows + observers}
        if len(tids) != 1:
            raise ValueError("Eager scopes span multiple native threads")
        global_tid = tids.pop()
        graph_marker = f"tokenspeed.profile.replay | {row['step_id']}"
        if (
            db.execute(
                """
            SELECT 1 FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE (n.globalTid >> 24)=? AND COALESCE(s.value,n.text)=? LIMIT 1
            """,
                (global_tid >> 24, graph_marker),
            ).fetchone()
            is not None
        ):
            raise ValueError("Eager step also has a native Graph replay marker")
        activities = _activity_rows(db, rows + observers, global_tid)

    expected_uuid = (
        (report["hardware"].get("selection") or {}).get("observed", {}).get("uuid")
    )
    if expected_uuid:
        expected_uuid = expected_uuid.lower().removeprefix("gpu-").replace("-", "")
        if any(
            device_uuids.get(item["deviceId"], {}).get("uuid") != expected_uuid
            for item in activities
        ):
            raise ValueError(
                "Eager GPU activity device UUID differs from hardware binding"
            )

    ordered = sorted(
        rows,
        key=lambda item: (
            item["cpu_start_ns"],
            -item["cpu_end_ns"],
            by_label[item["trace_label"]],
        ),
    )
    stack, models, attributed, unknowns = [], [], set(), []
    assignments = {}
    op_activities = {}
    sources = {}
    support = {}
    metadata_copy_activities = {}

    def enclosed(scope):
        start, end = scope["cpu_start_ns"], scope["cpu_end_ns"]
        return [
            a for a in activities if start <= a["cpu_start"] and a["cpu_end"] <= end
        ]

    for observer in observers:
        selected = enclosed(observer)
        if len(selected) != 1 or not _matches_projection(observer, selected):
            raise ValueError(
                "Eager observer scope does not own exactly one projected copy"
            )
        (activity,) = selected
        key = _activity_key(activity)
        if (
            key in metadata_copy_activities
            or activity["kind"] != "memcpy"
            or activity["memory"]["copy_kind"] != CUPTI_MEMCPY_DTOH
            or activity["memory"]["bytes"] != observer["bytes"]
        ):
            raise ValueError(
                "Eager observer GPU activity differs from its metadata copy"
            )
        metadata_copy_activities[key] = {
            **activity,
            "nvtx_id": observer["nvtx_id"],
            "nsight_range_id": observer["nsight_range_id"],
        }
    op_records = {op["trace_label"]: op for op in report["ops"]}
    for scope in ordered:
        start, end = scope["cpu_start_ns"], scope["cpu_end_ns"]
        scope_id = by_label[scope["trace_label"]]
        while stack and stack[-1]["cpu_end_ns"] <= start:
            stack.pop()
        if stack and end > stack[-1]["cpu_end_ns"]:
            raise ValueError("Crossing eager NVTX scope boundaries")
        parent = stack[-1]["scope_id"] if stack else None
        kind = scope["kind"]
        is_model = kind == "layer" and parent is None and scope["layer_id"] is None
        selected = enclosed(scope)
        if not _matches_projection(scope, selected):
            raise ValueError(
                "Eager native activity rows disagree with the official projection"
            )
        if metadata_copy_activities:
            selected = [
                item
                for item in selected
                if _activity_key(item) not in metadata_copy_activities
            ]
            scope.update(activity_projection(selected, by_correlation=True))
        label = scope["trace_label"]
        timing = timings[label]
        timings[label] = replace(
            timing,
            gpu_duration_ns=(
                scope["gpu_end_ns"] - scope["gpu_start_ns"] if selected else 0
            ),
            unavailable_reason=(
                timing.unavailable_reason
                if selected or timing.unavailable_reason
                else "no model activity remains after excluding profiler metadata copies"
            ),
        )
        identity = [_activity_key(item) for item in selected]
        if selected:
            attributed.add(scope_id)
        if kind == "op":
            op_activities[label] = selected
            ancestors = {item["scope_id"] for item in stack}
            for key in identity:
                previous = assignments.get(key)
                if previous is not None and previous not in ancestors:
                    raise ValueError("Duplicate eager Op GPU activity ownership")
                assignments[key] = scope_id
            if parent is None and op_records[label]["op_name"] in STEP_SUPPORT_OPS:
                support.update(zip(identity, selected, strict=True))
        if is_model:
            models.append(
                {
                    key: scope[key]
                    for key in ("nsight_range_id", "cpu_start_ns", "cpu_end_ns")
                }
            )
            for item, key in zip(selected, identity, strict=True):
                if key in sources:
                    raise ValueError("Duplicate eager Model GPU activity ownership")
                sources[key] = item
        scope.update(
            scope_id=scope_id,
            parent_scope_id=parent,
            **step_identity(row),
            rank=row["rank"],
            serving_step=row["serving_step"],
            quantity_scope="per_rank",
            attribution_mode="eager_nvtx_gpu_projection",
            native_activity_rows=[
                {"table": table, "rowid": rid} for table, rid in identity
            ],
            critical_unknowns=(
                [] if selected else ["eager_scope_native_activity_unavailable"]
            ),
        )
        stack.append(scope)
    if capture.get("unavailable_integer_metadata"):
        unknowns.append("eager_integer_metadata_unavailable")
    if not models or not sources:
        unknowns.append("eager_model_native_activity_unavailable")
    if assignments.keys() - sources.keys() - support.keys():
        unknowns.append("eager_op_activity_outside_model")
    unowned = sources.keys() - assignments.keys()
    if "metadata_copy_scopes" in capture and unowned:
        unknowns.append("eager_model_activity_outside_costed_ops")
        for scope in ordered:
            if any(
                (item["table"], item["rowid"]) in unowned
                for item in scope["native_activity_rows"]
            ):
                label = scope["trace_label"]
                timings[label] = replace(
                    timings[label],
                    unavailable_reason="eager_model_activity_outside_costed_ops",
                )
    comm = bind_capture_communication(
        {**report, "run_id": row["run_id"], "process_id": capture["process_id"]},
        Path(row["eager_sidecar"]["path"]).parent,
        sealed_artifacts=sealed_communication_artifacts,
        native_op_activities=op_activities,
    )
    for label, binding in comm.items():
        op_records[label]["scalar_args"].update(binding)
    eager_identity = {key: row[key] for key in STEP_FIELDS}
    eager_identity["forward_id"] = row.get("forward_id")
    for key in ("process_id", "thread_id", "device", "stream"):
        if key in capture:
            eager_identity[key] = capture[key]
    common = engine_evidence(row, selected_hardware, device_uuids, config_sha256)
    common.update(
        attribution_mode="eager_nvtx_gpu_projection",
        eager_step_identity=eager_identity,
        eager_sidecar=row["eager_sidecar"],
        source_report_sha256=source_report_sha256,
    )
    scopes = {scope["trace_label"]: scope for scope in ordered}
    engine_context = {
        label: _engine_context(
            common,
            scopes[label],
            op_records[label],
            selected,
            assignments,
            expected_uuid,
        )
        for label, selected in op_activities.items()
    }
    costs = _resolve_costs(report, registry, engine_context)
    categories = {}
    for metrics in analyze_utilization(
        report, list(timings.values()), selected_hardware
    ):
        label = metrics["trace_label"]
        scope = scopes[label]
        scope.update(metrics)
        reasons = scope["critical_unknowns"]
        for metric, reason in (
            ("mfu", "mfu_missing_reason"),
            ("estimated_mbu", "mbu_missing_reason"),
        ):
            if scope[metric] is None and scope[reason]:
                reasons.append(scope[reason])
        if scope["kind"] == "op":
            scope.update(
                engine_proof=costs[label]["engine_proof"],
                cost_provenance=costs[label]["cost_provenance"],
                native_op_activity_bindings=engine_context[label]["activity_bindings"],
            )
            compute = scope.get("useful_flops")
            category = "compute" if compute else "unclassified"
            if scope.get("collective_count"):
                category = (
                    "fused_compute_communication" if compute else "pure_communication"
                )
            categories[scope["scope_id"]] = category
    groups = defaultdict(list)
    step_activities = {**sources, **support}
    for key, item in step_activities.items():
        groups[categories.get(assignments.get(key), "unclassified")].append(
            (item["start"], item["end"])
        )
    return (
        {
            **row,
            "attribution_mode": "eager_nvtx_gpu_projection",
            "graph_node_ids": [],
            **scope_coverage(ordered, attributed, unknowns),
            "hardware": report["hardware"],
        },
        ordered,
        {
            "global_tid": global_tid,
            "models": models,
            "activities": [
                {
                    key: value
                    for key, value in item.items()
                    if key not in ("kernel", "memory")
                }
                for item in step_activities.values()
            ],
            "step_support_activity_rows": [
                {"table": table, "rowid": rowid} for table, rowid in support
            ],
            "metadata_copy_activities": list(metadata_copy_activities.values()),
            "semantic_groups": dict(groups),
        },
    )


def analyze_nsight(
    report: dict[str, Any], *, database: Path, projection: Path
) -> dict[str, Any]:
    """Join cost metadata to the official Nsight NVTX GPU projection export.

    The SQLite database and nvtx_gpu_proj_trace CSV must come from the same
    capture. CPU range timestamps identify nesting only. The denominator is
    Projected Duration: last associated GPU activity end minus first start,
    including gaps between activities. Missing GPU work stays unavailable.
    No Event, CPU duration or previously calculated metric is a fallback.
    """
    capture = report["device_analysis"]
    timings, evidence = _join_nsight_projection(
        report, database=database, projection=projection
    )
    rows = analyze_utilization(
        report, timings, hardware_for_analysis(report["hardware"], None)
    )
    for row in rows:
        native = evidence[row["trace_label"]]
        native.pop("global_tid")
        row.update(native)
    return {
        **report,
        "device_analysis": {
            **capture,
            "timing_kind": "nsight_gpu_projection",
            "timing_source": "Nsight Systems nvtx_gpu_proj_trace",
            "timing_definition": "last GPU activity end minus first GPU activity start",
            "timing_includes": ["associated GPU activities", "gaps between activities"],
            "timestamp_unit": "ns",
            "scopes": rows,
        },
    }


def _project_nvtx(nsys, database: Path) -> Path:
    projection = database.with_name("projection")
    subprocess.run(
        [
            nsys,
            "stats",
            "--report=nvtx_gpu_proj_trace",
            "--format=csv",
            f"--output={projection}",
            str(database),
        ],
        check=True,
    )
    return projection.with_name("projection_nvtx_gpu_proj_trace.csv")


def finalize_nsight(
    *,
    nsys: str,
    trace: Path,
    metadata: Path,
    output: Path,
    hardware: Path | None = None,
) -> dict[str, Any]:
    """Export a finished nsys-rep and write metrics without modifying the capture.

    Intermediate SQLite/CSV exports live in a temporary directory. Output is a
    new metrics JSON; its native_nvtx_label links every row to the original
    timeline. Computed display labels do not rewrite the original NVTX events.
    """
    if output.resolve() in (metadata.resolve(), trace.resolve()):
        raise ValueError("Output must not overwrite metadata or the Nsight capture")
    recorded = json.loads(metadata.read_text())
    recorded["hardware"] = asdict(hardware_for_analysis(recorded["hardware"], hardware))
    with tempfile.TemporaryDirectory(prefix="tokenspeed-nsight-") as directory:
        root = Path(directory)
        database = export_sqlite(nsys, trace, root / "trace.sqlite")
        result = analyze_nsight(
            recorded,
            database=database,
            projection=_project_nvtx(nsys, database),
        )
    result["device_analysis"]["source_report"] = str(trace.resolve())
    result["device_analysis"]["source_report_sha256"] = fingerprint_file(trace)
    result["device_analysis"]["source_metadata"] = str(metadata.resolve())
    return _write_metrics(output, result, mode="w")


def _write_metrics(output, result, *, mode):
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False)
    with output.open(mode) as stream:
        stream.write(data + "\n")
    return result


def _load_cost_provider(
    selection: str, *, hbm_policy: str
) -> tuple[CostRegistry | None, dict]:
    """Load only an explicitly selected installed CLI registration function."""
    from tokenspeed_kernel import profile_costs

    provenance = {
        "selection": selection,
        "hbm_policy": hbm_policy,
        "builtin_source": file_source(Path(profile_costs.__file__)),
    }
    if selection == "builtin":
        return None, provenance
    module_name, separator, function_name = selection.partition(":")
    if (
        not separator
        or not all(part.isidentifier() for part in module_name.split("."))
        or not function_name.isidentifier()
    ):
        raise ValueError("Cost provider must be builtin or installed module:function")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(
            f"Cost provider {selection!r} is unavailable; install the provider and its CPU dependencies"
        ) from error
    callback = getattr(module, function_name, None)
    if not inspect.isfunction(callback):
        raise ValueError(
            f"Cost provider {selection!r} is not a callable registration function"
        )
    source = inspect.getsourcefile(module) or inspect.getfile(module)
    provenance["source"] = file_source(Path(source))
    provenance["callable"] = f"{callback.__module__}:{callback.__qualname__}"
    registry = profile_costs.default_cost_registry(hbm_policy=hbm_policy)
    try:
        callback(registry, hbm_policy=hbm_policy)
    except ImportError as error:
        raise ValueError(
            f"Cost provider {selection!r} could not register; install its CPU dependencies"
        ) from error
    return registry, provenance


def finalize_graph_nsight(
    *,
    nsys: str,
    trace: Path,
    replays: Path,
    window: Path,
    output: Path,
    hbm_policy: str,
    hardware: Path | None,
    registry: CostRegistry | None,
    cost_provider_source: dict | None = None,
    sealed_communication_artifacts: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Analyze a capture offline with built-in or explicitly supplied cost rules."""
    from tokenspeed_kernel.profile_graph_analysis import (
        analyze_graph_replays,
        default_cost_registry,
    )

    if registry is not None and not isinstance(registry, CostRegistry):
        raise TypeError("registry must be a trusted CostRegistry or explicit None")
    if cost_provider_source is None:
        if registry is None:
            _, cost_provider_source = _load_cost_provider(
                "builtin", hbm_policy=hbm_policy
            )
        else:
            cost_provider_source = {
                "selection": "trusted_python_registry",
                "source": "explicit CostRegistry supplied by Python caller",
                "hbm_policy": hbm_policy,
            }
    if output.exists():
        raise ValueError("Graph analysis output must be new")
    selected_registry = (
        default_cost_registry(hbm_policy=hbm_policy) if registry is None else registry
    )
    source_trace_hash = file_source(trace)["sha256"]
    with tempfile.TemporaryDirectory(prefix="tokenspeed-graph-nsight-") as directory:
        database = export_sqlite(nsys, trace, Path(directory) / "trace.sqlite")
        eager_projection = None
        if any(
            json.loads(line).get("eager_sidecar") is not None
            for line in replays.read_text().splitlines()
            if line.strip()
        ):
            eager_projection = _project_nvtx(nsys, database)
        result = analyze_graph_replays(
            database=database,
            report=trace,
            replays=replays,
            window=window,
            registry=selected_registry,
            hardware=hardware,
            evidence_kind="nsight_capture",
            eager_projection=eager_projection,
            sealed_communication_artifacts=sealed_communication_artifacts,
        )
        result["provenance"]["cost_provider"] = cost_provider_source
        result["provenance"]["database"].update(
            origin="matching_nsys_export_from_source_report",
            export_command=[nsys, "export", "--type=sqlite"],
        )
        if result["device_analysis"]["source_report_sha256"] != source_trace_hash:
            raise ValueError("Source report changed during export/analysis")
    return _write_metrics(output, result, mode="x")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate utilization from Nsight GPU timestamps"
    )

    def path_option(name, help_text, *, required=False):
        parser.add_argument(name, type=Path, required=required, help=help_text)

    parser.add_argument(
        "--nsys", default="nsys", help="Nsight CLI matching the capture version"
    )
    path_option("--report", "Completed .nsys-rep", required=True)
    path_option("--metadata", "Eager cost metadata")
    path_option("--output", "New Nsight-timed metrics JSON", required=True)
    path_option("--hardware", "Verify the captured hardware selection")
    path_option(
        "--graph-replays", "Collector rank-N.replays.jsonl; selects graph analysis"
    )
    path_option("--graph-window", "Final collector rank-N.window.json")
    parser.add_argument(
        "--hbm-policy",
        choices=("unavailable", "logical_io_once"),
        help="Explicit graph cost estimate policy",
    )
    parser.add_argument(
        "--cost-provider",
        help="Explicit graph cost provider: builtin or installed module:function; executes only this user-selected registration function",
    )
    path_option("--annotated-report", "New native report with utilization labels")
    path_option("--import-nvtxt", "Matching Nsight ImportNvtxt executable")
    parser.add_argument(
        "--target-id", help="Actual Hw:Vm ID from ImportNvtxt report info"
    )
    args = parser.parse_args()
    annotation = (args.annotated_report, args.import_nvtxt, args.target_id)
    if None in annotation and any(item is not None for item in annotation):
        parser.error(
            "--annotated-report, --import-nvtxt and --target-id must be supplied together"
        )
    graph_options = args.graph_window, args.hbm_policy, args.cost_provider
    common = dict(
        nsys=args.nsys, trace=args.report, output=args.output, hardware=args.hardware
    )
    if args.graph_replays is not None:
        if args.metadata is not None:
            parser.error("Use --metadata only for eager analysis")
        if None in graph_options:
            parser.error(
                "Graph mode requires --graph-window, --hbm-policy and --cost-provider"
            )
        try:
            registry, provider_source = _load_cost_provider(
                args.cost_provider, hbm_policy=args.hbm_policy
            )
        except ValueError as error:
            parser.error(str(error))
        finalize_graph_nsight(
            **common,
            replays=args.graph_replays,
            window=args.graph_window,
            hbm_policy=args.hbm_policy,
            registry=registry,
            cost_provider_source=provider_source,
        )
    else:
        if args.metadata is None:
            parser.error("Eager analysis requires --metadata")
        if any(value is not None for value in graph_options):
            parser.error("Graph options require --graph-replays")
        finalize_nsight(metadata=args.metadata, **common)
    if args.annotated_report is not None:
        from tokenspeed_kernel.profile_native_report import annotate_report

        annotate_report(
            report=args.report,
            metrics=args.output,
            output=args.annotated_report,
            importer=args.import_nvtxt,
            target_id=args.target_id,
            nsys=args.nsys,
        )


if __name__ == "__main__":
    main()
