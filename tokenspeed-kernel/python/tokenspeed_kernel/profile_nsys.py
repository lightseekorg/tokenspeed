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
    normalize_uuid,
    open_trace,
    table_columns,
)
from tokenspeed_kernel.profile_nvtx import PROFILE_METADATA_COPY_LABEL
from tokenspeed_kernel.profile_utilization import (
    ScopeTiming,
    analyze_utilization,
)
from tokenspeed_kernel.profile_utilization import (
    annotate_torch_trace as annotate_torch_trace,
)
from tokenspeed_kernel.profile_utilization import (
    hardware_for_analysis,
    integer,
    scope_records,
)

GPU_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "memcpy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
    "CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS": "mem_decompress",
}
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

_SHA64 = re.compile(r"[0-9a-f]{64}")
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
    *(f"{d}{a}" for d in ("grid", "block", "cluster") for a in "XYZ"),
)
_MEMORY = _COMMON + (
    "bytes",
    "copyKind",
    "srcKind",
    "dstKind",
    "srcDeviceId",
    "dstDeviceId",
)
_SIGNED_DOMAIN_JOIN = (
    "JOIN (SELECT d.domainId, (d.globalTid >> 24) AS process_key FROM NVTX_EVENTS d "
    "LEFT JOIN StringIds ds ON d.textId = ds.id WHERE d.eventType = 75 "
    "GROUP BY d.domainId, process_key HAVING COUNT(*) = 1 AND MAX(COALESCE(ds.value, d.text)) = 'TokenSpeed') domains "
    "ON domains.domainId = n.domainId AND domains.process_key = (n.globalTid >> 24)"
)
_SIGNED_RANGE_FILTER = (
    "AND n.eventType = 59 AND typeof(n.start) = 'integer' AND typeof(n.end) = 'integer' "
    "AND n.end >= n.start AND (n.endGlobalTid IS NULL OR n.endGlobalTid = n.globalTid)"
)
_FORBIDDEN_EAGER_KEYS = (
    "capture_id",
    "capture_file",
    "binary_payload",
    "metadata_lease",
    "replay_thread_id",
    "replay_stream",
    "unavailable_reason",
)


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _is_int64_id(value: Any, limit: int = 1 << 63) -> bool:
    return type(value) is int and 0 <= value < limit


def _read_projection(path: Path) -> dict[int, dict[str, str]]:
    projected: dict[int, dict[str, str]] = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            rid = int(row["RangeId"])
            _require(rid not in projected, "Duplicate Nsight projection range")
            projected[rid] = row
    return projected


def _read_nvtx_ranges(
    database: Path,
    *,
    capture: dict[str, Any],
    scopes: dict[int | str, dict],
    payload_type: str | None,
) -> dict[int | str, sqlite3.Row]:
    ranges: dict[int | str, sqlite3.Row] = {}
    labels, pid = {s["nvtx_label"] for s in scopes.values()}, capture.get("process_id")
    pcol = {"int64": "n.int64Value", "uint64": "n.uint64Value", None: "NULL"}[
        payload_type
    ]
    with open_trace(database) as db:
        djoin = sfilter = ""
        if payload_type == "int64":
            _require(
                type(pid) is int and 0 < pid < (1 << 24),
                "Signed TokenSpeed NVTX capture requires an exact PID",
            )
            _require(
                {"domainId", "eventType", "int64Value"}
                <= set(table_columns(db, "NVTX_EVENTS")),
                "Signed NVTX export lacks TokenSpeed domain or push/pop evidence",
            )
            djoin, sfilter = _SIGNED_DOMAIN_JOIN, _SIGNED_RANGE_FILTER
        query = (
            f"SELECT n.rowid AS range_id, n.start, n.end, n.globalTid, n.endGlobalTid, "
            f"((n.globalTid >> 24) & 0xFFFFFF) AS pid, COALESCE(s.value, n.text) AS nvtx_label, {pcol} AS nvtx_id "
            f"FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id {djoin} "
            f"WHERE (n.globalTid & 0xFFFFFF) = ? AND (? IS NULL OR ((n.globalTid >> 24) & 0xFFFFFF) = ?) {sfilter}"
        )
        for row in db.execute(query, (capture["thread_id"], pid, pid)):
            label = row["nvtx_label"]
            if label not in labels:
                continue
            scope_id: int | str = label
            if payload_type is not None:
                scope_id = row["nvtx_id"]
                if type(scope_id) is not int:
                    continue
                if payload_type == "uint64" and scope_id < 0:
                    scope_id += 1 << 64
            if scope_id not in scopes:
                continue
            _require(scope_id not in ranges, f"Ambiguous NVTX range for {label}")
            _require(
                row["end"] is not None
                and row["end"] >= row["start"]
                and row["endGlobalTid"] in (None, row["globalTid"]),
                f"Incomplete or cross-thread NVTX range for {label}",
            )
            ranges[scope_id] = row
    return ranges


def _join_nsight_projection(
    report: dict[str, Any], *, database: Path, projection: Path, observers=()
) -> tuple[list[ScopeTiming], dict[str, dict[str, Any]]]:
    capture = report["device_analysis"]
    recorded = [*capture["scopes"], *observers]
    _require(
        len({s["trace_label"] for s in recorded}) == len(recorded),
        "Duplicate metadata scope identity",
    )
    ptype = capture.get("nvtx_payload_type")
    if ptype is None and any("nvtx_id" in s for s in recorded):
        ptype = "uint64"
    _require(
        ptype in (None, "int64", "uint64"), f"Unsupported NVTX payload type: {ptype!r}"
    )
    id_field = "nvtx_label"
    if ptype is not None:
        limit = 1 << (63 if ptype == "int64" else 64)
        _require(
            all(_is_int64_id(s.get("nvtx_id"), limit) for s in recorded),
            f"Expected exact {ptype} NVTX scope IDs",
        )
        id_field = "nvtx_id"
    scopes = {s[id_field]: s for s in recorded}
    _require(
        len(scopes) == len(recorded),
        "NVTX identities must uniquely identify calls in this session",
    )
    projected = _read_projection(projection)
    ranges = _read_nvtx_ranges(
        database, capture=capture, scopes=scopes, payload_type=ptype
    )
    timings, evidence, ops = [], {}, {op["trace_label"]: op for op in report["ops"]}
    for sid, scope in scopes.items():
        tlabel, label = scope["trace_label"], scope["nvtx_label"]
        if sid not in ranges:
            detail = (
                " (expected a closed same-thread TokenSpeed push/pop range)"
                if ptype == "int64"
                else ""
            )
            raise ValueError(f"NVTX range missing from Nsight capture: {label}{detail}")
        native = ranges[sid]
        _require(
            native["nvtx_label"] == label,
            "NVTX payload identity has an unexpected label",
        )
        start, end = native["start"], native["end"]
        gpu = projected.get(native["range_id"])
        dur, gpu_start, count, reason = (
            0,
            None,
            0,
            "no GPU activity correlated by Nsight to this NVTX range",
        )
        if gpu is not None:
            pname = gpu["Name"]
            name_ok = (
                pname == f"TokenSpeed:{label}"
                if ptype == "int64"
                else pname.split(":", 1)[-1] == label
            )
            _require(
                int(gpu["Orig Start (ns)"]) == start
                and int(gpu["Orig Duration (ns)"]) == end - start
                and int(gpu["PID"]) == native["pid"]
                and int(gpu["TID"]) == capture["thread_id"]
                and name_ok,
                "Nsight projection and NVTX capture do not match",
            )
            dur, gpu_start, count = (
                int(gpu["Projected Duration (ns)"]),
                int(gpu["Projected Start (ns)"]),
                int(gpu["NumGPUOps"]),
            )
            _require(
                dur > 0 and count > 0 and gpu_start >= 0,
                "Invalid Nsight GPU projection",
            )
            reason = None
            if tlabel in ops and "device" in capture:
                op = ops[tlabel]
                devs = {
                    t["device"]
                    for t in (*op["inputs"].values(), *op["outputs"].values())
                    if t["device"].startswith("cuda:")
                }
                if devs != {capture["device"]}:
                    reason = "op tensor metadata does not establish work on the declared CUDA device"
        timings.append(ScopeTiming(tlabel, start, end, dur, reason))
        evidence[tlabel] = {
            "native_nvtx_label": label,
            "nsight_range_id": native["range_id"],
            "global_tid": native["globalTid"],
            "cpu_start_ns": start,
            "cpu_end_ns": end,
            "gpu_start_ns": gpu_start,
            "gpu_end_ns": None if gpu_start is None else gpu_start + dur,
            "gpu_activity_count": count,
        }
    return timings, evidence


def engine_evidence(row, hardware, uuids, config_sha256):
    return {
        "run_id": row["run_id"],
        "rank": row["rank"],
        "hardware": {"device": hardware.device, "selection": hardware.selection},
        "native_device_uuids": uuids,
        "profile_config_sha256": config_sha256,
    }


def scope_coverage(rows, attributed, unknowns):
    kinds, layers, all_unknowns = set(), set(), set(unknowns)
    for row in rows:
        ident = row["scope_id"]
        all_unknowns.update(f"scope={ident}:{r}" for r in row["critical_unknowns"])
        if ident in attributed:
            kind = row["kind"]
            if kind == "layer":
                if row["layer_id"] is None and row["parent_scope_id"] is None:
                    kind = "model"
                elif type(row["layer_id"]) is int:
                    layers.add(row["layer_id"])
            kinds.add(kind)
    return {
        "scope_kinds": sorted(kinds),
        "expected_scope_ids": sorted(r["scope_id"] for r in rows),
        "attributed_scope_ids": sorted(attributed),
        "attributed_layer_ids": sorted(layers),
        "critical_unknowns": sorted(all_unknowns),
    }


def activity_projection(activities, *, by_correlation):
    return {
        "gpu_start_ns": min((a["start"] for a in activities), default=None),
        "gpu_end_ns": max((a["end"] for a in activities), default=None),
        "gpu_activity_count": (
            len({a["correlationId"] for a in activities})
            if by_correlation
            else len(activities)
        ),
    }


def step_identity(row):
    return {
        "step_id": row["step_id"],
        "forward_id": row.get("forward_id"),
        "capture_id": row.get("capture_id"),
    }


def union_duration(intervals):
    total, last = 0, None
    for s, e in sorted(intervals):
        _require(e >= s, "GPU activity ends before it starts")
        if last is None or s > last:
            last = s
        if e > last:
            total += e - last
            last = e
    return total


def _index_temp_ids(
    db: sqlite3.Connection, table: str, col: str, values: Iterable[int]
) -> None:
    db.execute(f"CREATE TEMP TABLE IF NOT EXISTS {table}({col} INTEGER PRIMARY KEY)")
    db.execute(f"DELETE FROM temp.{table}")
    db.executemany(
        f"INSERT OR IGNORE INTO temp.{table} VALUES (?)",
        ((v,) for v in values if v is not None),
    )


def index_correlations(db: sqlite3.Connection, correlations: Iterable[int]) -> None:
    _index_temp_ids(db, "profile_correlations", "id", correlations)


def index_pids(db: sqlite3.Connection, pids: Iterable[int]) -> None:
    _index_temp_ids(db, "profile_pids", "pid", pids)


def iter_gpu_activities(db, correlations, *, pids=None, process_key=None):
    index_correlations(db, correlations)
    eager = process_key is not None
    if eager:
        cond, args = "globalPid=?", (process_key << 24,)
    else:
        index_pids(db, pids or ())
        cond, args = (
            "((globalPid >> 24)&16777215) IN (SELECT pid FROM temp.profile_pids)",
            (),
        )
    req_cols = {"start", "end", "globalPid", "correlationId"} | (
        set() if eager else {"graphNodeId"}
    )
    for table, kind in GPU_TABLES.items():
        if not eager and kind == "mem_decompress":
            continue
        cols = set(table_columns(db, table))
        if not cols:
            continue
        _require(
            req_cols <= cols,
            f"{'Eager' if eager else 'Graph'} GPU projection table lacks fields: {table}",
        )
        node = (
            "graphNodeId"
            if not eager or "graphNodeId" in cols
            else "NULL AS graphNodeId"
        )
        fields = _KERNEL if kind == "kernel" else _MEMORY
        extra = ",".join(f if f in cols else f"NULL AS {f}" for f in fields)
        strings = (
            dict(db.execute("SELECT id,value FROM StringIds"))
            if kind == "kernel"
            else {}
        )
        for row in db.execute(
            f"SELECT rowid AS source_rowid,start,end,{node},correlationId,globalPid,{extra} FROM {table} "
            f"WHERE {cond} AND correlationId IN (SELECT id FROM temp.profile_correlations)",
            args,
        ):
            kernel, memory = decode_activity_resources(table, fields, row[6:], strings)
            yield row[5] >> 24, row[4], row[3], {
                "table": table,
                "source_rowid": row[0],
                "start": row[1],
                "end": row[2],
                "kernel": kernel,
                "memory": memory,
            }


def decode_activity_resources(table, columns, values, strings):
    d = dict(zip(columns, values, strict=True))
    if table == "CUPTI_ACTIVITY_KIND_KERNEL":
        for n in ("mangledName", "demangledName", "shortName"):
            d[n] = d[n] if isinstance(d[n], str) else strings.get(d[n])
        return {
            "name": d["mangledName"],
            "demangled_name": d["demangledName"],
            "short_name": d["shortName"],
            "grid": [d[f"grid{a}"] for a in "XYZ"],
            "block": [d[f"block{a}"] for a in "XYZ"],
            "cluster": [d[f"cluster{a}"] for a in "XYZ"],
            "registers_per_thread": d["registersPerThread"],
            "static_shared_memory": d["staticSharedMemory"],
            "dynamic_shared_memory": d["dynamicSharedMemory"],
            "device_id": d["deviceId"],
            "context_id": d["contextId"],
            "stream_id": d["streamId"],
            "graph_id": d["graphId"],
            "launch_type": d["launchType"],
        }, None
    return None, {
        "bytes": d["bytes"],
        "device_id": d["deviceId"],
        "context_id": d["contextId"],
        "stream_id": d["streamId"],
        "copy_kind": d["copyKind"],
        "source_kind": d["srcKind"],
        "destination_kind": d["dstKind"],
        "source_device_id": d["srcDeviceId"],
        "destination_device_id": d["dstDeviceId"],
    }


def merge_forward_binding(row: dict, binding: dict) -> None:
    fid = binding.get("forward_id")
    _require(
        integer(fid)
        and row.get("forward_id") in (None, fid)
        and all(
            row.get(k) == binding.get(k)
            for k in STEP_FIELDS
            if k in binding or row.get("eager_sidecar") is not None
        ),
        "Late ForwardId binding mismatch",
    )
    row["forward_id"] = fid


def _validate_metadata_copy_scopes(
    analysis: dict[str, Any], scopes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    obs_scopes = analysis.get("metadata_copy_scopes", [])
    _require(
        isinstance(obs_scopes, list)
        and all(
            isinstance(s, dict)
            and s.get("nvtx_label") == PROFILE_METADATA_COPY_LABEL
            and _is_int64_id(s.get("nvtx_id"))
            and s.get("trace_label") == f"profiler.metadata_copy/{s['nvtx_id']}"
            and integer(s.get("bytes"), minimum=1)
            for s in obs_scopes
        ),
        "Invalid eager integer metadata copy scopes",
    )
    if obs_scopes:
        _require(
            len({s["nvtx_id"] for s in scopes + obs_scopes})
            == len(scopes) + len(obs_scopes)
            and type(analysis.get("metadata_snapshot_bytes")) is int
            and sum(s["bytes"] for s in obs_scopes)
            <= analysis["metadata_snapshot_bytes"],
            "Eager metadata copy scope identity or size mismatch",
        )
    return obs_scopes


def _enclosed_activities(activities: list[dict], scope: dict[str, Any]) -> list[dict]:
    s, e = scope["cpu_start_ns"], scope["cpu_end_ns"]
    return [a for a in activities if s <= a["cpu_start"] and a["cpu_end"] <= e]


def _match_metadata_copy_observers(
    observers: list[dict[str, Any]], activities: list[dict]
) -> dict[tuple[str, int], dict]:
    meta_copies: dict[tuple[str, int], dict] = {}
    for observer in observers:
        sel = _enclosed_activities(activities, observer)
        _require(
            len(sel) == 1 and _matches_projection(observer, sel),
            "Eager observer scope does not own exactly one projected copy",
        )
        act, key = sel[0], _activity_key(sel[0])
        _require(
            key not in meta_copies
            and act["kind"] == "memcpy"
            and act["memory"]["copy_kind"] == CUPTI_MEMCPY_DTOH
            and act["memory"]["bytes"] == observer["bytes"],
            "Eager observer GPU activity differs from its metadata copy",
        )
        meta_copies[key] = {
            **act,
            "nvtx_id": observer["nvtx_id"],
            "nsight_range_id": observer["nsight_range_id"],
        }
    return meta_copies


def read_eager_sidecar(row: dict, *, config_sha256: str) -> dict:
    source = row["eager_sidecar"]
    _require(
        row.get("event") == "device_results_ready"
        and row.get("execution_mode") == "eager"
        and all(row.get(k) is None for k in _FORBIDDEN_EAGER_KEYS)
        and integer(row.get("serving_step"))
        and type(row.get("rank")) is int
        and row["step_id"] == f"{row['run_id']}:r{row['rank']}:s{row['serving_step']}"
        and isinstance(row.get("request_ids"), list)
        and bool(row["request_ids"])
        and all(isinstance(r, str) and r for r in row["request_ids"])
        and isinstance(row.get("request_pool_indices"), list)
        and len(row["request_ids"]) == len(row["request_pool_indices"])
        and all(map(integer, row["request_pool_indices"]))
        and (row.get("forward_id") is None or integer(row["forward_id"]))
        and isinstance(config_sha256, str)
        and _SHA64.fullmatch(config_sha256) is not None,
        "Invalid eager device-ready ownership",
    )
    path = Path(source["path"]).resolve(strict=True)
    raw = path.read_bytes()
    _require(
        str(path) == source["path"]
        and len(raw) == source["bytes"]
        and hashlib.sha256(raw).hexdigest() == source["sha256"],
        "Eager sidecar hash or size mismatch",
    )
    report = json.loads(raw)
    ident, analysis = report["eager_step"], report["device_analysis"]
    scopes, records = analysis["scopes"], report["layers"] + report["ops"]
    _require(
        report.get("schema_version") == 1
        and report.get("run_id") == f"{row['run_id']}:eager:{row['serving_step']}"
        and report.get("rank") == row["rank"]
        and ident.get("schema") == "tokenspeed.profile_eager_step/v1"
        and all(ident.get(k) == row.get(k) for k in STEP_FIELDS)
        and ident.get("profile_config_sha256") == config_sha256
        and ident.get("forward_id") in (None, row.get("forward_id"))
        and analysis.get("timing_kind") == "pending_nsight"
        and analysis.get("nvtx_payload_type") == "int64"
        and integer(analysis.get("process_id"), minimum=1)
        and analysis["process_id"] == row.get("process_id")
        and integer(analysis.get("thread_id"), minimum=1)
        and bool(scopes)
        and len(scopes) == len(records)
        and {s["trace_label"] for s in scopes} == {r["trace_label"] for r in records}
        and all(r["iter_id"] == row["serving_step"] for r in records)
        and all(_is_int64_id(s.get("nvtx_id")) for s in scopes)
        and len({s["nvtx_id"] for s in scopes}) == len(scopes),
        "Eager sidecar run/rank/step/config/payload identity mismatch",
    )
    _validate_metadata_copy_scopes(analysis, scopes)
    return report


def _activity_rows(db, ranges, global_tid):
    start, end = min(i["cpu_start_ns"] for i in ranges), max(
        i["cpu_end_ns"] for i in ranges
    )
    launches: dict[int, list] = {}
    for row in db.execute(
        "SELECT r.correlationId, r.start, r.end, s.value AS name, r.rowid AS runtime_rowid "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON r.nameId=s.id "
        "WHERE r.globalTid=? AND r.start>=? AND r.end<=? AND r.callchainId IS NULL AND r.correlationId IS NOT NULL",
        (global_tid, start, end),
    ):
        launches.setdefault(row["correlationId"], []).append(tuple(row)[1:])
    pkey = global_tid >> 24
    activities = []
    for _, corr, node, item in iter_gpu_activities(db, launches, process_key=pkey):
        entries = launches[corr]
        _require(len(entries) == 1, "Ambiguous eager runtime correlation")
        cs, ce, name, r_rowid = entries[0]
        _require(
            type(item["start"]) is int
            and type(item["end"]) is int
            and item["end"] > item["start"]
            and node in (None, 0)
            and isinstance(name, str)
            and not name.startswith("cudaGraphLaunch"),
            "Invalid or graph-owned eager GPU activity",
        )
        res = item["kernel"] or item["memory"]
        item.update(
            correlationId=corr,
            kind=GPU_TABLES[item["table"]],
            process_key=pkey,
            process_id=pkey & 0xFFFFFF,
            thread_id=global_tid & 0xFFFFFF,
            runtime_rowid=r_rowid,
            runtime_api=name,
            cpu_start=cs,
            cpu_end=ce,
            deviceId=res["device_id"],
            contextId=res["context_id"],
            streamId=res["stream_id"],
        )
        activities.append(item)
    return activities


def _activity_key(item):
    return item["table"], item["source_rowid"]


def _matches_projection(scope, activities):
    return all(
        scope[k] == v
        for k, v in activity_projection(activities, by_correlation=True).items()
    )


def _engine_context(common, scope, op, selected, owners, expected_uuid):
    sid = scope["scope_id"]
    owned = [i for i in selected if owners[_activity_key(i)] == sid]
    capture, cfg_sha = common["eager_step_identity"], common["profile_config_sha256"]
    devs, ctxs = {i["deviceId"] for i in owned}, {i["contextId"] for i in owned}
    tdevs = {
        t["device"]
        for name, t in op["inputs"].items()
        if not _eager_host_control_input(
            op["op_name"],
            op["implementation"],
            op["scalar_args"].get("profile_source_sha256"),
            name,
            t,
        )
    } | {t["device"] for t in op["outputs"].values()}
    reason = next(
        (
            msg
            for cond, msg in (
                (
                    not owned or not any(i["kernel"] is not None for i in owned),
                    "eager Op has no exactly owned native kernel",
                ),
                (
                    len(owned) != len(selected),
                    "eager Op projection includes descendant Op activity",
                ),
                (
                    len(devs) != 1
                    or None in devs
                    or len(ctxs) != 1
                    or None in ctxs
                    or not expected_uuid
                    or common["native_device_uuids"]
                    .get(next(iter(devs)), {})
                    .get("uuid")
                    != expected_uuid
                    or tdevs != {capture["device"]},
                    "eager Op device, CUDA context or captured tensor device unproven",
                ),
                (
                    any(
                        i["kernel"] is not None
                        and launch_signature(i["kernel"]) is None
                        for i in owned
                    ),
                    "eager kernel symbol or native launch resource metadata unavailable",
                ),
                (
                    type(capture.get("forward_id")) is not int,
                    "eager Op lacks an exact serving ForwardId",
                ),
                (
                    _SHA64.fullmatch(
                        op["scalar_args"].get("profile_source_sha256") or ""
                    )
                    is None,
                    "eager Op implementation source SHA unavailable",
                ),
                (
                    op["scalar_args"].get("profile_config_sha256", cfg_sha) != cfg_sha,
                    "eager Op configuration provenance mismatch",
                ),
            )
            if cond
        ),
        None,
    )
    return {
        **common,
        "complete_join": reason is None,
        "incomplete_join_reason": reason,
        "scope_identity": {
            "scope_id": sid,
            "trace_label": scope["trace_label"],
            "nsight_range_id": scope["nsight_range_id"],
            "nvtx_domain": "TokenSpeed",
            "nvtx_payload_type": "int64",
            "cpu_start_ns": scope["cpu_start_ns"],
            "cpu_end_ns": scope["cpu_end_ns"],
        },
        "activity_bindings": owned,
    }


def _resolve_costs(report, registry, engine_context):
    runtime_costs = report["analysis"]["ops"]
    report["analysis"] = registry.analyze_recorded(
        report, engine_context=engine_context
    )
    costs = {}
    for op, runtime, offline in zip(
        report["ops"], runtime_costs, report["analysis"]["ops"], strict=True
    ):
        _require(
            all(
                op.get(k) == runtime.get(k) for k in ("iter_id", "layer_id", "inner_id")
            ),
            "Eager runtime cost and OpRecord identities differ",
        )
        offline["cost_provenance"] = "trusted_offline_registry"
        if (
            offline["missing_reason"] == "cost rule unavailable"
            and runtime.get("cost") is not None
        ):
            cost = runtime["cost"]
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
    _require(
        capture["process_id"] < (1 << 24) and capture["thread_id"] < (1 << 24),
        "Eager process/thread exceeds Nsight's packed identity width",
    )
    sel_hw = hardware_for_analysis(report["hardware"], hardware)
    report["hardware"] = asdict(sel_hw)
    obs_scopes = capture.get("metadata_copy_scopes", [])
    timings_list, evidence = _join_nsight_projection(
        report, database=database, projection=projection, observers=obs_scopes
    )
    observers = [{**s, **evidence.pop(s["trace_label"])} for s in obs_scopes]
    timings = {t.trace_label: t for t in timings_list if t.trace_label in evidence}
    by_label = {i["trace_label"]: i["nvtx_id"] for i in capture["scopes"]}
    rows = [
        {
            "kind": kind,
            **{k: rec[k] for k in ("trace_label", "layer_id", "iter_id")},
            **evidence[rec["trace_label"]],
        }
        for kind, rec in scope_records(report)
    ]
    with open_trace(database) as db:
        tids = {s.pop("global_tid") for s in rows + observers}
        _require(len(tids) == 1, "Eager scopes span multiple native threads")
        global_tid = tids.pop()
        _require(
            db.execute(
                "SELECT 1 FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
                "WHERE (n.globalTid >> 24)=? AND COALESCE(s.value,n.text)=? LIMIT 1",
                (global_tid >> 24, f"tokenspeed.profile.replay | {row['step_id']}"),
            ).fetchone()
            is None,
            "Eager step also has a native Graph replay marker",
        )
        activities = _activity_rows(db, rows + observers, global_tid)

    raw_uuid = (
        (report["hardware"].get("selection") or {}).get("observed", {}).get("uuid")
    )
    expected_uuid = normalize_uuid(raw_uuid) if raw_uuid else None
    _require(
        not expected_uuid
        or all(
            device_uuids.get(i["deviceId"], {}).get("uuid") == expected_uuid
            for i in activities
        ),
        "Eager GPU activity device UUID differs from hardware binding",
    )

    ordered = sorted(
        rows,
        key=lambda x: (x["cpu_start_ns"], -x["cpu_end_ns"], by_label[x["trace_label"]]),
    )
    stack, models, attributed, unknowns = [], [], set(), []
    assignments, op_activities, sources, support = {}, {}, {}, {}
    meta_copies = _match_metadata_copy_observers(observers, activities)

    op_records = {op["trace_label"]: op for op in report["ops"]}
    for scope in ordered:
        start, end, sid = (
            scope["cpu_start_ns"],
            scope["cpu_end_ns"],
            by_label[scope["trace_label"]],
        )
        while stack and stack[-1]["cpu_end_ns"] <= start:
            stack.pop()
        _require(
            not stack or end <= stack[-1]["cpu_end_ns"],
            "Crossing eager NVTX scope boundaries",
        )
        parent, kind, sel = (
            (stack[-1]["scope_id"] if stack else None),
            scope["kind"],
            _enclosed_activities(activities, scope),
        )
        _require(
            _matches_projection(scope, sel),
            "Eager native activity rows disagree with the official projection",
        )
        if meta_copies:
            sel = [i for i in sel if _activity_key(i) not in meta_copies]
            scope.update(activity_projection(sel, by_correlation=True))
        label = scope["trace_label"]
        t = timings[label]
        timings[label] = replace(
            t,
            gpu_duration_ns=(scope["gpu_end_ns"] - scope["gpu_start_ns"]) if sel else 0,
            unavailable_reason=(
                t.unavailable_reason
                if sel or t.unavailable_reason
                else "no model activity remains after excluding profiler metadata copies"
            ),
        )
        identity = [_activity_key(i) for i in sel]
        if sel:
            attributed.add(sid)
        if kind == "op":
            op_activities[label] = sel
            ancs = {i["scope_id"] for i in stack}
            for k in identity:
                _require(
                    assignments.get(k) in (None, *ancs),
                    "Duplicate eager Op GPU activity ownership",
                )
                assignments[k] = sid
            if parent is None and op_records[label]["op_name"] in STEP_SUPPORT_OPS:
                support.update(zip(identity, sel, strict=True))
        if kind == "layer" and parent is None and scope["layer_id"] is None:
            models.append(
                {k: scope[k] for k in ("nsight_range_id", "cpu_start_ns", "cpu_end_ns")}
            )
            for item, k in zip(sel, identity, strict=True):
                _require(
                    k not in sources, "Duplicate eager Model GPU activity ownership"
                )
                sources[k] = item
        scope.update(
            scope_id=sid,
            parent_scope_id=parent,
            **step_identity(row),
            rank=row["rank"],
            serving_step=row["serving_step"],
            quantity_scope="per_rank",
            attribution_mode="eager_nvtx_gpu_projection",
            native_activity_rows=[{"table": tb, "rowid": r} for tb, r in identity],
            critical_unknowns=(
                [] if sel else ["eager_scope_native_activity_unavailable"]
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
                (i["table"], i["rowid"]) in unowned
                for i in scope["native_activity_rows"]
            ):
                lbl = scope["trace_label"]
                timings[lbl] = replace(
                    timings[lbl],
                    unavailable_reason="eager_model_activity_outside_costed_ops",
                )
    for lbl, binding in bind_capture_communication(
        {**report, "run_id": row["run_id"], "process_id": capture["process_id"]},
        Path(row["eager_sidecar"]["path"]).parent,
        sealed_artifacts=sealed_communication_artifacts,
        native_op_activities=op_activities,
    ).items():
        op_records[lbl]["scalar_args"].update(binding)

    common = {
        **engine_evidence(row, sel_hw, device_uuids, config_sha256),
        "attribution_mode": "eager_nvtx_gpu_projection",
        "eager_step_identity": {
            **{k: row[k] for k in STEP_FIELDS},
            "forward_id": row.get("forward_id"),
            **{
                k: capture[k]
                for k in ("process_id", "thread_id", "device", "stream")
                if k in capture
            },
        },
        "eager_sidecar": row["eager_sidecar"],
        "source_report_sha256": source_report_sha256,
    }
    scopes_map = {s["trace_label"]: s for s in ordered}
    engine_ctx = {
        lbl: _engine_context(
            common, scopes_map[lbl], op_records[lbl], sel, assignments, expected_uuid
        )
        for lbl, sel in op_activities.items()
    }
    costs = _resolve_costs(report, registry, engine_ctx)
    categories = {}
    for m in analyze_utilization(report, list(timings.values()), sel_hw):
        lbl = m["trace_label"]
        sc = scopes_map[lbl]
        sc.update(m)
        for metric, rk in (
            ("mfu", "mfu_missing_reason"),
            ("estimated_mbu", "mbu_missing_reason"),
        ):
            if sc[metric] is None and sc[rk]:
                sc["critical_unknowns"].append(sc[rk])
        if sc["kind"] == "op":
            sc.update(
                engine_proof=costs[lbl]["engine_proof"],
                cost_provenance=costs[lbl]["cost_provenance"],
                native_op_activity_bindings=engine_ctx[lbl]["activity_bindings"],
            )
            comp = sc.get("useful_flops")
            categories[sc["scope_id"]] = (
                ("fused_compute_communication" if comp else "pure_communication")
                if sc.get("collective_count")
                else ("compute" if comp else "unclassified")
            )
    groups: dict[str, list] = defaultdict(list)
    step_acts = {**sources, **support}
    for k, item in step_acts.items():
        groups[categories.get(assignments.get(k), "unclassified")].append(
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
                {k: v for k, v in i.items() if k not in ("kernel", "memory")}
                for i in step_acts.values()
            ],
            "step_support_activity_rows": [
                {"table": t, "rowid": r} for t, r in support
            ],
            "metadata_copy_activities": list(meta_copies.values()),
            "semantic_groups": dict(groups),
        },
    )


def analyze_nsight(
    report: dict[str, Any], *, database: Path, projection: Path
) -> dict[str, Any]:
    analysis = report["device_analysis"]
    obs_scopes = _validate_metadata_copy_scopes(analysis, analysis["scopes"])
    timings_list, evidence = _join_nsight_projection(
        report, database=database, projection=projection, observers=obs_scopes
    )
    observers = [{**s, **evidence.pop(s["trace_label"])} for s in obs_scopes]
    timings = {t.trace_label: t for t in timings_list if t.trace_label in evidence}
    if observers:
        with open_trace(database) as db:
            tids = {s["global_tid"] for s in [*evidence.values(), *observers]}
            _require(len(tids) == 1, "Eager scopes span multiple native threads")
            global_tid = tids.pop()
            activities = _activity_rows(
                db, [*evidence.values(), *observers], global_tid
            )
        meta_copies = _match_metadata_copy_observers(observers, activities)
        for label, scope in evidence.items():
            sel = _enclosed_activities(activities, scope)
            _require(
                _matches_projection(scope, sel),
                "Eager native activity rows disagree with the official projection",
            )
            sel = [a for a in sel if _activity_key(a) not in meta_copies]
            scope.update(activity_projection(sel, by_correlation=True))
            t = timings[label]
            timings[label] = replace(
                t,
                gpu_duration_ns=(
                    (scope["gpu_end_ns"] - scope["gpu_start_ns"]) if sel else 0
                ),
                unavailable_reason=(
                    t.unavailable_reason
                    if sel or t.unavailable_reason
                    else "no model activity remains after excluding profiler metadata copies"
                ),
            )
    rows = analyze_utilization(
        report, list(timings.values()), hardware_for_analysis(report["hardware"], None)
    )
    for row in rows:
        native = evidence[row["trace_label"]]
        native.pop("global_tid")
        row.update(native)
    return {
        **report,
        "device_analysis": {
            **report["device_analysis"],
            "timing_kind": "nsight_gpu_projection",
            "timing_source": "Nsight Systems nvtx_gpu_proj_trace",
            "timing_definition": "last GPU activity end minus first GPU activity start",
            "timing_includes": ["associated GPU activities", "gaps between activities"],
            "timestamp_unit": "ns",
            "scopes": rows,
        },
    }


def _project_nvtx(nsys, database: Path) -> Path:
    proj = database.with_name("projection")
    subprocess.run(
        [
            nsys,
            "stats",
            "--report=nvtx_gpu_proj_trace",
            "--format=csv",
            f"--output={proj}",
            str(database),
        ],
        check=True,
    )
    return proj.with_name("projection_nvtx_gpu_proj_trace.csv")


def _write_metrics(output: Path, result: dict, *, mode: str) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open(mode) as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def finalize_nsight(
    *,
    nsys: str,
    trace: Path,
    metadata: Path,
    output: Path,
    hardware: Path | None = None,
) -> dict[str, Any]:
    _require(
        output.resolve() not in (metadata.resolve(), trace.resolve()),
        "Output must not overwrite metadata or the Nsight capture",
    )
    _require(not output.exists(), "Nsight metrics output must be new")
    recorded = json.loads(metadata.read_text())
    recorded["hardware"] = asdict(hardware_for_analysis(recorded["hardware"], hardware))
    with tempfile.TemporaryDirectory(prefix="tokenspeed-nsight-") as directory:
        db = export_sqlite(nsys, trace, Path(directory) / "trace.sqlite")
        result = analyze_nsight(
            recorded, database=db, projection=_project_nvtx(nsys, db)
        )
    result["device_analysis"].update(
        source_report=str(trace.resolve()),
        source_report_sha256=fingerprint_file(trace),
        source_metadata=str(metadata.resolve()),
    )
    return _write_metrics(output, result, mode="x")


def _load_cost_provider(
    selection: str, *, hbm_policy: str
) -> tuple[CostRegistry | None, dict]:
    from tokenspeed_kernel import profile_costs

    prov = {
        "selection": selection,
        "hbm_policy": hbm_policy,
        "builtin_source": file_source(Path(profile_costs.__file__)),
    }
    if selection == "builtin":
        return None, prov
    mod_name, sep, fn_name = selection.partition(":")
    _require(
        bool(sep)
        and all(p.isidentifier() for p in mod_name.split("."))
        and fn_name.isidentifier(),
        "Cost provider must be builtin or installed module:function",
    )
    try:
        module = importlib.import_module(mod_name)
    except ImportError as error:
        raise ValueError(
            f"Cost provider {selection!r} is unavailable; install the provider and its CPU dependencies"
        ) from error
    cb = getattr(module, fn_name, None)
    _require(
        inspect.isfunction(cb),
        f"Cost provider {selection!r} is not a callable registration function",
    )
    prov["source"] = file_source(
        Path(inspect.getsourcefile(module) or inspect.getfile(module))
    )
    prov["callable"] = f"{cb.__module__}:{cb.__qualname__}"
    registry = profile_costs.default_cost_registry(hbm_policy=hbm_policy)
    try:
        cb(registry, hbm_policy=hbm_policy)
    except ImportError as error:
        raise ValueError(
            f"Cost provider {selection!r} could not register; install its CPU dependencies"
        ) from error
    return registry, prov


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
    from tokenspeed_kernel.profile_graph_analysis import (
        analyze_graph_replays,
        default_cost_registry,
    )

    if registry is not None and not isinstance(registry, CostRegistry):
        raise TypeError("registry must be a trusted CostRegistry or explicit None")
    if cost_provider_source is None:
        cost_provider_source = (
            _load_cost_provider("builtin", hbm_policy=hbm_policy)[1]
            if registry is None
            else {
                "selection": "trusted_python_registry",
                "source": "explicit CostRegistry supplied by Python caller",
                "hbm_policy": hbm_policy,
            }
        )
    _require(not output.exists(), "Graph analysis output must be new")
    sel_reg = (
        default_cost_registry(hbm_policy=hbm_policy) if registry is None else registry
    )
    src_hash = file_source(trace)["sha256"]
    with tempfile.TemporaryDirectory(prefix="tokenspeed-graph-nsight-") as directory:
        db = export_sqlite(nsys, trace, Path(directory) / "trace.sqlite")
        has_eager = any(
            json.loads(ln).get("eager_sidecar") is not None
            for ln in replays.read_text().splitlines()
            if ln.strip()
        )
        result = analyze_graph_replays(
            database=db,
            report=trace,
            replays=replays,
            window=window,
            registry=sel_reg,
            hardware=hardware,
            evidence_kind="nsight_capture",
            eager_projection=_project_nvtx(nsys, db) if has_eager else None,
            sealed_communication_artifacts=sealed_communication_artifacts,
        )
        result["provenance"]["cost_provider"] = cost_provider_source
        result["provenance"]["database"].update(
            origin="matching_nsys_export_from_source_report",
            export_command=[nsys, "export", "--type=sqlite"],
        )
        _require(
            result["device_analysis"]["source_report_sha256"] == src_hash,
            "Source report changed during export/analysis",
        )
    return _write_metrics(output, result, mode="x")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate utilization from Nsight GPU timestamps"
    )
    parser.add_argument(
        "--nsys", default="nsys", help="Nsight CLI matching the capture version"
    )
    for flag, help_text, req in (
        ("--report", "Completed .nsys-rep", True),
        ("--metadata", "Eager cost metadata", False),
        ("--output", "New Nsight-timed metrics JSON", True),
        ("--hardware", "Verify the captured hardware selection", False),
        (
            "--graph-replays",
            "Collector rank-N.replays.jsonl; selects graph analysis",
            False,
        ),
        ("--graph-window", "Final collector rank-N.window.json", False),
        ("--annotated-report", "New native report with utilization labels", False),
        ("--import-nvtxt", "Matching Nsight ImportNvtxt executable", False),
    ):
        parser.add_argument(flag, type=Path, required=req, help=help_text)
    parser.add_argument(
        "--hbm-policy",
        choices=("unavailable", "logical_io_once"),
        help="Explicit graph cost estimate policy",
    )
    parser.add_argument(
        "--cost-provider",
        help="Explicit graph cost provider: builtin or installed module:function",
    )
    parser.add_argument(
        "--target-id", help="Actual Hw:Vm ID from ImportNvtxt report info"
    )
    args = parser.parse_args()
    ann = (args.annotated_report, args.import_nvtxt, args.target_id)
    if None in ann and any(i is not None for i in ann):
        parser.error(
            "--annotated-report, --import-nvtxt and --target-id must be supplied together"
        )
    gopts = (args.graph_window, args.hbm_policy, args.cost_provider)
    common = dict(
        nsys=args.nsys, trace=args.report, output=args.output, hardware=args.hardware
    )
    if args.graph_replays is not None:
        if args.metadata is not None:
            parser.error("Use --metadata only for eager analysis")
        if None in gopts:
            parser.error(
                "Graph mode requires --graph-window, --hbm-policy and --cost-provider"
            )
        try:
            reg, prov = _load_cost_provider(
                args.cost_provider, hbm_policy=args.hbm_policy
            )
        except ValueError as error:
            parser.error(str(error))
        finalize_graph_nsight(
            **common,
            replays=args.graph_replays,
            window=args.graph_window,
            hbm_policy=args.hbm_policy,
            registry=reg,
            cost_provider_source=prov,
        )
    else:
        if args.metadata is None:
            parser.error("Eager analysis requires --metadata")
        if any(v is not None for v in gopts):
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
