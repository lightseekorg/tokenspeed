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

"""Offline current-replay costs and exact Nsight CUDA graph provenance."""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import struct
from dataclasses import asdict, dataclass
from math import prod
from pathlib import Path

from tokenspeed_kernel.op_profile import CostRegistry
from tokenspeed_kernel.profile_communication import (
    bind_capture_communication,
    capture_inventory,
)
from tokenspeed_kernel.profile_costs import (
    default_cost_registry as default_cost_registry,
)
from tokenspeed_kernel.profile_native_report import (
    ancestors,
    file_source,
    normalize_uuid,
    open_trace,
    table_columns,
    trace_tables,
)
from tokenspeed_kernel.profile_nsys import (
    activity_projection,
    analyze_eager_step,
    engine_evidence,
    index_pids,
    iter_gpu_activities,
    merge_forward_binding,
    scope_coverage,
    step_identity,
    union_duration,
)
from tokenspeed_kernel.profile_utilization import (
    _aggregate_communication,
    costs_by_label,
    format_scope_nvtx_label,
    hardware_for_analysis,
    integer,
    invalidate_metrics,
    scope_records,
    scope_row,
)

_REQUIRED_SQLITE_TABLES = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME"}
_NODE_ACTIVITY_TABLES = {
    0: "CUPTI_ACTIVITY_KIND_KERNEL",
    1: "CUPTI_ACTIVITY_KIND_MEMCPY",
    2: "CUPTI_ACTIVITY_KIND_MEMSET",
}


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _pid(global_tid: int) -> int:
    return (global_tid >> 24) & 0xFFFFFF


def read_replay_index(path: Path, manifest: dict):
    identity = (manifest["run_id"], manifest["rank"])
    ready, bindings = {}, {}
    with path.open() as stream:
        for index, row in enumerate(
            json.loads(line) for line in stream if line.strip()
        ):
            _require(
                (row.get("run_id"), row.get("rank")) == identity,
                "Cross-run/rank replay index",
            )
            event = row.get("event")
            if event == "window_started":
                _require(
                    not index
                    and all(
                        integer(row.get(k), minimum=1) and row[k] == manifest.get(k)
                        for k in ("start_step", "num_steps")
                    ),
                    "Invalid or misplaced collector window header",
                )
                continue
            _require(
                event in {"forward_identity_bound", "device_results_ready"},
                f"Unsupported replay index event: {event!r}",
            )
            step = row["step_id"]
            _require(
                isinstance(step, str) and bool(step), "Invalid replay step identity"
            )
            if event == "forward_identity_bound":
                _require(
                    bindings.setdefault(step, row) == row,
                    "Ambiguous late ForwardId binding",
                )
            else:
                _require(step not in ready, "Duplicate device-ready step identity")
                ready[step] = row
    return ready, bindings


def read_graph_capture(path: Path) -> dict:
    capture = json.loads(path.read_text())
    _require(
        capture.get("schema_version") == 1
        and capture.get("execution_mode") == "cuda_graph_capture",
        "Unsupported graph capture schema",
    )
    return capture


def validate_capture_identity(capture: dict, row: dict) -> None:
    for name in ("run_id", "rank", "capture_id", "process_id"):
        _require(capture.get(name) == row.get(name), f"Capture/replay {name} mismatch")


def decode_replay(capture: dict, row: dict, *, payload_path: Path) -> dict:
    """Validate one owned lease and decode its exact binary integer snapshots."""
    validate_capture_identity(capture, row)
    _require(integer(row.get("serving_step")), "Invalid serving step identity")
    step = row["step_id"]
    _require(
        step == f"{row['run_id']}:r{row['rank']}:s{row['serving_step']}",
        "Step identity mismatch",
    )
    lease = row.get("metadata_lease")
    _require(
        isinstance(lease, dict)
        and lease.get("step_id") == step
        and integer(lease.get("slot"))
        and integer(lease.get("generation"), minimum=1),
        "Missing or mismatched metadata lease generation",
    )
    payload, raw = row["binary_payload"], payload_path.read_bytes()
    _require(
        integer(payload.get("bytes"))
        and len(raw) == payload["bytes"] == capture["integer_metadata_bytes"]
        and hashlib.sha256(raw).hexdigest() == payload.get("sha256"),
        "Replay payload size/SHA256 mismatch",
    )
    report = copy.deepcopy(capture)
    ops = {op["trace_label"]: op for op in report["ops"]}
    _require(len(ops) == len(report["ops"]), "Duplicate op identity")
    for op in ops.values():
        op["tensor_values"] = dict.fromkeys(op.get("tensor_values", ()))
    occupied, identities = [], set()
    for item in capture["integer_snapshots"]:
        label, name = item["trace_label"], item["name"]
        _require(
            label in ops and (label, name) not in identities,
            "Unknown or duplicate integer snapshot identity",
        )
        identities.add((label, name))
        op = ops[label]
        tensor, dtype = op["inputs"].get(name), item["dtype"]
        _require(
            dtype in {"torch.int32", "torch.int64"} and tensor is not None,
            "Unsupported integer snapshot dtype or tensor",
        )
        size, code = (4, "i") if dtype == "torch.int32" else (8, "q")
        count, offset = item["count"], item["offset"]
        _require(
            integer(count) and integer(offset), "Invalid integer snapshot count/offset"
        )
        shape = tensor["shape"]
        _require(1 <= len(shape) <= 2, "Invalid integer tensor rank")
        _require(all(map(integer, shape)), "Invalid integer tensor shape")
        end = offset + count * size
        _require(
            tensor["dtype"] == dtype
            and tensor["logical_bytes"] == count * size
            and prod(shape) == count
            and offset % size == 0
            and end <= len(raw)
            and not (
                count and any(offset < stop and start < end for start, stop in occupied)
            ),
            "Integer snapshot alignment, bounds, shape or overlap mismatch",
        )
        if count:
            occupied.append((offset, end))
        op["tensor_values"][name] = struct.unpack_from(f"<{count}{code}", raw, offset)
    return report


def _scopes(capture: dict) -> tuple[dict, dict, dict]:
    scopes = {i["scope_id"]: i for i in capture["graph_scopes"]}
    _require(len(scopes) == len(capture["graph_scopes"]), "Duplicate graph scope ID")
    records = {rec["trace_label"]: (kind, rec) for kind, rec in scope_records(capture)}
    labels = {i["trace_label"] for i in scopes.values()}
    _require(
        len(labels) == len(scopes)
        and labels == set(records)
        and len(records) == len(capture["ops"]) + len(capture["layers"]),
        "Every graph scope needs exactly one metadata record",
    )
    child_ops = {k: [] for k in scopes}
    for identity, scope in scopes.items():
        chain = (scope, *ancestors(scope, scopes))
        if records[scope["trace_label"]][0] == "op":
            for parent in chain:
                child_ops[parent["scope_id"]].append(identity)
        _require(
            all(integer(n, minimum=1) for n in scope["graph_node_ids"]),
            "Invalid capture graph node ID",
        )
    return scopes, records, child_ops


def _capture_node_requirements(
    capture: dict, scopes: dict, observer: set
) -> tuple[dict, dict]:
    containing: dict[int, set[int]] = {}
    for scope in scopes.values():
        for node in scope["graph_node_ids"]:
            containing.setdefault(node, set()).add(scope["graph_id"])
    graphs = {s["graph_id"] for s in scopes.values()}
    evidence, dependency, tables = {}, set(), {}
    for item in capture.get("graph_node_types", []):
        node, graph, kind = (
            item.get("graph_node_id"),
            item.get("graph_id"),
            item.get("cuda_graph_node_type"),
        )
        _require(
            integer(node, minimum=1)
            and node not in evidence
            and integer(graph)
            and (kind is None or integer(kind)),
            "Invalid or duplicate capture graph node type identity",
        )
        _require(
            graph in containing.get(node, graphs if node in observer else set()),
            "Graph node type belongs to another capture graph",
        )
        evidence[node] = item
        if capture.get("graph_node_type_api") != "cudaGraphNodeGetType" or item.get(
            "unavailable_reason"
        ):
            continue
        if kind in {5, 6, 7}:
            dependency.add(node)
        elif kind in _NODE_ACTIVITY_TABLES:
            tables[node] = _NODE_ACTIVITY_TABLES[kind]
    requirements, owners = {}, {}
    for identity, scope in scopes.items():
        owned = set(scope["graph_node_ids"]) - observer
        for node in owned:
            owners.setdefault(node, []).append(identity)
        requirements[identity] = {
            "owned": owned,
            "dependency": owned & dependency,
            "activity_required": owned - dependency,
        }
    return requirements, {
        "dependency": dependency,
        "activity_tables": tables,
        "owners": owners,
    }


def _node_activity_conflicts(index: dict, activities: list) -> set:
    return {
        i["source"]
        for i in activities
        if i["source"] in index["dependency"]
        or (
            i["source"] in index["activity_tables"]
            and i["table"] != index["activity_tables"][i["source"]]
        )
    }


@dataclass(frozen=True)
class _NativeRange:
    start: int
    end: int | None
    global_tid: int
    end_global_tid: int | None


@dataclass(frozen=True)
class _NativeLaunch:
    start: int | None
    end: int | None
    correlation: int | None


@dataclass
class _NativeIndex:
    tables: set[str]
    ranges: dict[tuple[int, int, str], list[_NativeRange]]
    launches: dict[int, list[_NativeLaunch]]
    runtime_counts: dict[tuple[int, int], int]
    clones: dict[int, dict[int, int]]
    clone_conflicts: set[int]
    activities: dict[tuple[int, int], list[dict]]
    source_nodes: dict[tuple[int, int], int]
    device_uuids: dict[int, dict]

    def launches_in(self, native: _NativeRange) -> list[_NativeLaunch] | None:
        if (
            native.end is None
            or native.end < native.start
            or native.end_global_tid not in (None, native.global_tid)
        ):
            return None
        return [
            l
            for l in self.launches.get(native.global_tid, [])
            if l.start is not None
            and l.end is not None
            and l.start >= native.start
            and l.end <= native.end
        ]


def _single_visible_gpu(db, tables):
    if not {"META_DATA_CAPTURE", "TARGET_INFO_CUDA_CONTEXT_INFO"} <= tables:
        return None
    masks = [
        v.split("=", 1)[1].strip('"')
        for (v,) in db.execute(
            "SELECT value FROM META_DATA_CAPTURE WHERE name LIKE '%:ENVIRONMENT_VARIABLE' AND value GLOB 'CUDA_VISIBLE_DEVICES=*'"
        )
    ]
    if len(masks) != 1 or not masks[0].isdecimal():
        return None
    ctx = db.execute(
        "SELECT DISTINCT processId,deviceId FROM TARGET_INFO_CUDA_CONTEXT_INFO"
    ).fetchall()
    return masks[0] if len(ctx) == 1 and ctx[0][1] == 0 else None


def _read_native_index(db: sqlite3.Connection, replays: list[dict]) -> _NativeIndex:
    tables = trace_tables(db)
    index = _NativeIndex(tables, {}, {}, {}, {}, set(), {}, {}, {})
    for table in ("TARGET_INFO_GPU", "CUPTI_ACTIVITY_KIND_DEVICE"):
        if table not in tables:
            continue
        cols = set(table_columns(db, table))
        ident = "id" if "id" in cols else "deviceId"
        if ident not in cols or "uuid" not in cols:
            continue
        major, minor = ("computeMajor" if "computeMajor" in cols else "smMajor"), (
            "computeMinor" if "computeMinor" in cols else "smMinor"
        )
        cap = f",{major},{minor}" if {major, minor} <= cols else ",NULL,NULL"
        query, params = f"SELECT {ident},uuid{cap} FROM {table}", ()
        if (
            "cuDevice" in cols
            and "CUPTI_ACTIVITY_KIND_DEVICE" not in tables
            and (mask := _single_visible_gpu(db, tables)) is not None
        ):
            query, params = f"SELECT 0,uuid{cap} FROM {table} WHERE cuDevice=?", (mask,)
        for dev_id, raw_uuid, cmaj, cmin in db.execute(query, params):
            if (value := normalize_uuid(raw_uuid)) is None:
                continue
            prev = index.device_uuids.get(dev_id)
            if prev is not None and prev["uuid"] != value:
                index.device_uuids[dev_id] = {
                    "uuid": None,
                    "table": "conflicting native UUID mappings",
                }
            else:
                index.device_uuids[dev_id] = {
                    "uuid": value,
                    "table": table,
                    "compute_capability": (
                        f"{cmaj}.{cmin}"
                        if cmaj is not None and cmin is not None
                        else (prev.get("compute_capability") if prev else None)
                    ),
                }
    if _REQUIRED_SQLITE_TABLES - tables:
        return index
    identities = {
        (r.get("process_id"), r.get("replay_thread_id"), r.get("replay_nvtx_label"))
        for r in replays
        if integer(r.get("process_id"), minimum=1)
        and integer(r.get("replay_thread_id"), minimum=1)
        and isinstance(r.get("replay_nvtx_label"), str)
    }
    pids = sorted({i[0] for i in identities})
    if not pids:
        return index
    index_pids(db, pids)
    pid_filter = "((globalTid >> 24)&16777215) IN (SELECT pid FROM temp.profile_pids)"
    for start, end, gtid, end_gtid, label in db.execute(
        f"SELECT n.start,n.end,n.globalTid,n.endGlobalTid,COALESCE(s.value,n.text) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE {pid_filter}"
    ):
        key = (_pid(gtid), gtid & 0xFFFFFF, label)
        if key in identities:
            index.ranges.setdefault(key, []).append(
                _NativeRange(start, end, gtid, end_gtid)
            )
    for start, end, gtid, corr, is_launch in db.execute(
        f"SELECT r.start,r.end,r.globalTid,r.correlationId,"
        f"(s.value='cudaGraphLaunch' OR s.value LIKE 'cudaGraphLaunch_v%' OR s.value LIKE 'cudaGraphLaunch_ptsz%') "
        f"FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON r.nameId=s.id WHERE {pid_filter}"
    ):
        if corr is not None:
            k = (_pid(gtid), corr)
            index.runtime_counts[k] = index.runtime_counts.get(k, 0) + 1
        if is_launch:
            index.launches.setdefault(gtid, []).append(_NativeLaunch(start, end, corr))
    correlations = {
        launches[0].correlation
        for ranges in index.ranges.values()
        if len(ranges) == 1
        for launches in (index.launches_in(ranges[0]),)
        if launches and len(launches) == 1 and launches[0].correlation is not None
    }
    if "CUDA_GRAPH_NODE_EVENTS" in tables:
        for node, original, gtid in db.execute(
            f"SELECT graphNodeId,originalGraphNodeId,globalTid FROM CUDA_GRAPH_NODE_EVENTS WHERE originalGraphNodeId IS NOT NULL AND originalGraphNodeId!=0 AND {pid_filter}"
        ):
            pid = _pid(gtid)
            clones = index.clones.setdefault(pid, {})
            if node in clones and clones[node] != original:
                index.clone_conflicts.add(pid)
            clones[node] = original
    if correlations:
        for process, corr, node, act in iter_gpu_activities(
            db, correlations, pids=pids
        ):
            act["node"] = node
            index.activities.setdefault((process & 0xFFFFFF, corr), []).append(act)
    return index


def _join(index: _NativeIndex, replay: dict) -> tuple[list, dict, list[str]]:
    if _REQUIRED_SQLITE_TABLES - index.tables:
        return [], step_identity(replay), ["missing_native_sqlite_provenance_tables"]
    pid, tid, label = (
        replay["process_id"],
        replay["replay_thread_id"],
        replay["replay_nvtx_label"],
    )
    _require(
        label == f"tokenspeed.profile.replay | {replay['step_id']}"
        and integer(pid, minimum=1)
        and integer(tid, minimum=1),
        "Invalid replay label/process/thread identity",
    )
    ranges, evidence = index.ranges.get((pid, tid, label), []), {
        **step_identity(replay),
        "replay_nvtx_label": label,
    }
    if len(ranges) != 1:
        return [], evidence, ["missing_or_ambiguous_exact_replay_nvtx"]
    launches = index.launches_in(ranges[0])
    if launches is None:
        return [], evidence, ["incomplete_or_cross_thread_replay_nvtx"]
    if len(launches) != 1:
        return [], evidence, ["missing_or_ambiguous_exact_cudaGraphLaunch"]
    corr = launches[0].correlation
    evidence["launch_correlation_id"] = corr
    if index.runtime_counts.get((pid, corr), 0) != 1:
        return [], evidence, ["ambiguous_runtime_correlation_id"]
    _require(
        pid not in index.clone_conflicts, "Ambiguous same-process graph clone relation"
    )
    clones = index.clones.get(pid, {})

    def source(node: int) -> int:
        key = (pid, node)
        if key not in index.source_nodes:
            seen, cur = set(), node
            while cur in clones:
                _require(cur not in seen, "Cycle in graph clone relation")
                seen.add(cur)
                cur = clones[cur]
            index.source_nodes[key] = cur
        return index.source_nodes[key]

    activities = []
    for act in index.activities.get((pid, corr), []):
        _require(
            integer(act["start"]) and integer(act["end"]) and act["end"] > act["start"],
            "Invalid correlated activity timestamps",
        )
        activities.append(
            {
                **act,
                "source": source(act["node"]) if act["node"] else None,
                "process_id": pid,
            }
        )
    evidence.update(
        clone_relations={str(k): v for k, v in clones.items()},
        correlated_activity_count=len(activities),
    )
    return (
        activities,
        evidence,
        [] if activities else ["graph_launch_has_no_correlated_activities"],
    )


def _graph_metrics(
    fields, kind, record, entries, hardware, uncovered, errors, *, member_metrics=()
):
    start = fields["gpu_start_ns"]
    duration = fields["gpu_end_ns"] - start if start is not None else 0
    metrics = scope_row(kind, record, entries, duration, hardware)
    if kind != "op" and metrics["collective_count"]:
        _aggregate_communication(metrics, member_metrics, duration)
    invalid = fields["critical_unknowns"]
    fields["source_nodes_outside_opted_in_ops"] = sorted(uncovered)
    complete = 0 < metrics["op_count"] == metrics["covered_op_count"]
    for cond, tag in (
        (bool(uncovered), "gpu_nodes_outside_costed_ops"),
        (not complete, "cost_coverage_incomplete"),
        (bool(record.get("error")), "recorded_scope_error"),
    ):
        if cond:
            invalid.append(tag)
    invalid.extend(errors)
    missing = [
        f"{res}_normalization_unavailable"
        for qty, rate, res in (
            ("useful_flops", "mfu_total", "compute"),
            ("estimated_hbm_bytes", "estimated_mbu", "hbm"),
        )
        if metrics.get(qty) and metrics.get(rate) is None
    ] + (
        ["hbm_estimate_unavailable"]
        if complete and any(e["cost"]["estimated_hbm_bytes"] is None for e in entries)
        else []
    )
    if invalid:
        invalidate_metrics(metrics, "; ".join(invalid), partial=True)
    invalid.extend(missing)
    fields.update(metrics)


def _has_payload(row: dict) -> bool:
    return bool(
        row.get("unavailable_reason") is None
        and row.get("binary_payload")
        and row.get("capture_file")
    )


def analyze_graph_replays(
    *,
    database: Path,
    report: Path,
    replays: Path,
    window: Path,
    registry: CostRegistry,
    hardware: Path | None,
    evidence_kind: str,
    eager_projection: Path | None = None,
    sealed_communication_artifacts: dict[str, dict] | None = None,
) -> dict:
    """Join device-ready steps with their same-run SQLite export, per rank."""
    _require(
        evidence_kind in {"nsight_capture", "synthetic_cpu_fixture"},
        "Select the evidence kind explicitly",
    )
    manifest = json.loads(window.read_text())
    _require(
        manifest.get("schema") == "tokenspeed.profile_window/v1"
        and isinstance(manifest.get("run_id"), str)
        and bool(manifest["run_id"])
        and integer(manifest.get("rank")),
        "Unsupported collector window schema",
    )
    if sealed_communication_artifacts is None:
        sealed_communication_artifacts = capture_inventory(
            window.resolve().parent, run_id=manifest["run_id"]
        )
    ready, bindings = read_replay_index(replays, manifest)
    unavailable = [r for r in ready.values() if r.get("unavailable_reason") is not None]
    persisted = [r for r in ready.values() if _has_payload(r)]
    eager = [r for r in ready.values() if r.get("eager_sidecar") is not None]
    mixed = bool(eager)
    _require(
        not (mixed and eager_projection is None),
        "Mixed native analysis requires the same-report eager projection",
    )
    _require(
        not (set(bindings) - set(ready)),
        "Late ForwardId binding lacks a device-ready step",
    )

    claimed: dict[tuple[str, int], str] = {}

    def claim(step: str, acts: list[dict], key: str) -> None:
        for item in acts:
            _require(
                claimed.setdefault((item["table"], item[key]), step) == step,
                "Native GPU activity belongs to multiple serving steps",
            )

    source_report = file_source(report)
    lifecycle = []
    if (
        manifest.get("writer_flushed") is not True
        or manifest.get("writer_error") is not None
        or manifest.get("unresolved_result_metadata") != 0
        or manifest.get("selected_steps") != len(ready)
        or manifest.get("device_results_ready") != len(ready)
        or manifest.get("persisted_payloads") != len(persisted)
        or manifest.get("dropped_metadata") != len(unavailable)
        or manifest.get("persisted_eager", 0) != len(eager)
        or len(persisted) + len(unavailable) + len(eager) != len(ready)
        or any(r.get("binary_payload") for r in unavailable)
    ):
        lifecycle.append("collector_window_incomplete")
    if not ready:
        lifecycle.append("no_selected_device_ready_steps")
    whole_unknowns = lifecycle + (["collector_metadata_dropped"] if unavailable else [])
    leases, forward_steps, comm_bindings, typed_cache = {}, {}, {}, {}
    all_rows, steps, sources = [], [], {}

    with open_trace(database) as db:
        native_index = _read_native_index(db, persisted)
        for step_id, original in ready.items():
            row = dict(original)
            if step_id in bindings:
                merge_forward_binding(row, bindings[step_id])
            unknowns = list(lifecycle)
            if not integer(row.get("forward_id")):
                unknowns.append("forward_identity_unavailable")
            else:
                _require(
                    row["forward_id"] not in forward_steps,
                    "One ForwardId maps to multiple replay steps",
                )
                forward_steps[row["forward_id"]] = step_id
            if row.get("eager_sidecar") is not None:
                eager_step, scopes, timing = analyze_eager_step(
                    row,
                    config_sha256=manifest.get("profile_config_sha256"),
                    database=database,
                    projection=eager_projection,
                    hardware=hardware,
                    device_uuids=native_index.device_uuids,
                    registry=registry,
                    source_report_sha256=source_report["sha256"],
                    sealed_communication_artifacts=sealed_communication_artifacts,
                )
                for s in scopes:
                    claim(step_id, s["native_activity_rows"], "rowid")
                if lifecycle:
                    reason = "; ".join(lifecycle)
                    for s in scopes:
                        for tag in lifecycle:
                            if tag not in s["critical_unknowns"]:
                                s["critical_unknowns"].append(tag)
                        invalidate_metrics(s, reason, partial=True)
                        s["nvtx_label"] = format_scope_nvtx_label(
                            s,
                            prefix=s["nvtx_label"].split(" | ", 1)[0],
                            duration_ns=s["gpu_duration_ns"],
                            collective_only=(
                                s.get("collective_count", 0) > 0
                                and s.get("collective_count") == s.get("op_count")
                                and s.get("useful_flops") == 0
                            ),
                        )
                eager_step["critical_unknowns"] = sorted(
                    set(unknowns)
                    | set(eager_step["critical_unknowns"])
                    | {
                        f"scope={s['scope_id']}:{tag}"
                        for s in scopes
                        for tag in lifecycle
                    }
                )
                eager_step["eager_native_timing"] = timing
                steps.append(eager_step)
                all_rows.extend(scopes)
                sources[row["eager_sidecar"]["path"]] = row["eager_sidecar"]
                continue
            if not _has_payload(row):
                unknowns.append(
                    row.get("unavailable_reason") or "collector_metadata_unavailable"
                )
                steps.append(
                    {**row, "critical_unknowns": unknowns, "graph_node_ids": []}
                )
                continue

            cap_path, pay_path = Path(row["capture_file"]), Path(
                row["binary_payload"]["path"]
            )
            current = decode_replay(
                read_graph_capture(cap_path), row, payload_path=pay_path
            )
            cap_key = str(cap_path.resolve())
            if cap_key not in comm_bindings:
                comm_bindings[cap_key] = bind_capture_communication(
                    current,
                    cap_path.parent,
                    sealed_artifacts=sealed_communication_artifacts,
                )
            for op in current["ops"]:
                if b := comm_bindings[cap_key].get(op["trace_label"]):
                    op["scalar_args"].update(b)
            slot, gen = (
                row["metadata_lease"]["slot"],
                row["metadata_lease"]["generation"],
            )
            _require(
                gen > leases.get(slot, 0),
                "Metadata lease generation reused or out of order",
            )
            _require(
                "slot_states" not in manifest
                or slot < sum(manifest["slot_states"].values()),
                "Metadata lease slot outside collector capacity",
            )
            leases[slot] = gen

            scopes, records, child_ops = _scopes(current)
            activities, evidence, join_unknowns = _join(native_index, row)
            claim(step_id, activities, "source_rowid")
            if mixed:
                evidence["attribution_mode"] = "cuda_graph_node_ids"
            replay = step_identity(row)
            unknowns.extend(join_unknowns)
            observer = set(current["observer_graph_node_ids"])
            activities = [a for a in activities if a["source"] not in observer]
            hw, cap_src = hardware_for_analysis(
                current["hardware"], hardware
            ), file_source(cap_path)
            tkey = (cap_src["path"], cap_src["sha256"])
            if tkey not in typed_cache:
                typed_cache[tkey] = _capture_node_requirements(
                    current, scopes, observer
                )
            requirements, node_index = typed_cache[tkey]
            conflicts, owners = (
                _node_activity_conflicts(node_index, activities),
                node_index["owners"],
            )
            by_scope = {k: [] for k in scopes}
            source_nodes = {a["source"] for a in activities}
            outside = source_nodes - owners.keys()
            if outside:
                unknowns.append("correlated_nodes_outside_capture_scopes")
            for act in activities:
                for k in owners.get(act["source"], ()):
                    by_scope[k].append(act)

            common = {
                **engine_evidence(
                    current,
                    hw,
                    native_index.device_uuids,
                    current.get("static_metadata", {}).get("profile_config_sha256"),
                ),
                "capture_sha256": cap_src["sha256"],
                "replay_identity": {**replay, "process_id": row.get("process_id")},
                "join_evidence": evidence,
            }
            engine_ctx, attributed, step_rows = {}, set(), []
            for identity, scope in scopes.items():
                label, selected, exp = (
                    scope["trace_label"],
                    by_scope[identity],
                    requirements[identity],
                )
                required, nodes = exp["activity_required"], {
                    a["source"] for a in selected
                }
                missing = required - nodes
                invalid = (
                    ["missing_captured_scope_node_activities"]
                    if not nodes or missing
                    else []
                ) + (
                    ["activity_conflicts_with_captured_node_type"]
                    if exp["owned"] & conflicts
                    else []
                )
                if not invalid:
                    attributed.add(identity)
                intervals = [(a["start"], a["end"]) for a in selected]
                fields = {
                    **activity_projection(selected, by_correlation=False),
                    "gpu_activity_sum_ns": sum(b - a for a, b in intervals),
                    "gpu_activity_union_ns": union_duration(intervals),
                    "quantity_scope": "per_rank",
                    "scope_id": identity,
                    "parent_scope_id": scope["parent_scope_id"],
                    "native_nvtx_label": scope["display_name"],
                    "graph_node_ids": sorted(nodes),
                    "owned_graph_node_ids": sorted(exp["owned"]),
                    "activity_required_graph_node_ids": sorted(required),
                    "dependency_graph_node_ids": sorted(exp["dependency"]),
                    "missing_graph_node_ids": sorted(missing),
                    "replay_node_ids": sorted({a["node"] for a in selected}),
                    "critical_unknowns": invalid,
                }
                step_rows.append(fields)
                if records[label][0] == "op":
                    engine_ctx[label] = {
                        "complete_join": not join_unknowns and not invalid,
                        **common,
                        "scope_identity": {"scope_id": identity, "trace_label": label},
                        "source_node_ids": fields["owned_graph_node_ids"],
                        "activity_required_source_node_ids": fields[
                            "activity_required_graph_node_ids"
                        ],
                        "dependency_source_node_ids": fields[
                            "dependency_graph_node_ids"
                        ],
                        "activity_bindings": selected,
                    }
            current["analysis"] = registry.analyze_recorded(
                current, engine_context=engine_ctx
            )
            costs = costs_by_label(current)
            step_fields = {
                "rank": current["rank"],
                "iter_id": row["serving_step"],
                "serving_step": row["serving_step"],
                **replay,
                **({"attribution_mode": "cuda_graph_node_ids"} if mixed else {}),
            }
            step_errors, op_metrics = lifecycle + join_unknowns, {}
            for pass_ops in (True, False):
                for fields in step_rows:
                    identity = fields["scope_id"]
                    kind, rec = records[scopes[identity]["trace_label"]]
                    if (kind == "op") != pass_ops:
                        continue
                    children = child_ops[identity]
                    uncovered = set(fields["graph_node_ids"])
                    for k in children:
                        uncovered.difference_update(requirements[k]["owned"])
                    fields.update(step_fields)
                    _graph_metrics(
                        fields,
                        kind,
                        rec,
                        [costs[scopes[k]["trace_label"]] for k in children],
                        hw,
                        uncovered,
                        step_errors,
                        member_metrics=(
                            () if pass_ops else [op_metrics[k] for k in children]
                        ),
                    )
                    if pass_ops:
                        op_metrics[identity] = fields
            all_rows.extend(step_rows)
            bin_src = file_source(pay_path)
            sources[cap_key], sources[str(pay_path.resolve())] = cap_src, bin_src
            if current.get("unavailable_integer_metadata"):
                unknowns.append("capture_integer_metadata_unavailable")
            steps.append(
                {
                    **evidence,
                    "rank": current["rank"],
                    "serving_step": row["serving_step"],
                    "graph_node_ids": sorted(source_nodes - {None}),
                    "uncovered_graph_node_ids": sorted(outside - {None}),
                    "unidentified_activity_count": sum(
                        a["source"] is None for a in activities
                    ),
                    "observer_graph_node_ids": sorted(observer),
                    **scope_coverage(step_rows, attributed, unknowns),
                    "capture_file": cap_src,
                    "binary_payload": bin_src,
                    "replay_analysis": current["analysis"],
                    "hardware": asdict(hw),
                }
            )

    return {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "rank": manifest["rank"],
        "execution_mode": (
            "cuda_graph_replay_and_eager" if mixed else "cuda_graph_replay"
        ),
        "evidence_kind": evidence_kind,
        "quantity_scope": "per_rank",
        "steps": steps,
        "critical_unknowns": sorted(set(whole_unknowns)),
        "global_critical_unknowns": sorted(set(lifecycle)),
        "whole_run_status": (
            "partial"
            if whole_unknowns or any(s["critical_unknowns"] for s in steps)
            else "complete"
        ),
        "collector_window": {
            "manifest": manifest,
            "dropped_steps": [
                {
                    k: s.get(k)
                    for k in (
                        "forward_id",
                        "step_id",
                        "request_ids",
                        "unavailable_reason",
                    )
                }
                for s in steps
                if s.get("unavailable_reason") is not None
            ],
        },
        "provenance": {
            "report": source_report,
            "database": file_source(database),
            "replays": file_source(replays),
            "window": file_source(window),
            "artifacts": list(sources.values()),
            **(
                {
                    "sealed_communication_sources": list(
                        sealed_communication_artifacts.values()
                    )
                }
                if sealed_communication_artifacts is not None
                else {}
            ),
            **({"eager_projection": file_source(eager_projection)} if mixed else {}),
        },
        "device_analysis": {
            "timing_kind": (
                "nsight_mixed_graph_eager" if mixed else "nsight_graph_node_ids"
            ),
            "source_report": str(report.resolve()),
            "source_report_sha256": source_report["sha256"],
            "timing_definition": (
                "last exactly attributed GPU activity end minus first start"
                if mixed
                else "last associated graph-node activity end minus first start"
            ),
            "timestamp_unit": "ns",
            "scopes": all_rows,
        },
    }
