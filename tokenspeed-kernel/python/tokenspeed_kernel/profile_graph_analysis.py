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

"""Offline current-replay costs and exact Nsight CUDA graph provenance.

This module never imports model execution or initializes CUDA. Serialized rule
names are looked up only in an explicitly constructed CostRegistry.
"""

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
    open_trace,
    trace_tables,
)
from tokenspeed_kernel.profile_nsys import (
    activity_projection,
    analyze_eager_step,
    engine_evidence,
    iter_gpu_activities,
    merge_forward_binding,
    scope_coverage,
    step_identity,
    union_duration,
)
from tokenspeed_kernel.profile_utilization import (
    costs_by_label,
    hardware_for_analysis,
    integer,
    invalidate_metrics,
    scope_records,
    scope_row,
)


def read_replay_index(path: Path, manifest: dict):
    """Index ready records and late bindings for one collector window."""
    identity = manifest["run_id"], manifest["rank"]
    ready, bindings = {}, {}
    with path.open() as stream:
        records = (json.loads(line) for line in stream if line.strip())
        for index, row in enumerate(records):
            if (row.get("run_id"), row.get("rank")) != identity:
                raise ValueError("Cross-run/rank replay index")
            event = row.get("event")
            if event == "window_started":
                if index or any(
                    not integer(row.get(key), minimum=1)
                    or row[key] != manifest.get(key)
                    for key in ("start_step", "num_steps")
                ):
                    raise ValueError("Invalid or misplaced collector window header")
                continue
            if event not in {"forward_identity_bound", "device_results_ready"}:
                raise ValueError(f"Unsupported replay index event: {event!r}")
            step = row["step_id"]
            if not isinstance(step, str) or not step:
                raise ValueError("Invalid replay step identity")
            if event == "forward_identity_bound":
                if bindings.setdefault(step, row) != row:
                    raise ValueError("Ambiguous late ForwardId binding")
            elif step in ready:
                raise ValueError("Duplicate device-ready step identity")
            else:
                ready[step] = row
    return ready, bindings


def read_graph_capture(path: Path) -> dict:
    capture = json.loads(path.read_text())
    if (
        capture.get("schema_version") != 1
        or capture.get("execution_mode") != "cuda_graph_capture"
    ):
        raise ValueError("Unsupported graph capture schema")
    return capture


def validate_capture_identity(capture: dict, row: dict) -> None:
    for name in ("run_id", "rank", "capture_id", "process_id"):
        if capture.get(name) != row.get(name):
            raise ValueError(f"Capture/replay {name} mismatch")


def decode_replay(capture: dict, row: dict, *, payload_path: Path) -> dict:
    """Validate one owned lease and decode its exact binary integer snapshots.

    Byte counts, SHA256, offset alignment/bounds, nonoverlap, integer dtype and
    declared tensor element counts must all agree. Capture-time tensor values
    are cleared before loading this replay's values, including missing snapshots.
    Returns a fresh report with real OpRecord-compatible metadata.
    """
    validate_capture_identity(capture, row)
    if not integer(row.get("serving_step")):
        raise ValueError("Invalid serving step identity")
    step = row["step_id"]
    if step != f"{row['run_id']}:r{row['rank']}:s{row['serving_step']}":
        raise ValueError("Step identity mismatch")
    lease = row.get("metadata_lease")
    if (
        not isinstance(lease, dict)
        or lease.get("step_id") != step
        or not (
            integer(lease.get("slot")) and integer(lease.get("generation"), minimum=1)
        )
    ):
        raise ValueError("Missing or mismatched metadata lease generation")
    payload = row["binary_payload"]
    raw = payload_path.read_bytes()
    if (
        not integer(payload.get("bytes"))
        or len(raw) != payload["bytes"]
        or len(raw) != capture["integer_metadata_bytes"]
        or hashlib.sha256(raw).hexdigest() != payload.get("sha256")
    ):
        raise ValueError("Replay payload size/SHA256 mismatch")
    report = copy.deepcopy(capture)
    ops = {op["trace_label"]: op for op in report["ops"]}
    if len(ops) != len(report["ops"]):
        raise ValueError("Duplicate op identity")
    for op in ops.values():
        op["tensor_values"] = dict.fromkeys(op.get("tensor_values", ()))
    occupied, identities = [], set()
    for item in capture["integer_snapshots"]:
        label, name = item["trace_label"], item["name"]
        if label not in ops or (label, name) in identities:
            raise ValueError("Unknown or duplicate integer snapshot identity")
        identities.add((label, name))
        op = ops[label]
        tensor = op["inputs"].get(name)
        dtype = item["dtype"]
        if dtype not in {"torch.int32", "torch.int64"} or tensor is None:
            raise ValueError("Unsupported integer snapshot dtype or tensor")
        size, code = (4, "i") if dtype == "torch.int32" else (8, "q")
        count, offset = item["count"], item["offset"]
        if not integer(count) or not integer(offset):
            raise ValueError("Invalid integer snapshot count/offset")
        shape = tensor["shape"]
        if not 1 <= len(shape) <= 2:
            raise ValueError("Invalid integer tensor rank")
        if not all(map(integer, shape)):
            raise ValueError("Invalid integer tensor shape")
        end = offset + count * size
        if (
            tensor["dtype"] != dtype
            or tensor["logical_bytes"] != count * size
            or prod(shape) != count
            or offset % size
            or end > len(raw)
            or (
                count and any(offset < stop and start < end for start, stop in occupied)
            )
        ):
            raise ValueError(
                "Integer snapshot alignment, bounds, shape or overlap mismatch"
            )
        if count:
            occupied.append((offset, end))
        op["tensor_values"][name] = struct.unpack_from(f"<{count}{code}", raw, offset)
    return report


def _scopes(capture: dict) -> tuple[dict, dict, dict]:
    scopes = {item["scope_id"]: item for item in capture["graph_scopes"]}
    if len(scopes) != len(capture["graph_scopes"]):
        raise ValueError("Duplicate graph scope ID")
    records = {
        record["trace_label"]: (kind, record) for kind, record in scope_records(capture)
    }
    labels = {item["trace_label"] for item in scopes.values()}
    if (
        len(labels) != len(scopes)
        or labels != set(records)
        or len(records) != len(capture["ops"]) + len(capture["layers"])
    ):
        raise ValueError("Every graph scope needs exactly one metadata record")
    child_ops = {key: [] for key in scopes}
    for identity, scope in scopes.items():
        chain = (scope, *ancestors(scope, scopes))
        if records[scope["trace_label"]][0] == "op":
            for parent in chain:
                child_ops[parent["scope_id"]].append(identity)
        if any(not integer(node, minimum=1) for node in scope["graph_node_ids"]):
            raise ValueError("Invalid capture graph node ID")
    return scopes, records, child_ops


def _capture_node_requirements(
    capture: dict, scopes: dict, observer: set
) -> tuple[dict, dict]:
    """Index static types and scope node sets once for an immutable capture.

    CUDA 12.9.1: Empty=5, WaitEvent=6, EventRecord=7 require no independent
    activity. Every other or unavailable type remains activity-required.
    https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__TYPES.html
    """
    containing = {}
    for scope in scopes.values():
        for node in scope["graph_node_ids"]:
            containing.setdefault(node, set()).add(scope["graph_id"])
    graphs = {scope["graph_id"] for scope in scopes.values()}
    evidence, dependency, tables = {}, set(), {}
    activity_tables = {
        0: "CUPTI_ACTIVITY_KIND_KERNEL",
        1: "CUPTI_ACTIVITY_KIND_MEMCPY",
        2: "CUPTI_ACTIVITY_KIND_MEMSET",
    }
    for item in capture.get("graph_node_types", []):
        node, graph = item.get("graph_node_id"), item.get("graph_id")
        kind = item.get("cuda_graph_node_type")
        if (
            not integer(node, minimum=1)
            or node in evidence
            or not integer(graph)
            or (kind is not None and not integer(kind))
        ):
            raise ValueError("Invalid or duplicate capture graph node type identity")
        if graph not in containing.get(node, graphs if node in observer else set()):
            raise ValueError("Graph node type belongs to another capture graph")
        evidence[node] = item
        if capture.get("graph_node_type_api") != "cudaGraphNodeGetType" or item.get(
            "unavailable_reason"
        ):
            continue
        if kind in {5, 6, 7}:
            dependency.add(node)
        elif kind in activity_tables:
            tables[node] = activity_tables[kind]
    requirements, owners = {}, {}
    for identity, scope in scopes.items():
        owned = set(scope["graph_node_ids"]) - observer
        for node in owned:
            owners.setdefault(node, []).append(identity)
        requirements[identity] = dict(
            owned=owned,
            dependency=owned & dependency,
            activity_required=owned - dependency,
        )
    return requirements, dict(
        dependency=dependency, activity_tables=tables, owners=owners
    )


def _node_activity_conflicts(index: dict, activities: list) -> set:
    return {
        item["source"]
        for item in activities
        if item["source"] in index["dependency"]
        or (
            item["source"] in index["activity_tables"]
            and item["table"] != index["activity_tables"][item["source"]]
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
        """Distinguish an invalid range from a valid one with no launches."""
        if (
            native.end is None
            or native.end < native.start
            or native.end_global_tid not in (None, native.global_tid)
        ):
            return None
        return [
            launch
            for launch in self.launches.get(native.global_tid, [])
            if launch.start is not None
            and launch.end is not None
            and launch.start >= native.start
            and launch.end <= native.end
        ]


def _single_visible_gpu(db, tables):
    # Nsight 2024.6 can emit logical device 0 for a single masked GPU while
    # TARGET_INFO_GPU lists all physical devices. Never infer a mask from the
    # analyzer's environment or from the UUID we are about to validate.
    if not {"META_DATA_CAPTURE", "TARGET_INFO_CUDA_CONTEXT_INFO"} <= tables:
        return None
    masks = [
        value.split("=", 1)[1].strip('"')
        for (value,) in db.execute(
            "SELECT value FROM META_DATA_CAPTURE WHERE name LIKE '%:ENVIRONMENT_VARIABLE' "
            "AND value GLOB 'CUDA_VISIBLE_DEVICES=*'"
        )
    ]
    if len(masks) != 1 or not masks[0].isdecimal():
        return None
    contexts = db.execute(
        "SELECT DISTINCT processId,deviceId FROM TARGET_INFO_CUDA_CONTEXT_INFO"
    ).fetchall()
    return masks[0] if len(contexts) == 1 and contexts[0][1] == 0 else None


def _read_native_index(db: sqlite3.Connection, replays: list[dict]) -> _NativeIndex:
    """Read each native table once; retain only recorded replay identities."""
    tables = trace_tables(db)
    index = _NativeIndex(tables, {}, {}, {}, {}, set(), {}, {}, {})
    # Nsight device IDs are not Torch CUDA_VISIBLE_DEVICES ordinals. Bind them
    # through the native device UUID table, retaining unknown/ambiguous mappings.
    for table in ("TARGET_INFO_GPU", "CUPTI_ACTIVITY_KIND_DEVICE"):
        if table not in tables:
            continue
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        identity = "id" if "id" in columns else "deviceId"
        if identity not in columns or "uuid" not in columns:
            continue
        major = "computeMajor" if "computeMajor" in columns else "smMajor"
        minor = "computeMinor" if "computeMinor" in columns else "smMinor"
        capability = (
            f",{major},{minor}"
            if major in columns and minor in columns
            else ",NULL,NULL"
        )
        query = f"SELECT {identity},uuid{capability} FROM {table}"
        params = ()
        if "cuDevice" in columns and "CUPTI_ACTIVITY_KIND_DEVICE" not in tables:
            mask = _single_visible_gpu(db, tables)
            if mask is not None:
                query = f"SELECT 0,uuid{capability} FROM {table} WHERE cuDevice=?"
                params = (mask,)
        for device_id, raw_uuid, compute_major, compute_minor in db.execute(
            query, params
        ):
            if isinstance(raw_uuid, bytes):
                value = raw_uuid.hex()
            elif isinstance(raw_uuid, str):
                value = raw_uuid.lower().removeprefix("gpu-").replace("-", "")
            else:
                continue
            if len(value) != 32 or any(
                char not in "0123456789abcdef" for char in value
            ):
                continue
            previous = index.device_uuids.get(device_id)
            if previous is not None and previous["uuid"] != value:
                index.device_uuids[device_id] = {
                    "uuid": None,
                    "table": "conflicting native UUID mappings",
                }
            else:
                index.device_uuids[device_id] = {
                    "uuid": value,
                    "table": table,
                    "compute_capability": (
                        f"{compute_major}.{compute_minor}"
                        if compute_major is not None and compute_minor is not None
                        else previous.get("compute_capability") if previous else None
                    ),
                }
    required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME"}
    if required - tables:
        return index
    identities = {
        (
            row.get("process_id"),
            row.get("replay_thread_id"),
            row.get("replay_nvtx_label"),
        )
        for row in replays
        if integer(row.get("process_id"), minimum=1)
        and integer(row.get("replay_thread_id"), minimum=1)
        and isinstance(row.get("replay_nvtx_label"), str)
    }
    pids = sorted({identity[0] for identity in identities})
    if not pids:
        return index
    parameters = ",".join("?" for _ in pids)
    for row in db.execute(
        f"""SELECT n.start,n.end,n.globalTid,n.endGlobalTid,
        COALESCE(s.value,n.text) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
        WHERE ((n.globalTid >> 24)&16777215) IN ({parameters})""",
        pids,
    ):
        start, end, global_tid, end_global_tid, label = row
        key = ((global_tid >> 24) & 16777215, global_tid & 16777215, label)
        if key in identities:
            index.ranges.setdefault(key, []).append(
                _NativeRange(start, end, global_tid, end_global_tid)
            )
    # Count every runtime row, including non-launch calls, to retain the strict
    # per-process correlation uniqueness check. SQL keeps the original API-name
    # predicate; no kernel name or GPU timestamp assigns an activity to an op.
    for row in db.execute(
        f"""SELECT r.start,r.end,r.globalTid,r.correlationId,
        (s.value='cudaGraphLaunch' OR s.value LIKE 'cudaGraphLaunch_v%'
        OR s.value LIKE 'cudaGraphLaunch_ptsz%') FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        LEFT JOIN StringIds s ON r.nameId=s.id
        WHERE ((r.globalTid >> 24)&16777215) IN ({parameters})""",
        pids,
    ):
        start, end, global_tid, correlation, is_launch = row
        pid = (global_tid >> 24) & 16777215
        if correlation is not None:
            key = (pid, correlation)
            index.runtime_counts[key] = index.runtime_counts.get(key, 0) + 1
        if is_launch:
            index.launches.setdefault(global_tid, []).append(
                _NativeLaunch(start, end, correlation)
            )
    correlations = set()
    for ranges in index.ranges.values():
        if len(ranges) != 1:
            continue
        launches = index.launches_in(ranges[0])
        if launches and len(launches) == 1 and launches[0].correlation is not None:
            correlations.add(launches[0].correlation)
    if "CUDA_GRAPH_NODE_EVENTS" in tables:
        for node, original, global_tid in db.execute(
            f"""SELECT graphNodeId,originalGraphNodeId,globalTid
            FROM CUDA_GRAPH_NODE_EVENTS WHERE originalGraphNodeId IS NOT NULL
            AND originalGraphNodeId!=0 AND ((globalTid >> 24)&16777215) IN ({parameters})""",
            pids,
        ):
            pid = (global_tid >> 24) & 16777215
            clones = index.clones.setdefault(pid, {})
            if node in clones and clones[node] != original:
                index.clone_conflicts.add(pid)
            clones[node] = original
    if not correlations:
        return index
    for process, correlation, node, activity in iter_gpu_activities(
        db, correlations, pids=pids
    ):
        activity["node"] = node
        index.activities.setdefault((process & 0xFFFFFF, correlation), []).append(
            activity
        )
    return index


def _join(index: _NativeIndex, replay: dict) -> tuple[list, dict, list[str]]:
    required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME"}
    if required - index.tables:
        return [], step_identity(replay), ["missing_native_sqlite_provenance_tables"]
    pid, tid = replay["process_id"], replay["replay_thread_id"]
    label = replay["replay_nvtx_label"]
    expected_label = f"tokenspeed.profile.replay | {replay['step_id']}"
    if (
        label != expected_label
        or not integer(pid, minimum=1)
        or not integer(tid, minimum=1)
    ):
        raise ValueError("Invalid replay label/process/thread identity")
    ranges = index.ranges.get((pid, tid, label), [])
    evidence = dict(step_identity(replay), replay_nvtx_label=label)
    if len(ranges) != 1:
        return [], evidence, ["missing_or_ambiguous_exact_replay_nvtx"]
    native = ranges[0]
    launches = index.launches_in(native)
    if launches is None:
        return [], evidence, ["incomplete_or_cross_thread_replay_nvtx"]
    if len(launches) != 1:
        return [], evidence, ["missing_or_ambiguous_exact_cudaGraphLaunch"]
    correlation = launches[0].correlation
    evidence["launch_correlation_id"] = correlation
    if index.runtime_counts.get((pid, correlation), 0) != 1:
        return [], evidence, ["ambiguous_runtime_correlation_id"]
    if pid in index.clone_conflicts:
        raise ValueError("Ambiguous same-process graph clone relation")
    clones = index.clones.get(pid, {})

    def source(node: int) -> int:
        key = (pid, node)
        if key in index.source_nodes:
            return index.source_nodes[key]
        seen = set()
        original = node
        while node in clones:
            if node in seen:
                raise ValueError("Cycle in graph clone relation")
            seen.add(node)
            node = clones[node]
        index.source_nodes[(pid, original)] = node
        return node

    activities = []
    for activity in index.activities.get((pid, correlation), []):
        if (
            not integer(activity["start"])
            or not integer(activity["end"])
            or activity["end"] <= activity["start"]
        ):
            raise ValueError("Invalid correlated activity timestamps")
        node = activity["node"]
        activities.append(
            dict(activity, source=source(node) if node else None, process_id=pid)
        )
    evidence["clone_relations"] = {str(key): value for key, value in clones.items()}
    evidence["correlated_activity_count"] = len(activities)
    return (
        activities,
        evidence,
        [] if activities else ["graph_launch_has_no_correlated_activities"],
    )


def _graph_metrics(fields, kind, record, entries, hardware, uncovered, errors):
    """Invalid evidence invalidates all metrics. Missing peaks affect only their own rate."""
    start = fields["gpu_start_ns"]
    duration = fields["gpu_end_ns"] - start if start is not None else 0
    metrics = scope_row(kind, record, entries, duration, hardware)
    invalid = fields["critical_unknowns"]
    fields["source_nodes_outside_opted_in_ops"] = sorted(uncovered)
    if uncovered:
        invalid.append("gpu_nodes_outside_costed_ops")
    complete = 0 < metrics["op_count"] == metrics["covered_op_count"]
    if not complete:
        invalid.append("cost_coverage_incomplete")
    if record.get("error"):
        invalid.append("recorded_scope_error")
    invalid.extend(errors)
    missing = []
    for quantity, rate, resource in (
        ("useful_flops", "mfu_total", "compute"),
        ("estimated_hbm_bytes", "estimated_mbu", "hbm"),
    ):
        if metrics.get(quantity) and metrics.get(rate) is None:
            missing.append(f"{resource}_normalization_unavailable")
    if complete and any(
        entry["cost"]["estimated_hbm_bytes"] is None for entry in entries
    ):
        missing.append("hbm_estimate_unavailable")
    if invalid:
        invalidate_metrics(metrics, "; ".join(invalid), partial=True)
    invalid.extend(missing)
    fields.update(metrics)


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
    """Join device-ready steps with their same-run SQLite export, per rank.

    Synthetic fixtures verify the joins only. The registry must be trusted by
    the caller. Missing ownership or costs stay explicit in critical_unknowns.
    """
    if evidence_kind not in {"nsight_capture", "synthetic_cpu_fixture"}:
        raise ValueError("Select the evidence kind explicitly")
    manifest = json.loads(window.read_text())
    if (
        manifest.get("schema") != "tokenspeed.profile_window/v1"
        or not isinstance(manifest.get("run_id"), str)
        or not manifest["run_id"]
        or not integer(manifest.get("rank"))
    ):
        raise ValueError("Unsupported collector window schema")
    if sealed_communication_artifacts is None:
        sealed_communication_artifacts = capture_inventory(
            window.resolve().parent, run_id=manifest["run_id"]
        )
    ready, bindings = read_replay_index(replays, manifest)
    leases, forward_steps = {}, {}
    all_rows, steps, sources = [], [], {}
    lifecycle_unknowns = []
    unavailable = [
        row for row in ready.values() if row.get("unavailable_reason") is not None
    ]

    def has_payload(row):
        return (
            row.get("unavailable_reason") is None
            and row.get("binary_payload")
            and row.get("capture_file")
        )

    persisted = [row for row in ready.values() if has_payload(row)]
    eager = [row for row in ready.values() if row.get("eager_sidecar") is not None]
    mixed = bool(eager)
    if mixed and eager_projection is None:
        raise ValueError(
            "Mixed native analysis requires the same-report eager projection"
        )
    if mixed and set(bindings) - set(ready):
        raise ValueError("Late ForwardId binding lacks a device-ready step")
    claimed_activities = {}

    def claim_activities(step, activities, row_key):
        for item in activities:
            identity = item["table"], item[row_key]
            if claimed_activities.setdefault(identity, step) != step:
                raise ValueError(
                    "Native GPU activity belongs to multiple serving steps"
                )

    source_report = file_source(report)
    # Account for explicit dropped rows separately. A flushed, fingerprinted
    # payload remains valid when a different step could not be persisted.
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
        or any(row.get("binary_payload") for row in unavailable)
    ):
        lifecycle_unknowns.append("collector_window_incomplete")
    if not ready:
        lifecycle_unknowns.append("no_selected_device_ready_steps")
    whole_window_unknowns = list(lifecycle_unknowns)
    if unavailable:
        whole_window_unknowns.append("collector_metadata_dropped")
    communication_bindings = {}
    typed_capture_cache = {}
    with open_trace(database) as db:
        native_index = _read_native_index(db, persisted)
        for step_id, original in ready.items():
            row = dict(original)
            if step_id in bindings:
                merge_forward_binding(row, bindings[step_id])
            unknowns = list(lifecycle_unknowns)
            if not integer(row.get("forward_id")):
                unknowns.append("forward_identity_unavailable")
            elif row["forward_id"] in forward_steps:
                raise ValueError("One ForwardId maps to multiple replay steps")
            else:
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
                for scope in scopes:
                    claim_activities(step_id, scope["native_activity_rows"], "rowid")
                eager_step["critical_unknowns"] = sorted(
                    set(unknowns) | set(eager_step["critical_unknowns"])
                )
                eager_step["eager_native_timing"] = timing
                steps.append(eager_step)
                all_rows.extend(scopes)
                artifact = row["eager_sidecar"]
                sources[artifact["path"]] = artifact
                continue
            if not has_payload(row):
                unknowns.append(
                    row.get("unavailable_reason") or "collector_metadata_unavailable"
                )
                steps.append(dict(row, critical_unknowns=unknowns, graph_node_ids=[]))
                continue
            capture_path = Path(row["capture_file"])
            capture = read_graph_capture(capture_path)
            payload_path = Path(row["binary_payload"]["path"])
            current = decode_replay(capture, row, payload_path=payload_path)
            capture_key = str(capture_path.resolve())
            if capture_key not in communication_bindings:
                communication_bindings[capture_key] = bind_capture_communication(
                    current,
                    capture_path.parent,
                    sealed_artifacts=sealed_communication_artifacts,
                )
            for op in current["ops"]:
                binding = communication_bindings[capture_key].get(op["trace_label"])
                if binding:
                    op["scalar_args"].update(binding)
            lease = row["metadata_lease"]
            slot, generation = lease["slot"], lease["generation"]
            if generation <= leases.get(slot, 0):
                raise ValueError("Metadata lease generation reused or out of order")
            if "slot_states" in manifest and slot >= sum(
                manifest["slot_states"].values()
            ):
                raise ValueError("Metadata lease slot outside collector capacity")
            leases[slot] = generation
            scopes, records, child_ops = _scopes(current)
            activities, evidence, join_unknowns = _join(native_index, row)
            if mixed:
                claim_activities(step_id, activities, "source_rowid")
                evidence["attribution_mode"] = "cuda_graph_node_ids"
            replay = step_identity(row)
            unknowns.extend(join_unknowns)
            observer = set(current["observer_graph_node_ids"])
            activities = [item for item in activities if item["source"] not in observer]
            hw = hardware_for_analysis(current["hardware"], hardware)
            capture_source = file_source(capture_path)
            type_key = (capture_source["path"], capture_source["sha256"])
            if type_key not in typed_capture_cache:
                typed_capture_cache[type_key] = _capture_node_requirements(
                    current, scopes, observer
                )
            requirements, node_type_index = typed_capture_cache[type_key]
            type_conflicts = _node_activity_conflicts(node_type_index, activities)
            # A node may belong to an op, its layer and the model. Index these
            # once, preserving native activity order for engine matching.
            owners = node_type_index["owners"]
            by_scope = {key: [] for key in scopes}
            source_nodes = {item["source"] for item in activities}
            outside = source_nodes - owners.keys()
            if outside:
                unknowns.append("correlated_nodes_outside_capture_scopes")
            for item in activities:
                for key in owners.get(item["source"], ()):
                    by_scope[key].append(item)
            engine_context = {}
            config_hash = current.get("static_metadata", {}).get(
                "profile_config_sha256"
            )
            common = engine_evidence(
                current, hw, native_index.device_uuids, config_hash
            )
            common.update(
                capture_sha256=capture_source["sha256"],
                replay_identity=dict(replay, process_id=row.get("process_id")),
                join_evidence=evidence,
            )
            attributed_scopes, step_rows = set(), []
            for identity, scope in scopes.items():
                label = scope["trace_label"]
                selected = by_scope[identity]
                expected = requirements[identity]
                required = expected["activity_required"]
                nodes = {item["source"] for item in selected}
                missing = required - nodes
                invalid = []
                if not nodes or missing:
                    invalid.append("missing_captured_scope_node_activities")
                if expected["owned"] & type_conflicts:
                    invalid.append("activity_conflicts_with_captured_node_type")
                if not invalid:
                    attributed_scopes.add(identity)
                intervals = [(a["start"], a["end"]) for a in selected]
                fields = dict(
                    **activity_projection(selected, by_correlation=False),
                    gpu_activity_sum_ns=sum(b - a for a, b in intervals),
                    gpu_activity_union_ns=union_duration(intervals),
                    quantity_scope="per_rank",
                    scope_id=identity,
                    parent_scope_id=scope["parent_scope_id"],
                    native_nvtx_label=scope["display_name"],
                    graph_node_ids=sorted(nodes),
                    owned_graph_node_ids=sorted(expected["owned"]),
                    activity_required_graph_node_ids=sorted(required),
                    dependency_graph_node_ids=sorted(expected["dependency"]),
                    missing_graph_node_ids=sorted(missing),
                    replay_node_ids=sorted({item["node"] for item in selected}),
                    critical_unknowns=invalid,
                )
                step_rows.append(fields)
                if records[label][0] == "op":
                    engine_context[label] = dict(
                        complete_join=not join_unknowns and not invalid,
                        **common,
                        scope_identity={"scope_id": identity, "trace_label": label},
                        source_node_ids=fields["owned_graph_node_ids"],
                        activity_required_source_node_ids=fields[
                            "activity_required_graph_node_ids"
                        ],
                        dependency_source_node_ids=fields["dependency_graph_node_ids"],
                        activity_bindings=selected,
                    )
            current["analysis"] = registry.analyze_recorded(
                current, engine_context=engine_context
            )
            costs = costs_by_label(current)
            step_fields = dict(
                rank=current["rank"],
                iter_id=row["serving_step"],
                serving_step=row["serving_step"],
                **replay,
            )
            if mixed:
                step_fields["attribution_mode"] = "cuda_graph_node_ids"
            step_errors = lifecycle_unknowns + join_unknowns
            for fields in step_rows:
                identity = fields["scope_id"]
                kind, record = records[scopes[identity]["trace_label"]]
                children = child_ops[identity]
                entries = [costs[scopes[key]["trace_label"]] for key in children]
                uncovered = set(fields["graph_node_ids"])
                for key in children:
                    uncovered.difference_update(requirements[key]["owned"])
                fields.update(step_fields)
                _graph_metrics(
                    fields, kind, record, entries, hw, uncovered, step_errors
                )
            all_rows.extend(step_rows)
            binary_source = file_source(payload_path)
            sources[capture_key] = capture_source
            sources[str(payload_path.resolve())] = binary_source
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
                        item["source"] is None for item in activities
                    ),
                    "observer_graph_node_ids": sorted(observer),
                    **scope_coverage(step_rows, attributed_scopes, unknowns),
                    "capture_file": capture_source,
                    "binary_payload": binary_source,
                    "replay_analysis": current["analysis"],
                    "hardware": asdict(hw),
                }
            )
    provenance = dict(
        report=source_report,
        database=file_source(database),
        replays=file_source(replays),
        window=file_source(window),
        artifacts=list(sources.values()),
    )
    if sealed_communication_artifacts is not None:
        provenance["sealed_communication_sources"] = list(
            sealed_communication_artifacts.values()
        )
    if mixed:
        provenance["eager_projection"] = file_source(eager_projection)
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
        "critical_unknowns": sorted(set(whole_window_unknowns)),
        "global_critical_unknowns": sorted(set(lifecycle_unknowns)),
        "whole_run_status": (
            "partial"
            if whole_window_unknowns or any(step["critical_unknowns"] for step in steps)
            else "complete"
        ),
        "collector_window": {
            "manifest": manifest,
            "dropped_steps": [
                {
                    name: step.get(name)
                    for name in (
                        "forward_id",
                        "step_id",
                        "request_ids",
                        "unavailable_reason",
                    )
                }
                for step in steps
                if step.get("unavailable_reason") is not None
            ],
        },
        "provenance": provenance,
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
