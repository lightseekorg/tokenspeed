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

"""Decode the same Nsight launch fingerprints for Graph and eager analysis."""

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

GPU_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "memcpy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
    "CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS": "mem_decompress",
}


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


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def engine_evidence(row, hardware, uuids, config_sha256):
    return dict(
        run_id=row["run_id"],
        rank=row["rank"],
        hardware={"device": hardware.device, "selection": hardware.selection},
        native_device_uuids=uuids,
        profile_config_sha256=config_sha256,
    )


def open_trace(path: Path):
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def trace_tables(db):
    return {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def scope_records(report):
    for kind, records in (("op", report["ops"]), ("layer", report["layers"])):
        for record in records:
            yield kind, record


def ancestors(scope, scopes):
    seen = {scope.get("scope_id")}
    parent = scope.get("parent_scope_id")
    while parent is not None:
        if parent in seen or parent not in scopes:
            raise ValueError("Cycle or missing parent in recorded scope ancestry")
        seen.add(parent)
        scope = scopes[parent]
        yield scope
        parent = scope.get("parent_scope_id")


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
