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
import importlib
import inspect
import json
import sqlite3
import subprocess
import tempfile
from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tokenspeed_kernel.op_profile import CostRegistry
from tokenspeed_kernel.profile_native_activity import open_trace
from tokenspeed_kernel.profile_native_report import (
    export_sqlite,
    file_source,
    fingerprint_file,
)
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    analyze_utilization,
    hardware_for_analysis,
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


def annotate_torch_trace(report: dict, trace: dict, hardware: HardwareProfile) -> dict:
    """Add rank-local projected GPU ranges to a Kineto Chrome trace.

    Pass ProfileSession.report(), the matching torch.profiler trace and the
    measured device's hardware profile. Keep the original events unchanged.
    Launch timestamps select scope membership. Only correlated device activity
    supplies the GPU duration, including gaps between the first and last kernels.
    """
    labels = {r["trace_label"] for r in report["ops"] + report["layers"]}
    scopes = {}
    launches = []
    activity = defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] != "X":
            continue
        category = event.get("cat")
        identity = event.get("args", {}).get("correlation")
        if category == "user_annotation" and event["name"] in labels:
            if event["name"] in scopes:
                raise ValueError("Duplicate TokenSpeed scope in Torch trace")
            scopes[event["name"]] = event
        elif identity is not None:
            if category in ("cuda_runtime", "cuda_driver"):
                launches.append(event)
            elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
                activity[identity].append(event)
    if not labels or scopes.keys() != labels:
        raise ValueError("Torch trace does not match the recorded scopes")
    threads = {(e["pid"], e["tid"]) for e in scopes.values()}
    if len(threads) != 1:
        raise ValueError("Expected a single eager recording thread")
    launches = sorted(
        (e["ts"], e["args"]["correlation"])
        for e in launches
        if (e["pid"], e["tid"]) in threads
    )
    times = [ts for ts, _ in launches]
    timings, spans = [], {}
    devices = set()
    for label, event in scopes.items():
        start, end = event["ts"], event["ts"] + event["dur"]
        window = launches[bisect_left(times, start) : bisect_left(times, end)]
        gpu = [e for _, key in window for e in activity[key] if e["dur"] > 0]
        duration = 0
        if gpu:
            devices.update(e["pid"] for e in gpu)
            first = min(e["ts"] for e in gpu)
            duration = max(e["ts"] + e["dur"] for e in gpu) - first
            spans[label] = (first, duration)
        timings.append(
            ScopeTiming(
                label,
                round(start * 1000),
                round(end * 1000),
                duration * 1000,
                None if gpu else "no correlated CUDA activity",
            )
        )
    if len(devices) > 1:
        raise ValueError("A rank-local trace requires one CUDA device")
    events = []
    rows = analyze_utilization(report, timings, hardware)
    for row in rows:
        label = row["trace_label"]
        if label not in spans:
            continue
        start, duration = spans[label]
        track = (
            "Op"
            if row["kind"] == "op"
            else ("Model" if row["layer_id"] is None else "Layer")
        )
        events.append(
            dict(
                name=row["nvtx_label"],
                cat="tokenspeed",
                ph="X",
                pid=f"TokenSpeed rank {report['rank']}",
                tid=track,
                ts=start,
                dur=duration,
                args={"scope": label, "iteration": row["iter_id"]},
            )
        )
    return {
        **trace,
        "traceEvents": [*trace["traceEvents"], *events],
        "tokenspeed": {"scopes": rows},
    }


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
