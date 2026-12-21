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

"""Append utilization labels to a native Nsight report using its offline writer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

_VALID_TIMING_KINDS = frozenset(
    ("nsight_gpu_projection", "nsight_graph_node_ids", "nsight_mixed_graph_eager")
)
_HEX32 = re.compile(r"[0-9a-f]{32}")


def open_trace(path: Path):
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def trace_tables(db) -> set[str]:
    return {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def table_columns(db, table: str) -> list[str]:
    return [row[1] for row in db.execute(f'PRAGMA table_info("{table}")')]


def normalize_uuid(raw) -> str | None:
    if isinstance(raw, bytes):
        value = raw.hex()
    elif isinstance(raw, str):
        value = raw.lower().removeprefix("gpu-").replace("-", "")
    else:
        return None
    return value if _HEX32.fullmatch(value) else None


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


def roofline_label(metrics: dict) -> str:
    """Compare ideal compute, IO and communication times over a common GPU span."""
    flops, size = metrics.get("useful_flops"), metrics.get("estimated_hbm_bytes")
    intensity = (
        f"{flops / size:.4g}"
        if size is not None and size > 0 and flops is not None
        else "N/A"
    )
    fractions = {
        "compute": metrics.get("mfu_total"),
        "HBM": metrics.get("estimated_mbu"),
    }
    if metrics.get("collective_count") or metrics.get("comm_unavailable_reason"):
        fractions["communication"] = metrics.get("estimated_comm_utilization")
    limit = "N/A"
    if None not in fractions.values() and max(fractions.values()) > 0:
        peak = max(fractions.values())
        limit = "+".join(k for k, v in fractions.items() if v == peak)
    return f"AI={intensity} FLOP/B | roofline={limit}"


def communication_utilization_label(metrics: dict) -> str:
    value = metrics.get("estimated_comm_utilization")
    return "Est.CommBWUtil=" + ("N/A" if value is None else f"{value * 100:.3g}%")


def communication_rates(row: dict, *, directional: bool):
    """Format the collective rates shared by the two timeline exporters."""
    rates = (
        ("algbw_bytes_per_second", "commAlgBW"),
        ("busbw_bytes_per_second", "commBusBW"),
    )
    directional_rates = (
        ("estimated_comm_tx_payload_bytes_per_second", "Est.TXPayloadBW"),
        ("estimated_comm_rx_payload_bytes_per_second", "Est.RemoteRXPayloadBW"),
    )
    if directional and (
        row.get("communication_payload_model")
        or any(row.get(field) is not None for field, _ in directional_rates)
    ):
        rates += directional_rates
    for field, title in rates:
        value = row.get(field)
        yield f"{title}={'N/A' if value is None else f'{value / 1e9:.3g}GB/s'}"


def communication_diagnostics(row, *, native):
    if row.get("busbw_missing_reason"):
        yield f"comm N/A: {row['busbw_missing_reason']}"
    reason = row.get("estimated_comm_utilization_missing_reason")
    if reason or (native and row.get("estimated_comm_utilization") is None):
        yield "comm util N/A: " + (
            reason or "communication normalization metadata unavailable"
        )
    if row.get("estimated_comm_utilization_warning"):
        yield row["estimated_comm_utilization_warning"]
    if native and row.get("estimated_comm_reference_efficiency_warning"):
        yield row["estimated_comm_reference_efficiency_warning"]


def _percentage(row: dict, key: str) -> str:
    if row[key] is not None:
        return f"{row[key] * 100:.3g}%"
    known = row.get(f"{key}_known")
    return "N/A" if known is None else f"{known * 100:.3g}% (partial)"


def _mfu_display(row: dict):
    field = "mfu_total" if "mfu_total" in row else "mfu"
    return _percentage(row, field), row.get(f"{field}_missing_reason")


def _scope_message(row: dict) -> str:
    mfu, mfu_reason = _mfu_display(row)
    mbu = _percentage(row, "estimated_mbu")
    collective_only = (
        row.get("collective_count", 0) > 0 and row.get("useful_flops") == 0
    )
    parts = [row["native_nvtx_label"]]
    if row.get("collective_count") or row.get("comm_unavailable_reason"):
        parts.append(communication_utilization_label(row))
        parts.extend(communication_rates(row, directional=True))
        parts.append(f"GPU={row['gpu_duration_ns'] / 1000:.5g}us")
    util = f"Est.MBU(HBM)={mbu}"
    if not (row.get("kind") == "op" and collective_only):
        util = f"MFU_total={mfu} {util}"
    parts.extend((util, roofline_label(row)))
    loc = f"iter={row['iter_id']} layer={row['layer_id']}"
    if row.get("step_id") is not None:
        loc += f" step={row['step_id']} ForwardId={row.get('forward_id')}"
    if row.get("kind") == "op" and row.get("collective_count"):
        eff = row.get("estimated_comm_reference_efficiency")
        loc += f" CommRefEff={'N/A' if eff is None else f'{eff / 0.01:.3g}%'}"
        parts.append(loc)
        model = row.get("communication_payload_model")
        model_name = model.get("id") if isinstance(model, dict) else model
        direction = row.get("communication_bottleneck_direction")
        parts.extend(
            (
                "comm rates denominator=whole Op GPU span",
                "commAlgBW/commBusBW=NCCL-tests reference",
                f"Est.CommBWUtil model={model_name or 'N/A'} bottleneck={direction or 'N/A'}"
                " max(TX/capacity,RX/capacity); excludes unmodeled wire overhead",
                "CommRefEff=normalized bus BW/reference; not physical saturation",
                *communication_diagnostics(row, native=True),
            )
        )
    else:
        parts.append(loc)
    if row.get("kind") == "op" and row.get("comm_unavailable_reason"):
        parts.append(f"Comm=N/A: {row['comm_unavailable_reason']}")
    if row["mfu"] is None:
        parts.extend(
            f"MFU[{ct}]={val * 100:.3g}%"
            for ct, val in row["mfu_by_compute_type"].items()
        )
    reasons = sorted(
        {r for r in (mfu_reason, row["mbu_missing_reason"]) if r is not None}
    )
    if reasons:
        parts.append(f"N/A: {'; '.join(reasons)}")
    return " | ".join(parts)


def _display_groups(rows, default_rank):
    """Separate levels using recorded ancestry, never GPU-time containment."""
    key = lambda row: (
        row.get("rank", default_rank),
        row["iter_id"],
        row.get("scope_id"),
    )
    iterations = defaultdict(dict)
    for row in rows:
        rank, iteration, identity = key(row)
        if identity is not None:
            iterations[rank, iteration][identity] = row

    parents = lambda row: ancestors(row, iterations[key(row)[:2]])
    layer_ids, models = defaultdict(set), set()
    for row in rows:
        if row["kind"] == "layer" and row.get("scope_id") is not None:
            if row.get("parent_scope_id") is None and row["layer_id"] is None:
                models.add(key(row))
            for scope in (row, *parents(row)):
                layer_ids[key(scope)].add(row["layer_id"])
    models.update(identity for identity, ids in layer_ids.items() if len(ids) > 1)
    groups = defaultdict(list)
    for row in rows:
        rank = row.get("rank", default_rank)
        if row["kind"] == "op":
            level = (2, 0, "Op")
        elif row.get("layer_id") is None or key(row) in models or rank == "all":
            level = (0, 0, "Model")
        else:
            depth = sum(
                p["kind"] == "layer" and key(p) not in models for p in parents(row)
            )
            level = (1, depth, "Layer" if not depth else f"Module depth={depth}")
        groups[str(rank), *level].append(row)
    return groups


def fingerprint(db, table, fields):
    names = ",".join(f'"{field}"' for field in fields)
    sha, count = hashlib.sha256(), 0
    for row in db.execute(f'SELECT {names} FROM "{table}" ORDER BY {names}'):
        sha.update((repr(tuple(row)) + "\n").encode())
        count += 1
    return {"count": count, "sha256": sha.hexdigest(), "fields": fields}


def audit_nvtx_locators(raw, annotated):
    """Preserve full NVTX measurements while auditing export-local eventId."""
    schemas = [
        db.execute('PRAGMA table_info("NVTX_EVENTS")').fetchall()
        for db in (raw, annotated)
    ]
    columns = [row[1] for row in schemas[0]]
    if columns != [row[1] for row in schemas[1]]:
        raise ValueError("NVTX measurement schema changed")
    for schema in schemas:
        locators = [row for row in schema if row[1] == "eventId"]
        if (
            len(locators) != 1
            or locators[0][2].upper() != "INTEGER"
            or locators[0][5] != 1
        ):
            raise ValueError(
                "NVTX eventId must be the export-local integer primary key"
            )
    fields = [field for field in columns if field != "eventId"]
    names = ",".join(f'"{field}"' for field in fields)

    def groups(db):
        result: dict[str, list[int]] = {}
        for row in db.execute(f'SELECT "eventId",{names} FROM "NVTX_EVENTS"'):
            result.setdefault(repr(tuple(row[1:])), []).append(row[0])
        for ids in result.values():
            ids.sort()
        return result

    before, after = groups(raw), groups(annotated)
    if {k: len(v) for k, v in before.items()} != {k: len(v) for k, v in after.items()}:
        raise ValueError("NVTX measurement multiset changed outside eventId")

    def referenced_strings(db):
        refs = {
            row[0]
            for field in ("textId", "jsonTextId")
            if field in fields
            for row in db.execute(
                f'SELECT DISTINCT "{field}" FROM NVTX_EVENTS WHERE "{field}" IS NOT NULL'
            )
        }
        if not refs:
            return {}
        values = {
            r[0]: r[1]
            for r in db.execute("SELECT id,value FROM StringIds")
            if r[0] in refs
        }
        if values.keys() != refs:
            raise ValueError("NVTX referenced StringIds are missing")
        return values

    strings = referenced_strings(raw)
    if strings != referenced_strings(annotated):
        raise ValueError("NVTX referenced StringIds mapping changed")
    entries = [
        {
            "complete_measurement_sha256": hashlib.sha256(key.encode()).hexdigest(),
            "measurement_count": len(before[key]),
            "source_event_ids": before[key],
            "export_event_ids": after[key],
        }
        for key in sorted(before)
    ]
    return {
        "policy": "Only NVTX_EVENTS.eventId is an export-local locator; every other column and referenced StringIds mapping must match exactly as a multiset",
        "measurement_fields": fields,
        "source_row_count": sum(len(ids) for ids in before.values()),
        "export_row_count": sum(len(ids) for ids in after.values()),
        "measurement_group_count": len(entries),
        "duplicate_measurement_group_count": sum(
            len(ids) > 1 for ids in before.values()
        ),
        "changed_locator_group_count": sum(before[k] != after[k] for k in before),
        "source_unique_locator_count": len({v for ids in before.values() for v in ids}),
        "export_unique_locator_count": len({v for ids in after.values() for v in ids}),
        "referenced_string_count": len(strings),
        "referenced_strings_sha256": hashlib.sha256(
            repr(sorted(strings.items())).encode()
        ).hexdigest(),
        "measurement_groups": entries,
        "duplicate_identity_policy": "Complete equivalent-row locator sets only; no individual correspondence claimed for duplicate measurements",
    }


def export_sqlite(nsys, trace, database):
    subprocess.run(
        [nsys, "export", "--type=sqlite", f"--output={database}", str(trace.resolve())],
        check=True,
    )
    return database


def _next_process_id(db) -> int:
    highest = 0
    for table in trace_tables(db):
        for field in table_columns(db, table):
            if field in {"globalPid", "globalTid"}:
                expr = f'("{field}" >> 24) & 16777215'
            elif field in {"processId", "processID", "pid"}:
                expr = f'"{field}"'
            else:
                continue
            highest = max(
                highest,
                db.execute(f'SELECT MAX({expr}) FROM "{table}"').fetchone()[0] or 0,
            )
    return highest + 1


def annotate_report(
    *,
    report: Path,
    metrics: Path,
    output: Path,
    importer: Path,
    target_id: str,
    nsys: str,
    source_database: Path | None = None,
):
    """Copy a capture and append native NVTX ranges with estimated utilization."""
    if re.fullmatch(r"[0-9]+:[0-9]+", target_id) is None:
        raise ValueError("Import target must be the explicit Hw:Vm ID from report info")
    report, metrics, output, importer = (
        p.expanduser().resolve() for p in (report, metrics, output, importer)
    )
    nvtxt_output, verification_path = (
        output.with_suffix(".nvtxt"),
        output.with_suffix(".verification.json"),
    )
    if output.suffix != ".nsys-rep" or output.exists():
        raise ValueError("Output must be a new .nsys-rep file")
    if nvtxt_output.exists() or verification_path.exists():
        raise ValueError("NVTXT sidecar already exists")
    if output in (report, metrics):
        raise ValueError("Output must not overwrite capture or metrics")
    if not report.is_file() or not importer.is_file():
        raise ValueError("Capture and ImportNvtxt executable must exist")
    data = json.loads(metrics.read_text())
    analysis = data["device_analysis"]
    if analysis["timing_kind"] not in _VALID_TIMING_KINDS:
        raise ValueError("Native annotation requires completed Nsight GPU timing")
    rows = [
        row
        for row in analysis["scopes"]
        if row.get("gpu_start_ns") is not None and row.get("gpu_end_ns") is not None
    ]
    omitted_scopes = len(analysis["scopes"]) - len(rows)
    if not rows:
        raise ValueError("No analyzed scopes")
    for row in rows:
        start, end = row["gpu_start_ns"], row["gpu_end_ns"]
        if start is None or end is None or end <= start:
            raise ValueError("Every annotated scope must have correlated GPU work")
        if end - start != row["gpu_duration_ns"]:
            raise ValueError("Scope duration does not match its GPU boundaries")

    original_hash = fingerprint_file(report)
    if analysis.get("source_report_sha256") != original_hash:
        raise ValueError("Metrics were calculated from a different capture")
    source = None
    if source_database is not None:
        source_database = source_database.expanduser().resolve(strict=True)
        if not source_database.is_file():
            raise ValueError("Source database must be an existing SQLite file")
        provenance = data.get("provenance", {})
        if provenance.get("report", {}).get("sha256") != original_hash:
            raise ValueError(
                "Source database reuse requires matching report provenance"
            )
        source = file_source(source_database)
        if provenance.get("database", {}).get("sha256") != source["sha256"]:
            raise ValueError("Source database SHA256 differs from metrics provenance")
    with tempfile.TemporaryDirectory(prefix="tokenspeed-native-") as directory:
        root = Path(directory)
        database = source_database or export_sqlite(
            nsys, report, root / "source.sqlite"
        )
        staged_output = root / output.name
        with open_trace(database) as raw:
            staged_nvtxt, processes, lanes = _write_ranges(
                rows, data["rank"], _next_process_id(raw), staged_output
            )
            subprocess.run(
                [
                    str(importer),
                    "--cmd",
                    "merge",
                    "-i",
                    str(report),
                    "-n",
                    str(staged_nvtxt),
                    "-o",
                    str(staged_output),
                    "--target",
                    target_id,
                ],
                check=True,
            )
            if fingerprint_file(report) != original_hash:
                raise RuntimeError("Source capture changed during annotation")
            if not staged_output.is_file():
                raise RuntimeError("Writer did not produce a report")
            with open_trace(
                export_sqlite(nsys, staged_output, root / "annotated.sqlite")
            ) as db:
                verification = _verify_annotation(raw, db, staged_nvtxt)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_nvtxt), str(nvtxt_output))
        shutil.move(str(staged_output), str(output))
    if fingerprint_file(report) != original_hash:
        raise RuntimeError("Source capture changed during verification")
    if source is not None and file_source(source_database) != source:
        raise RuntimeError("Source database changed during annotation or verification")
    receipt = {
        "source_sha256": original_hash,
        "reused_source_database": source,
        "output_sha256": fingerprint_file(output),
        "metrics_sha256": fingerprint_file(metrics),
        "annotated_scopes": len(rows),
        "omitted_unavailable_scopes": omitted_scopes,
        "annotation_lanes": lanes,
        "import_target_id": target_id,
        "synthetic_process_ids": processes,
        **verification,
    }
    with verification_path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    return receipt


def _write_ranges(rows, rank, process_base, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    nvtxt = output.with_suffix(".nvtxt")
    if nvtxt.exists() or output.with_suffix(".verification.json").exists():
        raise ValueError("NVTXT sidecar already exists")
    lines = [
        "@NameProcess,ProcessId,Name",
        "@NameOsThread,ProcessId,ThreadId,Name",
        "@RangePush,Time,ProcessId,ThreadId,CategoryId,Color,Message",
        "@RangePop,Time,ProcessId,ThreadId",
        "TimeBase=Relative",
        "Payload=0",
    ]
    groups = _display_groups(rows, rank)
    processes = {
        r: process_base + i for i, r in enumerate(sorted({k[0] for k in groups}))
    }
    if max(processes.values()) > 0xFFFFFF:
        raise ValueError("No collision-free synthetic process ID remains")
    lane_rows, events = [], []
    for (r, _, _, level), grouped in sorted(groups.items()):
        tracks: list[list[dict]] = []
        for row in sorted(grouped, key=lambda x: (x["gpu_start_ns"], -x["gpu_end_ns"])):
            for assigned in tracks:
                if row["gpu_start_ns"] >= assigned[-1]["gpu_end_ns"]:
                    assigned.append(row)
                    break
            else:
                tracks.append([row])
        for index, assigned in enumerate(tracks, 1):
            suffix = f" track={index}" if len(tracks) > 1 else ""
            lane_rows.append((processes[r], f"rank={r} | {level}{suffix}", assigned))
    for r, proc in processes.items():
        lines.append(
            f'NameProcess,{proc},"Rank {r} | MFU / Est.MBU(HBM) / Est.CommBWUtil | derived GPU analysis"'
        )
    for lane, (proc, name, assigned) in enumerate(lane_rows, 1):
        lines.append(f'NameOsThread,{proc},{lane},"{name}"')
        for order, row in enumerate(assigned):
            start, end = row["gpu_start_ns"], row["gpu_end_ns"]
            message = _scope_message(row)
            if any(ch in message for ch in ('"', "\r", "\n")):
                raise ValueError(
                    "NVTXT message contains unsupported quoting characters"
                )
            color = "LightBlue" if row["kind"] == "layer" else "PaleGreen"
            events.append(
                (
                    start,
                    1,
                    -end,
                    order,
                    f'RangePush,{start},{proc},{lane},0,{color},"{message}"',
                )
            )
            events.append((end, 0, -start, -order, f"RangePop,{end},{proc},{lane}"))
    lines.extend(event[-1] for event in sorted(events))
    nvtxt.write_text("\n".join(lines) + "\n")
    return nvtxt, processes, len(lane_rows)


def file_source(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": fingerprint_file(path)}


def fingerprint_file(path: Path) -> str:
    return fingerprint_and_size(path)[0]


def fingerprint_and_size(path: Path) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _nvtxt_ranges(path: Path) -> Counter:
    ranges, stacks = Counter(), {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if row and row[0] == "RangePush":
                stacks.setdefault((int(row[2]), int(row[3])), []).append(
                    (int(row[1]), row[6])
                )
            elif row and row[0] == "RangePop":
                start, text = stacks[(int(row[2]), int(row[3]))].pop()
                ranges[(start, int(row[1]), text)] += 1
    if any(stacks.values()):
        raise ValueError("Unclosed derived NVTXT ranges")
    return ranges


def _verify_annotation(raw, annotated, nvtxt: Path) -> dict:
    """Audit full CUPTI/clone rows and original NVTX measurement multisets."""
    audit = audit_nvtx_locators(raw, annotated)
    tables, after_tables = trace_tables(raw), trace_tables(annotated)
    measurements = {}
    for table in tables | after_tables:
        if table != "CUDA_GRAPH_NODE_EVENTS" and not table.startswith(
            "CUPTI_ACTIVITY_KIND_"
        ):
            continue
        if table not in tables or table not in after_tables:
            raise ValueError(f"Measurement table changed: {table}")
        fields = table_columns(raw, table)
        if fields != table_columns(annotated, table):
            raise ValueError(f"Measurement schema changed: {table}")
        before = fingerprint(raw, table, fields)
        if before != fingerprint(annotated, table, fields):
            raise ValueError(f"Original measurement rows changed: {table}")
        measurements[table] = before
    expected = _nvtxt_ranges(nvtxt)
    if "NVTXT_EVENTS" in tables:
        expected.update(
            map(tuple, raw.execute("SELECT start,end,text FROM NVTXT_EVENTS"))
        )
    if "NVTXT_EVENTS" not in after_tables or expected != Counter(
        map(tuple, annotated.execute("SELECT start,end,text FROM NVTXT_EVENTS"))
    ):
        raise ValueError(
            "Derived NVTXT labels/timestamps differ or previous annotations changed"
        )
    return {
        "validator_passed": True,
        "original_measurements_preserved": measurements,
        "nvtx_locator_audit": audit,
        "all_labels_and_timestamps_match": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--report", dict(type=Path, required=True)),
        ("--metrics", dict(type=Path, required=True)),
        ("--output", dict(type=Path, required=True)),
        ("--import-nvtxt", dict(dest="importer", type=Path, required=True)),
        ("--target-id", dict(required=True, help="Actual Hw:Vm ID from report info")),
        ("--nsys", dict(required=True, help="Matching Nsight CLI")),
        (
            "--source-database",
            dict(
                type=Path,
                help="Reuse original SQLite export verified against metrics report/database SHA256",
            ),
        ),
    ):
        parser.add_argument(flag, **kw)
    print(json.dumps(annotate_report(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
