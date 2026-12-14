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

"""Synthetic CPU fixtures test serialization and joins, never GPU correctness."""

import copy
import json
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from tokenspeed_kernel.op_profile import CostRegistry
from tokenspeed_kernel.profile_graph_analysis import (
    _read_native_index,
    analyze_graph_replays,
    decode_replay,
    default_cost_registry,
    file_source,
)
from tokenspeed_kernel.profile_native_report import audit_nvtx_locators


def test_nsight_masked_device_identity():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        CREATE TABLE TARGET_INFO_GPU(id INTEGER,cuDevice INTEGER,uuid TEXT);
        INSERT INTO TARGET_INFO_GPU VALUES (0,0,hex(zeroblob(16))), (1,1,'11111111111111111111111111111111');
        CREATE TABLE META_DATA_CAPTURE(name TEXT,value TEXT);
        INSERT INTO META_DATA_CAPTURE VALUES ('PROCESS_0:ENVIRONMENT_VARIABLE','CUDA_VISIBLE_DEVICES="1"');
        CREATE TABLE TARGET_INFO_CUDA_CONTEXT_INFO(processId INTEGER,deviceId INTEGER);
        INSERT INTO TARGET_INFO_CUDA_CONTEXT_INFO VALUES (42,0);
        """)
        assert _read_native_index(db, []).device_uuids[0]["uuid"] == "1" * 32
        db.execute("INSERT INTO TARGET_INFO_CUDA_CONTEXT_INFO VALUES (43,0)")
        assert _read_native_index(db, []).device_uuids[0]["uuid"] == "0" * 32


@pytest.fixture
def graph_case(tmp_path):
    capture = json.loads(
        (
            Path(__file__).parent / "data/profile_graph_synthetic_capture.json"
        ).read_text()
    )
    # The collector's original CPU fixture records useful FLOPs but deliberately
    # has no proven compute engine. Tests retain that missing normalization.
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(capture))
    payload = tmp_path / "metadata.bin"
    payload.write_bytes(struct.pack("<i4xii", 7, 2, 2))
    step_id = f"{capture['run_id']}:r0:s42"
    row = dict(
        run_id=capture["run_id"],
        rank=0,
        step_id=step_id,
        serving_step=42,
        forward_id=900,
        event="device_results_ready",
        process_id=capture["process_id"],
        replay_thread_id=12345,
        capture_id=capture["capture_id"],
        capture_file=str(capture_path),
        replay_nvtx_label=f"tokenspeed.profile.replay | {step_id}",
        metadata_lease=dict(slot=0, generation=1, step_id=step_id),
        binary_payload={**file_source(payload), "bytes": 16},
        unavailable_reason=None,
    )
    index = tmp_path / "replays.jsonl"
    index.write_text(json.dumps(row) + "\n")
    window = tmp_path / "window.json"
    window.write_text(
        json.dumps(
            dict(
                schema="tokenspeed.profile_window/v1",
                run_id=capture["run_id"],
                rank=0,
                writer_flushed=True,
                writer_error=None,
                unresolved_result_metadata=0,
                dropped_metadata=0,
                selected_steps=1,
                device_results_ready=1,
                persisted_payloads=1,
            )
        )
    )
    report = tmp_path / "synthetic.nsys-rep"
    report.write_bytes(b"synthetic fixture, not an Nsight GPU capture")
    database = tmp_path / "synthetic.sqlite"
    pid = capture["process_id"] << 24
    tid = pid | 12345
    with sqlite3.connect(database) as db:
        db.executescript("""
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
        CREATE TABLE NVTX_EVENTS(eventId INTEGER PRIMARY KEY,start INTEGER,end INTEGER,
            globalTid INTEGER,endGlobalTid INTEGER,textId INTEGER,text TEXT,uint64Value INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,
            nameId INTEGER,correlationId INTEGER);
        CREATE TABLE CUDA_GRAPH_NODE_EVENTS(graphNodeId INTEGER,originalGraphNodeId INTEGER,globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,graphNodeId INTEGER,
            correlationId INTEGER,globalPid INTEGER);
        """)
        db.executemany(
            "INSERT INTO StringIds VALUES (?,?)",
            [(1, row["replay_nvtx_label"]), (2, "cudaGraphLaunch_v10000")],
        )
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1,10,20,?,?,1,NULL,42)", (tid, tid))
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (11,19,?,2,5)", (tid,)
        )
        db.executemany(
            "INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (?,?,?)",
            [(1101, 101, tid), (1102, 102, tid), (1201, 201, tid), (1202, 202, tid)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)",
            [
                (100, 130, 1101, 5, pid),
                (120, 125, 1102, 5, pid),
                (140, 180, 1201, 5, pid),
                (170, 175, 1202, 5, pid),
            ],
        )
    return dict(
        capture=capture,
        row=row,
        payload=payload,
        capture_path=capture_path,
        database=database,
        report=report,
        replays=index,
        window=window,
    )


def analyze(case, registry=None):
    return analyze_graph_replays(
        database=case["database"],
        report=case["report"],
        replays=case["replays"],
        window=case["window"],
        registry=(
            default_cost_registry(hbm_policy="logical_io_once")
            if registry is None
            else registry
        ),
        hardware=None,
        evidence_kind="synthetic_cpu_fixture",
        eager_projection=case.get("projection"),
    )


def test_actual_replay_values_costs_and_exact_nodes(graph_case):
    result = analyze(graph_case)
    step = result["steps"][0]
    assert step["graph_node_ids"] == [101, 201]
    assert step["observer_graph_node_ids"] == [102, 202]
    assert [row["cost"]["useful_flops"] for row in step["replay_analysis"]["ops"]] == [
        280,
        288,
    ]
    assert step["attributed_scope_ids"] == [0, 1, 2, 3]
    assert step["attributed_layer_ids"] == [0]
    model = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 0
    )
    assert (
        model["gpu_duration_ns"],
        model["gpu_activity_sum_ns"],
        model["gpu_activity_union_ns"],
    ) == (80, 70, 70)
    assert model["mfu_total"] is None  # synthetic engine identity is unproven
    assert "compute_normalization_unavailable" in model["critical_unknowns"]
    assert result["quantity_scope"] == "per_rank"


def test_dynamic_values_are_not_capture_time_values(graph_case):
    first = analyze(graph_case)["steps"][0]["replay_analysis"]["ops"][0]["cost"][
        "useful_flops"
    ]
    graph_case["payload"].write_bytes(
        struct.pack("<i", 3) + bytes(4) + struct.pack("<ii", 2, 2)
    )
    graph_case["row"]["binary_payload"].update(file_source(graph_case["payload"]))
    graph_case["replays"].write_text(json.dumps(graph_case["row"]) + "\n")
    second = analyze(graph_case)["steps"][0]["replay_analysis"]["ops"][0]["cost"][
        "useful_flops"
    ]
    assert (first, second) == (280, 120)


@pytest.mark.parametrize("problem", ["sha", "bounds", "generation", "overlap"])
def test_malformed_binary_or_lease_rejected(graph_case, problem):
    capture, row = copy.deepcopy(graph_case["capture"]), copy.deepcopy(
        graph_case["row"]
    )
    if problem == "sha":
        row["binary_payload"]["sha256"] = "0" * 64
    if problem == "bounds":
        capture["integer_snapshots"][0]["offset"] = 32
    if problem == "generation":
        row["metadata_lease"]["generation"] = 0
    if problem == "overlap":
        capture["integer_snapshots"][1]["offset"] = 0
    with pytest.raises(ValueError):
        decode_replay(capture, row, payload_path=graph_case["payload"])


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (
            "DROP TABLE CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_native_sqlite_provenance_tables",
        ),
        (
            "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_or_ambiguous_exact_cudaGraphLaunch",
        ),
        (
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME",
            "missing_or_ambiguous_exact_cudaGraphLaunch",
        ),
        (
            "UPDATE NVTX_EVENTS SET globalTid=globalTid+1",
            "missing_or_ambiguous_exact_replay_nvtx",
        ),
        (
            "DELETE FROM CUDA_GRAPH_NODE_EVENTS WHERE graphNodeId=1101",
            "correlated_nodes_outside_capture_scopes",
        ),
    ],
)
def test_missing_ambiguous_and_wrong_thread_stay_partial(graph_case, mutation, reason):
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute(mutation)
    result = analyze(graph_case)
    assert reason in result["steps"][0]["critical_unknowns"]
    model = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 0
    )
    assert model["mfu_total"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        "INSERT INTO CUDA_GRAPH_NODE_EVENTS SELECT 1101,999,globalTid FROM CUDA_GRAPH_NODE_EVENTS LIMIT 1",
        "INSERT INTO CUDA_GRAPH_NODE_EVENTS SELECT 101,1101,globalTid FROM CUDA_GRAPH_NODE_EVENTS LIMIT 1",
    ],
)
def test_ambiguous_or_cyclic_clone_rejected(graph_case, mutation):
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute(mutation)
    with pytest.raises(ValueError, match="clone"):
        analyze(graph_case)


def test_unknown_cost_rule_is_explicit(graph_case):
    result = analyze(graph_case, CostRegistry())
    assert all(
        row["cost"] is None for row in result["steps"][0]["replay_analysis"]["ops"]
    )
    assert any(
        "cost_coverage_incomplete" in problem
        for problem in result["steps"][0]["critical_unknowns"]
    )


def test_nvtx_event_id_only_rekey_preserves_full_payload(tmp_path):
    connections = [sqlite3.connect(":memory:") for _ in range(2)]
    try:
        for db in connections:
            db.executescript(
                "CREATE TABLE StringIds(id INTEGER,value TEXT); INSERT INTO StringIds VALUES (7,'original');"
                "CREATE TABLE NVTX_EVENTS(eventId INTEGER PRIMARY KEY,start INTEGER,end INTEGER,textId INTEGER,payload INTEGER);"
                "INSERT INTO NVTX_EVENTS VALUES (1,10,20,7,99);"
            )
        connections[1].execute("UPDATE NVTX_EVENTS SET eventId=88")
        assert audit_nvtx_locators(*connections)["changed_locator_group_count"] == 1
        connections[1].execute("UPDATE NVTX_EVENTS SET payload=100")
        with pytest.raises(ValueError, match="multiset"):
            audit_nvtx_locators(*connections)
    finally:
        for db in connections:
            db.close()


def test_public_cli_import_without_cuda_or_triton():
    code = "import sys, torch; import tokenspeed_kernel.profile_nsys; import tokenspeed_kernel.profile_graph_analysis; assert not torch.cuda.is_initialized(); assert not any(x.startswith(('triton','tokenspeed_triton','tokenspeed_kernel._triton')) for x in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_replay_binds_communication_to_capture_run(graph_case, tmp_path):
    snapshot = tmp_path / "rank-0.communication.json"
    receipt = dict(
        schema="tokenspeed.communication_evidence/v1",
        run_id=graph_case["capture"]["run_id"],
        rank=0,
        config_sha256="b" * 64,
    )
    snapshot.write_text(json.dumps(receipt))
    result = analyze(graph_case)
    assert result["provenance"]["sealed_communication_sources"] == [
        dict(**file_source(snapshot), bytes=snapshot.stat().st_size)
    ]

    snapshot.write_text(json.dumps(dict(receipt, run_id="another-run")))
    with pytest.raises(
        ValueError, match="Communication receipt run/rank/config identity mismatch"
    ):
        analyze(graph_case)


def test_serialized_pure_and_fused_collectives_preserve_bandwidth(graph_case):
    capture = graph_case["capture"]

    # A single four-element row and its RMSNorm weight.
    row = dict(
        shape=[1, 4],
        stride=[4, 1],
        dtype="torch.bfloat16",
        device="cuda:0",
        logical_bytes=8,
    )
    weight = dict(row, shape=[4], stride=[1])
    common = dict(ranks=[0, 1], group_name="attention_tp")
    pure, fused = capture["ops"]
    pure.update(
        cost_rule="nccl_all_reduce_sum.v1",
        op_name="all_reduce",
        inputs={"tensor": row},
        outputs={"return": row},
        scalar_args={**common, "is_sum": True},
        tensor_values={},
    )
    fused.update(
        cost_rule="all_reduce_residual_rmsnorm.v1",
        op_name="all_reduce_rmsnorm",
        inputs={
            "input_tensor": row,
            "residual": row,
            "weight": weight,
        },
        outputs={"return[0]": row, "return[1]": row},
        scalar_args={**common, "fused": True},
        tensor_values={},
    )
    capture.update(integer_snapshots=[], integer_metadata_bytes=0)
    graph_case["capture_path"].write_text(json.dumps(capture))
    graph_case["payload"].write_bytes(b"")
    graph_case["row"]["binary_payload"] = {
        **file_source(graph_case["payload"]),
        "bytes": 0,
    }
    graph_case["replays"].write_text(json.dumps(graph_case["row"]) + "\n")
    result = analyze(graph_case)
    rows = [row for row in result["device_analysis"]["scopes"] if row["kind"] == "op"]
    assert len(rows) == 2
    for row in rows:
        assert row["collective_count"] == 1
        assert row["communication_world_size"] == 2
        assert row["algbw_bytes_per_second"] > 0
        assert row["busbw_bytes_per_second"] > 0
        assert row["busbw_missing_reason"] is None
    assert rows[0]["useful_flops"] == 0
    assert rows[1]["useful_flops"] > 0


@pytest.mark.parametrize("node_type", [5, 6, 7, 0, None, 4])
def test_typed_dependency_nodes_preserve_full_ownership_and_engine_join(
    graph_case, node_type
):
    capture = graph_case["capture"]
    for scope in capture["graph_scopes"]:
        if 101 in scope["graph_node_ids"]:
            scope["graph_node_ids"].append(301)
    capture["graph_node_type_api"] = "cudaGraphNodeGetType"
    capture["graph_node_types"] = [
        dict(
            graph_node_id=301,
            graph_id=100,
            cuda_graph_node_type=node_type,
            unavailable_reason=None,
        )
    ]
    graph_case["capture_path"].write_text(json.dumps(capture))
    tid = (capture["process_id"] << 24) | 12345
    with sqlite3.connect(graph_case["database"]) as db:
        db.execute("INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (1301,301,?)", (tid,))
    contexts = {}
    registry = default_cost_registry(hbm_policy="logical_io_once")

    def resolver(op, cost, context):
        contexts[op.trace_label] = context
        return None

    registry.register_engine_resolver(resolver)
    result = analyze(graph_case, registry)
    row = next(
        row for row in result["device_analysis"]["scopes"] if row["scope_id"] == 2
    )
    context = contexts[capture["ops"][0]["trace_label"]]
    assert row["owned_graph_node_ids"] == context["source_node_ids"] == [101, 301]
    assert context["join_evidence"]["clone_relations"]["1301"] == 301
    dependency = node_type in {5, 6, 7}
    assert context["complete_join"] is dependency
    assert row["missing_graph_node_ids"] == ([] if dependency else [301])
    assert row["dependency_graph_node_ids"] == ([301] if dependency else [])
    assert row["graph_node_ids"] == [101]


@pytest.fixture
def mixed_case(graph_case, tmp_path):
    import csv

    case = graph_case
    graph = case["row"]
    graph.update(request_ids=["rid"], request_pool_indices=[0])
    config_sha256 = "a" * 64
    index = json.loads(case["window"].read_text())
    index.update(
        selected_steps=2,
        device_results_ready=2,
        persisted_eager=1,
        profile_config_sha256=config_sha256,
    )
    case["window"].write_text(json.dumps(index))
    fields = dict(
        run_id=graph["run_id"],
        rank=0,
        step_id=f"{graph['run_id']}:r0:s43",
        serving_step=43,
        request_ids=["rid"],
        request_pool_indices=[0],
        forward_id=None,
    )
    eager = dict(
        **fields,
        event="device_results_ready",
        execution_mode="eager",
        process_id=graph["process_id"],
    )
    capture = case["capture"]
    cost = analyze(case)["steps"][0]["replay_analysis"]["ops"][0]
    assert cost["cost"] is not None
    cost["cost"]["compute_type"] = "fp32_simt"
    cost["iter_id"] = 43
    op = dict(capture["ops"][0], iter_id=43, trace_label="op")
    op["tensor_values"] = {**op["tensor_values"], "cache_seqlens": [7]}
    report = {
        "schema_version": 1,
        "run_id": f"{graph['run_id']}:eager:43",
        "rank": 0,
        "model_id": capture["model_id"],
        "hardware": capture["hardware"],
        "eager_step": dict(
            **fields,
            profile_config_sha256=config_sha256,
            schema="tokenspeed.profile_eager_step/v1",
        ),
        "layers": [
            dict(layer, iter_id=43, trace_label=label)
            for layer, label in zip(capture["layers"], ("model", "layer"), strict=True)
        ],
        "ops": [op],
        "analysis": {"ops": [cost]},
    }
    id_base = (1 << 53) + 1
    labels = ["Model", "L0", "attention.mla"]
    report["device_analysis"] = dict(
        timing_kind="pending_nsight",
        nvtx_payload_type="int64",
        process_id=graph["process_id"],
        thread_id=12345,
        device="cuda:0",
        scopes=[
            dict(trace_label=key, nvtx_label=label, nvtx_id=id_base + offset)
            for offset, (key, label) in enumerate(zip(("model", "layer", "op"), labels))
        ],
    )
    binding = dict(fields, forward_id=901, event="forward_identity_bound")
    case.update(sidecar=tmp_path / "eager.json", eager=eager, binding=binding)
    _write_sidecar(case, report)
    tid = (graph["process_id"] << 24) | 12345
    ranges = [(30, 50), (32, 45), (34, 37)]
    with sqlite3.connect(case["database"]) as db:
        db.executescript("""
            ALTER TABLE NVTX_EVENTS ADD COLUMN domainId INTEGER;
            ALTER TABLE NVTX_EVENTS ADD COLUMN eventType INTEGER;
            ALTER TABLE NVTX_EVENTS ADD COLUMN int64Value INTEGER;
            ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME ADD COLUMN callchainId INTEGER;
        """)
        db.execute(
            "INSERT INTO NVTX_EVENTS(start,globalTid,text,domainId,eventType) VALUES(0,?,'TokenSpeed',4,75)",
            (tid,),
        )
        db.execute("INSERT INTO StringIds VALUES(3,'cudaLaunchKernel')")
        for offset, ((start, end), label) in enumerate(zip(ranges, labels)):
            db.execute(
                """
                INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
                VALUES(?,?,?,?,?,4,59,?)
                """,
                (start, end, tid, tid, label, id_base + offset),
            )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId,correlationId) VALUES(?,?,?,3,?)",
            [(35, 36, tid, 6), (38, 39, tid, 7)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,NULL,?,?)",
            [(120, 135, 6, tid & ~0xFFFFFF), (175, 200, 7, tid & ~0xFFFFFF)],
        )
        db.execute(
            "INSERT INTO NVTX_EVENTS(start,globalTid,text,domainId,eventType) VALUES(0,?,'Foreign',8,75)",
            (tid,),
        )
        db.execute("""
            INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
            SELECT start,end,globalTid,endGlobalTid,text,8,59,int64Value
            FROM NVTX_EVENTS WHERE eventId=3
            """)
    projection = tmp_path / "projection.csv"
    rows = [
        {
            "RangeId": 3 + offset,
            "Name": f"TokenSpeed:{label}",
            "Orig Start (ns)": start,
            "Orig Duration (ns)": end - start,
            "PID": graph["process_id"],
            "TID": 12345,
            "Projected Start (ns)": 120,
            "Projected Duration (ns)": 80 if offset < 2 else 15,
            "NumGPUOps": 2 if offset < 2 else 1,
        }
        for offset, ((start, end), label) in enumerate(zip(ranges, labels))
    ]
    with projection.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    case["projection"] = projection
    return case


def _write_replays(case):
    rows = (case["row"], case["binding"], case["eager"])
    case["replays"].write_text("".join(json.dumps(row) + "\n" for row in rows))


def _write_sidecar(case, report):
    path = case["sidecar"]
    path.write_text(json.dumps(report))
    case["eager"]["eager_sidecar"] = dict(
        **file_source(path), bytes=path.stat().st_size
    )
    _write_replays(case)


@pytest.mark.parametrize("copy_kind", [2, 1])
def test_mixed_eager_keeps_profiler_d2h_outside_model_activity(mixed_case, copy_kind):
    import csv

    from tokenspeed_kernel.profile_nvtx import PROFILE_METADATA_COPY_LABEL

    case = mixed_case
    sidecar = json.loads(case["sidecar"].read_text())
    process = sidecar["device_analysis"]["process_id"]
    tid = (process << 24) | 12345
    scope_id = (1 << 53) + 10
    sidecar["device_analysis"].update(
        metadata_snapshot_bytes=16,
        metadata_copy_scopes=[
            {
                "trace_label": f"profiler.metadata_copy/{scope_id}",
                "nvtx_label": PROFILE_METADATA_COPY_LABEL,
                "nvtx_id": scope_id,
                "bytes": 16,
            }
        ],
    )
    _write_sidecar(case, sidecar)
    with sqlite3.connect(case["database"]) as db:
        db.execute("INSERT INTO StringIds VALUES(4,'cudaMemcpyAsync')")
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId,correlationId) VALUES(32,33,?,4,8)",
            (tid,),
        )
        observer = db.execute(
            """
            INSERT INTO NVTX_EVENTS(start,end,globalTid,endGlobalTid,text,domainId,eventType,int64Value)
            VALUES(32,34,?,?,?,4,59,?)
            """,
            (tid, tid, PROFILE_METADATA_COPY_LABEL, scope_id),
        ).lastrowid
        db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
                start INTEGER, end INTEGER, graphNodeId INTEGER, correlationId INTEGER,
                globalPid INTEGER, copyKind INTEGER, bytes INTEGER
            )
            """)
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(95,110,NULL,8,?,?,16)",
            (tid & ~0xFFFFFF, copy_kind),
        )
    with case["projection"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows[:2]:
        row.update(
            {"Projected Start (ns)": 95, "Projected Duration (ns)": 105, "NumGPUOps": 3}
        )
    rows.append(
        {
            "RangeId": observer,
            "Name": f"TokenSpeed:{PROFILE_METADATA_COPY_LABEL}",
            "Orig Start (ns)": 32,
            "Orig Duration (ns)": 2,
            "PID": process,
            "TID": 12345,
            "Projected Start (ns)": 95,
            "Projected Duration (ns)": 15,
            "NumGPUOps": 1,
        }
    )
    with case["projection"].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if copy_kind != 2:
        with pytest.raises(ValueError, match="differs from its metadata copy"):
            analyze(case)
        return
    result = analyze(case)
    eager = result["steps"][1]
    evidence = eager["eager_native_timing"]
    (copy,) = evidence["metadata_copy_activities"]
    assert copy["nvtx_id"] == scope_id and copy["memory"]["bytes"] == 16
    assert {item["correlationId"] for item in evidence["activities"]} == {6, 7}
    model = next(
        row
        for row in result["device_analysis"]["scopes"]
        if row["trace_label"] == "model"
    )
    assert (
        model["gpu_start_ns"],
        model["gpu_end_ns"],
        model["gpu_activity_count"],
    ) == (120, 200, 2)
    assert "eager_model_activity_outside_costed_ops" in eager["critical_unknowns"]


def test_mixed_native_ranges(mixed_case, tmp_path):
    from tokenspeed_kernel.profile_native_report import _nvtxt_ranges, _write_ranges

    rows = analyze(mixed_case)["device_analysis"]["scopes"]
    path, _, _ = _write_ranges(rows, 0, 1, tmp_path / "derived.nsys-rep")
    ranges = _nvtxt_ranges(path)
    assert ranges.total() == len(rows)
    for row in rows:
        assert any(
            (start, end) == (row["gpu_start_ns"], row["gpu_end_ns"])
            and label.startswith(row["native_nvtx_label"] + " | ")
            and f"step={row['step_id']} ForwardId={row['forward_id']}" in label
            for start, end, label in ranges
        )


def test_mixed_scope_ownership(mixed_case):
    case = mixed_case
    result = analyze(case)
    graph, eager = result["steps"]
    assert graph["attribution_mode"] == "cuda_graph_node_ids"
    assert eager["attribution_mode"] == "eager_nvtx_gpu_projection"
    assert eager["forward_id"] == 901
    assert eager["scope_kinds"] == ["layer", "model", "op"]
    assert eager["attributed_layer_ids"] == [0]
    assert eager["attributed_scope_ids"] == list(range((1 << 53) + 1, (1 << 53) + 4))
    assert result["collector_window"]["dropped_steps"] == []
    assert result["device_analysis"]["timing_kind"] == "nsight_mixed_graph_eager"
    model, layer, op = result["device_analysis"]["scopes"][-3:]
    assert [item["gpu_duration_ns"] for item in (model, layer, op)] == [80, 80, 15]
    assert op["parent_scope_id"] == layer["scope_id"]
    assert op["mfu"] is None and op["useful_flops"] > 0
    assert len(op["native_activity_rows"]) == 1


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("domain", "closed same-thread TokenSpeed push/pop range"),
        ("graph", "graph-owned eager GPU activity"),
        ("projection", "disagree with the official projection"),
        ("binding", "Late ForwardId binding mismatch"),
        ("sidecar", "Eager sidecar hash or size mismatch"),
    ],
)
def test_mixed_eager_rejects_wrong_native_evidence(mixed_case, failure, reason):
    case = mixed_case
    mutations = {
        "domain": "UPDATE NVTX_EVENTS SET domainId=99 WHERE eventId=3",
        "graph": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=10 WHERE correlationId=6",
        "projection": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=136 WHERE correlationId=6",
    }
    if failure in mutations:
        with sqlite3.connect(case["database"]) as db:
            db.execute(mutations[failure])
    elif failure == "binding":
        case["binding"]["request_ids"] = ["wrong"]
        _write_replays(case)
    else:
        with case["sidecar"].open("a") as stream:
            stream.write("\n")
    with pytest.raises(ValueError, match=reason):
        analyze(case)


@pytest.mark.parametrize("rows", [0, 512])
def test_decode_empty_or_large_route_matrix(graph_case, rows):
    from tokenspeed_kernel.profile_graph_analysis import decode_replay

    capture, row, payload = (graph_case[key] for key in ("capture", "row", "payload"))
    item = capture["integer_snapshots"][0]
    capture["integer_snapshots"] = [item]
    op = next(op for op in capture["ops"] if op["trace_label"] == item["trace_label"])
    count = rows * 16
    item.update(offset=0, count=count, dtype="torch.int32")
    op["inputs"][item["name"]].update(
        shape=[rows, 16], logical_bytes=count * 4, dtype=item["dtype"]
    )
    payload.write_bytes(struct.pack(f"<{count}i", *range(count)))
    capture["integer_metadata_bytes"] = count * 4
    row["binary_payload"] = dict(**file_source(payload), bytes=count * 4)
    decoded = decode_replay(capture, row, payload_path=payload)
    actual = next(
        op for op in decoded["ops"] if op["trace_label"] == item["trace_label"]
    )
    assert actual["tensor_values"][item["name"]] == tuple(range(count))


def test_long_capture_uses_bounded_sql_parameters(graph_case):
    from tokenspeed_kernel.profile_graph_analysis import _read_native_index

    with sqlite3.connect(graph_case["database"]) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
        result = _read_native_index(db, [graph_case["row"]])
        assert len(result.activities[(graph_case["row"]["process_id"], 5)]) == 4
