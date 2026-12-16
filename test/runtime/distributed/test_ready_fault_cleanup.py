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

"""Analyze actual artifact files without weakening ordinary actor cleanup."""

import gzip
import json
from copy import deepcopy
from test.runtime.distributed import test_pd_wire_crosshost_ready as native
from test.runtime.distributed import test_ready_transport_fault as fault
from test.runtime.distributed.test_ready_fault_capacity import evidence

import pytest


def artifacts(root, mode="error-after-success"):
    plan = {"execution": "cuda_graph", "fault": {"mode": mode}, "actors": {}}
    real = {"pid": 101, "stage": "real_write_returned", "real_rc": 0, "mode": mode}
    if mode == "partial-write-error":
        real.update(
            stage="real_partial_write_returned",
            operation="ts_mooncake_write_pages",
            requested_bytes=64,
            submitted_bytes=4,
            copied_bytes=4,
            unsubmitted_bytes=60,
        )
    result = {
        "passed": True,
        "mode": mode,
        "real_write": real,
        "drain": {},
        "quarantine_before_drain": {},
        "quarantine_after_drain": {},
        "quarantined_request_id": "failed-rid",
        "failed_migration": {
            "rid": "failed-rid",
            "stages": [
                {"version": 1},
                {"version": 5, "outcome": "failed", "failure_stage": "Transfer"},
            ],
        },
        "rejections": ["retirement unconfirmed", "retirement unconfirmed"],
        "publication_observations": [
            {
                "checkpoint": checkpoint,
                "rid": "failed-rid",
                "readers_healthy": True,
                "target_chunks": [],
                "notices": [],
            }
            for checkpoint in (
                "before_drain",
                "after_source_drain",
                "after_target_drain",
            )
        ],
    }
    for role in ("source", "target"):
        rows, admissions = evidence(role)
        for row in rows:
            row["report_version"] = 10
        ownership = fault.quarantine_capacity(
            rows, admissions, instance="rank0", role=role
        )
        before = {"load": rows, "admission": admissions, "ownership": ownership}
        after = deepcopy(before)
        for row in after["load"]:
            row["report_version"] += 1
        result["quarantine_before_drain"][role] = before
        result["quarantine_after_drain"][role] = after
        result["drain"][role] = "deadline_exceeded_without_retirement_ack"
    native.dump(
        root / "report.json", {"status": "native_validation_passed_pending_artifacts"}
    )
    native.dump(root / "fault-result.json", result)
    events = [
        real,
        dict(
            real,
            stage="released" if mode == "hold-success" else "injected_error",
        ),
    ]
    for role in native.ROLES:
        actor = root / "actors" / role
        actor.mkdir(parents=True)
        plan["actors"][role] = {
            "host": role,
            "attention_dp": 1 if role == "p" else 2,
            "require_deepep": role != "p",
        }
        before = {
            "host": role,
            "hostname": "B" if role == "d2" else "C",
            "model_files": {"model": "same"},
            "mooncake": {"sha256": "same"},
            "native_modules": {"engine": {"sha256": "same"}},
            "ib_counters": {},
            "fault_proxy": {"real_library_sha256": "same"},
        }
        native.dump(actor / "before.json", before)
        killed = mode != "hold-success" and role != "p"
        native.dump(
            actor / "after.json",
            {
                "engine_returncode": -9 if killed else 0,
                "remaining_session_processes": [],
                "ib_counters": {},
                "forced_termination": killed,
                "forced_session_processes": [[101, 42]] if killed else [],
            },
        )
        (actor / "engine.log").write_text("Mooncake transfer engine ready rdma\n")
        profiles = actor / "profiles"
        profiles.mkdir()
        for rank in range(plan["actors"][role]["attention_dp"]):
            tag = "TP0" if role == "p" else f"DP{rank}-TP0"
            trace = [{"cat": "kernel", "name": "model"}]
            if role != "p":
                trace += [
                    {"cat": "kernel", "name": f"deep_ep::{op}"}
                    for op in ("dispatch", "combine")
                ]
                trace.append({"name": "cudaGraphLaunch", "ph": "X"})
            with gzip.open(
                profiles / f"crosshost-serving-{tag}.trace.json.gz", "wt"
            ) as f:
                json.dump({"traceEvents": trace}, f)
    gate = root / "actors" / "d1" / "fault"
    gate.mkdir()
    (gate / "events-101.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events)
    )
    return plan


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    native.dump(path, data)


@pytest.mark.parametrize("mode", ["error-after-success", "partial-write-error"])
def test_unknown_retirement_permits_recorded_replacement_only(tmp_path, mode):
    plan = artifacts(tmp_path, mode)
    fault.analyze(plan, tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    for role in ("d1", "d2"):
        cleanup = report["actors"][role]["cleanup"]
        assert cleanup["engine_returncode"] == -9
        assert cleanup["forced_termination"] is True
        assert cleanup["graceful"] is False
    assert report["actors"]["p"]["cleanup"]["graceful"] is True


@pytest.mark.parametrize("mode", ["ordinary", "hold-success"])
def test_ordinary_and_hold_reject_sigkill(tmp_path, mode):
    plan = artifacts(tmp_path, "hold-success")
    edit(
        tmp_path / "actors/d1/after.json",
        lambda row: row.update(
            engine_returncode=-9,
            forced_termination=True,
            forced_session_processes=[[101, 42]],
        ),
    )
    with pytest.raises((AssertionError, RuntimeError)):
        if mode == "ordinary":
            native.analyze(
                plan,
                tmp_path,
                expected_returncodes={role: (0, -15) for role in native.ROLES},
            )
        else:
            fault.analyze(plan, tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        "not_passed",
        "ack",
        "unretired",
        "page_loss",
        "forged_ownership",
        "stale_load",
        "missing_after",
        "remaining",
        "unrecorded_kill",
        "prefill_kill",
        "native_abort",
    ],
)
def test_replacement_cannot_hide_missing_or_failed_evidence(tmp_path, damage):
    plan = artifacts(tmp_path)
    fault_path = tmp_path / "fault-result.json"
    actor_path = tmp_path / "actors/d1/after.json"
    if damage == "not_passed":
        edit(fault_path, lambda row: row.update(passed=False))
    elif damage == "ack":
        edit(fault_path, lambda row: row["drain"].update(target="success"))
    elif damage == "unretired":
        edit(
            fault_path,
            lambda row: row["quarantine_after_drain"]["target"]["load"][0].update(
                ready_unretired_transfers=0
            ),
        )
    elif damage == "page_loss":
        edit(
            fault_path,
            lambda row: row["quarantine_after_drain"]["source"]["admission"][
                "0"
            ].update(available_blocks=127),
        )
    elif damage == "forged_ownership":
        edit(
            fault_path,
            lambda row: row["quarantine_after_drain"]["source"]["ownership"][
                "rank0"
            ].update(non_reclaimable_blocks=999),
        )
    elif damage == "stale_load":
        edit(
            fault_path,
            lambda row: row["quarantine_after_drain"]["target"]["load"][0].update(
                report_version=10
            ),
        )
    elif damage == "missing_after":
        (tmp_path / "actors/d2/after.json").unlink()
    elif damage == "remaining":
        edit(
            actor_path, lambda row: row.update(remaining_session_processes=[[102, 43]])
        )
    elif damage == "unrecorded_kill":
        edit(
            actor_path,
            lambda row: row.update(
                forced_termination=False, forced_session_processes=[]
            ),
        )
    elif damage == "prefill_kill":
        edit(
            tmp_path / "actors/p/after.json",
            lambda row: row.update(
                engine_returncode=-9,
                forced_termination=True,
                forced_session_processes=[[101, 42]],
            ),
        )
    elif damage == "native_abort":
        edit(actor_path, lambda row: row.update(engine_returncode=-6))
    with pytest.raises((AssertionError, RuntimeError, FileNotFoundError)):
        fault.analyze(plan, tmp_path)


@pytest.mark.parametrize("returncode", [0, -15])
def test_hold_accepts_normal_exit_and_records_actual_status(tmp_path, returncode):
    plan = artifacts(tmp_path, "hold-success")
    for role in native.ROLES:
        edit(
            tmp_path / "actors" / role / "after.json",
            lambda row: row.update(engine_returncode=returncode),
        )
    fault.analyze(plan, tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert all(
        row["cleanup"]["engine_returncode"] == returncode
        for row in report["actors"].values()
    )


@pytest.mark.parametrize("damage", ["missing_write", "missing_error", "gate_timeout"])
def test_replacement_requires_the_actual_transport_fault_log(tmp_path, damage):
    plan = artifacts(tmp_path)
    path = tmp_path / "actors/d1/fault/events-101.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == "missing_write":
        events.pop(0)
    elif damage == "missing_error":
        events.pop(1)
    else:
        events.append(dict(events[0], stage="gate_timeout"))
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(AssertionError):
        fault.analyze(plan, tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "chunk",
        "hello",
        "imported",
        "executing",
        "completed",
        "reader_error",
        "wrong_rid",
        "short_window",
        "migration_success",
        "not_rejected",
    ],
)
@pytest.mark.parametrize("mode", ["error-after-success", "partial-write-error"])
def test_error_analysis_requires_actual_no_publication_observations(
    tmp_path, damage, mode
):
    plan = artifacts(tmp_path, mode)

    def corrupt(row):
        if damage == "missing":
            del row["publication_observations"]
            return
        if damage == "migration_success":
            row["failed_migration"]["stages"].append({"version": 6})
            return
        if damage == "not_rejected":
            row["rejections"].pop()
            return
        observations = row["publication_observations"]
        sample = observations[-1]
        if damage == "chunk":
            sample["target_chunks"].append({"output_ids": [7]})
        elif damage == "hello":
            sample["notices"].append({"kind": "ExecutorHello", "stages": []})
        elif damage in ("imported", "executing", "completed"):
            sample["notices"].append(
                {
                    "kind": "Migration",
                    "stages": [
                        {
                            "version": {"imported": 2, "executing": 4, "completed": 6}[
                                damage
                            ]
                        }
                    ],
                }
            )
        elif damage == "reader_error":
            sample["readers_healthy"] = False
        elif damage == "wrong_rid":
            sample["rid"] = "other-request"
        else:
            observations.pop()

    edit(tmp_path / "fault-result.json", corrupt)
    with pytest.raises((AssertionError, ValueError)):
        fault.analyze(plan, tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        "zero",
        "full",
        "remaining",
        "submitted",
        "overflow",
        "native_failure",
        "duplicate",
        "full_write",
        "invalid",
    ],
)
def test_partial_analysis_requires_strict_actual_subset_and_unsent_remainder(
    tmp_path, damage
):
    plan = artifacts(tmp_path, "partial-write-error")
    fault_path = tmp_path / "fault-result.json"
    result = json.loads(fault_path.read_text())
    real = result["real_write"]
    if damage == "zero":
        real["copied_bytes"] = 0
    elif damage == "full":
        real["copied_bytes"] = real["requested_bytes"]
    elif damage == "remaining":
        real["unsubmitted_bytes"] = 0
    elif damage == "submitted":
        real["submitted_bytes"] = real["requested_bytes"]
    elif damage == "overflow":
        real["requested_bytes"] = 1 << 64
    elif damage == "native_failure":
        real["real_rc"] = -5
    events = [real, dict(real, stage="injected_error")]
    if damage == "duplicate":
        events.append(dict(real))
    elif damage == "full_write":
        events.append(dict(real, stage="real_write_returned"))
    elif damage == "invalid":
        events.append(dict(real, stage="partial_invalid"))
    native.dump(fault_path, result)
    (tmp_path / "actors/d1/fault/events-101.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events)
    )
    with pytest.raises(AssertionError):
        fault.analyze(plan, tmp_path)
