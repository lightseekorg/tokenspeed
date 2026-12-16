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

"""Owned two-host fault injection around a real Mooncake RDMA call.

Uses the ordinary native controller/actors and real GPU models. The isolated
ABI proxy delays a write, changes its status, or submits a strict subset.
Only the real transport copies KV.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import traceback
from pathlib import Path
from test.runtime.distributed import test_pd_wire_crosshost_ready as native

MODES = ("hold-success", "error-after-success", "partial-write-error")


def load_plan(path):
    plan = native.load_plan(path)
    fault = plan["fault"]
    if fault["mode"] not in MODES:
        raise ValueError(f"fault mode must be one of {MODES}")
    for name in ("proxy_library", "real_library"):
        if not Path(fault[name]).is_absolute():
            raise ValueError(f"fault {name} must be absolute")
    if fault["proxy_library"] == fault["real_library"]:
        raise ValueError("proxy and real libraries must differ")
    if not 1 <= fault["max_wait_s"] <= 300:
        raise ValueError("explicit fault max_wait_s must be in 1..300")
    if plan["actors"]["d2"].get("attention_dp", 1) < 2:
        raise ValueError(
            "D2 requires two DP import slots to demonstrate writer contention"
        )
    if len(plan["cases"]) != 1:
        raise ValueError("one fault case per fresh deployment is required")
    if not plan["cases"][0]["sampling"].get("ignore_eos", False):
        raise ValueError(
            "fault comparison requires an explicit finite ignore_eos budget"
        )
    if (
        plan["cases"][0]["sampling"].get("temperature", 0)
        and "seed" not in plan["cases"][0]["sampling"]
    ):
        raise ValueError("sampled fault comparison requires an explicit seed")
    return plan


def fault_events(root):
    records = []
    for path in sorted(Path(root).glob("events-*.jsonl")):
        for line in path.read_text().splitlines(keepends=True):
            if line.endswith("\n"):
                records.append(json.loads(line))
    return records


def install_actor(plan, role):
    fault = plan["fault"]
    gate = Path(plan["actors"]["d1"]["work_dir"]) / "fault"
    os.environ.update(
        TOKENSPEED_MOONCAKE_LIBRARY=fault["proxy_library"],
        TS_READY_REAL_LIBRARY=fault["real_library"],
        TS_READY_FAULT_MODE=fault["mode"] if role == "d1" else "off",
        TS_READY_FAULT_ROOT=str(gate),
        TS_READY_FAULT_MAX_WAIT_S=str(fault["max_wait_s"]),
    )
    original_evidence = native.actor_evidence
    original_command = native.actor_command

    def evidence(actor):
        result = original_evidence(actor)
        result["fault_proxy"] = {
            "mode": fault["mode"] if role == "d1" else "off",
            "real_library": fault["real_library"],
            "real_library_sha256": native.sha256(fault["real_library"]),
            "proxy_sha256": native.sha256(fault["proxy_library"]),
            "boundary": (
                "strict subset of a real RDMA call"
                if fault["mode"] == "partial-write-error"
                else "after real synchronous RDMA returned; ts-ready-write threads only"
            ),
        }
        if role == "d1":
            gate.mkdir(exist_ok=False)
        return result

    def command(plan, role, **kwargs):
        result = original_command(plan, role, **kwargs)
        if role != "p":
            pool = Path(plan["actors"][role]["work_dir"]) / "pool.json"
            settings = json.loads(pool.read_text())
            settings["max_write_tasks"] = 1
            native.dump(pool, settings)
        return result

    native.actor_evidence = evidence
    native.actor_command = command


def snapshot(frontend):
    fields = (
        "dp_rank",
        "instance_id",
        "report_version",
        "num_running_reqs",
        "num_waiting_reqs",
        "num_used_pages",
        "num_active_pages",
        "ready_landing_cleanup",
        "ready_import_preparing",
        "ready_executor_owned",
        "ready_write_tasks_limit",
        "ready_write_tasks_reserved",
        "ready_unretired_transfers",
    )
    return [
        {name: getattr(row, name) for name in fields}
        for row in frontend.fresh_snapshots()
    ]


async def until(predicate, *, timeout=30):
    async with asyncio.timeout(timeout):
        while not (value := predicate()):
            await asyncio.sleep(0.02)
        return value


def quarantine_capacity(rows, admissions, *, instance, role):
    """Attribute non-reclaimable pages to the sole remaining resident claim.

    Return None while unrelated owned requests still hold resources. The native
    admission census includes retained import grants and excludes reclaimable
    prefix-cache entries; the periodic active-page gauge does neither reliably.
    """
    assert role in ("source", "target")
    assert len({row["instance_id"] for row in rows}) == len(rows)
    assert instance in {row["instance_id"] for row in rows}
    assert {row["dp_rank"] for row in rows} == set(admissions)
    evidence = {}
    settling = False
    for row in rows:
        owner = row["instance_id"] == instance
        expected = int(owner)
        capacity = admissions[row["dp_rank"]]
        assert capacity["success"], capacity
        slots = capacity["total_slots"] - capacity["free_slots"]
        pinned = capacity["total_blocks"] - capacity["available_blocks"]
        assert 0 <= slots <= capacity["total_slots"], capacity
        assert 0 <= pinned <= capacity["total_blocks"], capacity
        assert row["ready_unretired_transfers"] == expected, row
        if owner:
            # A lost grant is a safety failure, never a reason to keep waiting.
            assert slots >= 1, (row, capacity)
            assert pinned > 0, (row, capacity)
            assert (
                row[
                    (
                        "ready_landing_cleanup"
                        if role == "source"
                        else "ready_import_preparing"
                    )
                ]
                >= 1
            ), row
            if role == "source":
                assert row["ready_write_tasks_reserved"] == 1, row
        wanted = {
            "ready_landing_cleanup": expected if role == "source" else 0,
            "ready_import_preparing": expected if role == "target" else 0,
            "ready_executor_owned": 0,
            "ready_write_tasks_reserved": expected if role == "source" else 0,
            "num_running_reqs": 0,
            "num_waiting_reqs": 0,
        }
        settling |= (
            slots != expected
            or (not owner and pinned != 0)
            or capacity["waiting"] != 0
            or capacity["retracted"] != 0
            or any(row[name] != value for name, value in wanted.items())
        )
        evidence[row["instance_id"]] = {
            "dp_rank": row["dp_rank"],
            "resident_slots": slots,
            "non_reclaimable_blocks": pinned,
            "total_blocks": capacity["total_blocks"],
        }
    return None if settling else evidence


async def isolated_quarantine(frontend, *, instance, role):
    import msgspec

    from tokenspeed.runtime.engine import zmq_wire
    from tokenspeed.runtime.engine.io_struct import GetAdmissionReqInput

    async with asyncio.timeout(30):
        while True:
            raw = await frontend.control(
                [zmq_wire.encode_control(GetAdmissionReqInput())]
            )
            assert len(raw) == len(frontend.engines()), raw
            admissions = {}
            for frames in raw:
                reply = zmq_wire.decode_control_output(frames[0])
                assert reply.dp_rank not in admissions, raw
                admissions[reply.dp_rank] = msgspec.structs.asdict(reply)
            rows = snapshot(frontend)
            if len(rows) == len(frontend.engines()):
                evidence = quarantine_capacity(
                    rows, admissions, instance=instance, role=role
                )
                if evidence is not None:
                    return {
                        "load": rows,
                        "admission": admissions,
                        "ownership": evidence,
                    }
            await asyncio.sleep(0.02)


def assert_quarantine_retained(before, after):
    # Only the quarantined request owns a resident slot on these ranks. No
    # unrelated cancellation or reclaimable prefix can mask a missing DMA page.
    assert after["ownership"] == before["ownership"], (before, after)


class Serving:
    def __init__(self, prefill, first, second, bootstrap, sampling, inputs):
        import msgspec

        from tokenspeed.runtime.engine.io_struct import MsgpackEncoder

        self.msgspec = msgspec
        self.encoder = MsgpackEncoder()
        self.prefill, self.first, self.second = prefill, first, second
        self.bootstrap = bootstrap
        self.sampling, self.inputs = sampling, inputs
        self.notices = []
        self.chunks = {}
        self.observed_outputs = []
        self.owners = {}
        self.prefills = {}
        self.error = None
        self.room = 10000
        self.tasks = [
            asyncio.create_task(self.notice_reader(f)) for f in (first, second)
        ]
        self.tasks += [
            asyncio.create_task(self.output_reader(f)) for f in (prefill, first, second)
        ]

    async def notice_reader(self, frontend):
        from tokenspeed.runtime.engine.io_struct import ReadyNotice

        try:
            while True:
                raw = await frontend.next_ready_notice()
                self.notices.append(
                    (frontend, self.msgspec.msgpack.decode(raw, type=ReadyNotice))
                )
        except Exception as error:
            self.error = error

    async def output_reader(self, frontend):
        try:
            while True:
                for rid, chunk in await frontend.next_outputs():
                    self.observed_outputs.append((frontend, rid, chunk))
                    self.chunks.setdefault(rid, []).append(chunk)
                    self.owners.setdefault(rid, set()).add(id(frontend))
        except Exception as error:
            self.error = error

    async def wait(self, predicate):
        def checked():
            if self.error:
                raise self.error
            return predicate()

        return await until(checked)

    async def submit(self, landing, index, *, prefill=True):
        from tokenspeed.runtime.entrypoints.wire_driver import generate_request

        self.room += 1
        bootstrap = dict(**self.bootstrap, bootstrap_room=self.room)
        d = generate_request(
            self.inputs,
            self.sampling,
            ready_generation=1,
            ready_deadline_unix_ms=int(time.time() * 1000) + 120000,
            ready_reply_route=f"fault/{self.room}",
            data_parallel_rank=landing.engines()[index]["data_parallel_rank"],
            stream=True,
            **bootstrap,
        )
        await landing.generate([bytes(f) for f in self.encoder.encode(d)])
        if prefill:
            p = generate_request(
                self.inputs, {**self.sampling, "max_new_tokens": 1}, **bootstrap
            )
            self.prefills[d.rid] = p.rid
            await self.prefill.generate([bytes(f) for f in self.encoder.encode(p)])
        return d.rid

    def confirmed(self, rid, producer, executor):
        ids = {engine["instance_id"] for engine in executor.engines()}
        return next(
            (
                notice.claim
                for source, notice in self.notices
                if source is producer
                and notice.kind == "ClaimConfirmed"
                and notice.claim.rid == rid
                and notice.claim.executor_id in ids
            ),
            None,
        )

    async def claim(self, rid, producer, executor, *, hello=True):
        claim = await self.wait(lambda: self.confirmed(rid, producer, executor))
        if hello:
            await self.wait(
                lambda: any(
                    source is executor
                    and notice.kind == "ExecutorHello"
                    and notice.claim == claim
                    for source, notice in self.notices
                )
            )
        return claim

    async def read(self, rid, frontend, *, rejection=False):
        def finished():
            rows = self.chunks.get(rid, [])
            return (
                rows
                if rows
                and (
                    isinstance(rows[-1], Exception)
                    or rows[-1]["finish_reason"] is not None
                )
                else None
            )

        rows = await self.wait(finished)
        assert self.owners[rid] == {id(frontend)}
        if rejection:
            details = (
                str(rows[-1])
                if isinstance(rows[-1], Exception)
                else json.dumps(rows[-1])
            )
            assert "retirement" in details and "unconfirmed" in details, details
            if not isinstance(rows[-1], Exception):
                assert rows[-1]["finish_reason"] == "abort", rows
                assert not any(row["output_ids"] for row in rows), rows
            return details
        assert not any(isinstance(row, Exception) for row in rows), rows
        assert rows[-1]["finish_reason"] == "length", rows
        return [token for row in rows for token in row["output_ids"]]

    async def accept(self, claim, frontend):
        prefix = await self.read(self.prefills[claim.rid], self.prefill)
        assert len(prefix) == 1
        index = next(
            i
            for i, engine in enumerate(frontend.engines())
            if engine["instance_id"] == claim.executor_id
        )
        await frontend.accept_executor(index, self.msgspec.msgpack.encode(claim))
        rest = await self.read(claim.rid, frontend)
        assert len(rest) == self.sampling["max_new_tokens"] - 1
        return prefix + rest

    def publication_observation(self, rid, checkpoint):
        # These are observations from the running readers, not conclusions from
        # the migration FSM. Preserve actual unexpected messages for analysis.
        return {
            "checkpoint": checkpoint,
            "rid": rid,
            "readers_healthy": self.error is None
            and all(not task.done() for task in self.tasks),
            "target_chunks": [
                {"error": str(chunk)} if isinstance(chunk, Exception) else chunk
                for frontend, output_rid, chunk in self.observed_outputs
                if frontend is self.second and output_rid == rid
            ],
            "notices": [
                {
                    "role": "target" if frontend is self.second else "source",
                    "kind": notice.kind,
                    "claim": self.msgspec.to_builtins(notice.claim),
                    "stages": (
                        [
                            self.msgspec.structs.asdict(stage)
                            for stage in notice.migration.stages
                        ]
                        if notice.migration
                        else []
                    ),
                }
                for frontend, notice in self.notices
                if notice.claim.rid == rid
            ],
        }

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def fault_case(
    prefill,
    first,
    second,
    port,
    *,
    bootstrap_host,
    first_index,
    second_index,
    case,
    room_base,
    model,
    plan,
    artifact,
):
    del second_index, room_base, model
    from tokenspeed.runtime.engine import zmq_wire
    from tokenspeed.runtime.engine.io_struct import DrainReqInput, ReadyNotice

    gate = Path(plan["actors"]["d1"]["work_dir"]) / "fault"
    mode = plan["fault"]["mode"]
    serving = Serving(
        prefill,
        first,
        second,
        {"bootstrap_host": bootstrap_host, "bootstrap_port": port},
        dict(case["sampling"]),
        case.get("input_ids", [1, 100, 200, 300]),
    )
    result = {
        "name": f"fault-{mode}",
        "mode": mode,
        "boundary": (
            "strict nonempty subset of one real RDMA API call completed; remainder unsubmitted"
            if mode == "partial-write-error"
            else "after one real RDMA API call returned success"
        ),
    }
    held = []
    try:
        reference = None
        # Both DP ranks execute actual forward work before the fault, including
        # deployments without shared EP collectives.
        for frontend in (second, first):
            for index in range(len(frontend.engines())):
                rid = await serving.submit(frontend, index)
                local = await serving.claim(rid, frontend, frontend)
                assert local.landing_id == local.executor_id
                tokens = await serving.accept(local, frontend)
                if reference is None:
                    reference = tokens
                assert tokens == reference
        result["local_output_ids"] = reference
        for index in range(len(first.engines())):
            for _ in range(2):
                rid = await serving.submit(first, index)
                claim = await serving.claim(rid, first, first)
                assert claim.landing_id == claim.executor_id
                held.append(rid)
        extra = await serving.submit(first, first_index)
        remote = await serving.claim(extra, first, second, hello=False)
        real = await until(
            lambda: next(
                (
                    e
                    for e in fault_events(gate)
                    if e["stage"]
                    == (
                        "real_partial_write_returned"
                        if mode == "partial-write-error"
                        else "real_write_returned"
                    )
                ),
                None,
            )
        )
        assert real["real_rc"] == 0, real
        assert remote.landing_id != remote.executor_id
        result["injected_claim"] = serving.msgspec.to_builtins(remote)
        result["real_write"] = real
        if mode == "hold-success":
            queued = await serving.submit(first, first_index)
            await until(
                lambda: sum(row["ready_import_preparing"] for row in snapshot(second))
                >= 2
            )
            await until(
                lambda: any(
                    row["ready_write_tasks_reserved"] == 1 for row in snapshot(first)
                )
            )
            await asyncio.sleep(2)
            assert (
                serving.confirmed(queued, first, second) is None
            ), "writer pressure confirmed a second exclusive claim"
            result["while_held"] = {
                "source": snapshot(first),
                "target": snapshot(second),
            }
            assert all(
                row["ready_write_tasks_limit"] == 1
                for row in result["while_held"]["source"]
            )
            (gate / "release").touch(exist_ok=False)
            for rid in (extra, queued):
                claim = await serving.claim(rid, first, second)
                assert await serving.accept(claim, second) == reference

                async def complete_record():
                    def sample():
                        raw = first.migration_record(
                            serving.msgspec.msgpack.encode(claim), second
                        )
                        record = (
                            serving.msgspec.msgpack.decode(raw, type=ReadyNotice)
                            if raw
                            else None
                        )
                        if (
                            record
                            and record.migration
                            and {s.version for s in record.migration.stages}
                            == {1, 2, 3, 4, 6}
                        ):
                            assert (
                                next(
                                    s for s in record.migration.stages if s.version == 6
                                ).outcome
                                == "success"
                            )
                            return serving.msgspec.to_builtins(record)
                        return None

                    return await until(sample)

                result.setdefault("completed_migrations", []).append(
                    await complete_record()
                )
            for rid in held:
                await first.abort(rid)
            await until(
                lambda: all(
                    snapshot(f)
                    and all(
                        row["ready_landing_cleanup"]
                        == row["ready_import_preparing"]
                        == row["ready_executor_owned"]
                        == row["ready_write_tasks_reserved"]
                        == row["ready_unretired_transfers"]
                        == 0
                        for row in snapshot(f)
                    )
                    for f in (first, second)
                )
            )
        else:
            await until(
                lambda: any(e["stage"] == "injected_error" for e in fault_events(gate))
            )
            await until(
                lambda: any(
                    row["ready_unretired_transfers"] > 0 for row in snapshot(first)
                )
            )
            await until(
                lambda: any(
                    row["ready_unretired_transfers"] > 0 for row in snapshot(second)
                )
            )

            def failed_record():
                raw = first.migration_record(
                    serving.msgspec.msgpack.encode(remote), second
                )
                record = (
                    serving.msgspec.msgpack.decode(raw, type=ReadyNotice)
                    if raw
                    else None
                )
                if record and record.migration:
                    stages = {stage.version: stage for stage in record.migration.stages}
                    if 5 in stages:
                        assert set(stages) == {1, 5}, stages
                        assert stages[5].outcome == "failed"
                        assert stages[5].failure_stage == "Transfer"
                        return {
                            "wire": serving.msgspec.to_builtins(record),
                            "rid": record.claim.rid,
                            "stages": [
                                serving.msgspec.structs.asdict(stage)
                                for stage in record.migration.stages
                            ],
                        }
                return None

            result["failed_migration"] = await until(failed_record)
            target_index = next(
                i
                for i, engine in enumerate(second.engines())
                if engine["instance_id"] == remote.executor_id
            )
            result["rejections"] = []
            for frontend, index in ((first, first_index), (second, target_index)):
                rid = await serving.submit(frontend, index, prefill=False)
                result["rejections"].append(
                    await serving.read(rid, frontend, rejection=True)
                )
            for rid in held:
                await first.abort(rid)
            await until(
                lambda: all(
                    snapshot(f)
                    and all(row["ready_executor_owned"] == 0 for row in snapshot(f))
                    for f in (first, second)
                )
            )
            result["cancelled_held_request_ids"] = held
            result["quarantined_request_id"] = extra
            before = {}
            for role, frontend, instance in (
                ("source", first, remote.landing_id),
                ("target", second, remote.executor_id),
            ):
                before[role] = await isolated_quarantine(
                    frontend, instance=instance, role=role
                )
            result["before_drain"] = {role: row["load"] for role, row in before.items()}
            result["quarantine_before_drain"] = before
            result["drain"] = {}
            result["publication_observations"] = [
                serving.publication_observation(extra, "before_drain")
            ]
            assert_no_failed_publication(result["publication_observations"][0], extra)
            for role, frontend in (("source", first), ("target", second)):
                try:
                    async with asyncio.timeout(2):
                        replies = await frontend.control(
                            [zmq_wire.encode_control(DrainReqInput())]
                        )
                except TimeoutError:
                    result["drain"][role] = "deadline_exceeded_without_retirement_ack"
                else:
                    raise AssertionError(
                        f"{role}: unretired DMA unexpectedly acknowledged drain: {replies}"
                    )
                previous = {row["instance_id"]: row for row in before[role]["load"]}
                await until(
                    lambda: (
                        (
                            rows
                            if rows
                            and all(
                                row["report_version"]
                                > previous[row["instance_id"]]["report_version"]
                                for row in rows
                            )
                            else None
                        )
                        if (rows := snapshot(frontend))
                        else None
                    )
                )
                after = await isolated_quarantine(
                    frontend,
                    instance=(
                        remote.landing_id if role == "source" else remote.executor_id
                    ),
                    role=role,
                )
                assert_quarantine_retained(before[role], after)
                result.setdefault("after_drain", {})[role] = after["load"]
                result.setdefault("quarantine_after_drain", {})[role] = after
                observation = serving.publication_observation(
                    extra, f"after_{role}_drain"
                )
                result["publication_observations"].append(observation)
                assert_no_failed_publication(observation, extra)
            result["recovery"] = (
                "No retirement fence exists after native error; admission remains closed until owned deployment is replaced"
            )
        result["fault_events"] = fault_events(gate)
        result["passed"] = True
        native.dump(artifact / "fault-result.json", result)
        return result
    except BaseException:
        result["error"] = traceback.format_exc()
        raise
    finally:
        if mode == "hold-success" and gate.exists():
            (gate / "release").touch()
        await serving.close()
        native.dump(artifact / "fault-result.json", result)


def assert_no_failed_publication(observation, rid):
    assert observation["rid"] == rid
    assert observation["readers_healthy"] is True, observation
    assert observation["target_chunks"] == [], observation
    for notice in observation["notices"]:
        assert notice["kind"] != "ExecutorHello", notice
        assert not any(
            stage["version"] in (2, 3, 4, 6) for stage in notice["stages"]
        ), notice


def assert_partial_write(real):
    requested, copied = real["requested_bytes"], real["copied_bytes"]
    assert type(requested) is int and type(copied) is int
    assert 0 < copied < requested <= (1 << 64) - 1, real
    assert real["submitted_bytes"] == copied, real
    assert real["unsubmitted_bytes"] == requested - copied, real
    assert real["operation"] in ("ts_mooncake_write", "ts_mooncake_write_pages"), real


def fault_cleanup_expectations(plan, fault, events):
    """Allow replacement only after rechecking both native quarantine censuses."""
    assert fault["passed"] is True
    mode = plan["fault"]["mode"]
    assert fault["mode"] == mode
    real = fault["real_write"]
    assert real["stage"] == (
        "real_partial_write_returned"
        if mode == "partial-write-error"
        else "real_write_returned"
    )
    assert real["real_rc"] == 0
    assert real["mode"] == mode and real in events
    stage = "released" if mode == "hold-success" else "injected_error"
    assert any(
        e["stage"] == stage and e["pid"] == real["pid"] and e["mode"] == mode
        for e in events
    )
    assert not any(e["stage"] == "gate_timeout" for e in events)
    expected = {role: (0, -15) for role in native.ROLES}
    if mode == "hold-success":
        return expected
    assert mode in ("error-after-success", "partial-write-error")
    if "publication_observations" not in fault:
        raise ValueError(
            "fault evidence v2 requires actual failed-rid output/notice observations; old artifacts cannot prove this check"
        )
    migration = fault["failed_migration"]
    assert migration["rid"] == fault["quarantined_request_id"]
    stages = {stage["version"]: stage for stage in migration["stages"]}
    assert set(stages) == {1, 5}, migration
    assert (
        stages[5]["outcome"] == "failed" and stages[5]["failure_stage"] == "Transfer"
    ), migration
    assert len(fault["rejections"]) == 2
    assert all(
        "retirement" in row and "unconfirmed" in row for row in fault["rejections"]
    )
    observations = fault["publication_observations"]
    assert [row["checkpoint"] for row in observations] == [
        "before_drain",
        "after_source_drain",
        "after_target_drain",
    ]
    for observation in observations:
        assert_no_failed_publication(observation, fault["quarantined_request_id"])
    if mode == "partial-write-error":
        assert_partial_write(real)
        partial_events = [
            e for e in events if e["stage"] == "real_partial_write_returned"
        ]
        assert partial_events == [real], partial_events
        errors = [e for e in events if e["stage"] == "injected_error"]
        assert len(errors) == 1 and errors[0]["pid"] == real["pid"], errors
        assert errors[0]["real_rc"] == 0
        assert_partial_write(errors[0])
        for key in (
            "operation",
            "requested_bytes",
            "submitted_bytes",
            "copied_bytes",
            "unsubmitted_bytes",
        ):
            assert errors[0][key] == real[key], (real, errors[0])
        assert not any(
            e["stage"] in ("partial_invalid", "real_write_returned") for e in events
        )
    for role in ("source", "target"):
        assert fault["drain"][role] == "deadline_exceeded_without_retirement_ack"
        before = fault["quarantine_before_drain"][role]
        after = fault["quarantine_after_drain"][role]
        owners = [
            row["instance_id"]
            for row in before["load"]
            if row["ready_unretired_transfers"] == 1
        ]
        assert len(owners) == 1, before
        actor = "d1" if role == "source" else "d2"
        ranks = plan["actors"][actor].get("attention_dp", 1)
        for census in (before, after):
            assert len(census["load"]) == ranks
            measured = quarantine_capacity(
                census["load"],
                {int(rank): value for rank, value in census["admission"].items()},
                instance=owners[0],
                role=role,
            )
            assert measured is not None and measured == census["ownership"]
        assert_quarantine_retained(before, after)
        previous = {row["instance_id"]: row for row in before["load"]}
        assert all(
            row["report_version"] > previous[row["instance_id"]]["report_version"]
            for row in after["load"]
        )
        expected[actor] = (0, -15, -9)
    return expected


def analyze(plan, root):
    fault = json.loads((root / "fault-result.json").read_text())
    events = fault_events(root / "actors" / "d1" / "fault")
    expected = fault_cleanup_expectations(plan, fault, events)
    real_libraries = []
    for role in native.ROLES:
        before = json.loads((root / "actors" / role / "before.json").read_text())
        real_libraries.append(before["fault_proxy"]["real_library_sha256"])
    assert len(set(real_libraries)) == 1, "real Mooncake library bytes differ"
    native.analyze(plan, root, expected_returncodes=expected)
    report = json.loads((root / "report.json").read_text())
    report["fault"] = fault
    report["scope"]["fault_evidence_version"] = 2
    report["scope"]["rdma_evidence"] = (
        "Real native RDMA completed a strict subset; remaining bytes were not submitted before injected -EIO"
        if plan["fault"]["mode"] == "partial-write-error"
        else "Real native RDMA API returned success before test-only delay/error interception; no CPU KV substitute"
    )
    report["scope"]["full_migration_completed_in_fault_case"] = (
        plan["fault"]["mode"] == "hold-success"
    )
    report["scope"]["physical_nic_failure"] = False
    report["scope"]["cleanup"] = (
        "Owned quarantined D actors may require recorded TERM-to-KILL replacement; this is not successful drain or DMA retirement"
        if plan["fault"]["mode"] != "hold-success"
        else "Normal exit required; forced replacement is not accepted"
    )
    native.dump(root / "report.json", report)
    print(f"FAULT_VALIDATION_PASSED {root / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-plan")
    actor = sub.add_parser("actor")
    actor.add_argument("--role", required=True, choices=native.ROLES)
    for name in ("controller", "analyze"):
        sub.add_parser(name).add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.command == "actor":
        install_actor(plan, args.role)
        native.run_actor(plan, args.role)
    elif args.command == "controller":

        async def run_case(*positional, **keywords):
            return await fault_case(
                *positional, **keywords, plan=plan, artifact=args.artifact_dir
            )

        native._continuations = run_case
        native.run_controller(plan, args.artifact_dir)
    elif args.command == "analyze":
        analyze(plan, args.artifact_dir)
    else:
        print("FAULT_PLAN_VALID", flush=True)


if __name__ == "__main__":
    main()
