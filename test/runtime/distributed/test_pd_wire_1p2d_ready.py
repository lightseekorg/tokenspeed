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

"""Compare local and cross-replica first-decode continuations on three GPUs.

Set MODEL to a supported checkpoint and READY_TEST_GPUS to the comma-separated
GPU indices for P, D1 and D2, in that order. For TP=2, set READY_TEST_TP=2
and provide six devices. READY_TEST_EXECUTION must be eager or cuda_graph.
This uses the native engine frontend protocol.

The same-deployment test uses three GPUs for P and the two attention-DP
ranks. Set READY_TEST_EP=2, READY_TEST_PREFILL_MOE_BACKEND,
READY_TEST_MOE_BACKEND (decode) and READY_TEST_ALL2ALL to test a MoE checkpoint
with expert parallelism spanning those two ranks. READY_TEST_QUANTIZATION, if
set, is passed explicitly to both P and D; omit it to use checkpoint metadata.
For DeepEP, also set READY_TEST_DEEPEP_MODE explicitly. Normal mode cannot
replay decode graphs. Unquantized BF16 MoE has no DeepEP kernel: use supported
FP8/deep_gemm or MXFP4/marlin weights on H20; NVFP4 DeepEP needs SM100+. The
fixture generator's --hidden-size 2048 plus READY_TEST_QUANTIZATION=fp8 uses
the runtime's existing online quantization. Set its prefill backend to flashinfer_cutlass
and decode backend to deep_gemm: the latter's MoE kernel requires DeepEP.
A missing supported kernel is a failure, never an all2all fallback.

Profiles start after startup and must contain real GPU kernels on every rank.
In cuda_graph mode every decode rank must issue cudaGraphLaunch; DeepEP runs
must also execute its dispatch and combine kernels. An unavailable profiler
fails validation instead of treating startup capture as proof of replay.
The JSON result and per-rank traces remain under pytest's temporary directory;
use --basetemp to retain them at a chosen path. This is a single-host test.
"""

import asyncio
import gzip
import json
import os
import secrets
import socket
import time
from contextlib import ExitStack

import msgspec
import pytest

from tokenspeed.runtime.engine.io_struct import (
    MsgpackEncoder,
    ProfileReq,
    ProfileReqType,
    ReadyNotice,
)
from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, DeepEPMode, MoeBackend
from tokenspeed.runtime.utils.network import get_free_port, get_local_ip_by_remote


def _model_args():
    args = ["--model", os.environ["MODEL"]]
    if "READY_TEST_QUANTIZATION" in os.environ:
        args.extend(["--quantization", os.environ["READY_TEST_QUANTIZATION"]])
    return args


def _execution_args():
    execution = os.environ["READY_TEST_EXECUTION"]
    if execution == "eager":
        return execution, ["--enforce-eager", "--disable-prefill-graph"]
    if execution == "cuda_graph":
        return execution, [
            "--disable-prefill-graph",
            "--cudagraph-capture-sizes",
            "1",
            "2",
            "--max-cudagraph-capture-size",
            "2",
        ]
    raise ValueError(f"unsupported READY_TEST_EXECUTION={execution!r}")


def _profile_control(driver, operation):
    replies = driver.control(operation)
    assert len(replies) == driver.num_engines
    for reply in replies:
        assert reply.success, reply.message


def _trace_evidence(path):
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    kernels = [event["name"] for event in events if event.get("cat") == "kernel"]
    names = set(kernels)
    return {
        "trace": str(path),
        "gpu_kernels": len(kernels),
        "graph_launches": sum(
            event.get("name") in ("cudaGraphLaunch", "cuGraphLaunch")
            and event.get("ph") == "X"
            for event in events
        ),
        "deepep_dispatch": sorted(
            name for name in names if "deep_ep::" in name and "dispatch" in name
        ),
        "deepep_combine": sorted(
            name for name in names if "deep_ep::" in name and "combine" in name
        ),
    }


def _run_profiled(deployments, run, path, *, execution):
    """Profile real serving, then validate every expected physical rank."""
    for index, (driver, _role, _tp, _dp, _all2all) in enumerate(deployments):
        _profile_control(
            driver,
            ProfileReq(
                type=ProfileReqType.START_PROFILE,
                output_dir=str(path / f"engine-{index}"),
                profile_id="ready-serving",
                activities=["CPU", "GPU"],
                with_stack=False,
                record_shapes=False,
            ),
        )
    continuation = asyncio.run(run())
    # Stop all profilers before checking evidence, so a failed assertion still
    # leaves complete traces; ExitStack owns the engine process groups.
    for driver, _role, _tp, _dp, _all2all in deployments:
        _profile_control(driver, ProfileReq(type=ProfileReqType.STOP_PROFILE))
    evidence, errors = [], []
    for index, (driver, role, tp, dp, all2all) in enumerate(deployments):
        tags = [
            f"DP{dp_rank}-TP{tp_rank}" if dp > 1 else f"TP{tp_rank}"
            for dp_rank in range(dp)
            for tp_rank in range(tp)
        ]
        records = []
        for tag in tags:
            trace = path / f"engine-{index}" / f"ready-serving-{tag}.trace.json.gz"
            if not trace.is_file():
                errors.append(f"missing physical-rank trace: {trace}")
                continue
            record = _trace_evidence(trace)
            records.append({"rank": tag, **record})
            if record["gpu_kernels"] == 0:
                errors.append(f"{trace}: no GPU activity; rank execution unverified")
            if role == "decode":
                if execution == "cuda_graph" and record["graph_launches"] == 0:
                    errors.append(f"{trace}: no serving CUDA graph replay")
                if execution == "eager" and record["graph_launches"] != 0:
                    errors.append(f"{trace}: unexpected graph replay in eager mode")
                if all2all == "deepep" and not (
                    record["deepep_dispatch"] and record["deepep_combine"]
                ):
                    errors.append(f"{trace}: actual DeepEP dispatch/combine absent")
        evidence.append(
            {
                "role": role,
                "attention_tp": tp,
                "attention_dp": dp,
                "all2all": all2all,
                "args": driver.server_args,
                "ranks": records,
            }
        )
    report = path / "ready-validation.json"
    report.write_text(
        json.dumps(
            {
                "execution": execution,
                "continuation": continuation,
                "deployments": evidence,
                "errors": errors,
            },
            indent=2,
        )
    )
    print(f"Ready validation evidence: {report}")
    assert not errors, "\n".join(errors)


async def _continuations(prefill, first, second, port, *, first_index, second_index):
    inputs = [1, 100, 200, 300]
    encoder = MsgpackEncoder()
    prefills = {}

    async def submit(landing, engine_index, room):
        bootstrap = dict(
            bootstrap_host="127.0.0.1", bootstrap_port=port, bootstrap_room=room
        )
        p = generate_request(
            inputs, {"max_new_tokens": 1, "temperature": 0}, **bootstrap
        )
        d = generate_request(
            inputs,
            {"max_new_tokens": 6, "temperature": 0, "ignore_eos": True},
            ready_generation=1,
            ready_deadline_unix_ms=int(time.time() * 1000) + 120000,
            ready_reply_route=f"test/{room}",
            data_parallel_rank=landing.engines()[engine_index]["data_parallel_rank"],
            stream=True,
            **bootstrap,
        )
        prefills[d.rid] = p.rid
        await landing.generate([bytes(f) for f in encoder.encode(d)])
        await prefill.generate([bytes(f) for f in encoder.encode(p)])
        return d.rid

    async def notices(frontend, queue):
        while True:
            raw = await frontend.next_ready_notice()
            await queue.put((frontend, msgspec.msgpack.decode(raw, type=ReadyNotice)))

    async def outputs(frontend, queue):
        while True:
            for rid, chunk in await frontend.next_outputs():
                await queue.put((frontend, rid, chunk))

    nq, oq = asyncio.Queue(), asyncio.Queue()
    tasks = [
        asyncio.create_task(notices(f, nq)) for f in dict.fromkeys((first, second))
    ]
    tasks += [
        asyncio.create_task(outputs(f, oq))
        for f in dict.fromkeys((prefill, first, second))
    ]
    chunks = {}
    owners = {}

    async def both(producer, executor, candidates, *, producer_index, executor_index):
        confirmed, hellos = {}, {}
        observed = []
        while True:
            try:
                source, event = await asyncio.wait_for(nq.get(), 30)
            except TimeoutError:
                pytest.fail(
                    f"awaiting Ready notices for {candidates}, confirmed={list(confirmed)}, hello={list(hellos)}, observed={observed}"
                )
            observed.append(
                (
                    event.kind,
                    event.claim.rid,
                    event.claim.landing_id,
                    event.claim.executor_id,
                )
            )
            if event.claim.rid not in candidates:
                continue
            if (
                event.claim.landing_id
                != producer.engines()[producer_index]["instance_id"]
                or event.claim.executor_id
                != executor.engines()[executor_index]["instance_id"]
            ):
                continue
            if event.kind == "Failed":
                pytest.fail(f"Ready failed for {event.claim.rid}")
            assert event.prefix_end_seq == 1
            if event.kind == "ClaimConfirmed" and source is producer:
                confirmed[event.claim.rid] = event
            if event.kind == "ExecutorHello" and source is executor:
                hellos[event.claim.rid] = event
            for rid in confirmed.keys() & hellos.keys():
                grant, hello = confirmed[rid], hellos[rid]
                assert (
                    grant.claim == hello.claim
                    and grant.reply_route == hello.reply_route
                )
                return grant.claim

    async def read(rid, expected):
        while not chunks.get(rid) or chunks[rid][-1]["finish_reason"] is None:
            try:
                source, received, chunk = await asyncio.wait_for(oq.get(), 30)
            except TimeoutError:
                pytest.fail(
                    f"awaiting result for {rid}, received={chunks.get(rid, [])}"
                )
            if isinstance(chunk, Exception):
                raise chunk
            assert chunk["finish_reason"] != "abort", chunk
            chunks.setdefault(received, []).append(chunk)
            owners.setdefault(received, set()).add(id(source))
        assert owners[rid] == {id(expected)}
        return [t for c in chunks[rid] for t in c["output_ids"]]

    async def accept_and_read(claim, executor, engine_index):
        prefix = await read(prefills[claim.rid], prefill)
        assert len(prefix) == 1
        assert claim.executor_id == executor.engines()[engine_index]["instance_id"]
        await executor.accept_executor(engine_index, msgspec.msgpack.encode(claim))
        rest = await read(claim.rid, executor)
        assert len(rest) == 5
        assert [
            c["completion_tokens"] for c in chunks[claim.rid] if c["output_ids"]
        ] == [2, 3, 4, 5, 6]
        return prefix + rest

    try:
        warm = await submit(second, second_index, 101)
        local = await both(
            second,
            second,
            {warm},
            producer_index=second_index,
            executor_index=second_index,
        )
        assert local.landing_id == local.executor_id
        reference = await accept_and_read(local, second, second_index)
        # Exercise the landing's own forward path too. Merely importing KV and
        # holding grants does not prove its TP ranks execute or replay a graph.
        first_warm = await submit(first, first_index, 100)
        first_local = await both(
            first,
            first,
            {first_warm},
            producer_index=first_index,
            executor_index=first_index,
        )
        first_reference = await accept_and_read(first_local, first, first_index)
        assert first_reference == reference
        # Hold the two local grants so the third landing is offered to a peer.
        candidates = {
            await submit(first, first_index, room) for room in (102, 103, 104)
        }
        remote = await both(
            first,
            second,
            candidates,
            producer_index=first_index,
            executor_index=second_index,
        )
        assert remote.landing_id != remote.executor_id
        assert remote.landing_id == first.engines()[first_index]["instance_id"]
        migrated = await accept_and_read(remote, second, second_index)
        assert migrated == reference
        # Source retirement can arrive after the executor's final token. The
        # retained record must still converge through one or two frontends.
        async with asyncio.timeout(10):
            while True:
                raw = first.migration_record(msgspec.msgpack.encode(remote), second)
                record = msgspec.msgpack.decode(raw, type=ReadyNotice) if raw else None
                if record is not None and record.migration is not None:
                    stages = {stage.version: stage for stage in record.migration.stages}
                    if set(stages) == {1, 2, 3, 4, 6}:
                        break
                await asyncio.sleep(0.01)
        assert record.claim == remote
        assert stages[2].stage == "Imported"
        assert stages[3].stage == "ExecutorAccepted"
        assert stages[4].stage == "LandingReleased"
        assert stages[6].stage == "Completed"
        assert stages[6].outcome == "success"
        assert all(stage.observed_at_unix_ms > 0 for stage in stages.values())
        for frontend in dict.fromkeys((first, second)):
            async with asyncio.timeout(10):
                while not (snapshots := frontend.fresh_snapshots()):
                    await asyncio.sleep(0.01)
            assert len(snapshots) == len(frontend.engines())
            identities = {
                engine["data_parallel_rank"]: engine["instance_id"]
                for engine in frontend.engines()
            }
            for snapshot in snapshots:
                assert snapshot.instance_id == identities[snapshot.dp_rank]
                assert snapshot.report_version > 0
                assert snapshot.observed_at_unix_ms > 0
                assert snapshot.ready_landing_cleanup >= 0
                assert snapshot.ready_import_preparing >= 0
                assert snapshot.ready_executor_owned >= 0
        for rid in candidates - {remote.rid}:
            await first.abort(rid)
        return {
            "local_output_ids": reference,
            "landing_local_output_ids": first_reference,
            "migrated_output_ids": migrated,
            "landing_id": remote.landing_id,
            "executor_id": remote.executor_id,
            "migration_stages": sorted(stages),
        }
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_greedy_remote_first_decode_equals_local(tmp_path):
    if not os.environ.get("READY_TEST_GPUS") or not os.environ.get("MODEL"):
        pytest.skip("set MODEL and READY_TEST_GPUS for a Decode Ready pool")
    execution, execution_args = _execution_args()
    gpus = os.environ["READY_TEST_GPUS"].split(",")
    tp = int(os.environ.get("READY_TEST_TP", "1"))
    assert tp > 0 and len(set(gpus)) == len(gpus) == 3 * tp
    groups = [",".join(gpus[start : start + tp]) for start in range(0, len(gpus), tp)]
    address = get_local_ip_by_remote()
    ports = [get_free_port(), get_free_port()]
    secret = secrets.token_hex(32)
    bootstrap = get_free_port()
    with ExitStack() as engines:
        frontends = []
        deployments = []
        for index, role in enumerate(("prefill", "decode", "decode")):
            args = [
                *_model_args(),
                "--world-size",
                str(tp),
                "--attn-tp-size",
                str(tp),
                "--data-parallel-size",
                "1",
                "--disable-kvstore",
                "--disaggregation-mode",
                role,
                "--sampling-backend",
                "greedy",
                "--disaggregation-transfer-backend",
                "mooncake",
                *execution_args,
                "--max-num-seqs",
                "2",
                "--max-model-len",
                "512",
                "--max-total-tokens",
                "2048",
                "--dist-init-addr",
                f"127.0.0.1:{get_free_port()}",
                "--port",
                str(get_free_port()),
            ]
            if role == "prefill":
                args.extend(["--disaggregation-bootstrap-port", str(bootstrap)])
            else:
                path = tmp_path / f"pool-{index}.json"
                path.write_text(
                    json.dumps(
                        dict(
                            version=1,
                            control_port=ports[index - 1],
                            peers=[[address, p] for p in ports],
                            max_transfer_bytes=64 << 20,
                            max_write_tasks=16,
                            max_pending_requests=32,
                            max_pending_bytes=4 << 20,
                            max_admission_sessions=4096,
                            max_admission_session_bytes=1 << 20,
                            request_timeout_ms=180000,
                            local_preference_ms=20,
                        )
                    )
                )
                args.extend(
                    [
                        "--decode-consumption",
                        "peer",
                        "--decode-retraction-policy",
                        "disabled",
                        "--decode-ready-config",
                        str(path),
                        "--disaggregation-decode-extra-slots",
                        "3",
                    ]
                )
            driver = engines.enter_context(
                WireDriver(
                    args,
                    num_engines=1,
                    routing="bootstrap_room",
                    startup_timeout_s=600,
                    env={
                        "CUDA_VISIBLE_DEVICES": groups[index],
                        "TOKENSPEED_DECODE_READY_CONTROL_KEY": secret,
                        "TOKENSPEED_KERNEL_VERBOSE": "1",
                    },
                )
            )
            frontends.append(driver.frontend)
            deployments.append((driver, role, tp, 1, "none"))

        async def run():
            async with asyncio.timeout(150):
                return await _continuations(
                    *frontends, bootstrap, first_index=0, second_index=0
                )

        _run_profiled(deployments, run, tmp_path, execution=execution)


def test_greedy_same_deployment_dp_first_decode_equals_local(tmp_path):
    if not os.environ.get("READY_TEST_GPUS") or not os.environ.get("MODEL"):
        pytest.skip("set MODEL and READY_TEST_GPUS for a Decode Ready pool")
    if int(os.environ.get("READY_TEST_TP", "1")) != 1:
        pytest.skip("the same-deployment DP test uses three GPUs with attention TP1")
    execution, execution_args = _execution_args()
    gpus = os.environ["READY_TEST_GPUS"].split(",")
    assert len(set(gpus)) == len(gpus) == 3
    ep = int(os.environ.get("READY_TEST_EP", "1"))
    assert ep in (1, 2)
    # Validate the runtime's actual enums before starting even the P process.
    # In particular, "cutlass" is not the public "flashinfer_cutlass" name.
    moe_backends = (
        {
            "prefill": MoeBackend(os.environ["READY_TEST_PREFILL_MOE_BACKEND"]).value,
            "decode": MoeBackend(os.environ["READY_TEST_MOE_BACKEND"]).value,
        }
        if ep == 2
        else {}
    )
    all2all = (
        All2AllBackend(os.environ["READY_TEST_ALL2ALL"]).value if ep == 2 else "none"
    )
    deepep_args = []
    if all2all == "deepep":
        deepep_mode = DeepEPMode(os.environ["READY_TEST_DEEPEP_MODE"]).value
        if execution == "cuda_graph" and deepep_mode == "normal":
            raise ValueError(
                "DeepEP normal disables CUDA graph; select auto or low_latency"
            )
        deepep_args = ["--deepep-mode", deepep_mode]
    # A deployment addresses each rank at base + global_rank.
    while True:
        with socket.socket() as first, socket.socket() as second:
            first.bind(("", 0))
            base = first.getsockname()[1]
            if base == 65535:
                continue
            try:
                second.bind(("", base + 1))
            except OSError:
                continue
            break
    address = get_local_ip_by_remote()
    path = tmp_path / "pool-dp.json"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                control_port=base,
                peers=[[address, base], [address, base + 1]],
                max_transfer_bytes=64 << 20,
                max_write_tasks=16,
                max_pending_requests=32,
                max_pending_bytes=4 << 20,
                max_admission_sessions=4096,
                max_admission_session_bytes=1 << 20,
                request_timeout_ms=180000,
                local_preference_ms=20,
            )
        )
    )
    bootstrap = get_free_port()
    secret = secrets.token_hex(32)
    with ExitStack() as engines:
        frontends = []
        deployments = []
        for role, devices, dp in (
            ("prefill", gpus[0], 1),
            ("decode", ",".join(gpus[1:]), 2),
        ):
            args = [
                *_model_args(),
                "--world-size",
                str(dp),
                "--attn-tp-size",
                "1",
                "--data-parallel-size",
                str(dp),
                "--dense-tp-size",
                "1",
                "--moe-tp-size",
                "1",
                "--lm-head-tp-size",
                "1",
                "--ep-size",
                str(ep if role == "decode" else 1),
                "--disable-kvstore",
                "--disaggregation-mode",
                role,
                "--sampling-backend",
                "greedy",
                "--disaggregation-transfer-backend",
                "mooncake",
                *execution_args,
                "--max-num-seqs",
                str(2 * dp),
                "--max-model-len",
                "512",
                "--max-total-tokens",
                "2048",
                "--dist-init-addr",
                f"127.0.0.1:{get_free_port()}",
                "--port",
                str(get_free_port()),
            ]
            if ep == 2:
                # Exercise the selected expert transport, including idle DP
                # ranks, with real model weights and the normal forward path.
                args.extend(
                    [
                        "--moe-backend",
                        moe_backends[role],
                        "--disable-autotune",
                    ]
                )
                if role == "decode":
                    args.extend(["--all2all-backend", all2all, *deepep_args])
            if role == "prefill":
                args.extend(["--disaggregation-bootstrap-port", str(bootstrap)])
            else:
                args.extend(
                    [
                        "--decode-consumption",
                        "peer",
                        "--decode-retraction-policy",
                        "disabled",
                        "--decode-ready-config",
                        str(path),
                        "--disaggregation-decode-extra-slots",
                        "3",
                    ]
                )
            driver = engines.enter_context(
                WireDriver(
                    args,
                    num_engines=dp,
                    routing="bootstrap_room",
                    startup_timeout_s=600,
                    env={
                        "CUDA_VISIBLE_DEVICES": devices,
                        "TOKENSPEED_DECODE_READY_CONTROL_KEY": secret,
                        "TOKENSPEED_KERNEL_VERBOSE": "1",
                    },
                )
            )
            frontends.append(driver.frontend)
            deployments.append(
                (driver, role, 1, dp, all2all if role == "decode" else "none")
            )

        async def run():
            async with asyncio.timeout(150):
                return await _continuations(
                    frontends[0],
                    frontends[1],
                    frontends[1],
                    bootstrap,
                    first_index=0,
                    second_index=1,
                )

        _run_profiled(deployments, run, tmp_path, execution=execution)
