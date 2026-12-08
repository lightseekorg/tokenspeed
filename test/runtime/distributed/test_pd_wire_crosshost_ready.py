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

"""Real two-host P -> D1 -> D2 validation using the native engine wire.

The controller binds real FrontendListener sockets on host A. Independent
actors run the unmodified engine on A (P/D1) and B (D2); start the controller
first, then all three actors. No SSH, discovery surrogate or transfer shim is
used. The controller records native migration/output evidence and profiles.
Copy each actor's work directory into ARTIFACT_DIR/actors/ROLE before running
analyze. See crosshost-ready.md for the plan schema and execution sequence.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROLES = ("p", "d1", "d2")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def pool_transfer_budget(plan):
    # Omission preserves the original tiny-fixture pool. Real models must size
    # the per-direction share for their whole KV pages, not just prompt tokens.
    budget = plan.get("ready_pool_max_transfer_bytes", 64 << 20)
    peers = sum(plan["actors"][role].get("attention_dp", 1) for role in ("d1", "d2"))
    if type(budget) is not int or not 2 * peers <= budget <= (1 << 63) - 1:
        raise ValueError(
            "transfer budget must be int64 bytes covering both peer directions"
        )
    return budget


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan["execution"] not in ("eager", "cuda_graph"):
        raise ValueError("execution must explicitly select eager or cuda_graph")
    if set(plan["actors"]) != set(ROLES):
        raise ValueError("exactly p, d1 and d2 actors are required")
    hosts = {role: plan["actors"][role]["host"] for role in ROLES}
    if hosts["p"] != hosts["d1"] or hosts["p"] == hosts["d2"]:
        raise ValueError("P and D1 must run on A and D2 on a different host B")
    if plan["controller_host"] != hosts["p"]:
        raise ValueError("the controller must run on P/D1 host A")
    if any(socket.inet_aton(host) == b"\x7f\x00\x00\x01" for host in hosts.values()):
        raise ValueError("cross-host actors cannot advertise loopback")
    base = plan["frontend_port_base"]
    if not (1024 <= base <= 65527):
        raise ValueError("frontend_port_base must leave room for nine ports")
    control_ports = [
        plan["bootstrap_port"],
        plan["d1_control_port"],
        plan["d2_control_port"],
    ]
    if any(not 1024 <= port <= 65535 for port in control_ports):
        raise ValueError("bootstrap/control ports must be in 1024..65535")
    if len(set([*range(base, base + 9), *control_ports])) != 12:
        raise ValueError("frontend, bootstrap and control ports must be distinct")
    if len(bytes.fromhex(plan["control_key"])) != 32:
        raise ValueError("control_key must be 32 random bytes encoded as hex")
    for name in ("startup_timeout_s", "test_timeout_s", "actor_timeout_s"):
        if plan[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if plan["actor_timeout_s"] <= plan["startup_timeout_s"] + plan["test_timeout_s"]:
        raise ValueError("actor timeout must leave time for startup and validation")
    if set(str(plan["actors"]["p"]["gpu"]).split(",")) & set(
        str(plan["actors"]["d1"]["gpu"]).split(",")
    ):
        raise ValueError("P and D1 must use different explicitly selected GPUs")
    for actor in plan["actors"].values():
        for field in ("python", "pythonpath", "model", "work_dir"):
            if not Path(actor[field]).is_absolute():
                raise ValueError(f"actor {field} must be an absolute path")
        gpus = str(actor["gpu"]).split(",")
        world = actor.get("attention_tp", 1) * actor.get("attention_dp", 1)
        if any(not gpu.isdecimal() for gpu in gpus) or len(set(gpus)) != world:
            raise ValueError(
                "each actor must explicitly select one GPU per physical rank"
            )
        if not isinstance(actor["engine_args"], list):
            raise TypeError("actor engine_args must explicitly be a list")
    pool_transfer_budget(plan)
    return plan


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def ib_counters():
    result = {}
    root = Path("/sys/class/infiniband")
    for path in sorted(root.glob("*/ports/*/counters/*")):
        try:
            result[str(path.relative_to(root))] = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return result


def actor_evidence(actor):
    from tokenspeed.runtime.pd.host_peer import mooncake_library, mooncake_protocol
    from tokenspeed.runtime.utils.network import get_local_ip_by_remote

    actual_host = get_local_ip_by_remote()
    if actual_host != actor["host"]:
        raise RuntimeError(
            f"PD advertises {actual_host}, plan expects {actor['host']}; "
            "get_local_ip_by_remote does not honor TOKENSPEED_HOST_IP"
        )
    library = Path(mooncake_library()).resolve()
    protocol = mooncake_protocol()
    if protocol != "rdma":
        raise RuntimeError(f"this H20 cross-host test requires RDMA, got {protocol}")
    import tokenspeed_engine

    executable = Path(
        os.environ.get("TOKENSPEED_HOST_BINARY", str(tokenspeed_engine.host_binary()))
    ).resolve()
    modules = {"ts-host": {"path": str(executable), "sha256": sha256(executable)}}
    for name in ("tokenspeed_engine._native", "tokenspeed_engine._host"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"missing native dependency {name}")
        path = Path(spec.origin).resolve()
        modules[name] = {"path": str(path), "sha256": sha256(path)}
    model = Path(actor["model"])
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise RuntimeError("the test requires a real local safetensors checkpoint")
    files = sorted(set([*weights, *model.glob("*.json")]))
    return {
        "host": actual_host,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "python": sys.executable,
        "cuda_visible_devices": actor["gpu"],
        "mooncake": {
            "library": str(library),
            "sha256": sha256(library),
            "protocol": protocol,
        },
        "native_modules": modules,
        "model_files": {path.name: sha256(path) for path in files},
        "ib_counters": ib_counters(),
        "gpu_inventory": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,memory.free",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=15,
        ),
    }


def actor_command(plan, role, *, dist_init_port, http_port):
    actor = plan["actors"][role]
    root = Path(actor["work_dir"])
    index = ROLES.index(role)
    tp, dp = actor.get("attention_tp", 1), actor.get("attention_dp", 1)
    world = tp * dp
    command = [
        actor["python"],
        "-m",
        "tokenspeed.runtime.entrypoints.engine",
        "--model",
        actor["model"],
        "--world-size",
        str(world),
        "--nprocs-per-node",
        str(world),
        "--attn-tp-size",
        str(tp),
        "--dense-tp-size",
        "1",
        "--lm-head-tp-size",
        "1",
        "--moe-tp-size",
        "1",
        "--expert-parallel-size",
        str(actor.get("expert_parallel", 1)),
        "--pipeline-parallel-size",
        "1",
        "--data-parallel-size",
        str(dp),
        "--disable-kvstore",
        "--sampling-backend",
        plan.get("sampling_backend", "greedy"),
        "--disaggregation-mode",
        "prefill" if role == "p" else "decode",
        "--disaggregation-transfer-backend",
        "mooncake",
        "--max-num-seqs",
        str(2 * dp),
        "--max-model-len",
        "512",
        "--max-total-tokens",
        "2048",
        "--dist-init-addr",
        f"127.0.0.1:{dist_init_port}",
        "--port",
        str(http_port),
        "--data-parallel-address",
        plan["controller_host"],
        "--data-parallel-rpc-port",
        str(plan["frontend_port_base"] + 3 * index),
        "--zmq-engine-index",
        "0",
        "--disable-prefill-graph",
    ]
    if "sampling_stream" in plan:
        command.extend(["--sampling-stream", plan["sampling_stream"]])
    if "grammar_backend" in plan:
        command.extend(["--grammar-backend", plan["grammar_backend"]])
    if plan["execution"] == "eager":
        command.append("--enforce-eager")
    else:
        command.extend(
            ["--cudagraph-capture-sizes", "1", "2", "--max-cudagraph-capture-size", "2"]
        )
    if role == "p":
        command.extend(["--disaggregation-bootstrap-port", str(plan["bootstrap_port"])])
    else:
        pool = root / "pool.json"
        dump(
            pool,
            {
                "version": 1,
                "control_port": plan[f"{role}_control_port"],
                "peers": [
                    [
                        plan["actors"][name]["host"],
                        plan[f"{name}_control_port"]
                        + rank * plan["actors"][name].get("attention_tp", 1),
                    ]
                    for name in ("d1", "d2")
                    for rank in range(plan["actors"][name].get("attention_dp", 1))
                ],
                "max_transfer_bytes": pool_transfer_budget(plan),
                "max_write_tasks": 16,
                "max_pending_requests": 32,
                "max_pending_bytes": 4 << 20,
                "max_admission_sessions": 4096,
                "max_admission_session_bytes": 1 << 20,
                "request_timeout_ms": 180000,
                "local_preference_ms": 20,
            },
        )
        command.extend(
            [
                "--decode-consumption",
                "peer",
                "--decode-retraction-policy",
                "disabled",
                "--decode-ready-config",
                str(pool),
                "--disaggregation-decode-extra-slots",
                "3",
            ]
        )
    command.extend(actor["engine_args"])
    return command


def session_processes(session):
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            raw = (path / "stat").read_text()
            fields = raw[raw.rfind(")") + 2 :].split()
            if fields[0] != "Z" and int(fields[3]) == session:
                yield int(path.name), int(fields[19])
        except (FileNotFoundError, ProcessLookupError):
            continue


def signal_session(session, sig):
    signalled = []
    for pid, ticks in session_processes(session):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if (pid, ticks) in session_processes(session):
                signal.pidfd_send_signal(fd, sig)
                signalled.append((pid, ticks))
        except ProcessLookupError:
            continue
        finally:
            os.close(fd)
    return signalled


def run_actor(plan, role):
    actor = plan["actors"][role]
    root = Path(actor["work_dir"])
    root.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(actor["gpu"])
    os.environ["PYTHONPATH"] = (
        actor["pythonpath"] + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    sys.path[:0] = actor["pythonpath"].split(os.pathsep)
    before = actor_evidence(actor)
    dump(root / "before.json", before)
    command = actor_command(
        plan, role, dist_init_port=free_port(), http_port=free_port()
    )
    dump(root / "launch.json", {"role": role, "command": command})
    env = dict(
        os.environ,
        TOKENSPEED_DECODE_READY_CONTROL_KEY=plan["control_key"],
        TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S="300",
        TOKENSPEED_KERNEL_VERBOSE="1",
        PYTHONUNBUFFERED="1",
        TS_HOST_LOG="info,ts_pd=debug,ts_control=debug",
    )
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda _sig, _frame: stopped.set())
    signal.signal(signal.SIGINT, lambda _sig, _frame: stopped.set())
    with (root / "engine.log").open("wb") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    dump(
        root / "process.json", {"launcher_pid": process.pid, "session_id": process.pid}
    )
    deadline = time.monotonic() + plan["actor_timeout_s"]
    try:
        while process.poll() is None and not stopped.wait(0.25):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"actor {role} exceeded its hard timeout")
        if process.poll() is not None and process.returncode != 0:
            raise RuntimeError(f"actor {role} engine exited with {process.returncode}")
    finally:
        # Let the launcher stop its ranks in ownership order. Signalling the
        # whole session first can kill Python execution children before their
        # native hosts drain and turns a clean shutdown into a false failure.
        if process.poll() is None:
            process.terminate()
        end = time.monotonic() + 35
        while any(session_processes(process.pid)) and time.monotonic() < end:
            time.sleep(0.2)
        forced = signal_session(process.pid, signal.SIGKILL)
        process.wait()
        dump(
            root / "after.json",
            {
                "host": before["host"],
                "hostname": socket.gethostname(),
                "ib_counters": ib_counters(),
                "engine_returncode": process.returncode,
                "forced_termination": bool(forced),
                "forced_session_processes": forced,
                "remaining_session_processes": list(session_processes(process.pid)),
            },
        )


async def profile(frontend, operation):
    from tokenspeed.runtime.engine import zmq_wire

    async with asyncio.timeout(60):
        replies = await frontend.control([zmq_wire.encode_control(operation)])
    if len(replies) != len(frontend.engines()):
        raise RuntimeError(
            f"expected one reply per replica, got {len(replies)} profile replies"
        )
    for raw in replies:
        reply = zmq_wire.decode_control_output(raw[0])
        if not reply.success:
            raise RuntimeError(reply.message)


def run_controller(plan, root):
    from tokenspeed_engine import FrontendListener

    from tokenspeed.runtime.engine.io_struct import ProfileReq, ProfileReqType

    root.mkdir(parents=True, exist_ok=False)
    pending = []
    listeners = []
    addresses = {}
    base = plan["frontend_port_base"]
    for index, role in enumerate(ROLES):
        ports = [base + index * 3 + offset for offset in range(3)]
        endpoints = [f"tcp://{plan['controller_host']}:{port}" for port in ports]
        listener = FrontendListener.bind(
            handshake_address=endpoints[0],
            input_address=endpoints[1],
            output_address=endpoints[2],
            first_engine_index=0,
            num_engines=plan["actors"][role].get("attention_dp", 1),
            routing="bootstrap_room",
            handshake_timeout_s=plan["startup_timeout_s"],
            send_timeout_s=60,
        )
        listeners.append(listener)
        pending.append(listener.accept())
        addresses[role] = endpoints
    dump(root / "listening.json", addresses)
    print(f"CONTROLLER_LISTENING {root / 'listening.json'}", flush=True)
    report = {
        "status": "waiting_for_actors",
        "execution": plan["execution"],
        "frontends": addresses,
    }
    dump(root / "report.json", report)

    async def run():
        frontends = await asyncio.gather(
            *(asyncio.to_thread(item.wait) for item in pending)
        )
        report["engines"] = {
            role: frontend.engines() for role, frontend in zip(ROLES, frontends)
        }
        report["status"] = "validating"
        dump(root / "report.json", report)
        started = []
        try:
            for role, frontend in zip(ROLES, frontends):
                await profile(
                    frontend,
                    ProfileReq(
                        type=ProfileReqType.START_PROFILE,
                        output_dir=str(
                            Path(plan["actors"][role]["work_dir"]) / "profiles"
                        ),
                        profile_id="crosshost-serving",
                        activities=["CPU", "GPU"],
                        with_stack=False,
                        record_shapes=False,
                    ),
                )
                started.append(frontend)
            async with asyncio.timeout(plan["test_timeout_s"]):
                cases = plan.get(
                    "cases",
                    [
                        {
                            "name": "greedy",
                            "sampling": {
                                "max_new_tokens": 6,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                        }
                    ],
                )
                results = []
                for case_index, case in enumerate(cases):
                    result = await _continuations(
                        *frontends,
                        plan["bootstrap_port"],
                        bootstrap_host=plan["actors"]["p"]["host"],
                        first_index=case.get("landing_dp_rank", 0),
                        second_index=case.get("executor_warm_dp_rank", 0),
                        case=case,
                        room_base=100 + 100 * case_index,
                        model=plan["actors"]["p"]["model"],
                    )
                    results.append(result)
                    report["cases"] = results
                    dump(root / "report.json", report)
                report["continuation"] = results[0]
                random_outputs = [
                    r["local_output_ids"]
                    for r in results
                    if r["name"].startswith("random-")
                ]
                if len(random_outputs) > 1 and all(
                    o == random_outputs[0] for o in random_outputs
                ):
                    raise AssertionError("different random seeds did not change output")
            report["status"] = "native_validation_passed_pending_artifacts"
        finally:
            for frontend in started:
                await profile(frontend, ProfileReq(type=ProfileReqType.STOP_PROFILE))

    try:
        asyncio.run(run())
    except BaseException:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        dump(root / "report.json", report)
    print(f"NATIVE_VALIDATION_PASSED {root / 'report.json'}", flush=True)


def trace_evidence(path):
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    kernels = [event["name"] for event in events if event.get("cat") == "kernel"]
    return {
        "gpu_kernels": len(kernels),
        "graph_launches": sum(
            event.get("name") in ("cudaGraphLaunch", "cuGraphLaunch")
            and event.get("ph") == "X"
            for event in events
        ),
        "kernel_names": sorted(set(kernels)),
    }


def actor_cleanup(after, *, role, expected_returncodes):
    """Keep actual exit and bounded forced cleanup separate from graceful drain."""
    returncode = after["engine_returncode"]
    if returncode not in expected_returncodes:
        raise RuntimeError(f"{role}: unexpected engine returncode {returncode}")
    if after["remaining_session_processes"]:
        raise RuntimeError(f"{role}: test-owned processes remain")
    forced = after.get("forced_termination", False)
    processes = after.get("forced_session_processes", [])
    if forced != bool(processes):
        raise RuntimeError(f"{role}: inconsistent forced cleanup evidence")
    if returncode == -signal.SIGKILL and not forced:
        raise RuntimeError(f"{role}: SIGKILL has no recorded owned cleanup")
    if forced and -signal.SIGKILL not in expected_returncodes:
        raise RuntimeError(f"{role}: unexpected forced cleanup")
    return {
        "engine_returncode": returncode,
        "forced_termination": forced,
        "forced_session_processes": processes,
        "remaining_session_processes": after["remaining_session_processes"],
        "graceful": not forced,
    }


def analyze(plan, root, *, expected_returncodes):
    if set(expected_returncodes) != set(ROLES):
        raise ValueError("cleanup expectations must name every actor")
    report = json.loads((root / "report.json").read_text())
    if report["status"] not in ("native_validation_passed_pending_artifacts", "passed"):
        raise RuntimeError("native controller validation has not passed")
    evidence = {}
    model_files = []
    libraries = []
    native_modules = []
    hostnames = {}
    for role in ROLES:
        actor = root / "actors" / role
        before = json.loads((actor / "before.json").read_text())
        after = json.loads((actor / "after.json").read_text())
        if before["host"] != plan["actors"][role]["host"]:
            raise RuntimeError(f"{role}: actual host differs from planned host")
        cleanup = actor_cleanup(
            after, role=role, expected_returncodes=expected_returncodes[role]
        )
        log = (actor / "engine.log").read_text(errors="replace")
        rdma_lines = [
            line
            for line in log.splitlines()
            if "Mooncake transfer engine ready" in line and "rdma" in line
        ]
        if not rdma_lines:
            raise RuntimeError(f"{role}: missing real Mooncake RDMA startup log")
        tp = plan["actors"][role].get("attention_tp", 1)
        dp = plan["actors"][role].get("attention_dp", 1)
        traces = {}
        for dp_rank in range(dp):
            for tp_rank in range(tp):
                tag = f"DP{dp_rank}-TP{tp_rank}" if dp > 1 else f"TP{tp_rank}"
                trace = actor / "profiles" / f"crosshost-serving-{tag}.trace.json.gz"
                traced = trace_evidence(trace)
                traces[tag] = traced
                if traced["gpu_kernels"] == 0:
                    raise RuntimeError(f"{role}/{tag}: no profiled serving GPU kernels")
                if (
                    role != "p"
                    and plan["execution"] == "cuda_graph"
                    and traced["graph_launches"] == 0
                ):
                    raise RuntimeError(
                        f"{role}/{tag}: CUDA graph serving replay missing"
                    )
                if plan["execution"] == "eager" and traced["graph_launches"] != 0:
                    raise RuntimeError(f"{role}/{tag}: unexpected CUDA graph replay")
                if role != "p" and plan["actors"][role].get("require_deepep", False):
                    for operation in ("dispatch", "combine"):
                        if not any(
                            "deep_ep::" in name and operation in name
                            for name in traced["kernel_names"]
                        ):
                            raise RuntimeError(
                                f"{role}/{tag}: real DeepEP {operation} kernel missing"
                            )
        model_files.append(before["model_files"])
        libraries.append(before["mooncake"]["sha256"])
        native_modules.append(
            {name: value["sha256"] for name, value in before["native_modules"].items()}
        )
        hostnames[role] = before["hostname"]
        evidence[role] = {
            "host": before["host"],
            "hostname": before["hostname"],
            "mooncake": before["mooncake"],
            "native_modules": before["native_modules"],
            "profiles": traces,
            "cleanup": cleanup,
            "rdma_startup_lines": rdma_lines,
            "ib_counter_deltas": {
                name: value - before["ib_counters"][name]
                for name, value in after["ib_counters"].items()
                if name in before["ib_counters"]
                and value != before["ib_counters"][name]
            },
        }
    if not model_files[0] == model_files[1] == model_files[2]:
        raise RuntimeError("P/D1/D2 model contents differ")
    if not native_modules[0] == native_modules[1] == native_modules[2]:
        raise RuntimeError("P/D1/D2 native engine bytes differ")
    if len(set(libraries)) != 1:
        raise RuntimeError("P/D1/D2 Mooncake library bytes differ")
    if hostnames["p"] != hostnames["d1"] or hostnames["p"] == hostnames["d2"]:
        raise RuntimeError("actor hostnames do not prove execution on two hosts")
    report.update(
        status="passed",
        actors=evidence,
        scope={
            "native_engine_wire": True,
            "dynamo_http": False,
            "cross_host_kv_and_ready": True,
            "rdma_evidence": "real matching Mooncake library, RDMA startup, completed cross-host migration, profiled GPU continuation",
            "ib_counters": "host aggregate supporting evidence; other services may contribute",
        },
    )
    dump(root / "report.json", report)
    print(f"CROSSHOST_VALIDATION_PASSED {root / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("controller", "actor", "analyze", "validate-plan")
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.mode == "actor":
        if args.role is None:
            parser.error("actor requires --role")
        run_actor(plan, args.role)
    elif args.mode == "validate-plan":
        print("Plan syntax and topology valid; runtime/ports not yet verified.")
    else:
        if args.artifact_dir is None:
            parser.error(f"{args.mode} requires --artifact-dir")
        if args.mode == "controller":
            run_controller(plan, args.artifact_dir)
        else:
            analyze(
                plan,
                args.artifact_dir,
                expected_returncodes={role: (0, -signal.SIGTERM) for role in ROLES},
            )


async def _continuations(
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
):
    import msgspec

    from tokenspeed.runtime.engine.io_struct import MsgpackEncoder, ReadyNotice
    from tokenspeed.runtime.entrypoints.wire_driver import generate_request

    inputs = case.get("input_ids", [1, 100, 200, 300])
    sampling = dict(case["sampling"])
    encoder = MsgpackEncoder()
    prefills = {}

    async def submit(landing, engine_index, room):
        bootstrap = dict(
            bootstrap_host=bootstrap_host, bootstrap_port=port, bootstrap_room=room
        )
        p = generate_request(inputs, {**sampling, "max_new_tokens": 1}, **bootstrap)
        d = generate_request(
            inputs,
            sampling,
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
                raise RuntimeError(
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
            executor_ids = {
                engine["instance_id"]
                for index, engine in enumerate(executor.engines())
                if executor_index is None or index == executor_index
            }
            if (
                event.claim.landing_id
                != producer.engines()[producer_index]["instance_id"]
                or event.claim.executor_id not in executor_ids
            ):
                continue
            if event.kind == "Failed":
                raise RuntimeError(f"Ready failed for {event.claim.rid}")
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
                raise RuntimeError(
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
        assert 0 < len(rest) < sampling["max_new_tokens"]
        if sampling.get("ignore_eos", False):
            assert len(rest) == sampling["max_new_tokens"] - 1
            assert chunks[claim.rid][-1]["finish_reason"] == "length"
        assert [
            c["completion_tokens"] for c in chunks[claim.rid] if c["output_ids"]
        ] == list(range(2, len(rest) + 2))
        return prefix + rest

    try:
        warm = await submit(second, second_index, room_base + 1)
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
        first_warm = await submit(first, first_index, room_base)
        first_local = await both(
            first,
            first,
            {first_warm},
            producer_index=first_index,
            executor_index=first_index,
        )
        first_reference = await accept_and_read(first_local, first, first_index)
        assert first_reference == reference
        # Occupy each source DP replica's two native permits. Sibling ranks
        # must also be busy to prove the next claim crosses the host boundary.
        candidates = set()
        for engine_index in range(len(first.engines())):
            for offset in range(2):
                rid = await submit(
                    first, engine_index, room_base + 2 + 2 * engine_index + offset
                )
                claim = await both(
                    first,
                    first,
                    {rid},
                    producer_index=engine_index,
                    executor_index=engine_index,
                )
                assert claim.landing_id == claim.executor_id
                candidates.add(rid)
        extra = await submit(first, first_index, room_base + 20)
        candidates.add(extra)
        remote = await both(
            first,
            second,
            candidates,
            producer_index=first_index,
            executor_index=None,
        )
        assert remote.landing_id != remote.executor_id
        assert remote.landing_id == first.engines()[first_index]["instance_id"]
        actual_index = next(
            index
            for index, engine in enumerate(second.engines())
            if engine["instance_id"] == remote.executor_id
        )
        migrated = await accept_and_read(remote, second, actual_index)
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
        before_abort_versions = {
            snapshot.instance_id: snapshot.report_version
            for frontend in (first, second)
            for snapshot in frontend.fresh_snapshots()
        }
        for rid in candidates - {remote.rid}:
            await first.abort(rid)
        # The test operates on the real generated IDs, independently decoded
        # through the checkpoint tokenizer for grammar acceptance checks.
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model)
        text = tokenizer.decode(migrated, skip_special_tokens=True)
        validator = case.get("validator")
        if validator is not None:
            if validator["kind"] == "regex":
                assert re.fullmatch(validator["pattern"], text), repr(text)
            elif validator["kind"] == "json_schema":
                import jsonschema

                jsonschema.validate(json.loads(text), validator["schema"])
            else:
                raise ValueError(f"unknown validator: {validator['kind']}")
        # Retire every held claim before another case fills this pool. A fixed
        # sleep can hide slow remote cleanup and introduce spurious races.
        async with asyncio.timeout(30):
            while True:
                snapshots = [
                    list(frontend.fresh_snapshots()) for frontend in (first, second)
                ]
                if all(
                    len(items) == len(frontend.engines())
                    for items, frontend in zip(snapshots, (first, second))
                ) and all(
                    snapshot.report_version
                    > before_abort_versions.get(snapshot.instance_id, -1)
                    and snapshot.ready_landing_cleanup == 0
                    and snapshot.ready_import_preparing == 0
                    and snapshot.ready_executor_owned == 0
                    for items in snapshots
                    for snapshot in items
                ):
                    break
                await asyncio.sleep(0.02)
        return {
            "name": case["name"],
            "sampling": sampling,
            "grammar_validated": validator is not None,
            "decoded_output": text,
            "local_output_ids": reference,
            "landing_local_output_ids": first_reference,
            "migrated_output_ids": migrated,
            "finish_reasons": {
                "local": chunks[local.rid][-1]["finish_reason"],
                "landing_local": chunks[first_local.rid][-1]["finish_reason"],
                "migrated": chunks[remote.rid][-1]["finish_reason"],
            },
            "landing_id": remote.landing_id,
            "executor_id": remote.executor_id,
            "executor_dp_rank": second.engines()[actual_index]["data_parallel_rank"],
            "landing_dp_rank": first.engines()[first_index]["data_parallel_rank"],
            "migration_stages": sorted(stages),
        }
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    main()
