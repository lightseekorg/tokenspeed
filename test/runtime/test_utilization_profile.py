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

"""Native timeline integration with the real Qwen shared-expert implementation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest
import torch
from tokenspeed.runtime.execution.types import ModelExecutionResult
from tokenspeed.runtime.execution.utilization_profile import (
    RuntimeUtilizationProfile,
    UtilizationProfileConfig,
)
from tokenspeed_kernel.op_profile import profiled
from tokenspeed_kernel.profile_nsys import finalize_graph_nsight, finalize_nsight
from tokenspeed_kernel.profile_nvtx import GraphReplayCollector, ProfileStep


def _from_env(model, model_id, device, *, eager):
    return RuntimeUtilizationProfile.from_env(
        model=model,
        model_id=model_id,
        rank=0,
        device=device,
        enforce_eager=eager,
        disable_prefill_graph=True,
        speculative=False,
    )


def _hardware(root, *, compute, hbm):
    path = root / "hardware.json"
    peaks = dict(
        name="fixture",
        compute_flops_per_second=compute,
        hbm_bytes_per_second=hbm,
        source="synthetic test peaks, not device specifications",
    )
    path.write_text(json.dumps(peaks))
    return path


def _profile_config(output, hardware, *, run_id, window, policy, backend="nvtx"):
    start, steps, scopes = window
    return dict(
        run_id=run_id,
        output_dir=str(output),
        hardware=str(hardware),
        layers="layers",
        start_step=start,
        num_steps=steps,
        max_scopes=scopes,
        hbm_policy=policy,
        backend=backend,
    )


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA native timeline")
def test_reject_non_cuda_execution(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", "unused.json")
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        _from_env(torch.nn.Module(), "qwen", "cpu", eager=True)


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA native timeline")
def test_standalone_from_env_without_process_group(tmp_path, monkeypatch):
    if torch.distributed.is_initialized():
        pytest.skip("Requires a standalone process without an initialized group")
    hardware = _hardware(tmp_path, compute={}, hbm=None)
    config = _profile_config(
        tmp_path, hardware, run_id="standalone", window=(1, 1, 16), policy="unavailable"
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(path))
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    # CUDA is the configured execution device; constructing its CPU-side
    # observer must not allocate CUDA resources or initialize a process group.
    initialized = torch.cuda.is_initialized()
    profile = _from_env(model, "fixture", "cuda", eager=True)
    assert isinstance(profile, RuntimeUtilizationProfile)
    assert profile.model is model and profile.rank == 0
    assert profile.graph_enabled is False
    assert profile.output == tmp_path / "rank-0.metrics.json"
    snapshot = json.loads((tmp_path / "rank-0.config.json").read_text())
    assert snapshot["run_id"] == "standalone" and snapshot["rank"] == 0
    assert snapshot["graph_enabled"] is False
    assert not (tmp_path / "rank-0.communication.json").exists()
    assert not torch.distributed.is_initialized()
    assert torch.cuda.is_initialized() == initialized


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA native timeline")
@pytest.mark.parametrize("key", ["library", "nvtx_library"])
def test_eager_config_rejects_legacy_library(tmp_path, monkeypatch, key):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({key: "obsolete.so"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(path))
    with pytest.raises(ValueError, match="Remove the legacy library or nvtx_library"):
        _from_env(torch.nn.Module(), "fixture", "cuda", eager=True)


def _outputs(root, mode):
    if mode == "eager":
        return [root / "rank-0.metrics.json"]
    steps = (2,) if mode == "mixed" else (2, 3)
    return [root / f"rank-0.step-{step}.eager.json" for step in steps]


def _workload(root: Path, mode: str) -> None:
    # Keep GPU/model dependencies local to the native workload so the observer
    # construction regression above remains a CPU-only test.
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.qwen3_5_moe import Qwen3_5MoeMLP

    class ProfiledSharedExpert(Qwen3_5MoeMLP):
        @profiled(level="layer")
        def forward(self, x):
            return super().forward(x)

    class SharedExpertStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Qwen3.5-397B-A17B's actual shared-expert dimensions. Random weights
            # test the runtime/kernel path; this is not a checkpoint-quality test.
            self.layers = torch.nn.ModuleList(
                [
                    ProfiledSharedExpert(
                        hidden_size=4096,
                        intermediate_size=1024,
                        hidden_act="silu",
                        mapping=Mapping(rank=0, world_size=1),
                        quant_config=None,
                        reduce_results=False,
                        parallelism="moe_shared",
                    )
                    for _ in range(2)
                ]
            )

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(7)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = SharedExpertStack()
        for weight in model.parameters():
            torch.nn.init.normal_(weight, std=0.01)
        prefill = torch.randn(32, 4096)
        decode = prefill[:1].clone()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    profiler = _from_env(
        model,
        "Qwen3.5-397B-A17B/shared-expert/random-weights",
        "cuda",
        eager=mode == "eager",
    )
    assert profiler is not None
    fallback = mode != "eager"
    mixed = mode == "mixed"
    assert profiler.graph_enabled == fallback
    graph = None
    graph_output = None
    graph_key = ("proof", 1)
    assert profiler.output == root.resolve() / "rank-0.metrics.json"

    def forward(step, x):
        identity = profiler.begin_step(
            step=step, request_ids=("shared-expert-test",), pool_indices=(0,)
        )
        with torch.inference_mode(), torch.cuda.stream(stream), profiler.iteration(
            step=step, identity=identity
        ):
            if graph is not None and step == 3:
                with profiler.replay(
                    graph_key=graph_key,
                    batch_size=1,
                    padded_batch_size=1,
                    query_width=1,
                    query_shard=None,
                ):
                    graph.replay()
                result = graph_output
            else:
                with profiler.eager(
                    batch_size=1,
                    input_tokens=len(x),
                    decode_query_width=None,
                    query_sharded=False,
                ):
                    result = model(x)
            if identity is not None:
                event = torch.cuda.Event()
                event.record()
                identity.bind_result_event(event)
                if fallback:
                    assert identity.unavailable_reason is None
                    identity.bind_forward_id(step * 10)
        if identity is not None:
            event.synchronize()
            identity.device_results_ready(event)
        return result

    def reference(x):
        with torch.inference_mode():
            for layer in model.layers:
                gate, up = torch.nn.functional.linear(
                    x, layer.gate_up_proj.weight
                ).chunk(2, -1)
                activated = (torch.nn.functional.silu(gate.float()) * up.float()).to(
                    x.dtype
                )
                x = torch.nn.functional.linear(activated, layer.down_proj.weight)
        return x

    # Warm both input shapes before the bounded serving window.
    for _ in range(3):
        forward(0, prefill)
        forward(0, decode)
    if mixed:
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.stream(stream), profiler.capture(
            graph_key=graph_key, batch_size=1, query_width=1
        ), torch.cuda.graph(graph, stream=stream):
            graph_output = model(decode)
    profiler.start_window()
    forward(1, decode)
    assert not profiler.output.exists()
    prefill_output = forward(2, prefill)
    assert not profiler.output.exists()
    decode_output = forward(3, decode)
    # Output is ready immediately after the final batch, before shutdown.
    expected_steps = (2,) if mixed else (2, 3)
    outputs = _outputs(root, mode)
    if fallback:
        forward(4, decode)
        window = profiler.stop_window()
        assert window["persisted_eager"] == (1 if mixed else 2)
        assert window["persisted_payloads"] == int(mixed)
        assert window["dropped_metadata"] == 0
        saved = [path.read_bytes() for path in outputs]
        from tokenspeed_kernel.profile_nsys import (
            merge_forward_binding,
            read_eager_sidecar,
        )

        rows = [
            json.loads(line)
            for line in (root / "rank-0.replays.jsonl").read_text().splitlines()
        ]
        ready = {
            row["step_id"]: row
            for row in rows
            if row["event"] == "device_results_ready"
        }
        for row in rows:
            if row["event"] == "forward_identity_bound":
                merge_forward_binding(ready[row["step_id"]], row)
        assert sorted(row["forward_id"] for row in ready.values()) == [20, 30]
        for row in ready.values():
            if row.get("eager_sidecar") is not None:
                report = read_eager_sidecar(
                    row, config_sha256=window["profile_config_sha256"]
                )
                assert report["eager_step"]["serving_step"] == row["serving_step"]
    else:
        saved = [path.read_bytes() for path in outputs]
        forward(4, decode)
        assert [path.read_bytes() for path in outputs] == saved
        profiler.stop_window()
    assert not (root / "rank-0.step-4.eager.json").exists()
    stream.synchronize()
    torch.testing.assert_close(prefill_output, reference(prefill), rtol=0.01, atol=2e-5)
    torch.testing.assert_close(decode_output, reference(decode), rtol=0.01, atol=2e-5)
    reports = [json.loads(content) for content in saved]
    for report in reports:
        assert report["device_analysis"]["thread_id"] == threading.get_native_id()
        assert report["device_analysis"]["nvtx_payload_type"] == "int64"
        assert {layer["layer_id"] for layer in report["layers"]} >= {0, 1}
    ops = [op for report in reports for op in report["ops"]]
    assert {op["iter_id"] for op in ops} == set(expected_steps)
    for step in expected_steps:
        step_ops = [op for op in ops if op["iter_id"] == step]
        for op in step_ops:
            args = op["scalar_args"]
            assert args["logical_batch"] == 1
            assert (
                args["query_width"]
                == args["logical_tokens"]
                == (32 if step == 2 else 1)
            )
        assert Counter(op["implementation"] for op in step_ops) == {
            "torch_mm": 4,
            "silu_and_mul": 2,
        }


@pytest.mark.parametrize("mode", ["eager", "graph-fallback", "mixed"])
def test_qwen_shared_expert_native_timeline(tmp_path, mode):
    nsys = os.environ.get("TOKENSPEED_TEST_NSYS")
    if not nsys or not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("Requires NVIDIA CUDA and TOKENSPEED_TEST_NSYS (2026.5+)")
    root = tmp_path
    hardware = _hardware(root, compute={"bf16_tensor": 1e12}, hbm=1e12)
    config = _profile_config(
        root,
        hardware,
        run_id="qwen-shared-expert",
        window=(2, 2, 256),
        policy="logical_io_once",
    )
    if mode == "mixed":
        cuda_runtime = os.environ.get("TOKENSPEED_TEST_CUDA_RUNTIME")
        cupti = os.environ.get("TOKENSPEED_TEST_CUPTI")
        if not cuda_runtime or not cupti:
            pytest.skip(
                "Mixed native proof needs exact CUDA runtime and profiler CUPTI paths"
            )
        config.update(cuda_runtime_library=cuda_runtime, cupti_library=cupti)
    elif mode == "graph-fallback":
        config.update(cuda_runtime_library="libcudart.so", cupti_library="libcupti.so")
    (root / "capture.json").write_text(json.dumps(config))
    repo = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(repo / "python"), str(repo / "tokenspeed-kernel/python")]
        ),
        TOKENSPEED_TIMELINE_CONFIG=str(root / "capture.json"),
    )
    command = [
        nsys,
        "profile",
        "--trace=cuda,nvtx",
        *(["--cuda-graph-trace=node"] if mode == "mixed" else []),
        "--sample=none",
        "--cpuctxsw=none",
        f"--output={root / 'timeline'}",
        sys.executable,
        str(Path(__file__).resolve()),
        str(root),
        mode,
    ]
    try:
        subprocess.run(
            command, env=env, check=True, capture_output=True, text=True, timeout=240
        )
    except subprocess.CalledProcessError as error:
        pytest.fail(
            f"Nsight workload exited {error.returncode}\n"
            f"stdout:\n{error.stdout}\nstderr:\n{error.stderr}"
        )
    if mode == "mixed":
        report = finalize_graph_nsight(
            nsys=nsys,
            trace=root / "timeline.nsys-rep",
            replays=root / "rank-0.replays.jsonl",
            window=root / "rank-0.window.json",
            output=root / "mixed.metrics.json",
            hbm_policy="logical_io_once",
            hardware=None,
            registry=None,
        )
        assert report["collector_window"]["dropped_steps"] == []
        # The asynchronous writer can persist Graph metadata before an earlier eager step.
        eager, graph = sorted(report["steps"], key=lambda step: step["serving_step"])
        assert (eager["serving_step"], graph["serving_step"]) == (2, 3)
        assert eager["attribution_mode"] == "eager_nvtx_gpu_projection"
        assert graph["attribution_mode"] == "cuda_graph_node_ids"
        assert eager["forward_id"] == 20 and graph["forward_id"] == 30
        for step in (eager, graph):
            assert step["scope_kinds"] == ["layer", "model", "op"]
            assert step["attributed_layer_ids"] == [0, 1]
        return
    metadata_files = _outputs(root, mode)
    reports = [
        finalize_nsight(
            nsys=nsys,
            trace=root / "timeline.nsys-rep",
            metadata=metadata,
            output=metadata.with_suffix(".nsight.json"),
        )
        for metadata in metadata_files
    ]
    subprocess.run(
        [
            nsys,
            "stats",
            "--report=nvtx_gpu_proj_trace",
            "--format=csv",
            f"--output={root / 'projection'}",
            str(root / "timeline.nsys-rep"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    with (root / "projection_nvtx_gpu_proj_trace.csv").open() as source:
        projected = {int(row["RangeId"]): row for row in csv.DictReader(source)}
    with sqlite3.connect(f"file:{root / 'timeline.sqlite'}?mode=ro", uri=True) as db:
        events = {event[0]: event[1:] for event in db.execute("""
                SELECT n.rowid, n.eventType, n.globalTid, COALESCE(s.value, n.text),
                       n.int64Value
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
                WHERE n.int64Value IS NOT NULL
                """)}
    for report, metadata in zip(reports, metadata_files, strict=True):
        rows = report["device_analysis"]["scopes"]
        assert len(rows) == len(report["ops"]) + len(report["layers"])
        assert {op["implementation"] for op in report["ops"]} == {
            "torch_mm",
            "silu_and_mul",
        }
        # CUDA dense torch_mm records its BLAS compute_type contract for BF16/FP16/FP32.
        mm_scopes = {
            op["trace_label"]
            for op in report["ops"]
            if op["implementation"] == "torch_mm"
        }
        mm_rows = [row for row in rows if row["trace_label"] in mm_scopes]
        assert len(mm_rows) == len(mm_scopes)
        assert all(row["mfu"] is not None and row["mfu"] > 0 for row in mm_rows)
        assert any(
            row["estimated_mbu"] is not None and row["estimated_mbu"] > 0
            for row in rows
        )
        sidecar = json.loads(metadata.read_text())["device_analysis"]
        scopes = {item["trace_label"]: item for item in sidecar["scopes"]}
        for row in rows:
            range_id = row["nsight_range_id"]
            event_type, global_tid, label, payload = events[range_id]
            assert event_type == 59
            assert global_tid % (1 << 24) == sidecar["thread_id"]
            assert label == row["native_nvtx_label"]
            assert payload == scopes[row["trace_label"]]["nvtx_id"]
            native = projected[range_id]
            assert native["Name"] == f"TokenSpeed:{label}"
            assert row["gpu_duration_ns"] == int(native["Projected Duration (ns)"])
            assert int(native["TID"]) == sidecar["thread_id"]
            assert int(native["NumGPUOps"]) >= 1
            text = row["nvtx_label"]
            if row["kind"] != "op":
                prefix = "Model" if row["layer_id"] is None else f"L{row['layer_id']}"
                assert text.startswith(f"{prefix} | ")
            for metric in ("MFU=", "Est.MBU(HBM)=", "AI=", "roofline="):
                assert metric in text


if __name__ == "__main__":
    _workload(Path(sys.argv[1]), sys.argv[2])


@pytest.fixture
def cpu_gpu_allocations(monkeypatch):
    # Only GPU/pinned allocation unavailable on this CPU host is replaced.
    def on_cpu(factory):
        def allocate(*args, **kwargs):
            kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(torch, "empty", on_cpu(torch.empty))
    monkeypatch.setattr(torch, "zeros", on_cpu(torch.zeros))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def test_result_exact_sync_gate_and_late_identity_drop_reconciliation(
    tmp_path, cpu_gpu_allocations
):
    class ResultEvent:
        def __init__(self):
            self.waits = 0

        def synchronize(self):
            self.waits += 1

    collector = GraphReplayCollector(
        output=tmp_path / "ready.jsonl",
        metadata_slots=1,
        max_metadata_bytes=64,
        max_steps=1,
    )
    step = ProfileStep(
        owner=collector,
        run_id="late",
        rank=0,
        serving_step=20,
        request_ids=("rid",),
        pool_indices=(2,),
    )
    step.unavailable("prefill_graph_capture_not_observed")
    event = ResultEvent()
    step.bind_result_event(event)
    result = ModelExecutionResult(
        torch.tensor([1]), copy_event=event, profile_identity=step
    )
    result.sync()
    step.bind_forward_id(200)
    with pytest.raises(RuntimeError, match="exactly once"):
        result.sync()
    rows = [
        json.loads(row) for row in (tmp_path / "ready.jsonl").read_text().splitlines()
    ]
    state = collector.flush_ready()
    assert (
        event.waits == 1
        and state["dropped_metadata"] == 1
        and state["unresolved_result_metadata"] == 0
    )
    assert rows[0]["forward_id"] is None and rows[1]["forward_id"] == 200
    assert (
        rows[0]["request_ids"] == ["rid"]
        and rows[1]["event"] == "forward_identity_bound"
    )
    assert state["writer_error"] is None and state["persisted_payloads"] == 0
    collector.close()


def test_runtime_window_stop_manifest_and_config_snapshot(
    tmp_path, cpu_gpu_allocations
):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "profile",
            hardware,
            run_id="window",
            window=(1, 1, 16),
            policy="unavailable",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="fixture", rank=0, graph_enabled=True
    )
    assert (
        profile.begin_step(step=1, request_ids=("warmup",), pool_indices=(1,)) is None
    )
    profile.start_window()
    step = profile.begin_step(step=20, request_ids=("measured",), pool_indices=(2,))
    event = object()
    step.unavailable("prefill_graph_capture_not_observed")
    step.bind_forward_id(200)
    step.bind_result_event(event)
    step.device_results_ready(event)
    state = profile.stop_window()
    assert (
        state["observed_serving_steps"] == 1
        and state["selected_steps"] == 1
        and state["dropped_metadata"] == 1
    )
    assert state["writer_flushed"] and state["unresolved_result_metadata"] == 0
    assert json.loads((tmp_path / "profile/rank-0.window.json").read_text()) == state
    saved = json.loads((tmp_path / "profile/rank-0.config.json").read_text())
    assert hashlib.sha256(saved["contents"].encode()).hexdigest() == saved["sha256"]
    assert saved["config"]["hardware"] == str(hardware)
    assert (
        profile.begin_step(step=21, request_ids=("after",), pool_indices=(2,)) is None
    )
    profile._replays.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_eager_early_stop_window_restores_declared_stream(tmp_path, monkeypatch):
    from tokenspeed_kernel import profile_nvtx

    class FakeDomain:
        def push_range(self, *_args, **_kwargs):
            pass

        def pop_range(self):
            pass

    monkeypatch.setattr(profile_nvtx, "_nvtx_domain", lambda: FakeDomain())
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "eager-early-stop",
            hardware,
            run_id="eager-early-stop",
            window=(1, 3, 16),
            policy="unavailable",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="fixture", rank=0, graph_enabled=False
    )
    profile.start_window()
    step = profile.begin_step(step=1, request_ids=("req-1",), pool_indices=(0,))
    exec_stream = torch.cuda.Stream()
    with torch.cuda.stream(exec_stream):
        with profile.iteration(step=1, identity=step):
            model.layers[0](torch.ones(1, device="cuda"))
    # Calling stop_window() from the default stream must switch back to exec_stream.
    assert torch.cuda.current_stream() != exec_stream
    state = profile.stop_window()
    assert (tmp_path / "eager-early-stop/rank-0.metrics.json").is_file()
    assert (tmp_path / "eager-early-stop/rank-0.window.json").is_file()
    assert state["observed_serving_steps"] == 1
    profile._replays.close()


def test_graph_mode_prefill_unavailable_step_skips_eager_sidecar(
    tmp_path, monkeypatch, cpu_gpu_allocations
):
    from contextlib import nullcontext

    from tokenspeed.runtime.execution import utilization_profile as up_mod

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    monkeypatch.setattr(up_mod, "NvtxTimeline", lambda *a, **kw: nullcontext())
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "prefill-unavail",
            hardware,
            run_id="prefill-unavail",
            window=(1, 1, 16),
            policy="unavailable",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="fixture", rank=0, graph_enabled=True
    )
    profile.start_window()
    step = profile.begin_step(step=5, request_ids=("req-5",), pool_indices=(0,))
    with profile.iteration(step=5, identity=step):
        with profile.eager(
            batch_size=1,
            input_tokens=4,
            decode_query_width=None,
            query_sharded=False,
        ):
            step.unavailable("prefill_graph_capture_not_observed")
    assert step.eager_timeline is None
    event = object()
    step.bind_forward_id(55)
    step.bind_result_event(event)
    step.device_results_ready(event)
    state = profile.stop_window()
    assert state["persisted_eager"] == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "prefill-unavail/rank-0.replays.jsonl")
        .read_text()
        .splitlines()
    ]
    ready_rows = [row for row in rows if row.get("event") == "device_results_ready"]
    assert len(ready_rows) == 1
    assert ready_rows[0]["unavailable_reason"] == "prefill_graph_capture_not_observed"
    assert "eager_sidecar" not in ready_rows[0]
    profile._replays.close()


def test_capture_allocates_storage_inside_supplied_region_before_body(
    tmp_path, monkeypatch, cpu_gpu_allocations
):
    from contextlib import contextmanager

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "capture-region",
            hardware,
            run_id="capture-region",
            window=(1, 1, 16),
            policy="unavailable",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="fixture", rank=0, graph_enabled=True
    )
    events: list[str] = []

    class FakeNodes:
        node_types = {}

        def snapshot(self):
            return 0, set()

    profile._nodes = FakeNodes()
    monkeypatch.setattr(
        type(profile.hardware), "validate_cuda_device", lambda self, _dev: self
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    @contextmanager
    def storage_region():
        events.append("enter_region")
        try:
            yield
        finally:
            events.append("exit_region")

    with profile.capture(
        graph_key=("default", 1),
        batch_size=1,
        query_width=1,
        storage_region=storage_region,
    ):
        events.append("capture_body")
    # Region must wrap GraphCapture allocation and exit before entering the CUDA graph body.
    assert events == ["enter_region", "exit_region", "capture_body"]
    assert ("default", 1) in profile._captures
    profile.release_graphs()
    assert not profile._captures
    profile._replays.close()


def test_torch_backend_validation_rejects_graph_mode_and_unknown_backend(
    tmp_path, monkeypatch
):
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    with pytest.raises(ValueError, match="backend must be 'torch', 'nvtx', or 'cupti'"):
        UtilizationProfileConfig(
            **_profile_config(
                tmp_path / "bad-backend",
                hardware,
                run_id="bad",
                window=(1, 1, 16),
                policy="logical_io_once",
                backend="invalid",
            )
        )
    cfg_path = tmp_path / "torch-config.json"
    cfg_path.write_text(
        json.dumps(
            _profile_config(
                tmp_path / "torch-graph",
                hardware,
                run_id="torch-graph",
                window=(1, 1, 16),
                policy="logical_io_once",
                backend="torch",
            )
        )
    )
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    with pytest.raises(ValueError, match="require --enforce-eager"):
        _from_env(model, "fixture", "cuda", eager=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_torch_backend_annotates_profiler_trace_with_op_and_layer_mfu_mbu(
    tmp_path, monkeypatch
):
    import gzip

    from tokenspeed_kernel.numerics.torch.gemm import torch_mm

    class TwoLayerToy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w0 = torch.nn.Parameter(
                torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
            )
            self.w1 = torch.nn.Parameter(
                torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
            )

        def forward(self, x):
            y = torch_mm(x, self.w0, None, None, torch.bfloat16)
            return torch_mm(y, self.w1, None, None, torch.bfloat16)

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([TwoLayerToy()])

        def forward(self, x):
            return self.layers[0](x)

    model = ToyModel()
    hardware = _hardware(
        tmp_path,
        compute={"bf16_tensor": 1e15, "fp32_simt": 1e13},
        hbm=1e12,
    )
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "torch-run",
            hardware,
            run_id="torch-run",
            window=(1, 1, 64),
            policy="logical_io_once",
            backend="torch",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="toy", rank=0, graph_enabled=False
    )
    monkeypatch.setattr(
        type(profile.hardware), "validate_cuda_device", lambda self, _dev: self
    )
    x = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    profile.start_window()
    step = profile.begin_step(step=1, request_ids=("req-1",), pool_indices=(0,))
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        with profile.iteration(step=1, identity=step):
            model(x)
    profile.stop_window()

    raw_json = tmp_path / "raw.trace.json"
    prof.export_chrome_trace(str(raw_json))
    gz_trace = tmp_path / "served.trace.json.gz"
    with gzip.open(gz_trace, "wb") as sink:
        sink.write(raw_json.read_bytes())

    summary_path = profile.annotate_torch_trace_file(gz_trace)
    assert summary_path == tmp_path / "torch-run/rank-0.torch-utilization.json"
    assert summary_path.is_file()

    with gzip.open(gz_trace, "rt", encoding="utf-8") as source:
        annotated = json.load(source)
    ts_events = [e for e in annotated["traceEvents"] if e.get("cat") == "tokenspeed"]
    tracks = {e["tid"] for e in ts_events}
    assert {"Op", "Layer", "Model"} <= tracks
    for event in ts_events:
        assert "MFU=" in event["name"] and "Est.MBU(HBM)=" in event["name"]
        assert event["args"]["mfu"] is not None and event["args"]["mfu"] > 0
        assert event["args"]["estimated_mbu"] is not None
        assert event["args"]["gpu_duration_ns"] > 0
        assert event["args"]["useful_flops"] > 0
        assert event["args"]["estimated_hbm_bytes"] > 0
        assert event["args"]["arithmetic_intensity_flops_per_byte"] > 0
        assert event["args"]["roofline"]

    summary = json.loads(summary_path.read_text())
    assert summary["schema"] == "tokenspeed.torch_utilization/v1"
    assert len(summary["scopes"]) == len(annotated["tokenspeed"]["scopes"])
    profile._replays.close()


def test_profiler_rejects_torch_utilization_without_cpu_and_gpu_activities(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine.profiler import Profiler

    class FakeDevice:
        def utilization_backend(self):
            return "torch"

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"backend": "torch"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg))
    for device in (FakeDevice(), SimpleNamespace(utilization_backend=lambda: None)):
        profiler = Profiler(
            server_args=SimpleNamespace(enable_eplb=False),
            device=device,
            attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
            sync_size=1,
            sync_group=None,
            host_spans=None,
        )
        result = profiler.init_profile(
            output_dir=str(tmp_path / "out"),
            start_step=1,
            num_steps=1,
            activities=["CPU"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=False,
            profile_id="p1",
        )
        assert result is not None and result.success is False
        assert "CPU and GPU" in result.message
        assert profiler.profiler_start_forward_ct is None


def test_profiler_stop_profile_syncs_and_cleans_up_on_annotation_error(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine.profiler import Profiler

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"backend": "torch"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg))
    sync_calls = []

    class FakeTorchProfiler:
        def stop(self):
            pass

        def export_chrome_trace(self, path):
            Path(path).write_bytes(b"{}")

    class FakeDevice:
        def utilization_backend(self):
            return "torch"

        def stop_utilization_window(self):
            return {}

        def annotate_utilization_torch_trace(self, _path):
            raise FileExistsError("already exists")

    profiler = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=FakeDevice(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    profiler.torch_profiler = FakeTorchProfiler()
    profiler.profile_in_progress = True
    profiler.profiler_output_dir = str(tmp_path / "out")
    profiler.profiler_activities = ["CPU", "GPU"]
    profiler.profile_id = "p1"
    monkeypatch.setattr(
        profiler,
        "_profile_sync",
        lambda *, local_error=False: sync_calls.append(local_error) or local_error,
    )
    res = profiler.stop_profile()
    assert res is not None and res.success is False
    assert sync_calls == [True]
    assert profiler.torch_profiler is None
    assert profiler.profile_in_progress is False


def test_torch_session_enforces_max_metadata_bytes_budget():
    from tokenspeed_kernel.op_profile import ProfileSession

    session = ProfileSession(
        run_id="budget",
        model_id="m",
        rank=0,
        backend="torch",
        max_metadata_bytes=16,
    )
    with session.iteration(iter_id=0):
        target = {}
        session.snapshot_integer_values(torch.arange(8, dtype=torch.int32), target, "a")
        assert target["a"] == tuple(range(8))
        # Simulate a CUDA snapshot exceeding budget without requiring a GPU transfer.
        big = torch.arange(8, dtype=torch.int32)
        if torch.cuda.is_available():
            target2 = {}
            session.snapshot_integer_values(big.cuda(), target2, "b")
            assert target2["b"] is None
            assert session._unavailable_snapshots


def test_non_layer_submodules_are_not_labeled_as_model(tmp_path):
    class ToyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.norm = torch.nn.Identity()

        def forward(self, x):
            return self.norm(self.layers[0](x))

    class ToyRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ToyBackbone()

        def forward(self, x):
            return self.model(x)

    root = ToyRoot()
    hardware = _hardware(tmp_path, compute={"bf16_tensor": 1e12}, hbm=1e12)
    config = UtilizationProfileConfig(
        **{
            **_profile_config(
                tmp_path / "non-layer-scope",
                hardware,
                run_id="non-layer-scope",
                window=(1, 1, 32),
                policy="logical_io_once",
                backend="torch",
            ),
            "layers": "model.layers",
        }
    )
    profile = RuntimeUtilizationProfile(
        config, model=root, model_id="toy", rank=0, graph_enabled=False
    )
    root_modules = [(m, lid, name) for m, lid, name in profile.modules if lid is None]
    assert root_modules == [(root, None, "ToyRoot")]
    assert [name for _, lid, name in profile.modules if lid is not None] == [
        "model.layers.0"
    ]
    profile.close()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA",
)
def test_cupti_backend_profiles_multibatch_cuda_graph_and_eager_perfetto(tmp_path):
    # Run in a fresh process because earlier torch.profiler tests retain Kineto's
    # single process-wide CUPTI subscriber.
    hardware = _hardware(
        tmp_path, compute={"bf16_tensor": 989.5e12, "fp32_simt": 67e12}, hbm=4.8e12
    )
    out_dir = tmp_path / "cupti-e2e"
    cfg = _profile_config(
        out_dir,
        hardware,
        run_id="cupti-e2e",
        window=(1, 3, 256),
        policy="logical_io_once",
        backend="cupti",
    )
    cfg_path = tmp_path / "cupti-config.json"
    cfg_path.write_text(json.dumps(cfg))
    script = f"""
import gzip, json, torch
from pathlib import Path
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed.runtime.execution.utilization_profile import (
    RuntimeUtilizationProfile,
    UtilizationProfileConfig,
)

class ToyLayer(torch.nn.Module):
    def __init__(self, width=512):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(width, width, device="cuda", dtype=torch.bfloat16) * 0.02
        )
    def forward(self, x):
        return mm(x, self.weight, out_dtype=torch.bfloat16)

class ToyModel(torch.nn.Module):
    def __init__(self, n_layers=2, width=512):
        super().__init__()
        self.layers = torch.nn.ModuleList([ToyLayer(width) for _ in range(n_layers)])
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

model = ToyModel().eval()
x_decode = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
x_prefill = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)

s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(x_decode)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()

config = UtilizationProfileConfig(**json.loads(Path({str(cfg_path)!r}).read_text()))
profile = RuntimeUtilizationProfile(
    config, model=model, model_id="toy-cupti", rank=0, graph_enabled=True
)
try:
    graph = torch.cuda.CUDAGraph()
    with profile.capture(graph_key=("default", 16), batch_size=16, query_width=1):
        with torch.cuda.graph(graph):
            _ = model(x_decode)
    assert ("default", 16) in profile._captures
    graph.replay()
    torch.cuda.synchronize()

    profile.start_window()
    step1 = profile.begin_step(step=1, request_ids=("prefill-0",), pool_indices=(0,))
    with profile.iteration(step=1, identity=step1):
        with profile.eager(
            batch_size=1, input_tokens=64, decode_query_width=None, query_sharded=False
        ):
            _ = model(x_prefill)

    for s_idx in (2, 3):
        step = profile.begin_step(
            step=s_idx,
            request_ids=tuple(f"r{{i}}" for i in range(16)),
            pool_indices=tuple(range(16)),
        )
        with profile.iteration(step=s_idx, identity=step):
            with profile.replay(
                graph_key=("default", 16),
                batch_size=16,
                padded_batch_size=16,
                query_width=1,
                query_shard=None,
            ):
                graph.replay()

    window_report = profile.stop_window()
    trace_path = Path(window_report["cupti_trace_path"])
    assert trace_path.is_file()
    summary = json.loads((Path({str(out_dir)!r}) / "rank-0.cupti-utilization.json").read_text())
    assert summary["replays"] == 2
    assert summary["gpu_events"] >= 6
    modes = {{r["execution_mode"] for r in summary["scopes"]}}
    assert modes == {{"eager", "cuda_graph_replay"}}
    for row in summary["scopes"]:
        assert row["gpu_duration_ns"] > 0
        assert row["mfu_total"] is not None and row["mfu_total"] > 0
        assert row["estimated_mbu"] is not None and row["estimated_mbu"] > 0
    with gzip.open(trace_path, "rt") as f:
        trace = json.load(f)
    ts_evs = [e for e in trace["traceEvents"] if e.get("cat") == "tokenspeed"]
    assert len(ts_evs) == len(summary["scopes"])
finally:
    profile.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
