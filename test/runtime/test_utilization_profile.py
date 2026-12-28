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

"""Runtime utilization profiling integration tests for Torch and CUPTI backends."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Executed as a script by run_ci_suite: the test dir must be importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.profile_utilization import (  # noqa: E402
    GraphReplayCollector,
    ProfileStep,
)

register_cuda_ci(est_time=60, suite="runtime-1gpu")

from tokenspeed.runtime.execution.types import ModelExecutionResult  # noqa: E402
from tokenspeed.runtime.execution.utilization_profile import (  # noqa: E402
    RuntimeUtilizationProfile,
    UtilizationProfileConfig,
)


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


def _profile_config(output, hardware, *, run_id, window, policy, backend="torch"):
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


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA timeline")
def test_reject_non_cuda_execution(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", "unused.json")
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        _from_env(torch.nn.Module(), "qwen", "cpu", eager=True)


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA timeline")
def test_standalone_from_env_without_process_group(tmp_path, monkeypatch):
    if torch.distributed.is_initialized():
        pytest.skip("Requires a standalone process without an initialized group")
    hardware = _hardware(tmp_path, compute={}, hbm=None)
    config = _profile_config(
        tmp_path,
        hardware,
        run_id="standalone",
        window=(1, 1, 16),
        policy="unavailable",
        backend="torch",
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


@pytest.fixture
def cpu_gpu_allocations(monkeypatch):
    # Only GPU/pinned allocation unavailable on CPU hosts is replaced.
    def on_cpu(factory):
        def allocate(*args, **kwargs):
            kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(torch, "empty", on_cpu(torch.empty))
    monkeypatch.setattr(torch, "zeros", on_cpu(torch.zeros))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def test_result_exact_sync_gate(cpu_gpu_allocations):
    class ResultEvent:
        def __init__(self):
            self.waits = 0

        def synchronize(self):
            self.waits += 1

    collector = GraphReplayCollector()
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
    with pytest.raises(RuntimeError, match="exactly once"):
        result.sync()
    state = collector.flush_ready()
    assert (
        event.waits == 1
        and state["dropped_metadata"] == 1
        and state["unresolved_result_metadata"] == 0
    )
    assert collector.records[0]["request_ids"] == ("rid",)
    assert state["writer_error"] is None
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
            backend="torch",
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
    step.bind_result_event(event)
    step.device_results_ready(event)
    state = profile.stop_window()
    assert (
        state["observed_serving_steps"] == 1
        and state["selected_steps"] == 1
        and state["dropped_metadata"] == 1
    )
    assert state["writer_flushed"] and state["unresolved_result_metadata"] == 0
    assert any(
        rec.get("event") == "device_results_ready"
        and rec.get("request_ids") == ["measured"]
        and rec.get("unavailable_reason") == "prefill_graph_capture_not_observed"
        for rec in state["records"]
    )
    assert profile._collector().records == []
    assert json.loads((tmp_path / "profile/rank-0.window.json").read_text()) == state
    saved = json.loads((tmp_path / "profile/rank-0.config.json").read_text())
    assert hashlib.sha256(saved["contents"].encode()).hexdigest() == saved["sha256"]
    assert saved["config"]["hardware"] == str(hardware)
    assert (
        profile.begin_step(step=21, request_ids=("after",), pool_indices=(2,)) is None
    )
    profile.close()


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
            backend="torch",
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
    profile.close()


def test_torch_backend_validation_rejects_graph_mode_and_unknown_backend(
    tmp_path, monkeypatch
):
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    for bad in ("invalid", "nvtx"):
        with pytest.raises(ValueError, match="backend must be"):
            UtilizationProfileConfig(
                **_profile_config(
                    tmp_path / f"bad-{bad}",
                    hardware,
                    run_id=f"bad-{bad}",
                    window=(1, 1, 16),
                    policy="logical_io_once",
                    backend=bad,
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
    monkeypatch.setattr(torch.version, "hip", None)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    with pytest.raises(ValueError, match="require --enforce-eager"):
        _from_env(model, "fixture", "cuda", eager=False)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA",
)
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
        if event["args"]["kind"] == "layer":
            assert event["args"]["model_name"] == "ToyModel"

    summary = json.loads(summary_path.read_text())
    assert summary["schema"] == "tokenspeed.torch_utilization/v1"
    assert len(summary["scopes"]) == len(annotated["tokenspeed"]["scopes"])
    profile.close()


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
        big = torch.arange(8, dtype=torch.int32)
        if torch.cuda.is_available():
            target2 = {}
            session.snapshot_integer_values(big.cuda(), target2, "b")
            assert target2["b"] is None
            assert session._unavailable_snapshots


def test_non_layer_submodules_and_draft_model_name_disambiguation(tmp_path):
    class ToyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Identity(), torch.nn.Identity()]
            )
            self.norm = torch.nn.Identity()

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.norm(x)

    class TargetRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ToyBackbone()

        def forward(self, x):
            return self.model(x)

    class DraftRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Identity(), torch.nn.Identity()]
            )

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    root = TargetRoot()
    draft = DraftRoot()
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
    assert root_modules == [(root, None, "TargetRoot")]
    assert [name for _, lid, name in profile.modules if lid is not None] == [
        "model.layers.0",
        "model.layers.1",
    ]

    profile.attach_draft_model(draft)
    with_names = profile._modules_with_model_names()
    target_layers = [
        (lid, mname)
        for _, lid, name, mname in with_names
        if name.startswith("model.layers.")
    ]
    draft_layers = [
        (lid, mname)
        for _, lid, name, mname in with_names
        if name.startswith("draft.layers.")
    ]
    assert target_layers == [(0, "TargetRoot"), (1, "TargetRoot")]
    assert draft_layers == [(0, "DraftRoot"), (1, "DraftRoot")]
    # Target layer 0..1 and Draft layer 0..1 share layer_id but never collide on (model_name, layer_id).
    assert set(target_layers).isdisjoint(draft_layers)
    profile.close()


def test_non_profiler_mode_fast_path_skips_preparers():
    from tokenspeed_kernel.op_profile import (
        OpProfile,
        observer_scope,
        profile_function,
        profile_session_active,
    )

    called = 0

    def preparer(_args):
        nonlocal called
        called += 1

    @profile_function(
        "gemm", "noop", profile=OpProfile("none", metadata_preparer=preparer)
    )
    def fast_op(x):
        return x + 1

    assert not profile_session_active()
    with observer_scope():
        out = fast_op(41)
    assert out == 42
    assert called == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA",
)
def test_moe_summarize_local_routes_triton_single_kernel_and_graph_safe():
    from tokenspeed.runtime.layers.moe.expert import _summarize_local_routes_tensor

    torch.manual_seed(0)
    topk_ids = torch.randint(0, 128, (2048, 8), dtype=torch.int32, device="cuda")
    first_local, num_local = 32, 32

    # Reference count on CPU.
    flat = topk_ids.cpu().view(-1)
    local = flat[(flat >= first_local) & (flat < first_local + num_local)]
    expected = [int(local.numel()), int(local.unique().numel())]

    # Warmup compile, then verify exact output + CUDA Graph capture safety.
    out = _summarize_local_routes_tensor(topk_ids, first_local, num_local)
    assert out.tolist() == expected

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            g_out = _summarize_local_routes_tensor(topk_ids, first_local, num_local)
        g.replay()
    torch.cuda.synchronize()
    assert g_out.tolist() == expected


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
from tokenspeed_kernel.op_profile import (
    OpProfile,
    observer_scope,
    prepare_torch_dense_gemm_metadata,
    profile_function,
    record_integer_selection,
)
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed.runtime.execution.utilization_profile import (
    RuntimeUtilizationProfile,
    UtilizationProfileConfig,
)

def _prep_sel(args):
    prepare_torch_dense_gemm_metadata(args)
    x = args["x"]
    def _prod():
        with observer_scope():
            return (x.sum(dim=-1) > 0).sum(dtype=torch.int64).view(1)
    record_integer_selection("toy_sel", _prod)

@profile_function(
    "gemm",
    "mm_with_sel",
    profile=OpProfile("torch_mm.v1", metadata_preparer=_prep_sel),
)
def mm_with_sel(A, B, *, x):
    return mm(A, B, out_dtype=torch.bfloat16)

class ToyLayer(torch.nn.Module):
    def __init__(self, width=512):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(width, width, device="cuda", dtype=torch.bfloat16) * 0.02
        )
    def forward(self, x):
        return mm_with_sel(x, self.weight, x=x)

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
    cap_report = profile._captures[("default", 16)].report
    assert cap_report is not None and len(cap_report["observer_graph_node_ids"]) > 0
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
    # Observer kernels/copies must be classified as observer_overhead and excluded from uncovered kernels.
    assert summary["observer_overhead_count"] > 0
    assert summary["uncovered_kernel_count"] == 0
    modes = {{r["execution_mode"] for r in summary["scopes"]}}
    assert modes == {{"eager", "cuda_graph_replay"}}
    for row in summary["scopes"]:
        assert row["gpu_duration_ns"] > 0
        if row["kind"] == "layer":
            assert row["model_name"] == "ToyModel"
        assert row["mfu_total"] is not None and row["mfu_total"] > 0
        assert row["estimated_mbu"] is not None and row["estimated_mbu"] > 0
    with gzip.open(trace_path, "rt") as f:
        trace = json.load(f)
    ts_evs = [e for e in trace["traceEvents"] if e.get("cat") == "tokenspeed"]
    obs_evs = [e for e in trace["traceEvents"] if e.get("cat") == "observer_overhead"]
    assert len(ts_evs) == len(summary["scopes"])
    assert len(obs_evs) == summary["observer_overhead_count"]
    assert all(e["args"].get("observer_overhead") is True for e in obs_evs)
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


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("cupti", "cupti"), ("torch", "torch"), ("unknown", None)],
)
def test_configured_utilization_backend_json_fallback(
    tmp_path, monkeypatch, backend, expected
):
    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "timeline-config.json"
    cfg_path.write_text(json.dumps({"backend": backend}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    prof = object.__new__(Profiler)
    prof._device = None
    assert prof._configured_utilization_backend() == expected


def test_stop_profile_catches_cupti_stop_window_error_and_cleans_up(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "timeline-config.json"
    cfg_path.write_text(json.dumps({"backend": "cupti"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))

    sync_calls: list[bool] = []

    class _FailingDevice:
        def utilization_backend(self):
            return "cupti"

        def stop_utilization_window(self):
            raise OSError("disk full during CUPTI export")

    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_FailingDevice(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    prof.profiler_output_dir = str(tmp_path)
    prof.profiler_activities = ["CPU", "GPU"]
    prof.profile_id = "p0"
    prof.profile_in_progress = True
    prof.profiler_start_forward_ct = 1
    monkeypatch.setattr(
        prof,
        "_profile_sync",
        lambda *, local_error=False: (sync_calls.append(local_error), local_error)[1],
    )
    out = prof.stop_profile()
    assert out is not None
    assert out.success is False
    assert "disk full during CUPTI export" in out.message
    assert prof.profile_in_progress is False
    assert prof.profiler_start_forward_ct is None
    assert sync_calls == [True]


@pytest.mark.parametrize(
    ("batch_size", "padded_batch_size", "query_shard", "expect_invalidated"),
    [
        (1, 8, None, True),
        (8, 8, object(), True),
        (8, 8, None, False),
    ],
)
def test_runtime_replay_padded_and_query_sharded_bucket_invalidates_costs(
    tmp_path,
    monkeypatch,
    batch_size,
    padded_batch_size,
    query_shard,
    expect_invalidated,
):
    from dataclasses import asdict
    from types import SimpleNamespace

    from tokenspeed_kernel import profile_cupti
    from tokenspeed_kernel.op_profile import OpRecord, TensorDescription

    class _FakeExt:
        def __init__(self):
            self._ts = 1_000_000

        def start_activity(self):
            pass

        def get_timestamp(self):
            self._ts += 1000
            return self._ts

        def push_external_id(self, _eid):
            pass

        def pop_external_id(self):
            return 0

        def stop_and_flush(self):
            return {
                "kernels": [
                    (
                        "gemm_k",
                        0,
                        7,
                        10_000,
                        20_000,
                        101,
                        1,
                        77,
                        1,
                        1,
                        1,
                        128,
                        1,
                        1,
                        32,
                        0,
                        0,
                    )
                ],
                "memcpys": [],
                "memsets": [],
                "external_corrs": {101: 1},
                "clone_map": {},
                "dropped_records": 0,
                "parse_errors": 0,
            }

    monkeypatch.setattr(
        profile_cupti,
        "load_cupti_extension",
        lambda: (_FakeExt(), "fake_cupti.so", "fake_cudart.so"),
    )
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    hardware = _hardware(tmp_path, compute={"bf16_tensor": 1e15}, hbm=1e12)
    config = UtilizationProfileConfig(
        **_profile_config(
            tmp_path / "cupti-pad",
            hardware,
            run_id="pad-run",
            window=(1, 1, 16),
            policy="logical_io_once",
            backend="cupti",
        )
    )
    profile = RuntimeUtilizationProfile(
        config, model=model, model_id="fixture", rank=0, graph_enabled=True
    )
    op_rec = OpRecord(
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=0,
        op_name="gemm.mm",
        implementation="torch_mm",
        cost_rule="torch_mm.v1",
        trace_label="op0",
        cpu_start_ns=0,
        cpu_duration_ns=100,
        error=None,
        inputs={
            "A": TensorDescription((8, 16), "torch.bfloat16", (16, 1), "cuda:0", 256),
            "B": TensorDescription((16, 16), "torch.bfloat16", (16, 1), "cuda:0", 512),
        },
        outputs={
            "return": TensorDescription(
                (8, 16), "torch.bfloat16", (16, 1), "cuda:0", 256
            )
        },
        scalar_args={"compute_type": "bf16_tensor"},
        tensor_values={},
        autocast_enabled=False,
    )
    cap_report = {
        "run_id": "pad-run:r0:c1",
        "model_id": "fixture",
        "rank": 0,
        "ops": [asdict(op_rec)],
        "layers": [],
        "graph_scopes": [
            {
                "scope_id": 0,
                "parent_scope_id": None,
                "trace_label": "op0",
                "display_name": "op0",
                "graph_id": 1,
                "graph_node_ids": [77],
            }
        ],
        "graph_node_types": [
            {
                "graph_node_id": 77,
                "graph_id": 1,
                "cuda_graph_node_type": 0,
                "unavailable_reason": None,
            }
        ],
        "observer_graph_node_ids": [],
        "integer_snapshots": [],
        "static_metadata": {"logical_batch": padded_batch_size},
    }
    graph_key = ("default", padded_batch_size)
    profile._captures[graph_key] = SimpleNamespace(
        capture_id="pad-run:r0:c1",
        used=0,
        storage=torch.empty(0, dtype=torch.uint8),
        report=cap_report,
    )
    profile.start_window()
    step = profile.begin_step(step=1, request_ids=("r0",), pool_indices=(0,))
    with profile.iteration(step=1, identity=step):
        with profile.replay(
            graph_key=graph_key,
            batch_size=batch_size,
            padded_batch_size=padded_batch_size,
            query_width=1,
            query_shard=query_shard,
        ):
            pass
    profile.stop_window()
    summary = profile._cupti_summary
    assert summary is not None and len(summary["scopes"]) == 1
    row = summary["scopes"][0]
    if expect_invalidated:
        assert row["useful_flops"] is None
        assert row["mfu_total"] is None
        assert "padded or query-sharded" in (row["mfu_missing_reason"] or "")
    else:
        assert row["useful_flops"] == 2 * 8 * 16 * 16
        assert row["mfu_total"] is not None
    profile.close()


@pytest.mark.parametrize("mutation", ["deleted", "mutated_to_cupti"])
def test_profiler_stop_profile_uses_cached_backend_when_config_deleted_or_mutated(
    tmp_path, monkeypatch, mutation
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine import profiler as profiler_mod
    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "timeline-config.json"
    cfg_path.write_text(json.dumps({"backend": "torch", "ranks": [0]}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    monkeypatch.setattr(profiler_mod, "_all_thread_profile_config", lambda: None)

    class _FakeTorchProfiler:
        def __init__(self, **_kwargs):
            self.started = False
            self.stopped = False
            self.exported: list[str] = []

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def export_chrome_trace(self, path):
            self.exported.append(path)
            Path(path).write_bytes(b"{}")

    monkeypatch.setattr(torch.profiler, "profile", _FakeTorchProfiler)

    class _Rank0Device:
        def __init__(self):
            self.started = 0
            self.stopped = 0
            self.annotated: list[str] = []

        def utilization_backend(self):
            return "torch"

        def start_utilization_window(self):
            self.started += 1

        def stop_utilization_window(self):
            self.stopped += 1
            return {}

        def annotate_utilization_torch_trace(self, trace_path):
            self.annotated.append(trace_path)
            return str(tmp_path / "rank-0.torch-utilization.json")

    class _ExcludedPeerDevice:
        def __init__(self):
            self.started = 0
            self.stopped = 0
            self.annotated: list[str] = []

        def utilization_backend(self):
            return None

        def start_utilization_window(self):
            self.started += 1

        def stop_utilization_window(self):
            self.stopped += 1

        def annotate_utilization_torch_trace(self, trace_path):
            self.annotated.append(trace_path)
            return None

    dev0 = _Rank0Device()
    dev1 = _ExcludedPeerDevice()
    prof0 = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=dev0,
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    prof1 = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=dev1,
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=1, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    syncs0: list[bool] = []
    syncs1: list[bool] = []
    monkeypatch.setattr(
        prof0,
        "_profile_sync",
        lambda *, local_error=False: (syncs0.append(local_error), local_error)[1],
    )
    monkeypatch.setattr(
        prof1,
        "_profile_sync",
        lambda *, local_error=False: (syncs1.append(local_error), local_error)[1],
    )

    for prof in (prof0, prof1):
        init_out = prof.init_profile(
            output_dir=str(tmp_path / "traces"),
            start_step=None,
            num_steps=None,
            activities=["CPU", "GPU"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=False,
            profile_id="p-cached",
        )
        assert init_out.success is True
        start_out = prof.start_profile()
        assert start_out is not None and start_out.success is True
        assert prof._active_utilization_backend == "torch"
        assert prof._active_utilization_window is True

    assert syncs0 == [False]
    assert syncs1 == [False]
    syncs0.clear()
    syncs1.clear()

    if mutation == "deleted":
        cfg_path.unlink()
    else:
        cfg_path.write_text(json.dumps({"backend": "cupti", "ranks": [0]}))

    stop0 = prof0.stop_profile()
    stop1 = prof1.stop_profile()
    assert stop0 is not None and stop0.success is True
    assert stop1 is not None and stop1.success is True
    # Both ranks must execute the exact same single _profile_sync collective.
    assert syncs0 == [False]
    assert syncs1 == [False]
    assert dev0.started == 1 and dev0.stopped == 1 and len(dev0.annotated) == 1
    assert dev1.started == 1 and dev1.stopped == 1 and len(dev1.annotated) == 1
    assert prof0._active_utilization_backend is None
    assert prof1._active_utilization_backend is None
    assert prof0._active_utilization_window is False
    assert prof1._active_utilization_window is False


def test_profiler_stop_profile_clears_cached_backend_in_finally_on_exception(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine import profiler as profiler_mod
    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "timeline-config.json"
    cfg_path.write_text(json.dumps({"backend": "torch", "ranks": [0]}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    monkeypatch.setattr(profiler_mod, "_all_thread_profile_config", lambda: None)

    class _ExplodingTorchProfiler:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def export_chrome_trace(self, _path):
            raise RuntimeError("export boom")

    monkeypatch.setattr(torch.profiler, "profile", _ExplodingTorchProfiler)
    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=None,
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=1, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    syncs: list[bool] = []
    monkeypatch.setattr(
        prof,
        "_profile_sync",
        lambda *, local_error=False: (syncs.append(local_error), local_error)[1],
    )
    assert prof.init_profile(
        output_dir=str(tmp_path / "traces"),
        start_step=None,
        num_steps=None,
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=False,
        profile_by_stage=False,
        profile_id="p-err",
    ).success
    assert prof.start_profile().success
    cfg_path.unlink()
    syncs.clear()
    with pytest.raises(RuntimeError, match="export boom"):
        prof.stop_profile()
    assert syncs == [False]
    assert prof.profile_in_progress is False
    assert prof.torch_profiler is None
    assert prof._active_utilization_backend is None
    assert prof._active_utilization_window is False


def test_profiler_proton_failure_aborts_utilization_window(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine import profiler as profiler_mod
    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "cupti.json"
    cfg_path.write_text(json.dumps({"backend": "cupti", "ranks": [0]}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    monkeypatch.setattr(profiler_mod, "proton_available", lambda: True)
    monkeypatch.setattr(
        profiler_mod, "profile_config_from_env", lambda *, output: output
    )
    monkeypatch.setattr(
        profiler_mod,
        "start_profiling",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("proton boom")),
    )

    events: list[str] = []

    class _FakeDevice:
        def utilization_backend(self):
            return "cupti"

        def start_utilization_window(self):
            events.append("start")

        def abort_utilization_window(self):
            events.append("abort")

    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_FakeDevice(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    assert prof.init_profile(
        output_dir=str(tmp_path / "out"),
        start_step=None,
        num_steps=None,
        activities=["PROTON"],
        with_stack=False,
        record_shapes=False,
        profile_by_stage=False,
        profile_id="p-proton",
    ).success
    res = prof.start_profile()
    assert res is not None and res.success is False
    assert events == ["start", "abort"]
    assert prof._timeline_window_started is False


def test_start_window_error_does_not_leak_cupti_and_repeatable_torch_annotate(
    tmp_path, monkeypatch
):
    from tokenspeed_kernel import profile_cupti

    from tokenspeed.runtime.execution.utilization_profile import (
        RuntimeUtilizationProfile,
        UtilizationProfileConfig,
    )

    hw_path = tmp_path / "hw.json"
    hw_path.write_text(
        json.dumps(
            {
                "name": "Test GPU",
                "compute_flops_per_second": {"bf16_tensor": 1e14},
                "hbm_bytes_per_second": 1e12,
                "source": "fixture",
            }
        )
    )

    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

        def forward(self, x):
            return self.layers[0](x)

    start_calls = 0

    class _FakeCupti:
        def __init__(self, **_kw):
            self.active = False

        def on_capture_begin(self):
            pass

        def on_capture_complete(self):
            pass

        def start(self):
            nonlocal start_calls
            start_calls += 1
            self.active = True

        def abort(self):
            self.active = False

        def wait_export(self):
            return None

        def stop_and_export(self, **_kw):
            self.active = False
            return {"scopes": []}

        def replay_scope(self, **_kw):
            from contextlib import nullcontext

            return nullcontext()

        def make_eager_observer(self, **_kw):
            return object()

        def register_pending_eager(self, _session, _observer):
            pass

    monkeypatch.setattr(profile_cupti, "CuptiTimelineSession", _FakeCupti)
    cupti_out = tmp_path / "cupti_out"
    cupti_out.mkdir()
    cfg = UtilizationProfileConfig(
        run_id="r-norepeat",
        output_dir=str(cupti_out),
        hardware=str(hw_path),
        layers="layers",
        start_step=1,
        num_steps=2,
        max_scopes=64,
        hbm_policy="logical_io_once",
        backend="cupti",
        allow_repeatable_windows=False,
    )
    prof = RuntimeUtilizationProfile(cfg, model=_Toy(), model_id="toy", rank=0)
    prof.start_window()
    assert start_calls == 1 and prof._cupti.active is True
    prof.stop_window()
    assert prof._cupti.active is False
    # Second window on allow_repeatable_windows=False must fail BEFORE starting CUPTI.
    with pytest.raises(ValueError, match="one window"):
        prof.start_window()
    assert start_calls == 1 and prof._cupti.active is False

    # Repeatable Torch windows must annotate into distinct suffixed files without FileExistsError.
    from tokenspeed.runtime.execution import utilization_profile as util_mod

    monkeypatch.setattr(
        util_mod,
        "annotate_torch_trace",
        lambda _rep, payload, _hw: {**payload, "tokenspeed": {"scopes": []}},
    )
    torch_out = tmp_path / "torch_out"
    torch_out.mkdir()
    torch_cfg = UtilizationProfileConfig(
        run_id="r-torch",
        output_dir=str(torch_out),
        hardware=str(hw_path),
        layers="layers",
        start_step=1,
        num_steps=2,
        max_scopes=64,
        hbm_policy="logical_io_once",
        backend="torch",
        allow_repeatable_windows=True,
    )
    tprof = RuntimeUtilizationProfile(torch_cfg, model=_Toy(), model_id="toy", rank=0)
    for idx, suffix in enumerate((None, "w2")):
        tprof.start_window()
        tprof._torch_report = {
            "run_id": "r-torch",
            "model_id": "toy",
            "rank": 0,
            "ops": [],
            "layers": [],
            "analysis": {"ops": [], "layers": []},
        }
        tprof.stop_window(suffix=suffix)
        trace_file = torch_out / f"trace-{idx}.json"
        trace_file.write_text(json.dumps({"traceEvents": []}))
        summary = tprof.annotate_torch_trace_file(trace_file)
        assert summary is not None and summary.is_file()
    assert (torch_out / "rank-0.torch-utilization.json").is_file()
    assert (torch_out / "rank-0.w2.torch-utilization.json").is_file()


def test_profiler_skips_torch_profiler_for_custom_non_torch_backend(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed_kernel.timeline_backend import (
        register_timeline_backend,
        unregister_timeline_backend,
    )

    from tokenspeed.runtime.engine.profiler import Profiler

    register_timeline_backend(
        "custom_npu_test",
        supported_devices=("npu",),
        supports_graph=True,
        replace=True,
    )
    try:
        cfg_path = tmp_path / "custom.json"
        cfg_path.write_text(json.dumps({"backend": "custom_npu_test"}))
        monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))

        def _forbid_torch_profiler(*_a, **_kw):
            raise AssertionError("torch.profiler must not start for non-torch backends")

        monkeypatch.setattr(torch.profiler, "profile", _forbid_torch_profiler)

        class _FakeDevice:
            def utilization_backend(self):
                return "custom_npu_test"

            def start_utilization_window(self):
                pass

            def abort_utilization_window(self):
                pass

        prof = Profiler(
            server_args=SimpleNamespace(enable_eplb=False),
            device=_FakeDevice(),
            attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
            sync_size=1,
            sync_group=None,
            host_spans=None,
        )
        assert prof.init_profile(
            output_dir=str(tmp_path / "out"),
            start_step=None,
            num_steps=None,
            activities=["CPU", "GPU"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=False,
            profile_id="p-custom",
        ).success
        res = prof.start_profile()
        assert res is not None and res.success is True
        assert prof.torch_profiler is None
    finally:
        unregister_timeline_backend("custom_npu_test")


def test_nccl_all_to_all_single_ws1_and_uneven_split_route(monkeypatch):
    from tokenspeed.runtime.distributed.comm_backend import nccl as nccl_mod
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend

    route_calls: list[dict] = []
    monkeypatch.setattr(
        nccl_mod,
        "record_communication_route",
        lambda **kw: route_calls.append(kw),
    )

    backend = NcclBackend(group_name="ep")
    # 1. Single-rank copy must NOT call record_communication_route.
    meta_ws1: dict = {}
    monkeypatch.setattr(nccl_mod, "current_op_metadata", lambda: meta_ws1)
    monkeypatch.setattr(
        backend,
        "_get_or_create_resources",
        lambda g: {"pynccl_comm": None, "device_group": None, "world_size": len(g)},
    )
    inp = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    out = torch.zeros_like(inp)
    backend.all_to_all_single.__wrapped__(backend, out, inp, (0,))
    assert torch.equal(out, inp)
    assert route_calls == []
    assert meta_ws1 == {"ranks": (0,), "group_name": "ep"}

    # 2. Uneven split must mark comm_split_symmetric=False and protocol=None.
    meta_uneven: dict = {}
    monkeypatch.setattr(nccl_mod, "current_op_metadata", lambda: meta_uneven)
    monkeypatch.setattr(
        torch.distributed,
        "all_to_all_single",
        lambda *_a, **_kw: None,
    )
    out_uneven = torch.zeros((6, 2), dtype=torch.float32)
    backend.all_to_all_single.__wrapped__(
        backend,
        out_uneven,
        inp,
        (0, 1),
        output_split_sizes=[4, 2],
        input_split_sizes=[3, 1],
    )
    assert meta_uneven["comm_split_symmetric"] is False
    assert meta_uneven["input_split_sizes"] == (3, 1)
    assert meta_uneven["output_split_sizes"] == (4, 2)
    assert len(route_calls) == 1 and route_calls[0]["protocol"] is None


def test_repeatable_torch_step_limit_suffix_and_reset_collector_counters(tmp_path):
    hw_path = tmp_path / "hw.json"
    hw_path.write_text(
        json.dumps(
            {
                "name": "Test GPU",
                "compute_flops_per_second": {"bf16_tensor": 1e14},
                "hbm_bytes_per_second": 1e12,
                "source": "fixture",
            }
        )
    )

    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

        def forward(self, x):
            return self.layers[0](x)

    out_dir = tmp_path / "repeat_out"
    out_dir.mkdir()
    cfg = UtilizationProfileConfig(
        run_id="r-limit",
        output_dir=str(out_dir),
        hardware=str(hw_path),
        layers="layers",
        start_step=1,
        num_steps=2,
        max_scopes=64,
        hbm_policy="logical_io_once",
        backend="torch",
        allow_repeatable_windows=True,
    )
    model = _Toy()
    prof = RuntimeUtilizationProfile(
        cfg, model=model, model_id="toy", rank=0, graph_enabled=False
    )
    x = torch.zeros((2, 4))
    stale_step = None
    reports = []
    for win_idx in range(2):
        prof.start_window()
        for step_idx in range(1, 3):
            step = prof.begin_step(
                step=win_idx * 10 + step_idx,
                request_ids=(f"req-{win_idx}-{step_idx}",),
                pool_indices=(0,),
            )
            assert step is not None
            with prof.iteration(step=win_idx * 10 + step_idx, identity=step):
                _ = model(x)
            ev = object()
            step.bind_result_event(ev)
            if win_idx == 0 and step_idx == 2:
                # Hold one completion until after window 2 starts to verify epoch fencing.
                stale_step = (step, ev)
            else:
                step.device_results_ready(ev)
        if win_idx == 1 and stale_step is not None:
            stale_step[0].device_results_ready(stale_step[1])
        reports.append(prof.stop_window())

    assert (out_dir / "rank-0.metrics.json").is_file()
    assert (out_dir / "rank-0.w2.metrics.json").is_file()
    # Window 2 counters must be reset (2 selected, 2 ready) and unaffected by window 1's late event.
    assert reports[1]["selected_steps"] == 2
    assert reports[1]["device_results_ready"] == 2
    assert reports[1]["dropped_metadata"] == 0


@pytest.mark.parametrize(
    ("packed_cap", "live_q", "expect_invalidated"),
    [
        (12, 9, True),
        (12, None, True),
        (12, 12, False),
    ],
)
def test_packed_adaptive_verify_replay_invalidates_costs_when_padded_or_unknown(
    tmp_path, monkeypatch, packed_cap, live_q, expect_invalidated
):
    from dataclasses import asdict
    from types import SimpleNamespace

    from tokenspeed_kernel import profile_cupti
    from tokenspeed_kernel.op_profile import OpRecord, TensorDescription

    class _FakeExt:
        def __init__(self):
            self._ts = 1_000_000

        def start_activity(self):
            pass

        def get_timestamp(self):
            self._ts += 1000
            return self._ts

        def push_external_id(self, _eid):
            pass

        def pop_external_id(self):
            return 0

        def stop_and_flush(self):
            return {
                "kernels": [
                    (
                        "gemm_k",
                        0,
                        7,
                        10_000,
                        20_000,
                        101,
                        1,
                        77,
                        1,
                        1,
                        1,
                        128,
                        1,
                        1,
                        32,
                        0,
                        0,
                    )
                ],
                "memcpys": [],
                "memsets": [],
                "external_corrs": {101: 1},
                "clone_map": {77: 77},
                "dropped_records": 0,
                "parse_errors": 0,
            }

    monkeypatch.setattr(
        profile_cupti,
        "load_cupti_extension",
        lambda: (_FakeExt(), "cupti.so", "cudart.so"),
    )
    hw_path = tmp_path / "hw.json"
    hw_path.write_text(
        json.dumps(
            {
                "name": "Test GPU",
                "compute_flops_per_second": {"bf16_tensor": 1e14},
                "hbm_bytes_per_second": 1e12,
                "source": "fixture",
            }
        )
    )

    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16)])

        def forward(self, x):
            return self.layers[0](x)

    out_dir = tmp_path / "packed_out"
    out_dir.mkdir()
    cfg = UtilizationProfileConfig(
        run_id="r-packed",
        output_dir=str(out_dir),
        hardware=str(hw_path),
        layers="layers",
        start_step=1,
        num_steps=1,
        max_scopes=64,
        hbm_policy="logical_io_once",
        backend="cupti",
    )
    prof = RuntimeUtilizationProfile(
        cfg, model=_Toy(), model_id="toy", rank=0, graph_enabled=True
    )
    op_rec = OpRecord(
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=0,
        op_name="gemm.mm",
        implementation="torch_mm",
        cost_rule="torch_mm.v1",
        trace_label="op0",
        cpu_start_ns=0,
        cpu_duration_ns=100,
        error=None,
        inputs={
            "A": TensorDescription(
                (packed_cap, 16),
                "torch.bfloat16",
                (16, 1),
                "cuda:0",
                2 * packed_cap * 16,
            ),
            "B": TensorDescription((16, 16), "torch.bfloat16", (16, 1), "cuda:0", 512),
        },
        outputs={
            "return": TensorDescription(
                (packed_cap, 16),
                "torch.bfloat16",
                (16, 1),
                "cuda:0",
                2 * packed_cap * 16,
            ),
        },
        scalar_args={"compute_type": "bf16_tensor"},
        tensor_values={},
        autocast_enabled=False,
    )
    prof._captures[("packed", 4)] = SimpleNamespace(
        capture_id="r-packed:r0:c1",
        used=0,
        storage=torch.empty(0, dtype=torch.uint8),
        report={
            "run_id": "r-packed",
            "model_id": "toy",
            "rank": 0,
            "ops": [asdict(op_rec)],
            "layers": [],
            "graph_scopes": [
                {
                    "scope_id": 0,
                    "parent_scope_id": None,
                    "trace_label": "op0",
                    "display_name": "op0",
                    "graph_id": 1,
                    "graph_node_ids": [77],
                }
            ],
            "graph_node_types": [
                {
                    "graph_node_id": 77,
                    "graph_id": 1,
                    "cuda_graph_node_type": 0,
                    "unavailable_reason": None,
                }
            ],
            "observer_graph_node_ids": [],
            "integer_snapshots": [],
        },
    )
    prof.start_window()
    step = prof.begin_step(
        step=1, request_ids=("r0", "r1", "r2", "r3"), pool_indices=(0, 1, 2, 3)
    )
    with prof.iteration(step=1, identity=step):
        with prof.replay(
            graph_key=("packed", 4),
            batch_size=4,
            padded_batch_size=4,
            query_width=4,
            query_shard=None,
            packed_query_capacity=packed_cap,
            live_query_tokens=live_q,
        ):
            pass
    prof.stop_window()
    summary = json.loads((out_dir / "rank-0.cupti-utilization.json").read_text())
    row = summary["scopes"][0]
    if expect_invalidated:
        assert row["mfu_total"] is None
        assert "padded" in (row["mfu_missing_reason"] or "")
    else:
        assert row["mfu_total"] is not None and row["mfu_total"] > 0


def test_profiler_stop_profile_does_not_retry_type_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "cupti.json"
    cfg_path.write_text(json.dumps({"backend": "cupti"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    calls: list[str | None] = []

    class _DeviceTypeError:
        def utilization_backend(self):
            return "cupti"

        def stop_utilization_window(self, *, suffix=None):
            calls.append(suffix)
            raise TypeError("Object of type set is not JSON serializable")

    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_DeviceTypeError(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    prof.profiler_output_dir = str(tmp_path)
    prof.profiler_activities = ["CPU", "GPU"]
    prof.profile_id = "p2"
    prof.profile_in_progress = True
    prof.profiler_start_forward_ct = 1
    prof._timeline_window_count = 2
    monkeypatch.setattr(prof, "_profile_sync", lambda *, local_error=False: local_error)
    out = prof.stop_profile()
    assert out is not None and out.success is False
    assert "not JSON serializable" in out.message
    assert calls == ["p2"]


def test_watch_module_hierarchy_records_submodule_paths_and_cleans_up():
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm
    from tokenspeed_kernel.op_profile import (
        ProfileSession,
        is_profile_observer_hook,
    )
    from tokenspeed_kernel.profile_costs import default_cost_registry
    from tokenspeed_kernel.profile_utilization import (
        HardwareProfile,
        ScopeTiming,
        analyze_utilization,
    )

    class _Proj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4)))

        def forward(self, x):
            return torch_mm(x, self.w, None, None, None)

    class _SharedMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = _Proj()

        def forward(self, x):
            return self.down_proj(x)

    class _SparseMoEBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_experts = _SharedMLP()
            # >8 expert modules must NOT each get hooked individually.
            self.experts = torch.nn.ModuleList([torch.nn.Identity() for _ in range(16)])

        def forward(self, x):
            return self.shared_experts(x)

    class _StandardAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = _Proj()

        def forward(self, x):
            return self.qkv_proj(x)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _StandardAttention()
            self.mlp = _SparseMoEBlock()

        def forward(self, x):
            return self.mlp(self.self_attn(x))

    class _InnerModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class _RootModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _InnerModel()
            self.lm_head = _Proj()

        def forward(self, x):
            return self.lm_head(self.model(x))

    root = _RootModel()
    modules = [
        (root, None, "_RootModel", "_RootModel"),
        (root.model.layers[0], 0, "model.layers.0", "_RootModel"),
    ]
    sess = ProfileSession(run_id="hier", model_id="m", rank=0, backend="none")
    x = torch.ones((2, 4))
    with sess.watch_module_hierarchy(modules):
        # Every installed submodule hook is marked as an observer hook, and large expert lists are skipped.
        attn_hooks = list(root.model.layers[0].self_attn._forward_pre_hooks.values())
        assert attn_hooks and all(is_profile_observer_hook(h) for h in attn_hooks)
        assert all(
            not e._forward_pre_hooks and not e._forward_hooks
            for e in root.model.layers[0].mlp.experts
        )
        with sess.iteration(iter_id=0):
            _ = root(x)

    # All hooks are cleanly removed on context exit.
    for mod in root.modules():
        assert not mod._forward_pre_hooks and not mod._forward_hooks

    assert len(sess.ops) == 3
    by_path = {op.module_path: op for op in sess.ops}
    assert set(by_path) == {
        "self_attn.qkv_proj",
        "mlp.shared_experts.down_proj",
        "lm_head",
    }
    assert by_path["self_attn.qkv_proj"].layer_id == 0
    assert by_path["self_attn.qkv_proj"].module_type == "_StandardAttention/_Proj"
    assert by_path["mlp.shared_experts.down_proj"].layer_id == 0
    assert (
        by_path["mlp.shared_experts.down_proj"].module_type
        == "_SparseMoEBlock/_SharedMLP/_Proj"
    )
    assert by_path["lm_head"].layer_id is None
    assert by_path["lm_head"].module_type == "_Proj"

    # Verify analyze_utilization propagates module_path & module_type into scope rows.
    rep = sess.report(costs=default_cost_registry(hbm_policy="logical_io_once"))
    hw = HardwareProfile(
        name="Test GPU",
        compute_flops_per_second={"bf16_tensor": 1e14},
        hbm_bytes_per_second=1e12,
        source="fixture",
    )
    timings = [
        ScopeTiming(rec["trace_label"], i * 1000, (i + 1) * 1000, 1000.0)
        for i, rec in enumerate(rep["layers"] + rep["ops"])
    ]
    rows = analyze_utilization(rep, timings, hw)
    op_rows = {r["module_path"]: r for r in rows if r["kind"] == "op"}
    assert set(op_rows) == {
        "self_attn.qkv_proj",
        "mlp.shared_experts.down_proj",
        "lm_head",
    }
    assert op_rows["mlp.shared_experts.down_proj"]["module_type"] == (
        "_SparseMoEBlock/_SharedMLP/_Proj"
    )


def test_profiler_repeat_window_passes_consistent_window_id_on_start_and_stop(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "cupti.json"
    cfg_path.write_text(json.dumps({"backend": "cupti"}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    events: list[tuple[str, str | None]] = []

    class _Device:
        def utilization_backend(self):
            return "cupti"

        def start_utilization_window(self, *, window_id=None):
            events.append(("start", window_id))

        def stop_utilization_window(self, *, suffix=None):
            events.append(("stop", suffix))
            return {}

    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_Device(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    monkeypatch.setattr(prof, "_profile_sync", lambda *, local_error=False: local_error)
    for pid in ("first_win", "second_win"):
        init_out = prof.init_profile(
            output_dir=str(tmp_path / "traces"),
            start_step=None,
            num_steps=None,
            activities=["CPU", "GPU"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=False,
            profile_id=pid,
        )
        assert init_out.success is True
        start_out = prof.start_profile()
        assert start_out is not None and start_out.success is True
        stop_out = prof.stop_profile()
        assert stop_out is not None and stop_out.success is True

    assert events == [
        ("start", None),
        ("stop", None),
        ("start", "second_win"),
        ("stop", "second_win"),
    ]


def test_drafter_packed_verify_live_query_tokens_contract():
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (
        EagleHarness,
    )

    base = object.__new__(BaseDrafter)
    assert base.packed_verify_live_query_tokens(bs=2, query_capacity=8) is None

    eagle = object.__new__(EagleHarness)
    assert eagle.packed_verify_live_query_tokens(bs=1, query_capacity=6) == 6
    assert eagle.packed_verify_live_query_tokens(bs=2, query_capacity=12) is None

    dspark = object.__new__(DeepseekV41DSpark)
    dspark._verify_layout_counts = (3, 4, 2)
    assert dspark.packed_verify_live_query_tokens(bs=2, query_capacity=8) == 7
    assert dspark.packed_verify_live_query_tokens(bs=3, query_capacity=9) == 9
    dspark._verify_layout_counts = None
    assert dspark.packed_verify_live_query_tokens(bs=2, query_capacity=8) is None


@pytest.mark.parametrize("live_from_drafter", [8, 6, None])
def test_forward_step_runner_packed_replay_passes_drafter_live_query_tokens(
    live_from_drafter,
):
    from contextlib import nullcontext
    from test.runtime.test_qsa_verify_lifecycle import _run, _runner
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    runner, _, _ = _runner(
        use_graph=True, has_drafter=False, consumers=("recurrent",), fail_forward=False
    )
    layout = AdaptiveVerifyLayout(
        query_capacity=8,
        candidate_width=4,
        query_start_loc=torch.tensor([0, 4, 8, 8, 8]),
        source_rows=torch.arange(8),
        owns_recurrent_state_commit=True,
    )
    replay_kwargs: list[dict] = []

    class _FakeProfile:
        current_step = object()

        def replay(self, **kwargs):
            replay_kwargs.append(kwargs)
            return nullcontext()

    def _replay_decode_graph(graph, *, profile_replay=None, **_kw):
        with profile_replay or nullcontext():
            graph.replay()

    runner.utilization_profile = _FakeProfile()
    runner.drafter = SimpleNamespace(
        select_layout_before_metadata=True,
        overlap_decode_graph_token_layout=lambda *a, **kw: nullcontext(None),
        prepare_decode_graph_token_layout=lambda *a, **kw: 8,
        decode_verify_layout=lambda **kw: layout,
        decode_graph_query_capacities=lambda bs: (8,),
        packed_verify_live_query_tokens=lambda *, bs, query_capacity: live_from_drafter,
        replay_decode_graph=_replay_decode_graph,
    )
    runner.runtime_states = SimpleNamespace(
        stopped=torch.zeros(4), valid_cache_lengths=torch.zeros(4)
    )
    _run(runner, ForwardMode.DECODE)
    assert len(replay_kwargs) == 1
    assert replay_kwargs[0]["packed_query_capacity"] == 8
    assert replay_kwargs[0]["live_query_tokens"] == live_from_drafter


def test_profiler_proton_peer_failure_syncs_and_unwinds_all_ranks(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine import profiler as profiler_mod
    from tokenspeed.runtime.engine.profiler import Profiler

    cfg_path = tmp_path / "cupti.json"
    cfg_path.write_text(json.dumps({"backend": "cupti", "ranks": [0, 1]}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    monkeypatch.setattr(profiler_mod, "proton_available", lambda: True)
    monkeypatch.setattr(
        profiler_mod, "profile_config_from_env", lambda *, output: output
    )

    events: list[str] = []
    monkeypatch.setattr(
        profiler_mod, "start_profiling", lambda _cfg: events.append("proton_start")
    )
    monkeypatch.setattr(
        profiler_mod, "stop_profiling", lambda: events.append("proton_stop")
    )

    class _PeerDevice:
        def utilization_backend(self):
            return "cupti"

        def start_utilization_window(self):
            events.append("util_start")

        def abort_utilization_window(self):
            events.append("util_abort")

    prof = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_PeerDevice(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=1, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    sync_calls: list[bool] = []
    # Sync 1 (init_profile Proton validation) and sync 2 (utilization window
    # start) succeed; sync 3 (Proton start) reports a peer failure.
    sync_results = iter([False, False, True])
    monkeypatch.setattr(
        prof,
        "_profile_sync",
        lambda *, local_error=False: (
            sync_calls.append(local_error),
            next(sync_results),
        )[1],
    )
    assert prof.init_profile(
        output_dir=str(tmp_path / "out"),
        start_step=None,
        num_steps=None,
        activities=["PROTON"],
        with_stack=False,
        record_shapes=False,
        profile_by_stage=False,
        profile_id="p-peer",
    ).success
    res = prof.start_profile()
    assert res is not None and res.success is False
    assert "peer rank failed" in res.message
    assert sync_calls == [False, False, False]
    assert events == ["util_start", "proton_start", "proton_stop", "util_abort"]
    assert prof.profile_in_progress is False
    assert prof._timeline_window_started is False


def test_torch_final_step_defers_metrics_export_to_stop_window(tmp_path):
    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, x):
            return self.layers[0](x)

    out_dir = tmp_path / "defer"
    hardware = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    cfg = UtilizationProfileConfig(
        **_profile_config(
            out_dir,
            hardware,
            run_id="defer",
            window=(1, 1, 16),
            policy="logical_io_once",
            backend="torch",
        )
    )
    model = _Toy()
    prof = RuntimeUtilizationProfile(
        cfg, model=model, model_id="toy", rank=0, graph_enabled=False
    )
    prof.start_window()
    step = prof.begin_step(step=1, request_ids=("r0",), pool_indices=(0,))
    with prof.iteration(step=1, identity=step):
        _ = model(torch.zeros((2, 4)))
    # Hooks detached after final selected step, but metrics.json must wait for stop_window().
    assert prof._eager_stack is None
    assert not (out_dir / "rank-0.metrics.json").exists()
    # An exception in a later unselected forward must NOT discard the completed report.
    with pytest.raises(RuntimeError, match="later unselected error"):
        with prof.iteration(step=2, identity=None):
            raise RuntimeError("later unselected error")
    prof.stop_window()
    assert (out_dir / "rank-0.metrics.json").is_file()
    prof.close()

    # close() must also flush a completed pending Torch report if stop_window() wasn't called.
    out_dir2 = tmp_path / "defer_close"
    cfg2 = UtilizationProfileConfig(
        **_profile_config(
            out_dir2,
            hardware,
            run_id="defer-close",
            window=(1, 1, 16),
            policy="logical_io_once",
            backend="torch",
        )
    )
    prof2 = RuntimeUtilizationProfile(
        cfg2, model=model, model_id="toy", rank=0, graph_enabled=False
    )
    prof2.start_window()
    step2 = prof2.begin_step(step=1, request_ids=("r0",), pool_indices=(0,))
    with prof2.iteration(step=1, identity=step2):
        _ = model(torch.zeros((2, 4)))
    assert not (out_dir2 / "rank-0.metrics.json").exists()
    prof2.close()
    assert (out_dir2 / "rank-0.metrics.json").is_file()


def test_validated_hardware_propagates_to_cupti_backend_and_custom_eager_backend(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from dataclasses import replace

    from tokenspeed_kernel.timeline_backend import (
        register_timeline_backend,
        unregister_timeline_backend,
    )

    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])

    # 1. Custom requires_eager=True factory backend missing EagerTimelineBackend must fail fast.
    class _IncompleteBackend:
        def __init__(self, **_kw):
            pass

    register_timeline_backend(
        "bad_eager_test",
        supported_devices=("cuda",),
        supports_graph=False,
        requires_eager=True,
        factory=_IncompleteBackend,
        replace=True,
    )
    try:
        bad_cfg = UtilizationProfileConfig(
            **_profile_config(
                tmp_path / "bad-eager",
                hw_path,
                run_id="bad-eager",
                window=(1, 1, 16),
                policy="logical_io_once",
                backend="bad_eager_test",
            )
        )
        with pytest.raises(TypeError, match="EagerTimelineBackend"):
            RuntimeUtilizationProfile(
                bad_cfg, model=model, model_id="toy", rank=0, graph_enabled=False
            )
    finally:
        unregister_timeline_backend("bad_eager_test")

    # 2. Conforming requires_eager=True factory backend succeeds, receives validated hardware,
    #    and binds step to its configured backend name.
    created: list = []

    class _GoodEagerBackend:
        def __init__(self, *, hardware, **_kw):
            self.hardware = hardware
            self.pending: list = []
            created.append(self)

        def on_capture_begin(self):
            pass

        def on_capture_complete(self):
            pass

        def start(self):
            pass

        def abort(self):
            pass

        def stop_and_export(self, **_kw):
            return {"scopes": []}

        def wait_export(self):
            return None

        def replay_scope(self, **_kw):
            return nullcontext()

        def make_eager_observer(self, **_kw):
            class _Obs:
                def __init__(self):
                    self.recorded: list[str] = []

                def record_func(self, label, *, display_name):
                    self.recorded.append(display_name)
                    return nullcontext()

                def snapshot_integer_values(self, source, target, name):
                    target[name] = tuple(source.tolist())

                def snapshot_integer_selection(self, producer, target, inputs, name):
                    pass

                def discard(self):
                    pass

            return _Obs()

        def register_pending_eager(self, session, observer):
            self.pending.append((session, observer))

        def set_hardware(self, hardware):
            self.hardware = hardware

    register_timeline_backend(
        "good_eager_test",
        supported_devices=("cuda",),
        supports_graph=False,
        requires_eager=True,
        factory=_GoodEagerBackend,
        replace=True,
    )
    try:
        good_cfg = UtilizationProfileConfig(
            **_profile_config(
                tmp_path / "good-eager",
                hw_path,
                run_id="good-eager",
                window=(1, 1, 16),
                policy="logical_io_once",
                backend="good_eager_test",
            )
        )
        prof = RuntimeUtilizationProfile(
            good_cfg, model=model, model_id="toy", rank=0, graph_enabled=False
        )
        validated = replace(
            prof.hardware,
            selection={"status": "validated_test", "device_uuid": "GPU-test"},
        )
        monkeypatch.setattr(
            type(prof.hardware), "validate_cuda_device", lambda self, _dev: validated
        )
        prof._validated_hardware_for(0)
        assert created[0].hardware is validated
        prof.start_window()
        step = prof.begin_step(step=1, request_ids=("r0",), pool_indices=(0,))
        with prof.iteration(step=1, identity=step):
            with prof.eager(
                batch_size=1,
                input_tokens=4,
                decode_query_width=None,
                query_sharded=False,
            ):
                _ = model.layers[0](torch.zeros((2, 4)))
        assert step.shared_eager_backend == "good_eager_test"
        assert len(created[0].pending) == 1
        assert created[0].pending[0][1].recorded
        # Completing result synchronization must succeed even without finalize_replay_metadata.
        ev = object()
        step.bind_result_event(ev)
        step.device_results_ready(ev)
        prof.close()
    finally:
        unregister_timeline_backend("good_eager_test")

    # 3. Graph-only TimelineBackend lacking EagerTimelineBackend must mark eager() unavailable
    #    rather than raising AttributeError during non-decode prefill.
    class _GraphOnlyBackend:
        def __init__(self, **_kw):
            pass

        def on_capture_begin(self):
            pass

        def on_capture_complete(self):
            pass

        def start(self):
            pass

        def abort(self):
            pass

        def stop_and_export(self, **_kw):
            return {"scopes": []}

        def wait_export(self):
            return None

        def replay_scope(self, **_kw):
            return nullcontext()

    register_timeline_backend(
        "graph_only_test",
        supported_devices=("cuda",),
        supports_graph=True,
        requires_eager=False,
        factory=_GraphOnlyBackend,
        replace=True,
    )
    try:
        go_cfg = UtilizationProfileConfig(
            **_profile_config(
                tmp_path / "graph-only",
                hw_path,
                run_id="graph-only",
                window=(1, 1, 16),
                policy="logical_io_once",
                backend="graph_only_test",
            )
        )
        gprof = RuntimeUtilizationProfile(
            go_cfg, model=model, model_id="toy", rank=0, graph_enabled=True
        )
        gprof.start_window()
        gstep = gprof.begin_step(step=1, request_ids=("r0",), pool_indices=(0,))
        with gprof.iteration(step=1, identity=gstep):
            with gprof.eager(
                batch_size=1,
                input_tokens=4,
                decode_query_width=None,
                query_sharded=False,
            ):
                _ = model.layers[0](torch.zeros((2, 4)))
        assert gstep.unavailable_reason == (
            "timeline_backend_graph_only_test_lacks_eager_observer"
        )
        gprof.close()
    finally:
        unregister_timeline_backend("graph_only_test")


def test_profiler_proton_mkdir_failure_syncs_and_stage_predicate_handles_failure(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tokenspeed.runtime.engine import profiler as profiler_mod
    from tokenspeed.runtime.engine.profiler import Profiler
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    # 1. Stage-based profiling failure in start_profile must sync across ranks even
    #    without a timeline config and must not crash _profile_batch_predicate.
    monkeypatch.delenv("TOKENSPEED_TIMELINE_CONFIG", raising=False)
    monkeypatch.setattr(profiler_mod, "proton_available", lambda: True)
    monkeypatch.setattr(
        profiler_mod, "profile_config_from_env", lambda *, output: output
    )
    monkeypatch.setattr(
        profiler_mod,
        "start_profiling",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("proton stage boom")),
    )
    prof_stage = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=None,
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    stage_syncs: list[bool] = []
    monkeypatch.setattr(
        prof_stage,
        "_profile_sync",
        lambda *, local_error=False: (stage_syncs.append(local_error), local_error)[1],
    )
    assert prof_stage.init_profile(
        output_dir=str(tmp_path / "stage-out"),
        start_step=None,
        num_steps=2,
        activities=["PROTON"],
        with_stack=False,
        record_shapes=False,
        profile_by_stage=True,
        profile_id="p-stage",
    ).success
    # Must return cleanly without TypeError when init_profiler() resets counters to None.
    prof_stage._profile_batch_predicate(ForwardMode.EXTEND)
    assert prof_stage.profiler_prefill_ct is None
    assert stage_syncs == [False, True]

    # 2. mkdir failure during Proton startup must still enter _profile_sync.
    cfg_path = tmp_path / "cupti-mk.json"
    cfg_path.write_text(json.dumps({"backend": "cupti", "ranks": [0, 1]}))
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("x")
    events: list[str] = []

    class _Dev:
        def utilization_backend(self):
            return "cupti"

        def start_utilization_window(self):
            events.append("start")

        def abort_utilization_window(self):
            events.append("abort")

    prof_mk = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=_Dev(),
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=0, dp_rank=0),
        sync_size=2,
        sync_group=None,
        host_spans=None,
    )
    sync_calls: list[bool] = []
    monkeypatch.setattr(
        prof_mk,
        "_profile_sync",
        lambda *, local_error=False: (sync_calls.append(local_error), local_error)[1],
    )
    assert prof_mk.init_profile(
        output_dir=str(blocking_file / "subdir"),
        start_step=None,
        num_steps=None,
        activities=["PROTON"],
        with_stack=False,
        record_shapes=False,
        profile_by_stage=False,
        profile_id="p-mk",
    ).success
    res = prof_mk.start_profile()
    assert res is not None and res.success is False
    assert sync_calls == [False, False, True]
    assert events == ["start", "abort"]
