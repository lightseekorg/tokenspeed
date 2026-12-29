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

"""Runtime utilization profiling integration tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Executed as a script by run_ci_suite: the test dir must be importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel import profile_cupti  # noqa: E402
from tokenspeed_kernel.op_profile import (  # noqa: E402
    CostRegistry,
    OpProfile,
    OpRecord,
    ProfileSession,
    TensorDescription,
    is_profile_observer_hook,
    observer_scope,
    profile_function,
    profile_session_active,
)
from tokenspeed_kernel.profile_utilization import (  # noqa: E402
    GraphReplayCollector,
    HardwareProfile,
    ProfileStep,
    ScopeTiming,
    analyze_utilization,
)
from tokenspeed_kernel.timeline_backend import (  # noqa: E402
    register_timeline_backend,
    unregister_timeline_backend,
)

register_cuda_ci(est_time=60, suite="runtime-1gpu")

from tokenspeed.runtime.engine import profiler as profiler_mod  # noqa: E402
from tokenspeed.runtime.engine.io_struct import (  # noqa: E402
    ProfileReq,
    ProfileReqType,
)
from tokenspeed.runtime.engine.profiler import Profiler  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.types import ModelExecutionResult  # noqa: E402
from tokenspeed.runtime.execution.utilization_profile import (  # noqa: E402
    RuntimeUtilizationProfile,
    UtilizationProfileConfig,
)


class _FakeReplayCuptiExt:
    def __init__(self, clone_map: dict[int, int] | None = None):
        self._ts = 1_000_000
        self._clone_map = dict(clone_map or {})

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
            "clone_map": dict(self._clone_map),
            "dropped_records": 0,
            "parse_errors": 0,
        }


class _StubTimelineBackend:
    """Minimal conforming TimelineBackend stub for custom-backend tests."""

    def __init__(self, *, hardware=None, **_kw):
        self.hardware = hardware
        self.active = False

    def on_capture_begin(self):
        pass

    def on_capture_complete(self):
        pass

    def start(self):
        self.active = True

    def abort(self):
        self.active = False

    def wait_export(self):
        return None

    def stop_and_export(self, **_kw):
        self.active = False
        return {"scopes": []}

    def replay_scope(self, **_kw):
        return nullcontext()


def _mock_cupti(monkeypatch, clone_map: dict[int, int] | None = None):
    ext = _FakeReplayCuptiExt(clone_map)
    monkeypatch.setattr(
        profile_cupti,
        "load_cupti_extension",
        lambda: (ext, "fake_cupti.so", "fake_cudart.so"),
    )
    return ext


def _hardware(root, *, compute, hbm):
    path = root / "hardware.json"
    path.write_text(
        json.dumps(
            {
                "name": "fixture",
                "compute_flops_per_second": compute,
                "hbm_bytes_per_second": hbm,
                "source": "synthetic test peaks, not device specifications",
            }
        )
    )
    return path


def _toy_model(layer_factory=torch.nn.Identity, n_layers: int = 1):
    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [layer_factory() for _ in range(n_layers)]
            )

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    return _Toy()


def _cfg(
    output,
    hardware,
    *,
    run_id,
    window=(1, 1, 16),
    policy="logical_io_once",
    backend="cupti",
    layers="layers",
    **extra,
) -> UtilizationProfileConfig:
    start, steps, scopes = window
    return UtilizationProfileConfig(
        run_id=run_id,
        output_dir=str(output),
        hardware=str(hardware),
        layers=layers,
        start_step=start,
        num_steps=steps,
        max_scopes=scopes,
        hbm_policy=policy,
        backend=backend,
        **extra,
    )


def _make_profiler(
    monkeypatch,
    *,
    device=None,
    enable_util: bool = False,
    enforce_eager: bool = False,
    sync_size: int = 1,
    tp_rank: int = 0,
):
    prof = Profiler(
        server_args=SimpleNamespace(
            enable_eplb=False,
            enable_utilization_profiler=enable_util,
            enforce_eager=enforce_eager,
        ),
        device=device,
        attn_mapping=SimpleNamespace(has_dp=False, tp_rank=tp_rank, dp_rank=0),
        sync_size=sync_size,
        sync_group=None,
        host_spans=None,
    )
    syncs: list[bool] = []
    monkeypatch.setattr(
        prof,
        "_profile_sync",
        lambda *, local_error=False: (syncs.append(local_error), local_error)[1],
    )
    return prof, syncs


def _make_replay_capture(
    run_id: str, rows: int, *, static_metadata: dict | None = None
):
    op_rec = OpRecord(
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=0,
        op_name="gemm.mm",
        implementation="torch_mm",
        cost_rule="torch_mm",
        trace_label="op0",
        cpu_start_ns=0,
        cpu_duration_ns=100,
        error=None,
        inputs={
            "A": TensorDescription(
                (rows, 16), "torch.bfloat16", (16, 1), "cuda:0", 2 * rows * 16
            ),
            "B": TensorDescription((16, 16), "torch.bfloat16", (16, 1), "cuda:0", 512),
        },
        outputs={
            "return": TensorDescription(
                (rows, 16), "torch.bfloat16", (16, 1), "cuda:0", 2 * rows * 16
            )
        },
        scalar_args={"compute_type": "bf16_tensor"},
        tensor_values={},
        autocast_enabled=False,
    )
    report: dict = {
        "run_id": f"{run_id}:r0:c1",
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
    }
    if static_metadata is not None:
        report["static_metadata"] = static_metadata
    return SimpleNamespace(
        capture_id=f"{run_id}:r0:c1",
        used=0,
        storage=torch.empty(0, dtype=torch.uint8),
        report=report,
    )


@pytest.fixture
def cpu_gpu_allocations(monkeypatch):
    def on_cpu(factory):
        def allocate(*args, **kwargs):
            kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(torch, "empty", on_cpu(torch.empty))
    monkeypatch.setattr(torch, "zeros", on_cpu(torch.zeros))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA timeline")
def test_reject_non_cuda_execution(tmp_path):
    hardware = _hardware(tmp_path, compute={}, hbm=None)
    with pytest.raises(ValueError, match="No timeline backend"):
        RuntimeUtilizationProfile.from_cli(
            model=torch.nn.Module(),
            model_id="qwen",
            rank=0,
            device="cpu",
            enforce_eager=True,
            hardware=str(hardware),
        )


def test_result_exact_sync_gate(cpu_gpu_allocations):
    class ResultEvent:
        waits = 0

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
    tmp_path, monkeypatch, cpu_gpu_allocations
):
    _mock_cupti(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    profile = RuntimeUtilizationProfile(
        _cfg(tmp_path / "profile", hardware, run_id="window", policy="unavailable"),
        model=_toy_model(),
        model_id="fixture",
        rank=0,
        graph_enabled=True,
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
    _mock_cupti(monkeypatch)
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    profile = RuntimeUtilizationProfile(
        _cfg(
            tmp_path / "capture-region",
            hardware,
            run_id="capture-region",
            policy="unavailable",
            capture_graph_integer_snapshots=True,
        ),
        model=_toy_model(),
        model_id="fixture",
        rank=0,
        graph_enabled=True,
    )
    events: list[str] = []
    profile._nodes = SimpleNamespace(node_types={}, snapshot=lambda: (0, set()))
    monkeypatch.setattr(
        type(profile.hardware), "validate_cuda_device", lambda self, _dev: self
    )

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


def test_unknown_or_removed_backend_rejected(tmp_path):
    hardware = _hardware(tmp_path, compute={"fp32_simt": 1e12}, hbm=1e12)
    for bad in ("invalid", "nvtx", "torch"):
        with pytest.raises(ValueError, match="backend must be"):
            _cfg(tmp_path / f"bad-{bad}", hardware, run_id=f"bad-{bad}", backend=bad)


def test_non_layer_submodules_and_draft_model_name_disambiguation(
    tmp_path, monkeypatch
):
    _mock_cupti(monkeypatch)

    class TargetRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _toy_model(n_layers=2)
            self.model.norm = torch.nn.Identity()

    class DraftRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Identity(), torch.nn.Identity()]
            )

    root, draft = TargetRoot(), DraftRoot()
    hardware = _hardware(tmp_path, compute={"bf16_tensor": 1e12}, hbm=1e12)
    profile = RuntimeUtilizationProfile(
        _cfg(
            tmp_path / "non-layer-scope",
            hardware,
            run_id="non-layer-scope",
            window=(1, 1, 32),
            layers="model.layers",
        ),
        model=root,
        model_id="toy",
        rank=0,
        graph_enabled=False,
    )
    assert [(m, lid, n) for m, lid, n in profile.modules if lid is None] == [
        (root, None, "TargetRoot")
    ]
    assert [n for _, lid, n in profile.modules if lid is not None] == [
        "model.layers.0",
        "model.layers.1",
    ]

    profile.attach_draft_model(draft)
    with_names = profile._modules_with_model_names()
    target_layers = [
        (lid, m) for _, lid, n, m in with_names if n.startswith("model.layers.")
    ]
    draft_layers = [
        (lid, m) for _, lid, n, m in with_names if n.startswith("draft.layers.")
    ]
    assert target_layers == [(0, "TargetRoot"), (1, "TargetRoot")]
    assert draft_layers == [(0, "DraftRoot"), (1, "DraftRoot")]
    assert set(target_layers).isdisjoint(draft_layers)
    profile.close()


def test_non_profiler_mode_fast_path_skips_preparers():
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
        assert fast_op(41) == 42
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
    flat = topk_ids.cpu().view(-1)
    local = flat[(flat >= first_local) & (flat < first_local + num_local)]
    expected = [int(local.numel()), int(local.unique().numel())]

    assert (
        _summarize_local_routes_tensor(topk_ids, first_local, num_local).tolist()
        == expected
    )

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
    cfg = asdict(
        _cfg(
            out_dir,
            hardware,
            run_id="cupti-e2e",
            window=(1, 3, 256),
            capture_graph_integer_snapshots=True,
        )
    )
    cfg_path = tmp_path / "cupti-config.json"
    cfg_path.write_text(json.dumps(cfg))
    script = f"""
import gzip, json, torch
from pathlib import Path
from tokenspeed_kernel.op_profile import (
    OpProfile, observer_scope, prepare_torch_dense_gemm_metadata,
    profile_function, record_integer_selection,
)
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed.runtime.execution.utilization_profile import (
    RuntimeUtilizationProfile, UtilizationProfileConfig,
)

def _prep_sel(args):
    prepare_torch_dense_gemm_metadata(args)
    x = args["x"]
    def _prod():
        with observer_scope():
            return (x.sum(dim=-1) > 0).sum(dtype=torch.int64).view(1)
    record_integer_selection("toy_sel", _prod)

@profile_function(
    "gemm", "mm_with_sel", profile=OpProfile("torch_mm", metadata_preparer=_prep_sel)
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
    assert summary["replays"] == 2 and summary["gpu_events"] >= 6
    assert summary["observer_overhead_count"] > 0 and summary["uncovered_kernel_count"] == 0
    assert {{r["execution_mode"] for r in summary["scopes"]}} == {{"eager", "cuda_graph_replay"}}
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
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_stop_profile_catches_cupti_stop_window_error_and_cleans_up(
    tmp_path, monkeypatch
):
    class _FailingDevice:
        def utilization_backend(self):
            return "cupti"

        def stop_utilization_window(self, *, suffix=None):
            raise OSError("disk full during CUPTI export")

    prof, sync_calls = _make_profiler(
        monkeypatch, device=_FailingDevice(), enable_util=True
    )
    prof.profiler_output_dir = str(tmp_path)
    prof.profiler_activities = ["UTILIZATION"]
    prof.profile_id = "p0"
    prof.profile_in_progress = True
    prof.profiler_start_forward_ct = 1
    prof._active_utilization_suffix = "p0"
    out = prof.stop_profile()
    assert out is not None and out.success is False
    assert "disk full during CUPTI export" in out.message
    assert not prof.profile_in_progress
    assert prof.profiler_start_forward_ct is None
    assert prof._active_utilization_suffix is None
    assert sync_calls == [True]


@pytest.mark.parametrize(
    ("batch_size", "padded_batch_size", "query_shard", "expect_invalidated"),
    [(1, 8, None, True), (8, 8, object(), True), (8, 8, None, False)],
)
def test_runtime_replay_padded_and_query_sharded_bucket_invalidates_costs(
    tmp_path,
    monkeypatch,
    batch_size,
    padded_batch_size,
    query_shard,
    expect_invalidated,
):
    _mock_cupti(monkeypatch)
    hardware = _hardware(tmp_path, compute={"bf16_tensor": 1e15}, hbm=1e12)
    profile = RuntimeUtilizationProfile(
        _cfg(tmp_path / "cupti-pad", hardware, run_id="pad-run"),
        model=_toy_model(),
        model_id="fixture",
        rank=0,
        graph_enabled=True,
    )
    graph_key = ("default", padded_batch_size)
    profile._captures[graph_key] = _make_replay_capture(
        "pad-run", 8, static_metadata={"logical_batch": padded_batch_size}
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
    row = profile._cupti_summary["scopes"][0]
    if expect_invalidated:
        assert row["useful_flops"] is None and row["mfu_total"] is None
        assert "padded or query-sharded" in (row["mfu_missing_reason"] or "")
    else:
        assert row["useful_flops"] == 2 * 8 * 16 * 16 and row["mfu_total"] is not None
    profile.close()


def test_start_window_error_does_not_leak_cupti(tmp_path, monkeypatch):
    start_calls = 0

    class _CountingCupti(_StubTimelineBackend):
        def start(self):
            nonlocal start_calls
            start_calls += 1
            super().start()

        def make_eager_observer(self, **_kw):
            return object()

        def register_pending_eager(self, _session, _observer):
            pass

    monkeypatch.setattr(profile_cupti, "CuptiTimelineSession", _CountingCupti)
    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    prof = RuntimeUtilizationProfile(
        _cfg(
            tmp_path / "cupti_out",
            hw_path,
            run_id="r-norepeat",
            window=(1, 2, 64),
            allow_repeatable_windows=False,
        ),
        model=_toy_model(lambda: torch.nn.Linear(4, 4)),
        model_id="toy",
        rank=0,
    )
    prof.start_window()
    assert start_calls == 1 and prof._cupti.active is True
    prof.stop_window()
    assert prof._cupti.active is False
    # Second window on allow_repeatable_windows=False must fail BEFORE starting CUPTI.
    with pytest.raises(ValueError, match="one window"):
        prof.start_window()
    assert start_calls == 1 and prof._cupti.active is False
    prof.close()


def test_nccl_all_to_all_single_ws1_and_uneven_split_route(monkeypatch):
    from tokenspeed.runtime.distributed.comm_backend import nccl as nccl_mod
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend

    route_calls: list[dict] = []
    monkeypatch.setattr(
        nccl_mod, "record_communication_route", lambda **kw: route_calls.append(kw)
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
    assert route_calls == [] and meta_ws1 == {"ranks": (0,), "group_name": "ep"}

    # 2. Uneven split must mark comm_split_symmetric=False and protocol=None.
    meta_uneven: dict = {}
    monkeypatch.setattr(nccl_mod, "current_op_metadata", lambda: meta_uneven)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", lambda *_a, **_kw: None)
    backend.all_to_all_single.__wrapped__(
        backend,
        torch.zeros((6, 2), dtype=torch.float32),
        inp,
        (0, 1),
        output_split_sizes=[4, 2],
        input_split_sizes=[3, 1],
    )
    assert meta_uneven["comm_split_symmetric"] is False
    assert meta_uneven["input_split_sizes"] == (3, 1)
    assert meta_uneven["output_split_sizes"] == (4, 2)
    assert len(route_calls) == 1 and route_calls[0]["protocol"] is None


def test_repeatable_cupti_step_limit_suffix_and_reset_collector_counters(
    tmp_path, monkeypatch
):
    _mock_cupti(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    out_dir = tmp_path / "repeat_out"
    model = _toy_model(lambda: torch.nn.Linear(4, 4))
    prof = RuntimeUtilizationProfile(
        _cfg(
            out_dir,
            hw_path,
            run_id="r-limit",
            window=(1, 2, 64),
            allow_repeatable_windows=True,
        ),
        model=model,
        model_id="toy",
        rank=0,
        graph_enabled=False,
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
                with prof.eager(
                    batch_size=1,
                    input_tokens=2,
                    decode_query_width=None,
                    query_sharded=False,
                ):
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

    assert (out_dir / "rank-0.cupti-utilization.json").is_file()
    assert (out_dir / "rank-0.w2.cupti-utilization.json").is_file()
    # Window 2 counters must be reset (2 selected, 2 ready) and unaffected by window 1's late event.
    assert reports[1]["selected_steps"] == 2
    assert reports[1]["device_results_ready"] == 2
    assert reports[1]["dropped_metadata"] == 0
    prof.close()


@pytest.mark.parametrize(
    ("packed_cap", "live_q", "expect_invalidated"),
    [(12, 9, True), (12, None, True), (12, 12, False)],
)
def test_packed_adaptive_verify_replay_invalidates_costs_when_padded_or_unknown(
    tmp_path, monkeypatch, packed_cap, live_q, expect_invalidated
):
    _mock_cupti(monkeypatch, {77: 77})
    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    out_dir = tmp_path / "packed_out"
    prof = RuntimeUtilizationProfile(
        _cfg(out_dir, hw_path, run_id="r-packed", window=(1, 1, 64)),
        model=_toy_model(lambda: torch.nn.Linear(16, 16)),
        model_id="toy",
        rank=0,
        graph_enabled=True,
    )
    prof._captures[("packed", 4)] = _make_replay_capture("r-packed", packed_cap)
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
    row = json.loads((out_dir / "rank-0.cupti-utilization.json").read_text())["scopes"][
        0
    ]
    if expect_invalidated:
        assert row["mfu_total"] is None and "padded" in (
            row["mfu_missing_reason"] or ""
        )
    else:
        assert row["mfu_total"] is not None and row["mfu_total"] > 0
    prof.close()


def test_watch_module_hierarchy_records_submodule_paths_and_cleans_up():
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm
    from tokenspeed_kernel.profile_costs import default_cost_registry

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

    class _RootModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _toy_model(_Layer)
            self.lm_head = _Proj()

        def forward(self, x):
            return self.lm_head(self.model(x))

    root = _RootModel()
    modules = [
        (root, None, "_RootModel", "_RootModel"),
        (root.model.layers[0], 0, "model.layers.0", "_RootModel"),
    ]
    sess = ProfileSession(run_id="hier", model_id="m", rank=0, backend="none")
    with sess.watch_module_hierarchy(modules):
        attn_hooks = list(root.model.layers[0].self_attn._forward_pre_hooks.values())
        assert attn_hooks and all(is_profile_observer_hook(h) for h in attn_hooks)
        assert all(
            not e._forward_pre_hooks and not e._forward_hooks
            for e in root.model.layers[0].mlp.experts
        )
        with sess.iteration(iter_id=0):
            _ = root(torch.ones((2, 4)))

    for mod in root.modules():
        assert not mod._forward_pre_hooks and not mod._forward_hooks

    assert len(sess.ops) == 3
    by_path = {op.module_path: op for op in sess.ops}
    expected_paths = {
        "self_attn.qkv_proj": (0, "_StandardAttention/_Proj"),
        "mlp.shared_experts.down_proj": (0, "_SparseMoEBlock/_SharedMLP/_Proj"),
        "lm_head": (None, "_Proj"),
    }
    assert set(by_path) == set(expected_paths)
    for path, (lid, mtype) in expected_paths.items():
        assert by_path[path].layer_id == lid and by_path[path].module_type == mtype

    rep = sess.report(costs=default_cost_registry(hbm_policy="logical_io_once"))
    hw = HardwareProfile("Test GPU", {"bf16_tensor": 1e14}, 1e12, "fixture")
    timings = [
        ScopeTiming(rec["trace_label"], i * 1000, (i + 1) * 1000, 1000.0)
        for i, rec in enumerate(rep["layers"] + rep["ops"])
    ]
    op_rows = {
        r["module_path"]: r
        for r in analyze_utilization(rep, timings, hw)
        if r["kind"] == "op"
    }
    assert set(op_rows) == set(expected_paths)
    assert (
        op_rows["mlp.shared_experts.down_proj"]["module_type"]
        == "_SparseMoEBlock/_SharedMLP/_Proj"
    )


def test_drafter_packed_verify_live_query_tokens_contract():
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (
        EagleHarness,
    )

    assert (
        object.__new__(BaseDrafter).packed_verify_live_query_tokens(
            bs=2, query_capacity=8
        )
        is None
    )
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
    from test.runtime.test_qsa_verify_lifecycle import _run, _runner

    from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout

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

    def _replay_decode_graph(graph, *, profile_replay=None, **_kw):
        with profile_replay or nullcontext():
            graph.replay()

    runner.utilization_profile = SimpleNamespace(
        current_step=object(),
        replay=lambda **kw: (replay_kwargs.append(kw), nullcontext())[1],
    )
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


def test_validated_hardware_propagates_to_cupti_backend_and_custom_eager_backend(
    tmp_path, monkeypatch
):
    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e14}, hbm=1e12)
    model = _toy_model()

    # 1. requires_eager=True backend missing EagerTimelineBackend must fail fast.
    register_timeline_backend(
        "bad_eager_test",
        supported_devices=("cuda",),
        supports_graph=False,
        requires_eager=True,
        factory=_StubTimelineBackend,
        replace=True,
    )
    try:
        with pytest.raises(TypeError, match="EagerTimelineBackend"):
            RuntimeUtilizationProfile(
                _cfg(
                    tmp_path / "bad-eager",
                    hw_path,
                    run_id="bad-eager",
                    backend="bad_eager_test",
                ),
                model=model,
                model_id="toy",
                rank=0,
                graph_enabled=False,
            )
    finally:
        unregister_timeline_backend("bad_eager_test")

    # 2. Conforming requires_eager=True backend receives validated hardware and observes eager.
    created: list = []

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

    class _GoodEagerBackend(_StubTimelineBackend):
        def __init__(self, *, hardware, **_kw):
            super().__init__(hardware=hardware)
            self.pending: list = []
            created.append(self)

        def make_eager_observer(self, **_kw):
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
        prof = RuntimeUtilizationProfile(
            _cfg(
                tmp_path / "good-eager",
                hw_path,
                run_id="good-eager",
                backend="good_eager_test",
            ),
            model=model,
            model_id="toy",
            rank=0,
            graph_enabled=False,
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
        assert len(created[0].pending) == 1 and created[0].pending[0][1].recorded
        ev = object()
        step.bind_result_event(ev)
        step.device_results_ready(ev)
        prof.close()
    finally:
        unregister_timeline_backend("good_eager_test")

    # 3. Graph-only TimelineBackend lacking EagerTimelineBackend marks eager() unavailable.
    register_timeline_backend(
        "graph_only_test",
        supported_devices=("cuda",),
        supports_graph=True,
        requires_eager=False,
        factory=_StubTimelineBackend,
        replace=True,
    )
    try:
        gprof = RuntimeUtilizationProfile(
            _cfg(
                tmp_path / "graph-only",
                hw_path,
                run_id="graph-only",
                backend="graph_only_test",
            ),
            model=model,
            model_id="toy",
            rank=0,
            graph_enabled=True,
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
        assert (
            gstep.unavailable_reason
            == "timeline_backend_graph_only_test_lacks_eager_observer"
        )
        gprof.close()
    finally:
        unregister_timeline_backend("graph_only_test")


def test_profiler_proton_stage_predicate_handles_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler_mod, "proton_available", lambda: True)
    monkeypatch.setattr(
        profiler_mod, "profile_config_from_env", lambda *, output: output
    )
    monkeypatch.setattr(
        profiler_mod,
        "start_profiling",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("proton stage boom")),
    )
    prof_stage, stage_syncs = _make_profiler(monkeypatch, sync_size=2)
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
    prof_stage._profile_batch_predicate(ForwardMode.EXTEND)
    assert prof_stage.profiler_prefill_ct is None
    assert stage_syncs == [False, True]


def test_hardware_profile_auto_discover_builtin_and_errors(tmp_path, monkeypatch):
    repo_profiles = Path(__file__).resolve().parents[2] / "docs" / "hardware-profiles"
    assert repo_profiles.is_dir()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _set_gpu(name: str, mem_gb: int):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(name=name, total_memory=int(mem_gb * 1e9)),
        )

    for gpu_name, mem_gb, dev_arg, exp_name, exp_file in (
        (
            "NVIDIA H200 141GB HBM3e",
            141,
            "cuda:0",
            "NVIDIA H200 SXM 141GB",
            "nvidia-h200-sxm-141gb.yaml",
        ),
        (
            "NVIDIA H800 PCIe",
            80,
            0,
            "NVIDIA H800 PCIe 80GB",
            "nvidia-h800-pcie-80gb.yaml",
        ),
        ("NVIDIA H800", 80, 0, "NVIDIA H800 SXM 80GB", "nvidia-h800-sxm-80gb.yaml"),
    ):
        _set_gpu(gpu_name, mem_gb)
        prof, path = HardwareProfile.auto_discover(
            device=dev_arg, search_dirs=[repo_profiles]
        )
        assert prof.name == exp_name and path.name == exp_file

    _set_gpu("NVIDIA RTX 9999", 48)
    with pytest.raises(ValueError, match="--utilization-hardware-profile"):
        HardwareProfile.auto_discover(device=0, search_dirs=[repo_profiles])

    dup_dir = tmp_path / "dups"
    dup_dir.mkdir()
    src_yaml = (repo_profiles / "nvidia-h200-sxm-141gb.yaml").read_text()
    for fname in ("a.yaml", "b.yaml"):
        (dup_dir / fname).write_text(src_yaml)
    _set_gpu("NVIDIA H200", 141)
    with pytest.raises(ValueError, match="Multiple built-in hardware profiles"):
        HardwareProfile.auto_discover(device=0, search_dirs=[dup_dir])


def test_graph_capture_zero_in_graph_observer_nodes_and_zero_vram(
    tmp_path, monkeypatch
):
    hw = HardwareProfile.from_file(
        _hardware(tmp_path, compute={"bf16_tensor": 1e12}, hbm=1e12)
    )
    # Must NOT allocate any CUDA storage tensor when capture_integer_snapshots=False.
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("storage tensor must not be allocated")
        ),
    )
    cap = profile_cupti.GraphCapture(
        session=ProfileSession(
            run_id="zero-node", model_id="toy", rank=0, backend="none"
        ),
        costs=CostRegistry(),
        hardware=hw,
        capture_id="c1",
        graph_key=("default", 1),
        nodes=SimpleNamespace(node_types={}, snapshot=lambda: (1, set())),
        max_metadata_bytes=1 << 20,
        max_scopes=64,
        metadata={"run_id": "zero-node"},
        modules=[],
        capture_integer_snapshots=False,
    )
    assert (
        cap.storage is None and cap.used == 0 and cap.capture_integer_snapshots is False
    )

    reason = "graph_integer_snapshots_disabled_for_zero_idle_overhead"
    target: dict[str, object] = {}
    cap.snapshot_integer_values(
        torch.tensor([1, 2, 3], dtype=torch.int32), target, "ids"
    )
    assert target["ids"] is None and cap.used == 0 and cap.observer_nodes == set()
    assert cap.unavailable[-1]["reason"] == reason

    called = False

    def _producer():
        nonlocal called
        called = True
        return torch.tensor([1], dtype=torch.int64)

    cap.snapshot_integer_selection(_producer, target, {}, "summary")
    assert not called and target["summary"] is None and cap.observer_nodes == set()
    assert cap.unavailable[-1]["reason"] == reason


def test_cupti_async_export_atomic_replace_and_logging(tmp_path, monkeypatch, caplog):
    _mock_cupti(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hw = HardwareProfile.from_file(
        _hardware(tmp_path, compute={"bf16_tensor": 1e12}, hbm=1e12)
    )
    sess = profile_cupti.CuptiTimelineSession(
        run_id="atomic-test", rank=0, hardware=hw, costs=CostRegistry()
    )
    trace_path = tmp_path / "rank-0.w1.cupti.trace.json.gz"
    summary_path = tmp_path / "rank-0.w1.cupti-utilization.json"

    with caplog.at_level(logging.INFO, logger=profile_cupti.logger.name):
        sess.start()
        assert (
            sess.stop_and_export(
                trace_path=trace_path, summary_path=summary_path, async_export=True
            )
            is None
        )
        result = sess.wait_export()

    assert result is not None and trace_path.is_file() and summary_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert any(
        "Async CUPTI utilization export completed" in r.message for r in caplog.records
    )

    orig_summary = summary_path.read_text()
    sess.start()
    sess.stop_and_export(
        trace_path=trace_path, summary_path=summary_path, async_export=True
    )
    with pytest.raises(FileExistsError):
        sess.wait_export()
    assert summary_path.read_text() == orig_summary and not list(tmp_path.glob("*.tmp"))


def test_server_args_utilization_profiler_cli_and_validation():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--model-path",
            "dummy",
            "--enable-utilization-profiler",
            "--utilization-hardware-profile",
            "docs/hardware-profiles/nvidia-h200-sxm-141gb.yaml",
            "--utilization-profiler-ranks",
            "0",
            "--utilization-capture-graph-snapshots",
        ]
    )
    assert parsed.enable_utilization_profiler is True
    assert (
        parsed.utilization_hardware_profile
        == "docs/hardware-profiles/nvidia-h200-sxm-141gb.yaml"
    )
    assert parsed.utilization_profiler_ranks == [0]
    assert parsed.utilization_capture_graph_snapshots is True

    def _run_validate(**overrides):
        obj = SimpleNamespace(
            **{
                "enable_utilization_profiler": False,
                "utilization_hardware_profile": None,
                "utilization_profiler_ranks": None,
                "utilization_capture_graph_snapshots": False,
                "mapping": SimpleNamespace(world_size=4),
                **overrides,
            }
        )
        ServerArgs.validate_utilization_profiler(obj)

    _run_validate()
    _run_validate(enable_utilization_profiler=True)
    _run_validate(enable_utilization_profiler=True, utilization_profiler_ranks=[0, 2])
    for bad_kw, msg in (
        (
            {"utilization_hardware_profile": "hw.yaml"},
            "without --enable-utilization-profiler",
        ),
        ({"utilization_profiler_ranks": [0]}, "without --enable-utilization-profiler"),
        (
            {"utilization_capture_graph_snapshots": True},
            "without --enable-utilization-profiler",
        ),
        (
            {"enable_utilization_profiler": True, "utilization_profiler_ranks": [0, 0]},
            "distinct nonnegative integers",
        ),
        (
            {"enable_utilization_profiler": True, "utilization_profiler_ranks": [4]},
            "outside world_size",
        ),
    ):
        with pytest.raises(ValueError, match=msg):
            _run_validate(**bad_kw)


def test_runtime_utilization_profile_from_cli_and_dynamic_windows(
    tmp_path, monkeypatch
):
    _mock_cupti(monkeypatch)
    hw_path = _hardware(tmp_path, compute={"bf16_tensor": 1e12}, hbm=1e12)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    model = torch.nn.Module()
    model.model = _toy_model(lambda: torch.nn.Linear(4, 4))

    assert (
        RuntimeUtilizationProfile.from_cli(
            model=model,
            model_id="toy",
            rank=1,
            device="cuda:1",
            enforce_eager=False,
            hardware=str(hw_path),
        )
        is None
    )

    # Eager mode also uses the unified CUPTI backend (no second torch-utilization path).
    prof_eager = RuntimeUtilizationProfile.from_cli(
        model=model,
        model_id="toy",
        rank=0,
        device="cuda:0",
        enforce_eager=True,
        hardware=str(hw_path),
    )
    assert (
        prof_eager is not None
        and prof_eager.config.backend == "cupti"
        and prof_eager.graph_enabled is False
    )
    prof_eager.close()

    prof = RuntimeUtilizationProfile.from_cli(
        model=model,
        model_id="toy",
        rank=0,
        device="cuda:0",
        enforce_eager=False,
        hardware=str(hw_path),
    )
    assert prof is not None
    assert (
        prof.config.backend == "cupti"
        and prof.config.capture_graph_integer_snapshots is False
        and prof.config.async_export is True
        and prof.config.output_dir == ""
        and prof._layers_path == "model.layers"
    )

    def _assert_window_files(out_dir: Path, tag: str):
        for ext in (
            "config.json",
            "window.json",
            "cupti.trace.json.gz",
            "cupti-utilization.json",
        ):
            assert (out_dir / f"rank-0.{tag}.{ext}").is_file()

    # Window 1 -> bounded num_steps=2
    dir1 = tmp_path / "win1"
    prof.start_window(
        window_id="check1",
        output_dir=str(dir1),
        run_id="check1",
        start_step=1,
        num_steps=2,
    )
    assert prof.begin_step(step=10, request_ids=("a",), pool_indices=(0,)) is not None
    assert prof.begin_step(step=11, request_ids=("a",), pool_indices=(0,)) is not None
    assert prof.begin_step(step=12, request_ids=("a",), pool_indices=(0,)) is None
    rep1 = prof.stop_window(suffix="check1")
    prof.wait_export()
    assert rep1["run_id"] == "check1"
    _assert_window_files(dir1, "check1")

    # Window 2 -> unbounded (manual /stop_profile)
    dir2 = tmp_path / "win2"
    prof.start_window(
        window_id="check2",
        output_dir=str(dir2),
        run_id="check2",
        start_step=1,
        unbounded=True,
    )
    for step_idx in range(20, 25):
        assert (
            prof.begin_step(step=step_idx, request_ids=("b",), pool_indices=(1,))
            is not None
        )
    rep2 = prof.stop_window(suffix="check2")
    prof.wait_export()
    assert rep2["run_id"] == "check2" and rep2["num_steps"] is None
    _assert_window_files(dir2, "check2")
    prof.close()


def test_profiler_utilization_activity_and_torch_profiler_alternation(
    tmp_path, monkeypatch
):
    def _start_req(out_dir, activities, profile_id, **kw):
        return ProfileReq(
            type=ProfileReqType.START_PROFILE,
            output_dir=str(out_dir),
            activities=activities,
            profile_id=profile_id,
            **kw,
        )

    # 1. Refused without --enable-utilization-profiler
    prof_disabled, _ = _make_profiler(monkeypatch, enable_util=False)
    res = prof_disabled.profile(_start_req(tmp_path, ["UTILIZATION"], "no-flag"))
    assert not res.success and "--enable-utilization-profiler" in res.message

    # 2. Enabled with --enable-utilization-profiler: reject conflict & alternate with torch.profiler
    util_calls: list[tuple[str, dict]] = []

    class _FakeDevice:
        def __init__(self, backend: str | None):
            self._backend = backend

        def utilization_backend(self):
            return self._backend

        def start_utilization_window(self, **kwargs):
            util_calls.append(("start", kwargs))

        def stop_utilization_window(self, **kwargs):
            util_calls.append(("stop", kwargs))

        def abort_utilization_window(self):
            util_calls.append(("abort", {}))

    prof, _ = _make_profiler(monkeypatch, device=_FakeDevice("cupti"), enable_util=True)

    for bad in (
        ["UTILIZATION", "GPU"],
        ["UTILIZATION", "CPU"],
        ["UTILIZATION", "PROTON"],
    ):
        res = prof.profile(_start_req(tmp_path, bad, "bad"))
        assert not res.success and "cannot be combined" in res.message

    # Window 1: UTILIZATION (bounded num_steps=2, auto-stops after 2 forwards)
    out1 = str(tmp_path / "u1")
    res = prof.profile(_start_req(out1, ["UTILIZATION"], "win1", num_steps=2))
    assert res.success and prof.torch_profiler is None
    assert util_calls == [
        (
            "start",
            {
                "window_id": "win1",
                "output_dir": out1,
                "run_id": "win1",
                "start_step": 1,
                "num_steps": 2,
                "unbounded": False,
            },
        )
    ]
    prof.forward_ct = 1
    prof._profile_batch_predicate()
    assert prof.profile_in_progress
    prof.forward_ct = 2
    prof._profile_batch_predicate()
    assert not prof.profile_in_progress
    assert util_calls[-1] == ("stop", {"suffix": "win1"})

    # Window 2: native torch.profiler (CPU+GPU) without touching CUPTI utilization
    torch_events: list[str] = []

    class _FakeTorchProf:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            torch_events.append("torch_start")

        def stop(self):
            torch_events.append("torch_stop")

        def export_chrome_trace(self, path):
            torch_events.append(f"export:{path}")

    with (
        mock.patch.object(
            profiler_mod, "_all_thread_profile_config", return_value=None
        ),
        mock.patch.object(torch.profiler, "profile", side_effect=_FakeTorchProf),
    ):
        assert prof.profile(
            _start_req(tmp_path / "torch1", ["CPU", "GPU"], "t1")
        ).success
        assert len(util_calls) == 2
        assert prof.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE)).success
        assert len(util_calls) == 2 and torch_events[:2] == [
            "torch_start",
            "torch_stop",
        ]

    # Window 3: back to UTILIZATION with manual /stop_profile (unbounded=True)
    out3 = str(tmp_path / "u2")
    assert prof.profile(_start_req(out3, ["UTILIZATION"], "win2")).success
    assert util_calls[-1] == (
        "start",
        {
            "window_id": "win2",
            "output_dir": out3,
            "run_id": "win2",
            "start_step": 1,
            "num_steps": None,
            "unbounded": True,
        },
    )
    assert prof.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE)).success
    assert util_calls[-1] == ("stop", {"suffix": "win2"})

    # 3. Excluded peer rank (rank 1) in --enforce-eager stays symmetric in _profile_sync.
    prof_peer, peer_syncs = _make_profiler(
        monkeypatch,
        device=_FakeDevice(None),
        enable_util=True,
        enforce_eager=True,
        sync_size=2,
        tp_rank=1,
    )
    with mock.patch.object(
        profiler_mod, "_all_thread_profile_config", return_value=None
    ):
        assert prof_peer.profile(
            _start_req(tmp_path / "peer", ["UTILIZATION"], "p1")
        ).success
        assert prof_peer.torch_profiler is None
        assert prof_peer.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE)).success
    assert peer_syncs == [False, False]
