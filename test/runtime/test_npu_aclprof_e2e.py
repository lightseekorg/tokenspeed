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

"""Real Ascend NPU end-to-end verification for zero-idle aclprof + task-map profiling."""

from __future__ import annotations

import gzip
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

HAS_NPU = (
    torch_npu is not None
    and hasattr(torch, "npu")
    and bool(torch.npu.is_available())
)

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Requires a real Ascend NPU")


def _hardware_file_for_current_npu(tmp_path: Path) -> Path:
    name = str(torch.npu.get_device_name(0))
    props = torch.npu.get_device_properties(0)
    mem_gb = max(1, int(round(props.total_memory / (1024**3))))
    published = (
        Path(__file__).resolve().parents[2]
        / "docs/hardware-profiles/ascend-910b2c-64gb.yaml"
    )
    if name in {"Ascend910B2C", "Ascend910B2"} and published.is_file():
        return published
    # Schema v3 profile matching exact observed chip name & HBM capacity.
    cfg = {
        "schema_version": 3,
        "name": f"Huawei {name} {mem_gb}GB",
        "source": f"Runtime-matched Ascend NPU verification profile for {name}",
        "device": {
            "vendor": "Huawei",
            "sku": name,
            "form_factor": "Module",
            "memory_gb": mem_gb,
            "power_watts": 400,
            "partition": "full_device",
            "match_names": [name],
        },
        "units": {"compute": "FLOP/s", "hbm": "byte/s"},
        "hbm_bytes_per_second": 1.6e12,
        "bandwidth_source_id": "ascend-verify",
        "compute_flops_per_second": {
            "bf16_cube": 363.7248e12,
            "fp16_cube": 363.7248e12,
            "fp32_vector": 11.0592e12,
        },
        "compute_metadata": {
            "bf16_cube": {
                "precision": "bf16",
                "engine": "cube",
                "sparsity": "dense",
                "source_id": "ascend-verify",
                "published_value": 363.7248,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
            "fp16_cube": {
                "precision": "fp16",
                "engine": "cube",
                "sparsity": "dense",
                "source_id": "ascend-verify",
                "published_value": 363.7248,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
            "fp32_vector": {
                "precision": "fp32",
                "engine": "vector",
                "sparsity": "dense",
                "source_id": "ascend-verify",
                "published_value": 11.0592,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
        },
        "sources": [
            {
                "id": "ascend-verify",
                "title": f"Ascend {name} verification fixture",
                "url": "https://www.hiascend.com/hardware/product",
                "accessed": "2026-12-28",
            }
        ],
    }
    p = tmp_path / "ascend_runtime_hw.json"
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return p


def _bench_idle_graph_us(graph, *, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        graph.replay()
    torch.npu.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(samples)


def test_real_npu_zero_idle_aclprof_task_map_and_repeatable_windows(
    tmp_path, monkeypatch
):
    from tokenspeed_kernel.op_profile import (
        OpCost,
        OpProfile,
        profile_engine_contract,
        wrap_op_for_profiling,
    )
    from tokenspeed_kernel.registry import KernelSpec

    from tokenspeed.runtime.engine.io_struct import ProfileReq, ProfileReqType
    from tokenspeed.runtime.engine.profiler import Profiler
    from tokenspeed.runtime.execution.utilization_profile import (
        RuntimeUtilizationProfile,
    )

    d_model = 1024
    batch_tokens = 32

    @profile_engine_contract(compute_type="bf16_cube", contract_id="ascend.cube.mm.v1")
    def _mm_impl(x, w):
        return torch.matmul(x, w)

    @profile_engine_contract(
        compute_type="fp32_vector", contract_id="ascend.vec.silu.v1"
    )
    def _silu_impl(x):
        return torch.nn.functional.silu(x)

    mm_op = wrap_op_for_profiling(
        _mm_impl,
        spec=KernelSpec(
            name="ascend_bf16_mm",
            family="gemm",
            mode="bf16_dense",
            solution="ascend_cube_mm",
        ),
        profile=OpProfile(cost_rule="npu_e2e_bf16_mm.v1"),
    )
    silu_op = wrap_op_for_profiling(
        _silu_impl,
        spec=KernelSpec(
            name="ascend_silu",
            family="activation",
            mode="silu",
            solution="ascend_vec_silu",
        ),
        profile=OpProfile(cost_rule="npu_e2e_silu.v1"),
    )

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(
                torch.randn(d_model, d_model, device="npu:0", dtype=torch.bfloat16)
                * 0.02
            )
            self.w2 = torch.nn.Parameter(
                torch.randn(d_model, d_model, device="npu:0", dtype=torch.bfloat16)
                * 0.02
            )

        def forward(self, x):
            h = mm_op(x, self.w1)
            h = silu_op(h)
            return mm_op(h, self.w2)

    class _MiniNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Block(), _Block()])

        def configure_utilization_profile(self, costs, *, hbm_policy: str):
            del hbm_policy
            costs.register(
                "npu_e2e_bf16_mm.v1",
                lambda _op: OpCost(
                    useful_flops=2 * batch_tokens * d_model * d_model,
                    executed_flops=None,
                    logical_read_bytes=(batch_tokens * d_model + d_model * d_model) * 2,
                    logical_write_bytes=batch_tokens * d_model * 2,
                    estimated_hbm_bytes=(
                        2 * batch_tokens * d_model + d_model * d_model
                    )
                    * 2,
                    rule="npu_e2e_bf16_mm.v1",
                    assumptions=("logical_io_once",),
                    compute_type="bf16_cube",
                ),
                override=True,
            )
            costs.register(
                "npu_e2e_silu.v1",
                lambda _op: OpCost(
                    useful_flops=4 * batch_tokens * d_model,
                    executed_flops=None,
                    logical_read_bytes=batch_tokens * d_model * 2,
                    logical_write_bytes=batch_tokens * d_model * 2,
                    estimated_hbm_bytes=batch_tokens * d_model * 4,
                    rule="npu_e2e_silu.v1",
                    assumptions=("logical_io_once",),
                    compute_type="fp32_vector",
                ),
                override=True,
            )
            return {"model_fixture": "mini_2layer_bf16"}

        def forward(self, x):
            for ly in self.layers:
                x = ly(x)
            return x

    model = _MiniNet().eval()
    x_static = torch.randn(batch_tokens, d_model, device="npu:0", dtype=torch.bfloat16)
    hw_path = _hardware_file_for_current_npu(tmp_path)
    out_dir = tmp_path / "utilization"
    cfg_path = tmp_path / "timeline.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "real-npu-e2e",
                "output_dir": str(out_dir),
                "hardware": str(hw_path),
                "layers": "layers",
                "start_step": 1,
                "num_steps": 3,
                "max_scopes": 512,
                "hbm_policy": "logical_io_once",
                "backend": "npu_aclprof",
                "async_export": True,
                "allow_repeatable_windows": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    monkeypatch.setenv("TOKENSPEED_NPU_PROFILER_LEVEL", "Level1")
    monkeypatch.setenv("TOKENSPEED_NPU_AIC_METRICS", "PipeUtilization")

    profile = RuntimeUtilizationProfile.from_env(
        model=model,
        model_id="mini_2layer_bf16",
        rank=0,
        device="npu:0",
        enforce_eager=False,
        disable_prefill_graph=True,
        speculative=False,
    )
    assert profile is not None
    assert profile.needs_post_capture_calibration() is True

    # 1. Warmup + CLEAN NPUGraph capture (zero aclprof, zero MSTX, zero extra nodes).
    with torch.no_grad():
        for _ in range(3):
            _ = model(x_static)
        torch.npu.synchronize()

        profile.on_capture_begin()
        graph = torch.npu.NPUGraph()
        with profile.capture(graph_key=("default", 1), batch_size=1, query_width=batch_tokens):
            with torch.npu.graph(graph):
                y_static = model(x_static)
        profile.on_capture_complete()
        torch.npu.synchronize()
        assert y_static.shape == x_static.shape

    idle_pre_cal_us = _bench_idle_graph_us(graph)

    # 2. One-shot post-capture calibration -> builds NpuTaskMap & finalizes aclprof.
    with torch.no_grad():
        profile.calibrate_capture(
            graph_key=("default", 1),
            run_eager=lambda: model(x_static),
            replay_graph=graph.replay,
            synchronize=torch.npu.synchronize,
        )
    cap = profile._captures[("default", 1)]
    assert cap.task_map is not None
    assert cap.task_map.model_id != 4294967295
    assert cap.task_map.matched_graph_tasks >= 6
    assert cap.task_map.coverage >= 0.9
    assert cap.task_map.attribution_granularity == "op_and_layer"

    idle_post_cal_us = _bench_idle_graph_us(graph)
    print(
        f"\n[REAL_NPU] device={torch.npu.get_device_name(0)} "
        f"model_id={cap.task_map.model_id} "
        f"cal_matched={cap.task_map.matched_graph_tasks}/{cap.task_map.total_graph_tasks} "
        f"idle_pre_cal={idle_pre_cal_us:.2f}us idle_post_cal={idle_post_cal_us:.2f}us",
        flush=True,
    )

    # 3. Five repeatable hot start_window() -> mixed graph+eager -> stop_window() cycles!
    idle_after_windows: list[float] = []
    for w in range(1, 6):
        t_s = time.perf_counter()
        profile.start_window(window_id=f"w{w}")
        start_ms = (time.perf_counter() - t_s) * 1000.0

        with torch.no_grad():
            # 2 graph replay steps
            for r_idx in range(2):
                step = profile.begin_step(
                    step=w * 10 + r_idx, request_ids=(f"r{w}-{r_idx}",), pool_indices=(0,)
                )
                assert step is not None
                profile.current_step = step
                with profile.replay(
                    graph_key=("default", 1),
                    batch_size=1,
                    padded_batch_size=1,
                    query_width=batch_tokens,
                    query_shard=None,
                    seq_lens=torch.tensor([128], device="npu:0", dtype=torch.int32),
                ):
                    graph.replay()
                ev = torch.npu.Event()
                ev.record()
                step.bind_result_event(ev)
                ev.synchronize()
                step.device_results_ready(ev)
                profile.current_step = None

            # 1 eager step in the same active window
            e_step = profile.begin_step(
                step=w * 10 + 2, request_ids=(f"e{w}",), pool_indices=(0,)
            )
            assert e_step is not None
            profile.current_step = e_step
            with profile.eager(
                batch_size=1,
                input_tokens=batch_tokens,
                decode_query_width=None,
                query_sharded=False,
            ):
                _ = model(x_static)
            ev_e = torch.npu.Event()
            ev_e.record()
            e_step.bind_result_event(ev_e)
            ev_e.synchronize()
            e_step.device_results_ready(ev_e)
            profile.current_step = None

        t_e = time.perf_counter()
        profile.stop_window(suffix=f"w{w}")
        stop_ms = (time.perf_counter() - t_e) * 1000.0

        # Measure idle latency immediately after stop_window (while async export runs!).
        idle_us = _bench_idle_graph_us(graph)
        idle_after_windows.append(idle_us)
        summary = profile.wait_export()
        assert summary is not None
        assert summary["replays"] == 2
        assert summary["uncovered_kernel_count"] == 0

        graph_ops = [
            s
            for s in summary["scopes"]
            if s["kind"] == "op" and s.get("execution_mode") == "npu_graph_replay"
        ]
        eager_ops = [
            s
            for s in summary["scopes"]
            if s["kind"] == "op" and s.get("execution_mode") == "eager"
        ]
        assert len(graph_ops) == 12  # 2 replays * 6 ops
        assert len(eager_ops) == 6  # 1 eager step * 6 ops
        assert all(s["gpu_duration_ns"] > 0 and s["mfu"] > 0 for s in graph_ops)
        assert all(s["gpu_duration_ns"] > 0 and s["mfu"] > 0 for s in eager_ops)
        assert any(s.get("hardware_pmu") for s in graph_ops)

        trace_path = Path(summary["trace"])
        assert trace_path.is_file()
        with gzip.open(trace_path, "rt", encoding="utf-8") as fp:
            doc = json.load(fp)
        assert any(e.get("cat") == "tokenspeed" for e in doc["traceEvents"])

        print(
            f"[REAL_NPU] win={w} start={start_ms:.1f}ms stop_nonblock={stop_ms:.1f}ms "
            f"idle_us={idle_us:.2f} graph_op0_us={graph_ops[0]['gpu_duration_ns']/1e3:.2f} "
            f"mfu={graph_ops[0]['mfu']*100:.2f}% pmu={graph_ops[0].get('hardware_pmu')}",
            flush=True,
        )

    profile.close()

    # Verify zero idle regression across 5 hot windows (within 15% measurement jitter).
    median_after = statistics.median(idle_after_windows)
    ratio = median_after / max(idle_pre_cal_us, 1e-6)
    print(
        f"[REAL_NPU] IDLE_SUMMARY pre_cal={idle_pre_cal_us:.2f}us "
        f"post_cal={idle_post_cal_us:.2f}us median_after_5win={median_after:.2f}us "
        f"ratio={ratio:.4f}",
        flush=True,
    )
    assert 0.85 <= ratio <= 1.15, (
        f"Idle graph latency drifted after profiling: pre={idle_pre_cal_us:.2f}us "
        f"after={median_after:.2f}us (ratio={ratio:.3f})"
    )

    # 4. Also verify standalone Profiler (/start_profile -> /stop_profile without timeline config).
    monkeypatch.delenv("TOKENSPEED_TIMELINE_CONFIG", raising=False)
    standalone_dir = tmp_path / "standalone_prof"
    handler = Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=None,
        attn_mapping=SimpleNamespace(tp_rank=0, has_dp=False, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )
    req = ProfileReq(
        type=ProfileReqType.START_PROFILE,
        output_dir=str(standalone_dir),
        activities=["CPU", "NPU"],
        profile_id="standalone-npu",
    )
    assert handler.profile(req).success is True
    with torch.no_grad():
        graph.replay()
    t_s = time.perf_counter()
    stop_res = handler.stop_profile()
    standalone_stop_ms = (time.perf_counter() - t_s) * 1000.0
    assert stop_res.success is True
    for t in handler._npu_analyse_threads:
        t.join(timeout=120)
    kcsvs = list(standalone_dir.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
    assert len(kcsvs) == 1, f"Expected parsed kernel_details.csv under {standalone_dir}"
    print(
        f"[REAL_NPU] STANDALONE /start_profile -> /stop_profile OK "
        f"stop_nonblock={standalone_stop_ms:.1f}ms csv={kcsvs[0]}",
        flush=True,
    )
