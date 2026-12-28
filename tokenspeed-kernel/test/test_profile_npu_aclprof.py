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

"""Unit tests for zero-idle Ascend NPU aclprof + static task-map profiling."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.op_profile import (
    CostRegistry,
    OpCost,
    OpProfile,
    ProfileSession,
    profile_engine_contract,
    wrap_op_for_profiling,
)
from tokenspeed_kernel.profile_npu_aclprof import (
    CAL_EAGER_MARKER,
    CAL_REPLAY_MARKER,
    EAGER_MODEL_ID,
    REPLAY_MARKER_PREFIX,
    NpuAclprofTimelineSession,
    attribute_eager_kernels,
    build_npu_task_map,
    normalize_npu_kernel_name,
    parse_ascend_profiler_output,
    segment_graph_replays,
)
from tokenspeed_kernel.profile_utilization import HardwareProfile
from tokenspeed_kernel.registry import KernelSpec
from tokenspeed_kernel.timeline_backend import (
    EagerTimelineBackend,
    TimelineBackend,
    get_timeline_backend,
)


def _ascend_hardware() -> HardwareProfile:
    return HardwareProfile(
        schema_version=3,
        name="Huawei Ascend 910B2C 64GB (Test Fixture)",
        source="Synthetic test peaks for Ascend 910B2C unit tests",
        device={
            "vendor": "Huawei",
            "sku": "Ascend910B2C",
            "form_factor": "Module",
            "memory_gb": 64,
            "power_watts": 400,
            "partition": "full_device",
            "match_names": ["Ascend910B2C"],
        },
        units={"compute": "FLOP/s", "hbm": "byte/s"},
        hbm_bytes_per_second=1.6e12,
        bandwidth_source_id="ascend-spec",
        compute_flops_per_second={
            "bf16_cube": 353.89e12,
            "fp16_cube": 353.89e12,
            "fp32_vector": 20.0e12,
        },
        compute_metadata={
            "bf16_cube": {
                "precision": "bf16",
                "engine": "cube",
                "sparsity": "dense",
                "source_id": "ascend-spec",
                "published_value": 353.89,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
            "fp16_cube": {
                "precision": "fp16",
                "engine": "cube",
                "sparsity": "dense",
                "source_id": "ascend-spec",
                "published_value": 353.89,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
            "fp32_vector": {
                "precision": "fp32",
                "engine": "vector",
                "sparsity": "dense",
                "source_id": "ascend-spec",
                "published_value": 20.0,
                "published_unit": "TFLOP/s",
                "published_sparsity": "dense",
                "dense_conversion_factor": 1,
            },
        },
        sources=[
            {
                "id": "ascend-spec",
                "title": "Ascend 910B2C Technical Specification",
                "url": "https://www.hiascend.com/hardware/product",
                "accessed": "2026-12-28",
            }
        ],
    )


def _write_ascend_output(
    root: Path,
    *,
    kernel_rows: list[dict[str, str]],
    trace_events: list[dict],
) -> Path:
    out_dir = root / "ASCEND_PROFILER_OUTPUT"
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Device_id",
        "Model ID",
        "Task ID",
        "Stream ID",
        "Name",
        "Type",
        "OP State",
        "Accelerator Core",
        "Start Time(us)",
        "Duration(us)",
        "Input Shapes",
        "aic_mac_ratio",
        "aic_mte2_ratio",
        "aiv_vec_ratio",
        "aiv_mte2_ratio",
        "cube_utilization(%)",
        "aic_total_cycles",
        "aiv_total_cycles",
    ]
    with (out_dir / "kernel_details.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in kernel_rows:
            writer.writerow({k: row.get(k, "0") for k in fieldnames})
    (out_dir / "trace_view.json").write_text(
        json.dumps(trace_events), encoding="utf-8"
    )
    return out_dir


def _make_mini_model_and_costs():
    costs = CostRegistry()
    costs.register(
        "test_cube_gemm.v1",
        lambda op: OpCost(
            useful_flops=2 * 32 * 1024 * 1024,
            executed_flops=None,
            logical_read_bytes=32 * 1024 * 2 + 1024 * 1024 * 2,
            logical_write_bytes=32 * 1024 * 2,
            estimated_hbm_bytes=32 * 1024 * 2 * 2 + 1024 * 1024 * 2,
            rule="test_cube_gemm.v1",
            assumptions=("logical_io_once",),
            compute_type="bf16_cube",
        ),
        override=True,
    )
    costs.register(
        "test_vec_silu.v1",
        lambda op: OpCost(
            useful_flops=4 * 32 * 1024,
            executed_flops=None,
            logical_read_bytes=32 * 1024 * 2,
            logical_write_bytes=32 * 1024 * 2,
            estimated_hbm_bytes=32 * 1024 * 4,
            rule="test_vec_silu.v1",
            assumptions=("logical_io_once",),
            compute_type="fp32_vector",
        ),
        override=True,
    )

    @profile_engine_contract(compute_type="bf16_cube", contract_id="ascend.mm.v1")
    def _gemm_impl(x, w):
        return x @ w

    @profile_engine_contract(compute_type="fp32_vector", contract_id="ascend.silu.v1")
    def _silu_impl(x):
        return torch.nn.functional.silu(x)

    gemm_op = wrap_op_for_profiling(
        _gemm_impl,
        spec=KernelSpec(
            name="ascend_gemm",
            family="gemm",
            mode="dense",
            solution="ascend_cube_mm",
        ),
        profile=OpProfile(cost_rule="test_cube_gemm.v1"),
    )
    silu_op = wrap_op_for_profiling(
        _silu_impl,
        spec=KernelSpec(
            name="ascend_silu",
            family="activation",
            mode="silu",
            solution="ascend_vec_silu",
        ),
        profile=OpProfile(cost_rule="test_vec_silu.v1"),
    )

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.ones(16, 16))
            self.w2 = torch.nn.Parameter(torch.ones(16, 16))

        def forward(self, x):
            h = gemm_op(x, self.w1)
            h = silu_op(h)
            return gemm_op(h, self.w2)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer()])

        def forward(self, x):
            for ly in self.layers:
                x = ly(x)
            return x

    return _Model().eval(), costs


def test_npu_aclprof_backend_registered_and_protocols():
    spec = get_timeline_backend("npu_aclprof")
    assert spec is not None
    assert spec.supported_devices == ("npu",)
    assert spec.supports_graph is True
    assert spec.requires_eager is False
    assert spec.factory is not None

    sess = spec.factory(
        run_id="r",
        rank=0,
        hardware=_ascend_hardware(),
        costs=CostRegistry(),
    )
    assert isinstance(sess, TimelineBackend)
    assert isinstance(sess, EagerTimelineBackend)


def test_normalize_hcom_replay_suffix():
    assert (
        normalize_npu_kernel_name("hcom_allGather__109_0_1")
        == "hcom_allGather__109_0"
    )
    assert (
        normalize_npu_kernel_name("hcom_allGather__109_0_8")
        == "hcom_allGather__109_0"
    )
    assert (
        normalize_npu_kernel_name("aclnnMegaGmoe_MegaGmoeW8AiCore_MegaGmoeW8")
        == "aclnnMegaGmoe_MegaGmoeW8AiCore_MegaGmoeW8"
    )


def test_parse_ascend_output_preserves_ns_precision_and_segments_replays(tmp_path):
    # Matches real 910C CSV formatting: trailing \t on 16-digit microsecond epoch
    # timestamps, Model ID=4 across 2 replays, and N/A hcom summary rows.
    base_us = 1798381204066774
    kernel_rows = [
        # Replay 0 (Model ID 4)
        {
            "Device_id": "0",
            "Model ID": "4",
            "Task ID": "0",
            "Stream ID": "45",
            "Name": "aclnnAddmm_MatMulV3",
            "Type": "MatMulV3",
            "OP State": "static",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{base_us}.484\t",
            "Duration(us)": "24.000",
            "aic_mac_ratio": "0.65",
            "cube_utilization(%)": "65.0",
        },
        {
            "Device_id": "0",
            "Model ID": "4",
            "Task ID": "N/A",
            "Stream ID": "N/A",
            "Name": "hcom_allGather__109_0_1",
            "Type": "hcom_allGather_",
            "OP State": "N/A",
            "Accelerator Core": "N/A",
            "Start Time(us)": f"{base_us + 25}.000\t",
            "Duration(us)": "28.840",
        },
        {
            "Device_id": "0",
            "Model ID": "4",
            "Task ID": "1",
            "Stream ID": "46",
            "Name": "AivKernel",
            "Type": "hcom_allGather_",
            "OP State": "static",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{base_us + 25}.000\t",
            "Duration(us)": "28.840",
            "aiv_vec_ratio": "0.22",
        },
        # Replay 1 (Model ID 4, same Task IDs)
        {
            "Device_id": "0",
            "Model ID": "4",
            "Task ID": "0",
            "Stream ID": "45",
            "Name": "aclnnAddmm_MatMulV3",
            "Type": "MatMulV3",
            "OP State": "static",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{base_us + 500}.123\t",
            "Duration(us)": "25.000",
            "aic_mac_ratio": "0.66",
            "cube_utilization(%)": "66.0",
        },
        {
            "Device_id": "0",
            "Model ID": "4",
            "Task ID": "1",
            "Stream ID": "46",
            "Name": "AivKernel",
            "Type": "hcom_allGather_",
            "OP State": "static",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{base_us + 526}.000\t",
            "Duration(us)": "29.000",
            "aiv_vec_ratio": "0.24",
        },
    ]
    trace_events = [
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": f"{REPLAY_MARKER_PREFIX}1",
            "pid": 100,
            "tid": 200,
            "ts": f"{base_us - 10}.000",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclmdlRIExecuteAsync",
            "pid": 100,
            "tid": 200,
            "ts": f"{base_us - 5}.000",
            "dur": 7.0,
            "args": {"Thread Id": 200, "connection_id": 1001},
        },
        {
            "ph": "X",
            "name": "MODEL_EXECUTE",
            "pid": 0,
            "tid": 7,
            "ts": f"{base_us}.000",
            "dur": 5.0,
            "args": {
                "Model Id": 4,
                "Task Type": "MODEL_EXECUTE",
                "Physic Stream Id": 7,
                "Task Id": 42838,
                "connection_id": 1001,
            },
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": f"{REPLAY_MARKER_PREFIX}2",
            "pid": 100,
            "tid": 200,
            "ts": f"{base_us + 490}.000",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclmdlRIExecuteAsync",
            "pid": 100,
            "tid": 200,
            "ts": f"{base_us + 495}.000",
            "dur": 7.0,
            "args": {"Thread Id": 200, "connection_id": 1002},
        },
        {
            "ph": "X",
            "name": "MODEL_EXECUTE",
            "pid": 0,
            "tid": 7,
            "ts": f"{base_us + 500}.000",
            "dur": 5.0,
            "args": {
                "Model Id": 4,
                "Task Type": "MODEL_EXECUTE",
                "Physic Stream Id": 7,
                "Task Id": 42908,
                "connection_id": 1002,
            },
        },
    ]
    out_dir = _write_ascend_output(
        tmp_path, kernel_rows=kernel_rows, trace_events=trace_events
    )
    parsed = parse_ascend_profiler_output(out_dir)

    assert len(parsed.kernels) == 4
    assert len(parsed.summary_comm_rows) == 1
    # Exact nanosecond precision preserved (1798381204066774484 ns).
    assert parsed.kernels[0].start_ns == 1798381204066774484
    assert parsed.kernels[0].hardware_pmu["aic_mac_ratio"] == pytest.approx(0.65)

    chunks = segment_graph_replays(parsed, model_id=4)
    assert len(chunks) == 2
    assert [len(b) for _, b in chunks] == [2, 2]
    assert chunks[0][0].connection_id == 1001
    assert chunks[1][0].connection_id == 1002


def test_end_to_end_calibration_task_map_and_repeatable_windows(tmp_path):
    """Verify capture (0 aclprof) -> 1-shot calibration -> 3 repeatable windows."""
    model, costs = _make_mini_model_and_costs()
    hw = _ascend_hardware()
    x = torch.ones(4, 16)

    # Track every aclprof start/stop cycle to verify zero profiler activity during capture.
    profiler_events: list[str] = []
    window_idx = {"n": 0}

    class _FakeAscendProfiler:
        def __init__(self, raw_dir: Path, worker_name: str, **kwargs):
            self.raw_dir = raw_dir
            self.worker_name = worker_name
            self.prof_if = SimpleNamespace(
                prof_path=str(raw_dir / f"{worker_name}_ascend_pt")
            )

        def start(self):
            profiler_events.append(f"start:{self.worker_name}")
            Path(self.prof_if.prof_path).mkdir(parents=True, exist_ok=True)

        def stop(self):
            profiler_events.append(f"stop:{self.worker_name}")

    def _fake_factory(*, raw_dir, worker_name, profiler_level, aic_metrics):
        return _FakeAscendProfiler(raw_dir, worker_name)

    # Capture op labels dynamically once capture completes.
    captured_op_labels: list[str] = []

    def _fake_analyse(raw_pt_dir: Path) -> Path:
        t0 = 1_000_000  # us
        if "cal-" in raw_pt_dir.name:
            # Build calibration trace containing 1x eager (with record_function ->
            # connection_id) and 1x NPUGraph replay (Model ID = 7, Task IDs 0..2).
            op0, op1, op2 = captured_op_labels
            krows = [
                # Eager kernels
                {
                    "Device_id": "0",
                    "Model ID": str(EAGER_MODEL_ID),
                    "Task ID": "100",
                    "Stream ID": "7",
                    "Name": "aclnnMatmul_MatMulV3",
                    "Type": "MatMulV3",
                    "OP State": "dynamic",
                    "Accelerator Core": "AI_CORE",
                    "Start Time(us)": f"{t0 + 10}.000",
                    "Duration(us)": "50.0",
                    "aic_mac_ratio": "0.50",
                },
                {
                    "Device_id": "0",
                    "Model ID": str(EAGER_MODEL_ID),
                    "Task ID": "101",
                    "Stream ID": "7",
                    "Name": "aclnnSilu_SiluAiCore",
                    "Type": "Silu",
                    "OP State": "dynamic",
                    "Accelerator Core": "AI_VECTOR_CORE",
                    "Start Time(us)": f"{t0 + 70}.000",
                    "Duration(us)": "10.0",
                    "aiv_vec_ratio": "0.35",
                },
                {
                    "Device_id": "0",
                    "Model ID": str(EAGER_MODEL_ID),
                    "Task ID": "102",
                    "Stream ID": "7",
                    "Name": "aclnnMatmul_MatMulV3",
                    "Type": "MatMulV3",
                    "OP State": "dynamic",
                    "Accelerator Core": "AI_CORE",
                    "Start Time(us)": f"{t0 + 90}.000",
                    "Duration(us)": "55.0",
                    "aic_mac_ratio": "0.52",
                },
                # Graph replay kernels (Model ID = 7)
                {
                    "Device_id": "0",
                    "Model ID": "7",
                    "Task ID": "0",
                    "Stream ID": "45",
                    "Name": "aclnnMatmul_MatMulV3",
                    "Type": "MatMulV3",
                    "OP State": "static",
                    "Accelerator Core": "AI_CORE",
                    "Start Time(us)": f"{t0 + 300}.000",
                    "Duration(us)": "48.0",
                    "aic_mac_ratio": "0.54",
                },
                {
                    "Device_id": "0",
                    "Model ID": "7",
                    "Task ID": "1",
                    "Stream ID": "45",
                    "Name": "aclnnSilu_SiluAiCore",
                    "Type": "Silu",
                    "OP State": "static",
                    "Accelerator Core": "AI_VECTOR_CORE",
                    "Start Time(us)": f"{t0 + 350}.000",
                    "Duration(us)": "9.5",
                    "aiv_vec_ratio": "0.38",
                },
                {
                    "Device_id": "0",
                    "Model ID": "7",
                    "Task ID": "2",
                    "Stream ID": "45",
                    "Name": "aclnnMatmul_MatMulV3",
                    "Type": "MatMulV3",
                    "OP State": "static",
                    "Accelerator Core": "AI_CORE",
                    "Start Time(us)": f"{t0 + 362}.000",
                    "Duration(us)": "51.0",
                    "aic_mac_ratio": "0.56",
                },
            ]
            tevs = [
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": CAL_EAGER_MARKER,
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0}.0",
                    "dur": 200.0,
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": op0,
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 5}.0",
                    "dur": 20.0,
                },
                {
                    "ph": "X",
                    "name": "AscendCL@aclrtLaunchKernel",
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 8}.0",
                    "dur": 2.0,
                    "args": {"Thread Id": 10, "connection_id": 501},
                },
                {
                    "ph": "X",
                    "name": "aclnnMatmul_MatMulV3",
                    "pid": 0,
                    "tid": 7,
                    "ts": f"{t0 + 10}.0",
                    "dur": 50.0,
                    "args": {
                        "Model Id": EAGER_MODEL_ID,
                        "Task Type": "AI_CORE",
                        "Physic Stream Id": 7,
                        "Task Id": 100,
                        "connection_id": 501,
                    },
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": op1,
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 30}.0",
                    "dur": 20.0,
                },
                {
                    "ph": "X",
                    "name": "AscendCL@aclrtLaunchKernel",
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 35}.0",
                    "dur": 2.0,
                    "args": {"Thread Id": 10, "connection_id": 502},
                },
                {
                    "ph": "X",
                    "name": "aclnnSilu_SiluAiCore",
                    "pid": 0,
                    "tid": 7,
                    "ts": f"{t0 + 70}.0",
                    "dur": 10.0,
                    "args": {
                        "Model Id": EAGER_MODEL_ID,
                        "Task Type": "AI_VECTOR_CORE",
                        "Physic Stream Id": 7,
                        "Task Id": 101,
                        "connection_id": 502,
                    },
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": op2,
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 55}.0",
                    "dur": 20.0,
                },
                {
                    "ph": "X",
                    "name": "AscendCL@aclrtLaunchKernel",
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 60}.0",
                    "dur": 2.0,
                    "args": {"Thread Id": 10, "connection_id": 503},
                },
                {
                    "ph": "X",
                    "name": "aclnnMatmul_MatMulV3",
                    "pid": 0,
                    "tid": 7,
                    "ts": f"{t0 + 90}.0",
                    "dur": 55.0,
                    "args": {
                        "Model Id": EAGER_MODEL_ID,
                        "Task Type": "AI_CORE",
                        "Physic Stream Id": 7,
                        "Task Id": 102,
                        "connection_id": 503,
                    },
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": CAL_REPLAY_MARKER,
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 290}.0",
                    "dur": 20.0,
                },
                {
                    "ph": "X",
                    "name": "AscendCL@aclmdlRIExecuteAsync",
                    "pid": 1,
                    "tid": 10,
                    "ts": f"{t0 + 295}.0",
                    "dur": 5.0,
                    "args": {"Thread Id": 10, "connection_id": 601},
                },
                {
                    "ph": "X",
                    "name": "MODEL_EXECUTE",
                    "pid": 0,
                    "tid": 7,
                    "ts": f"{t0 + 300}.0",
                    "dur": 4.0,
                    "args": {
                        "Model Id": 7,
                        "Task Type": "MODEL_EXECUTE",
                        "Physic Stream Id": 7,
                        "Task Id": 10,
                        "connection_id": 601,
                    },
                },
            ]
            return _write_ascend_output(raw_pt_dir, kernel_rows=krows, trace_events=tevs)

        # Active window trace: 1 graph replay (Model ID = 7).
        window_idx["n"] += 1
        ext_id = window_idx["n"]
        krows = [
            {
                "Device_id": "0",
                "Model ID": "7",
                "Task ID": "0",
                "Stream ID": "45",
                "Name": "aclnnMatmul_MatMulV3",
                "Type": "MatMulV3",
                "OP State": "static",
                "Accelerator Core": "AI_CORE",
                "Start Time(us)": f"{t0 + 100}.000",
                "Duration(us)": "40.0",
                "aic_mac_ratio": "0.70",
                "cube_utilization(%)": "70.0",
            },
            {
                "Device_id": "0",
                "Model ID": "7",
                "Task ID": "1",
                "Stream ID": "45",
                "Name": "aclnnSilu_SiluAiCore",
                "Type": "Silu",
                "OP State": "static",
                "Accelerator Core": "AI_VECTOR_CORE",
                "Start Time(us)": f"{t0 + 142}.000",
                "Duration(us)": "8.0",
                "aiv_vec_ratio": "0.45",
            },
            {
                "Device_id": "0",
                "Model ID": "7",
                "Task ID": "2",
                "Stream ID": "45",
                "Name": "aclnnMatmul_MatMulV3",
                "Type": "MatMulV3",
                "OP State": "static",
                "Accelerator Core": "AI_CORE",
                "Start Time(us)": f"{t0 + 152}.000",
                "Duration(us)": "42.0",
                "aic_mac_ratio": "0.72",
                "cube_utilization(%)": "72.0",
            },
        ]
        tevs = [
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": f"{REPLAY_MARKER_PREFIX}{ext_id}",
                "pid": 1,
                "tid": 10,
                "ts": f"{t0 + 90}.0",
                "dur": 15.0,
            },
            {
                "ph": "X",
                "name": "AscendCL@aclmdlRIExecuteAsync",
                "pid": 1,
                "tid": 10,
                "ts": f"{t0 + 95}.0",
                "dur": 4.0,
                "args": {"Thread Id": 10, "connection_id": 700 + ext_id},
            },
            {
                "ph": "X",
                "name": "MODEL_EXECUTE",
                "pid": 0,
                "tid": 7,
                "ts": f"{t0 + 100}.0",
                "dur": 3.0,
                "args": {
                    "Model Id": 7,
                    "Task Type": "MODEL_EXECUTE",
                    "Physic Stream Id": 7,
                    "Task Id": 20,
                    "connection_id": 700 + ext_id,
                },
            },
        ]
        return _write_ascend_output(raw_pt_dir, kernel_rows=krows, trace_events=tevs)

    sess = NpuAclprofTimelineSession(
        run_id="npu-test",
        rank=0,
        hardware=hw,
        costs=costs,
        output_dir=tmp_path,
        profiler_factory=_fake_factory,
        analyse_fn=_fake_analyse,
    )

    # 1. Capture phase: strictly zero aclprof start/stop calls!
    sess.on_capture_begin()
    modules = [(model, None, "_Model"), (model.layers[0], 0, "layers.0")]
    cap = sess.make_capture(
        session=ProfileSession(
            run_id="npu-test:c1", model_id="m", rank=0, backend="none"
        ),
        costs=costs,
        hardware=hw,
        capture_id="npu-test:r0:c1",
        graph_key=("default", 4),
        max_metadata_bytes=1 << 20,
        max_scopes=256,
        metadata={"logical_batch": 4},
        modules=modules,
    )
    with cap:
        model(x)
    sess.on_capture_complete()
    assert profiler_events == [], "Capture must never activate aclprof"
    assert cap.used == 0 and cap.storage is None
    assert cap.report is not None and len(cap.report["ops"]) == 3
    captured_op_labels[:] = [op["trace_label"] for op in cap.report["ops"]]

    # 2. One-shot post-capture calibration -> static NpuTaskMap + aclprof finalized.
    tmap = sess.calibrate_graph(
        cap,
        run_eager=lambda: model(x),
        replay_graph=lambda: model(x),
        synchronize=lambda: None,
    )
    assert profiler_events == ["start:cal-r0", "stop:cal-r0"]
    assert tmap.model_id == 7
    assert tmap.coverage == pytest.approx(1.0)
    assert tmap.attribution_granularity == "op_and_layer"
    assert tmap.task_to_op[(7, 45, 0)] == captured_op_labels[0]
    assert tmap.task_to_op[(7, 45, 1)] == captured_op_labels[1]
    assert tmap.task_to_op[(7, 45, 2)] == captured_op_labels[2]

    # 3. Idle replay_scope is a pure no-op.
    with sess.replay_scope(step_id="idle", iter_id=1, capture=cap):
        pass
    assert len(profiler_events) == 2

    # 4. Three repeatable hot /start_profile -> /stop_profile windows (including async_export).
    for w in range(1, 4):
        sess.start()
        with sess.replay_scope(
            step_id=f"step-{w}",
            iter_id=10 + w,
            capture=cap,
            geometry={"batch_size": 4, "padded_batch_size": 4, "query_width": 1},
            seq_lens=torch.tensor([128, 256, 512, 64], dtype=torch.int32),
        ):
            pass
        trace_p = tmp_path / f"rank-0.w{w}.npu_aclprof.trace.json.gz"
        sum_p = tmp_path / f"rank-0.w{w}.npu_aclprof-utilization.json"
        if w == 2:
            assert (
                sess.stop_and_export(
                    trace_path=trace_p, summary_path=sum_p, async_export=True
                )
                is None
            )
            summary = sess.wait_export()
        else:
            summary = sess.stop_and_export(
                trace_path=trace_p, summary_path=sum_p, async_export=False
            )

        assert summary is not None
        assert summary["schema"] == "tokenspeed.npu_aclprof_utilization/v1"
        assert summary["replays"] == 1
        assert summary["uncovered_kernel_count"] == 0
        assert trace_p.is_file() and sum_p.is_file()
        with gzip.open(trace_p, "rt", encoding="utf-8") as fp:
            trace_doc = json.load(fp)
        ts_evs = [
            e for e in trace_doc["traceEvents"] if e.get("cat") == "tokenspeed"
        ]
        # 3 ops + 1 layer + 1 root model = 5 attributed scopes
        assert len(ts_evs) == 5

        op_rows = [s for s in summary["scopes"] if s["kind"] == "op"]
        assert len(op_rows) == 3
        # Check MFU, Est.MBU, and hardware_pmu populated from kernel_details.csv!
        assert op_rows[0]["gpu_duration_ns"] == pytest.approx(40_000.0)
        assert op_rows[0]["mfu"] > 0
        assert op_rows[0]["estimated_mbu"] > 0
        assert op_rows[0]["hardware_pmu"]["aic_mac_ratio"] == pytest.approx(0.70)
        assert op_rows[1]["gpu_duration_ns"] == pytest.approx(8_000.0)
        assert op_rows[1]["hardware_pmu"]["aiv_vec_ratio"] == pytest.approx(0.45)

    assert profiler_events == [
        "start:cal-r0",
        "stop:cal-r0",
        "start:win-r0-w1",
        "stop:win-r0-w1",
        "start:win-r0-w2",
        "stop:win-r0-w2",
        "start:win-r0-w3",
        "stop:win-r0-w3",
    ]


def test_build_npu_task_map_degrades_to_layer_only_when_fused(tmp_path):
    """If graph fusion merges multiple ops into an unrecognized mega-kernel, degrade cleanly."""
    t0 = 2_000_000
    capture_report = {
        "ops": [
            {"trace_label": "op:0"},
            {"trace_label": "op:1"},
            {"trace_label": "op:2"},
        ],
        "layers": [{"trace_label": "layer:0", "layer_id": 0}],
    }
    krows = [
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "1",
            "Stream ID": "7",
            "Name": "MatMulV3",
            "Type": "MatMulV3",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{t0 + 10}.0",
            "Duration(us)": "10.0",
        },
        {
            "Device_id": "0",
            "Model ID": "9",
            "Task ID": "0",
            "Stream ID": "45",
            "Name": "MegaFusedDecoderBlock",
            "Type": "MegaFused",
            "OP State": "static",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 200}.0",
            "Duration(us)": "80.0",
        },
    ]
    tevs = [
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:0",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 5}.0",
            "dur": 20.0,
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=krows, trace_events=tevs)
    parsed = parse_ascend_profiler_output(out_dir)
    tmap = build_npu_task_map(capture_report, parsed, eager_marker=None, replay_marker=None)
    assert tmap.model_id == 9
    assert tmap.matched_graph_tasks == 0
    assert tmap.attribution_granularity == "layer_only"


def test_async_npu_flow_links_user_annotation_across_acl_thread(tmp_path):
    """When TASK_QUEUE_ENABLE=1 runs AscendCL on a background thread (tid=99),
    async_npu (torch_to_npu) links user_annotation scopes on tid=10 to the device task."""
    t0 = 1798381205000000
    krows = [
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "1",
            "Stream ID": "7",
            "Name": "aclnnMatmul_MatMulCommon_MatMulV2",
            "Type": "MatMulV2",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{t0 + 50}.000\t",
            "Duration(us)": "18.5",
        }
    ]
    tevs = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": CAL_EAGER_MARKER,
            "pid": 100,
            "tid": 10,
            "ts": f"{t0}.000",
            "dur": 40.0,
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "tokenspeed.op.v1:layer0.mm",
            "pid": 100,
            "tid": 10,
            "ts": f"{t0 + 5}.000",
            "dur": 20.0,
        },
        {
            "ph": "s",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": 90001,
            "pid": 100,
            "tid": 10,
            "ts": f"{t0 + 10}.000",
        },
        {
            "ph": "X",
            "name": "Node@launch",
            "pid": 200,
            "tid": 99,  # Background ACL dispatch thread != Python thread 10
            "ts": f"{t0 + 15}.000",
            "dur": 3.0,
            "args": {"Thread Id": 99, "connection_id": 4242},
        },
        {
            "ph": "f",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": 90001,
            "pid": 300,
            "tid": 7,
            "ts": f"{t0 + 50}.000",
        },
        {
            "ph": "X",
            "name": "aclnnMatmul_MatMulCommon_MatMulV2",
            "pid": 300,
            "tid": 7,
            "ts": f"{t0 + 50}.000",
            "dur": 18.5,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CORE",
                "Physic Stream Id": 7,
                "Task Id": 1,
                "connection_id": 4242,
            },
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=krows, trace_events=tevs)
    parsed = parse_ascend_profiler_output(out_dir)
    attrib = attribute_eager_kernels(
        parsed,
        {"tokenspeed.op.v1:layer0.mm"},
        enclosing_marker=CAL_EAGER_MARKER,
    )
    assert list(attrib.keys()) == ["tokenspeed.op.v1:layer0.mm"]
    assert len(attrib["tokenspeed.op.v1:layer0.mm"]) == 1
    assert attrib["tokenspeed.op.v1:layer0.mm"][0].op_type == "MatMulV2"


def test_published_ascend_910b2c_hardware_profile_validates(monkeypatch):
    yaml_path = (
        Path(__file__).resolve().parents[2]
        / "docs/hardware-profiles/ascend-910b2c-64gb.yaml"
    )
    hw = HardwareProfile.from_file(yaml_path)
    assert hw.schema_version == 3
    assert hw.device["vendor"] == "Huawei"
    assert hw.hbm_bytes_per_second == pytest.approx(1.6e12)
    assert hw.compute_flops_per_second["bf16_cube"] == pytest.approx(363.7248e12)

    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _d: SimpleNamespace(
            name="Ascend910B2C", total_memory=64 * 1024**3
        ),
        get_device_name=lambda _d: "Ascend910B2C",
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    validated = hw.validate_runtime_device("npu:0")
    assert validated.selection["status"] == "explicit_selection_checked"
    assert validated.selection["observed"]["name"] == "Ascend910B2C"
