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


def test_custom_ascendc_graph_tasks_with_eager_model_id_are_attributed(tmp_path):
    """Custom Ascend C kernels in NPUGraph carry Model ID=0xFFFFFFFF & cid=None.

    Verify segment_graph_replays + build_npu_task_map group them with the graph's
    MODEL_EXECUTE replay window on the graph stream while leaving real eager
    kernels (connection_id != None) untouched.
    """
    t0 = 1_000_000
    capture_report = {
        "ops": [
            {"trace_label": "op:rmsnorm"},
            {"trace_label": "op:gmoe_decode"},
            {"trace_label": "op:dsa_decode"},
        ],
        "layers": [{"trace_label": "layer:0", "layer_id": 0}],
    }
    krows = [
        # Eager calibration run (all carry connection_id != None on stream 42)
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "10",
            "Stream ID": "42",
            "Name": "aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm",
            "Type": "AddRmsNorm",
            "OP State": "dynamic",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{t0 + 10}.000",
            "Duration(us)": "5.0",
            "aiv_vec_ratio": "0.30",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "11",
            "Stream ID": "42",
            "Name": "_Z21gmoe_mm13_dense_modelILi8EEvPh",
            "Type": "gmoe_mm13",
            "OP State": "dynamic",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 20}.000",
            "Duration(us)": "90.0",
            "aic_mac_ratio": "0.42",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "12",
            "Stream ID": "42",
            "Name": "SparseFlashAttentionDecode",
            "Type": "SparseFlashAttentionDecode",
            "OP State": "dynamic",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 120}.000",
            "Duration(us)": "20.0",
            "aic_mac_ratio": "0.25",
        },
        # NPUGraph replay (stream 8): aclnn tasks have Model ID=49 & cid=900,
        # custom Ascend C gmoe_mm13 has Model ID=0xFFFFFFFF & cid=None!
        {
            "Device_id": "0",
            "Model ID": "49",
            "Task ID": "2",
            "Stream ID": "8",
            "Name": "aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm",
            "Type": "AddRmsNorm",
            "OP State": "static",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{t0 + 510}.000",
            "Duration(us)": "4.0",
            "aiv_vec_ratio": "0.31",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "3",
            "Stream ID": "8",
            "Name": "_Z21gmoe_mm13_dense_modelILi8EEvPh",
            "Type": "gmoe_mm13",
            "OP State": "static",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 520}.000",
            "Duration(us)": "85.0",
            "aic_mac_ratio": "0.44",
        },
        {
            "Device_id": "0",
            "Model ID": "49",
            "Task ID": "4",
            "Stream ID": "8",
            "Name": "SparseFlashAttentionDecode",
            "Type": "SparseFlashAttentionDecode",
            "OP State": "static",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 610}.000",
            "Duration(us)": "19.0",
            "aic_mac_ratio": "0.26",
        },
    ]
    tevs = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": CAL_EAGER_MARKER,
            "pid": 100,
            "tid": 1,
            "ts": f"{t0}.000",
            "dur": 200.0,
            "args": {},
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "op:rmsnorm",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 5}.000",
            "dur": 10.0,
            "args": {},
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "AscendCL@launch_rms",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 8}.000",
            "dur": 2.0,
            "args": {"connection_id": 101},
        },
        {
            "ph": "X",
            "name": "aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm",
            "pid": 200,
            "tid": 42,
            "ts": f"{t0 + 10}.000",
            "dur": 5.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_VECTOR_CORE",
                "Physic Stream Id": 42,
                "Task Id": 10,
                "connection_id": 101,
            },
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "op:gmoe_decode",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 16}.000",
            "dur": 100.0,
            "args": {},
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "AscendCL@launch_gmoe",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 18}.000",
            "dur": 2.0,
            "args": {"connection_id": 102},
        },
        {
            "ph": "X",
            "name": "_Z21gmoe_mm13_dense_modelILi8EEvPh",
            "pid": 200,
            "tid": 42,
            "ts": f"{t0 + 20}.000",
            "dur": 90.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "MIX_AIC",
                "Physic Stream Id": 42,
                "Task Id": 11,
                "connection_id": 102,
            },
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "op:dsa_decode",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 117}.000",
            "dur": 30.0,
            "args": {},
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "AscendCL@launch_dsa",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 118}.000",
            "dur": 2.0,
            "args": {"connection_id": 103},
        },
        {
            "ph": "X",
            "name": "SparseFlashAttentionDecode",
            "pid": 200,
            "tid": 42,
            "ts": f"{t0 + 120}.000",
            "dur": 20.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "MIX_AIC",
                "Physic Stream Id": 42,
                "Task Id": 12,
                "connection_id": 103,
            },
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": CAL_REPLAY_MARKER,
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 500}.000",
            "dur": 150.0,
            "args": {},
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "AscendCL@aclmdlRIExecuteAsync",
            "pid": 100,
            "tid": 1,
            "ts": f"{t0 + 502}.000",
            "dur": 10.0,
            "args": {"connection_id": 900},
        },
        {
            "ph": "X",
            "name": "MODEL_EXECUTE",
            "pid": 200,
            "tid": 8,
            "ts": f"{t0 + 505}.000",
            "dur": 130.0,
            "args": {
                "Model Id": 49,
                "Task Type": "MODEL_EXECUTE",
                "Physic Stream Id": 8,
                "Task Id": 0,
                "connection_id": 900,
            },
        },
        {
            "ph": "X",
            "name": "aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm",
            "pid": 200,
            "tid": 8,
            "ts": f"{t0 + 510}.000",
            "dur": 4.0,
            "args": {
                "Model Id": 49,
                "Task Type": "AI_VECTOR_CORE",
                "Physic Stream Id": 8,
                "Task Id": 2,
                "connection_id": 900,
            },
        },
        {
            "ph": "X",
            "name": "SparseFlashAttentionDecode",
            "pid": 200,
            "tid": 8,
            "ts": f"{t0 + 610}.000",
            "dur": 19.0,
            "args": {
                "Model Id": 49,
                "Task Type": "MIX_AIC",
                "Physic Stream Id": 8,
                "Task Id": 4,
                "connection_id": 900,
            },
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=krows, trace_events=tevs)
    parsed = parse_ascend_profiler_output(out_dir)
    chunks = segment_graph_replays(parsed)
    assert len(chunks) == 1
    assert len(chunks[0][1]) == 3

    tmap = build_npu_task_map(capture_report, parsed)
    assert tmap.model_id == 49
    assert tmap.total_graph_tasks == 3
    assert tmap.matched_graph_tasks == 3
    assert tmap.coverage == pytest.approx(1.0)
    assert tmap.task_to_op[(49, 8, 2)] == "op:rmsnorm"
    assert tmap.task_to_op[(EAGER_MODEL_ID, 8, 3)] == "op:gmoe_decode"
    assert tmap.task_to_op[(49, 8, 4)] == "op:dsa_decode"


def test_ascend_rmsnorm_x_arg_and_silu_mul_costs():
    from tokenspeed_kernel.op_profile import OpRecord, TensorDescription
    from tokenspeed_kernel.profile_costs import default_cost_registry

    costs = default_cost_registry(hbm_policy="logical_io_once")
    rms_op = OpRecord(
        op_name="layernorm.rmsnorm",
        implementation="ascend_rmsnorm",
        cost_rule="rmsnorm.v1",
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=0,
        trace_label="op:rms",
        cpu_start_ns=0,
        cpu_duration_ns=0,
        error=None,
        inputs={
            "x": TensorDescription(shape=(16, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=16 * 4096 * 2),
            "weight": TensorDescription(shape=(4096,), dtype="torch.bfloat16", stride=(1,), device="npu:0", logical_bytes=4096 * 2),
        },
        outputs={
            "return": TensorDescription(shape=(16, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=16 * 4096 * 2),
        },
        scalar_args={},
    )
    rms_cost = costs.get("rmsnorm.v1")(rms_op)
    assert rms_cost.useful_flops == 4 * 16 * 4096
    assert rms_cost.compute_type == "fp32_vector"
    assert rms_cost.estimated_hbm_bytes > 0

    silu_op = OpRecord(
        op_name="activation.silu_and_mul",
        implementation="ascend_silu_and_mul",
        cost_rule="silu_mul.v1",
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=1,
        trace_label="op:silu",
        cpu_start_ns=0,
        cpu_duration_ns=0,
        error=None,
        inputs={
            "x": TensorDescription(shape=(16, 8192), dtype="torch.bfloat16", stride=(8192, 1), device="npu:0", logical_bytes=16 * 8192 * 2),
        },
        outputs={
            "return": TensorDescription(shape=(16, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=16 * 4096 * 2),
        },
        scalar_args={},
    )
    silu_cost = costs.get("silu_mul.v1")(silu_op)
    assert silu_cost.useful_flops == 2 * 16 * 4096
    assert silu_cost.compute_components[0].compute_type == "fp32_vector"
    assert silu_cost.estimated_hbm_bytes == 16 * (8192 + 4096) * 2

    # Residual tuple-returning Ascend RMSNorm: (out, updated_residual)
    res_rms_op = OpRecord(
        op_name="layernorm.rmsnorm",
        implementation="ascend_rmsnorm",
        cost_rule="rmsnorm.v1",
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=2,
        trace_label="op:res_rms",
        cpu_start_ns=0,
        cpu_duration_ns=0,
        error=None,
        inputs={
            "x": TensorDescription(shape=(8, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=8 * 4096 * 2),
            "weight": TensorDescription(shape=(4096,), dtype="torch.float32", stride=(1,), device="npu:0", logical_bytes=4096 * 4),
            "residual": TensorDescription(shape=(8, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=8 * 4096 * 2),
        },
        outputs={
            "return[0]": TensorDescription(shape=(8, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=8 * 4096 * 2),
            "return[1]": TensorDescription(shape=(8, 4096), dtype="torch.bfloat16", stride=(4096, 1), device="npu:0", logical_bytes=8 * 4096 * 2),
        },
        scalar_args={},
    )
    res_rms_cost = costs.get("rmsnorm.v1")(res_rms_op)
    assert res_rms_cost.useful_flops == 5 * 8 * 4096
    assert res_rms_cost.compute_type == "fp32_vector"
    assert res_rms_cost.estimated_hbm_bytes == 4 * 8 * 4096 * 2 + 4096 * 4


def test_eager_hccl_collectives_and_multi_model_scope_isolation(tmp_path):
    """Verify HCCL hcom_* collectives and multi-model eager_scopes isolation."""
    from tokenspeed_kernel.profile_costs import default_cost_registry
    from tokenspeed_kernel.profile_npu_aclprof import (
        EAGER_MODEL_ID,
        NpuAclprofTimelineSession,
        parse_ascend_profiler_output,
    )

    # Synthetic eager trace matching real CANN Ascend schema:
    # - Target model runs 1 AI_CORE GEMM + 1 HCCL allGather (lowercase "model id",
    #   connection_id via Node@launch, Stream/Task N/A in kernel_details.csv)
    # - Draft model runs 1 AI_CORE GEMM + 1 HCCL broadcast (queued far behind CPU launch)
    # - Low-level HCCL sub-tasks (Notify_Wait with group name / transport type) MUST
    #   NOT be double-counted as separate kernels.
    t0 = 10000
    kcsv_rows = [
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "10",
            "Stream ID": "5",
            "Name": "aclnnMatmul_MatMulV3",
            "Type": "MatMulV3",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{t0 + 10}.0",
            "Duration(us)": "100.0",
            "aic_mac_ratio": "0.50",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "N/A",
            "Stream ID": "N/A",
            "Name": "hcom_allGather__001",
            "Type": "hcom_allGather_",
            "OP State": "",
            "Accelerator Core": "COMMUNICATION",
            "Start Time(us)": f"{t0 + 120}.0",
            "Duration(us)": "40.0",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "11",
            "Stream ID": "5",
            "Name": "aclnnMatmul_MatMulV3",
            "Type": "MatMulV3",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{t0 + 210}.0",
            "Duration(us)": "20.0",
            "aic_mac_ratio": "0.25",
        },
    ]
    tevs = [
        # Target model op 1: MatMul
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:target_mm",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 5}.0",
            "dur": 2.0,
            "args": {"Thread Id": 10, "connection_id": 101},
        },
        {
            "ph": "X",
            "name": "aclnnMatmul_MatMulV3",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0 + 10}.0",
            "dur": 100.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CORE",
                "Physic Stream Id": 5,
                "Task Id": 10,
                "connection_id": 101,
            },
        },
        # Target model op 2: HCCL allGather (matches real CANN trace_view.json schema)
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:target_gather",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 25}.0",
            "dur": 25.0,
        },
        {
            "ph": "X",
            "name": "Node@launch",
            "pid": 2,
            "tid": 10,
            "ts": f"{t0 + 30}.0",
            "dur": 5.0,
            "args": {
                "Thread Id": 10,
                "Mode": "launch",
                "item_id": "hcom_allGather_",
                "connection_id": 102,
            },
        },
        {
            "ph": "X",
            "name": "hcom_allGather__001",
            "pid": 9,
            "tid": 0,
            "ts": f"{t0 + 120}.0",
            "dur": 40.0,
            "args": {
                "rank_size": 8,
                "connection_id": 102,
                "model id": EAGER_MODEL_ID,
            },
        },
        # Low-level HCCL sub-task that must be ignored
        {
            "ph": "X",
            "name": "Notify_Wait",
            "pid": 9,
            "tid": 1,
            "ts": f"{t0 + 121}.0",
            "dur": 10.0,
            "args": {"group name": "tp8", "transport type": "SDMA"},
        },
        # Draft model op 1: MatMul
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:draft_mm",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 60}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 65}.0",
            "dur": 2.0,
            "args": {"Thread Id": 10, "connection_id": 103},
        },
        {
            "ph": "X",
            "name": "aclnnMatmul_MatMulV3",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0 + 210}.0",
            "dur": 20.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CORE",
                "Physic Stream Id": 5,
                "Task Id": 11,
                "connection_id": 103,
            },
        },
        # Draft model op 2: HCCL broadcast queued well after CPU launch
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:draft_bcast",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 90}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "Node@launch",
            "pid": 2,
            "tid": 10,
            "ts": f"{t0 + 95}.0",
            "dur": 4.0,
            "args": {
                "Thread Id": 10,
                "Mode": "launch",
                "item_id": "hcom_broadcast_",
                "connection_id": 104,
            },
        },
        {
            "ph": "X",
            "name": "hcom_broadcast__002",
            "pid": 9,
            "tid": 0,
            "ts": f"{t0 + 235}.0",
            "dur": 12.0,
            "args": {
                "rank_size": 8,
                "connection_id": 104,
                "model id": EAGER_MODEL_ID,
            },
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=kcsv_rows, trace_events=tevs)

    parsed = parse_ascend_profiler_output(out_dir)
    hccl_names = {k.name for k in parsed.kernels if k.accelerator_core == "COMMUNICATION"}
    assert hccl_names == {"hcom_allGather__001", "hcom_broadcast__002"}
    assert all(k.name != "Notify_Wait" for k in parsed.kernels)

    hw = _ascend_hardware()
    costs = default_cost_registry(hbm_policy="logical_io_once")
    sess = NpuAclprofTimelineSession(
        run_id="hccl-multi-model",
        rank=0,
        hardware=hw,
        costs=costs,
        output_dir=tmp_path,
    )
    erep = {
        "ops": [
            {
                "trace_label": "op:target_mm",
                "op_name": "gemm.mm",
                "implementation": "ascend_mm",
                "cost_rule": "mm.v1",
                "iter_id": 1,
                "layer_id": 0,
                "occurrence": 0,
                "error": None,
            },
            {
                "trace_label": "op:target_gather",
                "op_name": "longcat.tls_prefill_gather",
                "implementation": "hccl_allgather",
                "cost_rule": "comm.v1",
                "iter_id": 1,
                "layer_id": 0,
                "occurrence": 0,
                "error": None,
            },
            {
                "trace_label": "op:draft_mm",
                "op_name": "gemm.mm",
                "implementation": "ascend_mm",
                "cost_rule": "mm.v1",
                "iter_id": 1,
                "layer_id": 0,
                "occurrence": 1,
                "error": None,
            },
            {
                "trace_label": "op:draft_bcast",
                "op_name": "sampling.broadcast_verify",
                "implementation": "hccl_broadcast",
                "cost_rule": "comm.v1",
                "iter_id": 1,
                "layer_id": None,
                "occurrence": None,
                "error": None,
            },
        ],
        "layers": [
            {
                "trace_label": "model:target",
                "module_path": "TargetModel",
                "module_type": "TargetModel",
                "iter_id": 1,
                "layer_id": None,
                "occurrence": 0,
                "error": None,
            },
            {
                "trace_label": "model:draft",
                "module_path": "DraftModel",
                "module_type": "DraftModel",
                "iter_id": 1,
                "layer_id": None,
                "occurrence": 1,
                "error": None,
            },
        ],
        "eager_scopes": [
            {"scope_id": 0, "parent_scope_id": None, "trace_label": "model:target", "display_name": "TargetModel"},
            {"scope_id": 1, "parent_scope_id": 0, "trace_label": "op:target_mm", "display_name": "mm"},
            {"scope_id": 2, "parent_scope_id": 0, "trace_label": "op:target_gather", "display_name": "gather"},
            {"scope_id": 3, "parent_scope_id": None, "trace_label": "model:draft", "display_name": "DraftModel"},
            {"scope_id": 4, "parent_scope_id": 3, "trace_label": "op:draft_mm", "display_name": "mm"},
            {"scope_id": 5, "parent_scope_id": 3, "trace_label": "op:draft_bcast", "display_name": "bcast"},
        ],
        "analysis": {
            "ops": [
                {"trace_label": "op:target_mm", "cost": {"useful_flops": 20_000_000_000, "compute_type": "bf16_cube", "estimated_hbm_bytes": 10_000_000}},
                {"trace_label": "op:target_gather", "cost": {"useful_flops": 0, "compute_type": None, "estimated_hbm_bytes": 1_000_000}},
                {"trace_label": "op:draft_mm", "cost": {"useful_flops": 2_000_000_000, "compute_type": "bf16_cube", "estimated_hbm_bytes": 2_000_000}},
                {"trace_label": "op:draft_bcast", "cost": {"useful_flops": 0, "compute_type": None, "estimated_hbm_bytes": 4096}},
            ]
        },
    }
    summary = sess.export_from_parsed(
        parsed,
        replays=[],
        eager_sessions=[erep],
        trace_path=tmp_path / "trace.json.gz",
        summary_path=tmp_path / "summary.json",
    )
    by_lbl = {row["trace_label"]: row for row in summary["scopes"]}
    assert by_lbl["op:target_gather"]["gpu_duration_ns"] == pytest.approx(40_000.0)
    assert by_lbl["op:draft_bcast"]["gpu_duration_ns"] == pytest.approx(12_000.0)
    # TargetModel and DraftModel have distinct wall spans and 100% op coverage!
    assert by_lbl["model:target"]["covered_op_count"] == 2
    assert by_lbl["model:target"]["op_count"] == 2
    assert by_lbl["model:target"]["gpu_duration_ns"] == pytest.approx(150_000.0)
    assert by_lbl["model:target"]["mfu"] is not None and by_lbl["model:target"]["mfu"] > 0
    assert by_lbl["model:draft"]["covered_op_count"] == 2
    assert by_lbl["model:draft"]["op_count"] == 2
    assert by_lbl["model:draft"]["gpu_duration_ns"] == pytest.approx(37_000.0)
    assert by_lbl["model:draft"]["mfu"] is not None and by_lbl["model:draft"]["mfu"] > 0


def test_eager_uncovered_kernels_and_nccl_reduce_scatter_cost(tmp_path):
    """Uninstrumented eager kernels inside step spans must surface in uncovered_kernels."""
    from tokenspeed_kernel.op_profile import OpRecord, TensorDescription
    from tokenspeed_kernel.profile_costs import default_cost_registry
    from tokenspeed_kernel.profile_npu_aclprof import (
        EAGER_MODEL_ID,
        NpuAclprofTimelineSession,
        parse_ascend_profiler_output,
    )

    t0 = 20000
    kcsv_rows = [
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "1",
            "Stream ID": "5",
            "Name": "aclnnAddRmsNorm_AddRmsNorm",
            "Type": "AddRmsNorm",
            "OP State": "dynamic",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{t0 + 10}.0",
            "Duration(us)": "20.0",
        },
        # Uninstrumented MatMulV3 sitting strictly inside the eager step window
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "2",
            "Stream ID": "5",
            "Name": "aclnnMatmul_MatMulV3Common_MatMulV3",
            "Type": "MatMulV3",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": f"{t0 + 40}.0",
            "Duration(us)": "150.0",
        },
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "3",
            "Stream ID": "5",
            "Name": "aclnnAddRmsNorm_AddRmsNorm",
            "Type": "AddRmsNorm",
            "OP State": "dynamic",
            "Accelerator Core": "AI_VECTOR_CORE",
            "Start Time(us)": f"{t0 + 200}.0",
            "Duration(us)": "20.0",
        },
    ]
    tevs = [
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:norm1",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 5}.0",
            "dur": 2.0,
            "args": {"Thread Id": 10, "connection_id": 201},
        },
        {
            "ph": "X",
            "name": "aclnnAddRmsNorm_AddRmsNorm",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0 + 10}.0",
            "dur": 20.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_VECTOR_CORE",
                "Physic Stream Id": 5,
                "Task Id": 1,
                "connection_id": 201,
            },
        },
        # Uninstrumented launch (no enclosing op:* cpu_op)
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 30}.0",
            "dur": 2.0,
            "args": {"Thread Id": 10, "connection_id": 202},
        },
        {
            "ph": "X",
            "name": "aclnnMatmul_MatMulV3Common_MatMulV3",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0 + 40}.0",
            "dur": 150.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CORE",
                "Physic Stream Id": 5,
                "Task Id": 2,
                "connection_id": 202,
            },
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:norm2",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 190}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 195}.0",
            "dur": 2.0,
            "args": {"Thread Id": 10, "connection_id": 203},
        },
        {
            "ph": "X",
            "name": "aclnnAddRmsNorm_AddRmsNorm",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0 + 200}.0",
            "dur": 20.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_VECTOR_CORE",
                "Physic Stream Id": 5,
                "Task Id": 3,
                "connection_id": 203,
            },
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=kcsv_rows, trace_events=tevs)
    parsed = parse_ascend_profiler_output(out_dir)

    hw = _ascend_hardware()
    costs = default_cost_registry(hbm_policy="logical_io_once")
    sess = NpuAclprofTimelineSession(
        run_id="eager-uncovered",
        rank=0,
        hardware=hw,
        costs=costs,
        output_dir=tmp_path,
    )
    erep = {
        "ops": [
            {
                "trace_label": "op:norm1",
                "op_name": "layernorm.rmsnorm",
                "implementation": "ascend_rmsnorm",
                "cost_rule": "rmsnorm.v1",
                "iter_id": 1,
                "layer_id": 0,
                "occurrence": 0,
                "error": None,
            },
            {
                "trace_label": "op:norm2",
                "op_name": "layernorm.rmsnorm",
                "implementation": "ascend_rmsnorm",
                "cost_rule": "rmsnorm.v1",
                "iter_id": 1,
                "layer_id": 0,
                "occurrence": 0,
                "error": None,
            },
        ],
        "layers": [],
        "analysis": {
            "ops": [
                {"trace_label": "op:norm1", "cost": {"useful_flops": 1000, "compute_type": "fp32_vector", "estimated_hbm_bytes": 4096}},
                {"trace_label": "op:norm2", "cost": {"useful_flops": 1000, "compute_type": "fp32_vector", "estimated_hbm_bytes": 4096}},
            ]
        },
    }
    summary = sess.export_from_parsed(
        parsed,
        replays=[],
        eager_sessions=[erep],
        trace_path=tmp_path / "uncovered.trace.json.gz",
        summary_path=tmp_path / "uncovered.summary.json",
    )
    assert summary["uncovered_kernel_count"] == 1
    assert summary["uncovered_gpu_duration_ns"] == pytest.approx(150_000.0)
    assert summary["uncovered_kernels"][0]["name"] == "aclnnMatmul_MatMulV3Common_MatMulV3"

    # Also verify nccl_reduce_scatter.v1 collective rule used by HcclBackend
    rs_op = OpRecord(
        op_name="communication.token_reduce_scatter",
        implementation="hccl_token_reduce_scatter",
        cost_rule="nccl_reduce_scatter.v1",
        iter_id=0,
        layer_id=1,
        occurrence=0,
        inner_id=0,
        trace_label="op:rs",
        cpu_start_ns=0,
        cpu_duration_ns=0,
        error=None,
        inputs={
            "tensor": TensorDescription(
                shape=(4096, 4096),
                dtype="torch.bfloat16",
                stride=(4096, 1),
                device="npu:0",
                logical_bytes=4096 * 4096 * 2,
            )
        },
        outputs={
            "return": TensorDescription(
                shape=(512, 4096),
                dtype="torch.bfloat16",
                stride=(4096, 1),
                device="npu:0",
                logical_bytes=512 * 4096 * 2,
            )
        },
        scalar_args={"ranks": (0, 1, 2, 3, 4, 5, 6, 7), "group_name": "hccl:8"},
    )
    rs_cost = costs.get("nccl_reduce_scatter.v1")(rs_op)
    assert rs_cost.useful_flops == 0
    assert rs_cost.communication is not None
    assert rs_cost.communication.collective == "reduce_scatter_sum"
    assert rs_cost.communication.total_bytes == 4096 * 4096 * 2
    assert rs_cost.communication.world_size == 8
    assert rs_cost.estimated_hbm_bytes == (4096 + 512) * 4096 * 2


def test_mc2_aux_aicpu_coordinator_excluded_from_op_and_layer_span(tmp_path):
    """Off-stream AI_CPU coordinator kernels (e.g. CANN MC2 AllGatherMatmulMc2AicpuKernel)
    must not inflate op/layer duration or leak into uncovered_kernels, while standalone
    AI_CPU ops remain intact."""
    from tokenspeed_kernel.profile_costs import default_cost_registry

    t0 = 3_000_000
    kcsv_rows = [
        # Aux AI_CPU coordinator on stream 5 waiting 4000 us before compute runs
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "10",
            "Stream ID": "5",
            "Name": "AllGatherMatmulMc2AicpuKernel",
            "Type": "AllGatherMatmulMc2AicpuKernel",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CPU",
            "Start Time(us)": f"{t0}.0",
            "Duration(us)": "6000.0",
        },
        # Real MC2 compute kernel on stream 40 (1950 us)
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "11",
            "Stream ID": "40",
            "Name": "AllGatherMatmul",
            "Type": "AllGatherMatmul",
            "OP State": "dynamic",
            "Accelerator Core": "MIX_AIC",
            "Start Time(us)": f"{t0 + 4000}.0",
            "Duration(us)": "1950.0",
            "aic_mac_ratio": "0.85",
        },
        # Standalone AI_CPU op on stream 40 (must be preserved)
        {
            "Device_id": "0",
            "Model ID": str(EAGER_MODEL_ID),
            "Task ID": "12",
            "Stream ID": "40",
            "Name": "aclnnIndex_IndexAiCpu_Index",
            "Type": "Index",
            "OP State": "dynamic",
            "Accelerator Core": "AI_CPU",
            "Start Time(us)": f"{t0 + 6100}.0",
            "Duration(us)": "120.0",
        },
    ]
    tevs = [
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:mc2",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 - 10}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 - 5}.0",
            "dur": 1.0,
            "args": {"Thread Id": 10, "connection_id": 301},
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 - 2}.0",
            "dur": 1.0,
            "args": {"Thread Id": 10, "connection_id": 302},
        },
        {
            "ph": "X",
            "name": "AllGatherMatmulMc2AicpuKernel",
            "pid": 0,
            "tid": 5,
            "ts": f"{t0}.0",
            "dur": 6000.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CPU",
                "Physic Stream Id": 5,
                "Task Id": 10,
                "connection_id": 301,
            },
        },
        {
            "ph": "X",
            "name": "AllGatherMatmul",
            "pid": 0,
            "tid": 40,
            "ts": f"{t0 + 4000}.0",
            "dur": 1950.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "MIX_AIC",
                "Physic Stream Id": 40,
                "Task Id": 11,
                "connection_id": 302,
            },
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "op:aicpu_only",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 20}.0",
            "dur": 20.0,
        },
        {
            "ph": "X",
            "name": "AscendCL@aclrtLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": f"{t0 + 25}.0",
            "dur": 1.0,
            "args": {"Thread Id": 10, "connection_id": 303},
        },
        {
            "ph": "X",
            "name": "aclnnIndex_IndexAiCpu_Index",
            "pid": 0,
            "tid": 40,
            "ts": f"{t0 + 6100}.0",
            "dur": 120.0,
            "args": {
                "Model Id": EAGER_MODEL_ID,
                "Task Type": "AI_CPU",
                "Physic Stream Id": 40,
                "Task Id": 12,
                "connection_id": 303,
            },
        },
    ]
    out_dir = _write_ascend_output(tmp_path, kernel_rows=kcsv_rows, trace_events=tevs)
    parsed = parse_ascend_profiler_output(out_dir)

    hw = _ascend_hardware()
    costs = default_cost_registry(hbm_policy="logical_io_once")
    sess = NpuAclprofTimelineSession(
        run_id="mc2-aicpu",
        rank=0,
        hardware=hw,
        costs=costs,
        output_dir=tmp_path,
    )
    erep = {
        "ops": [
            {
                "trace_label": "op:mc2",
                "op_name": "longcat.kda_input_mc2",
                "implementation": "kda_input_mc2",
                "cost_rule": "ascend_kda_mc2.v1",
                "iter_id": 1,
                "layer_id": 2,
                "occurrence": 0,
                "error": None,
            },
            {
                "trace_label": "op:aicpu_only",
                "op_name": "longcat.oe_append_lookup",
                "implementation": "oe_append_lookup",
                "cost_rule": "ascend_oe_lookup.v1",
                "iter_id": 1,
                "layer_id": 2,
                "occurrence": 0,
                "error": None,
            },
        ],
        "layers": [
            {
                "trace_label": "layer:2",
                "iter_id": 1,
                "layer_id": 2,
                "occurrence": 0,
                "module_path": "model.layers.2",
                "module_type": "Layer",
                "error": None,
            }
        ],
        "analysis": {
            "ops": [
                {
                    "trace_label": "op:mc2",
                    "cost": {
                        "useful_flops": 584_115_552_256,
                        "compute_type": "bf16_cube",
                        "estimated_hbm_bytes": 195_035_136,
                    },
                },
                {
                    "trace_label": "op:aicpu_only",
                    "cost": {
                        "useful_flops": 0,
                        "compute_type": None,
                        "estimated_hbm_bytes": 4096,
                    },
                },
            ]
        },
    }
    summary = sess.export_from_parsed(
        parsed,
        replays=[],
        eager_sessions=[erep],
        trace_path=tmp_path / "mc2.trace.json.gz",
        summary_path=tmp_path / "mc2.summary.json",
    )
    by_lbl = {row["trace_label"]: row for row in summary["scopes"]}
    assert by_lbl["op:mc2"]["gpu_duration_ns"] == pytest.approx(1_950_000.0)
    assert by_lbl["op:mc2"]["mfu_total"] == pytest.approx(
        584_115_552_256 / (hw.compute_flops_per_second["bf16_cube"] * 1.95e-3),
        rel=1e-4,
    )
    assert by_lbl["op:aicpu_only"]["gpu_duration_ns"] == pytest.approx(120_000.0)
    # Layer span starts at t0+4000 (not t0 where aux AI_CPU waiter began)
    assert by_lbl["layer:2"]["gpu_duration_ns"] == pytest.approx(2_220_000.0)
    # Aux AI_CPU coordinator stays covered (not falsely reported as uncovered)
    assert summary["uncovered_kernel_count"] == 0



