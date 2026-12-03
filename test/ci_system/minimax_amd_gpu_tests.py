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

"""Validate existing MiniMax building blocks on otherwise idle gfx950 GPUs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path("tokenspeed-kernel/test")
SUITES = [
    ("routing", ["ops/moe/test_minimax_biased_grouped_topk.py"]),
    (
        "msa-bf16",
        ["ops/test_attention_msa.py", "-k", "prefill_and_decode or qlen4"],
    ),
    (
        "msa-fp8",
        ["ops/test_attention_msa.py", "-k", "fp8_kv or sparse_kernels_skip"],
    ),
    ("mxfp8-gemm", ["amd/gfx950/ops/gemm/test_gluon_mxfp8_gfx950.py"]),
    ("mxfp8-decode", ["amd/gfx950/ops/gemm/test_gluon_mxfp8_decode_gfx950.py"]),
    ("mxfp8-skinny", ["amd/gfx950/ops/gemm/test_mxfp8_skinny_gfx950.py"]),
    (
        "mxfp8-quant",
        ["amd/gfx950/ops/moe/test_gluon_mxfp_quantize_gfx950.py", "-k", "mxfp8"],
    ),
    ("fp8-block", ["ops/test_fp8_quantization_block.py"]),
]


def wait_for_devices(
    output: Path, *, timeout_seconds: int, required_devices: int
) -> list[int]:
    """Poll existing allocations without stopping or resetting another workload."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        devices = []
        eligible = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "arch": properties.gcnArchName,
                    "free_bytes": free,
                    "total_bytes": total,
                }
            )
            if (
                properties.gcnArchName.startswith("gfx950")
                and total - free < 2 * 1024**3
            ):
                eligible.append(index)
        output.joinpath("gpu-inventory.json").write_text(
            json.dumps(devices, indent=2) + "\n"
        )
        record = {"time": time.time(), "devices": devices, "eligible": eligible}
        with output.joinpath("gpu-availability.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if len(eligible) >= required_devices:
            return eligible
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Need {required_devices} idle gfx950 GPUs before the wait deadline"
            )
        print(
            f"Waiting for {required_devices} free gfx950 GPUs; {remaining:.0f}s remain",
            flush=True,
        )
        time.sleep(min(120, remaining))


def run_lane(device: int, suites: list, output: Path) -> list[dict]:
    results = []
    for name, args in suites:
        environment = dict(os.environ)
        environment.update(
            ROCR_VISIBLE_DEVICES=str(device),
            HIP_VISIBLE_DEVICES="0",
            CUDA_VISIBLE_DEVICES="0",
            TRITON_CACHE_DIR=f"{os.environ['TRITON_CACHE_DIR']}/gpu-{device}",
        )
        report = output / f"{name}.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "--tb=short",
            "-o",
            f"cache_dir=/tmp/pytest-{device}",
            f"--junitxml={report}",
            str(ROOT / args[0]),
            *args[1:],
        ]
        print(f"GPU {device}: starting {name}", flush=True)
        try:
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                    check=False,
                )
            result = {"suite": name, "gpu": device, "returncode": process.returncode}
        except subprocess.TimeoutExpired:
            result = {"suite": name, "gpu": device, "returncode": 124}
        passed = 0
        if report.is_file():
            passed = sum(
                1
                for case in ET.parse(report).iter("testcase")
                if not any(
                    case.find(tag) is not None
                    for tag in ("skipped", "error", "failure")
                )
            )
        result["passed"] = passed
        result["success"] = result["returncode"] == 0 and passed > 0
        (output / f"{name}-status.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if not result["success"]:
            print((output / f"{name}.log").read_text()[-6000:], flush=True)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--idle-wait-seconds", type=int, required=True)
    parser.add_argument(
        "--phase",
        choices=(
            "prepare",
            "kernels",
            "conversion",
            "experts",
            "runtime",
            "smoke",
            "accuracy",
            "benchmark",
            "paths",
            "profile",
        ),
        required=True,
    )
    args = parser.parse_args()
    if args.idle_wait_seconds < 0:
        parser.error("--idle-wait-seconds must be nonnegative")
    if args.phase in ("experts", "smoke", "accuracy", "benchmark", "paths", "profile"):
        spec = importlib.util.find_spec("aiter")
        if spec is None or spec.origin is None:
            raise RuntimeError("The expert phase requires an installed AITER package")
        package = Path(spec.origin).parent
        for relative in (
            "fused_moe.py",
            "ops/shuffle.py",
            "ops/flydsl/moe_common.py",
            "ops/flydsl/moe_kernels.py",
        ):
            shutil.copyfile(
                package / relative,
                args.output / f"aiter-{relative.replace('/', '-')}",
            )
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch with visible AMD GPUs is required")
    eligible = wait_for_devices(
        args.output,
        timeout_seconds=args.idle_wait_seconds,
        required_devices=(
            8
            if args.phase in ("smoke", "accuracy", "benchmark", "paths", "profile")
            else 1
        ),
    )
    if args.phase in ("smoke", "accuracy", "benchmark", "paths", "profile"):
        from test.ci_system.minimax_amd_smoke import attention_backend

        print(f"Validated attention backend: {attention_backend()}", flush=True)
    suites = (
        [("expert-conversion", ["ops/test_nvfp4_to_mxfp8.py"])]
        if args.phase == "conversion"
        else SUITES
    )
    if args.phase in ("experts", "smoke", "accuracy", "benchmark", "paths", "profile"):
        expert_test = "amd/gfx950/ops/moe/test_aiter_minimax_mxfp8.py"
        suites = [
            (
                f"expert-{scale}-{shape}",
                [f"{expert_test}::test_experts_match_mxfp8_reference[{scale}-{shape}]"],
            )
            for scale in ("low", "high")
            for shape in ("small_decode", "small_prefill", "tp4", "tp8")
        ]
        suites += [
            (
                "expert-lifecycle",
                [expert_test, "-k", "not test_experts_match_mxfp8_reference"],
            ),
            SUITES[6],
            ("expert-conversion", ["ops/test_nvfp4_to_mxfp8.py"]),
        ]
    if args.phase in ("runtime", "smoke", "accuracy", "benchmark", "paths", "profile"):
        model_suites = [
            (
                "runtime-model",
                [str(Path("test/runtime/models/test_minimax_m3.py").resolve())],
            ),
            (
                "runtime-index-projection",
                [
                    str(
                        Path(
                            "test/runtime/test_minimax_m3_fused_qkv_indexer.py"
                        ).resolve()
                    )
                ],
            ),
        ]
        suites = model_suites if args.phase == "runtime" else suites + model_suites
    lanes = [suites[i :: len(eligible)] for i in range(len(eligible))]
    with ThreadPoolExecutor(max_workers=len(eligible)) as pool:
        futures = [
            pool.submit(run_lane, device, suites, args.output)
            for device, suites in zip(eligible, lanes)
            if suites
        ]
        results = [result for future in futures for result in future.result()]
    args.output.joinpath("kernel-results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    if not all(result["success"] for result in results):
        raise SystemExit(1)
    if args.phase in ("smoke", "accuracy", "benchmark", "paths", "profile"):
        with (args.output / "smoke.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.ci_system.minimax_amd_smoke",
                    "--validation",
                    args.phase,
                    "--execution-mode",
                    os.environ["MINIMAX_EXECUTION_MODE"],
                    "--tensor-parallel-size",
                    os.environ["MINIMAX_TP"],
                    "--benchmark-concurrencies",
                    os.environ["MINIMAX_BENCHMARK_CONCURRENCIES"],
                    "--cache-dir",
                    os.environ["HF_HUB_CACHE"],
                    "--output",
                    str(args.output),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=(
                    6600
                    if args.phase == "benchmark"
                    else (
                        3300 if args.phase in ("accuracy", "paths", "profile") else 1500
                    )
                ),
            )


if __name__ == "__main__":
    main()
