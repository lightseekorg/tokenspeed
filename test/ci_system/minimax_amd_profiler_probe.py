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

"""Probe ROCm GPU tracing from a forward thread without loading a model."""

import argparse
import ctypes
import importlib
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-threads", type=int, choices=(0, 1), required=True)
    parser.add_argument("--registration", choices=("ts", "enabled"), required=True)
    parser.add_argument("--bootstrap", choices=("python", "host"), required=True)
    parser.add_argument(
        "--profile-thread", choices=("main", "worker", "native"), required=True
    )
    parser.add_argument("--native-worker-library", type=Path)
    parser.add_argument("--initialize-on-main", type=int, choices=(0, 1), required=True)
    parser.add_argument("--with-stack", type=int, choices=(0, 1), required=True)
    parser.add_argument("--workload", choices=("torch", "triton"), required=True)
    parser.add_argument(
        "--runtime-import",
        choices=(
            "none",
            "tokenspeed_kernel._triton",
            "tokenspeed.runtime.engine.profiler",
            "tokenspeed.runtime.engine.rust_host",
        ),
        required=True,
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.bootstrap == "host":
        # The serving rank imports its native host before Torch, and installs
        # the host's scheduler extension before any runtime module imports it.
        from tokenspeed_engine._host import scheduler

        sys.modules["tokenspeed_scheduler.tokenspeed_scheduler_ext"] = scheduler
    import torch

    if args.runtime_import != "none":
        importlib.import_module(args.runtime_import)
    if torch.cuda.device_count() != 8:
        raise RuntimeError("Expected the reserved eight-GPU host")
    for rank in range(8):
        free, total = torch.cuda.mem_get_info(rank)
        if total - free >= 2 * 1024**3:
            raise RuntimeError(f"GPU {rank} is occupied; refusing the probe")
    report = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "all_threads": bool(args.all_threads),
        "registration": args.registration,
        "bootstrap": args.bootstrap,
        "profile_thread": args.profile_thread,
        "initialize_on_main": bool(args.initialize_on_main),
        "with_stack": bool(args.with_stack),
        "runtime_import": args.runtime_import,
        "main_thread": threading.get_ident(),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "HSA_TOOLS_DISABLE_REGISTER",
                "ROCPROFILER_REGISTER_ENABLED",
                "ROCP_TOOL_LIBRARIES",
                "KINETO_USE_ROCTRACER",
            )
        },
        "workload": args.workload,
    }
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn_like(a)
    if args.workload == "triton":
        from minimax_amd_profiler_workload import add

        torch.testing.assert_close(add(a, b), a + b)
        extra_work = lambda: add(a, b)
    else:
        extra_work = lambda: None

    def forward():
        with torch.profiler.record_function('tokenspeed.forward.v1:{"mode":"DECODE"}'):
            for _ in range(20):
                torch.mm(a, b)
                extra_work()
        torch.cuda.synchronize()

    options = {}
    if args.all_threads:
        options["experimental_config"] = torch.profiler._ExperimentalConfig(
            profile_all_threads=True
        )

    def capture(work):
        report["capture_thread"] = threading.get_ident()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            with_stack=bool(args.with_stack),
            record_shapes=True,
            **options,
        ) as profiler:
            work()
        return profiler

    if args.initialize_on_main:
        # Force the first Kineto initialization to finish on its registration
        # thread before the serving-style worker starts/stops a later capture.
        capture(forward)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(forward).result()
        if args.profile_thread == "native":
            if args.native_worker_library is None:
                raise ValueError("Native capture requires --native-worker-library")
            # Rust's host attaches Python separately for each callback. A native
            # thread calling through ctypes reproduces that interpreter lifetime.
            native = ctypes.CDLL(str(args.native_worker_library))
            callback_type = ctypes.CFUNCTYPE(None, ctypes.c_int)
            native.run_worker.argtypes = [callback_type]
            native.run_worker.restype = None
            profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                with_stack=bool(args.with_stack),
                record_shapes=True,
                **options,
            )
            failures = []

            @callback_type
            def callback(step):
                if failures:
                    return
                try:
                    if step == 0:
                        torch.cuda.set_device(0)
                        report["capture_thread"] = threading.get_ident()
                        profiler.start()
                    elif step == 1:
                        forward()
                    else:
                        profiler.stop()
                except Exception as exc:
                    failures.append(exc)

            native.run_worker(callback)
            if failures:
                raise RuntimeError("Native profiler callback failed") from failures[0]
        elif args.profile_thread == "worker":
            profiler = pool.submit(capture, forward).result()
        else:
            profiler = capture(lambda: pool.submit(forward).result())
    prefix = (
        f"{args.registration}-{args.bootstrap}"
        f"-roctracer{os.environ.get('KINETO_USE_ROCTRACER', 'auto')}"
        f"-allthreads{args.all_threads}-{args.profile_thread}"
        f"-init{args.initialize_on_main}-stack{args.with_stack}"
        f"-{args.runtime_import}"
        f"-{args.workload}"
    )
    # The event API gives independent evidence when the Chrome exporter emits
    # invalid JSON for annotations containing quotes. Preserve the raw trace.
    report["event_api_gpu_kernels"] = sum(
        e.device_type == torch.autograd.DeviceType.CUDA for e in profiler.events()
    )
    trace = args.output / f"{prefix}.trace.json"
    profiler.export_chrome_trace(str(trace))
    try:
        events = json.loads(trace.read_text())["traceEvents"]
    except json.JSONDecodeError as exc:
        report["trace_parse_error"] = str(exc)
        report["gpu_kernels"] = None
    else:
        report["categories"] = dict(Counter(e.get("cat", "metadata") for e in events))
        report["gpu_kernels"] = sum(e.get("cat") == "kernel" for e in events)
    report["loaded_profiler_libraries"] = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(
                name in line
                for name in ("rocprofiler", "roctracer", "libhsa-runtime", "libamdhip")
            )
        }
    )
    # Query only after capture: discovery itself must not initialize the
    # collector differently from the real server.
    report["supported_activities"] = sorted(
        str(x) for x in torch.profiler.supported_activities()
    )
    (args.output / f"{prefix}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
