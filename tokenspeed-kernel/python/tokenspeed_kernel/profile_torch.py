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

"""Project TokenSpeed scopes onto a torch.profiler Chrome timeline."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

from tokenspeed_kernel.op_profile import PROFILE_METADATA_COPY_LABEL
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    ScopeTiming,
    analyze_utilization,
)


def annotate_torch_trace(report: dict, trace: dict, hardware: HardwareProfile) -> dict:
    """Add rank-local projected GPU ranges to a Kineto Chrome trace.

    Pass ProfileSession.report(), the matching torch.profiler trace and the
    measured device's hardware profile. Keep the original events unchanged.
    Launch timestamps select scope membership. Only correlated device activity
    supplies the GPU duration, including gaps between the first and last kernels.
    """
    labels = {r["trace_label"] for r in report["ops"] + report["layers"]}
    scopes = {}
    launches = []
    copies = []
    activity = defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] != "X":
            continue
        category = event.get("cat")
        identity = event.get("args", {}).get("correlation")
        if category == "user_annotation" and event["name"] in labels:
            if event["name"] in scopes:
                raise ValueError("Duplicate TokenSpeed scope in Torch trace")
            scopes[event["name"]] = event
        elif (
            category == "user_annotation"
            and event["name"] == PROFILE_METADATA_COPY_LABEL
        ):
            copies.append(event)
        elif identity is not None:
            if category in ("cuda_runtime", "cuda_driver"):
                launches.append(event)
            elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
                activity[identity].append(event)
    if not labels or scopes.keys() != labels:
        raise ValueError("Torch trace does not match the recorded scopes")
    threads = {(e["pid"], e["tid"]) for e in scopes.values()}
    if len(threads) != 1:
        raise ValueError("Expected a single eager recording thread")
    launches = sorted(
        (e["ts"], e["args"]["correlation"])
        for e in launches
        if (e["pid"], e["tid"]) in threads
    )
    times = [ts for ts, _ in launches]
    # Metadata copies precede Op ranges but can fall inside Model/Layer ranges.
    excluded = set()
    for copy in copies:
        if (copy["pid"], copy["tid"]) in threads:
            start = copy["ts"]
            end = start + copy["dur"]
            excluded.update(
                key
                for _, key in launches[
                    bisect_left(times, start) : bisect_left(times, end)
                ]
            )
    timings, spans = [], {}
    devices = set()
    for label, event in scopes.items():
        start, end = event["ts"], event["ts"] + event["dur"]
        window = launches[bisect_left(times, start) : bisect_left(times, end)]
        gpu = [
            e
            for _, key in window
            if key not in excluded
            for e in activity[key]
            if e["dur"] > 0
        ]
        duration = 0
        if gpu:
            devices.update(e["pid"] for e in gpu)
            first = min(e["ts"] for e in gpu)
            duration = max(e["ts"] + e["dur"] for e in gpu) - first
            spans[label] = (first, duration)
        timings.append(
            ScopeTiming(
                label,
                round(start * 1000),
                round(end * 1000),
                duration * 1000,
                None if gpu else "no correlated CUDA activity",
            )
        )
    if len(devices) > 1:
        raise ValueError("A rank-local trace requires one CUDA device")
    events = []
    rows = analyze_utilization(report, timings, hardware)
    for row in rows:
        label = row["trace_label"]
        if label not in spans:
            continue
        start, duration = spans[label]
        track = (
            "Op"
            if row["kind"] == "op"
            else ("Model" if row["layer_id"] is None else "Layer")
        )
        events.append(
            dict(
                name=row["nvtx_label"],
                cat="tokenspeed",
                ph="X",
                pid=f"TokenSpeed rank {report['rank']}",
                tid=track,
                ts=start,
                dur=duration,
                args={"scope": label, "iteration": row["iter_id"]},
            )
        )
    return {
        **trace,
        "traceEvents": [*trace["traceEvents"], *events],
        "tokenspeed": {"scopes": rows},
    }
