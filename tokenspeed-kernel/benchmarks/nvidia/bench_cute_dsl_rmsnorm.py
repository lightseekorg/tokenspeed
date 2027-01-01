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

"""Paired CUDA graph timing of CuTe DSL and FlashInfer BF16 RMSNorm.

Run on an idle SM100 or SM103 GPU with PYTHONPATH=tokenspeed-kernel/python.
Covers ``rmsnorm`` (separate output) and ``fused_add_rmsnorm`` (in place) on
dense 2D BF16 inputs. Both backends are called the same way and take the
process PDL default (``pdl_enabled()``).

Each backend is warmed up eagerly, so compilation happens before its one
captured call. Before timing, a replay of the CuTe DSL graph is compared with
a replay of the FlashInfer graph on equal inputs, including the fused residual.

Every timed replay sits between its own pair of CUDA events on the capture
stream. The inputs the fused call mutates are restored before the start
event, so each replay reads the same values and the restore is not timed. The
host waits only after a whole sample is queued. Rounds alternate which
backend runs first; ``ratio`` is the median over rounds of that round's
``cute_dsl_us / flashinfer_us``.

By default the inputs stay in the GPU caches, and on an idle stream the
interval also holds the host's graph launch latency, which is the same for
both backends. ``--cold-cache`` zeroes a scratch buffer before each start
event: the inputs are evicted and the launch is queued behind that fill, so
the interval holds device time only.

Prints one JSON object per line: the configuration, then one line per op and
shape.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import torch
from tokenspeed_kernel.ops.layernorm import cute_dsl, flashinfer
from tokenspeed_kernel.platform import current_platform, pdl_enabled

BACKENDS = {"flashinfer": flashinfer, "cute_dsl": cute_dsl}
EPS = 1e-6
EAGER_WARMUP = 3
REPLAY_WARMUP = 5
# One BF16 ulp: the backends may sum the squares in a different order.
RTOL = 2.0**-7
# Scratch size for --cold-cache, meant to exceed the GPU's L2 cache.
COLD_CACHE_BYTES = 256 * 2**20


@dataclass(frozen=True)
class Case:
    """One backend's captured call over its own working tensors."""

    restore_inputs: Callable[[], None]
    graph: torch.cuda.CUDAGraph
    outputs: tuple[torch.Tensor, ...]


def plain_call(backend: ModuleType, x, residual, weight):
    out = torch.empty_like(x)
    return lambda: backend.rmsnorm(x, weight, EPS, out=out), lambda: None, (out,)


def fused_call(backend: ModuleType, x, residual, weight):
    # The call overwrites both tensors, so it runs on copies of the inputs.
    x_work, residual_work = x.clone(), residual.clone()

    def restore_inputs():
        x_work.copy_(x)
        residual_work.copy_(residual)

    return (
        lambda: backend.fused_add_rmsnorm(x_work, residual_work, weight, EPS),
        restore_inputs,
        (x_work, residual_work),
    )


OPS = {"rmsnorm": plain_call, "fused_add_rmsnorm": fused_call}


def capture(call, restore_inputs, outputs, *, stream: torch.cuda.Stream) -> Case:
    for _ in range(EAGER_WARMUP):
        restore_inputs()
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    return Case(restore_inputs, graph, outputs)


def check_outputs(cases: dict[str, Case], label: str) -> None:
    for case in cases.values():
        case.restore_inputs()
        case.graph.replay()
    pairs = zip(cases["cute_dsl"].outputs, cases["flashinfer"].outputs, strict=True)
    for index, (actual, expected) in enumerate(pairs):
        torch.testing.assert_close(
            actual.float(),
            expected.float(),
            rtol=RTOL,
            atol=0.0,
            msg=lambda text: f"{label} output {index}: cute_dsl != flashinfer\n{text}",
        )


def measure(case: Case, events, cold_cache: torch.Tensor | None) -> float:
    """Mean start-to-end event time of one replay, in microseconds."""
    for _ in range(REPLAY_WARMUP):
        case.restore_inputs()
        case.graph.replay()
    for start, end in events:
        case.restore_inputs()
        if cold_cache is not None:
            cold_cache.zero_()
        start.record()
        case.graph.replay()
        end.record()
    torch.cuda.synchronize()
    return 1e3 * sum(start.elapsed_time(end) for start, end in events) / len(events)


def run_shape(op, rows, hidden, *, rounds, events, cold_cache, stream) -> dict:
    torch.manual_seed(0)
    x, residual = (
        torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )
    weight = (1.0 + 0.1 * torch.randn(hidden, device="cuda")).bfloat16()
    cases = {
        name: capture(*OPS[op](backend, x, residual, weight), stream=stream)
        for name, backend in BACKENDS.items()
    }
    check_outputs(cases, f"{op} rows={rows} hidden={hidden}")
    samples: dict[str, list[float]] = {name: [] for name in BACKENDS}
    for round_index in range(rounds):
        order = list(BACKENDS)
        if round_index % 2:
            order.reverse()
        for name in order:
            samples[name].append(measure(cases[name], events, cold_cache))
    baseline, candidate = samples["flashinfer"], samples["cute_dsl"]
    ratios = [c / b for c, b in zip(candidate, baseline, strict=True)]
    return {
        "op": op,
        "rows": rows,
        "hidden": hidden,
        "flashinfer_us": statistics.median(baseline),
        "cute_dsl_us": statistics.median(candidate),
        "ratio": statistics.median(ratios),
        "flashinfer_samples_us": baseline,
        "cute_dsl_samples_us": candidate,
        "ratio_samples": ratios,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 128, 2048])
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=[2560, 3584, 4096, 7168]
    )
    parser.add_argument("--rounds", type=int, default=7, help="paired samples")
    parser.add_argument(
        "--iterations", type=int, default=100, help="timed replays per sample"
    )
    parser.add_argument(
        "--cold-cache",
        action="store_true",
        help="evict the inputs from the GPU caches before every timed replay",
    )
    args = parser.parse_args()
    if min(args.rows) < 1:
        parser.error("--rows must be positive: an empty batch launches no kernel")
    if any(not 128 <= hidden <= 8192 or hidden % 128 for hidden in args.hidden):
        parser.error("--hidden must be a multiple of 128 in 128..8192")
    if args.rounds < 1 or args.iterations < 1:
        parser.error("--rounds and --iterations must be positive")

    # Warmup, capture, replay and events share one stream; a graph replays on
    # the stream it was captured on, and events on another would not bracket it.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        events = [
            tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(args.iterations)
        ]
        # Events are created on their first record; do that outside the timing.
        for pair in events:
            for event in pair:
                event.record()
        cold_cache = (
            torch.empty(COLD_CACHE_BYTES, dtype=torch.uint8, device="cuda")
            if args.cold_cache
            else None
        )
        config = {
            "device": torch.cuda.get_device_name(),
            "arch": current_platform().arch,
            "torch": torch.__version__,
            "pdl": pdl_enabled(),
            "eps": EPS,
            "rounds": args.rounds,
            "iterations": args.iterations,
            "cold_cache": args.cold_cache,
            "ratio": "cute_dsl_us / flashinfer_us",
        }
        print(json.dumps(config), flush=True)
        for op in OPS:
            for rows in args.rows:
                for hidden in args.hidden:
                    result = run_shape(
                        op,
                        rows,
                        hidden,
                        rounds=args.rounds,
                        events=events,
                        cold_cache=cold_cache,
                        stream=stream,
                    )
                    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
