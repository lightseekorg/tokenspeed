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

"""Run the SM107 FP8 K3 matrix against a Git revision on the same device."""

import argparse
import csv
import importlib
import itertools
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import cutlass
import tokenspeed_mla.mla_decode as candidate
import torch

FP8 = torch.float8_e4m3fn
ITERS = 20
ROUNDS = 15
WARMUP = 5


def load_baseline(revision, directory):
    # Only the wrapper and the SM107 implementation change in this experiment.
    # Give the old implementation a separate module name and CuTe compile cache.
    prefix = f"{revision}:tokenspeed-mla/python/tokenspeed_mla/"
    for filename, alias in [
        ("mla_decode_fp8_sm107", "before_sm107"),
        ("mla_decode", "before_decode"),
    ]:
        source = subprocess.check_output(
            ["git", "show", f"{prefix}{filename}.py"], text=True
        )
        source = source.replace(
            "from tokenspeed_mla.mla_decode_fp8_sm107 import",
            "from before_sm107 import",
        )
        (directory / f"{alias}.py").write_text(source)
    sys.path.insert(0, str(directory))
    return importlib.import_module("before_decode")


def reference(query, kv, tables, k):
    q_len = query.shape[1]
    visible = torch.arange(k - q_len + 1, k + 1, device="cuda")
    mask = torch.arange(k, device="cuda")[None, :] >= visible[:, None]
    outputs, lses = [], []
    for q, pages in zip(query, tables):
        cache = kv.view(torch.uint8).index_select(0, pages).view(FP8)
        cache = cache.reshape(k, 576).float()
        scores = (q.float() @ cache.T) * (192**-0.5)
        scores.masked_fill_(mask[:, None, :], -torch.inf)
        outputs.append(torch.softmax(scores, dim=-1) @ cache[:, :512])
        lses.append(torch.logsumexp(scores, dim=-1) / math.log(2))
    return torch.stack(outputs), torch.stack(lses)


def check(out, lse, expected, expected_lse):
    value = out.float()
    torch.testing.assert_close(value, expected, rtol=0.13, atol=0.1)
    torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=1e-3)
    error = ((value - expected).square().mean() / expected.square().mean()).sqrt()
    assert error < 0.05
    return dict(
        relative_rmse=float(error),
        max_lse_error=float((lse - expected_lse).abs().max()),
    )


def capture(backend, inputs, metadata, workspace, expected):
    output = torch.empty((*inputs[0][0].shape[:-1], 512), device="cuda", dtype=FP8)

    def launch(index):
        query, kv = inputs[index % len(inputs)]
        return backend.tokenspeed_mla_decode(
            query=query,
            kv_cache=kv,
            out=output,
            workspace_buffer=workspace,
            **metadata,
        )

    out, lse = launch(ITERS - 1)
    eager = check(out, lse, *expected)
    stream = torch.cuda.current_stream()
    graph = torch.cuda.CUDAGraph()
    start, stop = [
        torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
    ]
    with torch.cuda.graph(graph, stream=stream):
        start.record()
        for i in range(ITERS):
            out, lse = launch(i)
        stop.record()
    output.fill_(float("nan"))
    graph.replay()
    replay = check(out, lse, *expected)
    return graph, start, stop, out, lse, dict(eager=eager, replay=replay)


def run_case(old, baseline_layout, b, q, k, h, workspace, l2_bytes, reverse):
    torch.manual_seed(42)
    pages = b * k // 64
    copies = next(n for n in [2, 4, 5, 10, 20] if n * b * k * 576 >= 4 * l2_bytes)
    tables = torch.randperm(pages, dtype=torch.int32, device="cuda").view(b, -1)
    lengths = torch.full((b,), k, dtype=torch.int32, device="cuda")
    inputs = []
    for _ in range(copies):
        query = torch.randn((b, q, h, 576), dtype=torch.bfloat16, device="cuda").to(FP8)
        kv = torch.randn((pages, 64, 576), dtype=torch.bfloat16, device="cuda").to(FP8)
        inputs.append((query, kv))
    metadata = dict(
        block_tables=tables,
        seq_lens=lengths,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
        max_seq_len=k,
        is_var_seq=False,
        causal_mask=True,
        min_split_kv=1,
        enable_pdl=False,
        return_lse=True,
    )
    expected = reference(*inputs[-1], tables, k)
    captures = [
        capture(v, inputs, metadata, workspace, expected) for v in [old, candidate]
    ]
    samples = [[], []]
    for rep in range(-WARMUP, ROUNDS):
        order = [1, 0] if (rep + reverse) % 2 else [0, 1]
        for idx in order:
            captures[idx][0].replay()
        torch.cuda.synchronize()
        if rep >= 0:
            for idx, (_, start, stop, *_) in enumerate(captures):
                samples[idx].append(start.elapsed_time(stop) * 1000 / ITERS)
    before, after = map(statistics.median, samples)
    if baseline_layout == "packed":
        # The first two rounds only returned the first three fields.
        old_tile, old_splits, old_bytes = old._plan_sm107_decode(
            b, q * h, 512, k, 1, FP8
        )[:3]
    else:
        old_tile = 256
        old_splits, old_bytes = old._get_sm107_split_kv_and_workspace_size(
            b,
            math.ceil(q * h / old_tile),
            old_tile,
            512,
            4 * old.get_max_active_clusters(4),
            k,
            1,
        )
    tile, splits, size, preferred_batches, partial_fp16 = candidate._plan_sm107_decode(
        b, q * h, 512, k, 1, FP8
    )
    stats = dict(
        batch=b,
        q=q,
        kv=k,
        heads=h,
        tile=tile,
        before_tile=old_tile,
        before_splits=old_splits,
        after_splits=splits,
        before_bytes=old_bytes,
        after_bytes=size,
        split_batches=(
            b - preferred_batches if splits == 2 else b if splits > 1 else 0
        ),
        partial_dtype=("none" if splits == 1 else "fp16" if partial_fp16 else "fp32"),
        before_us=before,
        after_us=after,
        speedup=before / after,
        relative_rmse=captures[1][-1]["replay"]["relative_rmse"],
        max_lse_error=captures[1][-1]["replay"]["max_lse_error"],
    )
    return dict(
        stats=stats,
        copies=copies,
        samples_us=samples,
        accuracy=[cap[-1] for cap in captures],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "--baseline-layout",
        choices=("m256", "packed"),
        required=True,
        help="Choose the original M256 planner or the packed M128/M256 planner for baseline metadata.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (10, 7)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_stream(torch.cuda.Stream())
    props = torch.cuda.get_device_properties(0)
    workspace = torch.empty(256 * 1024**2, dtype=torch.int8, device="cuda")
    settings = dict(
        baseline=args.baseline,
        reverse=args.reverse,
        torch=torch.__version__,
        cutlass=cutlass.__version__,
        sms=props.multi_processor_count,
        l2=props.L2_cache_size,
        clusters=[candidate.get_max_active_clusters(n) for n in (2, 4)],
        warmup=WARMUP,
        rounds=ROUNDS,
        calls_per_graph=ITERS,
    )
    cases = [
        (b, q, k, h)
        for b, k, q, h in itertools.product(
            (1, 4, 16, 64), (65536, 131072), (4, 8), (96, 12)
        )
        if q == 4 or h == 96
    ]
    results = []
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        old = load_baseline(args.baseline, Path(temp))
        for case in cases[::-1] if args.reverse else cases:
            result = run_case(
                old,
                args.baseline_layout,
                *case,
                workspace,
                props.L2_cache_size,
                args.reverse,
            )
            results.append(result)
            row = result["stats"]
            print(
                case,
                *(f"{row[key]:.4f}" for key in ("before_us", "after_us", "speedup")),
                flush=True,
            )
            args.output.write_text(
                json.dumps(dict(settings=settings, results=results), indent=2) + "\n"
            )
    with args.output.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=results[0]["stats"].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(r["stats"] for r in results)
    for h, q in [(96, None), (96, 4), (96, 8), (12, 4)]:
        ratios = [
            r["stats"]["speedup"]
            for r in results
            if r["stats"]["heads"] == h and (q is None or r["stats"]["q"] == q)
        ]
        print(h, q, statistics.geometric_mean(ratios))


if __name__ == "__main__":
    main()
