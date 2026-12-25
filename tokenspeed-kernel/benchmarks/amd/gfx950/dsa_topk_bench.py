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

"""GFX950 FlashInfer-order DSA top-2048 selection under graph replay: every plan that can
serve a geometry (decode rows of 1-64 full-context rows of 8K, 30K and 64K
keys, 2048 causal prefill rows of 8K and 30K keys), forced through
``_dsa_topk_plan``, and the plan the dispatch picks (``*``). The "ties"
rows of 8K and 30K keys put about 4096 keys, spread over the whole row, on
the 1024th-largest score, so more keys equal the 2048th key than places
remain. Prints the median microseconds a call and, for the dispatched plan,
the time of LAYERS selections (one per full-indexer layer of a forward).

    python dsa_topk_bench.py [LAYERS]
"""

import statistics
import sys

import torch
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import flashinfer_topk, sparse_mla

TOPK, PAGE = 2048, 64
CALLS, REPLAYS = 20, 30
DECODE = [
    (rows, cols, data)
    for cols in (8192, 30720, 65536)
    for data in ("random", "ties")
    for rows in (1, 4, 16, 64)
    if data == "random" or cols < 65536
]
PREFILL = [(2048, cols, data) for data in ("random", "ties") for cols in (8192, 30720)]
TIED_KEYS = 4096


def _plans(rows, cols, device, is_decode):
    """Every plan the dispatch may pick for these rows in some batch."""
    plans = {"oneblock": sparse_mla._oneblock_launch_plan(cols, is_decode=is_decode)}
    if is_decode and cols > sparse_mla._MULTI_CTA_ONEBLOCK_MAX_COLS:
        block_n = (
            sparse_mla._MULTI_CTA_WIDE_BLOCK_N
            if rows >= sparse_mla._MULTI_CTA_WIDE_MIN_ROWS
            else sparse_mla._MULTI_CTA_BLOCK_N
        )
        for kind in ("multi-cta", "multi-cta-sampled"):
            plans[kind] = sparse_mla._TopKLaunchPlan(kind, block_n=block_n)
    groups = sparse_mla._residency_safe_homogeneous_groups(rows, cols, device)
    if groups is not None:
        plans["persistent-homogeneous"] = sparse_mla._TopKLaunchPlan(
            "persistent-homogeneous",
            groups_per_row=groups,
            block_n=sparse_mla._PERSISTENT_BLOCK_N,
        )
    return plans


def _inputs(rows, cols, data, device, is_decode):
    generator = torch.Generator(device=device).manual_seed(rows * cols)
    logits = torch.randn((rows, cols), device=device, generator=generator)
    if data == "ties":
        tied = torch.rand((rows, cols), device=device, generator=generator)
        tied_score = torch.topk(logits, TOPK // 2, dim=1).values[:, -1:]
        logits = torch.where(tied < TIED_KEYS / cols, tied_score, logits)
    if is_decode:
        seq_lens = torch.full((rows,), cols, dtype=torch.int32, device=device)
        block_table = torch.stack(
            [
                torch.randperm(cols // PAGE, device=device, generator=generator)
                for _ in range(rows)
            ]
        ).int()
        return logits, dict(
            row_starts=seq_lens,
            row_ends=seq_lens,
            block_table=block_table,
            page_size=PAGE,
        )
    # A causal chunk of rows at the end of the context.
    row_ends = torch.arange(cols - rows + 1, cols + 1, dtype=torch.int32, device=device)
    return logits, dict(row_starts=torch.zeros_like(row_ends), row_ends=row_ends)


def _time(rows, cols, data, plan, device, is_decode):
    logits, args = _inputs(rows, cols, data, device, is_decode)
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
    lens_out = torch.empty((rows,), dtype=torch.int32, device=device)
    dispatch = flashinfer_topk._dsa_topk_plan
    if plan is not None:
        flashinfer_topk._dsa_topk_plan = lambda *_, **__: plan
    try:

        def call():
            flashinfer_topk._dsa_topk_indices(
                logits,
                args["row_starts"],
                args["row_ends"],
                topk=TOPK,
                out=out,
                lens_out=lens_out,
                block_table=args.get("block_table"),
                page_size=args.get("page_size", 1),
            )

        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(CALLS):
                call()
    finally:
        flashinfer_topk._dsa_topk_plan = dispatch
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(REPLAYS):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / CALLS)
    return statistics.median(times)


def main():
    layers = int(sys.argv[1]) if len(sys.argv) > 1 else 21
    device = torch.device("cuda")
    print(
        f"{'mode':>7} {'data':>6} {'rows':>5} {'cols':>6} {'plan':>24}"
        f" {'us':>9} {'x layers':>9}"
    )
    for is_decode, geometries in ((True, DECODE), (False, PREFILL)):
        for rows, cols, data in geometries:
            dispatched = flashinfer_topk._dsa_topk_plan(
                rows, cols, TOPK, device, is_decode=is_decode
            ).kind
            for kind, plan in _plans(rows, cols, device, is_decode).items():
                median = _time(rows, cols, data, plan, device, is_decode)
                mark = "*" if kind == dispatched else " "
                total = f"{median * layers:9.1f}" if kind == dispatched else ""
                print(
                    f"{'decode' if is_decode else 'prefill':>7} {data:>6}"
                    f" {rows:5d} {cols:6d} {kind + mark:>24} {median:9.2f}"
                    f" {total:>9}"
                )


if __name__ == "__main__":
    main()
