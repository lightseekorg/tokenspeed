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

"""K3.1 KVP8 decode owned top-k under graph replay, eight ranks: the gathered
selection (Iris pull of every rank's scores with the query riding them, then
``dsa_select_owned_candidates``) against the gather-merge with the query
riding it (or pulled alone), and each without the query.

    torchrun --standalone --nproc-per-node 8 topk_gather_merge_bench.py [ROWS ...]
"""

import os
import statistics
import sys

import torch
import torch.distributed as dist

TOPK, PAGE, RIDER = 2048, 64, 12 * 576
CALLS, REPLAYS = 20, 25


def _inputs(rows, rank, device, band):
    generator = torch.Generator(device=device).manual_seed(1000 * rows + rank)
    pages = 64
    table = torch.arange(pages, device=device, dtype=torch.int32).repeat(rows, 1)
    positions = torch.stack(
        [
            torch.randperm(pages * PAGE, device=device, generator=generator)[:TOPK]
            for _ in range(rows)
        ]
    ).int()
    scores = torch.rand((rows, TOPK), device=device, generator=generator)
    if band == "wide":
        scores = torch.randn((rows, TOPK), device=device, generator=generator) * 4
    elif band == "skewed" and rank == 1:
        scores += 100.0
    elif band == "crowded":
        # Most scores below zero, the best ones above, as in real decode rows.
        scores = torch.randn((rows, TOPK), device=device, generator=generator) - 2
    rider = torch.randint(
        0, 256, (rows, RIDER), device=device, dtype=torch.uint8, generator=generator
    )
    requests = torch.arange(rows, device=device, dtype=torch.int32)
    return scores, positions, table, requests, rider


def main():
    rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    group = dist.new_group(backend="nccl")
    from tokenspeed_kernel.ops.attention.dsa import dsa_select_owned_candidates
    from tokenspeed_kernel.ops.communication._iris import (
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
        IrisTopkGatherMerge,
    )
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
        IrisPullExchange,
    )

    row_counts = [int(arg) for arg in sys.argv[1:]] or [12, 48, 96, 288]
    world = dist.get_world_size()
    max_rows = max(row_counts)
    ctx = get_or_create_context(heap_size=1 << 29)
    peers = IrisGroup(ctx, group, rank, device)
    merge = IrisTopkGatherMerge(peers, max_rows, RIDER)
    pull = IrisPullExchange(peers, max_rows * (TOPK * 4 + RIDER))
    peers.finish_prepare()

    def gathered(scores, positions, table, requests, rider, out, lens):
        rows = positions.shape[0]
        score_bytes = 0 if scores is None else rows * TOPK * 4
        send = pull.input(score_bytes + (0 if rider is None else rider.numel()))
        if rider is not None:
            send[score_bytes:].view(rows, -1).copy_(rider)
        result = torch.empty((world, send.numel()), dtype=torch.uint8, device=device)
        pull.all_gather(result.flatten(), send)
        return result

    def current(scores, positions, table, requests, rider, out, lens):
        rows = scores.shape[0]
        # The scorer writes the scores where the pull reads them.
        result = gathered(scores, positions, table, requests, rider, out, lens)
        dsa_select_owned_candidates(
            result[:, : rows * TOPK * 4].view(torch.float32).view(world, rows, TOPK),
            positions,
            table,
            requests,
            rank=rank,
            topk=TOPK,
            page_size=PAGE,
            solution=None,
            out=out,
            lens_out=lens,
        )

    def fused(scores, positions, table, requests, rider, out, lens):
        merge.select(
            scores,
            positions,
            table,
            requests,
            page_size=PAGE,
            out=out,
            lens_out=lens,
            rider=rider,
            gathered_rider=torch.empty(
                (world, *rider.shape), dtype=torch.uint8, device=device
            ),
        )

    def new(scores, positions, table, requests, rider, out, lens):
        merge.select(
            scores, positions, table, requests, page_size=PAGE, out=out, lens_out=lens
        )
        if rider is not None:
            send = pull.input(rider.numel())
            send.view(rider.shape).copy_(rider)
            result = torch.empty(
                (world, send.numel()), dtype=torch.uint8, device=device
            )
            pull.all_gather(result.flatten(), send)

    def time_graph(fn, args):
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.graph(graph):
            for _ in range(CALLS):
                fn(*args)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        times = []
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        for _ in range(REPLAYS):
            dist.barrier()
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) * 1000 / CALLS)
        median = statistics.median(times)
        every = [None] * world
        dist.all_gather_object(every, median)
        return max(every), statistics.median(every)

    if rank == 0:
        print(
            f"{'band':>7} {'rows':>5} {'variant':>22} {'max-rank us':>12} {'median-rank us':>15}"
        )
    for band in ("uniform", "wide", "skewed", "crowded"):
        for rows in row_counts:
            scores, positions, table, requests, rider = _inputs(
                rows, rank, device, band
            )

            def stage():
                # The current path reads the scores in the pull buffer, where
                # the query-only pull writes the query.
                pull.input(rows * TOPK * 4).view(torch.float32).view(rows, TOPK).copy_(
                    scores
                )

            stage()
            outs = [
                (
                    torch.empty((rows, TOPK), dtype=torch.int32, device=device),
                    torch.empty((rows,), dtype=torch.int32, device=device),
                )
                for _ in range(2)
            ]
            current(scores, positions, table, requests, None, *outs[0])
            new(scores, positions, table, requests, None, *outs[1])
            torch.cuda.synchronize()
            assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(
                outs[0][1], outs[1][1]
            ), f"rank {rank}: rows {rows} {band} differ"
            variants = [
                ("current (scores+query)", current, rider),
                ("new (merge, query in)", fused, rider),
                ("new (merge + query)", new, rider),
                ("current (scores only)", current, None),
                ("new (merge only)", new, None),
                ("query pull only", gathered, rider),
            ]
            for name, fn, ride in variants:
                if band not in ("uniform", "crowded") and (
                    ride is not None or fn is gathered
                ):
                    continue
                args = (scores, positions, table, requests, ride, *outs[0])
                if fn is gathered:
                    args = (None, positions, table, requests, ride, *outs[0])
                stage()
                worst, middle = time_graph(fn, args)
                if rank == 0:
                    print(
                        f"{band:>7} {rows:>5} {name:>22} {worst:12.1f} {middle:15.1f}"
                    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
