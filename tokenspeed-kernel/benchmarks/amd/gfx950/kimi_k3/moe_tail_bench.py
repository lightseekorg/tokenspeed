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


"""Benchmark the Kimi-K3 MoE layer tail on eight gfx950 GPUs (one rank each).

Builds ``--layers`` layers with their own random weights (so the dense weights
do not stay in the MALL), captures one step of all layers' tails in a HIP graph
per rank, and replays it. Reports the mean launch time; ``--dump`` saves each
layer's outputs of the warmup steps, to compare two trees bit for bit.

Usage: python moe_tail_bench.py [--rows 8] [--request-rows 8] [--layers 6] [--dump]
"""

import argparse
import json
import os
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

TP = 8


def _random_experts(generator, device):
    def scales(*shape):
        return torch.randint(
            119, 122, shape, dtype=torch.uint8, device=device, generator=generator
        )

    return {
        "w13_weight": torch.randint(
            0,
            256,
            (896, 768, 1792),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        ),
        "w13_scale": scales(896, 768, 112),
        "w2_weight": torch.randint(
            0,
            256,
            (896, 3584, 192),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        ),
        "w2_scale": scales(896, 3584, 12),
    }


def _layer(tail, shape, rank, device, index, args):
    from tokenspeed_kernel.ops.model.kimi_k3 import (
        kimi_k3_moe_tail_expert_layout,
        pack_kimi_k3_moe_tail_layer,
    )
    from tokenspeed_kernel.ops.moe import moe_plan, moe_process_weights

    hidden, latent = 7168, 3584
    replicated = torch.Generator(device=device).manual_seed(7 + index)
    local = torch.Generator(device=device).manual_seed(100 + rank + 16 * index)

    def normal(generator, *s, std):
        return (torch.randn(s, device=device, generator=generator) * std).bfloat16()

    def norm(width):
        return (torch.rand(width, device=device, generator=replicated) + 0.5).bfloat16()

    weights = {
        "o_proj": normal(local, hidden, 1536, std=(1536 * TP) ** -0.5),
        "mlp_res_norm": norm(hidden),
        "mlp_res_proj": normal(replicated, hidden, std=1 / 64),
        "post_attention_norm": norm(hidden),
        "router": normal(replicated, 896, hidden, std=hidden**-0.5),
        "router_bias": torch.randn(896, device=device, generator=replicated) * 0.02,
        "latent_down": normal(replicated, latent, hidden, std=hidden**-0.5),
        "latent_norm": norm(latent),
        "latent_up": normal(replicated, hidden, latent, std=latent**-0.5),
        "shared_gate_up": normal(local, 1536, hidden, std=hidden**-0.5),
        "shared_down": normal(local, hidden, 768, std=6144**-0.5),
    }
    experts = _random_experts(local, device)
    moe = torch.nn.Module()
    moe.w13_weight = torch.nn.Parameter(experts["w13_weight"], requires_grad=False)
    moe.w13_weight_scale = torch.nn.Parameter(experts["w13_scale"], requires_grad=False)
    moe.w2_weight = torch.nn.Parameter(experts["w2_weight"], requires_grad=False)
    moe.w2_weight_scale = torch.nn.Parameter(experts["w2_scale"], requires_grad=False)
    plan = moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=384,
        internal_activation_dtype="input",
        expert_layout=kimi_k3_moe_tail_expert_layout(shape),
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    moe_process_weights(plan, moe)
    eps = {"mlp_res": 1e-5, "post_attention": 1e-5, "latent": 1e-5}
    if args.next_mix:
        eps["next_mix"] = 1e-5
    layer = pack_kimi_k3_moe_tail_layer(
        tail,
        layer_index=index,
        starts_step=index == 0,
        num_blocks=args.blocks,
        restarts_prefix=False,
        eps=eps,
        tensors={
            **weights,
            "w13": moe.w13_weight,
            "w13_scale": moe.w13_weight_scale,
            "w2": moe.w2_weight,
            "w2_scale": moe.w2_weight_scale,
        },
        writes_next_mix=args.next_mix,
    )
    return layer, (weights, moe)


def _inputs(rank, device, rows, index, args):
    from tokenspeed_kernel.ops.activation.triton import attnres_partial
    from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm
    from tokenspeed_kernel.ops.model.kimi_k3 import KimiK3NextMix

    replicated = torch.Generator(device=device).manual_seed(3000 + index)
    local = torch.Generator(device=device).manual_seed(4000 + 16 * index + rank)
    hidden = 7168
    attn = torch.randn((rows, 1536), device=device, generator=local).bfloat16()
    stream = torch.randn((rows, hidden), device=device, generator=replicated).bfloat16()
    blocks = torch.randn(
        (8, rows, hidden), device=device, generator=replicated
    ).bfloat16()
    attn_norm = None
    if args.gated_norm:
        projection = torch.randn(
            (rows, 6288), device=device, generator=local
        ).bfloat16()
        weight = torch.rand(128, device=device, generator=replicated) + 0.5
        attn_norm = KdaOutputNorm(projection[:, 4608:6144], weight.bfloat16(), 1e-5)
    next_mix = None
    if args.next_mix:
        score = (
            torch.randn(hidden, device=device, generator=replicated) / 64
        ).bfloat16()
        inorm = (
            torch.rand(hidden, device=device, generator=replicated) + 0.5
        ).bfloat16()
        partial = (
            torch.empty(rows, device=device),
            torch.empty(rows, device=device),
            torch.empty((rows, hidden), device=device),
        )
        attnres_partial(blocks[: args.blocks], score, 1e-5, partial)
        next_mix = KimiK3NextMix(score, inorm, partial, torch.empty_like(stream))
    return dict(
        attn=attn,
        stream=stream,
        blocks=blocks,
        attn_norm=attn_norm,
        next_mix=next_mix,
        out=torch.empty_like(stream),
    )


def _worker(rank, store, args):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=TP,
        timeout=timedelta(seconds=600),
    )
    from tokenspeed_kernel.ops.model.kimi_k3 import (
        KimiK3MoeTailShape,
        kimi_k3_moe_tail,
        prepare_kimi_k3_moe_tail,
    )

    shape = KimiK3MoeTailShape(
        rows=args.request_rows,
        hidden_size=7168,
        tp_size=8,
        num_heads=96,
        head_dim=128,
        num_experts=896,
        top_k=16,
        latent_size=3584,
        intermediate_size=3072,
        shared_intermediate_size=6144,
        weight_dtype="mxfp4",
        num_expert_groups=1,
        topk_groups=1,
        scoring_func="sigmoid",
        routed_scaling_factor=1.0,
        renormalize=True,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    tail = prepare_kimi_k3_moe_tail(
        shape, rank=rank, cpu_group=dist.group.WORLD, device=device
    )
    layers, keep, inputs = [], [], []
    for index in range(args.layers):
        layer, held = _layer(tail, shape, rank, device, index, args)
        layers.append(layer)
        keep.append(held)
        inputs.append(_inputs(rank, device, args.rows, index, args))
    torch.cuda.synchronize()

    def step():
        for index, (layer, x) in enumerate(zip(layers, inputs)):
            kimi_k3_moe_tail(
                layer,
                x["attn"],
                x["stream"],
                x["blocks"],
                x["out"],
                next_mix=x["next_mix"],
                attn_norm=x["attn_norm"],
            )

    # Compile and warm up eagerly (the first launch of each layer compiles).
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    if args.dump:
        torch.save(
            [
                (
                    x["out"].cpu(),
                    None if x["next_mix"] is None else x["next_mix"].out.cpu(),
                )
                for x in inputs
            ],
            os.path.join(args.out, f"dump{rank}.pt"),
        )
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(args.graph_steps):
                step()
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    results = []
    for rep in range(args.reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.steps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        launches = args.steps * args.graph_steps * args.layers
        results.append(start.elapsed_time(end) * 1000 / launches)
        dist.barrier()
    out = {"rank": rank, "us_per_launch": results}
    with open(os.path.join(args.out, f"rank{rank}.json"), "w") as f:
        json.dump(out, f)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--request-rows", type=int, default=8)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--graph-steps", type=int, default=4)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--dump", action="store_true")
    p.add_argument("--no-next-mix", dest="next_mix", action="store_false")
    p.add_argument("--no-gated-norm", dest="gated_norm", action="store_false")
    p.add_argument("--out", default="/tmp/moe_tail_bench")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker, args=(os.path.join(d, "store"), args), nprocs=TP, join=True)
    per_rank = []
    for rank in range(TP):
        with open(os.path.join(args.out, f"rank{rank}.json")) as f:
            per_rank.append(json.load(f))
    us = per_rank[0]["us_per_launch"]
    print(
        f"rows {args.rows}: us/launch reps {[round(u, 2) for u in us]} "
        f"min {min(us):.2f} median {sorted(us)[len(us) // 2]:.2f}"
    )


if __name__ == "__main__":
    main()
