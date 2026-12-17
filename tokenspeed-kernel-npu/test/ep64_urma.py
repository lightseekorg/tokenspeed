# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Run with torchrun on eight contiguous nodes of eight Ascend 950 devices."""

import os

import deep_gemm
import torch
import torch.distributed as dist
import torch_npu


def main():
    rank = int(os.environ["RANK"])
    torch.set_num_threads(1)
    lr = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(lr)
    dev = torch.device(f"npu:{lr}")
    dist.init_process_group(backend="hccl")
    size = dist.get_world_size()
    assert size == 64 and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    ctrl = dist.new_group(backend="gloo")
    hidden, inter, local, topk, m = 5120, 2304, 7, 6, 1024
    sym = deep_gemm.SymmBuffer(
        dist.group.WORLD,
        local * size,
        32768,
        topk,
        hidden,
        inter,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        activation="swiglu",
    )
    gen = torch.Generator().manual_seed(1215000 + rank)

    def weight(rows, cols, shared=False):
        shape = (rows,) if shared else (local, rows)
        if shared:
            w = torch.randn((*shape, cols), generator=gen).to(torch.float8_e4m3fn)
        else:
            w = torch.randint(
                -128, 128, (*shape, cols // 2), generator=gen, dtype=torch.int8
            )
        sf = torch.full(
            (*shape, cols // 64), 0x7979 if shared else 0x7777, dtype=torch.int16
        )
        return w.to(dev), sf.to(dev)

    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        weight(2 * inter, hidden), weight(hidden, inter)
    )
    s1, s2 = deep_gemm.transform_weights_for_mega_moe(
        weight(2 * inter, hidden, True), weight(hidden, inter, True)
    )
    x = torch.randn((m, hidden), generator=gen).to(torch.float8_e4m3fn)
    sym.x[:m].copy_(x.to(dev))
    sym.x_sf[:m].fill_(0x7F7F)
    sym.topk_weights[:m].fill_(1.0 / topk)
    stats = torch.zeros(local, dtype=torch.int32, device=dev)

    def step(ids):
        n = ids.size(0)
        sym.topk_idx[:n].copy_(ids)
        out = torch.empty((n, hidden), dtype=torch.bfloat16, device=dev)
        stats.zero_()
        deep_gemm.fp8_fp4_mega_moe(
            out,
            l1,
            l2,
            sym,
            shared_l1_weights=s1,
            shared_l2_weights=s2,
            cumulative_local_expert_recv_stats=stats,
            activation="swiglu",
            activation_clamp=None,
            fast_math=True,
            low_latency=True,
        )
        return out, stats.clone()

    def check(label, route, expected):
        actual, counts = step(route)
        torch.npu.synchronize()
        bad = not torch.equal(actual, expected[0]) or not torch.equal(
            counts, expected[1]
        )
        failures = torch.tensor([int(bad)])
        dist.all_reduce(failures, group=ctrl)
        if failures.item():
            raise AssertionError(f"{label} failed on {failures.item()} ranks")
        if rank == 0:
            print(f"PASS {label}", flush=True)

    # Alternate between policies on the same lease and repeat the smallest
    # case after the largest. Skewed routes exercise the ring overflow path.
    cases = {}
    slots = torch.arange(topk)[None, :]
    for n in (32, 64, 128, 256, 512, 1024, 137):
        uniform = (
            torch.arange(n)[:, None] * topk + rank * local + slots * (local + 1)
        ) % (size * local)
        random = torch.rand((n, size * local), generator=gen).topk(topk).indices
        for kind, routes in (("uniform", uniform), ("random", random)):
            cases[f"{kind}-{n}"] = routes.to(dev)
    cases["skewed"] = slots.expand(256, -1).contiguous().to(dev)
    cases["masked"] = cases["uniform-32"].clone()
    cases["masked"][:, 2:] = -1
    baseline = {label: step(ids) for label, ids in cases.items()}
    torch.npu.synchronize()
    dist.barrier(group=ctrl)
    sym.handle.enable_urma()
    dist.barrier(group=ctrl)
    if not rank:
        print("Dual-plane queues initialized", flush=True)
    for label, ids in cases.items():
        check(label, ids, baseline[label])
    check("reuse", cases["uniform-32"], baseline["uniform-32"])
    torch.npu.synchronize()
    dist.barrier(group=ctrl)
    sym.destroy()
    dist.destroy_process_group(ctrl)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
