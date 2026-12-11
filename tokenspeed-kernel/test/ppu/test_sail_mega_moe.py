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

"""Native PPU MegaMoE routes, empty ranks, graph masks and workspace rebuilding."""

from __future__ import annotations

import gc
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from test_sail_gemm_moe import _roundtrip
from tokenspeed_kernel.ops.moe import (
    moe_apply,
    moe_plan,
    moe_process_weights,
    moe_warmup,
)
from tokenspeed_kernel.ops.moe.deep_gemm import mega_moe_live_requests
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.sail_mega_moe import destroy_buffers
from tokenspeed_kernel.workspace import register_workspace_region

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu, reason="T-HEAD PPU required"
)


class SparseExperts(torch.nn.Module):
    """Exactly known sparse experts whose routes select different input columns."""

    def __init__(self, rank, world, hidden, intermediate, experts, topk):
        super().__init__()
        self.tp_size = 1
        self.ep_rank, self.ep_size = rank, world
        self.hidden_size, self.intermediate_size = hidden, intermediate
        self.num_experts, self.top_k = experts, topk
        self.num_local_experts = experts // world
        self.w13_input_layout = "concatenated"
        e, h, i = self.num_local_experts, hidden, intermediate
        w13 = torch.zeros((e, 2 * i, h // 2), device="cuda", dtype=torch.uint8)
        w2 = torch.zeros((e, h, i // 2), device="cuda", dtype=torch.uint8)
        rows = torch.arange(i, device="cuda")
        for local in range(e):
            expert = rank * e + local
            gate = (2 * rows + expert) % h
            up = (2 * rows + i + expert) % h
            w13[local, rows, gate // 2] = (2 << (gate % 2 * 4)).to(torch.uint8)
            w13[local, rows + i, up // 2] = (4 << (up % 2 * 4)).to(torch.uint8)
            w2[local, gate, rows // 2] = (2 << (rows % 2 * 4)).to(torch.uint8)
        scales = (
            torch.full((e, 2 * i, h // 32), 127, device="cuda", dtype=torch.uint8),
            torch.full((e, h, i // 32), 127, device="cuda", dtype=torch.uint8),
        )
        for name, tensor in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            (w13, scales[0], w2, scales[1]),
        ):
            self.register_parameter(
                name, torch.nn.Parameter(tensor, requires_grad=False)
            )

    def expected(self, x, ids, weights):
        xq = _roundtrip(x)
        output = torch.zeros_like(x, dtype=torch.float32)
        rows = torch.arange(self.intermediate_size, device=x.device)
        for row in range(x.shape[0]):
            for slot in range(ids.shape[1]):
                expert = int(ids[row, slot])
                if expert < 0:
                    continue
                gate_indices = (2 * rows + expert) % self.hidden_size
                up_indices = (
                    2 * rows + self.intermediate_size + expert
                ) % self.hidden_size
                activated = F.silu(xq[row, gate_indices]) * (2 * xq[row, up_indices])
                contribution = _roundtrip(activated.unsqueeze(0))[0]
                output[row, gate_indices] += contribution * weights[row, slot]
        return output.bfloat16()


def _run_worker(rank, world, port, target_shape):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    workspace_pool = torch.cuda.MemPool()
    register_workspace_region(lambda: torch.cuda.use_mem_pool(workspace_pool))
    _exercise_mega_moe(rank, world, target_shape)
    gc.collect()
    torch.cuda.empty_cache()
    ordinary_bytes = sum(
        s["total_size"]
        for s in torch.cuda.memory_snapshot()
        if tuple(s["segment_pool_id"]) == (0, 0)
    )
    assert ordinary_bytes == 0, ordinary_bytes
    dist.destroy_process_group()


def _exercise_mega_moe(rank, world, target_shape):
    hidden, intermediate, experts, topk = (
        (2560, 640, 512, 10) if target_shape else (1024, 128, 16, 4)
    )
    capacity = 8
    w = SparseExperts(rank, world, hidden, intermediate, experts, topk)
    plan = moe_plan(
        "mxfp4",
        activation="silu",
        input_dtype=torch.bfloat16,
        routing_mode="precomputed_topk",
        hidden=hidden,
        ispp=intermediate,
        num_experts=experts,
        top_k=topk,
        ep_size=world,
        internal_activation_dtype="mxfp4",
        activation_scale_calculation_mode="ceil",
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        combine_order="rank",
        fast_math=False,
        persistent_max_num_tokens_per_gpu=capacity,
        process_group=dist.group.WORLD,
        solution="mega_moe",
        features=frozenset({"cuda_graph"}),
    )
    assert plan["apply_kernel_name"] == "ppu_mxfp4_mega_moe_apply"
    moe_process_weights(plan, w)
    moe_warmup(plan, w, max_num_tokens=capacity)
    torch.manual_seed(100 + rank)
    x = torch.randint(-8, 9, (capacity, hidden), device="cuda").bfloat16() / 4
    # Alternate local and remote owners, with distinct expert IDs in each row.
    ids = (
        (
            torch.arange(topk, device="cuda")[None, :] * (experts // topk)
            + torch.arange(capacity, device="cuda")[:, None]
            + rank
        )
        .remainder(experts)
        .int()
    )
    scores = torch.rand((capacity, topk), device="cuda", dtype=torch.float32)
    scores /= scores.sum(-1, keepdim=True)

    def run(rows):
        return moe_apply(
            plan,
            x[:rows],
            w,
            None,
            routing_staged=False,
            topk_ids=ids[:rows],
            topk_weights=scores[:rows],
        )

    for rows in (1, 3, 8):
        actual = run(rows)
        expected = w.expected(x[:rows], ids[:rows], scores[:rows])
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    # The empty rank still owns experts requested by its active peer.
    rows = 0 if rank == 0 and world > 1 else 3
    actual = run(rows)
    expected = w.expected(x[:rows], ids[:rows], scores[:rows])
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    del actual, expected
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(capacity)
    live = mega_moe_live_requests(x.device)
    for active in (3, 0, 8):
        x.neg_()
        ids.add_(1).remainder_(experts)
        live.copy_(torch.tensor([active, capacity], device="cuda", dtype=torch.int32))
        graph.replay()
        expected = w.expected(x[:active], ids[:active], scores[:active])
        torch.testing.assert_close(captured[:active], expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(
            captured[active:], torch.zeros_like(captured[active:])
        )
    live.fill_(1)
    torch.cuda.synchronize()
    del graph, captured, expected

    # Destroy only after graphs retire, then recreate and execute using processed weights.
    for _ in range(2):
        dist.barrier()
        destroy_buffers()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_before = torch.cuda.mem_get_info()[0]
        actual = run(3)
        expected = w.expected(x[:3], ids[:3], scores[:3])
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        del actual, expected
        dist.barrier()
        destroy_buffers()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        assert torch.cuda.mem_get_info()[0] >= free_before
    dist.barrier()
    destroy_buffers()


@pytest.mark.parametrize("world,target_shape", [(1, False), (2, False), (2, True)])
def test_native_mega_moe_graph_and_lifecycle(world, target_shape):
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} PPU devices")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_run_worker, args=(world, port, target_shape), nprocs=world, join=True)
