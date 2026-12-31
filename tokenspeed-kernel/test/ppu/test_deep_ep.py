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

"""Run with torchrun --nproc-per-node=2 -m pytest on T-HEAD PPU."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.deep_ep import (
    DeepEPBuffer,
    DeepEPDispatcher,
    DeepEPMode,
    prepare_deepep_buffer,
)
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu or int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="launch on multiple PPUs with torchrun",
)


@dataclass
class Geometry:
    group: dist.ProcessGroup
    world_size: int
    hidden_size: int = 2560
    num_experts: int = 16
    top_k: int = 4
    low_latency_max_num_tokens_per_gpu: int = 16
    params_dtype: torch.dtype = torch.bfloat16


@pytest.fixture(scope="module")
def geometry():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    config = Geometry(dist.group.WORLD, dist.get_world_size())
    prepare_deepep_buffer(
        group=config.group,
        hidden_size=config.hidden_size,
        num_experts=config.num_experts,
        deepep_mode="auto",
        max_dispatch_tokens_per_rank=config.low_latency_max_num_tokens_per_gpu,
    )
    yield config
    dist.barrier()
    dist.destroy_process_group()


def _inputs(config, rows):
    rank = dist.get_rank()
    x = (torch.arange(rows, device="cuda")[:, None] + rank + 1).bfloat16()
    x = x.expand(-1, config.hidden_size).contiguous() * 0.125
    ids = (
        torch.arange(rows * config.top_k, device="cuda").view(rows, config.top_k) + rank
    ) % config.num_experts
    weights = torch.ones_like(ids, dtype=torch.float32)
    return x, ids, weights


@pytest.mark.parametrize("low_latency", [False, True])
@pytest.mark.parametrize("empty_owner", [False, True])
def test_dispatch_combine_and_graph(geometry, low_latency, empty_owner):
    dispatcher = DeepEPDispatcher(
        geometry,
        deepep_mode=DeepEPMode.auto,
        async_finish=False,
        return_recv_hook=True,
        use_fp8=False,
    )
    rows = 0 if empty_owner and dist.get_rank() == 0 else 8

    def run(x, ids, weights):
        recv, recv_ids, recv_weights, _, _, _, _ = dispatcher.dispatch(
            x, ids, weights, low_latency=low_latency
        )
        if low_latency:
            return dispatcher.combine(recv.clone(), ids, weights, low_latency=True)
        output = recv * torch.where(recv_ids >= 0, recv_weights, 0).sum(
            -1, keepdim=True
        )
        return dispatcher.combine(
            output.to(recv.dtype), recv_ids, recv_weights, low_latency=False
        )

    x, ids, weights = _inputs(geometry, rows)
    expected = x * geometry.top_k
    if not low_latency:
        # The dispatcher must not retain per-request storage after combine.
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        for _ in range(2):
            torch.testing.assert_close(
                run(*_inputs(geometry, rows)), expected, rtol=0, atol=0
            )
            gc.collect()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before
        return

    for _ in range(2):
        torch.testing.assert_close(run(x, ids, weights), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(x, ids, weights)
    for shift in (1, 3):
        x.add_(0.125)
        ids.copy_((ids + shift) % geometry.num_experts)
        DeepEPBuffer.set_dispatch_mode_as_low_latency()
        graph.replay()
        torch.testing.assert_close(actual, x * geometry.top_k, rtol=0, atol=0)


class Experts(torch.nn.Module):
    def __init__(self, config, intermediate, mxfp4):
        super().__init__()
        from ppu.test_sail_gemm_moe import Experts as QuantizedExperts

        self.ep_size = config.world_size
        self.ep_rank = dist.get_rank()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.w13_input_layout = "concatenated"
        self.intermediate = intermediate
        torch.manual_seed(731)
        self.reference = None
        if mxfp4:
            self.reference = QuantizedExperts(
                config.hidden_size, intermediate, config.num_experts, 0
            )
            full = dict(self.reference.named_parameters())
        else:
            shape = (config.num_experts, 2 * intermediate, config.hidden_size)
            down = (config.num_experts, config.hidden_size, intermediate)
            full = {
                name: torch.randn(size, device="cuda", dtype=torch.bfloat16) * 0.02
                for name, size in (("w13_weight", shape), ("w2_weight", down))
            }
        self.full_weights = full
        for name, value in full.items():
            shard = value.chunk(config.world_size)[self.ep_rank].clone()
            self.register_parameter(
                name, torch.nn.Parameter(shard, requires_grad=False)
            )

    def expected(self, x, ids, scores):
        if self.reference is not None:
            return self.reference.expected(x, ids, scores)[0]
        output = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(self.num_experts):
            rows, slots = torch.where(ids == expert)
            if not rows.numel():
                continue
            gate_up = (
                x[rows].float() @ self.full_weights["w13_weight"][expert].float().t()
            )
            gate, up = gate_up.bfloat16().float().chunk(2, -1)
            activated = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            result = activated @ self.full_weights["w2_weight"][expert].float().t()
            output.index_add_(
                0, rows, result.bfloat16().float() * scores[rows, slots, None]
            )
        return output.bfloat16()


@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("low_latency", [False, True])
def test_dispatched_experts_match_reference(geometry, low_latency, mxfp4):
    from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights

    torch.backends.cuda.matmul.allow_tf32 = False
    w = Experts(geometry, 160, mxfp4)
    plan = moe_plan(
        "mxfp4" if mxfp4 else "unquant",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        a2a_backend="deepep",
        ep_size=geometry.world_size,
        ispp=w.intermediate,
        hidden=geometry.hidden_size,
        num_experts=geometry.num_experts,
        top_k=geometry.top_k,
        internal_activation_dtype="mxfp4" if mxfp4 else "input",
        activation_scale_calculation_mode="ceil" if mxfp4 else None,
        process_group=geometry.group,
        deepep_mode="auto",
        deepep_low_latency_max_num_tokens_per_gpu=geometry.low_latency_max_num_tokens_per_gpu,
        solution="deep_gemm" if low_latency else None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
    )
    assert (
        plan["apply_kernel_name"]
        == f"deep_gemm_ppu_{'mxfp4' if mxfp4 else 'bf16'}_deepep_moe_apply"
    )
    moe_process_weights(plan, w)
    torch.manual_seed(1900 + dist.get_rank())
    x = torch.randn(8, geometry.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = (
        torch.rand(8, geometry.num_experts, device="cuda").topk(geometry.top_k).indices
    )
    scores = torch.rand_like(ids, dtype=torch.float32).softmax(-1)
    expected = w.expected(x, ids, scores)

    def run():
        return moe_apply(
            plan,
            x,
            w,
            None,
            routing_staged=False,
            topk_ids=ids,
            topk_weights=scores,
            low_latency=low_latency,
            num_tokens_global=8 * geometry.world_size,
        )

    for _ in range(2):
        actual = run()
    torch.testing.assert_close(
        actual, expected, rtol=0.025, atol=0.003 if mxfp4 else 2e-4
    )
    if not low_latency:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for shift in (1, 3):
        x.mul_(0.75)
        ids.copy_((ids + shift) % geometry.num_experts)
        DeepEPBuffer.set_dispatch_mode_as_low_latency()
        graph.replay()
        torch.testing.assert_close(
            actual,
            w.expected(x, ids, scores),
            rtol=0.025,
            atol=0.003 if mxfp4 else 2e-4,
        )
