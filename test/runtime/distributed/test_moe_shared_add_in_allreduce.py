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

"""A MoE block's separate shared expert added in the fused all-reduce.

With ``SHARED_ADD_IN_ALLREDUCE`` a block whose shared expert runs on its own
returns the routed experts' finalized rows and the shared rows uncombined
(``MoEBlock.forward_deferred_combine``), and the fused all-reduce + residual
+ RMSNorm that consumes them adds them as one route of weight 1. That is
bitwise the block's own BF16 add followed by the fused all-reduce: on one
rank (where the manager combines first) and over four ranks on CDNA4, where
the row-owned Iris kernel takes the combine (one launch less).
"""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
HIDDEN = 4096
INTERMEDIATE = 256
EXPERTS = 8
TOP_K = 2
ROWS = (1, 4, 16)


def _block(fusions, device, seed):
    """A BF16 MoE block with a separate shared expert (TP 1 here: each rank's
    block stands for its tensor-parallel partial)."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.activation import SiluAndMul
    from tokenspeed.runtime.layers.mlp import GatedMLP
    from tokenspeed.runtime.layers.moe.block import MoEBlock
    from tokenspeed.runtime.layers.moe.expert import MoELayer
    from tokenspeed.runtime.layers.moe.topk import TopK
    from tokenspeed.runtime.model_loader.loader import run_post_load_hooks
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype

    generator = torch.Generator(device=device).manual_seed(seed)
    dense = Mapping(rank=0, world_size=1).dense
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        gate = torch.nn.Linear(HIDDEN, EXPERTS, bias=False)
        experts = MoELayer(
            top_k=TOP_K,
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            quant_config=None,
            layer_index=0,
            prefix="model.layers.0.mlp",
        )
        shared = GatedMLP.tensor_parallel(
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            activation=SiluAndMul(),
            tp_rank=dense.tp_rank,
            tp_size=dense.tp_size,
            tp_group=dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=None,
            prefix="model.layers.0.mlp.shared_experts",
        )
    for module in (gate, experts, shared):
        for param in module.parameters():
            param.data.copy_(
                torch.randn(param.shape, device=device, generator=generator) * 0.05
            )
    topk = TopK(
        top_k=TOP_K,
        renormalize=True,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        correction_bias=torch.zeros(EXPERTS, device=device),
        routed_scaling_factor=2.5,
        output_format=experts.topk_output_format,
        router_bias_space="score",
    )
    # Built on the device, as the loader builds models.
    with torch.device(device):
        block = MoEBlock(gate, topk, experts, shared, None, fusions)
    run_post_load_hooks(block, torch.device(device))
    return block


def _kernel_names(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }


def _norm(device):
    from tokenspeed.runtime.layers.layernorm import RMSNorm

    norm = RMSNorm(HIDDEN).to(device)
    norm.weight.data.copy_(torch.linspace(0.5, 1.5, HIDDEN, device=device))
    return norm


def _manager(mapping, norm):
    from tokenspeed.runtime.distributed.comm_manager import CommManager

    return CommManager(
        mapping=mapping,
        layer_id=1,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        input_layernorm=norm,
        post_attn_layernorm=norm,
        query_sharded=False,
    )


@torch.no_grad()
def test_deferred_shared_add_is_the_blocks_add_on_one_rank() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
    from tokenspeed.runtime.layers.moe.block import MoEBlockFusion

    block = _block((MoEBlockFusion.SHARED_ADD_IN_ALLREDUCE,), "cuda", seed=0)
    assert block.defers_combine(1) and not block.defers_combine(0)
    # Without the fusion the block keeps its add.
    assert not _block((), "cuda", seed=0).defers_combine(4)
    manager = _manager(Mapping(rank=0, world_size=1), _norm("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(1)
    for m in ROWS:
        x = torch.randn(m, HIDDEN, device="cuda", generator=generator).bfloat16()
        residual = torch.randn(m, HIDDEN, device="cuda", generator=generator)
        residual = residual.bfloat16()
        deferred = block.forward_deferred_combine(x, m, m)
        assert isinstance(deferred, DeferredMoECombine) and deferred.num_tokens == m
        combined = block(x, m, m)
        torch.testing.assert_close(deferred.finalize(), combined, rtol=0, atol=0)
        got = manager.input_reduce_norm(deferred, residual.clone(), ctx=None)
        want = manager.input_reduce_norm(combined, residual.clone(), ctx=None)
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.no_grad()
def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.moe.block import MoEBlockFusion
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    try:
        group = tuple(range(WORLD))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        assert prepare_all_reduce_runtime([group], torch.bfloat16, backend=None)
        # As the server sets it (--enable-allreduce-fusion).
        global_server_args_dict["enable_allreduce_fusion"] = True

        # A different partial on each rank.
        block = _block((MoEBlockFusion.SHARED_ADD_IN_ALLREDUCE,), device, seed=rank)
        manager = _manager(Mapping(rank=rank, world_size=WORLD), _norm(device))
        generator = torch.Generator(device=device).manual_seed(7)
        for m in ROWS:
            assert manager.should_fuse_input(m, ctx=None) and block.defers_combine(m)
            x = torch.randn(m, HIDDEN, device=device, generator=generator).bfloat16()
            residual = torch.randn(m, HIDDEN, device=device, generator=generator)
            residual = residual.bfloat16()
            deferred = block.forward_deferred_combine(x, m, m)
            got = manager.input_reduce_norm(deferred, residual.clone(), ctx=None)
            want = manager.input_reduce_norm(block(x, m, m), residual.clone(), ctx=None)
            torch.cuda.synchronize()
            for a, b in zip(got, want, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            # The combine ran inside the fused all-reduce: no finalize launch.
            kernels = _kernel_names(
                lambda: manager.input_reduce_norm(deferred, residual.clone(), ctx=None)
            )
            assert any("lamport_residual_rmsnorm" in k for k in kernels), kernels
            assert not any("finalize" in k for k in kernels), sorted(kernels)
        dist.barrier(group=coordination)
    finally:
        dist.destroy_process_group()


def test_deferred_shared_add_over_four_ranks(tmp_path) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    if not current_platform().is_cdna4:
        pytest.skip("the row-owned fused combine runs on CDNA4")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=WORLD,
        join=True,
    )
