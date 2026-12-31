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

"""PPU expert and residual projection warmup, memory release and Graph replay."""

import gc
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import moe_apply
from tokenspeed_kernel.ops.moe._triton.bf16 import _stage1_kernel, _stage2_kernel
from tokenspeed_kernel.ops.moe._triton.common import _routing_kernel
from tokenspeed_kernel.ops.moe.routed_norm import moe_finalize_add_shared
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.workspace import register_workspace_region

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU required")


def _run_isolated(check, *args):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'tokenspeed-kernel/test'); "
            f"from test.runtime.test_ppu_moe_lifecycle import {check.__name__} as check; "
            f"check(*{args!r})",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=600,
    )


def _ordinary_bytes():
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_ppu_moe_lifecycle(bf16_backend, hidden, intermediate):
    from tokenspeed_kernel_ppu.ops.moe.routing import _finalize_kernel
    from utils import assert_no_triton_compile

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.models.qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
    from tokenspeed.runtime.models.qwen4_exp import _warmup_qwen4_kernels
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.set_default_dtype(torch.bfloat16)
    mapping = Mapping(rank=0, world_size=1)
    global_server_args_dict.update(
        mapping=mapping,
        chunked_prefill_size=256,
        max_num_seqs=32,
        max_cudagraph_capture_size=32,
        speculative_num_draft_tokens=4,
        numerics="auto",
        enable_memory_saver=False,
    )
    moe_utils.ALL2ALL_BACKEND = moe_utils.All2AllBackend.NONE
    config = Qwen4ExpTextConfig(
        hidden_size=hidden,
        num_experts=16,
        num_experts_per_tok=10,
        moe_intermediate_size=intermediate,
        shared_expert_intermediate_size=0,
    )
    quant = Mxfp4Config.from_config({"quant_method": "mxfp4", "ignore": []})
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        blocks = torch.nn.ModuleList()
        for q in (None, quant):
            moe_utils.MOE_BACKEND = (
                bf16_backend if q is None else moe_utils.MoeBackend.AUTO
            )
            blocks.append(
                Qwen3_5MoeSparseMoeBlock(
                    config, mapping, q, layer_index=0, prefix="model.layers.0.mlp"
                )
            )
        with torch.no_grad():
            for block in blocks:
                for name, parameter in block.named_parameters():
                    if parameter.dtype == torch.uint8:
                        parameter.fill_(120 if "scale" in name else 0x22)
                    else:
                        parameter.uniform_(-0.02, 0.02)
                block.experts.process_weights_after_loading(block.experts)
        _warmup_qwen4_kernels(blocks)
    with saver.named_region("executor_inputs"):
        x = torch.randn(256, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
        ids = torch.arange(2560, device="cuda", dtype=torch.int32).view(256, 10) % 16
        weights = torch.full((256, 10), 0.1, device="cuda", dtype=torch.float32)

    def forward(index, rows):
        experts = blocks[index].experts
        routes, _, row_map = moe_apply(
            experts.plan,
            x[:rows],
            experts,
            None,
            routing_staged=False,
            topk_ids=ids[:rows],
            topk_weights=weights[:rows],
            do_finalize=False,
        )
        return moe_finalize_add_shared(
            routes, row_map, weights[:rows], None, x.shape[1]
        )

    kernels = ()
    if bf16_backend != moe_utils.MoeBackend.DEEP_GEMM:
        kernels = (_stage1_kernel, _stage2_kernel, _routing_kernel, _finalize_kernel)
    with assert_no_triton_compile(*kernels):
        for rows in (3, 7, 8, 13, 16, 19, 33, 64, 129, 256):
            forward(0, rows)
    expected = [forward(index, 17).cpu() for index in range(2)]
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(
        graph, pool=None, stream=torch.cuda.Stream(), tag="cuda_graph"
    ):
        captured = [forward(index, 17) for index in range(2)]
    graph.replay()
    torch.cuda.synchronize()
    for actual, reference in zip(captured, expected):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    del actual, captured, graph


def _check_ppu_moe_allocations(first_entry, hidden, intermediate):
    from tokenspeed.runtime.layers.moe.utils import MoeBackend

    workspace_pool = torch.cuda.MemPool()
    register_workspace_region(lambda: torch.cuda.use_mem_pool(workspace_pool))
    if first_entry == "fp8":
        a = torch.zeros((1, 128), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.zeros((64, 128), device="cuda", dtype=a.dtype).t()
        sa = torch.ones((1, 1), device="cuda")
        sb = torch.ones((64, 1), device="cuda")
        mm(
            a,
            b,
            A_scales=sa,
            B_scales=sb,
            quant="fp8",
            out_dtype=torch.bfloat16,
            solution="ppu",
        )
        del a, b, sa, sb
    for _ in range(3):
        _check_ppu_moe_lifecycle(
            MoeBackend.DEEP_GEMM if first_entry == "bf16" else MoeBackend.TRITON,
            hidden,
            intermediate,
        )
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert _ordinary_bytes() == 0
        assert any(
            tuple(segment["segment_pool_id"]) == workspace_pool.id
            and segment["allocated_size"] > 0
            for segment in torch.cuda.memory_snapshot()
        )


@pytest.mark.parametrize("first_entry", ["fp8", "mxfp4", "bf16"])
@pytest.mark.parametrize("hidden,intermediate", [(128, 64), (2048, 512)])
def test_ppu_moe_lifecycle(first_entry, hidden, intermediate):
    _run_isolated(_check_ppu_moe_allocations, first_entry, hidden, intermediate)


def _weight_saver():
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(lambda: saver.named_region("workspace"))
    return saver


def _check_resume(saver, retained, forward, sizes, *, repeats):
    pointers = [tensor.data_ptr() for tensor in retained]
    values = [tensor.cpu() for tensor in retained]
    for rows in sizes:
        expected = forward(rows)
        for _ in range(repeats):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            assert _ordinary_bytes() == 0, rows
            saver.resume(tag="weights")
            assert pointers == [tensor.data_ptr() for tensor in retained]
            for tensor, reference in zip(retained, values, strict=True):
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(forward(rows), expected, rtol=0, atol=0)


def _check_fused_expert_release(
    hidden: int,
    intermediate: int,
    local_experts: int,
    topk: int,
) -> None:
    from ppu.test_sail_gemm_moe import Experts, _plan
    from tokenspeed_kernel.ops.moe import moe_process_weights

    saver = _weight_saver()
    torch.manual_seed(19041)
    plan = _plan(hidden, intermediate, "deep_gemm")
    assert plan["apply_kernel_name"] == "ppu_mxfp4_precomputed_moe_apply"
    with saver.region(tag="weights", enable_cpu_backup=True):
        experts = Experts(hidden, intermediate, local_experts, 0)
        moe_process_weights(plan, experts)
    with saver.named_region("executor_inputs"):
        x = torch.randn(129, hidden, dtype=torch.bfloat16, device="cuda") * 0.2
        ids = torch.rand(129, local_experts * 2, device="cuda").topk(topk).indices
        scores = torch.rand(129, topk, device="cuda").softmax(-1)

    def forward(rows: int) -> torch.Tensor:
        return moe_apply(
            plan,
            x[:rows],
            experts,
            None,
            routing_staged=False,
            topk_ids=ids[:rows],
            topk_weights=scores[:rows],
        ).cpu()

    # Increasing rows forces both small-M and general workspace/launch paths.
    retained = list(experts.parameters()) + [x, ids, scores]
    _check_resume(saver, retained, forward, (1, 6, 16, 17, 33, 129, 1), repeats=3)


@pytest.mark.parametrize("hidden,intermediate", [(2048, 512), (2560, 640)])
@pytest.mark.parametrize("local_experts,topk", [(4, 2), (65, 10)])
def test_fused_expert_weights_resume(hidden, intermediate, local_experts, topk):
    with pytest.importorskip("torch_memory_saver").configure_subprocess():
        _run_isolated(
            _check_fused_expert_release, hidden, intermediate, local_experts, topk
        )


def _check_ppu_qwen_projection_release(hidden, rank):
    from tokenspeed_kernel.ops.residual import gated_residual_mix
    from tokenspeed_kernel_ppu.ops.moe.routing import local_route_ids

    saver = _weight_saver()
    torch.manual_seed(24619)
    with saver.region(tag="weights", enable_cpu_backup=True):
        x = torch.randn(4097, 4 * hidden, dtype=torch.bfloat16).cuda()
        down = torch.randn(rank + 8, 4 * hidden, dtype=torch.bfloat16).cuda()
        up = torch.randn(4 * hidden, rank, dtype=torch.bfloat16).cuda()
        ids = torch.randint(-1, 256, (4097, 8), device="cuda", dtype=torch.int64)

    def forward(rows):
        out = gated_residual_mix(
            x[:rows],
            down,
            up,
            4,
            hidden,
            rank,
            projection_rows=rank + 4,
            projection_scale=1.0,
            weights_independent=True,
            solution=None,
            override="ppu_fused_gated_residual_mix",
        )
        return (*[t.cpu() for t in out], local_route_ids(ids[:rows], 64, 64).cpu())

    _check_resume(
        saver, (x, down, up, ids), forward, (1, 2, 16, 24, 4097, 4, 4097, 1), repeats=1
    )


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
def test_ppu_qwen_projection_releases_transient_partials(hidden, rank):
    if current_platform().arch_version < ArchVersion(1, 5):
        pytest.skip("requires PPU 1.5 or newer")
    with pytest.importorskip("torch_memory_saver").configure_subprocess():
        _run_isolated(_check_ppu_qwen_projection_release, hidden, rank)
