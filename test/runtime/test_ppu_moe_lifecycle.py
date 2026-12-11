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

"""PPU expert preprocessing, model warmup and ordinary allocation lifetimes."""

import gc
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import moe_apply
from tokenspeed_kernel.ops.moe._triton.bf16 import _stage1_kernel, _stage2_kernel
from tokenspeed_kernel.ops.moe._triton.common import _routing_kernel
from tokenspeed_kernel.ops.moe.routed_norm import moe_finalize_add_shared
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import register_workspace_region


def _check_ppu_moe_lifecycle(bf16_backend, hidden, intermediate):
    from tokenspeed_kernel_ppu.ops.moe.routing import _finalize_kernel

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
    assert blocks[0].experts.plan["persistent_max_num_tokens_per_gpu"] is None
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

    kernels = (_stage1_kernel, _stage2_kernel, _routing_kernel, _finalize_kernel)
    with ExitStack() as stack:
        compiles = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in kernels
        ]
        for rows in (3, 7, 8, 13, 16, 19, 33, 64, 129, 256):
            forward(0, rows)
    if bf16_backend != moe_utils.MoeBackend.DEEP_GEMM:
        assert all(compile.call_count == 0 for compile in compiles)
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
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        assert any(
            tuple(segment["segment_pool_id"]) == workspace_pool.id
            and segment["allocated_size"] > 0
            for segment in torch.cuda.memory_snapshot()
        )


@pytest.mark.skipif(not current_platform().is_ppu, reason="T-HEAD PPU required")
@pytest.mark.parametrize("first_entry", ["fp8", "mxfp4", "bf16"])
@pytest.mark.parametrize("hidden,intermediate", [(128, 64), (2048, 512)])
def test_ppu_moe_lifecycle(first_entry, hidden, intermediate):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_ppu_moe_lifecycle import _check_ppu_moe_allocations; "
            f"_check_ppu_moe_allocations({first_entry!r}, {hidden}, {intermediate})",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=600,
    )
