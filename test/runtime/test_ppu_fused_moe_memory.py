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

"""Restore preprocessed fused expert weights across real memory releases."""

import gc
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import current_platform


def _check_fused_expert_release(
    hidden: int,
    intermediate: int,
    local_experts: int,
    topk: int,
) -> None:
    # This subprocess starts at the repo root without the kernel test conftest.
    kernel_tests = Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test"
    sys.path.insert(0, str(kernel_tests))
    from ppu.test_sail_gemm_moe import Experts, _plan
    from tokenspeed_kernel.ops.moe import moe_apply, moe_process_weights
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(lambda: saver.named_region("workspace"))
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
    retained = list(experts.parameters()) + [x, ids, scores]
    pointers = [tensor.data_ptr() for tensor in retained]
    values = [tensor.cpu() for tensor in retained]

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
    for rows in (1, 6, 16, 17, 33, 129, 1):
        expected = forward(rows)
        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            ordinary = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0, (rows, ordinary)
            saver.resume(tag="weights")
            assert pointers == [tensor.data_ptr() for tensor in retained]
            for tensor, reference in zip(retained, values):
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(forward(rows), expected, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform().is_ppu, reason="PPU required")
@pytest.mark.parametrize("hidden,intermediate", [(2048, 512), (2560, 640)])
@pytest.mark.parametrize("local_experts,topk", [(4, 2), (65, 10)])
def test_fused_expert_weights_resume(
    hidden: int,
    intermediate: int,
    local_experts: int,
    topk: int,
) -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_ppu_fused_moe_memory import "
                "_check_fused_expert_release; "
                f"_check_fused_expert_release({hidden}, {intermediate}, "
                f"{local_experts}, {topk})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )
