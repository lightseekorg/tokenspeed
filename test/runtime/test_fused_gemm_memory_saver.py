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

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(est_time=30, suite="runtime-1gpu")


@torch.inference_mode()
def _check_fused_gemm_release() -> None:
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection_add3
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        torch.manual_seed(721)
        x = torch.randn(5123, 1024, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        prefix = torch.randn_like(x)
        shared = torch.randn_like(x)
    inputs = (x, weight, prefix, shared)
    images = [(tensor.data_ptr(), tensor.cpu()) for tensor in inputs]
    known_bytes = sum(tensor.numel() * tensor.element_size() for tensor in inputs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch(rows: int) -> tuple[torch.Tensor, ...]:
        dense = kimi3_latent_projection_add3(
            x[:rows],
            weight,
            prefix[:rows],
            shared[:rows],
        )
        return (dense,)

    def eager(rows: int) -> tuple[torch.Tensor, ...]:
        with torch.cuda.stream(stream):
            return tuple(tensor.cpu() for tensor in launch(rows))

    with kernel_warmup(enabled=True):
        expected = {4096: eager(4096)}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            captured = launch(4096)
        graph.replay()
        torch.testing.assert_close(
            tuple(tensor.cpu() for tensor in captured), expected[4096], rtol=0, atol=0
        )

    for cycle in range(2):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        free_before = torch.cuda.mem_get_info()[0]
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert torch.cuda.mem_get_info()[0] - free_before >= known_bytes
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume()
        for tensor, (pointer, image) in zip(inputs, images, strict=True):
            assert tensor.data_ptr() == pointer
            assert torch.equal(tensor.cpu(), image)
        for rows, reference in expected.items():
            torch.testing.assert_close(eager(rows), reference, rtol=0, atol=0)
        with torch.cuda.stream(stream):
            graph.replay()
            torch.testing.assert_close(
                tuple(tensor.cpu() for tensor in captured),
                expected[4096],
                rtol=0,
                atol=0,
            )
        if cycle == 0:
            expected[5123] = eager(5123)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_fused_gemm_survives_release_and_new_row_counts() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    pytest.importorskip("cutlass")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell")
    command = (
        "from test.runtime.test_fused_gemm_memory_saver import _check_fused_gemm_release\n"
        "_check_fused_gemm_release()\n"
    )
    with memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, "-c", command],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )
