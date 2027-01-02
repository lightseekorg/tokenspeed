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

"""The DeepGEMM MegaMHC per-stream barriers across memory-saver releases."""

from __future__ import annotations

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


@torch.inference_mode()
def _check_mega_mhc_release() -> None:
    """Verify MegaMHC workspace barriers across repeated release cycles.

    Warms ``shifted_post_pre_norm_quantize_fp8`` eagerly on a CUDA stream and
    captures a CUDA graph, then runs two memory-saver pause/resume cycles. Each
    cycle asserts zero ordinary CUDA allocator occupancy after release,
    preserved persistent tensor pointers and bytes on resume, and exact eager
    and graph-replay parity (including a fresh stream created after release).
    """
    from tokenspeed_kernel.thirdparty.cuda import mega_mhc
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    rows, hidden, sinkhorn_iters = 64, 5120, 20
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(7)
        x = (torch.randn(rows, hidden, device="cuda", generator=generator) * 0.1).to(
            torch.bfloat16
        )
        residual = (
            torch.randn(rows, 4, hidden, device="cuda", generator=generator) * 0.1
        ).to(torch.bfloat16)
        pre = torch.softmax(
            torch.randn(rows, 4, device="cuda", generator=generator), dim=-1
        )
        post = (
            torch.sigmoid(torch.randn(rows, 4, device="cuda", generator=generator))
            * 2.0
        )
        comb = torch.softmax(
            torch.randn(rows, 4, 4, device="cuda", generator=generator), dim=-1
        )
        weight = torch.randn(24, 4 * hidden, device="cuda", generator=generator) * 0.02
        scale = torch.tensor([0.01, 0.01, 0.01], dtype=torch.float32, device="cuda")
        base = torch.randn(24, device="cuda", generator=generator) * 0.02
        norm_weight = torch.ones(hidden, dtype=torch.bfloat16, device="cuda")
        graph_res = torch.empty_like(residual)
        graph_y = torch.empty_like(x)
        graph_res_nobf16 = torch.empty_like(residual)
        graph_codes_nobf16 = torch.empty_like(x, dtype=torch.float8_e4m3fn)

    def call_mhc(tokens: int, *, store_y_bf16: bool):
        return mega_mhc.shifted_post_pre_norm_quantize_fp8(
            x[:tokens],
            residual[:tokens],
            pre[:tokens],
            post[:tokens],
            comb[:tokens],
            weight,
            scale,
            base,
            1e-6,
            1e-6,
            sinkhorn_iters,
            norm_weight,
            1e-6,
            store_y_bf16=store_y_bf16,
        )

    def run_eager(
        tokens: int, stream: torch.cuda.Stream, *, store_y_bf16: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        with torch.cuda.stream(stream):
            res_out, y_out, *_, codes_out, _ = call_mhc(
                tokens, store_y_bf16=store_y_bf16
            )
            res_cpu = res_out.cpu()
            y_cpu = None if y_out is None else y_out.cpu()
            codes_cpu = codes_out.view(torch.uint8).cpu()
        stream.synchronize()
        return res_cpu, y_cpu, codes_cpu

    def check_eager(tokens: int, s: torch.cuda.Stream, exp) -> None:
        for store_y_bf16 in (True, False):
            got_res, got_y, got_codes = run_eager(tokens, s, store_y_bf16=store_y_bf16)
            torch.testing.assert_close(got_res, exp[0], rtol=0, atol=0)
            torch.testing.assert_close(got_codes, exp[2], rtol=0, atol=0)
            if store_y_bf16:
                torch.testing.assert_close(got_y, exp[1], rtol=0, atol=0)
            else:
                assert got_y is None

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    expected = {
        tokens: run_eager(tokens, stream, store_y_bf16=True) for tokens in (32, rows)
    }
    for tokens, exp in expected.items():
        check_eager(tokens, stream, exp)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            res_out, y_out, *_ = call_mhc(rows, store_y_bf16=True)
            res_nb, y_nb, *_, codes_nb, _ = call_mhc(rows, store_y_bf16=False)
            assert y_nb is None
            graph_res.copy_(res_out)
            graph_y.copy_(y_out)
            graph_res_nobf16.copy_(res_nb)
            graph_codes_nobf16.copy_(codes_nb)

    for cycle in range(2):
        torch.cuda.synchronize()
        tensors = (
            x,
            residual,
            pre,
            post,
            comb,
            weight,
            scale,
            base,
            norm_weight,
            graph_res,
            graph_y,
            graph_res_nobf16,
            graph_codes_nobf16,
        )
        retained = [
            (tensor, tensor.data_ptr(), tensor.view(torch.uint8).cpu())
            for tensor in tensors
        ]
        known_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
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
        for tensor, pointer, value in retained:
            assert tensor.data_ptr() == pointer
            assert torch.equal(tensor.view(torch.uint8).cpu(), value)
        for tokens, exp in expected.items():
            check_eager(tokens, stream, exp)
        with torch.cuda.stream(stream):
            graph_res.zero_()
            graph_y.zero_()
            graph_res_nobf16.zero_()
            graph_codes_nobf16.zero_()
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(graph_res.cpu(), expected[rows][0], rtol=0, atol=0)
        torch.testing.assert_close(graph_y.cpu(), expected[rows][1], rtol=0, atol=0)
        torch.testing.assert_close(
            graph_res_nobf16.cpu(), expected[rows][0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            graph_codes_nobf16.view(torch.uint8).cpu(),
            expected[rows][2],
            rtol=0,
            atol=0,
        )
        if cycle == 0:
            fresh = torch.cuda.Stream()
            fresh.wait_stream(torch.cuda.current_stream())
            check_eager(32, fresh, expected[32])
        print(
            f"cycle {cycle + 1}: ordinary={ordinary}, pointers/data preserved, "
            "eager and graph correct",
            flush=True,
        )
    register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_mega_mhc_barriers_survive_release() -> None:
    """Verify MegaMHC per-stream barriers survive memory-saver releases."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires an SM100-family GPU")
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import is_mega_mhc_available

    if not is_mega_mhc_available():
        pytest.skip("requires deep_gemm.mega_mhc")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_mega_mhc_memory_saver import "
                "_check_mega_mhc_release; _check_mega_mhc_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
