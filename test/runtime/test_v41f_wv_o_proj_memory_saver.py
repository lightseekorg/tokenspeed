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

"""The fused V4.1 output projection's ready buffers across memory release."""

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
    est_time=45, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


@torch.inference_mode()
def _check_fused_output_release() -> None:
    """Verify fused V4.1 output projection ready buffers across release cycles.

    Warms ``deepgemm_grouped_fp8_output_projection`` eagerly across multiple
    256-token buckets and captures a CUDA graph, then runs two memory-saver
    pause/resume cycles. Each cycle asserts zero ordinary CUDA allocator
    occupancy after pause, preserved tensor addresses and byte contents after
    resume, exact eager and graph-replay parity, and zero ordinary occupancy
    even after allocating a fresh bucket and a fresh stream post-resume.
    """
    from tokenspeed_kernel.ops.gemm import (
        plan_grouped_fp8_output_projection,
        prepare_fp8_projection,
        prepare_grouped_fp8_projection,
    )
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    groups, rank, width, hidden = 8, 1024, 4096, 5120
    words = width // 128
    max_rows = 600
    padded_max = (max_rows + 3) // 4 * 4

    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(11)
        wo_a_raw = (
            torch.randn(groups * rank, width, device="cuda", generator=generator) * 0.5
        ).to(torch.float8_e4m3fn)
        wo_a_u8 = torch.randint(
            120,
            126,
            (groups * rank, width // 32),
            device="cuda",
            generator=generator,
            dtype=torch.uint8,
        )
        wo_a_scales = prepare_grouped_fp8_projection(wo_a_raw, wo_a_u8, groups)
        wo_a = wo_a_raw.view(groups, rank, width)

        wo_b = (
            torch.randn(hidden, groups * rank, device="cuda", generator=generator) * 0.5
        ).to(torch.float8_e4m3fn)
        wo_b_u8 = torch.randint(
            120,
            126,
            (hidden, groups * rank // 32),
            device="cuda",
            generator=generator,
            dtype=torch.uint8,
        )
        wo_b_scales = prepare_fp8_projection(wo_b, wo_b_u8)

        x = (
            torch.randn(max_rows, groups, width, device="cuda", generator=generator)
            * 0.5
        ).to(torch.float8_e4m3fn)
        scale_storage = torch.full(
            (groups * words * padded_max,),
            0x7F7F7F7F,
            dtype=torch.int32,
            device="cuda",
        )
        graph_out = torch.empty((300, hidden), dtype=torch.bfloat16, device="cuda")
    del wo_a_u8, wo_b_u8

    plan = plan_grouped_fp8_output_projection(wo_a, wo_b)

    def make_scales(tokens: int) -> torch.Tensor:
        aligned = (tokens + 3) // 4 * 4
        return scale_storage.as_strided(
            (tokens, groups, words), (1, words * aligned, aligned)
        )

    def run_eager(tokens: int, stream: torch.cuda.Stream) -> torch.Tensor:
        with torch.cuda.stream(stream):
            out = plan.kernel(
                x[:tokens],
                make_scales(tokens),
                wo_a,
                wo_a_scales,
                wo_b,
                wo_b_scales,
            )
            result = out.cpu()
            del out
        stream.synchronize()
        return result

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    expected = {tokens: run_eager(tokens, stream) for tokens in (16, 300)}

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            graph_out.copy_(
                plan.kernel(
                    x[:300],
                    make_scales(300),
                    wo_a,
                    wo_a_scales,
                    wo_b,
                    wo_b_scales,
                )
            )

    for cycle in range(2):
        torch.cuda.synchronize()
        tensors = (
            wo_a_raw,
            wo_a_scales,
            wo_b,
            wo_b_scales,
            x,
            scale_storage,
            graph_out,
        )
        retained = [
            (tensor, tensor.data_ptr(), tensor.contiguous().view(torch.uint8).cpu())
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
            assert torch.equal(tensor.contiguous().view(torch.uint8).cpu(), value)
        for tokens, ref in expected.items():
            torch.testing.assert_close(run_eager(tokens, stream), ref, rtol=0, atol=0)
        with torch.cuda.stream(stream):
            graph_out.zero_()
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(graph_out.cpu(), expected[300], rtol=0, atol=0)
        if cycle == 0:
            # A new M bucket and a fresh stream initialized post-resume must
            # also place their ready buffers in the persistent workspace region.
            expected[600] = run_eager(600, stream)
            fresh = torch.cuda.Stream()
            fresh.wait_stream(torch.cuda.current_stream())
            torch.testing.assert_close(
                run_eager(16, fresh), expected[16], rtol=0, atol=0
            )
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
def test_fused_v41_output_projection_survives_release() -> None:
    """Verify fused V4.1 output projection ready buffers survive release."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires an SM100-family GPU")
    from tokenspeed_kernel.thirdparty.deepgemm import has_v41f_wv_o_proj

    if not has_v41f_wv_o_proj():
        pytest.skip("requires deep_gemm._C.experimental.v41f_wv_o_proj")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_v41f_wv_o_proj_memory_saver import "
                "_check_fused_output_release; _check_fused_output_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
