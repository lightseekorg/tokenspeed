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

"""The fused MegaGate router's per-stream barriers across memory release."""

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
def _check_mega_gate_release() -> None:
    """Verify MegaGate workspace barriers across repeated release cycles.

    Warms ``deep_gemm_bf16_mega_gate`` eagerly on a CUDA stream and captures a
    CUDA graph, then runs two memory-saver pause/resume cycles. Each cycle
    asserts that device memory is reclaimed with zero ordinary CUDA allocator
    occupancy, resumes with preserved tensor data pointers and byte contents,
    and checks exact eager and graph-replay parity (including a fresh stream
    allocated after the first release).
    """
    from tokenspeed_kernel.ops.moe import ExpertDispatch, moe_topk
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    rows, hidden, experts, top_k = 64, 1024, 256, 8
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(5)
        weight = (
            torch.randn(experts, hidden, device="cuda", generator=generator) * 0.05
        ).bfloat16()
        bias = torch.randn(experts, device="cuda", generator=generator) * 0.02
        x = (torch.randn(rows, hidden, device="cuda", generator=generator) * 0.1).to(
            torch.bfloat16
        )
        token_mask = torch.zeros(rows, device="cuda", dtype=torch.bool)
        token_mask[:40] = True
        replicas = torch.arange(experts, device="cuda", dtype=torch.int32).unsqueeze(1)
        counts = torch.ones(experts, device="cuda", dtype=torch.int32)
        out_weights = torch.empty(rows, top_k, device="cuda")
        out_ids = torch.empty(rows, top_k, device="cuda", dtype=torch.int64)
        masked_weights = torch.empty(rows, top_k, device="cuda")
        masked_ids = torch.empty(rows, top_k, device="cuda", dtype=torch.int64)
    dispatch = ExpertDispatch(replicas, counts)

    def route(
        tokens: int,
        stream: torch.cuda.Stream,
        *,
        masked: bool = False,
    ) -> None:
        extra = (
            {"token_mask": token_mask[:tokens], "expert_dispatch": (dispatch, 0)}
            if masked
            else {}
        )
        target = (
            (masked_weights[:tokens], masked_ids[:tokens])
            if masked
            else (out_weights[:tokens], out_ids[:tokens])
        )
        with torch.cuda.stream(stream):
            moe_topk(
                None,
                top_k,
                "sqrt_softplus",
                "topk",
                True,
                1.0,
                correction_bias=bias,
                hidden_states=x[:tokens],
                gate_weight=weight,
                topk_indices_dtype=torch.int64,
                out=target,
                override="deep_gemm_bf16_mega_gate",
                **extra,
            )
        stream.synchronize()

    def outputs(
        tokens: int, *, masked: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if masked:
            return masked_weights[:tokens].cpu(), masked_ids[:tokens].cpu()
        return out_weights[:tokens].cpu(), out_ids[:tokens].cpu()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    expected = {}
    for tokens in (1, 17, rows):
        # The stream's first launch allocates its barrier.
        route(tokens, stream)
        expected[tokens] = outputs(tokens)
    route(rows, stream, masked=True)
    expected_masked = outputs(rows, masked=True)
    assert (expected_masked[1][40:] == -1).all()
    assert (expected_masked[0][40:] == 0.0).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            moe_topk(
                None,
                top_k,
                "sqrt_softplus",
                "topk",
                True,
                1.0,
                correction_bias=bias,
                hidden_states=x,
                gate_weight=weight,
                topk_indices_dtype=torch.int64,
                out=(out_weights, out_ids),
                override="deep_gemm_bf16_mega_gate",
            )
            moe_topk(
                None,
                top_k,
                "sqrt_softplus",
                "topk",
                True,
                1.0,
                correction_bias=bias,
                hidden_states=x,
                gate_weight=weight,
                token_mask=token_mask,
                expert_dispatch=(dispatch, 0),
                topk_indices_dtype=torch.int64,
                out=(masked_weights, masked_ids),
                override="deep_gemm_bf16_mega_gate",
            )

    for cycle in range(2):
        torch.cuda.synchronize()
        tensors = (
            weight,
            bias,
            x,
            token_mask,
            replicas,
            counts,
            out_weights,
            out_ids,
            masked_weights,
            masked_ids,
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
        for tokens, (weights, ids) in expected.items():
            route(tokens, stream)
            got_weights, got_ids = outputs(tokens)
            torch.testing.assert_close(got_weights, weights, rtol=0, atol=0)
            torch.testing.assert_close(got_ids, ids, rtol=0, atol=0)
        out_weights.zero_()
        out_ids.zero_()
        masked_weights.fill_(-2.0)
        masked_ids.fill_(-2)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        got_weights, got_ids = outputs(rows)
        torch.testing.assert_close(got_weights, expected[rows][0], rtol=0, atol=0)
        torch.testing.assert_close(got_ids, expected[rows][1], rtol=0, atol=0)
        got_mw, got_mi = outputs(rows, masked=True)
        torch.testing.assert_close(got_mw, expected_masked[0], rtol=0, atol=0)
        torch.testing.assert_close(got_mi, expected_masked[1], rtol=0, atol=0)
        if cycle == 0:
            # A stream first used after a release allocates its barrier then;
            # the next release must free that too.
            fresh = torch.cuda.Stream()
            fresh.wait_stream(torch.cuda.current_stream())
            route(17, fresh)
            got_weights, got_ids = outputs(17)
            torch.testing.assert_close(got_weights, expected[17][0], rtol=0, atol=0)
            torch.testing.assert_close(got_ids, expected[17][1], rtol=0, atol=0)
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
def test_mega_gate_barriers_survive_release() -> None:
    """Verify MegaGate per-stream barriers survive memory-saver releases."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires an SM100-family GPU")
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
        is_bf16_mega_gate_available,
    )

    if not is_bf16_mega_gate_available():
        pytest.skip("requires deep_gemm.bf16_mega_gate")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_mega_gate_memory_saver import "
                "_check_mega_gate_release; _check_mega_gate_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
