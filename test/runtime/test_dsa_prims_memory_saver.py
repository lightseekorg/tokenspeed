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
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


@torch.inference_mode()
def _check_prims_plan_release() -> None:
    """Verify warmed, eager, and captured Prims plans survive release/resume."""
    from tokenspeed_kernel.ops.attention.dsa import dsa_decode, dsa_prefill
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import pdl_enabled
    from tokenspeed_kernel.thirdparty.flashinfer import dsa_prims
    from tokenspeed_kernel.workspace import capture_session, register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    pdl_enabled(True)
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(1907)
        q = (torch.randn(40, 96, 576, device="cuda", generator=generator) * 0.2).to(
            torch.float8_e4m3fn
        )
        kv = (torch.randn(4096, 576, device="cuda", generator=generator) * 0.2).to(
            q.dtype
        )
        slots = torch.randint(
            0, 4096, (40, 2048), device="cuda", dtype=torch.int32, generator=generator
        )
        slots[0].fill_(-1)
        lengths = torch.full((40,), 2048, device="cuda", dtype=torch.int32)
        lengths[2] = 65
        output = torch.empty(40, 96, 512, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch(mode: str, rows: int, *, use_full_lengths: bool = False) -> torch.Tensor:
        function = dsa_decode if mode == "decode" else dsa_prefill
        kwargs = {"q_len_per_req": 5} if mode == "decode" else {}
        return function(
            q=q[:rows],
            kv_cache=kv,
            sparse_kv_cache=None,
            topk_slots=slots[:rows],
            topk_lens=None if use_full_lengths else lengths[:rows],
            max_seqlen_k=4096,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=192**-0.5,
            page_size=64,
            logit_cap=0.0,
            k_scale=1.0,
            return_lse=False,
            out=output[:rows],
            solution="flashinfer_prims",
            slot_order="selection",
            **kwargs,
        )

    def eager(
        mode: str, rows: int, *, warm: bool = False, use_full_lengths: bool = False
    ) -> torch.Tensor:
        with torch.cuda.stream(stream), kernel_warmup(enabled=warm):
            return launch(mode, rows, use_full_lengths=use_full_lengths).cpu()

    # Warm prefill buckets 1..8, run partial bucket (3) and eager decode (10).
    expected = {
        ("prefill", 8, False): eager("prefill", 8, warm=True),
        ("prefill", 3, False): eager("prefill", 3),
        ("decode", 10, False): eager("decode", 10),
    }
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with capture_session(graph), saver.cuda_graph(
            graph, pool=None, stream=stream, tag="cuda_graph"
        ):
            launch("decode", 10)
        graph.replay()
        expected_graph = output[:10].cpu()

    for cycle in range(2):
        torch.cuda.synchronize()
        tensors = {
            tensor.data_ptr(): tensor for tensor in [q, kv, slots, lengths, output]
        }
        plans = [
            *dsa_prims._plans.values(),
            *dsa_prims._warmed_plans.values(),
            *dsa_prims._captured_plans.values(),
        ]
        for plan in plans:
            plan_tensors = [plan.base_offsets, plan.offsets]
            if plan.full_lengths is not None:
                plan_tensors.append(plan.full_lengths)
            for tensor in plan_tensors:
                tensors[tensor.data_ptr()] = tensor
        retained = [
            (tensor, pointer, tensor.view(torch.uint8).cpu())
            for pointer, tensor in tensors.items()
        ]
        known_bytes = sum(
            tensor.numel() * tensor.element_size() for tensor in tensors.values()
        )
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
        for (mode, rows, use_full), reference in expected.items():
            torch.testing.assert_close(
                eager(mode, rows, use_full_lengths=use_full),
                reference,
                rtol=0,
                atol=0,
            )
        with torch.cuda.stream(stream):
            graph.replay()
            torch.testing.assert_close(
                output[:10].cpu(), expected_graph, rtol=0, atol=0
            )
        if cycle == 0:
            # Cold below-capacity first runs (prefill 17->32, decode 35->40)
            # and lazy full_lengths (topk_lens=None) stay in workspace region.
            for mode, rows, use_full in [
                ("prefill", 17, False),
                ("prefill", 32, False),
                ("prefill", 18, True),
                ("decode", 35, False),
                ("decode", 40, False),
            ]:
                expected[mode, rows, use_full] = eager(
                    mode, rows, use_full_lengths=use_full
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
def test_prims_plans_survive_release_and_lazy_metadata_growth() -> None:
    """Run CUDA VMM release/resume checks for Prims plans and lazy metadata."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100 or SM103")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dsa_prims_memory_saver import _check_prims_plan_release; _check_prims_plan_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )
