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

"""The routed MXFP4 SiTU experts' trtllm-gen FC1 + CuTe DSL FC2 path across memory release."""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=540,
    suite="runtime-1gpu",
    exclusive_gpu="checks managed GPU memory release",
)

NUM_EXPERTS, TOP_K, HIDDEN, ISPP, TOKENS = 32, 8, 512, 384, 40


class _SituExperts(torch.nn.Module):
    """MXFP4 SiTU expert weights as a MoE layer declares them, before preparation."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()

        def codes(*shape: int, low: int = 0, high: int = 256) -> torch.nn.Parameter:
            values = torch.randint(
                low, high, shape, dtype=torch.uint8, generator=generator
            )
            return torch.nn.Parameter(values.cuda(), requires_grad=False)

        self.w13_weight = codes(NUM_EXPERTS, 2 * ISPP, HIDDEN // 2)
        self.w13_weight_scale = codes(
            NUM_EXPERTS, 2 * ISPP, HIDDEN // 32, low=118, high=123
        )
        self.w2_weight = codes(NUM_EXPERTS, HIDDEN, ISPP // 2)
        self.w2_weight_scale = codes(NUM_EXPERTS, HIDDEN, ISPP // 32, low=118, high=123)
        self.w13_weight_bias: torch.Tensor | None = None
        self.w2_weight_bias: torch.Tensor | None = None
        self.w13_input_layout = "concatenated"
        self.num_experts = NUM_EXPERTS
        self.num_local_experts = NUM_EXPERTS
        self.top_k = TOP_K
        self.hidden_size = HIDDEN
        self.activation_situ_beta = 4.0
        self.activation_situ_linear_beta = 25.0


@torch.inference_mode()
def _check_mxfp4_down_release() -> None:
    """Verify the split FC1 + FC2 routed experts across repeated release cycles.

    Tunes the trtllm-gen tactic, runs the deferred-finalize experts eagerly and
    captures them in a CUDA graph, asserting the registered down kernel runs in
    both, then runs two memory-saver pause/resume cycles. Each cycle asserts
    zero ordinary CUDA allocator occupancy after release, preserved weight
    pointers and bytes after resume, and bitwise-equal eager and graph-replay
    outputs.
    """
    from tokenspeed_kernel.ops import tuning
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )
    from tokenspeed_kernel.workspace import register_workspace_region
    from torch.profiler import ProfilerActivity, profile

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(lambda: saver.named_region("workspace"))
    tuning._autotune_max_num_tokens = 64
    with saver.named_region("executor_inputs"):
        generator = torch.Generator().manual_seed(20261210)
        w = _SituExperts(generator)
        flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
        x = (torch.randn(TOKENS, HIDDEN, generator=generator) * 4.0).bfloat16().cuda()
        ids = torch.rand(TOKENS, NUM_EXPERTS, generator=generator).topk(TOP_K).indices
        ids = ids.int().cuda()
        scores = torch.rand(TOKENS, TOP_K, generator=generator) + 0.1
        weights = (scores / scores.sum(-1, keepdim=True)).bfloat16().cuda()

    def run() -> torch.Tensor:
        out, _, index = flashinfer_trtllm_mxfp4_situ_moe_apply(
            {},
            x,
            w,
            None,
            topk_weights=weights,
            topk_ids=ids,
            do_finalize=False,
            enable_pdl=True,
        )
        return out[index.flatten().long()].cpu()

    with tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None):
        run()

    def launched(fn) -> set[str]:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return {e.name for e in prof.events() if e.device_type.name == "CUDA"}

    expected = run()
    assert any("Mxfp4DownKernel" in name for name in launched(run))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            captured = flashinfer_trtllm_mxfp4_situ_moe_apply(
                {},
                x,
                w,
                None,
                topk_weights=weights,
                topk_ids=ids,
                do_finalize=False,
                enable_pdl=True,
            )
    stream.synchronize()

    def replayed() -> torch.Tensor:
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        return captured[0][captured[2].flatten().long()].cpu()

    assert torch.equal(replayed().view(torch.int16), expected.view(torch.int16))
    assert any("Mxfp4DownKernel" in name for name in launched(replayed))
    tensors = [p for p in w.parameters()] + [x, ids, weights]
    for cycle in range(2):
        torch.cuda.synchronize()
        retained = [
            (tensor, tensor.data_ptr(), tensor.view(torch.uint8).cpu())
            for tensor in tensors
        ]
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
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
        assert torch.equal(run().view(torch.int16), expected.view(torch.int16))
        assert torch.equal(replayed().view(torch.int16), expected.view(torch.int16))
        print(f"cycle {cycle + 1}: ordinary=0, eager and graph bitwise", flush=True)
    register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_mxfp4_down_survives_release() -> None:
    """Verify the CuTe DSL down projection path survives memory-saver releases."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    import tokenspeed_kernel.ops.moe  # noqa: F401
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry

    spec = KernelRegistry.get().get_by_name("cute_dsl_mxfp4_down")
    if spec is None or not spec.capability.satisfied_by(current_platform()):
        pytest.skip("requires the CuTe DSL MXFP4 down projection")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from test.runtime.test_mxfp4_down_memory_saver import "
                    "_check_mxfp4_down_release; _check_mxfp4_down_release()"
                ),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=1100,
        )
