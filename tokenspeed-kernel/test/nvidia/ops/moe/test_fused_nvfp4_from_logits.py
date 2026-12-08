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


"""Compare the registered NVFP4 from-logits graph against its native FlashInfer path."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass

import pytest
import torch


@dataclass(frozen=True)
class _ExpertPartition:
    num_experts: int = 512
    num_local_experts: int = 512
    top_k: int = 10
    ep_rank: int = 0


class _PackedExperts(torch.nn.Module):
    """Generated weights in the TRT-LLM shuffled byte order consumed by both arms."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        from flashinfer.tllm_enums import RoutingMethodType

        self._spec = _ExpertPartition()
        self._routing_method_type = RoutingMethodType.RenormalizeNaive
        self.intermediate_size_per_partition = 640

        def packed(rows, cols):
            return torch.randint(
                256,
                (512, rows, cols),
                generator=generator,
                device="cuda",
                dtype=torch.uint8,
            )

        def scales(rows, cols):
            # Finite, nonuniform E4M3 block scales in [1/32, 1/8).
            return torch.randint(
                0x10,
                0x20,
                (512, rows, cols),
                generator=generator,
                device="cuda",
                dtype=torch.uint8,
            )

        self.gemm1_weights_fp4_shuffled = packed(1280, 1280)
        self.gemm1_scales_fp4_shuffled = scales(1280, 160)
        self.gemm2_weights_fp4_shuffled = packed(2560, 320)
        self.gemm2_scales_fp4_shuffled = scales(2560, 40)
        self.g1_scale_c = torch.ones(512, device="cuda")
        self.g1_alphas = torch.ones_like(self.g1_scale_c)
        self.g2_alphas = torch.ones_like(self.g1_scale_c)
        self.w13_input_scale_quant = torch.ones(1, device="cuda")


def _sample(generator, separation):
    # An exactly representable FP4 block with unit scale keeps row comparisons
    # sensitive to route and expert indexing rather than quantization rounding.
    values = torch.tensor(
        [-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6], device="cuda", dtype=torch.bfloat16
    )
    x = values[
        torch.randint(len(values), (128, 2560), device="cuda", generator=generator)
    ]
    x[:, ::16] = 6
    logits = torch.full((128, 512), -16, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand((128, 512), device="cuda", generator=generator).topk(10).indices
    scores = 3 - torch.arange(10, device="cuda", dtype=torch.bfloat16) * separation
    logits.scatter_(1, ids, scores.expand(128, 10))
    return x, logits


def _test_with_opt_in():
    from flashinfer import fp4_quantize
    from tokenspeed_kernel.ops.moe import moe_apply, moe_plan
    from tokenspeed_kernel.ops.tuning import autotune, set_autotune_max_num_tokens

    set_autotune_max_num_tokens(128)
    plan = moe_plan(
        weight_dtype="nvfp4",
        activation="swiglu",
        requires_deferred_finalize=True,
        routing_mode="kernel_routing",
        ep_size=1,
        ispp=640,
        hidden=2560,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        num_experts=512,
        top_k=10,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="flashinfer_trtllm",
    )
    generator = torch.Generator(device="cuda").manual_seed(181)
    weights = _PackedExperts(generator)
    samples = [_sample(generator, step) for step in (0.25, 0.5)]
    x, logits = (tensor.clone() for tensor in samples[0])

    def native():
        # Supplying FI's linear quantization explicitly exercises the native
        # FromLogits entry even when the fused frontend is enabled at startup.
        q, sf = fp4_quantize(
            x,
            weights.w13_input_scale_quant,
            is_sf_swizzled_layout=False,
            enable_pdl=True,
        )
        return moe_apply(
            plan, x, weights, logits, do_finalize=False, x_quantized=(q, sf)
        )

    def candidate():
        return moe_apply(plan, x, weights, logits, do_finalize=False)

    with autotune(tune_mode=True, tuning_buckets=(128,), round_up=False):
        native()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        native()
        candidate()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = candidate()

        # A cache miss intentionally takes native apply, so numerics alone
        # cannot establish that the fused graph actually ran.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            stream.synchronize()
        names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
        assert sum("fused_nvfp4_routing_cluster_kernel" in n for n in names) == 1, names

        for new_x, new_logits in samples:
            x.copy_(new_x)
            logits.copy_(new_logits)
            graph.replay()
            expected = native()
            actual_fc2, actual_scores, actual_map = actual
            ref_fc2, ref_scores, ref_map = expected
            torch.testing.assert_close(
                actual_scores, ref_scores, atol=0, rtol=0.0078125
            )
            # Expert-local row order can differ between launchers. Compare all
            # 1280 valid GEMM2 results in the original (token, top-k slot) order.
            rows = actual_fc2.index_select(0, actual_map.flatten().long())
            ref = ref_fc2.index_select(0, ref_map.flatten().long())
            assert torch.isfinite(ref).all() and ref.count_nonzero() > 0
            torch.testing.assert_close(rows, ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107 NVFP4 experts",
)
def test_fused_from_logits_replay():
    # The product reads the opt-in before kernel registration. The subprocess
    # also isolates the one-bucket autotune cache from the rest of the suite.
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        env={**os.environ, "TOKENSPEED_FUSED_NVFP4_ROUTING": "1"},
    )


if __name__ == "__main__":
    _test_with_opt_in()
