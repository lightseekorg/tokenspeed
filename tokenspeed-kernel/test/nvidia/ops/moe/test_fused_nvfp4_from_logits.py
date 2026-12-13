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

import json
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
        self._normalize_topk_weights = True
        self._routing_logits_dtype = torch.bfloat16
        self._correction_bias = None
        self._n_group = 0
        self._topk_group = 0
        self._routed_scaling_factor = 1.0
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


def _sample(generator, separation, *, use_4over6):
    # With amax 6, 4over6 uses scale 1.5 to represent every +/-4.5 exactly.
    # The standard-recipe sample is exactly representable at unit scale.
    levels = [-4.5, 4.5] if use_4over6 else [-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]
    values = torch.tensor(levels, device="cuda", dtype=torch.bfloat16)
    x = values[
        torch.randint(len(values), (128, 2560), device="cuda", generator=generator)
    ]
    x[:, ::16] = 6
    logits = torch.full((128, 512), -16, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand((128, 512), device="cuda", generator=generator).topk(10).indices
    scores = 3 - torch.arange(10, device="cuda", dtype=torch.bfloat16) * separation
    logits.scatter_(1, ids, scores.expand(128, 10))
    return x, logits


def _test_replay(*, use_4over6):
    from flashinfer import fp4_quantize
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
    from tokenspeed_kernel.ops.moe import flashinfer as moe_backend
    from tokenspeed_kernel.ops.moe import moe_apply, moe_plan
    from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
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
    samples = [_sample(generator, step, use_4over6=use_4over6) for step in (0.25, 0.5)]
    x, logits = (tensor.clone() for tensor in samples[0])
    recipe = NVFP44Over6Config() if use_4over6 else None

    def native():
        # Supplying FI's linear quantization explicitly exercises the native
        # FromLogits entry even when the fused frontend is enabled at startup.
        q, sf = fp4_quantize(
            x,
            weights.w13_input_scale_quant,
            is_sf_swizzled_layout=False,
            enable_pdl=True,
            nvfp4_4over6=recipe,
        )
        result = moe_apply(
            plan,
            x,
            weights,
            logits,
            do_finalize=False,
            x_quantized=(q, sf),
            routing_staged=False,
        )
        return result, q, sf

    def candidate():
        return moe_apply(
            plan, x, weights, logits, do_finalize=False, routing_staged=False
        )

    def finalize(result):
        fc2, scores, row_map = result
        return moe_finalize_fuse_shared(
            fc2, row_map, scores, None, top_k=weights._spec.top_k, hidden_dim=x.shape[1]
        )

    with autotune(tune_mode=True, tuning_buckets=(128,), round_up=False):
        native()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        native()
        candidate()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Keep the FC1 inputs alive so their bytes can be checked after replay.
        fc1_inputs = None
        native_moe = moe_backend.tokenspeed_trtllm_fp4_block_scale_moe

        def record_fc1_inputs(**kwargs):
            nonlocal fc1_inputs
            fc1_inputs = kwargs["hidden_states"], kwargs["hidden_states_scale"]
            return native_moe(**kwargs)

        with pytest.MonkeyPatch.context() as patch:
            if use_4over6:
                patch.setattr(
                    moe_backend,
                    "tokenspeed_trtllm_fp4_block_scale_moe",
                    record_fc1_inputs,
                )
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
        assert names
        fused_launches = sum("fused_nvfp4_routing_cluster_kernel" in n for n in names)
        assert fused_launches == (0 if use_4over6 else 1), names

        for new_x, new_logits in samples:
            x.copy_(new_x)
            logits.copy_(new_logits)
            graph.replay()
            expected, ref_q, ref_sf = native()
            if use_4over6:
                assert fc1_inputs is not None
                packed, scales = fc1_inputs
                assert (ref_sf.view(torch.float8_e4m3fn).float() == 1.5).all()
                assert torch.equal(packed, ref_q)
                assert torch.equal(scales.view(torch.uint8), ref_sf.view(torch.uint8))
                torch.testing.assert_close(
                    finalize(actual), finalize(expected), atol=0, rtol=0
                )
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
@pytest.mark.parametrize(
    ("routing", "recipe"),
    [("1", "0"), ("0", "1"), ("1", "1")],
    ids=["fused", "native-4over6", "opt-in-4over6"],
)
def test_fused_from_logits_replay(routing, recipe):
    # The product reads the opt-in before kernel registration. The subprocess
    # also isolates the one-bucket autotune cache from the rest of the suite.
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        env={
            **os.environ,
            "TOKENSPEED_FUSED_NVFP4_ROUTING": routing,
            "FLASHINFER_NVFP4_4OVER6": recipe,
            "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "0",
            "FLASHINFER_NVFP4_4OVER6_ERR_MODE": "MAE",
            "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH": "0",
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "0",
            "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH": "0",
        },
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107",
)
def test_dual_domain_graph_after_weight_resume(tmp_path):
    from flashinfer import ActivationType, fp4_quantize
    from flashinfer.locality_domain import get_localized_domains
    from tokenspeed_kernel.ops.moe import flashinfer as backend
    from tokenspeed_kernel.ops.moe._flashinfer.dual_domain import dual_domain_apply
    from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
    from tokenspeed_kernel.thirdparty.cuda.locality_weights import LocalizedWeight

    generator = torch.Generator(device="cuda").manual_seed(181)
    weights = _PackedExperts(generator)
    domains = get_localized_domains(weights.g1_alphas.device)
    owned = []

    def localize(tensor):
        storage = LocalizedWeight(tensor)
        placed = storage.view()
        assert torch.equal(placed, tensor)
        assert [domains.pointer_domain(part) for part in placed.chunk(2)] == [0, 1]
        owned.append(storage)
        return placed

    weights.gemm1_weights_fp4_shuffled = localize(weights.gemm1_weights_fp4_shuffled)
    weights.gemm1_scales_fp4_shuffled = localize(weights.gemm1_scales_fp4_shuffled)
    weights.gemm2_weights_fp4_shuffled = localize(weights.gemm2_weights_fp4_shuffled)
    weights.gemm2_scales_fp4_shuffled = localize(weights.gemm2_scales_fp4_shuffled)
    kwargs = backend._nvfp4_runner_kwargs(
        weights, weights._spec, ActivationType.Swiglu.value, True
    )
    x, logits = _sample(generator, 0.25, use_4over6=False)

    def finalize(result):
        fc2, scores, row_map = result
        return moe_finalize_fuse_shared(
            fc2, row_map, scores, None, top_k=10, hidden_dim=2560
        )

    def candidate():
        return finalize(dual_domain_apply(x, weights, logits, kwargs))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        candidate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = candidate()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            stream.synchronize()
        trace = tmp_path / "dual_domain.json"
        prof.export_chrome_trace(str(trace))
        kernels = [
            e
            for e in json.loads(trace.read_text())["traceEvents"]
            if e.get("cat") == "kernel"
        ]
        assert (
            sum("fused_nvfp4_routing_cluster_kernel" in e["name"] for e in kernels) == 1
        )
        fc1 = [
            e["args"]["stream"] for e in kernels if e["name"].startswith("bmm_E2m1_")
        ]
        fc2 = [
            e["args"]["stream"] for e in kernels if e["name"].startswith("bmm_Bf16_")
        ]
        assert len(fc1) == len(set(fc1)) == 2
        assert sorted(fc1) == sorted(fc2)
        for _ in range(2):
            x_new, logits_new = _sample(generator, 0.5, use_4over6=False)
            x.copy_(x_new)
            logits.copy_(logits_new)
            q, sf = fp4_quantize(
                x,
                weights.w13_input_scale_quant,
                is_sf_swizzled_layout=False,
                enable_pdl=True,
            )
            ref = finalize(
                backend._flashinfer_trtllm_nvfp4_moe_apply(
                    x,
                    weights,
                    logits,
                    None,
                    None,
                    False,
                    True,
                    routed=False,
                    x_quantized=(q, sf),
                )
            )
            stream.synchronize()
            for storage in owned:
                storage.release_storage(backup=True)
            for storage in owned:
                storage.resume_storage(backup=True)
            graph.replay()
            torch.testing.assert_close(output, ref, atol=0.015625, rtol=0.015625)


def _test_localized_storage_release():
    from cuda.bindings import driver as cu
    from flashinfer.locality_domain import get_localized_domains
    from tokenspeed_kernel.thirdparty.cuda.locality_weights import LocalizedWeight

    domains = get_localized_domains(torch.device("cuda", 0))
    # An unaligned half size exercises the gap before the logical first expert.
    cpu = torch.arange(8194, dtype=torch.int32).reshape(2, -1)
    source = cpu.cuda()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_reserved()
    # Keep a fully reclaimable segment. Simulate driver pressure without
    # exhausting the GPU shared by the test runner.
    reserve = torch.empty(32 << 20, device="cuda", dtype=torch.uint8)
    del reserve
    assert torch.cuda.memory_reserved() > baseline
    create = cu.cuMemCreate

    def create_under_pressure(size, prop, flags):
        if torch.cuda.memory_reserved() > baseline:
            return cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY, None
        return create(size, prop, flags)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cu, "cuMemCreate", create_under_pressure)
        storage = LocalizedWeight(source)
    del source
    view = storage.view()
    addresses = [part.data_ptr() for part in view.chunk(2)]
    for _ in range(2):
        storage.release_storage(backup=True)
        torch.cuda.empty_cache()
        assert not any(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == (0, 0)
        )
        for ptr in addresses:
            error, _ = cu.cuMemRetainAllocationHandle(ptr)
            assert error != cu.CUresult.CUDA_SUCCESS
        storage.resume_storage(backup=True)
        assert [part.data_ptr() for part in view.chunk(2)] == addresses
        assert [domains.pointer_domain(part) for part in view.chunk(2)] == [0, 1]
        assert torch.equal(view.cpu(), cpu)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107",
)
def test_localized_storage_releases_all_pages():
    subprocess.run([sys.executable, __file__, "release"], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["release"]:
        _test_localized_storage_release()
    else:
        _test_replay(use_4over6=os.environ["FLASHINFER_NVFP4_4OVER6"] == "1")
