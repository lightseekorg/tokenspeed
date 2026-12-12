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

"""Numerical bring-up of the optional AITER MiniMax expert provider."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.quantization import nvfp4_to_mxfp8, quantize_mxfp8
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

pytest.importorskip("aiter", reason="AITER is an optional expert provider")


@dataclass(frozen=True)
class SwiGLU:
    alpha: float
    limit: float


class ExpertBank(torch.nn.Module):
    def __init__(self, experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.ep_size = 1
        self.w13_input_layout = "concatenated"
        self.swiglu_arg = SwiGLU(1.702, 7.0)
        self.swiglu_beta = 1.0
        self._moe_backend_state = None
        self.w13_weight = torch.nn.Parameter(
            torch.randint(
                0,
                256,
                (experts, 2 * intermediate, hidden // 2),
                dtype=torch.uint8,
                device="cuda",
            ),
            requires_grad=False,
        )
        self.w2_weight = torch.nn.Parameter(
            torch.randint(
                0,
                256,
                (experts, hidden, intermediate // 2),
                dtype=torch.uint8,
                device="cuda",
            ),
            requires_grad=False,
        )
        self.w13_weight_scale = torch.nn.Parameter(
            (
                torch.rand(experts, 2 * intermediate, hidden // 16, device="cuda")
                * 0.25
                + 0.015625
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.w2_weight_scale = torch.nn.Parameter(
            (
                torch.rand(experts, hidden, intermediate // 16, device="cuda") * 0.25
                + 0.015625
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.w13_weight_scale_2 = torch.nn.Parameter(
            torch.linspace(0.125, 0.5, experts * 2, device="cuda").reshape(experts, 2),
            requires_grad=False,
        )
        self.w2_weight_scale_2 = torch.nn.Parameter(
            torch.linspace(0.125, 0.375, experts, device="cuda"), requires_grad=False
        )


def _decode(codes, scales):
    return codes.float() * torch.exp2(
        scales.view(torch.uint8).float() - 127
    ).repeat_interleave(32, dim=-1)


def _activation_roundtrip(x):
    return _decode(*quantize_mxfp8(x.bfloat16(), solution="triton"))


def _canonical_weights(bank):
    w13 = nvfp4_to_mxfp8(
        bank.w13_weight,
        bank.w13_weight_scale,
        bank.w13_weight_scale_2,
        solution="triton",
    )
    w2 = nvfp4_to_mxfp8(
        bank.w2_weight,
        bank.w2_weight_scale,
        bank.w2_weight_scale_2[:, None],
        solution="triton",
    )
    return _decode(*w13), _decode(*w2)


def _reference(x, weights, route_weights, route_ids):
    w13, w2 = weights
    output = torch.zeros_like(x, dtype=torch.float32)
    xq = _activation_roundtrip(x)
    for expert in range(w13.shape[0]):
        tokens, slots = (route_ids == expert).nonzero(as_tuple=True)
        if tokens.numel() == 0:
            continue
        projected = xq[tokens] @ w13[expert].T
        gate, up = projected.chunk(2, dim=-1)
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        activated = gate * torch.sigmoid(gate * 1.702) * (up + 1.0)
        down = _activation_roundtrip(activated) @ w2[expert].T
        contribution = down * route_weights[tokens, slots, None]
        output.index_add_(0, tokens, contribution)
    return output.bfloat16()


def _plan(hidden, intermediate, experts):
    return moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate,
        hidden=hidden,
        num_experts=experts,
        top_k=4,
        swiglu_form="generalized",
        activation_clamped=True,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="aiter_mxfp8",
    )


@pytest.mark.parametrize(
    "experts,hidden,intermediate,tokens",
    [
        (4, 1024, 256, 1),
        (4, 1024, 256, 33),
        (128, 6144, 768, 17),
        (128, 6144, 384, 65),
    ],
    ids=("small_decode", "small_prefill", "tp4", "tp8"),
)
@pytest.mark.parametrize("input_scale", [0.1, 3.0], ids=("low", "high"))
def test_experts_match_mxfp8_reference(
    experts, hidden, intermediate, tokens, input_scale
):
    torch.manual_seed(7219)
    bank = ExpertBank(experts, hidden, intermediate)
    canonical = _canonical_weights(bank)
    plan = _plan(hidden, intermediate, experts)
    moe_process_weights(plan, bank)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * input_scale
    ids = torch.rand(tokens, experts, device="cuda").topk(4, dim=-1).indices.int()
    routes = torch.rand(tokens, 4, device="cuda")
    routes /= routes.sum(dim=-1, keepdim=True)
    expected = _reference(x, canonical, routes, ids)
    actual = moe_apply(
        plan, x, bank, None, topk_weights=routes, topk_ids=ids, routing_staged=False
    )
    assert torch.isfinite(actual).all()
    # AITER and Torch associate the GEMM sums differently and may round the
    # fused activation differently. Report normalized error, not a loose atol
    # that would admit a dropped projection or wrong global scale.
    error = (actual.float() - expected.float()).square().mean().sqrt()
    magnitude = expected.float().square().mean().sqrt()
    print(f"Expert reference normalized RMS error: {(error / magnitude).item():.8f}")
    assert (error / magnitude).item() < 0.035
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = moe_apply(
            plan, x, bank, None, topk_weights=routes, topk_ids=ids, routing_staged=False
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, actual, rtol=0.01, atol=0.01)


def _check_release_resume():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        bank = ExpertBank(4, 1024, 256)
        plan = _plan(1024, 256, 4)
        moe_process_weights(plan, bank)
        cases = [
            (
                torch.randn(n, 1024, dtype=torch.bfloat16, device="cuda"),
                torch.arange(4, device="cuda", dtype=torch.int32)
                .expand(n, -1)
                .contiguous(),
                torch.full((n, 4), 0.25, device="cuda"),
            )
            for n in (1, 17, 65)
        ]
    pointers = [parameter.data_ptr() for parameter in bank.parameters()]
    snapshots = [parameter.cpu() for parameter in bank.parameters()]
    for x, ids, routes in cases:
        expected = moe_apply(
            plan, x, bank, None, topk_weights=routes, topk_ids=ids, routing_staged=False
        ).cpu()
        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            for parameter, pointer, snapshot in zip(
                bank.parameters(), pointers, snapshots
            ):
                assert parameter.data_ptr() == pointer
                torch.testing.assert_close(
                    parameter.cpu().float(), snapshot.float(), rtol=0, atol=0
                )
            actual = moe_apply(
                plan,
                x,
                bank,
                None,
                topk_weights=routes,
                topk_ids=ids,
                routing_staged=False,
            ).cpu()
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)


def test_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    torch_memory_saver = pytest.importorskip("torch_memory_saver")

    source = (
        "import sys, runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['_check_release_resume']()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=600)


@pytest.mark.parametrize("invalid", ["ep", "beta", "alpha", "limit", "layout"])
def test_rejects_unsupported_semantics(invalid):
    from tokenspeed_kernel.ops.moe.aiter import aiter_mxfp8_process_weights

    bank = ExpertBank(4, 1024, 256)
    if invalid == "ep":
        bank.ep_size = 2
    elif invalid == "beta":
        bank.swiglu_beta = 0.0
    elif invalid == "alpha":
        bank.swiglu_arg = SwiGLU(1.0, 7.0)
    elif invalid == "limit":
        bank.swiglu_arg = SwiGLU(1.702, -1.0)
    else:
        bank.w13_input_layout = "interleaved"
    with pytest.raises(ValueError):
        aiter_mxfp8_process_weights({"activation": "swiglu"}, bank)
