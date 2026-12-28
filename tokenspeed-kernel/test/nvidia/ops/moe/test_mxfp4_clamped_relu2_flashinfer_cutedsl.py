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

"""FlashInfer CuTe-DSL W4A8 and Triton MXFP4 ClampedRelu2 MoE kernel tests.

Validates both kernels against a plain-PyTorch reference with dequantized MXFP4
experts across:
- both router bias spaces ('logit' Flash and 'score' Nano);
- EP slices (ep_size = 1, 2, 4) and mixed TP2 x EP2 splits;
- token counts across the 1024 SM103 finalize boundary and determinism;
- no-recompile guards (assert_no_cute_compile, assert_no_triton_compile);
- zero ordinary CUDA allocator occupancy after memory release/resume.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.activation import (
    torch_clamped_relu2,
    torch_clamped_relu2_round_before_square,
)
from tokenspeed_kernel.ops.moe import (
    moe_apply,
    moe_plan,
    moe_process_weights,
    moe_topk,
    moe_warmup,
)
from tokenspeed_kernel.ops.moe._triton.relu2 import (
    _route_projection,
    _weighted_route_combine,
)
from tokenspeed_kernel.platform import ArchVersion, Platform
from tokenspeed_kernel.registry import KernelRegistry
from utils import assert_no_cute_compile, assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (10, 0) <= torch.cuda.get_device_capability() <= (10, 3),
    reason="requires Blackwell SM100/SM103",
)

CLAMP_LIMIT = 16.0
ROUTED_SCALE = 3.16
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequantize_mxfp4_3d(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize packed ``[E, N, K // 2]`` uint8 E2M1 + ``[E, N, K // 32]`` E8M0 to FP32."""
    lut = torch.tensor(_E2M1_POS, dtype=torch.float32, device=packed.device)
    lut = torch.cat((lut, -lut))
    e, n, half_k = packed.shape
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(e, n, half_k * 2)
    vals = lut[codes.long()].view(e, n, -1, 32)
    sf = torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    return (vals * sf).reshape(e, n, half_k * 2)


def _make_non_gated_mxfp4_weights(
    num_experts: int,
    hidden: int,
    intermediate: int,
    *,
    seed: int,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "w13_weight": torch.randint(
            0,
            256,
            (num_experts, intermediate, hidden // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        ),
        "w13_weight_scale": torch.randint(
            121,
            125,
            (num_experts, intermediate, hidden // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        ),
        "w2_weight": torch.randint(
            0,
            256,
            (num_experts, hidden, intermediate // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        ),
        "w2_weight_scale": torch.randint(
            121,
            125,
            (num_experts, hidden, intermediate // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        ),
    }


def _mxfp8_quant_dequant_fp32(t: torch.Tensor) -> torch.Tensor:
    """Model MXFP8 (E4M3 + E8M0 per 32) activation quantization in plain PyTorch."""
    rows, cols = t.shape
    blocks = t.float().view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Match FlashInfer's E8M0 power-of-two scale (ceil_pow2(amax / 448)).
    exp = torch.ceil(torch.log2((amax / 448.0).clamp(min=2.0**-126))).clamp(
        -127.0, 127.0
    )
    scale = torch.exp2(exp)
    finfo = torch.finfo(torch.float8_e4m3fn)
    q = (blocks / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(rows, cols)


def _dequantized_reference(
    x: torch.Tensor,
    raw: dict[str, torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    first_expert: int,
    clamp_limit: float,
    round_before_square: bool,
    quantize_activations_mxfp8: bool = False,
) -> torch.Tensor:
    """Plain-PyTorch reference over dequantized MXFP4 expert weights."""
    w1_ref = _dequantize_mxfp4_3d(raw["w13_weight"], raw["w13_weight_scale"])
    w2_ref = _dequantize_mxfp4_3d(raw["w2_weight"], raw["w2_weight_scale"])
    num_local = w1_ref.shape[0]
    out = torch.zeros((x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
    x_f32 = _mxfp8_quant_dequant_fp32(x) if quantize_activations_mxfp8 else x.float()
    act_fn = (
        torch_clamped_relu2_round_before_square
        if round_before_square
        else torch_clamped_relu2
    )
    for local_e in range(num_local):
        rows, slots = torch.where(topk_ids == first_expert + local_e)
        if rows.numel() == 0:
            continue
        h = F.linear(x_f32[rows], w1_ref[local_e])
        if round_before_square:
            h = act_fn(h.bfloat16(), clamp_limit).float()
        else:
            h = act_fn(h, clamp_limit).float()
        if quantize_activations_mxfp8:
            h = _mxfp8_quant_dequant_fp32(h)
        y = F.linear(h, w2_ref[local_e])
        w = topk_weights[rows, slots].float().unsqueeze(-1)
        out.index_add_(0, rows, y * w)
    return out.to(torch.bfloat16)


class _ExpertBank(torch.nn.Module):
    """Minimal expert module carrying the fields MoE kernels read."""

    def __init__(
        self,
        raw: dict[str, torch.Tensor],
        *,
        num_experts: int,
        top_k: int,
        ep_rank: int,
        ep_size: int,
        clamp_limit: float = CLAMP_LIMIT,
    ) -> None:
        super().__init__()
        for name, tensor in raw.items():
            self.register_parameter(
                name, torch.nn.Parameter(tensor.clone(), requires_grad=False)
            )
        self.activation_clamped_relu2_limit = clamp_limit
        self._spec = SimpleNamespace(
            num_experts=num_experts,
            num_local_experts=raw["w13_weight"].shape[0],
            top_k=top_k,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )


def _slice_weights(
    raw: dict[str, torch.Tensor],
    *,
    ep_rank: int,
    ep_size: int,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> dict[str, torch.Tensor]:
    num_experts = raw["w13_weight"].shape[0]
    local_e = num_experts // ep_size
    e0, e1 = ep_rank * local_e, (ep_rank + 1) * local_e
    intermediate = raw["w13_weight"].shape[1]
    ispp = intermediate // tp_size
    i0, i1 = tp_rank * ispp, (tp_rank + 1) * ispp
    return {
        "w13_weight": raw["w13_weight"][e0:e1, i0:i1].contiguous(),
        "w13_weight_scale": raw["w13_weight_scale"][e0:e1, i0:i1].contiguous(),
        "w2_weight": raw["w2_weight"][e0:e1, :, i0 // 2 : i1 // 2].contiguous(),
        "w2_weight_scale": raw["w2_weight_scale"][
            e0:e1, :, i0 // 32 : i1 // 32
        ].contiguous(),
    }


def _make_plan(
    *,
    hidden: int,
    ispp: int,
    ep_size: int,
    solution: str | None = None,
    internal_activation_dtype: str = "input",
) -> dict:
    return moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="clamped_relu2",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=ispp,
        hidden=hidden,
        swiglu_form=None,
        activation_clamped=True,
        expert_id_repeats=False,
        internal_activation_dtype=internal_activation_dtype,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp(min=1e-12)
    ).item()


def test_plan_selection_blackwell_and_hopper() -> None:
    auto_plan = _make_plan(hidden=768, ispp=4096, ep_size=1, solution=None)
    assert (
        auto_plan["apply_kernel_name"]
        == "flashinfer_cutedsl_mxfp4_clamped_relu2_routed_moe_apply"
    )
    fp8_plan = _make_plan(
        hidden=1536, ispp=1792, ep_size=4, internal_activation_dtype="fp8"
    )
    assert (
        fp8_plan["apply_kernel_name"]
        == "flashinfer_cutedsl_mxfp4_clamped_relu2_routed_moe_apply"
    )
    triton_plan = _make_plan(hidden=768, ispp=4096, ep_size=1, solution="triton")
    assert triton_plan["apply_kernel_name"] == "triton_mxfp4_clamped_relu2_moe_apply"

    # On SM90 (Hopper), automatic selection falls back to the portable Triton kernel.
    registry = KernelRegistry.get()
    real_platform = Platform.get()
    try:
        Platform.override(replace(real_platform, arch_version=ArchVersion(9, 0)))
        registry.clear_cache()
        sm90_plan = _make_plan(hidden=768, ispp=4096, ep_size=1, solution=None)
    finally:
        Platform.override(real_platform)
        registry.clear_cache()
    assert sm90_plan["apply_kernel_name"] == "triton_mxfp4_clamped_relu2_moe_apply"


@pytest.mark.parametrize("bias_space", ["logit", "score"])
@pytest.mark.parametrize("ep_size", [1, 2, 4])
def test_cutedsl_and_triton_match_dequant_reference_with_ep(
    bias_space: str, ep_size: int
) -> None:
    num_experts, hidden, intermediate, top_k, num_tokens = 32, 256, 256, 6, 48
    raw = _make_non_gated_mxfp4_weights(
        num_experts, hidden, intermediate, seed=101 + ep_size
    )
    gen = torch.Generator(device="cuda").manual_seed(202)
    x = (
        torch.randn(
            num_tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.25
    )
    logits = torch.randn(
        num_tokens, num_experts, device="cuda", dtype=torch.float32, generator=gen
    )
    bias = (
        torch.randn(num_experts, device="cuda", dtype=torch.float32, generator=gen)
        * 0.5
    )
    topk_weights, topk_ids = moe_topk(
        logits,
        top_k,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALE,
        correction_bias=bias,
        bias_space=bias_space,
    )
    # Row 0 routes exclusively to rank 0; row 1 routes exclusively to the last rank.
    local_e = num_experts // ep_size
    topk_ids[0] = torch.arange(top_k, device="cuda", dtype=torch.int32) % local_e
    topk_ids[1] = (
        num_experts
        - local_e
        + torch.arange(top_k, device="cuda", dtype=torch.int32) % local_e
    )

    full_ref_w4a8 = _dequantized_reference(
        x,
        raw,
        topk_ids,
        topk_weights,
        first_expert=0,
        clamp_limit=CLAMP_LIMIT,
        round_before_square=False,
        quantize_activations_mxfp8=True,
    )
    full_ref_moe = _dequantized_reference(
        x,
        raw,
        topk_ids,
        topk_weights,
        first_expert=0,
        clamp_limit=CLAMP_LIMIT,
        round_before_square=True,
    )

    cute_sum = torch.zeros_like(x, dtype=torch.float32)
    triton_sum = torch.zeros_like(x, dtype=torch.float32)
    for ep_rank in range(ep_size):
        shard = _slice_weights(raw, ep_rank=ep_rank, ep_size=ep_size)
        first_expert = ep_rank * local_e
        local_ref_w4a8 = _dequantized_reference(
            x,
            shard,
            topk_ids,
            topk_weights,
            first_expert=first_expert,
            clamp_limit=CLAMP_LIMIT,
            round_before_square=False,
            quantize_activations_mxfp8=True,
        )
        local_ref_moe = _dequantized_reference(
            x,
            shard,
            topk_ids,
            topk_weights,
            first_expert=first_expert,
            clamp_limit=CLAMP_LIMIT,
            round_before_square=True,
        )

        bank_cute = _ExpertBank(
            shard,
            num_experts=num_experts,
            top_k=top_k,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        plan_cute = _make_plan(hidden=hidden, ispp=intermediate, ep_size=ep_size)
        moe_process_weights(plan_cute, bank_cute)
        out_cute = moe_apply(
            plan_cute,
            x,
            bank_cute,
            None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

        bank_tri = _ExpertBank(
            shard,
            num_experts=num_experts,
            top_k=top_k,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        plan_tri = _make_plan(
            hidden=hidden, ispp=intermediate, ep_size=ep_size, solution="triton"
        )
        moe_process_weights(plan_tri, bank_tri)
        out_tri = moe_apply(
            plan_tri,
            x,
            bank_tri,
            None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

        # Rows with no local experts must be strictly zero.
        nonlocal_mask = (
            (topk_ids < first_expert) | (topk_ids >= first_expert + local_e)
        ).all(dim=-1)
        if nonlocal_mask.any():
            assert torch.equal(
                out_cute[nonlocal_mask], torch.zeros_like(out_cute[nonlocal_mask])
            )
            assert torch.equal(
                out_tri[nonlocal_mask], torch.zeros_like(out_tri[nonlocal_mask])
            )

        # Tight checks against each kernel's exact arithmetic reference.
        assert _rel_l2(out_tri, local_ref_moe) < 0.005
        assert _rel_l2(out_cute, local_ref_w4a8) < 0.015
        # And CuTe-DSL stays within E4M3 quantization noise of Triton W4A16.
        assert _rel_l2(out_cute, out_tri) < 0.06
        cute_sum += out_cute.float()
        triton_sum += out_tri.float()

    assert _rel_l2(triton_sum, full_ref_moe) < 0.005
    assert _rel_l2(cute_sum, full_ref_w4a8) < 0.015


@pytest.mark.parametrize("solution", ["flashinfer_cutedsl", "triton"])
def test_mixed_tp2_ep2_sum_matches_unsharded(solution: str) -> None:
    num_experts, hidden, intermediate, top_k, num_tokens = 16, 256, 256, 4, 32
    raw = _make_non_gated_mxfp4_weights(num_experts, hidden, intermediate, seed=303)
    gen = torch.Generator(device="cuda").manual_seed(404)
    x = (
        torch.randn(
            num_tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.25
    )
    logits = torch.randn(
        num_tokens, num_experts, device="cuda", dtype=torch.float32, generator=gen
    )
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32, generator=gen)
    topk_weights, topk_ids = moe_topk(
        logits,
        top_k,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALE,
        correction_bias=bias,
        bias_space="logit",
    )

    bank_full = _ExpertBank(
        raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1
    )
    plan_full = _make_plan(
        hidden=hidden, ispp=intermediate, ep_size=1, solution=solution
    )
    moe_process_weights(plan_full, bank_full)
    expected = moe_apply(
        plan_full,
        x,
        bank_full,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )

    partial_sum = torch.zeros_like(expected, dtype=torch.float32)
    for ep_rank, tp_rank in itertools.product(range(2), range(2)):
        shard = _slice_weights(
            raw, ep_rank=ep_rank, ep_size=2, tp_rank=tp_rank, tp_size=2
        )
        bank = _ExpertBank(
            shard, num_experts=num_experts, top_k=top_k, ep_rank=ep_rank, ep_size=2
        )
        plan = _make_plan(
            hidden=hidden, ispp=intermediate // 2, ep_size=2, solution=solution
        )
        moe_process_weights(plan, bank)
        partial_sum += moe_apply(
            plan,
            x,
            bank,
            None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).float()

    assert _rel_l2(partial_sum, expected) < 0.01


def test_token_counts_across_1024_boundary_determinism_and_no_recompile() -> None:
    """Exercise tile buckets, the 1024 SM103 finalize boundary, and JIT reuse."""
    # NVIDIA-only helpers: imported here so other platforms can collect this
    # module and skip it.
    from tokenspeed_kernel.ops.moe.flashinfer_cutedsl import (
        _w4a8_clamped_relu2_tactic,
        _w4a8_use_fused_finalize,
    )

    # Nano-like hidden/expert ratio scaled down in expert count so all buckets hit quickly.
    num_experts, hidden, intermediate, top_k = 64, 768, 512, 10
    raw = _make_non_gated_mxfp4_weights(num_experts, hidden, intermediate, seed=505)
    bank_cute = _ExpertBank(
        raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1
    )
    plan_cute = _make_plan(hidden=hidden, ispp=intermediate, ep_size=1)
    moe_process_weights(plan_cute, bank_cute)
    moe_warmup(plan_cute, bank_cute, max_num_tokens=1600)

    bank_tri = _ExpertBank(
        raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1
    )
    plan_tri = _make_plan(
        hidden=hidden, ispp=intermediate, ep_size=1, solution="triton"
    )
    moe_process_weights(plan_tri, bank_tri)
    # Warm Triton once before checking no-recompile across token counts.
    warm_x = torch.zeros((4, hidden), device="cuda", dtype=torch.bfloat16)
    warm_ids = (
        torch.arange(4 * top_k, device="cuda", dtype=torch.int32) % num_experts
    ).view(4, top_k)
    warm_w = torch.full((4, top_k), 1.0 / top_k, device="cuda", dtype=torch.float32)
    moe_apply(
        plan_tri,
        warm_x,
        bank_tri,
        None,
        topk_weights=warm_w,
        topk_ids=warm_ids,
        routing_staged=False,
    )

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) == (10, 3):
        assert _w4a8_use_fused_finalize(device, 1024, allow_fused=True) is True
        assert _w4a8_use_fused_finalize(device, 1025, allow_fused=True) is False
    assert _w4a8_use_fused_finalize(device, 1, allow_fused=False) is False

    # Verify tactic progression across buckets.
    assert _w4a8_clamped_relu2_tactic(1, 512, 10, 768, 4096)[0] == 16
    assert _w4a8_clamped_relu2_tactic(512, 512, 10, 768, 4096)[0] == 16
    assert _w4a8_clamped_relu2_tactic(1024, 512, 10, 768, 4096)[0] == 32
    assert _w4a8_clamped_relu2_tactic(2048, 512, 10, 768, 4096)[0] == 64
    assert _w4a8_clamped_relu2_tactic(4096, 512, 10, 768, 4096)[0] == 128

    gen = torch.Generator(device="cuda").manual_seed(606)
    max_t = 1300
    x_all = (
        torch.randn(max_t, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.2
    )
    logits_all = torch.randn(
        max_t, num_experts, device="cuda", dtype=torch.float32, generator=gen
    )
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32, generator=gen)
    w_all, id_all = moe_topk(
        logits_all,
        top_k,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALE,
        correction_bias=bias,
        bias_space="logit",
    )

    with (
        assert_no_cute_compile(),
        assert_no_triton_compile(_route_projection, _weighted_route_combine),
    ):
        for tokens in (0, 1, 16, 64, 257, 1024, 1025, 1300):
            out_cute = moe_apply(
                plan_cute,
                x_all[:tokens],
                bank_cute,
                None,
                topk_weights=w_all[:tokens],
                topk_ids=id_all[:tokens],
                routing_staged=False,
            )
            out_tri = moe_apply(
                plan_tri,
                x_all[:tokens],
                bank_tri,
                None,
                topk_weights=w_all[:tokens],
                topk_ids=id_all[:tokens],
                routing_staged=False,
            )
            if tokens == 0:
                assert out_cute.shape == (0, hidden)
                assert out_tri.shape == (0, hidden)
                continue
            assert _rel_l2(out_cute, out_tri) < 0.06

    # Non-fused finalize past 1024 on SM103 must be bitwise deterministic.
    if torch.cuda.get_device_capability(device) == (10, 3):
        out_a = moe_apply(
            plan_cute,
            x_all[:1025],
            bank_cute,
            None,
            topk_weights=w_all[:1025],
            topk_ids=id_all[:1025],
            routing_staged=False,
        )
        out_b = moe_apply(
            plan_cute,
            x_all[:1025],
            bank_cute,
            None,
            topk_weights=w_all[:1025],
            topk_ids=id_all[:1025],
            routing_staged=False,
        )
        assert torch.equal(out_a, out_b)


def test_finalize_without_atomics_is_run_to_run_bitwise() -> None:
    """With the fused finalize forbidden, small batches repeat bit for bit.

    The fused finalize adds routes into token rows with atomics, so repeated
    identical calls may differ in the last bits; the plan switch that
    --numerics rl-bitwise turns off must remove that at every token count.
    """
    num_experts, hidden, intermediate, top_k = 64, 768, 512, 10
    raw = _make_non_gated_mxfp4_weights(num_experts, hidden, intermediate, seed=808)
    bank = _ExpertBank(raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1)
    plan = _make_plan(hidden=hidden, ispp=intermediate, ep_size=1)
    plan["cutlass_fused_finalize"] = False
    moe_process_weights(plan, bank)
    moe_warmup(plan, bank, max_num_tokens=64)

    gen = torch.Generator(device="cuda").manual_seed(909)
    tokens = 37
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    logits = torch.randn(
        tokens, num_experts, device="cuda", dtype=torch.float32, generator=gen
    )
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32, generator=gen)
    weights, ids = moe_topk(
        logits,
        top_k,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALE,
        correction_bias=bias,
        bias_space="logit",
    )
    outs = [
        moe_apply(
            plan,
            x,
            bank,
            None,
            topk_weights=weights,
            topk_ids=ids,
            routing_staged=False,
        )
        for _ in range(20)
    ]
    for out in outs[1:]:
        assert torch.equal(out, outs[0])


def test_masked_slots_produce_zero_contribution() -> None:
    num_experts, hidden, intermediate, top_k, num_tokens = 16, 256, 256, 4, 16
    raw = _make_non_gated_mxfp4_weights(num_experts, hidden, intermediate, seed=707)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    weights = torch.full((num_tokens, top_k), 0.25, device="cuda", dtype=torch.float32)
    ids[0] = -1
    weights[0] = 0.0
    ids[3, 1] = -1
    weights[3, 1] = 0.0

    for solution in ("flashinfer_cutedsl", "triton"):
        bank = _ExpertBank(
            raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1
        )
        plan = _make_plan(
            hidden=hidden, ispp=intermediate, ep_size=1, solution=solution
        )
        moe_process_weights(plan, bank)
        out = moe_apply(
            plan,
            x,
            bank,
            None,
            topk_weights=weights,
            topk_ids=ids,
            routing_staged=False,
        )
        assert torch.equal(
            out[0], torch.zeros(hidden, device="cuda", dtype=torch.bfloat16)
        )
        ref = _dequantized_reference(
            x,
            raw,
            ids,
            weights,
            first_expert=0,
            clamp_limit=CLAMP_LIMIT,
            round_before_square=(solution == "triton"),
            quantize_activations_mxfp8=(solution == "flashinfer_cutedsl"),
        )
        assert _rel_l2(out, ref) < (0.005 if solution == "triton" else 0.015)


def _check_release_resume() -> None:
    import gc

    from torch_memory_saver import TorchMemorySaver

    torch.cuda.init()
    saver = TorchMemorySaver()
    num_experts, hidden, intermediate, top_k = 16, 256, 256, 4

    with saver.region(tag="weights", enable_cpu_backup=True):
        raw = _make_non_gated_mxfp4_weights(num_experts, hidden, intermediate, seed=808)
        bank = _ExpertBank(
            raw, num_experts=num_experts, top_k=top_k, ep_rank=0, ep_size=1
        )
        plan = _make_plan(hidden=hidden, ispp=intermediate, ep_size=1)
        moe_process_weights(plan, bank)
        del raw

    addrs = {name: param.data_ptr() for name, param in bank.named_parameters()}
    snapshots = {
        name: param.detach().cpu().clone() for name, param in bank.named_parameters()
    }
    x = torch.randn(8, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.randint(0, num_experts, (8, top_k), device="cuda", dtype=torch.int32)
    weights = torch.full((8, top_k), 0.25, device="cuda", dtype=torch.float32)
    before = moe_apply(
        plan, x, bank, None, topk_weights=weights, topk_ids=ids, routing_staged=False
    ).cpu()
    x_cpu, ids_cpu, w_cpu = x.cpu(), ids.cpu(), weights.cpu()
    del x, ids, weights

    for _ in range(2):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, f"ordinary pool retained {ordinary_bytes} bytes"
        saver.resume(tag="weights")
        assert {
            name: param.data_ptr() for name, param in bank.named_parameters()
        } == addrs
        for name, param in bank.named_parameters():
            assert torch.equal(param.detach().cpu(), snapshots[name])
        out = moe_apply(
            plan,
            x_cpu.cuda(),
            bank,
            None,
            topk_weights=w_cpu.cuda(),
            topk_ids=ids_cpu.cuda(),
            routing_staged=False,
        )
        assert _rel_l2(out.cpu(), before) < 0.005
        del out


def test_cutedsl_weights_release_and_resume_zero_ordinary_occupancy() -> None:
    """Persistent weight/alpha/limit params live in weights region; 0 B ordinary pool after release."""
    import subprocess
    import sys
    from pathlib import Path

    torch_memory_saver = pytest.importorskip("torch_memory_saver")
    test_root = str(Path(__file__).resolve().parents[3])
    source = (
        "import sys, runpy; "
        f"sys.path.insert(0, {test_root!r}); "
        f"runpy.run_path({__file__!r})['_check_release_resume']()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=180)
