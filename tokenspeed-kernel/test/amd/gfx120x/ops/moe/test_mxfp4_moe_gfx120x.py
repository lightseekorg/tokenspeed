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

import pytest
import torch
from utils import assert_no_triton_compile, is_rdna

if not is_rdna():
    pytest.skip("AMD RDNA3 or RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.quantization import (  # noqa: E402
    dequantize_mxfp4,
)
from tokenspeed_kernel.ops.moe import moe_process_weights  # noqa: E402
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.mxfp4 import (  # noqa: E402
    _moe as triton_mxfp4_moe,
)
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (  # noqa: E402
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.moe.mxfp4_decode import (  # noqa: E402
    MAX_TOKENS,
    gluon_mxfp4_precomputed_moe_apply_down_gfx120x,
    gluon_mxfp4_precomputed_moe_apply_gate_up_gfx120x,
)

APPLY = "gluon_mxfp4_precomputed_moe_apply_gfx120x"


def _setup(tokens: int, experts: int, hidden: int, intermediate: int, top_k: int):
    generator = torch.Generator(device="cuda").manual_seed(tokens + hidden)
    weights = torch.nn.Module()
    weights.w13_weight = torch.randint(
        0,
        256,
        (experts, 2 * intermediate, hidden // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    weights.w13_weight_scale = torch.randint(
        118,
        124,
        (experts, 2 * intermediate, hidden // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    weights.w2_weight = torch.randint(
        0,
        256,
        (experts, hidden, intermediate // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    weights.w2_weight_scale = torch.randint(
        118,
        124,
        (experts, hidden, intermediate // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    weights.top_k = top_k
    weights.w13_input_layout = "concatenated"
    x = 3 * torch.randn(
        tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids = torch.stack(
        [
            torch.randperm(experts, device="cuda", generator=generator)[:top_k]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    topk_weights = torch.softmax(
        torch.randn(tokens, top_k, device="cuda", generator=generator), dim=-1
    )
    plan = moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        ispp=intermediate,
        internal_activation_dtype="mxfp4",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    plan["precision_policy"] = "default"
    plan["output_scale"] = 1.0
    moe_process_weights(plan, weights)
    return plan, weights, x, topk_ids, topk_weights


def _reference(weights, x, topk_ids, topk_weights) -> torch.Tensor:
    """The portable MXFP4 MoE's roundings, with exact products."""
    intermediate = weights.w13_weight.shape[1] // 2
    packed, scale = mxfp4_quantize(x)
    x_exact = dequantize_mxfp4(packed, scale).double()
    out = torch.zeros(x.shape, device="cuda", dtype=torch.float32)
    for token, slot in torch.cartesian_prod(
        torch.arange(x.shape[0]), torch.arange(topk_ids.shape[1])
    ).tolist():
        expert = int(topk_ids[token, slot])
        if not 0 <= expert < weights.w13_weight.shape[0]:
            continue
        w13 = dequantize_mxfp4(
            weights.w13_weight[expert], weights.w13_weight_scale[expert]
        )
        gate_up = x_exact[token] @ w13.double().T
        gate = gate_up[:intermediate].to(torch.bfloat16).float()
        up = gate_up[intermediate:].to(torch.bfloat16)
        silu = (gate * torch.sigmoid(gate)).to(torch.bfloat16)
        packed, scale = mxfp4_quantize((silu * up).to(torch.bfloat16)[None])
        w2 = dequantize_mxfp4(
            weights.w2_weight[expert], weights.w2_weight_scale[expert]
        )
        route = (dequantize_mxfp4(packed, scale).double() @ w2.double().T)[0]
        out[token] += route.to(torch.bfloat16).float() * topk_weights[token, slot]
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 12, 16])
@pytest.mark.parametrize("hidden,intermediate", [(2048, 512), (256, 192)])
def test_decode_moe_matches_reference(
    tokens: int, hidden: int, intermediate: int
) -> None:
    plan, weights, x, topk_ids, topk_weights = _setup(
        tokens, 16, hidden, intermediate, 8
    )
    assert plan["apply_kernel_name"] == APPLY
    actual = moe_apply(
        plan,
        x,
        weights,
        torch.empty((tokens, 16), device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = _reference(weights, x, topk_ids, topk_weights)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)


def test_larger_batches_run_the_portable_moe() -> None:
    plan, weights, x, topk_ids, topk_weights = _setup(MAX_TOKENS + 1, 16, 256, 192, 8)
    actual = moe_apply(
        plan,
        x,
        weights,
        torch.empty((MAX_TOKENS + 1, 16), device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = triton_mxfp4_moe(plan, x, weights, topk_weights, topk_ids, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dropped_routes_contribute_zero() -> None:
    plan, weights, x, topk_ids, topk_weights = _setup(2, 16, 256, 192, 8)
    topk_ids[:, -1] = -1
    topk_ids[1, 0] = 16
    actual = moe_apply(
        plan,
        x,
        weights,
        torch.empty((2, 16), device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = _reference(weights, x, topk_ids, topk_weights)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)


def test_dropped_routes_ignore_the_stand_in_expert() -> None:
    plan, weights, x, _, topk_weights = _setup(2, 16, 256, 192, 8)
    # A dropped route reads expert 0 in place of its own; NaN scales there
    # must not reach the output.
    weights.w13_weight_scale[0] = 255
    weights.w2_weight_scale[0] = 255
    topk_ids = torch.arange(1, 9, device="cuda", dtype=torch.int32).repeat(2, 1)
    topk_ids[:, -1] = -1
    actual = moe_apply(
        plan,
        x,
        weights,
        torch.empty((2, 16), device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = _reference(weights, x, topk_ids, topk_weights)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)


def test_deferred_finalize_runs_the_portable_moe() -> None:
    plan, weights, x, topk_ids, topk_weights = _setup(2, 16, 256, 192, 8)
    actual = moe_apply(
        plan,
        x,
        weights,
        torch.empty((2, 16), device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
        do_finalize=False,
    )
    expected = triton_mxfp4_moe(plan, x, weights, topk_weights, topk_ids, False)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def test_decode_token_counts_share_one_compilation() -> None:
    def run(tokens: int) -> None:
        plan, weights, x, topk_ids, topk_weights = _setup(tokens, 16, 256, 192, 8)
        moe_apply(
            plan,
            x,
            weights,
            torch.empty((tokens, 16), device="cuda"),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

    run(1)
    with assert_no_triton_compile(
        gluon_mm_mxfp4_decode_quantize_gfx120x,
        gluon_mxfp4_precomputed_moe_apply_gate_up_gfx120x,
        gluon_mxfp4_precomputed_moe_apply_down_gfx120x,
    ):
        for tokens in (2, 3, 16, 1):
            run(tokens)
