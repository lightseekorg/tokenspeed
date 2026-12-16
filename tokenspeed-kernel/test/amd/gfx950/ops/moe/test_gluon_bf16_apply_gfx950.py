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
from tokenspeed_kernel.numerics.torch.activation import torch_silu_and_mul
from tokenspeed_kernel.numerics.torch.moe import torch_moe_experts
from utils import is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for Gluon bf16 MoE apply tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights

# noqa: E402

# DeepSeek-V3 TP=8 MoE reference shape.
E = 256
D = 7168
I_R = 256
TOPK = 8


def _torch_moe_ref(x, w13, w2, topk_ids, topk_weights) -> torch.Tensor:
    """Golden fp32 MoE FFN: y[t] = sum_s w * (silu(h@wg) * (h@wu)) @ wd."""
    return torch_moe_experts(
        x,
        w13,
        w2,
        topk_ids,
        topk_weights,
        activation=lambda gate_up: torch_silu_and_mul(gate_up, None),
        w13_bias=None,
        w2_bias=None,
        quantize_input=None,
        quantize_intermediate=None,
        round_expert_output=None,
        first_expert=0,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 16])
def test_gluon_bf16_moe_apply_matches_reference(num_tokens):
    """moe_plan selects the gluon bf16 apply and it matches the fp32 oracle."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(num_tokens, D, dtype=torch.bfloat16, device=dev, generator=g)
    w13 = (
        torch.randn(E, 2 * I_R, D, dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    )
    w2 = torch.randn(E, D, I_R, dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    logits = torch.randn(num_tokens, E, dtype=torch.float32, device=dev, generator=g)
    probs = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, TOPK, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    plan = kernel_moe_plan(
        "bf16",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ispp=I_R,  # I_R=256 satisfies the kernel's ispp_alignment gate
        solution="gluon",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == "gluon_bf16_precomputed_moe_apply"
    assert plan["support_routing"] is False  # precomputed_topk

    w = torch.nn.Module()
    w.w13_weight = w13  # [E, 2*I, D], gate rows [0:I], up rows [I:2I]
    w.w2_weight = w2  # [E, D, I]
    w.top_k = TOPK
    kernel_moe_process_weights(plan, w)  # no-op for this plan

    out = kernel_moe_apply(
        plan,
        x,
        w,
        logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    torch.cuda.synchronize()

    ref = _torch_moe_ref(x, w13, w2, topk_ids, topk_weights)
    peak = ref.abs().max().item()
    max_abs = (out.float() - ref).abs().max().item()
    assert max_abs <= 2e-2 * peak + 1e-2, f"max_abs={max_abs}, peak={peak}"
