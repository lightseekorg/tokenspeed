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
"""FP32 storage of a BF16 sigmoid-bias top-k request keeps the BF16 request's routes.

An expert-parallel transport that carries FP32 weights takes them from the
top-k's FP32 storage directly and rounds them to the experts' BF16 after the
exchange; that must reproduce the BF16 store of the same request, at every row
count (the request, not the storage, selects the kernel).
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops import moe
from tokenspeed_kernel.ops.moe import moe_topk, sigmoid_bias_topk_writes_output_buffers
from tokenspeed_kernel.ops.moe._triton.minimax_topk import minimax_biased_grouped_topk
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="the NVIDIA top-k kernels take buffers"
)

EXPERTS, TOP_K = 896, 16


# Rows on both sides of the packed kernel's row cap and of the FP32 prefill kernel's minimum.
@pytest.mark.parametrize("num_tokens", [1, 64, 256, 257, 1024, 2559, 2560, 4096])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.827])
@pytest.mark.parametrize("mapped", [False, True])
def test_fp32_storage_of_a_bf16_request_rounds_to_its_bf16_store(
    monkeypatch, num_tokens, renormalize, scale, mapped
):
    torch.manual_seed(num_tokens)
    logits = torch.randn(num_tokens, EXPERTS, device="cuda") * 0.2
    bias = torch.randn(EXPERTS, device="cuda") * 0.01
    # A static expert placement, as attention DP's dispatch uses.
    placement = (
        torch.randperm(EXPERTS, device="cuda").to(torch.int32) if mapped else None
    )
    selected = []
    select_kernel = moe.select_kernel

    def recording(*args, **kwargs):
        kernel = select_kernel(*args, **kwargs)
        selected[-1].append(kernel.name)
        return kernel

    monkeypatch.setattr(moe, "select_kernel", recording)

    def route(out):
        selected.append([])
        return moe_topk(
            logits,
            TOP_K,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=renormalize,
            routed_scaling_factor=scale,
            correction_bias=bias,
            logical_to_physical_map=placement,
            topk_weights_dtype=torch.bfloat16,
            bias_space="score",
            out=out,
        )

    weights_bf16, ids_bf16 = route(None)
    stored = torch.empty(num_tokens, TOP_K, dtype=torch.float32, device="cuda")
    ids = torch.empty(num_tokens, TOP_K, dtype=torch.int32, device="cuda")
    weights_fp32, ids_fp32 = route((stored, ids))
    assert weights_bf16.dtype == torch.bfloat16
    assert weights_fp32.dtype == torch.float32
    # Same kernel: the same routes in the same slots, and weights that round to the BF16 store.
    assert selected[0] and selected[0] == selected[1]
    assert torch.equal(ids_fp32, ids_bf16)
    assert torch.equal(
        weights_fp32.to(torch.bfloat16).view(torch.int16),
        weights_bf16.view(torch.int16),
    )


def test_the_automatic_router_of_a_bf16_request_writes_fp32_buffers():
    route = dict(
        bias_space="score",
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        logical_to_physical_map=None,
        weights_dtype=torch.bfloat16,
        ids_dtype=torch.int32,
        bounded=False,
    )
    logits = torch.randn(64, EXPERTS, device="cuda")
    bias = torch.randn(EXPERTS, device="cuda")
    assert sigmoid_bias_topk_writes_output_buffers(logits, bias, TOP_K, **route)
    # Past 1024 experts the torch router serves, and it writes no buffers.
    wide = torch.randn(64, 1100, device="cuda")
    assert not sigmoid_bias_topk_writes_output_buffers(
        wide, torch.randn(1100, device="cuda"), TOP_K, **route
    )


@pytest.mark.parametrize(
    "experts, topk, fused", [(896, 16, True), (1100, 16, False), (896, 20, False)]
)
def test_the_minimax_router_writes_buffers_only_at_its_fused_shapes(
    experts, topk, fused
):
    # A name override reaches the MiniMax router at any shape; past its fused shapes it takes the reference path.
    logits = torch.randn(64, experts, device="cuda")
    bias = torch.randn(experts, device="cuda")
    choice = moe._choose_sigmoid_bias_topk(
        logits,
        bias,
        topk,
        partials=False,
        bias_space="score",
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        logical_to_physical_map=None,
        weights_dtype=torch.bfloat16,
        storage_dtype=torch.float32,
        ids_dtype=torch.int32,
        override="triton_minimax_sigmoid_bias_topk",
        solution=None,
        bounded=False,
    )
    assert choice.kernel.name == "triton_minimax_sigmoid_bias_topk"
    assert choice.takes_buffers is fused
    out = (
        torch.empty(64, topk, device="cuda"),
        torch.empty(64, topk, dtype=torch.int32, device="cuda"),
    )
    route = dict(
        topk=topk, renormalize=True, num_expert_group=1, topk_group=1,
        num_fused_shared_experts=0, routed_scaling_factor=1.0,
        weights_dtype=torch.bfloat16, bias_space="score",
    )  # fmt: skip
    if fused:
        minimax_biased_grouped_topk(logits, logits, bias, out=out, **route)
    else:
        with pytest.raises(ValueError, match="output buffers"):
            minimax_biased_grouped_topk(logits, logits, bias, out=out, **route)
        minimax_biased_grouped_topk(logits, logits, bias, **route)
