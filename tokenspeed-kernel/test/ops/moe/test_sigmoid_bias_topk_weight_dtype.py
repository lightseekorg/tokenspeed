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
"""FP32 sigmoid-bias top-k weights round to the BF16 weights bit for bit.

An expert-parallel transport that carries FP32 weights takes them from the
top-k directly and rounds them to the experts' BF16 after the exchange; that
must reproduce the top-k's own BF16 store.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

EXPERTS, TOP_K = 896, 16


# Rows on both sides of the packed kernel's row cap.
@pytest.mark.parametrize("num_tokens", [1, 64, 256, 257, 1024])
@pytest.mark.parametrize("renormalize", [False, True])
def test_fp32_weights_round_to_the_bf16_weights(num_tokens, renormalize):
    torch.manual_seed(num_tokens)
    logits = torch.randn(num_tokens, EXPERTS, device="cuda") * 0.2
    bias = torch.randn(EXPERTS, device="cuda") * 0.01

    def route(weights_dtype):
        return moe_topk(
            logits,
            TOP_K,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=renormalize,
            routed_scaling_factor=2.827,
            correction_bias=bias,
            topk_weights_dtype=weights_dtype,
            bias_space="score",
        )

    weights_fp32, ids_fp32 = route(torch.float32)
    weights_bf16, ids_bf16 = route(torch.bfloat16)
    assert weights_fp32.dtype == torch.float32
    assert weights_bf16.dtype == torch.bfloat16
    assert torch.equal(ids_fp32, ids_bf16)
    assert torch.equal(
        weights_fp32.to(torch.bfloat16).view(torch.int16),
        weights_bf16.view(torch.int16),
    )
