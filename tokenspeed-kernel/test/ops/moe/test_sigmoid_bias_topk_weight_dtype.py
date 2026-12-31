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
from tokenspeed_kernel.ops.moe import moe_topk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

EXPERTS, TOP_K = 896, 16


# Rows on both sides of the packed kernel's row cap and of the FP32 prefill kernel's minimum.
@pytest.mark.parametrize("num_tokens", [1, 64, 256, 257, 1024, 2560, 4096])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.827])
def test_fp32_storage_of_a_bf16_request_rounds_to_its_bf16_store(
    num_tokens, renormalize, scale
):
    torch.manual_seed(num_tokens)
    logits = torch.randn(num_tokens, EXPERTS, device="cuda") * 0.2
    bias = torch.randn(EXPERTS, device="cuda") * 0.01

    def route(out):
        return moe_topk(
            logits,
            TOP_K,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=renormalize,
            routed_scaling_factor=scale,
            correction_bias=bias,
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
    assert torch.equal(ids_fp32, ids_bf16)
    assert torch.equal(
        weights_fp32.to(torch.bfloat16).view(torch.int16),
        weights_bf16.view(torch.int16),
    )
