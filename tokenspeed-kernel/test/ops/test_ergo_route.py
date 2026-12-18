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

import pytest
import torch
from tokenspeed_kernel.ops.moe._triton.ergo_route import _ergo_route_kernel, ergo_route
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

TOP_K = 8
SCALE = 2.828


def _reference(logits, bias, weights_dtype):
    scores = logits.sigmoid()
    # A stable descending sort puts the lower expert id first among ties.
    ids = torch.sort(scores + bias, dim=1, descending=True, stable=True).indices
    ids = ids[:, :TOP_K]
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(1, keepdim=True) + 1e-20) * SCALE
    return weights.to(weights_dtype), ids


@pytest.mark.parametrize("tokens", [1, 7, 72, 600, 2100])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
def test_ergo_route_matches_reference(tokens, tied, weights_dtype):
    torch.manual_seed(tokens)
    experts = 256
    logits = torch.randn(tokens, experts, device="cuda") * 3
    bias = torch.randn(experts, device="cuda") * 0.1
    if tied:
        # Coarse logits and a zero bias make many exactly equal scores.
        logits = (logits * 2).round() / 2
        bias.zero_()
    weights, ids = ergo_route(
        logits,
        bias,
        top_k=TOP_K,
        routed_scaling_factor=SCALE,
        weights_dtype=weights_dtype,
    )
    ref_weights, ref_ids = _reference(logits, bias, weights_dtype)
    assert ids.dtype == torch.int32
    torch.testing.assert_close(ids.long(), ref_ids, rtol=0, atol=0)
    # Sigmoid rounds like torch; only the order of the 8-term sum differs.
    torch.testing.assert_close(weights, ref_weights, rtol=5e-7, atol=0)


def test_ergo_route_reads_strided_logits():
    torch.manual_seed(0)
    storage = torch.randn(33, 300, device="cuda")
    logits = storage[:, :256]
    bias = torch.randn(256, device="cuda") * 0.1
    weights, ids = ergo_route(
        logits,
        bias,
        top_k=TOP_K,
        routed_scaling_factor=SCALE,
        weights_dtype=torch.float32,
    )
    ref_weights, ref_ids = _reference(logits, bias, torch.float32)
    torch.testing.assert_close(ids.long(), ref_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, ref_weights, rtol=5e-7, atol=0)


def test_ergo_route_token_count_does_not_recompile():
    bias = torch.zeros(256, device="cuda")

    def route(tokens):
        logits = torch.randn(tokens, 256, device="cuda")
        ergo_route(
            logits,
            bias,
            top_k=TOP_K,
            routed_scaling_factor=SCALE,
            weights_dtype=torch.bfloat16,
        )

    for tokens in (1, 16, 17, 1024, 1040, 4096, 4112):
        route(tokens)
    with assert_no_triton_compile(_ergo_route_kernel):
        for tokens in (3, 48, 200, 999, 1600, 3000, 5003):
            route(tokens)
