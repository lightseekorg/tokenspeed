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
from tokenspeed_kernel.ops.moe import expert_norm_combine, relu2_moe_routes
from tokenspeed_kernel.ops.moe._triton.relu2 import (
    _expert_norm_combine,
    _route_projection,
)
from torch.nn import functional as F
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _weights(experts, n, k, packed):
    if not packed:
        w = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
        return w.transpose(1, 2).contiguous(), None, w
    w = torch.randint(256, (experts, n, k // 2), dtype=torch.uint8, device="cuda")
    scale = torch.randint(
        120, 124, (experts, n, k // 32), dtype=torch.uint8, device="cuda"
    )
    positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    table = torch.cat((positive, -positive))
    nibbles = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2)
    decoded = table[nibbles.long()] * torch.exp2(scale.float() - 127).repeat_interleave(
        32, -1
    )
    return w, scale, decoded.bfloat16()


@pytest.mark.parametrize("packed", [False, True])
def test_relu2_routes_and_per_expert_norm(packed):
    torch.manual_seed(824)
    experts, hidden, intermediate, top_k = 3, 96, 64, 3
    up, up_scale, up_ref = _weights(experts, intermediate, hidden, packed)
    down, down_scale, down_ref = _weights(experts, hidden, intermediate, packed)
    scale = torch.randn(experts, hidden, device="cuda")
    start = 2

    def run(tokens):
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(experts + start + 1, (tokens, top_k), device="cuda")
        weights = torch.rand(tokens, top_k, device="cuda").bfloat16()
        routes = relu2_moe_routes(
            x,
            ids,
            start,
            up,
            down,
            up_scale,
            down_scale,
            num_experts=experts + start + 1,
            output_dtype=x.dtype,
        )
        output = expert_norm_combine(routes, ids, weights, scale, start, 1e-12)
        reference = torch.zeros(
            tokens, top_k, hidden, dtype=torch.bfloat16, device="cuda"
        )
        normalized = torch.zeros_like(reference)
        for expert in range(experts):
            rows, slots = torch.where(ids == expert + start)
            activated = F.linear(x[rows], up_ref[expert]).relu().square()
            y = F.linear(activated, down_ref[expert])
            reference[rows, slots] = y
            normalized[rows, slots] = (
                F.rms_norm(y.float(), (hidden,), eps=1e-12) * scale[expert]
            ).bfloat16()
        torch.testing.assert_close(
            routes, reference.flatten(0, 1), atol=1e-3, rtol=8e-3
        )
        expected = (normalized.float() * weights.unsqueeze(-1)).sum(1)
        torch.testing.assert_close(output, expected, atol=5e-3, rtol=8e-3)

    run(5)
    with assert_no_triton_compile(_route_projection, _expert_norm_combine):
        for tokens in (0, 1, 19, 64, 131):
            run(tokens)


def test_relu2_expert_weight_offsets_above_int32():
    experts, width = 129, 4096
    weight_bytes = experts * width * width * torch.bfloat16.itemsize
    if torch.cuda.mem_get_info()[0] < weight_bytes + (1 << 30):
        pytest.skip("Large expert offset requires a 4 GiB BF16 weight plus headroom")
    # Both projections read the same square identity at element offset 2^31.
    weight = torch.empty(experts, width, width, dtype=torch.bfloat16, device="cuda")
    weight[-1].zero_()
    weight[-1].diagonal().fill_(1)
    x = torch.full((1, width), 0.5, device="cuda", dtype=torch.bfloat16)
    ids = torch.full((1, 1), experts - 1, device="cuda", dtype=torch.int32)
    actual = relu2_moe_routes(
        x,
        ids,
        0,
        weight,
        weight,
        None,
        None,
        num_experts=experts,
        output_dtype=torch.float32,
    )
    torch.testing.assert_close(actual, x.float().square(), rtol=0, atol=0)
