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

"""Test one MoE-tail router with all four logit quarters already published."""

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.extern import (  # noqa: E402
    compile_options,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.route import (  # noqa: E402
    stage_route,
)


@gluon.jit
def _route_kernel(logits, bias, route, epoch, flags, peers):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    parts = gl.allocate_shared_memory(gl.float32, [4096], shared)
    red = gl.allocate_shared_memory(gl.float32, [2048], shared)
    stage_route(
        logits,
        parts,
        bias,
        route,
        red,
        gl.to_tensor(0),
        gl.load(epoch),
        1,
        (epoch, flags, peers, gl.to_tensor(0), 0, 9),
    )


def _route(logits, bias):
    # Eight ranks, each with four partials for its 112 experts.
    epoch = torch.tensor([1, 100000000, 0, 0, 0, 0], device="cuda", dtype=torch.int32)
    flags = torch.zeros(32, device="cuda", dtype=torch.uint8)
    peers = torch.full((8,), flags.data_ptr(), device="cuda", dtype=torch.int64)
    parts = torch.zeros((8, 4, 112), device="cuda")
    parts[:, 0] = logits.reshape(8, 112)
    tagged = (parts.view(torch.int32).long() & 0xFFFFFFFF) | (1 << 32)
    route = torch.zeros(32, device="cuda", dtype=torch.int64)
    _route_kernel[(1,)](
        tagged,
        bias,
        route,
        epoch,
        flags,
        peers,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=False,
        **compile_options()
    )
    assert torch.all((route >> 32) == 1)
    return route[:16].int(), route[16:].int().view(torch.float32)


@pytest.mark.parametrize("candidates", [16, 32, 33, 64, 65, 896])
def test_route_threshold_ties(candidates: int):
    # Place equal maxima in 16 distinct groups, then add more ties. Both
    # experts of a thread can reach the threshold. Tie order must survive
    # the changes in ranking width and the switch to full selection.
    bias = torch.full((896,), -1.0, device="cuda")
    order = torch.arange(896, device="cuda").reshape(56, 16).T.flatten()
    bias[order[:candidates]] = 0.0
    expected = order[:candidates].sort().values[:16]
    ids, weights = _route(torch.zeros_like(bias), bias)
    assert torch.equal(ids, expected)
    assert torch.equal(weights, torch.full_like(weights, 1 / 16))


def test_route_uses_bias_only_for_selection():
    # Alternate low and high expert IDs, with some ties at the boundary.
    ids = torch.arange(896, device="cuda")
    logits = (ids % 7).float() - 3.0
    bias = (ids % 9).float() - 6.0
    scores = torch.sigmoid(logits)
    expected = (scores + bias).argsort(descending=True, stable=True)[:16]
    chosen, weights = _route(logits, bias)
    assert torch.equal(chosen, expected)
    expected_weights = scores[expected] / scores[expected].sum()
    torch.testing.assert_close(weights, expected_weights, rtol=1e-6, atol=1e-8)
