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

"""Slot handling of the gfx950 Gluon ``expert_norm_combine``.

The kernel loads a token's ids and routing weights together and picks each
slot's values in registers. These cases cover top-k widths that are not
powers of two (padded pick vectors), ids on both sides of the local expert
range, and weights whose sign or width the pick must keep exactly."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe._triton.relu2 import (  # noqa: E402
    triton_expert_norm_combine,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.expert_norm_combine import (  # noqa: E402
    gluon_expert_norm_combine_gfx950,
    launch_gluon_expert_norm_combine_gfx950,
)

EPS = 1e-6


def _inputs(tokens, top_k, hidden, start, ids_dtype, weights_dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # Global ids 0-255 around a 32-expert local range starting at ``start``.
    ids = (
        torch.stack(
            [
                torch.randperm(256, generator=gen, device="cuda")[:top_k]
                for _ in range(tokens)
            ]
        )
        if tokens
        else torch.empty(0, top_k, dtype=torch.int64, device="cuda")
    )
    routes = (torch.randn(tokens * top_k, hidden, generator=gen, device="cuda") * 3).to(
        torch.bfloat16
    )
    weights = torch.rand(tokens, top_k, generator=gen, device="cuda") - 0.25
    if tokens:
        # Signed zeros must keep their sign through the pick.
        weights[0, 0] = -0.0
        weights[-1, -1] = 0.0
    scale = torch.rand(32, hidden, generator=gen, device="cuda") + 0.5
    return (
        routes,
        ids.to(ids_dtype).contiguous(),
        weights.to(weights_dtype).contiguous(),
        scale,
        start,
    )


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("top_k", [1, 2, 3, 6, 8, 9])
@pytest.mark.parametrize("tokens", [1, 7, 300])
def test_matches_triton_bitwise_for_any_top_k(tokens, top_k, ids_dtype, weights_dtype):
    routes, ids, weights, scale, start = _inputs(
        tokens, top_k, 1024, 96, ids_dtype, weights_dtype, tokens * 16 + top_k
    )
    got = launch_gluon_expert_norm_combine_gfx950(
        routes, ids, weights, scale, start, EPS
    )
    want = triton_expert_norm_combine(routes, ids, weights, scale, start, EPS)
    torch.testing.assert_close(got, want, atol=0, rtol=0)
    assert torch.equal(got.signbit(), want.signbit())


@pytest.mark.parametrize("start", [0, 224, 250])
def test_ids_outside_the_local_range_contribute_zero(start):
    """Local ranges at both ends of the id space, including one that runs past
    the last global id."""
    routes, ids, weights, scale, _ = _inputs(
        56, 8, 8192, start, torch.int64, torch.float32, start
    )
    got = launch_gluon_expert_norm_combine_gfx950(
        routes, ids, weights, scale, start, EPS
    )
    want = triton_expert_norm_combine(routes, ids, weights, scale, start, EPS)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_int64_ids_past_int32_contribute_zero():
    """int64 ids whose low 32 bits fall in the local range are not local."""
    routes, ids, weights, scale, start = _inputs(
        7, 8, 1024, 96, torch.int64, torch.float32, 3
    )
    ids[0, 0] = 2**32 + start
    ids[1, 3] = 2**32 + start + 5
    ids[2, 1] = -(2**32) + start + 1
    got = launch_gluon_expert_norm_combine_gfx950(
        routes, ids, weights, scale, start, EPS
    )
    want = triton_expert_norm_combine(routes, ids, weights, scale, start, EPS)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_no_recompile_across_token_counts_with_six_slots():
    def run(tokens):
        routes, ids, weights, scale, start = _inputs(
            tokens, 6, 8192, 0, torch.int32, torch.float32, tokens
        )
        launch_gluon_expert_norm_combine_gfx950(routes, ids, weights, scale, start, EPS)

    run(1)
    with assert_no_triton_compile(gluon_expert_norm_combine_gfx950):
        for tokens in (2, 7, 28, 56, 112, 224, 448):
            run(tokens)
