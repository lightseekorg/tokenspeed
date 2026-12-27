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
from tokenspeed_kernel.numerics.torch.moe import torch_latent_route_input
from tokenspeed_kernel.ops.moe import (
    packed_projection_weight_view,
    try_latent_moe_route_projections,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

HIDDEN = 7168
ROUTER_N = 896
ROUTED_N = 3584


def _packed_weights() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(11)
    packed = (
        torch.randn(ROUTER_N + ROUTED_N, HIDDEN, dtype=torch.bfloat16, device="cuda")
        * 0.02
    )
    return packed.narrow(0, 0, ROUTER_N), packed.narrow(0, ROUTER_N, ROUTED_N)


def _serves(tokens: int) -> bool:
    if not current_platform().is_nvidia:
        return False
    from tokenspeed_kernel.ops.moe.native import LATENT_ROUTE_INPUT_MIN_TOKENS

    return tokens >= LATENT_ROUTE_INPUT_MIN_TOKENS


def test_packed_view_covers_two_consecutive_projections() -> None:
    router, routed = _packed_weights()
    assert packed_projection_weight_view(router, routed).shape == (
        ROUTER_N + ROUTED_N,
        HIDDEN,
    )
    assert packed_projection_weight_view(routed, router) is None
    assert packed_projection_weight_view(router, routed.clone()) is None
    assert (
        packed_projection_weight_view(router_weight=router, routed_weight=routed)
        is not None
    )


@pytest.mark.parametrize("tokens", [1, 16, 32, 33, 64, 128, 256, 1024])
def test_route_projections_match_the_reference(tokens: int) -> None:
    router, routed = _packed_weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.05

    result = try_latent_moe_route_projections(hidden, router, routed)

    if not _serves(tokens):
        assert result is None
        return
    logits, latent = result
    expected_logits, expected_latent = torch_latent_route_input(
        hidden_states=hidden, router_weight=router, routed_weight=routed
    )
    # Expert selection reads FP32 logits; both outputs are dense for their consumers.
    assert logits.dtype == torch.float32 and latent.dtype == torch.bfloat16
    assert logits.is_contiguous() and latent.is_contiguous()
    torch.testing.assert_close(logits, expected_logits, atol=1e-5, rtol=1e-5)
    # The latent rounds once from an FP32 sum: at most one BF16 ulp from the reference.
    torch.testing.assert_close(latent, expected_latent, atol=2**-14, rtol=2**-7)


def test_unpacked_weights_keep_the_separate_projections() -> None:
    router, routed = _packed_weights()
    hidden = torch.randn(256, HIDDEN, dtype=torch.bfloat16, device="cuda")

    assert try_latent_moe_route_projections(hidden, router, routed.clone()) is None


def test_mismatched_projection_widths_are_refused() -> None:
    router, routed = _packed_weights()
    hidden = torch.randn(256, HIDDEN // 2, dtype=torch.bfloat16, device="cuda")

    with pytest.raises(ValueError, match="input width"):
        try_latent_moe_route_projections(hidden, router, routed)


@pytest.mark.parametrize("rows", [1, 7, 33, 256])
def test_split_matches_the_slice_and_cast_bit_for_bit(rows: int) -> None:
    from tokenspeed_kernel.ops.moe._triton.route_split import split_route_projections

    packed = torch.randn(rows, ROUTER_N + ROUTED_N, device="cuda")
    logits, latent = split_route_projections(packed, ROUTER_N, torch.bfloat16)

    assert logits.is_contiguous() and latent.is_contiguous()
    assert torch.equal(logits, packed[:, :ROUTER_N])
    assert torch.equal(latent, packed[:, ROUTER_N:].to(torch.bfloat16))


def test_split_compiles_once_across_row_counts() -> None:
    from tokenspeed_kernel.ops.moe._triton.route_split import (
        _route_split_kernel,
        split_route_projections,
    )

    for rows in (16, 17):
        split_route_projections(
            torch.randn(rows, ROUTER_N + ROUTED_N, device="cuda"),
            ROUTER_N,
            torch.bfloat16,
        )
    with assert_no_triton_compile(_route_split_kernel):
        for rows in (1, 33, 96, 255, 1024):
            split_route_projections(
                torch.randn(rows, ROUTER_N + ROUTED_N, device="cuda"),
                ROUTER_N,
                torch.bfloat16,
            )
