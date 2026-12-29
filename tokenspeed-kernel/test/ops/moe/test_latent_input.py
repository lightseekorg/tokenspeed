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
from tokenspeed_kernel.numerics.torch.moe import torch_latent_input
from tokenspeed_kernel.ops.moe import (
    latent_moe_input_projections,
    packed_projection_weight_view,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

HIDDEN = 1024
ROUTER_N = 256
ROUTED_N = 512
SHARED_N = 128
GATE_CLAMP = 2.5
UP_CLAMP = 1.0


def test_amd_latent_moe_registrations_are_platform_scoped() -> None:
    registry = KernelRegistry.get()
    expected_modules = {
        "gluon_latent_expert_shared_gfx950": ("tokenspeed_kernel.ops.moe.gluon"),
        "gluon_latent_input_decode_gfx950": ("tokenspeed_kernel.ops.moe.gluon"),
        "gluon_latent_input_small_batch_gfx950": ("tokenspeed_kernel.ops.moe.gluon"),
        "gluon_latent_input_decode_gfx1250": ("tokenspeed_kernel.ops.moe.gluon"),
    }
    implementations = {name: registry.get_impl(name) for name in expected_modules}
    if current_platform().is_amd:
        assert {
            name: implementation.__module__
            for name, implementation in implementations.items()
        } == expected_modules
    else:
        assert all(
            implementation is None for implementation in implementations.values()
        )


def _concatenated_weights(
    device: str = "cuda",
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    torch.manual_seed(7)
    widths = (ROUTER_N, ROUTED_N, 2 * SHARED_N)
    fused = torch.randn(sum(widths), HIDDEN, dtype=torch.bfloat16, device=device) * 0.02
    offset = 0
    views = []
    for width in widths:
        views.append(fused.narrow(0, offset, width))
        offset += width
    return fused, views


def _reference(hidden, views):
    return torch_latent_input(
        hidden_states=hidden,
        router_weight=views[0],
        routed_weight=views[1],
        shared_gate_up_weight=views[2],
        gate_clamp=GATE_CLAMP,
        up_clamp=UP_CLAMP,
    )


def test_packed_weight_view_requires_consecutive_rows() -> None:
    fused, views = _concatenated_weights()
    assert packed_projection_weight_view(*views) is not None
    assert packed_projection_weight_view(*views).shape == fused.shape
    assert packed_projection_weight_view(views[1], views[0], views[2]) is None
    assert packed_projection_weight_view(views[0], views[1], views[2].clone()) is None
    router, routed, shared = views
    assert (
        packed_projection_weight_view(
            router_weight=router, routed_weight=routed, shared_gate_up_weight=shared
        ).shape
        == fused.shape
    )


@pytest.mark.parametrize("tokens", [1, 2, 7, 16, 33, 64, 129, 256, 512])
def test_latent_input_matches_composition(tokens: int) -> None:
    _, views = _concatenated_weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.05

    router, routed, shared = latent_moe_input_projections(
        hidden,
        *views,
        gate_clamp=GATE_CLAMP,
        up_clamp=UP_CLAMP,
        override="triton_latent_input_packed",
    )
    expected_router, expected_routed, expected_shared = _reference(hidden, views)

    # Expert selection reads the router in FP32, so a single GEMM over the
    # concatenated weight must not round those logits to the activation dtype.
    assert router.dtype == torch.float32
    torch.testing.assert_close(router, expected_router, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(routed, expected_routed, atol=8e-3, rtol=8e-3)
    torch.testing.assert_close(shared, expected_shared, atol=8e-3, rtol=8e-3)


def test_latent_input_without_up_clamp() -> None:
    _, views = _concatenated_weights()
    hidden = torch.randn(8, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.05

    _, _, shared = latent_moe_input_projections(
        hidden,
        *views,
        gate_clamp=GATE_CLAMP,
        up_clamp=None,
        override="triton_latent_input_packed",
    )

    gate, up = torch.nn.functional.linear(hidden, views[2]).chunk(2, dim=-1)
    expected = (
        GATE_CLAMP
        * torch.tanh(gate.float() / GATE_CLAMP)
        * torch.sigmoid(gate.float())
        * up.float()
    ).to(hidden.dtype)
    torch.testing.assert_close(shared, expected, atol=8e-3, rtol=8e-3)


def test_latent_input_masks_partial_k_tile() -> None:
    hidden_size = 192
    widths = (ROUTER_N, ROUTED_N, 2 * SHARED_N)
    packed = torch.randn(sum(widths), hidden_size, dtype=torch.bfloat16, device="cuda")
    views = list(packed.split(widths))
    hidden = torch.randn(2, hidden_size, dtype=torch.bfloat16, device="cuda")

    actual = latent_moe_input_projections(
        hidden,
        *views,
        gate_clamp=GATE_CLAMP,
        up_clamp=UP_CLAMP,
        override="triton_latent_input_packed",
    )
    expected = _reference(hidden, views)
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=8e-3, rtol=8e-3)


def test_unpacked_weights_do_not_select_the_packed_kernel() -> None:
    _, views = _concatenated_weights()
    separate = [view.clone() for view in views]
    hidden = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.05

    packed_result = latent_moe_input_projections(
        hidden, *views, gate_clamp=GATE_CLAMP, up_clamp=UP_CLAMP
    )
    separate_result = latent_moe_input_projections(
        hidden, *separate, gate_clamp=GATE_CLAMP, up_clamp=UP_CLAMP
    )
    for packed_tensor, separate_tensor in zip(
        packed_result, separate_result, strict=True
    ):
        torch.testing.assert_close(packed_tensor, separate_tensor, atol=8e-3, rtol=8e-3)
