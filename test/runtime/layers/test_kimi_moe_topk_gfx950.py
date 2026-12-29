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

"""Generic TopK's gfx950 E896/top-k16 decode and batched routing integration."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4,
    reason="AMD CDNA4 is required for Kimi routing tests",
)


import tokenspeed_kernel.ops.moe.gluon as routing_module  # noqa: E402
import tokenspeed_kernel.ops.moe.triton as decode_topk_module  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.minimax_topk import (  # noqa: E402
    minimax_biased_grouped_topk,
)

from tokenspeed.runtime.layers.moe.topk import TopK  # noqa: E402


def _make_topk(correction_bias: torch.Tensor):
    return TopK(
        top_k=16,
        renormalize=True,
        use_grouped_topk=True,
        num_expert_group=1,
        num_fused_shared_experts=0,
        topk_group=1,
        correction_bias=correction_bias,
        routed_scaling_factor=1.0,
        router_bias_space="score",
    )


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 512])
def test_generic_topk_uses_k3_decode_or_packed_route(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
):
    """FP32 K3 routing uses decode for one row and packed for a verify window."""
    generator = torch.Generator(device="cuda").manual_seed(20260720 + num_tokens)
    hidden_states = torch.randn(
        (num_tokens, 7168),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    router_logits = torch.randn(
        (num_tokens, 896),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    correction_bias = torch.randn(
        (896,), device="cuda", dtype=torch.float32, generator=generator
    )

    expected_weights, expected_ids = minimax_biased_grouped_topk(
        hidden_states,
        router_logits,
        correction_bias,
        topk=16,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        bias_space="score",
    )
    route_calls = 0
    if num_tokens == 1:
        original_route = decode_topk_module.decode_sigmoid_bias_topk
        patch_target = decode_topk_module
        patch_name = "decode_sigmoid_bias_topk"
    else:
        original_route = decode_topk_module.kimi3_sigmoid_bias_topk
        patch_target = decode_topk_module
        patch_name = "kimi3_sigmoid_bias_topk"

    def spy_route(*args, **kwargs):
        nonlocal route_calls
        route_calls += 1
        return original_route(*args, **kwargs)

    monkeypatch.setattr(patch_target, patch_name, spy_route)
    actual = _make_topk(correction_bias)(hidden_states, router_logits)
    torch.cuda.synchronize()
    assert route_calls == 1

    # The reference requests unsorted top-k while the Gluon kernel emits score
    # order. Compare expert/weight pairs in expert-id order.
    expected_order = expected_ids.argsort(dim=-1)
    actual_order = actual.topk_ids.argsort(dim=-1)
    expected_ids = expected_ids.gather(1, expected_order)
    actual_ids = actual.topk_ids.gather(1, actual_order)
    expected_weights = expected_weights.gather(1, expected_order)
    actual_weights = actual.topk_weights.gather(1, actual_order)

    torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual_weights, expected_weights, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("num_tokens", [1, 8])
def test_generic_topk_is_cuda_graph_capturable(num_tokens: int):
    generator = torch.Generator(device="cuda").manual_seed(20260720 + num_tokens)
    hidden_states = torch.randn(
        (num_tokens, 7168),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    router_logits = torch.randn(
        (num_tokens, 896),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    correction_bias = torch.randn(
        (896,), device="cuda", dtype=torch.float32, generator=generator
    )
    topk = _make_topk(correction_bias)

    eager = topk(hidden_states, router_logits)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = topk(hidden_states, router_logits)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured.topk_ids, eager.topk_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        captured.topk_weights, eager.topk_weights, rtol=0, atol=0
    )


def test_generic_topk_uses_prefill_gluon_route(
    monkeypatch: pytest.MonkeyPatch,
):
    generator = torch.Generator(device="cuda").manual_seed(20260725)
    hidden_states = torch.randn(
        (513, 7168), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    router_logits = torch.randn(
        (513, 896), device="cuda", dtype=torch.float32, generator=generator
    )
    correction_bias = torch.randn(
        (896,), device="cuda", dtype=torch.float32, generator=generator
    )

    route_calls = 0
    original_route = routing_module.invoke_sigmoid_bias_topk_route_prefill_gluon

    def spy_route(*args, **kwargs):
        nonlocal route_calls
        route_calls += 1
        return original_route(*args, **kwargs)

    monkeypatch.setattr(
        routing_module,
        "invoke_sigmoid_bias_topk_route_prefill_gluon",
        spy_route,
    )
    actual = _make_topk(correction_bias)(hidden_states, router_logits)
    torch.cuda.synchronize()
    assert route_calls == 1
    expected_weights, expected_ids = minimax_biased_grouped_topk(
        hidden_states,
        router_logits,
        correction_bias,
        topk=16,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        bias_space="score",
    )

    actual_order = actual.topk_ids.argsort(dim=-1)
    expected_order = expected_ids.argsort(dim=-1)
    actual_ids = actual.topk_ids.gather(1, actual_order)
    expected_ids = expected_ids.gather(1, expected_order)
    actual_weights = actual.topk_weights.gather(1, actual_order)
    expected_weights = expected_weights.gather(1, expected_order)

    torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_weights,
        expected_weights,
        rtol=5e-3,
        atol=5e-3,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
