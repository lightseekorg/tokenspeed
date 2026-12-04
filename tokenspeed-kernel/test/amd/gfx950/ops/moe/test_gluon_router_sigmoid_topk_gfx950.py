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
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 fused router top-k tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe import moe_topk  # noqa: E402
from tokenspeed_kernel.ops.moe.native import torch_sigmoid_bias_topk  # noqa: E402
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe import router_sigmoid_topk  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import mxfp4_gemm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
)

# GLM-5.x's router: 256 experts over a 6144-wide hidden state, top-8.
EXPERTS = 256
HIDDEN = 6144
TOP_K = 8
# The A4W4 experts' intermediate width.
INTER = 64
SCALE = 2.5


def _router(seed: int, exact: bool):
    """BF16 tokens, router weight and an FP32 correction bias.

    ``exact`` draws small multiples of powers of two, so FP32 sums are exact in
    any order and the logits equal the reference GEMM's bit for bit.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    if exact:
        weight = torch.randint(-2, 3, (EXPERTS, HIDDEN), device="cuda", generator=g)
        weight = (weight.float() * 2.0**-6).bfloat16()
    else:
        weight = (
            torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02
        ).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.01

    def tokens(m: int) -> torch.Tensor:
        if exact:
            x = torch.randint(-2, 3, (m, HIDDEN), device="cuda", generator=g)
            return (x.float() * 2.0**-3).bfloat16()
        return torch.randn(m, HIDDEN, device="cuda", generator=g).bfloat16()

    return tokens, weight, bias


def _reference(x, weight, bias):
    """The separate path: BF16 router GEMM, then the torch sigmoid-bias top-k."""
    logits = (x.float() @ weight.float().T).bfloat16()
    return torch_sigmoid_bias_topk(
        router_logits=logits,
        correction_bias=bias,
        topk=TOP_K,
        routed_scaling_factor=SCALE,
        normalize_topk_weights=True,
    )


def _launch(x, weight, bias, counters, prepared=None):
    return router_sigmoid_topk.launch_gluon_router_sigmoid_bias_topk_gfx950(
        x,
        weight,
        bias,
        TOP_K,
        routed_scaling_factor=SCALE,
        normalize_topk_weights=True,
        counters=counters,
        prepared=prepared,
    )


def _by_expert(weights, ids):
    order = ids.argsort(dim=-1)
    return weights.gather(1, order), ids.gather(1, order)


# 1-4 rows fill one token tile partly, 16 and 32 several tiles of both
# launch shapes.
@pytest.mark.parametrize("m", [1, 3, 4, 16, 17, 32])
def test_matches_reference_exactly_on_exact_logits(m: int) -> None:
    tokens, weight, bias = _router(seed=m, exact=True)
    x = tokens(m)
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")

    weights, ids = _launch(x, weight, bias, counters)
    ref_weights, ref_ids = _reference(x, weight, bias)

    # Same experts and BF16-rounded weights; the reference's order is unsorted.
    weights, ids = _by_expert(weights, ids)
    ref_weights, ref_ids = _by_expert(ref_weights, ref_ids)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_weights)
    # Every arrival counter is left zeroed for the next launch.
    assert not counters.any()


def test_selects_like_reference_on_random_logits() -> None:
    tokens, weight, bias = _router(seed=0, exact=False)
    x = tokens(32)
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")

    weights, ids = _by_expert(*_launch(x, weight, bias, counters))
    ref_weights, ref_ids = _by_expert(*_reference(x, weight, bias))

    # FP32 accumulation order can move a logit by one BF16 step, which flips
    # only a near tie.
    same = (ids == ref_ids).all(dim=-1)
    assert same.float().mean().item() >= 0.95
    torch.testing.assert_close(
        weights[same], ref_weights[same], atol=2.0**-7, rtol=2.0**-7
    )


def test_moe_topk_selects_the_fused_router_up_to_its_token_limit() -> None:
    tokens, weight, bias = _router(seed=1, exact=True)

    def route(m: int):
        return moe_topk(
            None,
            TOP_K,
            "sigmoid",
            "topk",
            True,
            SCALE,
            correction_bias=bias,
            hidden_states=tokens(m),
            gate_weight=weight,
        )

    weights, ids = route(router_sigmoid_topk.ROUTER_TOPK_MAX_TOKENS)
    assert weights.shape == ids.shape == (32, TOP_K)
    with pytest.raises(NoKernelFoundError):
        route(router_sigmoid_topk.ROUTER_TOPK_MAX_TOKENS + 1)


def test_cuda_graph_replay_matches_eager() -> None:
    tokens, weight, bias = _router(seed=2, exact=True)
    x = tokens(4)
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")
    _launch(x, weight, bias, counters)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = _launch(x, weight, bias, counters)
    x.copy_(tokens(4))
    graph.replay()

    expected_weights, expected_ids = _launch(x, weight, bias, counters)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(weights, expected_weights)
    assert not counters.any()


def test_token_counts_do_not_recompile() -> None:
    tokens, weight, bias = _router(seed=3, exact=True)
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")
    # One launch shape up to 16 tokens and one up to 32; the token count is a
    # runtime argument.
    _launch(tokens(1), weight, bias, counters)
    _launch(tokens(17), weight, bias, counters)
    with assert_no_triton_compile(
        router_sigmoid_topk.gluon_router_sigmoid_bias_topk_gfx950
    ):
        for m in (2, 3, 5, 8, 16, 18, 25, 32):
            _launch(tokens(m), weight, bias, counters)
    torch.cuda.synchronize()


def _a4w4_experts(inter: int = INTER) -> torch.nn.Module:
    """Random MXFP4 experts of the router's width, in N16 banks."""
    g = torch.Generator(device="cuda").manual_seed(7)

    def param(high, *shape):
        low = 0 if high == 256 else 118
        return torch.nn.Parameter(
            torch.randint(
                low, high, shape, device="cuda", dtype=torch.uint8, generator=g
            ),
            requires_grad=False,
        )

    w = torch.nn.Module()
    w.w13_weight = param(256, EXPERTS, 2 * inter, HIDDEN // 2)
    w.w13_weight_scale = param(124, EXPERTS, 2 * inter, HIDDEN // 32)
    w.w2_weight = param(256, EXPERTS, HIDDEN, inter // 2)
    w.w2_weight_scale = param(124, EXPERTS, HIDDEN, inter // 32)
    w.w13_input_layout = "concatenated"
    preprocess_n16_mxfp4_weights(w)
    return w


# One partial and several full token tiles of both launch shapes.
@pytest.mark.parametrize("m", [1, 3, 16, 32])
def test_prepared_routing_replaces_the_experts_prep_launch(m: int) -> None:
    tokens, weight, bias = _router(seed=m, exact=False)
    x = tokens(m)
    w = _a4w4_experts()
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")
    prepared = mxfp4_gemm.prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
        m, HIDDEN, INTER, TOP_K, EXPERTS, x.device
    )

    weights, ids = _launch(x, weight, bias, counters, prepared)
    # The same routes as without the routing buffers.
    plain_weights, plain_ids = _launch(x, weight, bias, counters)
    assert torch.equal(ids, plain_ids) and torch.equal(weights, plain_weights)
    assert not counters.any()

    def experts(routing):
        return mxfp4_gemm.launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
            x,
            w.w13_weight,
            w.w13_weight_scale,
            w.w2_weight,
            w.w2_weight_scale,
            weights,
            ids,
            True,
            swiglu_limit=0.0,
            shared=None,
            prepared=routing,
        )

    # The quantized tokens and the expert grouping equal the prep launch's:
    # the order of routes inside an expert panel does not change the bits.
    torch.testing.assert_close(experts(prepared), experts(None), atol=0, rtol=0)


def test_prepared_routing_token_counts_do_not_recompile() -> None:
    tokens, weight, bias = _router(seed=4, exact=True)
    counters = torch.zeros(64, dtype=torch.int32, device="cuda")

    def launch(m: int) -> None:
        prepared = mxfp4_gemm.prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
            m, HIDDEN, INTER, TOP_K, EXPERTS, torch.device("cuda")
        )
        _launch(tokens(m), weight, bias, counters, prepared)

    launch(1)
    launch(17)
    with assert_no_triton_compile(
        router_sigmoid_topk.gluon_router_sigmoid_bias_topk_gfx950
    ):
        for m in (2, 3, 5, 8, 16, 18, 25, 32):
            launch(m)
    torch.cuda.synchronize()
