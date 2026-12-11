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

# (experts, hidden) of the routers: GLM-5.3 (256 over 6144) and
# GLM-5.3-Flash (288 over 4096: the last expert tile of either launch shape is
# partial, and only some routing lanes hold experts), plus expert counts that
# are not multiples of 16 or 64 (on small and wide routers, which take both
# launch shapes), and the most experts served.
GLM = (256, 6144)
FLASH = (288, 4096)
SHAPES = [GLM, FLASH, (72, 1024), (100, 16384), (512, 4096)]
TOP_K = 8
# The A4W4 experts' intermediate width.
INTER = 64
SCALE = 2.5


def _router(seed: int, exact: bool, shape: tuple[int, int]):
    """BF16 tokens, router weight and an FP32 correction bias.

    ``exact`` draws small multiples of powers of two, so FP32 sums are exact in
    any order and the logits equal the reference GEMM's bit for bit.
    """
    experts, hidden = shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    if exact:
        weight = torch.randint(-2, 3, (experts, hidden), device="cuda", generator=g)
        weight = (weight.float() * 2.0**-6).bfloat16()
    else:
        weight = (
            torch.randn(experts, hidden, device="cuda", generator=g) * 0.02
        ).bfloat16()
    bias = torch.randn(experts, device="cuda", generator=g) * 0.01

    def tokens(m: int) -> torch.Tensor:
        if exact:
            x = torch.randint(-2, 3, (m, hidden), device="cuda", generator=g)
            return (x.float() * 2.0**-3).bfloat16()
        return torch.randn(m, hidden, device="cuda", generator=g).bfloat16()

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


def _counters() -> torch.Tensor:
    return torch.zeros(64, dtype=torch.int32, device="cuda")


# 1-4 rows fill one token tile partly, 16-32 several tiles of both launch
# shapes (the switch between them depends on the router's size).
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 4, 16, 17, 24, 25, 32])
def test_matches_reference_exactly_on_exact_logits(shape, m: int) -> None:
    tokens, weight, bias = _router(seed=m, exact=True, shape=shape)
    x = tokens(m)
    counters = _counters()

    weights, ids = _launch(x, weight, bias, counters)
    ref_weights, ref_ids = _reference(x, weight, bias)

    # Same experts and BF16-rounded weights; the reference's order is unsorted.
    weights, ids = _by_expert(weights, ids)
    ref_weights, ref_ids = _by_expert(ref_weights, ref_ids)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_weights)
    # Every arrival counter is left zeroed for the next launch.
    assert not counters.any()


@pytest.mark.parametrize("shape", [GLM, FLASH])
@pytest.mark.parametrize("m", [1, 16, 32])
def test_bias_selects_and_unbiased_scores_weigh(shape, m: int) -> None:
    """Biases further apart than any two scores pick the experts by
    themselves; the weights still normalize the selected experts' unbiased
    scores."""
    experts = shape[0]
    tokens, weight, _ = _router(seed=10 + m, exact=True, shape=shape)
    generator = torch.Generator(device="cuda").manual_seed(3)
    # Distinct biases 2 apart, while scores lie in (0, 1).
    bias = torch.randperm(experts, device="cuda", generator=generator).float() * 2
    x = tokens(m)

    weights, ids = _by_expert(*_launch(x, weight, bias, _counters()))
    ref_weights, ref_ids = _by_expert(*_reference(x, weight, bias))

    expected = bias.topk(TOP_K).indices.sort().values.int()
    assert torch.equal(ids, expected.expand(m, -1))
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_weights)


@pytest.mark.parametrize("shape", [GLM, FLASH, (100, 1024)])
@pytest.mark.parametrize("m", [1, 5, 32])
def test_ties_go_to_the_lower_expert_id(shape, m: int) -> None:
    """Equal ``score + bias`` choices select the lowest expert ids, whichever
    routing lanes and candidate slots hold them."""
    experts, hidden = shape
    tokens, _, _ = _router(seed=m, exact=False, shape=shape)
    # Zero logits: every score is sigmoid(0) = 0.5, so the bias alone orders
    # the experts, and experts with equal biases tie exactly.
    weight = torch.zeros(experts, hidden, dtype=torch.bfloat16, device="cuda")
    expert = torch.arange(experts, device="cuda")
    for bias in (
        torch.zeros(experts, device="cuda"),
        (expert % 5).float() * 2.0**-4,
        # The leading ties sit in different lanes and candidate slots.
        torch.where(expert % 37 == 36, 1.0, (expert % 7).float() * 2.0**-4),
    ):
        x = tokens(m)

        weights, ids = _launch(x, weight, bias, _counters())

        choice = torch.full((experts,), 0.5, device="cuda") + bias
        # A stable descending sort keeps equal choices in expert order.
        expected = choice.sort(descending=True, stable=True).indices[:TOP_K].int()
        assert torch.equal(ids, expected.expand(m, -1)), bias
        # Equal scores of 0.5 normalize to 1 / TOP_K each.
        assert torch.equal(weights, torch.full_like(weights, SCALE / TOP_K))


@pytest.mark.parametrize("shape", [GLM, FLASH])
def test_selects_like_reference_on_random_logits(shape) -> None:
    tokens, weight, bias = _router(seed=0, exact=False, shape=shape)
    x = tokens(32)

    weights, ids = _by_expert(*_launch(x, weight, bias, _counters()))
    ref_weights, ref_ids = _by_expert(*_reference(x, weight, bias))

    # FP32 accumulation order can move a logit by one BF16 step, which flips
    # only a near tie.
    same = (ids == ref_ids).all(dim=-1)
    assert same.float().mean().item() >= 0.95
    torch.testing.assert_close(
        weights[same], ref_weights[same], atol=2.0**-7, rtol=2.0**-7
    )


def _moe_topk_fused(x, weight, bias):
    return moe_topk(
        None,
        TOP_K,
        "sigmoid",
        "topk",
        True,
        SCALE,
        correction_bias=bias,
        hidden_states=x,
        gate_weight=weight,
    )


@pytest.mark.parametrize("shape", [GLM, FLASH])
def test_moe_topk_selects_the_fused_router_up_to_its_token_limit(shape) -> None:
    tokens, weight, bias = _router(seed=1, exact=True, shape=shape)
    limit = router_sigmoid_topk.ROUTER_TOPK_MAX_TOKENS

    weights, ids = _moe_topk_fused(tokens(limit), weight, bias)
    assert weights.shape == ids.shape == (limit, TOP_K)
    with pytest.raises(NoKernelFoundError):
        _moe_topk_fused(tokens(limit + 1), weight, bias)


def test_moe_topk_selects_the_fused_router_up_to_its_expert_limit() -> None:
    limit = router_sigmoid_topk.ROUTER_TOPK_MAX_EXPERTS
    tokens, weight, bias = _router(seed=2, exact=True, shape=(limit, 512))

    weights, ids = _moe_topk_fused(tokens(4), weight, bias)
    assert weights.shape == ids.shape == (4, TOP_K)
    tokens, weight, bias = _router(seed=2, exact=True, shape=(limit + 1, 512))
    with pytest.raises(NoKernelFoundError):
        _moe_topk_fused(tokens(4), weight, bias)


@pytest.mark.parametrize("shape", [GLM, FLASH])
def test_cuda_graph_replay_matches_eager(shape) -> None:
    tokens, weight, bias = _router(seed=2, exact=True, shape=shape)
    x = tokens(4)
    counters = _counters()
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


@pytest.mark.parametrize("shape", [GLM, FLASH])
def test_token_counts_do_not_recompile(shape) -> None:
    tokens, weight, bias = _router(seed=3, exact=True, shape=shape)
    counters = _counters()
    # One launch shape for small batches and one up to 32 tokens; the token
    # count is a runtime argument.
    _launch(tokens(1), weight, bias, counters)
    _launch(tokens(32), weight, bias, counters)
    with assert_no_triton_compile(
        router_sigmoid_topk.gluon_router_sigmoid_bias_topk_gfx950
    ):
        for m in range(2, 32):
            _launch(tokens(m), weight, bias, counters)
    torch.cuda.synchronize()


def _a4w4_experts(experts: int, hidden: int) -> torch.nn.Module:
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
    w.w13_weight = param(256, experts, 2 * INTER, hidden // 2)
    w.w13_weight_scale = param(124, experts, 2 * INTER, hidden // 32)
    w.w2_weight = param(256, experts, hidden, INTER // 2)
    w.w2_weight_scale = param(124, experts, hidden, INTER // 32)
    w.w13_input_layout = "concatenated"
    preprocess_n16_mxfp4_weights(w)
    return w


# One partial and several full token tiles of both launch shapes.
@pytest.mark.parametrize("shape", [GLM, FLASH])
@pytest.mark.parametrize("m", [1, 3, 16, 21, 32])
def test_prepared_routing_replaces_the_experts_prep_launch(shape, m: int) -> None:
    experts, hidden = shape
    tokens, weight, bias = _router(seed=m, exact=False, shape=shape)
    x = tokens(m)
    w = _a4w4_experts(experts, hidden)
    counters = _counters()
    prepared = mxfp4_gemm.prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
        m, hidden, INTER, TOP_K, experts, x.device
    )

    weights, ids = _launch(x, weight, bias, counters, prepared)
    # The same routes as without the routing buffers.
    plain_weights, plain_ids = _launch(x, weight, bias, counters)
    assert torch.equal(ids, plain_ids) and torch.equal(weights, plain_weights)
    assert not counters.any()

    def run_experts(routing):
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
    torch.testing.assert_close(run_experts(prepared), run_experts(None), atol=0, rtol=0)


@pytest.mark.parametrize("shape", [GLM, FLASH])
def test_prepared_routing_token_counts_do_not_recompile(shape) -> None:
    experts, hidden = shape
    tokens, weight, bias = _router(seed=4, exact=True, shape=shape)
    counters = _counters()

    def launch(m: int) -> None:
        prepared = mxfp4_gemm.prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
            m, hidden, INTER, TOP_K, experts, torch.device("cuda")
        )
        _launch(tokens(m), weight, bias, counters, prepared)

    launch(1)
    launch(32)
    with assert_no_triton_compile(
        router_sigmoid_topk.gluon_router_sigmoid_bias_topk_gfx950
    ):
        for m in range(2, 32):
            launch(m)
    torch.cuda.synchronize()
