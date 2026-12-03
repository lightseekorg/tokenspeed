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
from utils import assert_no_triton_compile, is_cdna5

pytest.importorskip(
    "tokenspeed_kernel_amd.ops.gfx1250.moe.fp16",
    reason="tokenspeed-kernel-amd is required for Gluon latent input tests",
)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    latent_moe_input_projections,
    try_latent_moe_input_routes,
)
from tokenspeed_kernel.ops.moe._triton.kimi3_sigmoid_topk import (  # noqa: E402
    kimi3_sigmoid_bias_topk,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16.latent_input_decode import (  # noqa: E402
    LATENT_INPUT_ROUTES_MAX_TOKENS,
    _pieces_cache,
    gluon_latent_input_decode_gfx1250,
    gluon_latent_input_decode_nosplit_gfx1250,
    launch_gluon_latent_input_decode_gfx1250,
    launch_gluon_latent_input_routes_decode_gfx1250,
)

HIDDEN = 7168
WIDTHS = (896, 3584, 1536)
GATE_CLAMP = 4.0
UP_CLAMP = 25.0

pytestmark = pytest.mark.skipif(
    not is_cdna5(), reason="requires the gfx1250 latent-input kernels"
)


def _weights():
    packed = torch.randn(sum(WIDTHS), HIDDEN, dtype=torch.bfloat16, device="cuda")
    return packed, list(packed.split(WIDTHS))


def _reference(hidden, views):
    return torch_latent_input(
        hidden_states=hidden,
        router_weight=views[0],
        routed_weight=views[1],
        shared_gate_up_weight=views[2],
        gate_clamp=GATE_CLAMP,
        up_clamp=UP_CLAMP,
    )


def _project(hidden, views, override):
    return latent_moe_input_projections(
        hidden,
        *views,
        gate_clamp=GATE_CLAMP,
        up_clamp=UP_CLAMP,
        override=override,
    )


# 7 leaves a partial row tile in the small-batch kernel; 16 and 17 straddle
# the change to the whole-reduction kernel; 33 leaves a partial row tile past
# its row-tile change; 64 and 65 straddle the change to 64-column tiles, and
# 288 and 511 leave partial row tiles below the large-M kernel's 512.
@pytest.mark.parametrize("tokens", [1, 7, 16, 17, 32, 33, 64, 65, 288, 511])
def test_decode_matches_reference(tokens: int) -> None:
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = _project(hidden, views, "gluon_latent_input_decode_gfx1250")
    assert got[0].dtype == torch.float32
    for output, reference in zip(got, _reference(hidden, views), strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


def test_decode_batch_sizes_share_binaries() -> None:
    """Only the row-tile bucket specializes the decode kernels. Warm each
    bucket and integer class once; every other batch size reuses them."""
    _packed, views = _weights()
    hidden = torch.randn(288, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def run(tokens):
        return _project(hidden[:tokens], views, "gluon_latent_input_decode_gfx1250")

    for tokens in (1, 2, 16, 17, 32, 33, 48, 65):
        run(tokens)
    with assert_no_triton_compile(
        gluon_latent_input_decode_gfx1250, gluon_latent_input_decode_nosplit_gfx1250
    ):
        for tokens in (3, 4, 8, 15, 20, 31, 40, 63, 64, 72, 96, 288):
            run(tokens)


def test_decode_replays_in_a_graph() -> None:
    """Replays reuse the arrival counters, so each launch must leave them
    rearmed; repeated replays agreeing bit for bit with eager runs shows that
    every tile was reduced exactly once."""
    _packed, views = _weights()
    hidden = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def run():
        return _project(hidden, views, "gluon_latent_input_decode_gfx1250")

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        hidden.copy_(torch.randn_like(hidden))
        graph.replay()
        for output, reference in zip(captured, run(), strict=True):
            torch.testing.assert_close(output, reference, atol=0.0, rtol=0.0)


# 848 and 2000 leave a partial 128- and 256-row tile, so they exercise the
# clamped load descriptor and the clipped store that whole tiles never reach;
# 1280 and 1281 straddle the change from 128-row to 256-row tiles.
@pytest.mark.parametrize("tokens", [848, 1280, 1281, 2000, 8192])
def test_prefill_matches_reference(tokens: int) -> None:
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = _project(hidden, views, "gluon_latent_input_largem_gfx1250")
    assert got[0].dtype == torch.float32
    for output, reference in zip(got, _reference(hidden, views), strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (1, "gluon_latent_input_decode_gfx1250"),
        (64, "gluon_latent_input_decode_gfx1250"),
        (96, "gluon_latent_input_decode_gfx1250"),
        (511, "gluon_latent_input_decode_gfx1250"),
        (512, "gluon_latent_input_largem_gfx1250"),
        (8192, "gluon_latent_input_largem_gfx1250"),
    ],
)
def test_dispatch_selects_by_token_count(tokens: int, expected: str) -> None:
    """Two kernels over one shape do not agree bit for bit, so an exact match
    with the override is what shows dispatch chose this one."""
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    automatic = latent_moe_input_projections(
        hidden, *views, gate_clamp=GATE_CLAMP, up_clamp=UP_CLAMP
    )
    for chosen, forced in zip(
        automatic, _project(hidden, views, expected), strict=True
    ):
        torch.testing.assert_close(chosen, forced, atol=0.0, rtol=0.0)


def test_launcher_rejects_a_packed_weight_that_is_not_the_views() -> None:
    """A partly aliasing set is the dangerous case: the router can match while
    the routed and shared weights belong to another allocation entirely."""
    packed, _views = _weights()
    _other, other_views = _weights()
    # The router is the packed weight's own first view; the rest are foreign.
    views = [packed[: WIDTHS[0]], other_views[1], other_views[2]]
    hidden = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="consecutive view"):
        launch_gluon_latent_input_decode_gfx1250(
            hidden, *views, packed, beta=GATE_CLAMP, linear_beta=UP_CLAMP
        )


ROUTED_SCALING_FACTOR = 2.5


def _routing_weights(ties: bool = False):
    # Unit-variance logits keep the route weights spread rather than
    # saturated, so normalization sums distinct values.
    packed = (torch.randn(sum(WIDTHS), HIDDEN, device="cuda") / HIDDEN**0.5).bfloat16()
    bias = torch.randn(WIDTHS[0], device="cuda") / 100
    if ties:
        # Twin router rows and biases score equal: the lower id must win.
        half = WIDTHS[0] // 2
        packed[half : WIDTHS[0]] = packed[:half]
        bias[half:] = bias[:half]
    return packed, list(packed.split(WIDTHS)), bias


def _route(hidden, packed, views, bias, renormalize=True):
    return launch_gluon_latent_input_routes_decode_gfx1250(
        hidden,
        *views,
        packed,
        bias,
        beta=GATE_CLAMP,
        linear_beta=UP_CLAMP,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        renormalize=renormalize,
    )


# 7 leaves a partial row tile; 16 is the widest batch the launch routes.
@pytest.mark.parametrize("tokens", [1, 7, 8, 16])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("ties", [False, True])
def test_routed_decode_matches_separate_routing(
    tokens: int, renormalize: bool, ties: bool
) -> None:
    """The projections are the unrouted launch's, the logits to within the
    last bits of summing the reduction pieces, and the routes are the
    separate top-k's over the returned logits, bit for bit."""
    packed, views, bias = _routing_weights(ties)
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    logits, routed, shared, weights, ids = _route(
        hidden, packed, views, bias, renormalize
    )
    unrouted = launch_gluon_latent_input_decode_gfx1250(
        hidden, *views, packed, beta=GATE_CLAMP, linear_beta=UP_CLAMP
    )
    torch.testing.assert_close(logits, unrouted[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(routed, unrouted[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(shared, unrouted[2], atol=0.0, rtol=0.0)
    expected = kimi3_sigmoid_bias_topk(
        logits,
        bias,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        normalize_topk_weights=renormalize,
    )
    torch.testing.assert_close(weights, expected[0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(ids, expected[1], atol=0.0, rtol=0.0)
    if ties:
        # Twins take adjacent slots, the lower id first.
        torch.testing.assert_close(
            ids[:, 1::2], ids[:, 0::2] + WIDTHS[0] // 2, atol=0, rtol=0
        )


def test_routed_decode_replays_in_a_graph() -> None:
    """Replays reuse the shared counters and the router pieces, so each
    launch must leave them rearmed: a stale piece would route before its
    slice landed, and a stale count would sum shared partials early or wait
    forever."""
    packed, views, bias = _routing_weights()
    hidden = torch.randn(8, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def run():
        return _route(hidden, packed, views, bias)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        hidden.copy_(torch.randn_like(hidden))
        graph.replay()
        for output, reference in zip(captured, run(), strict=True):
            torch.testing.assert_close(output, reference, atol=0.0, rtol=0.0)
    for pieces in _pieces_cache.values():
        assert (pieces == -1).all()


def test_routed_launcher_rejects_wide_batches_and_bad_biases() -> None:
    packed, views, bias = _routing_weights()
    wide = torch.randn(
        LATENT_INPUT_ROUTES_MAX_TOKENS + 1, HIDDEN, dtype=torch.bfloat16, device="cuda"
    )
    with pytest.raises(ValueError, match="at most"):
        _route(wide, packed, views, bias)
    with pytest.raises(ValueError, match="bias"):
        _route(wide[:1], packed, views, bias.bfloat16())


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_registry_routes_decode_batches(weights_dtype: torch.dtype) -> None:
    """The registry picks the fused launch for Kimi K3 decode batches, and
    returns None for wider ones, which the caller projects and routes
    separately."""
    packed, views, bias = _routing_weights()

    def route(hidden):
        return try_latent_moe_input_routes(
            hidden,
            *views,
            bias,
            gate_clamp=GATE_CLAMP,
            up_clamp=UP_CLAMP,
            top_k=16,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            renormalize=True,
            weights_dtype=weights_dtype,
        )

    hidden = torch.randn(8, HIDDEN, dtype=torch.bfloat16, device="cuda")
    fused = route(hidden)
    assert fused is not None
    expected = list(_route(hidden, packed, views, bias))
    expected[3] = expected[3].to(weights_dtype)
    for output, reference in zip(fused, expected, strict=True):
        torch.testing.assert_close(output, reference, atol=0.0, rtol=0.0)
    wide = torch.randn(
        LATENT_INPUT_ROUTES_MAX_TOKENS + 1, HIDDEN, dtype=torch.bfloat16, device="cuda"
    )
    assert route(wide) is None


def _expected(hidden, packed, router_n, latent_n, shared_n, beta, linear_beta):
    router, routed, shared = packed.split((router_n, latent_n, 2 * shared_n))
    return torch_latent_input(
        hidden_states=hidden,
        router_weight=router,
        routed_weight=routed,
        shared_gate_up_weight=shared,
        gate_clamp=beta,
        up_clamp=linear_beta,
    )


# The launcher pins the K3 shape, so these bypass it and set the dimensions
# themselves. That is what lets the sim cases exist: the same pipelines,
# region routing and SiTU over about a five-hundredth of the data, which is
# what the MI450 simulator affords.
_PIPELINE_SHAPES = [
    pytest.param(WIDTHS[0], WIDTHS[1], WIDTHS[2] // 2, HIDDEN, id="k3"),
    pytest.param(64, 128, 64, 512, id="sim"),
]


@pytest.mark.parametrize(("router_n", "latent_n", "shared_n", "k"), _PIPELINE_SHAPES)
def test_decode_small_batch_pipeline(
    router_n: int, latent_n: int, shared_n: int, k: int
) -> None:
    tokens, block_m, block_n, shared_split = 4, 16, 16, 2
    beta, linear_beta = 4.0, 25.0
    total_n = router_n + latent_n + 2 * shared_n
    blocks = shared_n // block_n

    hidden = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    packed = torch.randn(total_n, k, dtype=torch.bfloat16, device="cuda")
    partials = torch.empty(
        blocks * 2 * shared_split * block_m * block_n,
        dtype=torch.float32,
        device="cuda",
    )
    counters = torch.zeros(blocks, dtype=torch.int32, device="cuda")
    router = torch.empty(tokens, router_n, dtype=torch.float32, device="cuda")
    routed = torch.empty(tokens, latent_n, dtype=torch.bfloat16, device="cuda")
    shared = torch.empty(tokens, shared_n, dtype=torch.bfloat16, device="cuda")

    grid = blocks * 2 * shared_split + (router_n + latent_n) // block_n
    gluon_latent_input_decode_gfx1250[(grid,)](
        hidden,
        packed,
        partials,
        counters,
        router,
        routed,
        shared,
        # Routing is off: no bias, expert id, weight or piece buffer is touched.
        router,
        router,
        router,
        router,
        beta,
        linear_beta,
        hidden.stride(0),
        packed.stride(0),
        tokens,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        NUM_BUFFERS=2,
        SHARED_SPLIT=shared_split,
        ROUTER_N=router_n,
        LATENT_N=latent_n,
        SHARED_N=shared_n,
        HAS_LINEAR_BETA=True,
        K=k,
        ROUTE=False,
        ROUTED_SCALING_FACTOR=1.0,
        NORMALIZE=False,
        TOP_K=16,
        ROUTER_SPLIT=2,
        num_warps=1,
        num_stages=1,
        waves_per_eu=0,
        **extern_compile_options(),
    )

    expected = _expected(
        hidden, packed, router_n, latent_n, shared_n, beta, linear_beta
    )
    for output, reference in zip((router, routed, shared), expected, strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)
    # The last arrival of every shared block rearms its counter.
    assert not counters.any()


@pytest.mark.parametrize(("router_n", "latent_n", "shared_n", "k"), _PIPELINE_SHAPES)
def test_decode_nosplit_pipeline(
    router_n: int, latent_n: int, shared_n: int, k: int
) -> None:
    tokens, block_m, half_n = 20, 32, 16
    beta, linear_beta = 4.0, 25.0
    total_n = router_n + latent_n + 2 * shared_n

    hidden = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    packed = torch.randn(total_n, k, dtype=torch.bfloat16, device="cuda")
    router = torch.empty(tokens, router_n, dtype=torch.float32, device="cuda")
    routed = torch.empty(tokens, latent_n, dtype=torch.bfloat16, device="cuda")
    shared = torch.empty(tokens, shared_n, dtype=torch.bfloat16, device="cuda")

    tiles = (router_n + latent_n) // (2 * half_n) + shared_n // half_n
    gluon_latent_input_decode_nosplit_gfx1250[(tiles, triton.cdiv(tokens, block_m))](
        hidden,
        packed,
        router,
        routed,
        shared,
        beta,
        linear_beta,
        hidden.stride(0),
        packed.stride(0),
        tokens,
        BLOCK_M=block_m,
        HALF_N=half_n,
        BLOCK_K=128,
        NUM_BUFFERS=2,
        WARP_BASES=((1, 0),),
        ROUTER_N=router_n,
        LATENT_N=latent_n,
        SHARED_N=shared_n,
        HAS_LINEAR_BETA=True,
        K=k,
        num_warps=2,
        num_stages=1,
        waves_per_eu=0,
    )

    expected = _expected(
        hidden, packed, router_n, latent_n, shared_n, beta, linear_beta
    )
    for output, reference in zip((router, routed, shared), expected, strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)
