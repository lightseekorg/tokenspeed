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

from tokenspeed_kernel.ops.moe import latent_moe_input_projections  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16.latent_input_decode import (  # noqa: E402
    gluon_latent_input_decode_gfx1250,
    gluon_latent_input_decode_nosplit_gfx1250,
    launch_gluon_latent_input_decode_gfx1250,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16.latent_input_largem import (  # noqa: E402
    _cluster_tail,
    launch_gluon_latent_input_largem_gfx1250,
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
# its row-tile change; 64 and 65 straddle the change to 64-column tiles, 128
# and 129 the change to 128-column tiles, 320 and 321 the change to 128-row
# tiles, 288 and 511 leave partial row tiles, and 640 is the last batch below
# the large-M kernel's 641.
@pytest.mark.parametrize(
    "tokens", [1, 7, 16, 17, 32, 33, 64, 65, 128, 129, 288, 320, 321, 511, 640]
)
def test_decode_matches_reference(tokens: int) -> None:
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = _project(hidden, views, "gluon_latent_input_decode_gfx1250")
    assert got[0].dtype == torch.float32
    for output, reference in zip(got, _reference(hidden, views), strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


# Past 16 tokens the whole-reduction tiles stream the weight past the cache
# (".cs") and write the bits of cached weight loads.
@pytest.mark.parametrize("tokens", [17, 48, 65, 288, 321])
def test_decode_streamed_weight_matches_cached(
    monkeypatch: pytest.MonkeyPatch, tokens: int
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16 import latent_input_decode

    assert latent_input_decode._STREAMED_WEIGHT_MIN_TOKENS == 17
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    streamed = _project(hidden, views, "gluon_latent_input_decode_gfx1250")
    monkeypatch.setattr(latent_input_decode, "_STREAMED_WEIGHT_MIN_TOKENS", 1 << 30)
    cached = _project(hidden, views, "gluon_latent_input_decode_gfx1250")
    for got, expected in zip(streamed, cached, strict=True):
        assert torch.equal(got, expected)


# 33-64 tokens order their column tiles by XCD and 65-128 stream 256-deep K
# tiles; the accumulators take the K chunks in order, so the outputs keep the
# bits of the tiles they replaced.
@pytest.mark.parametrize(
    ("tokens", "replaced"),
    [
        (33, (64, 16, 256, 6, ((1, 0), (2, 0)), 1)),
        (64, (64, 16, 256, 6, ((1, 0), (2, 0)), 1)),
        (65, (64, 32, 128, 8, ((0, 1), (1, 0)), 8)),
        (96, (64, 32, 128, 8, ((0, 1), (1, 0)), 8)),
        (128, (64, 32, 128, 8, ((0, 1), (1, 0)), 8)),
    ],
)
def test_decode_retuned_tiles_keep_the_bits(tokens, replaced) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16 import latent_input_decode

    packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = _project(hidden, views, "gluon_latent_input_decode_gfx1250")
    before = latent_input_decode._launch_decode(
        hidden,
        packed,
        GATE_CLAMP,
        UP_CLAMP,
        latent_input_decode._NoSplitConfig(*replaced),
    )
    for output, expected in zip(got, before, strict=True):
        assert torch.equal(output, expected)


def test_decode_batch_sizes_share_binaries() -> None:
    """Only the row-tile bucket specializes the decode kernels. Warm each
    bucket and integer class once; every other batch size reuses them."""
    _packed, views = _weights()
    hidden = torch.randn(512, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def run(tokens):
        return _project(hidden[:tokens], views, "gluon_latent_input_decode_gfx1250")

    for tokens in (1, 2, 16, 17, 32, 33, 48, 65, 129, 321):
        run(tokens)
    with assert_no_triton_compile(
        gluon_latent_input_decode_gfx1250, gluon_latent_input_decode_nosplit_gfx1250
    ):
        for tokens in (3, 4, 8, 15, 20, 31, 40, 63, 64, 72, 96, 288, 400, 512):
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
# 1280 and 1281 straddle one wave of 128-row tiles (1281 adds a decode row); 2561,
# 3072, 3360 and 5632 leave 1, 512, 800 and 256 rows past whole rounds of
# cluster tiles, which the decode kernels or 128-row tiles take; 641-1280
# rows are one wave of 128-row tiles.
@pytest.mark.parametrize(
    "tokens", [641, 768, 848, 896, 897, 1280, 1281, 2000, 2561, 3072, 3360, 5632, 8192]
)
def test_prefill_matches_reference(tokens: int) -> None:
    _packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = _project(hidden, views, "gluon_latent_input_largem_gfx1250")
    assert got[0].dtype == torch.float32
    for output, reference in zip(got, _reference(hidden, views), strict=True):
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("tokens", "tail"),
    [
        (1281, 0),
        (2560, 0),
        (2561, 1),
        (3072, 512),
        (3200, 640),
        (3201, 641),
        (3840, 1280),
        (3841, 0),
        (5376, 0),
        (5632, 256),
        (8192, 0),
        (8480, 288),
    ],
)
def test_prefill_tail_past_whole_rounds_of_cluster_tiles(tokens, tail) -> None:
    """2560, 5376 and 8192 rows are the most whole 256-row tiles (24 CTAs
    each) that one, two and three rounds over the 256 CUs hold. The rows
    past them run apart while one wave of 128-row tiles holds them; more
    take another round."""
    assert _cluster_tail(tokens) == tail


@pytest.mark.parametrize(
    ("tokens", "tail_launcher"),
    [
        (3072, launch_gluon_latent_input_decode_gfx1250),
        (3360, "tiles128"),
        (3200, launch_gluon_latent_input_decode_gfx1250),
    ],
)
def test_prefill_tail_rows_match_a_launch_of_their_own(tokens, tail_launcher):
    """Up to 640 tail rows come from the decode kernels, more from the
    128-row tiles a launch of only those rows runs (3360 leaves 800)."""
    packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def launch(fn, rows):
        return fn(rows, *views, packed, beta=GATE_CLAMP, linear_beta=UP_CLAMP)

    def tiles128(rows, *weights, beta, linear_beta):
        from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16 import (
            latent_input_largem as largem,
        )

        outputs = (
            torch.empty((rows.shape[0], 896), dtype=torch.float32, device="cuda"),
            torch.empty((rows.shape[0], 3584), dtype=torch.bfloat16, device="cuda"),
            torch.empty((rows.shape[0], 768), dtype=torch.bfloat16, device="cuda"),
        )
        largem._launch_largem(
            rows, weights[-1], beta, linear_beta, outputs,
            cluster=(1, 1), tile_m=largem._SMALL_TILE_M, group_m=largem._SMALL_GROUP_M,
        )
        return outputs

    if tail_launcher == "tiles128":
        tail_launcher = tiles128
    got = launch(launch_gluon_latent_input_largem_gfx1250, hidden)
    lead = launch(launch_gluon_latent_input_largem_gfx1250, hidden[:2560])
    tail = launch(tail_launcher, hidden[2560:])
    for output, head, rest in zip(got, lead, tail, strict=True):
        torch.testing.assert_close(output[:2560], head, atol=0.0, rtol=0.0)
        torch.testing.assert_close(output[2560:], rest, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (1, "gluon_latent_input_decode_gfx1250"),
        (64, "gluon_latent_input_decode_gfx1250"),
        (96, "gluon_latent_input_decode_gfx1250"),
        (640, "gluon_latent_input_decode_gfx1250"),
        (641, "gluon_latent_input_largem_gfx1250"),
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


@pytest.mark.parametrize("tokens", [1281, 1408, 1536])
def test_prefill_rows_just_past_one_wave_split_off_a_decode_launch(tokens: int) -> None:
    """1281-1536 rows: the first 1280 are one wave of 128-row tiles and the
    rest a decode launch of their own, bit for bit."""
    from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16 import (
        latent_input_largem as largem,
    )

    packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def launch(fn, rows):
        return fn(rows, *views, packed, beta=GATE_CLAMP, linear_beta=UP_CLAMP)

    assert largem._SMALL_WAVE_ROWS == 1280
    got = launch(launch_gluon_latent_input_largem_gfx1250, hidden)
    head = launch(launch_gluon_latent_input_largem_gfx1250, hidden[:1280])
    rest = launch(launch_gluon_latent_input_decode_gfx1250, hidden[1280:])
    for output, a, b in zip(got, head, rest, strict=True):
        torch.testing.assert_close(output[:1280], a, atol=0.0, rtol=0.0)
        torch.testing.assert_close(output[1280:], b, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("tokens", [641, 704, 896, 1024, 1280])
def test_prefill_short_batches_keep_their_bits_on_a_deeper_ring(tokens: int) -> None:
    """641-1280 rows are one wave of 128-row tiles on a three-slot K ring;
    the ring only changes when a K tile's copy is issued, so every output
    has the bits of the same tiles on two slots."""
    from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16 import (
        latent_input_largem as largem,
    )

    packed, views = _weights()
    hidden = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    got = launch_gluon_latent_input_largem_gfx1250(
        hidden, *views, packed, beta=GATE_CLAMP, linear_beta=UP_CLAMP
    )
    want = (
        torch.empty((tokens, 896), dtype=torch.float32, device="cuda"),
        torch.empty((tokens, 3584), dtype=torch.bfloat16, device="cuda"),
        torch.empty((tokens, 768), dtype=torch.bfloat16, device="cuda"),
    )
    largem._launch_largem(
        hidden, packed, GATE_CLAMP, UP_CLAMP, want,
        cluster=(1, 1), tile_m=largem._SMALL_TILE_M, group_m=largem._SMALL_GROUP_M,
        ring=2,
    )
    assert largem._SMALL_RING == 3
    for output, reference in zip(got, want, strict=True):
        torch.testing.assert_close(output, reference, atol=0.0, rtol=0.0)
