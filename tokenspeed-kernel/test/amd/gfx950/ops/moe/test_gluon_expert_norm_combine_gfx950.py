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

"""GFX950 Gluon per-expert output norm and weighted sum (``expert_norm_combine``)."""

import pytest
import torch
from torch.nn import functional as F
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import expert_norm_combine  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.relu2 import (  # noqa: E402
    triton_expert_norm_combine,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import dense_format_signature  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.expert_norm_combine import (  # noqa: E402
    gluon_expert_norm_combine_gfx950,
    launch_gluon_expert_norm_combine_gfx950,
)

EPS = 1e-12
# Decode rows of 1 to 64 requests of a DSpark-6 verify (seven tokens each).
TOKENS = [0, 1, 7, 14, 28, 56, 112, 224, 448]
# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN = 256, 32, 8, 8192


def _inputs(
    tokens,
    hidden,
    local_experts,
    global_experts,
    top_k,
    start,
    routes_dtype,
    weights_dtype,
    ids_dtype,
    seed,
    routing="uniform",
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, global_experts, generator=gen, device="cuda")
    if routing == "clustered":
        # Most routes land on a few of this rank's experts.
        scores[:, start : start + min(4, local_experts)] += 1.0
    elif routing == "remote":
        # No route reaches this rank.
        scores[:, start : start + local_experts] = -1.0
    ids = scores.topk(top_k, dim=1).indices.to(ids_dtype).contiguous()
    routes = (torch.randn(tokens * top_k, hidden, generator=gen, device="cuda") * 3).to(
        routes_dtype
    )
    weights = torch.rand(tokens, top_k, generator=gen, device="cuda").to(weights_dtype)
    scale = torch.randn(local_experts, hidden, generator=gen, device="cuda")
    return routes, ids, weights, scale


def _check(routes, ids, weights, scale, start):
    expected = triton_expert_norm_combine(routes, ids, weights, scale, start, EPS)
    actual = expert_norm_combine(routes, ids, weights, scale, start, EPS)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    # Same reduction tree and rounding points as the Triton kernel.
    assert torch.equal(actual, expected)
    if ids.numel():
        tokens, top_k = ids.shape
        local_experts, hidden = scale.shape
        expert = ids.long() - start
        local = (expert >= 0) & (expert < local_experts)
        rows = routes.view(tokens, top_k, hidden).bfloat16().float()
        gains = scale[expert.clamp(0, local_experts - 1)]
        normalized = (F.rms_norm(rows, (hidden,), eps=EPS) * gains).bfloat16().float()
        weighted = normalized * weights.float().unsqueeze(-1) * local.unsqueeze(-1)
        reference = weighted.sum(1)
        torch.testing.assert_close(
            actual,
            reference,
            atol=5e-3 * max(reference.abs().max().item(), 1.0),
            rtol=8e-3,
        )


@pytest.mark.parametrize("routes_dtype", [torch.bfloat16, torch.float32])
def test_selects_gluon_combine(routes_dtype):
    kernel = select_kernel(
        "moe",
        "expert_norm_combine",
        dense_format_signature(("x",), (routes_dtype,)),
    )
    assert kernel.name == "gluon_expert_norm_combine_gfx950"


@pytest.mark.parametrize("routing", ["uniform", "clustered"])
@pytest.mark.parametrize("routes_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", TOKENS)
def test_ergo_rank_matches_triton_bitwise(tokens, routes_dtype, routing):
    for seed, (start, weights_dtype, ids_dtype) in enumerate(
        (
            (96, torch.bfloat16, torch.int64),
            (0, torch.float32, torch.int32),
            (224, torch.bfloat16, torch.int32),
        )
    ):
        _check(
            *_inputs(
                tokens,
                HIDDEN,
                LOCAL_EXPERTS,
                GLOBAL_EXPERTS,
                TOP_K,
                start,
                routes_dtype,
                weights_dtype,
                ids_dtype,
                seed,
                routing,
            ),
            start,
        )


@pytest.mark.parametrize("routes_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("hidden", [96, 1000, 97])
def test_small_shapes_match_triton_bitwise(hidden, routes_dtype):
    for tokens in (1, 5, 19):
        _check(
            *_inputs(
                tokens,
                hidden,
                3,
                7,
                3,
                2,
                routes_dtype,
                torch.bfloat16,
                torch.int64,
                tokens,
            ),
            2,
        )


@pytest.mark.parametrize("routes_dtype", [torch.bfloat16, torch.float32])
def test_rank_without_local_routes_is_zero(routes_dtype):
    routes, ids, weights, scale = _inputs(
        56,
        HIDDEN,
        LOCAL_EXPERTS,
        GLOBAL_EXPERTS,
        TOP_K,
        64,
        routes_dtype,
        torch.bfloat16,
        torch.int32,
        3,
        "remote",
    )
    actual = launch_gluon_expert_norm_combine_gfx950(
        routes, ids, weights, scale, 64, EPS
    )
    assert torch.equal(actual, torch.zeros_like(actual))


def test_routes_past_2gib_match_triton_bitwise():
    # 16385 tokens of top-8 BF16 routes span 2 GiB + 128 KiB; only the last
    # token reaches local experts, so every route row read lies past 2 GiB.
    tokens = (1 << 31) // (TOP_K * HIDDEN * 2) + 1
    if torch.cuda.mem_get_info()[0] < 4 << 30:
        pytest.skip("Routes past 2 GiB need 4 GiB of free memory")
    routes, ids, weights, scale = _inputs(
        1,
        HIDDEN,
        LOCAL_EXPERTS,
        GLOBAL_EXPERTS,
        TOP_K,
        96,
        torch.bfloat16,
        torch.bfloat16,
        torch.int32,
        4,
        "clustered",
    )
    all_routes = torch.zeros(
        tokens * TOP_K, HIDDEN, device="cuda", dtype=torch.bfloat16
    )
    all_routes[-TOP_K:] = routes
    # Expert 0 is outside this rank's experts 96 to 127.
    all_ids = torch.zeros(tokens, TOP_K, device="cuda", dtype=torch.int32)
    all_ids[-1] = ids[0]
    all_weights = torch.zeros(tokens, TOP_K, device="cuda", dtype=torch.bfloat16)
    all_weights[-1] = weights[0]
    actual = launch_gluon_expert_norm_combine_gfx950(
        all_routes, all_ids, all_weights, scale, 96, EPS
    )
    expected = triton_expert_norm_combine(routes, ids, weights, scale, 96, EPS)
    assert torch.equal(actual[-1:], expected)
    assert not actual[:-1].any()


def test_no_recompile_across_token_counts():
    def run(tokens, routes_dtype):
        routes, ids, weights, scale = _inputs(
            tokens,
            HIDDEN,
            LOCAL_EXPERTS,
            GLOBAL_EXPERTS,
            TOP_K,
            96,
            routes_dtype,
            torch.bfloat16,
            torch.int64,
            tokens,
        )
        launch_gluon_expert_norm_combine_gfx950(routes, ids, weights, scale, 96, EPS)

    for routes_dtype in (torch.bfloat16, torch.float32):
        run(5, routes_dtype)
    with assert_no_triton_compile(gluon_expert_norm_combine_gfx950):
        for tokens in TOKENS:
            for routes_dtype in (torch.bfloat16, torch.float32):
                run(tokens, routes_dtype)
