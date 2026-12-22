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

"""gfx950 slot-sum MoE finalize: bitwise the portable Triton finalize."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.activation.triton import (
    moe_finalize_add_shared as triton_moe_finalize_add_shared,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MoE finalize tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe import moe_finalize_add_shared  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe import finalize  # noqa: E402


def _routes(tokens: int, top_k: int, width: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    routes = torch.randn(tokens * top_k, width, device="cuda", generator=g)
    weights = torch.rand(tokens, top_k, device="cuda", generator=g)
    return routes.bfloat16(), weights


# GLM-5.3 (6144, top-8), a width with a partial last column chunk (7168 =
# 3.5 chunks of 2048) and a narrow one; one token and many: a program serves
# one token, so the count only sizes the grid.
@pytest.mark.parametrize("hidden", [6144, 7168, 1024])
@pytest.mark.parametrize("tokens", [1, 1000])
@pytest.mark.parametrize("top_k", [8, 6])
@pytest.mark.parametrize("with_shared", [False, True])
def test_matches_portable_finalize(
    hidden: int, tokens: int, top_k: int, with_shared: bool
) -> None:
    routes, weights = _routes(tokens, top_k, hidden, seed=tokens + hidden)
    shared = (
        torch.randn(tokens, hidden, device="cuda").bfloat16() if with_shared else None
    )
    expected = triton_moe_finalize_add_shared(routes, None, weights, shared, hidden)
    actual = finalize.launch_gluon_moe_finalize_add_shared_gfx950(
        routes, weights, shared, hidden
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_reads_the_first_hidden_columns_of_wider_route_rows() -> None:
    routes, weights = _routes(5, 8, 6144 + 64, seed=1)
    shared = torch.randn(5, 6144, device="cuda").bfloat16()
    expected = triton_moe_finalize_add_shared(routes, None, weights, shared, 6144)
    actual = finalize.launch_gluon_moe_finalize_add_shared_gfx950(
        routes, weights, shared, 6144
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_no_tokens_returns_an_empty_output() -> None:
    routes = torch.empty(0, 6144, device="cuda", dtype=torch.bfloat16)
    weights = torch.empty(0, 8, device="cuda")
    out = finalize.launch_gluon_moe_finalize_add_shared_gfx950(
        routes, weights, None, 6144
    )
    assert out.shape == (0, 6144)


def test_family_op_finalizes_both_route_orders_alike() -> None:
    """The family op (the gfx950 kernel for token-order routes, the portable
    one for a row map) gives the portable finalize's bits either way."""
    routes, weights = _routes(33, 8, 6144, seed=2)
    shared = torch.randn(33, 6144, device="cuda").bfloat16()
    identity = torch.arange(33 * 8, device="cuda", dtype=torch.int32)
    expected = triton_moe_finalize_add_shared(routes, None, weights, shared, 6144)
    token_order = moe_finalize_add_shared(routes, None, weights, shared, 6144)
    mapped = moe_finalize_add_shared(routes, identity, weights, shared, 6144)
    torch.testing.assert_close(token_order, expected, atol=0, rtol=0)
    torch.testing.assert_close(mapped, expected, atol=0, rtol=0)


def test_token_counts_do_not_recompile() -> None:
    kernel = finalize.gluon_moe_finalize_add_shared_gfx950
    for tokens in (1, 16):
        routes, weights = _routes(tokens, 8, 6144, seed=tokens)
        finalize.launch_gluon_moe_finalize_add_shared_gfx950(
            routes, weights, None, 6144
        )
    with assert_no_triton_compile(kernel):
        for tokens in (2, 7, 17, 64, 255, 1000, 4097):
            routes, weights = _routes(tokens, 8, 6144, seed=tokens)
            finalize.launch_gluon_moe_finalize_add_shared_gfx950(
                routes, weights, None, 6144
            )
    torch.cuda.synchronize()


def test_route_offsets_past_int32() -> None:
    """Route rows past 2 GiB: each program's base advances in 64 bits. Only
    the last tokens' routes are compared (the rest stay uninitialized)."""
    hidden, top_k = 6144, 8
    tokens = (1 << 31) // (top_k * hidden * 2) + 3
    routes = torch.empty(tokens * top_k, hidden, device="cuda", dtype=torch.bfloat16)
    tail = 3
    g = torch.Generator(device="cuda").manual_seed(5)
    routes[-tail * top_k :] = torch.randn(
        tail * top_k, hidden, device="cuda", generator=g
    ).bfloat16()
    weights = torch.rand(tokens, top_k, device="cuda", generator=g)
    actual = finalize.launch_gluon_moe_finalize_add_shared_gfx950(
        routes, weights, None, hidden
    )
    expected = triton_moe_finalize_add_shared(
        routes[-tail * top_k :], None, weights[-tail:].contiguous(), None, hidden
    )
    torch.testing.assert_close(actual[-tail:], expected, atol=0, rtol=0)


def test_rejects_unsupported_shapes() -> None:
    assert finalize.gluon_moe_finalize_add_shared_supported_gfx950(6144, 8)
    assert not finalize.gluon_moe_finalize_add_shared_supported_gfx950(6144, 9)
    assert not finalize.gluon_moe_finalize_add_shared_supported_gfx950(6148, 8)
    assert not finalize.gluon_moe_finalize_add_shared_supported_gfx950(16384, 8)
    routes, weights = _routes(2, 9, 6144, seed=3)
    with pytest.raises(ValueError):
        finalize.launch_gluon_moe_finalize_add_shared_gfx950(
            routes, weights, None, 6144
        )
