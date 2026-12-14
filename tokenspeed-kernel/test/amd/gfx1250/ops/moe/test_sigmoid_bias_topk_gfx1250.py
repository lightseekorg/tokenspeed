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

"""Correctness coverage for gfx1250 biased-sigmoid top-k routing."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 sigmoid-bias top-k tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe._triton.kimi3_sigmoid_topk import (  # noqa: E402
    kimi3_sigmoid_bias_topk,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.kimi3_sigmoid_topk import (  # noqa: E402
    _kimi3_sigmoid_bias_topk_gfx1250_kernel,
    kimi3_sigmoid_bias_topk_gfx1250,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.routing import (  # noqa: E402
    invoke_sigmoid_bias_topk_route_prefill_gluon,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.sigmoid_bias_topk import (  # noqa: E402
    gluon_sigmoid_bias_topk_route_gfx1250,
    launch_gluon_sigmoid_bias_topk_route_gfx1250,
)


def _route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    normalize: bool = True,
    scale: float = 1.0,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_gluon_sigmoid_bias_topk_route_gfx1250(
        router_logits=logits,
        correction_bias=bias,
        topk=topk,
        routed_scaling_factor=scale,
        normalize_topk_weights=normalize,
        weights_dtype=weights_dtype,
    )


def _assert_matches_fp32_reference(
    logits: torch.Tensor,
    bias: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    topk: int,
    normalize: bool,
    scale: float,
) -> None:
    assert ids.dtype == torch.int32
    assert weights.shape == ids.shape == (logits.shape[0], topk)
    selected = ids.long()
    assert torch.all((selected >= 0) & (selected < logits.shape[1]))
    assert torch.all(selected.sort(dim=-1).values.diff(dim=-1) != 0)
    scores = logits.float().sigmoid()
    choice = scores + bias.float()
    # Compare selected scores, not ids: near-ties may order differently.
    torch.testing.assert_close(
        choice.gather(1, selected).sort(dim=-1, descending=True).values,
        torch.topk(choice, topk, dim=-1).values,
        rtol=0,
        atol=1e-6,
    )
    expected_weights = scores.gather(1, selected)
    if normalize:
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(
        weights.float(),
        expected_weights * scale,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "tokens,experts,topk,dtype,normalize,scale",
    [
        (1, 256, 8, torch.bfloat16, True, 2.5),  # GLM-5.3 draft decode
        (4, 256, 8, torch.bfloat16, True, 2.5),  # GLM-5.3 verify decode
        (8192, 256, 8, torch.bfloat16, True, 2.5),  # GLM-5.3 prefill chunk
        (4, 256, 8, torch.bfloat16, False, 1.0),
        (7, 160, 6, torch.bfloat16, True, 2.5),  # non-power-of-two experts and top-k
    ],
)
def test_matches_fp32_reference(
    tokens: int,
    experts: int,
    topk: int,
    dtype: torch.dtype,
    normalize: bool,
    scale: float,
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(tokens * 1000 + experts)
    logits = torch.randn(tokens, experts, device="cuda", generator=gen).to(dtype)
    bias = torch.randn(experts, device="cuda", generator=gen) * 0.05
    weights, ids = _route(logits, bias, topk, normalize=normalize, scale=scale)
    _assert_matches_fp32_reference(logits, bias, weights, ids, topk, normalize, scale)


def test_reduced_precision_weights_and_strided_rows() -> None:
    gen = torch.Generator(device="cuda").manual_seed(5)
    storage = torch.randn(10, 272, device="cuda", generator=gen).bfloat16()
    logits = storage[::2, :256]
    assert not logits.is_contiguous() and logits.stride(1) == 1
    bias = torch.randn(256, device="cuda", generator=gen) * 0.05
    weights, ids = _route(logits, bias, 8, scale=2.5, weights_dtype=torch.bfloat16)
    assert weights.dtype == torch.bfloat16
    reference_weights, reference_ids = _route(logits.contiguous(), bias, 8, scale=2.5)
    torch.testing.assert_close(ids, reference_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights.float(), reference_weights, rtol=2**-7, atol=0)


def test_lowest_id_tie_break_and_nan_scores() -> None:
    logits = torch.zeros(2, 256, device="cuda", dtype=torch.bfloat16)
    logits[1, :4] = float("nan")
    bias = torch.zeros(256, device="cuda")
    weights, ids = _route(logits, bias, 8)
    expected = torch.arange(8, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(ids[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(ids[1], expected + 4, rtol=0, atol=0)
    torch.testing.assert_close(weights, torch.full_like(weights, 1.0 / 8.0))


def test_public_entry_point_selects_and_captures() -> None:
    selected = select_kernel(
        "moe",
        "sigmoid_bias_topk",
        format_signature(router_logits=dense_tensor_format(torch.bfloat16)),
        traits={"tokens": 4, "experts": 256, "topk": 8},
    )
    assert selected.name == "gluon_sigmoid_bias_topk_route_gfx1250"

    gen = torch.Generator(device="cuda").manual_seed(17)
    logits = torch.randn(4, 256, device="cuda", generator=gen).bfloat16()
    bias = torch.randn(256, device="cuda", generator=gen) * 0.05

    def route() -> tuple[torch.Tensor, torch.Tensor]:
        return moe_topk(
            logits,
            8,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=2.5,
            correction_bias=bias,
        )

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = route()
    logits.copy_(torch.randn(4, 256, device="cuda", generator=gen).bfloat16())
    graph.replay()
    torch.cuda.synchronize()
    _assert_matches_fp32_reference(logits, bias, weights, ids, 8, True, 2.5)


def test_kimi3_rows_past_packed_triton_select_gluon_route() -> None:
    def selected(tokens: int) -> str:
        return select_kernel(
            "moe",
            "sigmoid_bias_topk",
            format_signature(router_logits=dense_tensor_format(torch.float32)),
            traits={"tokens": tokens, "experts": 896, "topk": 16},
        ).name

    assert selected(2) == "gluon_kimi3_sigmoid_bias_topk_gfx1250"
    assert selected(512) == "gluon_kimi3_sigmoid_bias_topk_gfx1250"
    assert selected(513) == "gluon_sigmoid_bias_topk_gfx1250"


def _kimi3_rows(rows: int, kind: int, generator: torch.Generator):
    """Router rows that exercise the rank count and its fallback: spread
    scores, score ties (few logits, no bias), saturated and NaN logits, and
    one block of strong experts that crowds the candidate slots."""
    if kind == 0:
        logits = torch.randn(rows, 896, device="cuda", generator=generator) * 3
        bias = torch.randn(896, device="cuda", generator=generator) * 0.1
    elif kind == 1:
        logits = torch.randint(-3, 4, (rows, 896), device="cuda", generator=generator)
        logits = logits.float() * 0.5
        bias = torch.zeros(896, device="cuda")
    elif kind == 2:
        logits = torch.randn(rows, 896, device="cuda", generator=generator) * 30
        bias = torch.randint(-2, 3, (896,), device="cuda", generator=generator)
        bias = bias.float() * 0.25
    elif kind == 3:
        logits = torch.full((rows, 896), 0.25, device="cuda")
        logits[:, ::7] = float("nan")
        logits[:, 5::11] = float("-inf")
        logits[:, 3::13] = float("inf")
        bias = torch.zeros(896, device="cuda")
    else:
        logits = torch.randn(rows, 896, device="cuda", generator=generator)
        logits[:, 64:192] += 6
        bias = torch.randn(896, device="cuda", generator=generator) * 0.01
    return logits.contiguous(), bias


@pytest.mark.parametrize("rows", [1, 2, 8, 13, 288])
@pytest.mark.parametrize("kind", range(5))
@pytest.mark.parametrize(
    "scale,normalize,mapped",
    [(2.5, True, False), (1.0, False, False), (1.0, True, True)],
)
def test_kimi3_gluon_routes_match_the_packed_triton_bitwise(
    rows: int, kind: int, scale: float, normalize: bool, mapped: bool
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1250 + 7 * rows + kind)
    logits, bias = _kimi3_rows(rows, kind, generator)
    mapping = (
        torch.randperm(896, device="cuda", generator=generator).to(torch.int32)
        if mapped
        else None
    )
    kwargs = dict(
        routed_scaling_factor=scale,
        normalize_topk_weights=normalize,
        logical_to_physical_map=mapping,
    )
    expected_weights, expected_ids = kimi3_sigmoid_bias_topk(logits, bias, **kwargs)
    weights, ids = kimi3_sigmoid_bias_topk_gfx1250(logits, bias, **kwargs)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32))


def test_kimi3_gluon_routes_replay_every_row_count_without_recompiling() -> None:
    generator = torch.Generator(device="cuda").manual_seed(3)
    logits = torch.randn(64, 896, device="cuda", generator=generator)
    bias = torch.randn(896, device="cuda", generator=generator) * 0.05
    weights = torch.empty(64, 16, device="cuda", dtype=torch.bfloat16)
    ids = torch.empty(64, 16, device="cuda", dtype=torch.int32)

    def route(rows: int) -> None:
        kimi3_sigmoid_bias_topk_gfx1250(
            logits[:rows],
            bias,
            routed_scaling_factor=2.5,
            normalize_topk_weights=True,
            out=(weights[:rows], ids[:rows]),
        )

    def expected(rows: int):
        return kimi3_sigmoid_bias_topk(
            logits[:rows],
            bias,
            routed_scaling_factor=2.5,
            normalize_topk_weights=True,
            weights_dtype=torch.bfloat16,
        )

    route(1)
    with assert_no_triton_compile(_kimi3_sigmoid_bias_topk_gfx1250_kernel):
        for rows in (1, 2, 7, 8, 33, 64):
            route(rows)
            expected_weights, expected_ids = expected(rows)
            assert torch.equal(ids[:rows], expected_ids)
            assert torch.equal(weights[:rows], expected_weights)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route(8)
    logits.copy_(torch.randn(64, 896, device="cuda", generator=generator))
    graph.replay()
    torch.cuda.synchronize()
    expected_weights, expected_ids = expected(8)
    assert torch.equal(ids[:8], expected_ids)
    assert torch.equal(weights[:8], expected_weights)


# The Gluon prefill route runs one workgroup per token, so a few rows cover it.
@pytest.mark.parametrize("normalize,scale", [(True, 2.5), (False, 1.0)])
def test_kimi3_prefill_route_matches_fp32_reference(
    normalize: bool, scale: float
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(29)
    logits = torch.randn(5, 896, device="cuda", generator=gen)
    bias = torch.randn(896, device="cuda", generator=gen) * 0.05
    weights, ids = moe_topk(
        logits,
        16,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=normalize,
        routed_scaling_factor=scale,
        correction_bias=bias,
        override="gluon_sigmoid_bias_topk_gfx1250",
    )
    _assert_matches_fp32_reference(logits, bias, weights, ids, 16, normalize, scale)


# Rows past the Kimi K3 kernel's own range keep the one-row prefill kernel's
# bits: its ids, order and weights, ties and infinite logits included.
@pytest.mark.parametrize("tokens", [2, 513, 3072])
@pytest.mark.parametrize("normalize,scale", [(True, 2.5), (True, 1.0), (False, 1.0)])
def test_kimi3_prefill_route_keeps_the_one_row_kernels_bits(
    tokens: int, normalize: bool, scale: float
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    logits = torch.randn(tokens, 896, device="cuda", generator=gen) * 2
    bias = torch.randn(896, device="cuda", generator=gen) * 0.1
    tied = (logits * 4).round() / 4
    infinite = logits.clone()
    infinite[:, ::7] = float("inf")
    infinite[:, 3::11] = -float("inf")
    for rows, row_bias in (
        (logits, bias),
        (tied, torch.zeros_like(bias)),
        (infinite, bias),
    ):
        expected_ids, expected_weights = invoke_sigmoid_bias_topk_route_prefill_gluon(
            rows,
            row_bias,
            16,
            routed_scaling_factor=scale,
            normalize_topk_weights=normalize,
        )
        weights, ids = moe_topk(
            rows,
            16,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=normalize,
            routed_scaling_factor=scale,
            correction_bias=row_bias,
            override="gluon_sigmoid_bias_topk_gfx1250",
        )
        assert torch.equal(ids, expected_ids)
        assert torch.equal(
            weights.view(torch.int32), expected_weights.view(torch.int32)
        )


def test_kimi3_prefill_route_ties_choose_lowest_ids() -> None:
    logits = torch.zeros(3, 896, device="cuda")
    bias = torch.zeros(896, device="cuda")
    weights, ids = moe_topk(
        logits,
        16,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=1.0,
        correction_bias=bias,
        override="gluon_sigmoid_bias_topk_gfx1250",
    )
    expected = torch.arange(16, device="cuda", dtype=torch.int32).expand(3, -1)
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)
    torch.testing.assert_close(weights, torch.full_like(weights, 1.0 / 16.0))


def test_token_count_does_not_recompile() -> None:
    bias = torch.randn(256, device="cuda") * 0.05
    logits = torch.randn(1024, 256, device="cuda").bfloat16()
    _route(logits[:1], bias, 8, scale=2.5)
    with assert_no_triton_compile(gluon_sigmoid_bias_topk_route_gfx1250):
        for tokens in (2, 4, 16, 17, 48, 64, 130, 255, 512, 1000):
            _route(logits[:tokens], bias, 8, scale=2.5)


def _shared_down_case(rows: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn((rows, 896), generator=generator, device="cuda") * 3.0
    bias = torch.randn((896,), generator=generator, device="cuda") * 0.05
    hidden = torch.randn(
        (rows, 768), generator=generator, device="cuda", dtype=torch.bfloat16
    )
    weight = (
        torch.randn((7168, 768), generator=generator, device="cuda") * 0.02
    ).to(torch.bfloat16)
    return logits, bias, hidden, weight


@pytest.mark.parametrize(
    "rows", [*range(2, 18), 24, 32, 33, 48, 64, 65, 72, 96, 128, 129, 192, 256, 257, 288]
)
@pytest.mark.parametrize("normalize,scale", [(True, 2.5), (False, 1.0)])
def test_kimi3_route_carrying_the_shared_down_keeps_both_kernels_bits(
    rows: int, normalize: bool, scale: float
) -> None:
    """One launch gives the decode router's routes and the regular shared
    down projection, bit for bit, into a contiguous, a row-strided and a new
    output."""
    from tokenspeed_kernel.ops.gemm import kimi3_shared_down_projection
    from tokenspeed_kernel.ops.moe import (
        kimi3_sigmoid_bias_topk_shared_down,
        kimi3_topk_carries_shared_down,
    )

    logits, bias, hidden, weight = _shared_down_case(rows, 100 + rows)
    want_weights, want_ids = kimi3_sigmoid_bias_topk_gfx1250(
        logits,
        bias,
        routed_scaling_factor=scale,
        normalize_topk_weights=normalize,
    )
    want = kimi3_shared_down_projection(hidden, weight)
    lane = torch.full((rows, 2 * 7168), 7.0, device="cuda", dtype=torch.bfloat16)
    strided = lane[:, :7168]
    want_strided = kimi3_shared_down_projection(
        hidden, weight, out=torch.empty_like(lane)[:, :7168]
    )
    assert torch.equal(want_strided, want)
    for out in (None, torch.empty_like(want), strided):
        assert kimi3_topk_carries_shared_down(logits, hidden, weight, out)
        weights, ids, got = kimi3_sigmoid_bias_topk_shared_down(
            logits,
            bias,
            routed_scaling_factor=scale,
            normalize_topk_weights=normalize,
            shared_down=(hidden, weight, out),
        )
        assert torch.equal(ids, want_ids)
        assert torch.equal(weights, want_weights)
        assert torch.equal(got, want)
        if out is not None:
            assert got.data_ptr() == out.data_ptr()
    # The strided launch left the lane's other half alone.
    assert torch.all(lane[:, 7168:] == 7.0)


def test_kimi3_route_carries_only_the_decode_rows_and_shapes_it_keeps() -> None:
    from tokenspeed_kernel.ops.moe import kimi3_topk_carries_shared_down

    logits, _, hidden, weight = _shared_down_case(8, 3)
    assert kimi3_topk_carries_shared_down(logits, hidden, weight, None)
    for rows in (1, 289):
        more_logits, _, more_hidden, _ = _shared_down_case(rows, 4)
        assert not kimi3_topk_carries_shared_down(more_logits, more_hidden, weight, None)
    assert not kimi3_topk_carries_shared_down(logits, hidden[:4], weight, None)
    assert not kimi3_topk_carries_shared_down(logits, hidden.float(), weight, None)
    assert not kimi3_topk_carries_shared_down(logits, hidden, weight[:, ::2], None)
    overlapping = torch.empty((8, 7168), device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert not kimi3_topk_carries_shared_down(logits, hidden, weight, overlapping)


def test_kimi3_route_carrying_the_shared_down_replays_without_recompiling() -> None:
    from tokenspeed_kernel.ops.moe import kimi3_sigmoid_bias_topk_shared_down

    for rows in (2, 8):
        logits, bias, hidden, weight = _shared_down_case(rows, 9)
        kimi3_sigmoid_bias_topk_shared_down(
            logits,
            bias,
            routed_scaling_factor=1.0,
            normalize_topk_weights=True,
            shared_down=(hidden, weight, None),
        )
    with assert_no_triton_compile():
        for rows in range(2, 17):  # one 16-row tile: the row count is a runtime value
            logits, bias, hidden, weight = _shared_down_case(rows, 10 + rows)
            kimi3_sigmoid_bias_topk_shared_down(
                logits,
                bias,
                routed_scaling_factor=1.0,
                normalize_topk_weights=True,
                shared_down=(hidden, weight, None),
            )
