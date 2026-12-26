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
from utils import assert_no_triton_compile, is_rdna4, recorded_triton_launches

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.quantization import (  # noqa: E402
    dequantize_mxfp4,
    fake_quantize_mxfp4_even,
)
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    moe_apply,
    moe_plan,
    moe_process_weights,
)
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel.selection import kernel_override  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (  # noqa: E402
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.moe.mxfp4_decode import (  # noqa: E402
    gluon_mxfp4_moe_decode_gfx120x,
    gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x,
    launch_gluon_mxfp4_moe_decode_gfx120x,
)

HIDDEN = 2048
EXPERTS = 32
TOP_K = 8
# The registered limit, 8 routes per expert, is 32 rows of top-8 on this bank.
ROUTES_PER_EXPERT = 8
MAX_ROWS = ROUTES_PER_EXPERT * EXPERTS // TOP_K
DIRECT = "gluon_mxfp4_moe_decode_gfx120x"


def _plan(intermediate: int, solution: str | None, **overrides) -> dict:
    options = dict(
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate,
        hidden=HIDDEN,
        num_experts=EXPERTS,
        top_k=TOP_K,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="mxfp4",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )
    options.update(overrides)
    return moe_plan("mxfp4", **options)


@pytest.fixture(params=(128, 256, 512), scope="module")
def banks(request: pytest.FixtureRequest):
    i = request.param
    g = torch.Generator(device="cuda").manual_seed(i)
    w = torch.nn.Module()
    w.w13_weight = torch.randint(
        256,
        (EXPERTS, 2 * i, HIDDEN // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    w.w2_weight = torch.randint(
        256, (EXPERTS, HIDDEN, i // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    # Scales rise over every eight experts so that some gates fall far below
    # zero: their SiLU outputs lie more than 32 binades under the group maximum
    # and must quantize to zero. One step of jitter per row and group catches a
    # wrong scale index. Every FP32 partial sum stays exact at these scales,
    # which is what lets the comparisons below use atol=0.
    base = 118 + torch.arange(EXPERTS, device="cuda", dtype=torch.uint8) % 8

    def scales(expert_scale: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
        jitter = torch.randint(
            2, (EXPERTS, rows, groups), device="cuda", dtype=torch.uint8, generator=g
        )
        return expert_scale[:, None, None] + jitter

    w.w13_weight_scale = scales(base, 2 * i, HIDDEN // 32)
    w.w2_weight_scale = scales(base.flip(0), HIDDEN, i // 32)
    auto, portable = _plan(i, None), _plan(i, "triton")
    assert auto["apply_kernel_name"] == DIRECT
    assert portable["apply_kernel_name"] == "triton_mxfp4_precomputed_moe_apply"
    # Both preprocessors only validate the linear layout.
    moe_process_weights(auto, w)
    moe_process_weights(portable, w)
    return w, auto, portable


def _inputs(m: int, dtype: torch.dtype, experts: int = EXPERTS, top_k: int = TOP_K):
    g = torch.Generator(device="cuda").manual_seed(42 + m)
    x = torch.randn(m, HIDDEN, generator=g, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(m, top_k, generator=g, device="cuda").softmax(-1)
    # Every other column of a wider draw, so the ids are not contiguous.
    ids = torch.randint(
        experts, (m, top_k * 2), device="cuda", dtype=dtype, generator=g
    )[:, ::2]
    if m:
        ids[0, :4] = ids.new_tensor([experts - 1, 0, 0, -1])
        ids[0, -1] = experts
    return x, weights, ids


def _apply(plan: dict, w: torch.nn.Module, inputs, finalize: bool):
    x, weights, ids = inputs
    return moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=finalize,
        routing_staged=False,
    )


def _apply_recorded(plan: dict, w: torch.nn.Module, inputs, finalize: bool):
    """Apply, and count the route-direct projections launched (gate/up, down)."""
    with recorded_triton_launches() as launched:
        result = _apply(plan, w, inputs, finalize)
    return result, launched.count(DIRECT)


def _reference(w: torch.nn.Module, inputs) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 projections, BF16 rounding boundaries and FP32 slot-order sum.

    Returns the unweighted routes [tokens, top_k, hidden] and their sum.
    """
    x, weights, ids = inputs
    xq = fake_quantize_mxfp4_even(x).double()
    routes = x.new_zeros((*ids.shape, HIDDEN))
    for expert in range(w.w13_weight.shape[0]):
        tokens, slots = torch.where(ids == expert)
        if not tokens.numel():
            continue
        w13 = dequantize_mxfp4(w.w13_weight[expert], w.w13_weight_scale[expert])
        w2 = dequantize_mxfp4(w.w2_weight[expert], w.w2_weight_scale[expert])
        gu = (xq[tokens] @ w13.double().T).bfloat16()
        gate, up = gu.chunk(2, dim=-1)
        act = fake_quantize_mxfp4_even(torch.nn.functional.silu(gate) * up)
        routes[tokens, slots] = (act.double() @ w2.double().T).bfloat16()
    result = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        result.addcmul_(routes[:, slot].float(), weights[:, slot, None])
    return routes, result.bfloat16()


@pytest.mark.parametrize("m", [1, 2, 5, 16, MAX_ROWS])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mxfp4_routes(banks, m: int, dtype: torch.dtype) -> None:
    w, auto, _ = banks
    inputs = _inputs(m, dtype)
    actual, direct = _apply_recorded(auto, w, inputs, True)
    assert direct == 2
    torch.testing.assert_close(actual, _reference(w, inputs)[1], rtol=0, atol=0)


@pytest.mark.parametrize("m", [1, 7, 256])
def test_launcher_returns_unweighted_routes(banks, m: int) -> None:
    # The launcher itself has no route limit.
    w, _, _ = banks
    inputs = _inputs(m, torch.int32)
    actual = launch_gluon_mxfp4_moe_decode_gfx120x(
        inputs[0],
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
        inputs[2],
    )
    expected = _reference(w, inputs)[0].reshape(-1, HIDDEN)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("m", [0, MAX_ROWS + 1])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_empty_and_grouped_routes(banks, m: int, dtype: torch.dtype) -> None:
    # No rows, and one row past the route limit, run the portable experts.
    w, auto, portable = banks
    inputs = _inputs(m, dtype)
    actual, direct = _apply_recorded(auto, w, inputs, True)
    assert direct == 0
    expected = _apply(portable, w, inputs, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [TOP_K, 2 * TOP_K])
def test_route_limit_scales_with_experts(banks, top_k: int) -> None:
    # Twice the experts take twice the routes, in as many rows as top_k leaves.
    w, _, _ = banks
    wide = torch.nn.Module()
    wide.w13_weight = w.w13_weight.repeat(2, 1, 1)
    wide.w2_weight = w.w2_weight.repeat(2, 1, 1)
    wide.w13_weight_scale = w.w13_weight_scale.repeat(2, 1, 1)
    wide.w2_weight_scale = w.w2_weight_scale.repeat(2, 1, 1)
    i = w.w13_weight.shape[1] // 2
    experts = 2 * EXPERTS
    auto = _plan(i, None, num_experts=experts, top_k=top_k)
    portable = _plan(i, "triton", num_experts=experts, top_k=top_k)
    assert auto["apply_kernel_name"] == DIRECT
    moe_process_weights(auto, wide)
    moe_process_weights(portable, wide)
    rows = ROUTES_PER_EXPERT * experts // top_k
    inputs = _inputs(rows, torch.int32, experts, top_k)
    actual, direct = _apply_recorded(auto, wide, inputs, True)
    assert direct == 2
    torch.testing.assert_close(actual, _reference(wide, inputs)[1], rtol=0, atol=0)
    inputs = _inputs(rows + 1, torch.int32, experts, top_k)
    actual, direct = _apply_recorded(auto, wide, inputs, True)
    assert direct == 0
    expected = _apply(portable, wide, inputs, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_override_cannot_requantize_weight_only_input(banks) -> None:
    w, auto, _ = banks
    with kernel_override("moe", "apply", auto["apply_kernel_name"]):
        plan = _plan(
            w.w13_weight.shape[1] // 2,
            None,
            internal_activation_dtype="input",
            activation="swiglu",
        )
    with pytest.raises(ValueError, match="dynamic MXFP4"):
        _apply(plan, w, _inputs(1, torch.int32), True)


def test_deferred_routes_keep_map(banks) -> None:
    w, auto, portable = banks
    inputs = _inputs(3, torch.int32)
    (rows, bias, mapping), direct = _apply_recorded(auto, w, inputs, False)
    assert direct == 0
    expected, _, ref_map = _apply(portable, w, inputs, False)
    assert bias is None
    torch.testing.assert_close(mapping, ref_map)
    torch.testing.assert_close(rows, expected, rtol=0, atol=0)
    assert mapping[3].item() == mapping[7].item() == -1


def test_invalid_route_ids_do_not_wrap(banks) -> None:
    # On the route-direct path an int64 id is tested before it is narrowed.
    w, auto, _ = banks
    inputs = _inputs(3, torch.int64)
    inputs[2][:] = inputs[2].new_tensor([2**32, -(2**32), -1, EXPERTS] * 2)
    actual, direct = _apply_recorded(auto, w, inputs, True)
    assert direct == 2
    assert actual.count_nonzero().item() == 0


@pytest.mark.parametrize(
    "change",
    [
        {"input_dtype": torch.float16},
        {"activation": "situ"},
        {"internal_activation_dtype": "input", "activation": "swiglu"},
        {"ep_size": 2},
        {"ispp": 64},
        {"ispp": 320},
        {"hidden": 4096},
    ],
)
def test_other_mxfp4_plans_stay_portable(change: dict) -> None:
    plan = _plan(512, None, **change)
    assert plan["apply_kernel_name"] == "triton_mxfp4_precomputed_moe_apply"


def test_swiglu_requantization(banks) -> None:
    w, _, _ = banks
    i = w.w13_weight.shape[1] // 2
    # Include zero groups, both signs, ties between E2M1 codes and saturation.
    edges = torch.tensor(
        [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 6.25],
        device="cuda",
        dtype=torch.bfloat16,
    )
    up = torch.cat((edges, -edges)).repeat(4, i // 32)
    # A tiny nonzero value beside a much larger group maximum must round
    # to zero, even when the gap in binary exponents exceeds 32.
    up[3, 0] = 2.0**-33
    up[3, 1] = -(2.0**-33)
    gate = torch.tensor([0, -1, 1, 8], device="cuda", dtype=torch.bfloat16)[
        :, None
    ].expand_as(up)
    gate_up = torch.cat((gate, up), dim=1)
    packed, expected_scales = mxfp4_quantize(torch.nn.functional.silu(gate) * up)
    lut = torch.tensor(
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
        device="cuda",
        dtype=torch.int8,
    )
    expected = torch.cat((lut[(packed & 15).long()], lut[(packed >> 4).long()]), dim=1)
    a = gate_up.new_empty((4, i // 4), dtype=torch.int32)
    scales = torch.empty_like(expected_scales)
    gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x[(4,)](
        gate_up, a, scales, i, num_warps=1
    )
    assert a.view(torch.int8)[3, 0].item() == a.view(torch.int8)[3, i // 2].item() == 0
    torch.testing.assert_close(a.view(torch.int8), expected)
    torch.testing.assert_close(scales, expected_scales)


def test_decode_does_not_specialize_on_batch(banks) -> None:
    w, auto, _ = banks
    _apply(auto, w, _inputs(1, torch.int32), True)
    with assert_no_triton_compile(
        gluon_mm_mxfp4_decode_quantize_gfx120x,
        gluon_mxfp4_moe_decode_gfx120x,
        gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x,
    ):
        for m in (2, 3, 8, 15, 16, 17, MAX_ROWS):
            _, direct = _apply_recorded(auto, w, _inputs(m, torch.int32), True)
            assert direct == 2


def test_replay_reads_new_expert_ids(banks) -> None:
    w, auto, _ = banks
    inputs = _inputs(4, torch.int32)
    _apply(auto, w, inputs, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = _apply(auto, w, inputs, True)
    for expert in (0, EXPERTS - 1, -1):
        inputs[2].fill_(expert)
        graph.replay()
        torch.testing.assert_close(actual, _reference(w, inputs)[1], rtol=0, atol=0)


def test_expert_base_beyond_int32_words() -> None:
    # Only touch the last expert, whose offset in the uint32 bank exceeds 2**31.
    n, k = 1024, HIDDEN
    last = 2**31 // (n * (k // 8)) + 1
    if torch.cuda.mem_get_info()[0] < 9 * 2**30:
        pytest.skip("The far expert requires an 8 GiB bank and its E8M0 scales")
    words = torch.empty((last + 1, n, k // 8), dtype=torch.int32, device="cuda")
    scales = torch.empty((last + 1, n, k // 32), dtype=torch.uint8, device="cuda")
    words[last].fill_(0x22222222)  # E2M1 ones
    scales[last].fill_(127)
    a = torch.full((1, k // 4), 0x02020202, device="cuda", dtype=torch.int32)
    a_scale = torch.full((1, k // 32), 127, device="cuda", dtype=torch.uint8)
    ids = torch.tensor([[last]], dtype=torch.int32, device="cuda")
    out = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
    gluon_mxfp4_moe_decode_gfx120x[(n // 4, 1)](
        a, a_scale, words, scales, ids, out, last + 1, n, k, 1, 32, 4, num_warps=4
    )
    expected = torch.full_like(out, k)
    # Return the bank before later tests size themselves by free memory.
    del words, scales
    torch.cuda.empty_cache()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
