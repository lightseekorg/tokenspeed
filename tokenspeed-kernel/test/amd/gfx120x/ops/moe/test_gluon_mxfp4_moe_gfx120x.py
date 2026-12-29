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

import re
from unittest.mock import patch

import pytest
import torch
from utils import assert_warmup_covers, is_rdna4, recorded_triton_launches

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
from tokenspeed_kernel.selection import kernel_override  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (  # noqa: E402
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.moe.mxfp4 import (  # noqa: E402
    gluon_mxfp4_moe_gfx120x,
)

HIDDEN = 2048
# The kernel pads the experts' route counts to a power of two.
EXPERTS = 40
TOP_K = 8
KERNEL = "gluon_mxfp4_moe_gfx120x"
PORTABLE = "triton_mxfp4_precomputed_moe_apply"


def _plan(intermediate: int, **overrides) -> dict:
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
    )
    options.update(overrides)
    return moe_plan("mxfp4", **options)


def _bank(i: int, hidden: int = HIDDEN) -> torch.nn.Module:
    g = torch.Generator(device="cuda").manual_seed(i)
    w = torch.nn.Module()

    def codes(*shape: int) -> torch.Tensor:
        return torch.randint(256, shape, device="cuda", dtype=torch.uint8, generator=g)

    # Scales rise over every eight experts so that some gates fall far below
    # zero and their SiLU outputs quantize to zero. One step of jitter per row
    # and group catches a wrong scale index. Every FP32 partial sum stays exact
    # at these scales, which is what lets the comparisons below use atol=0.
    base = 118 + torch.arange(EXPERTS, device="cuda", dtype=torch.uint8) % 8

    def scales(expert_scale: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
        jitter = codes(EXPERTS, rows, groups) % 2
        return expert_scale[:, None, None] + jitter

    w.w13_weight = codes(EXPERTS, 2 * i, hidden // 2)
    w.w13_weight_scale = scales(base, 2 * i, hidden // 32)
    w.w2_weight = codes(EXPERTS, hidden, i // 2)
    w.w2_weight_scale = scales(base.flip(0), hidden, i // 32)
    return w


@pytest.fixture(params=(128, 256, 512), scope="module")
def banks(request: pytest.FixtureRequest):
    i = request.param
    w, auto = _bank(i), _plan(i)
    assert auto["apply_kernel_name"] == KERNEL
    moe_process_weights(auto, w)
    return w, auto


def _inputs(m: int, dtype: torch.dtype, hidden: int = HIDDEN):
    """Rows whose routes favor the first experts, with some ids out of range."""
    g = torch.Generator(device="cuda").manual_seed(42 + m)
    x = torch.randn(m, hidden, generator=g, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(m, TOP_K, generator=g, device="cuda").softmax(-1)
    # Every other column of a wider draw, so the ids are not contiguous.
    draw = torch.rand(m, TOP_K * 2, generator=g, device="cuda", dtype=torch.float64)
    ids = (draw**3 * EXPERTS).to(dtype)[:, ::2]
    if m:
        ids[0, :4] = ids.new_tensor([EXPERTS - 1, 0, 0, -1])
        ids[0, -1] = EXPERTS
    return x, weights, ids


def _apply(plan: dict, w: torch.nn.Module, inputs) -> torch.Tensor:
    x, weights, ids = inputs
    return moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=True,
        routing_staged=False,
    )


def _apply_recorded(plan: dict, w: torch.nn.Module, inputs):
    """Apply, and count the launches of the RDNA4 experts."""
    with recorded_triton_launches() as launched:
        result = _apply(plan, w, inputs)
    return result, launched.count(KERNEL)


def _reference(w: torch.nn.Module, inputs) -> torch.Tensor:
    """FP64 projections, BF16 rounding boundaries and FP32 slot-order sum."""
    x, weights, ids = inputs
    xq = fake_quantize_mxfp4_even(x).double()
    routes = x.new_zeros((*ids.shape, x.shape[1]))
    for expert in range(w.w13_weight.shape[0]):
        tokens, slots = torch.where(ids == expert)
        if not tokens.numel():
            continue
        w13 = dequantize_mxfp4(w.w13_weight[expert], w.w13_weight_scale[expert])
        w2 = dequantize_mxfp4(w.w2_weight[expert], w.w2_weight_scale[expert])
        gate, up = (xq[tokens] @ w13.double().T).bfloat16().chunk(2, dim=-1)
        act = fake_quantize_mxfp4_even(torch.nn.functional.silu(gate) * up)
        routes[tokens, slots] = (act.double() @ w2.double().T).bfloat16()
    result = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        result.addcmul_(routes[:, slot].float(), weights[:, slot, None])
    return result.bfloat16()


# From one route per expert to several full blocks for the favored ones.
@pytest.mark.parametrize("m", [1, 2, 16, 65, 300])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_matches_reference(banks, m: int, dtype: torch.dtype) -> None:
    w, auto = banks
    inputs = _inputs(m, dtype)
    actual, launches = _apply_recorded(auto, w, inputs)
    assert launches == 1
    torch.testing.assert_close(actual, _reference(w, inputs), rtol=0, atol=0)


def test_block_sizes(banks) -> None:
    # One route per token, and per expert as many as fill, or just miss, the
    # 16 and 32 rows that the two kinds of blocks hold.
    w, auto = banks
    counts = torch.tensor([0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 0, 97])
    ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(1))]
    x, _, _ = _inputs(len(ids), torch.int32)
    inputs = (x, torch.ones(len(ids), 1, device="cuda"), ids[:, None].int().cuda())
    actual, launches = _apply_recorded(auto, w, inputs)
    assert launches == 1
    torch.testing.assert_close(actual, _reference(w, inputs), rtol=0, atol=0)


@pytest.mark.parametrize("hidden", [512, 1536])
def test_other_hidden_sizes(hidden: int) -> None:
    w, plan = _bank(256, hidden), _plan(256, hidden=hidden)
    assert plan["apply_kernel_name"] == KERNEL
    moe_process_weights(plan, w)
    inputs = _inputs(40, torch.int32, hidden)
    actual = _apply(plan, w, inputs)
    torch.testing.assert_close(actual, _reference(w, inputs), rtol=0, atol=0)


def test_invalid_routes_contribute_zero(banks) -> None:
    # The portable routing narrows int64 ids: 2**32 becomes expert 0 there.
    w, auto = banks
    inputs = _inputs(3, torch.int64)
    inputs[2][:] = inputs[2].new_tensor([2**32, -(2**32), -1, EXPERTS] * 2)
    assert _apply(auto, w, inputs).count_nonzero().item() == 0


def test_empty_batch(banks) -> None:
    w, auto = banks
    assert _apply(auto, w, _inputs(0, torch.int32)).shape == (0, HIDDEN)


def test_power_of_two_experts(banks) -> None:
    # As in Qwen4-35B-A3B: no padding follows the last expert's route count.
    w, _ = banks
    few = torch.nn.Module()
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        setattr(few, name, getattr(w, name)[:32])
    plan = _plan(w.w13_weight.shape[1] // 2, num_experts=32)
    moe_process_weights(plan, few)
    x, weights, ids = _inputs(65, torch.int32)
    inputs = (x, weights, ids.clamp(max=32))
    actual, launches = _apply_recorded(plan, few, inputs)
    assert launches == 1
    torch.testing.assert_close(actual, _reference(few, inputs), rtol=0, atol=0)


@pytest.mark.parametrize(
    "change",
    [
        {"input_dtype": torch.float16},
        {"activation": "situ"},
        {"internal_activation_dtype": "input", "activation": "swiglu"},
        {"ep_size": 2},
        {"ispp": 64},
        {"ispp": 320},
        {"hidden": 2304},
        {"hidden": None},
        {"requires_deferred_finalize": True},
    ],
)
def test_other_plans_stay_portable(change: dict) -> None:
    assert _plan(512, **change)["apply_kernel_name"] == PORTABLE


def test_override_cannot_requantize_weight_only_input(banks) -> None:
    w, auto = banks
    with kernel_override("moe", "apply", auto["apply_kernel_name"]):
        plan = _plan(
            w.w13_weight.shape[1] // 2,
            internal_activation_dtype="input",
            activation="swiglu",
        )
    with pytest.raises(ValueError, match="dynamic MXFP4"):
        _apply(plan, w, _inputs(1, torch.int32))


def test_batch_sizes_share_one_binary(banks) -> None:
    w, auto = banks
    assert_warmup_covers(
        (gluon_mm_mxfp4_decode_quantize_gfx120x, gluon_mxfp4_moe_gfx120x),
        lambda: _apply(auto, w, _inputs(1, torch.int32)),
        lambda m: _apply(auto, w, _inputs(m, torch.int32)),
        (2, 3, 16, 17, 100, 128),
    )


def test_registers(banks) -> None:
    # Spilled registers make the experts up to 5x slower. A SIMD holds eight waves
    # only up to 192 registers each: above that, one program of 16 waves runs per
    # workgroup processor instead of two, up to 1.4x slower.
    w, auto = banks
    compiled = []
    run = gluon_mxfp4_moe_gfx120x.run

    def record(*args, **kwargs):
        compiled.append(run(*args, **kwargs))
        return compiled[-1]

    with patch.object(gluon_mxfp4_moe_gfx120x, "run", record):
        _apply(auto, w, _inputs(1, torch.int32))
    assembly = compiled[0].asm["amdgcn"]
    assert re.search(r"\.vgpr_spill_count:\s+0\b", assembly)
    if w.w13_weight.shape[1] // 2 == 512:  # 16 waves
        assert int(re.search(r"\.vgpr_count:\s+(\d+)", assembly)[1]) <= 192


def test_replay_reads_new_routes(banks) -> None:
    w, auto = banks
    inputs = _inputs(40, torch.int32)
    _apply(auto, w, inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = _apply(auto, w, inputs)
    # One expert takes all routes, none takes any, and a new spread.
    for ids in (EXPERTS - 1, -1, inputs[2].flip(0).roll(3, 1)):
        inputs[2][:] = ids
        graph.replay()
        torch.testing.assert_close(actual, _reference(w, inputs), rtol=0, atol=0)


def test_route_rows_beyond_int32() -> None:
    # Only the last token has routes; their rows start past element 2**31.
    if torch.cuda.mem_get_info()[0] < 9 * 2**30:
        pytest.skip("A million route rows need 4 GiB")
    w, plan = _bank(128), _plan(128)
    moe_process_weights(plan, w)
    last = _inputs(1, torch.int32)
    tokens = 2**31 // (TOP_K * HIDDEN) + 1
    x = torch.zeros(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros(tokens, TOP_K, device="cuda")
    ids = torch.full((tokens, TOP_K), -1, device="cuda", dtype=torch.int32)
    x[-1], weights[-1], ids[-1] = (t[0] for t in last)
    actual = _apply(plan, w, (x, weights, ids))
    # Return the memory before later tests size themselves by what is free.
    result, rest = actual[-1:].clone(), actual[:-1].count_nonzero().item()
    del x, weights, ids, actual
    torch.cuda.empty_cache()
    assert rest == 0
    torch.testing.assert_close(result, _reference(w, last), rtol=0, atol=0)
