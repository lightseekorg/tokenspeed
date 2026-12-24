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
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.activation import eager_silu_and_mul
from tokenspeed_kernel.numerics.torch.moe import torch_moe_experts
from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_mxfp4,
    fake_quantize_mxfp4_even,
)
from tokenspeed_kernel.ops.activation.triton import (
    fused_gate_sigmoid_mul_add,
    moe_finalize_add_shared,
    moe_finalize_gate_add,
)
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the Gluon A4W4 MXFP4 MoE tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.activation import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    mxfp4_linear,
    prepare_mxfp4_linear,
)
from tokenspeed_kernel.ops.moe import moe_process_weights  # noqa: E402
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import mxfp4_gemm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
    shuffle_shared_expert_scales,
)

# A 640-wide expert sharded over TP2 gives I=320: its 160-byte down-projection
# rows end in a half MFMA K chunk.
EXPERTS = 64
HIDDEN = 1024
INTER = 320
TOP_K = 8
# A fused shared expert needs whole 128-wide intermediate chunks.
SHARED_INTER = 256


def _weights(
    seed: int = 0, inter: int = INTER, hidden: int = HIDDEN, experts: int = EXPERTS
) -> torch.nn.Module:
    g = torch.Generator(device="cuda").manual_seed(seed)

    def codes(*shape):
        return torch.randint(
            0, 256, shape, device="cuda", dtype=torch.uint8, generator=g
        )

    def scales(*shape):
        return torch.randint(
            118, 124, shape, device="cuda", dtype=torch.uint8, generator=g
        )

    w = torch.nn.Module()
    w.w13_weight = torch.nn.Parameter(
        codes(experts, 2 * inter, hidden // 2), requires_grad=False
    )
    w.w13_weight_scale = torch.nn.Parameter(
        scales(experts, 2 * inter, hidden // 32), requires_grad=False
    )
    w.w2_weight = torch.nn.Parameter(
        codes(experts, hidden, inter // 2), requires_grad=False
    )
    w.w2_weight_scale = torch.nn.Parameter(
        scales(experts, hidden, inter // 32), requires_grad=False
    )
    w.top_k = TOP_K
    w.w13_input_layout = "concatenated"
    # The MoE layer's backend state, where a fused shared expert lives.
    w._moe_backend_state = None
    return w


def _shared_expert(seed: int, inter: int = SHARED_INTER, hidden: int = HIDDEN):
    """Checkpoint-order MXFP4 shared expert: kernel banks and dense weights."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = torch.randint(
        0, 256, (2 * inter, hidden // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    gate_up_scale = torch.randint(
        118,
        124,
        (2 * inter, hidden // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    down = torch.randint(
        0, 256, (hidden, inter // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    down_scale = torch.randint(
        118, 124, (hidden, inter // 32), device="cuda", dtype=torch.uint8, generator=g
    )
    dense = (
        prepare_mxfp4_linear(gate_up, gate_up_scale, swiglu=False),
        prepare_mxfp4_linear(down, down_scale, swiglu=False),
    )
    s13, s2 = shuffle_shared_expert_scales(gate_up_scale, down_scale)
    # The routed launch reads the dense projections' prepared weights in place.
    bank = (dense[0].weight, s13, dense[1].weight, s2)
    return bank, dense, (gate_up, gate_up_scale, down, down_scale)


def _plan(solution: str | None, inter: int = INTER, hidden: int = HIDDEN) -> dict:
    return moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        ispp=inter,
        internal_activation_dtype="mxfp4",
        solution=solution,
        hidden=hidden,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
    )


def _routes(m: int, seed: int = 1, hidden: int = HIDDEN, experts: int = EXPERTS):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.rand(m, experts, device="cuda", generator=g).topk(TOP_K, dim=-1)
    weights = torch.softmax(torch.randn(m, TOP_K, device="cuda", generator=g), dim=-1)
    return x, weights, ids.indices.to(torch.int32)


def _clamped_silu_and_mul(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """Clamped SwiGLU on BF16 gate/up; silu(gate) and the product round to BF16."""
    gate, up = gate_up.bfloat16().chunk(2, dim=-1)
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


def _torch_reference(x, w, topk_weights, topk_ids, swiglu_limit: float = 0.0):
    """FP32-GEMM reference of the dynamic MXFP4 SiLU MoE semantics."""
    if swiglu_limit > 0.0:

        def activation(gate_up):
            return _clamped_silu_and_mul(gate_up, swiglu_limit)

    else:

        def activation(gate_up):
            # Gate, up and silu(gate) each round to BF16.
            return eager_silu_and_mul(gate_up.bfloat16())

    return torch_moe_experts(
        x,
        dequantize_mxfp4(w.w13_weight, w.w13_weight_scale),
        dequantize_mxfp4(w.w2_weight, w.w2_weight_scale),
        topk_ids,
        topk_weights,
        activation=activation,
        w13_bias=None,
        w2_bias=None,
        quantize_input=fake_quantize_mxfp4_even,
        quantize_intermediate=fake_quantize_mxfp4_even,
        round_expert_output=torch.Tensor.bfloat16,
        first_expert=0,
    )


def _launch(
    w,
    x,
    topk_weights,
    topk_ids,
    do_finalize=True,
    shared=None,
    swiglu_limit=0.0,
    out=None,
    deferred_out=None,
):
    return mxfp4_gemm.launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
        x,
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
        topk_weights,
        topk_ids,
        do_finalize,
        swiglu_limit=swiglu_limit,
        shared=shared,
        prepared=None,
        out=out,
        deferred_out=deferred_out,
    )


# Up to 1024 rows (8192 routes) run the decode stages; 1100 the LDS-staged
# block stages.
@pytest.mark.parametrize("m", [1, 5, 64, 300, 1100])
def test_matches_reference(m: int) -> None:
    w = _weights()
    reference_w = _weights()
    plan = _plan(None)
    moe_process_weights(plan, w)
    x, topk_weights, topk_ids = _routes(m)

    actual = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    ).float()
    expected = _torch_reference(x, reference_w, topk_weights, topk_ids)
    # FP32 accumulation order may flip a BF16 rounding before requantization.
    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=2e-2)

    # The portable Triton path implements the same roundings.
    triton_w = _weights()
    triton_plan = _plan("triton")
    moe_process_weights(triton_plan, triton_w)
    portable = moe_apply(
        triton_plan,
        x,
        triton_w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    ).float()
    torch.testing.assert_close(actual, portable, atol=3e-2, rtol=2e-2)
    assert (actual == portable).float().mean().item() > 0.99


class _SwigluArg:
    """The clamp attributes the registered kernel reads from the layer."""

    def __init__(self, limit: float) -> None:
        self.alpha = 1.0
        self.limit = limit


def _clamped_plan() -> dict:
    return moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ispp=INTER,
        internal_activation_dtype="mxfp4",
        solution=None,
        hidden=HIDDEN,
        swiglu_form="standard",
        activation_clamped=True,
        expert_id_repeats=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
    )


# The random experts give gate/up values of a few units: 1.0 clamps most
# routes, 4.0 only the tails. Up to 1024 rows run the decode stages, 1100 the
# block stages; each applies the clamp.
@pytest.mark.parametrize("limit", [1.0, 4.0])
@pytest.mark.parametrize("m", [1, 64, 300, 1100])
def test_clamped_swiglu_matches_reference(m: int, limit: float) -> None:
    w = _weights()
    reference_w = _weights()
    w.swiglu_arg = _SwigluArg(limit)
    plan = _clamped_plan()
    assert plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950"
    moe_process_weights(plan, w)
    x, topk_weights, topk_ids = _routes(m)

    actual = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    ).float()
    expected = _torch_reference(x, reference_w, topk_weights, topk_ids, limit)
    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=2e-2)
    # The clamp changes this output: the unclamped reference is far off.
    unclamped = _torch_reference(x, reference_w, topk_weights, topk_ids)
    assert (actual - unclamped).abs().max() > 10 * (actual - expected).abs().max()


# 64 rows run the decode stages, 1100 the block stages; the streamed decode
# stage 1 (wide experts) clamps too.
@pytest.mark.parametrize("stream", [False, True], ids=["resident", "streamed"])
@pytest.mark.parametrize("m", [64, 1100])
def test_swiglu_clamp_above_every_value_changes_nothing(
    m: int, stream: bool, monkeypatch
) -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _routes(m)
    if stream:
        _stream_stage1(monkeypatch)

    def run(swiglu_limit: float) -> torch.Tensor:
        return _launch(w, x, topk_weights, topk_ids, swiglu_limit=swiglu_limit)

    torch.testing.assert_close(run(1e30), run(0.0), atol=0, rtol=0)
    with pytest.raises(ValueError, match="non-negative"):
        run(-1.0)


def _stream_stage1(monkeypatch) -> None:
    """Every decode route set streams its stage-1 weights over 16-route
    blocks."""
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_RESIDENT_MAX_HIDDEN", 0)
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_WIDE_RESIDENT_MAX_HIDDEN", 0)


def _skewed_routes(m: int, hot: int, seed: int, hidden: int = HIDDEN):
    """Routes whose first ``hot`` slots go to experts ``0 .. hot - 1`` for
    every token, so those experts get ``m`` routes each."""
    x, topk_weights, topk_ids = _routes(m, seed=seed, hidden=hidden)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rest = torch.rand(m, EXPERTS - hot, device="cuda", generator=g).topk(
        TOP_K - hot, dim=-1
    )
    topk_ids = torch.cat(
        [
            torch.arange(hot, device="cuda", dtype=torch.int32).expand(m, hot),
            (rest.indices + hot).to(torch.int32),
        ],
        dim=1,
    ).contiguous()
    return x, topk_weights, topk_ids


# Decode route sets from one grouping chunk to several, and skewed sets whose
# hot experts run many 16-route tiles against weights loaded once (300 rows:
# 19 tiles), match the block stages bit for bit: both compute every route
# row on its own and combine in slot order. So does the decode stage 1 that
# streams its weights over 16-route blocks (wide experts), and the shared
# expert, whose rows lead both layouts and split into several decode groups
# from 65 rows.
@pytest.mark.parametrize("stream", [False, True], ids=["resident", "streamed"])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "m, hot",
    [(1, 0), (16, 0), (64, 0), (128, 0), (40, 3), (300, 4), (512, 8), (800, 6)],
)
def test_decode_stages_match_the_block_stages(
    m: int, hot: int, with_shared: bool, stream: bool, monkeypatch
) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    shared = _shared_expert(seed=3)[0] if with_shared else None
    if hot:
        x, topk_weights, topk_ids = _skewed_routes(m, hot, seed=m)
    else:
        x, topk_weights, topk_ids = _routes(m, seed=m)
    if stream:
        _stream_stage1(monkeypatch)

    decode = _launch(w, x, topk_weights, topk_ids, shared=shared)
    # Every route set takes the block stages instead.
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
    torch.testing.assert_close(
        decode, _launch(w, x, topk_weights, topk_ids, shared=shared), atol=0, rtol=0
    )


# Qwen3.8's widths: H = 2560 stages five 512-K activation chunks per decode
# tile in LDS (not a power of two) and I = 640 ends W2 rows in a half MFMA K
# chunk. The decode stages match the block stages bit for bit and the FP32
# reference within rounding.
@pytest.mark.parametrize("m", [1, 4, 37])
def test_decode_stages_at_qwen38_widths(m: int, monkeypatch) -> None:
    hidden, inter = 2560, 640
    w = _weights(hidden=hidden, inter=inter)
    reference_w = _weights(hidden=hidden, inter=inter)
    moe_process_weights(_plan(None, inter=inter), w)
    x, topk_weights, topk_ids = _routes(m, seed=m, hidden=hidden)

    decode = _launch(w, x, topk_weights, topk_ids)
    expected = _torch_reference(x, reference_w, topk_weights, topk_ids)
    torch.testing.assert_close(decode.float(), expected, atol=3e-2, rtol=2e-2)
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
    torch.testing.assert_close(
        decode, _launch(w, x, topk_weights, topk_ids), atol=0, rtol=0
    )


# GLM-5.3-Flash's widths: H = 4096 (a resident stage-1 wave holds 256 VGPRs
# of W13 fragments) at TP4 (I 512) and TP8 (I 256). Both decode stage-1
# schedules match the block stages bit for bit, from one route an expert to
# hot experts that run six 16-route tiles, with and without the shared
# expert, and the FP32 reference within rounding.
@pytest.mark.parametrize("inter", [512, 256], ids=["tp4", "tp8"])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("m, hot", [(1, 0), (96, 3)])
def test_decode_stages_at_glm53_flash_widths(
    m: int, hot: int, with_shared: bool, inter: int, monkeypatch
) -> None:
    hidden = 4096
    w = _weights(hidden=hidden, inter=inter)
    reference_w = _weights(hidden=hidden, inter=inter)
    moe_process_weights(_plan(None, inter=inter, hidden=hidden), w)
    shared = None
    if with_shared:
        shared = _shared_expert(seed=3, inter=inter, hidden=hidden)[0]
    if hot:
        x, topk_weights, topk_ids = _skewed_routes(m, hot, seed=m, hidden=hidden)
    else:
        x, topk_weights, topk_ids = _routes(m, seed=m, hidden=hidden)
    assert mxfp4_gemm._use_decode_stages(m * TOP_K, EXPERTS, hidden)

    def run(schedule: str) -> torch.Tensor:
        with monkeypatch.context() as patch:
            if schedule == "block":
                patch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
            else:
                resident = schedule == "resident"
                patch.setattr(mxfp4_gemm, "_wide_resident_stage1", lambda *_: resident)
            return _launch(w, x, topk_weights, topk_ids, shared=shared)

    block = run("block")
    torch.testing.assert_close(run("resident"), block, atol=0, rtol=0)
    torch.testing.assert_close(run("streamed"), block, atol=0, rtol=0)
    if not with_shared:
        expected = _torch_reference(x, reference_w, topk_weights, topk_ids)
        torch.testing.assert_close(block.float(), expected, atol=3e-2, rtol=2e-2)


# Batch sizes that cross the GLM-5.3-Flash schedules (resident, streamed,
# resident again, block stages; 64 experts: 4, 15, 96 rows) compile once
# per schedule and route-count bucket.
def test_glm53_flash_batch_sizes_do_not_recompile() -> None:
    hidden, inter = 4096, 512
    w = _weights(hidden=hidden, inter=inter)
    moe_process_weights(_plan(None, inter=inter, hidden=hidden), w)
    kernels = (
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_prep_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage1_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_combine_gfx950,
    )

    def run(m: int) -> None:
        x, topk_weights, topk_ids = _routes(m, seed=m, hidden=hidden)
        _launch(w, x, topk_weights, topk_ids, swiglu_limit=10.0)

    # One of each schedule per power-of-two route bucket of the grouping.
    for m in (1, 6, 24, 33, 65, 128):
        run(m)
    with assert_no_triton_compile(*kernels):
        for m in (2, 3, 4, 5, 9, 15, 16, 17, 31, 32, 40, 64, 70, 96, 97, 120):
            run(m)
    torch.cuda.synchronize()


# Both block heights agree bit for bit. With 64-row sort blocks the down GEMM
# runs 32-row tiles: an expert with at most 32 routes leaves a tile of only
# padding (skipped), and the hot experts fill many tiles.
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("m, hot", [(300, 0), (700, 4)])
def test_block_heights_match(m: int, hot: int, with_shared: bool, monkeypatch) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    shared = _shared_expert(seed=3)[0] if with_shared else None
    if hot:
        x, topk_weights, topk_ids = _skewed_routes(m, hot, seed=m)
    else:
        x, topk_weights, topk_ids = _routes(m, seed=m)
    topk_ids[1, 3] = -1

    def run(block_m: int):
        monkeypatch.setattr(mxfp4_gemm, "_block_m", lambda r, e, i: block_m)
        return _launch(w, x, topk_weights, topk_ids, False, shared)[0]

    decode = run(32)
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
    torch.testing.assert_close(run(32), decode, atol=0, rtol=0)
    torch.testing.assert_close(run(64), decode, atol=0, rtol=0)


def _sorted_routes(m: int, hot: int, block_m: int, inter: int = INTER):
    """Route set ``m`` (``hot`` experts taking every token) with two
    dropped routes, quantized and sorted by the chunked sort."""
    if hot:
        x, _, topk_ids = _skewed_routes(m, hot, seed=m)
    else:
        x, _, topk_ids = _routes(m, seed=m)
    topk_ids[3, 2] = -1
    topk_ids[5, 0] = EXPERTS
    shape = mxfp4_gemm._MoEShape(
        num_tokens=m,
        top_k=TOP_K,
        num_experts=EXPERTS,
        hidden=HIDDEN,
        inter=inter,
        has_shared=False,
    )
    route_out = torch.empty((m * TOP_K, HIDDEN), device="cuda", dtype=x.dtype)
    sorted_routes = mxfp4_gemm._run_sorted_prep(
        x, topk_ids, route_out, shape, block_m, False
    )
    return x, topk_ids, sorted_routes


# Past _GROUPED_MAX_ROUTES the quantization launch counts chunks of routes
# and one sort launch places them: every routed expert's routes, exactly
# once, then padding to whole blocks, and each block's expert. 1100 rows use
# part of the 64 chunks; 9000 rows give each chunk several 256-route steps.
@pytest.mark.parametrize("block_m", [32, 64, 128])
@pytest.mark.parametrize("m, hot", [(1100, 0), (1500, 3), (9000, 0)])
def test_chunked_sort_places_every_route(m: int, hot: int, block_m: int) -> None:
    _, topk_ids, sorted_routes = _sorted_routes(m, hot, block_m)
    ids = topk_ids.cpu().long()
    num_valid = int(sorted_routes.num_valid_ids[0])
    rows = sorted_routes.sorted_ids.cpu().long()
    block_experts = sorted_routes.sorted_expert_ids.cpu().long()
    valid = (ids >= 0) & (ids < EXPERTS)
    counts = torch.bincount(ids[valid], minlength=EXPERTS)
    padded = (counts + block_m - 1) // block_m * block_m
    assert num_valid == int(padded.sum()) <= sorted_routes.padded_rows
    # Every route's compact row: the experts' routes in sorted order, padding
    # rows skipped; dropped routes have none.
    route_rows = sorted_routes.route_rows.cpu().long()
    compact = rows[:num_valid][(rows[:num_valid] & 0xFFFFFF) < m]
    flat = (compact & 0xFFFFFF) * TOP_K + (compact >> 24)
    assert torch.equal(route_rows[flat], torch.arange(len(flat)))
    assert (route_rows[~valid.flatten()] == -1).all()
    start = 0
    for e in range(EXPERTS):
        expert_rows = rows[start : start + int(padded[e])]
        routed = expert_rows[: int(counts[e])]
        assert (expert_rows[int(counts[e]) :] == (TOP_K << 24) | m).all()
        token, slot = routed & 0xFFFFFF, routed >> 24
        flat = torch.sort(token * TOP_K + slot).values
        expected = torch.nonzero(ids.flatten() == e).flatten()
        assert torch.equal(flat, expected)
        blocks = block_experts[start // block_m : (start + int(padded[e])) // block_m]
        assert (blocks == e).all()
        start += int(padded[e])


# The chunked sort and the one-program grouping of decode-sized route sets
# feed the block stages the same routes: the outputs match bit for bit.
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("m, hot", [(300, 0), (700, 4)])
def test_chunked_sort_matches_grouped_routes(
    m: int, hot: int, with_shared: bool, monkeypatch
) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    shared = _shared_expert(seed=3)[0] if with_shared else None
    if hot:
        x, topk_weights, topk_ids = _skewed_routes(m, hot, seed=m)
    else:
        x, topk_weights, topk_ids = _routes(m, seed=m)
    topk_ids[1, 3] = -1
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
    grouped = _launch(w, x, topk_weights, topk_ids, shared=shared)
    monkeypatch.setattr(mxfp4_gemm, "_GROUPED_MAX_ROUTES", 0)
    torch.testing.assert_close(
        _launch(w, x, topk_weights, topk_ids, shared=shared), grouped, atol=0, rtol=0
    )


def test_chunked_sort_does_not_recompile() -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)

    def run(m: int) -> None:
        x, topk_weights, topk_ids = _routes(m, seed=m)
        _launch(w, x, topk_weights, topk_ids)

    run(1100)
    # The row and route counts and the chunk length are runtime arguments.
    with assert_no_triton_compile(
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_prep_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_sort_gfx950,
    ):
        for m in (1030, 1500, 2100, 4000, 9000):
            run(m)
    torch.cuda.synchronize()


def _far_end_routes(m: int, live: int, seed: int):
    """``m`` tokens of which only the last ``live`` route to experts."""
    x, topk_weights, topk_ids = _routes(m, seed=seed)
    topk_ids[:-live] = -1
    return x, topk_weights, topk_ids


# Per-route output rows past 2^31 elements: the stage-2 stores and the
# combine reads index them in 64 bits. Only the last tokens route to
# experts, so the launches stay cheap; their outputs match a launch of those
# tokens alone. Deferred outputs (token order, 1024 columns) put the last
# tokens' routed rows past 2^31; with the shared expert, the finalize's
# shared rows (after every routed row, 512-column slices) are past it.
@pytest.mark.parametrize("finalize", [False, True])
def test_route_rows_past_int32_offsets(finalize: bool) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    live = 4
    if finalize:
        m = 540_000
        shared = _shared_expert(seed=3)[0]
        assert (m * TOP_K) * 512 >= 1 << 31
    else:
        m = 270_000
        shared = None
        assert (m - live) * TOP_K * HIDDEN >= 1 << 31
    x, topk_weights, topk_ids = _far_end_routes(m, live, seed=5)

    if finalize:
        actual = _launch(w, x, topk_weights, topk_ids, True, shared)[-live:]
    else:
        actual = _launch(w, x, topk_weights, topk_ids, False)[0][-live * TOP_K :]
    tail = (x[-live:], topk_weights[-live:], topk_ids[-live:])
    if finalize:
        expected = _launch(w, *tail, True, shared)
    else:
        expected = _launch(w, *tail, False)[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_token_rows_past_int32_gather_offsets_are_rejected() -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    # HIDDEN / 2 bytes a token row: 2^22 tokens reach 2^31 bytes.
    m = (1 << 31) // (HIDDEN // 2)
    x = torch.empty((m, HIDDEN), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.zeros((m, TOP_K), device="cuda", dtype=torch.int32)
    topk_weights = torch.zeros((m, TOP_K), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="32-bit gather offsets"):
        _launch(w, x, topk_weights, topk_ids)


# Token 2 routes to no expert in [0, E) and token 4 drops one slot: their
# deferred rows are zero, so the shared-expert finalize needs no row map.
@pytest.mark.parametrize("m", [6, 600, 1100])
def test_deferred_routes_finalize_like_the_kernel(m: int) -> None:
    plan = _plan(None)
    w = _weights()
    moe_process_weights(plan, w)
    x, topk_weights, topk_ids = _routes(m, seed=m)
    topk_ids[2] = -1
    topk_ids[4, -1] = EXPERTS
    g = torch.Generator(device="cuda").manual_seed(m)
    gate_weight = torch.randn(HIDDEN, device="cuda", generator=g).bfloat16() / 32
    shared = torch.randn(m, HIDDEN, device="cuda", generator=g).bfloat16()

    expected = _launch(w, x, topk_weights, topk_ids, True)
    fused_gate_sigmoid_mul_add(x, gate_weight, shared, expected)
    routes, _, _ = _launch(w, x, topk_weights, topk_ids, False)
    destination = torch.full_like(routes, torch.nan)
    route_out, route_weights, row_map = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        do_finalize=False,
        routing_staged=False,
        deferred_out=destination,
    )
    assert row_map is None and route_out is destination
    assert torch.equal(route_out.view(torch.int16), routes.view(torch.int16))
    torch.testing.assert_close(
        route_out[2 * TOP_K : 3 * TOP_K].abs().max(),
        torch.zeros((), device="cuda", dtype=torch.bfloat16),
        atol=0,
        rtol=0,
    )
    actual = moe_finalize_gate_add(
        route_out, None, route_weights, x, gate_weight, shared
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# The routed launch's shared expert defers too: its rows follow the routed
# ones, and the slot-sum finalize plus the shared add (the fused all-reduce's
# arithmetic) reproduce the kernel's own output. 6 rows take the decode
# stages, 1100 the block stages and the persistent stage 2.
@pytest.mark.parametrize("m", [6, 300, 1100])
def test_deferred_shared_expert_rows_finalize_like_the_kernel(m: int) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    bank = _shared_expert(seed=5)[0]
    x, topk_weights, topk_ids = _routes(m, seed=m)
    topk_ids[3, 1] = EXPERTS

    expected = _launch(w, x, topk_weights, topk_ids, True, bank)
    destination = x.new_full((m * (TOP_K + 1), HIDDEN), torch.nan)
    route_out, route_weights, row_map = _launch(
        w, x, topk_weights, topk_ids, False, bank, deferred_out=destination
    )
    assert row_map is None and route_out is destination
    actual = moe_finalize_add_shared(
        route_out[: m * TOP_K], None, route_weights, route_out[m * TOP_K :], HIDDEN
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # The shared rows are the shared expert's own output: the launch without
    # routed weight returns them alone.
    zero = torch.zeros_like(topk_weights)
    torch.testing.assert_close(
        _launch(w, x, zero, topk_ids, True, bank),
        route_out[m * TOP_K :],
        atol=0,
        rtol=0,
    )


def test_tokens_without_local_experts_are_zero() -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _routes(6)
    # Tokens 1 and 4 route to no expert in [0, E); -1 and E are both out.
    topk_ids[1] = -1
    topk_ids[4] = EXPERTS
    actual = _launch(w, x, topk_weights, topk_ids)
    assert actual[[1, 4]].abs().max().item() == 0
    assert actual[[0, 2, 3, 5]].abs().min(dim=1).values.max().item() > 0


def test_row_strided_activations_match_contiguous() -> None:
    w = _weights()
    plan = _plan(None)
    moe_process_weights(plan, w)
    x, topk_weights, topk_ids = _routes(5)
    # A row slice of a wider buffer is consumed in place.
    wide = torch.zeros((5, HIDDEN + 512), device="cuda", dtype=torch.bfloat16)
    wide[:, :HIDDEN] = x
    strided = moe_apply(
        plan,
        wide[:, :HIDDEN],
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    dense = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    torch.testing.assert_close(strided, dense, atol=0, rtol=0)


# A caller's destination, such as producer-direct all-reduce memory, takes the
# finalized output in place: 5 rows combine from the decode stages, 1100 from
# the block stages' column chunks.
@pytest.mark.parametrize("m", [5, 1100])
def test_writes_finalized_output_into_destination(m: int) -> None:
    plan = _plan(None, inter=SHARED_INTER)
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(plan, w)
    x, topk_weights, topk_ids = _routes(m, seed=m)
    expected = _launch(w, x, topk_weights, topk_ids, shared=_shared_expert(seed=11)[0])
    assert plan["fuse_shared_expert"](plan, w, *_shared_expert(seed=11)[2])
    out = torch.full_like(expected, float("nan"))

    actual = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
        out=out,
    )

    assert actual is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_rejects_an_unfit_destination() -> None:
    """Only a contiguous BF16 [tokens, hidden] destination of a finalized
    output is written."""
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _routes(5)
    out = torch.empty_like(x)
    transposed = torch.empty((HIDDEN, 5), device="cuda", dtype=x.dtype).t()

    for bad in (transposed, out[:, :512], out.float()):
        with pytest.raises(ValueError, match="destination"):
            _launch(w, x, topk_weights, topk_ids, out=bad)
    with pytest.raises(ValueError, match="destination"):
        _launch(w, x, topk_weights, topk_ids, do_finalize=False, out=out)


def test_deferred_route_replay_replaces_dropped_slots() -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    tokens = 193
    x, weights, ids = _routes(tokens)
    # The activation and destination can share a heap, but no route may
    # overwrite a live input, including the last row of a strided view.
    heap = x.new_empty((tokens * (TOP_K + 2), HIDDEN))
    inputs = heap[: 2 * tokens : 2]
    inputs.copy_(x)
    with pytest.raises(ValueError, match="overlap"):
        _launch(w, inputs, weights, ids, False, deferred_out=heap[tokens:-tokens])
    destination = heap[2 * tokens :]
    _launch(w, inputs, weights, ids, False, deferred_out=destination)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(w, inputs, weights, ids, False, deferred_out=destination)
    for slot in (0, TOP_K - 1):
        ids[:, slot] = -1
        destination.fill_(torch.nan)
        graph.replay()
        expected, _, _ = _launch(w, inputs, weights, ids, False)
        assert torch.equal(destination.view(torch.int16), expected.view(torch.int16))


def test_out_of_range_expert_contributes_zero() -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _routes(4)
    # int64 ids are read directly.
    dropped = topk_ids.clone().long()
    dropped[:, -1] = EXPERTS
    actual = _launch(w, x, topk_weights, dropped)
    kept_weights = topk_weights.clone()
    kept_weights[:, -1] = 0
    expected = _launch(w, x, kept_weights, topk_ids)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_n16_bank_loader_round_trips_half_chunk_rows() -> None:
    """I = 320 ends each W2 row in a half 64-byte chunk and a partial scale
    cell; the N16 loader still sees and updates the linear expert."""
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    w = _weights()
    linear = {name: getattr(w, name).detach().clone() for name in names}
    seen = {}

    def loader(param, loaded_weight, shard_id, local_expert_id):
        seen[shard_id] = param.data[local_expert_id].clone()
        param.data[local_expert_id].copy_(loaded_weight)

    for name in names:
        getattr(w, name).weight_loader = loader
    preprocess_n16_mxfp4_weights(w)
    assert w.w2_weight.shape == (EXPERTS, HIDDEN // 16, 8 * INTER)
    with pytest.raises(ValueError, match="already prepared"):
        preprocess_n16_mxfp4_weights(w)

    for name in names:
        param = getattr(w, name)
        update = torch.randint_like(linear[name][3], 0, 256)
        param.weight_loader(param, update, shard_id="update", local_expert_id=3)
        torch.testing.assert_close(seen["update"], linear[name][3], atol=0, rtol=0)
        param.weight_loader(param, update, shard_id="read", local_expert_id=3)
        torch.testing.assert_close(seen["read"], update, atol=0, rtol=0)
        param.weight_loader(param, linear[name][2], shard_id="read", local_expert_id=2)
        torch.testing.assert_close(seen["read"], linear[name][2], atol=0, rtol=0)


# The clamp limit is a model constant: one specialization per limit.
@pytest.mark.parametrize("swiglu_limit", [0.0, 10.0])
@pytest.mark.parametrize("stream", [False, True], ids=["resident", "streamed"])
@pytest.mark.parametrize("with_shared", [False, True])
def test_batch_sizes_do_not_recompile(
    with_shared: bool, stream: bool, swiglu_limit: float, monkeypatch
) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    shared = _shared_expert(seed=3)[0] if with_shared else None
    if stream:
        _stream_stage1(monkeypatch)
    kernels = (
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_prep_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage1_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_combine_gfx950,
    )

    def run(m: int) -> None:
        x, topk_weights, topk_ids = _routes(m, seed=m)
        _launch(w, x, topk_weights, topk_ids, shared=shared, swiglu_limit=swiglu_limit)

    # The decode stages take every route count as a runtime argument; only
    # the prep launch's grouping specializes, on the route count rounded up
    # to a power of two (512 to 8192 routes: one compilation per bucket and
    # block height, each warmed here so the test does not depend on the
    # tests before it), and the streamed stage 1 on up to 256 routes
    # (half-width tiles) or more. The block stage 1 specializes on its block
    # height and on whether its experts average at most half a block
    # (streamed weights): 100, 200 and 400 rows warm the three variants of
    # these widths; within each every row count shares one compilation.
    for m in (1, 50, 100, 200, 300, 400, 600, 1100):
        run(m)
    with assert_no_triton_compile(*kernels):
        for m in (2, 3, 7, 16, 17, 32, 64, 65, 128, 129, 256, 257, 512, 513, 1000):
            run(m)
    torch.cuda.synchronize()


# 1 and 5 rows take the decode stages with one shared group, 300 with five,
# 1100 (8800 routed routes) the block stages with the persistent stage 2.
@pytest.mark.parametrize("m", [1, 5, 64, 300, 1100])
def test_shared_expert_matches_dense_shared_expert(m: int) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    bank, dense, _ = _shared_expert(seed=11)
    x, topk_weights, topk_ids = _routes(m, seed=m)

    fused = _launch(w, x, topk_weights, topk_ids, shared=bank)
    # The dense path: MXFP4 gate/up GEMM, silu_and_mul, MXFP4 down GEMM, and
    # the BF16 routed + shared addition.
    separate = _launch(w, x, topk_weights, topk_ids) + mxfp4_linear(
        silu_and_mul(mxfp4_linear(x, dense[0])), dense[1]
    )
    # Same quantization and roundings; only FP32 accumulation orders differ.
    torch.testing.assert_close(fused, separate, atol=3e-2, rtol=2e-2)
    assert (fused == separate).float().mean().item() > 0.99


# The shared expert runs the routed experts' clamped SwiGLU, like a dense
# shared expert built with the same limit. 5 rows take the decode stages,
# 1100 the block stages.
@pytest.mark.parametrize("m", [5, 1100])
def test_clamped_shared_expert_matches_dense_shared_expert(m: int) -> None:
    limit = 1.0
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    bank, dense, _ = _shared_expert(seed=11)
    x, topk_weights, topk_ids = _routes(m, seed=m)
    # Only the shared expert contributes.
    zero = torch.zeros_like(topk_weights)

    fused = _launch(w, x, zero, topk_ids, shared=bank, swiglu_limit=limit)
    separate = mxfp4_linear(
        silu_and_mul(mxfp4_linear(x, dense[0]), limit=limit), dense[1]
    )
    torch.testing.assert_close(fused, separate, atol=3e-2, rtol=2e-2)
    assert (fused == separate).float().mean().item() > 0.99
    unclamped = mxfp4_linear(silu_and_mul(mxfp4_linear(x, dense[0])), dense[1])
    assert (fused - unclamped).abs().max() > 10 * (fused - separate).abs().max()


def test_fuse_shared_expert_hook_lays_out_the_expert() -> None:
    plan = _plan(None, inter=SHARED_INTER)
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(plan, w)
    bank, _, checkpoint = _shared_expert(seed=5)
    x, topk_weights, topk_ids = _routes(9, seed=2)
    expected = _launch(w, x, topk_weights, topk_ids, shared=bank)

    assert plan["fuse_shared_expert"](plan, w, *checkpoint)
    actual = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="already runs a shared expert"):
        plan["fuse_shared_expert"](plan, w, *checkpoint)


def test_fuse_shared_expert_hook_rejects_unaligned_intermediate() -> None:
    # I = 320 is not a whole number of 128-wide chunks.
    plan = _plan(None)
    w = _weights()
    moe_process_weights(plan, w)
    checkpoint = _shared_expert(seed=5, inter=INTER)[2]
    before = [t.clone() for t in checkpoint]

    assert not plan["fuse_shared_expert"](plan, w, *checkpoint)
    assert w._moe_backend_state is None
    for tensor, original in zip(checkpoint, before, strict=True):
        assert torch.equal(tensor, original)


def test_cuda_graph_replay_matches_eager() -> None:
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _routes(8)

    def run():
        return _launch(w, x, topk_weights, topk_ids)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    new_x, new_weights, new_ids = _routes(8, seed=7)
    x.copy_(new_x)
    topk_weights.copy_(new_weights)
    topk_ids.copy_(new_ids)
    graph.replay()
    torch.testing.assert_close(out, run(), atol=0, rtol=0)


def test_route_column_slices_fit_the_infinity_cache() -> None:
    """Stage 2 + combine split GLM-5.3-sized prefill outputs into slices whose
    BF16 route outputs fit the 256 MiB Infinity Cache."""
    hidden = 6144
    routes = TOP_K + 1
    widths = {
        m: mxfp4_gemm._route_column_chunk(m * routes, hidden)
        for m in (1, 2048, 4096, 8192, 65536)
    }
    assert widths == {1: 6144, 2048: 6144, 4096: 3072, 8192: 1536, 65536: 512}
    for m, width in widths.items():
        assert hidden % width == 0
        if width > 512:
            assert m * routes * width * 2 <= mxfp4_gemm._ROUTE_OUT_CHUNK_BYTES


# 300 rows run the decode stages, 1100 the block stages.
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("m", [300, 1100])
def test_column_slices_match_one_launch(m: int, with_shared: bool, monkeypatch) -> None:
    """Stage 2 and the combine over 512-column slices give the bits of one
    full-width stage 2 followed by one combine."""
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    shared = _shared_expert(seed=3)[0] if with_shared else None
    x, topk_weights, topk_ids = _routes(m, seed=m)
    topk_ids[0, 1] = EXPERTS

    expected = _launch(w, x, topk_weights, topk_ids, shared=shared)
    # Two 512-column slices of the 1024-wide output.
    rows = m * (TOP_K + int(with_shared))
    monkeypatch.setattr(mxfp4_gemm, "_ROUTE_OUT_CHUNK_BYTES", rows * HIDDEN)
    assert mxfp4_gemm._route_column_chunk(rows, HIDDEN) == 512
    actual = _launch(w, x, topk_weights, topk_ids, shared=shared)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_persistent_stage2_selection() -> None:
    """Prefill-sized route sets run stage 2 as ranges of blocks per program,
    with 16 KiB of W2 a wave, where I has whole 128-K steps."""
    experts = 256
    # GLM-5.3 at TP4 and TP8, from 128 routes an expert.
    tp4 = mxfp4_gemm._select_config(8192 * 8, experts, 512)
    tp8 = mxfp4_gemm._select_config(8192 * 8, experts, 256)
    assert tp4.s2_persistent and tp4.s2_block_n == 256
    assert tp8.s2_persistent and tp8.s2_block_n == 512
    assert tp4.block_m == 64 and tp4.s2_a_stages >= 2
    # Below 128 routes an expert, or a half 128-K step (I = 320): 32-route
    # tiles a program.
    assert not mxfp4_gemm._select_config(2048 * 8, experts, 512).s2_persistent
    assert not mxfp4_gemm._select_config(8192 * 8, experts, 320).s2_persistent


def _persistent_routes(m: int, seed: int):
    x, topk_weights, topk_ids = _routes(m, seed=seed)
    # A dropped route: its row is not written and adds zero.
    topk_ids[0, 1] = EXPERTS
    return x, topk_weights, topk_ids


# 1100 rows: 8800 routes, past 128 an expert of the 64 experts. I = 512 stages
# 256-byte activation rows in LDS in a different row order than I = 256 does.
@pytest.mark.parametrize("inter", [SHARED_INTER, 512])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_persistent_stage2_matches_chunked_programs(
    inter: int, with_shared: bool, sliced: bool, monkeypatch
) -> None:
    m = 1100
    w = _weights(inter=inter)
    moe_process_weights(_plan(None, inter=inter), w)
    shared = _shared_expert(seed=3, inter=inter)[0] if with_shared else None
    x, topk_weights, topk_ids = _persistent_routes(m, seed=m)
    assert mxfp4_gemm._select_config(m * TOP_K, EXPERTS, inter).s2_persistent
    if sliced:
        # Two 512-column slices of the 1024-wide output.
        monkeypatch.setattr(
            mxfp4_gemm, "_ROUTE_OUT_CHUNK_BYTES", m * (TOP_K + 1) * 512 * 2
        )

    persistent = _launch(w, x, topk_weights, topk_ids, shared=shared)
    monkeypatch.setattr(mxfp4_gemm, "_PERSISTENT_S2_ROUTES_PER_EXPERT", 1 << 30)
    torch.testing.assert_close(
        persistent,
        _launch(w, x, topk_weights, topk_ids, shared=shared),
        atol=0,
        rtol=0,
    )


def test_quad_major_block_scales_match_streamed_decode(monkeypatch) -> None:
    """Both block consumers must read the same scales as linear decode."""
    inter = 1024
    w = _weights(inter=inter)
    moe_process_weights(_plan(None, inter=inter), w)
    x, weights, ids = _skewed_routes(193, 2, seed=7)
    ids[0, -1] = -1

    def routes():
        return _launch(w, x, weights, ids, do_finalize=False)[0].view(torch.int16)

    # Streamed decode uses the same stage 1 with 16-row blocks but expects
    # linear scale bytes. The hot experts span multiple chunks.
    _stream_stage1(monkeypatch)
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_STREAM_MAX_ROUTES_PER_EXPERT", 32)
    expected = routes()
    monkeypatch.setattr(mxfp4_gemm, "_DECODE_MAX_ROUTES", 0)
    assert torch.equal(routes(), expected)
    monkeypatch.setattr(mxfp4_gemm, "_PERSISTENT_S2_ROUTES_PER_EXPERT", 0)
    assert torch.equal(routes(), expected)


# Past 128 routes an expert, a width without a persistent down-GEMM tile
# (I = 320) takes 512-row chunks; the two hot experts' 1100 routes span
# several chunks of either length, and both lengths give the same bits.
def test_long_down_gemm_chunks_match_short_chunks(monkeypatch) -> None:
    m = 1100
    w = _weights()
    moe_process_weights(_plan(None), w)
    x, topk_weights, topk_ids = _skewed_routes(m, 2, seed=m)
    cfg = mxfp4_gemm._select_config(m * TOP_K, EXPERTS, INTER)
    assert not cfg.s2_persistent
    assert cfg.s2_chunk_rows == mxfp4_gemm._LONG_CHUNK_ROWS

    long_chunks = _launch(w, x, topk_weights, topk_ids)
    monkeypatch.setattr(
        mxfp4_gemm, "_LONG_CHUNK_ROWS", mxfp4_gemm._NARROW_CONFIG_64.s2_chunk_rows
    )
    torch.testing.assert_close(
        long_chunks, _launch(w, x, topk_weights, topk_ids), atol=0, rtol=0
    )


def test_persistent_stage2_cuda_graph_replay_matches_eager() -> None:
    m = 1100
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    x, topk_weights, topk_ids = _persistent_routes(m, seed=1)

    def run():
        return _launch(w, x, topk_weights, topk_ids)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    new_x, new_weights, new_ids = _persistent_routes(m, seed=7)
    x.copy_(new_x)
    topk_weights.copy_(new_weights)
    topk_ids.copy_(new_ids)
    graph.replay()
    torch.testing.assert_close(out, run(), atol=0, rtol=0)


def test_persistent_stage2_batch_sizes_do_not_recompile() -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)

    def run(m: int) -> None:
        x, topk_weights, topk_ids = _routes(m, seed=m)
        _launch(w, x, topk_weights, topk_ids)

    run(1100)
    # The row count, the block ranges and the slice start are runtime
    # arguments.
    with assert_no_triton_compile(
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_persistent_gfx950
    ):
        for m in (1030, 1500, 2100):
            run(m)
    torch.cuda.synchronize()


def test_muse_tp4_partial_prefills_reuse_full_prefill_kernels() -> None:
    w = _weights(inter=1024, hidden=4096, experts=256)
    moe_process_weights(_plan(None, inter=1024, hidden=4096), w)

    def run(m: int) -> None:
        x, weights, ids = _routes(m, hidden=4096, experts=256)
        _launch(w, x, weights, ids, do_finalize=False)

    # At 2081 tokens the padded block bound crosses 512. A chunked down
    # GEMM would compile a new gate/up kernel to sort those chunks.
    assert_warmup_covers(
        (
            mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage1_gfx950,
            mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_gfx950,
            mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_persistent_gfx950,
        ),
        warm=lambda: run(8192),
        run=run,
        sweep=(1537, 2080, 2081, 4095),
    )
    torch.cuda.synchronize()


def test_column_slices_do_not_recompile(monkeypatch) -> None:
    w = _weights(inter=SHARED_INTER)
    moe_process_weights(_plan(None, inter=SHARED_INTER), w)
    # 512-column slices for every row count below.
    monkeypatch.setattr(mxfp4_gemm, "_ROUTE_OUT_CHUNK_BYTES", 600 * TOP_K * 512 * 2)

    def run(m: int) -> None:
        x, topk_weights, topk_ids = _routes(m, seed=m)
        _launch(w, x, topk_weights, topk_ids)

    run(600)
    run(1100)
    # The slice start and the row count are runtime arguments.
    with assert_no_triton_compile(
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_stage2_gfx950,
        mxfp4_gemm.gluon_mxfp4_a4w4_moe_apply_combine_gfx950,
    ):
        for m in (601, 777, 1000, 1500):
            run(m)
    torch.cuda.synchronize()
