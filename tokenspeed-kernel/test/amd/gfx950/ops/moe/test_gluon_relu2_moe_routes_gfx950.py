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

"""GFX950 Gluon projections of ``relu2_moe_routes`` against Triton and torch."""

import pytest
import torch
from torch.nn import functional as F
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import relu2_moe_routes  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.relu2 import (  # noqa: E402
    triton_relu2_moe_routes,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import dense_format_signature  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.relu2_routes import (  # noqa: E402
    gluon_relu2_moe_routes_gfx950,
    launch_gluon_relu2_moe_routes_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.relu2_routes_plan import (  # noqa: E402
    gluon_relu2_moe_routes_plan_gfx950,
)

# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192 and an
# expert intermediate width of 4096.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN, INTER = 256, 32, 8, 8192, 4096
START = 96
# Decode rows of 1 to 64 requests of seven tokens (8 to 3584 routes).
TOKENS = [1, 7, 14, 28, 56, 112, 224, 448]


def _mxfp4(experts, n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(
        256, (experts, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    scale = torch.randint(
        118, 124, (experts, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen
    )
    return packed, scale


def _dequantize(packed, scale):
    positive = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=packed.device
    )
    table = torch.cat((positive, -positive))
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    gains = torch.exp2(scale.float() - 127).repeat_interleave(32, -1)
    return (table[nibbles.long()] * gains).bfloat16()


def _ids(tokens, global_experts, top_k, start, local_experts, seed, routing):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, global_experts, generator=gen, device="cuda")
    if routing == "clustered":
        # Most routes land on a few of this rank's experts.
        scores[:, start : start + min(4, local_experts)] += 1.0
    elif routing == "remote":
        # No route reaches this rank.
        scores[:, start : start + local_experts] = -1.0
    return scores.topk(top_k, dim=1).indices.to(torch.int32).contiguous()


@pytest.fixture(scope="module")
def ergo_weights():
    up, up_scale = _mxfp4(LOCAL_EXPERTS, INTER, HIDDEN, 1)
    down, down_scale = _mxfp4(LOCAL_EXPERTS, HIDDEN, INTER, 2)
    return up, down, up_scale, down_scale


def _selected(weight_dtype, hidden, intermediate, offsets_fit):
    return select_kernel(
        "moe",
        "relu2_routes",
        dense_format_signature(("x",), (torch.bfloat16,)),
        traits={
            "weight_dtype": weight_dtype,
            "hidden": hidden,
            "ispp": intermediate,
            "buffer_offsets_fit_int32": offsets_fit,
        },
    ).name


def test_selects_gluon_for_aligned_mxfp4_weights():
    assert _selected("mxfp4", HIDDEN, INTER, True) == "gluon_relu2_moe_routes_gfx950"
    assert _selected("mxfp4", 640, 384, True) == "gluon_relu2_moe_routes_gfx950"
    # BF16 weights, widths whose scale rows are not 4-byte aligned, and an x
    # past the buffer loads' 2 GiB keep the Triton kernel.
    assert _selected("unquant", HIDDEN, INTER, True) == "triton_relu2_moe_routes"
    assert _selected("mxfp4", 96, 64, True) == "triton_relu2_moe_routes"
    assert _selected("mxfp4", HIDDEN, INTER, False) == "triton_relu2_moe_routes"


@pytest.mark.parametrize("routing", ["uniform", "clustered", "remote"])
@pytest.mark.parametrize("tokens", TOKENS)
def test_ergo_rank_matches_triton_bitwise(ergo_weights, tokens, routing):
    up, down, up_scale, down_scale = ergo_weights
    ids = _ids(tokens, GLOBAL_EXPERTS, TOP_K, START, LOCAL_EXPERTS, tokens, routing)
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for output_dtype in (torch.bfloat16, torch.float32):
        actual = relu2_moe_routes(
            x,
            ids,
            START,
            up,
            down,
            up_scale,
            down_scale,
            num_experts=GLOBAL_EXPERTS,
            output_dtype=output_dtype,
        )
        expected = triton_relu2_moe_routes(
            x,
            ids,
            START,
            up,
            down,
            up_scale,
            down_scale,
            output_dtype,
            num_experts=GLOBAL_EXPERTS,
        )
        assert actual.dtype == output_dtype
        assert torch.equal(actual, expected)
        if routing == "remote":
            assert not actual.any()


@pytest.mark.parametrize("tokens", [7, 56])
def test_ergo_rank_matches_torch(ergo_weights, tokens):
    up, down, up_scale, down_scale = ergo_weights
    ids = _ids(tokens, GLOBAL_EXPERTS, TOP_K, START, LOCAL_EXPERTS, 7, "uniform")
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    actual = relu2_moe_routes(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=GLOBAL_EXPERTS,
        output_dtype=torch.bfloat16,
    )
    reference = torch.zeros(tokens, TOP_K, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for expert in (ids - START).unique().tolist():
        if not 0 <= expert < LOCAL_EXPERTS:
            continue
        rows, slots = torch.where(ids == expert + START)
        up_ref = _dequantize(up[expert], up_scale[expert])
        down_ref = _dequantize(down[expert], down_scale[expert])
        activated = F.linear(x[rows], up_ref).relu().square()
        reference[rows, slots] = F.linear(activated, down_ref)
    reference = reference.flatten(0, 1)
    torch.testing.assert_close(
        actual,
        reference,
        atol=5e-3 * reference.abs().max().item(),
        rtol=8e-3,
    )


@pytest.mark.parametrize(
    "global_experts, tokens",
    [(256, 384), (256, 385), (256, 512), (256, 513)]
    + [(128, 192), (128, 193), (128, 256), (128, 257)],
)
def test_row_tile_heights_match_triton_bitwise(ergo_weights, global_experts, tokens):
    # 16-row tiles while experts average at most 12 routes, 32-row tiles up to
    # 16, then 64-row tiles: each pair straddles a change.
    up, down, up_scale, down_scale = ergo_weights
    ids = _ids(tokens, global_experts, TOP_K, START, LOCAL_EXPERTS, 5, "clustered")
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    actual = relu2_moe_routes(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=global_experts,
        output_dtype=torch.bfloat16,
    )
    expected = triton_relu2_moe_routes(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        torch.bfloat16,
        num_experts=global_experts,
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("routing", ["uniform", "clustered"])
def test_prefill_row_tiles_match_triton_bitwise(ergo_weights, routing):
    # 600 tokens of top-8 are 4800 routes: 64-row tiles on the 32x32 MFMA.
    up, down, up_scale, down_scale = ergo_weights
    ids = _ids(600, GLOBAL_EXPERTS, TOP_K, START, LOCAL_EXPERTS, 3, routing)
    x = torch.randn(600, HIDDEN, device="cuda", dtype=torch.bfloat16)
    actual = relu2_moe_routes(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=GLOBAL_EXPERTS,
        output_dtype=torch.float32,
    )
    expected = triton_relu2_moe_routes(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        torch.float32,
        num_experts=GLOBAL_EXPERTS,
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "tokens, num_experts",
    [(0, 6), (1, 6), (5, 6), (19, 6), (131, 64), (131, 28), (131, 6), (1400, 6)],
)
@pytest.mark.parametrize("hidden, intermediate", [(256, 128), (640, 384)])
def test_small_shapes_match_triton_bitwise(
    tokens, num_experts, ids_dtype, hidden, intermediate
):
    # num_experts sets the tile height (131 tokens: 16 rows at 64, 32 at 28, 64 at 6);
    # 16- and 32-row tiles' K blocks leave partial or 128-wide tails at these widths.
    experts, top_k, start = 3, 3, 2
    up, up_scale = _mxfp4(experts, intermediate, hidden, 3)
    down, down_scale = _mxfp4(experts, hidden, intermediate, 4)
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, hidden, device="cuda", generator=gen).bfloat16()
    ids = torch.randint(
        experts + start + 1, (tokens, top_k), device="cuda", generator=gen
    ).to(ids_dtype)
    for output_dtype in (torch.bfloat16, torch.float32):
        actual = relu2_moe_routes(
            x,
            ids,
            start,
            up,
            down,
            up_scale,
            down_scale,
            num_experts=num_experts,
            output_dtype=output_dtype,
        )
        expected = triton_relu2_moe_routes(
            x,
            ids,
            start,
            up,
            down,
            up_scale,
            down_scale,
            output_dtype,
            num_experts=num_experts,
        )
        assert actual.shape == (tokens * top_k, hidden)
        assert torch.equal(actual, expected)


def test_expert_weight_offsets_above_int32():
    # 16 MiB of packed bytes an expert puts expert 128 at byte 2^31 in both
    # projections.
    experts = 129
    if torch.cuda.mem_get_info()[0] < experts * (2 << 24) + (1 << 30):
        pytest.skip("Large expert offsets need 4 GiB of packed weights")
    up = torch.empty(experts, INTER, HIDDEN // 2, dtype=torch.uint8, device="cuda")
    down = torch.empty(experts, HIDDEN, INTER // 2, dtype=torch.uint8, device="cuda")
    up_scale = torch.empty(
        experts, INTER, HIDDEN // 32, dtype=torch.uint8, device="cuda"
    )
    down_scale = torch.empty(
        experts, HIDDEN, INTER // 32, dtype=torch.uint8, device="cuda"
    )
    last_up, last_up_scale = _mxfp4(1, INTER, HIDDEN, 5)
    last_down, last_down_scale = _mxfp4(1, HIDDEN, INTER, 6)
    up[-1], up_scale[-1] = last_up[0], last_up_scale[0]
    down[-1], down_scale[-1] = last_down[0], last_down_scale[0]
    x = torch.randn(3, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ids = torch.full((3, 2), experts - 1, device="cuda", dtype=torch.int32)
    actual = relu2_moe_routes(
        x,
        ids,
        0,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=experts,
        output_dtype=torch.float32,
    )
    activated = F.linear(x, _dequantize(up[-1], up_scale[-1])).relu().square()
    reference = F.linear(activated, _dequantize(down[-1], down_scale[-1])).float()
    torch.testing.assert_close(
        actual,
        reference.repeat_interleave(2, 0),
        atol=5e-3 * reference.abs().max().item(),
        rtol=8e-3,
    )


def test_intermediate_past_2gib_matches_triton_bitwise():
    # 40000 tokens of top-8, all local: the BF16 intermediate [routes, 4096]
    # spans 2.6 GB, and its last tiles start past 2 GiB.
    tokens, experts, hidden = 40000, 32, 128
    if torch.cuda.mem_get_info()[0] < 8 << 30:
        pytest.skip("An intermediate past 2 GiB needs 8 GiB of free memory")
    up, up_scale = _mxfp4(experts, INTER, hidden, 7)
    down, down_scale = _mxfp4(experts, hidden, INTER, 8)
    gen = torch.Generator(device="cuda").manual_seed(9)
    scores = torch.rand(tokens, experts, generator=gen, device="cuda")
    ids = scores.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()
    x = torch.randn(tokens, hidden, device="cuda", generator=gen).bfloat16()
    actual = relu2_moe_routes(
        x,
        ids,
        0,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=experts,
        output_dtype=torch.bfloat16,
    )
    expected = triton_relu2_moe_routes(
        x, ids, 0, up, down, up_scale, down_scale, torch.bfloat16, num_experts=experts
    )
    assert torch.equal(actual, expected)


def test_output_past_2gib_matches_triton_bitwise():
    # 16385 tokens of top-8 make a 2 GiB + 128 KiB output: the last token's
    # rows (one local, the rest zeroed by the plan) lie past 2 GiB.
    tokens = (1 << 31) // (TOP_K * HIDDEN * 2) + 1
    if torch.cuda.mem_get_info()[0] < 4 << 30:
        pytest.skip("An output past 2 GiB needs 4 GiB of free memory")
    up, up_scale = _mxfp4(1, 128, HIDDEN, 12)
    down, down_scale = _mxfp4(1, HIDDEN, 128, 13)
    x = torch.zeros(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    x[-1] = torch.randn(HIDDEN, device="cuda")
    ids = torch.ones(tokens, TOP_K, device="cuda", dtype=torch.int32)
    ids[-1, -1] = 0
    actual = launch_gluon_relu2_moe_routes_gfx950(
        x, ids, 0, up, down, up_scale, down_scale, torch.bfloat16, num_experts=2
    )
    expected = triton_relu2_moe_routes(
        x[-1:],
        ids[-1:],
        0,
        up,
        down,
        up_scale,
        down_scale,
        torch.bfloat16,
        num_experts=2,
    )
    assert torch.equal(actual[-TOP_K:], expected)
    assert not actual[:-TOP_K].any()


def test_input_of_2gib_routes_through_the_op():
    # The Gluon launcher rejects an x of 2 GiB (32-bit copy offsets), so the op
    # takes another kernel; only the last token routes to the local expert.
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("An input of 2 GiB needs 6 GiB of free memory")
    up, up_scale = _mxfp4(1, 128, HIDDEN, 10)
    down, down_scale = _mxfp4(1, HIDDEN, 128, 11)
    x = torch.zeros((1 << 30) // HIDDEN, HIDDEN, device="cuda", dtype=torch.bfloat16)
    x[-1] = torch.randn(HIDDEN, device="cuda")
    ids = torch.ones(x.size(0), 1, device="cuda", dtype=torch.int32)
    ids[-1] = 0
    actual = relu2_moe_routes(
        x,
        ids,
        0,
        up,
        down,
        up_scale,
        down_scale,
        num_experts=2,
        output_dtype=torch.bfloat16,
    )
    activated = F.linear(x[-1:], _dequantize(up[0], up_scale[0])).relu().square()
    reference = F.linear(activated, _dequantize(down[0], down_scale[0]))
    torch.testing.assert_close(
        actual[-1:], reference, atol=5e-3 * reference.abs().max().item(), rtol=8e-3
    )
    assert not actual[:-1].any()
    with pytest.raises(ValueError, match="smaller than 2 GiB"):
        launch_gluon_relu2_moe_routes_gfx950(
            x, ids, 0, up, down, up_scale, down_scale, torch.bfloat16, num_experts=2
        )


def test_no_recompile_across_row_counts(ergo_weights):
    up, down, up_scale, down_scale = ergo_weights

    def run(tokens):
        ids = _ids(tokens, GLOBAL_EXPERTS, TOP_K, START, LOCAL_EXPERTS, 9, "uniform")
        x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        relu2_moe_routes(
            x,
            ids,
            START,
            up,
            down,
            up_scale,
            down_scale,
            num_experts=GLOBAL_EXPERTS,
            output_dtype=x.dtype,
        )

    # The projections specialize on the row-tile height only (16 rows up to 12
    # routes an expert on average, 32 up to 16), not on the route count.
    run(1)
    run(2)
    run(447)
    run(448)
    with assert_no_triton_compile(
        gluon_relu2_moe_routes_gfx950, gluon_relu2_moe_routes_plan_gfx950
    ):
        for tokens in TOKENS:
            run(tokens)
