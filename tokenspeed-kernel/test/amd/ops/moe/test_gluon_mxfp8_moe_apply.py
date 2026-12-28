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

"""MXFP8 routed experts on gfx950: plan selection for TP- and EP-sharded
experts, the gate/up row layout, and each rank's partial against a
dequantized reference: on CPU through the torch routes, on gfx950 through
the Gluon routes."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.moe import mxfp8_moe_rank_partial
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.moe.block_scaled import (
    block_scaled_moe_routes,
    block_scaled_moe_routes_plan,
)
from tokenspeed_kernel.ops.moe.gluon import _prepare_gluon_mxfp8_moe, tile_w13
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.selection import NoKernelFoundError
from torch import nn
from utils import assert_no_triton_compile, is_cdna4, recorded_triton_launches

GLUON_MXFP8_APPLY = "gluon_mxfp8_precomputed_moe_apply"
gfx950 = pytest.mark.skipif(not is_cdna4(), reason="AMD CDNA4 is required")


def _moe_plan(
    *,
    ep_size: int,
    ispp: int,
    hidden: int,
    num_experts: int,
    top_k: int,
    block: tuple[int, int] | None = (1, 32),
) -> dict:
    """The plan for MXFP8 SiLU experts with precomputed routes."""
    return moe_plan(
        "fp8",
        input_dtype=torch.bfloat16,
        activation="silu",
        a2a_backend="none",
        ep_size=ep_size,
        ispp=ispp,
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fp8_scale_block_shape=block,
        internal_activation_dtype="input",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )


def _plan(platform, **kwargs) -> dict:
    """``_moe_plan`` selected for ``platform``."""
    previous = Platform.get()
    Platform.override(platform)
    try:
        return _moe_plan(**kwargs)
    finally:
        Platform.override(previous)


class _Experts(nn.Module):
    """A rank's experts as ``MoELayer`` holds them after loading."""

    def __init__(self, w13, s13, w2, s2, *, num_experts: int, ep_rank: int):
        super().__init__()
        self.w13_weight = nn.Parameter(w13, requires_grad=False)
        self.w13_weight_scale_inv = nn.Parameter(s13, requires_grad=False)
        self.w2_weight = nn.Parameter(w2, requires_grad=False)
        self.w2_weight_scale_inv = nn.Parameter(s2, requires_grad=False)
        self.num_experts = num_experts
        self.num_local_experts = w13.shape[0]
        self.ep_rank = ep_rank


def _quantize(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint MXFP8: E4M3 codes and UE8M0 [1, 32] scale bytes."""
    codes, exponents = quantize_fp8_ue8m0_groups(values, 32, min_amax=1e-30)
    return codes, exponents.to(torch.uint8)


def _checkpoint(experts: int, hidden: int, intermediate: int, device, generator):
    """Gate, up and down projections of every expert in checkpoint layout."""

    def projection(rows, width):
        values = torch.randn(
            (experts, rows, width), generator=generator, device=device
        ) / (width**0.5)
        return _quantize(values)

    return (
        projection(intermediate, hidden),
        projection(intermediate, hidden),
        projection(hidden, intermediate),
    )


def _rank_shard(checkpoint, *, experts: slice, columns: slice):
    """A rank's ``(gate, up, down)`` shard: its experts and intermediate
    columns. ``columns`` counts elements. The down scales follow in groups."""
    gate, up, down = checkpoint
    groups = slice(columns.start // 32, columns.stop // 32)
    return (
        tuple(t[experts, columns] for t in gate),
        tuple(t[experts, columns] for t in up),
        (down[0][experts, :, columns], down[1][experts, :, groups]),
    )


def _rank_experts(shard, *, num_experts: int, ep_rank: int) -> _Experts:
    """The shard as the expert loader stores it: gate rows over up rows."""
    gate, up, down = shard
    return _Experts(
        torch.cat((gate[0], up[0]), dim=1),
        torch.cat((gate[1], up[1]), dim=1),
        down[0].contiguous(),
        down[1].contiguous(),
        num_experts=num_experts,
        ep_rank=ep_rank,
    )


def _routing(tokens, experts, top_k, device, generator):
    scores = torch.rand((tokens, experts), generator=generator, device=device)
    ids = scores.topk(top_k, dim=1).indices.to(torch.int32)
    weights = torch.rand((tokens, top_k), generator=generator, device=device) * 2.5
    return weights, ids


def _apply(plan, experts: _Experts, x, weights, ids, defer_topk_reduce=False):
    return moe_apply(
        plan,
        x,
        experts,
        None,
        topk_weights=weights,
        topk_ids=ids,
        defer_topk_reduce=defer_topk_reduce,
        routing_staged=False,
    )


def _slot_sum(rows, tokens, top_k):
    """The FP32 slot-order sum of token-order rows from +0.0, rounded once."""
    total = rows.new_zeros((tokens, rows.shape[1]), dtype=torch.float32)
    for slot in range(top_k):
        total += rows[slot::top_k].float()
    return total.bfloat16()


@pytest.mark.parametrize(
    "ep_size,ispp", [(1, 256), (8, 2048), (4, 1024)], ids=["tp8", "ep8", "tp2-ep4"]
)
def test_gfx950_plans_mxfp8_experts_on_the_gluon_apply(mi350_platform, ep_size, ispp):
    plan = _plan(
        mi350_platform,
        ep_size=ep_size,
        ispp=ispp,
        hidden=6144,
        num_experts=256,
        top_k=8,
    )
    assert plan["apply_kernel_name"] == GLUON_MXFP8_APPLY
    assert plan["weight_preprocessor"] is _prepare_gluon_mxfp8_moe
    # The caller routes (sigmoid + bias, top-8, routed scale) and reduces.
    assert not plan["support_routing"] and plan["supports_precomputed_topk"]
    assert not plan["supports_deferred_finalize"]
    assert plan["supports_defer_topk_reduce"]
    assert plan["supports_mixed_tp_ep"]


def test_omitted_scale_block_uses_legacy_fp8_on_gfx950(mi350_platform):
    shape = dict(ep_size=1, hidden=6144, ispp=512, num_experts=256, top_k=8)
    explicit = _plan(mi350_platform, block=(128, 128), **shape)
    omitted = _plan(mi350_platform, block=None, **shape)
    assert explicit["apply_kernel_name"] in {
        "gluon_fp8_block_precomputed_moe_apply",
        "triton_fp8_block_precomputed_moe_apply",
    }
    assert omitted["apply_kernel_name"] == explicit["apply_kernel_name"]


def test_nvidia_mxfp8_apply_selection(b300_platform):
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer MoE kernels are registered only on NVIDIA")
    try:
        from flashinfer import block_scale_interleave  # noqa: F401
        from flashinfer.fused_moe.core import (  # noqa: F401
            get_w2_permute_indices_with_cache,
        )
    except ImportError as exc:
        pytest.skip(f"FlashInfer TRT-LLM MXFP8 backend is unavailable: {exc}")
    shape = dict(ep_size=1, hidden=6144, ispp=256, num_experts=256, top_k=8)
    assert _plan(b300_platform, **shape)["apply_kernel_name"] == (
        "flashinfer_trtllm_mxfp8_moe_apply"
    )


def test_routing_rejects_route_count_beyond_int32():
    from tokenspeed_kernel.ops.moe._triton.block_scaled import _routed_quantized_input
    from tokenspeed_kernel.ops.moe._triton.common import _routing

    ids = torch.empty(1, device="meta", dtype=torch.int32).expand(2**31, 1)
    x = torch.empty((1, 32), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Route count exceeds the int32"):
        _routing(ids, 1, expert_start=0)
    with pytest.raises(ValueError, match="Route count exceeds the int32"):
        _routed_quantized_input(x, ids, 1, expert_start=0, fmt="mxfp8", dequant=None)


@pytest.mark.parametrize(
    "hidden,ispp,width",
    [(6145, 256, "hidden"), (6144, 240, "intermediate")],
)
def test_mxfp8_plans_reject_partial_scale_groups(
    mi350_platform, b300_platform, hidden, ispp, width
):
    shape = dict(ep_size=1, ispp=ispp, hidden=hidden, num_experts=256, top_k=8)
    message = f"MXFP8 {width} width must be a multiple of 32"
    with pytest.raises(ValueError, match=message):
        _plan(mi350_platform, **shape)
    with pytest.raises(NoKernelFoundError):
        _plan(b300_platform, **shape)
    with pytest.raises(ValueError, match=message):
        block_scaled_moe_routes_plan(
            formats=("mxfp8", "mxfp8"),
            hidden=hidden,
            intermediate=ispp,
            device=torch.device("cpu"),
            solution="torch",
        )


def test_weight_preparation_interleaves_gate_up_rows_with_their_scales(
    mi350_platform,
):
    generator = torch.Generator().manual_seed(3)
    checkpoint = _checkpoint(2, 64, 64, "cpu", generator)
    shard = _rank_shard(checkpoint, experts=slice(0, 2), columns=slice(0, 64))
    experts = _rank_experts(shard, num_experts=2, ep_rank=0)
    down = (experts.w2_weight.clone(), experts.w2_weight_scale_inv.clone())
    plan = _plan(mi350_platform, ep_size=1, ispp=64, hidden=64, num_experts=2, top_k=1)
    moe_process_weights(plan, experts)

    gate, up, _ = shard
    for stored, (gate_part, up_part) in (
        (experts.w13_weight, (gate[0], up[0])),
        (experts.w13_weight_scale_inv, (gate[1], up[1])),
    ):
        assert stored.view(torch.uint8)[:, 0::2].equal(gate_part.view(torch.uint8))
        assert stored.view(torch.uint8)[:, 1::2].equal(up_part.view(torch.uint8))
    assert experts.w2_weight.view(torch.uint8).equal(down[0].view(torch.uint8))
    assert experts.w2_weight_scale_inv.equal(down[1])


def test_weight_preparation_refuses_fp32_scales(mi350_platform):
    generator = torch.Generator().manual_seed(3)
    shard = _rank_shard(
        _checkpoint(2, 64, 64, "cpu", generator),
        experts=slice(0, 2),
        columns=slice(0, 64),
    )
    fp32 = tuple((w, s.view(torch.float8_e8m0fnu).float()) for w, s in shard)
    experts = _rank_experts(fp32, num_experts=2, ep_rank=0)
    plan = _plan(mi350_platform, ep_size=1, ispp=64, hidden=64, num_experts=2, top_k=1)
    with pytest.raises(ValueError, match="UE8M0"):
        moe_process_weights(plan, experts)


# (MoE TP size, EP size): every rank's partial of a 4-expert, 64-wide set.
@pytest.mark.parametrize(
    "tp_size,ep_size", [(1, 1), (2, 1), (1, 2), (2, 2)], ids=lambda v: str(v)
)
def test_rank_partials_match_the_dequantized_reference(
    mi350_platform, monkeypatch, tp_size, ep_size
):
    monkeypatch.setattr(Platform, "_instance", mi350_platform)
    generator = torch.Generator().manual_seed(11)
    experts, hidden, intermediate, top_k, tokens = 4, 64, 64, 2, 5
    checkpoint = _checkpoint(experts, hidden, intermediate, "cpu", generator)
    x = torch.randn((tokens, hidden), generator=generator).bfloat16()
    weights, ids = _routing(tokens, experts, top_k, "cpu", generator)
    local, ispp = experts // ep_size, intermediate // tp_size
    for ep_rank in range(ep_size):
        for tp_rank in range(tp_size):
            shard = _rank_shard(
                checkpoint,
                experts=slice(ep_rank * local, (ep_rank + 1) * local),
                columns=slice(tp_rank * ispp, (tp_rank + 1) * ispp),
            )
            rank = _rank_experts(shard, num_experts=experts, ep_rank=ep_rank)
            plan = _plan(
                mi350_platform,
                ep_size=ep_size,
                ispp=ispp,
                hidden=hidden,
                num_experts=experts,
                top_k=top_k,
            )
            moe_process_weights(plan, rank)
            partial = _apply(plan, rank, x, weights, ids)
            expected = mxfp8_moe_rank_partial(
                x, *shard, weights, ids, first_expert=ep_rank * local
            )
            assert partial.dtype == torch.bfloat16
            torch.testing.assert_close(partial, expected, rtol=2**-7, atol=1e-6)
            rows = _apply(plan, rank, x, weights, ids, defer_topk_reduce=True)
            assert rows.shape == (tokens * top_k, hidden)
            assert _slot_sum(rows, tokens, top_k).equal(partial)
            remote = (ids.flatten() // local) != ep_rank
            assert not rows[remote].any()
            # A rank without tokens (attention DP) still returns its rows.
            empty = _apply(plan, rank, x[:0], weights[:0], ids[:0])
            expected_empty = mxfp8_moe_rank_partial(
                x[:0], *shard, weights[:0], ids[:0], first_expert=ep_rank * local
            )
            assert empty.shape == (0, hidden)
            torch.testing.assert_close(empty, expected_empty, rtol=0, atol=0)


def test_w13_tiles_hold_their_column_blocks_one_after_the_other():
    codes = torch.arange(2 * 128 * 512, dtype=torch.int32).remainder(251)
    codes = codes.to(torch.uint8).view(2, 128, 512)
    scales = torch.arange(2 * 128 * 16, dtype=torch.int32).remainder(241)
    scales = scales.to(torch.uint8).view(2, 128, 16)
    for source, block in ((codes.view(torch.float8_e4m3fn), 256), (scales, 8)):
        tiled = source.clone()
        tile_w13(tiled)
        flat = tiled.view(torch.uint8).view(2, 2, 2, 64, block)
        rows = source.view(torch.uint8)
        for expert in range(2):
            for tile in range(2):
                for column in range(2):
                    expected = rows[expert, tile * 64 : (tile + 1) * 64]
                    expected = expected[:, column * block : (column + 1) * block]
                    assert flat[expert, tile, column].equal(expected)


def _gate_up_pairs(gate, up):
    """Adjacent gate/up rows in K-major order, as the Triton routes read them."""
    return torch.stack((gate.view(torch.uint8), up.view(torch.uint8)), 2).flatten(1, 2)


def _gpu_rank(experts, local, hidden, ispp, ep_rank, generator):
    """A rank's shard drawn directly (``_rank_shard``'s layout is checked on
    CPU), prepared on the GPU."""
    shard = _checkpoint(local, hidden, ispp, "cuda", generator)
    rank = _rank_experts(shard, num_experts=experts, ep_rank=ep_rank)
    plan = _moe_plan(
        ep_size=experts // local,
        ispp=ispp,
        hidden=hidden,
        num_experts=experts,
        top_k=8,
    )
    assert plan["apply_kernel_name"] == GLUON_MXFP8_APPLY
    moe_process_weights(plan, rank)
    return shard, rank, plan


def _assert_matches_reference(actual, expected):
    """FP32 sums in another order can move a BF16 SwiGLU value by one ulp,
    which can move an MXFP8 code of the second input by one step."""
    error = (actual.float() - expected.float()).norm(dim=1)
    scale = expected.float().norm(dim=1).clamp_min(1e-30)
    assert (error / scale).max() <= 2**-5
    assert error.norm() <= 2**-7 * scale.norm()


@gfx950
@pytest.mark.parametrize(
    "experts,local,ep_rank,hidden,ispp",
    [
        (16, 8, 1, 256, 256),
        (16, 8, 1, 512, 96),
        (256, 256, 0, 6144, 256),
        (256, 32, 5, 6144, 2048),
    ],
    ids=["h256-ep2", "h512-i96", "h6144-tp8", "h6144-ep8"],
)
# Decode, MTP verify, a partial row tile, both sides of the prefill tile
# switch at 1024 rows, and a 2048-token prefill chunk.
@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 1023, 1024, 2048])
def test_gfx950_partials_match_triton_routes_and_reference(
    experts, local, ep_rank, hidden, ispp, tokens
):
    generator = torch.Generator(device="cuda").manual_seed(5)
    shard, rank, plan = _gpu_rank(experts, local, hidden, ispp, ep_rank, generator)
    assert plan["block_scaled_routes"].kernel.name == (
        "gluon_block_scaled_moe_routes_gfx950"
    )
    # 2 * 96 gate/up rows end inside a 128-row output block, so they stay untiled.
    if ispp != 96:
        assert plan["block_scaled_routes"].w13_tiled
    x = torch.randn((tokens, hidden), generator=generator, device="cuda").bfloat16()
    weights, ids = _routing(tokens, experts, 8, "cuda", generator)
    actual = _apply(plan, rank, x, weights, ids)

    if tokens == 1024:
        repeated = _apply(plan, rank, x, weights, ids)
        smaller = _apply(plan, rank, x[:-1], weights[:-1], ids[:-1])
        assert actual.view(torch.int16).equal(repeated.view(torch.int16))
        # 1023 rows take the BF16 MFMA path, 1024 rows scaled MFMA.
        _assert_matches_reference(actual[:-1], smaller)

    # Compare the two GEMM implementations with the same rounding boundaries.
    gate, up, _ = shard
    triton = block_scaled_moe_routes(
        block_scaled_moe_routes_plan(
            formats=("mxfp8", "mxfp8"),
            hidden=hidden,
            intermediate=ispp,
            device=x.device,
            solution="triton",
        ),
        x,
        _gate_up_pairs(gate[0], up[0]).view(torch.float8_e4m3fn),
        _gate_up_pairs(gate[1], up[1]),
        None,
        None,
        rank.w2_weight,
        rank.w2_weight_scale_inv,
        None,
        None,
        weights,
        ids,
        experts=experts,
        expert_start=ep_rank * local,
        gate_cap=0.0,
        up_cap=0.0,
        zero_remote_routes=False,
        fold_slots=True,
        fold_into=None,
    ).squeeze(1)
    if tokens < 1024:
        assert actual.view(torch.int16).equal(triton.view(torch.int16))
    else:
        _assert_matches_reference(actual, triton)
    expected = mxfp8_moe_rank_partial(
        x, *shard, weights, ids, first_expert=ep_rank * local
    )
    _assert_matches_reference(actual, expected)


@gfx950
@pytest.mark.parametrize(
    "local,ep_rank,ispp", [(256, 0, 256), (32, 5, 2048)], ids=["tp8", "ep8"]
)
def test_gfx950_deferred_slot_rows_fold_to_the_partial(local, ep_rank, ispp):
    """Every decode row count, one fold launch less, bit for bit."""
    generator = torch.Generator(device="cuda").manual_seed(17)
    _, rank, plan = _gpu_rank(256, local, 6144, ispp, ep_rank, generator)
    for tokens in range(1, 129):
        x = torch.randn((tokens, 6144), generator=generator, device="cuda").bfloat16()
        weights, ids = _routing(tokens, 256, 8, "cuda", generator)
        with recorded_triton_launches() as folded:
            partial = _apply(plan, rank, x, weights, ids)
        with recorded_triton_launches() as deferred:
            rows = _apply(plan, rank, x, weights, ids, defer_topk_reduce=True)
        assert folded == [*deferred, "_fold_routes_kernel"]
        total = _slot_sum(rows, tokens, 8)
        assert total.view(torch.int16).equal(partial.view(torch.int16)), tokens


@gfx950
@pytest.mark.parametrize(
    "local,ep_rank,ispp", [(256, 0, 256), (32, 5, 2048)], ids=["tp8", "ep8"]
)
def test_gfx950_deferred_slot_rows_zero_the_masked_slots(local, ep_rank, ispp):
    """No expert writes a masked slot's row, on a rank with every expert too."""
    generator = torch.Generator(device="cuda").manual_seed(18)
    _, rank, plan = _gpu_rank(256, local, 6144, ispp, ep_rank, generator)
    for tokens in (1, 5, 64, 128):
        x = torch.randn((tokens, 6144), generator=generator, device="cuda").bfloat16()
        weights, ids = _routing(tokens, 256, 8, "cuda", generator)
        ids[::2, 3] = -1
        ids[-1] = -1
        partial = _apply(plan, rank, x, weights, ids)
        # The allocator hands these NaN blocks to the output.
        stale = [x.new_full((tokens * 8, 6144), torch.nan) for _ in range(4)]
        del stale
        rows = _apply(plan, rank, x, weights, ids, defer_topk_reduce=True)
        assert not rows[ids.flatten() < 0].any(), tokens
        total = _slot_sum(rows, tokens, 8)
        assert total.view(torch.int16).equal(partial.view(torch.int16)), tokens


def _served_matmuls(rows, mm, matmul_type):
    """The GEMMs of ``_block_scaled_route_matmuls`` for a bank that has not
    been timed."""
    tiles = (64, 128, 128) if rows >= 1024 else (16, 64, 256)
    if 512 <= rows < 1024:
        tiles = (32, 128, 128)
    kernel = mm.gluon_block_scaled_moe_routes_mm_gfx950
    options = mm.GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS
    return (
        matmul_type(kernel, tiles, {**options, "W_TILED": True}),
        matmul_type(kernel, tiles, {**options, "W_TILED": False}),
        rows < 1024,
    )


@gfx950
@pytest.mark.parametrize("routing", ["uniform", "one-expert"])
def test_gfx950_timed_bank_kernels_keep_the_bits(monkeypatch, routing):
    from tokenspeed_kernel.ops.moe import gluon
    from tokenspeed_kernel_amd.ops.gfx950.moe import block_scaled as mm

    generator = torch.Generator(device="cuda").manual_seed(31)
    _, rank, plan = _gpu_rank(256, 256, 6144, 256, 0, generator)
    select = gluon._block_scaled_route_matmuls
    kernels = set()
    # Every decode row count and one on each side, both sides of the prefill
    # switches, and chunks with and without a partial tail.
    chunks = (2047, 2048, 2049, 2560, 4095, 4096, 4097, 5376, 7192, 8192)
    for rows in (*range(3, 258), *chunks):
        x = torch.randn((rows, 6144), generator=generator, device="cuda").bfloat16()
        weights, ids = _routing(rows, 256, 8, "cuda", generator)
        if routing == "one-expert":
            # One full expert, seven that fill in part, 248 empty.
            ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(rows, 1)
            ids[rows // 2 :, 1:] = 0
        with monkeypatch.context() as patch:
            patch.setattr(
                gluon,
                "_block_scaled_route_matmuls",
                lambda rows, *_: _served_matmuls(rows, mm, gluon.ExpertMatmul),
            )
            expected = _apply(plan, rank, x, weights, ids)
        actual = _apply(plan, rank, x, weights, ids)
        assert actual.view(torch.int16).equal(expected.view(torch.int16)), rows
        w13, w2, _ = select(rows, ("mxfp8", "mxfp8"), True, True)
        kernels |= {("w13", w13.kernel), ("w2", w2.kernel)}
    assert kernels == {
        (projection, kernel)
        for projection in ("w13", "w2")
        for kernel in (
            mm.gluon_block_scaled_moe_routes_mm_gfx950,
            mm.gluon_mxfp8_moe_routes_decode_mm_gfx950,
            mm.gluon_mxfp8_moe_routes_prefill_mm_gfx950,
        )
    }
    general = mm.gluon_block_scaled_moe_routes_mm_gfx950
    decode = mm.gluon_mxfp8_moe_routes_decode_mm_gfx950
    for rows, expected in (
        (3, (general, general)),
        (4, (general, decode)),
        (11, (general, decode)),
        (12, (decode, decode)),
        (256, (decode, decode)),
        (257, (general, general)),
    ):
        w13, w2, _ = select(rows, ("mxfp8", "mxfp8"), True, True)
        assert (w13.kernel, w2.kernel) == expected, rows


@gfx950
@pytest.mark.parametrize(
    ("experts", "local", "hidden", "ispp", "top_k"),
    [
        pytest.param(16, 16, 768, 512, 2, id="two-routes"),
        pytest.param(256, 256, 6144, 256, 8, id="timed"),
        pytest.param(16, 16, 512, 512, 8, id="tiled"),
        pytest.param(16, 4, 160, 64, 8, id="ep-untiled"),
    ],
)
def test_gfx950_startup_compiles_every_row_class(experts, local, hidden, ispp, top_k):
    from tokenspeed_kernel.ops.moe._triton.block_scaled import (
        _route_and_block_quantize,
        _swiglu_quantize,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.moe import block_scaled as mm

    generator = torch.Generator(device="cuda").manual_seed(32)
    _, rank, plan = _gpu_rank(experts, local, hidden, ispp, 0, generator)
    x = torch.randn((8192, hidden), generator=generator, device="cuda").bfloat16()
    weights, ids = _routing(8192, experts, top_k, "cuda", generator)

    def run(rows):
        _apply(plan, rank, x[:rows], weights[:rows], ids[:rows])

    # A small forward first must not hide the classes above it.
    with kernel_warmup(enabled=True, decode_bounds=None):
        run(24)
        run(8192)
    edges = (4, 12, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    with assert_no_triton_compile(
        _route_and_block_quantize,
        _swiglu_quantize,
        mm.gluon_block_scaled_moe_routes_mm_gfx950,
        mm.gluon_mxfp8_moe_routes_decode_mm_gfx950,
        mm.gluon_mxfp8_moe_routes_prefill_mm_gfx950,
    ):
        for rows in (1, *(edge + step for edge in edges for step in (-1, 0, 1))):
            run(rows)


@pytest.mark.skipif(not is_cdna4(), reason="the rule loads with the AMD kernels")
def test_untimed_banks_keep_the_shared_gemm():
    from tokenspeed_kernel.ops.moe import gluon
    from tokenspeed_kernel_amd.ops.gfx950.moe import block_scaled as mm

    for formats in (("mxfp8", "mxfp8"), ("nvfp4", "nvfp4")):
        for rows in (1, 64, 128, 512, 2048, 4096, 65536):
            w13, w2, _ = gluon._block_scaled_route_matmuls(rows, formats, False, False)
            assert w13 == w2
            assert w13.kernel is mm.gluon_block_scaled_moe_routes_mm_gfx950


@gfx950
def test_gfx950_graph_replay_reads_new_tokens_and_routes():
    generator = torch.Generator(device="cuda").manual_seed(9)
    _, rank, plan = _gpu_rank(256, 256, 6144, 256, 0, generator)
    x = torch.randn((16, 6144), generator=generator, device="cuda").bfloat16()
    weights, ids = _routing(16, 256, 8, "cuda", generator)
    _apply(plan, rank, x, weights, ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _apply(plan, rank, x, weights, ids)
    new_weights, new_ids = _routing(16, 256, 8, "cuda", generator)
    x.copy_(torch.randn(x.shape, generator=generator, device="cuda"))
    weights.copy_(new_weights)
    ids.copy_(new_ids)
    graph.replay()
    torch.testing.assert_close(
        captured, _apply(plan, rank, x, weights, ids), rtol=0, atol=0
    )


@gfx950
def test_gfx950_prefix_across_projection_and_quantizer_switches():
    generator = torch.Generator(device="cuda").manual_seed(56)
    _, rank, plan = _gpu_rank(16, 8, 128, 64, 1, generator)
    x = torch.randn((1025, 128), generator=generator, device="cuda").bfloat16()
    weights, ids = _routing(1025, 16, 8, "cuda", generator)
    outputs = [
        _apply(plan, rank, x[:rows], weights[:rows], ids[:rows]).view(torch.int16)
        for rows in (1023, 1024, 1025)
    ]
    # MXFP8 prefill takes scaled MFMA from 1024 rows: the prefix keeps its
    # bits within each path and its values across the switch.
    _assert_matches_reference(
        outputs[1][:1023].view(torch.bfloat16), outputs[0].view(torch.bfloat16)
    )
    assert outputs[1].equal(outputs[2][:1024])


@gfx950
def test_gfx950_apply_route_count_does_not_recompile():
    from tokenspeed_kernel.ops.moe._triton.block_scaled import (
        _fold_routes_kernel,
        _route_and_block_quantize,
        _swiglu_quantize,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.block_scaled import (
        gluon_block_scaled_moe_routes_mm_gfx950,
    )

    generator = torch.Generator(device="cuda").manual_seed(56)
    _, rank, plan = _gpu_rank(16, 4, 160, 64, 1, generator)
    x = torch.randn((1028, 160), generator=generator, device="cuda").bfloat16()
    weights, ids = _routing(1028, 16, 8, "cuda", generator)

    def run(rows):
        return _apply(plan, rank, x[:rows], weights[:rows], ids[:rows])

    # Each pair keeps the routing block and quantizer tile fixed.
    run(31)
    run(1025)
    with assert_no_triton_compile(
        _route_and_block_quantize,
        _swiglu_quantize,
        gluon_block_scaled_moe_routes_mm_gfx950,
        _fold_routes_kernel,
    ):
        for rows in (32, 33, 1026, 1027, 1028):
            run(rows)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gfx950)])
def test_mxfp8_exact_projection_rounding_and_remote_routes(
    mi350_platform, monkeypatch, device
):
    monkeypatch.setattr(Platform, "_instance", mi350_platform)
    x = torch.zeros((3, 64), device=device, dtype=torch.bfloat16)
    x[:, 0] = 1
    x[:, 32] = 2**-7
    gate = torch.zeros((2, 64, 64), device=device)
    up = torch.zeros_like(gate)
    down = torch.zeros_like(gate)
    gate[:, ::32, ::32] = 1
    up[:, ::32, 0] = 1
    down[0, :, 0] = 1
    down[0, 1, 32] = 1
    down[1, 1, 0] = -1
    gate_scales = torch.full((2, 64, 2), 127, device=device, dtype=torch.uint8)
    up_scales = torch.full_like(gate_scales, 127)
    down_scales = torch.full_like(gate_scales, 127)
    gate_scales[:, :, 1] = 126
    down_scales[0, 1, 1] = 117
    shard = (
        (gate.to(torch.float8_e4m3fn), gate_scales),
        (up.to(torch.float8_e4m3fn), up_scales),
        (down.to(torch.float8_e4m3fn), down_scales),
    )
    rank = _rank_experts(shard, num_experts=4, ep_rank=0)
    plan = _plan(mi350_platform, ep_size=2, ispp=64, hidden=64, num_experts=4, top_k=2)
    moe_process_weights(plan, rank)
    ids = torch.tensor([[0, 1], [0, 1], [2, 3]], device=device, dtype=torch.int32)
    weights = torch.tensor([[1.07, 1.07], [1.13, 1.13], [1.0, 1.0]], device=device)

    # The gate rounds 1 + 2^-8 to 1. Weight 1.07 brings the activation to
    # the E4M3 midpoint and rounds down. Weight 1.13 crosses the midpoint.
    # Column 1 cancels after the down projection rounds away its low term.
    expected = torch.zeros_like(x)
    expected[0] = 0.75
    expected[1] = 0.8125
    expected[:, 1] = 0
    actual = _apply(plan, rank, x, weights, ids)
    reference = mxfp8_moe_rank_partial(x, *shard, weights, ids, first_expert=0)
    assert actual.view(torch.int16).equal(expected.view(torch.int16))
    assert reference.view(torch.int16).equal(expected.view(torch.int16))


@gfx950
def test_route_table_access_beyond_int32_elements():
    from tokenspeed_kernel.ops.moe._triton.block_scaled import (
        _expert_mm,
        _launch_expert_mm,
    )
    from tokenspeed_kernel.ops.moe._triton.common import _routing
    from tokenspeed_kernel_amd.ops.gfx950.moe.block_scaled import (
        GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS,
        gluon_block_scaled_moe_routes_mm_gfx950,
        gluon_mxfp8_moe_routes_decode_mm_gfx950,
        gluon_mxfp8_moe_routes_prefill_mm_gfx950,
    )

    experts = 256
    last_expert = experts - 1
    route_count = 2**31 // last_expert + 1
    ids = torch.full((route_count,), -1, device="cuda", dtype=torch.int32)
    # The only local route writes one entry of the table.
    ids[1] = last_expert
    routes, counts = _routing(ids, experts, expert_start=0)
    assert routes[last_expert, 0].item() == 1
    assert counts[-1].item() == counts.sum().item() == 1

    served = GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS
    untiled = {**served, "W_TILED": False}
    for kernel, tiles, n, k, bf16_x, options in (
        (gluon_block_scaled_moe_routes_mm_gfx950, (16, 64, 128), 32, 32, True, served),
        (gluon_block_scaled_moe_routes_mm_gfx950, (16, 64, 128), 32, 32, False, served),
        (_expert_mm, (16, 64, 128), 32, 32, False, {}),
        (
            gluon_mxfp8_moe_routes_decode_mm_gfx950,
            (16, 64, 256),
            128,
            256,
            True,
            untiled,
        ),
        (
            gluon_mxfp8_moe_routes_prefill_mm_gfx950,
            (128, 128, 128),
            128,
            128,
            False,
            untiled,
        ),
    ):
        x = torch.ones((2, k), device="cuda", dtype=torch.bfloat16)
        x[0] = 0
        weights = torch.ones((experts, n, k), device="cuda").to(torch.float8_e4m3fn)
        x_scales = torch.full((2, k // 32), 127, device="cuda", dtype=torch.uint8)
        weight_scales = torch.full(
            (experts, n, k // 32), 127, device="cuda", dtype=torch.uint8
        )
        for input_per_token in (True, False):
            output = torch.full((2, n), -1, device="cuda", dtype=torch.bfloat16)
            _launch_expert_mm(
                kernel,
                tiles,
                x if bf16_x else x.to(torch.float8_e4m3fn),
                x_scales,
                None,
                weights,
                weight_scales,
                None,
                None,
                output,
                routes,
                counts,
                route_count,
                1,
                n,
                k,
                1,
                input_per_token,
                "mxfp8",
                False,
                bf16_x,
                options,
            )
            assert output[0].eq(-1).all()
            assert output[1].eq(k).all()
