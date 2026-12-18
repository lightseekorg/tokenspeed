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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.moe import fp8_block_scaled_moe_routes
from utils import assert_no_triton_compile, is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="requires AMD gfx950 GPU")


def test_gluon_block_fp8_dequantize_matches_torch() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_dequantize,
    )

    generator = torch.Generator(device="cuda").manual_seed(3)
    weight = torch.randn(
        3, 256, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    scale = torch.rand(3, 2, 4, device="cuda", generator=generator)

    actual = gluon_fp8_block_dequantize(weight, scale)
    expected = weight.float() * scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    torch.testing.assert_close(actual.float(), expected, rtol=0.005, atol=0.005)


def test_gluon_block_fp8_large_batch_uses_bf16_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as gluon_moe
    from tokenspeed_kernel.ops.moe.gluon import (
        gluon_fp8_block_precomputed_moe_apply,
    )

    num_tokens = 4097
    weights = torch.nn.Module()
    weights.w13_weight = torch.empty(
        1, 1024, 512, device="cuda", dtype=torch.float8_e4m3fn
    )
    weights.w2_weight = torch.empty(
        1, 512, 512, device="cuda", dtype=torch.float8_e4m3fn
    )
    weights.w13_weight_scale_inv = torch.ones(1, 8, 4, device="cuda")
    weights.w2_weight_scale_inv = torch.ones(1, 4, 4, device="cuda")
    weights.w13_weight_prefill_bf16 = torch.empty(
        1, 1024, 512, device="cuda", dtype=torch.bfloat16
    )
    weights.w2_weight_prefill_bf16 = torch.empty(
        1, 512, 512, device="cuda", dtype=torch.bfloat16
    )
    weights.ep_size = 1
    weights.activation = "swiglu"
    weights.swiglu_arg = SimpleNamespace(alpha=1.0, limit=7.0)
    weights.swiglu_beta = 0.0
    weights.w13_input_layout = "concatenated"
    x = torch.empty(num_tokens, 512, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.zeros(num_tokens, 1, device="cuda", dtype=torch.int32)
    topk_weights = torch.ones(num_tokens, 1, device="cuda")
    sentinel = torch.full_like(x, 3.0)

    def fake_bf16_apply(*args, **kwargs):
        assert args[2].w13_weight is weights.w13_weight_prefill_bf16
        assert args[2].w2_weight is weights.w2_weight_prefill_bf16
        return sentinel

    monkeypatch.setattr(gluon_moe, "gluon_bf16_precomputed_moe_apply", fake_bf16_apply)
    actual = gluon_fp8_block_precomputed_moe_apply(
        {"activation": "swiglu"},
        x,
        weights,
        torch.empty(num_tokens, 1, device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    assert actual is sentinel


def test_gluon_block_fp8_medium_batch_uses_exact_mfma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as gluon_moe

    num_tokens = 64
    weights = torch.nn.Module()
    weights.w13_weight = torch.empty(
        1, 1024, 512, device="cuda", dtype=torch.float8_e4m3fn
    )
    weights.w2_weight = torch.empty(
        1, 512, 512, device="cuda", dtype=torch.float8_e4m3fn
    )
    weights.w13_weight_scale_inv = torch.ones(1, 8, 4, device="cuda")
    weights.w2_weight_scale_inv = torch.ones(1, 4, 4, device="cuda")
    weights.ep_size = 1
    weights.activation = "swiglu"
    weights.swiglu_arg = SimpleNamespace(alpha=1.0, limit=7.0)
    weights.swiglu_beta = 0.0
    weights.w13_input_layout = "concatenated"
    x = torch.empty(num_tokens, 512, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.zeros(num_tokens, 1, device="cuda", dtype=torch.int32)
    topk_weights = torch.ones(num_tokens, 1, device="cuda")
    sentinel = torch.full_like(x, 3.0)

    monkeypatch.setattr(
        gluon_moe,
        "gluon_fp8_block_exact_mfma_moe",
        lambda *args, **kwargs: sentinel,
    )
    actual = gluon_moe.gluon_fp8_block_precomputed_moe_apply(
        {"activation": "swiglu"},
        x,
        weights,
        torch.empty(num_tokens, 1, device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    assert actual is sentinel


def _block_fp8_experts(
    generator: torch.Generator, intermediate: int, experts: int = 4, hidden: int = 512
) -> torch.nn.Module:
    weights = torch.nn.Module()
    weights.w13_weight = torch.nn.Parameter(
        torch.randn(
            experts,
            2 * intermediate,
            hidden,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        ).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    weights.w2_weight = torch.nn.Parameter(
        torch.randn(
            experts,
            hidden,
            intermediate,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        ).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    weights.w13_weight_scale_inv = (
        torch.rand(
            experts,
            2 * intermediate // 128,
            hidden // 128,
            device="cuda",
            generator=generator,
        )
        * 0.002
    )
    weights.w2_weight_scale_inv = (
        torch.rand(
            experts,
            hidden // 128,
            intermediate // 128,
            device="cuda",
            generator=generator,
        )
        * 0.002
    )
    for weight in (weights.w13_weight, weights.w2_weight):
        weight.weight_loader = lambda *args, **kwargs: None
    weights.ep_size = 1
    weights.activation = "silu"
    weights.w13_input_layout = "concatenated"
    return weights


def _routes(
    generator: torch.Generator, tokens: int, experts: int = 4, top_k: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    topk_ids = torch.randint(
        0,
        experts,
        (tokens, top_k),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, top_k, device="cuda", generator=generator), dim=-1
    )
    return topk_ids, topk_weights


@pytest.mark.parametrize("tokens", [1, 2, 16, 64, 300])
@pytest.mark.parametrize(
    ("hidden", "intermediate"), [(512, 512), (512, 640), (128, 640)]
)
def test_gluon_block_fp8_exact_mfma_packed_matches_linear(
    tokens: int, hidden: int, intermediate: int
) -> None:
    """N16/K32-packed experts give exact MFMA's row-major results bit for bit."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_exact_mfma_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    generator = torch.Generator(device="cuda").manual_seed(29)
    w = _block_fp8_experts(generator, intermediate, hidden=hidden)
    x = torch.randn(
        tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids, topk_weights = _routes(generator, tokens)
    scales_and_routes = (
        w.w13_weight_scale_inv,
        w.w2_weight_scale_inv,
        topk_ids,
        topk_weights,
    )

    linear = gluon_fp8_block_exact_mfma_moe(
        x, w.w13_weight, w.w2_weight, *scales_and_routes, packed_n16k32=False
    )
    packed = gluon_fp8_block_exact_mfma_moe(
        x,
        pack_fp8_weight_n16k32(w.w13_weight),
        pack_fp8_weight_n16k32(w.w2_weight),
        *scales_and_routes,
        packed_n16k32=True,
    )
    torch.testing.assert_close(packed, linear, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [2, 16, 64, 300])
def test_gluon_block_fp8_exact_mfma_unaligned_matches_materialized_bf16(
    tokens: int,
) -> None:
    """A 640-wide intermediate keeps exact MFMA's exact BF16 arithmetic."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_dequantize,
        gluon_fp8_block_exact_mfma_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import gluon_bf16_moe

    generator = torch.Generator(device="cuda").manual_seed(31)
    w = _block_fp8_experts(generator, 640)
    x = torch.randn(
        tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids, topk_weights = _routes(generator, tokens)

    actual = gluon_fp8_block_exact_mfma_moe(
        x,
        w.w13_weight,
        w.w2_weight,
        w.w13_weight_scale_inv,
        w.w2_weight_scale_inv,
        topk_ids,
        topk_weights,
        packed_n16k32=False,
    )
    expected = gluon_bf16_moe(
        x,
        gluon_fp8_block_dequantize(w.w13_weight, w.w13_weight_scale_inv),
        gluon_fp8_block_dequantize(w.w2_weight, w.w2_weight_scale_inv),
        topk_ids,
        topk_weights,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 16, 300])
def test_gluon_block_fp8_exact_mfma_128_hidden_matches_torch(tokens: int) -> None:
    """A 128-wide hidden size, one scale block, runs stage 1 on two K tiles."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_exact_mfma_moe,
    )

    generator = torch.Generator(device="cuda").manual_seed(53)
    w = _block_fp8_experts(generator, 640, hidden=128)
    x = torch.randn(
        tokens, 128, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids, topk_weights = _routes(generator, tokens)
    args = (
        w.w13_weight,
        w.w2_weight,
        w.w13_weight_scale_inv,
        w.w2_weight_scale_inv,
        topk_ids,
        topk_weights,
    )

    actual = gluon_fp8_block_exact_mfma_moe(x, *args, packed_n16k32=False)
    expected, clamped = fp8_block_scaled_moe_routes(
        x, *args, first_expert=0, limit=float("inf"), quantized_activations=False
    )
    assert not clamped
    # The fixture's outputs are about 1e-5, so the bound scales with them:
    # BF16 rounding of the weights, the intermediate and the partials stays
    # under 1% of the reference's peak, and an all-zero result is 100% off.
    expected = expected.float()
    peak = expected.abs().max().item()
    assert peak > 0
    assert (actual.float() - expected).abs().max().item() <= 0.02 * peak


@pytest.mark.parametrize("packed", [False, True], ids=["linear", "packed"])
def test_gluon_block_fp8_exact_mfma_one_token_matches_two_rows(packed: bool) -> None:
    """One token computes what the same token computes in a batch of two:
    stage 2 keeps FP8 weights off its BF16-only atomic path."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_exact_mfma_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    generator = torch.Generator(device="cuda").manual_seed(47)
    w = _block_fp8_experts(generator, 640)
    w13, w2 = w.w13_weight, w.w2_weight
    if packed:
        w13, w2 = pack_fp8_weight_n16k32(w13), pack_fp8_weight_n16k32(w2)
    x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16, generator=generator)
    topk_ids, topk_weights = _routes(generator, 1)

    def run(rows: int) -> torch.Tensor:
        return gluon_fp8_block_exact_mfma_moe(
            x.expand(rows, -1).contiguous(),
            w13,
            w2,
            w.w13_weight_scale_inv,
            w.w2_weight_scale_inv,
            topk_ids.expand(rows, -1).contiguous(),
            topk_weights.expand(rows, -1).contiguous(),
            packed_n16k32=packed,
        )

    torch.testing.assert_close(run(1), run(2)[:1], rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [2, 300])
@pytest.mark.parametrize("expert_parallel", [False, True], ids=["one-rank", "ep"])
def test_gluon_block_fp8_exact_mfma_unrouted_slots_add_zero(
    monkeypatch: pytest.MonkeyPatch, tokens: int, expert_parallel: bool
) -> None:
    """A route to no expert of this rank adds zero. Stage 2 writes no partial
    for its slot, so the reduction must not read it."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_exact_mfma_moe,
    )

    generator = torch.Generator(device="cuda").manual_seed(59)
    experts = 4
    expert_start = experts if expert_parallel else 0
    w = _block_fp8_experts(generator, 640, experts=experts)
    x = torch.randn(
        tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids, topk_weights = _routes(generator, tokens, experts=experts)
    topk_ids += expert_start
    topk_ids[0, 1] = -1
    topk_ids[-1, 0] = expert_start + experts
    if expert_parallel:
        # The last token keeps no route on this rank.
        topk_ids[-1, 1] = expert_start - 1
    routed = (topk_ids >= expert_start) & (topk_ids < expert_start + experts)

    def run(ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return gluon_fp8_block_exact_mfma_moe(
            x,
            w.w13_weight,
            w.w2_weight,
            w.w13_weight_scale_inv,
            w.w2_weight_scale_inv,
            ids,
            weights,
            expert_start,
            expert_parallel,
            packed_n16k32=False,
        )

    # The same routes with every unrouted slot on a local expert at weight 0.
    expected = run(
        torch.where(routed, topk_ids, expert_start),
        torch.where(routed, topk_weights, 0.0),
    )

    # Uninitialized memory is whatever its last user left. Make it NaN, so a
    # read of an unwritten partial shows in the result.
    empty = torch.empty

    def nan_empty(*size, **kwargs) -> torch.Tensor:
        out = empty(*size, **kwargs)
        return out.fill_(float("nan")) if out.is_floating_point() else out

    monkeypatch.setattr(torch, "empty", nan_empty)
    actual = run(topk_ids, topk_weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gluon_block_fp8_exact_mfma_splits_batches_past_gather_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch whose activations pass the stages' 32-bit gather offsets runs as
    several launches, with the results of one."""
    import tokenspeed_kernel_amd.ops.gfx950.moe.fp8.exact_mfma as exact_mfma

    generator = torch.Generator(device="cuda").manual_seed(61)
    tokens, top_k, intermediate = 250, 2, 640
    w = _block_fp8_experts(generator, intermediate)
    x = torch.randn(
        tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    args = (
        x,
        w.w13_weight,
        w.w2_weight,
        w.w13_weight_scale_inv,
        w.w2_weight_scale_inv,
        *_routes(generator, tokens, top_k=top_k),
    )

    whole = exact_mfma.gluon_fp8_block_exact_mfma_moe(*args, packed_n16k32=False)
    # Room for the BF16 activations of 100 tokens: launches of 100, 100 and 50.
    limit = 100 * top_k * intermediate * 2
    monkeypatch.setattr(exact_mfma, "_MAX_GATHER_BYTES", limit)
    launched = []
    invoke_stage2 = exact_mfma.invoke_stage2

    def bounded_stage2(inter_states: torch.Tensor, *rest, **kwargs):
        launched.append(inter_states.numel() * inter_states.element_size())
        return invoke_stage2(inter_states, *rest, **kwargs)

    monkeypatch.setattr(exact_mfma, "invoke_stage2", bounded_stage2)
    split = exact_mfma.gluon_fp8_block_exact_mfma_moe(*args, packed_n16k32=False)
    # Each launch's activations fit the offsets.
    assert launched == [limit, limit, limit // 2]
    torch.testing.assert_close(split, whole, rtol=0, atol=0)


def test_gluon_block_fp8_exact_mfma_small_batches_share_a_route_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batches under 128 routes align within the bounds of 128 routes, so they
    share one compiled sorter whatever row tile each picks, and a server
    compiles none per small batch size."""
    import tokenspeed_kernel_amd.ops.gfx950.moe.fp8.exact_mfma as exact_mfma
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.moe_align_device import (
        _prepare_small_kernel,
    )

    generator = torch.Generator(device="cuda").manual_seed(73)
    w = _block_fp8_experts(generator, 640)
    buckets = []
    align = exact_mfma.moe_align_block_size_device

    def recording_align(topk_ids, topk_weights, num_experts, block_m, **kwargs):
        aligned = align(topk_ids, topk_weights, num_experts, block_m, **kwargs)
        # The rows past a padded block for every expert are the route bucket.
        buckets.append(aligned[0].shape[0] - num_experts * block_m)
        return aligned

    monkeypatch.setattr(exact_mfma, "moe_align_block_size_device", recording_align)

    def run(tokens: int) -> None:
        x = torch.randn(
            tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        exact_mfma.gluon_fp8_block_exact_mfma_moe(
            x,
            w.w13_weight,
            w.w2_weight,
            w.w13_weight_scale_inv,
            w.w2_weight_scale_inv,
            *_routes(generator, tokens),
            packed_n16k32=False,
        )

    # Top-2 routes of 1 to 64 tokens: 2 to 128 routes, on 16-, 32- and 64-row tiles.
    run(1)
    with assert_no_triton_compile(_prepare_small_kernel):
        for tokens in (2, 5, 12, 33, 64):
            run(tokens)
    assert buckets == [128] * 6


def test_gluon_block_fp8_exact_mfma_rejects_top_k_past_slot_byte() -> None:
    """The route aligner packs a route's slot into one signed byte."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_exact_mfma_moe,
    )

    generator = torch.Generator(device="cuda").manual_seed(67)
    w = _block_fp8_experts(generator, 640)
    x = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16, generator=generator)

    with pytest.raises(ValueError, match="at most top-128"):
        gluon_fp8_block_exact_mfma_moe(
            x,
            w.w13_weight,
            w.w2_weight,
            w.w13_weight_scale_inv,
            w.w2_weight_scale_inv,
            *_routes(generator, 2, top_k=129),
            packed_n16k32=False,
        )


def test_gluon_block_fp8_exact_mfma_rejects_experts_past_weight_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stages address a weight within its expert by 32-bit offsets."""
    import tokenspeed_kernel_amd.ops.gfx950.moe.fp8.exact_mfma as exact_mfma

    generator = torch.Generator(device="cuda").manual_seed(71)
    w = _block_fp8_experts(generator, 640)
    x = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16, generator=generator)
    # One byte short of an expert's 1280 x 512 gate/up weight.
    monkeypatch.setattr(exact_mfma, "_MAX_EXPERT_BYTES", 1280 * 512 - 1)
    with pytest.raises(ValueError, match="32-bit offsets"):
        exact_mfma.gluon_fp8_block_exact_mfma_moe(
            x,
            w.w13_weight,
            w.w2_weight,
            w.w13_weight_scale_inv,
            w.w2_weight_scale_inv,
            *_routes(generator, 2),
            packed_n16k32=False,
        )


@pytest.mark.parametrize("num_tokens", [1, 8, 33, 4097])
def test_gluon_block_fp8_exact_mfma_apply_reads_packed_weights(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    """Every batch takes exact MFMA on the packed experts, one token included."""
    import tokenspeed_kernel.ops.moe.gluon as gluon_moe

    generator = torch.Generator(device="cuda").manual_seed(41)
    w = _block_fp8_experts(generator, 640)
    x = torch.randn(
        num_tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    topk_ids, topk_weights = _routes(generator, num_tokens)
    calls = []

    def fake_exact_mfma(x, *args, packed_n16k32, **kwargs):
        calls.append((x.shape[0], packed_n16k32))
        return torch.full_like(x, 3.0)

    monkeypatch.setattr(gluon_moe, "gluon_fp8_block_exact_mfma_moe", fake_exact_mfma)
    actual = gluon_moe.gluon_fp8_block_exact_mfma_moe_apply(
        {"activation": "silu"},
        x,
        w,
        torch.empty(num_tokens, 4, device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    assert calls == [(num_tokens, True)]
    assert actual.shape == x.shape


def test_gluon_block_fp8_exact_mfma_apply_validation() -> None:
    """The exact-MFMA kernel needs the scale block's alignment and applies no
    SwiGLU limit; the 512-aligned kernel keeps its own alignment."""
    from tokenspeed_kernel.ops.moe.gluon import (
        gluon_fp8_block_exact_mfma_moe_apply,
        gluon_fp8_block_precomputed_moe_apply,
    )

    generator = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16, generator=generator)
    topk_ids, topk_weights = _routes(generator, 2)
    routes = {"topk_weights": topk_weights, "topk_ids": topk_ids}
    logits = torch.empty(2, 4, device="cuda")

    limited = _block_fp8_experts(generator, 640)
    limited.swiglu_arg = SimpleNamespace(alpha=1.0, limit=7.0)
    with pytest.raises(ValueError, match="applies no SwiGLU limit"):
        gluon_fp8_block_exact_mfma_moe_apply(
            {"activation": "swiglu"}, x, limited, logits, **routes
        )

    misaligned = _block_fp8_experts(generator, 640)
    misaligned.w13_weight = torch.nn.Parameter(
        misaligned.w13_weight[:, :1200].contiguous(), requires_grad=False
    )
    misaligned.w2_weight = torch.nn.Parameter(
        misaligned.w2_weight[:, :, :600].contiguous(), requires_grad=False
    )
    with pytest.raises(ValueError, match="multiples of 128"):
        gluon_fp8_block_exact_mfma_moe_apply(
            {"activation": "silu"}, x, misaligned, logits, **routes
        )

    with pytest.raises(ValueError, match="multiples of 512"):
        gluon_fp8_block_precomputed_moe_apply(
            {"activation": "silu"},
            x,
            _block_fp8_experts(generator, 640),
            logits,
            **routes,
        )


@pytest.mark.parametrize("num_tokens", [1, 8, 32, 64])
@pytest.mark.parametrize("packed_weights", [False, True], ids=["linear", "packed"])
def test_gluon_block_fp8_decode_matches_torch(
    num_tokens: int, packed_weights: bool
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_warp_decode_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    generator = torch.Generator(device="cuda").manual_seed(11)
    hidden_size = 512
    intermediate_size = 512
    num_experts = 4
    top_k = 2
    x = torch.randn(
        num_tokens,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    w13_scale = (
        torch.rand(
            num_experts,
            2 * intermediate_size // 128,
            hidden_size // 128,
            device="cuda",
            generator=generator,
        )
        * 0.002
    )
    w2_scale = (
        torch.rand(
            num_experts,
            hidden_size // 128,
            intermediate_size // 128,
            device="cuda",
            generator=generator,
        )
        * 0.002
    )
    w13 = torch.randn(
        num_experts,
        2 * intermediate_size,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    w2 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    topk_ids = (
        torch.arange(num_tokens * top_k, device="cuda", dtype=torch.int32)
        .reshape(num_tokens, top_k)
        .remainder(num_experts)
    )
    topk_weights = torch.softmax(
        torch.randn(num_tokens, top_k, device="cuda", generator=generator), dim=-1
    )

    actual = gluon_fp8_block_warp_decode_moe(
        x,
        pack_fp8_weight_n16k32(w13) if packed_weights else w13,
        pack_fp8_weight_n16k32(w2) if packed_weights else w2,
        w13_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        7.0,
        packed_weights=packed_weights,
    )
    dequant_w13 = w13.float() * w13_scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    dequant_w2 = w2.float() * w2_scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    expected = torch.zeros_like(x, dtype=torch.float32)
    for expert_id in range(num_experts):
        token_ids, slots = torch.where(topk_ids == expert_id)
        gate, up = F.linear(x[token_ids].float(), dequant_w13[expert_id]).chunk(
            2, dim=-1
        )
        intermediate = (F.silu(gate.clamp(max=7.0)) * up.clamp(-7.0, 7.0)).to(
            torch.bfloat16
        )
        expert_output = F.linear(intermediate.float(), dequant_w2[expert_id]).to(
            torch.bfloat16
        )
        expected.index_add_(
            0,
            token_ids,
            expert_output.float() * topk_weights[token_ids, slots, None],
        )
    torch.testing.assert_close(actual.float(), expected, rtol=0.08, atol=0.04)


def test_gluon_block_fp8_exact_mfma_matches_materialized_bf16() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_dequantize,
        gluon_fp8_block_exact_mfma_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import gluon_bf16_moe

    generator = torch.Generator(device="cuda").manual_seed(17)
    tokens, hidden, intermediate = 64, 512, 512
    experts, topk = 4, 2
    x = torch.randn(
        tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    w13 = torch.randn(
        experts,
        2 * intermediate,
        hidden,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    w2 = torch.randn(
        experts,
        hidden,
        intermediate,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    s13 = torch.rand(experts, 8, 4, device="cuda", generator=generator) * 0.002
    s2 = torch.rand(experts, 4, 4, device="cuda", generator=generator) * 0.002
    topk_ids = torch.randint(
        0,
        experts,
        (tokens, topk),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, device="cuda", generator=generator), dim=-1
    )

    actual = gluon_fp8_block_exact_mfma_moe(
        x, w13, w2, s13, s2, topk_ids, topk_weights, packed_n16k32=False
    )
    expected = gluon_bf16_moe(
        x,
        gluon_fp8_block_dequantize(w13, s13),
        gluon_fp8_block_dequantize(w2, s2),
        topk_ids,
        topk_weights,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("block_n", "block_k"), ((64, 64), (64, 128), (128, 64), (128, 128))
)
def test_gluon_block_fp8_stage2_aligned_scale_matches_materialized_bf16(
    block_n: int, block_k: int
) -> None:
    """Aligned scale tiles preserve exact BF16 stage-2 arithmetic."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_dequantize,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.moe_align_device import (
        moe_align_block_size_device,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.stage2_kernel import invoke_stage2

    generator = torch.Generator(device="cuda").manual_seed(23)
    tokens, hidden, intermediate = 64, 512, 512
    experts, topk, block_m = 4, 2, 16
    inter = torch.randn(
        tokens * topk,
        intermediate,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        experts,
        hidden,
        intermediate,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    scale = (
        torch.rand(
            experts,
            hidden // 128,
            intermediate // 128,
            device="cuda",
            generator=generator,
        )
        * 0.002
    )
    topk_ids = (
        torch.arange(tokens * topk, device="cuda", dtype=torch.int32)
        .reshape(tokens, topk)
        .remainder(experts)
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, device="cuda", generator=generator), dim=-1
    )
    sorted_ids, sorted_experts, sorted_weights, num_valid = moe_align_block_size_device(
        topk_ids, topk_weights, experts, block_m=block_m
    )
    actual = torch.empty(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    expected = torch.empty_like(actual)

    invoke_stage2(
        inter,
        weight,
        sorted_ids,
        sorted_experts,
        sorted_weights,
        num_valid,
        actual,
        topk,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        atomic=False,
        w2_scale=scale,
        packed_n16k32=False,
        route_ids=None,
        expert_start=0,
    )
    invoke_stage2(
        inter,
        gluon_fp8_block_dequantize(weight, scale),
        sorted_ids,
        sorted_experts,
        sorted_weights,
        num_valid,
        expected,
        topk,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        atomic=False,
        packed_n16k32=False,
        route_ids=None,
        expert_start=0,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gluon_block_fp8_decode_ep_filters_nonlocal_routes() -> None:
    """EP decode remaps local experts and leaves remote routes for all-reduce."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_warp_decode_moe,
    )

    generator = torch.Generator(device="cuda").manual_seed(19)
    num_tokens = 8
    hidden_size = intermediate_size = 512
    num_local_experts = 2
    expert_start = 4
    top_k = 2
    x = torch.randn(
        num_tokens,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    w13_scale = (
        torch.rand(num_local_experts, 8, 4, device="cuda", generator=generator) * 0.002
    )
    w2_scale = (
        torch.rand(num_local_experts, 4, 4, device="cuda", generator=generator) * 0.002
    )
    w13 = torch.randn(
        num_local_experts,
        2 * intermediate_size,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    w2 = torch.randn(
        num_local_experts,
        hidden_size,
        intermediate_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    topk_ids = torch.tensor(
        [[4, 0], [1, 5], [4, 5], [7, 2], [5, 3], [4, 6], [0, 1], [5, 4]],
        device="cuda",
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn(num_tokens, top_k, device="cuda", generator=generator), dim=-1
    )

    actual = gluon_fp8_block_warp_decode_moe(
        x,
        w13,
        w2,
        w13_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        7.0,
        expert_start,
        True,
        packed_weights=False,
    )
    dequant_w13 = w13.float() * w13_scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    dequant_w2 = w2.float() * w2_scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    expected = torch.zeros_like(x, dtype=torch.float32)
    for local_expert in range(num_local_experts):
        global_expert = expert_start + local_expert
        token_ids, slots = torch.where(topk_ids == global_expert)
        gate, up = F.linear(x[token_ids].float(), dequant_w13[local_expert]).chunk(
            2, dim=-1
        )
        intermediate = (F.silu(gate.clamp(max=7.0)) * up.clamp(-7.0, 7.0)).to(
            torch.bfloat16
        )
        expert_output = F.linear(intermediate.float(), dequant_w2[local_expert]).to(
            torch.bfloat16
        )
        expected.index_add_(
            0,
            token_ids,
            expert_output.float() * topk_weights[token_ids, slots, None],
        )
    torch.testing.assert_close(actual.float(), expected, rtol=0.08, atol=0.04)


@pytest.mark.parametrize("packed_weights", [False, True], ids=["linear", "packed"])
@pytest.mark.parametrize(
    ("rows", "ep_size", "rank", "intermediate"),
    [(1, 1, 0, 512), (4, 4, 3, 2048), (3, 4, 1, 1536)],
)
def test_gluon_block_fp8_warp_routed_reference(
    rows: int,
    ep_size: int,
    rank: int,
    intermediate: int,
    packed_weights: bool,
    record_property,
) -> None:
    from test_gluon_fp8_packed_small import (
        _assert_numerics,
        _fixture,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_warp_decode_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    x, w13, w2, s13, s2, ids, weights = _fixture(
        rows, ep_size, rank, True, 4096, intermediate
    )
    expert_start = rank * w13.shape[0]
    expected = fp8_block_scaled_moe_routes(
        x,
        w13,
        w2,
        s13,
        s2,
        ids,
        weights,
        first_expert=expert_start,
        limit=7.0,
        quantized_activations=False,
    )[0]
    actual = gluon_fp8_block_warp_decode_moe(
        x,
        pack_fp8_weight_n16k32(w13) if packed_weights else w13,
        pack_fp8_weight_n16k32(w2) if packed_weights else w2,
        s13,
        s2,
        ids,
        weights,
        7.0,
        expert_start,
        ep_size > 1,
        packed_weights=packed_weights,
    )
    _assert_numerics(actual, expected, record_property)
    if ep_size > 1:
        ids.fill_(-1)
        empty = gluon_fp8_block_warp_decode_moe(
            x,
            pack_fp8_weight_n16k32(w13) if packed_weights else w13,
            pack_fp8_weight_n16k32(w2) if packed_weights else w2,
            s13,
            s2,
            ids,
            weights,
            7.0,
            expert_start,
            True,
            packed_weights=packed_weights,
        )
        assert not empty.any()


@pytest.mark.parametrize(
    ("stress", "rows"),
    [
        ("normal", 1),
        ("normal", 2),
        ("normal", 3),
        ("normal", 4),
        ("outlier", 1),
        ("outlier", 4),
        ("cancellation", 2),
        ("cancellation", 3),
    ],
)
def test_gluon_block_fp8_packed_warp_stress(
    rows: int, stress: str, record_property
) -> None:
    from test_gluon_fp8_packed_small import (
        _assert_numerics,
        _fixture,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        gluon_fp8_block_warp_decode_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    x, w13, w2, s13, s2, ids, weights = _fixture(
        rows, 1, 0, stress == "outlier", 4096, 512
    )
    if stress == "cancellation":
        x[:, 1::2] = x[:, ::2]
        x[:, 0] += 0.125
        w13[:, :, 1::2] = (-w13[:, :, ::2].float()).to(w13.dtype)
    expected = fp8_block_scaled_moe_routes(
        x,
        w13,
        w2,
        s13,
        s2,
        ids,
        weights,
        first_expert=0,
        limit=7.0,
        quantized_activations=False,
    )[0]
    raw = gluon_fp8_block_warp_decode_moe(
        x, w13, w2, s13, s2, ids, weights, 7.0, packed_weights=False
    )
    actual = gluon_fp8_block_warp_decode_moe(
        x,
        pack_fp8_weight_n16k32(w13),
        pack_fp8_weight_n16k32(w2),
        s13,
        s2,
        ids,
        weights,
        7.0,
        packed_weights=True,
    )
    _assert_numerics(actual, expected, record_property)
    delta = (actual.float() - raw.float()).flatten()
    record_property("versus_raw_max_abs", delta.abs().max().item())
    record_property(
        "versus_raw_relative_l2",
        (delta.norm() / raw.float().norm().clamp_min(1.0e-12)).item(),
    )
