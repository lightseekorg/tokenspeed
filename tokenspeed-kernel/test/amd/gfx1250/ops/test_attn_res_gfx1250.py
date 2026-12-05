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

"""gfx1250 AttnRes candidate-tile and batch-size coverage."""

import pytest
import torch
from tokenspeed_kernel.ops.activation.triton import (
    attnres_combine,
    attnres_combine_partial_dual,
)
from tokenspeed_kernel.ops.residual.torch import torch_attn_res_fwd
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.attention.kda import attn_res
from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.attn_res import (
    attn_res_partial_dual_gfx1250,
    attn_res_rmsnorm_gfx1250,
    gluon_attn_res_fwd_gfx1250,
    gluon_attn_res_partial_dual_gfx1250,
    gluon_attn_res_staged_fwd_gfx1250,
)

HIDDEN = 7168


def _inputs(tokens, valid_blocks, *, delta, write_block, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            torch.bfloat16
        )

    stored_blocks = max(valid_blocks + 1, 8) if write_block else max(valid_blocks, 1)
    return {
        "layer": randn(tokens, HIDDEN),
        # Block-major storage, as the model keeps it.
        "blocks": randn(stored_blocks, tokens, HIDDEN),
        "delta": randn(tokens, HIDDEN) if delta else None,
        "res_weight": randn(HIDDEN, scale=0.05),
        "score_weight": 1 + randn(HIDDEN, scale=0.1),
        "output_weight": 1 + randn(HIDDEN, scale=0.1),
    }


def _reference(inputs, valid_blocks, write_block):
    layer = inputs["layer"].clone()
    blocks = inputs["blocks"].clone()
    output = torch_attn_res_fwd(
        layer_residual=layer,
        block_residual=blocks,
        res_weight=inputs["res_weight"],
        rms_weight=inputs["score_weight"],
        eps=1e-5,
        out_norm_weight=inputs["output_weight"],
        out_norm_eps=1e-5,
        delta=inputs["delta"],
        num_valid_blocks=valid_blocks,
        block_write_idx=valid_blocks if write_block else -1,
    )
    return output, layer, blocks


def _run(inputs, valid_blocks, write_block):
    blocks = inputs["blocks"] if write_block else inputs["blocks"][:valid_blocks]
    return attn_res_rmsnorm_gfx1250(
        layer_residual=inputs["layer"],
        block_residual=blocks.transpose(0, 1),
        res_weight=inputs["res_weight"],
        score_rms_weight=inputs["score_weight"],
        score_eps=1e-5,
        output_rms_weight=inputs["output_weight"],
        output_eps=1e-5,
        delta=inputs["delta"],
        num_valid_blocks=valid_blocks,
        block_write_idx=valid_blocks if write_block else -1,
    )


# Snapshot counts cover a power-of-two tile (prefix scored separately), tiles
# with a spare row for the prefix, and the 16-row tile. Each token runs on its
# own workgroup, so 4 tokens cover decode's eight warps and 300 the four-warp
# prefill workgroups, staged through LDS from four to eight snapshots.
@pytest.mark.parametrize("valid_blocks", [0, 1, 3, 4, 6, 8, 11])
@pytest.mark.parametrize("tokens", [4, 300])
@pytest.mark.parametrize(
    "delta,write_block", [(False, False), (True, False), (False, True)]
)
def test_attn_res_candidate_tiles(valid_blocks, tokens, delta, write_block):
    if valid_blocks == 11 and write_block:
        pytest.skip("at most 11 snapshots exist")
    inputs = _inputs(
        tokens, valid_blocks, delta=delta, write_block=write_block, seed=valid_blocks
    )
    expected, expected_layer, expected_blocks = _reference(
        inputs, valid_blocks, write_block
    )
    actual = _run(inputs, valid_blocks, write_block)
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)
    torch.testing.assert_close(inputs["layer"], expected_layer, rtol=0, atol=0)
    torch.testing.assert_close(inputs["blocks"], expected_blocks, rtol=0, atol=0)


def test_attn_res_token_counts_reuse_compilation():
    # Token counts and the snapshot-row stride (T * H) vary per batch; neither
    # may specialize the kernel. Warm the two decode warp counts first.
    valid_blocks = 5
    for tokens in (4, 64):
        inputs = _inputs(tokens, valid_blocks, delta=False, write_block=False, seed=7)
        _run(inputs, valid_blocks, False)
    with assert_no_triton_compile(gluon_attn_res_fwd_gfx1250):
        for tokens in (1, 3, 4, 16, 17, 33, 64, 255):
            sliced = _inputs(
                tokens, valid_blocks, delta=False, write_block=False, seed=tokens
            )
            expected, _, _ = _reference(sliced, valid_blocks, False)
            actual = _run(sliced, valid_blocks, False)
            torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)


def test_attn_res_staged_token_counts_reuse_compilation():
    # Past a token per CU the LDS-staged kernel runs; its token count and
    # snapshot-row stride must not specialize it either.
    valid_blocks = 6
    inputs = _inputs(512, valid_blocks, delta=True, write_block=False, seed=11)
    _run(inputs, valid_blocks, False)
    with assert_no_triton_compile(gluon_attn_res_staged_fwd_gfx1250):
        for tokens in (257, 300, 511):
            sliced = _inputs(
                tokens, valid_blocks, delta=True, write_block=False, seed=tokens
            )
            expected, expected_layer, _ = _reference(sliced, valid_blocks, False)
            actual = _run(sliced, valid_blocks, False)
            torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)
            torch.testing.assert_close(sliced["layer"], expected_layer, rtol=0, atol=0)


def _partial_inputs(tokens, valid_blocks, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    # The model slices its [blocks, max_tokens, H] snapshot buffer.
    stored = torch.randn(
        max(valid_blocks, 1), tokens + 5, HIDDEN, device="cuda", generator=generator
    ).to(torch.bfloat16)
    weights = [
        (torch.randn(HIDDEN, device="cuda", generator=generator) * 0.05).to(
            torch.bfloat16
        )
        for _ in range(2)
    ]
    return stored[:valid_blocks, :tokens], weights


def _partial_scratch(tokens):
    return tuple(
        (
            torch.full((tokens,), float("nan"), device="cuda"),
            torch.full((tokens,), float("nan"), device="cuda"),
            torch.full((tokens, HIDDEN), float("nan"), device="cuda"),
        )
        for _ in range(2)
    )


@pytest.mark.parametrize("valid_blocks", [0, 1, 3, 4, 8, 11])
@pytest.mark.parametrize("tokens", [1, 8, 300])
def test_attn_res_partial_dual_matches_block_softmax(valid_blocks, tokens):
    blocks, weights = _partial_inputs(tokens, valid_blocks, seed=valid_blocks)
    scratch = _partial_scratch(tokens)
    attn_res_partial_dual_gfx1250(blocks, *weights, 1e-6, *scratch)

    values = blocks.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-6)
    for weight, (maxima, sums, accumulators) in zip(weights, scratch, strict=True):
        if valid_blocks == 0:
            expected = (
                torch.full_like(maxima, float("-inf")),
                torch.zeros_like(sums),
                torch.zeros_like(accumulators),
            )
        else:
            logits = torch.einsum("bth,h->bt", values, weight.float()) * inverse_rms
            top = logits.max(dim=0).values
            unnormalized = torch.exp(logits - top)
            expected = (
                top,
                unnormalized.sum(dim=0),
                torch.einsum("bt,bth->th", unnormalized, values),
            )
        for got, want in zip((maxima, sums, accumulators), expected, strict=True):
            torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


def test_attn_res_partial_dual_sides_are_interchangeable():
    # The hoisted partial re-pairs side A with another side B, so a side's
    # result must not depend on the slot it occupies.
    blocks, (weight_a, weight_b) = _partial_inputs(8, 5, seed=3)
    ab = _partial_scratch(8)
    ba = _partial_scratch(8)
    attn_res_partial_dual_gfx1250(blocks, weight_a, weight_b, 1e-6, *ab)
    attn_res_partial_dual_gfx1250(blocks, weight_b, weight_a, 1e-6, *ba)
    for got, want in zip(ab[0] + ab[1], ba[1] + ba[0], strict=True):
        assert torch.equal(got, want)


def _combine_inputs(tokens, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            torch.bfloat16
        )

    # The previous layer's partial over its own snapshots is the combine's input.
    previous, _ = _partial_inputs(tokens, 4, seed=seed + 100)
    partial = _partial_scratch(tokens)[0]
    weight = randn(HIDDEN, scale=0.05)
    attn_res_partial_dual_gfx1250(previous, weight, weight, 1e-6, partial, partial)
    return {
        "prefix": randn(tokens, HIDDEN),
        "weight": randn(HIDDEN, scale=0.05),
        "out_weight": 1 + randn(HIDDEN, scale=0.1),
        "partial": partial,
    }


# The model's combine reads the slot the next layer's side-B partial writes.
@pytest.mark.parametrize("combine_slot", ["own", "side_b"])
@pytest.mark.parametrize("valid_blocks", [1, 3, 4, 7, 8, 11])
@pytest.mark.parametrize("tokens", [1, 8, 32])
def test_attn_res_combine_partial_dual_matches_split_launches(
    combine_slot, valid_blocks, tokens, monkeypatch
):
    blocks, weights = _partial_inputs(tokens, valid_blocks, seed=valid_blocks)
    combine = _combine_inputs(tokens, seed=tokens)

    expected_scratch = _partial_scratch(tokens)
    expected = attnres_combine(
        combine["prefix"],
        combine["weight"],
        combine["out_weight"],
        1e-5,
        tuple(t.clone() for t in combine["partial"]),
        torch.empty_like(combine["prefix"]),
    )
    # The partials match bit for bit only at the same warp count, which sets
    # the reduction order.
    with monkeypatch.context() as patch:
        patch.setattr(
            attn_res,
            "_partial_num_warps",
            lambda _tokens, num_blocks: attn_res._combine_partial_num_warps(num_blocks),
        )
        attn_res_partial_dual_gfx1250(blocks, *weights, 1e-6, *expected_scratch)

    scratch_a, scratch_b = _partial_scratch(tokens)
    if combine_slot == "side_b":
        for got, want in zip(scratch_b, combine["partial"], strict=True):
            got.copy_(want)
        combine_scratch = scratch_b
    else:
        combine_scratch = combine["partial"]
    output = torch.full_like(combine["prefix"], float("nan"))
    returned = attnres_combine_partial_dual(
        combine["prefix"],
        combine["weight"],
        combine["out_weight"],
        1e-5,
        combine_scratch,
        output,
        blocks,
        *weights,
        1e-6,
        scratch_a,
        scratch_b,
    )
    assert returned is output
    torch.testing.assert_close(output, expected, rtol=1.6e-2, atol=1.6e-2)
    for got, want in zip(
        scratch_a + scratch_b, expected_scratch[0] + expected_scratch[1], strict=True
    ):
        assert torch.equal(got, want)


@pytest.mark.parametrize("valid_blocks", [1, 4, 11])
@pytest.mark.parametrize("tokens", [1, 8, 32])
def test_attn_res_combine_partial_dual_splits_without_changing_bits(
    valid_blocks, tokens
):
    """A combine partial apart from both sides' buffers gives the combines
    programs of their own; the mix and both partials keep their bits."""
    blocks, weights = _partial_inputs(tokens, valid_blocks, seed=valid_blocks + 7)
    combine = _combine_inputs(tokens, seed=tokens + 7)
    results = []
    for aliased in (False, True):
        scratch_a, scratch_b = _partial_scratch(tokens)
        if aliased:
            for got, want in zip(scratch_b, combine["partial"], strict=True):
                got.copy_(want)
            combine_scratch = scratch_b
        else:
            combine_scratch = tuple(t.clone() for t in combine["partial"])
        output = torch.full_like(combine["prefix"], float("nan"))
        attn_res.attn_res_combine_partial_dual_gfx1250(
            combine["prefix"],
            combine["weight"],
            combine["out_weight"],
            1e-5,
            1e-5,
            combine_scratch,
            output,
            blocks,
            *weights,
            1e-6,
            scratch_a,
            scratch_b,
        )
        results.append((output, *scratch_a, *scratch_b))
    for split, ordered in zip(*results, strict=True):
        assert torch.equal(split, ordered)


def test_attn_res_partial_dual_token_counts_reuse_compilation():
    valid_blocks = 4
    for tokens in (4, 64):
        blocks, weights = _partial_inputs(tokens, valid_blocks, seed=tokens)
        attn_res_partial_dual_gfx1250(blocks, *weights, 1e-6, *_partial_scratch(tokens))
    with assert_no_triton_compile(gluon_attn_res_partial_dual_gfx1250):
        for tokens in (1, 3, 16, 17, 33, 255):
            blocks, weights = _partial_inputs(tokens, valid_blocks, seed=tokens)
            attn_res_partial_dual_gfx1250(
                blocks, *weights, 1e-6, *_partial_scratch(tokens)
            )


@pytest.mark.parametrize("weight_view", ["odd_offset", "strided"])
def test_attn_res_rejects_weights_it_cannot_read_as_pairs(weight_view):
    # Weights are read as 4-byte BF16 pairs; views that would misread every
    # pair must be refused rather than silently mixed.
    inputs = _inputs(4, 3, delta=False, write_block=False, seed=0)
    weight = inputs["res_weight"]
    if weight_view == "odd_offset":
        storage = torch.empty(HIDDEN + 1, device="cuda", dtype=torch.bfloat16)
        inputs["res_weight"] = storage[1:].copy_(weight)
    else:
        storage = torch.empty(2 * HIDDEN, device="cuda", dtype=torch.bfloat16)
        inputs["res_weight"] = storage[::2].copy_(weight)
    with pytest.raises(ValueError, match="AttnRes"):
        _run(inputs, 3, False)
