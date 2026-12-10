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


def _run(inputs, valid_blocks, write_block, live_rows=None):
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
        live_rows=live_rows,
    )


# Snapshot counts cover a power-of-two tile (prefix scored separately), tiles
# with a spare row for the prefix, and the 16-row tile. Each token runs on its
# own workgroup, so 4 tokens cover decode's eight warps, 48 the four or eight
# warps of five to eight snapshots (sixteen past eight) and 300 the four-warp
# prefill workgroups, staged through LDS from four to eight snapshots.
@pytest.mark.parametrize("valid_blocks", [0, 1, 3, 4, 6, 8, 11])
@pytest.mark.parametrize("tokens", [4, 48, 300])
@pytest.mark.parametrize(
    "delta,write_block", [(False, False), (True, False), (False, True)]
)
# A drafter's AttnRes tap reads the mix without the output norm.
@pytest.mark.parametrize("output_norm", [True, False])
def test_attn_res_candidate_tiles(
    valid_blocks, tokens, delta, write_block, output_norm
):
    if valid_blocks == 11 and write_block:
        pytest.skip("at most 11 snapshots exist")
    inputs = _inputs(
        tokens, valid_blocks, delta=delta, write_block=write_block, seed=valid_blocks
    )
    if not output_norm:
        inputs["output_weight"] = None
    expected, expected_layer, expected_blocks = _reference(
        inputs, valid_blocks, write_block
    )
    actual = _run(inputs, valid_blocks, write_block)
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)
    torch.testing.assert_close(inputs["layer"], expected_layer, rtol=0, atol=0)
    torch.testing.assert_close(inputs["blocks"], expected_blocks, rtol=0, atol=0)


def _bits(tensor):
    return tensor.view(torch.int16)


# Register tiles (4 tokens, and 1-3 or 9-11 snapshots at 300) and the staged
# tile (4-8 snapshots at 300), at a replay's live counts: every row, a ragged
# tail, a single row and none.
@pytest.mark.parametrize("valid_blocks", [0, 1, 3, 4, 6, 8, 11])
@pytest.mark.parametrize("tokens", [4, 300])
@pytest.mark.parametrize(
    "delta,write_block", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("output_norm", [True, False])
def test_attn_res_padding_rows_store_the_zero_mix(
    valid_blocks, tokens, delta, write_block, output_norm
):
    if valid_blocks == 11 and write_block:
        pytest.skip("at most 11 snapshots exist")
    inputs = _inputs(
        tokens, valid_blocks, delta=delta, write_block=write_block, seed=valid_blocks
    )
    # Signed weights: a zero mix stores -0.0 under a negative weight.
    inputs["output_weight"] = torch.randn(
        HIDDEN, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)
    ).to(torch.bfloat16)
    if not output_norm:
        inputs["output_weight"] = None
    for live in sorted({tokens, tokens - 1, tokens // 2 + 1, 1, 0}):
        padded = {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in inputs.items()
        }
        # As a padded prefill replay hands them: zero residual, delta and
        # snapshots past the live rows; the appended snapshot row is stale.
        padded["layer"][live:] = 0
        if delta:
            padded["delta"][live:] = 0
        padded["blocks"][:valid_blocks, live:] = 0
        unmarked = {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in padded.items()
        }
        expected = _run(unmarked, valid_blocks, write_block)
        actual = _run(
            padded,
            valid_blocks,
            write_block,
            live_rows=torch.tensor([live], device="cuda", dtype=torch.int32),
        )
        assert torch.equal(_bits(actual), _bits(expected)), live
        assert torch.equal(_bits(padded["layer"]), _bits(unmarked["layer"])), live
        assert torch.equal(_bits(padded["blocks"]), _bits(unmarked["blocks"])), live
        assert not actual[live:].any()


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


# The mixes that run on the persistent ring kernels from 512 tokens: two
# snapshots, one or two with delta, four to eight without delta, four with.
_RING_CASES = [
    (1, True),
    (2, False),
    (2, True),
    (4, False),
    (4, True),
    (5, False),
    (6, False),
    (7, False),
    (8, False),
]


def _ring_inputs(tokens, valid_blocks, delta, seed):
    inputs = _inputs(tokens, valid_blocks, delta=delta, write_block=False, seed=seed)
    generator = torch.Generator(device="cuda").manual_seed(seed + 100)
    # Rows of zeros of both signs, scaled rows, tied and sparse snapshots.
    inputs["layer"] *= torch.exp(
        torch.randn(tokens, 1, device="cuda", generator=generator) * 3
    ).to(torch.bfloat16)
    inputs["blocks"][:, : tokens // 16] = 0.0
    inputs["blocks"][:, tokens // 16 : tokens // 8] = -0.0
    inputs["layer"][tokens // 16 : tokens // 8] = -0.0
    inputs["blocks"][:, tokens // 8 : tokens // 4] = inputs["blocks"][
        :1, tokens // 8 : tokens // 4
    ]
    sparse = torch.rand(inputs["blocks"].shape, device="cuda", generator=generator)
    inputs["blocks"][sparse < 0.5] = 0.0
    return inputs


def _per_token(monkeypatch, inputs, valid_blocks):
    with monkeypatch.context() as patch:
        patch.setattr(attn_res, "_ring_plan", lambda *args: None)
        return _run(inputs, valid_blocks, False)


@pytest.mark.parametrize("valid_blocks,delta", _RING_CASES)
@pytest.mark.parametrize("tokens", [512, 1000])
@pytest.mark.parametrize("output_norm", [True, False])
def test_attn_res_ring_matches_per_token_kernels(
    monkeypatch, valid_blocks, delta, tokens, output_norm
):
    # 1000 tokens leave the programs uneven shares of tokens.
    assert attn_res._ring_plan(tokens, HIDDEN, valid_blocks, delta, -1) is not None
    inputs = _ring_inputs(tokens, valid_blocks, delta, seed=valid_blocks)
    if not output_norm:
        inputs["output_weight"] = None
    per_token = {name: _clone(value) for name, value in inputs.items()}
    expected = _per_token(monkeypatch, per_token, valid_blocks)
    actual = _run(inputs, valid_blocks, False)
    assert torch.equal(_bits(actual), _bits(expected))
    assert torch.equal(_bits(inputs["layer"]), _bits(per_token["layer"]))
    assert torch.equal(_bits(inputs["blocks"]), _bits(per_token["blocks"]))


def _clone(value):
    return value.clone() if isinstance(value, torch.Tensor) else value


@pytest.mark.parametrize("valid_blocks,delta", [(2, True), (4, False), (7, False)])
@pytest.mark.parametrize("output_norm", [True, False])
def test_attn_res_ring_padding_rows_store_the_zero_mix(
    monkeypatch, valid_blocks, delta, output_norm
):
    tokens = 600
    inputs = _ring_inputs(tokens, valid_blocks, delta, seed=valid_blocks + 7)
    inputs["output_weight"] = torch.randn(
        HIDDEN, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)
    ).to(torch.bfloat16)
    if not output_norm:
        inputs["output_weight"] = None
    for live in (tokens, tokens - 1, tokens // 2 + 1, 1, 0):
        padded = {name: _clone(value) for name, value in inputs.items()}
        padded["layer"][live:] = 0
        if delta:
            padded["delta"][live:] = 0
        padded["blocks"][:valid_blocks, live:] = 0
        unmarked = {name: _clone(value) for name, value in padded.items()}
        expected = _per_token(monkeypatch, unmarked, valid_blocks)
        actual = _run(
            padded,
            valid_blocks,
            False,
            live_rows=torch.tensor([live], device="cuda", dtype=torch.int32),
        )
        assert torch.equal(_bits(actual), _bits(expected)), live
        assert torch.equal(_bits(padded["layer"]), _bits(unmarked["layer"])), live
        assert torch.equal(_bits(padded["blocks"]), _bits(unmarked["blocks"])), live


def test_attn_res_ring_token_counts_reuse_compilation():
    for valid_blocks, delta in ((2, True), (6, False)):
        inputs = _inputs(512, valid_blocks, delta=delta, write_block=False, seed=5)
        _run(inputs, valid_blocks, False)
    with assert_no_triton_compile(
        attn_res.gluon_attn_res_ring_fwd_gfx1250,
        attn_res.gluon_attn_res_ring_register_fwd_gfx1250,
    ):
        for tokens in (513, 700, 1024):
            for valid_blocks, delta in ((2, True), (6, False)):
                sliced = _inputs(
                    tokens, valid_blocks, delta=delta, write_block=False, seed=tokens
                )
                expected, expected_layer, _ = _reference(sliced, valid_blocks, False)
                actual = _run(sliced, valid_blocks, False)
                torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)
                torch.testing.assert_close(
                    sliced["layer"], expected_layer, rtol=0, atol=0
                )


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


def _score_slots(tokens, valid_blocks):
    # The model's two [3, 11, 32] score slots, sliced as it hands them over.
    slots = torch.full((2, 3, 11, 32), float("nan"), device="cuda")
    return [slot[:, :valid_blocks, :tokens] for slot in slots]


def _score_weights(seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        (torch.randn(HIDDEN, device="cuda", generator=generator) * 0.05).to(
            torch.bfloat16
        )
        for _ in range(2)
    ]


def _combined(combine, blocks, weights, scratch, **scores):
    output = torch.full_like(combine["prefix"], float("nan"))
    attn_res.attn_res_combine_partial_dual_gfx1250(
        combine["prefix"],
        combine["weight"],
        combine["out_weight"],
        1e-5,
        1e-5,
        combine["partial"],
        output,
        blocks,
        *weights,
        1e-6,
        *scratch,
        **scores,
    )
    return (output, *scratch[0], *scratch[1])


@pytest.mark.parametrize("valid_blocks", [2, 3, 4, 5, 7, 8, 11])
@pytest.mark.parametrize("tokens", [1, 8, 32])
def test_attn_res_column_partials_keep_the_sweeps_bits(valid_blocks, tokens):
    """A launch that also stores a later launch's snapshot scores, and that
    launch's column partials from them, match the plain launches bit for bit."""
    blocks, weights = _partial_inputs(tokens, valid_blocks, seed=valid_blocks + 20)
    later = _score_weights(tokens + 50)
    combine = _combine_inputs(tokens, seed=tokens + 30)
    assert attn_res.attn_res_column_partials_serve(tokens, valid_blocks)
    expected_first = _combined(combine, blocks, weights, _partial_scratch(tokens))
    expected_later = _combined(combine, blocks, later, _partial_scratch(tokens))

    scores, _ = _score_slots(tokens, valid_blocks)
    first = _combined(
        combine,
        blocks,
        weights,
        _partial_scratch(tokens),
        next_scores=(*later, scores),
    )
    columns = _combined(combine, blocks, later, _partial_scratch(tokens), scores=scores)
    for got, want in zip(first + columns, expected_first + expected_later, strict=True):
        assert torch.equal(got, want)


def test_attn_res_column_partial_chain_keeps_every_bit():
    """The c1 decode sequence over 1 to 8 snapshots: each block's combined
    launches fold the previous launch's side-B partial into their input and,
    where the snapshot count allows, hand the layer after next its scores;
    every mix and partial matches the plain chain bit for bit."""
    tokens, launches = 8, 10
    generator = torch.Generator(device="cuda").manual_seed(5)
    stored = torch.randn(8, tokens + 5, HIDDEN, device="cuda", generator=generator)
    stored = stored.to(torch.bfloat16)[:, :tokens]
    for valid_blocks in range(1, 9):
        blocks = stored[:valid_blocks]
        consumers = [_score_weights(100 * valid_blocks + i) for i in range(launches)]
        combines = [
            _combine_inputs(tokens, seed=valid_blocks + 40 * i) for i in range(launches)
        ]
        scored = attn_res.attn_res_column_partials_serve(tokens, valid_blocks)
        results = []
        for with_scores in (False, True):
            chain = []
            slots = _score_slots(tokens, valid_blocks)
            partial = combines[0]["partial"]
            for i in range(launches):
                combine = dict(combines[i], partial=partial)
                kwargs = {}
                if with_scores and scored:
                    if i > 0:
                        kwargs["scores"] = slots[(i + 1) % 2]
                    if i + 1 < launches:
                        kwargs["next_scores"] = (*consumers[i + 1], slots[i % 2])
                scratch = _partial_scratch(tokens)
                chain.append(
                    _combined(combine, blocks, consumers[i], scratch, **kwargs)
                )
                partial = tuple(t.clone() for t in scratch[1])
            results.append(chain)
        for plain, scored_launch in zip(*results, strict=True):
            for got, want in zip(scored_launch, plain, strict=True):
                assert torch.equal(got, want), valid_blocks


def test_attn_res_column_partials_token_counts_reuse_compilation():
    valid_blocks = 4

    def launches(tokens):
        blocks, weights = _partial_inputs(tokens, valid_blocks, seed=tokens)
        combine = _combine_inputs(tokens, seed=tokens + 1)
        later = _score_weights(tokens + 2)
        scores, next_scores = _score_slots(tokens, valid_blocks)
        _combined(
            combine,
            blocks,
            weights,
            _partial_scratch(tokens),
            next_scores=(*later, scores),
        )
        _combined(
            combine,
            blocks,
            later,
            _partial_scratch(tokens),
            scores=scores,
            next_scores=(*weights, next_scores),
        )
        _combined(
            combine, blocks, weights, _partial_scratch(tokens), scores=next_scores
        )

    launches(4)
    with assert_no_triton_compile(gluon_attn_res_partial_dual_gfx1250):
        for tokens in (1, 3, 8, 17, 32):
            launches(tokens)


def test_attn_res_column_partials_need_scored_sizes_and_split_combines():
    tokens = 8
    blocks, weights = _partial_inputs(tokens, 1, seed=1)
    combine = _combine_inputs(tokens, seed=2)
    scores, _ = _score_slots(tokens, 1)
    # One snapshot runs sixteen warps, whose scores no launch stores.
    assert not attn_res.attn_res_column_partials_serve(tokens, 1)
    with pytest.raises(ValueError, match="column partials"):
        _combined(combine, blocks, weights, _partial_scratch(tokens), scores=scores)
    blocks, weights = _partial_inputs(tokens, 4, seed=3)
    scores, _ = _score_slots(tokens, 4)
    scratch_a, scratch_b = _partial_scratch(tokens)
    with pytest.raises(ValueError, match="column partials"):
        # A combine partial in side B's buffers needs the in-order launch.
        attn_res.attn_res_combine_partial_dual_gfx1250(
            combine["prefix"],
            combine["weight"],
            combine["out_weight"],
            1e-5,
            1e-5,
            scratch_b,
            torch.empty_like(combine["prefix"]),
            blocks,
            *weights,
            1e-6,
            scratch_a,
            scratch_b,
            scores=scores,
        )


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
