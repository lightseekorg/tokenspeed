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

"""Fused-vs-reference tests for the biased grouped-topk router kernel.

Covers the original MiniMax envelope (<=256 experts, topk<=8) and the widened
Kimi-K3 envelope (896 experts, topk=16) with the degenerate single-group
config both models use.
"""

import pytest
import torch
from tokenspeed_kernel.ops.moe._triton.minimax_topk import (
    _biased_grouped_topk_reference,
    minimax_biased_grouped_topk,
)

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)


def _run_both(num_tokens, num_experts, topk, renormalize, scale, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.empty(num_tokens, 8, device="cuda")  # only shape[0] is used
    logits = torch.randn(
        num_tokens, num_experts, device="cuda", generator=gen, dtype=torch.float32
    )
    bias = torch.randn(num_experts, device="cuda", generator=gen, dtype=torch.float32)

    fused_w, fused_i = minimax_biased_grouped_topk(
        hidden,
        logits,
        bias,
        topk=topk,
        renormalize=renormalize,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=scale,
        bias_space="score",
    )
    ref_w, ref_i = _biased_grouped_topk_reference(
        hidden,
        logits,
        bias,
        topk=topk,
        renormalize=renormalize,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=scale,
        bias_space="score",
    )
    return fused_w, fused_i, ref_w, ref_i


@pytest.mark.parametrize(
    "num_tokens,num_experts,topk",
    [
        (1, 256, 8),  # original MiniMax envelope
        (32, 256, 8),
        (1, 896, 16),  # Kimi-K3 envelope (widened)
        (32, 896, 16),
        (7, 896, 16),  # non-power-of-two token count
    ],
)
@pytest.mark.parametrize("renormalize", [True, False])
def test_fused_matches_reference(num_tokens, num_experts, topk, renormalize):
    fused_w, fused_i, ref_w, ref_i = _run_both(
        num_tokens, num_experts, topk, renormalize, scale=1.0, seed=1234
    )

    # Expert sets must match per token (order may differ: fused emits in
    # descending choice-score order, torch.topk is unsorted here).
    for t in range(num_tokens):
        assert set(fused_i[t].tolist()) == set(ref_i[t].tolist())

    # Weight for each chosen expert must match.
    for t in range(num_tokens):
        fused_map = dict(zip(fused_i[t].tolist(), fused_w[t].tolist()))
        ref_map = dict(zip(ref_i[t].tolist(), ref_w[t].tolist()))
        for e, w in ref_map.items():
            assert fused_map[e] == pytest.approx(w, rel=1e-5, abs=1e-6)


def test_routed_scaling_factor_applied():
    fused_w, _, ref_w, _ = _run_both(4, 896, 16, renormalize=True, scale=2.5, seed=99)
    assert fused_w.sum().item() == pytest.approx(ref_w.sum().item(), rel=1e-5)
    # renormalized weights times scale sum to scale per token
    assert fused_w.sum(dim=-1).cpu() == pytest.approx(torch.full((4,), 2.5), rel=1e-5)


@pytest.mark.parametrize("num_experts,topk", [(256, 8), (896, 16)])
def test_nan_padding_rows_stay_in_range(num_experts, topk):
    """Graph-padding rows can carry NaN logits; ids must stay in range and
    real rows must be unaffected (regression: OOB expert id 896 poisoned the
    downstream MoE kernel)."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(
        5, num_experts, device="cuda", generator=gen, dtype=torch.float32
    )
    logits[1] = float("nan")
    logits[3] = -float("inf")
    bias = torch.randn(num_experts, device="cuda", generator=gen)
    kw = dict(
        topk=topk,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        bias_space="score",
    )
    w, i = minimax_biased_grouped_topk(
        torch.empty(5, 8, device="cuda"), logits, bias, **kw
    )
    assert int(i.max()) < num_experts and int(i.min()) >= 0
    # real rows still match the reference
    ref_w, ref_i = _biased_grouped_topk_reference(
        torch.empty(5, 8, device="cuda"), logits, bias, **kw
    )
    for t in (0, 2, 4):
        assert set(i[t].tolist()) == set(ref_i[t].tolist())


def test_static_expert_map_applied_in_range():
    """EP static dispatch: ids are mapped logical->physical in-kernel; the
    OOB clamp must protect the map lookup, and mapped (physical) ids may
    legitimately exceed num_experts."""
    num_experts, topk = 896, 16
    gen = torch.Generator(device="cuda").manual_seed(3)
    logits = torch.randn(4, num_experts, device="cuda", generator=gen)
    logits[2] = float("nan")  # padding row exercises clamp + map together
    bias = torch.randn(num_experts, device="cuda", generator=gen)
    offset = 100  # physical = logical + 100 (mimics redundant-expert layout)
    l2p = torch.arange(offset, num_experts + offset, device="cuda", dtype=torch.int32)
    kw = dict(
        topk=topk,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        bias_space="score",
    )
    _, mapped = minimax_biased_grouped_topk(
        torch.empty(4, 8, device="cuda"),
        logits,
        bias,
        logical_to_physical_map=l2p,
        **kw
    )
    _, unmapped = minimax_biased_grouped_topk(
        torch.empty(4, 8, device="cuda"), logits, bias, **kw
    )
    assert torch.equal(mapped, unmapped + offset)
    assert int(unmapped.max()) < num_experts  # clamp held for the NaN row


def test_k3_shape_takes_fused_path():
    """896 experts / topk 16 must not silently fall back to the reference."""
    from unittest import mock

    import tokenspeed_kernel.ops.moe._triton.minimax_topk as tt

    with mock.patch.object(
        tt, "_biased_grouped_topk_reference", side_effect=AssertionError("fell back")
    ):
        minimax_biased_grouped_topk(
            torch.empty(2, 8, device="cuda"),
            torch.randn(2, 896, device="cuda"),
            torch.randn(896, device="cuda"),
            topk=16,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=1.0,
            bias_space="score",
        )


@pytest.mark.parametrize("renormalize", [True, False])
def test_bf16_weights_output(renormalize):
    """weights_dtype=bf16 emits sidecar-ready weights: fp32 math in-kernel,
    one rounding at the store (matches .to(bf16) of the fp32 output)."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.randn(4, 896, device="cuda", generator=gen)
    bias = torch.randn(896, device="cuda", generator=gen)
    kw = dict(
        topk=16,
        renormalize=renormalize,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        bias_space="score",
    )
    w32, i32 = minimax_biased_grouped_topk(
        torch.empty(4, 8, device="cuda"), logits, bias, **kw
    )
    w16, i16 = minimax_biased_grouped_topk(
        torch.empty(4, 8, device="cuda"),
        logits,
        bias,
        weights_dtype=torch.bfloat16,
        **kw
    )
    assert w16.dtype == torch.bfloat16
    assert torch.equal(i32, i16)
    torch.testing.assert_close(w16, w32.to(torch.bfloat16))


def test_score_space_multi_group_keeps_the_logits_precision():
    """Score-space routing runs the sigmoid in the logits' dtype: with BF16
    logits both leading scores round to 0.5, so the bias picks expert 0. A
    FP32 sigmoid would separate them and pick expert 1. Logit space adds the
    bias to the FP32 logits."""
    logits = torch.tensor([[0.0, 0.00390625, -4.0, -4.0]], dtype=torch.bfloat16)
    bias = torch.tensor([0.0005, 0.0, 0.0, 0.0])
    kw = dict(
        topk=1,
        renormalize=False,
        num_expert_group=2,
        topk_group=1,
        routed_scaling_factor=1.0,
    )
    hidden = torch.empty(1, 8)
    _, score_ids = _biased_grouped_topk_reference(
        hidden, logits, bias, bias_space="score", **kw
    )
    _, logit_ids = _biased_grouped_topk_reference(
        hidden, logits, bias, bias_space="logit", **kw
    )
    assert score_ids.tolist() == [[0]]
    assert logit_ids.tolist() == [[1]]


def test_reference_zeroes_padded_weights_with_their_ids():
    """The reference path (shapes past the fused kernel) gives padded rows
    weight 0 as well as id -1, as the fused kernel does."""
    logits = torch.zeros(3, 8)
    bias = torch.zeros(8)
    weights, ids = _biased_grouped_topk_reference(
        torch.empty(3, 8),
        logits,
        bias,
        topk=2,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        num_token_non_padded=torch.tensor([1], dtype=torch.int32),
        bias_space="score",
    )
    assert (ids[1:] == -1).all() and (weights[1:] == 0).all()
    assert (ids[0] >= 0).all() and (weights[0] > 0).all()


def test_strided_correction_bias_is_read_by_element():
    """A strided bias view is read element by element: with bias
    [0, 10, 0, 0][::2] = [0, 0] and logits [1, 0], top-1 is expert 0."""
    bias = torch.tensor([0.0, 10.0, 0.0, 0.0], device="cuda")[::2]
    logits = torch.tensor([[1.0, 0.0]], device="cuda")
    _, ids = minimax_biased_grouped_topk(
        torch.empty(1, 8, device="cuda"),
        logits,
        bias,
        topk=1,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        num_token_non_padded=torch.ones(1, device="cuda", dtype=torch.int32),
        bias_space="score",
    )
    assert ids.tolist() == [[0]]
