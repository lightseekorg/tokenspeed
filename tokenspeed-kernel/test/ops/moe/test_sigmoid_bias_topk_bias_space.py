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

"""Tests for explicit bias_space ('logit' vs 'score') on sigmoid-bias top-k routing."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.ops.moe._triton.minimax_topk import (
    _minimax_biased_grouped_topk_kernel,
    minimax_biased_grouped_topk,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _by_expert(
    weights: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort each row's routes by expert id; kernels may return them in any order."""
    order = torch.argsort(ids, dim=-1)
    return weights.gather(1, order), ids.gather(1, order)


def _reference_sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    routed_scale: float,
    bias_space: str,
    num_non_padded: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain-PyTorch biased-sigmoid top-k in score or logit bias space."""
    logits_f32 = logits.float()
    scores = torch.sigmoid(logits_f32)
    bias_f32 = bias.float().unsqueeze(0)
    keys = logits_f32 + bias_f32 if bias_space == "logit" else scores + bias_f32
    topk_ids = torch.topk(keys, k=top_k, dim=-1, sorted=True).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if num_non_padded is not None:
        topk_ids[num_non_padded:] = -1
        topk_weights[num_non_padded:] = 0.0
    return topk_weights, topk_ids


@pytest.mark.parametrize("bias_space", ["logit", "score"])
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 257, 1025])
def test_nemochonk_512_top10_matches_reference(
    bias_space: str, num_tokens: int
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(2026 + num_tokens)
    logits = torch.randn(
        num_tokens, 512, device="cuda", dtype=torch.float32, generator=gen
    )
    # Bias magnitude large enough to meaningfully shift selection between spaces.
    bias = torch.randn(512, device="cuda", dtype=torch.float32, generator=gen) * 0.75

    weights, ids = moe_topk(
        logits,
        10,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        bias_space=bias_space,
    )
    ref_weights, ref_ids = _reference_sigmoid_bias_topk(
        logits,
        bias,
        top_k=10,
        routed_scale=3.16,
        bias_space=bias_space,
    )
    weights_s, ids_s = _by_expert(weights, ids)
    ref_weights_s, ref_ids_s = _by_expert(ref_weights, ref_ids)
    assert torch.equal(ids_s, ref_ids_s)
    torch.testing.assert_close(weights_s, ref_weights_s, atol=1e-5, rtol=1e-5)
    # Normalized weights scaled by 3.16 sum to 3.16 per token.
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.full((num_tokens,), 3.16, device="cuda", dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )


def test_logit_and_score_bias_spaces_select_different_experts() -> None:
    """Confirm logit-space and score-space selection are genuinely distinct."""
    # Expert 0 has high logit (+5.0, sigmoid ~0.9933) and bias 0.0 -> logit+bias=5.0, score+bias=0.9933.
    # Expert 1 has logit 0.0 (sigmoid 0.5) and bias 1.0 -> logit+bias=1.0, score+bias=1.5.
    logits = torch.full((1, 16), -10.0, device="cuda", dtype=torch.float32)
    logits[0, 0] = 5.0
    logits[0, 1] = 0.0
    bias = torch.zeros(16, device="cuda", dtype=torch.float32)
    bias[1] = 1.0

    w_logit, id_logit = moe_topk(
        logits,
        1,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        bias_space="logit",
    )
    w_score, id_score = moe_topk(
        logits,
        1,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        bias_space="score",
    )
    assert id_logit.item() == 0
    assert id_score.item() == 1
    torch.testing.assert_close(w_logit, torch.full_like(w_logit, 3.16))
    torch.testing.assert_close(w_score, torch.full_like(w_score, 3.16))


@pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="only the NVIDIA kernel bounds routes by num_token_non_padded",
)
@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_non_padded_masking_and_torch_solution(bias_space: str) -> None:
    gen = torch.Generator(device="cuda").manual_seed(99)
    logits = torch.randn(16, 512, device="cuda", dtype=torch.float32, generator=gen)
    bias = torch.randn(512, device="cuda", dtype=torch.float32, generator=gen) * 0.5
    live = torch.tensor([11], device="cuda", dtype=torch.int32)

    weights, ids = moe_topk(
        logits,
        10,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        num_token_non_padded=live,
        bias_space=bias_space,
    )
    ref_weights, ref_ids = _reference_sigmoid_bias_topk(
        logits,
        bias,
        top_k=10,
        routed_scale=3.16,
        bias_space=bias_space,
        num_non_padded=11,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, atol=1e-5, rtol=1e-5)

    # PyTorch reference solution also honors bias_space.
    tw, ti = moe_topk(
        logits[:11],
        10,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        bias_space=bias_space,
        solution="torch",
    )
    sort_t = torch.argsort(ti, dim=-1)
    sort_r = torch.argsort(ref_ids[:11], dim=-1)
    assert torch.equal(ti.gather(1, sort_t), ref_ids[:11].gather(1, sort_r))
    torch.testing.assert_close(
        tw.gather(1, sort_t), ref_weights[:11].gather(1, sort_r), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_padded_batch_on_a_router_without_bounded_routing(bias_space: str) -> None:
    """A router that does not declare num_token_non_padded (the torch route)
    still serves a padded batch: it routes as for an unpadded batch and the
    padded rows are masked to id -1 and weight 0. A live row whose sigmoid
    weights all underflow keeps zero weights instead of NaN."""
    logits = torch.randn(
        3, 64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)
    )
    logits[1] = -128.0
    bias = torch.zeros(64, device="cuda")
    kw = dict(
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=1.0,
        correction_bias=bias,
        bias_space=bias_space,
        solution="torch",
    )
    weights, ids = moe_topk(
        logits,
        4,
        num_token_non_padded=torch.tensor([2], device="cuda", dtype=torch.int32),
        **kw,
    )
    live_weights, live_ids = moe_topk(logits[:2], 4, **kw)
    assert torch.isfinite(weights).all()
    assert (ids[2] == -1).all() and (weights[2] == 0).all()
    assert torch.equal(ids[:2], live_ids)
    assert torch.equal(weights[:2], live_weights)
    assert (weights[1] == 0).all()


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_no_triton_recompile_across_tokens_and_scales(bias_space: str) -> None:
    logits = torch.randn(1100, 512, device="cuda", dtype=torch.float32)
    bias = torch.randn(512, device="cuda", dtype=torch.float32)
    moe_topk(
        logits[:4],
        10,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=3.16,
        correction_bias=bias,
        bias_space=bias_space,
    )
    with assert_no_triton_compile(_minimax_biased_grouped_topk_kernel):
        for rows, scale in ((1, 3.16), (17, 1.0), (512, 2.5), (1025, 3.16)):
            moe_topk(
                logits[:rows],
                10,
                score_function="sigmoid",
                selection_method="topk",
                renormalize=True,
                routed_scaling_factor=scale,
                correction_bias=bias,
                bias_space=bias_space,
            )


def test_invalid_or_missing_bias_space_rejected() -> None:
    logits = torch.randn(4, 32, device="cuda", dtype=torch.float32)
    bias = torch.zeros(32, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="bias_space"):
        moe_topk(
            logits,
            4,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            correction_bias=bias,
        )
    with pytest.raises(ValueError, match="bias_space"):
        moe_topk(
            logits,
            4,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            correction_bias=bias,
            bias_space="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="bias_space"):
        minimax_biased_grouped_topk(  # type: ignore[call-arg]
            logits,
            logits,
            bias,
            topk=4,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
        )
    with pytest.raises(ValueError, match="bias_space"):
        minimax_biased_grouped_topk(
            logits,
            logits,
            bias,
            topk=4,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            bias_space="invalid",  # type: ignore[arg-type]
        )
