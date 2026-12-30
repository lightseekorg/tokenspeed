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

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import blockwise_logprobs
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

from tokenspeed.runtime.configs.numerics import BLOCKWISE_LOGPROB_ORDERS
from tokenspeed.runtime.sampling.tree_verify import packed_accepted_path_rows
from tokenspeed.runtime.utils import crash_on_warnings, get_colorful_logger

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.sampling.full_vocab import FullVocabScores

logger = get_colorful_logger(__name__)

# Smallest positive value per dtype, used as the lower bound for `uniform_`
# draws that feed rejection-sampling kernels. A coin of exact 0 silently
# accepts a zero-probability draft in `chain_speculative_sampling_target_only`
# (the kernel condition `coin <= target_prob / threshold_acc` reduces to
# `0 <= 0`), so the coin must be strictly positive.
COIN_EPS = {
    torch.float32: torch.finfo(torch.float32).tiny,
    torch.bfloat16: torch.finfo(torch.bfloat16).tiny,
}


def coin_eps(dtype: torch.dtype) -> float:
    """Lower bound for uniform coin draws of the given dtype. See COIN_EPS."""
    return COIN_EPS[dtype]


def nan_guard_logits(
    logits: torch.Tensor,
    enable_nan_detection: bool,
) -> torch.Tensor:
    """Replace NaNs with -1e5 and optionally crash; no-op when detection is disabled."""
    if not enable_nan_detection:
        return logits

    if not torch.any(torch.isnan(logits)):
        return logits

    logger.warning("Detected errors during sampling! NaN in the logits.")
    logits = torch.where(torch.isnan(logits), torch.full_like(logits, -1e5), logits)
    if crash_on_warnings():
        raise ValueError("Detected errors during sampling! NaN in the logits.")
    return logits


def gather_token_logprobs_torch(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    *,
    logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the selected token's log probability for each logits row.

    The one logprob arithmetic for sampled and prompt rows (see
    ``docs/design/numerics.md``): an fp32 log-softmax over the row, gathered
    at the token. ``dtype=torch.float32`` converts bf16 logits inside the
    kernel (an exact widening) instead of materializing an fp32 copy of the
    ``[rows, vocab]`` tensor first. Both consumers call this function, so a
    token's prompt and output logprobs are the same number by construction.

    ``logprobs`` is that log-softmax of ``logits`` when the caller already
    computed it (the prompt chunk loop reads a chunk's logprobs, top-k and
    requested token ids from one tensor); None computes it here.
    """
    if logprobs is None:
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    return logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def gather_token_logprobs(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    *,
    logprob_order: str,
    scores: FullVocabScores | None = None,
    prediction_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return each row's log probability of ``tokens`` in the launch's order.

    Args:
        logits: ``[rows, vocab]`` logits.
        tokens: ``[rows]`` integer token ids.
        logprob_order: "torch" uses torch.log_softmax; "blockwise" uses
            fixed 32768-wide blocks and negative cross-entropy;
            "blockwise-direct" uses the same blocks and direct subtraction.
            Suffix either with "-16384" to select 16384-wide blocks.
        scores: Original-logit normalizer, reused only for the same reduction
            provider and order. Omit when a grammar mask changed the logits.
        prediction_rows: Prediction-row mapping for tree/packed verification.

    Returns:
        ``[rows]`` fp32 log probabilities.

    Raises:
        ValueError: If ``logprob_order`` is unknown.
    """
    if scores is not None and BLOCKWISE_LOGPROB_ORDERS.get(logprob_order) == (
        scores.vocab_block,
        scores.form,
    ):
        # A pinned export provider must not change ordinary co-batched scores.
        kernel = select_kernel(
            "sampling",
            "block_sumexp",
            format_signature(shifted=dense_tensor_format(torch.float32)),
            features=frozenset({"batch_invariant"}),
        )
        if kernel.name == scores.kernel_name:
            return scores.sampled_logprobs(tokens, prediction_rows=prediction_rows)
    if prediction_rows is not None:
        logits = logits.index_select(0, prediction_rows)
    if logprob_order in BLOCKWISE_LOGPROB_ORDERS:
        vocab_block, form = BLOCKWISE_LOGPROB_ORDERS[logprob_order]
        return blockwise_logprobs(
            logits,
            tokens.to(torch.int64),
            vocab_block=vocab_block,
            form=form,
        )
    if logprob_order != "torch":
        raise ValueError(f"Unknown logprob order: {logprob_order!r}")
    return gather_token_logprobs_torch(logits, tokens)


def gather_packed_token_logprobs(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    accept_index: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    logprob_order: str,
    scores: FullVocabScores | None = None,
) -> torch.Tensor:
    """Score emitted IDs on their packed target rows, retaining fixed output shape."""
    if logits.shape[0] == 0:
        return logits.new_zeros(tokens.shape, dtype=torch.float32)
    if (
        scores is None
        and logits.is_cuda
        and tokens.numel() > logits.shape[0]
        and accept_index.shape[1] == 8
        and 0 < accept_index.shape[0] <= 12
        and query_start_loc.shape == (accept_index.shape[0] + 1,)
        and logprob_order in BLOCKWISE_LOGPROB_ORDERS
        and accept_index.is_contiguous()
        and query_start_loc.is_contiguous()
        and torch.version.hip is None
    ):
        from tokenspeed_kernel.ops.sampling.triton.w8_rows import logprob_rows

        rows = logprob_rows(accept_index, query_start_loc, logits.shape[0])
        vocab_block, form = BLOCKWISE_LOGPROB_ORDERS[logprob_order]
        return blockwise_logprobs(
            logits, tokens, vocab_block=vocab_block, form=form, prediction_rows=rows
        )
    rows = packed_accepted_path_rows(accept_index, query_start_loc)
    # A trailing inactive request's anchor is the exclusive end of the logits.
    return gather_token_logprobs(
        logits,
        tokens,
        logprob_order=logprob_order,
        scores=scores,
        prediction_rows=rows.clamp_max(logits.shape[0] - 1),
    )


def top_token_logprobs(
    logits: torch.Tensor,
    top_k: int,
    *,
    logprobs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each row's ``top_k`` most likely tokens, most likely first.

    The one top-k arithmetic for prompt rows and sampled rows, in torch's
    logprob order (the ingress refuses top-k under any other): the fp32
    log-softmax ``gather_token_logprobs_torch`` gathers from, so a token's
    value in its row's top-k is the logprob gathered for it, bit for bit.

    Args:
        logits: ``[rows, vocab]`` logits.
        top_k: Tokens per row; a ``top_k`` past the vocabulary returns every
            token.
        logprobs: The rows' fp32 log-softmax when the caller already
            computed it; None computes it here.

    Returns:
        ``[rows, min(top_k, vocab)]`` fp32 log probabilities and the int64
        ids of those tokens.
    """
    if logprobs is None:
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    values, ids = logprobs.topk(min(top_k, logprobs.shape[-1]), dim=-1)
    return values, ids
