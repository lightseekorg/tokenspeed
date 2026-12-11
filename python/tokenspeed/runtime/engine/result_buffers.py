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

"""Host result buffers consumed synchronously by the Rust completion query."""

from __future__ import annotations

import numpy as np
import torch

from tokenspeed.runtime.execution.draft_bootstrap import (
    HIDDEN,
    HIDDEN_HEADER,
    PROBABILITIES,
)
from tokenspeed.runtime.execution.types import ModelExecutionResult


def result_buffer(tensor: torch.Tensor | None) -> np.ndarray | None:
    """Export landed CPU storage without constructing per-element Python objects.

    The view retains the tensor's storage. Its caller must finish copying before
    releasing the result's reuse lease; retaining a view alone does not prevent
    an executor from overwriting a reusable host buffer. No device copy is
    performed here. Shape, strides, and dtype are preserved for Rust to validate.
    """
    if tensor is None:
        return None
    if tensor.device.type != "cpu":
        raise ValueError("result buffers must already be on the CPU")
    # ndarray supports both buffer exports and the legacy sequence reader.
    return tensor.numpy()


def completed_result(
    results: ModelExecutionResult,
    *,
    serving_compiles: tuple[int, float] | None,
    grammar_terminated_at: list[int] | None,
) -> tuple:
    """Export a landed forward in the Rust host's positional result layout.

    The caller waits for the copy event before entering here. Large numeric
    columns retain CPU storage as NumPy views, readable both through the buffer
    protocol and by older hosts using Python sequences. Rust copies before the
    caller releases the result's ownership/reuse lease.
    """

    def top(values, ids):
        return (
            (result_buffer(values), result_buffer(ids)) if values is not None else None
        )

    if results.full_vocab_topk is not None and (
        results.full_vocab_logprobs is None
        or results.full_vocab_logprobs.shape != results.full_vocab_topk.shape[:1]
    ):
        raise ValueError("binary rows and sampled logprobs have different lengths")
    logprobs = None
    if (
        results.input_token_logprobs is not None
        or results.input_top_logprobs_val is not None
        or results.output_top_logprobs_val is not None
        or results.full_vocab_topk is not None
    ):
        logprobs = (
            result_buffer(results.input_token_logprobs),
            top(results.input_top_logprobs_val, results.input_top_logprobs_idx),
            top(results.output_top_logprobs_val, results.output_top_logprobs_idx),
            (
                (
                    result_buffer(results.full_vocab_logprobs),
                    result_buffer(results.full_vocab_topk)
                    .astype("<i4", copy=False)
                    .view(np.uint8),
                )
                if results.full_vocab_topk is not None
                else None
            ),
        )
    next_input_ids = (
        results.next_input_ids.tolist() if results.next_input_ids is not None else None
    )
    draft_bootstrap = None
    if results.bootstrap_draft_hidden is not None:
        indices, hidden, rng = results.bootstrap_draft_hidden
        words = result_buffer(hidden.view(torch.int16)).astype("<i2", copy=False)
        draft_bootstrap = {
            index: HIDDEN
            + HIDDEN_HEADER.pack(int(seed), int(offset), row.shape[0])
            + row.tobytes()
            for index, row, (seed, offset) in zip(
                indices, words, result_buffer(rng), strict=True
            )
        }
        if next_input_ids is None:
            raise ValueError("draft hidden rows require bootstrap token ids")
        for index in indices:
            next_input_ids[index] = next_input_ids[index][:1]
    elif results.bootstrap_draft_probs is not None:
        indices, probs = results.bootstrap_draft_probs
        draft_bootstrap = {
            index: PROBABILITIES + row.tobytes()
            for index, row in zip(
                indices, result_buffer(probs).astype("<f4", copy=False), strict=True
            )
        }
    return (
        results.output_tokens.tolist(),
        results.output_lengths.tolist(),
        result_buffer(results.output_logprobs),
        (
            results.output_nan_flags.tolist()
            if results.output_nan_flags is not None
            else None
        ),
        next_input_ids,
        serving_compiles,
        grammar_terminated_at,
        logprobs,
        result_buffer(results.output_token_cumulative_probs),
        (
            results.output_request_ends.tolist()
            if results.output_request_ends is not None
            else None
        ),
        draft_bootstrap,
    )
