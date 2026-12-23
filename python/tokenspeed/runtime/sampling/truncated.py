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

"""Fixed-shape truncated sampling in the executor's prediction-row layout."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.sampling.full_vocab import truncated_scores

from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput


@dataclass(frozen=True)
class TruncatedTopK:
    """Static binary capacity with independent per-admission cutoffs."""

    k: int

    def prepare(self, logits: torch.Tensor) -> None:
        """Warm the same selector, scatter and pack as the captured sampler."""
        limits = logits.new_zeros((logits.shape[0], 2), dtype=torch.float32)
        scores = truncated_scores(logits, limits, k=self.k)
        scores.write_(
            torch.empty_like(
                logits, dtype=torch.float32, memory_format=torch.contiguous_format
            ),
            probabilities=False,
        )
        # DFlash graphs verify chains. Their first-token draw otherwise
        # compiles the sparse sampler on the first live prefill.
        slots = limits.new_zeros(logits.shape[0], dtype=torch.int64)
        tokens = limits.new_empty(logits.shape[0], dtype=torch.int32)
        scores.draw(slots, slots, slots, tokens)
        scores.pack(tokens)

    def begin(
        self,
        output: LogitsProcessorOutput,
        layout: ForwardOutputLayout,
        slots: torch.Tensor,
        pool: torch.Tensor,
        *,
        truncated_only: bool,
    ) -> None:
        """Read cutoffs on device so capture never specializes on the live requests."""
        indices = slots[layout.prefill_slice]
        if layout.num_decodes:
            decode = slots[layout.decode_request_slice]
            if layout.decode_width > 1:
                decode = decode.repeat_interleave(layout.decode_width)
            indices = (
                torch.cat((indices, decode)) if layout.num_prefill_outputs else decode
            )
        limits = pool.index_select(0, indices)
        logits = output.next_token_logits.float().contiguous()
        scores = truncated_scores(logits, limits, k=self.k)
        if not truncated_only:
            scores.write_(logits, probabilities=False)
            output.next_token_logits = logits
        output.truncated_scores = scores

    def finish(self, output: LogitsProcessorOutput, tokens: torch.Tensor) -> None:
        """Emit one fixed-width row per prediction. Commit trims unaccepted rows."""
        scores = output.truncated_scores
        packed, sampled = scores.pack(tokens)
        output.full_vocab_topk = packed
        output.full_vocab_logprobs = sampled
        # A co-batched ordinary request retains its original logprob convention.
        if output.next_token_logprobs is None:
            output.next_token_logprobs = sampled
        else:
            output.next_token_logprobs = torch.where(
                scores.ids[:, 0] >= 0, sampled, output.next_token_logprobs
            )
        output.truncated_scores = None
