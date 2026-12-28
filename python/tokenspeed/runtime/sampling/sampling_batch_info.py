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

import dataclasses
import threading
from collections.abc import Callable

import torch

from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ


def request_vocab_mask(
    vocab_mask: torch.Tensor, requests: slice, *, mask_width: int, prefill: bool
) -> torch.Tensor:
    """The grammar-mask rows of ``requests``' output rows.

    ``vocab_mask`` is request-major, ``mask_width`` rows per request. A
    prefill request owns one output row, its first mask row; a decode request
    owns all ``mask_width``, one per verify column.
    """
    mask = vocab_mask[requests.start * mask_width : requests.stop * mask_width]
    return mask[::mask_width] if prefill else mask


@dataclasses.dataclass
class SamplingBatchInfo:
    # Basic batched sampling params. The standard hot path leaves them None;
    # sampling backends gather params from their own pool-indexed buffers.
    temperatures: torch.Tensor | None = None
    top_ps: torch.Tensor | None = None
    top_ks: torch.Tensor | None = None
    min_ps: torch.Tensor | None = None

    # Masking tensors for grammar-guided structured outputs
    vocab_size: int = 0
    grammars: list | None = None
    vocab_mask: torch.Tensor | None = None
    # Backend-specific in-place fn ``(logits, vocab_mask) -> None``,
    # bound by ``capturable_grammar.bind_grammar_mask_buf`` so the
    # captured sampler can apply the bitmask without branching on
    # backend.
    apply_vocab_mask: Callable[[torch.Tensor, torch.Tensor], None] | None = None

    # An event used for overlap schedule
    sampling_info_done: threading.Event | None = None

    # int64[bs] — req_pool_idx per batch row. Sampling backends gather
    # their pool-indexed scalar buffers (temperature / top_k / top_p /
    # seeds / penalties / logit_bias / counts) against this index.
    req_pool_indices: torch.Tensor | None = None

    # Borrowed execution inputs, not sampler-owned state. The frontier is
    # pool-indexed; extend_lengths covers the leading prefill requests only.
    # Remaining requests predict after their first input, even for verify N>1.
    # The frontier is required by paths that consume sampling offsets; None
    # is allowed only when the selected sampler does not use positions.
    valid_cache_lengths: torch.Tensor | None = None
    extend_lengths: torch.Tensor | None = None

    # fp32[pool_rows, N, vocab] — RuntimeStates.draft_probs, read-only
    # reference, present only under --enable-speculative-sampling. Verify
    # gathers its rows by `req_pool_indices` inside the captured graph and
    # runs the draft-prob accept rule; None selects the target-only rule.
    draft_probs: torch.Tensor | None = None

    # RuntimeStates.future_draft_q, read-only reference: the sparse draft q
    # the DFlash2 walk records per pool slot under --enable-speculative-sampling
    # (and EAGLE-Harness sampled trees, whose verify reads it through
    # TreeVerifyBatch instead). Chain verifiers that support sparse q (the
    # Triton backend and, on NVIDIA CUDA, the FlashInfer / FlashInferFull
    # backends—plus FlashInfer block verify up to width 32) read it by
    # `req_pool_indices` inside the captured graph; None selects the
    # target-only rule (or dense draft_probs when set).
    draft_q: DraftTreeQ | None = None

    # First batch row this info covers, relative to the step's full batch.
    # Per-step row-indexed backend buffers (the coin buffers a mixed round's
    # prepare_step filled in prefill-then-decode order) must be read at this
    # offset — a MIXED round's verify() sees only the decode suffix.
    batch_row_offset: int = 0

    # Device
    device: str = "cuda"

    def __getitem__(self, s: slice) -> SamplingBatchInfo:
        """Row-slice batch-indexed fields; pool/scalar fields pass through.

        Used by hybrid-batch samplers (MIXED + spec-dec) that apply
        different sampler ops to a prefix vs suffix of rows. Only ``slice``
        is supported — int indexing would yield 0-dim tensors and break
        downstream gathers.
        """
        if not isinstance(s, slice):
            raise TypeError(
                f"SamplingBatchInfo only supports slice indexing, got {type(s).__name__}"
            )

        def _slice(t):
            return t[s] if t is not None else None

        extend_lengths = self.extend_lengths
        if extend_lengths is not None:
            start, stop, step = s.indices(self.req_pool_indices.numel())
            extend_lengths = extend_lengths[
                start : min(stop, extend_lengths.numel()) : step
            ]
            if extend_lengths.numel() == 0:
                extend_lengths = None

        return dataclasses.replace(
            self,
            temperatures=_slice(self.temperatures),
            top_ps=_slice(self.top_ps),
            top_ks=_slice(self.top_ks),
            min_ps=_slice(self.min_ps),
            req_pool_indices=_slice(self.req_pool_indices),
            extend_lengths=extend_lengths,
            vocab_mask=_slice(self.vocab_mask),
            grammars=_slice(self.grammars),
            batch_row_offset=self.batch_row_offset + (s.start or 0),
        )
