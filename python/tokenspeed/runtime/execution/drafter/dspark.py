# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Static DSpark drafter.

Static Markov head and fixed verify window. Each Markov step uses the shared
sampler, on this rank's vocabulary shard when the sampled rows stay sharded.
No confidence head / SPS-STS / ragged verify.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

from tokenspeed_kernel.ops.sampling.draft import prepare_draft_anchor

# Bypasses the registry: tokenspeed-kernel has no family-level Markov logits op.
from tokenspeed_kernel.ops.sampling.triton import dspark_markov_shard_logits
from typing_extensions import override

from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.dspark import VanillaMarkov
from tokenspeed.runtime.utils.nvtx import nvtx_range


class DSpark(DFlash):
    """DFlash block drafter + a Markov head (semi-autoregressive proposal)."""

    sample_from_anchor = True
    spec_algorithm = "DSPARK"
    supports_speculative_sampling = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.markov_head = getattr(self.model, "markov_head", None)
        if self.markov_head is None:
            raise ValueError(
                "DSPARK requires the draft model to define a markov_head "
                "(use a DSparkDraftModel checkpoint with markov_rank > 0)."
            )
        # Set by keep_draft_logits_vocab_sharded: sampled steps stay on this rank's shard.
        self._samples_vocab_shard = False

    @override
    def keep_draft_logits_vocab_sharded(
        self,
        supports: Callable[[torch.dtype, int, int], bool],
        vocab_start: int,
    ) -> bool:
        """Sample each Markov step on this rank's shard of the target's head.

        The step adds the Markov bias to the raw shard logits, so a processor
        that scales or softcaps its logits keeps the gathered rows, as do a
        shard the Markov head does not cover and weights other than BF16.

        Args:
            supports: The verifier's ``supports_vocab_shard``.
            vocab_start: Global token id of the target head's shard column 0.

        Returns:
            Whether the sampled steps stay on this rank's shard.
        """
        if self._shares_dp_head:
            return False
        head = self.lm_head
        processor = self.logits_processor
        markov = self.markov_head
        if (
            not isinstance(head, VocabParallelEmbedding)
            or int(head.shard_indices.org_vocab_start_index) != vocab_start
            or processor.logit_scale is not None
            or processor.final_logit_softcapping
            or not isinstance(markov, VanillaMarkov)
            or vocab_start + int(head.shard_indices.num_org_elements)
            > int(markov.markov_w2.weight.shape[0])
            or head.weight.dtype != torch.bfloat16
            or markov.markov_w1.weight.dtype != torch.bfloat16
            or markov.markov_w2.weight.dtype != torch.bfloat16
            or not processor.keep_sampled_logits_vocab_sharded(head, supports)
        ):
            return False
        self._samples_vocab_shard = True
        return True

    @nvtx_range("dspark_sample_block", color="purple")
    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        block_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Semi-autoregressive proposal using the configured shared draft sampler."""
        self._require_draft_sampler()
        if block_logits is None:
            block_logits = self._block_base_logits(
                draft_hidden, full_vocab=not self._samples_vocab_shard
            )
        if self._samples_vocab_shard:
            next_tokens[:, 0] = block_ids[:, 0]
            self._sampled_shard_walk(block_logits, next_tokens)
        else:
            self._sampled_walk(block_logits, block_ids[:, 0], next_tokens)
        return next_tokens

    def _sampled_walk(
        self,
        block_logits: torch.Tensor,
        anchors: torch.Tensor,
        next_tokens: torch.Tensor,
    ) -> None:
        """Gather the anchor once, then reuse the latent after each bias GEMM."""
        table = self.markov_head.markov_w1.weight
        latent = prepare_draft_anchor(table, anchors, next_tokens[:, 0])
        for k in range(1, self.spec_num_tokens):
            logits = block_logits[k - 1]
            last = k == self.spec_num_tokens - 1
            self.draft_sampler.propose(
                logits,
                step=k - 1,
                bias=self._project_step_bias(latent, 0, logits.shape[-1]),
                out=next_tokens[:, k],
                next_embedding=None if last else (table, latent),
            )

    def _sampled_shard_walk(
        self, block_logits: torch.Tensor, next_tokens: torch.Tensor
    ) -> None:
        """Sample ``next_tokens[:, 1:]`` from this rank's shard of each step's logits."""
        start = int(self.lm_head.shard_indices.org_vocab_start_index)
        columns = int(block_logits.shape[-1])
        embedding = self.markov_head.markov_w1.weight
        projection = self.markov_head.markov_w2.weight[start : start + columns]
        # Each step's record reads its logits before the next step rewrites them.
        logits = torch.empty_like(block_logits[0])
        for k in range(1, self.spec_num_tokens):
            dspark_markov_shard_logits(
                block_logits[k - 1],
                next_tokens[:, k - 1],
                embedding,
                projection,
                logits,
            )
            shard = self.logits_processor.sampled_vocab_shard(logits, self.lm_head)
            next_tokens[:, k].copy_(
                self.draft_sampler.propose_vocab_shard(shard, step=k - 1)
            )
        next_tokens.clamp_(min=0)

    def _block_base_logits(
        self, draft_hidden: torch.Tensor, *, full_vocab: bool
    ) -> torch.Tensor:
        """Project the block once; each proposal step consumes its own slice.

        Args:
            draft_hidden: ``[rows, positions, hidden]`` block hidden states.
            full_vocab: Require gathered, scaled and softcapped logits for
                sampling. Otherwise retain raw logits for a vocabulary shard;
                replicated heads use their usual logits processing.

        Returns:
            ``[positions, rows, vocab]`` logits, with zero columns for an empty
            local vocabulary shard. Projection errors propagate to the caller.
        """
        head = self.lm_head
        rows, positions, _ = draft_hidden.shape
        flat = draft_hidden.reshape(rows * positions, -1)
        if full_vocab or not hasattr(head, "shard_indices"):
            # Full-vocabulary sampling keeps a private gather buffer across steps.
            metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
            logits = self.logits_processor._get_logits(
                flat,
                head,
                metadata,
                require_full_vocab=full_vocab,
            )
            return logits.view(rows, positions, logits.shape[-1]).transpose(0, 1)
        num_org = int(head.shard_indices.num_org_elements)
        weight = head.weight
        logits = torch.matmul(flat.to(weight.dtype), weight[:num_org].T)
        return logits.view(rows, positions, num_org).transpose(0, 1).contiguous()

    def _make_step_bias_fn(self, prev_tokens: torch.Tensor):
        """Build the per-position additive-bias hook for the Markov head.

        Returns a closure ``bias_fn(vocab_start, count) -> [rows, count]`` that
        supplies the Markov correction for a requested global vocab slice.

        The Markov head only spans the original vocab (``markov_w2`` has
        ``vocab_size`` rows). Any part of a requested slice that falls beyond
        that range -- i.e. the target LM head's *added* vocab shard -- gets a
        zero bias, so added tokens keep their plain base logit and only compete
        unbiased.
        """
        vocab_size = self.markov_head.markov_w2.weight.shape[0]
        latent = self.markov_head.get_prev_latent(prev_tokens.clamp(0, vocab_size - 1))
        return partial(self._project_step_bias, latent)

    def _project_step_bias(
        self, latent: torch.Tensor, vocab_start: int, count: int
    ) -> torch.Tensor:
        weight = self.markov_head.markov_w2.weight
        end = vocab_start + count
        if vocab_start >= 0 and end <= weight.shape[0]:
            return torch.matmul(latent.to(weight.dtype), weight[vocab_start:end].T)
        # Added vocabulary columns have no Markov correction.
        bias = latent.new_zeros((latent.shape[0], count))
        lo, hi = max(vocab_start, 0), min(end, weight.shape[0])
        if hi > lo:
            real = torch.matmul(latent.to(weight.dtype), weight[lo:hi].T)
            bias[:, lo - vocab_start : hi - vocab_start] = real.to(bias.dtype)
        return bias
