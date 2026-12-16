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

Static Markov head and fixed verify window (verify-all). Greedy by default;
--enable-speculative-sampling samples each Markov step through the shared
sampler, on this rank's vocabulary shard when the sampled rows stay sharded.
No confidence head / SPS-STS / ragged verify.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
from tokenspeed_kernel.ops.gemm import mm

# Bypasses the registry: the fused step uses the CuTe DSL distributed-argmax slots.
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    DistArgmaxState,
    MarkovArgmaxWorkspace,
    create_markov_argmax_workspace,
    markov_argmax_step,
    supports_markov_argmax_shape,
)
from tokenspeed_kernel.ops.sampling.draft import prepare_draft_anchor

# Bypasses the registry: tokenspeed-kernel has no family-level Markov logits op.
from tokenspeed_kernel.ops.sampling.triton import dspark_markov_shard_logits
from tokenspeed_kernel.platform import current_platform
from typing_extensions import override

from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import all_gather_single
from tokenspeed.runtime.execution.drafter._dspark_walk import (
    dspark_walk_finish,
    dspark_walk_round,
)
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import (
    LogitsMetadata,
    k3_lm_head_gfx1250,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.dspark import VanillaMarkov
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.nvtx import nvtx_range

# Rows the CDNA5 block projection takes on the decode GEMV.
_GEMV_LOGITS_MAX_ROWS = 16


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
        self._walk_words: torch.Tensor | None = None
        self._walk_gathered: torch.Tensor | None = None
        # Resolved by the first greedy walk outside graph capture.
        self._markov_argmax_resolved = False
        self._markov_argmax_workspace: MarkovArgmaxWorkspace | None = None
        # Set by keep_draft_logits_vocab_sharded: sampled steps stay on this rank's shard.
        self._samples_vocab_shard = False

    @override
    def _probe_dist_argmax_state(self) -> DistArgmaxState | None:
        if self._shares_dp_head:
            # The walk reads the request-major GEMM directly with strided rows.
            return None
        return super()._probe_dist_argmax_state()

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
        sampled = self.draft_sampler is not None
        # Only the bias follows the previous token; the projection does not.
        full_vocab = sampled and not self._samples_vocab_shard
        if block_logits is None:
            block_logits = self._block_base_logits(draft_hidden, full_vocab=full_vocab)
        if full_vocab:
            self._sampled_walk(block_logits, block_ids[:, 0], next_tokens)
            return next_tokens
        if not sampled and self._fused_walk_fits(block_logits):
            # Its first round writes the anchor into the block.
            self._fused_greedy_walk(block_logits, next_tokens, block_ids[:, 0])
            return next_tokens
        next_tokens[:, 0] = block_ids[:, 0]
        if sampled:
            self._sampled_shard_walk(block_logits, next_tokens)
            return next_tokens
        workspace = self._resolve_markov_argmax(block_logits)
        for k in range(1, self.spec_num_tokens):
            if workspace is not None:
                # One launch: bias, add, and cross-rank argmax after token k - 1.
                start = int(self.lm_head.shard_indices.org_vocab_start_index)
                markov_argmax_step(
                    workspace,
                    block_logits[k - 1],
                    next_tokens[:, k - 1],
                    self.markov_head.markov_w1.weight,
                    self.markov_head.markov_w2.weight[
                        start : start + workspace.vocab_per_rank
                    ],
                    start,
                    next_tokens[:, k],
                )
                continue
            # The Markov head embeds the previous token, so it must be in range
            # before this step, not after the loop: the anchor comes from the
            # target's last output (garbage during warmup) and each proposal
            # from a vocab-parallel argmax that can lose every shard. An
            # out-of-range id here indexes past the embedding table.
            self._greedy_argmax_vocab_parallel(
                draft_hidden[:, k - 1, :],
                out=next_tokens[:, k],
                bias_fn=self._make_step_bias_fn(next_tokens[:, k - 1]),
                base_logits=block_logits[k - 1],
            )
        next_tokens.clamp_(min=0)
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

    def _resolve_markov_argmax(
        self, block_logits: torch.Tensor
    ) -> MarkovArgmaxWorkspace | None:
        """The fused greedy step's workspace, resolved once outside capture.

        The fused kernel exchanges candidates through the distributed argmax's
        slots, so it runs exactly where that state exists; the other gates
        follow from the config, keeping every rank on the same path. None
        keeps the per-step bias GEMM and argmax.
        """
        if self._markov_argmax_resolved:
            return self._markov_argmax_workspace
        if is_current_stream_capturing(block_logits.device):
            return None  # allocation and compilation belong to warmup
        head = self.lm_head
        if not hasattr(head, "shard_indices"):
            # A replicated head has no distributed argmax to fuse into.
            self._markov_argmax_resolved = True
            return None
        state = self._dist_argmax_state
        embedding = self.markov_head.markov_w1.weight
        projection = self.markov_head.markov_w2.weight
        vocab_per_rank = int(block_logits.shape[-1])
        rank_dim = int(projection.shape[1])
        dtype = block_logits.dtype
        if (
            state is not None
            and embedding.dtype == dtype
            and projection.dtype == dtype
            # Every shard has its Markov rows, so no column needs a zero bias.
            and int(projection.shape[0]) >= int(head.org_vocab_size)
            and supports_markov_argmax_shape(vocab_per_rank, rank_dim, dtype)
        ):
            self._markov_argmax_workspace = create_markov_argmax_workspace(
                state,
                device=block_logits.device,
                max_rows=int(self.input_buffers.max_bs),
                vocab_per_rank=vocab_per_rank,
                rank_dim=rank_dim,
                dtype=dtype,
            )
        self._markov_argmax_resolved = True
        return self._markov_argmax_workspace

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
        weight = head.weight[:num_org]
        flat = flat.to(weight.dtype)
        if (
            flat.is_cuda
            and current_platform().is_cdna5
            and 0 < flat.shape[0] <= _GEMV_LOGITS_MAX_ROWS
            and num_org > 0
        ):
            # The decode GEMV the target's head takes at these rows; it sums K
            # in another order than hipBLASLt, so the logits differ in rounding.
            logits = mm(flat, weight)
        elif (k3_lm_head := k3_lm_head_gfx1250(flat, weight)) is not None:
            # The target's head GEMM at these rows; it too sums K otherwise.
            logits = k3_lm_head(flat, weight)
        else:
            logits = torch.matmul(flat, weight.T)
        # The shared-head walk reads strided rows; the compact-row argmax
        # used by other head layouts still needs the position-major copy.
        logits = logits.view(rows, positions, num_org).transpose(0, 1)
        return logits if self._shares_dp_head else logits.contiguous()

    def _fused_walk_fits(self, block_logits: torch.Tensor) -> bool:
        """Whether the greedy walk can take one launch and one exchange per round.

        Without a distributed argmax state the generic walk takes several
        launches and two all-gathers per round. A state, where the
        platform has one, keeps the walk it already fuses.

        Every test must come out the same on every rank: ranks taking
        different walks would issue different collectives.
        """
        markov = self.markov_head
        if not block_logits.is_cuda or not isinstance(markov, VanillaMarkov):
            return False
        # A replicated head (attention DP without LM-head TP) has no shard to walk.
        if not hasattr(self.lm_head, "shard_indices"):
            return False
        if self._dist_argmax_state is not None:
            return False
        head = self.lm_head
        org = int(head.org_vocab_size)
        tp = int(self.logits_processor.tp_size)
        latent_table = markov.markov_w1.weight
        bias_weight = markov.markov_w2.weight
        return (
            # No added vocab and equal unpadded shards: no rank is left with
            # an added lane or an empty shard, and shard ids are global ids.
            int(head.num_embeddings) == org
            and int(head.shard_indices.num_org_elements) * tp == org
            and org <= int(bias_weight.shape[0])
            and block_logits.dtype == torch.bfloat16
            and latent_table.dtype == bias_weight.dtype == torch.bfloat16
            and latent_table.is_contiguous()
            and bias_weight.is_contiguous()
        )

    def _ensure_walk_buffers(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """The walk's per-round words and their gathers, at max capacity.

        Allocated once, in warmup, for the same reason as the generic walk's
        gather scratch: graphs captured at small batch sizes must not record
        storage that a later, larger capture frees.
        """
        rounds = self.spec_num_tokens - 1
        max_bs = self._head_max_bs
        tp = int(self.logits_processor.tp_size)
        if self._walk_words is None or self._walk_words.device != device:
            with self.draft_model_runner.memory_saver_adapter.named_region("workspace"):
                self._walk_words = torch.zeros(
                    (rounds, max_bs), dtype=torch.int64, device=device
                )
                self._walk_gathered = torch.zeros(
                    (rounds, tp * max_bs), dtype=torch.int64, device=device
                )
        return self._walk_words, self._walk_gathered

    def _fused_greedy_walk(
        self,
        block_logits: torch.Tensor,
        next_tokens: torch.Tensor,
        anchor: torch.Tensor,
    ) -> None:
        """Fill ``next_tokens`` from ``anchor``, its column 0 included."""
        rows = int(next_tokens.shape[0])
        rounds = self.spec_num_tokens - 1
        tp = int(self.logits_processor.tp_size)
        start = int(self.lm_head.shard_indices.org_vocab_start_index)
        num_org = int(block_logits.shape[-1])
        latent_table = self.markov_head.markov_w1.weight
        bias_weight = self.markov_head.markov_w2.weight[start : start + num_org]
        words, gathered = self._ensure_walk_buffers(block_logits.device)
        # The words start and end every block zero: round k zeroes round
        # k - 2's, whose readers (round k - 1 and that round's exchange, which
        # only pushes) are done, and the finish zeroes the last two.
        words = words[:, :rows]
        group = self.logits_processor.tp_group
        backend = get_global_backend()
        previous = None
        # Words the next launch decodes: one per row once reduced with MAX.
        previous_words = 1
        for k in range(1, rounds + 1):
            word = words[k - 1]
            dspark_walk_round(
                block_logits[k - 1],
                latent_table,
                bias_weight,
                next_tokens,
                word,
                previous,
                column=k,
                vocab_start=start,
                tp=previous_words,
                anchor=anchor if k == 1 else None,
                clear=words[k - 3 : k - 2] if k >= 3 else None,
            )
            if tp == 1 or backend.try_word_max(word, group):
                previous, previous_words = word, 1
            else:
                previous, previous_words = gathered[k - 1, : tp * rows], tp
                all_gather_single(previous, word, group)
        dspark_walk_finish(
            next_tokens,
            previous,
            column=rounds,
            tp=previous_words,
            clear=words[max(0, rounds - 2) :],
        )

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
