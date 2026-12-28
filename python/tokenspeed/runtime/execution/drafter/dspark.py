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
Greedy point proposals take each step's argmax instead and record no q, over
this rank's shard when the shards tile the vocabulary: every step in one
launch where the head's group prepared the one-launch walk (BF16 logits) and
the rows fit it, otherwise a launch and a key exchange a step.
No confidence head / SPS-STS / ragged verify.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.communication.iris import (
    iris_markov_walk,
    iris_markov_walk_rows,
    prepare_iris_markov_walk,
)
from tokenspeed_kernel.ops.sampling.draft import (
    DraftGreedyWorkspace,
    draft_greedy_step,
    draft_greedy_workspace,
    draft_markov_pick,
    draft_markov_shard_keys,
    prepare_draft_anchor,
)

# Bypasses the registry: tokenspeed-kernel has no family-level Markov logits op.
from tokenspeed_kernel.ops.sampling.triton import dspark_markov_shard_logits
from typing_extensions import override

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import all_gather_single
from tokenspeed.runtime.distributed.utils import in_kernel_wait_timeout_ns
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.dspark import VanillaMarkov
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.markov_walk import IrisMarkovWalk

    from tokenspeed.runtime.sampling.backends.base import SamplingBackend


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
        # Set by bind_sampling_backend for point proposals: the walk takes greedy steps.
        self._greedy_workspace: DraftGreedyWorkspace | None = None
        # Each step's shard keys and every rank's, when the greedy walk stays on this rank's shard.
        self._greedy_keys: torch.Tensor | None = None
        self._greedy_gathered_keys: torch.Tensor | None = None
        # Set by prepare_communication: every greedy step of a walk in one launch.
        self._markov_walk: IrisMarkovWalk | None = None

    @override
    def supports_point_proposals(self) -> bool:
        """Whether a greedy walk may propose bare token IDs.

        The walk takes the tiled sampler's greedy draw over the gathered head,
        so a DP-shared head and the bitwise envelopes' canonical draw keep q.
        """
        return (
            not self._shares_dp_head
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
        )

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        super().bind_sampling_backend(sampling_backend)
        if self.runtime_states is None or not self.runtime_states.point_proposals:
            return
        max_bs = self.input_buffers.max_bs
        device = self.runtime_states.device
        self._greedy_workspace = draft_greedy_workspace(max_bs, device)
        if self._greedy_shards_tile_vocab():
            width = max_bs + max_bs % 2
            tp_size = self.logits_processor.tp_size
            self._greedy_keys = torch.zeros(width, dtype=torch.int64, device=device)
            self._greedy_gathered_keys = torch.zeros(
                tp_size * width, dtype=torch.int64, device=device
            )

    @override
    def prepare_communication(self) -> None:
        """Prepare the head group's one-launch greedy walk, when the walk
        stays on this rank's shard."""
        if self._greedy_keys is not None:
            self._markov_walk = self._prepare_markov_walk()

    def _prepare_markov_walk(self) -> IrisMarkovWalk | None:
        """The head group's one-launch greedy walk, or None to keep a launch
        and a key exchange per step.

        Collective over the head's group: the logits dtype, the padded shard
        width, the Markov rank and the group's route decide alike on every
        rank. Taken where the group's performance route is Iris and its
        all-reduce is prepared (the word MAX's); the board comes out of that
        heap's headroom.
        """
        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        group = self.logits_processor.tp_group
        columns = int(self.lm_head.num_embeddings_per_partition)
        markov_rank = int(self.markov_head.markov_w1.weight.shape[1])
        backend = get_global_backend()
        if (
            not self._projects_bf16_block_logits()
            or iris_markov_walk_rows(len(group), columns, markov_rank) == 0
            or not isinstance(backend, AutoBackend)
            or not backend.can_prepare_all_reduce_buffers(group, torch.bfloat16)
        ):
            return None
        all_reduce = backend.iris.state(group, torch.bfloat16)
        if all_reduce is None:
            return None
        return prepare_iris_markov_walk(
            all_reduce,
            columns,
            markov_rank,
            in_kernel_wait_timeout_ns(
                global_server_args_dict["distributed_timeout_seconds"]
            ),
        )

    def _projects_bf16_block_logits(self) -> bool:
        """Whether the greedy walk's block logits are BF16, which the
        one-launch walk reads.

        They are the processor's shard projection (``sampled_shard_dtype``).
        A processor that projects the BF16 head into FP32, as Ergo's does,
        keeps the step loop, which reads FP32 and so keeps that precision.
        """
        processor = self.logits_processor
        return processor.sampled_shard_dtype(self.lm_head) == torch.bfloat16

    def _markov_shard_fits(self) -> bool:
        """Whether a Markov step can run on this rank's raw head shard (see ``keep_draft_logits_vocab_sharded``)."""
        if self._shares_dp_head:
            return False
        head = self.lm_head
        processor = self.logits_processor
        markov = self.markov_head
        return (
            isinstance(head, VocabParallelEmbedding)
            and processor.logit_scale is None
            and not processor.final_logit_softcapping
            and isinstance(markov, VanillaMarkov)
            and int(head.shard_indices.org_vocab_start_index)
            + int(head.shard_indices.num_org_elements)
            <= int(markov.markov_w2.weight.shape[0])
            and head.weight.dtype == torch.bfloat16
            and markov.markov_w1.weight.dtype == torch.bfloat16
            and markov.markov_w2.weight.dtype == torch.bfloat16
        )

    def _greedy_shards_tile_vocab(self) -> bool:
        """Whether the greedy walk takes each step over this rank's shard.

        The gathered logits must be the ranks' projections side by side and
        the Markov head must cover the whole vocabulary: then every rank
        decides alike and each shard holds the gathered row's columns.
        """
        return (
            self._markov_shard_fits()
            and self.logits_processor.gathers_shard_projections(self.lm_head)
            and int(self.lm_head.org_vocab_size)
            <= int(self.markov_head.markov_w2.weight.shape[0])
        )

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
        if (
            not self._markov_shard_fits()
            or int(self.lm_head.shard_indices.org_vocab_start_index) != vocab_start
            or not self.logits_processor.keep_sampled_logits_vocab_sharded(
                self.lm_head, supports
            )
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
        if self._greedy_workspace is None:
            self._require_draft_sampler()
        greedy_shard = self._greedy_keys is not None
        if block_logits is None:
            block_logits = self._block_base_logits(
                draft_hidden,
                full_vocab=not (self._samples_vocab_shard or greedy_shard),
            )
        if self._samples_vocab_shard:
            next_tokens[:, 0] = block_ids[:, 0]
            self._sampled_shard_walk(block_logits, next_tokens)
        elif greedy_shard:
            self._greedy_shard_walk(block_logits, block_ids[:, 0], next_tokens)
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
            bias = self._project_step_bias(latent, 0, logits.shape[-1])
            next_embedding = None if last else (table, latent)
            if self._greedy_workspace is not None:
                draft_greedy_step(
                    logits,
                    self._greedy_workspace,
                    bias=bias,
                    out=next_tokens[:, k],
                    next_embedding=next_embedding,
                )
                continue
            self.draft_sampler.propose(
                logits,
                step=k - 1,
                bias=bias,
                out=next_tokens[:, k],
                next_embedding=next_embedding,
            )

    def _greedy_shard_walk(
        self,
        block_logits: torch.Tensor,
        anchors: torch.Tensor,
        next_tokens: torch.Tensor,
    ) -> None:
        """Greedy steps over this rank's shard: one key per row, then every rank's best.

        Each step records the tokens of the step before (the anchors first),
        adds their Markov bias to its shard logits and keys each row; the
        group's MAX of the keys is the step's draw. The one-launch walk takes
        every step of the rows it fits.
        """
        start = int(self.lm_head.shard_indices.org_vocab_start_index)
        columns = int(block_logits.shape[-1])
        rows = int(next_tokens.shape[0])
        table = self.markov_head.markov_w1.weight
        weight = self.markov_head.markov_w2.weight
        # Added vocabulary columns past the Markov head take no bias.
        projection = weight[start : min(start + columns, weight.shape[0])]
        walk = self._markov_walk
        if walk is not None and 0 < rows <= walk.max_rows:
            # Bypasses the registry: the launch exchanges its keys through the
            # group's Iris heap, as the word MAX does.
            iris_markov_walk(
                walk,
                block_logits[: self.spec_num_tokens - 1],
                anchors,
                table,
                projection,
                vocab_start=start,
                tokens_out=next_tokens,
            )
            return
        previous = anchors
        for k in range(1, self.spec_num_tokens):
            keys = draft_markov_shard_keys(
                block_logits[k - 1],
                previous,
                table,
                projection,
                self._greedy_workspace,
                vocab_start=start,
                tokens_out=next_tokens[:, k - 1],
                out=self._greedy_keys[:rows],
            )
            previous = self._exchange_greedy_keys(keys)
        draft_markov_pick(previous, out=next_tokens[:, -1])

    def _exchange_greedy_keys(self, keys: torch.Tensor) -> torch.Tensor:
        """Every rank's greedy keys of a step, as ``[R, rows]`` key rows.

        The group's word MAX reduces them in place (one row) where the backend
        prepared one; otherwise every rank's keys are gathered.
        """
        processor = self.logits_processor
        rows = keys.shape[0]
        if get_global_backend().try_word_max(keys, processor.tp_group):
            return keys.view(1, rows)
        # The one-hop exchange moves 16-byte units: odd row counts send a spare key.
        width = rows + rows % 2
        gathered = self._greedy_gathered_keys[: processor.tp_size * width]
        all_gather_single(gathered, self._greedy_keys[:width], processor.tp_group)
        return gathered.view(processor.tp_size, width)[:, :rows]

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
        if self._greedy_keys is not None:
            # The gathered walk's projection, so the shard has its dtype and columns.
            logits = self.logits_processor._project_logits(flat, head, None)
            # Each greedy step reads its position's rows in place, a position
            # apart: no transposed copy of the block.
            return logits.view(rows, positions, num_org).transpose(0, 1)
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
