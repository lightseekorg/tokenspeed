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

"""Sampled draft proposals for draft-prob rejection sampling.

Each chain step draws a token from the drafter's own
distribution ``q = softmax(logits / T)`` at the request's temperature, and
``q`` is recorded per request and step so the next round's verify can run
the standard accept test ``coin * q(x) < p(x)`` with residual
``norm(relu(p - q))``. The output law is the target's ``p`` as long as the
proposal really follows the recorded ``q``; the temperature only aligns ``q``
with ``p`` for a higher acceptance rate (top-k / top-p / penalties are the
verifier's business and stay out of ``q``).

Greedy requests (``top_k == 1``) keep the canonical lowest-index argmax and
record a one-hot ``q``, so their verify stays exactly greedy.
``--speculative-greedy-drafts`` drafts every request this way; the verifier
keeps the request's own top-k, so a sampled target stays sampled. Everything here
is tensor-only (``torch.where`` over rows, pool-indexed gathers), so the
captured decode graph records one path for every request mix.

The proposal is drawn with the in-tree Triton Gumbel-max kernel from the
request's seed and a salted round offset. Per-request sampling keys the
round by the accepted frontier the next draft extends.

When ``draft_probs`` holds each rank's vocabulary columns only (the target's
rows stay sharded and the verifier reads q per shard), the draft head hands
over its shard instead of gathered logits (``propose_vocab_shard``): each
rank reduces its shard to a few partials, the ranks gather those, and every
rank draws the token the whole row would draw (the Gumbel noise is keyed by
global token id) and records q over its own columns. A hot-token head (Eagle3
``d2t``) samples its gathered logits as with whole rows, because its columns
do not line up with the target's shards, and each rank records only the columns
of its tokens that fall in the rank's shard.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import (
    DraftSampleWorkspace,
    draft_sample_and_record,
    draft_sample_workspace,
    vocab_shard_draft_record,
    vocab_shard_draft_stats,
    vocab_shard_draft_stats_width,
)
from tokenspeed_kernel.ops.sampling.triton import (
    DRAFT_SAMPLE_OFFSET_SALT,
)

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.sampled_vocab_shard import gather_topk_pairs
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools


def fill_proposal_round_offsets(
    round_offsets: torch.Tensor,
    accept_lengths: torch.Tensor,
    *,
    num_extends: int,
    seq_lens_buf: torch.Tensor,
    req_pool_indices_buf: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    spec_num_tokens: int,
) -> None:
    """Populate per-request Philox draft offset bases for the current round.

    Leading extend rows anchor at ``seq_lens_buf`` (chunk end including cached
    prefix); trailing decode rows anchor at ``valid_cache_lengths + accept_lengths``.
    Shared between :class:`DraftProposalSampler` and ``DFlash2``'s canonical
    sparse walk so dense and sparse proposal streams stay bit-identical.
    """
    bs = accept_lengths.numel()
    offsets = round_offsets[:bs]
    offsets[:num_extends].copy_(seq_lens_buf[:num_extends])
    if num_extends < bs:
        decode_slots = req_pool_indices_buf[num_extends:bs]
        offsets[num_extends:].copy_(valid_cache_lengths[decode_slots])
        offsets[num_extends:].add_(accept_lengths[num_extends:])
    offsets.mul_(spec_num_tokens).add_(DRAFT_SAMPLE_OFFSET_SALT)


class DraftProposalSampler:
    """Sample one draft step from ``q`` and record ``q`` for verify."""

    def __init__(
        self,
        *,
        pools: SpeculativeSamplingPools,
        runtime_states: RuntimeStates,
        input_buffers: InputBuffers,
        spec_num_tokens: int,
        sampling_stream: str,
        vocab_map: torch.Tensor | None,
        device: torch.device | str,
    ) -> None:
        """
        Args:
            pools: The verifier's pool-indexed temperature / top-k / seed.
            runtime_states: Owner of ``draft_probs`` (must be allocated; over
                whole-vocabulary rows or this rank's vocabulary columns, from
                ``draft_probs_vocab_start``) and ``valid_cache_lengths``.
            input_buffers: The executor's batch-ordered pool index buffers.
            spec_num_tokens: Verify chain width N; steps ``0..N-2`` record.
            sampling_stream: The backend's stream policy. ``per-request``
                anchors proposals to the round's accepted frontier.
            vocab_map: ``[V_draft]`` full-vocab id of each draft logit column
                (Eagle3 hot tokens), or None when the draft vocab is the
                target's. Bound once: the recorded rows scatter through it,
                keeping only this rank's columns of a shard table.
            device: Where the scratch lives.
        """
        if runtime_states.draft_probs is None:
            raise RuntimeError(
                "DraftProposalSampler needs RuntimeStates.draft_probs; the executor "
                "allocates it for a dense chain"
            )
        self._runtime_states = runtime_states
        self._vocab_map: torch.Tensor | None = None
        self._pools = pools
        # A top-k of 1 gives every row the greedy proposal: the argmax with a one-hot q.
        self._draft_top_k = (
            torch.ones_like(pools.top_k)
            if global_server_args_dict["speculative_greedy_drafts"]
            else pools.top_k
        )
        self._draft_probs = runtime_states.draft_probs
        self._sentinel = runtime_states.draft_probs_sentinel
        self._valid_cache_lengths = runtime_states.valid_cache_lengths
        self._req_pool_indices_buf = input_buffers.req_pool_indices_buf
        self._state_write_req_pool_indices_buf = (
            input_buffers.state_write_req_pool_indices_buf
        )
        self._spec_num_tokens = spec_num_tokens
        max_bs = input_buffers.max_bs
        self._round_offsets: torch.Tensor | None = None
        self._seq_lens_buf: torch.Tensor | None = None
        if sampling_stream == "per-request":
            self._round_offsets = torch.zeros(max_bs, dtype=torch.int64, device=device)
            self._seq_lens_buf = input_buffers.seq_lens_buf
        pool_rows = self._valid_cache_lengths.shape[0]
        vocab_size = self._draft_probs.shape[2]
        # The sharded sampler stages per-slot offsets; whole rows read positions directly.
        self._offsets_pool: torch.Tensor | None = None
        self._gumbel_out = torch.empty((max_bs,), dtype=torch.int32, device=device)
        # Shard scratch when the draft head samples this rank's columns of q, else the whole-row scratch; the other stays None.
        self._shard_ranks: int | None = None
        self._shard_stats: torch.Tensor | None = None
        self._shard_landing: torch.Tensor | None = None
        self._sample_workspace: DraftSampleWorkspace | None = None
        self._inverse_vocab_map: torch.Tensor | None = None
        shard_table = vocab_size != runtime_states.vocab_size
        if shard_table and runtime_states.vocab_size % vocab_size:
            raise ValueError(
                f"draft_probs over {vocab_size} of {runtime_states.vocab_size} "
                "columns must be one of equal vocabulary shards"
            )
        if shard_table and vocab_map is None:
            self._offsets_pool = torch.zeros(
                (pool_rows,), dtype=torch.int64, device=device
            )
            self._shard_ranks = runtime_states.vocab_size // vocab_size
            # Rows of whole 64-float groups (128 16-bit words) ride the lamport gather.
            width = -(-vocab_shard_draft_stats_width(vocab_size) // 64) * 64
            self._shard_stats = torch.empty(
                (max_bs, width), dtype=torch.float32, device=device
            )
            self._shard_landing = torch.empty(
                (self._shard_ranks * max_bs * width,),
                dtype=torch.float32,
                device=device,
            )
        else:
            # Sized by the draft head's width: the Gumbel draw runs over the draft
            # logits, which a hot-token head keeps narrower than the full vocab.
            draft_vocab_size = vocab_size if vocab_map is None else vocab_map.shape[0]
            self._sample_workspace = draft_sample_workspace(
                max_bs * max(1, spec_num_tokens - 1),
                draft_vocab_size,
                device,
                probability_order=(
                    "canonical"
                    if global_server_args_dict["numerics"] in BITWISE_ENVELOPES
                    else "tiled"
                ),
                pool_rows=pool_rows,
            )
            if vocab_map is not None:
                if (
                    vocab_map.ndim != 1
                    or vocab_map.shape[0] > runtime_states.vocab_size
                ):
                    raise ValueError(
                        f"vocab_map must be a [V_draft <= {runtime_states.vocab_size}] "
                        f"vector, got {tuple(vocab_map.shape)}"
                    )
                mapped = vocab_map.to(device=device, dtype=torch.int64)
                self._vocab_map = mapped
                draft_columns = torch.arange(
                    draft_vocab_size, device=device, dtype=torch.int32
                )
                if shard_table:
                    start = runtime_states.draft_probs_vocab_start
                    mine = (mapped >= start) & (mapped < start + vocab_size)
                    mapped = mapped[mine] - start
                    draft_columns = draft_columns[mine]
                self._inverse_vocab_map = torch.full(
                    (vocab_size,), -1, dtype=torch.int32, device=device
                )
                self._inverse_vocab_map.scatter_(0, mapped, draft_columns)

    def _check_step(self, step: int) -> None:
        """Refuse a draft step without a verify column."""
        if step < 0 or step >= self._spec_num_tokens - 1:
            raise ValueError(
                f"draft step {step} has no verify column in a chain of "
                f"{self._spec_num_tokens} tokens"
            )

    def prepare_round(self, accept_lengths: torch.Tensor, *, num_extends: int) -> None:
        """Key drafts by the accepted frontier after the target forward.

        For leading extend rows this is the end of the chunk, including the
        cached prefix. For decode it's the previous frontier plus the accepted
        length. The executor publishes that new frontier after drafting.
        """
        round_offsets = self._round_offsets
        if round_offsets is None:
            return
        seq_lens = self._seq_lens_buf
        assert seq_lens is not None
        fill_proposal_round_offsets(
            round_offsets,
            accept_lengths,
            num_extends=num_extends,
            seq_lens_buf=seq_lens,
            req_pool_indices_buf=self._req_pool_indices_buf,
            valid_cache_lengths=self._valid_cache_lengths,
            spec_num_tokens=self._spec_num_tokens,
        )

    def _refresh_offsets(self, step: int, bs: int) -> None:
        """This step's Philox offset per slot: its round's position and the salted step."""
        offsets_pool = self._offsets_pool
        assert offsets_pool is not None
        if self._round_offsets is not None:
            # The write indices send padded rows to a separate sink. Readers
            # of the padding slot (0) see its fixed offset.
            offsets_pool.index_copy_(
                0,
                self._state_write_req_pool_indices_buf[:bs],
                self._round_offsets[:bs] + step,
            )
            return
        torch.add(
            self._valid_cache_lengths.to(torch.int64) * self._spec_num_tokens,
            DRAFT_SAMPLE_OFFSET_SALT + step,
            out=offsets_pool,
        )

    def propose(
        self,
        logits: torch.Tensor,
        *,
        step: int,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        next_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Sample this step's draft tokens and record their distribution.

        Args:
            logits: ``[bs, V_draft]`` logits or independent step-major
                ``[S, bs, V_draft]`` block logits, one row per request in
                batch order (padding rows included; ``bs`` is the padded
                graph batch under replay).
            step: Draft step index; the token lands in verify candidate
                column ``step + 1`` and ``q`` in ``draft_probs[:, step]``.
            bias: Optional Markov correction added in the sampling kernel.
            out: Strided token destination; required as ``[bs, S]`` for a block.
            next_embedding: Optional (table, destination) for the next Markov step.

        Returns:
            ``[bs]`` int32 draft-vocab token ids.
        """
        self._check_step(step)
        bs = logits.shape[-2]
        if logits.ndim == 3:
            self._check_step(step + logits.shape[0] - 1)
            if out is None:
                raise ValueError("block proposals require an explicit [B, S] output")
        if self._shard_ranks is not None:
            # A forward without logits rows (a cache-only chunk) hands over no shard and proposes nothing.
            if bs == 0:
                return self._gumbel_out[:0] if out is None else out
            raise RuntimeError(
                "draft_probs hold this rank's vocabulary columns: propose from "
                "the draft head's shard (propose_vocab_shard)"
            )
        workspace = self._sample_workspace
        assert workspace is not None
        tokens = draft_sample_and_record(
            logits,
            self._req_pool_indices_buf[:bs],
            self._state_write_req_pool_indices_buf[:bs],
            self._pools.temperature,
            self._draft_top_k,
            self._pools.seed,
            self._valid_cache_lengths,
            self._round_offsets,
            self._draft_probs,
            workspace,
            step=step,
            offset_scale=self._spec_num_tokens,
            sentinel=self._sentinel,
            inverse_vocab_map=self._inverse_vocab_map,
            bias=bias,
            out=self._gumbel_out[:bs] if out is None else out,
            next_embedding=next_embedding,
        )

        target_ids = tokens if self._vocab_map is None else self._vocab_map[tokens]
        self._runtime_states.record_draft_samples(
            self._state_write_req_pool_indices_buf[:bs], target_ids, step=step
        )
        return tokens

    def propose_vocab_shard(
        self, shard: SampledVocabShard, *, step: int
    ) -> torch.Tensor:
        """``propose`` from this rank's shard of the draft head's logits.

        Every rank draws the token ``propose`` would draw from the gathered
        rows (the same Gumbel noise, keyed by global token id) and records q
        over its own vocabulary columns: ``softmax(logits / T)``, one-hot for
        greedy rows, the sentinel for rows without a finite softmax. Only a
        few partials per row cross the ranks.

        Args:
            shard: The step's draft head shard, one row per request in batch
                order (padding rows included).
            step: Draft step index; the token lands in verify candidate
                column ``step + 1`` and ``q`` in ``draft_probs[:, step]``.

        Returns:
            ``[bs]`` int32 token ids.
        """
        self._check_step(step)
        if self._shard_ranks is None or shard.tp_size != self._shard_ranks:
            raise RuntimeError(
                f"draft_probs hold whole rows, a hot-token head's columns or another "
                f"shard count than the head's {shard.tp_size}: propose from gathered "
                "logits instead"
            )
        logits = shard.logits
        bs = logits.shape[0]
        slots = self._req_pool_indices_buf[:bs]
        stats = self._shard_stats[:bs]
        self._refresh_offsets(step, bs)
        vocab_shard_draft_stats(
            logits,
            shard.vocab_start,
            slots,
            self._pools.temperature,
            self._pools.seed,
            self._offsets_pool,
            stats,
            logit_scale=shard.logit_scale,
            softcap=shard.softcap,
        )
        landing = self._shard_landing[: shard.tp_size * stats.numel()]
        gathered = gather_topk_pairs(
            stats,
            landing.view(shard.tp_size * bs, stats.shape[1]),
            shard.tp_size,
            shard.tp_group,
        )
        tokens = self._gumbel_out[:bs]
        vocab_shard_draft_record(
            logits,
            gathered,
            shard.vocab_start,
            slots,
            self._state_write_req_pool_indices_buf[:bs],
            self._pools.temperature,
            self._draft_top_k,
            self._draft_probs[:, step],
            tokens,
            logit_scale=shard.logit_scale,
            softcap=shard.softcap,
            sentinel=self._sentinel,
        )
        self._runtime_states.record_draft_samples(
            self._state_write_req_pool_indices_buf[:bs], tokens, step=step
        )
        return tokens
