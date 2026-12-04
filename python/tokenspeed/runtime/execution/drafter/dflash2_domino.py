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

"""DFlash2 proposal path for the v2 drafts' Domino transformer corrector.

The corrector (``models/dflash2_domino.py``) proposes a block one slot at a
time. Besides the block's hidden states it reads three things this drafter
keeps:

* the token table: ``input_token`` of the target's embedding of every token
  id, built when the drafter is wired to the target;
* each request's context window: the corrector's keys and values of the
  request's last ``context_window`` committed target rows, in a ring of rows
  the request's slot owns;
* the block's candidate pool: the ``pool_size`` token ids with the best
  target-head logit at any of the block's slots, and every slot's logit at
  each.

A greedy request takes each slot's best corrected candidate. Under
``--enable-speculative-sampling`` a sampling request draws each slot's pick
from ``softmax(scores / T)`` over the pool through the shared proposal
sampler, which records that q as a whole-vocabulary row, zero off the pool,
for block verification.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.gemm import mv_fp8_weight
from tokenspeed_kernel.ops.sampling.triton import domino_merge_pool, domino_shard_pool
from typing_extensions import override

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.layers.logits_processor import should_apply_lm_head_quant_method
from tokenspeed.runtime.layers.sampled_vocab_shard import gather_topk_pairs
from tokenspeed.runtime.models.dflash2_domino import domino_propose
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend

# The candidates a block's slots choose among. The corrector only proposes
# tokens in the pool, so its size changes the proposals.
CANDIDATE_POOL_SIZE = 2048

# Vocabulary ids per chunk of the token table's embedding lookups.
_TOKEN_TABLE_CHUNK = 4096


class DFlash2Domino(DFlash):
    """DFlash block runtime proposing with a v2 draft's Domino corrector."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        corrector = getattr(self.model, "corrector", None)
        if corrector is None:
            raise ValueError("DFlash2Domino requires a draft with a Domino corrector.")
        if self.draft_query_width != self.spec_num_tokens:
            raise ValueError(
                "DFlash2Domino requires the anchor-plus-mask DFlash layout."
            )
        mapping = self.model.mapping
        if mapping.attn.dp_size > 1:
            raise ValueError("the Domino corrector does not run under attention DP")
        self.model.set_block_size(self.verify_width)
        self.corrector = corrector
        self.num_slots = self.spec_num_tokens - 1
        self.draft_vocab_size = int(self.model.config.vocab_size)
        self.pool_size = min(CANDIDATE_POOL_SIZE, self.draft_vocab_size)
        self.rollout_plan = corrector.plan(self.num_slots, self.model.embed_proj)
        # Built by wire_target.
        self.token_table: torch.Tensor | None = None
        # This rank's head columns, the token id of the first one, and the
        # pool exchange's staging and landing rows (None for an unsharded head).
        self._head_columns = self.draft_vocab_size
        self._head_start = 0
        self._pool_buffers: tuple[torch.Tensor, torch.Tensor] | None = None

        # The context windows. Slot s owns ring rows 1 + s * R onward, and
        # position p of its request lands in row 1 + s * R + p % R. A round's
        # verify rows past the committed prefix land there too, so R spans
        # the window and a verify block: the next block's window is then never
        # overwritten. Row 0 takes the rows the window drops.
        self.context_rows = corrector.context_window + self.verify_width
        num_slots = int(self.runtime_states.valid_cache_lengths.shape[0])
        kv_weight = corrector.blocks[0].cross_kv.weight
        self.context_ring = kv_weight.new_zeros(
            (
                1 + num_slots * self.context_rows,
                corrector.num_layers,
                kv_weight.shape[0],
            )
        )
        # The first position of each slot's window: the request's rows before
        # it were never projected here (a prefix-cache hit or a remote
        # prefill), or belong to the slot's previous owner.
        self.context_floor = torch.zeros(
            (num_slots,), dtype=torch.int32, device=self.device
        )
        self._context_admissions: list[int | None] = [None] * num_slots
        self.context_offsets = torch.arange(
            -corrector.context_window, 0, dtype=torch.int64, device=self.device
        )
        # The ring rows of the round's target rows, set before the round's
        # context write and consumed by it.
        self._window_locs: torch.Tensor | None = None
        # Each sampled pick's logits over the whole vocabulary, -inf off the
        # pool; allocated by bind_sampling_backend.
        self._pick_logits: torch.Tensor | None = None

    @override
    def set_cache_pool(self, token_to_kv_pool: CachePool | None) -> None:
        """Drop cached MLA draft plane pointers before rebinding the pool."""
        self.model.clear_latent_planes()
        super().set_cache_pool(token_to_kv_pool)

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Arm sampled picks under ``--enable-speculative-sampling``.

        Raises:
            ValueError: The verifier reads only a sparse q, or the dense q
                would hold this rank's vocabulary columns instead of whole rows.
        """
        if (
            sampling_backend.config.enable_speculative_sampling
            and sampling_backend.reads_sparse_draft_q()
        ):
            raise ValueError(
                "DFlash2Domino records a dense draft q: with --sampling-backend "
                "triton, --enable-speculative-sampling needs "
                "--speculative-rejection-sample-method block"
            )
        super().bind_sampling_backend(sampling_backend)
        if self.draft_sampler is None:
            return
        draft_probs = self.runtime_states.draft_probs
        if draft_probs.shape[2] != self.runtime_states.vocab_size:
            raise ValueError(
                "DFlash2Domino records q over whole vocabulary rows, not a shard"
            )
        self._pick_logits = torch.empty(
            (self.input_buffers.max_bs, draft_probs.shape[2]),
            dtype=torch.float32,
            device=self.device,
        )

    def _sampled_pick(
        self, slot: int, scores: torch.Tensor, candidate_ids: torch.Tensor
    ) -> torch.Tensor:
        """Draw slot ``slot``'s tokens from ``softmax(scores / T)`` over the
        pool (greedy rows take the best) and record that q for verify."""
        logits = self._pick_logits[: scores.shape[0]]
        logits.fill_(float("-inf"))
        logits.scatter_(1, candidate_ids, scores)
        return self.draft_sampler.propose(logits, step=slot)

    @override
    def _configure_target_head(self) -> None:
        """Keep the head unshared, since the corrector scores its rows in
        ``_sample_block``, which the shared-head path bypasses. ``__init__``
        refuses attention DP, so no head is replicated here."""
        self._shares_dp_head = False
        self._head_max_bs = int(self.input_buffers.max_bs)
        self._replicate_head_over_attention_dp()

    @override
    def prepare_communication(self) -> None:
        """The corrector exchanges its own candidate pool; no distributed argmax runs."""

    @override
    def wire_target(self, target_model) -> None:
        super().wire_target(target_model)
        processor = self.logits_processor
        if processor.skip_all_gather or processor.dp_sampling_enabled:
            raise ValueError(
                "the Domino corrector scores the target head's whole vocabulary"
            )
        tp_size = int(processor.tp_size)
        if tp_size > 1:
            shard = self.lm_head.shard_indices
            columns = int(shard.num_org_elements)
            if int(shard.num_added_elements):
                raise ValueError("the Domino candidate pool has no added-token rows")
            if columns < self.pool_size:
                raise ValueError(
                    f"a {columns}-token head shard cannot hold its share of a "
                    f"{self.pool_size}-candidate pool"
                )
            width = (self.num_slots + 1) * self.pool_size
            max_bs = self.input_buffers.max_bs
            self._head_columns = columns
            self._head_start = int(shard.org_vocab_start_index)
            self._pool_buffers = (
                torch.empty((max_bs, width), dtype=torch.float32, device=self.device),
                torch.empty(
                    (tp_size * max_bs, width),
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
        self.token_table = self._build_token_table()

    @override
    def on_target_weights_updated(self) -> None:
        """Rebuild the plan, the token table and the FP8 head copy from the
        updated weights, in place: captured graphs read them where they were
        first built."""
        super().on_target_weights_updated()
        self.model.copy_target_head_fp8(self.target_model)
        self.rollout_plan.copy_(
            self.corrector.plan(self.num_slots, self.model.embed_proj)
        )
        self.token_table = self._build_token_table(out=self.token_table)

    @torch.no_grad()
    def _build_token_table(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """``[vocab, width]``: what each token id adds to a slot's streams.

        The target's whole embedding rows go through ``input_token`` in
        chunks; every rank builds the whole table, into ``out`` if given.
        """
        weight = self.corrector.input_token.weight
        vocab = self.draft_vocab_size
        table = weight.new_empty((vocab, weight.shape[0])) if out is None else out
        for start in range(0, vocab, _TOKEN_TABLE_CHUNK):
            ids = torch.arange(
                start, min(start + _TOKEN_TABLE_CHUNK, vocab), device=self.device
            )
            rows = self.embed_tokens(ids, reduce_results=True)
            table[start : start + ids.numel()] = F.linear(rows.to(weight.dtype), weight)
        return table

    @override
    def prepare_request_state(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: Sequence[int],
        num_extends: int,
    ) -> None:
        """Start each newly admitted request's window at its first position
        this rank computes, the cache length the round starts from."""
        del num_extends
        fresh = []
        for admission, slot in zip(admission_ids, request_pool_indices, strict=True):
            if self._context_admissions[slot] != admission:
                self._context_admissions[slot] = admission
                fresh.append(slot)
        if not fresh:
            return
        slots = torch.tensor(fresh, dtype=torch.int64, device=self.device)
        self.context_floor.index_copy_(
            0,
            slots,
            self.runtime_states.valid_cache_lengths.index_select(0, slots).to(
                torch.int32
            ),
        )

    @override
    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        start = 1 + slot * self.context_rows
        return [
            self.context_ring[start : start + self.context_rows],
            self.context_floor[slot : slot + 1],
        ]

    @override
    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        self._context_admissions[slot] = admission_id

    def _context_window_locs(self, ctx: ForwardContext) -> torch.Tensor:
        """The ring row of each of the round's target rows, or 0 to drop it.

        A request keeps the last ``context_rows`` positions it writes this
        round, so no two kept rows share a ring row. Padded rows write to the
        reserved state slot.

        Args:
            ctx: The target forward's context.

        Returns:
            ``[ctx.input_num_tokens]`` int64 ring rows.
        """
        num_tokens, bs = ctx.input_num_tokens, ctx.bs
        positions = self.input_buffers.positions_buf[:num_tokens]
        slots = self.input_buffers.state_write_req_pool_indices_buf[:bs]
        rows = positions.remainder(self.context_rows)
        if ctx.num_extends == 0:
            owners = slots.repeat_interleave(self.spec_num_tokens)
            return 1 + owners * self.context_rows + rows
        lengths = self.input_buffers.input_lengths_buf[:bs].to(torch.int64).clone()
        lengths[ctx.num_extends :] = self.spec_num_tokens
        request = torch.repeat_interleave(
            torch.arange(bs, device=self.device), lengths, output_size=num_tokens
        )
        ends = positions[torch.cumsum(lengths, 0) - 1] + 1
        keep = positions >= (ends - self.context_rows)[request]
        return torch.where(keep, 1 + slots[request] * self.context_rows + rows, 0)

    @override
    def prepare_target_forward(self, ctx: ForwardContext) -> None:
        super().prepare_target_forward(ctx)
        if ctx.target_capture_sink is self:
            self._window_locs = self._context_window_locs(ctx)

    @override
    def _prepare_proposal_features(
        self, ctx: ForwardContext, hidden: torch.Tensor, accept_lengths: torch.Tensor
    ) -> None:
        del hidden, accept_lengths
        self._window_locs = self._context_window_locs(ctx)

    @override
    def _write_context(
        self,
        ctx_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
        decode_only: bool,
    ) -> None:
        super()._write_context(
            ctx_hidden, target_positions, target_cache_locs, decode_only
        )
        locs, self._window_locs = self._window_locs, None
        if locs is not None:
            self.context_ring[locs] = self.rollout_plan.project_context(ctx_hidden)

    def _context_window(self, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Each request's window before its block, oldest row first.

        Returns:
            ``[bs, window, layers, 2 * width]`` keys and values, zero in the
            rows the request does not hold, and the ``[bs, window]`` bool rows
            it holds.
        """
        slots = self.input_buffers.req_pool_indices_buf[:bs]
        positions = self.block_positions_buf[:bs, :1] + self.context_offsets
        valid = positions >= self.context_floor[slots][:, None]
        rows = (
            1
            + slots[:, None] * self.context_rows
            + positions.remainder(self.context_rows)
        )
        context = self.context_ring[rows].masked_fill_(~valid[:, :, None, None], 0)
        return context, valid

    def _head_logits(self, rows: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, shard]`` target-head logits, unscaled."""
        if self.model.fp8_head is not None:
            weight, scale = self.model.fp8_head
            return mv_fp8_weight(rows, weight, scale)
        head = self.lm_head
        quant_method = getattr(head, "quant_method", None)
        if should_apply_lm_head_quant_method(head, quant_method):
            return quant_method.apply(head, rows, None)
        return torch.matmul(rows.to(head.weight.dtype), head.weight.T)

    def _candidate_pool(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The block's candidates and each slot's target-head logit at them.

        A token's rank is its best logit over the block's slots. Each shard of
        a vocabulary-parallel head holds every global member among its own
        ``pool_size`` best, so the ranks exchange only those, in one gather.

        Args:
            hidden: ``[bs, slots, hidden]`` draft hidden states.

        Returns:
            ``[bs, pool]`` int64 token ids and ``[bs, slots, pool]`` FP32 logits.
        """
        bs, num_slots, _ = hidden.shape
        pool = self.pool_size
        logits = self._head_logits(hidden.reshape(bs * num_slots, -1))
        if self._pool_buffers is None:
            logits = logits[:, : self._head_columns].unflatten(0, (bs, num_slots))
            best = torch.topk(logits.amax(dim=1), pool, dim=-1, sorted=False).indices
            scores = logits.gather(2, best[:, None, :].expand(-1, num_slots, -1))
            return best, scores.float()
        staged, landing = self._pool_buffers
        processor = self.logits_processor
        tp_size = int(processor.tp_size)
        domino_shard_pool(
            logits, num_slots, self._head_columns, self._head_start, staged[:bs]
        )
        gathered = gather_topk_pairs(
            staged[:bs], landing[: tp_size * bs], tp_size, processor.tp_group
        )
        return domino_merge_pool(
            gathered,
            logits.dtype,
            logits.new_empty((bs, pool), dtype=torch.int64),
            logits.new_empty((bs, num_slots, pool), dtype=torch.float32),
        )

    @override
    @nvtx_range("dflash2_domino_sample_block", color="purple")
    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if self.token_table is None:
            raise RuntimeError("DFlash2Domino must be wired to the target first.")
        bs = draft_hidden.shape[0]
        hidden = draft_hidden[:, 1:]
        candidate_ids, base_scores = self._candidate_pool(hidden)
        context, context_valid = self._context_window(bs)
        # A real anchor is the target's sampled token, inside the vocabulary;
        # the clamp keeps rows with no request, such as graph padding, in range.
        anchors = block_ids[:, 0].to(torch.int64).clamp(0, self.draft_vocab_size - 1)
        next_tokens[:, 0] = block_ids[:, 0]
        domino_propose(
            self.rollout_plan,
            hidden=hidden,
            hidden_query=F.linear(hidden, self.corrector.input_hidden.weight),
            anchors=anchors,
            token_table=self.token_table,
            context=context,
            context_valid=context_valid,
            base_scores=base_scores,
            candidate_ids=candidate_ids,
            out=next_tokens[:, 1:],
            pick=None if self.draft_sampler is None else self._sampled_pick,
        )
        return next_tokens
