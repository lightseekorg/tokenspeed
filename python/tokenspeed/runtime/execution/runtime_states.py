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
"""Runtime state tensors shared by the model executor."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch
from tokenspeed_kernel.ops.metadata import (
    DraftHandoff,
    DraftProposals,
    PrefillAdmission,
    SparseDraftRows,
    apply_stop_conditions,
    bind_stop_rows,
    commit_drafted_rows,
    fuses_admission_rows,
    invalid_draft_rows,
    prepare_draft_handoff,
    publish_point_window,
    reset_request_rows,
)

from tokenspeed.runtime.execution.cache_loc_kernel import mask_stopped_state_tables
from tokenspeed.runtime.execution.request_token_history import RequestTokenHistoryView
from tokenspeed.runtime.execution.slot_state import (
    pack_slot_rows,
    slot_state_image_bytes,
    unpack_slot_rows,
)
from tokenspeed.runtime.execution.types import (
    MAX_STOP_TOKEN_IDS,
    RequestHistorySeeds,
    StopCriteria,
)
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
from tokenspeed.runtime.utils import is_pin_memory_available


def _stacked_view(tables: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """``tables`` as one ``[len(tables), rows, cols]`` view when they are
    equal-shape row-major tables laid end to end in one storage, else None."""
    if not tables:
        return None
    first = tables[0]
    rows, cols = first.shape
    storage = first.untyped_storage().data_ptr()
    start = first.storage_offset()
    for i, table in enumerate(tables):
        if (
            table.dtype != first.dtype
            or table.shape != first.shape
            or not table.is_contiguous()
            or table.untyped_storage().data_ptr() != storage
            or table.storage_offset() != start + i * rows * cols
        ):
            return None
    return first.as_strided((len(tables), rows, cols), (rows * cols, cols, 1))


class RuntimeStates:
    """Own runtime state tensors keyed by request-pool index.

    A retraction snapshot images each slot's rows (``slot_state_rows``); the
    token-derived rows below are reseeded from the control plane's token list
    instead and stay out of the image (``docs/design/cache-concepts.md``,
    "Retraction snapshot").
    """

    #: Per-slot rows a restore does not copy: the history rows are reseeded
    #: by ``seed_request_token_history`` and the n-gram tail by the per-round
    #: snapshot in ``InputBuffers.fill_ngram_inputs`` followed by the accepted
    #: history commit. An explicit restore token also reseeds an unchanged slot.
    token_derived_slot_state: tuple[str, ...] = (
        "request_token_history_ids",
        "draft_request_token_history_ids",
        "ngram_accepted_tokens",
        "ngram_needs_seed",
    )
    constant_slot_state: tuple[str, ...] = ()

    def __init__(
        self,
        req_pool_size: int,
        input_vocab_size: int,
        vocab_size: int,
        output_length: int,
        device: str = "cuda",
    ):
        self.device = device
        self.input_vocab_size = input_vocab_size
        self.vocab_size = vocab_size
        self.ngram_accepted_tokens: torch.Tensor | None = None
        self.ngram_needs_seed: torch.Tensor | None = None
        self.ngram_request_ids: list[str | None] = []
        self.request_token_history_ids: torch.Tensor | None = None
        self.draft_request_token_history_ids: torch.Tensor | None = None

        self.valid_cache_lengths = torch.zeros(
            req_pool_size + 1, dtype=torch.int32, device=device
        )
        # Resolve input ids from here when overlap scheduling.
        self.future_input_map = torch.empty(
            (req_pool_size + 1, output_length), dtype=torch.int32, device=device
        )
        # The drafter or a remote landing publishes a window. A handoff
        # consumes its readiness bit, which is part of a retraction image.
        # A missing chain is valid only for the first context-only bootstrap.
        self.spec_candidates_ready = torch.zeros(
            req_pool_size + 1, dtype=torch.bool, device=device
        )
        # Pool-indexed dense proposals. Sparse walks own a DraftTreeQ instead.
        self.draft_probs: torch.Tensor | None = None
        # Each q producer records its draw independently of window publication.
        self.draft_sample_ids: torch.Tensor | None = None
        self.draft_handoff: DraftHandoff | None = None
        # Only a deterministic producer and a greedy verifier can share this representation.
        self.point_proposals = False
        self.context_only_prefill = False
        self.validate_local_drafts = False
        # A local verifier may already own and snapshot its proposal storage.
        self.local_draft_mass: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None
        self.validate_remote_draft: Callable[[list[int], np.ndarray], bool] | None = (
            None
        )
        self.draft_probs_sentinel: float = 0.0
        # Token id of draft_probs column 0: this rank's shard start when it holds its columns only.
        self.draft_probs_vocab_start: int = 0
        # Draft trees (init_draft_trees): next round's parents next to its tokens.
        self.chain_parents: torch.Tensor | None = None
        self.future_parent_map: torch.Tensor | None = None
        self.future_draft_q: DraftTreeQ | None = None
        # Each slot's StopCriteria (bind_stop_criteria), read by the sampling
        # epilogue that cuts verify rounds where the request ends
        # (apply_stop_conditions), and the admission that last bound them.
        self.stop_token_ids = torch.full(
            (req_pool_size + 1, MAX_STOP_TOKEN_IDS),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.token_limits = torch.full(
            (req_pool_size + 1,),
            torch.iinfo(torch.int32).max,
            dtype=torch.int32,
            device=device,
        )
        self._stop_criteria_owners: list[int | None] = [None] * (req_pool_size + 1)
        # True once a slot's request ended on the device. A forward dispatched
        # behind the one that ended it (the overlap schedule) runs the slot as
        # a padding row: its state rows read nothing and write nothing
        # (masked_state_tables) and it keeps no tokens, so the finish
        # publishes the state and KV of the request's last kept token.
        self.stopped = torch.zeros(req_pool_size + 1, dtype=torch.bool, device=device)

    def init_draft_probs(
        self,
        *,
        spec_num_tokens: int,
        reject_threshold: float,
        shard: tuple[int, int] | None = None,
    ) -> None:
        """Allocate the drafter's recorded proposal distributions.

        ``draft_probs[slot, s]`` (fp32 ``[pool + 1, spec_num_tokens, vocab]``)
        is the distribution the chain drafter sampled its step-``s`` token
        from, which the next round verifies as candidate column ``s + 1``.
        With ``shard`` (this rank's vocabulary shard: its first token id and
        its column count) each rank holds the distribution over its own
        columns only, ``[pool + 1, spec_num_tokens, columns]``.
        Unwritten rows hold the sentinel ``reject_threshold + 1``. The last
        row is reserved for the bonus token and stays zero.
        """
        if spec_num_tokens < 1:
            raise ValueError(
                f"draft_probs needs at least one verify column, got {spec_num_tokens}"
            )
        pool_size = self.valid_cache_lengths.shape[0]
        self.draft_probs_sentinel = float(reject_threshold) + 1.0
        vocab_start, columns = shard or (0, self.vocab_size)
        self.draft_probs_vocab_start = vocab_start
        self.draft_probs = torch.full(
            (pool_size, spec_num_tokens, columns),
            self.draft_probs_sentinel,
            dtype=torch.float32,
            device=self.device,
        )
        self.draft_probs[:, -1, :] = 0.0
        self.init_draft_sample_ids(spec_num_tokens)

    def init_point_proposals(self, spec_num_tokens: int) -> None:
        """Represent q by its unique nonzero token in each slot and step."""
        self.point_proposals = True
        self.init_draft_sample_ids(spec_num_tokens)

    def init_draft_sample_ids(self, spec_num_tokens: int) -> None:
        pool_size = self.valid_cache_lengths.shape[0]
        self.draft_sample_ids = torch.full(
            (pool_size, spec_num_tokens - 1), -1, dtype=torch.int32, device=self.device
        )
        # A caller can allocate proposal storage independently of its decode
        # window. Only matching windows have a draw for every candidate.
        if (
            not self.uses_explicit_chain_handoff
            or spec_num_tokens != self.future_input_map.size(1)
        ):
            self.draft_handoff = None
            return
        self.draft_handoff = prepare_draft_handoff(
            self.future_input_map,
            self.draft_sample_ids,
            self._draft_proposals(),
            self.spec_candidates_ready,
            self.stopped,
            vocab=self.vocab_size,
            start=self.draft_probs_vocab_start,
        )

    def _draft_proposals(self) -> DraftProposals:
        """The distribution recorded by the drafter for each sampled ID."""
        if self.point_proposals:
            return None
        if self.local_draft_mass is not None:
            return self.local_draft_mass
        if self.draft_probs is not None:
            return self.draft_probs
        q = self.future_draft_q
        assert q is not None and self.future_parent_map is None
        return SparseDraftRows(q.q, q.q_ids, q.slot, q.pos)

    @property
    def uses_explicit_chain_handoff(self) -> bool:
        """Only skip local rows when the verifier does not require their validation."""
        return (
            self.draft_sample_ids is not None
            and not self.context_only_prefill
            and not self.validate_local_drafts
            and self.future_input_map.size(1) > 1
        )

    def consume_draft_handoff(
        self, slots: torch.Tensor, anchors: list[int]
    ) -> torch.Tensor:
        """Consume the handed-off rows of a chain and return per-row failures."""
        if self.draft_handoff is None:
            raise ValueError(
                "A chain handoff requires matching proposal and decode widths"
            )
        return self.draft_handoff(slots, anchors)

    def context_bootstrap_rows(self, slots: torch.Tensor) -> torch.Tensor:
        """Only an untouched context-only slot can start with a single target draw."""
        assert self.context_only_prefill and self.draft_sample_ids is not None
        return (self.draft_sample_ids.index_select(0, slots) == -1).all(dim=1)

    def apply_bootstrap_anchors(
        self, slots: torch.Tensor, ids: torch.Tensor, force_single: torch.Tensor | None
    ) -> None:
        """Update explicit anchors and reset stale candidates for single-token rows."""
        window = self.future_input_map
        anchors = torch.where(ids != -1, ids, window[slots, 0])
        if force_single is not None:
            if window.shape[1] > 1:
                window[slots, 1:] = torch.where(
                    force_single[:, None], anchors[:, None], window[slots, 1:]
                )
            if self.future_parent_map is not None:
                parents = self.future_parent_map
                parents[slots] = torch.where(
                    force_single[:, None], self.chain_parents, parents[slots]
                )
            if self.future_draft_q is not None:
                lanes = self.future_draft_q.slot
                lanes[slots] = torch.where(force_single[:, None], -1, lanes[slots])
        window[slots, 0] = anchors
        self.spec_candidates_ready.index_fill_(0, slots, False)

    def consume_draft_samples(self, slots: torch.Tensor) -> None:
        # -1 marks a fresh slot. A consumed slot (-2) needs a new draw at every
        # step, even when its previous window contained only the anchor.
        assert self.draft_sample_ids is not None
        self.draft_sample_ids.index_fill_(0, slots, -2)

    def record_draft_samples(
        self, slots: torch.Tensor, tokens: torch.Tensor, *, step: int
    ) -> None:
        """Record target-vocabulary IDs after the corresponding q writes."""
        assert self.draft_sample_ids is not None
        rows = tokens.unsqueeze(1) if tokens.ndim == 1 else tokens
        self.draft_sample_ids[slots, step : step + rows.shape[1]] = rows.to(torch.int32)

    def record_point_proposals(
        self, slots: torch.Tensor, candidates: torch.Tensor
    ) -> None:
        """Write deterministic proposals in place, including the padding sink."""
        assert self.draft_probs is not None
        table = self.draft_probs[:, :-1]
        table.index_fill_(0, slots, 0.0)
        steps = torch.arange(candidates.shape[1], device=slots.device)
        local = candidates.long() - self.draft_probs_vocab_start
        # Keep invalid IDs in the draw record for request-level rejection.
        # On a shard only the owner writes unit mass.
        column = local.clamp(0, table.shape[-1] - 1)
        table[slots[:, None], steps, column] = (column == local).float()
        self.record_draft_samples(slots, candidates, step=0)

    def invalid_draft_rows(
        self, slots: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        """Check each candidate against its producer and selected mass.

        Only the owning shard checks q(x). The executor combines failures
        across ranks. Advanced indexing reads one value per step directly.
        """
        assert self.draft_sample_ids is not None
        return invalid_draft_rows(
            slots,
            candidates,
            self.draft_sample_ids,
            self._draft_proposals(),
            vocab=self.vocab_size,
            start=self.draft_probs_vocab_start,
        )

    def reset_draft_probs(self, pool_indices: torch.Tensor) -> None:
        """Mark ``pool_indices`` as having no recorded proposal.

        One reset site, ``reset_states``, covers every way a slot (re)enters
        service: a local prefill resets its rows in the forward prologue, and
        a PD decode destination resets a landing request's row when it seeds
        the remote cache length (``_receive``), which the same data-plane FIFO
        orders ahead of the candidate landing and of the request's first
        local forward, the earliest point a drafter records into the row.
        Tensor-only (index_fill_), so it is stream-ordered without a host
        wait and legal inside a captured graph. Returns None.
        """
        if self.draft_sample_ids is not None:
            self.draft_sample_ids.index_fill_(0, pool_indices, -1)
        if self.draft_probs is None:
            return
        self.draft_probs[:, :-1].index_fill_(0, pool_indices, self.draft_probs_sentinel)

    def init_draft_trees(self, num_nodes: int) -> None:
        """Allocate each pool slot's next-round tree parents, starting as the chain.

        The drafter's tree for a slot rides next to its candidate tokens in
        ``future_input_map``; rows reset to dummy tokens reset to the chain.
        """
        self.chain_parents = torch.arange(
            -1, num_nodes - 1, dtype=torch.int32, device=self.device
        )
        self.future_parent_map = self.chain_parents.repeat(
            self.future_input_map.shape[0], 1
        )

    def init_draft_tree_q(
        self, num_nodes: int, num_slots: int, num_candidates: int
    ) -> None:
        """Allocate each pool slot's next-round draft distributions (sampled
        trees); every node starts deterministic."""
        self.future_draft_q = DraftTreeQ.zeros(
            self.future_input_map.shape[0],
            num_slots,
            num_candidates,
            num_nodes,
            self.device,
        )

    def init_ngram_state(self, context_len: int) -> None:
        """Allocate a bounded, newest-first accepted input tail per pool slot.

        ``context_len`` is zero without Engram, three for V4.1. This executor
        state follows valid_cache_lengths, not sampled output or model KV. It
        is reseeded from the control plane's token list on admission and on a
        slot handoff (it is token-derived, so a retraction image leaves it
        out), never transferred or prefix-matched as a backend cache. Returns
        None.
        """
        if context_len == 0:
            return
        pool_size = self.valid_cache_lengths.shape[0]
        self.ngram_accepted_tokens = torch.full(
            (pool_size, context_len), -1, dtype=torch.int64, device=self.device
        )
        self.ngram_needs_seed = torch.ones(
            pool_size, dtype=torch.bool, device=self.device
        )
        self.ngram_request_ids = [None] * pool_size

    def init_request_token_history(self, capacity: int) -> None:
        """Allocate each slot's committed-token history row.

        ``capacity`` is zero for a model that reads no history, else the
        physical context length. Row ``s`` holds ``[0, valid_cache_lengths[s])``
        committed tokens (only the last ones a bounded-lookback model reads,
        after a reseed); the model's kernels append every forward's inputs
        past that frontier, and resuming extends are reseeded from host
        snapshots (:meth:`seed_request_token_history`). Like the n-gram tail,
        this is executor state that follows ``valid_cache_lengths``; it is
        never transferred or prefix-matched as a cache. Returns None.
        """
        if capacity < 0:
            raise ValueError(
                f"request token history capacity must be non-negative, got {capacity}"
            )
        if capacity == 0:
            return
        pool_size = self.valid_cache_lengths.shape[0]
        self.request_token_history_ids = torch.zeros(
            (pool_size, capacity), dtype=torch.int32, device=self.device
        )

    @property
    def has_request_token_history(self) -> bool:
        """Whether this executor keeps request-token history."""
        return self.request_token_history_ids is not None

    def init_draft_request_token_history(self, capacity: int) -> None:
        """Allocate the draft model's own committed-token history rows.

        A draft stream is the request stream shifted one token left, so it can
        never append into the target's rows: the shifted ids would overwrite
        the verify window right before the target commits it. Row ``s`` holds
        the shifted stream at the target's positions; the drafter supplies the
        per-slot write frontier explicitly (it advances through the
        speculative chain, unlike ``valid_cache_lengths``). Idempotent per
        capacity; returns None.
        """
        if capacity <= 0:
            raise ValueError(
                f"draft request token history capacity must be positive, got "
                f"{capacity}"
            )
        if self.draft_request_token_history_ids is not None:
            return
        pool_size = self.valid_cache_lengths.shape[0]
        self.draft_request_token_history_ids = torch.zeros(
            (pool_size, capacity), dtype=torch.int32, device=self.device
        )

    def draft_request_token_history_view(
        self,
        *,
        req_pool_indices: torch.Tensor,
        input_start_offsets: torch.Tensor,
        active_request_mask: torch.Tensor,
        committed_lengths: torch.Tensor,
    ) -> RequestTokenHistoryView:
        """Combine the draft history with one packed-batch layout.

        Args:
            req_pool_indices: ``[bs]`` slot of every request row.
            input_start_offsets: ``[bs + 1]`` packed offsets of the draft
                forward's inputs.
            active_request_mask: ``[bs]`` False rows are graph padding.
            committed_lengths: ``[pool + 1]`` per-slot write frontier for this
                draft step; the drafter owns and advances it.
        """
        if self.draft_request_token_history_ids is None:
            raise RuntimeError("draft request token history is not enabled")
        return RequestTokenHistoryView(
            history_token_ids=self.draft_request_token_history_ids,
            committed_lengths=committed_lengths,
            req_pool_indices=req_pool_indices,
            input_start_offsets=input_start_offsets,
            active_request_mask=active_request_mask,
        )

    def request_token_history_view(
        self,
        *,
        req_pool_indices: torch.Tensor,
        input_start_offsets: torch.Tensor,
        active_request_mask: torch.Tensor,
    ) -> RequestTokenHistoryView:
        """Combine the persistent history with one packed-batch layout."""
        if self.request_token_history_ids is None:
            raise RuntimeError("request token history is not enabled")
        return RequestTokenHistoryView(
            history_token_ids=self.request_token_history_ids,
            committed_lengths=self.valid_cache_lengths,
            req_pool_indices=req_pool_indices,
            input_start_offsets=input_start_offsets,
            active_request_mask=active_request_mask,
        )

    def seed_request_token_history(self, seeds: RequestHistorySeeds) -> None:
        """Restore the committed prefix of each seeded slot.

        A seed may carry only the prefix's tail (a model with a bounded
        history lookback); it lands at the positions ending at the prefix
        length. One pinned upload carries every seed; each row is then
        written from its device slice on the current stream. Returns None.
        """
        history = self.request_token_history_ids
        if history is None:
            raise RuntimeError("request token history is not enabled")
        pool_size, capacity = history.shape
        for slot, prefix_length in zip(seeds.slots, seeds.prefix_lengths):
            # The last row is graph padding and never belongs to a request.
            if not 0 <= slot < pool_size - 1:
                raise ValueError(f"request token history slot {slot} is out of range")
            if prefix_length > capacity:
                raise ValueError(
                    f"request token history prefix {prefix_length} exceeds "
                    f"capacity {capacity}"
                )
        if sum(len(tokens) for tokens in seeds.tokens) == 0:
            return
        device_tokens = torch.tensor(
            list(itertools.chain.from_iterable(seeds.tokens)),
            dtype=torch.int32,
            pin_memory=(
                torch.device(self.device).type != "cpu" and is_pin_memory_available()
            ),
        ).to(self.device, non_blocking=True)
        offset = 0
        draft = self.draft_request_token_history_ids
        for slot, prefix_length, tokens in zip(
            seeds.slots, seeds.prefix_lengths, seeds.tokens
        ):
            start = prefix_length - len(tokens)
            history[slot, start:prefix_length].copy_(
                device_tokens[offset : offset + len(tokens)]
            )
            if draft is not None and len(tokens) > 1:
                # The draft stream is the request stream shifted one token
                # left, at the same positions.
                draft[slot, start : prefix_length - 1].copy_(
                    device_tokens[offset + 1 : offset + len(tokens)]
                )
            offset += len(tokens)

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter)
    # ------------------------------------------------------------------

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        """The per-slot rows a retraction snapshot images, in a fixed order.

        The next step's inputs (``future_input_map``, the tree parents),
        whether their candidate columns are real, the committed frontier and
        the verifier's recorded proposal distributions: re-deriving any of
        them needs a forward, so a restore copies them byte for byte.
        """
        rows = [
            self.valid_cache_lengths[slot],
            self.future_input_map[slot],
            self.spec_candidates_ready[slot],
            self.stop_token_ids[slot],
            self.token_limits[slot],
            # Always False for a victim (only a quiescent, unfinished request
            # is retracted); imaging it clears a previous occupant's flag.
            self.stopped[slot],
        ]
        if self.draft_probs is not None:
            rows.append(self.draft_probs[slot])
        if self.draft_sample_ids is not None:
            rows.append(self.draft_sample_ids[slot])
        if self.future_parent_map is not None:
            rows.append(self.future_parent_map[slot])
        if self.future_draft_q is not None:
            q = self.future_draft_q
            rows += [q.q[slot], q.q_ids[slot], q.slot[slot], q.pos[slot]]
        return rows

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(
        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        del admission_id
        pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        # The scheduler supplies an explicit anchor on restore. The prologue
        # checks the imaged candidates just as on a remote landing. Missing
        # chain proposals invalidate the row except on the first context-only
        # bootstrap. Non-chain rows may verify just the anchor.
        del admission_id
        unpack_slot_rows(self.slot_state_rows(slot), src, stream)
        # An image may predate the first stop binding (a remote landing).
        # Rebind the admission's canonical criteria before its next forward,
        # without resetting the restored running state.
        self._stop_criteria_owners[slot] = None

    def reset_states(
        self,
        extend_request_pool_indices: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
    ) -> None:
        fused = fuses_admission_rows(self.device)
        if fused:
            reset_request_rows(
                extend_request_pool_indices,
                extend_prefix_lens,
                self.valid_cache_lengths,
                self.spec_candidates_ready,
                self.stopped,
                self.ngram_accepted_tokens,
                self.ngram_needs_seed,
            )
        else:
            self.valid_cache_lengths[extend_request_pool_indices] = extend_prefix_lens
            self.spec_candidates_ready.index_fill_(
                0, extend_request_pool_indices, False
            )
            self.stopped.index_fill_(0, extend_request_pool_indices, False)
        self.reset_draft_candidates(extend_request_pool_indices)
        if not fused and self.ngram_accepted_tokens is not None:
            assert self.ngram_needs_seed is not None
            self.ngram_accepted_tokens.index_fill_(0, extend_request_pool_indices, -1)
            self.ngram_needs_seed.index_fill_(0, extend_request_pool_indices, True)

    def reset_all_slots(self) -> None:
        """Reset every request slot, the padding slot included, to its
        starting state."""
        slots = torch.arange(
            self.valid_cache_lengths.numel(), dtype=torch.int64, device=self.device
        )
        # The fused reset takes int64 lengths, as a served reset's packet does.
        lengths_dtype = (
            torch.int64 if fuses_admission_rows(self.device) else torch.int32
        )
        self.reset_states(slots, torch.zeros_like(slots, dtype=lengths_dtype))

    def reset_draft_candidates(self, extend_request_pool_indices: torch.Tensor) -> None:
        # Invalidate the previous occupant's proposals before drafting or landing.
        self.reset_draft_probs(extend_request_pool_indices)
        if self.future_draft_q is not None:
            # Reset sparse lane ownership before a new walk or PD landing.
            self.future_draft_q.slot.index_fill_(0, extend_request_pool_indices, -1)

    def warmup_admission_kernels(self, padding_index: int) -> None:
        """Warm the handoff, slot reset, stop binding and state-table mask before serving.

        The reset and stop binding restore the padding slot's initial values.
        The reset takes int64 lengths, as a served reset's packet supplies them.
        """
        if torch.device(self.device).type != "cpu":
            mask_stopped_state_tables(
                self.stopped,
                torch.tensor([padding_index], dtype=torch.int64, device=self.device),
                torch.zeros((1, 1, 1), dtype=torch.int32, device=self.device),
            )
        reset = fuses_admission_rows(self.device)
        warm_handoff = (
            self.uses_explicit_chain_handoff and self.draft_handoff is not None
        )
        if not reset and not warm_handoff:
            return
        rows, lengths = torch.tensor(
            [[padding_index], [0]], dtype=torch.int64, device=self.device
        ).unbind()
        if warm_handoff:
            # A local anchor warms the configured representation without consuming it.
            self.consume_draft_handoff(rows, [-1])
        if not reset:
            return
        reset_request_rows(
            rows,
            lengths,
            self.valid_cache_lengths,
            self.spec_candidates_ready,
            self.stopped,
            self.ngram_accepted_tokens,
            self.ngram_needs_seed,
        )
        bind_stop_rows(
            [padding_index],
            [(torch.iinfo(torch.int32).max, [])],
            self.stop_token_ids,
            self.token_limits,
        )

    def changed_stop_rows(self, admission_ids, request_pool_indices, stop_criteria):
        if len(stop_criteria) != len(admission_ids):
            raise ValueError(
                f"{len(stop_criteria)} stop criteria for {len(admission_ids)} requests"
            )
        return [
            i
            for i, (admission_id, slot) in enumerate(
                zip(admission_ids, request_pool_indices, strict=True)
            )
            if self._stop_criteria_owners[slot] != admission_id
        ]

    def prefill_admission(self, changed, slots, criteria):
        return PrefillAdmission(
            [
                (slots[i], criteria[i].token_limit, criteria[i].stop_token_ids)
                for i in changed
            ],
            self.spec_candidates_ready,
            self.stopped,
            self.ngram_accepted_tokens,
            self.ngram_needs_seed,
            self.stop_token_ids,
            self.token_limits,
        )

    def record_stop_owners(self, changed, slots, admission_ids):
        for i in changed:
            self._stop_criteria_owners[slots[i]] = admission_ids[i]

    def bind_stop_criteria(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: Sequence[int],
        stop_criteria: Sequence[StopCriteria],
    ) -> torch.Tensor | None:
        """Write the stop criteria of every slot whose admission changed.

        Runs on the stream the forward runs on, ahead of it; a slot keeps its
        rows while the same admission holds it. Restore invalidates the
        binding so even an image taken before first use gets canonical criteria.
        Criteria are fixed at admission; reusing a public request ID creates
        a new admission even when its criteria happen to be equal.

        Returns:
            The device indices (int64) of the slots whose admission changed,
            or None when every slot keeps its admission.
        """
        changed = self.changed_stop_rows(
            admission_ids, request_pool_indices, stop_criteria
        )
        if not changed:
            return None
        if fuses_admission_rows(self.device):
            # The packed transfer supplies both the kernel and the caller's
            # rebound slot list. Only changed admissions may replace criteria.
            slots = bind_stop_rows(
                [request_pool_indices[i] for i in changed],
                [
                    (stop_criteria[i].token_limit, stop_criteria[i].stop_token_ids)
                    for i in changed
                ],
                self.stop_token_ids,
                self.token_limits,
            )
            self.record_stop_owners(changed, request_pool_indices, admission_ids)
            return slots
        pin = torch.device(self.device).type != "cpu" and is_pin_memory_available()
        slots = torch.tensor(
            [request_pool_indices[i] for i in changed],
            dtype=torch.int64,
            pin_memory=pin,
        )
        token_ids = torch.full(
            (len(changed), MAX_STOP_TOKEN_IDS), -1, dtype=torch.int32, pin_memory=pin
        )
        limits = torch.empty(len(changed), dtype=torch.int32, pin_memory=pin)
        for row, i in enumerate(changed):
            criteria = stop_criteria[i]
            ids = criteria.stop_token_ids
            token_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            limits[row] = criteria.token_limit
            self._stop_criteria_owners[request_pool_indices[i]] = admission_ids[i]
        slots = slots.to(self.device, non_blocking=True)
        self.stop_token_ids.index_copy_(
            0, slots, token_ids.to(self.device, non_blocking=True)
        )
        self.token_limits.index_copy_(
            0, slots, limits.to(self.device, non_blocking=True)
        )
        return slots

    def apply_stop_conditions(
        self,
        req_pool_indices: torch.Tensor,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        prompt_lengths: torch.Tensor,
        request_ends: torch.Tensor,
        *,
        num_extends: int,
        num_prefill_outputs: int,
        decode_width: int,
        padding_index: int,
    ) -> None:
        """Cut this forward's accepted widths at each request's stop
        conditions and record which requests ended (``stopped``, per slot,
        and ``request_ends``, the per-row report the control plane reads).

        Must run before anything reads ``accept_lengths``; see
        ``tokenspeed_kernel.ops.metadata.apply_stop_conditions``.
        """
        apply_stop_conditions(
            req_pool_indices,
            output_tokens,
            accept_lengths,
            input_lengths,
            prompt_lengths,
            self.valid_cache_lengths,
            self.stop_token_ids,
            self.token_limits,
            self.stopped,
            request_ends,
            num_extends=num_extends,
            num_prefill_outputs=num_prefill_outputs,
            decode_width=decode_width,
            padding_index=padding_index,
        )

    def masked_state_tables(
        self,
        block_tables: Mapping[str, torch.Tensor],
        req_pool_indices: torch.Tensor,
        state_group_ids: Sequence[str],
    ) -> Mapping[str, torch.Tensor]:
        """The batch's block tables with stopped requests' state rows padded.

        A padding row (both slots ``-1``) reads the zero state and writes
        nothing, the contract graph padding rows already follow, so a
        forward dispatched behind the one that ended a request leaves the
        request's live state block as that forward found it.

        The tables are this step's own upload, so the rows are padded in
        place: they stay views of the one packed upload, which the attention
        routers unpack in a single launch. The upload holds the state groups'
        tables end to end, so one launch pads them all; tables laid out any
        other way take one launch each.
        """
        tables = block_tables
        state_tables = [tables[group_id] for group_id in state_group_ids]
        stacked = _stacked_view(state_tables)
        if stacked is not None and stacked.is_cuda:
            mask_stopped_state_tables(self.stopped, req_pool_indices, stacked)
            return tables
        stopped_rows = self.stopped.index_select(0, req_pool_indices)[:, None]
        if stacked is not None:
            stacked.masked_fill_(stopped_rows, -1)
            return tables
        for table in state_tables:
            table.masked_fill_(stopped_rows, -1)
        return tables

    def publish_draft_window(
        self, slots: torch.Tensor, window: torch.Tensor, *, proposed: bool
    ) -> None:
        """Publish to the slots captured before the draft tail released the stream."""
        if proposed and self.point_proposals:
            assert self.draft_sample_ids is not None
            publish_point_window(
                slots,
                window.to(torch.int32),
                self.future_input_map,
                self.draft_sample_ids,
                self.spec_candidates_ready,
                self.vocab_size,
            )
            return
        commit_drafted_rows(
            window,
            slots,
            self.future_input_map,
            self.spec_candidates_ready if proposed and window.is_cuda else None,
            None,
            self.vocab_size,
            bound_draws=not self.point_proposals,
        )
        if proposed and not window.is_cuda:
            self.mark_spec_candidates_drafted(slots)

    def mark_spec_candidates_drafted(self, req_pool_indices: torch.Tensor) -> None:
        """The drafter wrote these slots' next-step rows: their candidates are real.

        Tensor-only (``index_fill_``), so it records into a decode graph with
        the row writes it follows.
        """
        self.spec_candidates_ready.index_fill_(0, req_pool_indices, True)

    def bootstrap_draft_probs(self, slots: torch.Tensor) -> torch.Tensor:
        """Materialize only completed prompts in global target vocabulary order."""
        candidates = self.future_input_map[slots, 1:]
        if self.point_proposals:
            # Expand only the final Prefill rows. Invalid IDs must reach the
            # request-level error path without indexing outside the vocabulary.
            bad = self.invalid_draft_rows(slots, candidates)
            rows = torch.zeros(
                (*candidates.shape, self.vocab_size),
                dtype=torch.float32,
                device=candidates.device,
            )
            columns = candidates.long().clamp_(0, self.vocab_size - 1)
            rows.scatter_(2, columns.unsqueeze(-1), 1.0)
        elif self.draft_probs is not None:
            if self.draft_probs.shape[-1] != self.vocab_size:
                raise ValueError("PD requires whole vocabulary proposal rows")
            rows = self.draft_probs[:, :-1].index_select(0, slots)
            bad = self.invalid_draft_rows(slots, candidates)
        else:
            q = self.future_draft_q
            if q is None or self.future_parent_map is not None:
                raise ValueError("PD requires a chain proposal table")
            rows = q.dense_chain(slots, self.vocab_size)
            # A clamped or duplicate selector ID can change the residual even
            # when the sampled lane is intact. Check only K IDs at PD export.
            ids = q.q_ids.index_select(0, slots).sort(dim=-1).values
            invalid = (ids[..., 0] < 0) | (ids[..., -1] >= self.vocab_size)
            invalid |= (ids[..., 1:] == ids[..., :-1]).any(dim=-1)
            bad = self.invalid_draft_rows(slots, candidates) | invalid.any(dim=-1)
        # Do not let a valid-looking stale distribution acquire fresh IDs on
        # landing. A zero selected mass fails PD admission for this row only.
        bad |= ~self.spec_candidates_ready[slots]
        selected = candidates[:, :1].long().clamp(0, self.vocab_size - 1)
        first = rows[:, 0]
        first.scatter_(
            1, selected, first.gather(1, selected).masked_fill(bad[:, None], 0.0)
        )
        return rows

    def write_remote_spec_candidate_ids(
        self, req_pool_idx: int, candidate_ids: list[int], draft_probs: bytes | None
    ) -> None:
        width = self.future_input_map.shape[1]
        if self.local_draft_mass is not None:
            raise ValueError("A local proposal pool cannot import remote candidates")
        if len(candidate_ids) != width:
            raise RuntimeError(
                f"remote spec candidate width mismatch: got {len(candidate_ids)}, expected {width}"
            )
        if width > 1 and self.draft_sample_ids is not None and draft_probs is None:
            raise ValueError("remote candidates require recorded draft probabilities")
        if draft_probs is not None:
            if self.draft_sample_ids is None:
                raise ValueError("remote draft probabilities require a chain q table")
            if len(draft_probs) != (width - 1) * self.vocab_size * 4:
                raise ValueError(
                    "remote draft probabilities have the wrong byte length"
                )
            # The wire always carries full rows. Stage only this rank's columns.
            rows = np.frombuffer(draft_probs, dtype="<f4").reshape(
                width - 1, self.vocab_size
            )
            if self.point_proposals:
                valid = all(
                    0 <= token < self.vocab_size
                    and row[token] == 1.0
                    and np.count_nonzero(row) == 1
                    for row, token in zip(rows, candidate_ids[1:], strict=True)
                )
            else:
                valid = (
                    self.validate_remote_draft is None
                    or self.validate_remote_draft(candidate_ids, rows)
                )
            if not valid:
                # Leave a failed landing unpublished. -2 distinguishes it
                # from a fresh context-only slot, and n-gram reads see safe IDs.
                self.future_input_map[req_pool_idx].zero_()
                self.draft_sample_ids[req_pool_idx].fill_(-2)
                self.spec_candidates_ready[req_pool_idx].fill_(False)
                return
            if not self.point_proposals:
                start = self.draft_probs_vocab_start
                columns = (
                    self.vocab_size
                    if self.draft_probs is None
                    else self.draft_probs.shape[2]
                )
                staged = torch.empty(
                    (width - 1, columns), dtype=torch.float32, pin_memory=True
                )
                staged.numpy()[:] = rows[:, start : start + columns]
                if self.draft_probs is not None:
                    self.draft_probs[req_pool_idx, :-1].copy_(staged, non_blocking=True)
        ids = torch.tensor(
            candidate_ids,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        ).to(self.device, non_blocking=True)
        if draft_probs is not None:
            assert self.draft_sample_ids is not None
            if not self.point_proposals and self.draft_probs is None:
                assert self.future_draft_q is not None
                self.future_draft_q.load_chain(
                    req_pool_idx, staged.to(self.device, non_blocking=True), ids[1:]
                )
            self.draft_sample_ids[req_pool_idx].copy_(ids[1:])
        self.future_input_map[req_pool_idx, :width] = ids
        # fill_, not `[req_pool_idx] = True`: assigning a Python scalar stages
        # it through a pageable host tensor, a host sync on the forward thread.
        self.spec_candidates_ready[req_pool_idx].fill_(True)
