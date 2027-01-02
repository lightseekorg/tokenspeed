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

from itertools import accumulate, compress
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.metadata import (
    PrefillAdmission,
    PrefillTokenIds,
    PrepTape,
    Reg,
    prefill_input_rows,
    stages_packed_prefill_inputs,
)
from tokenspeed_kernel.ops.metadata.ngram import NGramHashParams, prepare_ngram_inputs

from tokenspeed.runtime.execution.cache_loc_kernel import (
    fused_decode_input_prep,
    fused_decode_input_prep_padded,
    gather_decode_input_ids,
)
from tokenspeed.runtime.execution.forward_batch_info import compute_position_triton
from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
from tokenspeed.runtime.execution.types import NGramInputs
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    is_mm_pad_value,
    substitute_mm_pad_,
)
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates


logger = get_colorful_logger(__name__)

# Register slots uploaded for the padding tape (see InputBuffers._record_pad_tape).
_PAD_TAPE_REGS = 4
assert max(Reg.BS, Reg.TOKENS) < _PAD_TAPE_REGS


def _batch_row_offsets(
    max_bs: int, ngram_seed_elems: int = 0
) -> tuple[int, int, int, int]:
    """Where the parts behind the slot vectors start in a batch-row block.

    In int64 words: the state-write rows, the padding tape's registers, the
    optional Engram seed buffer and the input lengths. Each start is even, so
    16-byte aligned. Triton compiles a kernel once more for a pointer that is
    not, and the startup warmup covers only aligned ones.
    """
    odd = max_bs % 2
    state_writes_at = 3 * max_bs + odd
    regs_at = state_writes_at + max_bs + odd
    ngram_seed_at = regs_at + _PAD_TAPE_REGS
    lengths_at = ngram_seed_at + ngram_seed_elems + (ngram_seed_elems % 2)
    return state_writes_at, regs_at, ngram_seed_at, lengths_at


def is_uniform_decode(
    bs: int, num_extends: int, input_lengths, total_tokens: int
) -> bool:
    """Whether all rows belong to a single fixed-width decode batch."""
    return (
        num_extends == 0
        and bs > 0
        and total_tokens == bs * input_lengths[0]
        and all(length == input_lengths[0] for length in input_lengths)
    )


def has_decode_override(decode_input_ids) -> bool:
    """The scheduler marks rows without explicit input tokens with -1."""
    return decode_input_ids is not None and any(x != -1 for x in decode_input_ids)


class InputBuffers:
    """
    ForwardContext tensor data source, read-only after fill. Holds only
    model-forward inputs; per-request sampling scalars (temperature, top_k,
    penalties, seed, etc.) live on the sampling backend as pool-indexed
    buffers populated on slot flips.
    """

    def __init__(
        self,
        max_bs: int,
        max_num_tokens: int,
        state_write_padding_pool_index: int,
        device: str = "cuda",
        reads_state_checkpoints: bool = False,
    ):
        self.device = device
        # Whether the scheduler may give extend rows in-forward State
        # checkpoints (--enable-state-checkpoint-in-forward), so the batch
        # carries extend_state_checkpoint_lens (a scheduler build without the
        # option has no such field).
        self.reads_state_checkpoints = reads_state_checkpoints
        self.max_num_tokens = max_num_tokens
        self.state_write_padding_pool_index = state_write_padding_pool_index
        self.max_bs = max_bs
        self.all_extends_mid_chunk = False
        # The last staged batch's request pool rows, on the host.
        self.req_pool_indices_host: tuple[int, ...] = ()
        self.ngram_previous_tokens_buf: torch.Tensor | None = None
        self.ngram_raw_ids_buf: torch.Tensor | None = None
        self.ngram_token_mask_buf: torch.Tensor | None = None
        self.ngram_seed_buf: torch.Tensor | None = None
        self.ngram_prefix_buf: torch.Tensor | None = None
        self.ngram_hash_ids_buf: torch.Tensor | None = None
        self.ngram_padding_hash: torch.Tensor | None = None
        self.ngram_hash_params: NGramHashParams | None = None
        self._ngram_vocab_size = 0
        self._ngram_active_tokens = 0
        self._ngram_seed_elems = 0
        self._ngram_seed_staged_len = 0
        self._verify_masks_dirty = False
        self._dirty_mrope_tokens: int = 0
        # Host shadow of mrope_position_deltas_buf: () means the full buffer is
        # all zeros; a non-empty tuple holds the staged prefix; None means dirty.
        self._mrope_deltas_state: tuple[int, ...] | None = ()
        self._padded_decode_state: tuple[int, int, int] | None = None
        self._steady_row_slots_key: tuple[tuple[int, ...], tuple[int, ...]] | None = (
            None
        )
        # High-water mark of rows/tokens that may hold non-padding values.
        # Initialized conservatively to full capacity until the first scrub
        # (warmup_kernels or stage_input_buffers) establishes clean tails.
        self._dirty_tokens = max_num_tokens
        self._dirty_bs = max_bs
        # Per-modality in-vocab draft tokens; when set, fill rewrites the
        # drafter-only shift-1 buffer's media pad ids in place so drafters
        # only ever see embeddable input ids.
        self.mm_pad_substitute_ids: dict[Modality, int] = {}

        with torch.device(device):
            # Initialise buffers to the *padding* values the captured graph
            # expects for padded rows (input_ids=1, positions=0, req_pool=0,
            # seq_lens=1, execution slot=max_bs + 1). Each iteration
            # overwrites the active prefix [:total_tokens];
            # fill_input_buffers refreshes the padding tail
            # [total_tokens:] back to these defaults every step, because a
            # larger prior iter can leave stale values past the current
            # prefix. KV write locations are backend-owned (write_locations);
            # no location buffer lives here.
            self.input_ids_buf = torch.ones((max_num_tokens,), dtype=torch.int32)
            # Used in draft prefill
            self.shifted_prefill_ids_buf = torch.ones_like(self.input_ids_buf)
            # Packed request layout read by request-token history; see
            # prepare_request_token_history_inputs.
            self.request_token_history_input_lengths_buf = torch.ones(
                (max_bs,), dtype=torch.int32
            )
            self.input_start_offsets_buf = torch.zeros(max_bs + 1, dtype=torch.int32)
            self.active_request_mask_buf = torch.zeros(max_bs, dtype=torch.bool)
            # Zero (not arange) so padded positions read a consistent, in-range
            # value; the tail is re-zeroed every iteration by fill_input_buffers.
            self.positions_buf = torch.zeros(max_num_tokens, dtype=torch.int64)
            self.mrope_positions_buf = torch.zeros(
                (3, max_num_tokens), dtype=torch.int64
            )
            self.mrope_position_deltas_buf = torch.zeros(max_bs, dtype=torch.int64)
            # What a fill knows about each row lives in one block, so that one
            # H2D uploads it (_stage_batch_rows). The upload ends with the
            # lengths of max_bs rows; the padding tape clears the rest.
            self.execution_slot_padding = RequestSlotLayout(max_bs).padding
            self._staged_batch_rows: torch.Tensor = torch.empty(0, dtype=torch.int64)
            self._row_slots: torch.Tensor = torch.empty((3, 0), dtype=torch.int64)
            self._fresh_execution_slots: torch.Tensor = torch.empty(
                0, dtype=torch.int64
            )
            self.execution_slots_buf: torch.Tensor = torch.empty(0, dtype=torch.int64)
            self.req_pool_indices_buf: torch.Tensor = torch.empty(0, dtype=torch.int64)
            self.state_write_req_pool_indices_buf: torch.Tensor = torch.empty(
                0, dtype=torch.int64
            )
            self._pad_tape_regs: torch.Tensor = torch.empty(0, dtype=torch.int64)
            self.input_lengths_buf: torch.Tensor = torch.empty(0, dtype=torch.int32)
            self._dummy_row_slots: torch.Tensor = torch.empty((2, 0), dtype=torch.int64)
            self._allocate_batch_rows(ngram_context_len=0)
            self.seq_lens_buf = torch.ones((max_bs,), dtype=torch.int32)
            self.force_single_token_verify_buf = torch.zeros(max_bs, dtype=torch.bool)
            self.invalid_drafts_buf = torch.zeros(max_bs, dtype=torch.bool)
            self.reserved_slot = torch.zeros((), dtype=torch.int64)
            self.extend_prefix_lens_buf = torch.zeros(max_bs, dtype=torch.int32)
            self.extend_seq_lens_buf = torch.zeros(max_bs, dtype=torch.int32)
            # Each extend row's whole prompt: the sampling epilogue stops a
            # request only on the chunk that completes its prompt.
            self.extend_prompt_lens_buf = torch.zeros(max_bs, dtype=torch.int32)

        # NOT pinned: python readers only; the H2D uses the per-step bulk pinned staging (_bulk_pinned).
        self.extend_prefix_lens_cpu = torch.zeros(max_bs, dtype=torch.int32)
        self.extend_seq_lens_cpu = torch.zeros(max_bs, dtype=torch.int32)
        # Host-only extend facts the attention backend plans from: how many
        # leading input rows re-feed cached prompt positions (bounded replay)
        # and each request's whole prompt length (whether this chunk ends it).
        self.extend_replay_lens_cpu = torch.zeros(max_bs, dtype=torch.int32)
        self.extend_prompt_lens_cpu = torch.zeros(max_bs, dtype=torch.int32)
        # Host-only: tokens of each extend row's chunk before its in-forward
        # State checkpoint, 0 for none.
        self.extend_state_checkpoint_lens_cpu = torch.zeros(max_bs, dtype=torch.int32)
        self._pad_tape = self._record_pad_tape()

    def _allocate_batch_rows(self, ngram_context_len: int) -> None:
        """Allocate one contiguous 16-byte-aligned block for host-staged inputs.

        Args:
            ngram_context_len: Engram history width, or ``0`` when inactive.
        """
        max_bs = self.max_bs
        max_num_tokens = self.max_num_tokens
        ngram_seed_elems = (
            max_bs * (ngram_context_len + 4) if ngram_context_len > 0 else 0
        )
        self._ngram_seed_elems = ngram_seed_elems
        *_, lengths_at = _batch_row_offsets(max_bs, ngram_seed_elems)
        batch_rows = torch.zeros(
            lengths_at + (max_num_tokens + 1) // 2,
            dtype=torch.int64,
            device=self.device,
        )
        staged_lengths_words = (min(max_bs, max_num_tokens) + 1) // 2
        self._staged_batch_rows = batch_rows[: lengths_at + staged_lengths_words]
        (
            self._row_slots,
            self.state_write_req_pool_indices_buf,
            self._pad_tape_regs,
            ngram_seed,
            input_lengths,
        ) = self._split_batch_rows(batch_rows)
        self.ngram_seed_buf = ngram_seed if ngram_seed_elems > 0 else None
        self.input_lengths_buf = input_lengths[:max_num_tokens].fill_(1)
        self.state_write_req_pool_indices_buf.fill_(self.state_write_padding_pool_index)
        self._row_slots[1].fill_(self.execution_slot_padding)
        self._fresh_execution_slots = self._row_slots[0, :0]
        self.execution_slots_buf = self._row_slots[1]
        self.req_pool_indices_buf = self._row_slots[2]
        self._dummy_row_slots = self._row_slots[1:].clone()
        self._dirty_tokens = max_num_tokens
        self._dirty_bs = max_bs

    def prepare_request_token_history_inputs(
        self,
        *,
        batch_size: int,
        num_extends: int,
        decode_width: int,
    ) -> None:
        """Publish the packed batch layout request-token history reads.

        Args:
            batch_size: Rows the layout covers, graph padding included.
            num_extends: Leading rows whose widths are their input lengths.
            decode_width: Packed width of every remaining (decode) row.
        """
        if not 0 <= num_extends <= batch_size <= self.max_bs:
            raise ValueError(
                "request-token history batch sizes must satisfy "
                f"0 <= num_extends <= batch_size <= {self.max_bs}"
            )
        if decode_width <= 0:
            raise ValueError("request-token history decode width must be positive")
        lengths = self.request_token_history_input_lengths_buf[:batch_size]
        lengths.copy_(self.input_lengths_buf[:batch_size])
        lengths[num_extends:].fill_(decode_width)
        offsets = self.input_start_offsets_buf[: batch_size + 1]
        offsets[0].zero_()
        torch.cumsum(lengths, dim=0, out=offsets[1:])
        self.active_request_mask_buf[:batch_size].fill_(True)

    def prepare_request_token_history_graph_inputs(
        self, *, active_bs: int, padded_bs: int, decode_width: int
    ) -> None:
        """Lay out a fixed-width decode graph batch; padding rows are inactive."""
        if not 0 <= active_bs <= padded_bs <= self.max_bs:
            raise ValueError(
                "request-token history graph batch sizes must satisfy "
                f"0 <= active_bs <= padded_bs <= {self.max_bs}"
            )
        torch.arange(
            0,
            padded_bs * decode_width + 1,
            decode_width,
            dtype=torch.int32,
            device=self.device,
            out=self.input_start_offsets_buf[: padded_bs + 1],
        )
        self.prepare_active_request_mask(active_bs=active_bs, padded_bs=padded_bs)

    def prepare_active_request_mask(self, *, active_bs: int, padded_bs: int) -> None:
        """Publish live decode rows, including an all-padding idle rank."""
        self.active_request_mask_buf[:active_bs].fill_(True)
        self.active_request_mask_buf[active_bs:padded_bs].fill_(False)

    def init_ngram_buffers(
        self, context_len: int, hash_params: NGramHashParams | None, vocab_size: int
    ) -> None:
        """Allocate forward-sized, pointer-stable Engram inputs; no request cache."""
        if context_len == 0:
            return
        if context_len != 3 or hash_params is None:
            raise ValueError(
                "Engram preparation requires three-token history and hash constants"
            )
        if hash_params.token_map.numel() < vocab_size:
            # Preparation treats every id below vocab_size as a valid token.
            raise ValueError(
                f"Engram token map covers {hash_params.token_map.numel()} ids, "
                f"fewer than the vocabulary of {vocab_size}"
            )
        self.ngram_hash_params = hash_params
        self._ngram_vocab_size = vocab_size
        self.ngram_previous_tokens_buf = torch.full(
            (self.max_num_tokens, context_len),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self.ngram_token_mask_buf = torch.zeros(
            self.max_num_tokens, dtype=torch.bool, device=self.device
        )
        # Re-lay out the batch-row block to include ngram_seed_buf so decode
        # uploads slots, state-write rows, tape regs, Engram seed, and lengths
        # in one H2D copy.
        self._allocate_batch_rows(ngram_context_len=context_len)
        self._pad_tape = self._record_pad_tape()
        # A decode step's raw ids: the n-gram launch hashes them and writes
        # the bounded ids into input_ids_buf.
        self.ngram_raw_ids_buf = torch.empty_like(self.input_ids_buf)
        self.ngram_prefix_buf = torch.full(
            (self.max_bs, context_len), -1, dtype=torch.int64, device=self.device
        )
        self.ngram_padding_hash = hash_params.hash(
            self.input_ids_buf[:1],
            self.ngram_previous_tokens_buf[:1],
            self.ngram_token_mask_buf[:1],
        )
        self.ngram_hash_ids_buf = self.ngram_padding_hash.expand(
            self.max_num_tokens, -1, -1
        ).clone()

    def ngram_model_kwargs(self, num_tokens: int) -> dict[str, torch.Tensor]:
        """Borrow pointer-stable prepared hashes and masks for every model forward."""
        if self.ngram_previous_tokens_buf is None:
            return {}
        assert self.ngram_token_mask_buf is not None
        assert self.ngram_hash_ids_buf is not None
        return {
            "engram_hash_ids": self.ngram_hash_ids_buf[:num_tokens],
            "engram_token_mask": self.ngram_token_mask_buf[:num_tokens],
        }

    def fill_ngram_inputs(
        self,
        snapshot: NGramInputs | None,
        total_tokens: int,
        runtime_states: RuntimeStates,
        forward_op,
        *,
        raw_ids: torch.Tensor | None = None,
        future_inputs: torch.Tensor | None = None,
        bounded_ids: torch.Tensor | None = None,
    ) -> None:
        """Assemble branch-local raw history before embedding-ID clamping.

        For token ``j`` and distance ``d``, uses ``input[j - d]`` if
        ``j >= d``, else ``accepted_prefix[d - j - 1]``. Covers prefill,
        decode, and speculative verify.

        Args:
            snapshot: Immutable host seed per request in ``forward_op``.
            total_tokens: Packed input token count for the batch.
            runtime_states: Owner of the accepted prefix and cache lengths.
            forward_op: Scheduled batch metadata.
            raw_ids: Optional raw token buffer when separate from
                ``input_ids_buf``.
            future_inputs: Optional pool-indexed raw decode IDs table for
                fused decode gather/clamp.
            bounded_ids: Optional contiguous destination for clamped model IDs.
        """
        staged_len = self._ngram_seed_staged_len
        self._ngram_seed_staged_len = 0
        if self.ngram_previous_tokens_buf is None:
            if snapshot is not None:
                raise ValueError("N-gram snapshot supplied without input buffers")
            return
        assert self.ngram_token_mask_buf is not None
        assert self.ngram_seed_buf is not None
        assert self.ngram_prefix_buf is not None
        assert self.ngram_hash_ids_buf is not None
        assert self.ngram_hash_params is not None
        assert self.ngram_padding_hash is not None
        tail = runtime_states.ngram_accepted_tokens
        needs_seed = runtime_states.ngram_needs_seed
        assert tail is not None and needs_seed is not None
        bs = len(forward_op.request_ids)
        if (
            snapshot is None
            or len(snapshot.tokens) != bs
            or len(snapshot.positions) != bs
        ):
            raise ValueError("Engram requires one history snapshot per request")
        context_len = self.ngram_previous_tokens_buf.shape[1]
        if any(len(row) != context_len + 1 for row in snapshot.tokens):
            raise ValueError("Engram snapshot has the wrong history width")
        # The untouched suffix starts clear and remains clear. On shrink, scrub
        # the preceding live range too, so every graph bucket sees dead padding.
        refresh_tokens = max(total_tokens, self._ngram_active_tokens)
        if bs == 0:
            self.ngram_previous_tokens_buf[:refresh_tokens].fill_(-1)
            self.ngram_token_mask_buf[:refresh_tokens].zero_()
            self.ngram_hash_ids_buf[:refresh_tokens].copy_(self.ngram_padding_hash)
            self._ngram_active_tokens = 0
            return

        expected_len = bs * (context_len + 4)
        if staged_len == expected_len:
            seed = self.ngram_seed_buf[:expected_len]
        else:
            num_extends = forward_op.num_extends()
            overrides = forward_op.decode_input_ids
            reset = [
                i < num_extends
                or runtime_states.ngram_request_ids[slot] != rid
                or (overrides is not None and overrides[i - num_extends] != -1)
                for i, (rid, slot) in enumerate(
                    zip(forward_op.request_ids, forward_op.request_pool_indices)
                )
            ]
            # One fresh pinned allocation and one H2D. The GPU destination is
            # stable; the host source must not be reused while an earlier copy
            # is in flight.
            seed_values: list[int] = []
            for row in snapshot.tokens:
                seed_values.extend(row)
            seed_values.extend(snapshot.positions)
            seed_values.extend(reset)
            seed_values.extend(accumulate(forward_op.input_lengths))
            seed_cpu = torch.empty(
                len(seed_values), device="cpu", dtype=torch.int64, pin_memory=True
            )
            seed_cpu.numpy()[:] = seed_values
            seed = self.ngram_seed_buf[: len(seed_values)]
            seed.copy_(seed_cpu, non_blocking=True)
            for rid, slot in zip(
                forward_op.request_ids, forward_op.request_pool_indices
            ):
                runtime_states.ngram_request_ids[slot] = rid
        token_count = bs * (context_len + 1)
        tokens = seed[:token_count].view(bs, context_len + 1)
        positions = seed[token_count : token_count + bs]
        reset_device = seed[token_count + bs : token_count + 2 * bs]
        request_ends = seed[token_count + 2 * bs :]
        slots = self.req_pool_indices_buf[:bs]
        lengths = forward_op.input_lengths
        uniform_length = lengths[0] if all(n == lengths[0] for n in lengths) else 0
        out_bounded_ids = (
            bounded_ids
            if bounded_ids is not None
            else (None if raw_ids is None else self.input_ids_buf[:total_tokens])
        )
        prepare_ngram_inputs(
            tokens,
            positions,
            reset_device,
            slots,
            runtime_states.valid_cache_lengths,
            request_ends,
            tail,
            needs_seed,
            self.input_ids_buf if raw_ids is None else raw_ids,
            self.ngram_previous_tokens_buf[:refresh_tokens],
            self.ngram_token_mask_buf[:refresh_tokens],
            self.ngram_prefix_buf[:bs],
            self.ngram_hash_ids_buf[:refresh_tokens],
            total_tokens,
            runtime_states.input_vocab_size,
            uniform_length,
            self.ngram_hash_params,
            bounded_ids=out_bounded_ids,
            future_inputs=future_inputs,
        )
        self._ngram_active_tokens = total_tokens

    def _record_pad_tape(self) -> "PrepTape | None":
        """One launch for the whole padding-tail scrub.

        The fills below are independent and touch persistent buffers, so a
        tape records them once and replays them as a single kernel instead of
        one launch each on every step's critical path. Non-CUDA callers keep
        the torch spelling.
        """
        if torch.device(self.device).type != "cuda":
            return None
        tape = PrepTape(self.device)
        tape.filltail(self.input_ids_buf, Reg.TOKENS, self.max_num_tokens, 1)
        tape.filltail(self.positions_buf, Reg.TOKENS, self.max_num_tokens, 0)
        for row in self.mrope_positions_buf:
            tape.filltail(row, Reg.TOKENS, self.max_num_tokens, 0)
        tape.filltail(self.input_lengths_buf, Reg.BS, self.max_num_tokens, 0)
        tape.filltail(self.req_pool_indices_buf, Reg.BS, self.max_bs, 0)
        tape.filltail(
            self.state_write_req_pool_indices_buf,
            Reg.BS,
            self.max_bs,
            self.state_write_padding_pool_index,
        )
        tape.filltail(self.seq_lens_buf, Reg.BS, self.max_bs, 1)
        tape.finalize()
        return tape

    def _bulk_pinned(self, *specs):
        """One pinned allocation for this step, sliced per (numel, dtype).

        NEVER persistent: a reused pinned buffer races with overlap
        scheduling (the CPU preps step N+1 while step N's async H2D from
        the same buffer may still be in flight). A fresh allocation per
        step is event-fenced by the caching host allocator; bulking keeps
        it to ONE allocation instead of one per field.
        """
        align = 8
        offsets, off = [], 0
        for numel, dtype in specs:
            nbytes = numel * dtype.itemsize
            offsets.append((off, numel, dtype))
            off += (nbytes + align - 1) // align * align
        bulk = torch.empty(off, dtype=torch.int8, pin_memory=True)
        return [bulk[o : o + n * dt.itemsize].view(dt) for o, n, dt in offsets]

    def _split_batch_rows(
        self, block: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice an int64 batch-row block into its 16-byte-aligned views.

        Args:
            block: Contiguous int64 storage on the device or pinned host.

        Returns:
            Tuple of ``(row_slots, state_writes, pad_tape_regs, ngram_seed,
            input_lengths)``.
        """
        max_bs = self.max_bs
        ngram_seed_elems = self._ngram_seed_elems
        state_writes_at, regs_at, ngram_seed_at, lengths_at = _batch_row_offsets(
            max_bs, ngram_seed_elems
        )
        return (
            block[: 3 * max_bs].view(3, max_bs),
            block[state_writes_at : state_writes_at + max_bs],
            block[regs_at:ngram_seed_at],
            block[ngram_seed_at : ngram_seed_at + ngram_seed_elems],
            block[lengths_at:].view(torch.int32),
        )

    def _stage_batch_rows(
        self,
        fresh_execution_slots: list[int],
        execution_slots: list[int],
        req_pool_indices: list[int],
        input_lengths: list[int],
        total_tokens: int,
        ngram_seed_values: list[int] | None = None,
    ) -> None:
        """Pack batch rows, tape regs, and optional Engram seed in one H2D.

        Args:
            fresh_execution_slots: Execution slots newly claimed this round.
            execution_slots: Active execution slots in batch order.
            req_pool_indices: Request-pool row indices in batch order.
            input_lengths: Packed token count per request in batch order.
            total_tokens: Packed token count for the batch.
            ngram_seed_values: Optional flattened Engram seed values to upload
                in the same copy.
        """
        num_fresh = len(fresh_execution_slots)
        batch_size = len(req_pool_indices)
        (staged,) = self._bulk_pinned((self._staged_batch_rows.numel(), torch.int64))
        slots, state_writes, regs, ngram_seed, lengths = (
            view.numpy() for view in self._split_batch_rows(staged)
        )
        slots[0, :num_fresh] = fresh_execution_slots
        slots[1, :batch_size] = execution_slots
        slots[1, batch_size:] = self.execution_slot_padding
        slots[2, :batch_size] = req_pool_indices
        slots[2, batch_size:] = 0
        state_writes[:batch_size] = req_pool_indices
        state_writes[batch_size:] = self.state_write_padding_pool_index
        regs[Reg.TOKENS] = total_tokens
        regs[Reg.BS] = batch_size
        if ngram_seed_values is not None and self._ngram_seed_elems > 0:
            ngram_seed[: len(ngram_seed_values)] = ngram_seed_values
            self._ngram_seed_staged_len = len(ngram_seed_values)
        else:
            self._ngram_seed_staged_len = 0
        lengths[:batch_size] = input_lengths
        lengths[batch_size:] = 0
        self._staged_batch_rows.copy_(staged, non_blocking=True)
        self._fresh_execution_slots = self._row_slots[0, :num_fresh]

    def reset_row_slots(self) -> None:
        """Restore execution slots to padding, request rows to 0, and clear fresh slots."""
        self._fresh_execution_slots = self._row_slots[0, :0]
        self._row_slots[1:].copy_(self._dummy_row_slots)
        self._padded_decode_state = None
        self._steady_row_slots_key = None

    def can_gather_decode_ids(self, grammar_backend: str, capturable_grammar) -> bool:
        return self.ngram_previous_tokens_buf is None and (
            grammar_backend == "none" or capturable_grammar is not None
        )

    def invalidate_steady_row_slots(self) -> None:
        """Force the next decode step to re-upload ``_row_slots``."""
        self._steady_row_slots_key = None

    def steady_row_slots_match(
        self,
        req_pool_indices: tuple[int, ...],
        execution_slots: tuple[int, ...],
    ) -> bool:
        """Whether device ``_row_slots`` already holds this exact decode membership."""
        return self._steady_row_slots_key == (req_pool_indices, execution_slots)

    def stage_steady_decode_noop(
        self,
        *,
        req_pool_indices_host: tuple[int, ...],
        execution_slots_host: tuple[int, ...],
        in_graph_mrope: bool = False,
    ) -> bool:
        """Skip row-slot H2D and pre-graph prep when steady decode runs in-graph."""
        if (
            not self.positions_buf.is_cuda
            or (self._dirty_mrope_tokens != 0 and not in_graph_mrope)
            or not self.steady_row_slots_match(
                req_pool_indices_host, execution_slots_host
            )
        ):
            return False
        self.req_pool_indices_host = req_pool_indices_host
        self.all_extends_mid_chunk = False
        self._fresh_execution_slots = self._row_slots[0, :0]
        self._ngram_seed_staged_len = 0
        self._padded_decode_state = None
        return True

    def decode_padding_matches(
        self, bs: int, padded_bs: int, padding_slot: int
    ) -> bool:
        """Whether the fused decode prep already padded graph inputs for this shape."""
        return self._padded_decode_state == (bs, padded_bs, padding_slot)

    def mark_mrope_dirty(self, total_tokens: int) -> None:
        """Record that M-RoPE positions were written up to ``total_tokens``."""
        if total_tokens > self._dirty_mrope_tokens:
            self._dirty_mrope_tokens = total_tokens

    def stage_mrope_position_deltas(self, deltas: tuple[int, ...]) -> None:
        """Upload per-request M-RoPE decode deltas into ``mrope_position_deltas_buf`` only on change.

        Steady-state decode with unchanged deltas (including all-zero text-only
        decode across any batch size) performs zero H2D copies and launches zero
        kernels.
        """
        desired: tuple[int, ...] = deltas if any(deltas) else ()
        if self._mrope_deltas_state == desired:
            return
        if not desired:
            self.mrope_position_deltas_buf.zero_()
            self._mrope_deltas_state = ()
            return
        if len(desired) > self.max_bs:
            raise ValueError(
                f"mrope_position_deltas length {len(desired)} exceeds max_bs={self.max_bs}"
            )
        is_cuda = self.mrope_position_deltas_buf.is_cuda
        staged = torch.tensor(desired, dtype=torch.int64, pin_memory=is_cuda)
        self.mrope_position_deltas_buf[: len(desired)].copy_(
            staged, non_blocking=is_cuda
        )
        self._mrope_deltas_state = desired

    def invalidate_mrope_position_deltas(self) -> None:
        """Mark ``mrope_position_deltas_buf`` host shadow unknown after direct writes."""
        self._mrope_deltas_state = None

    def reset_mrope_position_deltas(self) -> None:
        """Restore ``mrope_position_deltas_buf`` to all zeros if not already clean."""
        self.stage_mrope_position_deltas(())

    def mark_tails_dirty(
        self, *, num_tokens: int | None = None, bs: int | None = None
    ) -> None:
        """Record direct buffer writes outside ``stage_input_buffers``.

        Capture, warmup, and reset paths mutate ``positions_buf`` or
        ``seq_lens_buf`` directly; raising the dirty high-water marks ensures
        the next pure-decode step scrubs stale tails.

        Args:
            num_tokens: Optional token count dirtied; defaults to full
                capacity when both arguments are omitted.
            bs: Optional request count dirtied; defaults to full capacity when
                both arguments are omitted.
        """
        self._padded_decode_state = None
        if num_tokens is None and bs is None:
            self._dirty_tokens = self.max_num_tokens
            self._dirty_bs = self.max_bs
            return
        if num_tokens is not None:
            self._dirty_tokens = max(self._dirty_tokens, num_tokens)
        if bs is not None:
            self._dirty_bs = max(self._dirty_bs, bs)

    def fresh_execution_slots(self) -> torch.Tensor:
        """Device execution slots of the last filled forward's fresh rows (empty if none)."""
        return self._fresh_execution_slots

    def set_mm_pad_substitute_ids(
        self, substitute_ids: dict[Modality, int], vocab_size: int
    ) -> None:
        """Install the per-modality draft substitutes applied at fill time.

        Args:
            substitute_ids: in-vocab token id per media modality.
            vocab_size: target input vocabulary size, for validation.
        """
        invalid = {
            modality: token_id
            for modality, token_id in substitute_ids.items()
            if token_id < 0 or token_id >= vocab_size
        }
        if invalid:
            raise ValueError(
                "MM draft substitute token IDs must be inside the target "
                f"vocabulary: {invalid} (vocab_size={vocab_size})"
            )
        self.mm_pad_substitute_ids = dict(substitute_ids)

    @nvtx_range("input_prep_fill", color="cyan")
    def fill_input_buffers(
        self,
        forward_op,
        runtime_states: RuntimeStates,
        total_tokens: int,
        *,
        last_token_rows: torch.Tensor | None = None,
        padded_bs: int | None = None,
        req_pool_padding_slot: int = 0,
        defer_decode_input_gather: bool = False,
        defer_decode_input_prep: bool = False,
        skip_row_slots_upload: bool = False,
        in_graph_mrope: bool = False,
        ngram_inputs: NGramInputs | None = None,
    ):
        decode_ids, _ = self.stage_input_buffers(
            forward_op,
            runtime_states,
            total_tokens,
            last_token_rows=last_token_rows,
            admission=None,
            padded_bs=padded_bs,
            req_pool_padding_slot=req_pool_padding_slot,
            defer_decode_input_gather=defer_decode_input_gather,
            defer_decode_input_prep=defer_decode_input_prep,
            skip_row_slots_upload=skip_row_slots_upload,
            in_graph_mrope=in_graph_mrope,
            ngram_inputs=ngram_inputs,
        )
        return decode_ids

    def stage_input_buffers(
        self,
        forward_op,
        runtime_states: RuntimeStates,
        total_tokens: int,
        *,
        last_token_rows: torch.Tensor | None,
        admission,
        raw_ids: torch.Tensor | None = None,
        padded_bs: int | None = None,
        req_pool_padding_slot: int = 0,
        defer_decode_input_gather: bool = False,
        defer_decode_input_prep: bool = False,
        skip_row_slots_upload: bool = False,
        in_graph_mrope: bool = False,
        ngram_inputs: NGramInputs | None = None,
    ):
        """Stage batch-fixed inputs independent of any pending draft round.

        See ``load_round_inputs`` for inputs that depend on the previous
        draft round.

        Args:
            forward_op: Scheduled batch metadata.
            runtime_states: Persistent per-slot state tables.
            total_tokens: Packed token count for the batch.
            last_token_rows: Optional ``[bs]`` int32 destination receiving
                each request's final packed token index.
            admission: Optional packed-prefill admission descriptor.
            raw_ids: Optional raw token buffer for packed prefill with Engram.
            ngram_inputs: Optional Engram host snapshot staged alongside the
                batch-row block when pure decode is active.

        Returns:
            Tuple of ``(decode_input_ids, rebound_slots)``.
        """
        self._ngram_seed_staged_len = 0
        batch_size = len(forward_op.request_ids)
        num_extends = forward_op.num_extends()
        # Request metadata still casts C++ vectors to lists on each read.
        # Cache repeated reads, especially inside the per-row all() below.
        req_pool_indices = forward_op.request_pool_indices
        self.req_pool_indices_host = tuple(req_pool_indices)
        input_lengths = forward_op.input_lengths

        # CPU-side fast path: when the scheduler always emits a decode_input_ids
        # list (even though every entry is -1, meaning "no override").
        decode_input_ids = forward_op.decode_input_ids
        if not has_decode_override(decode_input_ids):
            decode_input_ids = None
        execution_slots = forward_op.execution_slots
        fresh_execution_slots = list(
            compress(execution_slots, forward_op.execution_slot_fresh)
        )
        packed_extend = num_extends > 0 and stages_packed_prefill_inputs(self.device)
        uniform_pure_decode = (
            last_token_rows is None
            and not runtime_states.has_request_token_history
            and is_uniform_decode(batch_size, num_extends, input_lengths, total_tokens)
        )
        if not packed_extend:
            ngram_seed_values: list[int] | None = None
            if (
                num_extends == 0
                and batch_size > 0
                and ngram_inputs is not None
                and self.ngram_previous_tokens_buf is not None
                and self._ngram_seed_elems > 0
                and len(ngram_inputs.tokens) == batch_size
                and len(ngram_inputs.positions) == batch_size
            ):
                context_len = self.ngram_previous_tokens_buf.shape[1]
                if all(len(row) == context_len + 1 for row in ngram_inputs.tokens):
                    overrides = decode_input_ids
                    reset = [
                        runtime_states.ngram_request_ids[slot] != rid
                        or (overrides is not None and overrides[i] != -1)
                        for i, (rid, slot) in enumerate(
                            zip(forward_op.request_ids, req_pool_indices)
                        )
                    ]
                    ngram_seed_values = []
                    for row in ngram_inputs.tokens:
                        ngram_seed_values.extend(row)
                    ngram_seed_values.extend(ngram_inputs.positions)
                    ngram_seed_values.extend(reset)
                    ngram_seed_values.extend(accumulate(input_lengths))
                    for rid, slot in zip(forward_op.request_ids, req_pool_indices):
                        runtime_states.ngram_request_ids[slot] = rid
            execution_slots_tuple = (
                tuple(execution_slots) if uniform_pure_decode else ()
            )
            can_skip_row_slots = (
                uniform_pure_decode
                and skip_row_slots_upload
                and ngram_seed_values is None
                and self.positions_buf.is_cuda
                and not fresh_execution_slots
                and self.steady_row_slots_match(
                    self.req_pool_indices_host, execution_slots_tuple
                )
            )
            if can_skip_row_slots:
                self._fresh_execution_slots = self._row_slots[0, :0]
                self._ngram_seed_staged_len = 0
            else:
                self._stage_batch_rows(
                    fresh_execution_slots,
                    execution_slots,
                    req_pool_indices,
                    input_lengths,
                    total_tokens,
                    ngram_seed_values=ngram_seed_values,
                )
                self._steady_row_slots_key = (
                    (self.req_pool_indices_host, execution_slots_tuple)
                    if uniform_pure_decode
                    else None
                )
            if last_token_rows is not None:
                torch.cumsum(
                    self.input_lengths_buf[:batch_size],
                    dim=0,
                    dtype=torch.int32,
                    out=last_token_rows,
                )
                last_token_rows.sub_(1)
            if runtime_states.has_request_token_history:
                self.prepare_request_token_history_inputs(
                    batch_size=batch_size,
                    num_extends=num_extends,
                    decode_width=runtime_states.future_input_map.shape[1],
                )

        extend_prefix_lens = forward_op.extend_prefix_lens
        prefill_lengths = forward_op.prefill_lengths
        self.all_extends_mid_chunk = (
            num_extends > 0
            and num_extends == batch_size
            and all(
                extend_prefix_lens[i] + input_lengths[i] < prefill_lengths[i]
                for i in range(num_extends)
            )
        )

        if num_extends > 0:
            # Fresh bulk pinned per step (see _bulk_pinned: persistent staging races overlap scheduling).
            self.extend_prefix_lens_cpu[:num_extends] = torch.as_tensor(
                extend_prefix_lens, dtype=torch.int32
            )
            self.extend_seq_lens_cpu[:num_extends] = torch.as_tensor(
                input_lengths[:num_extends], dtype=torch.int32
            )
            self.extend_replay_lens_cpu[:num_extends] = torch.as_tensor(
                forward_op.extend_replay_lens, dtype=torch.int32
            )
            self.extend_prompt_lens_cpu[:num_extends] = torch.as_tensor(
                prefill_lengths[:num_extends], dtype=torch.int32
            )
            if self.reads_state_checkpoints:
                self.extend_state_checkpoint_lens_cpu[:num_extends] = torch.as_tensor(
                    forward_op.extend_state_checkpoint_lens, dtype=torch.int32
                )
            if not packed_extend:
                ext_prefix_cpu, ext_seq_cpu, ext_prompt_cpu = self._bulk_pinned(
                    (num_extends, torch.int32),
                    (num_extends, torch.int32),
                    (num_extends, torch.int32),
                )
                ext_prefix_cpu.copy_(self.extend_prefix_lens_cpu[:num_extends])
                ext_seq_cpu.copy_(self.extend_seq_lens_cpu[:num_extends])
                ext_prompt_cpu.copy_(self.extend_prompt_lens_cpu[:num_extends])
                self.extend_prefix_lens_buf[:num_extends].copy_(
                    ext_prefix_cpu, non_blocking=True
                )
                self.extend_seq_lens_buf[:num_extends].copy_(
                    ext_seq_cpu, non_blocking=True
                )
                self.extend_prompt_lens_buf[:num_extends].copy_(
                    ext_prompt_cpu, non_blocking=True
                )

        # Get valid cache lengths for requests
        req_pool_indices_device = self.req_pool_indices_buf[:batch_size]
        input_lengths_device = self.input_lengths_buf[:batch_size]

        # Decode-only fast path: one fused Triton kernel writes positions and
        # seq_lens in a single launch and reads valid_cache_lengths[pool_idx]
        # directly, so the indexSelect + compute_position + seq_lens add are
        # all gone.
        if packed_extend:
            rebound_slots = self._stage_packed_prefill(
                input_lengths,
                req_pool_indices,
                execution_slots,
                fresh_execution_slots,
                extend_prefix_lens,
                prefill_lengths[:num_extends],
                last_token_rows,
                runtime_states.valid_cache_lengths,
                total_tokens,
                admission,
                forward_op.input_ids,
                forward_op.shifted_input_ids,
                raw_ids,
            )
            self._fresh_execution_slots = self._row_slots[
                0, : len(fresh_execution_slots)
            ]
            if runtime_states.has_request_token_history:
                self.prepare_request_token_history_inputs(
                    batch_size=batch_size,
                    num_extends=num_extends,
                    decode_width=runtime_states.future_input_map.shape[1],
                )

            valid_cache_lengths = None
        elif num_extends == 0 and batch_size > 0:
            width = total_tokens // batch_size
            if uniform_pure_decode and self.positions_buf.is_cuda:
                eff_padded_bs = max(batch_size, padded_bs or batch_size)
                eff_padded_tokens = eff_padded_bs * width
                if defer_decode_input_prep and (
                    self._dirty_mrope_tokens == 0 or in_graph_mrope
                ):
                    self._padded_decode_state = None
                    self._dirty_tokens = max(self._dirty_tokens, eff_padded_tokens)
                    self._dirty_bs = max(self._dirty_bs, eff_padded_bs)
                    return decode_input_ids, None
                clear_mrope_tokens = min(self._dirty_mrope_tokens, self.max_num_tokens)
                input_ids_clear_start = (
                    eff_padded_tokens if defer_decode_input_gather else total_tokens
                )
                fused_decode_input_prep_padded(
                    req_pool_indices=self.req_pool_indices_buf,
                    valid_cache_lengths=runtime_states.valid_cache_lengths,
                    positions=self.positions_buf,
                    seq_lens=self.seq_lens_buf,
                    state_write_req_pool_indices=self.state_write_req_pool_indices_buf,
                    input_lengths=self.input_lengths_buf,
                    input_ids=self.input_ids_buf,
                    mrope_positions=self.mrope_positions_buf,
                    actual_bs=batch_size,
                    padded_bs=eff_padded_bs,
                    clear_bs=self.max_bs,
                    clear_tokens=self.max_num_tokens,
                    clear_input_lengths=self.max_num_tokens,
                    clear_mrope_tokens=clear_mrope_tokens,
                    input_ids_clear_start=input_ids_clear_start,
                    uniform_input_length=width,
                    req_pool_padding_slot=req_pool_padding_slot,
                    state_write_padding_slot=self.state_write_padding_pool_index,
                )
                self._dirty_mrope_tokens = min(total_tokens, clear_mrope_tokens)
                self._dirty_tokens = eff_padded_tokens
                self._dirty_bs = eff_padded_bs
                self._padded_decode_state = (
                    batch_size,
                    eff_padded_bs,
                    req_pool_padding_slot,
                )
                return decode_input_ids, None

            self._padded_decode_state = None
            fused_decode_input_prep(
                positions_ptr=self.positions_buf[:total_tokens],
                seq_lens_out_ptr=self.seq_lens_buf[:batch_size],
                req_pool_indices=req_pool_indices_device,
                valid_cache_lengths=runtime_states.valid_cache_lengths,
                uniform_input_length=width,
            )
            # Decode path's seq_lens / positions are done.
            valid_cache_lengths = None
        else:
            # Mixed / pure-prefill: keep the per-kernel pipeline. indexSelect
            # for valid_cache_lengths is required because compute_position and
            # the seq_lens add use it.
            valid_cache_lengths = runtime_states.valid_cache_lengths.index_select(
                0, req_pool_indices_device
            )

            # Compute positions. In mixed batches, prefill rows use their extend
            # prefix lengths while decode rows use the current valid cache lengths.
            prefill_prefix_lens = self.extend_prefix_lens_buf[:num_extends]
            if num_extends == batch_size:
                prefix_lens = prefill_prefix_lens
            else:
                prefix_lens = valid_cache_lengths.clone()
                prefix_lens[:num_extends].copy_(prefill_prefix_lens)
            # Write positions directly into the persistent buffer to skip the
            # otherwise-required DtoD copy.
            compute_position_triton(
                extend_prefix_lens=prefix_lens,
                extend_seq_lens=input_lengths_device,
                extend_seq_lens_sum=total_tokens,
                out=self.positions_buf[:total_tokens],
            )

        # Determine input_ids and forward_mode
        if num_extends > 0:
            prefill_token_count = sum(input_lengths[:num_extends])
            if not packed_extend:
                input_ids = forward_op.input_ids
                shifted_ids = forward_op.shifted_input_ids
                input_ids_cpu, shifted_ids_cpu = self._bulk_pinned(
                    (input_ids.size, torch.int32), (shifted_ids.size, torch.int32)
                )
                # Copy the scheduler's read-only int32 views directly into this
                # step's writable pinned storage; no intermediate token copy.
                np.copyto(input_ids_cpu.numpy(), input_ids, casting="no")
                np.copyto(shifted_ids_cpu.numpy(), shifted_ids, casting="no")
                if (
                    self.mm_pad_substitute_ids
                    and is_mm_pad_value(shifted_ids_cpu).any()
                ):
                    # Media positions carry content-hash ids (prefix-cache keying);
                    # the draft embedding needs the modality's in-vocab token.
                    substitute_mm_pad_(shifted_ids_cpu, self.mm_pad_substitute_ids)
                target = self.input_ids_buf if raw_ids is None else raw_ids
                target[:prefill_token_count].copy_(
                    input_ids_cpu,
                    non_blocking=True,
                )
                self.shifted_prefill_ids_buf[:prefill_token_count].copy_(
                    shifted_ids_cpu,
                    non_blocking=True,
                )
            elif (
                self.mm_pad_substitute_ids
                and is_mm_pad_value(forward_op.shifted_input_ids).any()
            ):
                # Media positions carry content-hash ids (prefix-cache keying);
                # the draft embedding needs the modality's in-vocab token.
                substitute_mm_pad_(
                    self.shifted_prefill_ids_buf[:prefill_token_count],
                    self.mm_pad_substitute_ids,
                )

        if valid_cache_lengths is not None:
            torch.add(
                input_lengths_device,
                valid_cache_lengths,
                out=self.seq_lens_buf[:batch_size],
            )

        # Refresh the padding tail of the persistent buffers every iteration.
        # The captured graph replays at a padded batch size and DOES read the
        # padded rows; a previous iter with a *larger* total_tokens / batch_size
        # leaves stale values in the tail (per-request seq lengths, positions,
        # token ids, req-pool slots). Reusing those for padded tokens forces
        # attention to scan oversize ranges and -- for a stale out-of-range
        # token id -- trips the embedding gather's device-side assert that
        # tears the server down. The __init__ safe defaults (input_ids=1,
        # req_pool=0, positions=0) are not enough on their own once a larger
        # iter has overwritten the tail, so scrub it back here (cheap
        # tail-only fills; the active prefix was written above). The
        # execution-slot tail needs none: _stage_batch_rows uploads it.
        if packed_extend:
            self._padded_decode_state = None
            self._steady_row_slots_key = None
            self._dirty_mrope_tokens = min(total_tokens, self._dirty_mrope_tokens)
            self._dirty_tokens = total_tokens
            self._dirty_bs = batch_size
            return decode_input_ids, rebound_slots
        self._padded_decode_state = None
        # On pure decode, _stage_batch_rows already wrote the padded tails of
        # row_slots, state_write_req_pool_indices_buf, and input_lengths_buf.
        # When neither total_tokens nor batch_size shrank below the previous
        # live high-water mark (and no M-RoPE tail needs scrubbing), every
        # remaining tail entry already holds its safe padding default, so skip
        # the pad-tape launch.
        if (
            num_extends == 0
            and batch_size > 0
            and total_tokens >= self._dirty_tokens
            and batch_size >= self._dirty_bs
            and self._dirty_mrope_tokens <= total_tokens
        ):
            self._dirty_tokens = total_tokens
            self._dirty_bs = batch_size
            return decode_input_ids, None
        if self._pad_tape is not None:
            self._pad_tape.run_uploaded(self._pad_tape_regs)
        else:
            if total_tokens < self.max_num_tokens:
                self.input_ids_buf[total_tokens:].fill_(1)
                self.positions_buf[total_tokens:].fill_(0)
                self.mrope_positions_buf[:, total_tokens:].zero_()
            if batch_size < self.max_bs:
                self.req_pool_indices_buf[batch_size:].fill_(0)
                self.state_write_req_pool_indices_buf[batch_size:].fill_(
                    self.state_write_padding_pool_index
                )
                self.seq_lens_buf[batch_size:].fill_(1)
            self.input_lengths_buf[batch_size:].zero_()
        self._dirty_mrope_tokens = min(total_tokens, self._dirty_mrope_tokens)
        self._dirty_tokens = total_tokens
        self._dirty_bs = batch_size
        return decode_input_ids, None

    def _stage_packed_prefill(
        self,
        input_lengths,
        request_slots,
        execution_slots,
        fresh_execution_slots,
        extend_prefix_lens,
        prompt_lengths,
        last_token_rows: torch.Tensor,
        valid_cache_lengths: torch.Tensor,
        total_tokens: int,
        admission: PrefillAdmission,
        input_ids,
        shifted_input_ids,
        raw_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Stage an extend or mixed batch into this buffer with one packed
        upload and launch. Returns the device slots whose admission changed,
        or None."""
        return prefill_input_rows(
            input_lengths,
            request_slots,
            execution_slots,
            fresh_execution_slots,
            extend_prefix_lens,
            prompt_lengths,
            self._row_slots,
            self.input_lengths_buf,
            valid_cache_lengths,
            self.extend_prefix_lens_buf,
            self.extend_seq_lens_buf,
            self.extend_prompt_lens_buf,
            last_token_rows,
            self.positions_buf,
            self.seq_lens_buf,
            self.input_ids_buf,
            self.mrope_positions_buf,
            self.state_write_req_pool_indices_buf,
            total_tokens,
            self.state_write_padding_pool_index,
            self.execution_slot_padding,
            admission=admission,
            token_ids=PrefillTokenIds(
                input_ids,
                shifted_input_ids,
                self.input_ids_buf if raw_ids is None else raw_ids,
                self.shifted_prefill_ids_buf,
            ),
        )

    def warmup_packed_prefill(self, runtime_states: RuntimeStates) -> None:
        """Compile the packed extend staging before serving.

        Stages one prompt token for the padding slot, with the arguments a
        served extend passes, then restores the padding row slots. The slot's
        reset leaves its state at the values it starts with. With Engram,
        prepares an empty batch's n-gram inputs the way a packed prefill does.
        """
        device = torch.device(self.device)
        raw_ids = None
        if self.ngram_previous_tokens_buf is not None:
            raw_ids = torch.empty_like(self.input_ids_buf[:1])
        self._stage_packed_prefill(
            [1],
            [self.state_write_padding_pool_index],
            [self.execution_slot_padding],
            [],
            [0],
            [1],
            torch.empty(1, dtype=torch.int32, device=device),
            runtime_states.valid_cache_lengths,
            1,
            runtime_states.prefill_admission([], [], []),
            [1],
            [1],
            raw_ids,
        )
        self.reset_row_slots()
        if raw_ids is not None:
            # A packed Engram prefill's hash also writes the bounded model ids;
            # its registered variants cover every tile size a prefill picks.
            empty = self.ngram_seed_buf[:0]
            prepare_ngram_inputs(
                empty.view(0, self.ngram_previous_tokens_buf.shape[1] + 1),
                empty,
                empty,
                self.req_pool_indices_buf[:0],
                runtime_states.valid_cache_lengths,
                empty,
                runtime_states.ngram_accepted_tokens,
                runtime_states.ngram_needs_seed,
                raw_ids,
                self.ngram_previous_tokens_buf[:1],
                self.ngram_token_mask_buf[:1],
                self.ngram_prefix_buf[:0],
                self.ngram_hash_ids_buf[:1],
                0,
                runtime_states.input_vocab_size,
                0,
                self.ngram_hash_params,
                bounded_ids=self.input_ids_buf[:0],
            )

    def warmup_kernels(
        self,
        valid_cache_lengths: torch.Tensor,
        *,
        future_input_map: torch.Tensor | None = None,
    ) -> None:
        """Compile input-preparation kernels before serving.

        Launches scratch-only calls for decode prep and both ``has_prefix``
        specializations of position computation, warms the fused Engram decode
        gather/clamp kernel when active, then runs the padding tape from row 0
        when present so dummy-extend inputs are cleared.

        Args:
            valid_cache_lengths: Pool-indexed valid cache lengths tensor on
                this buffer's device.
            future_input_map: Optional pool-indexed decode input table used to
                warm the fused Engram decode gather/clamp variant.
        """
        device = torch.device(self.device)
        if device.type == "cpu":
            return
        positions_scratch = torch.zeros((1,), dtype=torch.int64, device=device)
        seq_lens_scratch = torch.zeros((1,), dtype=torch.int32, device=device)
        req_pool_scratch = torch.zeros((1,), dtype=torch.int64, device=device)
        extend_seq_lens = torch.ones((1,), dtype=torch.int32, device=device)
        # Bypass the tokenspeed-kernel registry: fill_input_buffers and
        # load_round_inputs invoke these runtime-local Triton helpers directly
        # (no registry op wraps them), so warmup compiles decode prep, decode
        # input gather, and both has_prefix position specializations here.
        fused_decode_input_prep(
            positions_scratch,
            seq_lens_scratch,
            req_pool_scratch,
            valid_cache_lengths,
            1,
        )
        if device.type == "cuda":
            state_write_scratch = torch.zeros((1,), dtype=torch.int64, device=device)
            input_lengths_scratch = torch.ones((1,), dtype=torch.int32, device=device)
            input_ids_scratch = torch.ones((1,), dtype=torch.int32, device=device)
            mrope_scratch = torch.zeros((3, 1), dtype=torch.int64, device=device)
            mrope_deltas_scratch = torch.zeros((1,), dtype=torch.int64, device=device)
            actual_bs_scratch = torch.ones((1,), dtype=torch.int32, device=device)
            fused_decode_input_prep_padded(
                req_pool_indices=req_pool_scratch,
                valid_cache_lengths=valid_cache_lengths,
                positions=positions_scratch,
                seq_lens=seq_lens_scratch,
                state_write_req_pool_indices=state_write_scratch,
                input_lengths=input_lengths_scratch,
                input_ids=input_ids_scratch,
                mrope_positions=mrope_scratch,
                actual_bs=1,
                padded_bs=1,
                clear_bs=1,
                clear_tokens=1,
                clear_input_lengths=1,
                clear_mrope_tokens=0,
                input_ids_clear_start=1,
                uniform_input_length=1,
                req_pool_padding_slot=0,
                state_write_padding_slot=self.state_write_padding_pool_index,
            )
            fused_decode_input_prep_padded(
                req_pool_indices=req_pool_scratch,
                valid_cache_lengths=valid_cache_lengths,
                positions=positions_scratch,
                seq_lens=seq_lens_scratch,
                state_write_req_pool_indices=state_write_scratch,
                input_lengths=input_lengths_scratch,
                input_ids=input_ids_scratch,
                mrope_positions=mrope_scratch,
                actual_bs=0,
                actual_bs_dev=actual_bs_scratch,
                padded_bs=1,
                clear_bs=1,
                clear_tokens=1,
                clear_input_lengths=1,
                clear_mrope_tokens=0,
                input_ids_clear_start=1,
                uniform_input_length=1,
                req_pool_padding_slot=0,
                state_write_padding_slot=self.state_write_padding_pool_index,
            )
            fused_decode_input_prep_padded(
                req_pool_indices=req_pool_scratch,
                valid_cache_lengths=valid_cache_lengths,
                positions=positions_scratch,
                seq_lens=seq_lens_scratch,
                state_write_req_pool_indices=state_write_scratch,
                input_lengths=input_lengths_scratch,
                input_ids=input_ids_scratch,
                mrope_positions=mrope_scratch,
                mrope_position_deltas=mrope_deltas_scratch,
                actual_bs=0,
                actual_bs_dev=actual_bs_scratch,
                padded_bs=1,
                clear_bs=1,
                clear_tokens=1,
                clear_input_lengths=1,
                clear_mrope_tokens=0,
                input_ids_clear_start=1,
                uniform_input_length=1,
                req_pool_padding_slot=0,
                state_write_padding_slot=self.state_write_padding_pool_index,
            )
        gather_decode_input_ids(
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            req_pool_scratch,
            torch.zeros((1,), dtype=torch.int32, device=device),
            input_vocab_size=2,
            vocab_size=2,
            padding_index=self.state_write_padding_pool_index,
        )
        compute_position_triton(
            torch.zeros((0,), dtype=torch.int32, device=device),
            extend_seq_lens,
            1,
            out=positions_scratch,
        )
        compute_position_triton(
            torch.zeros((1,), dtype=torch.int32, device=device),
            extend_seq_lens,
            1,
            out=positions_scratch,
        )
        if (
            self.ngram_previous_tokens_buf is not None
            and future_input_map is not None
            and future_input_map.ndim == 2
            and future_input_map.shape[1] >= 1
        ):
            empty = self.ngram_seed_buf[:0]
            prepare_ngram_inputs(
                empty.view(0, self.ngram_previous_tokens_buf.shape[1] + 1),
                empty,
                empty,
                self.req_pool_indices_buf[:0],
                valid_cache_lengths,
                empty,
                self.ngram_previous_tokens_buf[:0],
                self.ngram_token_mask_buf[:0],
                self.input_ids_buf,
                self.ngram_previous_tokens_buf[:1],
                self.ngram_token_mask_buf[:1],
                self.ngram_prefix_buf[:0],
                self.ngram_hash_ids_buf[:1],
                0,
                self._ngram_vocab_size,
                1,
                self.ngram_hash_params,
                bounded_ids=self.input_ids_buf[:0],
                future_inputs=future_input_map,
            )
        if self._pad_tape is not None:
            # Scrubbing from row 0 also clears the dummy extends' inputs.
            self._pad_tape.run({Reg.TOKENS: 0, Reg.BS: 0})
            self._dirty_mrope_tokens = 0
            self._padded_decode_state = None
            self._steady_row_slots_key = None
            self._dirty_tokens = 0
            self._dirty_bs = 0

    def _prepare_decode_handoff(
        self,
        runtime_states: RuntimeStates,
        slots: torch.Tensor,
        decode_input_ids: list[int] | None,
        num_extends: int,
    ) -> torch.Tensor | None:
        """Apply explicit anchors and check recorded proposals before clamping IDs."""
        count = slots.numel()
        chain = runtime_states.draft_sample_ids is not None
        rows = None
        ids = None
        if decode_input_ids is not None:
            if len(decode_input_ids) != count:
                raise RuntimeError(
                    f"decode_input_ids length mismatch: got {len(decode_input_ids)}, expected {count}"
                )
            # The host knows which rows came from PD or restore. Pack their
            # indices with the anchors to keep one H2D and avoid GPU nonzero.
            if (
                chain
                and not runtime_states.context_only_prefill
                and not runtime_states.validate_local_drafts
                and -1 in decode_input_ids
            ):
                explicit = [
                    (i, token)
                    for i, token in enumerate(decode_input_ids)
                    if token != -1
                ]
                if not explicit:
                    return None
                packed = torch.tensor(
                    explicit, dtype=torch.int32, device="cpu", pin_memory=True
                )
                rows, ids = packed.to(slots.device, non_blocking=True).unbind(1)
                slots = slots.index_select(0, rows)
            else:
                ids = torch.tensor(
                    decode_input_ids, dtype=torch.int32, device="cpu", pin_memory=True
                ).to(slots.device, non_blocking=True)

        ready = runtime_states.spec_candidates_ready.index_select(0, slots)
        window = runtime_states.future_input_map
        force_single = None
        invalid = None
        if chain:
            # Compare the original anchor before an explicit input replaces it.
            proposals = window.index_select(0, slots)
            invalid = ~ready | runtime_states.invalid_draft_rows(
                slots, proposals[:, 1:]
            )
            if ids is not None:
                invalid |= (ids != -1) & (ids != proposals[:, 0])
            if runtime_states.context_only_prefill:
                # A fused context-only prefill can bootstrap without an explicit ID.
                force_single = ~ready & runtime_states.context_bootstrap_rows(slots)
                invalid &= ~force_single
            invalid &= ~runtime_states.stopped.index_select(0, slots)
            runtime_states.consume_draft_samples(slots)
            if rows is not None:
                failures = invalid.new_zeros(count)
                failures[rows] = invalid
                invalid = failures
        else:
            assert ids is not None
            force_single = (ids != -1) & ~ready

        if force_single is not None:
            self.force_single_token_verify_buf[num_extends : num_extends + count].copy_(
                force_single
            )
        if ids is not None:
            ids = torch.where(ids != -1, ids, window[slots, 0])
            if force_single is not None:
                # A bootstrap without candidates still feeds a full target window.
                # Fill the tail with valid IDs and consume only one target token.
                if window.shape[1] > 1:
                    window[slots, 1:] = torch.where(
                        force_single[:, None], ids[:, None], window[slots, 1:]
                    )
                if runtime_states.future_parent_map is not None:
                    parents = runtime_states.future_parent_map
                    parents[slots] = torch.where(
                        force_single[:, None],
                        runtime_states.chain_parents,
                        parents[slots],
                    )
                if runtime_states.future_draft_q is not None:
                    lanes = runtime_states.future_draft_q.slot
                    lanes[slots] = torch.where(force_single[:, None], -1, lanes[slots])
            window[slots, 0] = ids
            runtime_states.spec_candidates_ready.index_fill_(0, slots, False)
        return invalid

    @nvtx_range("input_prep_load", color="cyan")
    def load_round_inputs(
        self,
        forward_op,
        runtime_states: RuntimeStates,
        total_tokens: int,
        decode_input_ids: list[int] | None,
        *,
        ngram_inputs: NGramInputs | None,
        raw_ids: torch.Tensor | None = None,
        defer_decode_input_gather: bool = False,
    ) -> torch.Tensor | None:
        """The inputs the previous draft round writes (decode ids, n-gram
        inputs), after ``fill_input_buffers`` and once that round completes.

        Contract: every decode row loads the full native draft width
        ``W = runtime_states.future_input_map.shape[1]`` (so on pure decode
        ``total_tokens == batch_size * W``, and on mixed batches
        ``total_tokens == prefill_tokens + (batch_size - num_extends) * W``).
        Any adaptive-verify prefix narrowing compacts the full-width input
        buffer later inside the target forward (see
        ``docs/design/adaptive-verify.md``).
        """
        batch_size = len(forward_op.request_ids)
        num_extends = forward_op.num_extends()
        req_pool_indices_device = self.req_pool_indices_buf[:batch_size]

        target = self.input_ids_buf if raw_ids is None else raw_ids
        # A graph reads the whole padded bucket. Clear a preceding handoff's
        # masks once, even if the next batch is smaller or entirely local.
        if self._verify_masks_dirty:
            self.force_single_token_verify_buf.zero_()
            self.invalid_drafts_buf.zero_()
            self._verify_masks_dirty = False
        invalid = None
        if num_extends < batch_size and (
            decode_input_ids is not None
            or runtime_states.context_only_prefill
            or runtime_states.validate_local_drafts
        ):
            self._verify_masks_dirty = runtime_states.future_input_map.shape[1] > 1
            invalid = self._prepare_decode_handoff(
                runtime_states,
                req_pool_indices_device[num_extends:],
                decode_input_ids,
                num_extends,
            )

        width = runtime_states.future_input_map.shape[1]
        fused_ngram_decode = (
            num_extends == 0
            and batch_size > 0
            and raw_ids is None
            and self.ngram_previous_tokens_buf is not None
            and ngram_inputs is not None
            and runtime_states.vocab_size == runtime_states.input_vocab_size
            and runtime_states.future_input_map.is_contiguous()
            and total_tokens == batch_size * width
            and all(n == width for n in forward_op.input_lengths)
        )
        if fused_ngram_decode:
            # Pure decode with Engram: read raw IDs directly from
            # future_input_map and write clamped model IDs into input_ids_buf
            # inside _prepare_ngram_hash, eliminating the separate index_select
            # and clamp_ launches.
            self.fill_ngram_inputs(
                ngram_inputs,
                total_tokens,
                runtime_states,
                forward_op,
                raw_ids=None,
                future_inputs=runtime_states.future_input_map,
                bounded_ids=self.input_ids_buf[:total_tokens],
            )
            return invalid

        if (
            num_extends == 0
            and batch_size > 0
            and raw_ids is None
            and ngram_inputs is None
            and self.ngram_previous_tokens_buf is None
            and self.input_ids_buf.is_cuda
        ):
            if defer_decode_input_gather:
                # The decode prologue in _forward_step gathers and clamps
                # future_input_map into input_ids_buf inside the graph/eager step.
                return invalid
            gather_decode_input_ids(
                runtime_states.future_input_map,
                req_pool_indices_device,
                self.input_ids_buf[:total_tokens],
                input_vocab_size=runtime_states.input_vocab_size,
                vocab_size=runtime_states.vocab_size,
            )
            return invalid

        if num_extends > 0:
            prefill_token_count = sum(forward_op.input_lengths[:num_extends])
            if num_extends < batch_size:
                decode_req_pool_indices = req_pool_indices_device[
                    num_extends:batch_size
                ]
                decode_ids = runtime_states.future_input_map[
                    decode_req_pool_indices
                ].flatten()
                target[prefill_token_count:total_tokens].copy_(
                    decode_ids,
                    non_blocking=True,
                )
                self.shifted_prefill_ids_buf[prefill_token_count:total_tokens].copy_(
                    decode_ids,
                    non_blocking=True,
                )
        else:
            # With n-gram inputs, the raw ids go to their scratch and the
            # n-gram launch writes the bounded ids (no separate clamp).
            bound_in_ngram = (
                raw_ids is None
                and self.ngram_raw_ids_buf is not None
                and runtime_states.vocab_size >= runtime_states.input_vocab_size
            )
            if bound_in_ngram:
                raw_ids = self.ngram_raw_ids_buf[:total_tokens]
            torch.index_select(
                runtime_states.future_input_map,
                0,
                req_pool_indices_device,
                out=(self.input_ids_buf if raw_ids is None else raw_ids)[
                    :total_tokens
                ].view(-1, width),
            )

        if (
            num_extends < batch_size
            and width > 1
            and runtime_states.vocab_size < runtime_states.input_vocab_size
        ):
            # Only draft columns index output probabilities. Column 0 may be
            # an explicit input-only token, as may any token in the prompt.
            prefill_tokens = total_tokens - (batch_size - num_extends) * width
            candidates = target[prefill_tokens:total_tokens].view(-1, width)[:, 1:]
            candidates.clamp_(0, runtime_states.vocab_size - 1)

        # Defensive clamp of the target-model IDs into the valid vocab range.
        # Decode IDs come from future_input_map, written by the previous
        # sampler/drafter; a stale/corrupt value must not reach the captured
        # graph's embedding gather. The shift-1 draft buffer is not clamped:
        # its prefill segment legitimately carries a -1 placeholder in each
        # final chunk's last row (patched by the drafter with the round's
        # sampled token), and every id the drafters consume is sampled or
        # substituted in-vocab by construction.
        vocab_size = runtime_states.input_vocab_size
        self.fill_ngram_inputs(
            ngram_inputs, total_tokens, runtime_states, forward_op, raw_ids=raw_ids
        )
        if raw_ids is None:
            self.input_ids_buf[:total_tokens].clamp_(0, vocab_size - 1)
        return invalid

    def isolate_invalid_drafts(self, invalid: torch.Tensor, num_extends: int) -> None:
        """Keep one device step for scheduler progress. Host discards failed rows."""
        rows = slice(num_extends, num_extends + invalid.numel())
        self.invalid_drafts_buf[rows].copy_(invalid)
        self.force_single_token_verify_buf[rows] |= invalid

    def verify_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """Read the reserved slot for failed rows without changing request ownership."""
        return torch.where(
            self.invalid_drafts_buf[: slots.numel()], self.reserved_slot, slots
        )

    def fill_dummy_decode_buffers(self, batch_size: int, total_tokens: int):
        """Prepare padded decode graph inputs for a rank with no real tokens."""
        if self.ngram_previous_tokens_buf is not None:
            assert self.ngram_token_mask_buf is not None
            assert (
                self.ngram_hash_ids_buf is not None
                and self.ngram_padding_hash is not None
            )
            assert self.ngram_seed_buf is not None
            assert self.ngram_prefix_buf is not None
            assert self.ngram_hash_params is not None
            # Empty requests prepare dummy and idle padding without reading
            # accepted history; the executor controls the warmup scope.
            empty = self.ngram_seed_buf[:0]
            context_len = self.ngram_previous_tokens_buf.shape[1]
            prepare_ngram_inputs(
                snapshots=empty.view(0, context_len + 1),
                positions=empty,
                reset=empty,
                slots=empty,
                cache_lengths=self.seq_lens_buf[:0],
                request_ends=empty,
                tail=self.ngram_previous_tokens_buf[:0],
                needs_seed=self.ngram_token_mask_buf[:0],
                ids=self.input_ids_buf,
                previous=self.ngram_previous_tokens_buf[:total_tokens],
                token_mask=self.ngram_token_mask_buf[:total_tokens],
                prefix=self.ngram_prefix_buf[:0],
                hashes=self.ngram_hash_ids_buf[:total_tokens],
                total=0,
                vocab_size=self._ngram_vocab_size,
                uniform_length=0,
                hash_params=self.ngram_hash_params,
            )
        if total_tokens > 0:
            self.input_ids_buf[:total_tokens].fill_(1)
            self.positions_buf[:total_tokens].fill_(0)
            self.mrope_positions_buf[:, :total_tokens].zero_()
        self.mrope_position_deltas_buf.zero_()
        self._mrope_deltas_state = ()
        self.reset_row_slots()
        if batch_size > 0:
            self.force_single_token_verify_buf[:batch_size].zero_()
            self.invalid_drafts_buf[:batch_size].zero_()
            self.input_lengths_buf[:batch_size].zero_()
            self.state_write_req_pool_indices_buf[:batch_size].fill_(
                self.state_write_padding_pool_index
            )
            # seq_lens must be >= spec_num_tokens so the drafter's prewrite
            # correction never goes negative.
            num_tokens_per_req = total_tokens // batch_size if batch_size > 0 else 1
            self.seq_lens_buf[:batch_size].fill_(max(num_tokens_per_req, 1))
        self._padded_decode_state = None
        self._dirty_tokens = max(self._dirty_tokens, total_tokens)
        self._dirty_bs = max(self._dirty_bs, batch_size)
