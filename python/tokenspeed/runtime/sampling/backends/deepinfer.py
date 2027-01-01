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

"""DeepInfer target draws, dense DFlash proposals and chain verification."""

from __future__ import annotations

import math

import msgspec
import numpy as np
import torch
from tokenspeed_kernel.ops.sampling.deepinfer import (
    deepinfer_commit_counts,
    deepinfer_finalize_verify,
    deepinfer_gather_draft_probs,
    deepinfer_gather_pool_params,
    deepinfer_prepare_draft_logits,
    deepinfer_prepare_target_scores,
    deepinfer_prepare_verify_meta,
    deepinfer_publish_draft_probs,
    deepinfer_sanitize_draft_probs_inplace,
    plan_deepinfer,
)
from tokenspeed_kernel.ops.sampling.packed_verify import DRAFT_POS_HASH_MUL

from tokenspeed.runtime.layers.logits_processor_output import (
    DeferredLogitsOutput,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackendConfig,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.backends.full_base import FullSamplingBackendBase
from tokenspeed.runtime.sampling.packed_verify import packed_row_coordinates
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.utils import gather_token_logprobs

_MTP_SEED_OFFSET = 1000000007


def _min_p_max_gap(sp: SamplingParams) -> float:
    """Largest FP32 logit gap whose probability ratio meets Min-P."""
    # Use the same FP32 inputs as the request pool. Rounding the bound
    # upwards can admit a token just below the requested probability ratio.
    p = float(np.float32(sp.min_p))
    if p == 0:
        return math.inf
    bound = -float(np.float32(sp.temperature)) * math.log(p)
    gap = np.float32(min(bound, float(np.finfo(np.float32).max)))
    if float(gap) > bound:
        gap = np.nextafter(gap, np.float32(0))
    return float(gap)


class DeepInferSamplingBackend(FullSamplingBackendBase):
    """One position-keyed sampler over complete vocabulary rows."""

    _USES_HOST_COINS = False
    _SUPPORTS_DP_VERIFY = False
    supports_packed_verify = True
    supports_packed_verify_filters = True
    validates_local_drafts = True
    dspark_adaptive_min_gain = 0.0
    dspark_uses_latest_confidence = True
    dspark_requires_fp32_base_logits = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    top_k_exclusive_max = None
    # The proposal draw floors q * 2**31 to integer mass.
    min_draft_mass = 2**-31

    def __init__(self, config: SamplingBackendConfig) -> None:
        eos = config.eos_token_id
        if not 0 <= eos < config.vocab_size:
            raise ValueError("DeepInfer requires EOS in the target vocabulary")
        self.eos_token_id = eos
        self.plan = plan_deepinfer(
            torch.device(config.device),
            config.vocab_size,
            config.max_draft_tokens_per_req,
            max_rows=config.max_bs * config.max_draft_tokens_per_req,
        )
        super().__init__(config)
        self._min_p_gap_pool = torch.full_like(self._min_p_pool, math.inf)
        self._pending_remote_anchor = (
            torch.zeros_like(self._top_k_pool)
            if config.disaggregation_mode == "decode"
            else None
        )
        self._prefill_warmed_dtypes: set[torch.dtype] = set()

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:
        if not math.isfinite(sp.temperature):
            raise ValueError("DeepInfer requires a finite temperature")
        # The wire accepts finite f64 temperatures, but the request pool
        # and Min-P must see the same representable FP32 temperature.
        if sp.temperature > torch.finfo(torch.float32).max:
            sp = msgspec.structs.replace(sp, temperature=torch.finfo(torch.float32).max)
        if sp.seed is not None and (1 << 63) <= sp.seed < (1 << 64):
            # The host pool is signed. Preserve the Philox uint64 bit pattern.
            sp = msgspec.structs.replace(sp, seed=sp.seed - (1 << 64))
        if sp.top_k > torch.iinfo(torch.int32).max:
            sp = msgspec.structs.replace(sp, top_k=self.config.vocab_size)
        super()._reset_slot(pool_idx, sp)
        self._min_p_gap_pool[pool_idx].fill_(_min_p_max_gap(sp))
        if self._pending_remote_anchor is not None:
            self._pending_remote_anchor[pool_idx].fill_(1)

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        rows = [
            pool[slot]
            for pool in (
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                self._counts,
                self._logit_bias,
                self._min_p_pool,
                self._min_p_gap_pool,
                self._freq_pen_pool,
                self._pres_pen_pool,
                self._rep_pen_pool,
                self._has_logit_bias_pool,
            )
        ]
        if self._pending_remote_anchor is not None:
            rows.append(self._pending_remote_anchor[slot])
        return rows

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        return SpeculativeSamplingPools(
            self._temperature_pool, self._top_k_pool, self._top_p_pool, self._seed_pool
        )

    def create_dflash_verify(self, drafter):
        if drafter.device.type == "npu":
            return drafter._create_ascend_adaptive_verify()
        return super().create_dflash_verify(drafter)

    def packed_verify_kinds(self) -> frozenset[str]:
        return frozenset(("dense",))

    @staticmethod
    def validate_remote_draft(ids: list[int], rows: np.ndarray) -> bool:
        """Check the wire payload once, before it reaches device verification."""
        # Summing before flooring upper-bounds the quantized mass. Both
        # prefix totals must fit uint32 and their product must fit int64.
        if rows.ndim != 2 or len(ids) != len(rows) + 1 or rows.shape[1] == 0:
            return False
        if not all(0 <= token < rows.shape[1] for token in ids):
            return False
        if len(rows) == 0:
            return True
        return bool(
            rows.min() >= 0
            and rows.max() <= 1
            and (
                rows[np.arange(len(rows)), ids[1:]]
                >= DeepInferSamplingBackend.min_draft_mass
            ).all()
            and (rows.sum(axis=1, dtype=np.float64) <= 3_000_000_000 / 2**31).all()
        )

    def create_draft_sampler(
        self, *, runtime_states, input_buffers, spec_num_tokens, vocab_map
    ):
        return _DeepInferProposals(
            self, runtime_states, input_buffers, spec_num_tokens, vocab_map
        )

    def gather_draft_params(
        self, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather per-request draft sampling scalars in one launch."""
        return deepinfer_gather_pool_params(
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._seed_pool,
            self._min_p_gap_pool,
            slots,
            seed_offset=_MTP_SEED_OFFSET,
        )

    def _prepare_target_scores(
        self,
        logits: torch.Tensor,
        row_slots: torch.Tensor,
        *,
        candidates: torch.Tensor | None,
        owners: torch.Tensor | None,
        local_cols: torch.Tensor | None,
        width: int,
    ) -> torch.Tensor:
        """Cast logits to FP32, apply active penalties/bias, and sanitize."""
        return deepinfer_prepare_target_scores(
            logits,
            row_slots,
            self._counts,
            self._logit_bias,
            self._rep_pen_pool,
            self._freq_pen_pool,
            self._pres_pen_pool,
            self._has_logit_bias_pool,
            candidates=candidates,
            owners=owners,
            local_cols=local_cols,
            width=width,
            sanitize=True,
        )

    def _draw(self, logits, slots, positions, *, draft, draft_probs, draft_ids, verify):
        temperatures, top_k, top_p, seeds, max_gaps = deepinfer_gather_pool_params(
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._seed_pool,
            self._min_p_gap_pool,
            slots,
            seed_offset=_MTP_SEED_OFFSET if draft else 0,
        )
        row_flags = None
        if draft:
            # Keep a bad draft out of the integer draw. The host rejects its
            # zero recorded mass before the next target forward.
            logits, row_flags = deepinfer_prepare_draft_logits(
                logits,
                bias=None,
                out_logits=None,
                row_flags=None,
                base_positions=None,
                step_positions=None,
                pos_delta=0,
            )
        else:
            logits = logits.contiguous()
        ids, probs, accepted = self.plan.kernel(
            logits,
            temperatures,
            top_p,
            top_k,
            seeds,
            positions,
            max_gaps=max_gaps,
            draft_probs=draft_probs,
            draft_ids=draft_ids,
            verify=verify,
            eos_token_id=self.eos_token_id,
        )
        if draft:
            # The log-domain round trip can yield 1 + one ULP on a singleton.
            # The draw saturates at INT32_MAX, so clipping preserves its exact
            # weight and prevents the host from rejecting a valid P/D payload.
            assert row_flags is not None
            deepinfer_sanitize_draft_probs_inplace(probs, row_flags)
        return ids, probs, accepted

    def sample_draft(
        self, logits: torch.Tensor, slots: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw one proposal per row and return its ID and full FP32 law."""
        ids, probs, _ = self._draw(
            logits,
            slots,
            positions,
            draft=True,
            draft_probs=None,
            draft_ids=None,
            verify=None,
        )
        return ids, probs

    def sample(self, logits_output, sampling_info):
        return self._target(logits_output, sampling_info, None, None)

    def warmup_prefill_sampling(self, logits: torch.Tensor | None) -> None:
        """Compile prefill helper kernels on a 1-row scratch call for padding slot 0."""
        if (
            logits is None
            or logits.ndim != 2
            or logits.shape[0] == 0
            or logits.shape[1] != self.config.vocab_size
            or logits.dtype in self._prefill_warmed_dtypes
        ):
            return
        row_logits = logits[:1]
        device = row_logits.device
        slot0 = torch.zeros((1,), dtype=torch.int64, device=device)
        zero_frontier = torch.zeros((1,), dtype=torch.int32, device=device)
        one_extend = torch.ones((1,), dtype=torch.int32, device=device)
        for extend_lengths in (one_extend, None):
            (
                row_slots,
                temperatures,
                top_k,
                top_p,
                seeds,
                max_gaps,
                positions,
                _,
                _,
            ) = deepinfer_prepare_verify_meta(
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                self._min_p_gap_pool,
                slot0,
                zero_frontier,
                extend_lengths=extend_lengths,
                candidates=None,
                table=None,
                owners=None,
                local_cols=None,
                live=None,
                widths=None,
                rows=1,
                width=1,
                vocab_size=self.config.vocab_size,
            )
        scores = self._prepare_target_scores(
            row_logits,
            row_slots,
            candidates=None,
            owners=None,
            local_cols=None,
            width=1,
        )
        if row_logits.dtype != torch.float32:
            # Grammar masking casts target logits to FP32 before score prep.
            self._prepare_target_scores(
                row_logits.float(),
                row_slots,
                candidates=None,
                owners=None,
                local_cols=None,
                width=1,
            )
        ids, _, _ = self.plan.kernel(
            scores,
            temperatures,
            top_p,
            top_k,
            seeds,
            positions,
            max_gaps=max_gaps,
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=self.eos_token_id,
        )
        tokens_out = torch.empty((1,), dtype=torch.int32, device=device)
        lengths_out = torch.empty((1,), dtype=torch.int32, device=device)
        deepinfer_finalize_verify(
            ids,
            accepted=None,
            verify=None,
            query_start_loc=None,
            tokens_out=tokens_out,
            lengths_out=lengths_out,
            bs=1,
            width=1,
        )
        # Slot 0 is excluded from count updates, so no request state changes.
        deepinfer_commit_counts(
            self._counts,
            slot0,
            tokens_out,
            lengths_out,
            self._sample_count_weights,
            accept_index_out=None,
            batch_row_offset=0,
            width=1,
            mask_unemitted_tokens=False,
        )
        self._prefill_warmed_dtypes.add(row_logits.dtype)

    def verify(
        self, logits_output, sampling_info, candidates, *, tree, query_start_loc=None
    ):
        if tree is not None or sampling_info.draft_q is not None:
            raise ValueError("DeepInfer requires a dense chain")
        return self._target(logits_output, sampling_info, candidates, query_start_loc)

    def _target(
        self,
        output: LogitsProcessorOutput,
        info: SamplingBatchInfo,
        candidates: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if any(
            x is not None
            for x in (info.temperatures, info.top_ks, info.top_ps, info.min_ps)
        ):
            raise ValueError(
                "DeepInfer reads sampling parameters from the request pool"
            )
        slots = info.req_pool_indices.long()
        bs = slots.numel()
        if candidates is not None and (
            candidates.ndim != 2 or candidates.shape[0] != bs or not candidates.shape[1]
        ):
            raise ValueError("Expected one nonempty candidate window per request")
        width = 1 if candidates is None else candidates.shape[1]
        table = self._validate_draft_probs(info.draft_probs, width)
        if (
            isinstance(output, DeferredLogitsOutput)
            and output.next_token_logits is None
        ):
            output.materialize()
        logits = output.next_token_logits
        if (
            logits is None
            or logits.ndim != 2
            or logits.shape[1] != self.config.vocab_size
            or (query_start_loc is None and logits.shape[0] != bs * width)
        ):
            raise ValueError(
                "DeepInfer requires one full vocabulary row per target token"
            )
        if info.valid_cache_lengths is None:
            raise ValueError("DeepInfer requires the request cache frontier")
        tokens = self._predict_buf[: bs * width]
        lengths = self._accept_length_buf[:bs]
        owners = local = live = widths = None
        source_rows = output_rows = None
        if query_start_loc is not None:
            if query_start_loc.shape != (bs + 1,):
                raise ValueError(
                    "packed verification requires query_start_loc [bs + 1]"
                )
            if not bs or not logits.shape[0]:
                self._accept_index_buf[: bs * width].fill_(-1)
                if self.config.enable_output_logprobs:
                    output.next_token_logprobs = torch.zeros_like(
                        tokens, dtype=torch.float32
                    )
                return tokens.zero_(), lengths.zero_()
            # Map the T physical target rows to the original [B,W] chain.
            # Only small per-token results are expanded back to that shape.
            owners, local, live = packed_row_coordinates(
                query_start_loc, logits.shape[0]
            )
            widths = query_start_loc[1:] - query_start_loc[:-1]
            if self.config.enable_output_logprobs:
                columns = torch.arange(width, device=slots.device)
                source_rows = owners * width + local.clamp(0, width - 1)
                output_rows = (
                    (query_start_loc[:-1, None] + columns)
                    .flatten()
                    .clamp_max(logits.shape[0] - 1)
                )
        if info.vocab_mask is not None:
            logits = logits.float()
            info.apply_vocab_mask(logits=logits, vocab_mask=info.vocab_mask)
            output.next_token_logits = logits
        if candidates is not None and self._pending_remote_anchor is not None:
            # The peer emitted column zero once. Local subsequent anchors are
            # already in the committed history, including after retraction.
            anchor_slots = (
                slots if widths is None else slots.masked_fill(widths == 0, 0)
            )
            pending = self._pending_remote_anchor.index_select(0, anchor_slots)
            anchors = candidates[:, 0].clamp(0, self.config.vocab_size - 1)
            self._accumulate_counts(anchor_slots, anchors, pending)
            self._pending_remote_anchor.index_fill_(0, anchor_slots, 0)
        (
            row_slots,
            temperatures,
            top_k,
            top_p,
            seeds,
            max_gaps,
            positions,
            draft_ids,
            verify,
        ) = deepinfer_prepare_verify_meta(
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._seed_pool,
            self._min_p_gap_pool,
            slots,
            info.valid_cache_lengths,
            extend_lengths=info.extend_lengths,
            candidates=candidates,
            table=table,
            owners=owners,
            local_cols=local,
            live=live,
            widths=widths,
            rows=logits.shape[0],
            width=width,
            vocab_size=self.config.vocab_size,
        )
        # Penalties run after the model NaN audit. A very small positive
        # repetition penalty can overflow even on finite input. Saturate +inf
        # and exclude NaNs without touching the model scores used for logprobs.
        scores = self._prepare_target_scores(
            logits,
            row_slots,
            candidates=candidates,
            owners=owners,
            local_cols=local,
            width=width,
        )
        draft_probs = None
        if table is not None:
            assert verify is not None
            draft_probs = deepinfer_gather_draft_probs(
                table,
                row_slots,
                verify,
                local_cols=local,
                width=width,
            )
        ids, _, accepted = self.plan.kernel(
            scores,
            temperatures,
            top_p,
            top_k,
            seeds,
            positions,
            max_gaps=max_gaps,
            draft_probs=draft_probs,
            draft_ids=draft_ids,
            verify=verify,
            eos_token_id=self.eos_token_id,
        )
        deepinfer_finalize_verify(
            ids,
            accepted=accepted,
            verify=verify,
            query_start_loc=query_start_loc,
            tokens_out=tokens,
            lengths_out=lengths,
            bs=bs,
            width=width,
        )
        if accepted is None:
            self.maybe_broadcast(tokens)
        else:
            self.broadcast_verify_outputs()
        deepinfer_commit_counts(
            self._counts,
            slots,
            tokens,
            lengths,
            self._sample_count_weights,
            accept_index_out=(
                self._accept_index_buf[: bs * width] if candidates is not None else None
            ),
            batch_row_offset=info.batch_row_offset,
            width=width,
            mask_unemitted_tokens=query_start_loc is not None,
        )
        if self.config.enable_output_logprobs:
            # Determine support after bias and penalties. A forced EOS has
            # no model mass, even if the grammar itself allowed EOS.
            empty = torch.isneginf(scores.amax(-1))
            # Eager Prefill Top-K reads these rows again. Reuse the sampling
            # scratch to expose empty rows and preserve all other raw scores.
            if candidates is None and self.config.logprob_order == "torch":
                torch.where(empty[:, None], scores, logits, out=scores)
                output.next_token_logits = scores
            selected = (
                tokens if source_rows is None else tokens.index_select(0, source_rows)
            )
            logprobs = gather_token_logprobs(
                logits,
                selected.long(),
                logprob_order=self.config.logprob_order,
                scores=output.logprob_scores if info.vocab_mask is None else None,
            )
            logprobs.masked_fill_(empty, -torch.inf)
            if output_rows is not None:
                columns = torch.arange(width, device=slots.device)
                emitted = (columns < lengths[:, None]).flatten()
                logprobs = logprobs.index_select(0, output_rows).masked_fill_(
                    ~emitted, 0
                )
            output.next_token_logprobs = logprobs
        return tokens, lengths


class _DeepInferProposals:
    """Publish the distribution that produced each chain proposal."""

    def __init__(self, backend, states, buffers, width, vocab_map):
        table = states.draft_probs
        if table is None or table.shape[1:] != (width, backend.config.vocab_size):
            raise ValueError(
                "DeepInfer requires a dense full-vocabulary proposal table"
            )
        self._vocab_map = None
        self._inverse_map = None
        if vocab_map is not None:
            # A hot-token head expects draft IDs back, but verification,
            # filtering and tie-breaking use the target's ID space.
            if vocab_map.ndim != 1 or not 0 < vocab_map.numel() <= table.shape[2]:
                raise ValueError("Expected one target ID per draft column")
            self._vocab_map = vocab_map.to(device=table.device, dtype=torch.long)
            self._inverse_map = torch.zeros(
                table.shape[2], device=table.device, dtype=torch.int32
            )
            self._inverse_map[self._vocab_map] = torch.arange(
                vocab_map.numel(), device=table.device, dtype=torch.int32
            )
        self._backend = backend
        self._states = states
        self._buffers = buffers
        self._positions = torch.zeros(
            buffers.max_bs, device=table.device, dtype=torch.int64
        )

    def prepare_round(self, accept_lengths, *, num_extends):
        slots = self._buffers.req_pool_indices_buf[: accept_lengths.numel()].long()
        frontiers = self._states.valid_cache_lengths.index_select(0, slots)
        self._positions[: slots.numel()].copy_(frontiers.long() + accept_lengths)
        self._positions[:num_extends].copy_(self._buffers.seq_lens_buf[:num_extends])

    def propose(self, logits, *, step, bias=None, out=None, next_embedding=None):
        if logits.ndim not in (2, 3):
            raise ValueError("Expected [B,V] logits or a step-major [S,B,V] block")
        single = logits.ndim == 2
        steps = 1 if single else logits.shape[0]
        bs, vocab = logits.shape[-2:]
        table = self._states.draft_probs
        columns = table.shape[2] if self._vocab_map is None else self._vocab_map.numel()
        if vocab != columns or step < 0 or steps < 1 or step + steps >= table.shape[1]:
            raise ValueError(
                "Expected draft-vocabulary proposals before the bonus column"
            )
        if single and out is None:
            out = logits.new_empty(bs, dtype=torch.int32)
        if out is None or out.shape != ((bs,) if single else (bs, steps)):
            raise ValueError("Expected a matching [B] or [B,S] draft destination")
        if next_embedding is not None and not single:
            raise ValueError("Only sequential proposals can write the next embedding")
        if not bs:
            return out
        read = self._buffers.req_pool_indices_buf[:bs].long()
        write = self._buffers.state_write_req_pool_indices_buf[:bs].long()
        delta = (
            torch.arange(step + 1, step + steps + 1, device=logits.device)
            * DRAFT_POS_HASH_MUL
        )
        positions = (self._positions[:bs] + delta[:, None]).flatten()
        if self._vocab_map is not None:
            scores = logits.float()
            if bias is not None:
                scores = scores + bias.float()
            vocab = table.shape[2]
            full = scores.new_full((*scores.shape[:-1], vocab), -torch.inf)
            full.index_copy_(-1, self._vocab_map, scores)
            prepared, row_flags = deepinfer_prepare_draft_logits(
                full.reshape(-1, vocab),
                bias=None,
                out_logits=None,
                row_flags=None,
                base_positions=None,
                step_positions=None,
                pos_delta=0,
            )
        else:
            prepared, row_flags = deepinfer_prepare_draft_logits(
                logits.reshape(-1, vocab),
                bias=None if bias is None else bias.reshape(-1, vocab),
                out_logits=None,
                row_flags=None,
                base_positions=None,
                step_positions=None,
                pos_delta=0,
            )
        temps, top_ks, top_ps, seeds, max_gaps = self._backend.gather_draft_params(
            read if single else read.repeat(steps)
        )
        ids, probs, _ = self._backend.plan.kernel(
            prepared,
            temps,
            top_ps,
            top_ks,
            seeds,
            positions,
            max_gaps=max_gaps,
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=self._backend.eos_token_id,
        )
        # Replayed padding shares the final write sink. Live rows are clamped,
        # invalid rows zeroed, and sink rows skipped directly in the scatter.
        deepinfer_publish_draft_probs(
            probs,
            row_flags,
            write,
            table,
            step_offset=step,
            ids=ids if self._inverse_map is None else None,
            out_ids=out if self._inverse_map is None else None,
        )
        ids_2d = ids.view(steps, bs).t()
        if self._inverse_map is not None:
            draft_ids = self._inverse_map[ids_2d.long()]
            out.copy_(draft_ids[:, 0] if single else draft_ids)
        if next_embedding is not None:
            embedding, dest = next_embedding
            # Added target tokens compete with zero Markov bias. Only the
            # embedding lookup is restricted to the Markov table's vocabulary.
            lookup = out.long().clamp(0, embedding.shape[0] - 1)
            dest.copy_(embedding.index_select(0, lookup))
        active = (write != table.shape[0] - 1)[:, None]
        window = slice(step, step + steps)
        recorded = torch.where(
            active, ids_2d, self._states.draft_sample_ids[-1, window]
        )
        self._states.record_draft_samples(write, recorded, step=step)
        return out
