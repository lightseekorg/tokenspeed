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

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling.cuda import (
    chain_speculative_sampling_sparse_q,
    chain_speculative_sampling_target_only,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_available as _FUSED_TOPK_TOPP_AVAILABLE,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    sparse_speculative_sampling_available as _SPARSE_SPECULATIVE_SAMPLING_AVAILABLE,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (
    min_p_sampling_from_probs,
    softmax,
    top_k_renorm_prob,
    top_p_renorm_prob,
)
from tokenspeed_kernel.ops.sampling.triton import (
    gather_and_expand_scalars,
    min_p_renorm_prob,
)

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.sampling.backends.base import (
    SPECULATIVE_ACCEPT_THRESHOLD_ACC,
    SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (
    FlashInferSamplingBackend,
    canonical_greedy_tokens,
    canonical_greedy_verify,
)
from tokenspeed.runtime.sampling.backends.full_base import counts_for_sampling_rows
from tokenspeed.runtime.sampling.prefill import PrefillSamplingState
from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD
from tokenspeed.runtime.sampling.utils import gather_token_logprobs
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch


class FlashInferFullSamplingBackend(FlashInferSamplingBackend):
    """Superset of `flashinfer` adding min_p, frequency/presence/repetition
    penalties, and per-token logit_bias, for both single-step sampling and
    multi-step spec-decode verification.

    Stochastic path runs the 4-kernel sequence softmax(temperature) →
    top_k_renorm → top_p_renorm → min_p_sampling, unconditionally (requests
    with min_p == 0 are a no-op through min_p_sampling_from_probs) so the
    captured CUDA graph matches the runtime flow.

    Layout:
      * Per-pool-idx token counts (int32[max_req_pool_size, vocab]) —
        accumulated after each sample/verify. Zeroed when a pool slot is
        re-assigned to a new rid (see `on_pool_assignment`).
      * Per-pool-idx logit bias (bf16[max_req_pool_size, vocab]) — zero by
        default, scattered from SamplingParams.logit_bias on pool
        assignment. Added to logits per step.
      * Per-batch-row bf16 penalty scalars flowing through SamplingBatchInfo.

    sample() / verify() apply (in order, BEFORE temperature/softmax):
      1. repetition (multiplicative): logits = where(count>0,
         where(logits>0, logits/rep, logits*rep), logits)
      2. frequency + presence (additive):
         logits -= freq_pen * count + pres_pen * (count>0)
      3. logit_bias (additive): logits += logit_bias[req_pool_idx]

    Post-sample/verify, accumulate accepted tokens into counts.

    Out of scope in this iteration: min_new_tokens EOS mask, grammar vocab
    mask. Both remain silently-ignored no-ops.
    """

    # verify() here adds penalties and logit processors with no tree path yet.
    supports_tree_verify = False
    supports_packed_verify = False
    supports_packed_verify_filters = False

    _SUPPORTS_DP_VERIFY = False
    _SUPPORTS_FUSED_SMALL_K = False

    def reads_sparse_draft_q(self) -> bool:
        """CUDA ``flashinfer_full`` chain verify reads sparse ``DraftTreeQ`` rows."""
        return (
            not self._dspark_sampling
            and not self._block_verify
            and _SPARSE_SPECULATIVE_SAMPLING_AVAILABLE
        )

    def __init__(self, config: SamplingBackendConfig) -> None:

        super().__init__(config)

        if config.max_req_pool_size <= 0 or config.vocab_size <= 0:

            raise ValueError(
                "FlashInferFullSamplingBackend requires max_req_pool_size > 0 and "
                f"vocab_size > 0; got max_req_pool_size={config.max_req_pool_size}, "
                f"vocab_size={config.vocab_size}"
            )

        # Valid pool indices run 0..max_req_pool_size inclusive.
        pool_rows = config.max_req_pool_size + 1

        self._sample_count_weights = torch.ones_like(self._ones_buf)
        self._prefill_state = PrefillSamplingState(self._sample_count_weights)
        self._counts = torch.zeros(
            (pool_rows, config.vocab_size),
            dtype=torch.int32,
            device=config.device,
        )

        # bf16 is enough precision for typical client-supplied bias values
        # (OpenAI caps |logit_bias| at 100).
        self._logit_bias = torch.zeros(
            (pool_rows, config.vocab_size),
            dtype=torch.bfloat16,
            device=config.device,
        )

        # Per-request penalty scalars + min_p. rep_pen starts at 1.0
        # (multiplicative identity); others at 0.0 (additive identity).
        self._min_p_pool = torch.zeros(
            (pool_rows,), dtype=torch.float32, device=config.device
        )
        self._freq_pen_pool = torch.zeros(
            (pool_rows,), dtype=torch.bfloat16, device=config.device
        )
        self._pres_pen_pool = torch.zeros(
            (pool_rows,), dtype=torch.bfloat16, device=config.device
        )
        self._rep_pen_pool = torch.full(
            (pool_rows,), 1.0, dtype=torch.bfloat16, device=config.device
        )

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:

        # Scatter scalars inherited from the parent backend (temperature, top_k,
        # top_p, seed).
        super()._reset_slot(pool_idx, sp)

        # Penalty + min_p scalars.
        self._min_p_pool[pool_idx].fill_(float(sp.min_p))
        self._freq_pen_pool[pool_idx].fill_(float(sp.frequency_penalty))
        self._pres_pen_pool[pool_idx].fill_(float(sp.presence_penalty))
        self._rep_pen_pool[pool_idx].fill_(float(sp.repetition_penalty))

        # Zero the slot's count row (history from the previous occupant is
        # no longer applicable).
        self._counts[pool_idx].fill_(0)

        # Zero + scatter logit_bias for the new rid. Zeroing the whole row
        # first rather than diffing because the previous occupant's bias
        # keys are unknown here.
        self._logit_bias[pool_idx].fill_(0.0)

        bias_map = getattr(sp, "logit_bias", None) if sp is not None else None
        if bias_map:
            vocab = self._logit_bias.shape[1]
            raw_ids = [int(tid) for tid in bias_map.keys()]
            assert all(0 <= tid < vocab for tid in raw_ids), (
                f"logit_bias contains out-of-vocab token id(s); "
                f"vocab_size={vocab}, offending={[t for t in raw_ids if not 0 <= t < vocab]}"
            )
            token_ids = torch.tensor(raw_ids, dtype=torch.long, pin_memory=True).to(
                self._logit_bias.device, non_blocking=True
            )
            bias_values = torch.tensor(
                list(bias_map.values()), dtype=torch.bfloat16, pin_memory=True
            ).to(self._logit_bias.device, non_blocking=True)
            self._logit_bias[pool_idx, token_ids] = bias_values

    def reset_capture_state(self) -> None:

        # Warm-up iterations route all pool indices to row 0, which
        # accumulates sampled tokens into _counts[0]. Zero it so the graph
        # captures reads against a clean baseline. _logit_bias[0] is only
        # written in on_pool_assignment, so it stays zero across warm-up.
        self._counts[0].fill_(0)

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        # The penalty history and bias beside the parent's scalars: a restored
        # request's penalties continue from the tokens it had produced.
        return [
            *super().slot_state_rows(slot),
            self._counts[slot],
            self._logit_bias[slot],
            self._min_p_pool[slot],
            self._freq_pen_pool[slot],
            self._pres_pen_pool[slot],
            self._rep_pen_pool[slot],
        ]

    # ------------------------------------------------------------------
    # Penalty + bias application (shared by sample and verify)
    # ------------------------------------------------------------------

    @nvtx_range("sampling:penalties", color="yellow")
    def _apply_penalties_and_bias(
        self,
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pool_idx = sampling_info.req_pool_indices
        if candidates is not None and candidates.shape[1] > 1:
            pool_idx = torch.repeat_interleave(pool_idx, candidates.shape[1], dim=0)
        counts = counts_for_sampling_rows(self._counts, pool_idx, candidates)
        active = counts > 0
        counts_f = counts.to(logits.dtype)
        active_f = active.to(logits.dtype)

        # Gather per-request penalty scalars from the pool. [bs*N] → [bs*N, 1]
        # for broadcast against [bs*N, V] logits.
        rep = (
            self._rep_pen_pool.index_select(0, pool_idx).to(logits.dtype).unsqueeze(-1)
        )
        freq = (
            self._freq_pen_pool.index_select(0, pool_idx).to(logits.dtype).unsqueeze(-1)
        )
        presence = (
            self._pres_pen_pool.index_select(0, pool_idx).to(logits.dtype).unsqueeze(-1)
        )

        # 1. Repetition (multiplicative). scales is 1.0 where count==0, else
        # rep_pen. Apply as logits/scales where logits>0, logits*scales else.
        scales = torch.where(active, rep.expand_as(logits), torch.ones_like(logits))
        logits = torch.where(logits > 0, logits / scales, logits * scales)

        # 2. Frequency + presence (additive). Fused into a single subtract.
        logits = logits - freq * counts_f - presence * active_f

        # 3. Per-token logit_bias (additive). Rows without a logit_bias are
        # all-zero, so the add is a no-op for them.
        logits = logits + self._logit_bias.index_select(0, pool_idx)

        return logits

    @nvtx_range("sampling:accum_counts", color="yellow")
    def _accumulate_counts(
        self,
        pool_idx: torch.Tensor,
        tokens: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """Graph-safe in-place scatter: counts[pool_idx, tokens] += weights.
        weights is int32; 0 masks invalid rows, 1 accumulates."""

        self._counts.index_put_(
            (pool_idx, tokens.long()),
            weights.to(torch.int32),
            accumulate=True,
        )

    # ------------------------------------------------------------------
    # Sample / verify
    # ------------------------------------------------------------------

    @nvtx_range("sampling:sample", color="yellow")
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        logits = logits_output.next_token_logits.float()

        # Grammar bitmask apply — captured inside the CUDA graph. Buffer is
        # pre-bound by bind_grammar_mask_buf; non-grammar rows stay all-ones.
        # Applied before the raw logits are kept so constrained logprobs reflect
        # the grammar-masked distribution.
        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )

        # Raw-distribution logprobs (pre-penalty, pre-temperature) when the
        # server flag is on: keep the pre-penalty logits (the penalties return
        # a new tensor) and gather once the sampled id is known.
        raw_logits = logits if self.config.enable_output_logprobs else None

        logits = self._apply_penalties_and_bias(logits, sampling_info)

        if self.config.sampling_stream == "per-request":
            batch_next_token_ids, top_ks = self._sample_per_request(
                logits, sampling_info, min_p_pool=self._min_p_pool
            )
            needs_tp_sync = True
        else:
            temperatures, top_ks, top_ps, min_ps, seeds, offsets = (
                gather_and_expand_scalars(
                    sampling_info.req_pool_indices,
                    temperature=self._temperature_pool,
                    top_k=self._top_k_pool,
                    top_p=self._top_p_pool,
                    min_p=self._min_p_pool,
                    seed=self._seed_pool,
                    offsets=self._prepare_sampling_offsets(sampling_info),
                )
            )
            probs = softmax(logits, temperature=temperatures.view(-1, 1))

            if _FUSED_TOPK_TOPP_AVAILABLE:
                # Fused replacement for the back-to-back top_k_renorm_prob +
                # top_p_renorm_prob(is_deterministic=True) pair. Sentinel
                # K = 1<<30 in top_ks routes per-row through the radix top-p
                # only path.
                probs = fused_topk_topp_renorm(
                    probs,
                    top_ks,
                    top_ps,
                    in_place_skip=False,
                )
            else:
                probs = top_k_renorm_prob(probs, top_ks)
                probs = top_p_renorm_prob(probs, top_ps, is_deterministic=True)

            batch_next_token_ids = min_p_sampling_from_probs(
                probs,
                min_ps,
                seed=seeds,
                offset=offsets,
                deterministic=True,
            )
            needs_tp_sync = not _FUSED_TOPK_TOPP_AVAILABLE
        if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            # Greedy maximizes the penalized logits.
            batch_next_token_ids = canonical_greedy_tokens(
                logits, top_ks, batch_next_token_ids
            )

        sampled = batch_next_token_ids.to(torch.int32)

        # Follow the selected sampler's agreement requirement before updating
        # counts, so every TP rank records the same sampled token.
        if needs_tp_sync:
            self.maybe_broadcast(sampled)

        if raw_logits is not None:
            logits_output.next_token_logprobs = gather_token_logprobs(
                raw_logits, sampled, logprob_order=self.config.logprob_order
            )

        # Accumulate sampled tokens into counts (greedy path accumulates too
        # so mixed later batches see the correct history).
        row0 = sampling_info.batch_row_offset
        self._accumulate_counts(
            sampling_info.req_pool_indices,
            sampled,
            self._sample_count_weights[row0 : row0 + sampled.numel()],
        )

        bs = logits.shape[0]

        return sampled, self._ones_buf[:bs]

    @nvtx_range("sampling:verify", color="yellow")
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tree is not None:
            raise NotImplementedError(
                f"{type(self).__name__} cannot verify draft trees"
            )

        bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]
        raw_draft_probs: torch.Tensor | None = None
        raw_draft_q: DraftTreeQ | None = None
        if num_tokens_per_req > 1:
            if (
                sampling_info.draft_probs is not None
                and sampling_info.draft_q is not None
            ):
                raise RuntimeError(
                    "verify received both dense draft_probs and sparse draft_q"
                )
            if sampling_info.draft_q is not None:
                raw_draft_q = sampling_info.draft_q
                self._validate_draft_q(raw_draft_q, num_tokens_per_req)
            else:
                raw_draft_probs = self._validate_draft_probs(
                    sampling_info.draft_probs, num_tokens_per_req
                )
        per_request_stream = self.config.sampling_stream == "per-request"
        has_draft_candidates = num_tokens_per_req > 1
        if per_request_stream and not has_draft_candidates:
            # sample() owns penalties, grammar, logprobs and the one count update.
            # The adapter only publishes the single-token verify result.
            tokens, _ = self.sample(logits_output, sampling_info)
            return self._pack_single_verify_result(
                tokens,
                predict=self._predict_buf[:bs],
                accept_index=self._accept_index_buf[:bs].view(bs, 1),
                accept_length=self._accept_length_buf[:bs],
            )

        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = (
            self._accept_index_buf[: bs * num_tokens_per_req]
            .view(bs, num_tokens_per_req)
            .fill_(-1)
        )
        accept_length = self._accept_length_buf[:bs]

        logits = logits_output.next_token_logits.float()

        # Per-draft-position grammar bitmask: buffer shape
        # [bs * num_tokens_per_req, V/32] matches the flat target logits.
        # Applied before the raw logits are kept so constrained logprobs reflect
        # the grammar-masked distribution.
        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits,
                vocab_mask=sampling_info.vocab_mask,
            )

        # Raw (pre-penalty) logits kept for the logprob gather, matching
        # sample()'s semantics.
        raw_logits = logits if self.config.enable_output_logprobs else None

        logits = self._apply_penalties_and_bias(
            logits,
            sampling_info,
            candidates=candidates,
        )

        temperatures, top_ks, top_ps, min_ps, _, _ = gather_and_expand_scalars(
            sampling_info.req_pool_indices,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            min_p=self._min_p_pool,
            n=num_tokens_per_req,
        )

        target_probs = self._verify_softmax(
            logits, temperature=temperatures.view(-1, 1)
        )
        target_probs = self._filter_target_probs(logits, target_probs, top_ks, top_ps)
        target_probs = min_p_renorm_prob(target_probs, min_ps)

        target_probs = target_probs.reshape(bs, num_tokens_per_req, -1)

        coins, coins_for_final_sampling = self._chain_verify_coins(
            sampling_info,
            sampling_info.req_pool_indices,
            width=num_tokens_per_req,
            row_offset=sampling_info.batch_row_offset,
        )

        use_draft_prob = num_tokens_per_req > 1
        if raw_logits is not None and num_tokens_per_req > 1:
            # The verifier writes the prefix and bonus; seed the unscored tail.
            predict.copy_(target_probs.argmax(dim=-1).reshape(-1))
        if raw_draft_q is not None:
            chain_speculative_sampling_sparse_q(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=accept_length,
                candidates=candidates.to(torch.int32),
                uniform_samples=coins,
                uniform_samples_for_final_sampling=coins_for_final_sampling,
                target_probs=target_probs,
                draft_q=raw_draft_q.q,
                draft_q_ids=raw_draft_q.q_ids,
                draft_q_slot=raw_draft_q.slot,
                draft_q_pos=raw_draft_q.pos,
                deterministic=True,
                draft_pool_indices=self._req_pool_indices_for_kernels(
                    sampling_info.req_pool_indices, bs
                ),
            )
        else:
            chain_speculative_sampling_target_only(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=accept_length,
                candidates=candidates.to(torch.int32),
                uniform_samples=coins,
                uniform_samples_for_final_sampling=coins_for_final_sampling,
                target_probs=target_probs,
                draft_probs=raw_draft_probs,
                threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                deterministic=True,
                use_draft_prob=use_draft_prob,
                draft_pool_indices=(
                    self._req_pool_indices_for_kernels(
                        sampling_info.req_pool_indices, bs
                    )
                    if use_draft_prob
                    else None
                ),
                reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
            )
        if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            canonical_greedy_verify(
                logits=logits,
                top_ks=top_ks,
                candidates=candidates,
                predict=predict,
                accept_index=accept_index,
                accept_length=accept_length,
            )

        accept_length += 1

        # TP-rank sync BEFORE _accumulate_counts so per-rank counts stay aligned.
        # For fused top-k + top-p, the results are bit-identical across ranks.
        # So we don't need to broadcast the results.
        if not self._uses_fused_filter(logits):
            self.broadcast_verify_outputs()

        # Accumulate accepted tokens into counts. accept_index is [bs, N]
        # with -1 in unused slots; clamp to a safe index and mask with a
        # weight of 0 so invalid slots are no-ops.
        valid = accept_index >= 0  # [bs, N]
        safe_positions = accept_index.clamp(min=0).long()  # [bs, N]
        accepted_tokens = predict.long().gather(0, safe_positions.view(-1))

        pool_idx_expanded = (
            sampling_info.req_pool_indices.unsqueeze(-1)
            .expand(-1, num_tokens_per_req)
            .reshape(-1)
        )

        self._accumulate_counts(
            pool_idx_expanded,
            accepted_tokens,
            valid.reshape(-1).to(torch.int32),
        )

        if raw_logits is not None:
            logits_output.next_token_logprobs = gather_token_logprobs(
                raw_logits, predict, logprob_order=self.config.logprob_order
            )

        return predict, accept_length
