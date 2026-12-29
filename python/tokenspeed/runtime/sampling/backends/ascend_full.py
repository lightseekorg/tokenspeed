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

"""Full-featured, graph-safe Ascend sampling backend."""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING

import msgspec
import torch
from tokenspeed_kernel.ops.sampling import chain_verify_coins
from tokenspeed_kernel.ops.sampling.ascend import (
    SamplingWorkspace,
    chain_speculative_sampling_target_only,
    fused_topk_topp_renorm,
    has_mega_verify_sampling,
    mega_verify_sampling,
    min_p_renorm_prob,
    prepare_sampling_scores,
    resolve_draft_writer,
    sample_from_probs,
)
from tokenspeed_kernel.ops.sampling.triton import gather_and_expand_scalars

from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.slot_state import aligned_slot_state_bytes
from tokenspeed.runtime.layers.logits_processor_output import DeferredLogitsOutput
from tokenspeed.runtime.sampling.backends.base import (
    SPECULATIVE_ACCEPT_THRESHOLD_ACC,
    SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.full_base import FullSamplingBackendBase
from tokenspeed.runtime.sampling.dp_sampling_config import slice_dp_vocab_mask
from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD
from tokenspeed.runtime.sampling.sampling_params import _TOP_K_DISABLED
from tokenspeed.runtime.sampling.utils import coin_eps, gather_token_logprobs
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch

# Separate proposal draws from target verify draws when both share request seeds.
DRAFT_SEED_DOMAIN = 0x4452414654
_DRAFT_SEED_DOMAIN = DRAFT_SEED_DOMAIN


class AscendFullSamplingBackend(FullSamplingBackendBase):
    """Ascend sampler with full parameter and Batch-DP verify support.

    Random coins are populated by :class:`PooledSamplingBackend` outside the
    captured graph. The current correctness path materializes dense FP32
    probabilities; compact finite-top-k kernels can replace `_sampling_probs`
    without changing backend state or DP communication.
    """

    supports_packed_verify = True
    supports_packed_verify_filters = True
    supports_packed_verify_output_logprobs = False

    def cuda_graph_capture_variants(self, num_tokens_per_req):
        from tokenspeed.runtime.utils.env import global_server_args_dict

        if (
            global_server_args_dict["enable_adaptive_verify"]
            and not self.config.enable_output_logprobs
            and os.environ.get("TOKENSPEED_VERIFY_DIAG_PACKED_FULL") == "1"
        ):
            return ("default", "packed_full")
        return ("default",)

    def prepare_capture_variant(self, bs, num_tokens_per_req, variant):
        return super().prepare_capture_variant(
            bs, num_tokens_per_req, "default" if variant == "packed_full" else variant
        )

    def create_dflash_verify(self, drafter):
        return drafter._create_ascend_adaptive_verify()

    def packed_verify_kinds(self):
        return frozenset(("dense",))

    def packed_profile_variants(self, verify_width):
        if self.config.enable_output_logprobs:
            return ()
        # packed_full is only a numerical reference, never a policy tier.
        return ("default",)

    def speculative_sampling_pools(self):
        from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools

        return SpeculativeSamplingPools(
            self._temperature_pool, self._top_k_pool, self._top_p_pool, self._seed_pool
        )

    _SUPPORTS_DP_VERIFY = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    supports_tree_verify = False
    top_k_exclusive_max = None
    _MAX_TOP_K = 4096

    @property
    def supports_deferred_nan_audit(self) -> bool:
        return has_mega_verify_sampling()

    @property
    def supports_untransposed_logits(self) -> bool:
        return has_mega_verify_sampling()

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:
        # Clamp before the int32 pool write, including values larger than
        # int32. Resolve the implicit top-p cap here so eager, graph replay
        # and chain verification all read the same per-request pool scalars.
        if sp.top_k == _TOP_K_DISABLED:
            if self.config.npu_sampling_top_p_top_k_cap and sp.top_p < 1.0:
                sp = msgspec.structs.replace(sp, top_k=self._MAX_TOP_K)
        elif sp.top_k > self._MAX_TOP_K:
            sp = msgspec.structs.replace(sp, top_k=self._MAX_TOP_K)
        super()._reset_slot(pool_idx, sp)
        if self._pending_remote_anchor is not None:
            self._pending_remote_anchor[pool_idx].fill_(1)
            # The peer already sampled the first token and its draft block
            # with this seed. Separate the CPU stream using the low 32 bits
            # used by MT19937. Position-based draws still use the original seed.
            self._cpu_generator_per_slot[pool_idx].manual_seed(
                int(sp.seed) ^ 0x5A17D3C9
            )

    def _create_capture_generator(
        self, config: SamplingBackendConfig
    ) -> torch.Generator:
        del config
        return torch.Generator(device="cpu")

    def _init_shared_buffers(self, config: SamplingBackendConfig) -> None:
        super()._init_shared_buffers(config)
        max_pad_bs = self._dp_max_pad_bs
        max_n = config.max_draft_tokens_per_req
        self._coins_packed = torch.zeros(
            (max_pad_bs, max_n + 1), dtype=torch.float32, device=config.device
        )
        self._coins_buf = self._coins_packed[:, :max_n]
        self._final_coins_buf = self._coins_packed[:, max_n]

    def _fill_capture_coins(self, bs: int, n: int, lo: float) -> None:
        max_n = self.config.max_draft_tokens_per_req
        if n == max_n:
            cpu_packed = torch.empty(
                (bs, max_n + 1), dtype=torch.float32, pin_memory=True
            )
            cpu_packed[:, :n].uniform_(lo, 1.0, generator=self._capture_gen)
            cpu_packed[:, n].uniform_(lo, 1.0, generator=self._capture_gen)
            self._coins_packed[:bs].copy_(cpu_packed, non_blocking=True)
            return
        cpu_coins = torch.empty((bs, n), dtype=torch.float32, pin_memory=True)
        cpu_final = torch.empty((bs,), dtype=torch.float32, pin_memory=True)
        cpu_coins.uniform_(lo, 1.0, generator=self._capture_gen)
        cpu_final.uniform_(lo, 1.0, generator=self._capture_gen)
        self._coins_buf[:bs, :n].copy_(cpu_coins, non_blocking=True)
        self._final_coins_buf[:bs].copy_(cpu_final, non_blocking=True)

    def _prepare_target_coins(
        self,
        num_tokens_per_req: int,
        bs: int,
        request_pool_indices: list[int] | None = None,
    ) -> None:
        if bs <= 0:
            return
        max_n = self.config.max_draft_tokens_per_req
        n = min(num_tokens_per_req, max_n)
        lo = coin_eps(self._coins_buf.dtype)
        if request_pool_indices is None:
            self._fill_capture_coins(bs, n, lo)
            return
        if n != max_n:
            super()._prepare_step_hook(num_tokens_per_req, bs, request_pool_indices)
            return
        cpu_packed = torch.empty((bs, max_n + 1), dtype=torch.float32, pin_memory=True)
        assert self._prefill_state is not None
        for i, pool_idx in enumerate(request_pool_indices):
            gen = self._cpu_generator_per_slot[pool_idx]
            if gen is None:
                raise RuntimeError(
                    f"sampling slot {pool_idx} was not initialized before "
                    "coin-buffer refill"
                )
            gen = self._prefill_state.generator_for_row(i, gen)
            cpu_packed[i, :n].uniform_(lo, 1.0, generator=gen)
            cpu_packed[i, n].uniform_(lo, 1.0, generator=gen)
        self._coins_packed[:bs].copy_(cpu_packed, non_blocking=True)

    def __init__(self, config: SamplingBackendConfig) -> None:
        super().__init__(config)
        self._sampling_workspace = SamplingWorkspace.create(
            max_rows=self._dp_max_pad_bs,
            vocab_size=config.vocab_size,
            device=config.device,
        )

        # Only a Decode worker receives an already emitted first token.
        self._pending_remote_anchor = (
            torch.zeros_like(self._top_k_pool, dtype=torch.int32)
            if config.disaggregation_mode == "decode"
            else None
        )
        self._draft_coins: torch.Tensor | None = None
        self._proposal_workspace: SamplingWorkspace | None = None
        self._has_prefill_step = False
        self._generator_state_bytes = self._capture_gen.get_state().numel()
        self._generator_image_bytes = aligned_slot_state_bytes(
            self._generator_state_bytes
        )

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
                self._has_logit_bias,
                self._min_p_pool,
                self._freq_pen_pool,
                self._pres_pen_pool,
                self._rep_pen_pool,
            )
        ]
        if self._pending_remote_anchor is not None:
            rows.append(self._pending_remote_anchor[slot])
        return rows

    def _slot_payload_bytes(self) -> int:
        return self._generator_image_bytes + super()._slot_payload_bytes()

    def _export_slot_payload(self, slot: int, out: torch.Tensor, stream) -> None:
        generator = self._cpu_generator_per_slot[slot]
        if generator is None:
            raise RuntimeError(f"sampling slot {slot} has no generator to image")
        out[: self._generator_state_bytes].copy_(generator.get_state())
        super()._export_slot_payload(slot, out[self._generator_image_bytes :], stream)

    def _import_slot_payload(self, slot: int, src: torch.Tensor, stream) -> None:
        generator = torch.Generator(device="cpu")
        generator.set_state(src[: self._generator_state_bytes].clone())
        super()._import_slot_payload(slot, src[self._generator_image_bytes :], stream)
        self._cpu_generator_per_slot[slot] = generator

    def _init_proposal_buffers(self, width: int) -> None:
        steps = width - 1
        self._draft_coins = torch.empty(
            (self._dp_max_pad_bs, steps), dtype=torch.float32, device=self.config.device
        )
        self._proposal_workspace = SamplingWorkspace.create(
            max_rows=self._dp_max_pad_bs * steps,
            vocab_size=self.config.vocab_size,
            device=self.config.device,
        )

    def set_prefill_chunks(
        self,
        prefix_lengths: list[int],
        input_lengths: list[int],
        prompt_lengths: list[int],
    ) -> None:
        self._has_prefill_step = len(input_lengths) > 0
        super().set_prefill_chunks(prefix_lengths, input_lengths, prompt_lengths)

    def _prepare_step_hook(
        self,
        num_tokens_per_req: int,
        bs: int,
        request_pool_indices: list[int] | None = None,
    ) -> None:
        has_prefill = self._has_prefill_step
        self._has_prefill_step = False
        if self.config.sampling_stream == "per-request":
            # Pure chain decode draws both verify and proposal coins on device.
            # Only prefill and single-token steps still consume CPU RNG draws.
            if has_prefill or num_tokens_per_req == 1:
                self._prepare_target_coins(num_tokens_per_req, bs, request_pool_indices)
            return
        self._prepare_target_coins(num_tokens_per_req, bs, request_pool_indices)
        # Only a bound host writer owns proposal draws. A point drafter
        # consumes none, and an external writer may manage its own coins.
        if self._proposal_workspace is None or not bs:
            return
        draws = torch.empty_like(self._draft_coins[:bs], device="cpu", pin_memory=True)
        lo = coin_eps(draws.dtype)
        if request_pool_indices is None:
            draws.uniform_(lo, 1.0, generator=self._capture_gen)
        else:
            for i, slot in enumerate(request_pool_indices):
                gen = self._prefill_state.generator_for_row(
                    i, self._cpu_generator_per_slot[slot]
                )
                draws[i].uniform_(lo, 1.0, generator=gen)
        self._draft_coins[:bs].copy_(draws, non_blocking=True)

    def create_draft_sampler(
        self, *, runtime_states, input_buffers, spec_num_tokens, vocab_map
    ):
        if self.config.max_draft_tokens_per_req not in (1, spec_num_tokens):
            raise ValueError("Ascend proposal and verification widths must match")
        if (
            runtime_states is None
            or runtime_states.draft_probs is None
            or runtime_states.draft_probs.ndim != 3
            or runtime_states.draft_probs.shape[1] != spec_num_tokens
        ):
            raise ValueError(
                "Ascend draft sampling requires a 3-D dense table in draft_probs "
                "matching spec_num_tokens"
            )
        # A prefill worker verifies only one token but still proposes a full block.
        if self._proposal_workspace is None and spec_num_tokens > 1:
            self._init_proposal_buffers(spec_num_tokens)
        return AscendDraftProposalSampler(
            self, runtime_states, input_buffers, vocab_map
        )

    def _gather_sampling_scalars(
        self,
        pool_indices: torch.Tensor,
        *,
        num_tokens_per_req: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        temperatures, top_ks, top_ps, min_ps, _, _ = gather_and_expand_scalars(
            pool_indices,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            min_p=self._min_p_pool,
            n=num_tokens_per_req,
            enable_pdl=False,
        )
        assert min_ps is not None
        return temperatures, top_ks, top_ps, min_ps

    def _filter_probs(
        self,
        scaled_logits: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
    ) -> torch.Tensor:
        probs = fused_topk_topp_renorm(
            scaled_logits,
            top_ks.to(torch.int32),
            top_ps.float(),
        )
        return min_p_renorm_prob(probs, min_ps.float())

    def _sampling_probs(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
    ) -> torch.Tensor:
        scaled_logits = logits.float() / temperatures.float().unsqueeze(-1)
        return self._filter_probs(scaled_logits, top_ks, top_ps, min_ps)

    @staticmethod
    def _materialize_3d_logits(logits_output: LogitsProcessorOutput) -> torch.Tensor:
        raw_logits = logits_output.next_token_logits
        if raw_logits.ndim == 3:
            vocab = logits_output.untransposed_vocab_size
            raw_logits = raw_logits.reshape(raw_logits.shape[0], -1)
            if vocab is not None and vocab < raw_logits.shape[1]:
                raw_logits = raw_logits[:, :vocab].contiguous()
            logits_output.next_token_logits = raw_logits
            logits_output.untransposed_vocab_size = None
        return raw_logits

    def _prepare_fallback_logits(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        pending_audit,
        vocab_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        raw_logits = self._materialize_3d_logits(logits_output)
        if pending_audit is not None:
            pending_audit[0]._audit_logits_eager(logits_output, pending_audit[1])
            raw_logits = logits_output.next_token_logits
        if vocab_mask is not None:
            logits = raw_logits.float()
            sampling_info.apply_vocab_mask(logits=logits, vocab_mask=vocab_mask)
            return logits
        return raw_logits

    def _prepare_probs(
        self,
        logits: torch.Tensor,
        pool_indices: torch.Tensor,
        candidates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scaled_logits = prepare_sampling_scores(
            logits,
            pool_indices,
            self._counts,
            self._logit_bias,
            self._rep_pen_pool,
            self._freq_pen_pool,
            self._pres_pen_pool,
            self._temperature_pool,
            candidates,
        )
        width = candidates.shape[1] if candidates is not None else 1
        _, top_ks, top_ps, min_ps = self._gather_sampling_scalars(
            pool_indices,
            num_tokens_per_req=width,
        )
        return self._filter_probs(scaled_logits, top_ks, top_ps, min_ps)

    @staticmethod
    def _accepted_prefix_mask(
        accept_length: torch.Tensor,
        num_tokens_per_req: int,
    ) -> torch.Tensor:
        positions = torch.arange(
            num_tokens_per_req,
            dtype=accept_length.dtype,
            device=accept_length.device,
        )
        return positions.unsqueeze(0) < accept_length.unsqueeze(1)

    def _accumulate_accepted_prefix(
        self,
        pool_indices: torch.Tensor,
        predict: torch.Tensor,
        accept_length: torch.Tensor,
        num_tokens_per_req: int,
    ) -> None:
        tokens = predict.view(-1, num_tokens_per_req)
        valid = self._accepted_prefix_mask(accept_length, num_tokens_per_req)
        expanded_pool_indices = (
            pool_indices.unsqueeze(1).expand(-1, num_tokens_per_req).reshape(-1)
        )
        self._accumulate_counts(
            expanded_pool_indices,
            tokens.reshape(-1),
            valid.reshape(-1).to(torch.int32),
        )

    @nvtx_range("sampling:sample", color="yellow")
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            isinstance(logits_output, DeferredLogitsOutput)
            and logits_output.next_token_logits is None
        ):
            logits_output.materialize()
        # The executor's NanGuard audits and sanitizes these logits before
        # sampling; flush any deferred audit eagerly on the fallback sample path.
        pending_audit = NanGuard.consume_deferred_logits_audit(logits_output)
        pool_indices = sampling_info.req_pool_indices
        logits = self._prepare_fallback_logits(
            logits_output, sampling_info, pending_audit, sampling_info.vocab_mask
        )
        probs = self._prepare_probs(logits, pool_indices)

        bs = logits.shape[0]
        row0 = sampling_info.batch_row_offset
        sampled = self._predict_buf[:bs]
        sample_from_probs(
            probs,
            self._coins_buf[row0 : row0 + bs, 0],
            self._sampling_workspace,
            out=sampled,
        )
        lengths = self._accept_length_buf[:bs]
        lengths.fill_(1)
        self.maybe_broadcast(sampled)

        if self.config.enable_output_logprobs:
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits, sampled.long(), logprob_order=self.config.logprob_order
            )
        self._accumulate_counts(
            pool_indices,
            sampled,
            self._sample_count_weights[row0 : row0 + bs],
        )
        return sampled, lengths

    def _consume_remote_anchor(
        self, sampling_info: SamplingBatchInfo, candidates: torch.Tensor
    ) -> None:
        if self._pending_remote_anchor is not None:
            # Column zero came from Prefill on first use. Later anchors are
            # already in the emitted prefix. Keep all TP replicas in sync.
            slots = sampling_info.req_pool_indices.long()
            pending = self._pending_remote_anchor.index_select(0, slots)
            anchors = candidates[:, 0].long().clamp(0, self.config.vocab_size - 1)
            self._accumulate_counts(slots, anchors, pending)
            self._pending_remote_anchor.index_fill_(0, slots, 0)

    def _verification_coins(
        self, info: SamplingBatchInfo, bs: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return acceptance draws and independent residual or bonus draws."""
        if self.config.sampling_stream == "per-request" and width > 1:
            if bs <= 0:
                empty = self._coins_buf.new_empty((0, width))
                return empty, empty.new_empty((0,))
            if info.valid_cache_lengths is None:
                raise ValueError("Ascend chain verification requires cache frontiers")
            slots = info.req_pool_indices.long()
            positions = info.valid_cache_lengths.index_select(0, slots).long().add_(1)
            if info.extend_lengths is not None:
                lengths = info.extend_lengths
                positions[: lengths.numel()].add_(lengths - 1)
            positions.masked_fill_(slots == 0, 0)
            # Allocate contiguous rows because _coins_buf is a strided slice of _coins_packed.
            coins = self._coins_buf.new_empty((bs, width))
            final = coins.new_empty((bs,))
            chain_verify_coins(
                torch.arange(bs, device=slots.device),
                self._seed_pool.index_select(0, slots),
                positions,
                coins=coins,
                final_coins=final,
            )
            return coins, final
        rows = slice(info.batch_row_offset, info.batch_row_offset + bs)
        return self._coins_buf[rows, :width], self._final_coins_buf[rows]

    def _validate_chain_inputs(
        self, sampling_info: SamplingBatchInfo, width: int
    ) -> None:
        if sampling_info.draft_q is None:
            self._validate_draft_probs(sampling_info.draft_probs, width)
        if width > 1 and (
            sampling_info.temperatures is not None
            or sampling_info.top_ks is not None
            or sampling_info.top_ps is not None
            or sampling_info.min_ps is not None
        ):
            raise NotImplementedError(
                "Ascend verify requires pooled sampling parameters, explicit overrides are unsupported"
            )

    def _try_deferred_verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        allow_fused: bool,
        query_start_loc: torch.Tensor | None = None,
        deferred_remote_anchor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            not isinstance(logits_output, DeferredLogitsOutput)
            or logits_output.next_token_logits is not None
        ):
            if deferred_remote_anchor:
                self._consume_remote_anchor(sampling_info, candidates)
            return None
        if allow_fused:
            logits_output._deferred_counts_applied = False
            logits_output._deferred_remote_anchor_consumed = False
            result = logits_output.verify_deferred(
                self,
                sampling_info,
                candidates,
                query_start_loc=query_start_loc,
            )
            if result is not None:
                if logits_output._deferred_nan_audit is not None:
                    raise RuntimeError(
                        "verify_deferred returned fused outputs without consuming "
                        "deferred NaN audit"
                    )
                if (
                    deferred_remote_anchor
                    and not logits_output._deferred_remote_anchor_consumed
                ):
                    raise RuntimeError(
                        "verify_deferred promised remote-anchor consumption without "
                        "setting _deferred_remote_anchor_consumed"
                    )
                if (
                    logits_output._deferred_counts_applied
                    and self._tp_pg is not None
                ):
                    raise RuntimeError(
                        "verify_deferred cannot skip host count accumulation when "
                        "TP sync broadcast is enabled"
                    )
                predict, accept_length = result
                self.maybe_broadcast(predict, accept_length)
                if not logits_output._deferred_counts_applied:
                    width = candidates.shape[1]
                    tokens = predict.view(-1, width)
                    valid = self._accepted_prefix_mask(accept_length, width)
                    # Zero rejected tail columns so OOV checks and count indexing never see stale IDs.
                    tokens.copy_(torch.where(valid, tokens, 0))
                    self._accumulate_accepted_prefix(
                        sampling_info.req_pool_indices,
                        predict,
                        accept_length,
                        width,
                    )
                return predict, accept_length
        if (
            deferred_remote_anchor
            and not logits_output._deferred_remote_anchor_consumed
        ):
            self._consume_remote_anchor(sampling_info, candidates)
        if logits_output.next_token_logits is None:
            logits_output.materialize()
        return None

    def _verify_proposals(
        self,
        info: SamplingBatchInfo,
        slots: torch.Tensor,
        ids: torch.Tensor,
        probs: torch.Tensor,
        coins: torch.Tensor,
        final_coins: torch.Tensor,
        predict: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        """Chain rejection. Only the first rejected row needs a dense residual."""
        bs, width, vocab = probs.shape
        rows = torch.arange(bs, device=probs.device)
        cols = torch.arange(width, device=probs.device)
        slots = slots.long()
        tokens = ids[:, 1:].long()
        in_vocab = (tokens >= 0) & (tokens < vocab)
        safe_tokens = tokens.clamp(0, vocab - 1)
        p = probs[:, :-1].gather(2, safe_tokens.unsqueeze(-1)).squeeze(-1)
        # Built-in Ascend drafters record dense rows. External callers can
        # supply selector lanes directly without changing the draft allocation.
        sparse = info.draft_q
        if sparse is None:
            table = info.draft_probs
            q = table[slots[:, None], cols[:-1], safe_tokens]
            valid = in_vocab & (q <= DRAFT_REJECT_THRESHOLD)
        else:
            # An unrecorded lane stops the chain even if the replacement matches.
            node = sparse.slot.index_select(0, slots)[:, 1:].long()
            pos = sparse.pos.index_select(0, slots)[:, 1:].long()
            nodes, lanes = sparse.q.shape[1:]
            valid = in_vocab & (node >= 0) & (node < nodes) & (pos >= 0) & (pos < lanes)
            node = node.clamp(0, nodes - 1)
            index = (slots[:, None], node, pos.clamp(0, lanes - 1))
            valid &= sparse.q_ids[index] == tokens
            q = sparse.q[index]

        accepted = valid & (q > 0) & (coins[:, :-1] * q < p)

        stop = torch.where(accepted, width - 1, cols[:-1]).amin(1)
        target = probs[rows, stop]
        step = stop.clamp_max(width - 2)
        recorded = (stop < width - 1) & valid[rows, step]
        if sparse is None:
            rejected = table[slots, stop]
        else:
            rejected_node = node[rows, step]
            cand_ids = sparse.q_ids[slots, rejected_node].long()
            cand_q = sparse.q[slots, rejected_node]
            cand_ok = (cand_ids >= 0) & (cand_ids < vocab)
            rejected = torch.zeros_like(target).scatter_add_(
                1, cand_ids.clamp(0, vocab - 1), torch.where(cand_ok, cand_q, 0.0)
            )
        residual = (target - rejected).clamp_min_(0)
        mass = residual.sum(1, keepdim=True)
        dist = torch.where(
            recorded[:, None] & (mass > 0), residual / mass.clamp_min(1e-38), target
        )
        if final_coins.ndim == 2:
            # Position-seeded backends supply one draw per possible stopping point.
            final_coins = final_coins[rows, stop]
        final = sample_from_probs(dist, final_coins, self._sampling_workspace)
        out = predict.view(bs, width)
        # Counts and OOV checks index every column, including the rejected tail.
        out[:, :-1].copy_(torch.where(cols[:-1] < stop[:, None], ids[:, 1:], 0))
        out[:, -1].zero_()
        out.copy_(torch.where(cols == stop[:, None], final[:, None], out))
        lengths.copy_(stop + 1)
        indices.copy_(
            torch.where(cols <= stop[:, None], rows[:, None] * width + cols, -1)
        )

    @nvtx_range("sampling:verify", color="yellow")
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_start_loc is not None:
            return self._verify_packed(
                logits_output,
                sampling_info,
                candidates,
                tree=tree,
                query_start_loc=query_start_loc,
            )
        if tree is not None:
            raise NotImplementedError("Ascend sampling supports chain verify only")
        if sampling_info.draft_q is not None and sampling_info.draft_probs is not None:
            raise ValueError("Expected exactly one draft distribution")
        effective_bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]
        self._validate_chain_inputs(sampling_info, num_tokens_per_req)
        vocab_mask = sampling_info.vocab_mask
        if (
            isinstance(logits_output, DeferredLogitsOutput)
            and logits_output.next_token_logits is None
            and logits_output.logits_layout_plan is not None
        ):
            logits_output.materialize()
        logits_layout_plan = logits_output.logits_layout_plan
        dp_sampling = logits_layout_plan is not None

        if dp_sampling:
            if self._dp_comm is None:
                raise RuntimeError("DP sampling communication was not configured")
            pad_bs = logits_layout_plan.bucket_bs
            if logits_layout_plan.effective_bs != effective_bs:
                raise RuntimeError(
                    f"DP sampling effective_bs={logits_layout_plan.effective_bs} "
                    f"does not match candidate batch size {effective_bs}"
                )
            if (
                pad_bs < effective_bs
                or pad_bs > self._dp_max_pad_bs
                or pad_bs % self._dp_tp_size != 0
            ):
                raise RuntimeError(
                    f"invalid DP sampling pad_bs={pad_bs}, "
                    f"effective_bs={effective_bs}, tp_size={self._dp_tp_size}"
                )
            local_bs = pad_bs // self._dp_tp_size
            shard = slice(self._dp_rank * local_bs, (self._dp_rank + 1) * local_bs)
            if pad_bs > effective_bs:
                candidates_local = torch.nn.functional.pad(
                    candidates, (0, 0, 0, pad_bs - effective_bs)
                )[shard]
                pool_indices_local = torch.nn.functional.pad(
                    sampling_info.req_pool_indices, (0, pad_bs - effective_bs)
                )[shard]
            else:
                candidates_local = candidates[shard]
                pool_indices_local = sampling_info.req_pool_indices[shard]
            vocab_mask = slice_dp_vocab_mask(
                vocab_mask,
                full_bs=effective_bs,
                pad_bs=pad_bs,
                num_tokens_per_req=num_tokens_per_req,
                shard=shard,
            )
            if self.config.sampling_stream == "per-request" and num_tokens_per_req > 1:
                extend_lengths = sampling_info.extend_lengths
                if extend_lengths is not None:
                    start = shard.start or 0
                    end = min(
                        extend_lengths.numel(), shard.stop or extend_lengths.numel()
                    )
                    extend_lengths = extend_lengths[start:end] if start < end else None
                local_info = dataclasses.replace(
                    sampling_info,
                    req_pool_indices=pool_indices_local,
                    extend_lengths=extend_lengths,
                )
                coins, final_coins = self._verification_coins(
                    local_info, local_bs, num_tokens_per_req
                )
            else:
                coins = self._coins_buf[shard, :num_tokens_per_req]
                final_coins = self._final_coins_buf[shard]
            if (
                self._predict_local_buf is None
                or self._accept_index_local_buf is None
                or self._accept_length_local_buf is None
            ):
                raise RuntimeError("DP sampling verify buffers are not initialized")
            predict_local = self._predict_local_buf[: local_bs * num_tokens_per_req]
            accept_index_local = self._accept_index_local_buf[
                : local_bs * num_tokens_per_req
            ].view(local_bs, num_tokens_per_req)
            accept_length_local = self._accept_length_local_buf[:local_bs]
        else:
            pad_bs = effective_bs
            local_bs = effective_bs
            candidates_local = candidates
            pool_indices_local = sampling_info.req_pool_indices
            coins = final_coins = None
            predict_local = self._predict_buf[: local_bs * num_tokens_per_req]
            accept_index_local = self._accept_index_buf[
                : local_bs * num_tokens_per_req
            ].view(local_bs, num_tokens_per_req)
            accept_length_local = self._accept_length_buf[:local_bs]

        allow_fused = (
            num_tokens_per_req > 1
            and not dp_sampling
            and not self.config.enable_output_logprobs
            and vocab_mask is None
            and logits_output.input_token_logprobs is None
        )
        defer_remote_anchor = (
            allow_fused
            and self._pending_remote_anchor is not None
            and isinstance(logits_output, DeferredLogitsOutput)
            and logits_output.next_token_logits is None
            and logits_output.can_consume_remote_anchor_in_deferred_verify(
                self, sampling_info, candidates
            )
        )
        if not defer_remote_anchor:
            self._consume_remote_anchor(sampling_info, candidates)
        deferred = self._try_deferred_verify(
            logits_output,
            sampling_info,
            candidates,
            allow_fused=allow_fused,
            deferred_remote_anchor=defer_remote_anchor,
        )
        if deferred is not None:
            return deferred
        if not dp_sampling:
            coins, final_coins = self._verification_coins(
                sampling_info, local_bs, num_tokens_per_req
            )

        pending_audit = NanGuard.consume_deferred_logits_audit(logits_output)
        raw_logits = logits_output.next_token_logits
        expected_rows = local_bs * num_tokens_per_req
        if raw_logits.shape[0] != expected_rows:
            raise RuntimeError(
                f"sampling logits rows {raw_logits.shape[0]} != expected {expected_rows}"
            )
        candidates_i32 = (
            candidates_local
            if candidates_local.dtype == torch.int32
            else candidates_local.to(torch.int32)
        )

        # The fused operator has no input for the proposal distribution.
        can_mega_verify = (
            num_tokens_per_req == 1
            and not self.config.enable_output_logprobs
            and vocab_mask is None
            and logits_output.input_token_logprobs is None
            and expected_rows > 0
            and raw_logits.device.type == "npu"
            and raw_logits.dtype in (torch.bfloat16, torch.float32)
            and raw_logits.ndim in (2, 3)
            and raw_logits.stride(-1) == 1
            and self._sampling_workspace.mega_scratch is not None
            and expected_rows * 8 <= self._sampling_workspace.mega_scratch.numel()
            and has_mega_verify_sampling()
        )
        if can_mega_verify:
            do_deferred = pending_audit is not None
            audit_flags = pending_audit[0].flags if do_deferred else None
            fuse_counts = (not dp_sampling) and (self._tp_pg is None)
            eff_vocab = logits_output.untransposed_vocab_size
            if eff_vocab is None:
                eff_vocab = (
                    raw_logits.shape[1]
                    if raw_logits.ndim == 2
                    else raw_logits.shape[1] * raw_logits.shape[2]
                )
            mega_verify_sampling(
                predict_local,
                accept_index_local,
                accept_length_local,
                raw_logits,
                pool_indices_local,
                self._counts,
                self._logit_bias,
                self._rep_pen_pool,
                self._freq_pen_pool,
                self._pres_pen_pool,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._min_p_pool,
                candidates_i32,
                coins,
                final_coins,
                self._sampling_workspace,
                has_bias=self._has_logit_bias,
                nan_flags=audit_flags,
                vocab_size=eff_vocab,
                threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                sanitize_nan_inf=do_deferred,
                audit_nan=do_deferred and (logits_layout_plan is None),
                add_one_to_accept_length=True,
                accumulate_counts=fuse_counts,
            )
            if dp_sampling:
                self._dp_comm.prepare_verify_outputs(raw_logits.dtype)
                predict_full, _, accept_length_full = (
                    self._dp_comm.gather_verify_outputs(
                        predict_local=predict_local.view(local_bs, num_tokens_per_req),
                        accept_index_local=accept_index_local,
                        accept_length_local=accept_length_local,
                        pad_bs=pad_bs,
                    )
                )
                predict = predict_full[:effective_bs].reshape(-1)
                accept_length = accept_length_full[:effective_bs]
                self._accumulate_accepted_prefix(
                    sampling_info.req_pool_indices,
                    predict,
                    accept_length,
                    num_tokens_per_req,
                )
                return predict, accept_length
            predict = predict_local
            accept_length = accept_length_local
            if not fuse_counts:
                self.maybe_broadcast(predict, accept_index_local, accept_length)
                self._accumulate_accepted_prefix(
                    pool_indices_local,
                    predict,
                    accept_length,
                    num_tokens_per_req,
                )
            return predict, accept_length

        logits = self._prepare_fallback_logits(
            logits_output, sampling_info, pending_audit, vocab_mask
        )
        accept_index_local.fill_(-1)
        target_probs = self._prepare_probs(
            logits,
            pool_indices_local,
            candidates=candidates_i32,
        ).view(local_bs, num_tokens_per_req, -1)
        if num_tokens_per_req > 1:
            self._verify_proposals(
                sampling_info,
                pool_indices_local,
                candidates_i32,
                target_probs,
                coins,
                final_coins,
                predict_local,
                accept_index_local,
                accept_length_local,
            )
        else:
            chain_speculative_sampling_target_only(
                predict_local,
                accept_index_local,
                accept_length_local,
                candidates_i32,
                coins,
                final_coins,
                target_probs,
                self._sampling_workspace,
                threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
            )
            accept_length_local += 1
        if self.config.enable_output_logprobs and num_tokens_per_req > 1:
            emitted = self._accepted_prefix_mask(
                accept_length_local, num_tokens_per_req
            )
            predictions = predict_local.view(local_bs, num_tokens_per_req)
            predictions.copy_(
                torch.where(emitted, predictions, target_probs.argmax(-1))
            )

        logprobs_local = None
        if self.config.enable_output_logprobs and dp_sampling:
            logprobs_local = gather_token_logprobs(
                logits,
                predict_local.long(),
                logprob_order=self.config.logprob_order,
            ).view(local_bs, num_tokens_per_req)

        if dp_sampling:
            self._dp_comm.prepare_verify_outputs(logits_output.next_token_logits.dtype)
            predict_full, _, accept_length_full = self._dp_comm.gather_verify_outputs(
                predict_local=predict_local.view(local_bs, num_tokens_per_req),
                accept_index_local=accept_index_local,
                accept_length_local=accept_length_local,
                pad_bs=pad_bs,
            )
            predict = predict_full[:effective_bs].reshape(-1)
            accept_length = accept_length_full[:effective_bs]
            if logprobs_local is not None:
                logits_output.next_token_logprobs = (
                    self._dp_comm.gather_verify_logprobs(logprobs_local, pad_bs=pad_bs)[
                        :effective_bs
                    ].reshape(-1)
                )
            count_pool_indices = sampling_info.req_pool_indices
        else:
            predict = predict_local
            accept_length = accept_length_local
            self.maybe_broadcast(predict, accept_index_local, accept_length)
            if self.config.enable_output_logprobs:
                # Replicated TP agrees on the token before scoring it. Compute
                # the same logprob once, for the token the caller receives.
                logits_output.next_token_logprobs = gather_token_logprobs(
                    logits,
                    predict.long(),
                    logprob_order=self.config.logprob_order,
                    scores=logits_output.logprob_scores if vocab_mask is None else None,
                )
            count_pool_indices = pool_indices_local

        self._accumulate_accepted_prefix(
            count_pool_indices,
            predict,
            accept_length,
            num_tokens_per_req,
        )
        return predict, accept_length

    def _verify_packed(
        self, logits_output, sampling_info, candidates, *, tree, query_start_loc
    ):
        from tokenspeed.runtime.sampling.ascend_packed_verify import verify_packed_chain

        if tree is not None:
            raise ValueError("Packed Ascend verify requires a chain")
        if logits_output.logits_layout_plan is not None:
            raise NotImplementedError(
                "Packed Ascend logits DP exchange is not yet implemented"
            )
        batch, width = candidates.shape
        if sampling_info.draft_q is not None:
            raise ValueError("Packed Ascend verify requires a dense chain verifier")
        recorded = self._validate_draft_probs(sampling_info.draft_probs, width)
        self._validate_chain_inputs(sampling_info, width)
        allow_fused = (
            width > 1
            and not self.config.enable_output_logprobs
            and sampling_info.vocab_mask is None
            and logits_output.input_token_logprobs is None
        )
        defer_remote_anchor = (
            allow_fused
            and self._pending_remote_anchor is not None
            and isinstance(logits_output, DeferredLogitsOutput)
            and logits_output.next_token_logits is None
            and logits_output.can_consume_remote_anchor_in_deferred_verify(
                self, sampling_info, candidates, query_start_loc=query_start_loc
            )
        )
        if not defer_remote_anchor:
            self._consume_remote_anchor(sampling_info, candidates)
        deferred = self._try_deferred_verify(
            logits_output,
            sampling_info,
            candidates,
            allow_fused=allow_fused,
            query_start_loc=query_start_loc,
            deferred_remote_anchor=defer_remote_anchor,
        )
        if deferred is not None:
            return deferred
        rows = torch.arange(
            logits_output.next_token_logits.shape[0], device=candidates.device
        )
        owners = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp_max(
            batch - 1
        )
        slots = sampling_info.req_pool_indices
        # Each packed row retains its request's filters. Prefix penalties need
        # original local candidate coordinates before they can be admitted.
        pending = NanGuard.consume_deferred_logits_audit(logits_output)
        logits = self._prepare_fallback_logits(
            logits_output, sampling_info, pending, sampling_info.vocab_mask
        )
        temperatures, top_ks, top_ps, min_ps = self._gather_sampling_scalars(slots)
        probs = self._sampling_probs(
            logits, temperatures[owners], top_ks[owners], top_ps[owners], min_ps[owners]
        )
        coins, final_coins = self._verification_coins(sampling_info, batch, width)
        predict, lengths = verify_packed_chain(
            probs,
            candidates,
            query_start_loc,
            coins,
            final_coins,
            self._sampling_workspace,
            draft_probs=recorded,
            draft_pool_indices=slots,
        )
        predict_out = self._predict_buf[: batch * width]
        lengths_out = self._accept_length_buf[:batch]
        predict_out.copy_(predict)
        lengths_out.copy_(lengths)
        self.broadcast_verify_outputs()
        self._accumulate_accepted_prefix(slots, predict_out, lengths_out, width)
        return predict_out, lengths_out


class AscendDraftProposalSampler:
    """Sample a chain step or block in draft space and record q in target space."""

    def __init__(self, backend, runtime_states, input_buffers, vocab_map):
        self._draft_op = resolve_draft_writer()
        self._backend = backend
        self._states = runtime_states
        self._draft_probs = runtime_states.draft_probs
        if self._draft_probs.shape[-1] != runtime_states.vocab_size:
            raise ValueError(
                "Ascend chain verification requires full-vocabulary draft distributions"
            )
        self._vocab_map = (
            None
            if vocab_map is None
            else vocab_map.to(self._draft_probs.device, torch.long)
        )
        self._sentinel = runtime_states.draft_probs_sentinel
        self._seq_lens_buf = input_buffers.seq_lens_buf
        self._req_pool_indices_buf = input_buffers.req_pool_indices_buf
        self._state_write_req_pool_indices_buf = (
            input_buffers.state_write_req_pool_indices_buf
        )

    def prepare_round(self, accept_lengths, *, num_extends):
        """Key each proposal round by the accepted frontier when per-request."""
        if self._backend.config.sampling_stream != "per-request":
            return
        bs = accept_lengths.numel()
        if not bs:
            return
        slots = self._req_pool_indices_buf[:bs].long()
        positions = self._states.valid_cache_lengths.index_select(0, slots).long()
        positions.add_(accept_lengths)
        if num_extends > 0:
            positions[:num_extends].copy_(self._seq_lens_buf[:num_extends])
        seeds = self._backend._seed_pool.index_select(0, slots) ^ _DRAFT_SEED_DOMAIN
        draws = self._backend._draft_coins[:bs]
        chain_verify_coins(
            torch.arange(bs, device=slots.device),
            seeds,
            positions,
            coins=draws,
            final_coins=draws.new_empty((bs,)),
        )

    def propose(self, logits, *, step, bias=None, out=None, next_embedding=None):
        if logits.ndim not in (2, 3):
            raise ValueError("draft logits must have shape [B, V] or [S, B, V]")
        single = logits.ndim == 2
        bs, vocab = logits.shape[-2:]
        steps = 1 if single else logits.shape[0]
        if step < 0 or steps < 1 or step + steps >= self._draft_probs.shape[1]:
            raise ValueError("draft proposals must precede the bonus column")
        if self._vocab_map is None:
            if vocab != self._draft_probs.shape[-1]:
                raise ValueError("draft logits must cover the target vocabulary")
        elif self._vocab_map.shape != (vocab,):
            raise ValueError("expected one target token per draft column")
        if single and out is None:
            out = torch.empty(bs, dtype=torch.int32, device=logits.device)
        if out is None or out.shape != ((bs,) if single else (bs, steps)):
            raise ValueError("draft output shape must match the proposal rows")
        if not single and next_embedding is not None:
            raise ValueError(
                "only a single proposal step can update the next embedding"
            )
        if not bs:
            return out
        columns = out.unsqueeze(-1) if single else out
        if bias is not None:
            logits = (logits.float() + bias.float()).to(logits.dtype)
        read = self._req_pool_indices_buf[:bs].long()
        write = self._state_write_req_pool_indices_buf[:bs].long()
        temperature = self._backend._temperature_pool.index_select(0, read)
        greedy = (self._backend._top_k_pool.index_select(0, read) == 1) | (
            temperature <= 0
        )
        scores = logits.float().reshape(steps, bs, vocab)
        # Scaling a finite greedy logit by 1e8 can overflow before softmax.
        denom = torch.where(greedy, 1.0, temperature.clamp_min(1e-8))
        q = (scores / denom[None, :, None]).softmax(-1)
        # Keep the native writer on its invalid-row path when softmax is non-finite.
        peak = q.amax(-1)
        valid = torch.isfinite(peak) & (peak > 0)
        forced = torch.where(greedy[None, :] & valid, scores.argmax(-1).int(), -1)
        coins = self._backend._draft_coins[:bs, step : step + steps]
        # The direct writer copies q without remapping and writes adjacent int32 IDs.
        if (
            self._draft_op is None
            or self._vocab_map is not None
            or columns.dtype != torch.int32
            or columns.stride(1) != 1
        ):
            self._sample_unfused(q, coins, forced, valid, write, columns, step)
        else:
            self._draft_op(
                q,
                coins,
                forced,
                write,
                self._draft_probs,
                columns,
                step,
                self._sentinel,
            )
        if next_embedding is not None:
            table, dest = next_embedding
            dest.copy_(table.index_select(0, out.long().clamp(0, table.shape[0] - 1)))
        # EAGLE consumes draft IDs locally but hands target IDs to the verifier.
        if self._vocab_map is not None:
            columns = self._vocab_map[columns.long()]
        # PD checks the sampled token against the corresponding probability row.
        # Padding shares the reserved write slot and must leave both unchanged.
        ids = torch.where(
            (write != self._draft_probs.shape[0] - 1)[:, None],
            columns,
            self._states.draft_sample_ids[-1, step : step + steps],
        )
        self._states.record_draft_samples(write, ids, step=step)
        return out

    def _sample_unfused(self, q, coins, forced, valid, slots, out, step):
        """Sample first when the direct writer cannot store the desired layout."""
        steps, bs, vocab = q.shape
        drawn = sample_from_probs(
            q.view(-1, vocab),
            coins.t().contiguous().view(-1),
            self._backend._proposal_workspace,
        ).view(steps, bs)
        greedy = forced >= 0
        ids = torch.where(valid, torch.where(greedy, forced, drawn), 0)
        out.copy_(ids.t())
        one_hot = torch.zeros_like(q).scatter_(
            2, forced.clamp_min(0).long().unsqueeze(-1), 1.0
        )
        recorded = torch.where(greedy[..., None], one_hot, q)
        if self._vocab_map is not None:
            full = recorded.new_zeros((steps, bs, self._draft_probs.shape[-1]))
            full.scatter_(-1, self._vocab_map.expand_as(recorded), recorded)
            recorded = full
        # Invalid logits must never become a valid point mass, even for greedy rows.
        recorded = torch.where(valid[..., None], recorded, self._sentinel)
        table = self._draft_probs[:, step : step + steps]
        # All padded rows share the final slot. Preserve its original contents.
        table[slots] = torch.where(
            (slots != table.shape[0] - 1)[:, None, None],
            recorded.transpose(0, 1),
            table[-1],
        )
