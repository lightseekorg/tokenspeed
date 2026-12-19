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

import os
from typing import TYPE_CHECKING

import msgspec
import torch
from tokenspeed_kernel.ops.sampling.ascend import (
    SamplingWorkspace,
    chain_speculative_sampling_target_only,
    fused_topk_topp_renorm,
    has_mega_verify_sampling,
    mega_verify_sampling,
    min_p_renorm_prob,
    prepare_sampling_scores,
    sample_from_probs,
)
from tokenspeed_kernel.ops.sampling.triton import gather_and_expand_scalars

from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.sampling.backends.base import (
    SPECULATIVE_ACCEPT_THRESHOLD_ACC,
    SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.full_base import FullSamplingBackendBase
from tokenspeed.runtime.sampling.dp_sampling_config import slice_dp_vocab_mask
from tokenspeed.runtime.sampling.sampling_params import _TOP_K_DISABLED
from tokenspeed.runtime.sampling.utils import coin_eps, gather_token_logprobs
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch


class AscendFullSamplingBackend(FullSamplingBackendBase):
    """Ascend sampler with full parameter and Batch-DP verify support.

    Random coins are populated by :class:`PooledSamplingBackend` outside the
    captured graph. The current correctness path materializes dense FP32
    probabilities; compact finite-top-k kernels can replace `_sampling_probs`
    without changing backend state or DP communication.
    """

    # A registered backend must implement fixed-width rejection as well:
    # native tiers and the first decode after prefill can run at full width.
    supports_dense_chain_verify = False
    supports_packed_verify = True
    supports_packed_verify_filters = True
    supports_packed_verify_output_logprobs = False

    def cuda_graph_capture_variants(self, num_tokens_per_req):
        from tokenspeed.runtime.utils.env import global_server_args_dict

        if (
            global_server_args_dict["enable_adaptive_verify"]
            and os.environ.get("TOKENSPEED_VERIFY_DIAG_PACKED_FULL") == "1"
        ):
            return ("default", "packed_full")
        return ("default",)

    def prepare_capture_variant(self, bs, num_tokens_per_req, variant):
        return super().prepare_capture_variant(
            bs, num_tokens_per_req, "default" if variant == "packed_full" else variant
        )

    def packed_verify_kinds(self):
        return (
            frozenset(("dense",)) if self.supports_dense_chain_verify else frozenset()
        )

    def packed_profile_variants(self, verify_width):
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

    def _prepare_step_hook(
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
        if candidates.shape[1] > 1:
            raise NotImplementedError(
                "ascend_full has no chain verifier that reads draft probabilities"
            )
        effective_bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]
        vocab_mask = sampling_info.vocab_mask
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
            row0 = sampling_info.batch_row_offset
            coins = self._coins_buf[row0 : row0 + local_bs, :num_tokens_per_req]
            final_coins = self._final_coins_buf[row0 : row0 + local_bs]
            predict_local = self._predict_buf[: local_bs * num_tokens_per_req]
            accept_index_local = self._accept_index_buf[
                : local_bs * num_tokens_per_req
            ].view(local_bs, num_tokens_per_req)
            accept_length_local = self._accept_length_buf[:local_bs]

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
        can_mega_verify = (
            not self.config.enable_output_logprobs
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
        if sampling_info.draft_q is not None or not self.supports_dense_chain_verify:
            raise ValueError("Packed Ascend verify requires a dense chain verifier")
        recorded = self._validate_draft_probs(sampling_info.draft_probs, width)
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
        row0 = sampling_info.batch_row_offset
        predict, lengths = verify_packed_chain(
            probs,
            candidates,
            query_start_loc,
            self._coins_buf[row0 : row0 + batch, :width],
            self._final_coins_buf[row0 : row0 + batch],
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
