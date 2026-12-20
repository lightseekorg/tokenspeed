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

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import torch
from tokenspeed_kernel.ops.sampling.ascend import (
    SamplingWorkspace,
    accumulate_accepted_prefix_npu,
    chain_speculative_sampling_target_only,
    fused_topk_topp_renorm,
    has_mega_verify_and_post,
    has_mega_verify_sampling,
    mega_verify_and_post,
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
        self._max_pad_bs = max_pad_bs
        self._coins_packed = torch.full(
            (max_pad_bs, max_n + 1), 0.5, dtype=torch.float32, device=config.device
        )
        self._coins_buf = self._coins_packed[:, :max_n]
        self._final_coins_buf = self._coins_packed[:, max_n]
        self._output_pack_buf = torch.zeros(
            (self._predict_max + 3 * max_pad_bs,),
            dtype=torch.int32,
            device=config.device,
        )
        self._predict_buf = self._output_pack_buf[: self._predict_max]
        self._accept_length_buf = self._output_pack_buf[
            self._predict_max : self._predict_max + max_pad_bs
        ]
        self._request_ends_pack_buf = self._output_pack_buf[
            self._predict_max + max_pad_bs : self._predict_max + 2 * max_pad_bs
        ]
        self._nan_flags_pack_buf = self._output_pack_buf[
            self._predict_max + 2 * max_pad_bs : self._predict_max + 3 * max_pad_bs
        ]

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

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        self._all_greedy_step = bool(sampling_params_list) and all(
            int(sp.top_k) == 1 or 0.0 <= float(sp.temperature) < 1e-5
            for sp in sampling_params_list
        )
        try:
            super().prepare_step(
                admission_ids,
                request_pool_indices,
                sampling_params_list,
                num_tokens_per_req=num_tokens_per_req,
            )
        except Exception:
            self._all_greedy_step = False
            raise

    def prepare_capture(self, bs: int, num_tokens_per_req: int = 1) -> None:
        self._all_greedy_step = False
        super().prepare_capture(bs, num_tokens_per_req=num_tokens_per_req)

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
            self._all_greedy_step = False
            self._fill_capture_coins(bs, n, lo)
            return
        if getattr(self, "_all_greedy_step", False):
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
        self._defer_verify_counts = False
        self._deferred_verify_counts: tuple[torch.Tensor, torch.Tensor] | None = None
        self._all_greedy_step = False
        self._last_verify_flags: tuple[bool, bool, bool, bool] = (
            False,
            False,
            False,
            False,
        )

    @property
    def last_verify_flags(self) -> tuple[bool, bool, bool, bool]:
        return getattr(self, "_last_verify_flags", (False, False, False, False))

    def reset_last_verify_flags(self) -> None:
        self._last_verify_flags = (False, False, False, False)

    def set_last_verify_flags(self, flags: tuple[bool, bool, bool, bool]) -> None:
        self._last_verify_flags = flags

    def get_packed_mega_output_d2h(
        self,
        output_tokens: torch.Tensor,
        output_lengths: torch.Tensor,
        bs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """One D2H of packed predict, accept_length, request_ends, and nan_flags."""
        max_pad_bs = getattr(self, "_max_pad_bs", 0)
        if (
            max_pad_bs <= 0
            or output_tokens.data_ptr() != self._output_pack_buf.data_ptr()
            or output_lengths.data_ptr() != self._accept_length_buf.data_ptr()
        ):
            return None
        n_t = output_tokens.numel()
        n_l = output_lengths.numel()
        if bs <= 0 or n_l < bs:
            return None
        end_off = self._predict_max + max_pad_bs
        nan_off = self._predict_max + 2 * max_pad_bs
        size = nan_off + bs
        cpu_pack = torch.empty(size, dtype=torch.int32, pin_memory=True)
        cpu_pack.copy_(self._output_pack_buf[:size], non_blocking=True)
        return (
            cpu_pack[:n_t].view(output_tokens.shape),
            cpu_pack[self._predict_max : self._predict_max + n_l],
            cpu_pack[end_off : end_off + bs],
            cpu_pack[nan_off : nan_off + bs],
        )

    @property
    def supports_mega_verify_and_post(self) -> bool:
        return has_mega_verify_and_post()

    def arm_deferred_verify_counts(self) -> None:
        self._defer_verify_counts = True
        self._deferred_verify_counts = None

    def clear_deferred_verify_counts(self) -> None:
        self._defer_verify_counts = False
        self._deferred_verify_counts = None

    def consume_deferred_verify_counts(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        res = self._deferred_verify_counts
        self._deferred_verify_counts = None
        self._defer_verify_counts = False
        return res

    def has_mega_verify_and_post_for(
        self,
        logits_output: LogitsProcessorOutput,
        bs: int,
        width: int,
        sampling_info: SamplingBatchInfo | None = None,
    ) -> bool:
        raw_logits = logits_output.next_token_logits
        expected_rows = int(bs) * int(width)
        return (
            has_mega_verify_and_post()
            and self._tp_pg is None
            and logits_output.logits_layout_plan is None
            and logits_output.input_token_logprobs is None
            and (sampling_info is None or sampling_info.vocab_mask is None)
            and not self.config.enable_output_logprobs
            and not self.config.enable_output_cumulative_probs
            and expected_rows > 0
            and raw_logits is not None
            and raw_logits.device.type == "npu"
            and raw_logits.dtype in (torch.bfloat16, torch.float32)
            and raw_logits.ndim in (2, 3)
            and raw_logits.stride(-1) == 1
            and self._sampling_workspace.mega_scratch is not None
            and expected_rows * 8 <= self._sampling_workspace.mega_scratch.numel()
        )

    @nvtx_range("sampling:mega_verify_and_post", color="yellow")
    def verify_and_post(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        post_args: dict[str, object],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sampling_info.vocab_mask is not None:
            raise ValueError(
                "AscendFullSamplingBackend.verify_and_post does not support vocab_mask"
            )
        effective_bs = int(candidates.shape[0])
        num_tokens_per_req = int(candidates.shape[1])
        expected_rows = effective_bs * num_tokens_per_req
        raw_logits = logits_output.next_token_logits
        if raw_logits.shape[0] != expected_rows:
            raise RuntimeError(
                f"sampling logits rows {raw_logits.shape[0]} != expected {expected_rows}"
            )
        pool_indices = sampling_info.req_pool_indices
        row0 = sampling_info.batch_row_offset
        coins = self._coins_buf[row0 : row0 + effective_bs, :num_tokens_per_req]
        final_coins = self._final_coins_buf[row0 : row0 + effective_bs]
        predict_local = self._predict_buf[:expected_rows]
        accept_index_local = self._accept_index_buf[:expected_rows].view(
            effective_bs, num_tokens_per_req
        )
        accept_length_local = self._accept_length_buf[:effective_bs]
        candidates_i32 = (
            candidates
            if candidates.dtype == torch.int32
            else candidates.to(torch.int32)
        )
        pack_d2h_meta = bool(post_args.get("pack_d2h_meta", False)) and (
            getattr(self, "_request_ends_pack_buf", None) is not None
            and getattr(self, "_nan_flags_pack_buf", None) is not None
        )
        request_ends_arg = (
            self._request_ends_pack_buf[:effective_bs]
            if pack_d2h_meta
            else post_args.get("request_ends")
        )
        pending_audit = NanGuard.consume_deferred_logits_audit(logits_output)
        do_deferred = pending_audit is not None
        post_nan_flags = post_args.get("nan_flags")
        if pack_d2h_meta and (do_deferred or post_nan_flags is None):
            audit_flags = self._nan_flags_pack_buf[:effective_bs]
            write_nan_zero = True
            packed_nan = do_deferred
        else:
            audit_flags = post_nan_flags
            if audit_flags is None and do_deferred:
                audit_flags = pending_audit[0].flags
            write_nan_zero = False
            packed_nan = False
        advance_frontier = bool(post_args.get("advance_frontier", False))
        eff_vocab = logits_output.untransposed_vocab_size
        if eff_vocab is None:
            eff_vocab = (
                raw_logits.shape[1]
                if raw_logits.ndim == 2
                else raw_logits.shape[1] * raw_logits.shape[2]
            )
        mega_verify_and_post(
            predict_local,
            accept_index_local,
            accept_length_local,
            raw_logits,
            pool_indices,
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
            force_single_token_mask=post_args.get("force_single_token_mask"),
            stop_pool_indices=post_args.get("stop_pool_indices"),
            valid_cache_lengths=post_args.get("valid_cache_lengths"),
            stop_token_ids=post_args.get("stop_token_ids"),
            token_limits=post_args.get("token_limits"),
            stopped=post_args.get("stopped"),
            request_ends=request_ends_arg,
            dflash_req_pool_indices=post_args.get("dflash_req_pool_indices"),
            draft_seq_lens=post_args.get("draft_seq_lens"),
            block_end_lens=post_args.get("block_end_lens"),
            block_ids=post_args.get("block_ids"),
            block_positions=post_args.get("block_positions"),
            leaf_seq_lens=post_args.get("leaf_seq_lens"),
            draft_tables=post_args.get("draft_tables"),
            draft_page_sizes=post_args.get("draft_page_sizes"),
            draft_decode_locs=post_args.get("draft_decode_locs"),
            embed_weight=post_args.get("embed_weight"),
            mask_embedding_partial=post_args.get("mask_embedding_partial"),
            embeds_out=post_args.get("embeds_out"),
            residual_out=post_args.get("residual_out"),
            counts_pool_indices=post_args.get("counts_pool_indices"),
            vocab_size=eff_vocab,
            threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
            threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
            sanitize_nan_inf=do_deferred,
            audit_nan=do_deferred,
            add_one_to_accept_length=True,
            accumulate_counts=True,
            actual_bs=int(post_args.get("actual_bs", -1)),
            padding_index=int(post_args.get("padding_index", -1)),
            runtime_vocab_size=int(post_args.get("runtime_vocab_size", eff_vocab)),
            draft_query_width=int(post_args.get("draft_query_width", 0)),
            max_draft_prefix=int(post_args.get("max_draft_prefix", 0)),
            leaf_expansion=int(post_args.get("leaf_expansion", 1)),
            leaf_min_len=int(post_args.get("leaf_min_len", 1)),
            leaf_max_len=int(post_args.get("leaf_max_len", 131072)),
            num_embeddings=int(post_args.get("num_embeddings", 0)),
            zero_anchor=bool(post_args.get("zero_anchor", False)),
            vocab_start=int(post_args.get("vocab_start", 0)),
            vocab_end=int(post_args.get("vocab_end", -1)),
            run_oov_audit=bool(post_args.get("run_oov_audit", False)),
            clamp_predicts=True,
            advance_frontier=advance_frontier,
            write_nan_zero=write_nan_zero,
        )
        self._last_verify_flags = (
            True,
            advance_frontier,
            pack_d2h_meta,
            packed_nan,
        )
        return predict_local, accept_length_local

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
        if (
            self._counts.device.type == "npu"
            and getattr(torch.ops.custom, "npu_accumulate_accepted_prefix", None)
            is not None
        ):
            accumulate_accepted_prefix_npu(
                self._counts,
                pool_indices,
                predict,
                accept_length,
                num_tokens_per_req,
            )
            return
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
        self.reset_last_verify_flags()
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_last_verify_flags()
        if tree is not None:
            raise NotImplementedError("Ascend sampling supports chain verify only")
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
            and raw_logits is not None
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
            defer_counts = bool(self._defer_verify_counts)
            self._defer_verify_counts = False
            fuse_counts = (not dp_sampling) and (self._tp_pg is None) and (not defer_counts)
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
                if defer_counts:
                    self._deferred_verify_counts = (
                        self._counts,
                        sampling_info.req_pool_indices,
                    )
                else:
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
                if defer_counts:
                    self._deferred_verify_counts = (self._counts, pool_indices_local)
                else:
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
