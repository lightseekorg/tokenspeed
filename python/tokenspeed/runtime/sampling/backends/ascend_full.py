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
    accumulate_accepted_prefix_npu,
    accumulate_counts_single_npu,
    chain_speculative_sampling_target_only,
    fused_nan_penalties_bias_argmax_npu,
    fused_nan_penalties_bias_temp,
    fused_topk_topp_renorm,
    min_p_renorm_prob,
    sample_from_probs,
    verify_chain_greedy,
)
from tokenspeed_kernel.ops.sampling.triton import gather_and_expand_scalars

from tokenspeed.runtime.execution.forward_step import get_is_cuda_graph_phase
from tokenspeed.runtime.sampling.backends.base import (
    CUDA_GRAPH_VARIANT_DEFAULT,
    SPECULATIVE_ACCEPT_THRESHOLD_ACC,
    SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.full_base import FullSamplingBackendBase
from tokenspeed.runtime.sampling.dp_sampling_config import slice_dp_vocab_mask
from tokenspeed.runtime.sampling.sampling_params import _TOP_K_DISABLED
from tokenspeed.runtime.sampling.utils import gather_token_logprobs
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch

CUDA_GRAPH_VARIANT_ASCEND_GREEDY = "ascend_greedy"
_GREEDY_GRAPH_ENV = "TOKENSPEED_ASCEND_SAMPLING_GREEDY_GRAPH"


class AscendFullSamplingBackend(FullSamplingBackendBase):
    """Ascend sampler with full parameter and Batch-DP verify support.

    Random coins are populated by :class:`PooledSamplingBackend` outside the
    captured graph. All-greedy batches can reduce adjusted logits directly
    to token IDs, sharing output buffers and DP communication with sampling.
    """

    _SUPPORTS_DP_VERIFY = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    sanitizes_sharded_logits: bool = True
    supports_tree_verify = False
    top_k_exclusive_max = None
    _MAX_TOP_K = 4096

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

    def _fill_capture_coins(self, bs: int, n: int, lo: float) -> None:
        cpu_coins = torch.empty((bs, n), dtype=torch.float32, pin_memory=True)
        cpu_final = torch.empty((bs,), dtype=torch.float32, pin_memory=True)
        cpu_coins.uniform_(lo, 1.0, generator=self._capture_gen)
        cpu_final.uniform_(lo, 1.0, generator=self._capture_gen)
        self._coins_buf[:bs, :n].copy_(cpu_coins, non_blocking=True)
        self._final_coins_buf[:bs].copy_(cpu_final, non_blocking=True)

    def __init__(self, config: SamplingBackendConfig) -> None:
        greedy_graph = os.environ.get(_GREEDY_GRAPH_ENV, "0")
        if greedy_graph not in ("0", "1"):
            raise ValueError(f"{_GREEDY_GRAPH_ENV} must be 0 or 1")
        super().__init__(config)
        self._enable_greedy_graph = (
            greedy_graph == "1"
            and config.device is not None
            and torch.device(config.device).type == "npu"
            and not config.enable_output_logprobs
        )
        # Idle DP ranks never call prepare_step. Pin the same choice on every
        # participant of Batch-DP verify or a globally padded DP graph.
        self._require_greedy = self._enable_greedy_graph and (
            self._dp_tp_size > 1 or config.global_decode_graph_dp_size > 1
        )
        self._all_greedy: bool = self._require_greedy
        self._capture_greedy: bool = False
        self._sampling_workspace = SamplingWorkspace.create(
            max_rows=self._dp_max_pad_bs,
            vocab_size=config.vocab_size,
            device=config.device,
        )

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        all_greedy = bool(sampling_params_list) and all(
            int(sp.top_k) == 1 for sp in sampling_params_list
        )
        if self._require_greedy and sampling_params_list and not all_greedy:
            raise ValueError(
                f"{_GREEDY_GRAPH_ENV}=1 requires top_k=1 for all requests "
                "when sampling ranks share decode graphs or collectives"
            )
        super().prepare_step(
            admission_ids,
            request_pool_indices,
            sampling_params_list,
            num_tokens_per_req,
        )
        self._all_greedy = all_greedy or self._require_greedy

    def cuda_graph_capture_variants(self, num_tokens_per_req: int) -> tuple[str, ...]:
        if self._enable_greedy_graph:
            return (CUDA_GRAPH_VARIANT_DEFAULT, CUDA_GRAPH_VARIANT_ASCEND_GREEDY)
        return super().cuda_graph_capture_variants(num_tokens_per_req)

    def prepare_capture_variant(
        self, bs: int, num_tokens_per_req: int, variant: str
    ) -> None:
        if self._enable_greedy_graph and variant == CUDA_GRAPH_VARIANT_ASCEND_GREEDY:
            self._capture_greedy = True
            self.prepare_capture(bs, num_tokens_per_req)
        else:
            self._capture_greedy = False
            super().prepare_capture_variant(bs, num_tokens_per_req, variant)

    def cuda_graph_replay_variant(self, num_tokens_per_req: int) -> str:
        if self._enable_greedy_graph and self._all_greedy:
            return CUDA_GRAPH_VARIANT_ASCEND_GREEDY
        return super().cuda_graph_replay_variant(num_tokens_per_req)

    def _use_greedy(self, logits: torch.Tensor) -> bool:
        if logits.device.type != "npu" or self.config.enable_output_logprobs:
            return False
        if get_is_cuda_graph_phase() or is_current_stream_capturing(logits.device):
            return self._capture_greedy
        return self._all_greedy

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

    def _prepare_scaled_logits(
        self,
        logits: torch.Tensor,
        pool_indices: torch.Tensor,
        num_tokens_per_req: int,
        sanitize_mode: str,
        *,
        candidates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return fused_nan_penalties_bias_temp(
            logits,
            pool_indices,
            self._counts,
            self._logit_bias,
            self._rep_pen_pool,
            self._freq_pen_pool,
            self._pres_pen_pool,
            self._temperature_pool,
            has_logit_bias_pool=self._has_logit_bias_pool,
            top_k_pool=self._top_k_pool,
            candidates=candidates,
            num_tokens_per_req=num_tokens_per_req,
            sanitize_mode=sanitize_mode,
        )

    def _sampling_probs(
        self,
        scaled_logits: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
    ) -> torch.Tensor:
        top_ks_i32 = top_ks.to(torch.int32)
        probs = fused_topk_topp_renorm(scaled_logits, top_ks_i32, top_ps.float())
        return min_p_renorm_prob(
            probs,
            min_ps.float(),
            top_ks=top_ks_i32,
            inplace=True,
            scaled_logits=scaled_logits,
        )

    @staticmethod
    def _mask_logits(
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        vocab_mask: torch.Tensor | None,
    ) -> str:
        if vocab_mask is None:
            return "nonfinite"
        sampling_info.apply_vocab_mask(logits=logits, vocab_mask=vocab_mask)
        return "nan_only"

    def _greedy_argmax(
        self,
        logits: torch.Tensor,
        pool_indices: torch.Tensor,
        num_tokens_per_req: int,
        sanitize_mode: str,
        *,
        candidates: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return fused_nan_penalties_bias_argmax_npu(
            logits,
            pool_indices,
            self._counts,
            self._logit_bias,
            self._rep_pen_pool,
            self._freq_pen_pool,
            self._pres_pen_pool,
            has_logit_bias_pool=self._has_logit_bias_pool,
            candidates=candidates,
            num_tokens_per_req=num_tokens_per_req,
            sanitize_mode=sanitize_mode,
            out=out,
        )

    def _verify_greedy(
        self,
        logits: torch.Tensor,
        pool_indices: torch.Tensor,
        candidates: torch.Tensor,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_length: torch.Tensor,
        sanitize_mode: str,
    ) -> None:
        target_predict = self._greedy_argmax(
            logits,
            pool_indices,
            candidates.shape[1],
            sanitize_mode,
            candidates=candidates,
        ).view_as(candidates)
        verify_chain_greedy(
            predict, accept_index, accept_length, candidates, target_predict
        )
        accept_length.add_(1)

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
        if self._counts.device.type == "npu":
            accumulate_accepted_prefix_npu(
                self._counts, pool_indices, predict, accept_length, num_tokens_per_req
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
        logits = logits_output.next_token_logits
        pool_indices = sampling_info.req_pool_indices
        bs = logits.shape[0]
        sampled = self._predict_buf[:bs]
        sanitize_mode = self._mask_logits(
            logits, sampling_info, sampling_info.vocab_mask
        )
        if self._use_greedy(logits):
            self._greedy_argmax(logits, pool_indices, 1, sanitize_mode, out=sampled)
        else:
            scaled_logits = self._prepare_scaled_logits(
                logits, pool_indices, 1, sanitize_mode
            )
            _, top_ks, top_ps, min_ps = self._gather_sampling_scalars(pool_indices)
            probs = self._sampling_probs(scaled_logits, top_ks, top_ps, min_ps)
            row0 = sampling_info.batch_row_offset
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
                logits.float(), sampled.long(), logprob_order=self.config.logprob_order
            )
        if self._counts.device.type == "npu":
            accumulate_counts_single_npu(self._counts, pool_indices, sampled)
        else:
            self._accumulate_counts(
                pool_indices,
                sampled,
                torch.ones_like(sampled, dtype=torch.int32),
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
            if (
                logits_layout_plan.tp_size != self._dp_tp_size
                or logits_layout_plan.num_tokens_per_req != num_tokens_per_req
            ):
                raise RuntimeError(
                    "DP sampling layout does not match the verify geometry"
                )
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
            coin_rows = shard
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
            coin_rows = slice(row0, row0 + local_bs)
            predict_local = self._predict_buf[: local_bs * num_tokens_per_req]
            accept_index_local = self._accept_index_buf[
                : local_bs * num_tokens_per_req
            ].view(local_bs, num_tokens_per_req)
            accept_length_local = self._accept_length_buf[:local_bs]

        logits = logits_output.next_token_logits
        expected_rows = local_bs * num_tokens_per_req
        if logits.shape[0] != expected_rows:
            raise RuntimeError(
                f"sampling logits rows {logits.shape[0]} != expected {expected_rows}"
            )
        sanitize_mode = self._mask_logits(logits, sampling_info, vocab_mask)
        candidates_i32 = candidates_local.to(torch.int32).contiguous()
        raw_logits = logits.float() if self.config.enable_output_logprobs else None
        if self._use_greedy(logits):
            accept_index_local.fill_(-1)
            self._verify_greedy(
                logits,
                pool_indices_local,
                candidates_i32,
                predict_local,
                accept_index_local,
                accept_length_local,
                sanitize_mode,
            )
        else:
            scaled_logits = self._prepare_scaled_logits(
                logits,
                pool_indices_local,
                num_tokens_per_req,
                sanitize_mode,
                candidates=candidates_i32,
            )
            _, top_ks, top_ps, min_ps = self._gather_sampling_scalars(
                pool_indices_local, num_tokens_per_req=num_tokens_per_req
            )
            target_probs = self._sampling_probs(
                scaled_logits, top_ks, top_ps, min_ps
            ).view(local_bs, num_tokens_per_req, logits.shape[1])

            chain_speculative_sampling_target_only(
                predict_local,
                accept_index_local,
                accept_length_local,
                candidates_i32,
                self._coins_buf[coin_rows, :num_tokens_per_req],
                self._final_coins_buf[coin_rows],
                target_probs,
                self._sampling_workspace,
                threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                increment_accept_len=True,
            )
            if raw_logits is not None and num_tokens_per_req > 1:
                emitted = self._accepted_prefix_mask(
                    accept_length_local, num_tokens_per_req
                )
                predictions = predict_local.view(local_bs, num_tokens_per_req)
                predictions.copy_(
                    torch.where(emitted, predictions, target_probs.argmax(-1))
                )

        logprobs_local = None
        if raw_logits is not None and dp_sampling:
            logprobs_local = gather_token_logprobs(
                raw_logits,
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
            if raw_logits is not None:
                # Replicated TP agrees on the token before scoring it. Compute
                # the same logprob once, for the token the caller receives.
                logits_output.next_token_logprobs = gather_token_logprobs(
                    raw_logits,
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
