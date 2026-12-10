# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

# TokenSpeed keeps its request-pool state and backend boundary.

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import (
    SELECTED_LOGPROBS_BLOCK,
)
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_logprobs_supports,
)
from tokenspeed_kernel.ops.sampling.block_verify import block_speculative_sampling
from tokenspeed_kernel.ops.sampling.triton import (
    _QRITA_PERCENTILE_TO_STD_TABLE,
    TOP_K_DISABLED,
    block_verify_coins_from_pools,
    chain_verify_draft_probs,
    gather_and_expand_scalars,
    gumbel_sample_from_pools,
    gumbel_sample_from_pools_compact,
    gumbel_sample_from_pools_generic,
    gumbel_sample_top_k_top_p_from_candidates,
    gumbel_sample_top_k_top_p_from_pools,
    gumbel_sample_top_k_top_p_qrita_from_pools,
    gumbel_sample_top_p_parallel_from_pools,
    gumbel_scratch_shape,
    selected_token_logprobs,
    target_probs_from_pools,
    tree_verify_coins,
    verify_chain_row_decisions,
    verify_chain_target_sampled,
    verify_rows_no_filter_from_pools,
    verify_rows_no_filter_scratch_shape,
    verify_rows_top_k_top_p_from_candidates,
    verify_rows_top_k_top_p_from_pools,
    verify_tree,
)
from tokenspeed_kernel.ops.sampling.triton.packed_rejection import (
    verify_rows_no_filter_from_pools as packed_verify_rows_no_filter_from_pools,
)
from tokenspeed_kernel.ops.sampling.triton.packed_topk_topp import (
    verify_rows_top_k_top_p_from_pools as packed_verify_rows_top_k_top_p_from_pools,
)
from tokenspeed_kernel.ops.tuning import is_warming_up

from tokenspeed.runtime.execution.drafter.eagle_harness.tree_verify import (
    TreeRejectionSampler,
)
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import (
    CUDA_GRAPH_VARIANT_DEFAULT,
    SamplingBackend,
    SamplingBackendConfig,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import _SAMPLING_EPS, _TOP_K_DISABLED
from tokenspeed.runtime.sampling.tree_verify import accepted_path_rows
from tokenspeed.runtime.sampling.utils import gather_token_logprobs, nan_guard_logits
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch


# The request parser stays free of kernel imports, so it keeps its own copy of
# the "top-k disabled" sentinel; the sampling kernels branch on the same value.
if _TOP_K_DISABLED != TOP_K_DISABLED:
    raise ImportError(
        f"sampling_params._TOP_K_DISABLED={_TOP_K_DISABLED} differs from the "
        f"sampling kernels' TOP_K_DISABLED={TOP_K_DISABLED}"
    )

_COMPACT_GUMBEL_BLOCK_SIZE = 4096
_COMPACT_GUMBEL_VOCAB_MAX = 32768
_TOP_K_TOP_P_SMALL_BLOCK_SIZE = 1024
_TOP_K_TOP_P_TUNED_VOCAB_MAX = 32768
_TOP_K_TOP_P_PAD = 128
# The candidate count of a batch whose finite top_k all fit in it.
_TOP_K_TOP_P_SMALL_PAD = 64
_TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE = 1024
_TOP_P_PARALLEL_SAMPLE_ATTEMPTS = 3
_TOP_P_PARALLEL_VERIFY_ATTEMPTS = 4
_TOP_P_PARALLEL_MAX_ATTEMPTS = max(
    _TOP_P_PARALLEL_SAMPLE_ATTEMPTS, _TOP_P_PARALLEL_VERIFY_ATTEMPTS
)
_QRITA_VERIFY_MIN_ROWS = 128

_SAMPLE_ROUTE_GUMBEL_GENERIC = 0
_SAMPLE_ROUTE_GUMBEL_NO_FILTER = 1
_SAMPLE_ROUTE_GUMBEL_TOP_K = 2
_SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P = 3
_SAMPLE_ROUTE_GUMBEL_TOP_P = 4
# The routes whose target distribution p' is exact (no-filter, finite top-k
# with any top-p): the rejection rules against a draft q run on these only.
_EXACT_TARGET_ROUTES = (
    _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
    _SAMPLE_ROUTE_GUMBEL_TOP_K,
    _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
)
CUDA_GRAPH_VARIANT_TRITON_NO_FILTER = "triton_no_filter"
CUDA_GRAPH_VARIANT_TRITON_TOP_K = "triton_top_k"
CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P = "triton_top_k_top_p"
CUDA_GRAPH_VARIANT_TRITON_TOP_P = "triton_top_p"
CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER = "triton_verify_no_filter"

_CUDA_GRAPH_VARIANT_SAMPLE_ROUTES = {
    CUDA_GRAPH_VARIANT_TRITON_NO_FILTER: _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K: _SAMPLE_ROUTE_GUMBEL_TOP_K,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P: _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
    CUDA_GRAPH_VARIANT_TRITON_TOP_P: _SAMPLE_ROUTE_GUMBEL_TOP_P,
    CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER: _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
}


def block_target_probs(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    sample_route: int,
    top_k_pad: int,
) -> torch.Tensor:
    """Each verify row's normalized target law for block verification.

    ``softmax(logits / T)`` cut to the row's ``top_k`` best tokens and
    renormalized, then cut to the smallest prefix of that row with mass
    ``>= top_p`` and renormalized: FlashInfer's ``top_k_renorm_prob`` then
    ``top_p_renorm_prob``. Greedy rows (``top_k == 1``) are one-hot at the
    lowest-index argmax, the token whose one-hot q a greedy draft records,
    so their verify stays exactly greedy. On the top-k routes every row's
    top_k is finite and at most ``top_k_pad``, so only that many candidates are
    ranked; the other filtering routes sort whole rows. Tensor-only, so it
    captures in a graph.

    Args:
        logits: ``[rows, V]`` target logits, vocabulary mask applied.
        temperature: ``[rows]`` fp32 temperature of each row's request.
        top_k: ``[rows]`` top-k (``TOP_K_DISABLED`` when off).
        top_p: ``[rows]`` top-p.
        sample_route: The batch's sampling route (which filters it uses).
        top_k_pad: Bound on every finite top_k on the top-k routes.

    Returns:
        ``[rows, V]`` contiguous fp32 probabilities.
    """
    probs = torch.softmax(torch.div(logits.float(), temperature.view(-1, 1)), dim=-1)
    if sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
        return probs
    if sample_route in (_SAMPLE_ROUTE_GUMBEL_TOP_K, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P):
        ranked, ids = torch.topk(probs, min(top_k_pad, probs.shape[1]), dim=-1)
    else:
        ranked, ids = torch.sort(probs, dim=-1, descending=True)
    ranks = torch.arange(ranked.shape[1], device=probs.device)
    keep = ranks.view(1, -1) < top_k.view(-1, 1)
    ranked = ranked.masked_fill(~keep, 0.0)
    ranked = ranked / ranked.sum(dim=-1, keepdim=True)
    top_p = top_p.view(-1, 1)
    keep &= (ranked.cumsum(dim=-1) - ranked < top_p) | (top_p >= 1.0 - _SAMPLING_EPS)
    kept = torch.zeros_like(probs).scatter_(1, ids, ranked.masked_fill(~keep, 0.0))
    kept = kept / kept.sum(dim=-1, keepdim=True)
    greedy = (top_k == 1).view(-1, 1)
    canonical = sampling_argmax(logits).to(torch.int64).clamp_min_(0).view(-1, 1)
    kept.masked_fill_(greedy, 0.0)
    kept.scatter_add_(1, canonical, greedy.to(kept.dtype))
    return kept


class TritonSamplingBackend(SamplingBackend):
    """TokenSpeed pool-state backend using Triton Gumbel-Max kernels."""

    _HAS_POOL_STATE = True
    supports_tree_verify = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True

    def __init__(self, config: SamplingBackendConfig) -> None:
        super().__init__(config)
        # The rejection method is a server-wide choice read from the server
        # args like ``numerics``; block verification reads the dense draft q
        # the chain drafters record under speculative sampling.
        self._block_verify = (
            global_server_args_dict["speculative_rejection_sample_method"] == "block"
            and config.enable_speculative_sampling
        )
        self._vocab_shard_warmup = False
        self._init_triton_pool_state(config)
        self._init_triton_buffers(config)
        self._init_vocab_shard_buffers(config)
        self._sample_route = _SAMPLE_ROUTE_GUMBEL_GENERIC
        self._top_k_top_p_pad = _TOP_K_TOP_P_PAD
        # Route/pad aggregate only the batch's sampling-params mix, so they
        # cache against the batch-composition epoch and recompute only when
        # membership moves; a steady decode batch pays nothing here.
        self._route_cache: tuple[int, int] | None = None
        self._route_cache_epoch: int | None = None
        # Set while _warm_sampling_variants re-enters sample / verify.
        self._warming_sampling_variants = False

    def _init_vocab_shard_buffers(self, config: SamplingBackendConfig) -> None:
        """Scratch of the top-k routes' selection from vocabulary shards.

        Under TP the top-k routes read only each row's best ``top_k_pad``
        logits, so they select them per vocabulary shard and gather those
        (``SampledVocabShard.top_k``) instead of the whole rows. Output
        logprobs (``torch`` order) gather each shard's denominator blocks
        with them (``SampledVocabShard.token_logprobs``). Every other reader
        of whole rows must then be off: cumulative probabilities and the
        other logprob orders read them, and NaN detection checks them.
        """
        tp_size = 1 if config.tp_group is None else len(config.tp_group)
        self._vocab_shard_top_k: int | None = None
        self._vocab_shard_staged: torch.Tensor | None = None
        self._vocab_shard_landing: torch.Tensor | None = None
        self._vocab_shard_ids: torch.Tensor | None = None
        self._vocab_shard_values: torch.Tensor | None = None
        # Shard logprobs: the rows' final logits of this shard and its halo
        # (raw bytes, viewed as the shard logits' dtype), each row's index,
        # and the gathered block sums.
        self._vocab_shard_logprob_bytes: torch.Tensor | None = None
        self._vocab_shard_rows: torch.Tensor | None = None
        self._vocab_shard_partial_staged: torch.Tensor | None = None
        self._vocab_shard_partial_landing: torch.Tensor | None = None
        if (
            tp_size <= 1
            or (config.enable_output_logprobs and config.logprob_order != "torch")
            or config.enable_output_cumulative_probs
            or config.enable_nan_detection
        ):
            return
        k = _TOP_K_TOP_P_PAD
        rows = max(config.max_bs * config.max_draft_tokens_per_req, config.max_bs, 1)
        # A shard's halo is shorter than one denominator block.
        halo = SELECTED_LOGPROBS_BLOCK if config.enable_output_logprobs else 0
        self._vocab_shard_top_k = k
        self._vocab_shard_staged = torch.empty(
            (rows * (2 * k + halo),), dtype=torch.float32, device=config.device
        )
        self._vocab_shard_landing = torch.empty(
            (tp_size * rows * (2 * k + halo),),
            dtype=torch.float32,
            device=config.device,
        )
        if config.enable_output_logprobs:
            vocab = config.vocab_size
            # At most the selected value and every block in one shard.
            width = 1 + -(-vocab // SELECTED_LOGPROBS_BLOCK)
            self._vocab_shard_logprob_bytes = torch.empty(
                (rows * vocab * 4,), dtype=torch.uint8, device=config.device
            )
            self._vocab_shard_rows = torch.arange(
                rows, dtype=torch.int32, device=config.device
            )
            self._vocab_shard_partial_staged = torch.empty(
                (rows * width,), dtype=torch.float32, device=config.device
            )
            self._vocab_shard_partial_landing = torch.empty(
                (tp_size * rows * width,), dtype=torch.float32, device=config.device
            )
        self._vocab_shard_ids = torch.empty(
            (rows * k,), dtype=torch.int32, device=config.device
        )
        self._vocab_shard_values = torch.empty(
            (rows * k,), dtype=torch.float32, device=config.device
        )

    def vocab_shard_top_k(self) -> int | None:
        return self._vocab_shard_top_k

    def supports_vocab_shard(
        self, dtype: torch.dtype, columns: int, tp_size: int
    ) -> bool:
        # Output logprobs also need the shard denominator's block layout.
        return super().supports_vocab_shard(dtype, columns, tp_size) and (
            not self.config.enable_output_logprobs
            or vocab_shard_logprobs_supports(columns, self.config.vocab_size)
        )

    def warmup_vocab_shard_sampling(
        self,
        shard: SampledVocabShard,
        candidates: torch.Tensor,
        *,
        draft_q: DraftTreeQ | None,
        with_vocab_mask: bool,
        draft_probs: torch.Tensor | None,
    ) -> None:
        """Compile ``sample`` and ``verify`` from vocabulary shards before serving.

        The candidate count is a compile-time parameter of the shard
        selection, its gather and the sampling kernels. Graph capture records
        the top-k routes at 128 candidates only, but an eager step whose
        finite top_k all fit in 64 selects 64 (``_select_top_k_top_p_pad``).
        The warmup samples and verifies the padding slot at each count, with
        and without a vocabulary mask when the server applies one.
        """
        # Block verification gathers whole rows, so no shard kernel serves it.
        del draft_probs
        device = shard.logits.device
        num_tokens_per_req = candidates.shape[1]
        masks: list[torch.Tensor | None] = [None]
        if with_vocab_mask:
            # Every token allowed, in the int32 bitmask layout of the grammar.
            words = (self.config.vocab_size + 31) // 32
            masks.append(
                torch.full(
                    (num_tokens_per_req, words), -1, dtype=torch.int32, device=device
                )
            )
        valid_cache_lengths = torch.zeros(
            (self.config.max_req_pool_size + 1,), dtype=torch.int32, device=device
        )

        def info(mask: torch.Tensor | None, rows: int) -> SamplingBatchInfo:
            return SamplingBatchInfo(
                req_pool_indices=torch.zeros((1,), dtype=torch.int64, device=device),
                valid_cache_lengths=valid_cache_lengths,
                vocab_mask=None if mask is None else mask[:rows],
                draft_q=draft_q,
                vocab_size=self.config.vocab_size,
                device=device,
            )

        saved = (self._sample_route, self._top_k_top_p_pad)
        self._sample_route = _SAMPLE_ROUTE_GUMBEL_TOP_K
        self._vocab_shard_warmup = True
        try:
            for pad in (_TOP_K_TOP_P_SMALL_PAD, _TOP_K_TOP_P_PAD):
                self._top_k_top_p_pad = pad
                for mask in masks:
                    self.sample(
                        LogitsProcessorOutput(
                            next_token_logits=None,
                            vocab_shard=shard.rows(slice(0, 1)),
                        ),
                        info(mask, 1),
                    )
                    self.verify(
                        LogitsProcessorOutput(
                            next_token_logits=None, vocab_shard=shard
                        ),
                        info(mask, num_tokens_per_req),
                        candidates,
                        tree=None,
                    )
        finally:
            self._vocab_shard_warmup = False
            self._sample_route, self._top_k_top_p_pad = saved

    def _selects_from_vocab_shard(self, logits_output: LogitsProcessorOutput) -> bool:
        """Whether this step's route selects candidates per vocabulary shard."""
        return logits_output.vocab_shard is not None and self._sample_route in (
            _SAMPLE_ROUTE_GUMBEL_TOP_K,
            _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
        )

    def _vocab_shard_candidates(
        self, shard: SampledVocabShard, vocab_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Each row's sorted ``top_k_pad`` best (ids, logits) over the
        vocabulary, and with output logprobs the rows' final logits for
        :meth:`_write_vocab_shard_logprobs`.

        The list stage 1 and the stage-2 merge keep from the whole row, so
        the presorted kernels sample and verify bitwise as the
        whole-row route does.
        """
        assert self._vocab_shard_staged is not None
        assert self._vocab_shard_landing is not None
        assert self._vocab_shard_ids is not None
        assert self._vocab_shard_values is not None
        rows = shard.logits.shape[0]
        k = self._top_k_top_p_pad
        ids = self._vocab_shard_ids[: rows * k].view(rows, k)
        values = self._vocab_shard_values[: rows * k].view(rows, k)
        logprob_values = None
        width = 2 * k
        if self.config.enable_output_logprobs:
            assert self._vocab_shard_logprob_bytes is not None
            vocab = self.config.vocab_size
            logprob_values = self._vocab_shard_logprob_bytes.view(shard.logits.dtype)[
                : rows * vocab
            ].view(rows, vocab)
            width += shard.logprob_halo(vocab)
        shard.top_k(
            k,
            None if vocab_mask is None else vocab_mask[:rows],
            self._vocab_shard_staged[: rows * width].view(rows, width),
            self._vocab_shard_landing[: shard.tp_size * rows * width].view(
                shard.tp_size * rows, width
            ),
            ids,
            values,
            logprob_values,
        )
        return ids, values, logprob_values

    def _write_vocab_shard_logprobs(
        self,
        logits_output: LogitsProcessorOutput,
        values: torch.Tensor,
        logprob_values: torch.Tensor | None,
        rows: torch.Tensor | None,
        tokens: torch.Tensor,
    ) -> None:
        """``_write_logprob_outputs`` on vocab shards: the logprob of each of
        ``tokens`` in its row (``rows``, a tree's accepted path, or None for
        row i), bit for bit the whole-row one."""
        if not self.config.enable_output_logprobs:
            return
        assert logprob_values is not None
        assert self._vocab_shard_rows is not None
        assert self._vocab_shard_partial_staged is not None
        assert self._vocab_shard_partial_landing is not None
        shard = logits_output.vocab_shard
        n = tokens.shape[0]
        if rows is None:
            rows = self._vocab_shard_rows[:n]
        width = shard.logprob_width(self.config.vocab_size)
        out = self._selected_logprob_out[:n]
        shard.token_logprobs(
            logprob_values,
            values[:, 0],
            rows,
            tokens,
            self._vocab_shard_partial_staged[: n * width].view(n, width),
            self._vocab_shard_partial_landing[: shard.tp_size * n * width].view(
                shard.tp_size * n, width
            ),
            out,
        )
        logits_output.next_token_logprobs = out

    @staticmethod
    def _whole_logits(logits_output: LogitsProcessorOutput) -> torch.Tensor:
        """The sampled rows' whole logits, gathering a vocabulary shard."""
        if logits_output.vocab_shard is not None:
            return logits_output.vocab_shard.full_logits()
        return logits_output.next_token_logits

    def _init_triton_pool_state(self, config: SamplingBackendConfig) -> None:
        pool_rows = config.max_req_pool_size + 1
        self._temperature_pool = torch.ones(
            (pool_rows,), dtype=torch.float32, device=config.device
        )
        self._top_k_pool = torch.ones(
            (pool_rows,), dtype=torch.int32, device=config.device
        )
        self._top_p_pool = torch.ones(
            (pool_rows,), dtype=torch.float32, device=config.device
        )
        self._seed_pool = torch.zeros(
            (pool_rows,), dtype=torch.int64, device=config.device
        )

        self._ones_buf = torch.ones(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )

    def _init_triton_buffers(self, config: SamplingBackendConfig) -> None:
        vocab_size = max(int(config.vocab_size), 1)
        gumbel_scratch = gumbel_scratch_shape(config.max_bs, vocab_size)
        self._gumbel_local_ids = torch.empty(
            gumbel_scratch, dtype=torch.int32, device=config.device
        )
        self._gumbel_local_scores = torch.empty(
            gumbel_scratch, dtype=torch.float32, device=config.device
        )
        self._gumbel_out = torch.empty(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )
        self._gumbel_verify_out = torch.empty(
            (config.max_bs * config.max_draft_tokens_per_req,),
            dtype=torch.int32,
            device=config.device,
        )
        verify_scratch = gumbel_scratch_shape(
            config.max_bs * config.max_draft_tokens_per_req, vocab_size
        )
        self._gumbel_verify_local_ids = torch.empty(
            verify_scratch, dtype=torch.int32, device=config.device
        )
        self._gumbel_verify_local_scores = torch.empty(
            verify_scratch, dtype=torch.float32, device=config.device
        )

        topk_blocks = (vocab_size + _TOP_K_TOP_P_SMALL_BLOCK_SIZE - 1) // (
            _TOP_K_TOP_P_SMALL_BLOCK_SIZE
        )
        topk_candidates = topk_blocks * _TOP_K_TOP_P_PAD
        self._topk_candidate_ids = torch.empty(
            (config.max_bs, topk_candidates),
            dtype=torch.int32,
            device=config.device,
        )
        self._topk_candidate_logits = torch.empty(
            (config.max_bs, topk_candidates),
            dtype=torch.float32,
            device=config.device,
        )
        self._topk_verify_candidate_ids = torch.empty(
            (config.max_bs * config.max_draft_tokens_per_req, topk_candidates),
            dtype=torch.int32,
            device=config.device,
        )
        self._topk_verify_candidate_logits = torch.empty(
            (config.max_bs * config.max_draft_tokens_per_req, topk_candidates),
            dtype=torch.float32,
            device=config.device,
        )
        max_verify_rows = max(config.max_bs * config.max_draft_tokens_per_req, 1)
        num_sms = torch.cuda.get_device_properties(config.device).multi_processor_count
        self._qrita_verify_num_programs = min(num_sms, max_verify_rows)
        self._qrita_verify_buffer = torch.empty(
            (self._qrita_verify_num_programs, vocab_size),
            dtype=torch.float32,
            device=config.device,
        )
        self._qrita_percentile_to_std_table = torch.tensor(
            _QRITA_PERCENTILE_TO_STD_TABLE,
            dtype=torch.float32,
            device=config.device,
        )

        top_p_blocks = (vocab_size + _TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE - 1) // (
            _TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE
        )
        top_p_rows = max(config.max_bs * config.max_draft_tokens_per_req, 1)
        self._top_p_local_max = torch.empty(
            (top_p_rows, top_p_blocks), dtype=torch.float32, device=config.device
        )
        self._top_p_local_sum = torch.empty(
            (top_p_rows, top_p_blocks), dtype=torch.float32, device=config.device
        )
        self._top_p_local_argmax = torch.empty(
            (top_p_rows, top_p_blocks), dtype=torch.int32, device=config.device
        )
        self._top_p_local_scores = torch.empty(
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_MAX_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_local_logits = torch.empty(
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_MAX_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_local_ids = torch.empty(
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_MAX_ATTEMPTS),
            dtype=torch.int32,
            device=config.device,
        )
        self._top_p_row_max = torch.empty(
            (top_p_rows,), dtype=torch.float32, device=config.device
        )
        self._top_p_row_total = torch.empty(
            (top_p_rows,), dtype=torch.float32, device=config.device
        )
        self._top_p_row_argmax = torch.empty(
            (top_p_rows,), dtype=torch.int32, device=config.device
        )
        self._top_p_row_candidate_logits = torch.empty(
            (top_p_rows, _TOP_P_PARALLEL_MAX_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_row_candidate_ids = torch.empty(
            (top_p_rows, _TOP_P_PARALLEL_MAX_ATTEMPTS),
            dtype=torch.int32,
            device=config.device,
        )
        self._top_p_accepted = torch.empty(
            (top_p_rows,), dtype=torch.int32, device=config.device
        )
        self._selected_logprob_out = torch.empty(
            (top_p_rows,), dtype=torch.float32, device=config.device
        )

        # Rejection-sampling verify against the DFlash2 sparse draft q
        # (--enable-speculative-sampling): each verify row's accept bit and
        # the token emitted if the chain stops there, and the no-filter
        # route's per-block partials (row max / sum-exp / best scores).
        self._row_accept: torch.Tensor | None = None
        self._row_token: torch.Tensor | None = None
        self._no_filter_verify_scores: torch.Tensor | None = None
        self._no_filter_verify_ids: torch.Tensor | None = None
        # The dense rules (a chain's recorded draft_probs, a sampled draft
        # tree's q): each verify row's target p', the tree's position-keyed
        # uniforms, and the tree rejection sampler. Block verification builds
        # its own target rows (block_target_probs), so a chain's p' buffer is
        # held only under standard rejection.
        self._target_probs: torch.Tensor | None = None
        self._tree_coins: torch.Tensor | None = None
        self._tree_final_coins: torch.Tensor | None = None
        self._tree_sampler: TreeRejectionSampler | None = None
        verify_rows = max(config.max_bs * config.max_draft_tokens_per_req, 1)
        if (
            config.enable_speculative_sampling and not self._block_verify
        ) or config.sampled_draft_trees:
            self._target_probs = torch.empty(
                (verify_rows, vocab_size), dtype=torch.float32, device=config.device
            )
        if config.sampled_draft_trees:
            self._tree_coins = torch.empty(
                (config.max_bs, max(config.max_draft_tokens_per_req, 1)),
                dtype=torch.float32,
                device=config.device,
            )
            self._tree_final_coins = torch.empty(
                (config.max_bs,), dtype=torch.float32, device=config.device
            )
            self._tree_sampler = TreeRejectionSampler(config.max_bs, config.device)
        if config.enable_speculative_sampling:
            self._row_accept = torch.empty(
                (verify_rows,), dtype=torch.int32, device=config.device
            )
            self._row_token = torch.empty(
                (verify_rows,), dtype=torch.int32, device=config.device
            )
            scores_shape, ids_shape = verify_rows_no_filter_scratch_shape(
                verify_rows, vocab_size
            )
            self._no_filter_verify_scores = torch.empty(
                scores_shape, dtype=torch.float32, device=config.device
            )
            self._no_filter_verify_ids = torch.empty(
                ids_shape, dtype=torch.int32, device=config.device
            )

        # Block verification: the recorded draft q batch-ordered out of the
        # pool-indexed RuntimeStates.draft_probs (the kernel reads [bs, N, V]
        # contiguous rows), and the prefix and residual coins.
        self._draft_probs_gather_buf: torch.Tensor | None = None
        self._block_coins: torch.Tensor | None = None
        self._block_final_coins: torch.Tensor | None = None
        if self._block_verify:
            max_n = config.max_draft_tokens_per_req
            self._draft_probs_gather_buf = torch.empty(
                (config.max_bs, max_n, vocab_size),
                dtype=torch.float32,
                device=config.device,
            )
            self._block_coins = torch.empty(
                (config.max_bs, max_n), dtype=torch.float32, device=config.device
            )
            self._block_final_coins = torch.empty(
                (config.max_bs,), dtype=torch.float32, device=config.device
            )

    def _write_logprob_outputs(
        self,
        logits_output: LogitsProcessorOutput,
        logits: torch.Tensor,
        sampled: torch.Tensor,
    ) -> None:
        if not self.config.enable_output_logprobs:
            return

        if self.config.logprob_order != "torch":
            # Megatron's order is a torch-level reduction tree; the fused
            # Triton gather below is torch.log_softmax's order.
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits, sampled, logprob_order=self.config.logprob_order
            )
            return
        rows = logits.shape[0]
        selected_out = self._selected_logprob_out[:rows]
        logits_output.next_token_logprobs = selected_token_logprobs(
            logits, sampled, selected_out
        )

    @staticmethod
    def _select_sample_route(
        sampling_params_list: list[SamplingParams],
    ) -> int:
        if len(sampling_params_list) == 0:
            return _SAMPLE_ROUTE_GUMBEL_GENERIC

        top_ks = [int(sp.top_k) for sp in sampling_params_list]
        top_ps = [float(sp.top_p) for sp in sampling_params_list]
        all_top_p_one = all(abs(p - 1.0) <= _SAMPLING_EPS for p in top_ps)
        all_top_k_disabled = all(k == _TOP_K_DISABLED for k in top_ks)
        all_top_k_finite = all(k != _TOP_K_DISABLED for k in top_ks)

        if all_top_k_disabled and all_top_p_one:
            return _SAMPLE_ROUTE_GUMBEL_NO_FILTER
        if all_top_k_disabled:
            return _SAMPLE_ROUTE_GUMBEL_TOP_P
        if all_top_k_finite:
            if all_top_p_one:
                return _SAMPLE_ROUTE_GUMBEL_TOP_K
            return _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P
        return _SAMPLE_ROUTE_GUMBEL_GENERIC

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:
        self._temperature_pool[pool_idx].fill_(float(sp.temperature))
        self._top_k_pool[pool_idx].fill_(int(sp.top_k))
        self._top_p_pool[pool_idx].fill_(float(sp.top_p))
        self._seed_pool[pool_idx].fill_(int(sp.seed))

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        # The Gumbel-max streams are keyed by (seed, cache length) on the
        # Device, so the scalars are the whole per-slot state here.
        return [
            self._temperature_pool[slot],
            self._top_k_pool[slot],
            self._top_p_pool[slot],
            self._seed_pool[slot],
        ]

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        SamplingBackend.prepare_step(
            self,
            admission_ids=admission_ids,
            request_pool_indices=request_pool_indices,
            sampling_params_list=sampling_params_list,
            num_tokens_per_req=num_tokens_per_req,
        )
        if self._route_cache_epoch != self._batch_composition_epoch:
            self._route_cache = (
                self._select_sample_route(sampling_params_list),
                self._select_top_k_top_p_pad(sampling_params_list),
            )
            self._route_cache_epoch = self._batch_composition_epoch
        # Restore from cache rather than skip: capture variants set the route
        # directly, and the next real step must win over what capture left.
        self._sample_route, self._top_k_top_p_pad = self._route_cache

    @staticmethod
    def _select_top_k_top_p_pad(sampling_params_list: list[SamplingParams]) -> int:
        finite_top_ks = [
            int(sp.top_k)
            for sp in sampling_params_list
            if int(sp.top_k) != _TOP_K_DISABLED
        ]
        if finite_top_ks and max(finite_top_ks) <= _TOP_K_TOP_P_SMALL_PAD:
            return _TOP_K_TOP_P_SMALL_PAD
        return _TOP_K_TOP_P_PAD

    def reads_sparse_draft_q(self) -> bool:
        # Block verification reads the dense q the chain drafters record; every
        # other triton verify (the tree and DFlash2 chain) reads the sparse one.
        return not self._block_verify

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        return SpeculativeSamplingPools(
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            seed=self._seed_pool,
        )

    def _use_qrita_verify_top_k_route(self, rows: int, vocab_size: int) -> bool:
        # Under --enable-speculative-sampling the top-k routes verify through
        # stage 1/2 at every row count: only that kernel evaluates the
        # rejection rule against the draft q.
        return (
            not self.config.enable_speculative_sampling
            and self._sample_route
            in (_SAMPLE_ROUTE_GUMBEL_TOP_K, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)
            and rows >= _QRITA_VERIFY_MIN_ROWS
            and vocab_size >= _TOP_K_TOP_P_TUNED_VOCAB_MAX
            and (
                vocab_size > _TOP_K_TOP_P_TUNED_VOCAB_MAX or self._top_k_top_p_pad > 64
            )
        )

    def prepare_capture(self, bs: int, num_tokens_per_req: int = 1) -> None:
        self._sample_route = _SAMPLE_ROUTE_GUMBEL_GENERIC
        self._top_k_top_p_pad = _TOP_K_TOP_P_PAD
        SamplingBackend.prepare_capture(
            self, bs=bs, num_tokens_per_req=num_tokens_per_req
        )

    def cuda_graph_capture_variants(self, num_tokens_per_req: int) -> tuple[str, ...]:
        variants = (
            CUDA_GRAPH_VARIANT_DEFAULT,
            CUDA_GRAPH_VARIANT_TRITON_NO_FILTER,
            CUDA_GRAPH_VARIANT_TRITON_TOP_P,
            CUDA_GRAPH_VARIANT_TRITON_TOP_K,
            CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
        )
        if num_tokens_per_req <= 1:
            return variants
        return (*variants, CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER)

    def prepare_capture_variant(
        self,
        bs: int,
        num_tokens_per_req: int,
        variant: str,
    ) -> None:
        sample_route = _CUDA_GRAPH_VARIANT_SAMPLE_ROUTES.get(variant)
        if sample_route is not None:
            self._sample_route = sample_route
            if sample_route in (
                _SAMPLE_ROUTE_GUMBEL_TOP_K,
                _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
            ):
                self._top_k_top_p_pad = _TOP_K_TOP_P_PAD
            SamplingBackend.prepare_capture(
                self,
                bs=bs,
                num_tokens_per_req=num_tokens_per_req,
            )
            return
        if variant == CUDA_GRAPH_VARIANT_DEFAULT:
            self.prepare_capture(bs=bs, num_tokens_per_req=num_tokens_per_req)
            return
        raise ValueError(f"Unsupported CUDA graph variant: {variant}")

    def cuda_graph_replay_variant(self, num_tokens_per_req: int) -> str:
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
            if num_tokens_per_req > 1:
                return CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER
            return CUDA_GRAPH_VARIANT_TRITON_NO_FILTER
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_K:
            return CUDA_GRAPH_VARIANT_TRITON_TOP_K
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P:
            return CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_P:
            return CUDA_GRAPH_VARIANT_TRITON_TOP_P
        return CUDA_GRAPH_VARIANT_DEFAULT

    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._selects_from_vocab_shard(logits_output):
            return self._sample_from_vocab_shard(logits_output, sampling_info)
        logits = nan_guard_logits(
            self._whole_logits(logits_output), self.config.enable_nan_detection
        )

        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )

        # Greedy requests normalize to top_k=1 (SamplingParams.__post_init__),
        # so the pool route below serves them too — same path the CUDA graph
        # captures. Equivalence to argmax is pinned by
        # test_greedy_route_equivalence.py.
        offsets_pool = self._prepare_sampling_offsets(sampling_info)
        bs = logits.shape[0]
        req_pool_indices = self._req_pool_indices_for_kernels(
            sampling_info.req_pool_indices, bs
        )
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
            if logits.shape[1] <= _COMPACT_GUMBEL_VOCAB_MAX:
                batch_next_token_ids = gumbel_sample_from_pools_compact(
                    logits,
                    req_pool_indices,
                    self._temperature_pool,
                    self._seed_pool,
                    offsets_pool,
                    self._gumbel_out[:bs],
                    block_size=_COMPACT_GUMBEL_BLOCK_SIZE,
                )
            else:
                batch_next_token_ids = gumbel_sample_from_pools(
                    logits,
                    req_pool_indices,
                    self._temperature_pool,
                    self._seed_pool,
                    offsets_pool,
                    self._gumbel_local_ids[:bs],
                    self._gumbel_local_scores[:bs],
                    self._gumbel_out[:bs],
                )
        elif self._sample_route in (
            _SAMPLE_ROUTE_GUMBEL_TOP_K,
            _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
        ):
            batch_next_token_ids = gumbel_sample_top_k_top_p_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                self._topk_candidate_ids[:bs],
                self._topk_candidate_logits[:bs],
                self._gumbel_out[:bs],
                block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
                top_k_pad=self._top_k_top_p_pad,
            )
        elif self._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_P:
            batch_next_token_ids = gumbel_sample_top_p_parallel_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                self._top_p_local_max[:bs],
                self._top_p_local_sum[:bs],
                self._top_p_local_argmax[:bs],
                self._top_p_local_scores[:bs],
                self._top_p_local_logits[:bs],
                self._top_p_local_ids[:bs],
                self._top_p_row_max[:bs],
                self._top_p_row_total[:bs],
                self._top_p_row_argmax[:bs],
                self._top_p_row_candidate_logits[:bs],
                self._top_p_row_candidate_ids[:bs],
                self._top_p_accepted[:bs],
                self._gumbel_out[:bs],
                block_size=_TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE,
                num_attempts=_TOP_P_PARALLEL_SAMPLE_ATTEMPTS,
            )
        else:
            batch_next_token_ids = gumbel_sample_from_pools_generic(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                self._gumbel_out[:bs],
            )

        sampled = batch_next_token_ids.to(torch.int32)
        self.maybe_broadcast(sampled)

        self._write_logprob_outputs(logits_output, logits, sampled)

        return sampled, self._ones_buf[: logits.shape[0]]

    def _sample_from_vocab_shard(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``sample`` of the top-k routes on vocab-sharded logits."""
        shard = logits_output.vocab_shard
        assert shard is not None
        ids, values, logprob_values = self._vocab_shard_candidates(
            shard, sampling_info.vocab_mask
        )
        offsets_pool = self._prepare_sampling_offsets(sampling_info)
        bs = ids.shape[0]
        req_pool_indices = self._req_pool_indices_for_kernels(
            sampling_info.req_pool_indices, bs
        )
        sampled = gumbel_sample_top_k_top_p_from_candidates(
            ids,
            values,
            req_pool_indices,
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._seed_pool,
            offsets_pool,
            self._gumbel_out[:bs],
            vocab_size=self.config.vocab_size,
            num_tokens_per_req=1,
        )
        self.maybe_broadcast(sampled)
        self._write_vocab_shard_logprobs(
            logits_output, values, logprob_values, None, sampled
        )
        return sampled, self._ones_buf[:bs]

    def _sample_verify_targets(
        self,
        logits: torch.Tensor | None,
        selected: tuple[torch.Tensor, torch.Tensor] | None,
        req_pool_indices: torch.Tensor,
        pools: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        offsets_pool: torch.Tensor,
        rows: int,
        num_tokens_per_req: int,
    ) -> torch.Tensor:
        """The target's pick per verify row: a Gumbel sample keyed by (seed, position).

        ``selected`` holds each row's presorted best candidates when the
        top-k routes selected them from vocabulary shards; ``logits`` holds
        the whole rows otherwise.
        """
        temperature, top_k, top_p, seed = pools
        if selected is not None:
            return gumbel_sample_top_k_top_p_from_candidates(
                selected[0],
                selected[1],
                req_pool_indices,
                temperature,
                top_k,
                top_p,
                seed,
                offsets_pool,
                self._gumbel_verify_out[:rows],
                vocab_size=self.config.vocab_size,
                num_tokens_per_req=num_tokens_per_req,
            )
        assert logits is not None
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
            if logits.shape[1] <= _COMPACT_GUMBEL_VOCAB_MAX:
                target_sampled = gumbel_sample_from_pools_compact(
                    logits,
                    req_pool_indices,
                    temperature,
                    seed,
                    offsets_pool,
                    self._gumbel_verify_out[:rows],
                    block_size=_COMPACT_GUMBEL_BLOCK_SIZE,
                    num_tokens_per_req=num_tokens_per_req,
                )
            else:
                target_sampled = gumbel_sample_from_pools(
                    logits,
                    req_pool_indices,
                    temperature,
                    seed,
                    offsets_pool,
                    self._gumbel_verify_local_ids[:rows],
                    self._gumbel_verify_local_scores[:rows],
                    self._gumbel_verify_out[:rows],
                    num_tokens_per_req=num_tokens_per_req,
                )
        elif self._sample_route in (
            _SAMPLE_ROUTE_GUMBEL_TOP_K,
            _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
        ):
            if self._use_qrita_verify_top_k_route(rows, logits.shape[1]):
                target_sampled = gumbel_sample_top_k_top_p_qrita_from_pools(
                    logits,
                    req_pool_indices,
                    temperature,
                    top_k,
                    top_p,
                    seed,
                    offsets_pool,
                    self._qrita_verify_buffer,
                    self._qrita_percentile_to_std_table,
                    self._gumbel_verify_out[:rows],
                    num_tokens_per_req=num_tokens_per_req,
                    num_programs=min(self._qrita_verify_num_programs, rows),
                )
            else:
                target_sampled = gumbel_sample_top_k_top_p_from_pools(
                    logits,
                    req_pool_indices,
                    temperature,
                    top_k,
                    top_p,
                    seed,
                    offsets_pool,
                    self._topk_verify_candidate_ids[:rows],
                    self._topk_verify_candidate_logits[:rows],
                    self._gumbel_verify_out[:rows],
                    block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
                    top_k_pad=self._top_k_top_p_pad,
                    num_tokens_per_req=num_tokens_per_req,
                )
        elif self._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_P:
            target_sampled = gumbel_sample_top_p_parallel_from_pools(
                logits,
                req_pool_indices,
                temperature,
                top_p,
                seed,
                offsets_pool,
                self._top_p_local_max[:rows],
                self._top_p_local_sum[:rows],
                self._top_p_local_argmax[:rows],
                self._top_p_local_scores[:rows],
                self._top_p_local_logits[:rows],
                self._top_p_local_ids[:rows],
                self._top_p_row_max[:rows],
                self._top_p_row_total[:rows],
                self._top_p_row_argmax[:rows],
                self._top_p_row_candidate_logits[:rows],
                self._top_p_row_candidate_ids[:rows],
                self._top_p_accepted[:rows],
                self._gumbel_verify_out[:rows],
                block_size=_TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE,
                num_attempts=_TOP_P_PARALLEL_VERIFY_ATTEMPTS,
                num_tokens_per_req=num_tokens_per_req,
            )
        else:
            target_sampled = gumbel_sample_from_pools_generic(
                logits,
                req_pool_indices,
                temperature,
                top_k,
                top_p,
                seed,
                offsets_pool,
                self._gumbel_verify_out[:rows],
                num_tokens_per_req=num_tokens_per_req,
            )
        return target_sampled

    def _sample_tree_targets(
        self,
        logits: torch.Tensor | None,
        selected: tuple[torch.Tensor, torch.Tensor] | None,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        tree: TreeVerifyBatch,
        bs: int,
    ) -> torch.Tensor:
        """Per-node target picks keyed by target base position + depth, not row.

        Every node row becomes its own sampling row: its request's parameters
        gathered per row, and its noise offset advanced by its depth, so the
        accepted token at each position is exactly what plain decoding samples there.
        """
        num_nodes = tree.parents.shape[1]
        rows = bs * num_nodes
        row_pool = req_pool_indices[:bs].long().repeat_interleave(num_nodes)
        pools = (
            self._temperature_pool[row_pool],
            self._top_k_pool[row_pool],
            self._top_p_pool[row_pool],
            self._seed_pool[row_pool],
        )
        offsets = offsets_pool[row_pool] + tree.depths.reshape(-1)
        row_ids = torch.arange(rows, dtype=torch.int32, device=offsets.device)
        return self._sample_verify_targets(
            logits, selected, row_ids, pools, offsets, rows, 1
        )

    def _verify_rows_with_draft_q(
        self,
        logits: torch.Tensor | None,
        selected: tuple[torch.Tensor, torch.Tensor] | None,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        candidates: torch.Tensor,
        draft_q: DraftTreeQ,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per verify row: whether its draft is accepted, and the token the
        chain emits if it stops there.

        Rows whose node has a recorded q run rejection sampling against the
        route's filtered target distribution (accept with ``min(1, p/q)``,
        else a residual draw from ``norm(max(p - q, 0))``); rows without one
        (slot ``-1``) and greedy rows keep the target-only rule. The no-filter
        and top-k routes only: the caller keeps the others on the
        target-only path.
        """
        bs, num_tokens_per_req = candidates.shape
        rows = bs * num_tokens_per_req
        if self._row_accept is None or self._row_token is None:
            raise RuntimeError(
                "verify received a draft q but the triton sampling backend was "
                "built without enable_speculative_sampling"
            )
        row_accept = self._row_accept[:rows]
        row_token = self._row_token[:rows]
        if selected is not None:
            verify_rows_top_k_top_p_from_candidates(
                selected[0],
                selected[1],
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                row_accept,
                row_token,
                vocab_size=self.config.vocab_size,
                num_tokens_per_req=num_tokens_per_req,
            )
        elif self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
            assert self._no_filter_verify_scores is not None
            assert self._no_filter_verify_ids is not None
            verify_rows_no_filter_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._seed_pool,
                offsets_pool,
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                self._no_filter_verify_scores[:rows],
                self._no_filter_verify_ids[:rows],
                row_accept,
                row_token,
                num_tokens_per_req=num_tokens_per_req,
            )
        else:
            verify_rows_top_k_top_p_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                self._topk_verify_candidate_ids[:rows],
                self._topk_verify_candidate_logits[:rows],
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                row_accept,
                row_token,
                block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
                top_k_pad=self._top_k_top_p_pad,
                num_tokens_per_req=num_tokens_per_req,
            )
        return row_accept, row_token

    def _verify_packed_rows_with_draft_q(
        self,
        logits: torch.Tensor | None,
        selected: tuple[torch.Tensor, torch.Tensor] | None,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        candidates: torch.Tensor,
        draft_q: DraftTreeQ,
        *,
        row_owners=None,
        query_start_loc=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per verify row: whether its draft is accepted, and the token the
        chain emits if it stops there.

        Rows whose node has a recorded q run rejection sampling against the
        route's filtered target distribution (accept with ``min(1, p/q)``,
        else a residual draw from ``norm(max(p - q, 0))``); rows without one
        (slot ``-1``) and greedy rows keep the target-only rule. The no-filter
        and top-k routes only: the caller keeps the others on the
        target-only path.
        """
        bs, num_tokens_per_req = candidates.shape
        rows = bs * num_tokens_per_req if query_start_loc is None else logits.shape[0]
        if self._row_accept is None or self._row_token is None:
            raise RuntimeError(
                "verify received a draft q but the triton sampling backend was "
                "built without enable_speculative_sampling"
            )
        row_accept = self._row_accept[:rows]
        row_token = self._row_token[:rows]
        if selected is not None:
            verify_rows_top_k_top_p_from_candidates(
                selected[0],
                selected[1],
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                row_accept,
                row_token,
                vocab_size=self.config.vocab_size,
                num_tokens_per_req=num_tokens_per_req,
            )
        elif self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
            assert self._no_filter_verify_scores is not None
            assert self._no_filter_verify_ids is not None
            packed_verify_rows_no_filter_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._seed_pool,
                offsets_pool,
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                self._no_filter_verify_scores[:rows],
                self._no_filter_verify_ids[:rows],
                row_accept,
                row_token,
                num_tokens_per_req=num_tokens_per_req,
                row_owners=row_owners,
                query_start_loc=query_start_loc,
            )
        else:
            packed_verify_rows_top_k_top_p_from_pools(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._seed_pool,
                offsets_pool,
                self._topk_verify_candidate_ids[:rows],
                self._topk_verify_candidate_logits[:rows],
                candidates,
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                row_accept,
                row_token,
                block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
                top_k_pad=self._top_k_top_p_pad,
                num_tokens_per_req=num_tokens_per_req,
                row_owners=row_owners,
                query_start_loc=query_start_loc,
            )
        return row_accept, row_token

    def _verify_block(
        self,
        logits: torch.Tensor,
        draft_probs: torch.Tensor,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        candidates: torch.Tensor,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_length: torch.Tensor,
    ) -> None:
        """Block verification of each request's chain against its recorded q.

        Writes the accepted prefix and the residual or bonus token in chain
        layout; ``accept_length`` counts the accepted drafts only.
        """
        assert self._draft_probs_gather_buf is not None
        assert self._block_coins is not None and self._block_final_coins is not None
        bs, num_tokens_per_req = candidates.shape
        gathered = self._draft_probs_gather_buf
        if (
            num_tokens_per_req != gathered.shape[1]
            or draft_probs.shape[1:] != gathered.shape[1:]
        ):
            raise RuntimeError(
                f"draft_probs geometry {tuple(draft_probs.shape[1:])} / N="
                f"{num_tokens_per_req} does not match the verify buffer "
                f"{tuple(gathered.shape[1:])}"
            )
        gathered = gathered[:bs]
        torch.index_select(draft_probs, 0, req_pool_indices, out=gathered)
        row_pool = req_pool_indices.long().repeat_interleave(num_tokens_per_req)
        target_probs = block_target_probs(
            logits,
            self._temperature_pool[row_pool],
            self._top_k_pool[row_pool],
            self._top_p_pool[row_pool],
            sample_route=self._sample_route,
            top_k_pad=self._top_k_top_p_pad,
        ).view(bs, num_tokens_per_req, -1)
        coins = self._block_coins[:bs, :num_tokens_per_req]
        final_coins = self._block_final_coins[:bs]
        block_verify_coins_from_pools(
            req_pool_indices, self._seed_pool, offsets_pool, coins, final_coins
        )
        if self.config.enable_output_logprobs:
            # The verifier writes the prefix and bonus; seed the unscored tail.
            predict.copy_(target_probs.argmax(dim=-1).reshape(-1))
        block_speculative_sampling(
            predicts=predict,
            accept_index=accept_index,
            accept_token_num=accept_length,
            candidates=candidates,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=target_probs,
            draft_probs=gathered,
            reject_draft_prob_threshold=self.config.spec_reject_draft_prob_threshold,
        )

    def _warm_sampling_variants(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
    ) -> None:
        """Compile the eager top-k routes during the startup warm-up.

        The warm decode and graph capture verify at 128 candidates only. An
        eager step whose finite top_k all fit in 64 selects 64
        (``_select_top_k_top_p_pad``), and the first token after a prefill is
        a one-row ``sample``; both compile their own top-k kernels. Sampling
        and verifying this step's logits at each count, with the same dtype
        and window as serving, compiles them before serving starts.
        """
        logits = logits_output.next_token_logits
        saved = (self._sample_route, self._top_k_top_p_pad)
        self._warming_sampling_variants = True
        try:
            self._sample_route = _SAMPLE_ROUTE_GUMBEL_TOP_K
            for pad in (_TOP_K_TOP_P_SMALL_PAD, _TOP_K_TOP_P_PAD):
                self._top_k_top_p_pad = pad
                self.sample(
                    dataclasses.replace(logits_output, next_token_logits=logits[:1]),
                    sampling_info[:1],
                )
                self.verify(logits_output, sampling_info, candidates, tree=tree)
        finally:
            self._sample_route, self._top_k_top_p_pad = saved
            self._warming_sampling_variants = False

    supports_packed_verify = True
    supports_packed_verify_filters = True

    def packed_profile_variants(self, verify_width: int) -> tuple[str, ...]:
        variants = super().packed_profile_variants(verify_width)
        if verify_width > 1:
            variants = tuple(
                v for v in variants if v != CUDA_GRAPH_VARIANT_TRITON_NO_FILTER
            )
        if self.config.enable_speculative_sampling:
            # The native row RS kernels cover exact no-filter and finite top-k
            # laws. Do not reinterpret the other routes' RS as target-only.
            variants = tuple(
                v
                for v in variants
                if _CUDA_GRAPH_VARIANT_SAMPLE_ROUTES.get(v)
                in (
                    _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
                    _SAMPLE_ROUTE_GUMBEL_TOP_K,
                    _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
                )
            )
        return variants

    def packed_profile_sampling_parameters(self, variant):
        route = _CUDA_GRAPH_VARIANT_SAMPLE_ROUTES.get(
            variant, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P
        )
        top_k = (
            20
            if route in (_SAMPLE_ROUTE_GUMBEL_TOP_K, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)
            else 1 << 30
        )
        top_p = (
            0.95
            if route in (_SAMPLE_ROUTE_GUMBEL_TOP_P, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)
            else 1.0
        )
        return top_k, top_p

    def packed_verify_kinds(self):
        return frozenset(("target_only", "sparse"))

    def _verify_packed(self, logits_output, info, candidates, indptr, *, tree):
        from tokenspeed.runtime.sampling.packed_verify import verify_packed_rows

        return verify_packed_rows(
            self, logits_output, info, candidates, indptr, tree=tree
        )

    def _verify_target_probs(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        num_tokens_per_req: int,
    ) -> torch.Tensor:
        """Each verify row's target p': the distribution this route samples
        plain rows from (``target_probs_from_pools``)."""
        if self._target_probs is None:
            raise RuntimeError(
                "verify received a draft distribution but the triton sampling "
                "backend was built without enable_speculative_sampling or "
                "sampled_draft_trees"
            )
        rows = logits.shape[0]
        return target_probs_from_pools(
            logits,
            req_pool_indices,
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._topk_verify_candidate_ids[:rows],
            self._topk_verify_candidate_logits[:rows],
            self._target_probs[:rows],
            top_k_filter=self._sample_route != _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
            block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
            top_k_pad=self._top_k_top_p_pad,
            num_tokens_per_req=num_tokens_per_req,
        )

    def _verify_tree_with_draft_q(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        candidates: torch.Tensor,
        tree: TreeVerifyBatch,
        *,
        q_rows: torch.Tensor,
        path: torch.Tensor,
        predict: torch.Tensor,
        accept_length: torch.Tensor,
    ) -> None:
        """Rejection-sampling verify of a sampled draft tree
        (``TreeRejectionSampler``) against this route's p', with uniforms
        keyed by the request's seed and each node's position. ``q_rows``
        (int64 ``[bs]``) are the requests' rows of the draft q tables: the
        tree kernels read them as int64, unlike the int32 pool indices the
        pool kernels take."""
        if (
            self._tree_sampler is None
            or self._tree_coins is None
            or self._tree_final_coins is None
        ):
            raise RuntimeError(
                "verify received a sampled draft tree but the triton sampling "
                "backend was built without sampled_draft_trees"
            )
        bs, n = candidates.shape
        target_probs = self._verify_target_probs(logits, req_pool_indices, n)
        _, top_ks, _, _, _, _ = gather_and_expand_scalars(
            req_pool_indices,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            n=n,
        )
        coins = self._tree_coins[:bs, :n]
        final_coins = self._tree_final_coins[:bs]
        tree_verify_coins(
            req_pool_indices,
            self._seed_pool,
            offsets_pool,
            tree.depths,
            coins,
            final_coins,
        )
        self._tree_sampler(
            target_probs,
            logits,
            candidates,
            tree,
            q_rows,
            top_ks,
            coins=coins,
            final_coins=final_coins,
            path=path,
            predict=predict,
            accept_length=accept_length,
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
                logits_output, sampling_info, candidates, query_start_loc, tree=tree
            )
        if (
            is_warming_up()
            and not self._warming_sampling_variants
            and logits_output.next_token_logits is not None
        ):
            self._warm_sampling_variants(
                logits_output, sampling_info, candidates, tree=tree
            )
        bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]

        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = (
            self._accept_index_buf[: bs * num_tokens_per_req]
            .view(bs, num_tokens_per_req)
            .fill_(-1)
        )
        accept_length = self._accept_length_buf[:bs]

        # Block verification needs whole target rows. The shard warmup records
        # no draft distributions, so it compiles the target-only rule instead.
        block = self._block_verify and tree is None and not self._vocab_shard_warmup
        if block and sampling_info.draft_probs is None:
            raise RuntimeError(
                "block verification on this backend requires recorded draft "
                "probabilities"
            )
        # The dense rules read whole rows of p': a sampled draft tree's q
        # (tree.draft_q), or, under standard rejection, a chain's recorded
        # per-vocab q (draft_probs; the DFlash2 sparse q takes the row rule
        # below instead).
        exact_route = self._sample_route in _EXACT_TARGET_ROUTES
        dense_tree = tree is not None and tree.draft_q is not None and exact_route
        dense_chain = (
            not block
            and tree is None
            and sampling_info.draft_probs is not None
            and sampling_info.draft_q is None
            and exact_route
        )
        logits = selected = logprob_values = None
        if self._selects_from_vocab_shard(logits_output) and not (
            block or dense_tree or dense_chain
        ):
            # The top-k routes read each row's presorted best candidates only;
            # the shard selection applies the vocabulary mask itself.
            ids, values, logprob_values = self._vocab_shard_candidates(
                logits_output.vocab_shard, sampling_info.vocab_mask
            )
            selected = (ids, values)
        else:
            logits = nan_guard_logits(
                self._whole_logits(logits_output), self.config.enable_nan_detection
            )
            if sampling_info.vocab_mask is not None:
                sampling_info.apply_vocab_mask(
                    logits=logits,
                    vocab_mask=sampling_info.vocab_mask,
                )

        # Greedy verifies through the same pool route (top_k=1); see sample().
        offsets_pool = self._prepare_sampling_offsets(sampling_info)
        req_pool_indices = self._req_pool_indices_for_kernels(
            sampling_info.req_pool_indices, bs
        )
        if dense_tree:
            self._verify_tree_with_draft_q(
                logits,
                req_pool_indices,
                offsets_pool,
                candidates,
                tree,
                q_rows=sampling_info.req_pool_indices[:bs],
                path=accept_index,
                predict=predict,
                accept_length=accept_length,
            )
        elif tree is not None:
            target_sampled = self._sample_tree_targets(
                logits, selected, req_pool_indices, offsets_pool, tree, bs
            )
            # The accepted path rides in accept_index so the TP broadcast below carries it.
            verify_tree(
                predict,
                accept_length,
                accept_index,
                candidates.to(torch.int32),
                tree.parents,
                target_sampled,
            )
        elif block:
            self._verify_block(
                logits,
                sampling_info.draft_probs,
                req_pool_indices,
                offsets_pool,
                candidates,
                predict,
                accept_index,
                accept_length,
            )
            accept_length += 1
        elif sampling_info.draft_q is not None and self._sample_route in (
            _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
            _SAMPLE_ROUTE_GUMBEL_TOP_K,
            _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
        ):
            row_accept, row_token = self._verify_rows_with_draft_q(
                logits,
                selected,
                req_pool_indices,
                offsets_pool,
                candidates,
                sampling_info.draft_q,
            )
            if self.config.enable_output_logprobs:
                predict.copy_(row_token)
            verify_chain_row_decisions(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=accept_length,
                candidates=candidates,
                row_accept=row_accept,
                row_token=row_token,
            )
            accept_length += 1
        elif dense_chain:
            target_probs = self._verify_target_probs(
                logits, req_pool_indices, num_tokens_per_req
            )
            chain_verify_draft_probs(
                target_probs,
                sampling_info.draft_probs,
                candidates.to(torch.int32),
                req_pool_indices,
                self._seed_pool,
                offsets_pool,
                predict,
                accept_index,
                accept_length,
                reject_threshold=self.config.spec_reject_draft_prob_threshold,
            )
            accept_length += 1
        else:
            # Without a draft q, and on the routes with no exact filtered
            # distribution (top-p only, mixed), every row keeps the
            # target-only rule: a draft is kept iff it equals the target's
            # own keyed draw at that position.
            target_sampled = self._sample_verify_targets(
                logits,
                selected,
                req_pool_indices,
                (
                    self._temperature_pool,
                    self._top_k_pool,
                    self._top_p_pool,
                    self._seed_pool,
                ),
                offsets_pool,
                bs * num_tokens_per_req,
                num_tokens_per_req,
            )
            verify_chain_target_sampled(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=accept_length,
                candidates=candidates,
                target_sampled=target_sampled,
                write_rejected_targets=self.config.enable_output_logprobs,
            )
            accept_length += 1

        # Rank 0 remains the source of truth for attention-TP agreement.
        self.broadcast_verify_outputs()

        if self.config.enable_output_logprobs:
            # predict is packed along a tree's path; score it against the
            # path's own rows.
            path = None if tree is None else accepted_path_rows(accept_index)
            if selected is not None:
                self._write_vocab_shard_logprobs(
                    logits_output, selected[1], logprob_values, path, predict
                )
            else:
                if path is not None:
                    logits = logits.index_select(0, path)
                self._write_logprob_outputs(logits_output, logits, predict)

        return predict, accept_length
