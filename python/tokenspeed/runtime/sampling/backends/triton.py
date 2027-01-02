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
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_compact_tree_verify_available,
)
from tokenspeed_kernel.ops.sampling.triton import (
    TOP_K_DISABLED,
    block_verify_coins_from_pools,
    chain_verify_draft_probs,
    gather_and_expand_scalars,
    gumbel_sample_from_pools,
    gumbel_sample_from_pools_compact,
    gumbel_sample_from_pools_generic,
    gumbel_sample_top_k_top_p_from_candidates,
    gumbel_sample_top_k_top_p_from_pools,
    gumbel_sample_top_p_parallel_from_pools,
    gumbel_scratch_shape,
    selected_token_logprobs,
    target_probs_from_pools,
    target_probs_top_k_compact,
    tree_verify_coins,
    verify_chain_row_decisions,
    verify_rows_no_filter_from_pools,
    verify_rows_no_filter_scratch_shape,
    verify_rows_top_k_top_p_from_candidates,
    verify_rows_top_k_top_p_from_pools,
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
from tokenspeed.runtime.sampling.sampling_batch_info import (
    DRAFT_REJECT_THRESHOLD,
    SamplingBatchInfo,
)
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
_TOP_K_TOP_P_PAD = 128
# The candidate count of a batch whose finite top_k all fit in it.
_TOP_K_TOP_P_SMALL_PAD = 64
_TOP_P_PARALLEL_SAMPLE_BLOCK_SIZE = 1024
_TOP_P_PARALLEL_SAMPLE_ATTEMPTS = 3

_SAMPLE_ROUTE_GUMBEL_GENERIC = 0
_SAMPLE_ROUTE_GUMBEL_NO_FILTER = 1
_SAMPLE_ROUTE_GUMBEL_TOP_K = 2
_SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P = 3
_SAMPLE_ROUTE_GUMBEL_TOP_P = 4
# Routes handled directly by target_probs_from_pools.
_POOL_TARGET_ROUTES = (
    _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
    _SAMPLE_ROUTE_GUMBEL_TOP_K,
    _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
)
# Routes whose p' keeps at most top_k_pad tokens a row: a sampled tree
# verifies them against a table of the kept tokens where the platform has
# the compact tree verify ops.
_TOP_K_ROUTES = (_SAMPLE_ROUTE_GUMBEL_TOP_K, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P)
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


# Rows per pass of block_target_probs. A pass holds about eight fp32 / int64
# [rows, V] temporaries: over the widest verify (256 requests x 16 rows,
# V 248320) a single pass would take ~32 GB of the CUDA-graph memory pool,
# which is carved out of the KV cache. Rows are independent, so 256-row passes
# build the same law with ~2 GB of temporaries, and a verify of at most 256
# rows (one row per request, or 16 requests at window 16) still takes one pass.
# On the GPU a whole-row top-p cut is the same only up to fp32 rounding:
# torch.cumsum picks its thread layout from the row count, so the cut can move
# with the pass size, as it already does with the batch size.
# A pass must also stay below 3000 rows: on ROCm, torch.sort over [rows, V]
# runs rocPRIM's segmented radix sort, which from 3000 segments on reads
# partition counts back on the host (a stream synchronization), so a CUDA graph
# capture of the whole-row sort would fail with hipErrorStreamCaptureUnsupported.
_TARGET_PROBS_CHUNK_ROWS = 256


def block_target_probs(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    sample_route: int,
    top_k_pad: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each verify row's normalized target law for block verification.

    ``softmax(logits / T)`` cut to the row's ``top_k`` best tokens and
    renormalized, then cut to the smallest prefix of that row with mass
    ``>= top_p`` and renormalized: FlashInfer's ``top_k_renorm_prob`` then
    ``top_p_renorm_prob``. Greedy rows (``top_k == 1``) are one-hot at the
    lowest-index argmax, the token whose one-hot q a greedy draft records,
    so their verify stays exactly greedy. On the top-k routes every row's
    top_k is finite and at most ``top_k_pad``, so only that many candidates are
    ranked; the other filtering routes sort whole rows. The rows are built in
    passes of ``_TARGET_PROBS_CHUNK_ROWS``, so the temporaries are one pass's
    and each whole-row sort stays small enough to capture on ROCm.
    Tensor-only, so it captures in a graph.

    Args:
        logits: ``[rows, V]`` target logits, vocabulary mask applied.
        temperature: ``[rows]`` fp32 temperature of each row's request.
        top_k: ``[rows]`` top-k (``TOP_K_DISABLED`` when off).
        top_p: ``[rows]`` top-p.
        sample_route: The batch's sampling route (which filters it uses).
        top_k_pad: Bound on every finite top_k on the top-k routes.
        out: ``[rows, V]`` contiguous fp32 to write the law into, or None.

    Returns:
        ``[rows, V]`` contiguous fp32 probabilities (``out`` when given).

    Raises:
        ValueError: ``out`` is not a contiguous fp32 tensor of ``logits``' shape.
    """
    if out is not None and (
        out.shape != logits.shape
        or out.dtype != torch.float32
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"block_target_probs: out must be contiguous fp32 {tuple(logits.shape)}, "
            f"got {out.dtype} {tuple(out.shape)}"
        )
    rows = logits.shape[0]
    if out is None and rows <= _TARGET_PROBS_CHUNK_ROWS:
        return _target_probs_pass(
            logits,
            temperature,
            top_k,
            top_p,
            sample_route=sample_route,
            top_k_pad=top_k_pad,
        )
    if out is None:
        out = torch.empty(
            (rows, logits.shape[1]), dtype=torch.float32, device=logits.device
        )
    for start in range(0, rows, _TARGET_PROBS_CHUNK_ROWS):
        stop = min(start + _TARGET_PROBS_CHUNK_ROWS, rows)
        _target_probs_pass(
            logits[start:stop],
            temperature[start:stop],
            top_k[start:stop],
            top_p[start:stop],
            sample_route=sample_route,
            top_k_pad=top_k_pad,
            out=out[start:stop],
        )
    return out


def _target_probs_pass(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    sample_route: int,
    top_k_pad: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One pass of ``block_target_probs`` over all of ``logits``' rows,
    written into ``out`` (a new tensor when None)."""
    scaled = torch.div(logits.float(), temperature.view(-1, 1))
    if sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
        # The law is the softmax itself: straight into out, with no copy.
        return torch.softmax(scaled, dim=-1, out=out)
    probs = torch.softmax(scaled, dim=-1)
    del scaled
    if sample_route in (_SAMPLE_ROUTE_GUMBEL_TOP_K, _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P):
        ranked, ids = torch.topk(probs, min(top_k_pad, probs.shape[1]), dim=-1)
    else:
        ranked, ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    ranks = torch.arange(ranked.shape[1], device=probs.device)
    keep = ranks.view(1, -1) < top_k.view(-1, 1)
    ranked = ranked.masked_fill(~keep, 0.0)
    ranked = ranked / ranked.sum(dim=-1, keepdim=True)
    top_p = top_p.view(-1, 1)
    keep &= (ranked.cumsum(dim=-1) - ranked < top_p) | (top_p >= 1.0 - _SAMPLING_EPS)
    kept = torch.zeros_like(probs).scatter_(1, ids, ranked.masked_fill(~keep, 0.0))
    del probs, ranked, ids, keep
    kept = torch.div(kept, kept.sum(dim=-1, keepdim=True), out=out)
    greedy = (top_k == 1).view(-1, 1)
    canonical = sampling_argmax(logits).to(torch.int64).clamp_min_(0).view(-1, 1)
    kept.masked_fill_(greedy, 0.0)
    kept.scatter_add_(1, canonical, greedy.to(kept.dtype))
    return kept


class TritonSamplingBackend(SamplingBackend):
    """TokenSpeed pool-state backend using Triton Gumbel-Max kernels."""

    _HAS_POOL_STATE = True
    _USES_OFFSET_POOL = True
    supports_tree_verify = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True

    def __init__(self, config: SamplingBackendConfig) -> None:
        super().__init__(config)
        # The rejection method is a server-wide choice read from the server
        # args like ``numerics``; block verification reads the dense draft q
        # the chain drafters record under speculative sampling.
        # Prefill draws the same proposals as Decode but sizes its local
        # verifier for a single target token.
        self._block_rejection = (
            global_server_args_dict["speculative_rejection_sample_method"] == "block"
        )
        self._block_verify = (
            self._block_rejection and config.max_draft_tokens_per_req > 1
        )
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
        and without a vocabulary mask when the server applies one. It then
        samples one gathered row on each route that reads whole rows.
        """
        device = shard.logits.device
        num_tokens_per_req = candidates.shape[1]
        masks: list[torch.Tensor | None] = [None]
        apply_mask = None
        if with_vocab_mask:
            from tokenspeed.runtime.grammar.base_grammar_backend import (
                get_apply_vocab_mask_func,
            )

            apply_mask = get_apply_vocab_mask_func("xgrammar")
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
                apply_vocab_mask=apply_mask,
                draft_q=draft_q,
                draft_probs=draft_probs,
                vocab_size=self.config.vocab_size,
                device=device,
            )

        saved = (self._sample_route, self._top_k_top_p_pad)
        self._sample_route = _SAMPLE_ROUTE_GUMBEL_TOP_K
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
                    # Prefill samples one anchor. Trees warm their own verifier
                    # with a real topology during the dummy forward.
                    if (
                        self.config.max_draft_tokens_per_req == 1
                        or self.config.draft_tree
                    ):
                        continue
                    self.verify(
                        LogitsProcessorOutput(
                            next_token_logits=None, vocab_shard=shard
                        ),
                        info(mask, num_tokens_per_req),
                        candidates,
                        tree=None,
                    )
            self._warm_whole_row_samples(
                LogitsProcessorOutput(
                    next_token_logits=None,
                    vocab_shard=shard.rows(slice(0, 1)),
                ),
                info(None, 1),
            )
        finally:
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
            skip_nan=False,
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
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_SAMPLE_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_local_logits = torch.empty(
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_SAMPLE_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_local_ids = torch.empty(
            (top_p_rows, top_p_blocks, _TOP_P_PARALLEL_SAMPLE_ATTEMPTS),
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
            (top_p_rows, _TOP_P_PARALLEL_SAMPLE_ATTEMPTS),
            dtype=torch.float32,
            device=config.device,
        )
        self._top_p_row_candidate_ids = torch.empty(
            (top_p_rows, _TOP_P_PARALLEL_SAMPLE_ATTEMPTS),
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
        # Each verify row has an accept bit and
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
        # A sampled tree's p' on the top-k routes as a table of each row's
        # kept tokens (target_probs_top_k_compact), where the platform has
        # the compact tree verify ops.
        self._tree_table_ids: torch.Tensor | None = None
        self._tree_table_probs: torch.Tensor | None = None
        verify_rows = max(config.max_bs * config.max_draft_tokens_per_req, 1)
        if (
            config.max_draft_tokens_per_req > 1 and not self._block_verify
        ) or config.draft_tree:
            self._target_probs = torch.empty(
                (verify_rows, vocab_size), dtype=torch.float32, device=config.device
            )
        if config.draft_tree:
            self._tree_coins = torch.empty(
                (config.max_bs, max(config.max_draft_tokens_per_req, 1)),
                dtype=torch.float32,
                device=config.device,
            )
            self._tree_final_coins = torch.empty(
                (config.max_bs,), dtype=torch.float32, device=config.device
            )
            self._tree_sampler = TreeRejectionSampler(config.max_bs, config.device)
            if eagle_harness_compact_tree_verify_available():
                self._tree_table_ids = torch.empty(
                    (verify_rows, _TOP_K_TOP_P_PAD),
                    dtype=torch.int32,
                    device=config.device,
                )
                self._tree_table_probs = torch.empty(
                    (verify_rows, _TOP_K_TOP_P_PAD),
                    dtype=torch.float32,
                    device=config.device,
                )
        if (
            config.max_draft_tokens_per_req > 1
            and not config.draft_tree
            and not self._block_verify
        ):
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

        # Block verification: prefix and residual coins. The block verifier
        # addresses pool-indexed RuntimeStates.draft_probs directly via
        # req_pool_indices, avoiding a [bs, N, V] gather buffer and copy.
        self._block_coins: torch.Tensor | None = None
        self._block_final_coins: torch.Tensor | None = None
        if self._block_verify:
            max_n = config.max_draft_tokens_per_req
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
        return not self._block_rejection

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        return SpeculativeSamplingPools(
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            seed=self._seed_pool,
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

        The executor validates each selected lane before these kernels read
        it. Only the unfiltered and finite top-k routes consume sparse rows.
        """
        bs, num_tokens_per_req = candidates.shape
        rows = bs * num_tokens_per_req
        if self._row_accept is None or self._row_token is None:
            raise RuntimeError(
                "verify received a draft q but the triton sampling backend was "
                "built for a single token"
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
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        offsets_pool: torch.Tensor,
        candidates: torch.Tensor,
        draft_q: DraftTreeQ,
        *,
        row_owners,
        query_start_loc,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify compact target rows against the recorded sparse walk."""
        rows = logits.shape[0]
        num_tokens_per_req = candidates.shape[1]
        if self._row_accept is None or self._row_token is None:
            raise RuntimeError("packed rejection requires multi-token verify buffers")
        row_accept = self._row_accept[:rows]
        row_token = self._row_token[:rows]
        if self._sample_route == _SAMPLE_ROUTE_GUMBEL_NO_FILTER:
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
        assert self._block_coins is not None and self._block_final_coins is not None
        bs, num_tokens_per_req = candidates.shape
        expected_geometry = (num_tokens_per_req, self.config.vocab_size)
        if (
            draft_probs.ndim != 3
            or num_tokens_per_req > self.config.max_draft_tokens_per_req
            or tuple(draft_probs.shape[1:]) != expected_geometry
        ):
            raise RuntimeError(
                f"draft_probs geometry {tuple(draft_probs.shape[1:])} / N="
                f"{num_tokens_per_req} does not match expected {expected_geometry}"
            )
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
            draft_probs=draft_probs,
            draft_pool_indices=req_pool_indices,
            reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
        )

    def _warm_sampling_variants(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
    ) -> None:
        """Compile the eager sampling routes during the startup warm-up.

        The warm decode and graph capture verify at 128 candidates only. An
        eager step whose finite top_k all fit in 64 selects 64
        (``_select_top_k_top_p_pad``), and the first token after a prefill is
        a one-row ``sample``; both compile their own top-k kernels. Sampling
        and verifying this step's logits at each count, with the same dtype
        and window as serving, compiles them before serving starts. The first
        token's sample on the other routes is ``_warm_whole_row_samples``.
        """
        logits = logits_output.next_token_logits
        saved = (self._sample_route, self._top_k_top_p_pad)
        self._warming_sampling_variants = True
        try:
            self._sample_route = _SAMPLE_ROUTE_GUMBEL_TOP_K
            first_row = dataclasses.replace(logits_output, next_token_logits=logits[:1])
            for pad in (_TOP_K_TOP_P_SMALL_PAD, _TOP_K_TOP_P_PAD):
                self._top_k_top_p_pad = pad
                self.sample(first_row, sampling_info[:1])
                self.verify(logits_output, sampling_info, candidates, tree=tree)
            self._warm_whole_row_samples(first_row, sampling_info[:1])
        finally:
            self._sample_route, self._top_k_top_p_pad = saved
            self._warming_sampling_variants = False

    def _warm_whole_row_samples(
        self, first_row: LogitsProcessorOutput, sampling_info: SamplingBatchInfo
    ) -> None:
        """Compile the one-row ``sample`` of the routes without a finite top-k.

        A request's first token is such a sample. With a draft, every decode
        step verifies instead, so graph capture compiles none of these kernels.
        The caller restores the sample route.
        """
        for route in (
            _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
            _SAMPLE_ROUTE_GUMBEL_TOP_P,
            _SAMPLE_ROUTE_GUMBEL_GENERIC,
        ):
            self._sample_route = route
            self.sample(first_row, sampling_info)

    supports_packed_verify = True
    supports_packed_verify_filters = True

    def packed_profile_variants(self, verify_width: int) -> tuple[str, ...]:
        variants = super().packed_profile_variants(verify_width)
        if verify_width > 1:
            variants = tuple(
                v for v in variants if v != CUDA_GRAPH_VARIANT_TRITON_NO_FILTER
            )
        # Only these routes have an exact sparse row rejection kernel.
        variants = tuple(
            v
            for v in variants
            if _CUDA_GRAPH_VARIANT_SAMPLE_ROUTES.get(v) in _POOL_TARGET_ROUTES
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
        return frozenset(("sparse",))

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
                "backend was built for a single token or "
                "draft_tree"
            )
        if self._sample_route not in _POOL_TARGET_ROUTES:
            # Unbounded top-p needs the whole row, including in mixed batches.
            slots = req_pool_indices.long().repeat_interleave(num_tokens_per_req)
            return block_target_probs(
                logits,
                self._temperature_pool[slots],
                self._top_k_pool[slots],
                self._top_p_pool[slots],
                sample_route=self._sample_route,
                top_k_pad=self._top_k_top_p_pad,
                out=self._target_probs[: logits.shape[0]],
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

    def _verify_dense_chain(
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
        target_probs = self._verify_target_probs(
            logits, req_pool_indices, candidates.shape[1]
        )
        if self.config.enable_output_logprobs:
            # Logprob gathering also indexes the unused tail after rejection.
            predict.copy_(target_probs.argmax(dim=-1))
        chain_verify_draft_probs(
            target_probs,
            draft_probs,
            candidates.to(torch.int32),
            req_pool_indices,
            self._seed_pool,
            offsets_pool,
            predict,
            accept_index,
            accept_length,
            reject_threshold=DRAFT_REJECT_THRESHOLD,
        )
        accept_length += 1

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
        (``TreeRejectionSampler``) against this route's p' (on the top-k
        routes, a table of each row's kept tokens where the platform has the
        compact tree verify ops), with uniforms keyed by the request's seed
        and each node's position. ``q_rows`` (int64 ``[bs]``) are the
        requests' rows of the draft q tables: the tree kernels read them as
        int64, unlike the int32 pool indices the pool kernels take."""
        if (
            self._tree_sampler is None
            or self._tree_coins is None
            or self._tree_final_coins is None
        ):
            raise RuntimeError(
                "verify received a sampled draft tree but the triton sampling "
                "backend was built without draft_tree"
            )
        bs, n = candidates.shape
        table_ids = None
        if self._tree_table_ids is not None and self._sample_route in _TOP_K_ROUTES:
            rows, pad = logits.shape[0], self._top_k_top_p_pad
            table_ids, target_probs = target_probs_top_k_compact(
                logits,
                req_pool_indices,
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._topk_verify_candidate_ids[:rows],
                self._topk_verify_candidate_logits[:rows],
                self._tree_table_ids[:rows, :pad],
                self._tree_table_probs[:rows, :pad],
                block_size=_TOP_K_TOP_P_SMALL_BLOCK_SIZE,
                top_k_pad=pad,
                num_tokens_per_req=n,
            )
        else:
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
            table_ids=table_ids,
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
        bs, num_tokens_per_req = candidates.shape
        if tree is None and num_tokens_per_req == 1:
            return self._verify_single(logits_output, sampling_info)
        if tree is None and sampling_info.draft_q is None and not self._block_verify:
            self._validate_draft_probs(sampling_info.draft_probs, num_tokens_per_req)

        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = (
            self._accept_index_buf[: bs * num_tokens_per_req]
            .view(bs, num_tokens_per_req)
            .fill_(-1)
        )
        accept_length = self._accept_length_buf[:bs]

        block = self._block_verify and tree is None and num_tokens_per_req > 1
        if block and sampling_info.draft_probs is None:
            raise RuntimeError(
                "block verification on this backend requires recorded draft "
                "probabilities"
            )
        if block:
            self._validate_draft_probs(sampling_info.draft_probs, num_tokens_per_req)
        # The dense rules read whole rows of p': a sampled draft tree's q
        # (tree.draft_q), or, under standard rejection, a chain's recorded
        # per-vocab q (draft_probs; the DFlash2 sparse q takes the row rule
        # below instead).
        dense_tree = tree is not None
        expand_sparse = (
            tree is None
            and sampling_info.draft_q is not None
            and self._sample_route not in _POOL_TARGET_ROUTES
        )
        dense_chain = (
            not block
            and tree is None
            and sampling_info.draft_probs is not None
            and sampling_info.draft_q is None
            and num_tokens_per_req > 1
        )
        logits = selected = logprob_values = None
        if self._selects_from_vocab_shard(logits_output) and not (
            block or dense_tree or dense_chain or expand_sparse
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
        elif expand_sparse:
            # The sparse kernels only handle unfiltered or bounded top-k rows.
            # Expand this batch alone, with a zero bonus row. Reindex the RNG
            # pools identically so the dense verifier uses the original keys.
            q = sampling_info.draft_q.dense_chain(
                req_pool_indices, self.config.vocab_size
            )
            target_probs = self._verify_target_probs(
                logits, req_pool_indices, num_tokens_per_req
            )
            if self.config.enable_output_logprobs:
                predict.copy_(target_probs.argmax(dim=-1))
            chain_verify_draft_probs(
                target_probs,
                torch.nn.functional.pad(q, (0, 0, 0, 1)),
                candidates.to(torch.int32),
                torch.arange(bs, dtype=torch.int32, device=logits.device),
                self._seed_pool.index_select(0, req_pool_indices),
                offsets_pool.index_select(0, req_pool_indices),
                predict,
                accept_index,
                accept_length,
                reject_threshold=DRAFT_REJECT_THRESHOLD,
            )
            accept_length += 1
        elif sampling_info.draft_q is not None:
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
        else:
            self._verify_dense_chain(
                logits,
                sampling_info.draft_probs,
                req_pool_indices,
                offsets_pool,
                candidates,
                predict,
                accept_index,
                accept_length,
            )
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
