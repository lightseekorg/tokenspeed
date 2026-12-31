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

"""Family entry points for direct-from-logits fused small-K sampling and verify."""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import resolve_enable_pdl
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

FUSED_SMALL_K_MAX_K = 128
FUSED_SMALL_K_MIN_VOCAB = 16384
FUSED_SMALL_K_MAX_VOCAB = (1 << 24) - 1
FUSED_SMALL_K_MAX_DRAFT = 8
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_small_k_supports(
    logits: torch.Tensor,
    *,
    num_draft: int,
) -> bool:
    """Return whether ``logits`` and ``num_draft`` meet the fused small-K contract."""
    if not logits.is_cuda or logits.ndim != 2 or logits.stride(1) != 1:
        return False
    if logits.dtype not in _SUPPORTED_DTYPES:
        return False
    vocab_size = logits.shape[1]
    if not (FUSED_SMALL_K_MIN_VOCAB <= vocab_size <= FUSED_SMALL_K_MAX_VOCAB):
        return False
    return 1 <= num_draft <= FUSED_SMALL_K_MAX_DRAFT


def fused_small_k_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    *,
    max_k: int,
    enable_pdl: bool | None,
) -> torch.Tensor:
    """Sample one token per row directly from logits under exact joint Top-K/Top-P.

    Rows with ``1 <= top_k <= max_k`` avoid full-vocabulary FP32 probability
    materialization while preserving exact full-vocabulary normalization
    statistics ``(row_max, Z_full)`` for ``filter_apply_order="joint"``. Rows
    outside ``[1, max_k]`` (such as pure Top-P or unfiltered rows) or hitting
    tie-capacity overflow are handled seamlessly by the zero-sync conditional
    fallback without host synchronization.

    Args:
        logits: ``[rows, vocab]`` BF16/FP16/FP32 CUDA logits with stride-1 vocab.
        temperatures: Contiguous FP32 ``[rows]`` per-row temperatures.
        top_ks: Contiguous int32 ``[rows]`` per-row top-K limits.
        top_ps: Contiguous FP32 ``[rows]`` per-row top-P thresholds.
        seeds: Contiguous int64 ``[rows]`` per-row RNG seeds.
        offsets: Contiguous int64 ``[rows]`` per-row RNG offsets.
        out: Contiguous int32 ``[>= rows]`` destination token IDs.
        max_k: Maximum finite K served by the small-K fast path (power of two
            <= 128).
        enable_pdl: Explicit PDL override, or None to follow ``pdl_enabled()``.

    Returns:
        ``out[:rows]`` written in place.
    """
    if not fused_small_k_supports(logits, num_draft=1):
        raise ValueError(
            f"fused_small_k_sample does not support logits {tuple(logits.shape)} "
            f"{logits.dtype} stride={logits.stride()}"
        )
    if not (1 <= max_k <= FUSED_SMALL_K_MAX_K):
        raise ValueError(f"max_k must be in [1, {FUSED_SMALL_K_MAX_K}], got {max_k}")
    rows = logits.shape[0]
    device = logits.device
    for name, t, dtype in (
        ("temperatures", temperatures, torch.float32),
        ("top_ks", top_ks, torch.int32),
        ("top_ps", top_ps, torch.float32),
        ("seeds", seeds, torch.int64),
        ("offsets", offsets, torch.int64),
    ):
        if (
            t.shape != (rows,)
            or t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"fused_small_k_sample: {name} must be contiguous {dtype} "
                f"of shape ({rows},) on {device}"
            )
    if (
        out.ndim != 1
        or out.shape[0] < rows
        or out.dtype != torch.int32
        or out.device != device
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"fused_small_k_sample: out must be contiguous int32 of length >= {rows}"
        )
    if rows == 0:
        return out[:0]

    # Ensure triton implementation is imported and registered.
    from tokenspeed_kernel.ops.sampling.triton import (
        fused_small_k as _triton_fused_small_k,
    )

    del _triton_fused_small_k
    kernel = select_kernel(
        "sampling",
        "fused_small_k_sample",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )
    return kernel(
        logits,
        temperatures,
        top_ks,
        top_ps,
        seeds,
        offsets,
        out,
        max_k=max_k,
        enable_pdl=resolve_enable_pdl(enable_pdl),
    )


def fused_small_k_chain_verify(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_pool_indices: torch.Tensor | None,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    *,
    max_k: int,
    reject_draft_prob_threshold: float,
    seed_unscored_argmax: bool,
    greedy_raw_logit_argmax: bool,
    enable_pdl: bool | None,
    draft_q: torch.Tensor | None = None,
    draft_q_ids: torch.Tensor | None = None,
    draft_q_slot: torch.Tensor | None = None,
    draft_q_pos: torch.Tensor | None = None,
) -> None:
    """Verify draft chains directly from target logits under Top-K-first then Top-P.

    Avoids materializing full-vocabulary FP32 ``probs`` and ``target_probs``
    and replaces the full-vocabulary ``draft_probs`` scan with ``<= max_k``
    scalar gathers per verified request. Accepts either dense ``draft_probs``
    or sparse ``DraftTreeQ`` tables (``draft_q``, ``draft_q_ids``,
    ``draft_q_slot``, ``draft_q_pos``).

    Args:
        logits: ``[bs * N, vocab]`` BF16/FP16/FP32 CUDA target logits.
        temperatures: Contiguous FP32 ``[bs * N]`` per-row temperatures.
        top_ks: Contiguous int32 ``[bs * N]`` per-row top-K limits.
        top_ps: Contiguous FP32 ``[bs * N]`` per-row top-P thresholds.
        candidates: Contiguous int32 ``[bs, N]`` draft token chains.
        coins: Contiguous FP32 ``[bs, N]`` acceptance uniforms.
        final_coins: Contiguous FP32 ``[bs]`` residual/bonus uniforms.
        draft_probs: Optional contiguous FP32 ``[pool_or_bs, N, vocab]`` dense
            proposal table (mutually exclusive with sparse ``draft_q``).
        draft_pool_indices: Optional contiguous int32 ``[bs]`` pool slots.
        predicts: Contiguous int32 ``[>= bs * N]`` output token buffer.
        accept_index: Contiguous int32 ``[bs, N]`` accepted index buffer.
        accept_token_num: Contiguous int32 ``[bs]`` accepted count buffer.
        max_k: Maximum finite K served by the small-K fast path (<= 128).
        reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
        seed_unscored_argmax: Whether to pre-seed ``predicts`` with each row's
            top-1 token ID (used when output logprobs are enabled).
        greedy_raw_logit_argmax: When True, ``top_k == 1`` rows select the
            lowest-index maximum raw logit (matching deferred large-vocabulary
            verification) rather than ranking FP32 softmax probabilities.
        enable_pdl: Explicit PDL override, or None to follow ``pdl_enabled()``.
        draft_q: Optional contiguous FP32 ``[pool_or_bs, S, K_q]`` sparse
            proposal probabilities (with ``S >= N - 1`` and ``K_q >= 1``).
        draft_q_ids: Optional contiguous int32 ``[pool_or_bs, S, K_q]`` token IDs.
        draft_q_slot: Optional contiguous int32 ``[pool_or_bs, >= N]`` step slots.
        draft_q_pos: Optional contiguous int32 ``[pool_or_bs, >= N]`` position hints.
    """
    if (
        candidates.ndim != 2
        or candidates.dtype != torch.int32
        or not candidates.is_contiguous()
    ):
        raise ValueError("candidates must be contiguous int32 [bs, N]")
    batch_size, num_draft = candidates.shape
    if not (2 <= num_draft <= FUSED_SMALL_K_MAX_DRAFT):
        raise ValueError(
            f"num_draft must be in [2, {FUSED_SMALL_K_MAX_DRAFT}], got {num_draft}"
        )
    if not fused_small_k_supports(logits, num_draft=num_draft):
        raise ValueError(
            f"fused_small_k_chain_verify does not support logits "
            f"{tuple(logits.shape)} {logits.dtype} stride={logits.stride()}"
        )
    if not (1 <= max_k <= FUSED_SMALL_K_MAX_K):
        raise ValueError(f"max_k must be in [1, {FUSED_SMALL_K_MAX_K}], got {max_k}")
    rows, vocab_size = logits.shape
    if rows != batch_size * num_draft:
        raise ValueError(
            f"logits rows {rows} != batch_size * num_draft ({batch_size * num_draft})"
        )
    device = logits.device
    for name, t, shape, dtype in (
        ("temperatures", temperatures, (rows,), torch.float32),
        ("top_ks", top_ks, (rows,), torch.int32),
        ("top_ps", top_ps, (rows,), torch.float32),
        ("coins", coins, (batch_size, num_draft), torch.float32),
        ("final_coins", final_coins, (batch_size,), torch.float32),
        ("accept_index", accept_index, (batch_size, num_draft), torch.int32),
        ("accept_token_num", accept_token_num, (batch_size,), torch.int32),
    ):
        if (
            t.shape != shape
            or t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"fused_small_k_chain_verify: {name} must be contiguous {dtype} "
                f"of shape {shape} on {device}"
            )
    if (
        predicts.ndim != 1
        or predicts.shape[0] < rows
        or predicts.dtype != torch.int32
        or predicts.device != device
        or not predicts.is_contiguous()
    ):
        raise ValueError(
            f"fused_small_k_chain_verify: predicts must be contiguous int32 of length >= {rows}"
        )

    sparse_args = (draft_q, draft_q_ids, draft_q_slot, draft_q_pos)
    has_any_sparse = any(t is not None for t in sparse_args)
    if has_any_sparse:
        if draft_probs is not None:
            raise ValueError(
                "fused_small_k_chain_verify: draft_probs and sparse draft_q "
                "tables are mutually exclusive"
            )
        if any(t is None for t in sparse_args):
            raise ValueError(
                "fused_small_k_chain_verify: draft_q, draft_q_ids, draft_q_slot, "
                "and draft_q_pos must all be provided together"
            )
        assert (
            draft_q is not None
            and draft_q_ids is not None
            and draft_q_slot is not None
            and draft_q_pos is not None
        )
        if (
            draft_q.ndim != 3
            or draft_q_ids.shape != draft_q.shape
            or draft_q_slot.ndim != 2
            or draft_q_pos.shape != draft_q_slot.shape
            or draft_q.shape[0] != draft_q_slot.shape[0]
            or draft_q.shape[1] < num_draft - 1
            or draft_q.shape[2] < 1
            or draft_q_slot.shape[1] < num_draft
            or draft_q.dtype != torch.float32
            or draft_q_ids.dtype != torch.int32
            or draft_q_slot.dtype != torch.int32
            or draft_q_pos.dtype != torch.int32
            or draft_q.device != device
            or draft_q_ids.device != device
            or draft_q_slot.device != device
            or draft_q_pos.device != device
            or not draft_q.is_contiguous()
            or not draft_q_ids.is_contiguous()
            or not draft_q_slot.is_contiguous()
            or not draft_q_pos.is_contiguous()
        ):
            raise ValueError(
                "fused_small_k_chain_verify: invalid sparse draft_q table "
                "shapes, dtypes, devices, or contiguity"
            )
        if draft_pool_indices is None and draft_q.shape[0] < batch_size:
            raise ValueError(
                f"fused_small_k_chain_verify: draft_q.shape[0] ({draft_q.shape[0]}) "
                f"must be >= batch_size ({batch_size}) when draft_pool_indices is None"
            )
    else:
        if draft_probs is None:
            raise ValueError(
                "fused_small_k_chain_verify: either draft_probs or sparse "
                "draft_q tables must be provided"
            )
        if (
            draft_probs.ndim != 3
            or draft_probs.shape[1:] != (num_draft, vocab_size)
            or draft_probs.dtype != torch.float32
            or draft_probs.device != device
            or not draft_probs.is_contiguous()
        ):
            raise ValueError(
                f"fused_small_k_chain_verify: draft_probs must be contiguous fp32 "
                f"[*, {num_draft}, {vocab_size}] on {device}"
            )
        if draft_pool_indices is None and draft_probs.shape[0] != batch_size:
            raise ValueError(
                f"fused_small_k_chain_verify: draft_probs.shape[0] ({draft_probs.shape[0]}) "
                f"must equal batch_size ({batch_size}) when draft_pool_indices is None"
            )
    if draft_pool_indices is not None and (
        draft_pool_indices.shape != (batch_size,)
        or draft_pool_indices.dtype != torch.int32
        or draft_pool_indices.device != device
        or not draft_pool_indices.is_contiguous()
    ):
        raise ValueError(
            f"fused_small_k_chain_verify: draft_pool_indices must be contiguous int32 ({batch_size},)"
        )
    if batch_size == 0:
        return

    from tokenspeed_kernel.ops.sampling.triton import (
        fused_small_k as _triton_fused_small_k,
    )

    del _triton_fused_small_k
    kernel = select_kernel(
        "sampling",
        "fused_small_k_chain_verify",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )
    kernel(
        logits,
        temperatures,
        top_ks,
        top_ps,
        candidates,
        coins,
        final_coins,
        draft_probs,
        draft_pool_indices,
        predicts,
        accept_index,
        accept_token_num,
        max_k=max_k,
        reject_draft_prob_threshold=reject_draft_prob_threshold,
        seed_unscored_argmax=seed_unscored_argmax,
        greedy_raw_logit_argmax=bool(greedy_raw_logit_argmax),
        enable_pdl=resolve_enable_pdl(enable_pdl),
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
    )


__all__ = [
    "FUSED_SMALL_K_MAX_DRAFT",
    "FUSED_SMALL_K_MAX_K",
    "FUSED_SMALL_K_MAX_VOCAB",
    "FUSED_SMALL_K_MIN_VOCAB",
    "fused_small_k_chain_verify",
    "fused_small_k_sample",
    "fused_small_k_supports",
]
