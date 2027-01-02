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

"""Sampling kernel entry points."""

from __future__ import annotations

# ``tokenspeed_kernel.ops.sampling.torch`` (the portable leaves) is imported
# below for registration and would rebind the bare name ``torch`` in this
# package namespace, hence the alias.
import functools

import torch as _torch
from tokenspeed_kernel.ops.sampling._argmax_mask import (
    _mask_argmax_result,
    _validate_argmax_mask,
)
from tokenspeed_kernel.ops.sampling._constants import (
    FUSED_TOPK_TOPP_MAX_K,
    SELECTED_LOGPROBS_BLOCK,
    VOCAB_SHARD_DRAFT_BLOCK,
    VOCAB_SHARD_DRAFT_FIELDS,
)
from tokenspeed_kernel.ops.sampling._deferred_target import DeferredTargetProbs
from tokenspeed_kernel.ops.sampling._dspark_markov import (
    DsparkMarkovSampleWorkspace,
    dspark_markov_sample_workspace,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    capturing_cuda_graph_for_if_node,
    single_stream_fused_topk_topp,
)
from tokenspeed_kernel.ops.sampling.draft import (
    DraftSampleWorkspace,
    draft_sample_and_record,
    draft_sample_workspace,
)
from tokenspeed_kernel.ops.sampling.full_vocab import FullVocabTopK
from tokenspeed_kernel.ops.sampling.fused_small_k import (
    FUSED_SMALL_K_MAX_DRAFT,
    FUSED_SMALL_K_MAX_K,
    FUSED_SMALL_K_MAX_VOCAB,
    FUSED_SMALL_K_MIN_VOCAB,
    fused_small_k_chain_verify,
    fused_small_k_sample,
    fused_small_k_supports,
)
from tokenspeed_kernel.ops.sampling.logprob import blockwise_logprobs
from tokenspeed_kernel.ops.sampling.positions import prepare_sampling_offsets
from tokenspeed_kernel.ops.sampling.synthetic import (
    sample_synthetic_targets,
    write_synthetic_verify_outputs,
)
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "DeferredTargetProbs",
    "DraftSampleWorkspace",
    "draft_sample_and_record",
    "draft_sample_workspace",
    "DsparkMarkovSampleWorkspace",
    "SELECTED_LOGPROBS_BLOCK",
    "apply_vocab_mask",
    "argmax",
    "dspark_markov_sample_workspace",
    "dspark_markov_softmax",
    "dspark_markov_softmax_inplace",
    "dspark_markov_softmax_untracked",
    "dspark_markov_softmax_inplace_untracked",
    "dspark_probs_sample_direct",
    "dspark_probs_scatter_and_sample",
    "dspark_probs_scatter_filtered",
    "eagle4_candidate_supports",
    "eagle4_candidate_tail",
    "eagle4_shard_topk",
    "blockwise_logprobs",
    "capturing_cuda_graph_for_if_node",
    "chain_verify_coins",
    "FUSED_SMALL_K_MAX_DRAFT",
    "FUSED_SMALL_K_MAX_K",
    "FUSED_SMALL_K_MAX_VOCAB",
    "FUSED_SMALL_K_MIN_VOCAB",
    "FUSED_TOPK_TOPP_MAX_K",
    "FullVocabTopK",
    "fused_small_k_chain_verify",
    "fused_small_k_sample",
    "fused_small_k_supports",
    "prepare_sampling_offsets",
    "sample_synthetic_targets",
    "single_stream_fused_topk_topp",
    "VOCAB_SHARD_DRAFT_BLOCK",
    "VOCAB_SHARD_DRAFT_FIELDS",
    "vocab_shard_draft_record",
    "vocab_shard_draft_stats",
    "vocab_shard_draft_stats_width",
    "vocab_shard_logprob_blocks",
    "vocab_shard_logprob_layout",
    "vocab_shard_logprobs",
    "vocab_shard_logprobs_supports",
    "vocab_shard_topk",
    "vocab_shard_topk_chunks",
    "vocab_shard_topk_supports",
    "vocab_topk_merge",
    "vocab_topk_merge_supports",
    "write_synthetic_verify_outputs",
]

_SUPPORTED_DTYPES = (_torch.float16, _torch.bfloat16, _torch.float32)
_SUPPORTED_OUT_DTYPES = (_torch.int32, _torch.int64)


def apply_vocab_mask(logits: _torch.Tensor, vocab_mask: _torch.Tensor) -> None:
    """Apply a packed int32 grammar mask to the covered logits in place."""
    signature = format_signature(
        logits=dense_tensor_format(logits.dtype),
        mask=dense_tensor_format(vocab_mask.dtype),
    )
    select_kernel("sampling", "apply_vocab_mask", signature)(logits, vocab_mask)


def chain_verify_coins(
    slots: _torch.Tensor,
    seed_pool: _torch.Tensor,
    offsets_pool: _torch.Tensor,
    *,
    coins: _torch.Tensor,
    final_coins: _torch.Tensor,
) -> None:
    """Fill the verifier's accept and residual/bonus coins in (0, 1).

    Args:
        slots: Int32 or int64 [B] pool indices in verify row order.
        seed_pool: Contiguous int64 request seeds, indexed by slot.
        offsets_pool: Contiguous int64 first target positions, indexed by slot.
            Positions must be in ``[0, 2**31)`` for the Philox counter layout.
            Runtime requests are bounded by the scheduler's
            ``CapacityModel::MaxRequestTokenLimit``, which reserves headroom
            for verify windows, overlapping steps, and block rounding.
        coins: Contiguous fp32 [B, N] accept coin output.
        final_coins: Contiguous fp32 [B] residual/bonus coin output.

    Returns:
        None. Both output buffers are written in place.
    """
    if coins.ndim != 2 or coins.dtype != _torch.float32 or not coins.is_contiguous():
        raise ValueError("chain verify needs contiguous fp32 [B, N] accept coins")
    rows, width = coins.shape
    if not 0 < width < 2**32:
        raise ValueError("chain verify width must fit a positive uint32")
    if (
        final_coins.shape != (rows,)
        or final_coins.dtype != _torch.float32
        or not final_coins.is_contiguous()
    ):
        raise ValueError("chain verify needs contiguous fp32 [B] final coins")
    if slots.shape != (rows,) or slots.dtype not in (_torch.int32, _torch.int64):
        raise ValueError("chain verify needs int32/int64 [B] request slots")
    if (
        seed_pool.ndim != 1
        or offsets_pool.shape != seed_pool.shape
        or any(
            t.dtype != _torch.int64 or not t.is_contiguous()
            for t in (seed_pool, offsets_pool)
        )
    ):
        raise ValueError("chain verify needs contiguous int64 seed and position pools")
    if any(
        t.device != coins.device for t in (slots, seed_pool, offsets_pool, final_coins)
    ):
        raise ValueError("chain verify coin tensors must share a device")
    if rows == 0:
        return
    kernel = select_kernel(
        "sampling",
        "chain_verify_coins",
        format_signature(coins=dense_tensor_format(coins.dtype)),
    )
    kernel(slots, seed_pool, offsets_pool, coins=coins, final_coins=final_coins)


def _validate_argmax_out(logits: _torch.Tensor, out: _torch.Tensor) -> None:
    if out.shape != (logits.shape[0],):
        raise ValueError(
            f"out must have shape (M,)={(logits.shape[0],)}, got {tuple(out.shape)}"
        )
    if out.dtype not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"out must be int32 or int64; got {out.dtype}")
    if out.device != logits.device:
        raise ValueError("out must be on the same device as logits")


def _argmax_torch_fallback(
    logits: _torch.Tensor,
    *,
    out: _torch.Tensor | None = None,
) -> _torch.Tensor:
    if out is not None:
        _validate_argmax_out(logits, out)
    result = _torch.argmax(logits, dim=-1)
    if out is not None:
        out.copy_(result)
        return out
    return result


def argmax(
    logits: _torch.Tensor,
    *,
    active_mask: _torch.Tensor | None = None,
    out: _torch.Tensor | None = None,
    solution: str | None = None,
    override: str | None = None,
) -> _torch.Tensor:
    """Return row-wise argmax indices over the last logits dimension.

    Args:
        active_mask: Optional bool ``[M]`` mask on the logits device. Inactive rows return
            zero; active rows retain the selected leaf's exact result. Omission
            computes every row. Unsupported leaves compute then mask their result.
        logits: Input logits with shape ``(M, N)``. The argmax is taken
            over the last dimension.
        out: Optional output buffer with shape ``(M,)`` and dtype int32 or
            int64 on the same device as ``logits``.
        solution: Optional kernel solution to force through normal selection.
        override: Optional exact kernel-name or solution override.

    NaN handling:
        Kernel-backed sampling paths treat NaNs as invalid candidates.
        Rows with at least one non-NaN value return the index of the
        maximum non-NaN value, with ties broken toward the lowest index.
        Rows with no valid non-NaN values return the ``-1`` sentinel.
        Unsupported inputs fall back to ``torch.argmax`` semantics.

    Returns:
        A tensor containing argmax indices for each row of ``logits``.
    """
    if active_mask is not None:
        _validate_argmax_mask(logits, active_mask)
    if (
        logits.dim() != 2
        or logits.shape[0] == 0
        or not logits.is_cuda
        or logits.dtype not in _SUPPORTED_DTYPES
    ):
        return _mask_argmax_result(_argmax_torch_fallback(logits, out=out), active_mask)

    signature = format_signature(logits=dense_tensor_format(logits.dtype))
    try:
        kernel = select_kernel(
            "sampling",
            "argmax",
            signature,
            solution=solution,
            override=override,
        )
    except NoKernelFoundError:
        return _mask_argmax_result(_argmax_torch_fallback(logits, out=out), active_mask)

    shape_params = {
        "M": logits.shape[0],
        "N": logits.shape[1],
        "has_out": out is not None,
    }
    ShapeCapture.get().record(
        "sampling", "argmax", kernel.name, logits.dtype, shape_params
    )
    with kernel_scope(
        "sampling", "argmax", logits.dtype, kernel_name=kernel.name, **shape_params
    ):
        if active_mask is not None:
            spec = KernelRegistry.get().get_by_name(kernel.name)
            if spec is not None and "active_mask" in spec.features:
                return kernel(logits, out=out, active_mask=active_mask)
        return _mask_argmax_result(kernel(logits, out=out), active_mask)


# The CUDA shard top-k's widest launch: 8-CTA clusters of 1024 threads x 32
# elements.
_EAGLE4_MAX_SHARD_VOCAB = 8 * 1024 * 32


def eagle4_candidate_supports(
    dtype: _torch.dtype, shard_vocab: int, num_candidates: int, ranks: int
) -> bool:
    """Whether the EAGLE-4 candidate head kernels cover a head.

    Args:
        dtype: The candidate scores' and logits' dtype; bf16 only.
        shard_vocab: Tokens per vocab shard, ``num_candidates`` to 262144.
        num_candidates: Candidates per shard and kept after the all-gather
            (NC): 32, 64, 128 or 256.
        ranks: Vocab shards (R), with ``ranks * num_candidates <= 1024``.

    Returns:
        True when both ``eagle4_shard_topk`` and ``eagle4_candidate_tail``
        take the head. The tail also takes a draft top-k of at most 32.
    """
    return (
        dtype == _torch.bfloat16
        and num_candidates <= shard_vocab <= _EAGLE4_MAX_SHARD_VOCAB
        and num_candidates in (32, 64, 128, 256)
        and ranks * num_candidates <= 1024
    )


def eagle4_shard_topk(
    scores: _torch.Tensor,
    k: int,
    vocab_start: int,
    global_ids: _torch.Tensor,
) -> None:
    """The EAGLE-4 candidate head's per-shard selection, before the all-gather.

    Writes ``torch.topk(scores, k, dim=-1, sorted=False).indices +
    vocab_start`` in CUDA's order on every platform: the ids of keys above the
    k-th largest by position, then the first k-th largest ties by position.

    Args:
        scores: ``[M, N]`` bf16 scores of a vocab shard, unit column stride.
        k: Ids kept per row.
        vocab_start: The vocab id of the shard's column 0.
        global_ids: ``[M, k]`` int64 destination, unit column stride; any row
            stride.
    """
    kernel = select_kernel(
        "sampling",
        "eagle4_shard_topk",
        format_signature(scores=dense_tensor_format(scores.dtype)),
    )
    kernel(scores, k, vocab_start, global_ids)


def eagle4_candidate_tail(
    cand_logits: _torch.Tensor,
    cand_tokens: _torch.Tensor,
    top_k: int,
    logits_out: _torch.Tensor,
    tokens_out: _torch.Tensor,
    topk_probs: _torch.Tensor | None,
    topk_tokens: _torch.Tensor | None,
) -> None:
    """Everything after the EAGLE-4 candidate all-gather, in one launch.

    The same, bit for bit, as::

        logits, pos = torch.topk(gathered_logits, NC, sorted=False)  # R > 1 only
        tokens = torch.gather(gathered_tokens, -1, pos)
        logits = logits.float()
        top = torch.topk(torch.softmax(logits, -1), top_k, -1)  # top_k > 0 only
        top_tokens = torch.gather(tokens, -1, top.indices)

    where ``gathered_*`` concatenates the ``R`` rank blocks. The NC-way top-k
    keeps CUDA's order, as ``eagle4_shard_topk``.

    Args:
        cand_logits: ``[R, M, NC]`` bf16 view of the gathered rank blocks, any
            rank and row strides, unit column stride.
        cand_tokens: ``[R, M, NC]`` int64 ids alike.
        top_k: Draft top-k, 0 to skip it.
        logits_out: Contiguous ``[M, NC]`` fp32 candidate logits.
        tokens_out: Contiguous ``[M, NC]`` int64 candidate ids; not written
            when R == 1.
        topk_probs: Contiguous ``[M, top_k]`` fp32, or None when top_k is 0.
        topk_tokens: Contiguous ``[M, top_k]`` int64, or None when top_k is 0.
    """
    kernel = select_kernel(
        "sampling",
        "eagle4_candidate_tail",
        format_signature(cand_logits=dense_tensor_format(cand_logits.dtype)),
    )
    kernel(
        cand_logits, cand_tokens, top_k, logits_out, tokens_out, topk_probs, topk_tokens
    )


# A column rides in the low 15 bits of a selection key next to its value key
# (16 bits for 16-bit logits, 32 for fp32), so one selection program takes at
# most this many columns.
_VOCAB_TOPK_MAX_PROGRAM_COLUMNS = 1 << 15
# The merge holds every candidate of a row in one program, its rank-major
# slot in 16 bits next to a 32-bit value key.
_VOCAB_TOPK_MAX_MERGE_CANDIDATES = 1 << 12
# Columns one program selects from. A whole vocab shard in one program leaves
# most CUs idle at a few rows; chunks select in parallel, then one program per
# row merges their candidates.
_VOCAB_TOPK_CHUNK_COLUMNS = 2048


def vocab_shard_topk_supports(dtype: _torch.dtype, shard_columns: int, k: int) -> bool:
    """Whether ``vocab_shard_topk`` takes a shard of this geometry.

    Args:
        dtype: The shard logits' dtype.
        shard_columns: Columns in the shard.
        k: Candidates kept per row.
    """
    return (
        dtype in (_torch.bfloat16, _torch.float16, _torch.float32)
        and 1 <= k <= shard_columns
        and (
            shard_columns <= _VOCAB_TOPK_MAX_PROGRAM_COLUMNS
            or vocab_shard_topk_chunks(shard_columns, k) > 1
        )
    )


def vocab_shard_topk_chunks(shard_columns: int, k: int) -> int:
    """Selection programs ``vocab_shard_topk`` splits each shard row over.

    Chunks of about ``_VOCAB_TOPK_CHUNK_COLUMNS`` columns, as long as each
    chunk holds ``k`` columns and the merge takes every chunk's ``k``
    candidates; otherwise 1, the whole row in one program.

    Args:
        shard_columns: Columns in the shard.
        k: Candidates kept per row.
    """
    chunks = -(-shard_columns // _VOCAB_TOPK_CHUNK_COLUMNS)
    if -(-shard_columns // chunks) < k or not vocab_topk_merge_supports(chunks, k):
        return 1
    return chunks


def vocab_topk_merge_supports(ranks: int, k: int) -> bool:
    """Whether ``vocab_topk_merge`` takes ``ranks`` blocks of ``k`` pairs."""
    return k >= 1 and ranks * k <= _VOCAB_TOPK_MAX_MERGE_CANDIDATES


def vocab_shard_topk(
    logits: _torch.Tensor,
    k: int,
    logit_scale: float | None,
    vocab_start: int,
    out: _torch.Tensor,
    *,
    softcap: float | None,
    softcap_form: str | None,
    vocab_mask: _torch.Tensor | None,
    values_out: _torch.Tensor | None,
    halo_out: _torch.Tensor | None,
    skip_nan: bool = False,
) -> None:
    """One vocab shard's ``k`` best logits and their global ids, packed for
    the all-gather ``vocab_topk_merge`` reads.

    Args:
        logits: ``[M, N]`` 16-bit or fp32 logits of the shard, unit column
            stride; ``vocab_shard_topk_supports`` must hold.
        k: Candidates kept per row.
        logit_scale: Multiplier applied to every logit (rounded to the logits'
            dtype) before the selection, or None.
        vocab_start: Global vocab id of shard column 0.
        out: ``[M, 2 * k]`` fp32: the values, then the global ids as exact
            fp32 integers, in descending value order (lowest column first
            among equal values).
        softcap: Final logit softcapping ``c`` in ``c * tanh(x / c)``, applied
            after the scale and rounded to the logits' dtype before the
            selection (as the logits processor writes softcapped logits), or
            None. ``vocab_topk_merge`` can instead cap the kept values.
        softcap_form: How the softcap computes, matching the logits
            processor: ``"sigmoid"`` (``c * (2 * sigmoid(2 x / c) - 1)``, its
            fused softcap) or ``"tanh"`` (``activation.triton.tanh_softcap``);
            None without a softcap.
        vocab_mask: Contiguous int32 ``[M, ceil(V / 32)]`` whole-vocabulary
            token bitmask (bit ``t % 32`` of word ``t // 32`` set when token
            ``t`` is allowed, the xgrammar layout); disallowed logits become
            ``-inf`` before the selection. None for no mask.
        values_out: ``[M, >= vocab_start + N]`` tensor of the logits' dtype,
            unit column stride, receiving the final (scaled, capped, masked)
            logits at their global columns for
            :func:`vocab_shard_logprob_blocks`, or None.
        halo_out: fp32 ``[M, H]``, unit column stride, receiving the final
            logits of the shard's first ``H`` columns (the halo of
            :func:`vocab_shard_logprob_layout`), or None. Given with
            ``values_out``.
        skip_nan: Select as :func:`argmax` documents: NaNs (after the mask) are no
            candidates and -0.0 ties with +0.0. A slot without a candidate
            gets value NaN and id -1. By default a NaN ranks largest, as in
            ``torch.topk``.
    """
    signature = format_signature(logits=dense_tensor_format(logits.dtype))
    traits = {
        "n": logits.shape[1],
        "k": k,
        "softcap": softcap is not None,
        "softcap_form": softcap_form,
        "vocab_mask": vocab_mask is not None,
        "values_out": values_out is not None,
        "halo_out": halo_out is not None,
        "skip_nan": skip_nan,
    }
    kernel = select_kernel("sampling", "vocab_shard_topk", signature, traits=traits)
    kernel(
        logits,
        k,
        logit_scale,
        vocab_start,
        out,
        softcap=softcap,
        softcap_form=softcap_form,
        vocab_mask=vocab_mask,
        values_out=values_out,
        halo_out=halo_out,
        skip_nan=skip_nan,
    )


def vocab_topk_merge(
    pairs: _torch.Tensor,
    k: int,
    softcap: float | None,
    ids_out: _torch.Tensor,
    values_out: _torch.Tensor,
    skip_nan: bool = False,
) -> None:
    """Every rank's ``vocab_shard_topk`` pairs to each row's sorted ``k`` best.

    Args:
        pairs: ``[R, M, 2 * k]`` fp32 view of the gathered rank blocks, any
            rank and row strides, unit column stride.
        k: Candidates kept per row.
        softcap: Final logit softcapping ``c`` in ``c * tanh(x / c)`` applied
            to the kept values, or None.
        ids_out: Contiguous ``[M, k]`` int64 or int32 global ids, descending
            value order, lowest rank-major slot first among equal values.
        values_out: Contiguous ``[M, k]`` fp32 values, in the same order.
        skip_nan: The pairs come from a ``skip_nan`` selection: those whose
            value is NaN are no candidates, and a slot without a candidate
            gets value NaN and id -1.
    """
    kernel = select_kernel(
        "sampling",
        "vocab_topk_merge",
        format_signature(pairs=dense_tensor_format(pairs.dtype)),
    )
    kernel(pairs, k, softcap, ids_out, values_out, skip_nan=skip_nan)


def vocab_shard_draft_stats_width(shard_columns: int) -> int:
    """The fp32 columns per row of ``vocab_shard_draft_stats``' output for a shard of ``shard_columns``.

    Args:
        shard_columns: Columns in the shard.

    Returns:
        One block of ``VOCAB_SHARD_DRAFT_FIELDS`` partials per
        ``VOCAB_SHARD_DRAFT_BLOCK`` columns.
    """
    blocks = -(-shard_columns // VOCAB_SHARD_DRAFT_BLOCK)
    return blocks * VOCAB_SHARD_DRAFT_FIELDS


def vocab_shard_draft_stats(
    logits: _torch.Tensor,
    vocab_start: int,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    offsets_pool: _torch.Tensor,
    out: _torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
) -> None:
    """Reduce one rank's shard of draft logits to the partials every rank gathers.

    The first half of sampling a draft token from ``q = softmax(logits / T)``
    over a vocabulary-parallel head without gathering the logits: each block
    of ``VOCAB_SHARD_DRAFT_BLOCK`` columns yields the maximum and exp-sum of
    ``logits / T``, the best Gumbel-max score (noise keyed by slot seed,
    slot offset and global token id, as ``gumbel_sample_from_pools``) and the
    largest logit with their lowest global ids, and a count of non-finite
    values. ``vocab_shard_draft_record`` combines the ranks' partials.

    Args:
        logits: ``[M, N]`` raw head logits of one vocabulary shard (before
            the processor's scale and softcap), unit column stride.
        vocab_start: Global token id of shard column 0.
        slots: ``[>= M]`` int32 or int64 pool slot of each row.
        temperature_pool: ``[P]`` temperature by slot (floored at 1e-20).
        seed_pool: ``[P]`` int64 Philox seed by slot.
        offsets_pool: ``[P]`` int64 Philox offset by slot.
        out: ``[>= M, >= vocab_shard_draft_stats_width(N)]`` fp32 partials.
        logit_scale: The logits processor's multiplier, rounded to the
            logits' dtype, or None.
        softcap: The processor's final logit softcap ``c * tanh(x / c)``,
            after the scale and rounded to the logits' dtype, or None.
    """
    kernel = select_kernel(
        "sampling",
        "vocab_shard_draft_stats",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )
    kernel(
        logits,
        vocab_start,
        slots,
        temperature_pool,
        seed_pool,
        offsets_pool,
        out,
        logit_scale=logit_scale,
        softcap=softcap,
    )


def vocab_shard_draft_record(
    logits: _torch.Tensor,
    stats: _torch.Tensor,
    vocab_start: int,
    slots: _torch.Tensor,
    write_slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    q_out: _torch.Tensor,
    tokens_out: _torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    sentinel: float,
) -> None:
    """Each row's draft token from every rank's partials, and its ``q`` over this rank's shard.

    The second half after ``vocab_shard_draft_stats`` and the gather. Every
    rank draws the same token: the one ``gumbel_sample_from_pools`` draws
    from the whole row.

    Args:
        logits: ``[M, N]`` raw head logits of this rank's shard, as passed to
            ``vocab_shard_draft_stats``.
        stats: ``[R, M, >= vocab_shard_draft_stats_width(N)]`` fp32 view of
            every rank's partials, rank-major, unit column stride; ``R * N``
            is the vocabulary.
        vocab_start: Global token id of shard column 0.
        slots: ``[>= M]`` int32 or int64 pool slot of each row.
        write_slots: ``[>= M]`` int32 or int64 row of ``q_out`` each row writes.
        temperature_pool: ``[P]`` temperature by slot.
        top_k_pool: ``[P]`` int32 top-k by slot; 1 marks a greedy request.
        q_out: ``[P', N]`` fp32 with unit column stride. Each row writes
            ``softmax(logits / T)`` over this shard's columns; a greedy row
            one-hot at its lowest-id maximum logit; a row whose softmax is
            not finite (a NaN or an overflow) ``sentinel`` everywhere.
        tokens_out: ``[>= M]`` int32 global token ids: the Gumbel-max draw
            of ``logits / T``, lowest id among equal scores, or the lowest-id
            maximum for greedy rows; clamped into the vocabulary for rows
            without a finite softmax.
        logit_scale: As for ``vocab_shard_draft_stats``.
        softcap: As for ``vocab_shard_draft_stats``.
        sentinel: The recorded probability that marks no proposal.
    """
    kernel = select_kernel(
        "sampling",
        "vocab_shard_draft_record",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )
    kernel(
        logits,
        stats,
        vocab_start,
        slots,
        write_slots,
        temperature_pool,
        top_k_pool,
        q_out,
        tokens_out,
        logit_scale=logit_scale,
        softcap=softcap,
        sentinel=sentinel,
    )


# The row's block sums sit in one program's registers.
_VOCAB_LOGPROBS_MAX_BLOCKS = 1 << 12


def _logprob_owned_blocks(
    vocab_start: int, shard_columns: int, vocab_size: int
) -> tuple[int, int]:
    """``[first, end)`` denominator blocks whose first column lies in the
    shard starting at ``vocab_start`` (its real columns only)."""
    stop = min(vocab_start + shard_columns, vocab_size)
    first = -(-vocab_start // SELECTED_LOGPROBS_BLOCK)
    if vocab_start >= stop:
        return first, first
    return first, max(-(-stop // SELECTED_LOGPROBS_BLOCK), first)


@functools.lru_cache(maxsize=16)
def vocab_shard_logprob_layout(shard_columns: int, vocab_size: int) -> tuple[int, int]:
    """The shard logprob parts' sizes: ``(halo, width)``.

    Every shard starts ``shard_columns`` after the previous one; the
    vocabulary's real ``vocab_size`` columns may end inside the last ones.

    Returns:
        ``halo``: the leading columns of each shard the previous shard's
        last denominator block reads (gathered with the top-k candidates);
        ``width``: the slots of a row's ``vocab_shard_logprob_blocks``
        output (the selected value, then the most blocks one shard holds).
    """
    halo, blocks = 0, 0
    for start in range(0, vocab_size, shard_columns):
        first, end = _logprob_owned_blocks(start, shard_columns, vocab_size)
        blocks = max(blocks, end - first)
        if end > first:
            reach = min(end * SELECTED_LOGPROBS_BLOCK, vocab_size)
            halo = max(halo, reach - (start + shard_columns))
    return halo, 1 + blocks


def vocab_shard_logprobs_supports(shard_columns: int, vocab_size: int) -> bool:
    """Whether the shard logprobs take this geometry: a denominator block
    spans at most two shards, and a row's blocks fit one program."""
    return (
        shard_columns >= SELECTED_LOGPROBS_BLOCK
        and -(-vocab_size // SELECTED_LOGPROBS_BLOCK) <= _VOCAB_LOGPROBS_MAX_BLOCKS
    )


def vocab_shard_logprob_blocks(
    values: _torch.Tensor,
    rows: _torch.Tensor,
    tokens: _torch.Tensor,
    row_max: _torch.Tensor,
    vocab_start: int,
    shard_columns: int,
    out: _torch.Tensor,
) -> None:
    """One shard's part of each output row's selected-token logprob:
    ``selected_token_logprobs``'s block sums for the blocks starting in the
    shard, and the selected token's logit when the shard holds it.

    Args:
        values: Contiguous ``[S, V]`` rows of the logits' dtype holding the
            final (scaled, capped, masked) logits of the shard's real columns
            and of the next shard's first ``halo`` columns
            (:func:`vocab_shard_logprob_layout`), as ``vocab_shard_topk``
            writes them and the gather brings them; other columns are not
            read. The rows' stride must be that of the whole rows
            ``selected_token_logprobs`` would read, ``V``.
        rows: ``[M]`` int32 or int64 source row in ``values`` of each output
            row.
        tokens: ``[M]`` int32 or int64 selected token of each output row.
        row_max: fp32 ``[S]`` maximum final logit of each source row (the
            merged top-1), any stride.
        vocab_start: Global id of the shard's column 0.
        shard_columns: Columns per shard.
        out: fp32 ``[M, width]``, unit column stride: slot 0 the selected
            token's logit when the shard holds it (else left as is), then the
            block sums.
    """
    kernel = select_kernel(
        "sampling",
        "vocab_shard_logprob_blocks",
        format_signature(values=dense_tensor_format(values.dtype)),
    )
    kernel(values, rows, tokens, row_max, vocab_start, shard_columns, out)


def vocab_shard_logprobs(
    partials: _torch.Tensor,
    rows: _torch.Tensor,
    tokens: _torch.Tensor,
    row_max: _torch.Tensor,
    shard_columns: int,
    vocab_size: int,
    out: _torch.Tensor,
) -> None:
    """Each output row's selected-token logprob from every shard's
    :func:`vocab_shard_logprob_blocks` part, bit for bit
    ``selected_token_logprobs`` on the gathered whole rows.

    Args:
        partials: ``[R, M, width]`` fp32 view of the gathered parts,
            rank-major, any rank and row strides, unit column stride.
        rows: ``[M]`` source row of each output row (indexes ``row_max``).
        tokens: ``[M]`` selected token of each output row.
        row_max: fp32 ``[S]`` maximum of each source row, any stride.
        shard_columns: Columns per shard.
        vocab_size: Real vocabulary size.
        out: fp32 ``[>= M]`` logprobs.
    """
    kernel = select_kernel(
        "sampling",
        "vocab_shard_logprobs",
        format_signature(partials=dense_tensor_format(partials.dtype)),
    )
    kernel(partials, rows, tokens, row_max, shard_columns, vocab_size, out)


def _dispatch_dspark_markov_softmax(
    op_name: str,
    base_logits: _torch.Tensor,
    step: int,
    anchor_ids: _torch.Tensor,
    embedding: _torch.Tensor,
    projection: _torch.Tensor,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    top_p_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: _torch.Tensor | None = None,
    draft_probs: _torch.Tensor | None = None,
    track_any_filtered: bool,
) -> _torch.Tensor:
    """Select and invoke a registered DSpark Markov softmax op.

    Args:
        op_name: Registered sampling op name (``dspark_markov_softmax`` or
            ``dspark_markov_softmax_inplace``).
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Gather per-row scalars and anchor embeddings.
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.
        track_any_filtered: Populate ``workspace.any_filtered`` during step-0
            metadata gather. Pass False on uncut graph variants.

    Returns:
        FP32 ``workspace.probs[:rows]`` from the selected kernel.
    """
    kernel = select_kernel(
        "sampling",
        op_name,
        format_signature(base_logits=dense_tensor_format(base_logits.dtype)),
    )
    recording: dict[str, object] = {}
    if write_slots is not None or draft_probs is not None:
        recording = {"write_slots": write_slots, "draft_probs": draft_probs}
    return kernel(
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        track_any_filtered=track_any_filtered,
        **recording,
    )


def dspark_markov_softmax(
    base_logits: _torch.Tensor,
    step: int,
    anchor_ids: _torch.Tensor,
    embedding: _torch.Tensor,
    projection: _torch.Tensor,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    top_p_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: _torch.Tensor | None = None,
    draft_probs: _torch.Tensor | None = None,
) -> _torch.Tensor:
    """Compute normalized probabilities for one sampled DSpark Markov step.

    Args:
        base_logits: ``[rows, block, local_vocab]`` read-only step logits.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            :func:`dspark_markov_sample_workspace`.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Whether to gather per-row scalars and anchor
            embeddings before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording. Supply both
            outputs only with a workspace prepared for a fused filter that
            leaves greedy and unfiltered rows untouched.

    Returns:
        FP32 ``workspace.probs[:rows]``. In direct recording mode only rows
        requiring filtering are valid here. Other rows are already written
        to ``draft_probs[write_slots, step]``.
    """
    return _dispatch_dspark_markov_softmax(
        "dspark_markov_softmax",
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=True,
    )


def dspark_markov_softmax_untracked(
    base_logits: _torch.Tensor,
    step: int,
    anchor_ids: _torch.Tensor,
    embedding: _torch.Tensor,
    projection: _torch.Tensor,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    top_p_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: _torch.Tensor | None = None,
    draft_probs: _torch.Tensor | None = None,
) -> _torch.Tensor:
    """Compute DSpark Markov probabilities without ``any_filtered`` tracking.

    Matches :func:`dspark_markov_softmax` while skipping ``any_filtered``
    flag writes during step-0 metadata gather for uncut CUDA graph variants.

    Args:
        base_logits: ``[rows, block, local_vocab]`` read-only step logits.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            :func:`dspark_markov_sample_workspace`.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Whether to gather per-row scalars and anchor
            embeddings before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.

    Returns:
        FP32 ``workspace.probs[:rows]``.
    """
    return _dispatch_dspark_markov_softmax(
        "dspark_markov_softmax",
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=False,
    )


def dspark_markov_softmax_inplace(
    base_logits: _torch.Tensor,
    step: int,
    anchor_ids: _torch.Tensor,
    embedding: _torch.Tensor,
    projection: _torch.Tensor,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    top_p_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: _torch.Tensor | None = None,
    draft_probs: _torch.Tensor | None = None,
) -> _torch.Tensor:
    """Compute DSpark Markov probabilities, mutating ``base_logits`` in place.

    Allows the CUDA direct-recording path to accumulate the bigram bias into
    ``base_logits[:rows, step, :vocab_size]`` in place when step slices are
    disjoint and aligned, skipping the intermediate logit write to
    ``workspace.probs``.

    Args:
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits
            whose ``step`` slice may be overwritten in place.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            :func:`dspark_markov_sample_workspace`.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Whether to gather per-row scalars and anchor
            embeddings before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.

    Returns:
        FP32 ``workspace.probs[:rows]``. In direct recording mode only rows
        requiring filtering are valid here. Other rows are already written
        to ``draft_probs[write_slots, step]``.
    """
    return _dispatch_dspark_markov_softmax(
        "dspark_markov_softmax_inplace",
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=True,
    )


def dspark_markov_softmax_inplace_untracked(
    base_logits: _torch.Tensor,
    step: int,
    anchor_ids: _torch.Tensor,
    embedding: _torch.Tensor,
    projection: _torch.Tensor,
    slots: _torch.Tensor,
    temperature_pool: _torch.Tensor,
    top_k_pool: _torch.Tensor,
    top_p_pool: _torch.Tensor,
    seed_pool: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: _torch.Tensor | None = None,
    draft_probs: _torch.Tensor | None = None,
) -> _torch.Tensor:
    """Compute in-place DSpark Markov probabilities without filter tracking.

    Matches :func:`dspark_markov_softmax_inplace` while skipping
    ``any_filtered`` flag writes during step-0 metadata gather for uncut CUDA
    graph variants.

    Args:
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits
            whose ``step`` slice may be overwritten in place.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            :func:`dspark_markov_sample_workspace`.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Whether to gather per-row scalars and anchor
            embeddings before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.

    Returns:
        FP32 ``workspace.probs[:rows]``.
    """
    return _dispatch_dspark_markov_softmax(
        "dspark_markov_softmax_inplace",
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=False,
    )


def dspark_probs_scatter_filtered(
    probs: _torch.Tensor,
    write_slots: _torch.Tensor,
    draft_probs: _torch.Tensor,
    step: int,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
) -> None:
    """Scatter filtered DSpark proposal rows and block draw statistics.

    Args:
        probs: ``[rows, vocab_size]`` contiguous FP32 filtered probabilities.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column written in ``draft_probs``.
        workspace: Direct-recording workspace with allocated ``draw_stats``.
        vocab_size: Normalized vocabulary width matching ``workspace``.

    Returns:
        None. Updates filtered rows of ``draft_probs`` and ``workspace`` in
        place.
    """
    kernel = select_kernel(
        "sampling",
        "dspark_probs_scatter_filtered",
        format_signature(probs=dense_tensor_format(probs.dtype)),
    )
    kernel(
        probs,
        write_slots,
        draft_probs,
        step,
        workspace,
        vocab_size,
    )


def dspark_probs_sample_direct(
    write_slots: _torch.Tensor,
    draft_probs: _torch.Tensor,
    step: int,
    seeds: _torch.Tensor,
    base_positions: _torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: _torch.Tensor,
    next_tokens_out: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    gather_next_embed: bool,
) -> None:
    """Sample one DSpark Markov token from direct-recorded ``draft_probs``.

    Args:
        write_slots: ``[rows]`` pool rows holding recorded step distributions.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column read from ``draft_probs`` and written in
            ``next_tokens_out``.
        seeds: ``[rows]`` int64 Philox seeds.
        base_positions: ``[rows]`` int64 per-row base positions.
        position_delta: Additive step offset applied modulo ``2**64``.
        rng_tag: Philox counter namespace tag.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        next_tokens_out: ``[rows, > step]`` int32 destination token table.
        workspace: Direct-recording workspace populated with ``draw_stats``.
        vocab_size: Normalized vocabulary width matching ``workspace``.
        gather_next_embed: Whether to prefetch sampled tokens' embeddings into
            ``workspace.markov_embed`` for ``step + 1``.

    Returns:
        None. Updates ``next_tokens_out`` and optionally
        ``workspace.markov_embed`` in place.
    """
    kernel = select_kernel(
        "sampling",
        "dspark_probs_sample_direct",
        format_signature(draft_probs=dense_tensor_format(draft_probs.dtype)),
    )
    kernel(
        write_slots,
        draft_probs,
        step,
        seeds,
        base_positions,
        position_delta,
        rng_tag,
        embedding,
        next_tokens_out,
        workspace,
        vocab_size,
        gather_next_embed=gather_next_embed,
    )


def dspark_probs_scatter_and_sample(
    probs: _torch.Tensor,
    write_slots: _torch.Tensor,
    draft_probs: _torch.Tensor,
    step: int,
    seeds: _torch.Tensor,
    base_positions: _torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: _torch.Tensor,
    next_tokens_out: _torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    gather_next_embed: bool,
) -> None:
    """Record proposal laws in ``draft_probs`` and draw one DSpark Markov token.

    Args:
        probs: ``[rows, vocab_size]`` normalized FP32 probabilities. With direct
            recording, only rows requiring a cut are read from this buffer.
        write_slots: ``[rows]`` target pool rows in ``draft_probs``. With direct
            recording these must match the preceding softmax call.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` verifier proposal table.
        step: Block step column written in ``draft_probs`` and ``next_tokens_out``.
        seeds: ``[rows]`` int64 Philox seeds.
        base_positions: ``[rows]`` int64 per-row base positions.
        position_delta: Additive step offset applied modulo ``2**64``.
        rng_tag: Philox counter namespace tag.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        next_tokens_out: ``[rows, > step]`` int32 destination token table.
        workspace: Standalone scatter requires enough rows and vocabulary
            tiles. Direct recording also requires the exact softmax width.
        vocab_size: Normalized distribution width.
        gather_next_embed: Whether to prefetch sampled tokens' embeddings into
            ``workspace.markov_embed`` for ``step + 1``.

    Returns:
        None. Updates ``draft_probs``, ``next_tokens_out``, and optionally
        ``workspace.markov_embed`` in place.
    """
    kernel = select_kernel(
        "sampling",
        "dspark_probs_scatter_and_sample",
        format_signature(probs=dense_tensor_format(probs.dtype)),
    )
    kernel(
        probs,
        write_slots,
        draft_probs,
        step,
        seeds,
        base_positions,
        position_delta,
        rng_tag,
        embedding,
        next_tokens_out,
        workspace,
        vocab_size,
        gather_next_embed=gather_next_embed,
    )


# Backend registration (side-effect imports).
import tokenspeed_kernel.ops.sampling._cute_dsl.vocab_topk  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.ascend_vocab_mask  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.cuda_full_vocab  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.deepinfer  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.torch  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.ascend  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.canonical_draft  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.deepinfer_ops  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.draft  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.dspark_markov  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.full_vocab  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.packed_chain  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.synthetic  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.verify_coins  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.vocab_logprobs  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.vocab_shard_draft  # noqa: E402,F401
import tokenspeed_kernel.ops.sampling.triton.vocab_topk  # noqa: E402,F401
