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

"""Ascend graph-safe sampling primitives provided by flash-npu-kernel."""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import flash_ops  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "Ascend full sampling requires flash_ops built with the npu_sample "
        "operators (fused_topk_topp_renorm and sorted_topk_topp_renorm)"
    ) from exc

for _name in (
    "fused_topk_topp_renorm",
    "npu_sampling_workspace",
    "npu_sample_from_probs",
    "npu_verify_chain_greedy",
    "npu_chain_speculative_sampling_target_only",
    "npu_min_p_renorm",
):
    if not hasattr(torch.ops.custom, _name):
        raise RuntimeError(
            f"Missing custom::{_name}; rebuild flash_ops with sampling operators"
        )


@dataclass(frozen=True)
class SamplingWorkspace:
    """Retain the operator-allocated scratch tensors across graph replay."""

    partial_sums: torch.Tensor
    selected_blocks: torch.Tensor
    residuals: torch.Tensor
    rejected_ids: torch.Tensor
    sample_positions: torch.Tensor
    mega_scratch: torch.Tensor | None = None

    @classmethod
    def create(cls, max_rows: int, vocab_size: int, device: torch.device | str):
        dev = torch.device(device)
        base = torch.ops.custom.npu_sampling_workspace(max_rows, vocab_size, dev)
        mega_rows = max(int(max_rows), 1)
        mega_scratch = torch.empty(
            (max(48 * 256, mega_rows * 64),), dtype=torch.float32, device=dev
        )
        return cls(*base, mega_scratch=mega_scratch)


def fused_topk_topp_renorm(probs, top_ks, top_ps, *, out=None):
    """Filter each row through the native top-k/top-p operator."""
    if out is not None and (
        out.shape != probs.shape
        or out.dtype != torch.float32
        or out.device != probs.device
    ):
        raise ValueError(
            "out must match probs in shape and device and have float32 dtype"
        )
    result = torch.ops.custom.fused_topk_topp_renorm(probs, top_ks, top_ps)
    if out is not None:
        out.copy_(result)
        return out
    return result


def sample_from_probs(probs, coins, workspace, *, out=None):
    """Sample using caller-provided coins, outputs and retained scratch."""
    if out is None:
        out = torch.empty((probs.shape[0],), dtype=torch.int32, device=probs.device)
    return torch.ops.custom.npu_sample_from_probs(
        probs,
        coins,
        workspace.partial_sums,
        workspace.selected_blocks,
        workspace.residuals,
        workspace.rejected_ids,
        workspace.sample_positions,
        out,
    )


def chain_speculative_sampling_target_only(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    workspace,
    *,
    threshold_single=1.0,
    threshold_acc=1.0,
):
    """Verify a chain through the packaged Torch operator with caller-owned outputs."""
    torch.ops.custom.npu_chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        workspace.partial_sums,
        workspace.selected_blocks,
        workspace.residuals,
        workspace.rejected_ids,
        workspace.sample_positions,
        threshold_single,
        threshold_acc,
    )


def verify_chain_greedy(
    predicts, accept_index, accept_token_num, candidates, target_predict
):
    """Verify the greedy prefix into the caller-owned output tensors."""
    torch.ops.custom.npu_verify_chain_greedy(
        predicts, accept_index, accept_token_num, candidates, target_predict
    )


min_p_renorm_prob = torch.ops.custom.npu_min_p_renorm

_SCORE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_NATIVE_SCORE_DTYPES = (torch.bfloat16, torch.float32)


def _native_prepare_sampling_scores():
    return getattr(torch.ops.custom, "npu_prepare_sampling_scores", None)


def _torch_prepare_sampling_scores(
    logits: torch.Tensor,
    pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    temperature: torch.Tensor,
    candidates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply pooled penalties, logit bias, and temperature scaling in FP32."""
    scores = logits.float()
    if scores.shape[0] == 0:
        return scores
    slots = pool_indices.long()
    if candidates is not None and candidates.shape[1] > 1:
        slots = torch.repeat_interleave(slots, candidates.shape[1], dim=0)
    row_counts = counts.index_select(0, slots)
    if candidates is not None and candidates.shape[1] > 1:
        bs, width = candidates.shape
        vocab = row_counts.shape[1]
        positions = torch.arange(width, device=candidates.device)
        drafts = candidates[:, 1:].long()
        valid = (drafts >= 0) & (drafts < vocab)
        weights = (positions[:, None] >= positions[None, 1:]) & valid[:, None, :]
        indices = drafts.clamp(0, vocab - 1)[:, None, :].expand_as(weights)
        row_counts.view(bs, width, vocab).scatter_add_(
            2, indices, weights.to(row_counts.dtype)
        )
    active = row_counts > 0
    rep = repetition_penalty.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    freq = frequency_penalty.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    pres = presence_penalty.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    scales = torch.where(active, rep.expand_as(scores), torch.ones_like(scores))
    scores = torch.where(scores > 0, scores / scales, scores * scales)
    scores = (
        scores
        - freq * row_counts.to(scores.dtype)
        - pres * active.to(scores.dtype)
        + logit_bias.index_select(0, slots)
    )
    return scores / temperature.index_select(0, slots).float().unsqueeze(-1)


def prepare_sampling_scores(
    logits: torch.Tensor,
    pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    temperature: torch.Tensor,
    candidates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply pooled penalties, logit bias, and temperature scaling on Ascend.

    Leaves input logits available for selected-token logprobs.

    Uses ``torch.ops.custom.npu_prepare_sampling_scores`` when provided by
    ``flash_ops`` for BF16/FP32 NPU logits, and falls back to the portable
    FP32 Torch implementation otherwise.
    """
    if logits.dim() != 2 or logits.dtype not in _SCORE_DTYPES:
        raise ValueError(
            f"prepare_sampling_scores requires 2D float logits, "
            f"got shape={tuple(logits.shape)} dtype={logits.dtype}"
        )
    if logits.shape[0] == 0:
        return logits.float()
    native_op = _native_prepare_sampling_scores()
    if (
        native_op is not None
        and logits.device.type == "npu"
        and logits.dtype in _NATIVE_SCORE_DTYPES
    ):
        return native_op(
            logits,
            pool_indices,
            counts,
            logit_bias,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            temperature,
            candidates,
        )
    return _torch_prepare_sampling_scores(
        logits,
        pool_indices,
        counts,
        logit_bias,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        temperature,
        candidates,
    )


def has_mega_verify_sampling() -> bool:
    """Return whether native AscendC ``custom::npu_mega_verify_sampling`` is available."""
    return getattr(torch.ops.custom, "npu_mega_verify_sampling", None) is not None


def has_mega_verify_and_post() -> bool:
    """Return whether native AscendC ``custom::npu_mega_verify_and_post`` is available."""
    return getattr(torch.ops.custom, "npu_mega_verify_and_post", None) is not None


def has_nan_merge_oov_decode() -> bool:
    return getattr(torch.ops.custom, "npu_nan_merge_oov_decode", None) is not None


def nan_merge_oov_decode_npu(
    output_tokens: torch.Tensor,
    nan_flags: torch.Tensor,
    vocab_size: int,
    decode_width: int,
    *,
    num_extends: int = 0,
    num_prefill_outputs: int = 0,
) -> None:
    op = getattr(torch.ops.custom, "npu_nan_merge_oov_decode", None)
    if op is None:
        raise RuntimeError("Missing custom::npu_nan_merge_oov_decode; rebuild flash_ops")
    op(
        output_tokens,
        nan_flags,
        int(vocab_size),
        int(decode_width),
        int(num_extends),
        int(num_prefill_outputs),
    )


def accumulate_accepted_prefix_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    predict: torch.Tensor,
    accept_length: torch.Tensor,
    decode_width: int,
) -> None:
    op = getattr(torch.ops.custom, "npu_accumulate_accepted_prefix", None)
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_accumulate_accepted_prefix; rebuild flash_ops"
        )
    op(counts, pool_indices, predict, accept_length, int(decode_width))


def accumulate_counts_single_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    op = getattr(torch.ops.custom, "npu_accumulate_counts_single", None)
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_accumulate_counts_single; rebuild flash_ops"
        )
    op(counts, pool_indices, tokens)


def mega_verify_and_post(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    logits: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    bias: torch.Tensor,
    repetition: torch.Tensor,
    frequency: torch.Tensor,
    presence: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    candidates: torch.Tensor | None,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    workspace: SamplingWorkspace,
    *,
    has_bias: torch.Tensor | None = None,
    nan_flags: torch.Tensor | None = None,
    force_single_token_mask: torch.Tensor | None = None,
    stop_pool_indices: torch.Tensor | None = None,
    valid_cache_lengths: torch.Tensor | None = None,
    stop_token_ids: torch.Tensor | None = None,
    token_limits: torch.Tensor | None = None,
    stopped: torch.Tensor | None = None,
    request_ends: torch.Tensor | None = None,
    dflash_req_pool_indices: torch.Tensor | None = None,
    draft_seq_lens: torch.Tensor | None = None,
    block_end_lens: torch.Tensor | None = None,
    block_ids: torch.Tensor | None = None,
    block_positions: torch.Tensor | None = None,
    leaf_seq_lens: torch.Tensor | None = None,
    draft_tables: torch.Tensor | None = None,
    draft_page_sizes: torch.Tensor | None = None,
    draft_decode_locs: torch.Tensor | None = None,
    embed_weight: torch.Tensor | None = None,
    mask_embedding_partial: torch.Tensor | None = None,
    embeds_out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    counts_pool_indices: torch.Tensor | None = None,
    vocab_size: int = -1,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    sanitize_nan_inf: bool = True,
    audit_nan: bool = True,
    add_one_to_accept_length: bool = True,
    accumulate_counts: bool = True,
    actual_bs: int = -1,
    padding_index: int = -1,
    runtime_vocab_size: int = -1,
    draft_query_width: int = 0,
    max_draft_prefix: int = 0,
    leaf_expansion: int = 1,
    leaf_min_len: int = 1,
    leaf_max_len: int = 131072,
    num_embeddings: int = 0,
    zero_anchor: bool = False,
    vocab_start: int = 0,
    vocab_end: int = -1,
    run_oov_audit: bool = False,
    clamp_predicts: bool = False,
    advance_frontier: bool = False,
    write_nan_zero: bool = False,
    post_flags: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch AscendC verify sampling + stop/OOV/DFlash-prep/counts mega kernel."""
    op = getattr(torch.ops.custom, "npu_mega_verify_and_post", None)
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_mega_verify_and_post; rebuild flash_ops"
        )
    if workspace.mega_scratch is None:
        raise RuntimeError("SamplingWorkspace.mega_scratch is not initialized")
    if (audit_nan or run_oov_audit) and nan_flags is None:
        raise ValueError("audit_nan/run_oov_audit requires nan_flags")
    if post_flags is None:
        packed_flags = (
            (1 if clamp_predicts else 0)
            | (2 if advance_frontier else 0)
            | (4 if write_nan_zero else 0)
        )
    else:
        packed_flags = int(post_flags)
    args = (
        predicts,
        accept_index,
        accept_length,
        logits,
        slots,
        counts,
        bias,
        has_bias,
        repetition,
        frequency,
        presence,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        candidates,
        coins,
        final_coins,
        nan_flags,
        workspace.mega_scratch,
        force_single_token_mask,
        stop_pool_indices,
        valid_cache_lengths,
        stop_token_ids,
        token_limits,
        stopped,
        request_ends,
        dflash_req_pool_indices,
        draft_seq_lens,
        block_end_lens,
        block_ids,
        block_positions,
        leaf_seq_lens,
        draft_tables,
        draft_page_sizes,
        draft_decode_locs,
        embed_weight,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        counts_pool_indices,
        int(vocab_size),
        float(threshold_single),
        float(threshold_acc),
        bool(sanitize_nan_inf),
        bool(audit_nan),
        bool(add_one_to_accept_length),
        bool(accumulate_counts),
        int(actual_bs),
        int(padding_index),
        int(runtime_vocab_size),
        int(draft_query_width),
        int(max_draft_prefix),
        int(leaf_expansion),
        int(leaf_min_len),
        int(leaf_max_len),
        int(num_embeddings),
        bool(zero_anchor),
        int(vocab_start),
        int(vocab_end),
        bool(run_oov_audit),
    )
    if packed_flags:
        return op(*args, int(packed_flags))
    return op(*args)


def mega_verify_sampling(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    logits: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    bias: torch.Tensor,
    repetition: torch.Tensor,
    frequency: torch.Tensor,
    presence: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    candidates: torch.Tensor | None,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    workspace: SamplingWorkspace,
    *,
    has_bias: torch.Tensor | None = None,
    nan_flags: torch.Tensor | None = None,
    vocab_size: int = -1,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    sanitize_nan_inf: bool,
    audit_nan: bool,
    add_one_to_accept_length: bool,
    accumulate_counts: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch AscendC verify-sampling kernel for 2-D or 3-D sharded logits.

    Fuses deferred NaN audit/sanitization, pooled penalty/bias/temperature
    scoring, top-k/top-p/min-p filtering, speculative chain acceptance,
    optional ``+1`` accept-length increment, and optional accepted-prefix count
    accumulation. ``logits`` may be either 2-D ``[rows, vocab]`` or a zero-copy
    3-D untransposed view ``[rows, tp_size, vocab_shard]`` with ``vocab_size``
    naming the true vocabulary width.
    """
    op = getattr(torch.ops.custom, "npu_mega_verify_sampling", None)
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_mega_verify_sampling; rebuild flash_ops"
        )
    if workspace.mega_scratch is None:
        raise RuntimeError("SamplingWorkspace.mega_scratch is not initialized")
    if audit_nan and nan_flags is None:
        raise ValueError("audit_nan=True requires nan_flags")
    return op(
        predicts,
        accept_index,
        accept_length,
        logits,
        slots,
        counts,
        bias,
        has_bias,
        repetition,
        frequency,
        presence,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        candidates,
        coins,
        final_coins,
        nan_flags,
        workspace.mega_scratch,
        int(vocab_size),
        float(threshold_single),
        float(threshold_acc),
        bool(sanitize_nan_inf),
        bool(audit_nan),
        bool(add_one_to_accept_length),
        bool(accumulate_counts),
    )


__all__ = [
    "SamplingWorkspace",
    "accumulate_accepted_prefix_npu",
    "accumulate_counts_single_npu",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_renorm",
    "has_mega_verify_and_post",
    "has_mega_verify_sampling",
    "has_nan_merge_oov_decode",
    "mega_verify_and_post",
    "mega_verify_sampling",
    "min_p_renorm_prob",
    "nan_merge_oov_decode_npu",
    "prepare_sampling_scores",
    "sample_from_probs",
    "verify_chain_greedy",
]
