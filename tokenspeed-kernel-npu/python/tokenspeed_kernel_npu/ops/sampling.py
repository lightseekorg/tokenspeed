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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Ascend graph-safe sampling primitives provided by flash-npu-kernel (Zero-Triton)."""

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

    @classmethod
    def create(cls, max_rows: int, vocab_size: int, device: torch.device | str):
        return cls(
            *torch.ops.custom.npu_sampling_workspace(
                max_rows, vocab_size, torch.device(device)
            )
        )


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
_NEG_SANITIZED = -1e30
_POS_SANITIZED = 1e30


def _native_prepare_sampling_scores():
    return getattr(torch.ops.custom, "npu_prepare_sampling_scores", None)


def _native_prepare_sampling_scores_audited():
    return getattr(torch.ops.custom, "npu_prepare_sampling_scores_audited", None)


def nan_audit_decode_npu(
    logits: torch.Tensor,
    flags: torch.Tensor,
    bs: int,
    num_tokens_per_req: int,
    *,
    record_flags: bool,
) -> None:
    """Sanitize packed fixed-width decode logits in place and OR NaN flags."""
    rows, vocab_size = logits.shape
    if bs < 0 or num_tokens_per_req <= 0 or rows != bs * num_tokens_per_req:
        raise ValueError("logits rows must match the packed decode batch")
    if record_flags and (flags.ndim != 1 or flags.numel() < bs):
        raise ValueError("flags must have room for the decode batch")
    if logits.stride(1) != 1 or logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "logits must be float32 or bfloat16 with contiguous vocab rows"
        )
    if rows == 0 or vocab_size == 0:
        return
    if record_flags and bs > 0:
        row_has_nan = (
            torch.isnan(logits.amax(dim=-1))
            .view(bs, num_tokens_per_req)
            .any(dim=-1)
        )
        flags[:bs] |= row_has_nan.to(torch.int32)
    torch.nan_to_num_(
        logits, nan=_NEG_SANITIZED, posinf=_POS_SANITIZED, neginf=_NEG_SANITIZED
    )


def nan_merge_oov_decode_npu(
    output_tokens: torch.Tensor,
    flags: torch.Tensor,
    bs: int,
    decode_width: int,
    vocab_size: int,
) -> None:
    """OR an out-of-vocabulary flag for each request's packed decode tokens."""
    if (
        bs < 0
        or decode_width <= 0
        or output_tokens.ndim != 1
        or output_tokens.numel() < bs * decode_width
        or flags.ndim != 1
        or flags.numel() < bs
    ):
        raise ValueError("tokens and flags must cover the packed decode batch")
    if bs == 0:
        return
    native_op = getattr(torch.ops.custom, "npu_nan_merge_oov_decode", None)
    if native_op is not None and output_tokens.device.type == "npu":
        native_op(
            output_tokens[: bs * decode_width],
            flags,
            vocab_size,
            decode_width,
            0,
            0,
        )
        return
    toks = output_tokens[: bs * decode_width].view(bs, decode_width)
    oov = ((toks < 0) | (toks >= vocab_size)).any(dim=-1)
    flags[:bs] |= oov.to(torch.int32)


def accumulate_accepted_prefix_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    predicts: torch.Tensor,
    accept_length: torch.Tensor,
    num_tokens_per_req: int,
) -> None:
    """Count each emitted token in the accepted prefix of a request."""
    bs = pool_indices.shape[0]
    if bs == 0:
        return
    native_op = getattr(torch.ops.custom, "npu_accumulate_accepted_prefix", None)
    if native_op is not None and counts.device.type == "npu":
        native_op(counts, pool_indices, predicts, accept_length, num_tokens_per_req)
        return
    toks = predicts.view(-1, num_tokens_per_req)
    vocab = counts.shape[1]
    pool_rows = counts.shape[0]
    for row in range(bs):
        slot = int(pool_indices[row].item())
        if 0 <= slot < pool_rows:
            acc = min(num_tokens_per_req, int(accept_length[row].item()))
            for j in range(acc):
                tok = int(toks[row, j].item())
                if 0 <= tok < vocab:
                    counts[slot, tok] += 1


def accumulate_counts_single_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    """Count one emitted token for each request's history slot."""
    bs = pool_indices.shape[0]
    if bs == 0:
        return
    native_op = getattr(torch.ops.custom, "npu_accumulate_counts_single", None)
    if native_op is not None and counts.device.type == "npu":
        native_op(counts, pool_indices, tokens)
        return
    vocab = counts.shape[1]
    pool_rows = counts.shape[0]
    for row in range(bs):
        slot = int(pool_indices[row].item())
        tok = int(tokens[row].item())
        if 0 <= slot < pool_rows and 0 <= tok < vocab:
            counts[slot, tok] += 1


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
    """Apply pooled penalties, logit bias, and temperature scaling on Ascend."""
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


def _torch_prepare_sampling_scores_audited(
    logits: torch.Tensor,
    pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    temperature: torch.Tensor,
    candidates: torch.Tensor | None = None,
    *,
    nan_flags: torch.Tensor | None = None,
    sanitize_nan_inf: bool = True,
    audit_nan: bool = True,
    writeback_logits: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, _ = logits.shape
    width = candidates.shape[1] if candidates is not None else 1
    bs = rows // width
    if audit_nan and nan_flags is not None and bs > 0:
        row_has_nan = torch.isnan(logits).any(dim=-1).view(bs, width).any(dim=-1)
        nan_flags[:bs] |= row_has_nan.to(torch.int32)
    work_logits = logits
    if sanitize_nan_inf:
        if writeback_logits:
            torch.nan_to_num_(logits, nan=-1e30, posinf=1e30, neginf=-1e30)
        else:
            work_logits = logits.clone()
            torch.nan_to_num_(work_logits, nan=-1e30, posinf=1e30, neginf=-1e30)
    result = _torch_prepare_sampling_scores(
        work_logits,
        pool_indices,
        counts,
        logit_bias,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        temperature,
        candidates,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


def prepare_sampling_scores_audited(
    logits: torch.Tensor,
    pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    temperature: torch.Tensor,
    candidates: torch.Tensor | None = None,
    *,
    nan_flags: torch.Tensor | None = None,
    sanitize_nan_inf: bool = True,
    audit_nan: bool = True,
    writeback_logits: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply NaN audit/sanitization, pooled penalties, logit bias, and temperature scaling."""
    if logits.dim() != 2 or logits.dtype not in _SCORE_DTYPES:
        raise ValueError(
            f"prepare_sampling_scores_audited requires 2D float logits, "
            f"got shape={tuple(logits.shape)} dtype={logits.dtype}"
        )
    if logits.shape[0] == 0:
        if out is not None:
            return out
        return logits.float()
    native_op = _native_prepare_sampling_scores_audited()
    if (
        native_op is not None
        and logits.device.type == "npu"
        and logits.dtype in _NATIVE_SCORE_DTYPES
    ):
        if out is None:
            out = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
        if nan_flags is None:
            nan_flags = torch.empty(
                (pool_indices.numel() if audit_nan else 0,),
                dtype=torch.int32,
                device=logits.device,
            )
        native_op(
            logits,
            pool_indices,
            counts,
            logit_bias,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            temperature,
            candidates,
            nan_flags,
            out,
            sanitize_nan_inf,
            audit_nan,
            writeback_logits,
        )
        return out
    return _torch_prepare_sampling_scores_audited(
        logits,
        pool_indices,
        counts,
        logit_bias,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        temperature,
        candidates,
        nan_flags=nan_flags,
        sanitize_nan_inf=sanitize_nan_inf,
        audit_nan=audit_nan,
        writeback_logits=writeback_logits,
        out=out,
    )


__all__ = [
    "SamplingWorkspace",
    "accumulate_accepted_prefix_npu",
    "accumulate_counts_single_npu",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_renorm",
    "min_p_renorm_prob",
    "nan_audit_decode_npu",
    "nan_merge_oov_decode_npu",
    "prepare_sampling_scores",
    "prepare_sampling_scores_audited",
    "sample_from_probs",
    "verify_chain_greedy",
]
