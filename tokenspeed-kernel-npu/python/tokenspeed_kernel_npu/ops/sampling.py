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
    coop_scratch: torch.Tensor | None = None
    coop_sync: torch.Tensor | None = None
    mega_scratch: torch.Tensor | None = None

    @classmethod
    def create(cls, max_rows: int, vocab_size: int, device: torch.device | str):
        dev = torch.device(device)
        base = torch.ops.custom.npu_sampling_workspace(max_rows, vocab_size, dev)
        coop_rows = max(int(max_rows), 1)
        bursts = max((int(vocab_size) - 1) // 4096 + 1, 1)
        coop_scratch = torch.empty(
            (coop_rows, bursts * 8), dtype=torch.float32, device=dev
        )
        coop_sync = torch.zeros((coop_rows, 256), dtype=torch.int64, device=dev)
        mega_scratch = torch.empty(
            (max(48 * 256, coop_rows * 64),), dtype=torch.float32, device=dev
        )
        return cls(
            *base,
            coop_scratch=coop_scratch,
            coop_sync=coop_sync,
            mega_scratch=mega_scratch,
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


def supports_fused_minp_chain(workspace: SamplingWorkspace, batch_size: int) -> bool:
    """Return whether cooperative fused min_p + chain verify is available."""
    return (
        getattr(torch.ops.custom, "npu_post_topk_minp_chain", None) is not None
        and workspace.coop_scratch is not None
        and workspace.coop_sync is not None
        and batch_size <= workspace.coop_scratch.shape[0]
        and batch_size <= workspace.coop_sync.shape[0]
    )


def chain_speculative_sampling_minp_target_only(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    min_ps,
    workspace,
    *,
    threshold_single=1.0,
    threshold_acc=1.0,
):
    """Fused 48-AIV cooperative min_p renorm + chain speculative verify (0-bit exact).

    Args:
        predicts: Caller-owned output buffer receiving sampled/accepted tokens
            (mutated in place).
        accept_index: Caller-owned per-step accepted index table (mutated in place).
        accept_token_num: Caller-owned per-request accepted count tensor (mutated in place).
        candidates: Draft candidate token matrix of shape ``[bs, width]``.
        uniform_samples: Uniform draws for draft acceptance checks.
        uniform_samples_for_final_sampling: Uniform draws for bonus/rejection sampling.
        target_probs: Target probability tensor of shape ``[bs, width, vocab]``.
        min_ps: Per-score-row ``min_p`` thresholds of shape ``[bs * width]``.
        workspace: ``SamplingWorkspace`` holding cooperative scratch/sync buffers
            (``coop_scratch`` / ``coop_sync``) for the fused AscendC kernel.
        threshold_single: Single-token acceptance threshold.
        threshold_acc: Cumulative acceptance threshold.
    """
    fused_op = getattr(torch.ops.custom, "npu_post_topk_minp_chain", None)
    if (
        fused_op is not None
        and target_probs.device.type == "npu"
        and workspace.coop_scratch is not None
        and workspace.coop_sync is not None
        and candidates.shape[0] <= workspace.coop_scratch.shape[0]
        and candidates.shape[0] <= workspace.coop_sync.shape[0]
    ):
        fused_op(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            min_ps.float(),
            workspace.coop_scratch,
            workspace.coop_sync,
            threshold_single,
            threshold_acc,
        )
        return
    renorm = min_p_renorm_prob(
        target_probs.view(-1, target_probs.shape[-1]), min_ps.float()
    ).view_as(target_probs)
    chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        renorm,
        workspace,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
    )


def gather_and_expand_scalars(
    index: torch.Tensor,
    *,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor | None = None,
    seed: torch.Tensor | None = None,
    offsets: torch.Tensor | None = None,
    n: int = 1,
    enable_pdl: bool | None = None,
):
    """Native AscendC gather-and-broadcast for per-request sampling scalars.

    Args:
        index: 1D request-slot index tensor of shape ``[bs]``.
        temperature: Per-slot sampling temperature table.
        top_k: Per-slot top-k table.
        top_p: Per-slot top-p table.
        min_p: Optional per-slot min-p table.
        seed: Optional per-slot RNG seed table.
        offsets: Optional per-slot RNG offset table (returned as ``int64``).
        n: Repeat factor per request (``1`` for decode, verify width for spec verify).
        enable_pdl: Accepted only for CUDA-signature compatibility and ignored on Ascend.

    Returns:
        A 6-tuple ``(temperature, top_k, top_p, min_p, seed, offsets)`` gathered
        by ``index`` and repeated ``n`` times per request; optional entries remain
        ``None`` when their input table is ``None``.
    """
    del enable_pdl
    native_op = getattr(torch.ops.custom, "npu_gather_and_expand_scalars", None)
    if native_op is not None and index.device.type == "npu":
        return native_op(index, temperature, top_k, top_p, min_p, seed, offsets, int(n))
    idx = index.to(torch.int64)
    if n == 1:
        return (
            temperature.index_select(0, idx),
            top_k.index_select(0, idx),
            top_p.index_select(0, idx),
            min_p.index_select(0, idx) if min_p is not None else None,
            seed.index_select(0, idx) if seed is not None else None,
            (
                offsets.index_select(0, idx).to(torch.int64)
                if offsets is not None
                else None
            ),
        )
    return (
        temperature.index_select(0, idx).repeat_interleave(n),
        top_k.index_select(0, idx).repeat_interleave(n),
        top_p.index_select(0, idx).repeat_interleave(n),
        min_p.index_select(0, idx).repeat_interleave(n) if min_p is not None else None,
        seed.index_select(0, idx).repeat_interleave(n) if seed is not None else None,
        (
            offsets.index_select(0, idx).repeat_interleave(n).to(torch.int64)
            if offsets is not None
            else None
        ),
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


def _native_prepare_sampling_scores_audited():
    return getattr(torch.ops.custom, "npu_prepare_sampling_scores_audited", None)


def nan_merge_oov_decode_npu(
    output_tokens: torch.Tensor,
    flags: torch.Tensor,
    bs: int,
    decode_width: int,
    vocab_size: int,
) -> None:
    """OR an out-of-vocabulary flag for each request's packed decode tokens."""
    if bs <= 0:
        return
    native_op = getattr(torch.ops.custom, "npu_nan_merge_oov_decode", None)
    if native_op is not None and output_tokens.device.type == "npu":
        # Native signature: (output_tokens, nan_flags, vocab_size, decode_width,
        # num_extends, num_prefill_outputs); pure decode sets the trailing two to 0.
        num_extends = 0
        num_prefill_outputs = 0
        native_op(
            output_tokens[: bs * decode_width],
            flags,
            vocab_size,
            decode_width,
            num_extends,
            num_prefill_outputs,
        )
        return
    toks = output_tokens[: bs * decode_width].view(bs, decode_width)
    flags[:bs] |= ((toks < 0) | (toks >= vocab_size)).any(dim=-1).to(torch.int32)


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
    toks = predicts[: bs * num_tokens_per_req].view(bs, num_tokens_per_req).long()
    slots = pool_indices.long().unsqueeze(1).expand_as(toks)
    steps = torch.arange(num_tokens_per_req, device=toks.device).unsqueeze(0)
    valid = (
        (steps < accept_length.unsqueeze(1))
        & (slots >= 0)
        & (slots < counts.shape[0])
        & (toks >= 0)
        & (toks < counts.shape[1])
    )
    # Fixed-shape graph-capturable fallback: clamp out-of-range indices and
    # zero their accumulation weights instead of boolean-mask indexing.
    counts.index_put_(
        (
            slots.clamp(0, counts.shape[0] - 1),
            toks.clamp(0, counts.shape[1] - 1),
        ),
        valid.to(counts.dtype),
        accumulate=True,
    )


def accumulate_counts_single_npu(
    counts: torch.Tensor, pool_indices: torch.Tensor, tokens: torch.Tensor
) -> None:
    """Count one emitted token for each request's history slot."""
    if pool_indices.shape[0] == 0:
        return
    native_op = getattr(torch.ops.custom, "npu_accumulate_counts_single", None)
    if native_op is not None and counts.device.type == "npu":
        native_op(counts, pool_indices, tokens)
        return
    slots, toks = pool_indices.long(), tokens.long()
    valid = (
        (slots >= 0)
        & (slots < counts.shape[0])
        & (toks >= 0)
        & (toks < counts.shape[1])
    )
    counts.index_put_(
        (
            slots.clamp(0, counts.shape[0] - 1),
            toks.clamp(0, counts.shape[1] - 1),
        ),
        valid.to(counts.dtype),
        accumulate=True,
    )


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
    sanitize_nan_inf: bool,
    audit_nan: bool,
    writeback_logits: bool,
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
    sanitize_nan_inf: bool,
    audit_nan: bool,
    writeback_logits: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply NaN audit/sanitization, pooled penalties, logit bias, and temperature scaling.

    Args:
        logits: 2D float tensor ``[bs * width, vocab]`` of raw model logits.
        pool_indices: 1D request-slot index tensor of shape ``[bs]``.
        counts: Token-frequency history table ``[req_pool_size, vocab]``.
        logit_bias: Per-slot additive logit bias table ``[req_pool_size, vocab]``.
        repetition_penalty: Per-slot repetition penalty vector.
        frequency_penalty: Per-slot frequency penalty vector.
        presence_penalty: Per-slot presence penalty vector.
        temperature: Per-slot temperature vector.
        candidates: Optional ``[bs, width]`` draft candidate ids (``width > 1``
            applies incremental prefix counts per verify position).
        nan_flags: Optional per-request ``int32`` flag buffer; required when
            ``audit_nan=True``.
        sanitize_nan_inf: Replace ``NaN``/``-inf`` with ``-1e30`` and ``+inf``
            with ``+1e30`` before applying penalties and temperature.
        audit_nan: When ``True``, ORs a non-zero bit into ``nan_flags[:bs]``
            (where ``bs = logits.shape[0] // width``) for every request that had
            any ``NaN`` logit row.
        writeback_logits: When ``True`` and ``sanitize_nan_inf=True``, mutates
            ``logits`` in place with the sanitized values; when ``False``,
            sanitizes only the fp32 score output and leaves ``logits`` untouched.
        out: Optional caller-owned ``float32`` output buffer of shape
            ``logits.shape`` written in place and returned.

    Returns:
        The ``float32`` prepared score tensor of shape ``logits.shape`` (``out``
        when provided).
    """
    if logits.dim() != 2 or logits.dtype not in _SCORE_DTYPES:
        raise ValueError(
            f"prepare_sampling_scores_audited requires 2D float logits, "
            f"got shape={tuple(logits.shape)} dtype={logits.dtype}"
        )
    if audit_nan and nan_flags is None:
        raise ValueError("audit_nan=True requires nan_flags")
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
            nan_flags = torch.empty((0,), dtype=torch.int32, device=logits.device)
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


def has_mega_verify_sampling() -> bool:
    """Return whether native AscendC ``custom::npu_mega_verify_sampling`` is available."""
    return getattr(torch.ops.custom, "npu_mega_verify_sampling", None) is not None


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
    "chain_speculative_sampling_minp_target_only",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_renorm",
    "gather_and_expand_scalars",
    "has_mega_verify_sampling",
    "mega_verify_sampling",
    "min_p_renorm_prob",
    "nan_merge_oov_decode_npu",
    "prepare_sampling_scores",
    "prepare_sampling_scores_audited",
    "sample_from_probs",
    "supports_fused_minp_chain",
    "verify_chain_greedy",
]
