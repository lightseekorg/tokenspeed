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

"""Portable torch leaves for the sampling family."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DeferredTargetProbs,
    materialize_deferred_rows_torch,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@register_kernel(
    "sampling",
    "synthetic_targets",
    name="torch_synthetic_targets",
    solution="torch",
    signatures=format_signatures("probs", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_synthetic_targets(
    probs: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    seeds: torch.Tensor,
    frontiers: torch.Tensor,
    *,
    deferred_target: DeferredTargetProbs | None = None,
) -> torch.Tensor:
    """Reference synthetic target draw supporting optional deferred rows.

    Args:
        probs: FP32 ``[rows, width, vocab]`` target probabilities.
        lengths: ``[rows]`` acceptance lengths in ``[1, width]``.
        slots: ``[rows]`` request-pool indices in target row order.
        seeds: Pool-indexed int64 request seeds.
        frontiers: Pool-indexed accepted input lengths before this forward.
        deferred_target: Optional per-row deferred softmax descriptors for
            uncut and greedy target rows.

    Returns:
        Int64 ``[rows]`` sampled target token IDs.
    """
    from tokenspeed_kernel.thirdparty.triton.vllm_gumbel import gumbel_noise_torch

    rows, width, vocab = probs.shape
    row_ids = torch.arange(rows, device=probs.device)
    if deferred_target is not None:
        flat_indices = row_ids * width + (lengths.long() - 1)
        selected = materialize_deferred_rows_torch(
            probs, deferred_target, row_indices=flat_indices
        )
    else:
        selected = probs[row_ids, lengths.long() - 1]
    noise = gumbel_noise_torch(
        seeds[slots][:, None],
        (frontiers[slots].long() + lengths)[:, None],
        torch.arange(vocab, device=probs.device)[None, :],
    )
    return (selected.log() + noise).argmax(-1)


@register_kernel(
    "sampling",
    "block_sumexp",
    name="torch_block_sumexp",
    solution="torch",
    features={"batch_invariant"},
    signatures=format_signatures("shifted", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_block_sumexp(shifted: torch.Tensor, *, block_size: int) -> torch.Tensor:
    """Per-block ``sum(exp(x))`` with one fixed binary tree per block.

    Every block is reduced by halving: element ``i`` is added to element
    ``i + half`` at each level, so the association order depends only on
    ``block_size`` and every row of every batch shape follows the same tree
    (the ``batch_invariant`` feature). Vendor leaves (e.g. the fixed-order
    operator kit's ``sumexp``) register the same op with their own in-block
    order; this leaf is the portable one.

    Args:
        shifted: ``[rows, vocab]`` fp32 logits already shifted by the row max;
            ``vocab`` is a multiple of ``block_size``.
        block_size: Width of each block; a power of two.

    Returns:
        ``[rows, vocab // block_size]`` fp32 block sums.
    """
    rows, vocab = shifted.shape
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two, got {block_size}")
    if vocab % block_size:
        raise ValueError(f"vocab {vocab} is not a multiple of block_size {block_size}")
    # ``exp`` allocates the one buffer the fold runs in: ``reshape`` takes a
    # non-contiguous ``shifted`` (``view`` would not), and each level adds the
    # upper half onto the lower half in place, so no level allocates.
    values = torch.exp(shifted).reshape(rows, vocab // block_size, block_size)
    width = block_size
    while width > 1:
        half = width // 2
        values[..., :half] += values[..., half:width]
        width = half
    return values[..., 0]


@register_kernel(
    "sampling",
    "full_vocab_sum",
    name="torch_full_vocab_sum",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_sum(values: torch.Tensor) -> torch.Tensor:
    """Fold block partials left to right, starting at block zero.

    Args:
        values: FP32 [rows, blocks], at least one block.

    Returns:
        FP32 [rows] in exactly ((p0 + p1) + p2) order.
    """
    total = values[:, 0]
    for block in range(1, values.shape[1]):
        total = total + values[:, block]
    return total


@register_kernel(
    "sampling",
    "full_vocab_head",
    name="torch_full_vocab_head",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_head(shifted, ids, log_z, *, form):
    """Gather [rows, K] shifted logits and apply the explicit subtraction form."""
    selected = shifted.gather(1, ids)
    if form == "direct":
        return selected - log_z[:, None]
    if form == "negative-cross-entropy":
        return -(log_z[:, None] - selected)
    raise ValueError(f"unknown full-vocabulary logprob form: {form!r}")


@register_kernel(
    "sampling",
    "full_vocab_pack",
    name="torch_full_vocab_pack",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_pack(
    shifted,
    log_z,
    ids,
    head,
    tail,
    tokens,
    *,
    prediction_rows,
    form,
):
    """Pack binary records and sampled-score bits in output-token order.

    Args:
        shifted: FP32 [rows, vocab] original logits minus each row's maximum.
        log_z: FP32 [rows] log denominators in shifted-logit space.
        ids: Int64 [rows, K] head vocabulary IDs, unit column stride.
        head: FP32 [rows, K] head scores, or None to gather and score while packing.
        tail: FP32 [rows] tail log masses.
        tokens: Int32 or int64 [rows] output IDs; padded IDs are retained.
        prediction_rows: Int64 [rows] prediction-row mapping, or None.
        form: "direct" or "negative-cross-entropy", preserving zero sign.

    Returns:
        Int32 [rows, 3 + 2*K]: token, tail bits, IDs, head bits, sampled bits.
    """
    if head is None:
        head = torch_full_vocab_head(shifted, ids, log_z, form=form)
    target = tokens.long().clamp(0, shifted.shape[1] - 1)
    if prediction_rows is None:
        selected = shifted.gather(1, target[:, None]).squeeze(1)
    else:
        selected = shifted[prediction_rows, target]
        log_z = log_z.index_select(0, prediction_rows)
        ids, head, tail = (
            value.index_select(0, prediction_rows) for value in (ids, head, tail)
        )
    sampled = selected - log_z if form == "direct" else -(log_z - selected)
    return torch.cat(
        (
            tokens.to(torch.int32)[:, None],
            tail.contiguous().view(torch.int32)[:, None],
            ids.to(torch.int32),
            head.contiguous().view(torch.int32),
            sampled.contiguous().view(torch.int32)[:, None],
        ),
        dim=1,
    )


@register_kernel(
    "sampling",
    "full_vocab_topk",
    name="torch_full_vocab_topk",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_topk(logits, *, k, active_rows):
    """Reference sorted values/IDs; inactive rows are not consumed."""
    return torch.topk(logits, k, dim=-1)


@register_kernel(
    "sampling",
    "full_vocab_maximum",
    name="torch_full_vocab_maximum",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_maximum(logits, topk_values):
    """Keep torch.max's original first-index behavior, including signed zero."""
    return logits.max(dim=-1).values


@register_kernel(
    "sampling",
    "full_vocab_tail",
    name="torch_full_vocab_tail",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_tail(logits, ids, log_z, *, row_maximum, active_rows):
    """Masked raw-logit logsumexp minus (row_maximum + log_z), restoring input."""
    selected = logits.gather(1, ids)
    logits.scatter_(1, ids, -torch.inf)
    tail = torch.logsumexp(logits, dim=-1) - (row_maximum + log_z)
    logits.scatter_(1, ids, selected)
    return tail


@register_kernel(
    "sampling",
    "full_vocab_active_rows",
    name="torch_full_vocab_active_rows",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_active_rows(
    accept_lengths,
    req_pool_indices,
    *,
    num_prefill_outputs,
    num_extends,
    decode_width,
    padding_index,
    prediction_rows,
):
    """Fixed-size source-row mask for mixed prefills, chain and tree decode."""
    rows = num_prefill_outputs + (accept_lengths.numel() - num_extends) * decode_width
    offsets = torch.arange(rows, device=accept_lengths.device)
    decode = offsets - num_prefill_outputs
    requests = torch.where(
        offsets < num_prefill_outputs, offsets, num_extends + decode // decode_width
    )
    positions = torch.where(offsets < num_prefill_outputs, 0, decode % decode_width)
    valid = (positions < accept_lengths[requests]) & (
        req_pool_indices[requests] != padding_index
    )
    sources = offsets if prediction_rows is None else prediction_rows
    # Invalid tree slots can alias accepted source rows. Only true flags may
    # contribute; scatter-add avoids a false duplicate clearing a valid row.
    counts = torch.zeros(rows, device=accept_lengths.device, dtype=torch.int32)
    counts.scatter_add_(0, sources, valid.to(torch.int32))
    return counts != 0


@register_kernel(
    "sampling",
    "full_vocab_source_shift",
    name="torch_full_vocab_source_shift",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_source_shift(logits, maximum):
    """Own original FP32 logits and subtract the same per-row maximum."""
    source = logits.clone()
    return source, source - maximum[:, None]


@register_kernel(
    "sampling",
    "full_vocab_row_selection_supports",
    name="torch_full_vocab_row_selection_supports",
    solution="torch",
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def torch_full_vocab_row_selection_supports(logits):
    """The reference computes complete rows before sampling."""
    return False


_MIN_DRAFT_MASS = 2**-31


@register_kernel(
    "sampling",
    "deepinfer_prepare_target_scores",
    name="torch_deepinfer_prepare_target_scores",
    solution="torch",
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_prepare_target_scores(
    logits: torch.Tensor,
    row_slots: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    has_bias_pool: torch.Tensor,
    *,
    candidates: torch.Tensor | None,
    owners: torch.Tensor | None,
    local_cols: torch.Tensor | None,
    width: int,
    sanitize: bool,
) -> torch.Tensor:
    """Reference target score preparation (cast, penalties/bias, optional sanitize)."""
    del has_bias_pool
    scores = logits.float().contiguous()
    if scores.shape[0] == 0:
        return scores
    slots = row_slots.long()
    row_counts = counts.index_select(0, slots)
    if candidates is not None and width > 1:
        bs = candidates.shape[0]
        positions = torch.arange(width, device=candidates.device)
        drafts = candidates[:, 1:].long()
        valid = (drafts >= 0) & (drafts < row_counts.shape[1])
        weights = (positions[:, None] >= positions[None, 1:]) & valid[:, None, :]
        indices = drafts.clamp(0, row_counts.shape[1] - 1)[:, None, :].expand_as(
            weights
        )
        indices = indices.reshape(bs * width, width - 1)
        weights = weights.reshape(bs * width, width - 1)
        if owners is not None and local_cols is not None:
            source_rows = owners.long() * width + local_cols.long().clamp(0, width - 1)
            indices = indices.index_select(0, source_rows)
            weights = weights.index_select(0, source_rows)
        row_counts.scatter_add_(1, indices, weights.to(row_counts.dtype))
    active = row_counts > 0
    counts_f = row_counts.to(scores.dtype)
    active_f = active.to(scores.dtype)
    rep = rep_pen_pool.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    freq = freq_pen_pool.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    pres = pres_pen_pool.index_select(0, slots).to(scores.dtype).unsqueeze(-1)
    scales = torch.where(active, rep.expand_as(scores), torch.ones_like(scores))
    scores = torch.where(scores > 0, scores / scales, scores * scales)
    scores = scores - freq * counts_f - pres * active_f
    scores = scores + logit_bias.index_select(0, slots).to(scores.dtype)
    if sanitize:
        scores.nan_to_num_(
            nan=-torch.inf, posinf=torch.finfo(scores.dtype).max, neginf=-torch.inf
        )
    return scores


@register_kernel(
    "sampling",
    "deepinfer_prepare_verify_meta",
    name="torch_deepinfer_prepare_verify_meta",
    solution="torch",
    signatures=format_signatures("temp_pool", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_prepare_verify_meta(
    temp_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    min_p_gap_pool: torch.Tensor,
    slots: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    *,
    extend_lengths: torch.Tensor | None,
    candidates: torch.Tensor | None,
    table: torch.Tensor | None,
    owners: torch.Tensor | None,
    local_cols: torch.Tensor | None,
    live: torch.Tensor | None,
    widths: torch.Tensor | None,
    rows: int,
    width: int,
    vocab_size: int,
):
    """Reference per-row metadata preparation for DeepInfer target sampling/verify."""
    slots_l = slots.long()
    bs = slots_l.numel()
    columns = torch.arange(width, device=slots_l.device)
    dense_slots = slots_l.repeat_interleave(width)
    source_rows = (
        None
        if owners is None or local_cols is None
        else owners.long() * width + local_cols.long().clamp(0, width - 1)
    )
    row_slots = (
        dense_slots if source_rows is None else dense_slots.index_select(0, source_rows)
    )
    temps = temp_pool.index_select(0, row_slots)
    top_ks = top_k_pool.index_select(0, row_slots)
    top_ps = top_p_pool.index_select(0, row_slots)
    seeds = seed_pool.index_select(0, row_slots)
    max_gaps = min_p_gap_pool.index_select(0, row_slots)

    positions = valid_cache_lengths.index_select(0, slots_l).long() + 1
    if extend_lengths is not None:
        positions[: extend_lengths.numel()] += extend_lengths - 1
    positions = (positions[:, None] + columns).flatten()
    if source_rows is not None:
        positions = positions.index_select(0, source_rows)

    draft_ids = verify = None
    if table is not None:
        assert candidates is not None
        ids = torch.nn.functional.pad(candidates[:, 1:], (0, 1)).flatten().int()
        if source_rows is None:
            col_indices = columns.expand(bs, width).flatten()
            verify = (columns + 1 < width).expand(bs, width).flatten()
        else:
            assert live is not None and widths is not None and owners is not None
            ids = ids.index_select(0, source_rows)
            col_indices = source_rows % width
            verify = live & (local_cols + 1 < widths.index_select(0, owners))
        draft_ids = ids.clamp(0, vocab_size - 1)
        mass = table[row_slots, col_indices, draft_ids.long()]
        verify = (
            verify
            & (row_slots != 0)
            & (ids == draft_ids)
            & (mass >= _MIN_DRAFT_MASS)
            & (mass <= 1.0)
        )
    return (
        row_slots,
        temps,
        top_ks,
        top_ps,
        seeds,
        max_gaps,
        positions,
        draft_ids,
        verify,
    )


@register_kernel(
    "sampling",
    "deepinfer_gather_draft_probs",
    name="torch_deepinfer_gather_draft_probs",
    solution="torch",
    signatures=format_signatures("table", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_gather_draft_probs(
    table: torch.Tensor,
    row_slots: torch.Tensor,
    verify: torch.Tensor,
    *,
    local_cols: torch.Tensor | None,
    width: int,
) -> torch.Tensor:
    """Reference contiguous FP32 gather of draft probability rows."""
    del verify
    rows = row_slots.numel()
    if local_cols is None:
        cols = torch.arange(rows, device=table.device) % width
    else:
        cols = local_cols.long().clamp(0, width - 1)
    return table.flatten(0, 1).index_select(0, row_slots.long() * width + cols)


@register_kernel(
    "sampling",
    "deepinfer_finalize_verify",
    name="torch_deepinfer_finalize_verify",
    solution="torch",
    signatures=format_signatures("ids", "dense", {torch.int32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_finalize_verify(
    ids: torch.Tensor,
    *,
    accepted: torch.Tensor | None,
    verify: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    tokens_out: torch.Tensor,
    lengths_out: torch.Tensor,
    bs: int,
    width: int,
) -> None:
    """Reference pre-broadcast write of predict tokens and accepted lengths."""
    if bs == 0:
        return
    columns = torch.arange(width, device=ids.device)
    output_rows = None
    widths = None
    if query_start_loc is not None:
        widths = query_start_loc[1:] - query_start_loc[:-1]
        output_rows = (
            (query_start_loc[:-1, None] + columns).flatten().clamp_max(ids.numel() - 1)
        )
    tokens_out.copy_(ids if output_rows is None else ids.index_select(0, output_rows))
    if accepted is None:
        lengths_out.fill_(1)
    else:
        assert verify is not None
        passed = accepted & verify
        if output_rows is not None:
            passed = passed.index_select(0, output_rows)
        first_failure = torch.where(passed.view(bs, width), width, columns)
        lengths_out.copy_(first_failure.amin(1) + 1)
    if widths is not None:
        lengths_out.masked_fill_(widths == 0, 0)


@register_kernel(
    "sampling",
    "deepinfer_commit_counts",
    name="torch_deepinfer_commit_counts",
    solution="torch",
    signatures=format_signatures("counts", "dense", {torch.int32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_commit_counts(
    counts: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    sample_count_weights: torch.Tensor,
    *,
    accept_index_out: torch.Tensor | None,
    batch_row_offset: int,
    width: int,
    mask_unemitted_tokens: bool,
) -> None:
    """Reference post-broadcast masking, accept_index population, and count update."""
    bs = slots.numel()
    if bs == 0:
        return
    columns = torch.arange(width, device=slots.device)
    emitted = columns < lengths[:, None]
    emitted_flat = emitted.flatten()
    if mask_unemitted_tokens:
        tokens.masked_fill_(~emitted_flat, 0)
    if accept_index_out is not None:
        indices = torch.arange(bs * width, device=slots.device, dtype=torch.int32)
        accept_index_out.copy_(indices.masked_fill(~emitted_flat, -1))
    rows = slots.long().repeat_interleave(width)
    weights = (
        sample_count_weights[batch_row_offset : batch_row_offset + bs, None] * emitted
    ).flatten() * (rows != 0)
    counts.index_put_((rows, tokens.long()), weights.to(torch.int32), accumulate=True)


@register_kernel(
    "sampling",
    "deepinfer_gather_pool_params",
    name="torch_deepinfer_gather_pool_params",
    solution="torch",
    signatures=format_signatures("temp_pool", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_gather_pool_params(
    temp_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    min_p_gap_pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    seed_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference gather of per-row sampling parameters from request pools."""
    slots_l = slots.long()
    return (
        temp_pool.index_select(0, slots_l),
        top_k_pool.index_select(0, slots_l),
        top_p_pool.index_select(0, slots_l),
        seed_pool.index_select(0, slots_l) + seed_offset,
        min_p_gap_pool.index_select(0, slots_l),
    )


@register_kernel(
    "sampling",
    "deepinfer_prepare_draft_logits",
    name="torch_deepinfer_prepare_draft_logits",
    solution="torch",
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_prepare_draft_logits(
    logits: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    out_logits: torch.Tensor | None,
    row_flags: torch.Tensor | None,
    base_positions: torch.Tensor | None,
    step_positions: torch.Tensor | None,
    pos_delta: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference draft logit cast/bias-add and non-finite row masking."""
    if base_positions is not None and step_positions is not None:
        step_positions.copy_(base_positions.to(torch.int64) + pos_delta)
    scores = logits.float()
    if bias is not None:
        scores = scores + bias.float()
    bad_hi = (torch.isnan(scores) | torch.isposinf(scores)).any(dim=-1)
    has_fin = torch.isfinite(scores).any(dim=-1)
    flags = bad_hi.to(torch.int32) | (has_fin.to(torch.int32) << 1)
    scores = scores.masked_fill(bad_hi[:, None], -torch.inf).contiguous()
    if out_logits is not None:
        out_logits.copy_(scores)
        scores = out_logits
    if row_flags is not None:
        row_flags.copy_(flags)
        flags = row_flags
    return scores, flags


@register_kernel(
    "sampling",
    "deepinfer_publish_draft_probs",
    name="torch_deepinfer_publish_draft_probs",
    solution="torch",
    signatures=format_signatures("probs", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_publish_draft_probs(
    probs: torch.Tensor,
    row_flags: torch.Tensor,
    write_slots: torch.Tensor,
    table: torch.Tensor,
    *,
    step_offset: int,
    ids: torch.Tensor | None,
    out_ids: torch.Tensor | None,
) -> None:
    """Reference clamp/zero-invalid and scatter of draft probabilities."""
    rows, vocab_size = probs.shape
    bs = write_slots.numel()
    if rows == 0 or vocab_size == 0 or bs == 0:
        return
    steps = rows // bs
    invalid = ((row_flags & 1) != 0) | ((row_flags & 2) == 0)
    clean = probs.clamp(max=1.0).masked_fill(invalid[:, None], 0.0)
    clean = clean.view(steps, bs, vocab_size).transpose(0, 1)
    write = write_slots.long()
    active = (write != table.shape[0] - 1)[:, None, None]
    window = slice(step_offset, step_offset + steps)
    table[write, window] = torch.where(active, clean, table[-1, window])
    if ids is not None and out_ids is not None:
        ids_2d = ids.view(steps, bs).t()
        if out_ids.ndim == 2:
            out_ids.copy_(ids_2d)
        else:
            out_ids.copy_(ids_2d[:, 0])


@register_kernel(
    "sampling",
    "deepinfer_sanitize_draft_probs_inplace",
    name="torch_deepinfer_sanitize_draft_probs_inplace",
    solution="torch",
    signatures=format_signatures("probs", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PORTABLE,
)
def torch_deepinfer_sanitize_draft_probs_inplace(
    probs: torch.Tensor, row_flags: torch.Tensor
) -> None:
    """Reference in-place clamp and invalid-row zeroing of draft probabilities."""
    invalid = ((row_flags & 1) != 0) | ((row_flags & 2) == 0)
    probs.clamp_max_(1.0).masked_fill_(invalid[:, None], 0.0)
