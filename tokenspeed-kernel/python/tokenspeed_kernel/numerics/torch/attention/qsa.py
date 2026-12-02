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

"""PyTorch references for ``tokenspeed_kernel.ops.attention.qsa``: the block
scorer, attention over the selected cache slots (with the FP8 prefill's
rounding model) and the BF16 KV scratch."""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel.numerics.torch.attention.mha import torch_dense_attention
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)


@register_kernel(
    "attention",
    "qsa_bf16_kv_scratch",
    name="torch_qsa_bf16_kv_scratch",
    solution="torch",
    signatures=frozenset(
        {
            format_signature(
                k_cache=dense_tensor_format(torch.float8_e4m3fn),
                k_scratch=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    priority=Priority.REFERENCE,
)
def torch_qsa_bf16_kv_scratch(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_requests: int,
    page_size: int,
    scratch_pages: int,
    k_scratch: torch.Tensor,
    v_scratch: torch.Tensor,
    page_map: torch.Tensor,
    out_slots: torch.Tensor,
    enable_pdl: bool,
) -> torch.Tensor:
    """Copy each request's pages to consecutive BF16 scratch pages, remap slots.

    Request ``r``'s page-table columns ``[0, ceil(seq_lens[r] / page_size))``
    follow the previous requests' pages from scratch page 1; pages from
    ``scratch_pages`` on are not written. ``page_map[p]`` records the scratch
    page of every copied cache page ``p``. A positive slot ``p * page_size +
    o`` becomes ``page_map[p] * page_size + o``, or ``-1`` when that entry
    names no page below ``scratch_pages``; padding is unchanged.

    Returns:
        ``out_slots``.
    """
    del enable_pdl
    num_pool_pages = -(-k_cache.shape[0] // page_size)
    first = 1
    for request, length in enumerate(seq_lens[:num_requests].tolist()):
        count = -(-max(int(length), 0) // page_size)
        for column in range(count):
            scratch_page = first + column
            physical = int(page_table[request, column])
            if scratch_page >= scratch_pages or not 0 <= physical < num_pool_pages:
                continue
            page_map[physical] = scratch_page
            start = physical * page_size
            rows = min(page_size, k_cache.shape[0] - start)
            target = scratch_page * page_size
            k_scratch[target : target + rows] = k_cache[start : start + rows].float()
            v_scratch[target : target + rows] = v_cache[start : start + rows].float()
        first += count
    slots = selected_slots.long()
    valid = slots > 0
    pages = torch.where(valid, slots, 0) // page_size
    in_pool = valid & (pages < num_pool_pages)
    entries = torch.where(
        in_pool, page_map.long()[pages.clamp(max=page_map.numel() - 1)], 0
    )
    mapped = in_pool & (entries > 0) & (entries < scratch_pages)
    remapped = torch.where(mapped, entries * page_size + slots % page_size, -1)
    out_slots.copy_(torch.where(valid, remapped, slots))
    return out_slots


@register_kernel(
    "attention",
    "qsa_selected_attention",
    name="torch_qsa_selected_attention",
    solution="torch",
    signatures=format_signatures(
        "q", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.REFERENCE,
)
def torch_qsa_selected_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """Attention of each query row over its selected cache slots.

    Slots ``<= 0`` are padding; a row with no slots returns zeros. Cache
    values dequantize by the per-tensor ``k_scale``/``v_scale``.

    Args:
        q: ``[rows, heads, D]``.
        k_cache, v_cache: ``[slots, kv_heads, D]``.
        selected_slots: ``[rows, topk]``.
        scale: Logit scale.

    Returns:
        ``[rows, heads, Dv]`` in ``q``'s dtype.
    """
    output = torch.zeros(
        (q.shape[0], q.shape[1], v_cache.shape[-1]),
        dtype=torch.float32,
        device=q.device,
    )
    for row in range(q.shape[0]):
        slots = selected_slots[row][selected_slots[row] > 0].long()
        if slots.numel() == 0:
            continue
        output[row], _ = torch_dense_attention(
            q[row, None],
            k_cache[slots].float() * k_scale,
            v_cache[slots].float() * v_scale,
            scale=scale,
            causal_offset=None,
            window_left=None,
            sinks=None,
        )
    return output.to(q.dtype)


def torch_qsa_fp8_single_tile(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    scale: float | torch.Tensor,
    v_scale: float,
) -> torch.Tensor:
    """Reference for PrimTS E4M3 probabilities with one softmax tile per row.

    Q/K/V are the MMA operands after rounding. The caller folds Q and K
    descales into `scale`. PrimTS uses the FP8-rounded exponentials in both
    the weighted sum and its denominator.
    """
    output = torch.zeros_like(q, dtype=torch.bfloat16)
    kv_heads = k_cache.shape[1]
    query_heads_per_kv = q.shape[1] // kv_heads
    fp8 = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8).max
    for row in range(q.shape[0]):
        slots = selected_slots[row][selected_slots[row] > 0].long()
        if slots.numel() == 0:
            continue
        query = q[row].float().reshape(kv_heads, query_heads_per_kv, q.shape[-1])
        keys = k_cache[slots].float().transpose(0, 1)
        values = v_cache[slots].float().transpose(0, 1)
        logits = (query @ keys.transpose(1, 2)) * scale
        shifted = (logits - logits.amax(dim=-1, keepdim=True)).exp()
        weights = (shifted * fp8_max).to(fp8).float()
        result = (weights @ values) / weights.sum(dim=-1, keepdim=True)
        output[row] = result.flatten(0, 1) * v_scale
    return output


@register_kernel(
    "attention",
    "qsa_paged_block_scores",
    name="torch_qsa_paged_block_scores",
    solution="torch",
    signatures=format_signatures("query", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.REFERENCE,
)
def torch_qsa_paged_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    complete: torch.Tensor,
    *,
    page_size: int,
) -> torch.Tensor:
    """``sum_h relu(q_h . k_b)`` of every block key in each row's request.

    Block ``b`` of a request reads ``key_cache[table[r, b // page_size] *
    page_size + b % page_size, 0]``; blocks past ``complete`` score ``-inf``.

    Returns:
        FP32 ``[rows, table_width * page_size]``.
    """
    num_blocks = table.shape[1] * page_size
    blocks = torch.arange(num_blocks, device=query.device)
    slots = table[requests].long()[:, blocks // page_size] * page_size + (
        blocks % page_size
    )
    keys = key_cache[slots, 0].float()
    scores = torch.relu(torch.einsum("rhd,rnd->rhn", query.float(), keys)).sum(1)
    return torch.where(blocks[None, :] < complete[:, None], scores, -torch.inf)


def qsa_fp8_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    ids: torch.Tensor,
    *,
    attention_scale: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """QSA FP8 prefill attention with explicit Q/P FP8 rounding, FP32 accumulation.

    The contract of the native FP8 CuTe DSL prefill: 12 query heads per KV
    head, head dim 256, and up to 512 complete four-token blocks plus a causal
    tail per row.

    Uses per-head maxabs/448 Q scales and 128-token online-softmax tiles with
    FP8-rounded probabilities. The caller configures IEEE matmul precision;
    this function does not change global precision settings.

    Args:
        q: Queries [rows, 12 * kv_heads, 256], converted to FP32 before quantizing.
        k: Key-cache values [cache_slots, kv_heads, 256].
        v: Value-cache values with the same shape as k.
        slots: Physical slots [rows, 2051]. Complete four-token blocks occupy
            the prefix (up to 2048 entries); up to three causal tail tokens
            occupy columns starting at 2048. Nonpositive slots are masked.
        positions: Zero-based query positions [rows], bounding each row's
            complete-block prefix and tail; negative positions give empty rows.
        ids: One-dimensional indices of the query rows to evaluate, in output order.
        attention_scale: Scalar multiplier for query-key scores.
        k_scale: Scalar key-cache descale applied to scores.
        v_scale: Scalar value-cache descale applied to the normalized output.

    Returns:
        FP32 attention values [len(ids), 12 * kv_heads, 256], with zero for
        fully masked rows. Final BF16 rounding is left to the caller.
    """
    kv_heads = k.shape[1]
    queries = q[ids].float().reshape(len(ids), kv_heads, 12, 256)
    selected, pos = slots[ids], positions[ids]
    visible = (pos + 1).clamp_min(0)
    complete = (visible // 4).clamp_max(512) * 4
    length = complete + visible % 4
    logical = torch.arange(2051, device=q.device)[None, :]
    columns = torch.where(
        logical < complete[:, None], logical, 2048 + logical - complete[:, None]
    ).clamp_max(2050)
    physical = selected.gather(1, columns.long()).long()
    valid = (logical < length[:, None]) & (physical > 0)
    physical = torch.where(valid, physical, torch.zeros_like(physical))
    operands = []
    for cache in (k, v):
        x = cache[physical].float().permute(0, 2, 1, 3).contiguous()
        operands.append(torch.where(valid[:, None, :, None], x, torch.zeros_like(x)))
    keys, values = operands
    maximum = queries.abs().amax(-1, keepdim=True)
    # Use correctly rounded FP32 division; Torch scalar division can instead
    # multiply by a rounded reciprocal and change FP8 midpoint decisions.
    scale = torch.where(
        maximum > 0, (maximum.double() / 448.0).float(), torch.ones_like(maximum)
    )
    quantized = (
        (queries.double() / scale.double())
        .float()
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .float()
    )
    scores = (
        (quantized @ keys.transpose(-1, -2))
        * (
            scale
            * (
                float(k_scale)
                * float(
                    torch.tensor(
                        math.log2(math.e) * attention_scale, dtype=torch.float32
                    )
                )
            )
        )
    ).masked_fill(~valid[:, None, None, :], -torch.inf)
    running_max = torch.full(scores.shape[:-1], -torch.inf, device=q.device)
    denominator = torch.zeros_like(running_max)
    numerator = torch.zeros((*running_max.shape, 256), device=q.device)
    for start in range(0, 2051, 128):
        tile = scores[..., start : start + 128]
        updated = torch.maximum(running_max, tile.amax(-1))
        safe = torch.where(torch.isneginf(updated), torch.zeros_like(updated), updated)
        alpha = torch.exp2(running_max - safe)
        probability = torch.exp2(tile - safe[..., None])
        denominator = denominator * alpha + probability.sum(-1)
        rounded = (probability * 448.0).to(torch.float8_e4m3fn).float()
        numerator = (
            numerator * alpha[..., None] + rounded @ values[..., start : start + 128, :]
        )
        running_max = updated
    return (
        numerator * (v_scale / (denominator.clamp_min(1e-30)[..., None] * 448.0))
    ).reshape(len(ids), kv_heads * 12, 256)


def qsa_stream_topk_ids(scores: torch.Tensor, k: int) -> list[int]:
    """Top-k block ids under the stream path's tie-breaking.

    Packed keys are ``(score_bits + 1) << 32 | block_id`` with zero reserved
    for non-finite scores, so equal FP32 bits prefer the larger block id.
    """
    ids = torch.arange(scores.shape[0], device=scores.device)
    bits = scores.contiguous().view(torch.int32).to(torch.int64)
    packed = ((bits + 1) << 32) | ids.to(torch.int64)
    packed = torch.where(torch.isfinite(scores), packed, torch.zeros_like(packed))
    top = torch.topk(packed, k).values
    return [int(v & 0xFFFFFFFF) for v in top.tolist() if v != 0]


def qsa_logits_topk_ids(scores: torch.Tensor, k: int) -> list[int]:
    """Top-k block ids under the logits selection's tie-breaking: equal scores
    prefer the smaller id and non-finite scores never win."""
    order = torch.argsort(scores, descending=True, stable=True)
    return [int(i) for i in order[:k].tolist() if torch.isfinite(scores[int(i)])]


@register_kernel(
    "attention",
    "qwen4_exp_qsa_pool_compress",
    name="torch_qwen4_exp_qsa_pool_compress",
    solution="torch",
    signatures=format_signatures("token_k", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.REFERENCE,
)
def torch_qwen4_exp_qsa_pool_compress(
    token_k: torch.Tensor,
    logical: torch.Tensor,
    requests: torch.Tensor,
    recent_locs: torch.Tensor,
    raw: torch.Tensor,
    position_values: torch.Tensor,
    position_cache: torch.Tensor,
    *,
    recent_page_size: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool each row's ``ratio`` logical positions ending at it.

    A pooled position ``k`` steps back comes from the current batch when the
    row ``k`` rows earlier belongs to the same request and holds it (a
    request's rows are contiguous with consecutive positions), otherwise from
    the request's raw recent page at slot ``position % ratio``. The pool's
    first position value likewise comes from the batch or the page's position
    cache.

    Returns:
        ``(pooled [rows, ...] in raw's dtype, first position values)``.
    """
    rows = logical.shape[0]
    raw_pages = recent_locs.long().clamp_min(0) // recent_page_size
    row_ids = torch.arange(rows, device=logical.device)
    offsets = torch.arange(ratio - 1, -1, -1, device=logical.device)
    source_rows = row_ids.unsqueeze(1) - offsets
    safe_source = source_rows.clamp(min=0, max=max(rows - 1, 0))
    expected = logical.unsqueeze(1) - offsets
    from_current = source_rows >= 0
    if rows:
        from_current &= requests[safe_source] == requests.unsqueeze(1)
        from_current &= logical[safe_source] == expected
    raw_slots = torch.remainder(expected, ratio).long()
    cached = raw[raw_pages.unsqueeze(1), raw_slots]
    current = token_k[safe_source].to(raw.dtype)
    group = torch.where(from_current.view(rows, ratio, 1, 1), current, cached)
    pooled = group.float().mean(dim=1).to(raw.dtype)
    cached_first = position_cache[raw_pages]
    current_first = position_values[safe_source[:, 0]]
    first = torch.where(from_current[:, :1], current_first, cached_first)
    return pooled, first


@register_kernel(
    "attention",
    "qwen4_exp_qsa_rope",
    name="torch_qwen4_exp_qsa_rope",
    solution="torch",
    signatures=format_signatures("tensor", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.REFERENCE,
)
def torch_qwen4_exp_qsa_rope(
    tensor: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rotary_dim: int,
    sections: list[int] | None,
) -> torch.Tensor:
    """NeoX RoPE of the first ``rotary_dim`` features in ``tensor``'s dtype.

    2-D ``positions`` with ``sections`` take each section's cos/sin from its
    own position row (M-RoPE); without ``sections`` only row 0 is used.
    """
    if positions.ndim == 2 and sections is None:
        positions = positions[0]
    cos, sin = cos_sin_cache[positions.long()].chunk(2, dim=-1)
    if positions.ndim == 2:
        cos = torch.cat(
            [part[axis] for axis, part in enumerate(cos.split(sections, -1))], dim=-1
        )
        sin = torch.cat(
            [part[axis] for axis, part in enumerate(sin.split(sections, -1))], dim=-1
        )
    first, second = tensor[..., :rotary_dim].chunk(2, dim=-1)
    cos = cos.unsqueeze(-2).to(tensor.dtype)
    sin = sin.unsqueeze(-2).to(tensor.dtype)
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), -1)
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


@register_kernel(
    "attention",
    "qwen4_exp_qsa_recent_rows",
    name="torch_qwen4_exp_qsa_recent_rows",
    solution="torch",
    signatures=format_signatures("token_k", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.REFERENCE,
)
def torch_qwen4_exp_qsa_recent_rows(
    token_k: torch.Tensor,
    logical: torch.Tensor,
    requests: torch.Tensor,
    recent_locs: torch.Tensor,
    position_values: torch.Tensor,
    raw: torch.Tensor,
    position_cache: torch.Tensor,
    *,
    recent_page_size: int,
    ratio: int,
    write_mask: torch.Tensor | None,
    request_limit: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The raw recent pages after writing each row that stays recent.

    A row writes its key to slot ``position % ratio`` of its page (and its
    position value when the slot is 0) unless masked out (``write_mask``,
    default ``recent_locs > 0``), the same request's row ``ratio`` later in
    the batch supersedes it in the same physical page, or its request is past
    ``request_limit``.

    Returns:
        Updated copies of ``(raw, position_cache)``.
    """
    raw = raw.clone()
    position_cache = position_cache.clone()
    rows = logical.shape[0]
    mask = recent_locs > 0 if write_mask is None else write_mask.clone()
    pages = recent_locs.long().clamp_min(0) // recent_page_size
    if rows:
        row_ids = torch.arange(rows, device=logical.device)
        future = row_ids + ratio
        has_future = future < rows
        safe_future = future.clamp(max=rows - 1)
        has_future &= mask[safe_future]
        has_future &= requests[safe_future] == requests
        has_future &= logical[safe_future] == logical + ratio
        has_future &= pages[safe_future] == pages
        mask = mask & ~has_future
    if request_limit is not None:
        mask &= requests < request_limit
    slots = torch.remainder(logical.long(), ratio)
    for row in range(rows):
        if not bool(mask[row]):
            continue
        raw[pages[row], slots[row]] = token_k[row].to(raw.dtype)
        if slots[row] == 0:
            position_cache[pages[row]] = position_values[row]
    return raw, position_cache
