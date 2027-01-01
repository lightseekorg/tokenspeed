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

"""Portable Triton helper kernels for DeepInfer target and draft preparation."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_DEVICE_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"nvidia", "amd", "ascend"})
)
_FLT32_MAX = tl.constexpr(3.4028234663852886e38)
_MIN_DRAFT_MASS = tl.constexpr(4.6566128730773926e-10)  # exact 2**-31 in FP32
_BLOCK_V = 2048
_NPU_CHUNK_V = 16384
_NPU_SIMPLE_BLOCK_V = 4096
_GPU_DRAFT_CHUNK_V = 8192


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "width",
        "logits_row_stride",
        "counts_row_stride",
        "bias_row_stride",
        "out_row_stride",
        "cand_row_stride",
        "cand_col_stride",
        "row_slots_stride",
        "owners_stride",
        "local_cols_stride",
    ],
    do_not_specialize_on_alignment=[
        "logits_ptr",
        "counts_ptr",
        "logit_bias_ptr",
        "candidates_ptr",
        "out_ptr",
    ],
)
def _deepinfer_prepare_target_scores_kernel(
    logits_ptr,
    row_slots_ptr,
    counts_ptr,
    logit_bias_ptr,
    rep_pen_pool_ptr,
    freq_pen_pool_ptr,
    pres_pen_pool_ptr,
    has_bias_pool_ptr,
    candidates_ptr,
    owners_ptr,
    local_cols_ptr,
    out_ptr,
    vocab_size,
    width,
    logits_row_stride,
    counts_row_stride,
    bias_row_stride,
    out_row_stride,
    cand_row_stride,
    cand_col_stride,
    row_slots_stride,
    owners_stride,
    local_cols_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    PACKED: tl.constexpr,
    SANITIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    start0 = split * CHUNK_V

    slot = tl.load(row_slots_ptr + row * row_slots_stride).to(tl.int64)
    rep = tl.load(rep_pen_pool_ptr + slot).to(tl.float32)
    freq = tl.load(freq_pen_pool_ptr + slot).to(tl.float32)
    pres = tl.load(pres_pen_pool_ptr + slot).to(tl.float32)
    has_bias = tl.load(has_bias_pool_ptr + slot) != 0
    has_pen = (rep != 1.0) | (freq != 0.0) | (pres != 0.0)

    offs = tl.arange(0, BLOCK_V)
    logits_base = logits_ptr + row * logits_row_stride
    out_base = out_ptr + row * out_row_stride

    if not has_pen and not has_bias:
        # Hoist the common no-penalty/no-bias fast path outside the chunk loop
        # so Ascend BiShengIR vectorizes and pipelines the cast+sanitize loop.
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            x = tl.load(logits_base + cols, mask=mask, other=0.0).to(tl.float32)
            if SANITIZE:
                x = tl.where(x == x, x, float("-inf"))
                x = tl.where(x == float("inf"), _FLT32_MAX, x)
            tl.store(out_base + cols, x, mask=mask)
    else:
        counts_base = counts_ptr + slot * counts_row_stride
        bias_base = logit_bias_ptr + slot * bias_row_stride
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            x = tl.load(logits_base + cols, mask=mask, other=0.0).to(tl.float32)
            if has_pen:
                c = tl.load(counts_base + cols, mask=mask, other=0)
                active = c > 0
                c_f = c.to(tl.float32)
                a_f = active.to(tl.float32)
                scale = tl.where(active, rep, 1.0)
                x = tl.where(x > 0.0, tl.div_rn(x, scale), x * scale)
                x = x - (freq * c_f)
                x = x - (pres * a_f)
            if has_bias:
                b = tl.load(bias_base + cols, mask=mask, other=0.0).to(tl.float32)
                x = x + b
            if SANITIZE:
                x = tl.where(x == x, x, float("-inf"))
                x = tl.where(x == float("inf"), _FLT32_MAX, x)
            tl.store(out_base + cols, x, mask=mask)


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "width",
        "logits_row_stride",
        "counts_row_stride",
        "bias_row_stride",
        "out_row_stride",
        "cand_row_stride",
        "cand_col_stride",
        "row_slots_stride",
        "owners_stride",
        "local_cols_stride",
    ],
    do_not_specialize_on_alignment=[
        "logits_ptr",
        "counts_ptr",
        "logit_bias_ptr",
        "candidates_ptr",
        "out_ptr",
    ],
)
def _deepinfer_patch_candidate_penalties_kernel(
    logits_ptr,
    row_slots_ptr,
    counts_ptr,
    logit_bias_ptr,
    rep_pen_pool_ptr,
    freq_pen_pool_ptr,
    pres_pen_pool_ptr,
    has_bias_pool_ptr,
    candidates_ptr,
    owners_ptr,
    local_cols_ptr,
    out_ptr,
    vocab_size,
    width,
    logits_row_stride,
    counts_row_stride,
    bias_row_stride,
    out_row_stride,
    cand_row_stride,
    cand_col_stride,
    row_slots_stride,
    owners_stride,
    local_cols_stride,
    BLOCK_W: tl.constexpr,
    PACKED: tl.constexpr,
    SANITIZE: tl.constexpr,
):
    """Patch only the <= width-1 prefix candidate columns for active-penalty rows."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(row_slots_ptr + row * row_slots_stride).to(tl.int64)
    rep = tl.load(rep_pen_pool_ptr + slot).to(tl.float32)
    freq = tl.load(freq_pen_pool_ptr + slot).to(tl.float32)
    pres = tl.load(pres_pen_pool_ptr + slot).to(tl.float32)
    has_pen = (rep != 1.0) | (freq != 0.0) | (pres != 0.0)

    if has_pen:
        if PACKED:
            owner = tl.load(owners_ptr + row * owners_stride).to(tl.int64)
            raw_col = tl.load(local_cols_ptr + row * local_cols_stride).to(tl.int32)
            col_idx = tl.minimum(tl.maximum(raw_col, 0), width - 1)
        else:
            owner = row // width
            col_idx = (row % width).to(tl.int32)

        has_bias = tl.load(has_bias_pool_ptr + slot) != 0
        cand_base = candidates_ptr + owner * cand_row_stride
        logits_base = logits_ptr + row * logits_row_stride
        counts_base = counts_ptr + slot * counts_row_stride
        bias_base = logit_bias_ptr + slot * bias_row_stride
        out_base = out_ptr + row * out_row_stride

        offs_w = tl.arange(0, BLOCK_W)
        for base_j in range(1, width, BLOCK_W):
            j = base_j + offs_w
            in_prefix = j <= col_idx
            toks = tl.load(
                cand_base + j.to(tl.int64) * cand_col_stride,
                mask=in_prefix,
                other=-1,
            ).to(tl.int64)
            valid = in_prefix & (toks >= 0) & (toks < vocab_size)
            safe_toks = tl.where(valid, toks, 0)
            c = tl.load(counts_base + safe_toks, mask=valid, other=0).to(tl.int32)
            for k in range(1, col_idx + 1):
                other_tok = tl.load(cand_base + k.to(tl.int64) * cand_col_stride).to(
                    tl.int64
                )
                c = c + (valid & (other_tok == toks)).to(tl.int32)
            x = tl.load(logits_base + safe_toks, mask=valid, other=0.0).to(tl.float32)
            active = c > 0
            scale = tl.where(active, rep, 1.0)
            x = tl.where(x > 0.0, tl.div_rn(x, scale), x * scale)
            x = x - (freq * c.to(tl.float32))
            x = x - (pres * active.to(tl.float32))
            if has_bias:
                x = x + tl.load(bias_base + safe_toks, mask=valid, other=0.0).to(
                    tl.float32
                )
            if SANITIZE:
                x = tl.where(x == x, x, float("-inf"))
                x = tl.where(x == float("inf"), _FLT32_MAX, x)
            tl.store(out_base + safe_toks, x, mask=valid)


@register_kernel(
    "sampling",
    "deepinfer_prepare_target_scores",
    name="triton_deepinfer_prepare_target_scores",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_prepare_target_scores(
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
    """Cast target logits to FP32, apply active penalties/bias, and sanitize."""
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    rows, vocab_size = logits.shape
    out = torch.empty((rows, vocab_size), dtype=torch.float32, device=logits.device)
    if rows == 0 or vocab_size == 0:
        return out
    has_candidates = candidates is not None and width > 1
    packed = owners is not None
    dummy = row_slots
    chunk_v = _NPU_CHUNK_V if logits.device.type == "npu" else _BLOCK_V
    grid = (rows, triton.cdiv(vocab_size, chunk_v))
    _deepinfer_prepare_target_scores_kernel[grid](
        logits,
        row_slots,
        counts,
        logit_bias,
        rep_pen_pool,
        freq_pen_pool,
        pres_pen_pool,
        has_bias_pool,
        candidates if has_candidates else dummy,
        owners if packed else dummy,
        local_cols if packed else dummy,
        out,
        vocab_size,
        width,
        logits.stride(0),
        counts.stride(0),
        logit_bias.stride(0),
        out.stride(0),
        candidates.stride(0) if has_candidates else 0,
        candidates.stride(1) if has_candidates else 0,
        row_slots.stride(0),
        owners.stride(0) if packed else 0,
        local_cols.stride(0) if packed else 0,
        CHUNK_V=chunk_v,
        BLOCK_V=_BLOCK_V,
        HAS_CANDIDATES=has_candidates,
        PACKED=packed,
        SANITIZE=sanitize,
        num_warps=8,
        enable_fp_fusion=False,
    )
    if has_candidates:
        _deepinfer_patch_candidate_penalties_kernel[(rows,)](
            logits,
            row_slots,
            counts,
            logit_bias,
            rep_pen_pool,
            freq_pen_pool,
            pres_pen_pool,
            has_bias_pool,
            candidates,
            owners if packed else dummy,
            local_cols if packed else dummy,
            out,
            vocab_size,
            width,
            logits.stride(0),
            counts.stride(0),
            logit_bias.stride(0),
            out.stride(0),
            candidates.stride(0),
            candidates.stride(1),
            row_slots.stride(0),
            owners.stride(0) if packed else 0,
            local_cols.stride(0) if packed else 0,
            BLOCK_W=16,
            PACKED=packed,
            SANITIZE=sanitize,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit(
    do_not_specialize=[
        "rows",
        "width",
        "vocab_size",
        "num_extends",
        "slots_stride",
        "cand_row_stride",
        "cand_col_stride",
        "table_slot_stride",
        "table_step_stride",
        "owners_stride",
        "local_cols_stride",
        "live_stride",
        "widths_stride",
        "ext_stride",
    ],
    do_not_specialize_on_alignment=[
        "slots_ptr",
        "candidates_ptr",
        "table_ptr",
        "owners_ptr",
        "local_cols_ptr",
        "live_ptr",
        "widths_ptr",
        "extend_lengths_ptr",
    ],
)
def _deepinfer_prepare_verify_meta_kernel(
    slots_ptr,
    valid_cache_lengths_ptr,
    extend_lengths_ptr,
    temp_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    seed_pool_ptr,
    min_p_gap_pool_ptr,
    candidates_ptr,
    table_ptr,
    owners_ptr,
    local_cols_ptr,
    live_ptr,
    widths_ptr,
    row_slots_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    seeds_ptr,
    max_gaps_ptr,
    positions_ptr,
    draft_ids_ptr,
    verify_ptr,
    rows,
    width,
    vocab_size,
    num_extends,
    slots_stride,
    cand_row_stride,
    cand_col_stride,
    table_slot_stride,
    table_step_stride,
    owners_stride,
    local_cols_stride,
    live_stride,
    widths_stride,
    ext_stride,
    BLOCK_R: tl.constexpr,
    HAS_EXTEND: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
    PACKED: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < rows

    if PACKED:
        owner = tl.load(owners_ptr + r * owners_stride, mask=rmask, other=0).to(
            tl.int64
        )
        raw_col = tl.load(local_cols_ptr + r * local_cols_stride, mask=rmask, other=0)
        raw_col = raw_col.to(tl.int64)
        col_idx = tl.minimum(tl.maximum(raw_col, 0), width - 1)
    else:
        owner = r // width
        col_idx = r % width

    slot = tl.load(slots_ptr + owner * slots_stride, mask=rmask, other=0).to(tl.int64)
    tl.store(row_slots_ptr + r, slot, mask=rmask)

    tl.store(
        temps_ptr + r,
        tl.load(temp_pool_ptr + slot, mask=rmask, other=1.0),
        mask=rmask,
    )
    tl.store(
        top_ks_ptr + r,
        tl.load(top_k_pool_ptr + slot, mask=rmask, other=1),
        mask=rmask,
    )
    tl.store(
        top_ps_ptr + r,
        tl.load(top_p_pool_ptr + slot, mask=rmask, other=1.0),
        mask=rmask,
    )
    tl.store(
        seeds_ptr + r,
        tl.load(seed_pool_ptr + slot, mask=rmask, other=0),
        mask=rmask,
    )
    tl.store(
        max_gaps_ptr + r,
        tl.load(min_p_gap_pool_ptr + slot, mask=rmask, other=float("inf")),
        mask=rmask,
    )

    frontier = tl.load(valid_cache_lengths_ptr + slot, mask=rmask, other=0).to(tl.int64)
    if HAS_EXTEND:
        ext_mask = rmask & (owner < num_extends)
        ext_len = tl.load(
            extend_lengths_ptr + owner * ext_stride, mask=ext_mask, other=1
        ).to(tl.int64)
        base_pos = frontier + tl.where(owner < num_extends, ext_len, 1)
    else:
        base_pos = frontier + 1
    tl.store(positions_ptr + r, base_pos + col_idx, mask=rmask)

    if HAS_DRAFT:
        in_cand = rmask & (col_idx + 1 < width)
        raw_id = tl.load(
            candidates_ptr + owner * cand_row_stride + (col_idx + 1) * cand_col_stride,
            mask=in_cand,
            other=0,
        ).to(tl.int32)
        clamped_id = tl.minimum(tl.maximum(raw_id, 0), vocab_size - 1)
        tl.store(draft_ids_ptr + r, clamped_id, mask=rmask)

        if PACKED:
            is_live = tl.load(live_ptr + r * live_stride, mask=rmask, other=0) != 0
            req_w = tl.load(widths_ptr + owner * widths_stride, mask=rmask, other=0).to(
                tl.int64
            )
            step_ok = is_live & (raw_col + 1 < req_w)
        else:
            step_ok = col_idx + 1 < width

        check_mask = rmask & step_ok & (slot != 0) & (raw_id == clamped_id)
        mass = tl.load(
            table_ptr
            + slot * table_slot_stride
            + col_idx * table_step_stride
            + clamped_id.to(tl.int64),
            mask=check_mask,
            other=0.0,
        )
        ver = check_mask & (mass >= _MIN_DRAFT_MASS) & (mass <= 1.0)
        tl.store(verify_ptr + r, ver, mask=rmask)


@register_kernel(
    "sampling",
    "deepinfer_prepare_verify_meta",
    name="triton_deepinfer_prepare_verify_meta",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("temp_pool", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_prepare_verify_meta(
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Build per-row slots, sampling params, positions, draft IDs, and verify mask."""
    device = temp_pool.device
    row_slots = torch.empty((rows,), dtype=torch.int64, device=device)
    temps = torch.empty((rows,), dtype=torch.float32, device=device)
    top_ks = torch.empty((rows,), dtype=torch.int32, device=device)
    top_ps = torch.empty((rows,), dtype=torch.float32, device=device)
    seeds = torch.empty((rows,), dtype=torch.int64, device=device)
    max_gaps = torch.empty((rows,), dtype=torch.float32, device=device)
    positions = torch.empty((rows,), dtype=torch.int64, device=device)
    has_draft = table is not None
    draft_ids = (
        torch.empty((rows,), dtype=torch.int32, device=device) if has_draft else None
    )
    verify = (
        torch.empty((rows,), dtype=torch.bool, device=device) if has_draft else None
    )
    if rows == 0:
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

    has_extend = extend_lengths is not None and extend_lengths.numel() > 0
    packed = owners is not None
    dummy = slots
    block_r = 128
    _deepinfer_prepare_verify_meta_kernel[(triton.cdiv(rows, block_r),)](
        slots,
        valid_cache_lengths,
        extend_lengths if has_extend else dummy,
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        candidates if has_draft else dummy,
        table if has_draft else temp_pool,
        owners if packed else dummy,
        local_cols if packed else dummy,
        live if packed else dummy,
        widths if packed else dummy,
        row_slots,
        temps,
        top_ks,
        top_ps,
        seeds,
        max_gaps,
        positions,
        draft_ids if has_draft else dummy,
        verify if has_draft else dummy,
        rows,
        width,
        vocab_size,
        extend_lengths.numel() if has_extend else 0,
        slots.stride(0),
        candidates.stride(0) if has_draft else 0,
        candidates.stride(1) if has_draft else 0,
        table.stride(0) if has_draft else 0,
        table.stride(1) if has_draft else 0,
        owners.stride(0) if packed else 0,
        local_cols.stride(0) if packed else 0,
        live.stride(0) if packed else 0,
        widths.stride(0) if packed else 0,
        extend_lengths.stride(0) if has_extend else 0,
        BLOCK_R=block_r,
        HAS_EXTEND=has_extend,
        HAS_DRAFT=has_draft,
        PACKED=packed,
        num_warps=4,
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


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "width",
        "table_slot_stride",
        "table_step_stride",
        "out_row_stride",
        "row_slots_stride",
        "local_cols_stride",
    ],
    do_not_specialize_on_alignment=[
        "table_ptr",
        "row_slots_ptr",
        "verify_ptr",
        "local_cols_ptr",
        "out_ptr",
    ],
)
def _deepinfer_gather_draft_probs_kernel(
    table_ptr,
    row_slots_ptr,
    verify_ptr,
    local_cols_ptr,
    out_ptr,
    vocab_size,
    width,
    table_slot_stride,
    table_step_stride,
    out_row_stride,
    row_slots_stride,
    local_cols_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    PACKED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(verify_ptr + row) == 0:
        return
    slot = tl.load(row_slots_ptr + row * row_slots_stride).to(tl.int64)
    if PACKED:
        col_idx = tl.load(local_cols_ptr + row * local_cols_stride).to(tl.int64)
        col_idx = tl.minimum(tl.maximum(col_idx, 0), width - 1)
    else:
        col_idx = row % width
    split = tl.program_id(1).to(tl.int64)
    start0 = split * CHUNK_V
    offs = tl.arange(0, BLOCK_V)
    src_base = table_ptr + slot * table_slot_stride + col_idx * table_step_stride
    dst_base = out_ptr + row * out_row_stride
    for off in range(0, CHUNK_V, BLOCK_V):
        cols = start0 + off + offs
        mask = cols < vocab_size
        vals = tl.load(src_base + cols, mask=mask, other=0.0)
        tl.store(dst_base + cols, vals, mask=mask)


@register_kernel(
    "sampling",
    "deepinfer_gather_draft_probs",
    name="triton_deepinfer_gather_draft_probs",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("table", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_gather_draft_probs(
    table: torch.Tensor,
    row_slots: torch.Tensor,
    verify: torch.Tensor,
    *,
    local_cols: torch.Tensor | None,
    width: int,
) -> torch.Tensor:
    """Gather contiguous FP32 draft probability rows for active verify rows only."""
    rows = row_slots.numel()
    vocab_size = table.shape[2]
    out = torch.empty((rows, vocab_size), dtype=torch.float32, device=table.device)
    if rows == 0 or vocab_size == 0:
        return out
    packed = local_cols is not None
    is_npu = table.device.type == "npu"
    chunk_v = _NPU_CHUNK_V if is_npu else _BLOCK_V
    block_v = _NPU_SIMPLE_BLOCK_V if is_npu else _BLOCK_V
    grid = (rows, triton.cdiv(vocab_size, chunk_v))
    _deepinfer_gather_draft_probs_kernel[grid](
        table,
        row_slots,
        verify,
        local_cols if packed else row_slots,
        out,
        vocab_size,
        width,
        table.stride(0),
        table.stride(1),
        out.stride(0),
        row_slots.stride(0),
        local_cols.stride(0) if packed else 0,
        CHUNK_V=chunk_v,
        BLOCK_V=block_v,
        PACKED=packed,
        num_warps=8,
    )
    return out


@triton.jit(
    do_not_specialize=["bs", "width", "num_phys_rows"],
    do_not_specialize_on_alignment=[
        "ids_ptr",
        "accepted_ptr",
        "verify_ptr",
        "query_start_loc_ptr",
        "tokens_ptr",
        "lengths_ptr",
    ],
)
def _deepinfer_finalize_verify_kernel(
    ids_ptr,
    accepted_ptr,
    verify_ptr,
    query_start_loc_ptr,
    tokens_ptr,
    lengths_ptr,
    bs,
    width,
    num_phys_rows,
    BLOCK_B: tl.constexpr,
    HAS_ACCEPTED: tl.constexpr,
    PACKED: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B)
    rmask = req < bs
    if PACKED:
        start = tl.load(query_start_loc_ptr + req, mask=rmask, other=0).to(tl.int64)
        end = tl.load(query_start_loc_ptr + req + 1, mask=rmask, other=0).to(tl.int64)
        req_w = end - start
    else:
        start = req * width
        req_w = tl.full((BLOCK_B,), width, dtype=tl.int64)

    first_fail = tl.full((BLOCK_B,), width, dtype=tl.int32)
    zero64 = tl.full((), 0, dtype=tl.int64)
    for c in range(width):
        c64 = zero64 + c
        src = start + c64
        if PACKED:
            src = tl.minimum(src, num_phys_rows - 1)
        tok = tl.load(ids_ptr + src, mask=rmask, other=0)
        tl.store(tokens_ptr + req * width + c64, tok, mask=rmask)
        if HAS_ACCEPTED:
            ok = (tl.load(accepted_ptr + src, mask=rmask, other=0) != 0) & (
                tl.load(verify_ptr + src, mask=rmask, other=0) != 0
            )
            first_fail = tl.minimum(first_fail, tl.where(ok, width, c))

    if HAS_ACCEPTED:
        length = first_fail + 1
    else:
        length = tl.full((BLOCK_B,), 1, dtype=tl.int32)
    if PACKED:
        length = tl.where(req_w == 0, 0, length)
    tl.store(lengths_ptr + req, length, mask=rmask)


@register_kernel(
    "sampling",
    "deepinfer_finalize_verify",
    name="triton_deepinfer_finalize_verify",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("ids", "dense", {torch.int32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_finalize_verify(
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
    """Write predict tokens and accepted lengths before TP broadcast."""
    if bs == 0:
        return
    has_accepted = accepted is not None
    packed = query_start_loc is not None
    block_b = 64
    _deepinfer_finalize_verify_kernel[(triton.cdiv(bs, block_b),)](
        ids,
        accepted if has_accepted else ids,
        verify if has_accepted else ids,
        query_start_loc if packed else ids,
        tokens_out,
        lengths_out,
        bs,
        width,
        ids.numel(),
        BLOCK_B=block_b,
        HAS_ACCEPTED=has_accepted,
        PACKED=packed,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "total",
        "width",
        "vocab_size",
        "counts_row_stride",
        "slots_stride",
        "batch_row_offset",
    ],
    do_not_specialize_on_alignment=[
        "slots_ptr",
        "tokens_ptr",
        "lengths_ptr",
        "accept_index_ptr",
        "sample_count_weights_ptr",
        "counts_ptr",
    ],
)
def _deepinfer_commit_counts_kernel(
    slots_ptr,
    tokens_ptr,
    lengths_ptr,
    accept_index_ptr,
    sample_count_weights_ptr,
    counts_ptr,
    total,
    width,
    vocab_size,
    counts_row_stride,
    slots_stride,
    batch_row_offset,
    BLOCK_N: tl.constexpr,
    MASK_TOKENS: tl.constexpr,
    WRITE_ACCEPT_INDEX: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < total
    req = idx // width
    col = idx % width
    len_r = tl.load(lengths_ptr + req, mask=mask, other=0).to(tl.int64)
    emitted = mask & (col < len_r)

    tok = tl.load(tokens_ptr + idx, mask=mask, other=0).to(tl.int64)
    if MASK_TOKENS:
        tl.store(tokens_ptr + idx, 0, mask=mask & ~emitted)
    if WRITE_ACCEPT_INDEX:
        tl.store(
            accept_index_ptr + idx,
            tl.where(emitted, idx.to(tl.int32), -1),
            mask=mask,
        )

    slot = tl.load(slots_ptr + req * slots_stride, mask=mask, other=0).to(tl.int64)
    weight = tl.load(
        sample_count_weights_ptr + batch_row_offset + req, mask=mask, other=0
    ).to(tl.int32)
    do_add = emitted & (slot != 0) & (weight != 0) & (tok >= 0) & (tok < vocab_size)
    tl.atomic_add(
        counts_ptr + slot * counts_row_stride + tok,
        weight,
        sem="relaxed",
        mask=do_add,
    )


@register_kernel(
    "sampling",
    "deepinfer_commit_counts",
    name="triton_deepinfer_commit_counts",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("counts", "dense", {torch.int32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_commit_counts(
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
    """Mask unemitted packed tokens, populate accept_index, and update counts."""
    bs = slots.numel()
    total = bs * width
    if total == 0:
        return
    write_accept_index = accept_index_out is not None
    block_n = 128
    _deepinfer_commit_counts_kernel[(triton.cdiv(total, block_n),)](
        slots,
        tokens,
        lengths,
        accept_index_out if write_accept_index else tokens,
        sample_count_weights,
        counts,
        total,
        width,
        counts.shape[1],
        counts.stride(0),
        slots.stride(0),
        batch_row_offset,
        BLOCK_N=block_n,
        MASK_TOKENS=mask_unemitted_tokens,
        WRITE_ACCEPT_INDEX=write_accept_index,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=["rows", "slots_stride", "seed_offset"],
    do_not_specialize_on_alignment=["slots_ptr"],
)
def _deepinfer_gather_pool_params_kernel(
    slots_ptr,
    temp_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    seed_pool_ptr,
    min_p_gap_pool_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    seeds_ptr,
    max_gaps_ptr,
    rows,
    slots_stride,
    seed_offset,
    BLOCK_R: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < rows
    slot = tl.load(slots_ptr + r * slots_stride, mask=rmask, other=0).to(tl.int64)
    tl.store(
        temps_ptr + r,
        tl.load(temp_pool_ptr + slot, mask=rmask, other=1.0),
        mask=rmask,
    )
    tl.store(
        top_ks_ptr + r,
        tl.load(top_k_pool_ptr + slot, mask=rmask, other=1),
        mask=rmask,
    )
    tl.store(
        top_ps_ptr + r,
        tl.load(top_p_pool_ptr + slot, mask=rmask, other=1.0),
        mask=rmask,
    )
    tl.store(
        seeds_ptr + r,
        tl.load(seed_pool_ptr + slot, mask=rmask, other=0).to(tl.int64) + seed_offset,
        mask=rmask,
    )
    tl.store(
        max_gaps_ptr + r,
        tl.load(min_p_gap_pool_ptr + slot, mask=rmask, other=float("inf")),
        mask=rmask,
    )


@register_kernel(
    "sampling",
    "deepinfer_gather_pool_params",
    name="triton_deepinfer_gather_pool_params",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("temp_pool", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_gather_pool_params(
    temp_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    min_p_gap_pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    seed_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather per-row sampling parameters from request pools in one launch."""
    rows = slots.numel()
    device = temp_pool.device
    temps = torch.empty((rows,), dtype=torch.float32, device=device)
    top_ks = torch.empty((rows,), dtype=torch.int32, device=device)
    top_ps = torch.empty((rows,), dtype=torch.float32, device=device)
    seeds = torch.empty((rows,), dtype=torch.int64, device=device)
    max_gaps = torch.empty((rows,), dtype=torch.float32, device=device)
    if rows == 0:
        return temps, top_ks, top_ps, seeds, max_gaps
    block_r = 128
    _deepinfer_gather_pool_params_kernel[(triton.cdiv(rows, block_r),)](
        slots,
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        temps,
        top_ks,
        top_ps,
        seeds,
        max_gaps,
        rows,
        slots.stride(0),
        seed_offset,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return temps, top_ks, top_ps, seeds, max_gaps


@triton.jit(
    do_not_specialize=["rows", "pos_delta", "base_pos_stride"],
    do_not_specialize_on_alignment=["row_flags_ptr", "base_pos_ptr", "step_pos_ptr"],
)
def _deepinfer_init_draft_step_kernel(
    row_flags_ptr,
    base_pos_ptr,
    step_pos_ptr,
    rows,
    pos_delta,
    base_pos_stride,
    BLOCK_R: tl.constexpr,
    UPDATE_POS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < rows
    tl.store(row_flags_ptr + r, 0, mask=rmask)
    if UPDATE_POS:
        p = tl.load(base_pos_ptr + r * base_pos_stride, mask=rmask, other=0).to(
            tl.int64
        )
        tl.store(step_pos_ptr + r, p + pos_delta, mask=rmask)


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "num_splits",
        "logits_row_stride",
        "bias_row_stride",
        "out_row_stride",
    ],
    do_not_specialize_on_alignment=[
        "logits_ptr",
        "bias_ptr",
        "out_ptr",
        "split_flags_ptr",
    ],
)
def _deepinfer_prepare_draft_logits_kernel(
    logits_ptr,
    bias_ptr,
    out_ptr,
    split_flags_ptr,
    vocab_size,
    num_splits,
    logits_row_stride,
    bias_row_stride,
    out_row_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    start0 = split * CHUNK_V
    offs = tl.arange(0, BLOCK_V)
    logits_base = logits_ptr + row * logits_row_stride
    bias_base = bias_ptr + row * bias_row_stride
    out_base = out_ptr + row * out_row_stride

    # Pure-FP32 NaN/+inf/finite detection without global atomics or masked
    # bool reductions (which scalarize on Ascend vector cores):
    # - Out-of-bounds lanes load -inf (+ 0.0 bias), contributing neither bad_hi
    #   nor finite.
    # - Replacing NaN with +inf makes max == +inf iff any lane is NaN or +inf,
    #   and min(|val|) < +inf iff any lane is finite.
    chunk_max = tl.full((), float("-inf"), dtype=tl.float32)
    chunk_min_abs = tl.full((), float("inf"), dtype=tl.float32)
    for off in range(0, CHUNK_V, BLOCK_V):
        cols = start0 + off + offs
        mask = cols < vocab_size
        val = tl.load(logits_base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_BIAS:
            val = val + tl.load(bias_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_base + cols, val, mask=mask)
        val_no_nan = tl.where(val == val, val, float("inf"))
        chunk_max = tl.maximum(chunk_max, tl.max(val_no_nan, axis=0))
        chunk_min_abs = tl.minimum(chunk_min_abs, tl.min(tl.abs(val_no_nan), axis=0))

    has_bad_hi = (chunk_max == float("inf")).to(tl.int32)
    has_fin = (chunk_min_abs < float("inf")).to(tl.int32)
    tl.store(
        split_flags_ptr + row * num_splits + split,
        has_bad_hi | (has_fin << 1),
    )


@triton.jit(
    do_not_specialize=["vocab_size", "num_splits", "out_row_stride"],
    do_not_specialize_on_alignment=["out_ptr", "split_flags_ptr", "row_flags_ptr"],
)
def _deepinfer_mask_invalid_draft_rows_kernel(
    out_ptr,
    split_flags_ptr,
    row_flags_ptr,
    vocab_size,
    num_splits,
    out_row_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    flag = tl.full((), 0, dtype=tl.int32)
    split_base = split_flags_ptr + row * num_splits
    for s in range(num_splits):
        flag = flag | tl.load(split_base + s)
    if split == 0:
        tl.store(row_flags_ptr + row, flag)
    if (flag & 1) == 0:
        return
    start0 = split * CHUNK_V
    offs = tl.arange(0, BLOCK_V)
    out_base = out_ptr + row * out_row_stride
    for off in range(0, CHUNK_V, BLOCK_V):
        cols = start0 + off + offs
        mask = cols < vocab_size
        tl.store(out_base + cols, float("-inf"), mask=mask)


@register_kernel(
    "sampling",
    "deepinfer_prepare_draft_logits",
    name="triton_deepinfer_prepare_draft_logits",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_prepare_draft_logits(
    logits: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    out_logits: torch.Tensor | None,
    row_flags: torch.Tensor | None,
    base_positions: torch.Tensor | None,
    step_positions: torch.Tensor | None,
    pos_delta: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast/add optional Markov bias into contiguous FP32 logits and mask NaN/+inf rows."""
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    if bias is not None and bias.stride(-1) != 1:
        bias = bias.contiguous()
    rows, vocab_size = logits.shape
    if out_logits is None:
        out_logits = torch.empty(
            (rows, vocab_size), dtype=torch.float32, device=logits.device
        )
    if row_flags is None:
        row_flags = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    if rows == 0 or vocab_size == 0:
        if rows > 0:
            row_flags.zero_()
        return out_logits, row_flags

    update_pos = base_positions is not None and step_positions is not None
    if update_pos:
        block_r = 128
        _deepinfer_init_draft_step_kernel[(triton.cdiv(rows, block_r),)](
            row_flags,
            base_positions,
            step_positions,
            rows,
            pos_delta,
            base_positions.stride(0),
            BLOCK_R=block_r,
            UPDATE_POS=True,
            num_warps=4,
        )
    has_bias = bias is not None
    is_npu = logits.device.type == "npu"
    chunk_v = _NPU_CHUNK_V if is_npu else _GPU_DRAFT_CHUNK_V
    block_v = _NPU_SIMPLE_BLOCK_V if is_npu else _BLOCK_V
    num_splits = triton.cdiv(vocab_size, chunk_v)
    split_flags = torch.empty(
        (rows, num_splits), dtype=torch.int32, device=logits.device
    )
    grid = (rows, num_splits)
    _deepinfer_prepare_draft_logits_kernel[grid](
        logits,
        bias if has_bias else logits,
        out_logits,
        split_flags,
        vocab_size,
        num_splits,
        logits.stride(0),
        bias.stride(0) if has_bias else 0,
        out_logits.stride(0),
        CHUNK_V=chunk_v,
        BLOCK_V=block_v,
        HAS_BIAS=has_bias,
        num_warps=8,
    )
    _deepinfer_mask_invalid_draft_rows_kernel[grid](
        out_logits,
        split_flags,
        row_flags,
        vocab_size,
        num_splits,
        out_logits.stride(0),
        CHUNK_V=chunk_v,
        BLOCK_V=block_v,
        num_warps=8,
    )
    return out_logits, row_flags


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "bs",
        "step_offset",
        "sink_slot",
        "probs_row_stride",
        "table_slot_stride",
        "table_step_stride",
        "write_slots_stride",
        "out_ids_row_stride",
        "out_ids_col_stride",
    ],
    do_not_specialize_on_alignment=[
        "probs_ptr",
        "row_flags_ptr",
        "write_slots_ptr",
        "table_ptr",
        "ids_ptr",
        "out_ids_ptr",
    ],
)
def _deepinfer_publish_draft_probs_kernel(
    probs_ptr,
    row_flags_ptr,
    write_slots_ptr,
    table_ptr,
    ids_ptr,
    out_ids_ptr,
    vocab_size,
    bs,
    step_offset,
    sink_slot,
    probs_row_stride,
    table_slot_stride,
    table_step_stride,
    write_slots_stride,
    out_ids_row_stride,
    out_ids_col_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    WRITE_IDS: tl.constexpr,
    MULTI_STEP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    if MULTI_STEP:
        step_idx = row // bs
        req = row % bs
        step_col = step_offset + step_idx
    else:
        step_idx = tl.full((), 0, dtype=tl.int64)
        req = row
        step_col = step_offset

    if WRITE_IDS and split == 0:
        tok = tl.load(ids_ptr + row)
        tl.store(
            out_ids_ptr + req * out_ids_row_stride + step_idx * out_ids_col_stride,
            tok,
        )

    dst_slot = tl.load(write_slots_ptr + req * write_slots_stride).to(tl.int64)
    if dst_slot == sink_slot:
        return

    flag = tl.load(row_flags_ptr + row)
    is_invalid = ((flag & 1) != 0) | ((flag & 2) == 0)

    start0 = split * CHUNK_V
    offs = tl.arange(0, BLOCK_V)
    probs_base = probs_ptr + row * probs_row_stride
    table_base = table_ptr + dst_slot * table_slot_stride + step_col * table_step_stride
    if is_invalid:
        zeros = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            tl.store(table_base + cols, zeros, mask=mask)
    else:
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            vals = tl.minimum(
                tl.load(probs_base + cols, mask=mask, other=0.0),
                1.0,
            )
            tl.store(table_base + cols, vals, mask=mask)


@register_kernel(
    "sampling",
    "deepinfer_publish_draft_probs",
    name="triton_deepinfer_publish_draft_probs",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("probs", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_publish_draft_probs(
    probs: torch.Tensor,
    row_flags: torch.Tensor,
    write_slots: torch.Tensor,
    table: torch.Tensor,
    *,
    step_offset: int,
    ids: torch.Tensor | None,
    out_ids: torch.Tensor | None,
) -> None:
    """Clamp/zero invalid draft probabilities and scatter live rows into draft_probs."""
    rows, vocab_size = probs.shape
    bs = write_slots.numel()
    if rows == 0 or vocab_size == 0 or bs == 0:
        return
    multi_step = rows != bs
    write_ids = ids is not None and out_ids is not None
    sink_slot = table.shape[0] - 1
    out_ids_row_stride = out_ids.stride(0) if write_ids else 0
    out_ids_col_stride = out_ids.stride(1) if (write_ids and out_ids.ndim == 2) else 0
    is_npu = probs.device.type == "npu"
    chunk_v = _NPU_CHUNK_V if is_npu else _BLOCK_V
    block_v = _NPU_SIMPLE_BLOCK_V if is_npu else _BLOCK_V
    grid = (rows, triton.cdiv(vocab_size, chunk_v))
    _deepinfer_publish_draft_probs_kernel[grid](
        probs,
        row_flags,
        write_slots,
        table,
        ids if write_ids else row_flags,
        out_ids if write_ids else row_flags,
        vocab_size,
        bs,
        step_offset,
        sink_slot,
        probs.stride(0),
        table.stride(0),
        table.stride(1),
        write_slots.stride(0),
        out_ids_row_stride,
        out_ids_col_stride,
        CHUNK_V=chunk_v,
        BLOCK_V=block_v,
        WRITE_IDS=write_ids,
        MULTI_STEP=multi_step,
        num_warps=8,
    )


@triton.jit(
    do_not_specialize=["vocab_size", "probs_row_stride"],
    do_not_specialize_on_alignment=["probs_ptr", "row_flags_ptr"],
)
def _deepinfer_sanitize_draft_probs_inplace_kernel(
    probs_ptr,
    row_flags_ptr,
    vocab_size,
    probs_row_stride,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    flag = tl.load(row_flags_ptr + row)
    is_invalid = ((flag & 1) != 0) | ((flag & 2) == 0)
    split = tl.program_id(1).to(tl.int64)
    start0 = split * CHUNK_V
    offs = tl.arange(0, BLOCK_V)
    probs_base = probs_ptr + row * probs_row_stride
    if is_invalid:
        zeros = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            tl.store(probs_base + cols, zeros, mask=mask)
    else:
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            mask = cols < vocab_size
            vals = tl.minimum(
                tl.load(probs_base + cols, mask=mask, other=0.0),
                1.0,
            )
            tl.store(probs_base + cols, vals, mask=mask)


@register_kernel(
    "sampling",
    "deepinfer_sanitize_draft_probs_inplace",
    name="triton_deepinfer_sanitize_draft_probs_inplace",
    solution="triton",
    capability=_DEVICE_CAPABILITY,
    signatures=format_signatures("probs", "dense", {torch.float32}),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.PERFORMANT,
)
def triton_deepinfer_sanitize_draft_probs_inplace(
    probs: torch.Tensor, row_flags: torch.Tensor
) -> None:
    """Clamp draft probabilities to <= 1.0 and zero invalid rows in place."""
    rows, vocab_size = probs.shape
    if rows == 0 or vocab_size == 0:
        return
    is_npu = probs.device.type == "npu"
    chunk_v = _NPU_CHUNK_V if is_npu else _BLOCK_V
    block_v = _NPU_SIMPLE_BLOCK_V if is_npu else _BLOCK_V
    grid = (rows, triton.cdiv(vocab_size, chunk_v))
    _deepinfer_sanitize_draft_probs_inplace_kernel[grid](
        probs,
        row_flags,
        vocab_size,
        probs.stride(0),
        CHUNK_V=chunk_v,
        BLOCK_V=block_v,
        num_warps=8,
    )
