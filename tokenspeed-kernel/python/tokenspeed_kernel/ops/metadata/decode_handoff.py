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

"""Fused decode handoff validation and verify-mask preparation.

Checks recorded dense chain proposals against ``draft_probs`` and
``draft_sample_ids``, consumes the draw records, writes explicit anchor
overrides and bootstrap masks, and clears stale verify masks in one Triton
launch instead of dozens of per-step elementwise ops.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["prepare_decode_handoff"]

_BLOCK = 64


@triton.jit(
    do_not_specialize=[
        "draft_probs_ptr",
        "count",
        "num_extends",
        "buf_len",
        "num_steps",
        "vocab_size",
        "vocab_start",
        "columns",
        "dp_s0",
        "dp_s1",
        "fim_s0",
        "dsi_s0",
        "has_ids",
        "context_only_prefill",
        "sharded",
        "clear_masks",
    ],
    do_not_specialize_on_alignment=[
        "slots_ptr",
        "ready_ptr",
        "stopped_ptr",
        "window_ptr",
        "draft_sample_ids_ptr",
        "ids_ptr",
        "force_single_ptr",
        "invalid_drafts_ptr",
        "invalid_out_ptr",
    ],
)
def _prepare_decode_handoff_kernel(
    slots_ptr,
    ready_ptr,
    stopped_ptr,
    window_ptr,
    draft_sample_ids_ptr,
    draft_probs_ptr,
    ids_ptr,
    force_single_ptr,
    invalid_drafts_ptr,
    invalid_out_ptr,
    count,
    num_extends,
    buf_len,
    num_steps,
    vocab_size,
    vocab_start,
    columns,
    dp_s0,
    dp_s1,
    fim_s0,
    dsi_s0,
    has_ids,
    context_only_prefill,
    sharded,
    clear_masks,
    block_size: tl.constexpr,
):
    offs = tl.program_id(0) * block_size + tl.arange(0, block_size)
    zero64 = tl.zeros((), dtype=tl.int64)
    dp_s0_64 = zero64 + dp_s0
    dp_s1_64 = zero64 + dp_s1
    fim_s0_64 = zero64 + fim_s0
    dsi_s0_64 = zero64 + dsi_s0
    vocab_start_64 = zero64 + vocab_start
    columns_64 = zero64 + columns

    # Clear stale verify masks across [0, buf_len). For force_single_ptr, skip
    # the slice [num_extends, num_extends + count) when context_only_prefill
    # writes it below so no two lanes write the same address.
    if clear_masks != 0:
        in_buf = offs < buf_len
        tl.store(
            invalid_drafts_ptr + offs,
            tl.zeros((block_size,), dtype=tl.int1),
            mask=in_buf,
        )
        clear_fs = in_buf & (
            (context_only_prefill == 0)
            | (offs < num_extends)
            | (offs >= num_extends + count)
        )
        tl.store(
            force_single_ptr + offs,
            tl.zeros((block_size,), dtype=tl.int1),
            mask=clear_fs,
        )

    in_count = offs < count
    slot = tl.load(slots_ptr + offs, mask=in_count, other=0).to(tl.int64)
    ready = tl.load(ready_ptr + slot, mask=in_count, other=False).to(tl.int1)
    stopped = tl.load(stopped_ptr + slot, mask=in_count, other=False).to(tl.int1)
    anchor_orig = tl.load(window_ptr + slot * fim_s0_64, mask=in_count, other=0)

    all_valid = tl.full((block_size,), True, dtype=tl.int1)
    all_fresh = tl.full((block_size,), True, dtype=tl.int1)
    max_col_64 = tl.maximum(columns_64 - 1, zero64)

    for s in range(0, num_steps):
        s_64 = zero64 + s
        cand = tl.load(
            window_ptr + slot * fim_s0_64 + (1 + s_64),
            mask=in_count,
            other=0,
        )
        ds = tl.load(
            draft_sample_ids_ptr + slot * dsi_s0_64 + s_64,
            mask=in_count,
            other=-2,
        )
        all_fresh = all_fresh & (ds == -1)

        loc = cand.to(tl.int64) - vocab_start_64
        clamped_loc = tl.minimum(tl.maximum(loc, zero64), max_col_64)
        dp_off = slot * dp_s0_64 + s_64 * dp_s1_64 + clamped_loc
        mass = tl.load(
            draft_probs_ptr + dp_off, mask=in_count & (columns_64 > zero64), other=0.0
        )
        step_ok = (mass > 0.0) & (mass <= 1.0)
        if sharded != 0:
            step_ok = step_ok | (loc < zero64) | (loc >= columns_64)
        step_ok = step_ok & (cand >= 0) & (cand < vocab_size) & (cand == ds)
        all_valid = all_valid & step_ok

        tl.store(
            draft_sample_ids_ptr + slot * dsi_s0_64 + s_64,
            tl.full((block_size,), -2, dtype=tl.int32),
            mask=in_count,
        )

    invalid = (~ready) | (~all_valid)
    explicit_id = tl.load(
        ids_ptr + offs,
        mask=in_count & (has_ids != 0),
        other=-1,
    )
    if has_ids != 0:
        invalid = invalid | ((explicit_id != -1) & (explicit_id != anchor_orig))

    force_single = (~ready) & all_fresh
    if context_only_prefill != 0:
        invalid = invalid & (~force_single)
        tl.store(force_single_ptr + num_extends + offs, force_single, mask=in_count)

    invalid = invalid & (~stopped)
    tl.store(invalid_out_ptr + offs, invalid, mask=in_count)

    if has_ids != 0:
        if context_only_prefill != 0:
            anchor = tl.where(explicit_id != -1, explicit_id, anchor_orig)
            for s in range(0, num_steps):
                s_64 = zero64 + s
                tl.store(
                    window_ptr + slot * fim_s0_64 + (1 + s_64),
                    anchor,
                    mask=in_count & force_single,
                )
        else:
            anchor = explicit_id
        tl.store(window_ptr + slot * fim_s0_64, anchor, mask=in_count)
        tl.store(
            ready_ptr + slot,
            tl.zeros((block_size,), dtype=tl.int1),
            mask=in_count,
        )


def prepare_decode_handoff(
    *,
    slots: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    stopped: torch.Tensor,
    future_input_map: torch.Tensor,
    draft_sample_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    vocab_size: int,
    vocab_start: int,
    ids: torch.Tensor | None,
    context_only_prefill: bool,
    force_single_buf: torch.Tensor,
    invalid_drafts_buf: torch.Tensor,
    num_extends: int,
    clear_masks: bool,
) -> torch.Tensor:
    """Validate dense chain proposals and update handoff state in one launch.

    Args:
        slots: Contiguous ``[count]`` int64 request-pool indices for decode rows.
        spec_candidates_ready: Contiguous ``[pool_size]`` bool ready flags.
        stopped: Contiguous ``[pool_size]`` bool stopped flags.
        future_input_map: ``[pool_size, 1 + num_steps]`` int32 anchor and
            candidate token IDs with contiguous columns; updated in place when
            ``ids`` is given.
        draft_sample_ids: ``[pool_size, num_steps]`` int32 recorded sample IDs
            with contiguous columns; consumed in place (filled with ``-2``).
        draft_probs: ``[pool_size, 1 + num_steps, columns]`` float32 proposal
            probabilities with contiguous vocabulary columns.
        vocab_size: Output vocabulary size used to bound candidate IDs.
        vocab_start: Starting vocabulary index of this rank's ``draft_probs``
            shard.
        ids: Optional contiguous ``[count]`` int32 explicit anchor overrides
            (``-1`` keeps the existing anchor when ``context_only_prefill`` is
            set).
        context_only_prefill: Whether untouched slots (all
            ``draft_sample_ids == -1``) bootstrap as forced single-token
            verification instead of failing.
        force_single_buf: Contiguous ``[max_bs]`` bool verify-mask buffer.
        invalid_drafts_buf: Contiguous ``[max_bs]`` bool invalid-mask buffer.
        num_extends: Leading extend rows before the decode slice in the verify
            mask buffers.
        clear_masks: Whether to zero ``invalid_drafts_buf`` and any untouched
            entries of ``force_single_buf`` in the same launch.

    Returns:
        Contiguous ``[count]`` bool tensor marking invalid decode rows.
    """
    if not slots.is_cuda:
        raise ValueError("prepare_decode_handoff requires CUDA tensors")
    if slots.ndim != 1 or slots.dtype != torch.int64 or not slots.is_contiguous():
        raise ValueError("slots must be a contiguous 1D int64 tensor")
    if (
        spec_candidates_ready.ndim != 1
        or spec_candidates_ready.dtype != torch.bool
        or not spec_candidates_ready.is_contiguous()
        or stopped.ndim != 1
        or stopped.dtype != torch.bool
        or not stopped.is_contiguous()
    ):
        raise ValueError("spec_candidates_ready and stopped must be contiguous 1D bool")
    if (
        future_input_map.ndim != 2
        or future_input_map.dtype != torch.int32
        or future_input_map.stride(1) != 1
        or future_input_map.shape[1] < 2
    ):
        raise ValueError(
            "future_input_map must be 2D int32 [pool, 1 + num_steps] with contiguous columns"
        )
    num_steps = future_input_map.shape[1] - 1
    if (
        draft_sample_ids.ndim != 2
        or draft_sample_ids.dtype != torch.int32
        or draft_sample_ids.stride(1) != 1
        or draft_sample_ids.shape[1] != num_steps
    ):
        raise ValueError(
            "draft_sample_ids must be 2D int32 [pool, num_steps] with contiguous columns"
        )
    if (
        draft_probs.ndim != 3
        or draft_probs.dtype != torch.float32
        or draft_probs.stride(2) != 1
        or draft_probs.shape[1] < num_steps
        or draft_probs.shape[2] < 1
    ):
        raise ValueError(
            "draft_probs must be 3D float32 [pool, >=num_steps, >=1] with contiguous columns"
        )
    count = slots.shape[0]
    if ids is not None and (
        ids.shape != (count,) or ids.dtype != torch.int32 or not ids.is_contiguous()
    ):
        raise ValueError("ids must be contiguous 1D int32 matching slots")
    if (
        force_single_buf.ndim != 1
        or force_single_buf.dtype != torch.bool
        or not force_single_buf.is_contiguous()
        or invalid_drafts_buf.shape != force_single_buf.shape
        or invalid_drafts_buf.dtype != torch.bool
        or not invalid_drafts_buf.is_contiguous()
    ):
        raise ValueError(
            "force_single_buf and invalid_drafts_buf must be matching contiguous 1D bool"
        )
    buf_len = force_single_buf.shape[0]
    if num_extends < 0 or num_extends + count > buf_len:
        raise ValueError(
            f"decode slice [{num_extends}, {num_extends + count}) exceeds buffer length {buf_len}"
        )

    invalid_out = torch.empty((count,), dtype=torch.bool, device=slots.device)
    work = max(buf_len, count) if clear_masks else count
    if work == 0:
        return invalid_out
    columns = draft_probs.shape[2]
    _prepare_decode_handoff_kernel[(triton.cdiv(work, _BLOCK),)](
        slots,
        spec_candidates_ready,
        stopped,
        future_input_map,
        draft_sample_ids,
        draft_probs,
        ids if ids is not None else future_input_map,
        force_single_buf,
        invalid_drafts_buf,
        invalid_out,
        count,
        num_extends,
        buf_len,
        num_steps,
        vocab_size,
        vocab_start,
        columns,
        draft_probs.stride(0),
        draft_probs.stride(1),
        future_input_map.stride(0),
        draft_sample_ids.stride(0),
        1 if ids is not None else 0,
        1 if context_only_prefill else 0,
        1 if columns != vocab_size else 0,
        1 if clear_masks else 0,
        block_size=_BLOCK,
        num_warps=2,
    )
    return invalid_out
