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

"""Fused Triton kernels for decode PD-admission handoff and slot binding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = [
    "DecodeHandoffIsolation",
    "bind_sampling_scalar_slots",
    "clear_verify_masks",
    "prepare_decode_handoff_chain",
    "prepare_decode_handoff_nonchain",
    "write_remote_spec_candidates",
]

_PROPOSAL_DENSE = 0
_PROPOSAL_POINT = 1
_PROPOSAL_SPARSE_Q = 2
_HANDOFF_BLOCK = 128
_CLEAR_BLOCK = 256
_CANDIDATE_BLOCK = 64
_SAMPLING_BLOCK = 64


class DecodeHandoffIsolation(NamedTuple):
    """Persistent buffers populated inline by decode handoff when TP=1.

    Attributes:
        invalid_drafts: ``[max_bs]`` contiguous bool invalid-draft mask buffer.
        force_single: ``[max_bs]`` contiguous bool single-token verify mask.
        synthetic_lengths: Optional ``[max_bs]`` int32 synthetic acceptance
            lengths clamped to ``1`` on forced single-token rows.
    """

    invalid_drafts: torch.Tensor
    force_single: torch.Tensor
    synthetic_lengths: torch.Tensor | None


class _ChainProposalLaunchArgs(NamedTuple):
    """Resolved proposal-table arguments for the chain handoff kernel."""

    proposal_mode: int
    probs_tensor: torch.Tensor
    prob_cols: int
    prob_s0: int
    prob_s1: int
    prob_s2: int
    is_sharded: bool
    q_pos_tensor: torch.Tensor
    q_ids_tensor: torch.Tensor
    q_pos_s0: int
    q_ids_s0: int
    q_ids_s1: int
    q_num_cand: int


@triton.jit(
    do_not_specialize=["n"],
    do_not_specialize_on_alignment=["force_single_ptr", "invalid_drafts_ptr"],
)
def _clear_verify_masks_kernel(
    force_single_ptr,
    invalid_drafts_ptr,
    n,
    block_size: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
    mask = idx < n
    tl.store(force_single_ptr + idx, False, mask=mask)
    tl.store(invalid_drafts_ptr + idx, False, mask=mask)


def clear_verify_masks(
    force_single: torch.Tensor, invalid_drafts: torch.Tensor
) -> None:
    """Zero both per-request verify mask buffers in a single kernel launch.

    Args:
        force_single: ``[max_bs]`` contiguous bool buffer.
        invalid_drafts: ``[max_bs]`` contiguous bool buffer on the same device.
    """
    if (
        force_single.ndim != 1
        or invalid_drafts.ndim != 1
        or force_single.shape != invalid_drafts.shape
        or force_single.dtype != torch.bool
        or invalid_drafts.dtype != torch.bool
        or not force_single.is_contiguous()
        or not invalid_drafts.is_contiguous()
    ):
        raise ValueError("verify mask buffers must be equal-shape contiguous 1D bools")
    if force_single.device != invalid_drafts.device:
        raise ValueError("verify mask buffers must reside on the same device")
    n = force_single.numel()
    if n == 0:
        return
    if not force_single.is_cuda:
        force_single.zero_()
        invalid_drafts.zero_()
        return
    _clear_verify_masks_kernel[(triton.cdiv(n, _CLEAR_BLOCK),)](
        force_single,
        invalid_drafts,
        n,
        block_size=_CLEAR_BLOCK,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "slot",
        "width",
        "window_s0",
        "sample_s0",
        "write_samples",
    ],
    do_not_specialize_on_alignment=[
        "ids_ptr",
        "window_ptr",
        "ready_ptr",
        "draft_sample_ids_ptr",
    ],
)
def _write_remote_spec_candidates_kernel(
    ids_ptr,
    window_ptr,
    ready_ptr,
    draft_sample_ids_ptr,
    slot,
    width,
    window_s0,
    sample_s0,
    write_samples,
    has_samples: tl.constexpr,
    block_size: tl.constexpr,
):
    slot64 = slot.to(tl.int64)
    w_base = window_ptr + slot64 * window_s0.to(tl.int64)
    for off in range(0, width, block_size):
        c = off + tl.arange(0, block_size)
        mask = c < width
        c64 = c.to(tl.int64)
        val = tl.load(ids_ptr + c64, mask=mask, other=0)
        tl.store(w_base + c64, val, mask=mask)
    if has_samples and write_samples != 0:
        num_samples = tl.maximum(width - 1, 0)
        s_base = draft_sample_ids_ptr + slot64 * sample_s0.to(tl.int64)
        for off in range(0, num_samples, block_size):
            c = off + tl.arange(0, block_size)
            mask = c < num_samples
            c64 = c.to(tl.int64)
            val = tl.load(ids_ptr + c64 + 1, mask=mask, other=0)
            tl.store(s_base + c64, val, mask=mask)
    tl.store(ready_ptr + slot64, True)


def write_remote_spec_candidates(
    slot: int,
    ids_device: torch.Tensor,
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    draft_sample_ids: torch.Tensor | None,
    *,
    write_samples: bool,
) -> None:
    """Write a remote landing's candidate window, sample record and ready flag.

    Args:
        slot: Destination request-pool slot index.
        ids_device: ``[width]`` contiguous int32 candidate token IDs on device.
        future_input_map: ``[pool, width]`` int32 table with unit column stride.
        spec_candidates_ready: ``[pool]`` contiguous bool readiness vector.
        draft_sample_ids: Optional ``[pool, width - 1]`` int32 draw record with
            unit column stride.
        write_samples: Whether to copy ``ids_device[1:]`` into
            ``draft_sample_ids[slot]``.
    """
    width = ids_device.numel()
    if (
        ids_device.ndim != 1
        or ids_device.dtype != torch.int32
        or not ids_device.is_contiguous()
    ):
        raise ValueError("ids_device must be a contiguous 1D int32 tensor")
    if (
        future_input_map.ndim != 2
        or future_input_map.dtype != torch.int32
        or future_input_map.stride(1) != 1
        or future_input_map.shape[1] < width
    ):
        raise ValueError("future_input_map must be 2D int32 with unit column stride")
    if (
        spec_candidates_ready.ndim != 1
        or spec_candidates_ready.dtype != torch.bool
        or not spec_candidates_ready.is_contiguous()
    ):
        raise ValueError("spec_candidates_ready must be a contiguous 1D bool tensor")
    if write_samples:
        if (
            draft_sample_ids is None
            or draft_sample_ids.ndim != 2
            or draft_sample_ids.dtype != torch.int32
            or draft_sample_ids.stride(1) != 1
            or draft_sample_ids.shape[1] < max(width - 1, 0)
        ):
            raise ValueError(
                "draft_sample_ids must be 2D int32 with unit column stride "
                "when write_samples=True"
            )
    if not ids_device.is_cuda:
        if write_samples:
            assert draft_sample_ids is not None
            draft_sample_ids[slot].copy_(ids_device[1:])
        future_input_map[slot, :width] = ids_device
        spec_candidates_ready[slot].fill_(True)
        return
    has_samples = draft_sample_ids is not None
    _write_remote_spec_candidates_kernel[(1,)](
        ids_device,
        future_input_map,
        spec_candidates_ready,
        future_input_map if draft_sample_ids is None else draft_sample_ids,
        slot,
        width,
        future_input_map.stride(0),
        0 if draft_sample_ids is None else draft_sample_ids.stride(0),
        int(write_samples),
        has_samples=has_samples,
        block_size=_CANDIDATE_BLOCK,
        num_warps=2,
    )


@triton.jit(
    do_not_specialize=["n"],
    do_not_specialize_on_alignment=[
        "packet_i64_ptr",
        "packet_i32_ptr",
        "packet_f32_ptr",
        "temperature_pool_ptr",
        "top_k_pool_ptr",
        "top_p_pool_ptr",
        "seed_pool_ptr",
    ],
)
def _bind_sampling_scalar_slots_kernel(
    packet_i64_ptr,
    packet_i32_ptr,
    packet_f32_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    seed_pool_ptr,
    n,
    block_size: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
    live = i < n
    n64 = n.to(tl.int64)
    slot = tl.load(packet_i64_ptr + i, mask=live, other=0)
    seed = tl.load(packet_i64_ptr + n64 + i, mask=live, other=0)
    top_k = tl.load(packet_i32_ptr + 4 * n64 + i, mask=live, other=0)
    temp = tl.load(packet_f32_ptr + 6 * n64 + i, mask=live, other=1.0)
    top_p = tl.load(packet_f32_ptr + 7 * n64 + i, mask=live, other=1.0)
    tl.store(temperature_pool_ptr + slot, temp, mask=live)
    tl.store(top_k_pool_ptr + slot, top_k, mask=live)
    tl.store(top_p_pool_ptr + slot, top_p, mask=live)
    tl.store(seed_pool_ptr + slot, seed, mask=live)


def bind_sampling_scalar_slots(
    slots: Sequence[int],
    temperatures: Sequence[float],
    top_ks: Sequence[int],
    top_ps: Sequence[float],
    seeds: Sequence[int],
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
) -> None:
    """Scatter sampling scalars for newly-assigned slots in one upload/launch.

    Args:
        slots: Distinct destination request-pool indices.
        temperatures: Float32 temperature per slot.
        top_ks: Signed int32 top-k per slot.
        top_ps: Float32 top-p per slot.
        seeds: Signed int64 RNG seed per slot.
        temperature_pool: ``[pool]`` contiguous float32 pool tensor.
        top_k_pool: ``[pool]`` contiguous int32 pool tensor.
        top_p_pool: ``[pool]`` contiguous float32 pool tensor.
        seed_pool: ``[pool]`` contiguous int64 pool tensor.
    """
    n = len(slots)
    if not (len(temperatures) == len(top_ks) == len(top_ps) == len(seeds) == n):
        raise ValueError("sampling scalar slot lists must have equal lengths")
    if n == 0:
        return
    if not temperature_pool.is_cuda:
        for slot, temp, top_k, top_p, seed in zip(
            slots, temperatures, top_ks, top_ps, seeds, strict=True
        ):
            temperature_pool[slot].fill_(float(temp))
            top_k_pool[slot].fill_(int(top_k))
            top_p_pool[slot].fill_(float(top_p))
            seed_pool[slot].fill_(int(seed))
        return
    if (
        temperature_pool.ndim != 1
        or top_k_pool.ndim != 1
        or top_p_pool.ndim != 1
        or seed_pool.ndim != 1
        or temperature_pool.dtype != torch.float32
        or top_k_pool.dtype != torch.int32
        or top_p_pool.dtype != torch.float32
        or seed_pool.dtype != torch.int64
        or not temperature_pool.is_contiguous()
        or not top_k_pool.is_contiguous()
        or not top_p_pool.is_contiguous()
        or not seed_pool.is_contiguous()
    ):
        raise ValueError("sampling scalar pools have unexpected dtype or layout")
    if (
        top_k_pool.device != temperature_pool.device
        or top_p_pool.device != temperature_pool.device
        or seed_pool.device != temperature_pool.device
    ):
        raise ValueError("sampling scalar pools must reside on the same device")
    # Pack into 4 * n contiguous int64 words (32 * n bytes, 8-byte aligned):
    #   i64[0:n]      -> slots
    #   i64[n:2n]     -> seeds
    #   i32[4n:5n]    -> top_ks   (first half of i64[2n:3n])
    #   f32[6n:7n]    -> temps    (first half of i64[3n:4n])
    #   f32[7n:8n]    -> top_ps   (second half of i64[3n:4n])
    host = torch.empty(4 * n, dtype=torch.int64, device="cpu", pin_memory=True)
    host_i64 = host.numpy()
    host_i64[0:n] = slots
    host_i64[n : 2 * n] = seeds
    host[2 * n : 3 * n].view(torch.int32).numpy()[0:n] = top_ks
    host_f32 = host[3 * n : 4 * n].view(torch.float32).numpy()
    host_f32[0:n] = temperatures
    host_f32[n : 2 * n] = top_ps
    data = host.to(temperature_pool.device, non_blocking=True)
    _bind_sampling_scalar_slots_kernel[(triton.cdiv(n, _SAMPLING_BLOCK),)](
        data,
        data.view(torch.int32),
        data.view(torch.float32),
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        n,
        block_size=_SAMPLING_BLOCK,
        num_warps=2,
    )


@triton.jit
def _write_bootstrap_tail(
    slot,
    eff_id,
    write_tail,
    width,
    window_ptr,
    window_s0_64,
    parents_ptr,
    parent_s0_64,
    q_slot_ptr,
    q_slot_s0_64,
    has_parents: tl.constexpr,
    has_draft_q_slot: tl.constexpr,
    block_size: tl.constexpr,
):
    """Fill dummy tail tokens and reset tree/q-slot metadata on bootstrap."""
    for s in range(width - 1):
        s64 = s.to(tl.int64)
        tl.store(
            window_ptr + slot * window_s0_64 + (s64 + 1),
            eff_id,
            mask=write_tail,
        )
    if has_parents:
        for c in range(width):
            c64 = c.to(tl.int64)
            val_c = tl.zeros([block_size], dtype=tl.int32) + (c - 1)
            tl.store(
                parents_ptr + slot * parent_s0_64 + c64,
                val_c,
                mask=write_tail,
            )
    if has_draft_q_slot:
        for c in range(width):
            c64 = c.to(tl.int64)
            tl.store(
                q_slot_ptr + slot * q_slot_s0_64 + c64,
                -1,
                mask=write_tail,
            )


@triton.jit
def _validate_chain_step(
    slot,
    s,
    cand,
    sample_id,
    process_row,
    vocab_size,
    vocab_start,
    prob_cols,
    probs_ptr,
    prob_s0,
    prob_s1,
    prob_s2,
    q_slot_ptr,
    q_slot_s0,
    q_pos_ptr,
    q_pos_s0,
    q_ids_ptr,
    q_ids_s0,
    q_ids_s1,
    q_num_cand,
    proposal_mode: tl.constexpr,
    is_sharded: tl.constexpr,
):
    """Validate one speculative chain candidate step against proposal state."""
    s64 = s.to(tl.int64)
    in_vocab = (cand >= 0) & (cand < vocab_size)
    matches_sample = cand == sample_id
    if proposal_mode == 1:
        return in_vocab & matches_sample
    if proposal_mode == 0:
        local = cand.to(tl.int64) - vocab_start.to(tl.int64)
        prob_cols_64 = prob_cols.to(tl.int64)
        clamped = tl.maximum(tl.minimum(local, prob_cols_64 - 1), 0)
        mass_off = (
            slot * prob_s0.to(tl.int64)
            + s64 * prob_s1.to(tl.int64)
            + clamped * prob_s2.to(tl.int64)
        )
        mass = tl.load(probs_ptr + mass_off, mask=process_row, other=0.0)
        mass_ok = (mass > 0.0) & (mass <= 1.0)
        if is_sharded:
            mass_ok = mass_ok | (local < 0) | (local >= prob_cols_64)
        return mass_ok & in_vocab & matches_sample
    q_slot_val = tl.load(
        q_slot_ptr + slot * q_slot_s0.to(tl.int64) + (s64 + 1),
        mask=process_row,
        other=-1,
    )
    lane = tl.load(
        q_pos_ptr + slot * q_pos_s0.to(tl.int64) + (s64 + 1),
        mask=process_row,
        other=0,
    ).to(tl.int64)
    safe = tl.maximum(tl.minimum(lane, q_num_cand.to(tl.int64) - 1), 0)
    mass_off = (
        slot * prob_s0.to(tl.int64)
        + s64 * prob_s1.to(tl.int64)
        + safe * prob_s2.to(tl.int64)
    )
    mass = tl.load(probs_ptr + mass_off, mask=process_row, other=0.0)
    qid_off = slot * q_ids_s0.to(tl.int64) + s64 * q_ids_s1.to(tl.int64) + safe
    qid = tl.load(q_ids_ptr + qid_off, mask=process_row, other=-1)
    return (
        (q_slot_val == s)
        & (safe == lane)
        & (qid == cand)
        & (mass > 0.0)
        & (mass <= 1.0)
        & in_vocab
        & matches_sample
    )


@triton.jit
def _store_chain_verify_masks(
    buf_idx,
    r,
    in_decode,
    in_clear_only,
    clear_dirty,
    mask_cap,
    row_invalid,
    force_single,
    invalid_out_ptr,
    force_single_ptr,
    invalid_drafts_ptr,
    synthetic_lengths_ptr,
    context_only: tl.constexpr,
    write_masks_inline: tl.constexpr,
    has_synthetic: tl.constexpr,
):
    """Write verify masks and optional synthetic acceptance clamps."""
    if write_masks_inline:
        final_force = force_single | row_invalid
        tl.store(invalid_drafts_ptr + buf_idx, row_invalid, mask=in_decode)
        tl.store(force_single_ptr + buf_idx, final_force, mask=in_decode)
        if has_synthetic:
            tl.store(
                synthetic_lengths_ptr + buf_idx,
                1,
                mask=in_decode & final_force,
            )
        tl.store(invalid_drafts_ptr + buf_idx, False, mask=in_clear_only)
        tl.store(force_single_ptr + buf_idx, False, mask=in_clear_only)
    else:
        tl.store(invalid_out_ptr + r, row_invalid, mask=in_decode)
        if context_only:
            tl.store(force_single_ptr + buf_idx, force_single, mask=in_decode)
            tl.store(force_single_ptr + buf_idx, False, mask=in_clear_only)
        else:
            tl.store(
                force_single_ptr + buf_idx,
                False,
                mask=(clear_dirty != 0) & (buf_idx < mask_cap),
            )
        tl.store(
            invalid_drafts_ptr + buf_idx,
            False,
            mask=(clear_dirty != 0) & (buf_idx < mask_cap),
        )


@triton.jit(
    do_not_specialize=[
        "row_base",
        "count",
        "num_extends",
        "mask_cap",
        "clear_dirty",
        "width",
        "vocab_size",
        "vocab_start",
        "prob_cols",
        "prob_s0",
        "prob_s1",
        "prob_s2",
        "window_s0",
        "sample_s0",
        "parent_s0",
        "q_slot_s0",
        "q_pos_s0",
        "q_ids_s0",
        "q_ids_s1",
        "q_num_cand",
    ],
    do_not_specialize_on_alignment=[
        "slots_ptr",
        "ids_ptr",
        "ready_ptr",
        "window_ptr",
        "draft_sample_ids_ptr",
        "stopped_ptr",
        "probs_ptr",
        "q_slot_ptr",
        "q_pos_ptr",
        "q_ids_ptr",
        "parents_ptr",
        "invalid_out_ptr",
        "force_single_ptr",
        "invalid_drafts_ptr",
        "synthetic_lengths_ptr",
    ],
)
def _decode_handoff_chain_kernel(
    slots_ptr,
    ids_ptr,
    ready_ptr,
    window_ptr,
    draft_sample_ids_ptr,
    stopped_ptr,
    probs_ptr,
    q_slot_ptr,
    q_pos_ptr,
    q_ids_ptr,
    parents_ptr,
    invalid_out_ptr,
    force_single_ptr,
    invalid_drafts_ptr,
    synthetic_lengths_ptr,
    row_base,
    count,
    num_extends,
    mask_cap,
    clear_dirty,
    width,
    vocab_size,
    vocab_start,
    prob_cols,
    prob_s0,
    prob_s1,
    prob_s2,
    window_s0,
    sample_s0,
    parent_s0,
    q_slot_s0,
    q_pos_s0,
    q_ids_s0,
    q_ids_s1,
    q_num_cand,
    proposal_mode: tl.constexpr,
    has_ids: tl.constexpr,
    context_only: tl.constexpr,
    validate_local: tl.constexpr,
    has_parents: tl.constexpr,
    has_draft_q_slot: tl.constexpr,
    is_sharded: tl.constexpr,
    write_masks_inline: tl.constexpr,
    has_synthetic: tl.constexpr,
    block_size: tl.constexpr,
):
    buf_idx = (
        row_base.to(tl.int64)
        + tl.program_id(0).to(tl.int64) * block_size
        + tl.arange(0, block_size)
    )
    r = buf_idx - num_extends.to(tl.int64)
    in_decode = (r >= 0) & (r < count)
    in_clear_only = (clear_dirty != 0) & (buf_idx < mask_cap) & (~in_decode)

    if has_ids:
        id_r = tl.load(ids_ptr + r, mask=in_decode, other=-1)
    else:
        id_r = tl.full([block_size], -1, tl.int32)

    if context_only or validate_local:
        process_row = in_decode
    else:
        process_row = in_decode & (id_r != -1)

    slot = tl.load(slots_ptr + r, mask=process_row, other=0).to(tl.int64)
    window_s0_64 = window_s0.to(tl.int64)
    sample_s0_64 = sample_s0.to(tl.int64)
    q_slot_s0_64 = q_slot_s0.to(tl.int64)
    parent_s0_64 = parent_s0.to(tl.int64)

    ready = tl.load(ready_ptr + slot, mask=process_row, other=False).to(tl.int1)
    anchor = tl.load(window_ptr + slot * window_s0_64, mask=process_row, other=0)
    is_stopped = tl.load(stopped_ptr + slot, mask=process_row, other=False).to(tl.int1)

    all_valid = tl.full([block_size], True, tl.int1)
    all_untouched = tl.full([block_size], True, tl.int1)
    num_candidates = width - 1
    for s in range(num_candidates):
        s64 = s.to(tl.int64)
        cand = tl.load(
            window_ptr + slot * window_s0_64 + (s64 + 1),
            mask=process_row,
            other=0,
        )
        sample_id = tl.load(
            draft_sample_ids_ptr + slot * sample_s0_64 + s64,
            mask=process_row,
            other=-1,
        )
        if context_only:
            all_untouched = all_untouched & (sample_id == -1)

        step_valid = _validate_chain_step(
            slot,
            s,
            cand,
            sample_id,
            process_row,
            vocab_size,
            vocab_start,
            prob_cols,
            probs_ptr,
            prob_s0,
            prob_s1,
            prob_s2,
            q_slot_ptr,
            q_slot_s0,
            q_pos_ptr,
            q_pos_s0,
            q_ids_ptr,
            q_ids_s0,
            q_ids_s1,
            q_num_cand,
            proposal_mode,
            is_sharded,
        )
        all_valid = all_valid & step_valid

    # Consume every validated slot's draft sample record (-2).
    for s in range(num_candidates):
        s64 = s.to(tl.int64)
        tl.store(
            draft_sample_ids_ptr + slot * sample_s0_64 + s64,
            -2,
            mask=process_row,
        )

    row_invalid = (~ready) | (~all_valid)
    if has_ids:
        row_invalid = row_invalid | ((id_r != -1) & (id_r != anchor))
    if context_only:
        force_single = (~ready) & all_untouched
        row_invalid = row_invalid & (~force_single)
    else:
        force_single = tl.full([block_size], False, tl.int1)
    row_invalid = row_invalid & (~is_stopped) & process_row
    force_single = force_single & process_row

    if has_ids:
        eff_id = tl.where(id_r != -1, id_r, anchor)
        if context_only:
            _write_bootstrap_tail(
                slot,
                eff_id,
                process_row & force_single,
                width,
                window_ptr,
                window_s0_64,
                parents_ptr,
                parent_s0_64,
                q_slot_ptr,
                q_slot_s0_64,
                has_parents,
                has_draft_q_slot,
                block_size,
            )
        tl.store(window_ptr + slot * window_s0_64, eff_id, mask=process_row)
        tl.store(ready_ptr + slot, False, mask=process_row)

    _store_chain_verify_masks(
        buf_idx,
        r,
        in_decode,
        in_clear_only,
        clear_dirty,
        mask_cap,
        row_invalid,
        force_single,
        invalid_out_ptr,
        force_single_ptr,
        invalid_drafts_ptr,
        synthetic_lengths_ptr,
        context_only,
        write_masks_inline,
        has_synthetic,
    )


def _resolve_chain_proposal_args(
    future_input_map: torch.Tensor,
    *,
    vocab_size: int,
    point_proposals: bool,
    draft_probs: torch.Tensor | None,
    future_draft_q_q: torch.Tensor | None,
    future_draft_q_ids: torch.Tensor | None,
    future_draft_q_slot: torch.Tensor | None,
    future_draft_q_pos: torch.Tensor | None,
) -> _ChainProposalLaunchArgs:
    """Resolve proposal mode and table strides for chain decode handoff.

    Args:
        future_input_map: ``[pool, width]`` int32 window tensor (fallback ptr).
        vocab_size: Target model vocabulary size.
        point_proposals: Whether proposals are validated by exact sample match.
        draft_probs: Optional ``[pool, width, cols]`` fp32 dense proposal table.
        future_draft_q_q: Optional ``[pool, steps, num_cand]`` fp32 sparse mass.
        future_draft_q_ids: Optional ``[pool, steps, num_cand]`` int32 IDs.
        future_draft_q_slot: Optional ``[pool, width]`` int32 sparse slots.
        future_draft_q_pos: Optional ``[pool, width]`` int32 sparse positions.

    Returns:
        Resolved kernel launch arguments for the selected proposal mode.
    """
    if point_proposals:
        return _ChainProposalLaunchArgs(
            proposal_mode=_PROPOSAL_POINT,
            probs_tensor=future_input_map,
            prob_cols=0,
            prob_s0=0,
            prob_s1=0,
            prob_s2=0,
            is_sharded=False,
            q_pos_tensor=future_input_map,
            q_ids_tensor=future_input_map,
            q_pos_s0=0,
            q_ids_s0=0,
            q_ids_s1=0,
            q_num_cand=0,
        )
    if draft_probs is not None:
        if draft_probs.ndim != 3:
            raise ValueError("draft_probs must be a 3D tensor")
        prob_cols = draft_probs.shape[2]
        return _ChainProposalLaunchArgs(
            proposal_mode=_PROPOSAL_DENSE,
            probs_tensor=draft_probs,
            prob_cols=prob_cols,
            prob_s0=draft_probs.stride(0),
            prob_s1=draft_probs.stride(1),
            prob_s2=draft_probs.stride(2),
            is_sharded=prob_cols != vocab_size,
            q_pos_tensor=future_input_map,
            q_ids_tensor=future_input_map,
            q_pos_s0=0,
            q_ids_s0=0,
            q_ids_s1=0,
            q_num_cand=0,
        )
    if (
        future_draft_q_q is None
        or future_draft_q_ids is None
        or future_draft_q_slot is None
        or future_draft_q_pos is None
    ):
        raise ValueError(
            "sparse chain handoff requires q, q_ids, slot, and pos tensors"
        )
    if (
        future_draft_q_ids.ndim != 3
        or future_draft_q_ids.stride(2) != 1
        or future_draft_q_slot.ndim != 2
        or future_draft_q_slot.stride(1) != 1
        or future_draft_q_pos.ndim != 2
        or future_draft_q_pos.stride(1) != 1
    ):
        raise ValueError("sparse draft_q tables must have unit trailing strides")
    return _ChainProposalLaunchArgs(
        proposal_mode=_PROPOSAL_SPARSE_Q,
        probs_tensor=future_draft_q_q,
        prob_cols=0,
        prob_s0=future_draft_q_q.stride(0),
        prob_s1=future_draft_q_q.stride(1),
        prob_s2=future_draft_q_q.stride(2),
        is_sharded=False,
        q_pos_tensor=future_draft_q_pos,
        q_ids_tensor=future_draft_q_ids,
        q_pos_s0=future_draft_q_pos.stride(0),
        q_ids_s0=future_draft_q_ids.stride(0),
        q_ids_s1=future_draft_q_ids.stride(1),
        q_num_cand=future_draft_q_q.shape[2],
    )


def prepare_decode_handoff_chain(
    slots: torch.Tensor,
    ids_device: torch.Tensor | None,
    spec_candidates_ready: torch.Tensor,
    future_input_map: torch.Tensor,
    draft_sample_ids: torch.Tensor,
    stopped: torch.Tensor,
    *,
    vocab_size: int,
    point_proposals: bool,
    draft_probs: torch.Tensor | None,
    draft_probs_vocab_start: int,
    future_draft_q_q: torch.Tensor | None,
    future_draft_q_ids: torch.Tensor | None,
    future_draft_q_slot: torch.Tensor | None,
    future_draft_q_pos: torch.Tensor | None,
    future_parent_map: torch.Tensor | None,
    context_only_prefill: bool,
    validate_local_drafts: bool,
    force_single_buf: torch.Tensor,
    invalid_drafts_buf: torch.Tensor,
    num_extends: int,
    clear_dirty: bool,
    isolation: DecodeHandoffIsolation | None,
) -> torch.Tensor:
    """Validate and consume chain decode handoffs in a single Triton kernel.

    Args:
        slots: ``[count]`` contiguous int64 decode request-pool indices.
        ids_device: Optional ``[count]`` contiguous int32 explicit anchor IDs
            (``-1`` means keep existing draft anchor).
        spec_candidates_ready: ``[pool]`` contiguous bool readiness vector.
        future_input_map: ``[pool, width]`` int32 window with unit column
            stride.
        draft_sample_ids: ``[pool, width - 1]`` int32 sample record with unit
            column stride.
        stopped: ``[pool]`` contiguous bool stopped vector.
        vocab_size: Target model vocabulary size.
        point_proposals: Whether proposals are validated by exact sample match.
        draft_probs: Optional ``[pool, width, cols]`` fp32 dense proposal table.
        draft_probs_vocab_start: Global token ID of ``draft_probs`` column 0.
        future_draft_q_q: Optional ``[pool, steps, num_cand]`` fp32 sparse mass.
        future_draft_q_ids: Optional ``[pool, steps, num_cand]`` int32 IDs.
        future_draft_q_slot: Optional ``[pool, width]`` int32 sparse slots.
        future_draft_q_pos: Optional ``[pool, width]`` int32 sparse positions.
        future_parent_map: Optional ``[pool, width]`` int32 tree parent table.
        context_only_prefill: Whether untouched slots bootstrap single-token.
        validate_local_drafts: Whether local (``-1``) rows are also validated.
        force_single_buf: ``[max_bs]`` contiguous bool verify mask buffer.
        invalid_drafts_buf: ``[max_bs]`` contiguous bool isolation buffer.
        num_extends: Row offset of decode rows inside the batch mask buffers.
        clear_dirty: Whether to zero mask entries outside the written rows.
        isolation: When provided, write ``invalid_drafts``, ``force_single``
            (OR'd with invalid), and optional ``synthetic_lengths`` in the same
            launch and return the ``invalid_drafts`` slice directly.

    Returns:
        ``[count]`` bool tensor marking rows whose proposals failed validation.
    """
    if slots.ndim != 1 or not slots.is_contiguous():
        raise ValueError("slots must be a contiguous 1D tensor")
    if ids_device is not None and (
        ids_device.ndim != 1
        or ids_device.dtype != torch.int32
        or not ids_device.is_contiguous()
        or ids_device.shape != slots.shape
    ):
        raise ValueError("ids_device must be contiguous 1D int32 matching slots")
    if (
        future_input_map.ndim != 2
        or future_input_map.stride(1) != 1
        or draft_sample_ids.ndim != 2
        or draft_sample_ids.stride(1) != 1
    ):
        raise ValueError(
            "future_input_map and draft_sample_ids must have unit col stride"
        )
    if (
        not spec_candidates_ready.is_contiguous()
        or not stopped.is_contiguous()
        or not force_single_buf.is_contiguous()
        or not invalid_drafts_buf.is_contiguous()
    ):
        raise ValueError("flag and verify mask vectors must be contiguous")
    if future_parent_map is not None and (
        future_parent_map.ndim != 2 or future_parent_map.stride(1) != 1
    ):
        raise ValueError("future_parent_map must be 2D with unit column stride")
    if future_draft_q_slot is not None and (
        future_draft_q_slot.ndim != 2 or future_draft_q_slot.stride(1) != 1
    ):
        raise ValueError("future_draft_q_slot must be 2D with unit column stride")

    count = slots.numel()
    width = future_input_map.shape[1]
    prop = _resolve_chain_proposal_args(
        future_input_map,
        vocab_size=vocab_size,
        point_proposals=point_proposals,
        draft_probs=draft_probs,
        future_draft_q_q=future_draft_q_q,
        future_draft_q_ids=future_draft_q_ids,
        future_draft_q_slot=future_draft_q_slot,
        future_draft_q_pos=future_draft_q_pos,
    )

    write_masks_inline = isolation is not None
    synthetic_lengths = None if isolation is None else isolation.synthetic_lengths
    target_force = force_single_buf if isolation is None else isolation.force_single
    target_invalid = (
        invalid_drafts_buf if isolation is None else isolation.invalid_drafts
    )
    if not target_force.is_contiguous() or not target_invalid.is_contiguous():
        raise ValueError("isolation mask buffers must be contiguous")
    if synthetic_lengths is not None and not synthetic_lengths.is_contiguous():
        raise ValueError("synthetic_lengths must be contiguous")
    mask_cap = target_force.numel()
    invalid_out = (
        target_invalid[num_extends : num_extends + count]
        if write_masks_inline
        else torch.empty(count, dtype=torch.bool, device=slots.device)
    )
    row_base = 0 if clear_dirty else num_extends
    total_rows = max(num_extends + count, mask_cap) if clear_dirty else count
    if total_rows == 0:
        return invalid_out

    _decode_handoff_chain_kernel[(triton.cdiv(total_rows, _HANDOFF_BLOCK),)](
        slots,
        future_input_map if ids_device is None else ids_device,
        spec_candidates_ready,
        future_input_map,
        draft_sample_ids,
        stopped,
        prop.probs_tensor,
        future_input_map if future_draft_q_slot is None else future_draft_q_slot,
        prop.q_pos_tensor,
        prop.q_ids_tensor,
        future_input_map if future_parent_map is None else future_parent_map,
        invalid_out,
        target_force,
        target_invalid,
        future_input_map if synthetic_lengths is None else synthetic_lengths,
        row_base,
        count,
        num_extends,
        mask_cap,
        int(clear_dirty),
        width,
        vocab_size,
        draft_probs_vocab_start,
        prop.prob_cols,
        prop.prob_s0,
        prop.prob_s1,
        prop.prob_s2,
        future_input_map.stride(0),
        draft_sample_ids.stride(0),
        0 if future_parent_map is None else future_parent_map.stride(0),
        0 if future_draft_q_slot is None else future_draft_q_slot.stride(0),
        prop.q_pos_s0,
        prop.q_ids_s0,
        prop.q_ids_s1,
        prop.q_num_cand,
        proposal_mode=prop.proposal_mode,
        has_ids=ids_device is not None,
        context_only=context_only_prefill,
        validate_local=validate_local_drafts,
        has_parents=future_parent_map is not None,
        has_draft_q_slot=future_draft_q_slot is not None,
        is_sharded=prop.is_sharded,
        write_masks_inline=write_masks_inline,
        has_synthetic=synthetic_lengths is not None,
        block_size=_HANDOFF_BLOCK,
        num_warps=4,
    )
    return invalid_out


@triton.jit(
    do_not_specialize=[
        "row_base",
        "count",
        "num_extends",
        "mask_cap",
        "clear_dirty",
        "width",
        "window_s0",
        "parent_s0",
        "q_slot_s0",
    ],
    do_not_specialize_on_alignment=[
        "slots_ptr",
        "ids_ptr",
        "ready_ptr",
        "window_ptr",
        "parents_ptr",
        "q_slot_ptr",
        "force_single_ptr",
        "invalid_drafts_ptr",
        "synthetic_lengths_ptr",
    ],
)
def _decode_handoff_nonchain_kernel(
    slots_ptr,
    ids_ptr,
    ready_ptr,
    window_ptr,
    parents_ptr,
    q_slot_ptr,
    force_single_ptr,
    invalid_drafts_ptr,
    synthetic_lengths_ptr,
    row_base,
    count,
    num_extends,
    mask_cap,
    clear_dirty,
    width,
    window_s0,
    parent_s0,
    q_slot_s0,
    has_parents: tl.constexpr,
    has_draft_q_slot: tl.constexpr,
    has_synthetic: tl.constexpr,
    block_size: tl.constexpr,
):
    buf_idx = (
        row_base.to(tl.int64)
        + tl.program_id(0).to(tl.int64) * block_size
        + tl.arange(0, block_size)
    )
    r = buf_idx - num_extends.to(tl.int64)
    in_decode = (r >= 0) & (r < count)
    in_clear_only = (clear_dirty != 0) & (buf_idx < mask_cap) & (~in_decode)

    id_r = tl.load(ids_ptr + r, mask=in_decode, other=-1)
    slot = tl.load(slots_ptr + r, mask=in_decode, other=0).to(tl.int64)
    window_s0_64 = window_s0.to(tl.int64)
    parent_s0_64 = parent_s0.to(tl.int64)
    q_slot_s0_64 = q_slot_s0.to(tl.int64)

    ready = tl.load(ready_ptr + slot, mask=in_decode, other=False).to(tl.int1)
    anchor = tl.load(window_ptr + slot * window_s0_64, mask=in_decode, other=0)
    force_single = (id_r != -1) & (~ready)
    eff_id = tl.where(id_r != -1, id_r, anchor)

    _write_bootstrap_tail(
        slot,
        eff_id,
        in_decode & force_single,
        width,
        window_ptr,
        window_s0_64,
        parents_ptr,
        parent_s0_64,
        q_slot_ptr,
        q_slot_s0_64,
        has_parents,
        has_draft_q_slot,
        block_size,
    )
    tl.store(window_ptr + slot * window_s0_64, eff_id, mask=in_decode)
    tl.store(ready_ptr + slot, False, mask=in_decode)

    tl.store(force_single_ptr + buf_idx, force_single, mask=in_decode)
    tl.store(force_single_ptr + buf_idx, False, mask=in_clear_only)
    if has_synthetic:
        tl.store(
            synthetic_lengths_ptr + buf_idx,
            1,
            mask=in_decode & force_single,
        )
    tl.store(
        invalid_drafts_ptr + buf_idx,
        False,
        mask=(clear_dirty != 0) & (buf_idx < mask_cap),
    )


def prepare_decode_handoff_nonchain(
    slots: torch.Tensor,
    ids_device: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    future_input_map: torch.Tensor,
    *,
    future_parent_map: torch.Tensor | None,
    future_draft_q_slot: torch.Tensor | None,
    force_single_buf: torch.Tensor,
    invalid_drafts_buf: torch.Tensor,
    num_extends: int,
    clear_dirty: bool,
    synthetic_lengths: torch.Tensor | None,
) -> None:
    """Apply non-chain decode handoffs and bootstrap masks in one launch.

    Args:
        slots: ``[count]`` contiguous int64 decode request-pool indices.
        ids_device: ``[count]`` contiguous int32 explicit anchor IDs.
        spec_candidates_ready: ``[pool]`` contiguous bool readiness vector.
        future_input_map: ``[pool, width]`` int32 window with unit column
            stride.
        future_parent_map: Optional ``[pool, width]`` int32 tree parent table.
        future_draft_q_slot: Optional ``[pool, width]`` int32 sparse slots.
        force_single_buf: ``[max_bs]`` contiguous bool verify mask buffer.
        invalid_drafts_buf: ``[max_bs]`` contiguous bool isolation buffer.
        num_extends: Row offset of decode rows inside the batch mask buffers.
        clear_dirty: Whether to zero mask entries outside the written rows.
        synthetic_lengths: Optional ``[max_bs]`` int32 synthetic lengths table.
    """
    if (
        slots.ndim != 1
        or not slots.is_contiguous()
        or ids_device.ndim != 1
        or ids_device.dtype != torch.int32
        or not ids_device.is_contiguous()
        or ids_device.shape != slots.shape
    ):
        raise ValueError("slots and ids_device must be contiguous 1D matching")
    if future_input_map.ndim != 2 or future_input_map.stride(1) != 1:
        raise ValueError("future_input_map must be 2D with unit column stride")
    if (
        not spec_candidates_ready.is_contiguous()
        or not force_single_buf.is_contiguous()
        or not invalid_drafts_buf.is_contiguous()
    ):
        raise ValueError("flag and verify mask vectors must be contiguous")
    if future_parent_map is not None and (
        future_parent_map.ndim != 2 or future_parent_map.stride(1) != 1
    ):
        raise ValueError("future_parent_map must be 2D with unit column stride")
    if future_draft_q_slot is not None and (
        future_draft_q_slot.ndim != 2 or future_draft_q_slot.stride(1) != 1
    ):
        raise ValueError("future_draft_q_slot must be 2D with unit column stride")
    if synthetic_lengths is not None and not synthetic_lengths.is_contiguous():
        raise ValueError("synthetic_lengths must be contiguous")

    count = slots.numel()
    width = future_input_map.shape[1]
    mask_cap = force_single_buf.numel()
    row_base = 0 if clear_dirty else num_extends
    total_rows = max(num_extends + count, mask_cap) if clear_dirty else count
    if total_rows == 0:
        return
    _decode_handoff_nonchain_kernel[(triton.cdiv(total_rows, _HANDOFF_BLOCK),)](
        slots,
        ids_device,
        spec_candidates_ready,
        future_input_map,
        future_input_map if future_parent_map is None else future_parent_map,
        future_input_map if future_draft_q_slot is None else future_draft_q_slot,
        force_single_buf,
        invalid_drafts_buf,
        future_input_map if synthetic_lengths is None else synthetic_lengths,
        row_base,
        count,
        num_extends,
        mask_cap,
        int(clear_dirty),
        width,
        future_input_map.stride(0),
        0 if future_parent_map is None else future_parent_map.stride(0),
        0 if future_draft_q_slot is None else future_draft_q_slot.stride(0),
        has_parents=future_parent_map is not None,
        has_draft_q_slot=future_draft_q_slot is not None,
        has_synthetic=synthetic_lengths is not None,
        block_size=_HANDOFF_BLOCK,
        num_warps=4,
    )
