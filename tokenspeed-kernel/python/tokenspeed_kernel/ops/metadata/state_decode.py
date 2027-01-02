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

"""Slot-indexed state block table delta scatter, in-graph decode refresh, and verify commit prep."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled

__all__ = [
    "prepare_state_verify_commit",
    "refresh_state_decode_metadata",
    "update_slot_state_tables",
]

_UPDATE_BLOCK = 128
_REFRESH_BLOCK = 256
_COMMIT_BLOCK = 256


@triton.jit(
    do_not_specialize=[
        "num_updates",
        "group_stride",
        "slot_stride",
        "updates_stride",
    ],
    do_not_specialize_on_alignment=[
        "slot_tables_ptr",
        "updates_ptr",
    ],
)
def _update_slot_state_tables_kernel(
    slot_tables_ptr,
    updates_ptr,
    num_updates,
    group_stride,
    slot_stride,
    updates_stride,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Scatter ``(group, slot, s0, s1)`` delta entries into ``[G, num_slots, 2]``."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < tl.cast(num_updates, tl.int64)
    u_base = updates_ptr + offs * tl.cast(updates_stride, tl.int64)
    g = tl.load(u_base, mask=mask, other=0).to(tl.int64)
    slot = tl.load(u_base + 1, mask=mask, other=0).to(tl.int64)
    s0 = tl.load(u_base + 2, mask=mask, other=0)
    s1 = tl.load(u_base + 3, mask=mask, other=0)
    dst = (
        slot_tables_ptr
        + g * tl.cast(group_stride, tl.int64)
        + slot * tl.cast(slot_stride, tl.int64)
    )
    tl.store(dst, s0, mask=mask)
    tl.store(dst + 1, s1, mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _torch_update_slot_state_tables(
    slot_tables: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    """CPU/Torch reference for :func:`update_slot_state_tables`."""
    g = updates[:, 0].to(torch.int64)
    slot = updates[:, 1].to(torch.int64)
    slot_tables[g, slot, 0] = updates[:, 2]
    slot_tables[g, slot, 1] = updates[:, 3]


def update_slot_state_tables(
    slot_tables: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    """Apply changed ``(group, slot, s0, s1)`` state-table entries in one launch.

    Args:
        slot_tables: ``[num_groups, num_slots, 2]`` int32 persistent slot-indexed
            state block tables with unit inner stride.
        updates: ``[num_updates, 4]`` int32 rows of ``(group_idx, slot_idx, s0, s1)``
            with unit inner stride.
    """
    if slot_tables.dtype != torch.int32 or updates.dtype != torch.int32:
        raise ValueError("slot state table update inputs must be int32")
    if slot_tables.ndim != 3 or slot_tables.shape[2] != 2 or slot_tables.stride(2) != 1:
        raise ValueError(
            "slot_tables must have shape [num_groups, num_slots, 2] with unit inner stride"
        )
    if updates.ndim != 2 or updates.shape[1] != 4 or updates.stride(1) != 1:
        raise ValueError(
            "updates must have shape [num_updates, 4] with unit inner stride"
        )
    if updates.device != slot_tables.device:
        raise ValueError("slot state table update tensors must share one device")
    num_updates = int(updates.shape[0])
    if num_updates == 0:
        return
    if not slot_tables.is_cuda:
        _torch_update_slot_state_tables(slot_tables, updates)
        return
    enable_pdl = pdl_enabled()
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}
    _update_slot_state_tables_kernel[(triton.cdiv(num_updates, _UPDATE_BLOCK),)](
        slot_tables,
        updates,
        num_updates,
        slot_tables.stride(0),
        slot_tables.stride(1),
        updates.stride(0),
        BLOCK=_UPDATE_BLOCK,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kw,
    )


@triton.jit(
    do_not_specialize=[
        "padded_bs",
        "num_groups",
        "actual_bs_scalar",
        "tokens_per_req",
        "pad_slot_id",
        "slot_group_stride",
        "slot_row_stride",
        "req_stride",
        "seq_lens_stride",
        "state_in_group_stride",
        "state_out_group_stride",
    ],
    do_not_specialize_on_alignment=[
        "slot_tables_ptr",
        "req_pool_indices_ptr",
        "actual_bs_ptr",
        "stopped_ptr",
        "seq_lens_ptr",
        "state_in_ptr",
        "state_out_ptr",
        "query_start_loc_ptr",
    ],
)
def _refresh_state_decode_metadata_kernel(
    slot_tables_ptr,
    req_pool_indices_ptr,
    actual_bs_ptr,
    stopped_ptr,
    seq_lens_ptr,
    state_in_ptr,
    state_out_ptr,
    query_start_loc_ptr,
    padded_bs,
    num_groups,
    actual_bs_scalar,
    tokens_per_req,
    pad_slot_id,
    slot_group_stride,
    slot_row_stride,
    req_stride,
    seq_lens_stride,
    state_in_group_stride,
    state_out_group_stride,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Gather state_in/state_out pages with stop/pad masking and update query_start_loc."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid_r = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    padded_bs_i64 = tl.cast(padded_bs, tl.int64)
    if actual_bs_ptr is not None:
        actual_bs = tl.load(actual_bs_ptr).to(tl.int64)
    else:
        actual_bs = tl.cast(actual_bs_scalar, tl.int64)
    actual_bs = tl.minimum(tl.maximum(actual_bs, 0), padded_bs_i64)
    r = pid_r * BLOCK + tl.arange(0, BLOCK).to(tl.int64)

    if query_start_loc_ptr is not None and g == 0:
        qsl_mask = r <= padded_bs_i64
        qsl_val = tl.minimum(r, actual_bs) * tl.cast(tokens_per_req, tl.int64)
        tl.store(query_start_loc_ptr + r, qsl_val.to(tl.int32), mask=qsl_mask)

    if g < tl.cast(num_groups, tl.int64):
        in_padded = r < padded_bs_i64
        live = r < actual_bs
        slot = tl.load(
            req_pool_indices_ptr + r * tl.cast(req_stride, tl.int64),
            mask=live,
            other=-1,
        ).to(tl.int64)
        valid_slot = live & (slot >= 0)
        if stopped_ptr is not None:
            is_stopped = tl.load(stopped_ptr + slot, mask=valid_slot, other=1) != 0
            active = valid_slot & (~is_stopped)
        else:
            active = valid_slot
        src_base = (
            slot_tables_ptr
            + g * tl.cast(slot_group_stride, tl.int64)
            + slot * tl.cast(slot_row_stride, tl.int64)
        )
        s0 = tl.load(src_base, mask=active, other=0)
        s1 = tl.load(src_base + 1, mask=active, other=0)
        resolved_in = tl.where(s0 > 0, s0, s1)
        if seq_lens_ptr is not None:
            seq_len = tl.load(
                seq_lens_ptr + r * tl.cast(seq_lens_stride, tl.int64),
                mask=active,
                other=0,
            )
            resolved_in = tl.where(seq_len > 1, resolved_in, 0)
        s_in = tl.where(active, resolved_in, pad_slot_id)
        s_out = tl.where(active, s1, pad_slot_id)
        tl.store(
            state_in_ptr + g * tl.cast(state_in_group_stride, tl.int64) + r,
            s_in.to(tl.int32),
            mask=in_padded,
        )
        tl.store(
            state_out_ptr + g * tl.cast(state_out_group_stride, tl.int64) + r,
            s_out.to(tl.int32),
            mask=in_padded,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _torch_refresh_state_decode_metadata(
    slot_tables: torch.Tensor,
    req_pool_indices: torch.Tensor,
    state_in_table: torch.Tensor,
    state_out_table: torch.Tensor,
    *,
    padded_bs: int,
    actual_bs_dev: torch.Tensor | None,
    actual_bs: int | None,
    stopped: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    tokens_per_req: int,
    pad_slot_id: int,
) -> None:
    """CPU/Torch reference for :func:`refresh_state_decode_metadata`."""
    live_bs = (
        int(actual_bs_dev.reshape(-1)[0].item())
        if actual_bs_dev is not None
        else int(actual_bs)
    )
    live_bs = max(0, min(live_bs, padded_bs))
    device = slot_tables.device
    if query_start_loc is not None:
        idx = torch.arange(padded_bs + 1, dtype=torch.int64, device=device)
        qsl = torch.clamp(idx, max=live_bs) * int(tokens_per_req)
        query_start_loc[: padded_bs + 1].copy_(qsl.to(torch.int32))
    num_groups = slot_tables.shape[0]
    if num_groups == 0 or padded_bs == 0:
        return
    state_in_table[:, :padded_bs].fill_(pad_slot_id)
    state_out_table[:, :padded_bs].fill_(pad_slot_id)
    if live_bs == 0:
        return
    slots = req_pool_indices[:live_bs].to(torch.int64)
    active = slots >= 0
    if stopped is not None:
        safe_slots = slots.clamp_min(0)
        active = active & (~stopped[safe_slots].to(torch.bool))
    if not bool(active.any()):
        return
    active_rows = torch.nonzero(active, as_tuple=False).flatten()
    active_slots = slots[active_rows]
    gathered = slot_tables[:, active_slots, :]
    s0 = gathered[:, :, 0]
    s1 = gathered[:, :, 1]
    s_in = torch.where(s0 > 0, s0, s1)
    if seq_lens is not None:
        has_history = (seq_lens[active_rows] > 1).unsqueeze(0)
        s_in = torch.where(has_history, s_in, torch.zeros_like(s_in))
    state_in_table[:, active_rows] = s_in
    state_out_table[:, active_rows] = s1


def refresh_state_decode_metadata(
    slot_tables: torch.Tensor,
    req_pool_indices: torch.Tensor,
    state_in_table: torch.Tensor,
    state_out_table: torch.Tensor,
    *,
    padded_bs: int,
    tokens_per_req: int,
    pad_slot_id: int,
    actual_bs_dev: torch.Tensor | None = None,
    actual_bs: int | None = None,
    stopped: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> None:
    """Refresh state_in/state_out tables and query_start_loc in one launch.

    Reads ``(s0, s1)`` from persistent slot-indexed ``slot_tables[g, slot]``
    using ``req_pool_indices[:padded_bs]`` and masks rows ``>= actual_bs`` or
    marked ``stopped[slot]`` to ``pad_slot_id``. Applies the ``PrepTape`` /
    verify rule: ``state_in = s0 if s0 > 0 else s1``, ``state_out = s1``.
    When ``seq_lens`` is supplied, active rows with ``seq_len <= 1`` write
    ``state_in = 0`` (no prior history, matching ``compute_state_block_indices``
    for PLE EOS semantics). When ``query_start_loc`` is supplied, writes
    ``min(r, actual_bs) * tokens_per_req`` for ``r in [0, padded_bs]`` in the
    same launch.

    Args:
        slot_tables: ``[num_groups, num_slots, 2]`` int32 slot state tables
            with unit inner stride.
        req_pool_indices: ``[>= padded_bs]`` (or ``>= actual_bs``) int32/int64
            request slot indices.
        state_in_table: ``[num_groups, >= padded_bs]`` int32 destination with
            unit inner stride.
        state_out_table: ``[num_groups, >= padded_bs]`` int32 destination with
            unit inner stride.
        padded_bs: Padded batch size (bucket rows to fill).
        tokens_per_req: Decode token width per request for ``query_start_loc``.
        pad_slot_id: Pad value written to masked or padded rows (typically -1).
        actual_bs_dev: Optional 1-element int32 device tensor holding live batch
            size; mutually exclusive with ``actual_bs``.
        actual_bs: Optional Python int live batch size; mutually exclusive with
            ``actual_bs_dev``.
        stopped: Optional ``[>= num_slots]`` bool/byte stop flag vector on the
            same device.
        seq_lens: Optional ``[>= padded_bs]`` (or ``>= actual_bs``) int32/int64
            post-step sequence lengths; active rows with ``seq_len <= 1``
            receive ``state_in = 0``.
        query_start_loc: Optional ``[>= padded_bs + 1]`` int32 destination with
            unit stride.
    """
    if (actual_bs_dev is None) == (actual_bs is None):
        raise ValueError("specify exactly one of actual_bs_dev or actual_bs")
    if padded_bs < 0:
        raise ValueError(f"padded_bs must be non-negative, got {padded_bs}")
    if tokens_per_req < 1:
        raise ValueError(f"tokens_per_req must be positive, got {tokens_per_req}")
    if (
        slot_tables.ndim != 3
        or slot_tables.shape[2] != 2
        or slot_tables.dtype != torch.int32
        or slot_tables.stride(2) != 1
    ):
        raise ValueError(
            "slot_tables must be int32 [num_groups, num_slots, 2] with unit inner stride"
        )
    num_groups = int(slot_tables.shape[0])
    device = slot_tables.device
    for name, dst in (
        ("state_in_table", state_in_table),
        ("state_out_table", state_out_table),
    ):
        if (
            dst.ndim != 2
            or dst.dtype != torch.int32
            or dst.stride(1) != 1
            or dst.shape[0] != num_groups
            or dst.shape[1] < padded_bs
            or dst.device != device
        ):
            raise ValueError(
                f"{name} must be int32 [{num_groups}, >={padded_bs}] with unit inner stride on {device}"
            )
    if (
        req_pool_indices.ndim != 1
        or req_pool_indices.dtype not in (torch.int32, torch.int64)
        or req_pool_indices.device != device
    ):
        raise ValueError(f"req_pool_indices must be 1-D int32/int64 on {device}")
    min_req_rows = padded_bs if actual_bs_dev is not None else max(int(actual_bs), 0)
    if req_pool_indices.shape[0] < min_req_rows:
        raise ValueError(
            f"req_pool_indices needs at least {min_req_rows} entries, got {req_pool_indices.shape[0]}"
        )
    if actual_bs_dev is not None:
        if (
            actual_bs_dev.numel() != 1
            or actual_bs_dev.dtype != torch.int32
            or actual_bs_dev.device != device
        ):
            raise ValueError(
                f"actual_bs_dev must be a 1-element int32 tensor on {device}"
            )
    if stopped is not None:
        if (
            stopped.ndim != 1
            or stopped.dtype not in (torch.bool, torch.uint8, torch.int8)
            or stopped.stride(0) != 1
            or stopped.shape[0] < slot_tables.shape[1]
            or stopped.device != device
        ):
            raise ValueError(
                f"stopped must be contiguous 1-D bool/byte of at least {slot_tables.shape[1]} entries on {device}"
            )
    if seq_lens is not None:
        if (
            seq_lens.ndim != 1
            or seq_lens.dtype not in (torch.int32, torch.int64)
            or seq_lens.shape[0] < min_req_rows
            or seq_lens.device != device
        ):
            raise ValueError(
                f"seq_lens must be 1-D int32/int64 of at least {min_req_rows} entries on {device}"
            )
    if query_start_loc is not None:
        if (
            query_start_loc.ndim != 1
            or query_start_loc.dtype != torch.int32
            or query_start_loc.stride(0) != 1
            or query_start_loc.shape[0] < padded_bs + 1
            or query_start_loc.device != device
        ):
            raise ValueError(
                f"query_start_loc must be contiguous 1-D int32 of at least {padded_bs + 1} entries on {device}"
            )
    if padded_bs == 0 and query_start_loc is None:
        return
    if not slot_tables.is_cuda:
        _torch_refresh_state_decode_metadata(
            slot_tables,
            req_pool_indices,
            state_in_table,
            state_out_table,
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            actual_bs=actual_bs,
            stopped=stopped,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            tokens_per_req=tokens_per_req,
            pad_slot_id=pad_slot_id,
        )
        return

    grid_g = max(num_groups, 1)
    enable_pdl = pdl_enabled()
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}
    _refresh_state_decode_metadata_kernel[
        (triton.cdiv(padded_bs + 1, _REFRESH_BLOCK), grid_g)
    ](
        slot_tables,
        req_pool_indices,
        actual_bs_dev,
        stopped,
        seq_lens,
        state_in_table,
        state_out_table,
        query_start_loc,
        padded_bs,
        num_groups,
        0 if actual_bs is None else int(actual_bs),
        tokens_per_req,
        pad_slot_id,
        slot_tables.stride(0),
        slot_tables.stride(1),
        req_pool_indices.stride(0),
        seq_lens.stride(0) if seq_lens is not None else 1,
        state_in_table.stride(0),
        state_out_table.stride(0),
        BLOCK=_REFRESH_BLOCK,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kw,
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "num_groups",
        "num_layers",
        "verify_width",
        "mask_zero_counts",
        "accepted_stride",
        "state_out_stride",
        "write_stack_stride",
        "state_in_stride",
        "read_indices_stride",
    ],
    do_not_specialize_on_alignment=[
        "accepted_ptr",
        "state_out_ptr",
        "write_stack_ptr",
        "steps_ptr",
        "state_in_ptr",
        "group_indices_ptr",
        "read_indices_ptr",
    ],
)
def _prepare_state_verify_commit_kernel(
    accepted_ptr,
    state_out_ptr,
    write_stack_ptr,
    steps_ptr,
    state_in_ptr,
    group_indices_ptr,
    read_indices_ptr,
    batch_size,
    num_groups,
    num_layers,
    verify_width,
    mask_zero_counts,
    accepted_stride,
    state_out_stride,
    write_stack_stride,
    state_in_stride,
    read_indices_stride,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Prepare verify-commit write pages, clamped steps, and optional ReplaySSM read pages."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid_r = tl.program_id(0).to(tl.int64)
    idx = tl.program_id(1).to(tl.int64)
    bs_i64 = tl.cast(batch_size, tl.int64)
    r = pid_r * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = r < bs_i64
    acc = tl.load(
        accepted_ptr + r * tl.cast(accepted_stride, tl.int64),
        mask=live,
        other=0,
    ).to(tl.int64)
    is_zero = (mask_zero_counts != 0) & (acc <= 0)
    clamped = tl.minimum(tl.maximum(acc, 1), tl.cast(verify_width, tl.int64))
    step_val = tl.where(is_zero, 0, clamped).to(tl.int32)
    if idx == 0:
        tl.store(steps_ptr + r, step_val, mask=live)
    if idx < tl.cast(num_groups, tl.int64):
        page = tl.load(
            state_out_ptr + idx * tl.cast(state_out_stride, tl.int64) + r,
            mask=live,
            other=-1,
        )
        out_page = tl.where(is_zero, -1, page)
        tl.store(
            write_stack_ptr + idx * tl.cast(write_stack_stride, tl.int64) + r,
            out_page.to(tl.int32),
            mask=live,
        )
    if read_indices_ptr is not None and idx < tl.cast(num_layers, tl.int64):
        g = tl.load(group_indices_ptr + idx).to(tl.int64)
        rpage = tl.load(
            state_in_ptr + g * tl.cast(state_in_stride, tl.int64) + r,
            mask=live,
            other=-1,
        )
        tl.store(
            read_indices_ptr + idx * tl.cast(read_indices_stride, tl.int64) + r,
            rpage.to(tl.int32),
            mask=live,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _torch_prepare_state_verify_commit(
    accepted_length: torch.Tensor,
    state_out_table: torch.Tensor,
    write_stack: torch.Tensor,
    steps: torch.Tensor,
    *,
    verify_width: int,
    mask_zero_counts: bool,
    state_in_table: torch.Tensor | None,
    group_indices: torch.Tensor | None,
    read_indices_out: torch.Tensor | None,
) -> None:
    """CPU/Torch reference for :func:`prepare_state_verify_commit`."""
    bs = int(accepted_length.shape[0])
    acc = accepted_length[:bs].to(torch.int64)
    is_zero = (
        (acc <= 0) if mask_zero_counts else torch.zeros_like(acc, dtype=torch.bool)
    )
    clamped = acc.clamp(min=1, max=verify_width)
    steps[:bs].copy_(torch.where(is_zero, 0, clamped).to(torch.int32))
    out_pages = state_out_table[:, :bs]
    write_stack[:, :bs].copy_(
        torch.where(is_zero.unsqueeze(0), -1, out_pages).to(torch.int32)
    )
    if read_indices_out is not None:
        if state_in_table is None or group_indices is None:
            raise ValueError(
                "read_indices_out requires state_in_table and group_indices"
            )
        read_indices_out[:, :bs].copy_(
            state_in_table.index_select(0, group_indices.to(torch.int64))[:, :bs].to(
                torch.int32
            )
        )


def prepare_state_verify_commit(
    accepted_length: torch.Tensor,
    state_out_table: torch.Tensor,
    write_stack: torch.Tensor,
    steps: torch.Tensor,
    *,
    verify_width: int,
    mask_zero_counts: bool,
    state_in_table: torch.Tensor | None = None,
    group_indices: torch.Tensor | None = None,
    read_indices_out: torch.Tensor | None = None,
) -> None:
    """Resolve verify-commit write pages, clamped steps, and optional ReplaySSM read pages.

    Zero-allocation, CUDA-graph-safe companion to :func:`state_verify_commit_rows`.

    Args:
        accepted_length: 1-D int32/int64 ``[bs]`` accepted token counts.
        state_out_table: ``[num_groups, >= bs]`` int32 live state pages with unit
            inner stride.
        write_stack: ``[num_groups, bs]`` int32 destination with unit inner stride.
        steps: ``[bs]`` int32 destination with unit stride.
        verify_width: Speculative verify window width (``>= 1``).
        mask_zero_counts: When True, rows with ``accepted_length <= 0`` emit
            ``write_stack[:, r] = -1`` and ``steps[r] = 0`` so zero counts do not
            publish state. When False, non-positive counts clamp to 1.
        state_in_table: Optional ``[num_groups, >= bs]`` int32 committed-state
            pages for ReplaySSM.
        group_indices: Optional ``[num_layers]`` int32/int64 mapping each layer
            to its state group row.
        read_indices_out: Optional ``[num_layers, bs]`` int32 destination for
            layer-major ReplaySSM read pages.
    """
    if verify_width < 1:
        raise ValueError(f"verify_width must be positive, got {verify_width}")
    if accepted_length.ndim != 1 or accepted_length.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("accepted_length must be 1-D int32 or int64")
    bs = int(accepted_length.shape[0])
    if bs == 0:
        return
    device = accepted_length.device
    num_groups = int(state_out_table.shape[0])
    if (
        state_out_table.ndim != 2
        or state_out_table.dtype != torch.int32
        or state_out_table.stride(1) != 1
        or state_out_table.shape[1] < bs
        or state_out_table.device != device
    ):
        raise ValueError(
            "state_out_table must be int32 [num_groups, >=bs] with unit inner stride"
        )
    if (
        write_stack.ndim != 2
        or write_stack.dtype != torch.int32
        or write_stack.stride(1) != 1
        or tuple(write_stack.shape) != (num_groups, bs)
        or write_stack.device != device
    ):
        raise ValueError(
            "write_stack must be int32 [num_groups, bs] with unit inner stride"
        )
    if (
        steps.ndim != 1
        or steps.dtype != torch.int32
        or steps.stride(0) != 1
        or steps.shape[0] < bs
        or steps.device != device
    ):
        raise ValueError("steps must be contiguous 1-D int32 of at least bs entries")

    has_read_out = read_indices_out is not None
    if has_read_out:
        if state_in_table is None or group_indices is None:
            raise ValueError(
                "read_indices_out requires both state_in_table and group_indices"
            )
        num_layers = int(read_indices_out.shape[0])
        if (
            state_in_table.ndim != 2
            or state_in_table.dtype != torch.int32
            or state_in_table.stride(1) != 1
            or state_in_table.shape[0] != num_groups
            or state_in_table.shape[1] < bs
            or state_in_table.device != device
        ):
            raise ValueError(
                "state_in_table must be int32 [num_groups, >=bs] with unit inner stride"
            )
        if (
            group_indices.ndim != 1
            or group_indices.dtype not in (torch.int32, torch.int64)
            or group_indices.stride(0) != 1
            or group_indices.shape[0] != num_layers
            or group_indices.device != device
        ):
            raise ValueError(
                "group_indices must be contiguous 1-D int32/int64 [num_layers]"
            )
        if (
            read_indices_out.ndim != 2
            or read_indices_out.dtype != torch.int32
            or read_indices_out.stride(1) != 1
            or tuple(read_indices_out.shape) != (num_layers, bs)
            or read_indices_out.device != device
        ):
            raise ValueError(
                "read_indices_out must be int32 [num_layers, bs] with unit inner stride"
            )
    else:
        num_layers = 0

    if not accepted_length.is_cuda:
        _torch_prepare_state_verify_commit(
            accepted_length,
            state_out_table,
            write_stack,
            steps,
            verify_width=verify_width,
            mask_zero_counts=mask_zero_counts,
            state_in_table=state_in_table,
            group_indices=group_indices,
            read_indices_out=read_indices_out,
        )
        return

    grid_second = max(num_groups, num_layers, 1)
    enable_pdl = pdl_enabled()
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}
    _prepare_state_verify_commit_kernel[(triton.cdiv(bs, _COMMIT_BLOCK), grid_second)](
        accepted_length,
        state_out_table,
        write_stack,
        steps,
        state_in_table,
        group_indices,
        read_indices_out,
        bs,
        num_groups,
        num_layers,
        verify_width,
        1 if mask_zero_counts else 0,
        accepted_length.stride(0),
        state_out_table.stride(0),
        write_stack.stride(0),
        0 if state_in_table is None else state_in_table.stride(0),
        0 if read_indices_out is None else read_indices_out.stride(0),
        BLOCK=_COMMIT_BLOCK,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kw,
    )
