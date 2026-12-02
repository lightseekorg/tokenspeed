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

"""Validation and launch boundary for request-owned KDA records."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.kda import (
    KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS as DESCRIPTOR_COLUMNS,
)
from tokenspeed_kernel.platform import current_platform


def _kernels():
    if current_platform().is_amd:
        from tokenspeed_kernel_amd.ops import _kda_records

        return _kda_records, {"WAVE": 64 if current_platform().is_cdna4 else 32}
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    return retained, {}


# Checked materialization kernels record the first out-of-range count into an
# ephemeral or caller-zeroed INT32 (flag, slot, count) triple via atomic CAS.
# Unchecked launches (check_fault=False or during CUDA graph capture) compile
# with CHECK_FAULT=False and never allocate or write a fault triple.


def _fault_record(
    device: torch.device,
    *,
    check_fault: bool,
    fault_record: torch.Tensor | None = None,
):
    """Return the zeroed fault triple for a checked launch, else None.

    A caller-supplied fault_record is validated even when unused, and must be
    zeroed by the caller before the launch.
    """
    if fault_record is not None and (
        fault_record.shape != (3,)
        or fault_record.dtype != torch.int32
        or not fault_record.is_contiguous()
        or fault_record.device != device
    ):
        raise ValueError(
            "retained fault_record must be a contiguous INT32 tensor of shape "
            "(3,) on the launch device"
        )
    if not check_fault or (
        device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    ):
        return None
    if fault_record is not None:
        return fault_record
    return torch.zeros(3, dtype=torch.int32, device=device)


def _raise_on_fault(fault: torch.Tensor, capacity: int) -> None:
    """Raise for a fault the launch's own triple holds."""
    flag, slot, count = fault.tolist()
    if flag:
        raise RuntimeError(
            f"retained history length {count} for record slot {slot} "
            f"is outside valid range [0, {capacity}]"
        )


def _check_descriptors(descriptors) -> int:
    """Validate the per-layer descriptor table and return its layer count."""
    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != DESCRIPTOR_COLUMNS
        or descriptors.dtype != torch.uint64
        or not descriptors.is_contiguous()
    ):
        raise ValueError(
            f"retained descriptors must be contiguous UINT64 [layers, {DESCRIPTOR_COLUMNS}]"
        )
    return descriptors.shape[0]


def _check_records(records, replay_length, shape, device) -> None:
    """Validate the FP32 records and the count each record slot shares.

    shape is (record slots, layers, heads, history capacity, head_dim).
    """
    if any(x.shape != shape or x.dtype != torch.float32 for x in records):
        raise ValueError(
            "retained records must be FP32 [record slots, layers, heads, "
            "capacity, head_dim]"
        )
    if (
        replay_length.ndim != 2
        or replay_length.shape[1] != 1
        or replay_length.dtype != torch.int32
        or replay_length.device != device
    ):
        raise ValueError("replay_length must be INT32 [record slots, 1]")
    if replay_length.shape[0] != shape[0]:
        raise ValueError("replay_length must hold one count per record slot")


def materialize(
    recurrent,
    *,
    history,
    source_indices,
    recurrent_layout,
    check_fault: bool = True,
):
    """Apply accepted retained records to gathered state rows in place.

    Out-of-range counts leave rows unchanged and raise RuntimeError when
    check_fault=True (suppressed during CUDA graph capture).
    """
    slots, heads, capacity, values = history.correction.shape
    keys = history.key.shape[-1]
    expected = (values, keys) if recurrent_layout == "v_major" else (keys, values)
    if recurrent_layout not in ("v_major", "k_major"):
        raise ValueError("unsupported recurrent layout")
    rows = source_indices.numel()
    if (
        recurrent.shape != (rows, heads, *expected)
        or history.record_slots.numel() < rows
        or recurrent.dtype not in (torch.float32, torch.bfloat16)
        or source_indices.ndim != 1
        or source_indices.dtype not in (torch.int32, torch.int64)
        or source_indices.device != recurrent.device
        or history.correction.device != recurrent.device
    ):
        raise ValueError(
            "gathered recurrent state and source indices must match retained history"
        )
    if rows == 0:
        return
    kernels, options = _kernels()
    fault = _fault_record(recurrent.device, check_fault=check_fault)
    kernels.retained_materialize_kernel[(rows, heads, triton.cdiv(keys * values, 256))](
        recurrent,
        history.correction,
        history.key,
        history.decay,
        history.length,
        source_indices,
        history.record_slots,
        history.length if fault is None else fault,
        recurrent.stride(),
        history.correction.stride(),
        history.key.stride(),
        history.decay.stride(),
        history.length.stride(0),
        source_indices.stride(0),
        history.record_slots.stride(0),
        slots,
        K=keys,
        V=values,
        CAPACITY=capacity,
        V_MAJOR=recurrent_layout == "v_major",
        BLOCK=256,
        CHECK_FAULT=fault is not None,
        num_warps=4,
        **options,
    )
    if fault is not None:
        _raise_on_fault(fault, capacity)


def reset_length(length, *, write_indices, record_slots, page_count):
    """Zero the slot length of each row whose destination page lies in the pool."""
    if (
        isinstance(page_count, bool)
        or not isinstance(page_count, int)
        or page_count < 1
    ):
        raise ValueError("page_count must be a positive page-pool size")
    if (
        length.ndim != 2
        or length.shape[1] != 1
        or length.dtype != torch.int32
        or write_indices.ndim != 1
        or record_slots.ndim != 1
        or record_slots.numel() < write_indices.numel()
        or any(
            x.dtype not in (torch.int32, torch.int64) or x.device != length.device
            for x in (write_indices, record_slots)
        )
    ):
        raise ValueError(
            "length must be INT32 [slot, 1] and pages/slots integer request vectors"
        )
    if write_indices.numel() == 0:
        return
    kernels, options = _kernels()
    kernels.retained_reset_length_kernel[(triton.cdiv(write_indices.numel(), 256),)](
        length,
        write_indices,
        record_slots,
        record_slots.stride(0),
        length.shape[0],
        page_count,
        write_indices.numel(),
        length.stride(0),
        write_indices.stride(0),
        BLOCK=256,
        num_warps=4,
        **options,
    )


def batched_commit(
    *,
    descriptors,
    group_indices,
    read_indices,
    write_indices,
    accepted_length,
    query_start_loc,
    record_slots,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    replay_length,
    request_slots,
    request_stopped,
    draft_token_num,
    history_capacity,
    num_heads,
    head_dim,
    conv_width,
    activation_dtype,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Update all layers' convolution, then publish each request's count.

    Uses contiguous UINT64 ``[layers, 12]`` descriptors, ``group_indices`` into
    ``[groups, requests]`` page tables, packed ``query_start_loc``, FP32 records
    ``[slots, layers, heads, capacity, head_dim]``, and shared INT32
    ``replay_length [slots, 1]``. Acceptance clamps to
    ``[1, min(interval, draft_token_num)]``. ``request_slots`` indexes
    ``request_stopped`` (out-of-range reads as not ended) while ``record_slots``
    indexes records and counts. Launch 1 updates conv (and folds ended rows into
    their live pages); launch 2 writes each carried record slot's count once
    (``eff + acceptance``, or ``0`` if stopped).
    """
    if (
        num_heads <= 0
        or head_dim <= 0
        or conv_width != 4
        or draft_token_num <= 0
        or history_capacity < draft_token_num
    ):
        raise ValueError(
            "retained commit requires positive heads/window, positive head_dim, conv_width=4 and sufficient capacity"
        )
    types = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    if (
        activation_dtype not in (torch.bfloat16, torch.float16)
        or conv_state_dtype not in types
        or recurrent_state_dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "unsupported retained activation, convolution or recurrent dtype"
        )
    layers = _check_descriptors(descriptors)
    batch = accepted_length.numel()
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or read_indices.ndim != 2
        or read_indices.shape[1] != batch
        or write_indices.shape != read_indices.shape
        or accepted_length.shape != (batch,)
        or query_start_loc.shape != (batch + 1,)
        or record_slots.shape != (batch,)
        or request_slots.shape != (batch,)
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained commit requires layer groups, [groups, batch] pages, "
            "packed boundaries and one record and request slot per request"
        )
    if any(
        x.dtype not in (torch.int32, torch.int64)
        for x in (
            group_indices,
            read_indices,
            write_indices,
            accepted_length,
            query_start_loc,
            record_slots,
            request_slots,
        )
    ):
        raise ValueError(
            "retained routing and accepted lengths must be integer tensors"
        )
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, replay_length, shape, descriptors.device)
    if request_stopped.ndim != 1 or request_stopped.dtype != torch.bool:
        raise ValueError("request stop flags must be a bool vector")
    if any(
        x.device != descriptors.device
        for x in (
            group_indices,
            read_indices,
            write_indices,
            accepted_length,
            query_start_loc,
            record_slots,
            *records,
            request_slots,
            request_stopped,
        )
    ):
        raise ValueError("retained commit tensors must share a device")
    if not layers or not batch:
        return
    kernels, options = _kernels()
    kernels.retained_batched_conv_kernel[
        (layers, batch, triton.cdiv(3 * num_heads * head_dim, 256))
    ](
        descriptors,
        group_indices,
        read_indices,
        write_indices,
        accepted_length,
        query_start_loc,
        record_slots,
        request_slots,
        request_stopped,
        replay_length,
        read_indices.shape[0],
        *read_indices.stride(),
        *write_indices.stride(),
        accepted_length.stride(0),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        request_slots.stride(0),
        replay_length.stride(0),
        request_stopped.numel(),
        *records,
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        ACTIVATION=types[activation_dtype],
        CONV=types[conv_state_dtype],
        STATE=types[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        BLOCK=256,
        num_warps=4,
        **options,
    )
    # Every program of the first launch reads the counts this one writes.
    kernels.retained_batched_publish_kernel[(triton.cdiv(batch, 256),)](
        descriptors,
        group_indices,
        read_indices,
        write_indices,
        accepted_length,
        query_start_loc,
        record_slots,
        request_slots,
        request_stopped,
        replay_length,
        batch,
        layers,
        read_indices.shape[0],
        *read_indices.stride(),
        *write_indices.stride(),
        accepted_length.stride(0),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        request_slots.stride(0),
        replay_length.stride(0),
        request_stopped.numel(),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        BLOCK=256,
        num_warps=4,
        **options,
    )


def batched_prepare(
    *,
    descriptors,
    group_indices,
    source_indices,
    live_indices,
    query_start_loc,
    record_slots,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    replay_length,
    history_capacity,
    draft_token_num,
    num_heads,
    head_dim,
    recurrent_state_dtype,
):
    """Ready every layer's retained history for verify in one launch (read-only on counts).

    For shared count ``H``: fitting ``0 <= H <= capacity - draft_token_num``
    copies the source dense base into distinct live pages; overflowing
    ``capacity - draft_token_num < H <= capacity`` folds ``[0, H)`` into the
    live page; invalid ``H`` copies the source base with no records applied.
    Padding rows leave pages untouched.
    """
    if num_heads <= 0 or head_dim <= 0 or history_capacity <= 0:
        raise ValueError(
            "retained preparation requires positive heads, head_dim and capacity"
        )
    if not 0 < draft_token_num <= history_capacity:
        raise ValueError(
            "retained preparation requires a verify window within the capacity"
        )
    states = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
    if recurrent_state_dtype not in states:
        raise ValueError("unsupported retained recurrent state dtype")
    layers = _check_descriptors(descriptors)
    batch = record_slots.numel()
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or source_indices.ndim != 2
        or source_indices.shape[0] < 1
        or source_indices.shape[1] != batch
        or live_indices.shape != source_indices.shape
        or query_start_loc.shape != (batch + 1,)
        or record_slots.shape != (batch,)
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained preparation requires layer groups, [groups, batch] source "
            "and live pages, packed boundaries and one record slot per request"
        )
    routing = (group_indices, source_indices, live_indices, query_start_loc)
    if any(x.dtype not in (torch.int32, torch.int64) for x in (*routing, record_slots)):
        raise ValueError("retained routing must be integer tensors")
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, replay_length, shape, descriptors.device)
    if any(x.device != descriptors.device for x in (*routing, record_slots, *records)):
        raise ValueError("retained preparation tensors must share a device")
    if not layers or not batch:
        return
    # Both vendors share this Triton kernel.
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    keys = triton.next_power_of_2(head_dim)
    # Split a request's heads over about 16 programs per SM, so every SM keeps
    # loads in flight when few requests fold (a batch-1 fold of 69 layers takes
    # 52 us on GB300, 70 us at 2 programs per SM); a large batch keeps one
    # program per request so rows that do not fold cost one early exit each.
    splits = min(
        num_heads,
        max(1, triton.cdiv(16 * current_platform().sm_count, layers * batch)),
    )
    retained.retained_batched_prepare_kernel[(layers, batch, splits)](
        descriptors,
        group_indices,
        source_indices,
        live_indices,
        query_start_loc,
        record_slots,
        replay_length,
        *records,
        source_indices.shape[0],
        *source_indices.stride(),
        *live_indices.stride(),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        replay_length.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        KEYS=keys,
        ROWS=min(triton.next_power_of_2(head_dim), max(1, 2048 // keys)),
        num_warps=4,
    )


def batched_materialize(
    *,
    descriptors,
    group_indices,
    group_starts,
    pages,
    record_slots,
    max_group_rows,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    replay_length,
    history_capacity,
    num_heads,
    head_dim,
    recurrent_state_dtype,
    check_fault: bool = True,
    fault_record: torch.Tensor | None = None,
):
    """Fold every layer's retracted victim records in place in one CSR launch.

    ``group_starts`` (length ``groups + 1``) slices 1D ``pages`` and
    ``record_slots`` per group. Out-of-range counts leave state unchanged and
    raise RuntimeError when ``check_fault=True`` (suppressed during CUDA graph
    capture), recording into optional caller-zeroed INT32 ``(3,)``
    ``fault_record`` when provided.
    """
    if num_heads <= 0 or head_dim <= 0 or history_capacity <= 0:
        raise ValueError(
            "retained materialization requires positive heads, head_dim and capacity"
        )
    if (
        isinstance(max_group_rows, bool)
        or not isinstance(max_group_rows, int)
        or max_group_rows < 0
    ):
        raise ValueError("max_group_rows must be a non-negative integer")
    if current_platform().is_amd:
        from tokenspeed_kernel_amd._triton import gl

        states = {torch.bfloat16: gl.bfloat16, torch.float32: gl.float32}
    else:
        states = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
    if recurrent_state_dtype not in states:
        raise ValueError("unsupported retained recurrent state dtype")
    layers = _check_descriptors(descriptors)
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or group_starts.ndim != 1
        or group_starts.numel() < 2
        or pages.ndim != 1
        or record_slots.shape != pages.shape
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained materialization requires layer groups, CSR group_starts, "
            "matching 1D pages and record_slots, and positive record_slot_count"
        )
    routing = (group_indices, group_starts, pages, record_slots)
    if any(x.dtype not in (torch.int32, torch.int64) for x in routing):
        raise ValueError("retained materialization routing must be integer tensors")
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, replay_length, shape, descriptors.device)
    if any(x.device != descriptors.device for x in (*routing, *records)):
        raise ValueError("retained materialization tensors must share a device")
    empty = not layers or max_group_rows == 0 or pages.numel() == 0
    fault = _fault_record(
        descriptors.device,
        check_fault=check_fault and not empty,
        fault_record=fault_record,
    )
    if empty:
        return
    kernels, options = _kernels()
    group_count = group_starts.numel() - 1
    splits = min(
        num_heads,
        max(1, triton.cdiv(16 * current_platform().sm_count, layers * max_group_rows)),
    )
    if current_platform().is_amd:
        tile_kwargs = {"BLOCK": 256, **options}
    else:
        keys = triton.next_power_of_2(head_dim)
        tile_kwargs = {
            "KEYS": keys,
            "ROWS": min(keys, max(1, 2048 // keys)),
        }
    kernels.retained_batched_materialize_kernel[(layers, max_group_rows, splits)](
        descriptors,
        group_indices,
        group_starts,
        pages,
        record_slots,
        replay_length,
        *records,
        replay_length if fault is None else fault,
        group_count,
        group_starts.stride(0),
        pages.stride(0),
        record_slots.stride(0),
        record_slot_count,
        replay_length.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        CHECK_FAULT=fault is not None,
        num_warps=4,
        **tile_kwargs,
    )
    if fault is not None:
        _raise_on_fault(fault, history_capacity)
