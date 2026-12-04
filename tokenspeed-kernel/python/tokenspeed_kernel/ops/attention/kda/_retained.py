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

# Request rows a commit program publishes, and the end programs' row and
# channel block.
_COMMIT_BLOCK = 256
# At most this many end programs per layer share an ended request's heads.
_END_SPLITS = 16


def _kernels():
    if current_platform().is_amd:
        from tokenspeed_kernel_amd.ops import _kda_records

        return _kda_records, {"WAVE": 64 if current_platform().is_cdna4 else 32}
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    return retained, {}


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


def _check_replay_state(replay_state, *, slots, device):
    # Launches write each slot's row independently, so rows must not share
    # elements: a row pitch of at least the two columns (no expanded or
    # overlapping rows).
    if (
        replay_state.shape != (slots, 2)
        or replay_state.stride(1) != 1
        or (slots > 1 and replay_state.stride(0) < 2)
        or replay_state.dtype != torch.int32
        or replay_state.device != device
    ):
        raise ValueError(
            "replay_state must be INT32 [record slots, 2] (count, ring state) "
            "with adjacent columns and disjoint rows"
        )


def _check_records(records, replay_state, shape, device) -> None:
    """Validate the FP32 records and the replay state each record slot shares.

    shape is (record slots, layers, heads, history capacity, head_dim).
    """
    if any(x.shape != shape or x.dtype != torch.float32 for x in records):
        raise ValueError(
            "retained records must be FP32 [record slots, layers, heads, "
            "capacity, head_dim]"
        )
    _check_replay_state(replay_state, slots=shape[0], device=device)


def _byte_span(tensor):
    """The [first, last) addresses a non-empty tensor's elements lie within."""
    first = tensor.data_ptr()
    reach = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return first, first + (reach + 1) * tensor.element_size()


def _check_separate_replay(replay_state, snapshot):
    """Reject a snapshot that shares an element with the replay state.

    The prepare reads replay_state while it writes the snapshot; the
    commit's publish programs write replay_state while its end programs
    read the snapshot. Disjoint views of one allocation are allowed,
    including a snapshot in the padding between strided replay rows.
    Callers check both layouts first (_check_replay_state,
    _check_snapshot): the snapshot is contiguous, so its bytes are one
    interval, and replay_state's are its rows, each of adjacent elements,
    at a pitch of at least a row when there are several.
    """
    if replay_state.numel() == 0 or snapshot.numel() == 0:
        return
    state_first, state_last = _byte_span(replay_state)
    snapshot_first, snapshot_last = _byte_span(snapshot)
    if snapshot_last <= state_first or state_last <= snapshot_first:
        return
    # The spans meet. Row i holds [state_first + i * pitch, + row), and it
    # meets the snapshot exactly when first <= i <= last below.
    rows = replay_state.shape[0]
    row = replay_state.shape[1] * replay_state.element_size()
    pitch = replay_state.stride(0) * replay_state.element_size()
    if rows > 1 and pitch >= row:
        first = max(0, (snapshot_first - state_first - row + pitch) // pitch)
        last = min(rows - 1, (snapshot_last - state_first - 1) // pitch)
        if first > last:
            return
    raise ValueError("replay_state and replay_snapshot must not share memory")


def _check_snapshot(snapshot, *, batch, device):
    if (
        snapshot.shape != (batch, 2)
        or not snapshot.is_contiguous()
        or snapshot.dtype != torch.int32
        or snapshot.device != device
    ):
        raise ValueError(
            "replay_snapshot must be contiguous INT32 [requests, 2] "
            "(applied count, ring head)"
        )


def materialize(
    recurrent,
    *,
    history,
    source_indices,
    recurrent_layout,
    conv_pool=None,
    preconv=None,
    ring_state=None,
):
    """Apply accepted retained records and seeded ring taps to gathered state.

    Out-of-range counts leave recurrent rows unchanged; seeded ring rows still
    materialize their last three inputs into the live page's convolution state.
    When ``conv_pool``, ``preconv``, and ``ring_state`` are all omitted, only
    the recurrent state is materialized.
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
    conv_args = (conv_pool, preconv, ring_state)
    with_conv = any(x is not None for x in conv_args)
    if with_conv and (
        any(x is None for x in conv_args)
        or preconv.ndim != 3
        or preconv.shape[0] != slots
        or preconv.shape[1] <= 3
        or preconv.stride(2) != 1
        or conv_pool.ndim != 3
        or conv_pool.shape[1:] != (preconv.shape[2], 3)
        or conv_pool.dtype != preconv.dtype
        or ring_state.shape != (slots, 1)
        or ring_state.dtype != torch.int32
        or any(x.device != recurrent.device for x in conv_args)
    ):
        raise ValueError(
            "convolution pool [pages, channels, 3], pre-convolution ring "
            "[record slots, window + 3, channels] and INT32 [record slots, 1] "
            "ring state must match the retained history"
        )
    if rows == 0:
        return
    kernels, options = _kernels()
    kernels.retained_materialize_kernel[(rows, heads, triton.cdiv(keys * values, 256))](
        recurrent,
        history.correction,
        history.key,
        history.decay,
        history.length,
        source_indices,
        history.record_slots,
        recurrent.stride(),
        history.correction.stride(),
        history.key.stride(),
        history.decay.stride(),
        history.length.stride(0),
        source_indices.stride(0),
        history.record_slots.stride(0),
        slots,
        conv_pool if with_conv else recurrent,
        preconv if with_conv else recurrent,
        ring_state if with_conv else history.length,
        history.live_state_indices,
        history.live_state_indices.stride(0),
        conv_pool.shape[0] if with_conv else 0,
        conv_pool.stride() if with_conv else (0, 0, 0),
        preconv.stride(0) if with_conv else 0,
        preconv.stride(1) if with_conv else 0,
        ring_state.stride(0) if with_conv else 0,
        K=keys,
        V=values,
        CAPACITY=capacity,
        V_MAJOR=recurrent_layout == "v_major",
        CHANNELS=preconv.shape[2] if with_conv else 0,
        WINDOW=(preconv.shape[1] - 3) if with_conv else 1,
        BLOCK=256,
        num_warps=4,
        **options,
    )


def reset_length(replay_state, *, write_indices, record_slots, page_count):
    """Zero the count and ring state of each row whose destination page lies in the pool."""
    if (
        isinstance(page_count, bool)
        or not isinstance(page_count, int)
        or page_count < 1
    ):
        raise ValueError("page_count must be a positive page-pool size")
    _check_replay_state(
        replay_state, slots=replay_state.shape[0], device=replay_state.device
    )
    if (
        write_indices.ndim != 1
        or record_slots.ndim != 1
        or record_slots.numel() < write_indices.numel()
        or any(
            x.dtype not in (torch.int32, torch.int64) or x.device != replay_state.device
            for x in (write_indices, record_slots)
        )
    ):
        raise ValueError("pages and slots must be integer request vectors")
    if write_indices.numel() == 0:
        return
    kernels, options = _kernels()
    kernels.retained_reset_length_kernel[(triton.cdiv(write_indices.numel(), 256),)](
        replay_state,
        write_indices,
        record_slots,
        record_slots.stride(0),
        replay_state.shape[0],
        page_count,
        write_indices.numel(),
        replay_state.stride(0),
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
    replay_state,
    replay_snapshot,
    request_slots,
    request_stopped,
    draft_token_num,
    history_capacity,
    num_heads,
    head_dim,
    conv_width,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Publish each request's count and ring state and materialize ended requests, in one launch.

    Uses contiguous UINT64 ``[layers, 13]`` descriptors, ``group_indices`` into
    ``[groups, requests]`` page tables, packed ``query_start_loc``, FP32 records
    ``[slots, layers, heads, capacity, head_dim]``, shared INT32
    ``replay_state [slots, 2]`` and the prepare's ``replay_snapshot [requests, 2]``.
    Acceptance clamps to ``[1, min(interval, draft_token_num)]``.
    ``request_slots`` indexes ``request_stopped`` (out-of-range reads as not
    ended) while ``record_slots`` indexes records, rings and replay state.
    Publish programs write each carried record slot's ``(count, ring_state)``
    once (or ``(0, 0)`` if stopped); end programs materialize each ended
    request's ring taps and accepted records into its live page.
    """
    if (
        num_heads <= 0
        or head_dim <= 0
        or conv_width != 4
        or draft_token_num <= 0
        or history_capacity < draft_token_num
    ):
        raise ValueError("unsupported retained commit geometry")
    types = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    if current_platform().is_amd:
        from tokenspeed_kernel_amd._triton import gl

        types = {
            torch.bfloat16: gl.bfloat16,
            torch.float16: gl.float16,
            torch.float32: gl.float32,
        }
    if conv_state_dtype not in types or recurrent_state_dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("unsupported retained convolution or recurrent state dtype")
    layers = _check_descriptors(descriptors)
    batch = accepted_length.numel()
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or read_indices.ndim != 2
        or read_indices.shape[0] < 1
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
    _check_records(records, replay_state, shape, descriptors.device)
    _check_snapshot(replay_snapshot, batch=batch, device=descriptors.device)
    _check_separate_replay(replay_state, replay_snapshot)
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
            request_slots,
            *records,
            request_stopped,
        )
    ):
        raise ValueError("retained commit tensors must share a device")
    if not layers or not batch:
        return
    kernels, options = _kernels()
    # Publish programs first, then SPLITS end programs per layer: each loads
    # the stop flags of the batch and materializes its share (heads h with
    # h % SPLITS == split, and a channel slice) of the requests that ended.
    splits = min(num_heads, _END_SPLITS)
    kernels.retained_batched_commit_kernel[
        (triton.cdiv(batch, _COMMIT_BLOCK) + layers * splits,)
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
        replay_snapshot,
        replay_state,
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
        replay_state.stride(0),
        request_stopped.numel(),
        request_stopped.stride(0),
        *records,
        *(x.stride() for x in records),
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=types[conv_state_dtype],
        STATE=types[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        SPLITS=splits,
        # Model-fixed bounds of the group and layer counts.
        GROUPS=triton.next_power_of_2(read_indices.shape[0]),
        LAYERS=triton.next_power_of_2(layers),
        BLOCK=_COMMIT_BLOCK,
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
    replay_state,
    replay_snapshot,
    history_capacity,
    draft_token_num,
    num_heads,
    head_dim,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Ready every layer's retained history and ring for a verify forward in one launch.

    For shared ``replay_state`` ``(H, ring_state)``: fitting
    ``0 <= H <= capacity - draft_token_num`` copies the source dense base into
    distinct live pages; overflowing ``capacity - draft_token_num < H <= capacity``
    folds ``[0, H)`` into the live page; invalid ``H`` copies the source base
    with no records applied. A slot with ``ring_state == 0`` seeds ring rows
    ``0..2`` of every layer from its source page's convolution taps.
    ``replay_snapshot`` receives each row's applied count and ring head.
    Padding rows leave pages and ring rows untouched.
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
    convs = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    if recurrent_state_dtype not in states or conv_state_dtype not in convs:
        raise ValueError("unsupported retained convolution or recurrent state dtype")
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
    _check_records(records, replay_state, shape, descriptors.device)
    _check_snapshot(replay_snapshot, batch=batch, device=descriptors.device)
    _check_separate_replay(replay_state, replay_snapshot)
    if any(x.device != descriptors.device for x in (*routing, record_slots, *records)):
        raise ValueError("retained preparation tensors must share a device")
    if not layers or not batch:
        return
    # Both vendors share this Triton kernel.
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    keys = triton.next_power_of_2(head_dim)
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
        replay_state,
        replay_snapshot,
        *records,
        source_indices.shape[0],
        *source_indices.stride(),
        *live_indices.stride(),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        replay_state.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=convs[conv_state_dtype],
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        KEYS=keys,
        ROWS=min(triton.next_power_of_2(head_dim), max(1, 2048 // keys)),
        SEED_BLOCK=512,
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
    replay_state,
    draft_token_num,
    history_capacity,
    num_heads,
    head_dim,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Fold every layer's retracted victim records and seeded ring taps in place.

    ``group_starts`` (length ``groups + 1``) slices 1D ``pages`` and
    ``record_slots`` per group. For each listed victim row, a seeded ring
    writes its last three inputs into ``conv[page]`` (even if the record count
    is 0), and in-range counts fold into ``state[page]``.
    """
    if num_heads <= 0 or head_dim <= 0 or history_capacity <= 0:
        raise ValueError(
            "retained materialization requires positive heads, head_dim and capacity"
        )
    if not 0 < draft_token_num <= history_capacity:
        raise ValueError(
            "retained materialization requires a verify window within the capacity"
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
        convs = {
            torch.bfloat16: gl.bfloat16,
            torch.float16: gl.float16,
            torch.float32: gl.float32,
        }
    else:
        states = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
        convs = {
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
        }
    if recurrent_state_dtype not in states or conv_state_dtype not in convs:
        raise ValueError("unsupported retained convolution or recurrent state dtype")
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
    _check_records(records, replay_state, shape, descriptors.device)
    if any(x.device != descriptors.device for x in (*routing, *records)):
        raise ValueError("retained materialization tensors must share a device")
    if not layers or max_group_rows == 0 or pages.numel() == 0:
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
            "CONV_BLOCK": 256,
        }
    kernels.retained_batched_materialize_kernel[(layers, max_group_rows, splits)](
        descriptors,
        group_indices,
        group_starts,
        pages,
        record_slots,
        replay_state,
        *records,
        group_count,
        group_starts.stride(0),
        pages.stride(0),
        record_slots.stride(0),
        record_slot_count,
        replay_state.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=convs[conv_state_dtype],
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        num_warps=4,
        **tile_kwargs,
    )
