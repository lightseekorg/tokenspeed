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

"""Gluon helpers for request-owned KDA records and their accepted counts."""

from tokenspeed_kernel_amd._triton import gl, gluon

# Row width of the batched retained commit descriptors: the QKV and
# convolution fields, then the v-major recurrent state pointer and strides.
_DESCRIPTOR_COLUMNS = gl.constexpr(12)
_QKV = gl.constexpr(0)
_CONV = gl.constexpr(1)
_PAGES = gl.constexpr(2)
_QKV_ROW_STRIDE = gl.constexpr(3)
_CONV_PAGE_STRIDE = gl.constexpr(4)
_CONV_CHANNEL_STRIDE = gl.constexpr(5)
_CONV_TAP_STRIDE = gl.constexpr(6)
_STATE = gl.constexpr(7)
_STATE_PAGE_STRIDE = gl.constexpr(8)
_STATE_HEAD_STRIDE = gl.constexpr(9)
_STATE_VALUE_STRIDE = gl.constexpr(10)
_STATE_KEY_STRIDE = gl.constexpr(11)
_FOLD_RECORDS = gl.constexpr(8)


def kda_records_launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def kda_retained_panel(
    running,
    correction,
    key,
    decay,
    slot,
    head,
    length,
    u_slot,
    u_head,
    u_pos,
    u_channel,
    k_slot,
    k_head,
    k_pos,
    k_channel,
    d_slot,
    d_head,
    d_pos,
    d_channel,
    values,
    keys,
    first=0,
):
    """Reconstruct one owned [value, key] panel from accepted FP32 records.

    Records before ``first`` must already be applied to ``running``.
    """
    slot = slot.to(gl.int64)
    head = head.to(gl.int64)
    values = values.to(gl.int64)
    keys = keys.to(gl.int64)
    for position in range(first, length):
        history_position = position.to(gl.int64)
        u = gl.load(
            correction
            + slot * u_slot
            + head * u_head
            + history_position * u_pos
            + values * u_channel
        )
        k = gl.load(
            key
            + slot * k_slot
            + head * k_head
            + history_position * k_pos
            + keys * k_channel
        )
        d = gl.load(
            decay
            + slot * d_slot
            + head * d_head
            + history_position * d_pos
            + keys * d_channel
        )
        running = running * d[None, :] + u[:, None] * k[None, :]
    return running


def validate_kda_retained_verify(
    mixed,
    original,
    weights,
    conv,
    raw_g,
    f_a,
    f_b,
    beta,
    a_log,
    bias,
    state,
    reads,
    starts,
    correction,
    key,
    decay,
    length,
    live,
    record_slots,
    heads,
    dim,
    window,
):
    """Validate producer/request correspondence for pointer-only AMD launchers."""
    import torch

    batch, tokens = reads.numel(), mixed.shape[0]
    if (
        dim != 128
        or window <= 0
        or window > correction.shape[2]
        or tokens > batch * window
    ):
        raise ValueError("retained KDA requires D=128 and a bounded candidate window")
    if mixed.shape != (tokens, 3 * heads * dim) or beta.shape != (tokens, heads):
        raise ValueError("retained KDA producer geometry does not match heads")
    if raw_g is None:
        if (
            f_a is None
            or f_b is None
            or f_a.shape != (tokens, dim)
            or f_b.shape != (heads * dim, dim)
            or not f_b.is_contiguous()
        ):
            raise ValueError("retained KDA requires both gate projection inputs")
        gate_inputs = (f_a, f_b)
    else:
        if f_a is not None or f_b is not None or raw_g.shape != (tokens, heads * dim):
            raise ValueError("retained KDA raw gate excludes projection inputs")
        gate_inputs = (raw_g,)
    if mixed.dtype not in (torch.bfloat16, torch.float16) or any(
        x.dtype != mixed.dtype or x.stride(-1) != 1 for x in (*gate_inputs, beta, mixed)
    ):
        raise ValueError(
            "retained KDA producers require matching activation dtype and contiguous channels"
        )
    if (
        weights.shape != (3 * heads * dim, 4)
        or conv.shape != (state.shape[0], 3 * heads * dim, 3)
        or conv.stride()[1:] != (3, 1)
        or state.stride()[1:] != (dim * dim, dim, 1)
    ):
        raise ValueError("retained KDA requires four-tap convolution and V-major state")
    if (
        a_log.shape != (heads,)
        or bias.numel() != heads * dim
        or any(x.dtype != torch.float32 or not x.is_contiguous() for x in (a_log, bias))
    ):
        raise ValueError("retained KDA gate parameters must be contiguous FP32")
    if (
        reads.shape != (batch,)
        or live.shape != (batch,)
        or record_slots.shape != (batch,)
        or starts.shape != (batch + 1,)
    ):
        raise ValueError("retained KDA request indices must match query boundaries")
    tensors = (
        weights,
        conv,
        *gate_inputs,
        beta,
        a_log,
        bias,
        state,
        reads,
        starts,
        correction,
        key,
        decay,
        length,
        live,
        record_slots,
    )
    if original is not None:
        if (
            original.shape != mixed.shape
            or original.dtype != mixed.dtype
            or original.stride(-1) != 1
            or original.stride(0) < original.shape[-1]
        ):
            raise ValueError("Original QKV destination must match the input rows")
        destination = original.untyped_storage()
        begin, end = (
            destination.data_ptr(),
            destination.data_ptr() + destination.nbytes(),
        )
        for producer in (mixed, beta, *gate_inputs):
            storage = producer.untyped_storage()
            if (
                begin < storage.data_ptr() + storage.nbytes()
                and storage.data_ptr() < end
            ):
                raise ValueError("Original QKV destination must not overlap producers")
        tensors += (original,)
    if any(x.device != mixed.device for x in tensors):
        raise ValueError("retained KDA inputs must be on the same device")


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "state_strides",
        "u_strides",
        "k_strides",
        "d_strides",
        "length_stride",
        "source_stride",
        "slot_stride",
        "slots",
    ],
)
def retained_materialize_kernel(
    state,
    u,
    key,
    decay,
    length,
    sources,
    record_slots,
    fault,
    state_strides,
    u_strides,
    k_strides,
    d_strides,
    length_stride,
    source_stride,
    slot_stride,
    slots,
    K: gl.constexpr,
    V: gl.constexpr,
    CAPACITY: gl.constexpr,
    V_MAJOR: gl.constexpr,
    BLOCK: gl.constexpr,
    CHECK_FAULT: gl.constexpr,
    WAVE: gl.constexpr,
):
    row, head = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    source = gl.load(sources + row * source_stride).to(gl.int64)
    slot = gl.load(record_slots + row * slot_stride).to(gl.int64)
    if not ((source > 0) & (slot >= 0) & (slot < slots)):
        return
    count = gl.load(length + slot * length_stride)
    if count == 0:
        return
    if count < 0 or count > CAPACITY:
        # The first fault sets the flag and records its slot and count; an
        # unchecked launch leaves fault untouched.
        if CHECK_FAULT:
            if gl.atomic_cas(fault, 0, 1, sem="relaxed", scope="gpu") == 0:
                gl.store(fault + 1, slot.to(gl.int32))
                gl.store(fault + 2, count.to(gl.int32))
        return
    offsets = gl.program_id(2) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0])
    )
    v, k = (offsets // K).to(gl.int64), (offsets % K).to(gl.int64)
    if V_MAJOR:
        ptr = (
            state
            + row * state_strides[0]
            + head * state_strides[1]
            + v * state_strides[2]
            + k * state_strides[3]
        )
    else:
        ptr = (
            state
            + row * state_strides[0]
            + head * state_strides[1]
            + k * state_strides[2]
            + v * state_strides[3]
        )
    mask = v < V
    value = gl.load(ptr, mask=mask, other=0).to(gl.float32)
    for token in range(count):
        uv = gl.load(
            u
            + slot * u_strides[0]
            + head * u_strides[1]
            + token * u_strides[2]
            + v * u_strides[3],
            mask=mask,
            other=0,
        )
        kv = gl.load(
            key
            + slot * k_strides[0]
            + head * k_strides[1]
            + token * k_strides[2]
            + k * k_strides[3],
            mask=mask,
            other=0,
        )
        dv = gl.load(
            decay
            + slot * d_strides[0]
            + head * d_strides[1]
            + token * d_strides[2]
            + k * d_strides[3],
            mask=mask,
            other=0,
        )
        value = value * dv + uv * kv
    gl.store(ptr, value.to(state.dtype.element_ty), mask=mask)


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "rows",
        "length_stride",
        "index_stride",
        "slot_stride",
        "slot_count",
        "pages",
    ],
)
def retained_reset_length_kernel(
    length,
    indices,
    record_slots,
    slot_stride,
    slot_count,
    pages,
    rows,
    length_stride,
    index_stride,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    row = gl.program_id(0).to(gl.int64) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0])
    )
    page = gl.load(indices + row * index_stride, mask=row < rows, other=0).to(gl.int64)
    slot = gl.load(record_slots + row * slot_stride, mask=row < rows, other=-1).to(
        gl.int64
    )
    # Padding rows carry a page at or below 0, or one past the pool, as the
    # materialize kernel reads them; their slots may belong to others.
    valid = (
        (row < rows) & (page > 0) & (page < pages) & (slot >= 0) & (slot < slot_count)
    )
    gl.store(
        length + slot * length_stride,
        0,
        mask=valid,
    )


@gluon.jit
def retained_batched_accept(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    replay_length,
    layer,
    row,
    group_count,
    read_group_stride,
    read_row_stride,
    write_group_stride,
    write_row_stride,
    accepted_stride,
    query_stride,
    record_slot_stride,
    record_slot_count,
    length_stride,
    CAPACITY: gl.constexpr,
    WINDOW: gl.constexpr,
):
    """One layer's checks of a request row's commit.

    ``valid`` says the layer carries the row: its group's source and live
    pages lie in the pool, the record slot is resident and the window is
    non-empty. ``old`` is the count of records the round's verify read
    before its candidates.
    """
    group = gl.load(groups + layer).to(gl.int64)
    valid = (group >= 0) & (group < group_count)
    source = gl.load(
        reads + group * read_group_stride + row * read_row_stride, mask=valid, other=0
    ).to(gl.int64)
    target = gl.load(
        writes + group * write_group_stride + row * write_row_stride,
        mask=valid,
        other=0,
    ).to(gl.int64)
    pages = gl.load(descriptors + layer * _DESCRIPTOR_COLUMNS + _PAGES).to(gl.int64)
    begin = gl.load(starts + row * query_stride).to(gl.int64)
    count = gl.load(starts + (row + 1) * query_stride).to(gl.int64) - begin
    record_slot = gl.load(record_slots + row * record_slot_stride).to(gl.int64)
    valid = (
        valid
        & (source > 0)
        & (source < pages)
        & (target > 0)
        & (target < pages)
        & (record_slot >= 0)
        & (record_slot < record_slot_count)
        & (begin >= 0)
        & (count > 0)
        & (count <= WINDOW)
    )
    take = gl.minimum(
        gl.maximum(gl.load(accepted + row * accepted_stride), 1),
        gl.minimum(count, WINDOW),
    )
    # Every layer of the request shares its slot's count. The verify read it
    # whole when it lies in [0, CAPACITY - WINDOW], else none (the prepare
    # folded the records into the live page), so old + take <= CAPACITY.
    old = gl.load(replay_length + record_slot * length_stride, mask=valid, other=0)
    old = gl.where((old < 0) | (old > CAPACITY - WINDOW), 0, old)
    return source, target, begin, take, old, valid, record_slot


@gluon.jit
def retained_fold_ended_request(
    descriptors,
    correction,
    retained_key,
    retained_decay,
    layer,
    target,
    record_slot,
    count,
    correction_strides,
    key_strides,
    decay_strides,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Fold a slot's first ``count`` records into its live page's dense state.

    The heads are split across axis 2 of the launch grid; each program
    applies the records to its heads' ``[value, key]`` planes in order.
    """
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    state = gl.load(base + _STATE).to(gl.pointer_type(STATE))
    page_stride = gl.load(base + _STATE_PAGE_STRIDE).to(gl.int64)
    head_stride = gl.load(base + _STATE_HEAD_STRIDE).to(gl.int64)
    value_stride = gl.load(base + _STATE_VALUE_STRIDE).to(gl.int64)
    key_stride = gl.load(base + _STATE_KEY_STRIDE).to(gl.int64)
    u = correction + record_slot * correction_strides[0] + layer * correction_strides[1]
    k = retained_key + record_slot * key_strides[0] + layer * key_strides[1]
    d = retained_decay + record_slot * decay_strides[0] + layer * decay_strides[1]
    page = state + target * page_stride
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    for head in range(gl.program_id(2), HEADS, gl.num_programs(2)):
        for start in range(0, DIM * DIM, BLOCK):
            offsets = start + lanes
            v, c = (offsets // DIM).to(gl.int64), (offsets % DIM).to(gl.int64)
            mask = v < DIM
            ptr = page + head * head_stride + v * value_stride + c * key_stride
            value = gl.load(ptr, mask=mask, other=0).to(gl.float32)
            for token in range(count):
                uv = gl.load(
                    u
                    + head * correction_strides[2]
                    + token * correction_strides[3]
                    + v * correction_strides[4],
                    mask=mask,
                    other=0,
                )
                kv = gl.load(
                    k
                    + head * key_strides[2]
                    + token * key_strides[3]
                    + c * key_strides[4],
                    mask=mask,
                    other=0,
                )
                dv = gl.load(
                    d
                    + head * decay_strides[2]
                    + token * decay_strides[3]
                    + c * decay_strides[4],
                    mask=mask,
                    other=0,
                )
                value = value * dv + uv * kv
            gl.store(ptr, value.to(STATE), mask=mask)


# Triton specializes each element of a tuple argument whatever
# do_not_specialize lists, so a stride that follows the batch size -- the row
# stride of a [groups, batch] page table -- is a scalar here. The tuples left
# (records) hold strides fixed by their storage layout.
_BATCHED_RUNTIME_ARGUMENTS = [
    "group_count",
    "read_group_stride",
    "read_row_stride",
    "write_group_stride",
    "write_row_stride",
    "accepted_stride",
    "query_stride",
    "record_slot_stride",
    "record_slot_count",
    "request_slot_stride",
    "length_stride",
    "stopped_count",
]


# A mixed forward's decode rows follow its extend rows, so request_slots may
# start at any element.
@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=_BATCHED_RUNTIME_ARGUMENTS,
    do_not_specialize_on_alignment=["request_slots"],
)
def retained_batched_conv_kernel(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    request_slots,
    request_stopped,
    replay_length,
    group_count,
    read_group_stride,
    read_row_stride,
    write_group_stride,
    write_row_stride,
    accepted_stride,
    query_stride,
    record_slot_stride,
    record_slot_count,
    request_slot_stride,
    length_stride,
    stopped_count,
    correction,
    retained_key,
    retained_decay,
    correction_strides,
    key_strides,
    decay_strides,
    CAPACITY: gl.constexpr,
    WINDOW: gl.constexpr,
    CHANNELS: gl.constexpr,
    ACTIVATION: gl.constexpr,
    CONV: gl.constexpr,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    layer, row = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    source, target, begin, take, old, valid, record_slot = retained_batched_accept(
        descriptors,
        groups,
        reads,
        writes,
        accepted,
        starts,
        record_slots,
        replay_length,
        layer,
        row,
        group_count,
        read_group_stride,
        read_row_stride,
        write_group_stride,
        write_row_stride,
        accepted_stride,
        query_stride,
        record_slot_stride,
        record_slot_count,
        length_stride,
        CAPACITY,
        WINDOW,
    )
    # Stop flags are per request row, records and counts per record slot.
    # Issued ahead of the window so its latency overlaps the window's loads.
    request_slot = gl.load(request_slots + row * request_slot_stride).to(gl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    original = gl.load(base + _QKV).to(gl.pointer_type(ACTIVATION))
    conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
    qkv_stride = gl.load(base + _QKV_ROW_STRIDE).to(gl.int64)
    conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
    channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
    tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
    channel = (
        gl.program_id(2) * BLOCK
        + gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    ).to(gl.int64)
    mask = (channel < CHANNELS) & valid
    ptr = conv + source * conv_stride + channel * channel_stride
    h0 = gl.load(ptr, mask=mask, other=0)
    h1 = gl.load(ptr + tap_stride, mask=mask, other=0)
    h2 = gl.load(ptr + 2 * tap_stride, mask=mask, other=0)
    for token in gl.static_range(WINDOW):
        x = gl.load(
            original + (begin + token) * qkv_stride + channel,
            mask=mask & (token < take),
            other=0,
        ).to(CONV)
        h0 = gl.where(token < take, h1, h0)
        h1 = gl.where(token < take, h2, h1)
        h2 = gl.where(token < take, x, h2)
    # Reject only after the window loads, which ``valid`` masks off for a
    # rejected row: a store ahead of them, even on the rejecting branch, makes
    # LLVM AMDGPU fetch the uniform descriptor fields with vector instead of
    # scalar loads, an extra memory round trip in every program.
    if not valid:
        return
    ptr = conv + target * conv_stride + channel * channel_stride
    gl.store(ptr, h0, mask=mask)
    gl.store(ptr + tap_stride, h1, mask=mask)
    gl.store(ptr + 2 * tap_stride, h2, mask=mask)
    # The request ended in this forward: its live page becomes a dense
    # checkpoint others may read. The publish launch clears the count after
    # every program of this one has folded its heads. A request row outside
    # the stop flags reads as not ended.
    if gl.load(
        request_stopped + request_slot,
        mask=(request_slot >= 0) & (request_slot < stopped_count),
        other=0,
    ):
        retained_fold_ended_request(
            descriptors,
            correction,
            retained_key,
            retained_decay,
            layer,
            target,
            record_slot,
            (old + take).to(gl.int32),
            correction_strides,
            key_strides,
            decay_strides,
            STATE,
            HEADS,
            DIM,
            BLOCK,
            WAVE,
        )


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "batch",
        "layers",
        "group_count",
        "read_group_stride",
        "read_row_stride",
        "write_group_stride",
        "write_row_stride",
        "accepted_stride",
        "query_stride",
        "record_slot_stride",
        "record_slot_count",
        "request_slot_stride",
        "length_stride",
        "stopped_count",
    ],
    # A mixed forward's decode rows follow its extend rows in the request rows.
    do_not_specialize_on_alignment=["request_slots"],
)
def retained_batched_publish_kernel(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    request_slots,
    request_stopped,
    replay_length,
    batch,
    layers,
    group_count,
    read_group_stride,
    read_row_stride,
    write_group_stride,
    write_row_stride,
    accepted_stride,
    query_stride,
    record_slot_stride,
    record_slot_count,
    request_slot_stride,
    length_stride,
    stopped_count,
    CAPACITY: gl.constexpr,
    WINDOW: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Publish each carried row's shared count once after the conv launch.

    Sets ``replay_length[record_slot]`` to ``eff + take`` (or ``0`` when
    ``request_stopped[request_slot]`` is set); uncarried rows stay untouched.
    """
    layout: gl.constexpr = gl.BlockedLayout([1], [WAVE], [4], [0])
    lanes = gl.arange(0, BLOCK, layout=layout)
    row = gl.program_id(0).to(gl.int64) * BLOCK + lanes
    in_batch = row < batch
    # Every layer shares the State pool's page count.
    pages = gl.load(descriptors + _PAGES).to(gl.int64)
    # Issued ahead of the group loop: their latency overlaps the page loads'.
    begin = gl.load(starts + row * query_stride, mask=in_batch, other=0).to(gl.int64)
    count = (
        gl.load(starts + (row + 1) * query_stride, mask=in_batch, other=0).to(gl.int64)
        - begin
    )
    record_slot = gl.load(
        record_slots + row * record_slot_stride, mask=in_batch, other=-1
    ).to(gl.int64)
    request_slot = gl.load(
        request_slots + row * request_slot_stride, mask=in_batch, other=-1
    ).to(gl.int64)
    paged = gl.zeros([BLOCK], gl.int32, layout)
    for group in range(group_count):
        source = gl.load(
            reads + group.to(gl.int64) * read_group_stride + row * read_row_stride,
            mask=in_batch,
            other=0,
        ).to(gl.int64)
        target = gl.load(
            writes + group.to(gl.int64) * write_group_stride + row * write_row_stride,
            mask=in_batch,
            other=0,
        ).to(gl.int64)
        # A group carries rows only when a launched layer lists it; the page
        # loads above do not wait for this check.
        hits = gl.zeros([BLOCK], gl.int32, layout)
        for first in range(0, layers, BLOCK):
            hits += (
                gl.load(groups + first + lanes, mask=first + lanes < layers, other=-1)
                == group
            ).to(gl.int32)
        paged += (
            (gl.max(hits, 0) > 0)
            & (source > 0)
            & (source < pages)
            & (target > 0)
            & (target < pages)
        ).to(gl.int32)
    carried = (
        in_batch
        & (paged > 0)
        & (record_slot >= 0)
        & (record_slot < record_slot_count)
        & (begin >= 0)
        & (count > 0)
        & (count <= WINDOW)
    )
    take = gl.minimum(
        gl.maximum(
            gl.load(accepted + row * accepted_stride, mask=carried, other=0),
            1,
        ),
        gl.minimum(count, WINDOW),
    )
    old = gl.load(replay_length + record_slot * length_stride, mask=carried, other=0)
    old = gl.where((old < 0) | (old > CAPACITY - WINDOW), 0, old)
    stopped = gl.load(
        request_stopped + request_slot,
        mask=carried & (request_slot >= 0) & (request_slot < stopped_count),
        other=0,
    )
    gl.store(
        replay_length + record_slot * length_stride,
        gl.where(stopped, 0, old + take).to(gl.int32),
        mask=carried,
    )


_MATERIALIZE_RUNTIME_ARGUMENTS = [
    "group_count",
    "group_start_stride",
    "page_stride",
    "record_slot_stride",
    "record_slot_count",
    "length_stride",
]


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=_MATERIALIZE_RUNTIME_ARGUMENTS,
)
def retained_batched_materialize_kernel(
    descriptors,
    groups,
    group_starts,
    pages,
    record_slots,
    replay_length,
    correction,
    retained_key,
    retained_decay,
    fault,
    group_count,
    group_start_stride,
    page_stride,
    record_slot_stride,
    record_slot_count,
    length_stride,
    correction_strides,
    key_strides,
    decay_strides,
    CAPACITY: gl.constexpr,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    CHECK_FAULT: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Fold CSR-grouped retracted victim records into ``state[page]`` in place.

    Counts outside ``[0, CAPACITY]`` leave state untouched and, when
    ``CHECK_FAULT`` is enabled, record the first ``(slot, count)`` via CAS.
    """
    layer, local_row = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    pages_cap = gl.load(base + _PAGES).to(gl.int64)
    group = gl.load(groups + layer).to(gl.int64)
    listed = (group >= 0) & (group < group_count)
    g_begin = gl.load(
        group_starts + group * group_start_stride, mask=listed, other=0
    ).to(gl.int64)
    g_end = gl.load(
        group_starts + (group + 1) * group_start_stride, mask=listed, other=0
    ).to(gl.int64)
    if not (listed & (local_row < g_end - g_begin)):
        return
    idx = g_begin + local_row
    page = gl.load(pages + idx * page_stride).to(gl.int64)
    slot = gl.load(record_slots + idx * record_slot_stride).to(gl.int64)
    if not ((page > 0) & (page < pages_cap) & (slot >= 0) & (slot < record_slot_count)):
        return
    count = gl.load(replay_length + slot * length_stride)
    if count == 0:
        return
    if count < 0 or count > CAPACITY:
        # The first fault sets the flag and records its slot and count; an
        # unchecked launch leaves fault untouched.
        if CHECK_FAULT:
            if gl.atomic_cas(fault, 0, 1, sem="relaxed", scope="gpu") == 0:
                gl.store(fault + 1, slot.to(gl.int32))
                gl.store(fault + 2, count.to(gl.int32))
        return
    # A no-op at run time: the fault check returned for counts past CAPACITY,
    # but the compiler does not carry that bound past the branch, so this
    # minimum is what bounds the fold loop's trip count by CAPACITY.
    count = gl.minimum(count, CAPACITY)
    state = gl.load(base + _STATE).to(gl.pointer_type(STATE))
    state_page_stride = gl.load(base + _STATE_PAGE_STRIDE).to(gl.int64)
    head_stride = gl.load(base + _STATE_HEAD_STRIDE).to(gl.int64)
    value_stride = gl.load(base + _STATE_VALUE_STRIDE).to(gl.int64)
    key_stride = gl.load(base + _STATE_KEY_STRIDE).to(gl.int64)
    live_page = state + page * state_page_stride
    u = correction + slot * correction_strides[0] + layer * correction_strides[1]
    k = retained_key + slot * key_strides[0] + layer * key_strides[1]
    d = retained_decay + slot * decay_strides[0] + layer * decay_strides[1]
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    for head in range(gl.program_id(2), HEADS, gl.num_programs(2)):
        head64 = head.to(gl.int64)
        for start in range(0, DIM * DIM, BLOCK):
            offsets = start + lanes
            v, c = (offsets // DIM).to(gl.int64), (offsets % DIM).to(gl.int64)
            mask = v < DIM
            ptr = live_page + head64 * head_stride + v * value_stride + c * key_stride
            running = gl.load(ptr, mask=mask, other=0).to(gl.float32)
            for first in range(0, count, _FOLD_RECORDS):
                for offset in gl.static_range(_FOLD_RECORDS):
                    position = first + offset
                    present = position < count
                    pos64 = position.to(gl.int64)
                    uv = gl.load(
                        u
                        + head64 * correction_strides[2]
                        + pos64 * correction_strides[3]
                        + v * correction_strides[4],
                        mask=mask & present,
                        other=0.0,
                    )
                    kv = gl.load(
                        k
                        + head64 * key_strides[2]
                        + pos64 * key_strides[3]
                        + c * key_strides[4],
                        mask=mask & present,
                        other=-0.0,
                    )
                    dv = gl.load(
                        d
                        + head64 * decay_strides[2]
                        + pos64 * decay_strides[3]
                        + c * decay_strides[4],
                        mask=mask & present,
                        other=1.0,
                    )
                    running = running * dv + uv * kv
            gl.store(ptr, running.to(STATE), mask=mask)
