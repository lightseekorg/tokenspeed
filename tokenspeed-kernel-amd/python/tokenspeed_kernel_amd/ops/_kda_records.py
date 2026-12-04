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

# The retained commit descriptor ABI (KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS):
# one UINT64 row per layer, these columns.
_DESCRIPTOR_COLUMNS = gl.constexpr(13)
_RING = gl.constexpr(0)
_CONV = gl.constexpr(1)
_PAGES = gl.constexpr(2)
_RING_ROW_STRIDE = gl.constexpr(3)
_CONV_PAGE_STRIDE = gl.constexpr(4)
_CONV_CHANNEL_STRIDE = gl.constexpr(5)
_CONV_TAP_STRIDE = gl.constexpr(6)
_STATE = gl.constexpr(7)
_STATE_PAGE_STRIDE = gl.constexpr(8)
_STATE_HEAD_STRIDE = gl.constexpr(9)
_STATE_VALUE_STRIDE = gl.constexpr(10)
_STATE_KEY_STRIDE = gl.constexpr(11)
_RING_SLOT_STRIDE = gl.constexpr(12)
# The pre-convolution ring keeps the convolution's 3 past inputs ahead of a
# verify window's candidates: RING = WINDOW + 3 rows per request slot.
_RING_HISTORY = gl.constexpr(3)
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


def _elements_are_disjoint(tensor) -> bool:
    """Whether distinct indices of ``tensor`` address distinct elements.

    Dimensions of extent above one, taken by increasing stride, must each
    step past every element the smaller ones reach: dense tensors and views
    selecting from a larger one (one layer of a ring) pass, expanded and
    overlapping views fail.
    """
    reach = 0
    for size, stride in sorted(
        (
            (size, stride)
            for size, stride in zip(tensor.shape, tensor.stride())
            if size > 1
        ),
        key=lambda dim: dim[1],
    ):
        if stride <= reach:
            return False
        reach += (size - 1) * stride
    return True


def validate_kda_retained_verify(
    mixed,
    ring,
    ring_heads,
    weights,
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
    """Validate producer/request correspondence for pointer-only AMD launchers.

    The launchers pass pointers and strides, so every extent the kernels
    address is checked here: the per-token projection, gate and beta rows,
    the gate parameters, the checkpoint heads, the request vectors and
    boundaries, the ring, and FP32 correction, key and decay records of one
    ``[record slots, heads, capacity, dim]`` geometry (the launchers take
    the capacity and slot count from ``correction`` and the strides from
    each).

    Also rejects a ring whose storage overlaps any other operand: the
    projection rows, convolution weights, gate inputs and parameters, the
    checkpoint, indices and boundaries, ring heads, records and counts, each
    compared by argument position, so an operand bound to the ring object
    itself is rejected too. The counts must be INT32 [record slots, 1]. The
    launchers allocate the output themselves.
    """
    import torch

    batch, tokens = reads.numel(), mixed.shape[0]
    if (
        correction.ndim != 4
        or correction.shape[1:] != (heads, correction.shape[2], dim)
        or correction.dtype != torch.float32
    ):
        raise ValueError(
            "retained KDA correction, key and decay must be FP32 "
            "[record slots, heads, capacity, dim]"
        )
    if (
        dim != 128
        or heads <= 0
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
        or state.ndim != 4
        or state.shape[1:] != (heads, dim, dim)
        or state.stride()[1:] != (dim * dim, dim, 1)
    ):
        raise ValueError("retained KDA requires four-tap convolution and V-major state")
    if (
        ring.ndim != 3
        or ring.shape != (correction.shape[0], window + 3, 3 * heads * dim)
        or ring.stride(2) != 1
        or ring.dtype not in (mixed.dtype, torch.bfloat16)
        or ring_heads.shape != (batch,)
        or ring_heads.dtype != torch.int32
    ):
        raise ValueError(
            "retained KDA requires a [record slots, window + 3, channels] "
            "pre-convolution ring and one INT32 ring head per request"
        )
    if not _elements_are_disjoint(ring):
        # A verify reads some rows of a slot while it writes others, and
        # requests of different slots write concurrently.
        raise ValueError("pre-convolution ring rows and slots must not share memory")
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
        or any(
            x.dtype not in (torch.int32, torch.int64)
            for x in (reads, live, record_slots, starts)
        )
    ):
        raise ValueError("retained KDA request indices must match query boundaries")
    # The launchers read only the length's row stride; the count itself is
    # read at each slot's base, so it must be the typed history's INT32
    # [record slots, 1].
    if length.shape != (correction.shape[0], 1) or length.dtype != torch.int32:
        raise ValueError("retained KDA length must be INT32 [record slots, 1]")
    # Every operand but the ring argument itself, by position: another
    # argument bound to the ring object overlaps it like any other view.
    operands = (
        mixed,
        weights,
        ring_heads,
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
    # The verify stores candidate rows into the ring while it reads every
    # other operand, so none may share the ring's storage, whatever its
    # shape; an empty view of it included. An empty ring stores nothing.
    destination = ring.untyped_storage()
    begin, end = destination.data_ptr(), destination.data_ptr() + destination.nbytes()
    for operand in operands if ring.numel() else ():
        storage = operand.untyped_storage()
        if begin < storage.data_ptr() + storage.nbytes() and storage.data_ptr() < end:
            raise ValueError(
                "the pre-convolution ring must not overlap another verify operand"
            )
    # The kernels store a head of key and decay values per candidate at the
    # correction's slot, head and position: both need its whole geometry.
    if any(
        x.shape != correction.shape or x.dtype != torch.float32 for x in (key, decay)
    ):
        raise ValueError(
            "retained KDA correction, key and decay must be FP32 "
            "[record slots, heads, capacity, dim]"
        )
    if any(x.device != mixed.device for x in (ring, *operands)):
        raise ValueError("retained KDA inputs must be on the same device")


@gluon.jit
def retained_ring_row(row, WINDOW: gl.constexpr):
    """Wrap a ring row in [-RING, 2 * RING) into [0, RING), RING = WINDOW + 3.

    Rows stay below 2 * RING, so the INT32 math cannot wrap; callers widen
    the result before a stride multiplies it.
    """
    row = gl.where(row >= WINDOW + _RING_HISTORY, row - (WINDOW + _RING_HISTORY), row)
    return gl.where(row < 0, row + (WINDOW + _RING_HISTORY), row)


@gluon.jit
def retained_materialize_conv(
    ring_rows,
    ring_row_stride,
    conv_page,
    channel_stride,
    tap_stride,
    last,
    first_channel,
    channel_step,
    CHANNELS: gl.constexpr,
    WINDOW: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Write a slot's last three ring inputs, oldest first, as a page's taps.

    ``ring_rows`` points at the slot's ring row 0 of the layer and ``last``
    is the ring row of the slot's next input, so rows ``last - 3 .. last - 1``
    (mod RING) hold the convolution's window. The program copies channels
    ``first_channel + i * channel_step`` blocks of BLOCK.
    """
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    row0 = retained_ring_row(last - 3, WINDOW).to(gl.int64) * ring_row_stride
    row1 = retained_ring_row(last - 2, WINDOW).to(gl.int64) * ring_row_stride
    row2 = retained_ring_row(last - 1, WINDOW).to(gl.int64) * ring_row_stride
    for start in range(first_channel, CHANNELS, channel_step):
        channel = (start + lanes).to(gl.int64)
        mask = channel < CHANNELS
        x0 = gl.load(ring_rows + row0 + channel, mask=mask, other=0)
        x1 = gl.load(ring_rows + row1 + channel, mask=mask, other=0)
        x2 = gl.load(ring_rows + row2 + channel, mask=mask, other=0)
        ptr = conv_page + channel * channel_stride
        gl.store(ptr, x0, mask=mask)
        gl.store(ptr + tap_stride, x1, mask=mask)
        gl.store(ptr + 2 * tap_stride, x2, mask=mask)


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
        "live_stride",
        "conv_pages",
        "ring_slot_stride",
        "ring_row_stride",
        "ring_state_stride",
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
    state_strides,
    u_strides,
    k_strides,
    d_strides,
    length_stride,
    source_stride,
    slot_stride,
    slots,
    conv,
    ring,
    ring_state,
    lives,
    live_stride,
    conv_pages,
    conv_strides,
    ring_slot_stride,
    ring_row_stride,
    ring_state_stride,
    K: gl.constexpr,
    V: gl.constexpr,
    CAPACITY: gl.constexpr,
    V_MAJOR: gl.constexpr,
    CHANNELS: gl.constexpr,
    WINDOW: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    row, head = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    source = gl.load(sources + row * source_stride).to(gl.int64)
    slot = gl.load(record_slots + row * slot_stride).to(gl.int64)
    valid = (source > 0) & (slot >= 0) & (slot < slots)
    count = gl.load(length + slot * length_stride, mask=valid, other=0)
    live = gl.load(lives + row * live_stride, mask=valid, other=0).to(gl.int64)
    seeded = gl.load(ring_state + slot * ring_state_stride, mask=valid, other=0)
    if valid & (seeded > 0) & (live > 0) & (live < conv_pages):
        blocks = gl.num_programs(2)
        retained_materialize_conv(
            ring + slot * ring_slot_stride,
            ring_row_stride,
            conv + live * conv_strides[0],
            conv_strides[1],
            conv_strides[2],
            seeded - 1,
            (head * blocks + gl.program_id(2)).to(gl.int32) * BLOCK,
            (gl.num_programs(1) * blocks).to(gl.int32) * BLOCK,
            CHANNELS,
            WINDOW,
            BLOCK,
            WAVE,
        )
    if count <= 0 or count > CAPACITY:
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
    gl.store(ptr, value, mask=mask)


# Retraction folds pack pages and slots into one buffer, so these slices may
# start at any element.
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
    do_not_specialize_on_alignment=["indices", "record_slots"],
)
def retained_reset_length_kernel(
    replay_state,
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
    gl.store(replay_state + slot * length_stride, 0, mask=valid)
    gl.store(replay_state + slot * length_stride + 1, 0, mask=valid)


@gluon.jit
def retained_batched_accept(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    snapshot,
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
    WINDOW: gl.constexpr,
):
    """One layer's checks of a request row's commit."""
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
    old = gl.load(snapshot + row * 2, mask=valid, other=0)
    head = gl.load(snapshot + row * 2 + 1, mask=valid, other=0).to(gl.int64)
    return source, target, begin, take, old, head, valid, record_slot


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
    first_head,
    correction_strides,
    key_strides,
    decay_strides,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    SPLITS: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Fold a slot's first ``count`` records into its live page's dense state."""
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
    for head in range(first_head, HEADS, SPLITS):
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
            gl.store(ptr, value, mask=mask)


@gluon.jit
def retained_publish_rows(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    request_slots,
    request_stopped,
    snapshot,
    replay_state,
    block,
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
    state_stride,
    stopped_count,
    stopped_stride,
    WINDOW: gl.constexpr,
    GROUPS: gl.constexpr,
    LAYERS: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Write the count and ring state of each request row of a block of BLOCK rows."""
    layout: gl.constexpr = gl.BlockedLayout([1], [WAVE], [4], [0])
    lanes = gl.arange(0, BLOCK, layout=layout)
    row = block.to(gl.int64) * BLOCK + lanes
    in_batch = row < batch
    # Every layer shares the State pool's page count.
    pages = gl.load(descriptors + _PAGES).to(gl.int64)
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
    take = gl.load(accepted + row * accepted_stride, mask=in_batch, other=0)
    old = gl.load(snapshot + row * 2, mask=in_batch, other=0)
    head = gl.load(snapshot + row * 2 + 1, mask=in_batch, other=0)
    layer = gl.arange(0, LAYERS, layout=layout)
    layer_groups = gl.load(groups + layer, mask=layer < layers, other=-1)
    paged = gl.zeros([BLOCK], gl.int32, layout)
    for group in gl.static_range(GROUPS):
        present = in_batch & (group < group_count)
        source = gl.load(
            reads + read_group_stride.to(gl.int64) * group + row * read_row_stride,
            mask=present,
            other=0,
        ).to(gl.int64)
        target = gl.load(
            writes + write_group_stride.to(gl.int64) * group + row * write_row_stride,
            mask=present,
            other=0,
        ).to(gl.int64)
        # A group carries rows only when a launched layer lists it.
        listed = gl.max((layer_groups == group).to(gl.int32), 0) > 0
        paged += (
            listed & (source > 0) & (source < pages) & (target > 0) & (target < pages)
        ).to(gl.int32)
    # The stop flags are indexed by request slot; out-of-range reads as not ended.
    stopped = gl.load(
        request_stopped + request_slot * stopped_stride,
        mask=in_batch & (request_slot >= 0) & (request_slot < stopped_count),
        other=0,
    )
    carried = (
        in_batch
        & (paged > 0)
        & (record_slot >= 0)
        & (record_slot < record_slot_count)
        & (begin >= 0)
        & (count > 0)
        & (count <= WINDOW)
    )
    take = gl.minimum(gl.maximum(take, 1), gl.minimum(count, WINDOW))
    head = head + take
    head = gl.where(
        head >= WINDOW + _RING_HISTORY, head - (WINDOW + _RING_HISTORY), head
    )
    slot_state = replay_state + record_slot * state_stride
    gl.store(slot_state, gl.where(stopped, 0, old + take).to(gl.int32), mask=carried)
    gl.store(slot_state + 1, gl.where(stopped, 0, head + 1).to(gl.int32), mask=carried)


@gluon.jit
def retained_end_rows(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    request_slots,
    request_stopped,
    snapshot,
    layer,
    split,
    batch,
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
    stopped_count,
    stopped_stride,
    correction,
    retained_key,
    retained_decay,
    correction_strides,
    key_strides,
    decay_strides,
    WINDOW: gl.constexpr,
    CHANNELS: gl.constexpr,
    CONV: gl.constexpr,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    SPLITS: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Materialize one layer's share ``split`` of every request that ended in this forward."""
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    for first in range(0, batch, BLOCK):
        rows = first + lanes
        in_batch = rows < batch
        req_slots = gl.load(
            request_slots + rows.to(gl.int64) * request_slot_stride,
            mask=in_batch,
            other=-1,
        ).to(gl.int64)
        ended = (
            gl.load(
                request_stopped + req_slots * stopped_stride,
                mask=in_batch & (req_slots >= 0) & (req_slots < stopped_count),
                other=0,
            )
            != 0
        )
        row = gl.min(gl.where(ended, rows, batch), 0)
        while row < batch:
            source, target, begin, take, old, head, valid, record_slot = (
                retained_batched_accept(
                    descriptors,
                    groups,
                    reads,
                    writes,
                    accepted,
                    starts,
                    record_slots,
                    snapshot,
                    layer,
                    row.to(gl.int64),
                    group_count,
                    read_group_stride,
                    read_row_stride,
                    write_group_stride,
                    write_row_stride,
                    accepted_stride,
                    query_stride,
                    record_slot_stride,
                    record_slot_count,
                    WINDOW,
                )
            )
            if valid:
                base = descriptors + layer * _DESCRIPTOR_COLUMNS
                ring = gl.load(base + _RING).to(gl.pointer_type(CONV))
                conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
                ring_row_stride = gl.load(base + _RING_ROW_STRIDE).to(gl.int64)
                ring_slot_stride = gl.load(base + _RING_SLOT_STRIDE).to(gl.int64)
                conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
                channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
                tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
                retained_materialize_conv(
                    ring + record_slot * ring_slot_stride,
                    ring_row_stride,
                    conv + target * conv_stride,
                    channel_stride,
                    tap_stride,
                    head.to(gl.int32) + take.to(gl.int32),
                    split * BLOCK,
                    SPLITS * BLOCK,
                    CHANNELS,
                    WINDOW,
                    BLOCK,
                    WAVE,
                )
                retained_fold_ended_request(
                    descriptors,
                    correction,
                    retained_key,
                    retained_decay,
                    layer,
                    target,
                    record_slot,
                    (old + take).to(gl.int32),
                    split,
                    correction_strides,
                    key_strides,
                    decay_strides,
                    STATE,
                    HEADS,
                    DIM,
                    SPLITS,
                    BLOCK,
                    WAVE,
                )
            row = gl.min(gl.where(ended & (rows > row), rows, batch), 0)


_COMMIT_RUNTIME_ARGUMENTS = [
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
    "state_stride",
    "stopped_count",
    "stopped_stride",
]


# A mixed forward's decode rows follow its extend rows, so accepted and
# request_slots may start at any element.
@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=_COMMIT_RUNTIME_ARGUMENTS,
    do_not_specialize_on_alignment=["accepted", "request_slots"],
)
def retained_batched_commit_kernel(
    descriptors,
    groups,
    reads,
    writes,
    accepted,
    starts,
    record_slots,
    request_slots,
    request_stopped,
    snapshot,
    replay_state,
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
    state_stride,
    stopped_count,
    stopped_stride,
    correction,
    retained_key,
    retained_decay,
    correction_strides,
    key_strides,
    decay_strides,
    WINDOW: gl.constexpr,
    CHANNELS: gl.constexpr,
    CONV: gl.constexpr,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    SPLITS: gl.constexpr,
    GROUPS: gl.constexpr,
    LAYERS: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Publish every request's count and ring state and materialize ended requests, in one launch."""
    program = gl.program_id(0)
    publishers = gl.cdiv(batch, BLOCK)
    if program < publishers:
        retained_publish_rows(
            descriptors,
            groups,
            reads,
            writes,
            accepted,
            starts,
            record_slots,
            request_slots,
            request_stopped,
            snapshot,
            replay_state,
            program,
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
            state_stride,
            stopped_count,
            stopped_stride,
            WINDOW,
            GROUPS,
            LAYERS,
            BLOCK,
            WAVE,
        )
    else:
        program -= publishers
        retained_end_rows(
            descriptors,
            groups,
            reads,
            writes,
            accepted,
            starts,
            record_slots,
            request_slots,
            request_stopped,
            snapshot,
            (program // SPLITS).to(gl.int64),
            program % SPLITS,
            batch,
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
            stopped_count,
            stopped_stride,
            correction,
            retained_key,
            retained_decay,
            correction_strides,
            key_strides,
            decay_strides,
            WINDOW,
            CHANNELS,
            CONV,
            STATE,
            HEADS,
            DIM,
            SPLITS,
            BLOCK,
            WAVE,
        )


_MATERIALIZE_RUNTIME_ARGUMENTS = [
    "group_count",
    "group_start_stride",
    "page_stride",
    "record_slot_stride",
    "record_slot_count",
    "state_stride",
]


# Retraction folds pack CSR starts, pages and slots into one buffer, so
# these slices may start at any element.
@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=_MATERIALIZE_RUNTIME_ARGUMENTS,
    do_not_specialize_on_alignment=["group_starts", "pages", "record_slots"],
)
def retained_batched_materialize_kernel(
    descriptors,
    groups,
    group_starts,
    pages,
    record_slots,
    replay_state,
    correction,
    retained_key,
    retained_decay,
    group_count,
    group_start_stride,
    page_stride,
    record_slot_stride,
    record_slot_count,
    state_stride,
    correction_strides,
    key_strides,
    decay_strides,
    CAPACITY: gl.constexpr,
    WINDOW: gl.constexpr,
    CHANNELS: gl.constexpr,
    CONV: gl.constexpr,
    STATE: gl.constexpr,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    """Fold CSR-grouped retracted victim records and seeded ring taps into page state.

    A seeded ring writes its last three accepted inputs into ``conv[page]``
    even when the record count is 0. Counts outside ``(0, CAPACITY]`` leave
    recurrent state untouched.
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
    count = gl.load(replay_state + slot * state_stride)
    seeded = gl.load(replay_state + slot * state_stride + 1)
    if seeded > 0:
        ring = gl.load(base + _RING).to(gl.pointer_type(CONV))
        conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
        ring_row_stride = gl.load(base + _RING_ROW_STRIDE).to(gl.int64)
        ring_slot_stride = gl.load(base + _RING_SLOT_STRIDE).to(gl.int64)
        conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
        channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
        tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
        retained_materialize_conv(
            ring + slot * ring_slot_stride,
            ring_row_stride,
            conv + page * conv_stride,
            channel_stride,
            tap_stride,
            seeded - 1,
            gl.program_id(2) * BLOCK,
            gl.num_programs(2) * BLOCK,
            CHANNELS,
            WINDOW,
            BLOCK,
            WAVE,
        )
    if count <= 0 or count > CAPACITY:
        return
    # A no-op at run time: the guard above returned for counts past CAPACITY,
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
