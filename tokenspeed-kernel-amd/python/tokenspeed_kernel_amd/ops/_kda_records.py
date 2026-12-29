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
from tokenspeed_kernel_amd.launch_cache import cached_launch

# The retained commit descriptor ABI (KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS):
# one UINT64 row per layer, these columns.
_DESCRIPTOR_COLUMNS = gl.constexpr(13)
_QKV_RING = gl.constexpr(0)
_CONV = gl.constexpr(1)
_PAGES = gl.constexpr(2)
_QKV_RING_ROW_STRIDE = gl.constexpr(3)
_CONV_PAGE_STRIDE = gl.constexpr(4)
_CONV_CHANNEL_STRIDE = gl.constexpr(5)
_CONV_TAP_STRIDE = gl.constexpr(6)
_STATE = gl.constexpr(7)
_STATE_PAGE_STRIDE = gl.constexpr(8)
_STATE_HEAD_STRIDE = gl.constexpr(9)
_STATE_VALUE_STRIDE = gl.constexpr(10)
_STATE_KEY_STRIDE = gl.constexpr(11)
_QKV_RING_SLOT_STRIDE = gl.constexpr(12)
# The pre-convolution ring keeps the convolution's 3 past inputs ahead of a
# verify window's candidates: RING = WINDOW + 3 rows per request slot.
_QKV_RING_HISTORY = gl.constexpr(3)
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
    """Return whether every index tuple in ``tensor`` maps to a distinct storage offset."""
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
    qkv_ring,
    qkv_ring_heads,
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
    """Validate AMD retained verify ring, records, strides, and devices before launch."""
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
        qkv_ring.ndim != 3
        or qkv_ring.shape != (correction.shape[0], window + 3, 3 * heads * dim)
        or qkv_ring.stride(2) != 1
        or qkv_ring.dtype not in (mixed.dtype, torch.bfloat16)
        or qkv_ring_heads.shape != (batch,)
        or qkv_ring_heads.dtype != torch.int32
    ):
        raise ValueError(
            "retained KDA requires a [record slots, window + 3, channels] "
            "pre-convolution ring and one INT32 ring head per request"
        )
    if not _elements_are_disjoint(qkv_ring):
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
    operands = (
        mixed,
        weights,
        qkv_ring_heads,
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
    # The kernels store a head of key and decay values per candidate at the
    # correction's slot, head and position: both need its whole geometry.
    if any(
        x.shape != correction.shape or x.dtype != torch.float32 for x in (key, decay)
    ):
        raise ValueError(
            "retained KDA correction, key and decay must be FP32 "
            "[record slots, heads, capacity, dim]"
        )
    if any(x.device != mixed.device for x in (qkv_ring, *operands)):
        raise ValueError("retained KDA inputs must be on the same device")


@gluon.jit
def retained_ring_row(row, WINDOW: gl.constexpr):
    """Wrap a ring row index into ``[0, WINDOW + 3)``."""
    row = gl.where(
        row >= WINDOW + _QKV_RING_HISTORY, row - (WINDOW + _QKV_RING_HISTORY), row
    )
    return gl.where(row < 0, row + (WINDOW + _QKV_RING_HISTORY), row)


@gluon.jit
def retained_materialize_conv(
    qkv_ring_rows,
    qkv_ring_row_stride,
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
    """Copy the 3 ring rows before ``last`` (oldest first) into the live page's ``conv_state``."""
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0]))
    row0 = retained_ring_row(last - 3, WINDOW).to(gl.int64) * qkv_ring_row_stride
    row1 = retained_ring_row(last - 2, WINDOW).to(gl.int64) * qkv_ring_row_stride
    row2 = retained_ring_row(last - 1, WINDOW).to(gl.int64) * qkv_ring_row_stride
    for start in range(first_channel, CHANNELS, channel_step):
        channel = (start + lanes).to(gl.int64)
        mask = channel < CHANNELS
        x0 = gl.load(qkv_ring_rows + row0 + channel, mask=mask, other=0)
        x1 = gl.load(qkv_ring_rows + row1 + channel, mask=mask, other=0)
        x2 = gl.load(qkv_ring_rows + row2 + channel, mask=mask, other=0)
        ptr = conv_page + channel * channel_stride
        gl.store(ptr, x0, mask=mask)
        gl.store(ptr + tap_stride, x1, mask=mask)
        gl.store(ptr + 2 * tap_stride, x2, mask=mask)


@cached_launch
@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "state_strides",
        "u_strides",
        "k_strides",
        "d_strides",
        "conv_strides",
        "qkv_ring_strides",
        "vec_strides",
        "slots",
        "conv_pages",
    ],
)
def retained_materialize_kernel(
    state,
    u,
    key,
    decay,
    retained_slot_state,
    sources,
    lives,
    record_slots,
    conv,
    qkv_ring,
    state_strides,
    u_strides,
    k_strides,
    d_strides,
    conv_strides,
    qkv_ring_strides,
    vec_strides,
    slots,
    conv_pages,
    K: gl.constexpr,
    V: gl.constexpr,
    CAPACITY: gl.constexpr,
    V_MAJOR: gl.constexpr,
    CHANNELS: gl.constexpr,
    WINDOW: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    slot_state_stride, source_stride, live_stride, slot_stride = (
        vec_strides[0],
        vec_strides[1],
        vec_strides[2],
        vec_strides[3],
    )
    row, head = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    source = gl.load(sources + row * source_stride).to(gl.int64)
    slot = gl.load(record_slots + row * slot_stride).to(gl.int64)
    valid = (source > 0) & (slot >= 0) & (slot < slots)
    slot_state = retained_slot_state + slot * slot_state_stride
    count = gl.load(slot_state, mask=valid, other=0)
    live = gl.load(lives + row * live_stride, mask=valid, other=0).to(gl.int64)
    seeded = gl.load(slot_state + 1, mask=valid, other=0)
    if valid & (seeded > 0) & (live > 0) & (live < conv_pages):
        blocks = gl.num_programs(2)
        retained_materialize_conv(
            qkv_ring + slot * qkv_ring_strides[0],
            qkv_ring_strides[1],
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
    gl.store(ptr, value.to(state.dtype.element_ty), mask=mask)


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
    retained_slot_state,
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
    gl.store(retained_slot_state + slot * length_stride, 0, mask=valid)
    gl.store(retained_slot_state + slot * length_stride + 1, 0, mask=valid)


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
            gl.store(ptr, value.to(STATE), mask=mask)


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
    retained_slot_state,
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
        head >= WINDOW + _QKV_RING_HISTORY, head - (WINDOW + _QKV_RING_HISTORY), head
    )
    slot_state = retained_slot_state + record_slot * state_stride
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
                qkv_ring = gl.load(base + _QKV_RING).to(gl.pointer_type(CONV))
                conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
                qkv_ring_row_stride = gl.load(base + _QKV_RING_ROW_STRIDE).to(gl.int64)
                qkv_ring_slot_stride = gl.load(base + _QKV_RING_SLOT_STRIDE).to(
                    gl.int64
                )
                conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
                channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
                tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
                retained_materialize_conv(
                    qkv_ring + record_slot * qkv_ring_slot_stride,
                    qkv_ring_row_stride,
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
    retained_slot_state,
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
            retained_slot_state,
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
    retained_slot_state,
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
    """Fold accepted records and seeded ring taps into CSR-grouped live pages."""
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
    count = gl.load(retained_slot_state + slot * state_stride)
    seeded = gl.load(retained_slot_state + slot * state_stride + 1)
    if seeded > 0:
        qkv_ring = gl.load(base + _QKV_RING).to(gl.pointer_type(CONV))
        conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
        qkv_ring_row_stride = gl.load(base + _QKV_RING_ROW_STRIDE).to(gl.int64)
        qkv_ring_slot_stride = gl.load(base + _QKV_RING_SLOT_STRIDE).to(gl.int64)
        conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
        channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
        tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
        retained_materialize_conv(
            qkv_ring + slot * qkv_ring_slot_stride,
            qkv_ring_row_stride,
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


# Readying retained history for a verify forward, every layer in one launch.
# As for the commit, the page tables' strides are runtime scalars, since a
# table's row stride follows the padded batch size; the record stride tuples
# are fixed by the records' storage.
# Four waves fold a head in [PANEL, KEYS] panels of 16 values a lane.
_PREPARE_WARPS = 4
_PREPARE_RUNTIME_ARGUMENTS = [
    "group_count",
    "source_group_stride",
    "source_row_stride",
    "live_group_stride",
    "live_row_stride",
    "query_stride",
    "record_slot_stride",
    "record_slot_count",
    "state_stride",
]


@gluon.jit
def retained_prepare_fold_panel(
    source,
    live,
    offsets,
    mask,
    records_u,
    records_k,
    records_d,
    count,
    FIRST_ROW: gl.constexpr,
    STATE: gl.constexpr,
    PANEL: gl.constexpr,
    KEYS: gl.constexpr,
    layout: gl.constexpr,
):
    """Fold ``count`` staged records into one ``[PANEL, KEYS]`` state panel, ``source`` to ``live``."""
    value_layout: gl.constexpr = gl.SliceLayout(1, layout)
    key_layout: gl.constexpr = gl.SliceLayout(0, layout)
    if mask is None:
        running = gl.load(source + offsets, cache_modifier=".cg").to(gl.float32)
    else:
        running = gl.load(
            source + offsets, mask=mask, other=0, cache_modifier=".cg"
        ).to(gl.float32)
    if FIRST_ROW == 0:
        # The head's first panel load is in flight before waiting for the
        # records the other waves staged.
        gl.barrier()
    for position in range(count):
        if PANEL == KEYS:
            uv = records_u.index(position).load(value_layout)
        else:
            uv = (
                records_u.index(position)
                .slice(FIRST_ROW, PANEL, dim=0)
                .load(value_layout)
            )
        kv = records_k.index(position).load(key_layout)
        dv = records_d.index(position).load(key_layout)
        # The Triton prepare's contraction: decay, then add u k^T.
        running = gl.fma(uv[:, None], kv[None, :], running * dv[None, :])
    gl.store(live + offsets, running.to(STATE), mask=mask)


@gluon.jit
def retained_prepare_fold_head(
    source_page,
    live_page,
    u,
    k,
    d,
    head,
    count,
    head_stride,
    value_stride,
    key_stride,
    correction_strides,
    key_strides,
    decay_strides,
    CAPACITY: gl.constexpr,
    STAGE: gl.constexpr,
    STATE: gl.constexpr,
    DIM: gl.constexpr,
    KEYS: gl.constexpr,
    PANEL: gl.constexpr,
    WAVE: gl.constexpr,
    WARPS: gl.constexpr,
    CONTIGUOUS: gl.constexpr,
):
    """Fold a head's first ``count`` records from its source page into its live page.

    Every panel of the head applies the same records, so the head's
    corrections, keys and decays stage in LDS once. Read from global memory
    per panel instead, each wave would re-read the head's keys and decays and
    the fold would be bound by L1 traffic rather than the state's HBM traffic.
    ``CONTIGUOUS`` heads (unit key stride, ``DIM`` value stride) take vector
    loads and stores.
    """
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [WAVE // 32, 32], [WARPS, 1], [1, 0]
    )
    value_layout: gl.constexpr = gl.SliceLayout(1, layout)
    key_layout: gl.constexpr = gl.SliceLayout(0, layout)
    head64 = head.to(gl.int64)
    keys = gl.arange(0, KEYS, layout=key_layout)
    key_mask = keys < DIM
    keys64 = keys.to(gl.int64)
    # Positions past the capacity stage the last record and are never
    # applied.
    positions = gl.minimum(gl.arange(0, STAGE, layout=value_layout), CAPACITY - 1)
    positions64 = positions.to(gl.int64)[:, None]
    channels = keys64[None, :]
    staged_mask = key_mask[None, :]
    # Buffers index as rows; the staging stores view them in two dims.
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    records_u = gl.allocate_shared_memory(gl.float32, [STAGE, KEYS], flat1)
    records_k = gl.allocate_shared_memory(gl.float32, [STAGE, KEYS], flat1)
    records_d = gl.allocate_shared_memory(gl.float32, [STAGE, KEYS], flat1)
    if count > 0:
        records_u.reinterpret(gl.float32, [STAGE, KEYS], flat2).store(
            gl.load(
                u
                + head64 * correction_strides[2]
                + positions64 * correction_strides[3]
                + channels * correction_strides[4],
                mask=staged_mask,
                other=0.0,
            )
        )
        records_k.reinterpret(gl.float32, [STAGE, KEYS], flat2).store(
            gl.load(
                k
                + head64 * key_strides[2]
                + positions64 * key_strides[3]
                + channels * key_strides[4],
                mask=staged_mask,
                other=0.0,
            )
        )
        records_d.reinterpret(gl.float32, [STAGE, KEYS], flat2).store(
            gl.load(
                d
                + head64 * decay_strides[2]
                + positions64 * decay_strides[3]
                + channels * decay_strides[4],
                mask=staged_mask,
                other=1.0,
            )
        )
    source = source_page + head64 * head_stride
    live = live_page + head64 * head_stride
    panel_rows = gl.arange(0, PANEL, layout=value_layout)
    for panel in gl.static_range((DIM + PANEL - 1) // PANEL):
        values64 = (panel * PANEL + panel_rows).to(gl.int64)
        # Unmasked whole panels keep their accesses vectorized.
        if (KEYS == DIM) and (DIM % PANEL == 0):
            mask = None
        else:
            mask = (values64 < DIM)[:, None] & key_mask[None, :]
        if CONTIGUOUS:
            offsets = values64[:, None] * DIM + keys64[None, :]
        else:
            offsets = values64[:, None] * value_stride + keys64[None, :] * key_stride
        retained_prepare_fold_panel(
            source,
            live,
            offsets,
            mask,
            records_u,
            records_k,
            records_d,
            count,
            panel * PANEL,
            STATE,
            PANEL,
            KEYS,
            layout,
        )
    # Every wave has read the records before the next head restages them.
    gl.barrier()


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=_PREPARE_RUNTIME_ARGUMENTS,
)
def gluon_kda_batched_retained_prepare(
    descriptors,
    groups,
    sources,
    lives,
    starts,
    record_slots,
    retained_slot_state,
    snapshot,
    correction,
    retained_key,
    retained_decay,
    group_count,
    source_group_stride,
    source_row_stride,
    live_group_stride,
    live_row_stride,
    query_stride,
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
    KEYS: gl.constexpr,
    STAGE: gl.constexpr,
    PANEL: gl.constexpr,
    WAVE: gl.constexpr,
    WARPS: gl.constexpr,
):
    """Prepare retained verify: snapshot ``(eff, head)``, seed unseeded rings, copy moved bases, and fold overflows.

    Program ``(layer, row, split)`` seeds its share of the row's ring and
    readies heads ``split, split + splits, ...`` of the row's live page.
    """
    layer, row = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    pages = gl.load(base + _PAGES).to(gl.int64)
    group = gl.load(groups + layer).to(gl.int64)
    listed = (group >= 0) & (group < group_count)
    source = gl.load(
        sources + group * source_group_stride + row * source_row_stride,
        mask=listed,
        other=0,
    ).to(gl.int64)
    live = gl.load(
        lives + group * live_group_stride + row * live_row_stride,
        mask=listed,
        other=0,
    ).to(gl.int64)
    begin = gl.load(starts + row * query_stride).to(gl.int64)
    tokens = gl.load(starts + (row + 1) * query_stride).to(gl.int64) - begin
    slot = gl.load(record_slots + row * record_slot_stride).to(gl.int64)
    resident = (slot >= 0) & (slot < record_slot_count)
    active = (
        listed
        & (source > 0)
        & (source < pages)
        & (live > 0)
        & (live < pages)
        & (tokens != 0)
        & resident
    )
    # The accepted count and the ring state belong to the record slot, not
    # to either page.
    count = gl.load(retained_slot_state + slot * state_stride, mask=resident, other=0)
    qkv_ring_state = gl.load(
        retained_slot_state + slot * state_stride + 1, mask=resident, other=0
    )
    overflow = (count < 0) | (count > CAPACITY - WINDOW)
    if (layer == 0) & (gl.program_id(2) == 0):
        gl.store(snapshot + row * 2, gl.where(overflow, 0, count))
        gl.store(
            snapshot + row * 2 + 1,
            gl.where(qkv_ring_state > 0, qkv_ring_state - 1, _QKV_RING_HISTORY),
        )
    if active & (qkv_ring_state == 0):
        # Seed ring rows 0..2 with the taps the verify read from the page
        # before the ring held them, oldest first.
        qkv_ring = gl.load(base + _QKV_RING).to(gl.pointer_type(CONV))
        conv = gl.load(base + _CONV).to(gl.pointer_type(CONV))
        qkv_ring_row_stride = gl.load(base + _QKV_RING_ROW_STRIDE).to(gl.int64)
        qkv_ring_slot_stride = gl.load(base + _QKV_RING_SLOT_STRIDE).to(gl.int64)
        conv_stride = gl.load(base + _CONV_PAGE_STRIDE).to(gl.int64)
        channel_stride = gl.load(base + _CONV_CHANNEL_STRIDE).to(gl.int64)
        tap_stride = gl.load(base + _CONV_TAP_STRIDE).to(gl.int64)
        taps = conv + source * conv_stride
        ring_rows = qkv_ring + slot * qkv_ring_slot_stride
        SEED_BLOCK: gl.constexpr = WAVE * WARPS
        lanes = gl.arange(
            0, SEED_BLOCK, layout=gl.BlockedLayout([1], [WAVE], [WARPS], [0])
        )
        first = gl.program_id(2) * SEED_BLOCK
        for start in range(first, CHANNELS, gl.num_programs(2) * SEED_BLOCK):
            channel = (start + lanes).to(gl.int64)
            seed_mask = channel < CHANNELS
            for tap in gl.static_range(_QKV_RING_HISTORY):
                value = gl.load(
                    taps + channel * channel_stride + tap * tap_stride,
                    mask=seed_mask,
                    other=0,
                )
                gl.store(
                    ring_rows + tap * qkv_ring_row_stride + channel,
                    value,
                    mask=seed_mask,
                )
    if not (active & (overflow | (source != live))):
        return
    # A count outside [0, CAPACITY] folds nothing: a moved row copies its
    # source. The bound keeps the fold loop's trip count known to the compiler.
    count = gl.minimum(
        gl.where(overflow & (count > 0) & (count <= CAPACITY), count, 0), CAPACITY
    )
    state = gl.load(base + _STATE).to(gl.pointer_type(STATE))
    page_stride = gl.load(base + _STATE_PAGE_STRIDE).to(gl.int64)
    source_page = state + source * page_stride
    live_page = state + live * page_stride
    head_stride = gl.load(base + _STATE_HEAD_STRIDE).to(gl.int64)
    value_stride = gl.load(base + _STATE_VALUE_STRIDE).to(gl.int64)
    key_stride = gl.load(base + _STATE_KEY_STRIDE).to(gl.int64)
    u = correction + slot * correction_strides[0] + layer * correction_strides[1]
    k = retained_key + slot * key_strides[0] + layer * key_strides[1]
    d = retained_decay + slot * decay_strides[0] + layer * decay_strides[1]
    # Each stride case keeps its own head loop: under one loop LLVM merges
    # the two cases' stores into element stores.
    if (key_stride == 1) & (value_stride == DIM):
        for head in range(gl.program_id(2), HEADS, gl.num_programs(2)):
            retained_prepare_fold_head(
                source_page,
                live_page,
                u,
                k,
                d,
                head,
                count,
                head_stride,
                value_stride,
                key_stride,
                correction_strides,
                key_strides,
                decay_strides,
                CAPACITY,
                STAGE,
                STATE,
                DIM,
                KEYS,
                PANEL,
                WAVE,
                WARPS,
                True,
            )
    else:
        for head in range(gl.program_id(2), HEADS, gl.num_programs(2)):
            retained_prepare_fold_head(
                source_page,
                live_page,
                u,
                k,
                d,
                head,
                count,
                head_stride,
                value_stride,
                key_stride,
                correction_strides,
                key_strides,
                decay_strides,
                CAPACITY,
                STAGE,
                STATE,
                DIM,
                KEYS,
                PANEL,
                WAVE,
                WARPS,
                False,
            )


def launch_gluon_kda_batched_retained_prepare(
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
    retained_slot_state,
    prepared_round_state,
    history_capacity,
    draft_token_num,
    num_heads,
    head_dim,
    conv_state_dtype,
    recurrent_state_dtype,
    splits,
    wave,
):
    """Launch ``gluon_kda_batched_retained_prepare`` over ``(layers, batch, splits)`` programs.

    The caller validates the operands. ``splits`` programs share each row's
    heads and ring seeding; ``wave`` is the hardware wave size.
    """
    import torch
    from tokenspeed_kernel_amd._triton import triton

    types = {
        torch.bfloat16: gl.bfloat16,
        torch.float16: gl.float16,
        torch.float32: gl.float32,
    }
    records = (retained_correction, retained_key, retained_decay)
    keys = triton.next_power_of_2(head_dim)
    gluon_kda_batched_retained_prepare[
        (descriptors.shape[0], record_slots.numel(), splits)
    ](
        descriptors,
        group_indices,
        source_indices,
        live_indices,
        query_start_loc,
        record_slots,
        retained_slot_state,
        prepared_round_state,
        *records,
        source_indices.shape[0],
        *source_indices.stride(),
        *live_indices.stride(),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        retained_slot_state.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=types[conv_state_dtype],
        STATE=types[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        KEYS=keys,
        STAGE=triton.next_power_of_2(history_capacity),
        PANEL=min(keys, max(1, 16 * wave * _PREPARE_WARPS // keys)),
        WAVE=wave,
        WARPS=_PREPARE_WARPS,
        num_warps=_PREPARE_WARPS,
    )
