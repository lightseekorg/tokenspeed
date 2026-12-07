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

"""Retained state utilities with runtime arena and request strides."""

from tokenspeed_kernel._triton import tl, triton

# The retained commit descriptor ABI (KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS):
# one UINT64 row per layer, these columns.
_DESCRIPTOR_COLUMNS = tl.constexpr(13)
_QKV_RING = tl.constexpr(0)
_CONV = tl.constexpr(1)
_PAGES = tl.constexpr(2)
_QKV_RING_ROW_STRIDE = tl.constexpr(3)
_CONV_PAGE_STRIDE = tl.constexpr(4)
_CONV_CHANNEL_STRIDE = tl.constexpr(5)
_CONV_TAP_STRIDE = tl.constexpr(6)
_STATE = tl.constexpr(7)
_STATE_PAGE_STRIDE = tl.constexpr(8)
_STATE_HEAD_STRIDE = tl.constexpr(9)
_STATE_VALUE_STRIDE = tl.constexpr(10)
_STATE_KEY_STRIDE = tl.constexpr(11)
_QKV_RING_SLOT_STRIDE = tl.constexpr(12)
# The pre-convolution ring keeps the convolution's 3 past inputs ahead of a
# verify window's candidates: RING = WINDOW + 3 rows per request slot.
_QKV_RING_HISTORY = tl.constexpr(3)
# Records a fold applies per unrolled step, so their loads issue together.
_FOLD_RECORDS = tl.constexpr(8)


@triton.jit(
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
    ]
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
    K: tl.constexpr,
    V: tl.constexpr,
    CAPACITY: tl.constexpr,
    V_MAJOR: tl.constexpr,
    CHANNELS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot_state_stride, source_stride, live_stride, slot_stride = (
        vec_strides[0],
        vec_strides[1],
        vec_strides[2],
        vec_strides[3],
    )
    row, head = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    source = tl.load(sources + row * source_stride).to(tl.int64)
    slot = tl.load(record_slots + row * slot_stride).to(tl.int64)
    valid = (source > 0) & (slot >= 0) & (slot < slots)
    slot_state = retained_slot_state + slot * slot_state_stride
    count = tl.load(slot_state, mask=valid, other=0)
    # A seeded ring holds the slot's last three accepted inputs, which the
    # live page's convolution state may lack: the row's programs copy them,
    # BLOCK channels at a time.
    live = tl.load(lives + row * live_stride, mask=valid, other=0).to(tl.int64)
    seeded = tl.load(slot_state + 1, mask=valid, other=0)
    if valid & (seeded > 0) & (live > 0) & (live < conv_pages):
        blocks = tl.num_programs(2)
        retained_materialize_conv(
            qkv_ring + slot * qkv_ring_strides[0],
            qkv_ring_strides[1],
            conv + live * conv_strides[0],
            conv_strides[1],
            conv_strides[2],
            seeded - 1,
            (head * blocks + tl.program_id(2)).to(tl.int32) * BLOCK,
            (tl.num_programs(1) * blocks).to(tl.int32) * BLOCK,
            CHANNELS,
            WINDOW,
            BLOCK,
        )
    if count <= 0 or count > CAPACITY:
        return
    offsets = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    v, k = (offsets // K).to(tl.int64), (offsets % K).to(tl.int64)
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
    value = tl.load(ptr, mask=mask, other=0).to(tl.float32)
    for token in range(count):
        uv = tl.load(
            u
            + slot * u_strides[0]
            + head * u_strides[1]
            + token * u_strides[2]
            + v * u_strides[3],
            mask=mask,
            other=0,
        )
        kv = tl.load(
            key
            + slot * k_strides[0]
            + head * k_strides[1]
            + token * k_strides[2]
            + k * k_strides[3],
            mask=mask,
            other=0,
        )
        dv = tl.load(
            decay
            + slot * d_strides[0]
            + head * d_strides[1]
            + token * d_strides[2]
            + k * d_strides[3],
            mask=mask,
            other=0,
        )
        value = value * dv + uv * kv
    tl.store(ptr, value, mask=mask)


# Retraction folds pack pages and slots into one buffer, so these slices may
# start at any element.
@triton.jit(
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
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    page = tl.load(indices + row * index_stride, mask=row < rows, other=0).to(tl.int64)
    slot = tl.load(record_slots + row * slot_stride, mask=row < rows, other=-1).to(
        tl.int64
    )
    # Padding rows carry a page at or below 0, or one past the pool, as the
    # materialize kernel reads them; their slots may belong to others.
    valid = (
        (row < rows) & (page > 0) & (page < pages) & (slot >= 0) & (slot < slot_count)
    )
    # The count and the ring state clear together: an unseeded ring reseeds
    # from the page that now holds the dense state.
    tl.store(retained_slot_state + slot * length_stride, 0, mask=valid)
    tl.store(retained_slot_state + slot * length_stride + 1, 0, mask=valid)


@triton.jit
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
    WINDOW: tl.constexpr,
):
    """Validate one layer/row commit entry and load ``(old, head)`` from ``snapshot``."""
    group = tl.load(groups + layer).to(tl.int64)
    valid = (group >= 0) & (group < group_count)
    source = tl.load(
        reads + group * read_group_stride + row * read_row_stride, mask=valid, other=0
    ).to(tl.int64)
    target = tl.load(
        writes + group * write_group_stride + row * write_row_stride,
        mask=valid,
        other=0,
    ).to(tl.int64)
    pages = tl.load(descriptors + layer * _DESCRIPTOR_COLUMNS + _PAGES).to(tl.int64)
    begin = tl.load(starts + row * query_stride).to(tl.int64)
    count = tl.load(starts + (row + 1) * query_stride).to(tl.int64) - begin
    record_slot = tl.load(record_slots + row * record_slot_stride).to(tl.int64)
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
    take = tl.minimum(
        tl.maximum(tl.load(accepted + row * accepted_stride), 1),
        tl.minimum(count, WINDOW),
    )
    # Every layer of the request shares its slot's count. The verify read it
    # whole when it lies in [0, CAPACITY - WINDOW], else none (the prepare
    # folded the records into the live page), so old + take <= CAPACITY; the
    # prepare's snapshot holds that applied count and the ring head.
    old = tl.load(snapshot + row * 2, mask=valid, other=0)
    head = tl.load(snapshot + row * 2 + 1, mask=valid, other=0).to(tl.int64)
    return source, target, begin, take, old, head, valid, record_slot


@triton.jit
def retained_fold_state_tile(
    source_page,
    live_page,
    u,
    k,
    d,
    head,
    v_start,
    count,
    head_stride,
    value_stride,
    key_stride,
    u_s2,
    u_s3,
    u_s4,
    k_s2,
    k_s3,
    k_s4,
    d_s2,
    d_s3,
    d_s4,
    STATE: tl.constexpr,
    DIM: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fold ``count`` retained records into one ``[ROWS, KEYS]`` state tile in FP32."""
    head64 = head.to(tl.int64)
    keys = tl.arange(0, KEYS)
    key_mask = keys < DIM
    keys64 = keys.to(tl.int64)
    values = v_start + tl.arange(0, ROWS)
    value_mask = values < DIM
    values64 = values.to(tl.int64)
    mask = value_mask[:, None] & key_mask[None, :]
    tile = (
        head64 * head_stride
        + values64[:, None] * value_stride
        + keys64[None, :] * key_stride
    )
    running = tl.load(
        source_page + tile, mask=mask, other=0, eviction_policy="evict_first"
    ).to(tl.float32)
    u_base = u + head64 * u_s2 + values64 * u_s4
    k_base = k + head64 * k_s2 + keys64 * k_s4
    d_base = d + head64 * d_s2 + keys64 * d_s4
    # Positions past the count are identity records (decay 1, u 0, k -0),
    # which leave every value unchanged, a zero's sign included.
    for first in range(0, count, _FOLD_RECORDS):
        for offset in tl.static_range(_FOLD_RECORDS):
            position = first + offset
            present = position < count
            pos64 = position.to(tl.int64)
            uv = tl.load(
                u_base + pos64 * u_s3,
                mask=value_mask & present,
                other=0.0,
            )
            kv = tl.load(
                k_base + pos64 * k_s3,
                mask=key_mask & present,
                other=-0.0,
                eviction_policy="evict_last",
            )
            dv = tl.load(
                d_base + pos64 * d_s3,
                mask=key_mask & present,
                other=1.0,
                eviction_policy="evict_last",
            )
            running = tl.fma(uv[:, None], kv[None, :], running * dv[None, :])
    tl.store(
        live_page + tile, running.to(STATE), mask=mask, eviction_policy="evict_first"
    )


@triton.jit
def retained_fold_ended_request(
    descriptors,
    correction,
    retained_key,
    retained_decay,
    layer,
    target,
    record_slot,
    count,
    split,
    u_s0,
    u_s1,
    u_s2,
    u_s3,
    u_s4,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    k_s4,
    d_s0,
    d_s1,
    d_s2,
    d_s3,
    d_s4,
    CAPACITY: tl.constexpr,
    STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Fold a slot's first ``count`` records into its live page's dense state."""
    if count <= 0 or count > CAPACITY:
        return
    # Bounds the fold loop's trip count by CAPACITY for the compiler.
    count = tl.minimum(count, CAPACITY)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    state = tl.load(base + _STATE).to(tl.pointer_type(STATE))
    page_stride = tl.load(base + _STATE_PAGE_STRIDE).to(tl.int64)
    head_stride = tl.load(base + _STATE_HEAD_STRIDE).to(tl.int64)
    value_stride = tl.load(base + _STATE_VALUE_STRIDE).to(tl.int64)
    key_stride = tl.load(base + _STATE_KEY_STRIDE).to(tl.int64)
    u = correction + record_slot * u_s0 + layer * u_s1
    k = retained_key + record_slot * k_s0 + layer * k_s1
    d = retained_decay + record_slot * d_s0 + layer * d_s1
    page = state + target * page_stride
    for head in range(split, HEADS, SPLITS):
        for v_start in range(0, DIM, ROWS):
            retained_fold_state_tile(
                page,
                page,
                u,
                k,
                d,
                head,
                v_start,
                count,
                head_stride,
                value_stride,
                key_stride,
                u_s2,
                u_s3,
                u_s4,
                k_s2,
                k_s3,
                k_s4,
                d_s2,
                d_s3,
                d_s4,
                STATE,
                DIM,
                KEYS,
                ROWS,
            )


@triton.jit
def retained_ring_row(row, WINDOW: tl.constexpr):
    """Wrap a ring row index into ``[0, WINDOW + 3)`` using one compare/add."""
    row = tl.where(
        row >= WINDOW + _QKV_RING_HISTORY, row - (WINDOW + _QKV_RING_HISTORY), row
    )
    return tl.where(row < 0, row + (WINDOW + _QKV_RING_HISTORY), row)


@triton.jit
def retained_materialize_conv(
    qkv_ring_rows,
    qkv_ring_row_stride,
    conv_page,
    channel_stride,
    tap_stride,
    last,
    first_channel,
    channel_step,
    CHANNELS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy the 3 ring rows before ``last`` (oldest first) into the live page's ``conv_state``."""
    lanes = tl.arange(0, BLOCK)
    row0 = retained_ring_row(last - 3, WINDOW).to(tl.int64) * qkv_ring_row_stride
    row1 = retained_ring_row(last - 2, WINDOW).to(tl.int64) * qkv_ring_row_stride
    row2 = retained_ring_row(last - 1, WINDOW).to(tl.int64) * qkv_ring_row_stride
    for start in range(first_channel, CHANNELS, channel_step):
        channel = (start + lanes).to(tl.int64)
        mask = channel < CHANNELS
        x0 = tl.load(qkv_ring_rows + row0 + channel, mask=mask, other=0)
        x1 = tl.load(qkv_ring_rows + row1 + channel, mask=mask, other=0)
        x2 = tl.load(qkv_ring_rows + row2 + channel, mask=mask, other=0)
        ptr = conv_page + channel * channel_stride
        tl.store(ptr, x0, mask=mask)
        tl.store(ptr + tap_stride, x1, mask=mask)
        tl.store(ptr + 2 * tap_stride, x2, mask=mask)


@triton.jit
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
    WINDOW: tl.constexpr,
    GROUPS: tl.constexpr,
    LAYERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Publish updated ``(count, qkv_ring_state)`` (or ``(0, 0)`` if stopped) for carried rows."""
    lanes = tl.arange(0, BLOCK)
    row = block.to(tl.int64) * BLOCK + lanes
    in_batch = row < batch
    # Every layer shares the State pool's page count.
    pages = tl.load(descriptors + _PAGES).to(tl.int64)
    begin = tl.load(starts + row * query_stride, mask=in_batch, other=0).to(tl.int64)
    count = (
        tl.load(starts + (row + 1) * query_stride, mask=in_batch, other=0).to(tl.int64)
        - begin
    )
    record_slot = tl.load(
        record_slots + row * record_slot_stride, mask=in_batch, other=-1
    ).to(tl.int64)
    request_slot = tl.load(
        request_slots + row * request_slot_stride, mask=in_batch, other=-1
    ).to(tl.int64)
    take = tl.load(accepted + row * accepted_stride, mask=in_batch, other=0)
    old = tl.load(snapshot + row * 2, mask=in_batch, other=0)
    head = tl.load(snapshot + row * 2 + 1, mask=in_batch, other=0)
    layer = tl.arange(0, LAYERS)
    layer_groups = tl.load(groups + layer, mask=layer < layers, other=-1)
    paged = tl.zeros([BLOCK], dtype=tl.int32)
    for group in tl.static_range(GROUPS):
        present = in_batch & (group < group_count)
        source = tl.load(
            reads + read_group_stride.to(tl.int64) * group + row * read_row_stride,
            mask=present,
            other=0,
        ).to(tl.int64)
        target = tl.load(
            writes + write_group_stride.to(tl.int64) * group + row * write_row_stride,
            mask=present,
            other=0,
        ).to(tl.int64)
        # A group carries rows only when a launched layer lists it.
        listed = tl.max((layer_groups == group).to(tl.int32), 0) > 0
        paged += (
            listed & (source > 0) & (source < pages) & (target > 0) & (target < pages)
        ).to(tl.int32)
    # The stop flags are indexed by request slot; out-of-range reads as not ended.
    stopped = tl.load(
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
    take = tl.minimum(tl.maximum(take, 1), tl.minimum(count, WINDOW))
    head = head + take
    head = tl.where(
        head >= WINDOW + _QKV_RING_HISTORY, head - (WINDOW + _QKV_RING_HISTORY), head
    )
    slot_state = retained_slot_state + record_slot * state_stride
    tl.store(slot_state, tl.where(stopped, 0, old + take).to(tl.int32), mask=carried)
    tl.store(slot_state + 1, tl.where(stopped, 0, head + 1).to(tl.int32), mask=carried)


@triton.jit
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
    u_s0,
    u_s1,
    u_s2,
    u_s3,
    u_s4,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    k_s4,
    d_s0,
    d_s1,
    d_s2,
    d_s3,
    d_s4,
    CAPACITY: tl.constexpr,
    WINDOW: tl.constexpr,
    CHANNELS: tl.constexpr,
    CONV: tl.constexpr,
    STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fold records and materialize ring taps into live pages for ended rows only."""
    lanes = tl.arange(0, BLOCK)
    for first in range(0, batch, BLOCK):
        rows = first + lanes
        in_batch = rows < batch
        req_slots = tl.load(
            request_slots + rows.to(tl.int64) * request_slot_stride,
            mask=in_batch,
            other=-1,
        ).to(tl.int64)
        ended = (
            tl.load(
                request_stopped + req_slots * stopped_stride,
                mask=in_batch & (req_slots >= 0) & (req_slots < stopped_count),
                other=0,
            )
            != 0
        )
        row = tl.min(tl.where(ended, rows, batch), 0)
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
                    row.to(tl.int64),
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
                qkv_ring = tl.load(base + _QKV_RING).to(tl.pointer_type(CONV))
                conv = tl.load(base + _CONV).to(tl.pointer_type(CONV))
                qkv_ring_row_stride = tl.load(base + _QKV_RING_ROW_STRIDE).to(tl.int64)
                qkv_ring_slot_stride = tl.load(base + _QKV_RING_SLOT_STRIDE).to(
                    tl.int64
                )
                conv_stride = tl.load(base + _CONV_PAGE_STRIDE).to(tl.int64)
                channel_stride = tl.load(base + _CONV_CHANNEL_STRIDE).to(tl.int64)
                tap_stride = tl.load(base + _CONV_TAP_STRIDE).to(tl.int64)
                # The verify wrote candidate t to ring row (head + t) mod RING:
                # the window after the accepted ones ends at row head + take.
                retained_materialize_conv(
                    qkv_ring + record_slot * qkv_ring_slot_stride,
                    qkv_ring_row_stride,
                    conv + target * conv_stride,
                    channel_stride,
                    tap_stride,
                    head.to(tl.int32) + take.to(tl.int32),
                    split * BLOCK,
                    SPLITS * BLOCK,
                    CHANNELS,
                    WINDOW,
                    BLOCK,
                )
                retained_fold_ended_request(
                    descriptors,
                    correction,
                    retained_key,
                    retained_decay,
                    layer,
                    target,
                    record_slot,
                    (old + take).to(tl.int32),
                    split,
                    u_s0,
                    u_s1,
                    u_s2,
                    u_s3,
                    u_s4,
                    k_s0,
                    k_s1,
                    k_s2,
                    k_s3,
                    k_s4,
                    d_s0,
                    d_s1,
                    d_s2,
                    d_s3,
                    d_s4,
                    CAPACITY,
                    STATE,
                    HEADS,
                    DIM,
                    KEYS,
                    ROWS,
                    SPLITS,
                )
            row = tl.min(tl.where(ended & (rows > row), rows, batch), 0)


# Triton specializes each element of a tuple argument whatever
# do_not_specialize lists, so a stride that follows the batch size -- the row
# stride of a [groups, batch] page table -- is a scalar here. The tuples left
# (records) hold strides fixed by their storage layout.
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
    "u_s0",
    "u_s1",
    "u_s2",
    "u_s3",
    "u_s4",
    "k_s0",
    "k_s1",
    "k_s2",
    "k_s3",
    "k_s4",
    "d_s0",
    "d_s1",
    "d_s2",
    "d_s3",
    "d_s4",
]


# A mixed forward's decode rows follow its extend rows, so accepted and
# request_slots may start at any element.
@triton.jit(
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
    u_s0,
    u_s1,
    u_s2,
    u_s3,
    u_s4,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    k_s4,
    d_s0,
    d_s1,
    d_s2,
    d_s3,
    d_s4,
    WINDOW: tl.constexpr,
    CHANNELS: tl.constexpr,
    CONV: tl.constexpr,
    STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    GROUPS: tl.constexpr,
    LAYERS: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single-launch retained commit: publish programs update replay state; end programs materialize stopped rows."""
    program = tl.program_id(0)
    publishers = tl.cdiv(batch, BLOCK)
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
            (program // SPLITS).to(tl.int64),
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
            u_s0,
            u_s1,
            u_s2,
            u_s3,
            u_s4,
            k_s0,
            k_s1,
            k_s2,
            k_s3,
            k_s4,
            d_s0,
            d_s1,
            d_s2,
            d_s3,
            d_s4,
            CAPACITY,
            WINDOW,
            CHANNELS,
            CONV,
            STATE,
            HEADS,
            DIM,
            KEYS,
            ROWS,
            SPLITS,
            BLOCK,
        )


# Readying retained history for a verify forward, every layer in one launch.
# Shared by both vendors. As for the commit, the page tables' strides are
# scalars, since a table's row stride follows the padded batch size; the
# record stride tuples are fixed by the records' storage.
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


@triton.jit(do_not_specialize=_PREPARE_RUNTIME_ARGUMENTS)
def retained_batched_prepare_kernel(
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
    CAPACITY: tl.constexpr,
    WINDOW: tl.constexpr,
    CHANNELS: tl.constexpr,
    CONV: tl.constexpr,
    STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    SEED_BLOCK: tl.constexpr,
):
    """Prepare retained verify: snapshot ``(eff, head)``, seed unseeded rings, copy moved bases, and fold overflows."""
    layer, row = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    pages = tl.load(base + _PAGES).to(tl.int64)
    group = tl.load(groups + layer).to(tl.int64)
    listed = (group >= 0) & (group < group_count)
    source = tl.load(
        sources + group * source_group_stride + row * source_row_stride,
        mask=listed,
        other=0,
    ).to(tl.int64)
    live = tl.load(
        lives + group * live_group_stride + row * live_row_stride,
        mask=listed,
        other=0,
    ).to(tl.int64)
    begin = tl.load(starts + row * query_stride).to(tl.int64)
    tokens = tl.load(starts + (row + 1) * query_stride).to(tl.int64) - begin
    slot = tl.load(record_slots + row * record_slot_stride).to(tl.int64)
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
    count = tl.load(retained_slot_state + slot * state_stride, mask=resident, other=0)
    qkv_ring_state = tl.load(
        retained_slot_state + slot * state_stride + 1, mask=resident, other=0
    )
    overflow = (count < 0) | (count > CAPACITY - WINDOW)
    if (layer == 0) & (tl.program_id(2) == 0):
        tl.store(snapshot + row * 2, tl.where(overflow, 0, count))
        tl.store(
            snapshot + row * 2 + 1,
            tl.where(qkv_ring_state > 0, qkv_ring_state - 1, _QKV_RING_HISTORY),
        )
    if active & (qkv_ring_state == 0):
        # Seed ring rows 0..2 with the taps the verify read from the page
        # before the ring held them, oldest first.
        qkv_ring = tl.load(base + _QKV_RING).to(tl.pointer_type(CONV))
        conv = tl.load(base + _CONV).to(tl.pointer_type(CONV))
        qkv_ring_row_stride = tl.load(base + _QKV_RING_ROW_STRIDE).to(tl.int64)
        qkv_ring_slot_stride = tl.load(base + _QKV_RING_SLOT_STRIDE).to(tl.int64)
        conv_stride = tl.load(base + _CONV_PAGE_STRIDE).to(tl.int64)
        channel_stride = tl.load(base + _CONV_CHANNEL_STRIDE).to(tl.int64)
        tap_stride = tl.load(base + _CONV_TAP_STRIDE).to(tl.int64)
        taps = conv + source * conv_stride
        rows = qkv_ring + slot * qkv_ring_slot_stride
        lanes = tl.arange(0, SEED_BLOCK)
        first = tl.program_id(2) * SEED_BLOCK
        for start in range(first, CHANNELS, tl.num_programs(2) * SEED_BLOCK):
            channel = (start + lanes).to(tl.int64)
            mask = channel < CHANNELS
            for tap in tl.static_range(_QKV_RING_HISTORY):
                value = tl.load(
                    taps + channel * channel_stride + tap * tap_stride,
                    mask=mask,
                    other=0,
                )
                tl.store(rows + tap * qkv_ring_row_stride + channel, value, mask=mask)
    if not (active & (overflow | (source != live))):
        return
    # The bound keeps the fold loop's trip count known to the compiler.
    count = tl.minimum(
        tl.where(overflow & (count > 0) & (count <= CAPACITY), count, 0), CAPACITY
    )
    state = tl.load(base + _STATE).to(tl.pointer_type(STATE))
    page_stride = tl.load(base + _STATE_PAGE_STRIDE).to(tl.int64)
    head_stride = tl.load(base + _STATE_HEAD_STRIDE).to(tl.int64)
    value_stride = tl.load(base + _STATE_VALUE_STRIDE).to(tl.int64)
    key_stride = tl.load(base + _STATE_KEY_STRIDE).to(tl.int64)
    source_page = state + source * page_stride
    live_page = state + live * page_stride
    u = correction + slot * correction_strides[0] + layer * correction_strides[1]
    k = retained_key + slot * key_strides[0] + layer * key_strides[1]
    d = retained_decay + slot * decay_strides[0] + layer * decay_strides[1]
    keys = tl.arange(0, KEYS)
    key_mask = keys < DIM
    keys64 = keys.to(tl.int64)
    for head in range(tl.program_id(2), HEADS, tl.num_programs(2)):
        head64 = head.to(tl.int64)
        for start in range(0, DIM, ROWS):
            values = start + tl.arange(0, ROWS)
            value_mask = values < DIM
            values64 = values.to(tl.int64)
            mask = value_mask[:, None] & key_mask[None, :]
            tile = (
                head64 * head_stride
                + values64[:, None] * value_stride
                + keys64[None, :] * key_stride
            )
            running = tl.load(source_page + tile, mask=mask, other=0).to(tl.float32)
            # Positions past the count are identity records (decay 1, u 0,
            # k -0), which leave every value unchanged, a zero's sign included.
            for first in range(0, count, _FOLD_RECORDS):
                for offset in tl.static_range(_FOLD_RECORDS):
                    position = first + offset
                    present = position < count
                    pos64 = position.to(tl.int64)
                    uv = tl.load(
                        u
                        + head64 * correction_strides[2]
                        + pos64 * correction_strides[3]
                        + values64 * correction_strides[4],
                        mask=value_mask & present,
                        other=0.0,
                    )
                    kv = tl.load(
                        k
                        + head64 * key_strides[2]
                        + pos64 * key_strides[3]
                        + keys64 * key_strides[4],
                        mask=key_mask & present,
                        other=-0.0,
                    )
                    dv = tl.load(
                        d
                        + head64 * decay_strides[2]
                        + pos64 * decay_strides[3]
                        + keys64 * decay_strides[4],
                        mask=key_mask & present,
                        other=1.0,
                    )
                    running = running * dv[None, :] + uv[:, None] * kv[None, :]
            tl.store(live_page + tile, running.to(STATE), mask=mask)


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
@triton.jit(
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
    CAPACITY: tl.constexpr,
    WINDOW: tl.constexpr,
    CHANNELS: tl.constexpr,
    CONV: tl.constexpr,
    STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    CONV_BLOCK: tl.constexpr,
):
    """Fold accepted records and seeded ring taps into CSR-grouped live pages."""
    layer, local_row = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    pages_cap = tl.load(base + _PAGES).to(tl.int64)
    group = tl.load(groups + layer).to(tl.int64)
    listed = (group >= 0) & (group < group_count)
    g_begin = tl.load(
        group_starts + group * group_start_stride, mask=listed, other=0
    ).to(tl.int64)
    g_end = tl.load(
        group_starts + (group + 1) * group_start_stride, mask=listed, other=0
    ).to(tl.int64)
    if not (listed & (local_row < g_end - g_begin)):
        return
    idx = g_begin + local_row
    page = tl.load(pages + idx * page_stride).to(tl.int64)
    slot = tl.load(record_slots + idx * record_slot_stride).to(tl.int64)
    if not ((page > 0) & (page < pages_cap) & (slot >= 0) & (slot < record_slot_count)):
        return
    count = tl.load(retained_slot_state + slot * state_stride)
    seeded = tl.load(retained_slot_state + slot * state_stride + 1)
    if seeded > 0:
        qkv_ring = tl.load(base + _QKV_RING).to(tl.pointer_type(CONV))
        conv = tl.load(base + _CONV).to(tl.pointer_type(CONV))
        qkv_ring_row_stride = tl.load(base + _QKV_RING_ROW_STRIDE).to(tl.int64)
        qkv_ring_slot_stride = tl.load(base + _QKV_RING_SLOT_STRIDE).to(tl.int64)
        conv_stride = tl.load(base + _CONV_PAGE_STRIDE).to(tl.int64)
        channel_stride = tl.load(base + _CONV_CHANNEL_STRIDE).to(tl.int64)
        tap_stride = tl.load(base + _CONV_TAP_STRIDE).to(tl.int64)
        retained_materialize_conv(
            qkv_ring + slot * qkv_ring_slot_stride,
            qkv_ring_row_stride,
            conv + page * conv_stride,
            channel_stride,
            tap_stride,
            seeded - 1,
            tl.program_id(2) * CONV_BLOCK,
            tl.num_programs(2) * CONV_BLOCK,
            CHANNELS,
            WINDOW,
            CONV_BLOCK,
        )
    if count <= 0 or count > CAPACITY:
        return
    # A no-op at run time: the guard above returned for counts past CAPACITY,
    # but the compiler does not carry that bound past the branch, so this
    # minimum is what bounds the fold loop's trip count by CAPACITY.
    count = tl.minimum(count, CAPACITY)
    state = tl.load(base + _STATE).to(tl.pointer_type(STATE))
    state_page_stride = tl.load(base + _STATE_PAGE_STRIDE).to(tl.int64)
    head_stride = tl.load(base + _STATE_HEAD_STRIDE).to(tl.int64)
    value_stride = tl.load(base + _STATE_VALUE_STRIDE).to(tl.int64)
    key_stride = tl.load(base + _STATE_KEY_STRIDE).to(tl.int64)
    live_page = state + page * state_page_stride
    u = correction + slot * correction_strides[0] + layer * correction_strides[1]
    k = retained_key + slot * key_strides[0] + layer * key_strides[1]
    d = retained_decay + slot * decay_strides[0] + layer * decay_strides[1]
    keys = tl.arange(0, KEYS)
    key_mask = keys < DIM
    keys64 = keys.to(tl.int64)
    for head in range(tl.program_id(2), HEADS, tl.num_programs(2)):
        head64 = head.to(tl.int64)
        for start in range(0, DIM, ROWS):
            values = start + tl.arange(0, ROWS)
            value_mask = values < DIM
            values64 = values.to(tl.int64)
            mask = value_mask[:, None] & key_mask[None, :]
            tile = (
                head64 * head_stride
                + values64[:, None] * value_stride
                + keys64[None, :] * key_stride
            )
            running = tl.load(live_page + tile, mask=mask, other=0).to(tl.float32)
            for first in range(0, count, _FOLD_RECORDS):
                for offset in tl.static_range(_FOLD_RECORDS):
                    position = first + offset
                    present = position < count
                    pos64 = position.to(tl.int64)
                    uv = tl.load(
                        u
                        + head64 * correction_strides[2]
                        + pos64 * correction_strides[3]
                        + values64 * correction_strides[4],
                        mask=value_mask & present,
                        other=0.0,
                    )
                    kv = tl.load(
                        k
                        + head64 * key_strides[2]
                        + pos64 * key_strides[3]
                        + keys64 * key_strides[4],
                        mask=key_mask & present,
                        other=-0.0,
                    )
                    dv = tl.load(
                        d
                        + head64 * decay_strides[2]
                        + pos64 * decay_strides[3]
                        + keys64 * decay_strides[4],
                        mask=key_mask & present,
                        other=1.0,
                    )
                    running = running * dv[None, :] + uv[:, None] * kv[None, :]
            tl.store(live_page + tile, running.to(STATE), mask=mask)
