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

"""Replay of saved GDN rank-one updates onto a tile of a dense checkpoint."""

from tokenspeed_kernel._triton import tl, triton

GDN_HISTORY_TILE: tl.constexpr = tl.constexpr(16)


@triton.jit
def gdn_history_tile(
    records,
    length,
    start,
    value_head,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    # Each row stores k, the beta-scaled correction u, and log(decay).
    # The final weight of a correction is the decay of the steps after it.
    WIDTH: tl.constexpr = H * K + HV * (V + 1)
    ranks = tl.arange(0, GDN_HISTORY_TILE)
    offsets = start.to(tl.int64) * GDN_HISTORY_TILE + ranks
    valid = offsets < length
    row = records + offsets * WIDTH
    gates = tl.load(row + H * K + HV * V + value_head, valid, 0.0)
    suffix = tl.cumsum(gates, axis=0, reverse=True)
    after = tl.gather(suffix, tl.minimum(ranks + 1, GDN_HISTORY_TILE - 1), axis=0)
    weights = tl.exp(tl.where(ranks < GDN_HISTORY_TILE - 1, after, 0.0))
    return row, valid, weights, tl.exp(tl.sum(gates, 0))


@triton.jit
def gdn_history_dot(lhs, rhs, accum, PRECISION: tl.constexpr):
    if PRECISION == "bf16":
        lhs_hi = lhs.to(tl.bfloat16)
        rhs_hi = rhs.to(tl.bfloat16)
        lhs_lo = (lhs - lhs_hi.to(tl.float32)).to(tl.bfloat16)
        rhs_lo = (rhs - rhs_hi.to(tl.float32)).to(tl.bfloat16)
        accum = tl.dot(lhs_hi, rhs_hi, accum)
        accum = tl.dot(lhs_hi, rhs_lo, accum)
        accum = tl.dot(lhs_lo, rhs_hi, accum)
    else:
        accum = tl.dot(lhs, rhs, accum, input_precision=PRECISION)
    return accum


@triton.jit
def gdn_history_qk_products(
    accum,
    q,
    k,
    row,
    has_record,
    keys,
    key_head,
    K: tl.constexpr,
    PRECISION: tl.constexpr,
):
    past_k = tl.load(
        row[:, None] + key_head * K + keys[None, :],
        has_record[:, None] & (keys < K)[None, :],
        0,
    )
    qk_rows = tl.reshape(
        tl.permute(tl.join(q, k), (0, 2, 1)), (2 * q.shape[0], q.shape[1])
    )
    return gdn_history_dot(past_k, tl.trans(qk_rows), accum, PRECISION)


@triton.jit
def apply_gdn_history_projection(
    projections,
    history_qk,
    row,
    has_record,
    weights,
    base_decay,
    values,
    value_head,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PRECISION: tl.constexpr,
):
    updates = tl.load(
        row[None, :] + H * K + value_head * V + values[:, None],
        (values < V)[:, None] & has_record[None, :],
        0,
    )
    return gdn_history_dot(
        updates * weights[None, :],
        history_qk,
        tl.where(base_decay > 0, projections * base_decay, 0.0),
        PRECISION,
    )


@triton.jit
def project_gdn_history(
    proj_q,
    proj_k,
    records,
    length,
    p_q,
    p_k,
    norm_q,
    norm_k,
    token_mask,
    values,
    key_head,
    value_head,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    PRECISION: tl.constexpr,
    FIRST_TILE: tl.constexpr,
):
    # Replay in projection space. Each rank-one state update changes just
    # the current query and key products used by the verify solve.
    BV: tl.constexpr = proj_q.shape[0]
    T_BLOCK: tl.constexpr = proj_q.shape[1]
    projections = tl.reshape(tl.join(proj_q, proj_k), (BV, 2 * T_BLOCK))
    for start in range(FIRST_TILE, tl.cdiv(length.to(tl.int64), GDN_HISTORY_TILE)):
        row, has_record, weights, base_decay = gdn_history_tile(
            records, length, start, value_head, H, HV, K, V
        )
        history_qk = tl.zeros((GDN_HISTORY_TILE, 2 * T_BLOCK), tl.float32)
        for kc in tl.range(0, K, BK):
            keys = kc + tl.arange(0, BK)
            mask = token_mask[:, None] & (keys < K)[None, :]
            q = tl.load(p_q + keys[None, :] * Q_STRIDE, mask, 0).to(tl.float32)
            k = tl.load(p_k + keys[None, :] * K_STRIDE, mask, 0).to(tl.float32)
            history_qk = gdn_history_qk_products(
                history_qk,
                q * norm_q[:, None],
                k * norm_k[:, None],
                row,
                has_record,
                keys,
                key_head,
                K,
                PRECISION,
            )
        projections = apply_gdn_history_projection(
            projections,
            history_qk,
            row,
            has_record,
            weights,
            base_decay,
            values,
            value_head,
            H,
            K,
            V,
            PRECISION,
        )
    return tl.split(tl.reshape(projections, (BV, T_BLOCK, 2)))


@triton.jit
def load_gdn_history_updates(
    records,
    length,
    start,
    key_head,
    value_head,
    keys,
    values,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    row, valid, weights, base_decay = gdn_history_tile(
        records, length, start, value_head, H, HV, K, V
    )
    corrections = tl.load(
        row[None, :] + H * K + value_head * V + values[:, None],
        valid[None, :] & (values < V)[:, None],
        0.0,
    )
    normalized_keys = tl.load(
        row[:, None] + key_head * K + keys[None, :],
        valid[:, None] & (keys < K)[None, :],
        0.0,
    )
    return corrections * weights[None, :], normalized_keys, base_decay


@triton.jit
def apply_gdn_history(
    state,
    records,
    length,
    key_head,
    value_head,
    keys,
    values,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    for start in range(tl.cdiv(length.to(tl.int64), GDN_HISTORY_TILE)):
        corrections, normalized_keys, base_decay = load_gdn_history_updates(
            records, length, start, key_head, value_head, keys, values, H, HV, K, V
        )
        scaled = tl.where(base_decay > 0, state * base_decay, 0.0)
        state = gdn_history_dot(corrections, normalized_keys, scaled, DOT_PRECISION)
    return state


@triton.jit
def _fold_retained_tile(
    source_page,
    destination_page,
    has_source,
    slot_records,
    length,
    tile,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SINGLE_HISTORY_TILE: tl.constexpr,
):
    NK: tl.constexpr = tl.cdiv(K, BK)
    NV: tl.constexpr = tl.cdiv(V, BV)
    value_head = tile // (NK * NV)
    key_head = value_head // (HV // H)
    keys = (tile % NK) * BK + tl.arange(0, BK)
    values = (tile // NK % NV) * BV + tl.arange(0, BV)
    offset = value_head * V * K + values[:, None] * K + keys[None, :]
    mask = (values < V)[:, None] & (keys < K)[None, :]
    if SINGLE_HISTORY_TILE and length > 0:
        # Prepare history operands before allocating the dense state tile.
        corrections, normalized_keys, base_decay = load_gdn_history_updates(
            slot_records,
            length,
            tl.full((), 0, tl.int32),
            key_head,
            value_head,
            keys,
            values,
            H,
            HV,
            K,
            V,
        )
        state = tl.load(source_page + offset, mask & has_source, 0.0).to(tl.float32)
        state = tl.where(base_decay > 0, state * base_decay, 0.0)
        state = gdn_history_dot(corrections, normalized_keys, state, DOT_PRECISION)
    else:
        state = tl.load(source_page + offset, mask & has_source, 0.0).to(tl.float32)
        if not SINGLE_HISTORY_TILE:
            state = apply_gdn_history(
                state,
                slot_records,
                length,
                key_head,
                value_head,
                keys,
                values,
                H,
                HV,
                K,
                V,
                DOT_PRECISION,
            )
    tl.store(destination_page + offset, state, mask)


@triton.jit
def _write_retained_taps(
    ring_slot,
    conv_page,
    channel_stride,
    tap_stride,
    head,
    tile,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    RING_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    channel = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    destination = conv_page + channel * channel_stride
    for tap in tl.static_range(TAPS):
        row = head - 1 - TAPS + tap
        row = tl.where(row < 0, row + RING_ROWS, row)
        value = tl.load(
            ring_slot + row.to(tl.int64) * CHANNELS + channel,
            mask=channel < CHANNELS,
            other=0.0,
        )
        tl.store(destination + tap * tap_stride, value, channel < CHANNELS)


@triton.jit(
    do_not_specialize=[
        "batch",
        "slot_stride",
        "layer_stride",
        "read_stride",
        "write_stride",
    ]
)
def gdn_retained_commit_kernel(
    records,
    slots,
    lengths,
    state_addresses,
    state_strides,
    group_indices,
    read_indices,
    write_indices,
    selected,
    batch,
    slot_stride,
    layer_stride,
    read_stride,
    write_stride,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SINGLE_HISTORY_TILE: tl.constexpr,
    GROUPED: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    NK: tl.constexpr = tl.cdiv(K, BK)
    NV: tl.constexpr = tl.cdiv(V, BV)
    TILES: tl.constexpr = HV * NK * NV
    layer = tl.program_id(1).to(tl.int64)
    count = tl.load(selected + batch).to(tl.int64)
    if count > 0:
        base = tl.load(state_addresses + layer).to(tl.pointer_type(STATE_DTYPE))
        stride = tl.load(state_strides + layer)
        layer_records = records + layer * layer_stride
        group = tl.load(group_indices + layer) if GROUPED else layer
        for work in tl.range(
            tl.program_id(0).to(tl.int64),
            count * TILES,
            tl.num_programs(0),
            num_stages=1,
        ):
            tile = (work % TILES).to(tl.int32)
            row = tl.load(selected + work // TILES)
            source = tl.load(read_indices + group * read_stride + row).to(tl.int64)
            destination = tl.load(write_indices + group * write_stride + row).to(
                tl.int64
            )
            length = tl.load(lengths + row)
            if (destination > 0) & ((source != destination) | (length > 0)):
                slot = tl.load(slots + row).to(tl.int64)
                _fold_retained_tile(
                    base + source * stride,
                    base + destination * stride,
                    source > 0,
                    layer_records + slot * slot_stride,
                    length,
                    tile,
                    H,
                    HV,
                    K,
                    V,
                    BK,
                    BV,
                    DOT_PRECISION,
                    SINGLE_HISTORY_TILE,
                )


@triton.jit(
    do_not_specialize=[
        "slot_count",
        "request_count",
        "read_stride",
        "write_stride",
        "record_slot_stride",
        "record_layer_stride",
        "ring_slot_stride",
        "ring_layer_stride",
    ],
    do_not_specialize_on_alignment=["accepted", "request_slots"],
)
def gdn_retained_round_kernel(
    records,
    ring,
    slot_state,
    slots,
    read_pages,
    write_pages,
    request_slots,
    stopped,
    accepted,
    prepared_lengths,
    prepared_heads,
    state_addresses,
    state_strides,
    conv_addresses,
    conv_strides,
    group_indices,
    slot_count,
    request_count,
    read_stride,
    write_stride,
    record_slot_stride,
    record_layer_stride,
    ring_slot_stride,
    ring_layer_stride,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    CONV_BLOCK: tl.constexpr,
    ACCEPT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SINGLE_HISTORY_TILE: tl.constexpr,
    SPLIT_FIRST: tl.constexpr,
):
    """Prepare live pages or publish acceptance in one cross-layer launch."""
    SPLIT_AXIS: tl.constexpr = 0 if SPLIT_FIRST else 2
    row = tl.program_id(2 - SPLIT_AXIS).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    split = tl.program_id(SPLIT_AXIS)
    splits = tl.num_programs(SPLIT_AXIS)
    slot = tl.load(slots + row).to(tl.int64)
    owned = (slot > 0) & (slot < slot_count - 1)
    group = tl.load(group_indices + layer)
    destination = tl.load(write_pages + group * write_stride + row).to(tl.int64)
    if ACCEPT:
        request = tl.load(request_slots + row).to(tl.int64)
        owned &= (request > 0) & (request < request_count - 1)
        ended = tl.load(stopped + request, owned, False)
        keep = tl.maximum(1, tl.minimum(WIDTH, tl.load(accepted + row)))
        length = tl.load(prepared_lengths + row) + keep
        previous_head = tl.load(prepared_heads + row)
        head = (tl.where(previous_head > 0, previous_head - 1, TAPS) + keep) % (
            WIDTH + TAPS
        ) + 1
        if (layer == 0) & (split == 0) & owned:
            # Write slot metadata once. Fold programs read the prepared
            # counts and heads while acceptance publishes the new state.
            groups = tl.arange(0, GROUP_BLOCK).to(tl.int64)
            pages = tl.load(
                write_pages + groups * write_stride + row, groups < GROUPS, -1
            )
            if tl.sum((pages > 0).to(tl.int32), 0) > 0:
                tl.store(slot_state + slot * 2, tl.where(ended, 0, length))
                tl.store(slot_state + slot * 2 + 1, tl.where(ended, 0, head))
        source = destination
        fold = owned & ended & (destination > 0)
    else:
        source = tl.load(read_pages + group * read_stride + row).to(tl.int64)
        count = tl.load(slot_state + slot * 2, owned, 0)
        overflow = count > CAPACITY - WIDTH
        if (layer == 0) & (split == 0):
            head = tl.load(slot_state + slot * 2 + 1, owned, 0)
            tl.store(prepared_lengths + row, tl.where(overflow, 0, count))
            tl.store(prepared_heads + row, head)
        length = tl.where(overflow, count, 0)
        fold = owned & (destination > 0) & ((source != destination) | overflow)

    if fold:
        base = tl.load(state_addresses + layer).to(tl.pointer_type(STATE_DTYPE))
        stride = tl.load(state_strides + layer)
        slot_records = records + layer * record_layer_stride + slot * record_slot_stride
        tiles: tl.constexpr = HV * tl.cdiv(K, BK) * tl.cdiv(V, BV)
        for tile in tl.range(split, tiles, splits, num_stages=1):
            _fold_retained_tile(
                base + source * stride,
                base + destination * stride,
                source > 0,
                slot_records,
                length,
                tile,
                H,
                HV,
                K,
                V,
                BK,
                BV,
                DOT_PRECISION,
                SINGLE_HISTORY_TILE,
            )
        if ACCEPT and TAPS > 0:
            conv = tl.load(conv_addresses + layer).to(
                tl.pointer_type(ring.dtype.element_ty)
            )
            strides = conv_strides + layer * 3
            page_stride = tl.load(strides)
            channel_stride = tl.load(strides + 1)
            tap_stride = tl.load(strides + 2)
            ring_slot = ring + layer * ring_layer_stride + slot * ring_slot_stride
            for tile in tl.range(split, tl.cdiv(CHANNELS, CONV_BLOCK), splits):
                _write_retained_taps(
                    ring_slot,
                    conv + destination * page_stride,
                    channel_stride,
                    tap_stride,
                    head,
                    tile,
                    CHANNELS,
                    TAPS,
                    WIDTH + TAPS,
                    CONV_BLOCK,
                )


@triton.jit(
    do_not_specialize=[
        "batch",
        "slots_count",
        "ring_slot_stride",
        "ring_layer_stride",
        "page_stride",
    ],
    # A single-layer writeback passes these tables from an odd 8-byte offset.
    do_not_specialize_on_alignment=["conv_addresses", "conv_strides", "group_indices"],
)
def gdn_retained_conv_writeback_kernel(
    ring,
    slots,
    heads,
    pages,
    selected,
    conv_addresses,
    conv_strides,
    group_indices,
    batch,
    slots_count,
    ring_slot_stride,
    ring_layer_stride,
    page_stride,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    RING_ROWS: tl.constexpr,
    CONV_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    TILES: tl.constexpr = tl.cdiv(CHANNELS, BLOCK)
    layer = tl.program_id(1).to(tl.int64)
    count = tl.load(selected + batch).to(tl.int64)
    if count > 0:
        base = tl.load(conv_addresses + layer).to(tl.pointer_type(CONV_DTYPE))
        stride = conv_strides + layer * 3
        group = tl.load(group_indices + layer)
        conv_page_stride = tl.load(stride)
        channel_stride = tl.load(stride + 1)
        tap_stride = tl.load(stride + 2)
        for work in tl.range(
            tl.program_id(0).to(tl.int64), count * TILES, tl.num_programs(0)
        ):
            row = tl.load(selected + work // TILES).to(tl.int64)
            page = tl.load(pages + group * page_stride + row).to(tl.int64)
            slot = tl.load(slots + row).to(tl.int64)
            head = tl.load(heads + row)
            if (page > 0) & (slot > 0) & (slot < slots_count - 1) & (head > 0):
                _write_retained_taps(
                    ring + layer * ring_layer_stride + slot * ring_slot_stride,
                    base + page * conv_page_stride,
                    channel_stride,
                    tap_stride,
                    head,
                    work % TILES,
                    CHANNELS,
                    TAPS,
                    RING_ROWS,
                    BLOCK,
                )


@triton.jit(
    do_not_specialize=[
        "slot_count",
        "record_slot_stride",
        "ring_slot_stride",
        "initial_stride",
        "conv_page_stride",
        "conv_channel_stride",
        "conv_tap_stride",
    ],
)
def gdn_retained_prefill_kernel(
    records,
    ring,
    slot_state,
    slots,
    initial,
    has_history,
    conv,
    live_pages,
    slot_count,
    record_slot_stride,
    ring_slot_stride,
    initial_stride,
    conv_page_stride,
    conv_channel_stride,
    conv_tap_stride,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SINGLE_HISTORY_TILE: tl.constexpr,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    RING_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    page = tl.load(live_pages + row).to(tl.int64)
    if (slot > 0) & (slot < slot_count - 1) & (page > 0):
        length = tl.load(slot_state + slot * 2)
        head = tl.load(slot_state + slot * 2 + 1)
        if (length > 0) | (head > 0):
            if split == 0:
                tl.store(has_history + row, True)
        if length > 0:
            base = initial + row * initial_stride
            slot_records = records + slot * record_slot_stride
            tiles: tl.constexpr = HV * tl.cdiv(K, BK) * tl.cdiv(V, BV)
            for tile in tl.range(split, tiles, tl.num_programs(1), num_stages=1):
                _fold_retained_tile(
                    base,
                    base,
                    True,
                    slot_records,
                    length,
                    tile,
                    H,
                    HV,
                    K,
                    V,
                    BK,
                    BV,
                    DOT_PRECISION,
                    SINGLE_HISTORY_TILE,
                )
        if TAPS > 0 and head > 0:
            for tile in tl.range(split, tl.cdiv(CHANNELS, BLOCK), tl.num_programs(1)):
                _write_retained_taps(
                    ring + slot * ring_slot_stride,
                    conv + page * conv_page_stride,
                    conv_channel_stride,
                    conv_tap_stride,
                    head,
                    tile,
                    CHANNELS,
                    TAPS,
                    RING_ROWS,
                    BLOCK,
                )


@triton.jit(
    do_not_specialize=[
        "batch",
        "source_stride",
        "copy_slots",
        "use_actual_bs_ptr",
        "mask_zero_counts",
        "slot_count",
        "request_count",
        "read_stride",
        "write_stride",
    ],
    do_not_specialize_on_alignment=[
        "slots",
        "source_slots",
        "actual_bs_dev",
        "read_pages",
        "write_pages",
        "request_slots",
        "stopped",
        "accepted",
        "prepared_lengths",
        "prepared_heads",
        "selected_rows",
        "selected_lens",
        "selected_heads",
        "selected_count",
    ],
)
def gdn_retained_round_select_kernel(
    slot_state,
    slots,
    read_pages,
    write_pages,
    request_slots,
    stopped,
    accepted,
    prepared_lengths,
    prepared_heads,
    selected_rows,
    selected_lens,
    selected_heads,
    selected_count,
    source_slots,
    actual_bs_dev,
    source_stride,
    copy_slots,
    use_actual_bs_ptr,
    mask_zero_counts,
    batch,
    slot_count,
    request_count,
    read_stride,
    write_stride,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    TAPS: tl.constexpr,
    ACCEPT: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Update per-row retained metadata and compact rows needing dense folding."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    live_batch = batch
    if use_actual_bs_ptr:
        live_batch = tl.maximum(0, tl.minimum(batch, tl.load(actual_bs_dev)))
    count = tl.full((), 0, tl.int32)
    groups = tl.arange(0, GROUP_BLOCK).to(tl.int64)
    gmask = groups < GROUPS
    for first in range(tl.cdiv(batch, BLOCK)):
        row = first.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = row < live_batch
        if copy_slots:
            slot = tl.load(source_slots + row * source_stride, valid, 0).to(tl.int64)
            tl.store(slots + row, slot, row < batch)
        else:
            slot = tl.load(slots + row, valid, 0).to(tl.int64)
        owned = valid & (slot > 0) & (slot < slot_count - 1)
        w_pages = tl.load(
            write_pages + groups[:, None] * write_stride + row[None, :],
            gmask[:, None] & valid[None, :],
            -1,
        )
        if ACCEPT:
            request = tl.load(request_slots + row, valid, 0).to(tl.int64)
            owned &= (request > 0) & (request < request_count - 1)
            ended = tl.load(stopped + request, owned, False)
            acc_val = tl.load(accepted + row, valid, 0)
            keep_n = tl.maximum(1, tl.minimum(WIDTH, acc_val)).to(tl.int32)
            length = tl.load(prepared_lengths + row, valid, 0) + keep_n
            prev_head = tl.load(prepared_heads + row, valid, 0)
            head = (tl.where(prev_head > 0, prev_head - 1, TAPS) + keep_n) % (
                WIDTH + TAPS
            ) + 1
            any_pos = tl.sum((w_pages > 0).to(tl.int32), axis=0) > 0
            pub = owned & any_pos & ((mask_zero_counts == 0) | (acc_val > 0))
            tl.store(slot_state + slot * 2, tl.where(ended, 0, length), pub)
            tl.store(slot_state + slot * 2 + 1, tl.where(ended, 0, head), pub)
            keep_row = pub & ended
            sel_len = length
            sel_head = head
        else:
            cnt = tl.load(slot_state + slot * 2, owned, 0)
            head = tl.load(slot_state + slot * 2 + 1, owned, 0)
            overflow = cnt > CAPACITY - WIDTH
            tl.store(prepared_lengths + row, tl.where(overflow, 0, cnt), row < batch)
            tl.store(prepared_heads + row, head, row < batch)
            r_pages = tl.load(
                read_pages + groups[:, None] * read_stride + row[None, :],
                gmask[:, None] & valid[None, :],
                -1,
            )
            need_any = (
                tl.sum(
                    ((w_pages > 0) & ((r_pages != w_pages) | overflow[None, :])).to(
                        tl.int32
                    ),
                    axis=0,
                )
                > 0
            )
            keep_row = owned & need_any
            sel_len = tl.where(overflow, cnt, 0)
            sel_head = head

        prefix = tl.cumsum(keep_row.to(tl.int32), axis=0)
        idx = (count + prefix - 1).to(tl.int64)
        tl.store(selected_rows + idx, row.to(tl.int32), keep_row)
        tl.store(selected_lens + idx, sel_len.to(tl.int32), keep_row)
        if ACCEPT:
            tl.store(selected_heads + idx, sel_head.to(tl.int32), keep_row)
        count += tl.sum(keep_row.to(tl.int32), axis=0)
    tl.store(selected_count, count)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "read_stride",
        "write_stride",
        "record_slot_stride",
        "record_layer_stride",
    ],
    do_not_specialize_on_alignment=[
        "slots",
        "read_pages",
        "write_pages",
        "selected_rows",
        "selected_lens",
        "selected_count",
    ],
)
def gdn_retained_round_head_fold_kernel(
    records,
    slots,
    read_pages,
    write_pages,
    selected_rows,
    selected_lens,
    selected_count,
    state_addresses,
    state_strides,
    group_indices,
    read_stride,
    write_stride,
    record_slot_stride,
    record_layer_stride,
    LAYERS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Work-stealing per-value-head fold for single-tile retained history.

    Loads normalized keys and decay weights once per ``(row, layer, value_head)``
    and streams ``BV``-row strips of the dense state with ``evict_first``.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    count = tl.load(selected_count).to(tl.int64)
    if count <= 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    NV: tl.constexpr = tl.cdiv(V, BV)
    total_heads = count * LAYERS * HV
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    keys = tl.arange(0, BK)
    k_mask = keys < K
    for work in tl.range(pid, total_heads, n_progs, num_stages=1):
        value_head = (work % HV).to(tl.int32)
        rem = work // HV
        layer = rem % LAYERS
        sel = rem // LAYERS
        group = tl.load(group_indices + layer)
        row = tl.load(selected_rows + sel).to(tl.int64)
        source = tl.load(read_pages + group * read_stride + row).to(tl.int64)
        dest = tl.load(write_pages + group * write_stride + row).to(tl.int64)
        length = tl.load(selected_lens + sel)
        if (dest > 0) & ((source != dest) | (length > 0)):
            base = tl.load(state_addresses + layer).to(tl.pointer_type(STATE_DTYPE))
            stride = tl.load(state_strides + layer)
            head_off = value_head.to(tl.int64) * V * K
            src_page = base + source * stride + head_off
            dst_page = base + dest * stride + head_off
            has_source = source > 0
            if length > 0:
                slot = tl.load(slots + row).to(tl.int64)
                slot_records = (
                    records + layer * record_layer_stride + slot * record_slot_stride
                )
                key_head = value_head // (HV // H)
                rec_row, valid, weights, base_decay = gdn_history_tile(
                    slot_records,
                    length,
                    tl.full((), 0, tl.int32),
                    value_head,
                    H,
                    HV,
                    K,
                    V,
                )
                norm_k = tl.load(
                    rec_row[:, None] + key_head * K + keys[None, :],
                    valid[:, None] & k_mask[None, :],
                    0.0,
                )
                for vi in tl.static_range(NV):
                    values = vi * BV + tl.arange(0, BV)
                    v_mask = values < V
                    corr = (
                        tl.load(
                            rec_row[None, :] + H * K + value_head * V + values[:, None],
                            valid[None, :] & v_mask[:, None],
                            0.0,
                        )
                        * weights[None, :]
                    )
                    off = values[:, None] * K + keys[None, :]
                    mask = v_mask[:, None] & k_mask[None, :]
                    state = tl.load(
                        src_page + off,
                        mask & has_source,
                        0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    state = tl.where(base_decay > 0, state * base_decay, 0.0)
                    state = gdn_history_dot(corr, norm_k, state, DOT_PRECISION)
                    tl.store(dst_page + off, state, mask, eviction_policy="evict_first")
            else:
                for vi in tl.static_range(NV):
                    values = vi * BV + tl.arange(0, BV)
                    v_mask = values < V
                    off = values[:, None] * K + keys[None, :]
                    mask = v_mask[:, None] & k_mask[None, :]
                    state = tl.load(
                        src_page + off,
                        mask & has_source,
                        0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    tl.store(dst_page + off, state, mask, eviction_policy="evict_first")
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "read_stride",
        "write_stride",
        "record_slot_stride",
        "record_layer_stride",
        "ring_slot_stride",
        "ring_layer_stride",
    ],
    do_not_specialize_on_alignment=[
        "slots",
        "read_pages",
        "write_pages",
        "selected_rows",
        "selected_lens",
        "selected_heads",
        "selected_count",
    ],
)
def gdn_retained_round_compact_tile_kernel(
    records,
    ring,
    slots,
    read_pages,
    write_pages,
    selected_rows,
    selected_lens,
    selected_heads,
    selected_count,
    state_addresses,
    state_strides,
    conv_addresses,
    conv_strides,
    group_indices,
    read_stride,
    write_stride,
    record_slot_stride,
    record_layer_stride,
    ring_slot_stride,
    ring_layer_stride,
    LAYERS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    CONV_BLOCK: tl.constexpr,
    ACCEPT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SINGLE_HISTORY_TILE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """General work-stealing compact fold (plus conv tap writeback on ACCEPT)."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    count = tl.load(selected_count).to(tl.int64)
    if count <= 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    NK: tl.constexpr = tl.cdiv(K, BK)
    NV: tl.constexpr = tl.cdiv(V, BV)
    TILES: tl.constexpr = HV * NK * NV
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    for work in tl.range(pid, count * LAYERS * TILES, n_progs, num_stages=1):
        tile = (work % TILES).to(tl.int32)
        rem = work // TILES
        layer = rem % LAYERS
        sel = rem // LAYERS
        group = tl.load(group_indices + layer)
        row = tl.load(selected_rows + sel).to(tl.int64)
        dest = tl.load(write_pages + group * write_stride + row).to(tl.int64)
        source = (
            dest
            if ACCEPT
            else tl.load(read_pages + group * read_stride + row).to(tl.int64)
        )
        length = tl.load(selected_lens + sel)
        if (dest > 0) & (ACCEPT | (source != dest) | (length > 0)):
            base = tl.load(state_addresses + layer).to(tl.pointer_type(STATE_DTYPE))
            stride = tl.load(state_strides + layer)
            slot = tl.load(slots + row).to(tl.int64)
            _fold_retained_tile(
                base + source * stride,
                base + dest * stride,
                source > 0,
                records + layer * record_layer_stride + slot * record_slot_stride,
                length,
                tile,
                H,
                HV,
                K,
                V,
                BK,
                BV,
                DOT_PRECISION,
                SINGLE_HISTORY_TILE,
            )
    if ACCEPT and TAPS > 0:
        CONV_TILES: tl.constexpr = tl.cdiv(CHANNELS, CONV_BLOCK)
        for cwork in tl.range(pid, count * LAYERS * CONV_TILES, n_progs):
            ctile = (cwork % CONV_TILES).to(tl.int32)
            rem = cwork // CONV_TILES
            layer = rem % LAYERS
            sel = rem // LAYERS
            group = tl.load(group_indices + layer)
            row = tl.load(selected_rows + sel).to(tl.int64)
            dest = tl.load(write_pages + group * write_stride + row).to(tl.int64)
            if dest > 0:
                slot = tl.load(slots + row).to(tl.int64)
                head = tl.load(selected_heads + sel)
                conv = tl.load(conv_addresses + layer).to(
                    tl.pointer_type(ring.dtype.element_ty)
                )
                strides = conv_strides + layer * 3
                page_stride = tl.load(strides)
                channel_stride = tl.load(strides + 1)
                tap_stride = tl.load(strides + 2)
                ring_slot = ring + layer * ring_layer_stride + slot * ring_slot_stride
                _write_retained_taps(
                    ring_slot,
                    conv + dest * page_stride,
                    channel_stride,
                    tap_stride,
                    head,
                    ctile,
                    CHANNELS,
                    TAPS,
                    WIDTH + TAPS,
                    CONV_BLOCK,
                )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
