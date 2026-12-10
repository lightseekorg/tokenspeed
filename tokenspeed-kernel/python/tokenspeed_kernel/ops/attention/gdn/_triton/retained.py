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
                value_head = tile // (NK * NV)
                key_head = value_head // (HV // H)
                keys = (tile % NK) * BK + tl.arange(0, BK)
                values = (tile // NK % NV) * BV + tl.arange(0, BV)
                offset = value_head * V * K + values[:, None] * K + keys[None, :]
                mask = (values < V)[:, None] & (keys < K)[None, :]
                source_tile = base + source * stride + offset
                slot_records = layer_records + slot * slot_stride
                if SINGLE_HISTORY_TILE and length > 0:
                    # Prepare the history operands before allocating the state tile
                    # in registers. A single tile needs no replay loop.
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
                    state = tl.load(source_tile, mask & (source > 0), 0.0).to(
                        tl.float32
                    )
                    scaled = tl.where(base_decay > 0, state * base_decay, 0.0)
                    state = gdn_history_dot(
                        corrections, normalized_keys, scaled, DOT_PRECISION
                    )
                else:
                    state = tl.load(source_tile, mask & (source > 0), 0.0).to(
                        tl.float32
                    )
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
                tl.store(base + destination * stride + offset, state, mask)


@triton.jit(
    do_not_specialize=[
        "batch",
        "slot_count",
        "request_count",
        "read_stride",
        "write_stride",
    ]
)
def gdn_retained_round_kernel(
    slot_state,
    slots,
    read_pages,
    write_pages,
    request_slots,
    stopped,
    accepted,
    prepared_lengths,
    prepared_heads,
    fold_lengths,
    fold_heads,
    selected,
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
):
    """Prepare effective lengths or commit accepted lengths and select writebacks."""
    group = tl.arange(0, GROUP_BLOCK).to(tl.int64)
    count = tl.full((), 0, tl.int32)
    for first in range(tl.cdiv(batch, BLOCK)):
        row = first.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        within = row < batch
        slot = tl.load(slots + row, within, 0).to(tl.int64)
        page_mask = (group[:, None] < GROUPS) & within[None, :]
        destination = tl.load(
            write_pages + group[:, None] * write_stride + row[None, :], page_mask, -1
        )
        live = within & (slot > 0) & (slot < slot_count - 1)
        live &= tl.sum((destination > 0).to(tl.int32), 0) > 0
        if ACCEPT:
            request = tl.load(request_slots + row, within, 0).to(tl.int64)
            live &= (request > 0) & (request < request_count - 1)
            ended = tl.load(stopped + request, live, False)
            # Every live verify commits at least its target token.
            keep = tl.maximum(1, tl.minimum(WIDTH, tl.load(accepted + row, within, 0)))
            length = tl.load(prepared_lengths + row, within, 0) + keep
            previous_head = tl.load(prepared_heads + row, within, 0)
            head = (tl.where(previous_head > 0, previous_head - 1, TAPS) + keep) % (
                WIDTH + TAPS
            ) + 1
            tl.store(slot_state + slot * 2, tl.where(ended, 0, length), live)
            tl.store(slot_state + slot * 2 + 1, tl.where(ended, 0, head), live)
            fold = live & ended
            tl.store(fold_heads + row, tl.where(fold, head, 0), within)
        else:
            source = tl.load(
                read_pages + group[:, None] * read_stride + row[None, :], page_mask, -1
            )
            moves = (
                tl.sum(((source != destination) & (destination > 0)).to(tl.int32), 0)
                > 0
            )
            saved = tl.load(slot_state + slot * 2, live, 0)
            head = tl.load(slot_state + slot * 2 + 1, live, 0)
            overflow = saved > CAPACITY - WIDTH
            tl.store(prepared_lengths + row, tl.where(overflow, 0, saved), within)
            tl.store(prepared_heads + row, head, within)
            length = tl.where(overflow, saved, 0)
            fold = live & (moves | overflow)
        tl.store(fold_lengths + row, length, within)
        prefix = tl.cumsum(fold.to(tl.int32))
        tl.store(selected + (count + prefix - 1).to(tl.int64), row.to(tl.int32), fold)
        count += tl.sum(fold.to(tl.int32))
    tl.store(selected + batch, count)


@triton.jit(
    do_not_specialize=[
        "batch",
        "slots_count",
        "ring_slot_stride",
        "ring_layer_stride",
        "page_stride",
    ]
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
                channel = (work % TILES) * BLOCK + tl.arange(0, BLOCK)
                destination = base + page * conv_page_stride + channel * channel_stride
                ring_base = ring + layer * ring_layer_stride + slot * ring_slot_stride
                for tap in tl.static_range(TAPS):
                    source = head - 1 - TAPS + tap
                    source = tl.where(source < 0, source + RING_ROWS, source)
                    value = tl.load(
                        ring_base + source.to(tl.int64) * CHANNELS + channel,
                        mask=channel < CHANNELS,
                        other=0.0,
                    )
                    tl.store(destination + tap * tap_stride, value, channel < CHANNELS)
