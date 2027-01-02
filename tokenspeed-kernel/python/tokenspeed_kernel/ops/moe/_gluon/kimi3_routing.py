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

"""Gfx950 Kimi K3 top-16 routing and block-16 expert sort.

The latent gather uses the same four-wave top-k. The standalone launch
pairs the sort with the TP8 shared experts' BF16 down projection.
"""

from __future__ import annotations

from tokenspeed_kernel._triton import gl, gluon


@gluon.jit
def _k3_add(a, b):
    return a + b


@gluon.jit
def _k3_max_pair(key_a, index_a, key_b, index_b):
    return gl.maximum(key_a, key_b), gl.maximum(index_a, index_b)


@gluon.jit
def _k3_order_pairs(keys, index, flip, AXIS: gl.constexpr, DIMS: gl.constexpr):
    """Order the pairs of hypercube ``keys`` along its ``AXIS``-th inner axis.

    ``triton.language.standard._compare_and_swap``: a pair's left key becomes
    the larger where ``flip`` holds and the smaller elsewhere. Bit
    ``AXIS + 2`` of ``index`` is a key's position along the axis.
    """
    bits = keys.to(gl.int64, bitcast=True)
    partner = bits ^ gl.xor_sum(bits, DIMS - 1 - AXIS, keep_dims=True)
    partner = partner.to(gl.uint64, bitcast=True)
    right = ((index >> (AXIS + 2)) & 1) != 0
    return gl.where((keys > partner) != (flip ^ right), partner, keys)


@gluon.jit
def _k3_top16(keys, index):
    """Return the 16 largest of 1024 distinct ``keys``, in descending order.

    ``triton.language.standard.sort_impl``'s bitonic top-k on a hypercube of
    ``keys``, which hold their position ``index`` four to a thread. The
    runs of 16 lie along lane bits 0-3 (``index`` bits 2-5), so pairs meet
    by lane swizzles, and the first two halvings fold a thread's registers,
    so it holds one key from then on. Flips and sides are bits of ``index``.
    """
    cube = gl.permute(gl.reshape(keys, [2] * 10), [0, 1, 2, 3, 8, 9, 4, 5, 6, 7])
    index = gl.permute(gl.reshape(index, [2] * 10), [0, 1, 2, 3, 8, 9, 4, 5, 6, 7])
    # Sort runs of 16, alternately ascending and descending; the flip of
    # stage 4 is the first halved axis, ``index`` bit 0.
    for stage in gl.static_range(1, 5):
        flip = ((index >> ((stage + 2) * (stage < 4))) & 1) != 0
        for i in gl.static_range(stage):
            cube = _k3_order_pairs(cube, index, flip, stage - 1 - i, 10)
    # The larger halves of two opposite runs form a run holding their top 16.
    # Halvings take ``index`` bits 0, 1, 6, 7, 8 and 9 in turn.
    for i in gl.static_range(5, 11):
        cube, index = gl.reduce((cube, index), 10 - i, _k3_max_pair)
        if i < 10:
            flip = ((index >> (i - 4 + 4 * (i >= 6))) & 1) != 0
        else:
            flip = True
        for j in gl.static_range(4):
            cube = _k3_order_pairs(cube, index, flip, 3 - j, 14 - i)
    return gl.reshape(cube, [16])


@gluon.jit
def _k3_ordered_key(value):
    """Map FP32 ``value`` to a uint32 key that compares as unsigned in the
    same order as the floats, for ``_k3_top16``'s packed keys.

    FP32 bits are sign and magnitude. Setting the sign bit of a non-negative
    value puts it above every negative one, keeping magnitude order; inverting
    every bit of a negative value clears its sign bit and reverses its
    magnitude order, so a more negative value gets a smaller key.
    """
    bits = value.to(gl.uint32, bitcast=True)
    sign = gl.full_like(bits, 0x80000000)
    return bits ^ gl.where((bits & sign) != 0, gl.full_like(bits, 0xFFFFFFFF), sign)


@gluon.jit
def _k3_popcount(words):
    """Count the set bits in each 32-bit lane of the expert arrival ``words``.

    The SWAR population count: each step adds neighboring fields of the
    previous width in parallel, so every field holds the count of its bits.
    The int32 result is each lane's count.
    """
    bits = words.to(gl.uint32, bitcast=True)
    # Each 2-bit field: its count of set bits (0..2), as pair - (pair >> 1).
    bits = bits - ((bits >> 1) & 0x55555555)
    # Each 4-bit field: the sum of its two 2-bit counts (0..4).
    bits = (bits & 0x33333333) + ((bits >> 2) & 0x33333333)
    # Each byte: the sum of its two 4-bit counts (0..8), which cannot carry.
    bits = (bits + (bits >> 4)) & 0x0F0F0F0F
    # Multiplying by 0x01010101 sums the four byte counts into the top byte.
    return ((bits * 0x01010101) >> 24).to(gl.int32)


@gluon.jit
def _k3_down_columns(
    hidden, weight, out, out_stride, rows, tile, BLOCK_M: gl.constexpr
):
    """Project up to 128 rows onto 64 columns, one workgroup per tile."""
    M: gl.constexpr = min(BLOCK_M, 128)
    if BLOCK_M == 256:
        # The larger batches need two row tiles per 64 output columns.
        start = (tile // 112) * 128
        hidden += start * 768
        out += start.to(gl.int64) * out_stride
        rows -= start
        tile %= 112
    # Four wavefronts, each accumulating a (M / 2) x 32 output in FP32.
    # Keep one K slice live at a time. Loading all three together costs
    # another 96 VGPRs per thread at M=64 and lowers occupancy.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 16] if BLOCK_M == 256 else [16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 2],
    )
    left: gl.constexpr = gl.DotOperandLayout(0, parent=mfma, k_width=8)
    right: gl.constexpr = gl.DotOperandLayout(1, parent=mfma, k_width=8)
    a: gl.constexpr = gl.BlockedLayout([1, 8], [2, 32], [4, 1], [1, 0])
    b: gl.constexpr = gl.BlockedLayout([8, 1], [32, 2], [1, 4], [0, 1])
    m = gl.arange(0, M, gl.SliceLayout(1, a))
    n = gl.arange(0, 64, gl.SliceLayout(0, b)) + tile * 64
    ka = gl.arange(0, 256, gl.SliceLayout(0, a))
    kb = gl.arange(0, 256, gl.SliceLayout(1, b))
    acc = gl.zeros([M, 64], gl.float32, mfma)
    for step in gl.static_range(0, 768, 256):
        w = gl.amd.cdna4.buffer_load(
            weight, n[None, :] * 768 + (step + kb)[:, None], cache=".cg"
        )
        x = gl.amd.cdna4.buffer_load(
            hidden, m[:, None] * 768 + (step + ka)[None, :], mask=(m < rows)[:, None]
        )
        acc = gl.amd.cdna4.mfma(
            gl.convert_layout(x, left), gl.convert_layout(w, right), acc
        )
    out_m = gl.arange(0, M, gl.SliceLayout(1, mfma))
    out_n = gl.arange(0, 64, gl.SliceLayout(0, mfma)) + tile * 64
    gl.store(
        out + out_m[:, None].to(gl.int64) * out_stride + out_n[None, :],
        acc.to(gl.bfloat16),
        mask=(out_m < rows)[:, None],
    )


@gluon.jit
def _k3_place_routes(
    masks,
    expert,
    ids,
    weights,
    slots,
    row,
    rows,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    epoch,
    WORDS: gl.constexpr,
):
    """Place either one row or a helper's 16 consecutive rows in stable order."""
    count = gl.full_like(expert, 0)
    ROUTES: gl.constexpr = 256 if WORDS == 8 else 16
    if WORDS == 8:
        token = row * 16 + slots // 16
        active = token < rows
        rank = gl.full_like(ids, 0)
    else:
        token = row
        active = gl.full([16], True, gl.int1, slots.type.layout)
        rank = gl.full_like(expert, 0)
    prefix = (gl.full((), 1, gl.uint32) << (token % 32).to(gl.uint32)) - 1
    for i in gl.static_range(WORDS):
        word = masks.gather(i * 1024 + expert, 0)
        count += _k3_popcount(word)
        if WORDS == 8:
            # Within a helper each lane ranks a different (token, expert).
            word = masks.gather(i * 1024 + ids, 0)
        earlier = gl.where(
            token // 32 == i,
            prefix.to(gl.int32, bitcast=True),
            gl.where(token // 32 > i, -1, 0),
        )
        rank += _k3_popcount(word & earlier)

    padded = ((count + 15) >> 4) << 4
    first = gl.associative_scan(padded, 0, _k3_add) - padded
    if row == 0:
        if WORDS < 8:
            # All producers read the epoch before publishing their ids.
            gl.atomic_add(epoch, 1, sem="relaxed", scope="gpu")
        gl.store(num_valid_ids, gl.sum(padded, 0))
        gl.store(num_valid_ids + 1, rows)

    if WORDS == 8:
        metadata = gl.gather((first << 16) | count, ids, 0)
        base = metadata >> 16
        routed = metadata & 0xFFFF
        target = base + rank
    else:
        # One gather for all three fields. The padded length is at most
        # 128 * 16 + 896 * 15 < 2**14. Rank and count fit in one byte.
        metadata = gl.gather((first << 16) | (rank << 8) | count, ids, 0)
        base = metadata >> 16
        routed = metadata & 255
        target = base + ((metadata >> 8) & 255)
    gl.store(sorted_ids + target, ((slots % 16) << 24) | token, mask=active)
    gl.store(sorted_weights + target, weights, mask=active)
    gl.store(sorted_expert_ids + (target >> 4), ids, mask=active & ((target & 15) == 0))

    # Only an expert's final row writes its padding, one lane per slot.
    pad: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [1, 4], [1, 0])
    picks: gl.constexpr = gl.SliceLayout(1, pad)
    fill = gl.convert_layout(base + routed, picks)
    end = gl.convert_layout(base + (((routed + 15) >> 4) << 4), picks)
    last = (gl.convert_layout(target + 1, picks) == fill) & gl.convert_layout(
        active, picks
    )
    padding = fill[:, None] + gl.arange(0, 16, gl.SliceLayout(0, pad))[None, :]
    gl.store(
        sorted_ids + padding,
        gl.full([ROUTES, 16], 16 << 24, gl.int32, pad) | rows,
        mask=last[:, None] & (padding < end[:, None]),
    )


@gluon.jit
def _k3_sort_pairs(
    pairs,
    counter,
    expert,
    helper,
    helpers,
    rows,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
):
    """Read all atomic (expert, weight) pairs and place one group of 16 rows."""
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    offset = gl.arange(0, 4096, lanes)
    live = offset < rows * 16
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(pairs, 4096 * 8)
    received = gl.amd.cdna4.buffer.atomic_load(desc, offset, sem="relaxed", scope="gpu")
    mem: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    masks = gl.allocate_shared_memory(gl.int32, [8192], mem)
    masks.store(gl.zeros([8192], gl.int32, expert.type.layout))
    gl.barrier()
    while gl.max(((received == 0) & live).to(gl.int32), 0) != 0:
        received = gl.amd.cdna4.buffer.atomic_load(
            desc, offset, sem="relaxed", scope="gpu"
        )
    masks.atomic_scatter_or(
        gl.full_like(offset, 1) << ((offset // 16) % 32),
        offset // 512 * 1024 + received.to(gl.int32) - 1,
        0,
        mask=live,
    )
    # The same lane holds this route in all 16 groups. Select our group
    # in registers without another global read or a 32 KiB LDS gather.
    groups = gl.reshape(received, [16, 256])
    group = gl.arange(0, 16, gl.SliceLayout(1, groups.type.layout))
    pair = gl.convert_layout(
        gl.xor_sum(gl.where(group[:, None] == helper, groups, 0), 0), lanes
    )
    slots = gl.arange(0, 256, lanes)
    token = helper * 16 + slots // 16
    ids = gl.where(token < rows, pair.to(gl.int32) - 1, 0)
    weights = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True)
    # Each helper has consumed its entire snapshot into LDS before its
    # arrival. The last clears the used general scratch for the next call.
    gl.barrier()
    arrived = gl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    if arrived == helpers - 1:
        gl.store(pairs + offset, gl.full_like(received, 0))
        gl.store(counter, 0)
    _k3_place_routes(
        masks,
        expert,
        ids,
        weights,
        slots,
        helper,
        rows,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        None,
        8,
    )


@gluon.jit
def _k3_selected_weights(scores, ids, NORMALIZE: gl.constexpr, SCALE: gl.constexpr):
    weights = gl.gather(scores, ids, 0)
    if NORMALIZE:
        denom = gl.sum(weights, 0)
        weights = weights / gl.where(denom != 0.0, denom, 1.0)
    return weights * SCALE


@gluon.jit
def _k3_latent_fp8_slots(sync_ptr, MAX_ROWS: gl.constexpr):
    """This launch's rendezvous slots and its successor's.

    ``sync_ptr`` holds two banks of MAX_ROWS slots, then the launch epoch,
    whose parity picks this launch's bank.
    """
    parity = gl.load(sync_ptr + 2 * MAX_ROWS) & 1
    return sync_ptr + parity * MAX_ROWS, sync_ptr + (1 - parity) * MAX_ROWS


@gluon.jit
def _k3_quantize_latent(
    routed,
    fp8_sync,
    fp8,
    scale_ptr,
    row,
    rows,
    MIN_AMAX: gl.constexpr,
    FP8_MAX: gl.constexpr,
    FP8_SLOTS: gl.constexpr,
):
    """Quantize one gathered row using the same tensor scale as the gather."""
    pairs: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
    slots: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    cols = gl.arange(0, 2048, pairs)
    slot = gl.arange(0, 256, slots)
    index = row * 1792 + cols
    # All row maxima are nonnegative FP32 bits. Repeating this reduction
    # across rows lets the workgroups run independently of one another.
    _, maxima = _k3_latent_fp8_slots(fp8_sync, FP8_SLOTS)
    bits = gl.load(maxima + slot, mask=slot < rows, other=0)
    words = gl.amd.cdna4.buffer_load(
        routed.to(gl.pointer_type(gl.uint32)), index, mask=cols < 1792
    )
    scale = gl.maximum(gl.max(bits, 0).to(gl.float32, bitcast=True), MIN_AMAX) / FP8_MAX
    if row == 0:
        gl.store(scale_ptr, scale)
    low = (words << 16).to(gl.float32, bitcast=True)
    high = (words & 0xFFFF0000).to(gl.float32, bitcast=True)
    lo = (low / scale).to(gl.float8e4nv).to(gl.uint8, bitcast=True)
    hi = (high / scale).to(gl.float8e4nv).to(gl.uint8, bitcast=True)
    packed = lo.to(gl.uint16) | (hi.to(gl.uint16) << 8)
    gl.amd.cdna4.buffer_store(
        packed, fp8.to(gl.pointer_type(gl.uint16)), index, mask=cols < 1792
    )


@gluon.jit(do_not_specialize=["rows", "out_stride"])
def _kimi3_packed_sort_kernel(
    logits,
    bias,
    topk_ids,
    topk_weights,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    scratch,
    hidden,
    weight,
    out,
    out_stride,
    rows,
    SCALE: gl.constexpr,
    NORMALIZE: gl.constexpr,
    SELF_OFFSET: gl.constexpr,
    BLOCK_M: gl.constexpr,
    routed=None,
    fp8_sync=None,
    FP8_SLOTS: gl.constexpr = 0,
    fp8=None,
    scale_ptr=None,
    MIN_AMAX: gl.constexpr = 1.0e-12,
    FP8_MAX: gl.constexpr = 448.0,
):
    """Exchange top-16 ids or complete routes in the existing sort scratch."""
    gl.static_assert(BLOCK_M == 32 or BLOCK_M == 64 or BLOCK_M == 128 or BLOCK_M == 256)
    row = gl.program_id(0)
    helpers = gl.cdiv(rows, 16) if BLOCK_M == 256 else 0
    if fp8_sync is not None:
        PROJECTIONS: gl.constexpr = (7168 // 64) * gl.cdiv(BLOCK_M, 128)
        first = rows + helpers + PROJECTIONS
        if row >= first:
            _k3_quantize_latent(
                routed,
                fp8_sync,
                fp8,
                scale_ptr,
                row - first,
                rows,
                MIN_AMAX,
                FP8_MAX,
                FP8_SLOTS,
            )
            return
    if row >= rows + helpers:
        _k3_down_columns(
            hidden, weight, out, out_stride, rows, row - rows - helpers, BLOCK_M
        )
    else:
        sort_layout: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
        route_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
        expert = gl.arange(0, 1024, sort_layout)
        slots = gl.arange(0, 16, route_layout)
        if BLOCK_M == 256:
            # The first 8192 general mask words hold 4096 atomic pairs.
            pairs = scratch.to(gl.pointer_type(gl.int64))
            if row >= rows:
                _k3_sort_pairs(
                    pairs,
                    scratch + SELF_OFFSET - 16,
                    expert,
                    row - rows,
                    helpers,
                    rows,
                    sorted_ids,
                    sorted_weights,
                    sorted_expert_ids,
                    num_valid_ids,
                )
                return
        valid = expert < 896
        raw = gl.load(logits + row * 896 + expert, mask=valid, other=0.0)
        correction = gl.load(bias + expert, mask=valid, other=0.0)

        if BLOCK_M < 256:
            # Alternate with the Triton and latent-gather self-sorts. Each reads
            # a zeroed bank and clears the previous bank and its arrival counter.
            banks = scratch + SELF_OFFSET
            counters = banks + 2 * 896
            epoch = counters + 2
            parity = gl.load(epoch) & 1
            if row == 0:
                gl.store(
                    banks + (1 - parity) * 896 + expert,
                    gl.full_like(expert, 0),
                    mask=valid,
                )
                gl.store(counters + 1 - parity, 0)
        scores = 1.0 / (1.0 + gl.exp(-raw))
        choice = scores + correction
        choice = gl.where(valid & (choice == choice), choice, float("-inf"))
        keys = (_k3_ordered_key(choice).to(gl.uint64) << 32) | (1024 - expert).to(
            gl.uint64
        )
        selected = gl.convert_layout(_k3_top16(keys, expert), route_layout)
        ids = 1024 - (selected & 0xFFFFFFFF).to(gl.int32)

        if BLOCK_M == 256:
            weights = _k3_selected_weights(scores, ids, NORMALIZE, SCALE)
            gl.store(topk_weights + row * 16 + slots, weights)
            gl.store(topk_ids + row * 16 + slots, ids)
            # A nonzero low half makes each word its own arrival signal,
            # including when the weight is zero or nonfinite.
            bits = weights.to(gl.uint32, bitcast=True).to(gl.uint64)
            pair = (bits << 32) | (ids + 1).to(gl.uint64)
            gl.amd.cdna4.buffer.atomic_store(
                pair.to(gl.int64, bitcast=True),
                gl.amd.cdna4.buffer.make_buffer_descriptor(pairs, 4096 * 8),
                row * 16 + slots,
                sem="relaxed",
                scope="gpu",
            )
        else:
            # Every 10-bit field is expert + 1, so each word is its own arrival
            # signal. Two picks per word through 64 rows. Three for 128 rows so
            # all 128 * 6 words still fit in the 896-word bank. Repeating slot
            # 15 in the final word is harmless because the mask update is OR.
            PICKS: gl.constexpr = 3 if BLOCK_M == 128 else 2
            WIDTH: gl.constexpr = gl.cdiv(16, PICKS)
            column = gl.arange(0, 8, route_layout)
            packed = gl.full_like(column, 0)
            for i in gl.static_range(PICKS):
                pick = gl.gather(ids, gl.minimum(column * PICKS + i, 15), 0)
                packed |= (pick + 1) << (10 * i)
            gl.barrier()
            desc = gl.amd.cdna4.buffer.make_buffer_descriptor(
                banks + parity * 896, 896 * 4
            )
            gl.amd.cdna4.buffer.atomic_store(
                packed,
                desc,
                row * WIDTH + column,
                mask=column < WIDTH,
                sem="relaxed",
                scope="gpu",
            )
            gl.store(topk_ids + row * 16 + slots, ids)
            WORDS: gl.constexpr = BLOCK_M // 32
            exchange: gl.constexpr = gl.BlockedLayout([WORDS], [64], [4], [0])
            offset = gl.arange(0, WORDS * 256, exchange)
            live = offset < rows * WIDTH
            received = gl.amd.cdna4.buffer.atomic_load(
                desc, offset, mask=live, sem="relaxed", scope="gpu"
            )
            weights = _k3_selected_weights(scores, ids, NORMALIZE, SCALE)
            gl.store(topk_weights + row * 16 + slots, weights)

            # Build this workgroup's private bitset of rows selecting each
            # expert. No other workgroup needs to see any data but the ids.
            mem: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
            masks = gl.allocate_shared_memory(gl.int32, [WORDS * 1024], mem)
            masks.store(gl.zeros([WORDS * 1024], gl.int32, sort_layout))
            gl.barrier()
            while gl.max(((received == 0) & live).to(gl.int32), 0) != 0:
                received = gl.amd.cdna4.buffer.atomic_load(
                    desc, offset, mask=live, sem="relaxed", scope="gpu"
                )
            producer = offset // WIDTH
            for i in gl.static_range(PICKS):
                selected_id = ((received >> (10 * i)) & 1023) - 1
                masks.atomic_scatter_or(
                    gl.full_like(offset, 1) << (producer % 32),
                    producer // 32 * 1024 + selected_id,
                    0,
                    mask=live,
                )
            gl.barrier()
            _k3_place_routes(
                masks,
                expert,
                ids,
                weights,
                slots,
                row,
                rows,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                epoch,
                WORDS,
            )
