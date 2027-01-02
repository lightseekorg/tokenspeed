# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2026 SGLang contributors
#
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


"""Expert selection and the sorted union of the rows' experts.

Each row takes its top 16 of 896 experts by sigmoid score plus bias, with
normalized sigmoid weights; the union of all rows' experts, sorted, assigns
the routed-expert work.

Modified from sgl-amd-mono (https://github.com/sgl-project/sgl-amd-mono, Apache
License 2.0) at b9f40eb562f449ce08c030df200f97c7ea716511:
``kimi_k3/gfx950/stages/moe.py``.
"""

from tokenspeed_kernel_amd._extern import (
    shared_load_i64_masked,
    shared_store_i64_masked,
    wave_ballot_i64,
    wave_inclusive_sum_i32,
    wave_popcount_i64,
)
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.common import (
    put_pair,
    thread_ids,
    tok_stride,
    wave_pending,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.extern import (
    readlane,
    trailing_zeros,
    writelane,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.lds import (
    load_i32,
    shared_address,
    store_f32,
    store_i32,
    store_mask_i32,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.polls import (
    poll_pairs,
    poll_pairs_masks,
)


def _batcher(n):
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return tuple(pairs)


ROUTE_NET = gl.constexpr(_batcher(16))


# LDS word offsets in the 2048-word reduction buffer. Words [0, 896)
# hold the sigmoid of every expert. Each candidate occupies two words.
_CANDIDATES = gl.constexpr(896)
_GROUPS = gl.constexpr(1024)
_COUNT = gl.constexpr(1056)
_THRESHOLD = gl.constexpr(1057)
_PICKS = gl.constexpr(1088)


@gluon.jit
def replace(values, index: gl.constexpr, value):
    result = ()
    for i in gl.static_range(len(values)):
        result += (value if i == index else values[i],)
    return result


@gluon.jit
def compare_swap(values, A: gl.constexpr, B: gl.constexpr):
    first = values[A] > values[B]
    a, b = values[A], values[B]
    values = replace(values, A, gl.where(first, a, b))
    return replace(values, B, gl.where(first, b, a))


@gluon.jit
def shuffle(value, index):
    tile = gl.reshape(value, [8, 64])
    lane = gl.reshape(index, [8, 64])
    return gl.convert_layout(
        gl.reshape(gl.gather(tile, lane, 1), [512]), value.type.layout
    )


@gluon.jit
def wave_umax(value):
    tile = gl.reshape(value.to(gl.uint32), [8, 64])
    result = gl.max(tile, 1)[:, None] + gl.full([8, 64], 0, gl.uint32, tile.type.layout)
    return gl.convert_layout(gl.reshape(result, [512]), value.type.layout)


@gluon.jit
def extract(lane, keys):
    packed = ()
    for i in gl.static_range(14):
        packed += ((keys[i].to(gl.uint64) << 32) + (15 - i),)
    packed += (
        gl.full([512], 0, gl.uint64, lane.type.layout),
        gl.full([512], 0, gl.uint64, lane.type.layout),
    )
    for i in gl.static_range(len(ROUTE_NET)):
        packed = compare_swap(packed, ROUTE_NET[i][0], ROUTE_NET[i][1])
    ks = ()
    nibbles = gl.full([512], 0, gl.uint64, lane.type.layout)
    for i in gl.static_range(16):
        ks += ((packed[i] >> 32).to(gl.uint32),)
        nibbles = nibbles | ((15 - (packed[i] & 15)) << (4 * i))
    ks += (gl.full([512], 0, gl.uint32, lane.type.layout),)
    selected = gl.full([512], 0, gl.int32, lane.type.layout)
    for pick in gl.static_range(16):
        head = ks[0]
        maximum = wave_umax(head)
        top = head == maximum
        ballot = wave_ballot_i64(top.to(gl.int32))
        slot = (nibbles & 15).to(gl.int32)
        # The winner is the ballot's lowest set lane (one scalar s_ff1; Gluon has no
        # ctz). readlane returns its slot in a scalar register, where gl.gather
        # would add an LDS round trip.
        winner = trailing_zeros(ballot)
        expert = winner + 64 * readlane(slot, winner)
        tied = 1023 - wave_umax(
            gl.where(top, 1023 - (lane + 64 * slot), 0).to(gl.uint32)
        ).to(gl.int32)
        expert = gl.where(wave_popcount_i64(ballot) == 1, expert, tied)
        hit = lane == (expert & 63)
        next_ks = ()
        for i in gl.static_range(16):
            next_ks += (gl.where(hit, ks[i + 1], ks[i]),)
        ks = next_ks + (ks[-1],)
        nibbles = gl.where(hit, nibbles >> 4, nibbles)
        # writelane puts this pick into its lane in one instruction; gl.where
        # would add a compare and a select.
        selected = writelane(
            expert, gl.full([512], pick, gl.int32, lane.type.layout), selected
        )
    return selected


@gluon.jit
def _count_group(hit, tid, WIDTH: gl.constexpr):
    # Keep the votes in this group of WIDTH consecutive lanes.
    mask = gl.full([512], (1 << WIDTH) - 1, gl.int64, tid.type.layout)
    mask = mask << (tid & (64 - WIDTH))
    return wave_popcount_i64(wave_ballot_i64(hit.to(gl.int32)) & mask)


@gluon.jit
def route_key(logit, bias):
    sigmoid = gl.extra.libdevice.fast_dividef(
        1.0, 1.0 + gl.exp2(logit * -1.4426950408889634)
    )
    score = sigmoid + bias
    score = gl.where(score == score, score, -3.0e38)
    bits = score.to(gl.int32, bitcast=True)
    key = gl.where(bits < 0, ~bits, bits ^ (-2147483648)).to(gl.uint32)
    return key, gl.where(sigmoid == sigmoid, sigmoid, 0.0)


@gluon.jit
def _candidate(red, slot):
    return shared_load_i64_masked(
        shared_address(red),
        _CANDIDATES // 2 + slot,
        gl.full([512], 1, gl.int32, slot.type.layout),
    ).to(gl.uint64, bitcast=True)


@gluon.jit
def _rank_candidates(red, tid, count, SIZE: gl.constexpr):
    # Divide all 512 lanes among SIZE candidates. A group ranks one
    # candidate against every entry in the list, including the zero padding.
    WIDTH: gl.constexpr = 512 // SIZE
    group, col = tid // WIDTH, tid % WIDTH
    mine = _candidate(red, group)
    rank = gl.full([512], 0, gl.int32, tid.type.layout)
    for start in gl.static_range(0, SIZE, WIDTH):
        rank += _count_group(_candidate(red, start + col) > mine, tid, WIDTH)
    live = (col == 0) & (rank < 16) & (group < count)
    expert = 1023 - (mine & 1023).to(gl.int32)
    probability = load_i32(red, gl.minimum(expert, 895))
    store_mask_i32(red, _PICKS + rank, expert, live)
    store_mask_i32(red, _PICKS + 16 + rank, probability, live)


@gluon.jit
def _threshold(red, tid, maximum):
    # The 32 groups of 16 lanes rank their maxima. Break ties by group
    # number so only one lane writes the 16th largest key.
    group, col = tid // 16, tid % 16
    store_mask_i32(red, _GROUPS + group, maximum.to(gl.int32, bitcast=True), col == 0)
    gl.barrier()
    rank = gl.full([512], 0, gl.int32, tid.type.layout)
    for start in gl.static_range(0, 32, 16):
        other = load_i32(red, _GROUPS + start + col).to(gl.uint32, bitcast=True)
        ahead = (other > maximum) | ((other == maximum) & (start + col < group))
        rank += _count_group(ahead, tid, 16)
    store_mask_i32(
        red,
        gl.full([512], _THRESHOLD, gl.int32, tid.type.layout),
        maximum.to(gl.int32, bitcast=True),
        (col == 0) & (rank == 15),
    )
    gl.barrier()
    return load_i32(red, gl.to_tensor(_THRESHOLD)).to(gl.uint32, bitcast=True)


@gluon.jit
def route_candidates(red, b0, b1, l0, l1):
    """Take both keys per thread that reach the 16th largest group
    maximum. At least 16 reach it, so every top-16 expert is a candidate.
    Return the count and both keys for selection if the list overflows."""
    tid = thread_ids()
    has1 = tid < 384
    e1 = gl.minimum(tid + 512, 895)
    k0, s0 = route_key(l0, b0)
    k1, s1 = route_key(l1, b1)
    k1 = gl.where(has1, k1, 0)
    store_f32(red, tid, s0)
    store_mask_i32(red, e1, s1.to(gl.int32, bitcast=True), has1)
    store_mask_i32(
        red, gl.full([512], _COUNT, gl.int32, tid.type.layout), tid * 0, tid == 0
    )
    # A zero pair never outranks a candidate.
    store_mask_i32(red, _CANDIDATES + gl.minimum(tid, 127), tid * 0, tid < 128)
    tile = gl.reshape(gl.maximum(k0, k1), [32, 16])
    gmax = gl.max(tile, 1)[:, None] + gl.full([32, 16], 0, gl.uint32, tile.type.layout)
    gmax = gl.convert_layout(gl.reshape(gmax, [512]), tid.type.layout)
    threshold = _threshold(red, tid, gmax)
    counter = red.reinterpret(gl.int32, [2048], red.layout)
    hit0 = k0 >= threshold
    hit1 = has1 & (k1 >= threshold)
    at = gl.full([512], _COUNT, gl.int32, tid.type.layout)
    # Reserve both slots together, then store key and tie breaker as
    # one 64-bit word. The order of reservations does not affect rank.
    slot0 = counter.atomic_scatter_add(
        hit0.to(gl.int32) + hit1.to(gl.int32), at, 0, mask=hit0 | hit1
    )
    slot1 = slot0 + hit0.to(gl.int32)
    for idx in gl.static_range(2):
        key = k0 if idx == 0 else k1
        expert = tid if idx == 0 else e1
        hit = hit0 if idx == 0 else hit1
        slot = slot0 if idx == 0 else slot1
        word = (key.to(gl.uint64) << 32) | (1023 - expert).to(gl.uint64)
        shared_store_i64_masked(
            shared_address(red),
            _CANDIDATES // 2 + slot,
            word.to(gl.int64, bitcast=True),
            (hit & (slot < 64)).to(gl.int32),
        )
    gl.barrier()
    return load_i32(red, gl.to_tensor(_COUNT)), k0, k1


@gluon.jit
def _publish_route(route, token, lane, selected, probability_bits, tag, tid):
    total = gl.full([512], 0, gl.float32, lane.type.layout)
    for pick in gl.static_range(16):
        # Sum the 16 picks' weights from their lanes in scalar registers.
        total = total + readlane(
            probability_bits, gl.full([512], pick, gl.int32, lane.type.layout)
        ).to(gl.float32, bitcast=True)
    inverse = gl.div_rn(1.0, total)
    put_pair(
        route,
        token * 32 + lane,
        gl.minimum(gl.maximum(selected, 0), 895),
        tag,
        tid < 16,
        "gpu",
    )
    put_pair(
        route,
        token * 32 + 16 + lane,
        probability_bits.to(gl.float32, bitcast=True) * inverse,
        tag,
        tid < 16,
        "gpu",
    )


@gluon.jit
def _route_wave0(parts, red, lane):
    keys = ()
    for i in gl.static_range(14):
        keys += (load_i32(parts, lane + 64 * i).to(gl.uint32, bitcast=True),)
    selected = extract(lane, keys)
    return selected, load_i32(red, gl.minimum(gl.maximum(selected, 0), 895))


@gluon.jit
def stage_route(
    rlogp,
    parts,
    bias,
    route,
    red,
    token,
    tag,
    S: gl.constexpr,
    guard,
):
    """Route row ``token``: its logits from every rank's router quarters, its
    top 16 experts by score (ties to the lower expert) and their normalized
    weights. All eight waves rank the candidates. If the list overflows,
    wave 0 selects directly from the 896 keys in LDS."""
    tid = thread_ids()
    lane = tid % 64
    e1 = gl.minimum(tid + 512, 895)
    # The bias loads are in flight across the wait for the logits.
    b0 = gl.load(bias + tid)
    b1 = gl.load(bias + e1)
    # Each thread polls its two experts' four quarters itself, so the logits
    # stay in registers.
    indices = ()
    masks = ()
    for j in gl.static_range(2):
        e = tid if j == 0 else e1
        for q in gl.static_range(4):
            indices += ((((e // 112 * 4 + q) * S + token) * 112 + e % 112),)
            masks += (tid >= 0 if j == 0 else tid < 384,)
    got = poll_pairs_masks(rlogp, indices, tag, masks, "sys", guard)
    count, k0, k1 = route_candidates(
        red,
        b0,
        b1,
        got[0] + got[1] + got[2] + got[3],
        got[4] + got[5] + got[6] + got[7],
    )
    # All waves see the same final count after the candidate barrier.
    if count <= 32:
        _rank_candidates(red, tid, count, 32)
    elif count <= 64:
        _rank_candidates(red, tid, count, 64)
    else:
        store_i32(parts, tid, k0.to(gl.int32, bitcast=True))
        store_mask_i32(parts, e1, k1.to(gl.int32, bitcast=True), tid < 384)
    gl.barrier()
    if wave_pending(tid < 64):
        if count <= 64:
            pick = gl.minimum(lane, 15)
            selected = load_i32(red, _PICKS + pick)
            probability_bits = load_i32(red, _PICKS + 16 + pick)
        else:
            selected, probability_bits = _route_wave0(parts, red, lane)
        _publish_route(route, token, lane, selected, probability_bits, tag, tid)
    gl.barrier()


@gluon.jit
def load_route(route, rt_route, flag, experts, kof, tag, S: gl.constexpr, guard):
    TOKS: gl.constexpr = tok_stride(S)
    tid = thread_ids()
    lane = tid % 64
    # Every union slot's words, up to S * 16 slots, including the last half
    # block at odd S above 8.
    for i in gl.static_range(max(2, gl.cdiv(S * 16 * TOKS, 512))):
        store_i32(kof, tid + 512 * i, gl.full([512], -1, gl.int32, tid.type.layout))
    store_mask_i32(flag, tid, gl.full([512], 0, gl.int32, tid.type.layout), tid < 28)
    value = poll_pairs(route, (tid,), tag, tid < S * 32, "gpu", guard)[0].to(
        gl.int32, bitcast=True
    )
    store_mask_i32(rt_route, tid, value, tid < S * 32)
    gl.barrier()
    token, pick = tid // 16, tid % 16
    expert = gl.minimum(
        gl.maximum(load_i32(rt_route, gl.minimum(token * 32 + pick, S * 32 - 1)), 0),
        895,
    )
    flag.atomic_scatter_or(
        gl.full([512], 1, gl.int32, tid.type.layout) << (expert & 31),
        expert >> 5,
        0,
        mask=tid < S * 16,
    )
    gl.barrier()
    # Wave 0 alone builds the per-expert offsets; its LDS accesses add no
    # barrier.
    if wave_pending(tid < 64):
        word = gl.where(lane < 28, load_i32(flag, gl.minimum(lane, 27)), 0)
        count = wave_popcount_i64(word.to(gl.uint32).to(gl.int64))
        inclusive = wave_inclusive_sum_i32(count)
        store_mask_i32(flag, 32 + lane, inclusive - count, lane < 28)
        store_mask_i32(
            flag, gl.full([512], 60, gl.int32, tid.type.layout), inclusive, lane == 27
        )
    gl.barrier()
    word = load_i32(flag, expert >> 5)
    below = word & ((gl.full([512], 1, gl.int32, tid.type.layout) << (expert & 31)) - 1)
    slot = load_i32(flag, 32 + (expert >> 5)) + wave_popcount_i64(
        below.to(gl.uint32).to(gl.int64)
    )
    store_mask_i32(experts, slot, expert, tid < S * 16)
    store_mask_i32(kof, slot * TOKS + token, pick, tid < S * 16)
    # The union's size, from its scalar index (LDS word 60).
    total = load_i32(flag, gl.to_tensor(60))
    gl.barrier()
    return total
