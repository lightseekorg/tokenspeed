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
"""The selector of GLM-5.3's index selection (``index_topk.py``).

A row's selector takes the lists of all score tasks and keeps the row's best
2048 keys: the higher score first, and of equal scores the lower position in
the request.

1. A histogram over the range where its own task's keys place the 2048th one
   (``topk_score._cut``) gives the bin of that key.
2. The keys of better bins are in. Those of the bin itself, normally a dozen,
   are ranked against each other (:func:`_compact`).
3. When the bin holds more keys than :data:`RANKED`, or the range missed it,
   :func:`_narrow` splits the bin until it does not. Keys of one score are
   split by position, so ties cost a pass or two.
4. A task's best dropped key tells whether its list was long enough. If that
   key belongs to the selection, :func:`_complete` scores the task's keys for
   the row again. A task lists more than three times its share of the
   selection, and the deal of the keys makes the shares those of a random
   sample, so this happens to no ordinary input.

A request of at most 2048 keys has no lists: its selectors take every key.

Words (``topk_score.word``) are zero between launches: their one reader zeroes
them, so they need no second copy.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import (
    wave_inclusive_sum_i32,
    wave_read_lane_i32,
)
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    KEY_DIM,
    PAGE,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.topk_score import (
    ABSENT,
    CUTS,
    NW,
    ROW_WORDS,
    STEP,
    TASKS,
    TOPK,
    copy_keys,
    count_lanes,
    final_scores,
    flat,
    head_sums,
    key_lds,
    lanes,
    position,
    score_layout,
    wave_max,
    word,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.wave_lds import (
    count_all,
    load_i32_all,
    load_i64_all,
    scalar,
    store_i32_all,
    store_i64_all,
)

V = gl.constexpr(int(ROW_WORDS) // (64 * int(NW)))  # listed keys of a lane
BINS = gl.constexpr(512)
BIN_BITS = gl.constexpr(9)
RANKED = gl.constexpr(64)  # most keys that are ranked against each other
TABLE = gl.constexpr(4096)  # pages of the page table in LDS
# The chosen list in LDS: 2048 keys, a spare place for each lane, the last bin.
CHOSEN = gl.constexpr(4096)
TIES = gl.constexpr(2048 + 512)
LOWEST = gl.constexpr(-(1 << 63))  # the order of no key
FLAG = gl.constexpr(1 << 24)
NO_WORD = gl.constexpr((0xFF800000 << 32 | 1) - (1 << 64))  # ABSENT, no position


@gluon.constexpr_function
def _poll_constraints():
    outputs = ("=&v",) * (int(V) + 2) + ("=&s",) * 4
    return outputs + ("v", "v", "n", "n,~{vcc},~{scc}")


@gluon.constexpr_function
def _poll_types(lane):
    words = [lane.with_element_ty(gl.int64)] * (int(V) + 1)
    return words + [
        mailbox._lane_type(int(NW)), gl.int64, gl.int32, gl.int64, gl.int64,
    ]  # fmt: skip


@gluon.constexpr_function
def _poll_asm(outputs, inputs):
    words = [w for (w,) in outputs[: int(V) + 1]]
    (tmp,), (acc,), (retries,), (save,), (start,) = outputs[int(V) + 1 :]
    (base,), (cut,), (poll_check,), (timeout_shift,) = inputs
    loads = [(w, base, f" offset:{512 * v - 4096}") for v, w in enumerate(words[:-1])]
    loads.append((words[-1], cut, ""))
    operands = [
        (
            f"global_load_dwordx2 {w}, {at}, off{offset} sc1",
            [f"v_cmp_eq_u64 vcc, 0, {w}"],
        )
        for w, at, offset in loads
    ]
    return "\n".join(
        mailbox._poll_loop(
            operands, tmp, acc, retries, save, start, poll_check, timeout_shift, []
        )
    )


@gluon.jit
def _take_words(mb, wbuf, row):
    """A row's listed words, :data:`V` a lane, and the best key that each task
    dropped, a task a lane in the first waves, once all are here. A wave then
    zeroes the words that it polled: another wave may still wait for its
    own."""
    lane = gl.arange(0, 64 * NW, lanes())
    lists = wbuf + row * ROW_WORDS
    base = lists + (lane // 64 * (V * 64) + lane % 64 + 512)
    cuts = wbuf + (CUTS + row * TASKS + lane)
    # asm: mailbox._poll_loop's bounded retry loop, with the lists' words at
    # constant offsets: an address for each would take two instructions. An
    # offset has 13 bits with its sign.
    gl.static_assert(V <= 16)
    got = gl.inline_asm(
        _poll_asm,
        _poll_constraints(),
        (
            base,
            # The other waves have no task's key and wait for a listed one.
            gl.where(lane < TASKS, cuts, base),
            schedule.poll_check(mb.plan),
            schedule.poll_timeout_shift(mb.plan),
        ),
        _poll_types(lane.type),
        is_pure=False,
    )
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    wave = gl.arange(0, NW, gl.SliceLayout(1, layout))[:, None]
    at = wave * (V * 64) + gl.arange(0, V * 64, gl.SliceLayout(0, layout))[None, :]
    zeros = gl.zeros([NW, V * 64], gl.int64, layout)
    gl.amd.cdna4.buffer_store(zeros, lists, at, cache=".wt")
    gl.store(cuts, lane.to(gl.int64) * 0, mask=lane < TASKS)
    listed = ()
    for v in gl.static_range(V):
        listed += (got[v],)
    return listed, gl.where(lane < TASKS, got[V], NO_WORD)


@gluon.jit
def _score(words):
    return (words >> 32).to(gl.int32).to(gl.float32, bitcast=True)


@gluon.jit
def _order(words):
    """Words as int64 that rise with the score, then with a lower position."""
    bits = (words >> 32).to(gl.int32)
    high = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return (high.to(gl.int64) << 32) | (~words.to(gl.int32)).to(gl.int64) & 0xFFFFFFFF


@gluon.jit
def _find_bin(bins, rank):
    """``(bin, keys in better bins, keys in it)`` of the key at 1-based
    ``rank`` among those counted, all 0 when there are fewer. Every wave finds
    it for itself."""
    lane = gl.arange(0, 64 * NW, lanes()) % 64
    RUN: gl.constexpr = BINS // 64
    total = lane * 0
    for v in gl.static_range(RUN):
        total += load_i32_all(bins, v, lane * RUN)
    through = wave_inclusive_sum_i32(total)
    run = count_lanes(through < rank)
    if run == 64:
        run = gl.full([], 0, gl.int32)
        below = run
        count = run
    else:
        below = scalar(wave_read_lane_i32(through - total, run))
        in_run = load_i32_all(bins, run * RUN, lane % RUN)
        in_run = gl.where(lane < RUN, in_run, 0)
        through = below + wave_inclusive_sum_i32(in_run)
        place = count_lanes(through < rank)
        count = scalar(wave_read_lane_i32(in_run, place))
        below = scalar(wave_read_lane_i32(through, place)) - count
        run = run * RUN + place
    return run, below, count


@gluon.jit
def _clear_bins(bins):
    lane = gl.arange(0, 64 * NW, lanes())
    store_i32_all(bins, 0, lane, lane * 0)


@gluon.jit
def _bit_length(x):
    """Bits of a uint32 scalar."""
    high = gl.full([], 0, gl.int32)
    for level in gl.static_range(5):
        high += gl.where((x >> (high + (16 >> level))) != 0, 16 >> level, 0)
    return high + gl.where(x != 0, 1, 0)


@gluon.jit
def _bounds(values, members, memory):
    """The least and the greatest int32 of the workgroup's member keys."""
    NONE: gl.constexpr = -(1 << 31)
    lane = gl.arange(0, 64 * NW, lanes())
    # Two lanes a wave have a value for the workgroup, the others spare places.
    place = gl.where(lane % 64 < 2, lane % 64, 64 + lane % 64)
    memory.scatter(lane * 0 + NONE, place, axis=0)
    least = lane * 0 + NONE
    most = least
    for v in gl.static_range(len(values)):
        least = gl.maximum(least, gl.where(members[v], ~values[v], NONE))
        most = gl.maximum(most, gl.where(members[v], values[v], NONE))
    ends = gl.where(lane % 64 == 0, wave_max(least), wave_max(most))
    memory.atomic_scatter_max(ends, place, axis=0)
    gl.barrier()
    return ~scalar(memory.gather(lane * 0, axis=0)), scalar(
        memory.gather(lane * 0 + 1, axis=0)
    )


@gluon.jit
def _split_bin(values, best, worst, places, split, need, bins):
    """Split the keys whose place is ``split`` into bins by int32 ``values``
    that run from ``best`` to a greater ``worst``.

    Returns every key's place against the bin of the last key (0 better, 1 in
    it, 2 worse), that bin's least value and the bits of its width, and the
    keys in better bins and in it."""
    lane = gl.arange(0, 64 * NW, lanes())
    span = (worst - best).to(gl.uint32, bitcast=True)
    shift = gl.maximum(_bit_length(span) - BIN_BITS, 0)
    gl.barrier()
    _clear_bins(bins)
    gl.barrier()
    digits = ()
    for v in gl.static_range(len(values)):
        depth = (values[v] - best).to(gl.uint32, bitcast=True) >> shift
        digit = gl.where(places[v] == split, depth.to(gl.int32), BINS + lane)
        digits += (digit,)
        count_all(bins, 0, digit)
    gl.barrier()
    found, below, count = _find_bin(bins, need)
    # The digits of the keys outside of the bin are above all bins.
    narrowed = ()
    for v in gl.static_range(len(values)):
        inside = gl.where(digits[v] < found, 0, gl.where(digits[v] == found, 1, 2))
        narrowed += (gl.where(places[v] < split, 0, inside),)
    return narrowed, best + (found << shift), shift, below, count


@gluon.jit
def _narrow(words, places, split, need, count, row_keys, bins, bounds):
    """Split the bin that holds the last key until at most :data:`RANKED` keys
    share it: by score, and once they have one score by position. The two ends
    of a range part in every pass, so the loops end.

    A key's place against ``split``: below, it is in; equal, it is in the bin;
    above, it is out. ``need`` of the bin's ``count`` keys are in."""
    # Both rise from better to worse keys.
    scores = ()
    positions = ()
    for v in gl.static_range(len(words)):
        scores += (~(_order(words[v]) >> 32).to(gl.int32),)
        positions += (words[v].to(gl.int32),)
    tied = gl.full([], 0, gl.int32)
    while (count > RANKED) & (tied == 0):
        members = ()
        for v in gl.static_range(len(words)):
            members += (places[v] == split,)
        best, worst = _bounds(scores, members, bounds)
        if best == worst:
            tied = tied * 0 + 1
        else:
            places, _, _, below, count = _split_bin(
                scores, best, worst, places, split, need, bins
            )
            need -= below
            split = split * 0 + 1
    first = gl.full([], 1, gl.int32)
    last = row_keys + 0
    while count > RANKED:
        places, first, bits, below, count = _split_bin(
            positions, first, last, places, split, need, bins
        )
        last = first + (1 << bits) - 1
        need -= below
        split = split * 0 + 1
    return places, split, need, count


@gluon.jit
def _compact(words, places, split, need, count, better, flag, chosen, tallies):
    """Put a row's best keys into ``chosen``: the ``better`` ones of better
    bins, in an order that depends on nothing but the lists, then ``need`` of
    the last bin's ``count``, best first.

    Returns whether any lane had ``flag``. The order of the last key goes to
    ``tallies[NW]``."""
    lane = gl.arange(0, 64 * NW, lanes())
    spare = TOPK + lane
    wave = lane // 64
    lane = lane % 64
    # A lane's keys: those of better bins, and above them those of the last.
    TIE: gl.constexpr = 1 << 16
    in_better = lane * 0
    in_last = lane * 0
    for v in gl.static_range(len(words)):
        in_better += (places[v] < split).to(gl.int32)
        in_last += (places[v] == split).to(gl.int32)
    number = in_better + in_last * TIE
    through = wave_inclusive_sum_i32(number)
    tally = scalar(wave_read_lane_i32(through, 63))
    tally += gl.where(count_lanes(flag) > 0, FLAG, 0)
    slot = gl.where(lane == 0, scalar(wave), 2 * NW)
    store_i64_all(tallies, 0, slot, tally.to(gl.int64) + (lane * 0).to(gl.int64))
    gl.barrier()
    others = load_i64_all(tallies, 0, lane % NW).to(gl.int32)
    others = gl.where(lane < NW, others, 0)
    flagged = count_lanes(others >= FLAG)
    before = wave_inclusive_sum_i32(others % FLAG) - others % FLAG
    at = scalar(wave_read_lane_i32(before, scalar(wave))) + through - number
    tie_at = TIES + at // TIE
    at = at % TIE
    for v in gl.static_range(len(words)):
        ahead = places[v] < split
        last = places[v] == split
        place = gl.where(ahead, at, gl.where(last, tie_at, spare))
        store_i64_all(chosen, 0, place, words[v])
        at += ahead.to(gl.int32)
        tie_at += last.to(gl.int32)
    gl.barrier()
    # A key's rank is the number of lanes with a better one. Each wave ranks
    # an eighth of the keys.
    entry = load_i64_all(chosen, TIES, lane)
    order = gl.where(lane < count, _order(entry), LOWEST)
    high = (order >> 32).to(gl.int32)
    low = order.to(gl.int32)
    rank = lane * 0 + RANKED
    for k in range(0, gl.cdiv(count, NW)):
        this = scalar(wave) + k * NW
        other = scalar(wave_read_lane_i32(high, this)).to(gl.int64) << 32
        other |= scalar(wave_read_lane_i32(low, this)).to(gl.int64) & 0xFFFFFFFF
        rank = gl.where(lane == this, count_lanes(order > other), rank)
    rank = gl.where(lane < count, rank, RANKED)
    store_i64_all(chosen, 0, gl.where(rank < need, better + rank, spare), entry)
    store_i64_all(tallies, NW, gl.where(rank == need - 1, 0, NW), order)
    gl.barrier()
    return flagged


@gluon.jit
def _best_of(words, valid, wanted, row_keys, memory):
    """:func:`_compact` of the ``wanted`` best among any keys, without a guess
    of their range."""
    chosen, tallies, bins, bounds = memory
    split = gl.full([], 0, gl.int32)
    places = ()
    for v in gl.static_range(len(words)):
        places += (gl.where(valid[v], 0, 1),)
    count = gl.full([], CHOSEN, gl.int32)
    places, split, need, count = _narrow(
        words, places, split, wanted, count, row_keys, bins, bounds
    )
    gl.barrier()
    flag = gl.arange(0, 64 * NW, lanes()) < 0
    _compact(
        words, places, split, need, count, wanted - need, flag, chosen, tallies
    )  # fmt: skip


@gluon.jit
def _rescore(source, keys, table, last_page, row_keys, request_keys, model_scale, row, cta, step, key_step, scale_step, scores, CHAIN: gl.constexpr):  # fmt: skip
    """Words of step ``step`` of task ``cta``'s keys for one row, a key a lane
    of the first waves, and whether it is there. The row sees ``row_keys`` of
    its request's ``request_keys`` keys."""
    layout: gl.constexpr = gl.BlockedLayout([16, 1], [8, 8], [1, NW], [0, 1])
    lane = gl.arange(0, 64 * NW, lanes())
    ks = (gl.arange(0, STEP, gl.SliceLayout(0, layout)), lane % STEP)
    pages = ()
    positions = ()
    for z in gl.static_range(2):
        at = position(step, ks[z], cta)
        page = gl.load(table + gl.minimum(at // PAGE, last_page))
        pages += (gl.where(at < row_keys, page, 0),)
        positions += (at,)
    copy_keys(keys, pages, positions, key_step.index(0), scale_step, 0, 4)
    gl.amd.cdna4.async_copy.commit_group()
    query, head_weights = source.row(row)
    gl.amd.cdna4.async_copy.wait_group(0)
    source.renew(
        (key_step, scale_step), 0, cta, row // CHAIN, request_keys, step, CHAIN, True
    )
    key = key_step.index(0).load(gl.DotOperandLayout(1, score_layout(), 16))
    s = head_sums(query, head_weights, key, 1)
    k = gl.arange(0, STEP, gl.SliceLayout(0, s.type.layout))
    s = final_scores(s, scale_step.gather(k, axis=0), model_scale)
    scores.scatter(gl.reshape(s, [STEP]), k, axis=0)
    gl.barrier()
    s = scores.gather(lane % STEP, axis=0)
    at = positions[1]
    return word(s + 0.0, at + 1), (at < row_keys) & (lane < STEP)


@gluon.jit
def _complete(memory, dropped, inputs, row_keys, request_keys, row, model_scale, last_page, CHAIN: gl.constexpr):  # fmt: skip
    """Finish a row whose selection some task's list was too short for: score
    that task's keys again, and select from them and the keys chosen so far,
    until no task's best dropped key belongs to the selection."""
    chosen, tallies, bounds = memory[0], memory[1], memory[3]
    source, keys, table = inputs
    lane = gl.arange(0, 64 * NW, lanes())
    key_step = gl.allocate_shared_memory(gl.float8e4nv, [1, KEY_DIM, STEP], key_lds())
    scale_step = gl.allocate_shared_memory(gl.float32, [4 * STEP], flat())
    scores = gl.allocate_shared_memory(gl.float32, [STEP], flat())
    dropped_order = _order(dropped)
    late = gl.full([], 0, gl.int32)
    while late < TASKS:
        last = load_i64_all(tallies, NW, lane * 0)
        first, _ = _bounds((lane,), (dropped_order > last,), bounds)
        late = first
        if late < TASKS:
            # The task's best dropped key, for all lanes.
            store_i64_all(tallies, NW, gl.where(lane == late, 1, NW), dropped_order)
            gl.barrier()
            limit = load_i64_all(tallies, NW, lane * 0 + 1)
            dropped_order = gl.where(lane == late, LOWEST, dropped_order)
            for step in range(0, gl.cdiv(gl.cdiv(row_keys, TASKS), STEP)):
                entry, there = _rescore(
                    source, keys, table, last_page, row_keys, request_keys, model_scale,
                    row, late, step, key_step, scale_step, scores, CHAIN,
                )  # fmt: skip
                there = there & (_order(entry) <= limit)
                store_i64_all(chosen, TOPK, lane, gl.where(there, entry, NO_WORD))
                gl.barrier()
                words = ()
                valid = ()
                for v in gl.static_range(TOPK // (64 * NW) + 1):
                    words += (load_i64_all(chosen, v * 64 * NW, lane),)
                    valid += (_score(words[v]) != ABSENT,)
                gl.barrier()
                wanted = gl.full([], TOPK, gl.int32)
                _best_of(words, valid, wanted, row_keys, memory)


@gluon.jit
def _store_slots(out, at, place, page, wanted):
    """The slots of the keys at positions ``place``, and -1 past ``wanted``."""
    gl.store(out + at, gl.where(at < wanted, page * PAGE + place % PAGE, -1))


@gluon.jit
def _select(mb, wbuf, row, inputs, table_width, row_keys, request_keys, ranges, out, model_scale, CHAIN: gl.constexpr):  # fmt: skip
    """Select the best keys of ``row``, which sees ``row_keys``, and store
    their slots to ``out``."""
    lane = gl.arange(0, 64 * NW, lanes())
    table = inputs[2]
    wanted = gl.minimum(row_keys, TOPK)
    pages = gl.allocate_shared_memory(gl.int32, [TABLE], flat())
    bins = gl.allocate_shared_memory(gl.int32, [2 * BINS], flat())
    chosen = gl.allocate_shared_memory(gl.int64, [CHOSEN], flat())
    # Every wave's number of keys, the order of the last chosen key,
    # _complete's limit, and a spare place.
    tallies = gl.allocate_shared_memory(gl.int64, [4 * NW], flat())
    bounds = gl.allocate_shared_memory(gl.int32, [128], flat())
    memory = (chosen, tallies, bins, bounds)
    at = gl.arange(0, TABLE, lanes())
    gl.amd.cdna4.async_copy.global_load_to_shared(
        pages, table + at, mask=at < gl.minimum(gl.cdiv(row_keys, PAGE), table_width)
    )
    gl.amd.cdna4.async_copy.commit_group()
    _clear_bins(bins)
    guess = load_i64_all(ranges, row, lane * 0)
    top = scalar((guess >> 32).to(gl.int32)).to(gl.float32, bitcast=True)
    low = scalar(guess.to(gl.int32)).to(gl.float32, bitcast=True)
    gl.barrier()

    words, dropped = _take_words(mb, wbuf, row)
    mb.stamp("select", trace.READY)
    need = gl.full([], 0, gl.int32)
    count = need
    split = need + 1
    better = wanted
    flag = lane < 0
    # Every key is in when there are no more than the selection takes.
    places = ()
    for v in gl.static_range(V):
        places += (gl.where(_score(words[v]) != ABSENT, 0, 2),)
    if row_keys > TOPK:
        scale = float(BINS) / gl.maximum(top - low, 1e-30)
        # A key below the range counts in a spare bin of its lane.
        spare = (BINS + lane).to(gl.float32)
        depths = ()
        for v in gl.static_range(V):
            depth = gl.maximum((top - _score(words[v])) * scale, 0.0)
            depths += (gl.minimum(depth, spare).to(gl.int32),)
            count_all(bins, 0, depths[v])
        places = depths
        gl.barrier()
        split, better, count = _find_bin(bins, TOPK)
        need = TOPK - better
        depth = gl.minimum((top - _score(dropped)) * scale, float(BINS))
        flag = depth.to(gl.int32) <= split
        if (count == 0) | (count > RANKED):
            if count == 0:
                # The range missed the last key, and says nothing on dropped
                # ones.
                flag = lane == lane
                anywhere = ()
                for v in gl.static_range(V):
                    anywhere += (gl.where(_score(words[v]) != ABSENT, 0, 1),)
                places = anywhere
                split = split * 0
                need = need * 0 + TOPK
                count = need * 0 + CHOSEN
            places, split, need, count = _narrow(
                words, places, split, need, count, row_keys, bins, bounds
            )
            better = TOPK - need
            gl.barrier()
    flagged = _compact(
        words, places, split, need, count, better, flag, chosen, tallies
    )  # fmt: skip
    if flagged > 0:
        _complete(
            memory, dropped, inputs, row_keys, request_keys, row, model_scale,
            table_width - 1, CHAIN,
        )  # fmt: skip
        gl.barrier()
    gl.amd.cdna4.async_copy.wait_group(0)
    at = gl.arange(0, TOPK, gl.BlockedLayout([4], [64], [NW], [0]))
    place = chosen.slice(0, TOPK).load(at.type.layout).to(gl.int32) - 1
    place = gl.where(at < wanted, place, 0)
    if gl.cdiv(row_keys, PAGE) <= TABLE:
        page = pages.gather(place // PAGE, axis=0)
    else:
        page = gl.load(table + place // PAGE)
    _store_slots(out, at, place, page, wanted)


@gluon.jit
def select_stage(mb, wbuf, row, source, keys, block_table, table_width, lens, ranges, out, lens_out, out_stride, model_scale, REQS: gl.constexpr, CHAIN: gl.constexpr,):  # fmt: skip
    """The selector of ``row``. ``lens`` and ``ranges`` come from the score
    task on the same workgroup (``topk_score.py``), and ``source`` has the
    queries, should it score again."""
    mb.stamp("select", trace.START)
    lane = gl.arange(0, 64 * NW, lanes())
    req = row // CHAIN
    request_keys = lens[0]
    for r in gl.static_range(1, REQS):
        request_keys = gl.where(req == r, lens[r], request_keys)
    row_keys = gl.maximum(request_keys - (CHAIN - 1) + row % CHAIN, 0)
    wanted = gl.minimum(row_keys, TOPK)
    gl.store(lens_out + (row + lane * 0), wanted + lane * 0, mask=lane == 0)
    table = block_table + req.to(gl.int64) * table_width
    out = out + row.to(gl.int64) * out_stride
    if request_keys <= TOPK:
        at = gl.arange(0, TOPK, gl.BlockedLayout([4], [64], [NW], [0]))
        page = gl.load(table + gl.where(at < wanted, at // PAGE, 0))
        _store_slots(out, at, at, page, wanted)
    else:
        _select(
            mb, wbuf, row, (source, keys, table), table_width, row_keys,
            request_keys, ranges, out, model_scale, CHAIN,
        )  # fmt: skip
    mb.stamp("select", trace.END)
