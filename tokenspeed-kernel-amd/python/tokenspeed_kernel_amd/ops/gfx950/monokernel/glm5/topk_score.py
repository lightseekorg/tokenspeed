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
"""The scoring stage of GLM-5.3's index selection (``index_topk.py``).

**Deal.** All :data:`TASKS` tasks score every request, one after the other. A
request's positions come in blocks of :data:`TASKS`, and a task takes one key
of each block (:func:`position`). The place it takes turns from block to block
by a hash, so neighbours go to different tasks. The hash must not be linear in
the block, as a multiplication is: text repeats, and the best keys of some
periods would keep meeting the same tasks. As it is, a row's best keys spread
over the tasks like a random sample, and a task needs to keep only a few.

**Loading** runs :data:`RING` steps ahead and waits for no query: page ids,
then keys and their scales, all as copies into LDS.

**Cut.** Once a request is scored (or :data:`WINDOW` steps of it), wave ``r``
cuts row ``r`` to its best :data:`LISTED` keys, on its own (:func:`_cut`).
Keys of one score are kept in the order of their positions. The task sends
the kept keys, and the best key that it had to drop: the selector knows from
it whether the list was long enough.

A request of at most :data:`TOPK` keys keeps them all, so no task loads,
scores or sends any of them.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import (
    wave_ballot_i64,
    wave_inclusive_sum_i32,
    wave_popcount_i64,
    wave_read_lane_i32,
    wave_uniform_i32,
)
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    HEADS,
    KEY_DIM,
    PAGE,
    PAGE_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.wave_lds import (
    count_all,
    load_i32_all,
    load_i64_all,
    scalar,
    store_i32_all,
    store_i64_all,
)

TOPK = gl.constexpr(2048)  # keys a row selects

NW = gl.constexpr(dims.NUM_WARPS)
TASKS = gl.constexpr(256)  # score tasks: a byte of a position names one
STEP = gl.constexpr(128)  # keys a task scores at a time
RING = gl.constexpr(4)  # steps of keys in LDS
WINDOW = gl.constexpr(4)  # steps of scores in LDS between two cuts
FRESH = gl.constexpr(int(WINDOW) * int(STEP) // 64)  # keys a lane cuts of a window
SLOTS = gl.constexpr(8)  # row places in LDS: buffers take powers of two
ID_AHEAD = gl.constexpr(4)  # steps that page ids run ahead of their keys
ID_STEPS = gl.constexpr(8)  # steps of page ids in LDS
LISTED = gl.constexpr(32)  # keys a task lists for a row
KEEP = gl.constexpr(26)  # fewest it lists when it has as many
CUT_BINS = gl.constexpr(64)
GUESS = gl.constexpr(20)  # the task's key that bounds the selector's range
FEW = gl.constexpr(12)  # keys of a task that say little of that bound
# Words of the hand-off: every row's lists, then every row's best dropped keys.
ROW_WORDS = gl.constexpr(int(TASKS) * int(LISTED))
CUTS = gl.constexpr(dims.MAX_ROWS * int(ROW_WORDS))
WORDS = int(CUTS) + dims.MAX_ROWS * int(TASKS)

ABSENT = gl.constexpr(float("-inf"))  # the score of a place without a key
# Scores are finite: larger ones and those that are not a number move to the
# bounds. A difference of two scores is finite too.
HUGE = gl.constexpr(2.0**125)
# Two odd multipliers of the deal's hash, as int32.
MIX = gl.constexpr(0x9E3779B1 - (1 << 32))
MIX2 = gl.constexpr(0x85EBCA77 - (1 << 32))


@gluon.jit
def _hash(x):
    """A pseudorandom byte of ``x``."""
    x = x * MIX
    x = x ^ (x.to(gl.uint32, bitcast=True) >> 15).to(gl.int32, bitcast=True)
    return ((x * MIX2).to(gl.uint32, bitcast=True) >> 24).to(gl.int32)


@gluon.jit
def position(step, k, cta):
    """The position in its request of key ``k`` of the ``step``-th step of
    task ``cta``. For each key number this is a permutation of the tasks. The
    hash of ``k`` is a constant of a loop over the steps."""
    turn = _hash(k) + (_hash(STEP + step) + cta)
    return ((step * STEP + k) << 8) | (turn & 0xFF)


@gluon.constexpr_function
def score_layout():
    # Two waves share a group's query rows, four a step's keys.
    return gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=False, warps_per_cta=[2, 4]
    )


@gluon.constexpr_function
def lanes():
    """One element a lane of the workgroup, wave by wave."""
    return gl.BlockedLayout([1], [64], [int(NW)], [0])


@gluon.constexpr_function
def _waves():
    return gl.BlockedLayout([1, 1], [1, 64], [int(NW), 1], [1, 0])


@gluon.constexpr_function
def flat():
    return gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])


@gluon.constexpr_function
def key_lds():
    # XOR-swizzled 16-byte chunks spread 16 consecutive keys over all banks.
    return gl.SwizzledSharedLayout(16, 1, int(KEY_DIM) // 16, [0, 1])


@gluon.jit
def wave_max(x):
    """The greatest of a wave's 64 values, as a scalar of the wave."""
    x = gl.max(gl.convert_layout(x.reshape([NW, 64]), _waves()), axis=1)
    return scalar(x.to(gl.int32, bitcast=True)).to(x.dtype, bitcast=True)


@gluon.jit
def count_lanes(taken):
    """The lanes of a wave where ``taken`` holds, as a scalar of the wave."""
    return scalar(wave_popcount_i64(wave_ballot_i64(taken.to(gl.int32))))


@gluon.jit
def word(score, place):
    """A hand-off word: an FP32 score above a 1-based position. It is never 0,
    which means "not here yet"."""
    bits = score.to(gl.int32, bitcast=True).to(gl.int64) << 32
    return bits | (place.to(gl.int64) & 0xFFFFFFFF)


@gluon.jit
def _copy_ids(ids, table, step, k, cta, last_page, mask):
    """Page ids of keys ``k`` of a step into ``ids``."""
    # A key's page does not depend on the lengths, only whether it is there.
    page = gl.minimum(position(step, k, cta) // PAGE, last_page)
    gl.amd.cdna4.async_copy.global_load_to_shared(ids, table + page, mask=mask)


@gluon.constexpr_function
def group_rows(chain):
    """The rows of a request in groups whose sizes are powers of two."""
    return tuple(size for size in (4, 2, 1) if int(chain) & size)


@gluon.constexpr_function
def group_first(chain, g):
    return sum(group_rows(chain)[: int(g)])


@gluon.jit
def _copy_queries(q, weights, weight_stride, q_scales, queries, factors, req, CHAIN: gl.constexpr):  # fmt: skip
    """A request's queries, head weights and query scales into LDS."""
    GROUPS: gl.constexpr = group_rows(CHAIN)
    first = req * CHAIN * HEADS
    layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 8], [NW, 1], [1, 0])
    for g in gl.static_range(len(GROUPS)):
        m = gl.arange(0, GROUPS[g] * HEADS, gl.SliceLayout(1, layout))[:, None]
        d = gl.arange(0, KEY_DIM, gl.SliceLayout(0, layout))[None, :]
        m = first + group_first(CHAIN, g) * HEADS + m
        gl.amd.cdna4.async_copy.buffer_load_to_shared(queries[g], q, m * KEY_DIM + d)
    # Copies too: a load that a register waits for would hold up the key
    # copies behind it.
    i = gl.arange(0, SLOTS * HEADS // 2, lanes())
    pair = (req * CHAIN + i // (HEADS // 2)) * (weight_stride // 2) + i % (HEADS // 2)
    pairs = weights.to(gl.pointer_type(gl.int32)) + pair
    gl.amd.cdna4.async_copy.global_load_to_shared(
        factors[0], pairs, mask=i < CHAIN * HEADS // 2
    )
    i = gl.arange(0, SLOTS * HEADS, lanes())
    gl.amd.cdna4.async_copy.global_load_to_shared(
        factors[1], q_scales + first + i, mask=i < CHAIN * HEADS
    )


@gluon.jit
def _load_queries(queries, factors, CHAIN: gl.constexpr):
    """``(MFMA operands, weight * query scale of each head)`` by group."""
    GROUPS: gl.constexpr = group_rows(CHAIN)
    operands = ()
    head_weights = ()
    weights = factors[0].reinterpret(gl.bfloat16, [SLOTS * HEADS], flat())
    for g in gl.static_range(len(GROUPS)):
        operands += (queries[g].load(gl.DotOperandLayout(0, score_layout(), 16)),)
        at = group_first(CHAIN, g) * HEADS + gl.arange(
            0, GROUPS[g] * HEADS, gl.SliceLayout(1, score_layout())
        )
        head_weights += (
            weights.gather(at, axis=0).to(gl.float32) * factors[1].gather(at, axis=0),
        )
    return operands, head_weights


@aggregate
class MemoryQueries:
    """The index queries of an earlier launch, which a score task copies to
    LDS. ``index_select.py`` has the other source of queries, this launch's
    words, with the methods :meth:`follow`, :meth:`load`, :meth:`renew` and
    :meth:`row` of its own."""

    q: gl.tensor  # E4M3 [R, 32, 128]
    q_scales: gl.tensor  # FP32 [R, 32]
    weights: gl.tensor  # BF16 [R, weight_stride]
    weight_stride: gl.tensor
    # Each request's (queries by group, factors) in LDS. None for a selector.
    lds: object

    @gluon.jit
    def copy(self, r, CHAIN: gl.constexpr):
        """Copy request ``r``'s queries, a group of copies."""
        _copy_queries(
            self.q, self.weights, self.weight_stride, self.q_scales, self.lds[r][0],
            self.lds[r][1], r, CHAIN,
        )  # fmt: skip

    @gluon.jit
    def follow(self, f, starts, REQS: gl.constexpr, CHAIN: gl.constexpr):
        """The copies in the group of key step ``f``: the queries of a later
        request go with its first step."""
        for r in gl.static_range(1, REQS):
            if f == starts[r]:
                self.copy(r, CHAIN)

    @gluon.jit
    def load(self, r, CHAIN: gl.constexpr):
        """Request ``r``'s ``(MFMA operands, weight * query scale of each
        head)`` by group."""
        # The first request's queries were copied before any key.
        gl.amd.cdna4.async_copy.wait_group(RING - 1 if r == 0 else RING - 2)
        return _load_queries(self.lds[r][0], self.lds[r][1], CHAIN)

    @gluon.jit
    def renew(self, ring, place, cta, req, request_keys, step, CHAIN: gl.constexpr, FETCH: gl.constexpr):  # fmt: skip
        """Nothing: the keys in memory are the request's newest."""

    @gluon.jit
    def row(self, row):
        """Row ``row``'s query and head weights for a selector that scores."""
        m = gl.arange(0, HEADS, gl.SliceLayout(1, score_layout()))
        q_at: gl.constexpr = gl.DotOperandLayout(0, score_layout(), 16)
        qm = gl.arange(0, HEADS, gl.SliceLayout(1, q_at))[:, None]
        qd = gl.arange(0, KEY_DIM, gl.SliceLayout(0, q_at))[None, :]
        query = gl.load(self.q + ((row * HEADS + qm) * KEY_DIM + qd))
        head_weights = gl.load(self.weights + row * self.weight_stride + m)
        head_weights = head_weights.to(gl.float32)
        return query, head_weights * gl.load(self.q_scales + row * HEADS + m)


@gluon.jit
def copy_keys(keys, pages, positions, key_step, scale_ring, slot, SCALE_STEPS: gl.constexpr):  # fmt: skip
    """Copy a step of keys to ``key_step`` and their scales to slot ``slot``
    of ``scale_ring``. ``pages`` and ``positions`` are ``(of the key lanes, of
    the scale lanes)``."""
    layout: gl.constexpr = gl.BlockedLayout([16, 1], [8, 8], [1, NW], [0, 1])
    d = gl.arange(0, KEY_DIM, gl.SliceLayout(1, layout))[:, None]
    at = pages[0].to(gl.int64) * PAGE_BYTES + positions[0] % PAGE * KEY_DIM
    gl.amd.cdna4.async_copy.global_load_to_shared(key_step, keys + (at[None, :] + d))
    at = pages[1].to(gl.int64) * PAGE_BYTES + PAGE * KEY_DIM + positions[1] % PAGE * 4
    place = gl.arange(0, SCALE_STEPS * STEP, lanes())
    gl.amd.cdna4.async_copy.global_load_to_shared(
        scale_ring,
        (keys + at).to(gl.pointer_type(gl.float32)),
        mask=place // STEP == slot,
    )


@gluon.jit
def copy_step(keys, table, last_page, ring, f, run, REQS: gl.constexpr):
    """Copy step ``f`` of the task's keys, counted through the requests, into
    the LDS ring and, ``ID_AHEAD`` steps ahead, more page ids of its request.
    Positions past the request read page 0."""
    key_ring, scale_ring, ids = ring
    cta, lens, starts = run
    if f < starts[REQS]:
        req = gl.full([], 0, gl.int32)
        for r in gl.static_range(1, REQS):
            req = gl.where(f >= starts[r], r, req)
        request_keys = lens[0]
        step = f
        more = starts[1]
        for r in gl.static_range(1, REQS):
            request_keys = gl.where(req == r, lens[r], request_keys)
            step = gl.where(req == r, f - starts[r], step)
            more = gl.where(req == r, starts[r + 1] - starts[r], more)
        req_ids = ids.index(req)
        layout: gl.constexpr = gl.BlockedLayout([16, 1], [8, 8], [1, NW], [0, 1])
        ks = (
            gl.arange(0, STEP, gl.SliceLayout(0, layout)),
            gl.arange(0, RING * STEP, lanes()) % STEP,
        )
        pages = ()
        positions = ()
        for z in gl.static_range(2):
            at = position(step, ks[z], cta)
            page = req_ids.gather(step % ID_STEPS * STEP + ks[z], axis=0)
            pages += (gl.where(at < request_keys, page, 0),)
            positions += (at,)
        copy_keys(
            keys, pages, positions, key_ring.index(f % RING), scale_ring, f % RING, RING
        )
        if step + ID_AHEAD < more:
            place = gl.arange(0, ID_STEPS * STEP, lanes())
            _copy_ids(
                req_ids,
                table + req.to(gl.int64) * (last_page + 1),
                step + ID_AHEAD,
                place % STEP,
                cta,
                last_page,
                place // STEP == (step + ID_AHEAD) % ID_STEPS,
            )


@gluon.jit
def head_sums(query, head_weights, key, ROWS: gl.constexpr):
    """The weighted sum of a key's positive head scores, for ``ROWS`` rows:
    the bits of ``standard_cache_logits._score_rows_key_tile``."""
    acc = gl.zeros([ROWS * HEADS, STEP], gl.float32, score_layout())
    x = gl.amd.cdna4.mfma_scaled(
        a=query, a_scale=None, a_format="e4m3",
        b=key, b_scale=None, b_format="e4m3", acc=acc,
    )  # fmt: skip
    # ReLU as an integer maximum: a set sign bit is a negative integer. It has
    # a 4-byte encoding, and the floating-point one takes 8.
    x = gl.maximum(x.to(gl.int32, bitcast=True), 0).to(gl.float32, bitcast=True)
    x = x * head_weights[:, None]
    return gl.sum(gl.reshape(x, [ROWS, HEADS, STEP]), axis=1)


@gluon.jit
def final_scores(sums, key_scales, model_scale):
    """Head sums as finite scores. The key scales apply after the head sum, as
    on the regular path. A sum that is not a number gets the lowest score."""
    s = sums * model_scale * key_scales[None, :]
    return gl.minimum(gl.maximum(s, -HUGE), HUGE)


@gluon.jit
def _score_step(query, head_weights, key, scale_ring, scores, f, step, cta, request_keys, model_scale, first, CHAIN: gl.constexpr, ROWS: gl.constexpr,):  # fmt: skip
    """Scores of a step for ``ROWS`` rows, into LDS. A key that a row must not
    see (a later token's, or past the request) becomes ``ABSENT``."""
    s = head_sums(query, head_weights, key, ROWS)
    k = gl.arange(0, STEP, gl.SliceLayout(0, s.type.layout))
    s = final_scores(s, scale_ring.gather(f % RING * STEP + k, axis=0), model_scale)
    r = gl.arange(0, ROWS, gl.SliceLayout(1, s.type.layout))[:, None]
    end = request_keys - (CHAIN - 1) + first + r
    s = gl.where(position(step, k, cta)[None, :] < end, s, ABSENT)
    at = ((first + r) * WINDOW + step % WINDOW) * STEP + k[None, :]
    scores.scatter(gl.reshape(s, [ROWS * STEP]), gl.reshape(at, [ROWS * STEP]), axis=0)


@gluon.jit
def clear_scores(scores):
    """No key in the window's score places. Wave ``r`` clears row ``r``."""
    lane = gl.arange(0, 64 * NW, lanes())
    pair = gl.full([64 * NW], 0xFF800000FF800000 - (1 << 64), gl.int64, lanes())
    for v in gl.static_range(FRESH // 2):
        at = lane // 64 * (FRESH // 2 * 64) + lane % 64 + v * 64
        store_i64_all(scores, 0, at, pair)


@gluon.jit
def _best_dropped(scores, limit):
    """The best of a wave's scores below ``limit``."""
    best = scores[0] * 0 + ABSENT
    for g in gl.static_range(len(scores)):
        best = gl.maximum(best, gl.where(scores[g] < limit, scores[g], ABSENT))
    return wave_max(best)


@gluon.jit
def _first_untaken_tie(scores, js, tie, quota, base, CARRIED: gl.constexpr):
    """The place of the ``quota``-th (0-based) key at score ``tie`` in the
    order of the places. ``scores`` are the held keys, all before place
    ``base``, if ``CARRIED``, then registers of consecutive places."""
    first = gl.full([], -1, gl.int32)
    left = quota
    if CARRIED:
        number = count_lanes(scores[0] == tie)
        if left < number:
            # Held keys lie in no order: the greatest place with at most
            # ``quota`` such keys before it, bit by bit.
            first = first * 0
            bit = gl.full([], 1 << 30, gl.int32)
            while bit > 0:
                if first + bit < base:
                    before = count_lanes((scores[0] == tie) & (js[0] < first + bit))
                    first += gl.where(before <= quota, bit, 0)
                bit = bit >> 1
        left -= number
    HELD: gl.constexpr = len(scores) - FRESH
    for v in gl.static_range(FRESH):
        tied = scores[HELD + v] == tie
        number = count_lanes(tied)
        if (left >= 0) & (left < number):
            before = wave_inclusive_sum_i32(tied.to(gl.int32))
            first = base + v * 64 + count_lanes(before <= left)
        left -= number
    return first


@gluon.jit
def _list_kept(lists, row, scores, js, tie, first, TIES: gl.constexpr):
    """List a row's keys above score ``tie`` and, if ``TIES``, those at it
    whose place is before ``first``. Returns their number."""
    lane = gl.arange(0, 64 * NW, lanes()) % 64
    kept = ()
    number = lane * 0
    for g in gl.static_range(len(scores)):
        keep = scores[g] > tie
        if TIES:
            keep = keep | ((scores[g] == tie) & (js[g] < first))
        kept += (keep,)
        number += keep.to(gl.int32)
    through = wave_inclusive_sum_i32(number)
    at = through - number
    spare = 64 - LISTED + lane % LISTED  # past the listed keys
    for g in gl.static_range(len(scores)):
        place = gl.where(kept[g], at, spare)
        store_i64_all(lists, row * 64, place, word(scores[g], js[g]))
        at += kept[g].to(gl.int32)
    return scalar(wave_read_lane_i32(through, 63))


@gluon.jit
def _cut_row(memory, held, dropped, base, row, ranges, CARRIED: gl.constexpr):
    """:func:`_cut` of one row by one wave."""
    scores, lists, bins = memory
    lane = gl.arange(0, 64 * NW, lanes()) % 64
    s = ()
    js = ()
    if CARRIED:
        s += (held[0],)
        js += (held[1],)
    for v in gl.static_range(FRESH):
        got = load_i32_all(scores, row * (FRESH * 64), lane + v * 64)
        s += (got.to(gl.float32, bitcast=True),)
        js += (base + lane + v * 64,)
    # Bins linear in the score, from the best key to the worst of the lanes'
    # best ones: at least a key of each lane falls in.
    best = s[0]
    for g in gl.static_range(1, len(s)):
        best = gl.maximum(best, s[g])
    top = wave_max(best)
    low = -wave_max(gl.where(best == ABSENT, ABSENT, -best))
    width = gl.maximum(top - low, 1e-30) / CUT_BINS
    scale = 1.0 / width
    store_i32_all(bins, row * (2 * CUT_BINS), lane, lane * 0)
    # A key below the bins counts in a spare one of its lane.
    spare = (CUT_BINS + lane).to(gl.float32)
    depths = ()
    for g in gl.static_range(len(s)):
        depth = gl.minimum((top - s[g]) * scale, spare)
        depths += (depth,)
        count_all(bins, row * (2 * CUT_BINS), depth.to(gl.int32))
    through = wave_inclusive_sum_i32(load_i32_all(bins, row * (2 * CUT_BINS), lane))
    fits = count_lanes(through <= LISTED)
    count = scalar(wave_read_lane_i32(through, gl.maximum(fits - 1, 0)))
    count = gl.where(fits == 0, 0, count)
    # The best key past the bins that fit.
    rest = s[0] * 0 + ABSENT
    for g in gl.static_range(len(s)):
        rest = gl.maximum(rest, gl.where(depths[g] < fits.to(gl.float32), ABSENT, s[g]))
    tie = wave_max(rest)
    # A row whose bins are too full to give enough keys goes on score by
    # score.
    quota = gl.full([], 0, gl.int32)
    while (count < KEEP) & (tie != ABSENT):
        tied = gl.full([], 0, gl.int32)
        for g in gl.static_range(len(s)):
            tied += count_lanes(s[g] == tie)
        if tied > LISTED - count:
            quota = LISTED - count
            count = count * 0 + LISTED
        else:
            count += tied
            tie = _best_dropped(s, tie)
    first = gl.full([], -1, gl.int32)
    if quota > 0:
        first = _first_untaken_tie(s, js, tie, quota, base, CARRIED)
    # A better key that an earlier window dropped takes the place of this
    # window's: the list ends above the best dropped key, so that a selector
    # can tell the keys that it lacks.
    older = (dropped[0] > tie) | ((dropped[0] == tie) & (dropped[1] < first))
    tie = gl.where(older, dropped[0], tie)
    first = gl.where(older, dropped[1], first)
    if first > 0:
        count = _list_kept(lists, row, s, js, tie, first, True)
    else:
        count = _list_kept(lists, row, s, js, tie, first, False)
    # When a task has few keys, most keys of the request are in, and the last
    # of them is likely below this task's worst one.
    reach = count_lanes(through < GUESS) + 1
    few = scalar(wave_read_lane_i32(through, 63)) < FEW
    reach = gl.where(few, 4 * CUT_BINS, reach)
    guess = top - reach.to(gl.float32) * width
    pair = word(top, guess.to(gl.int32, bitcast=True)) + (lane * 0).to(gl.int64)
    store_i64_all(ranges[0], ranges[1] + row, gl.where(lane == 0, 0, 16), pair)
    entry = load_i64_all(lists, row * 64, lane)
    listed = (entry >> 32).to(gl.int32).to(gl.float32, bitcast=True)
    held = (gl.where(lane < count, listed, ABSENT), entry.to(gl.int32))
    return held, (tie, first)


@gluon.jit
def _cut(memory, held, dropped, base, ranges, CHAIN: gl.constexpr, CARRIED: gl.constexpr):  # fmt: skip
    """Cut each row's keys in LDS to its best :data:`LISTED` or a few less.

    Args:
        memory: LDS of the window's scores, of the lists and of the bins.
        held: ``(scores, places)`` of the keys kept so far, a key a lane; they
            compete again if ``CARRIED``.
        dropped: ``(score, place)`` of the best key dropped so far. The place
            is -1 when keys of that score may all have been dropped.
        base: The place of the window's first key among the task's.
        ranges: ``(LDS, first row)`` for the score range that should hold the
            2048th key of the whole row, as this task's keys tell it.

    Returns:
        ``(held, dropped)`` after the cut. Each wave works alone, without a
        barrier.
    """
    row = scalar(gl.arange(0, 64 * NW, lanes()) // 64)
    if row < CHAIN:
        held, dropped = _cut_row(memory, held, dropped, base, row, ranges, CARRIED)
    return held, dropped


@gluon.jit
def _send(wbuf, held, dropped, cta, first_row, CHAIN: gl.constexpr):
    """Each row's list and best dropped key to its selector, in one store."""
    lane = gl.arange(0, 64 * NW, lanes())
    row = first_row + lane // 64
    lane = lane % 64
    listed = lane < LISTED
    score = gl.where(listed, held[0], dropped[0])
    j = gl.where(listed, held[1], dropped[1])
    here = (score != ABSENT) & (j >= 0)
    place = gl.where(here, position(j // STEP, j % STEP, cta) + 1, 1)
    # The sum turns -0 into +0, which is the same score.
    payload = word(score + 0.0, place)
    at = gl.where(
        listed, row * ROW_WORDS + cta * LISTED + lane, CUTS + row * TASKS + cta
    )
    mask = (lane <= LISTED) & (row < first_row + CHAIN)
    gl.atomic_store(wbuf + at, payload, mask=mask, sem="relaxed", scope="gpu")


@gluon.jit
def score_buffers():
    """LDS for the scores of a window, for the lists and for the bins."""
    return (
        gl.allocate_shared_memory(gl.float32, [SLOTS * WINDOW * STEP], flat()),
        gl.allocate_shared_memory(gl.int64, [SLOTS * 64], flat()),
        gl.allocate_shared_memory(gl.int32, [SLOTS * 2 * CUT_BINS], flat()),
    )


@gluon.jit
def query_buffers(REQS: gl.constexpr, CHAIN: gl.constexpr):
    """LDS for each request's queries, by group."""
    GROUPS: gl.constexpr = group_rows(CHAIN)
    lay: gl.constexpr = gl.SwizzledSharedLayout(16, 1, KEY_DIM // 16, [1, 0])
    queries = ()
    for _ in gl.static_range(REQS):
        mine = ()
        for g in gl.static_range(len(GROUPS)):
            mine += (
                gl.allocate_shared_memory(
                    gl.float8e4nv, [GROUPS[g] * HEADS, KEY_DIM], lay
                ),
            )
        queries += (mine,)
    return queries


@gluon.jit
def key_buffers(REQS: gl.constexpr):
    """LDS for :data:`RING` steps of keys and scales, and for page ids."""
    return (
        gl.allocate_shared_memory(gl.float8e4nv, [RING, KEY_DIM, STEP], key_lds()),
        gl.allocate_shared_memory(gl.float32, [RING * STEP], flat()),
        gl.allocate_shared_memory(gl.int32, [REQS, ID_STEPS * STEP], flat()),
    )


@gluon.jit
def copy_first_ids(ids, task, block_table, table_width, REQS: gl.constexpr):
    """The first page ids of every request, a group of copies."""
    place = gl.arange(0, ID_STEPS * STEP, lanes())
    for r in gl.static_range(REQS):
        _copy_ids(
            ids.index(r), block_table + r * table_width, place // STEP, place % STEP,
            task, table_width - 1, place < ID_AHEAD * STEP,
        )  # fmt: skip
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def bounds(lens, table_width, REQS: gl.constexpr):
    """The lengths, no longer than the table, and each request's first step
    among the task's (one more for the end)."""
    starts = (gl.full([], 0, gl.int32),)
    bounded = ()
    for r in gl.static_range(REQS):
        n = gl.minimum(gl.maximum(lens[r], 0), table_width * PAGE)
        bounded += (wave_uniform_i32(n),)
        steps = gl.cdiv(gl.cdiv(bounded[r], TASKS), STEP)
        starts += (starts[r] + gl.where(bounded[r] <= TOPK, 0, steps),)
    return bounded, starts


@gluon.jit
def score_requests(mb, wbuf, source, keys, block_table, table_width, ring, run, memory, model_scale, ranges, REQS: gl.constexpr, CHAIN: gl.constexpr,):  # fmt: skip
    """Score the task's keys, whose first ``RING - 1`` steps are on their way
    to LDS, and send each row's best.

    Args:
        source: Where the queries come from (:class:`MemoryQueries`).
        ring: :func:`key_buffers`.
        run: ``(task, lens, starts)``, the latter from :func:`bounds`.
        memory: :func:`score_buffers`, with the scores cleared.
        ranges: LDS for the score ranges that :func:`_cut` guesses, an int64 a
            row of the launch.
    """
    GROUPS: gl.constexpr = group_rows(CHAIN)
    key_ring, scale_ring, _ = ring
    task, lens, starts = run
    scores = memory[0]
    lane = gl.arange(0, 64 * NW, lanes())
    for r in gl.static_range(REQS):
        operands, head_weights = source.load(r, CHAIN)
        if r == 0:
            mb.stamp("score", trace.READY)
        held = (gl.full([64 * NW], ABSENT, gl.float32, lanes()), lane * 0)
        dropped = (gl.full([], ABSENT, gl.float32), gl.full([], 0, gl.int32))
        steps = starts[r + 1] - starts[r]
        for step in range(0, steps):
            f = starts[r] + step
            gl.amd.cdna4.async_copy.wait_group(RING - 2)
            if f >= RING - 1:  # the first steps are new already
                source.renew(ring, f % RING, task, r, lens[r], step, CHAIN, False)
            key = key_ring.index(f % RING).load(
                gl.DotOperandLayout(1, score_layout(), 16)
            )
            coming = f + RING - 1
            copy_step(keys, block_table, table_width - 1, ring, coming, run, REQS)
            source.follow(coming, starts, REQS, CHAIN)
            gl.amd.cdna4.async_copy.commit_group()
            for g in gl.static_range(len(GROUPS)):
                _score_step(
                    operands[g], head_weights[g], key, scale_ring, scores, f, step, task,
                    lens[r], model_scale, group_first(CHAIN, g), CHAIN, GROUPS[g],
                )  # fmt: skip
            if (step % WINDOW == WINDOW - 1) & (step + 1 < steps):
                gl.barrier()
                base = (step + 1 - WINDOW) * STEP
                held, dropped = _cut(
                    memory, held, dropped, base, (ranges, r * CHAIN), CHAIN, True
                )
                clear_scores(scores)
                gl.barrier()
        if r == REQS - 1:
            mb.stamp("score", trace.COMPUTED)
        if steps > 0:
            gl.barrier()
            base = (steps - 1) // WINDOW * WINDOW * STEP
            if steps <= WINDOW:
                held, dropped = _cut(
                    memory, held, dropped, base, (ranges, r * CHAIN), CHAIN, False
                )
            else:
                held, dropped = _cut(
                    memory, held, dropped, base, (ranges, r * CHAIN), CHAIN, True
                )
            _send(wbuf, held, dropped, task, r * CHAIN, CHAIN)
            if r < REQS - 1:
                clear_scores(scores)
                gl.barrier()
    mb.stamp("score", trace.END)
    gl.amd.cdna4.async_copy.wait_group(0)


@gluon.jit
def score_stage(mb, wbuf, task, q, q_scales, keys, weights, weight_stride, seq_lens, block_table, table_width, model_scale, ranges, REQS: gl.constexpr, CHAIN: gl.constexpr,):  # fmt: skip
    """Task ``task`` of a launch whose queries are in memory.

    Returns the requests' lengths. ``ranges`` as for :func:`score_requests`."""
    mb.stamp("score", trace.START)
    ring = key_buffers(REQS)
    queries = query_buffers(REQS, CHAIN)
    lds = ()
    for r in gl.static_range(REQS):
        factors = (
            gl.allocate_shared_memory(gl.int32, [SLOTS * HEADS // 2], flat()),
            gl.allocate_shared_memory(gl.float32, [SLOTS * HEADS], flat()),
        )
        lds += ((queries[r], factors),)
    source = MemoryQueries(q, q_scales, weights, weight_stride, lds)
    memory = score_buffers()

    # The lengths and the first page ids: all that the keys wait for.
    lens = ()
    for r in gl.static_range(REQS):
        lens += (gl.load(seq_lens + r).to(gl.int32),)
    gl.static_assert(ID_AHEAD * STEP == 64 * NW)
    copy_first_ids(ring[2], task, block_table, table_width, REQS)
    source.copy(0, CHAIN)
    gl.amd.cdna4.async_copy.commit_group()
    clear_scores(memory[0])
    gl.amd.cdna4.async_copy.wait_group(1)
    lens, starts = bounds(lens, table_width, REQS)
    run = (task, lens, starts)
    for ahead in gl.static_range(RING - 1):
        f = starts[0] + ahead
        copy_step(keys, block_table, table_width - 1, ring, f, run, REQS)
        source.follow(f, starts, REQS, CHAIN)
        gl.amd.cdna4.async_copy.commit_group()
    score_requests(
        mb, wbuf, source, keys, block_table, table_width, ring, run, memory,
        model_scale, ranges, REQS, CHAIN,
    )  # fmt: skip
    return lens
