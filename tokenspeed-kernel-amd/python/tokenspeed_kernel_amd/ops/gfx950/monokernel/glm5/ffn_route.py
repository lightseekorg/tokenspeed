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
"""The router of a GLM-5.3 FFN launch, and the table that its experts run by.

* router, ``(H / SLICE) x 16`` tasks: 16 experts of the BF16 gate times one K
  slice of every row, the slice split over the CTA's waves. The rows carry the
  norm's weight but not their RMS, so no router task waits for a whole row.
  The FP32 partial logits go out as words (``lg``).
* pick, a task a row: the row's partials summed in slice order, times the
  row's ``rsqrt(mean square + eps)`` and rounded to BF16, then the regular
  router's selection: BF16 sigmoid scores, the top 8 of ``score + bias`` (ties
  to the lower expert), the weights normalized and scaled with a BF16
  rounding each. The task publishes a word a pick (``rt``): expert and weight.

Every CTA groups the launch's picks by expert (:func:`read_table`): lane masks
make it a few dozen instructions of one wave, and every CTA gets the same
table, so no hand-off carries it. A unit is a distinct expert of the launch:
its index in the order of the first picks, from 1. Unit 0 is the shared
expert, which every row takes.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import (
    hw_rcp,
    wave_ballot_i64,
    wave_mbcnt,
    wave_popcount_i64,
    wave_uniform_i32,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    dims,
    ffn_input,
    wave_lds,
    words,
)

cdna4 = gl.amd.cdna4

EXPERTS = gl.constexpr(dims.EXPERTS)
TOP_K = gl.constexpr(dims.TOP_K)
ROUTED_SCALE = gl.constexpr(dims.ROUTED_SCALE)
# The key of an expert without a number: below every real one, above the
# -infinity that a selected one leaves (:func:`_select`).
LOWEST = gl.constexpr(-3.0e38)
SLICE = gl.constexpr(512)  # K of a router task
TILE = gl.constexpr(16)  # experts of a router task
# Words of ``lg``: a router task's rows of two FP32 partials a word side by
# side, whole cache lines of its own. A store that covers a part of a line
# takes longer to arrive than one that covers it.
ROW_WORDS = gl.constexpr(int(TILE) // 2)
TASK_WORDS = gl.constexpr(dims.MAX_ROWS * int(ROW_WORDS))
RT_WORDS = gl.constexpr(16)  # of a row in ``rt``: a cache line, the picks twice


def router_tasks(hidden: int) -> int:
    return hidden // int(SLICE) * (dims.EXPERTS // int(TILE))


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        # [slice][16 experts][row][expert / 2]
        ("lg", router_tasks(hidden) * int(TASK_WORDS)),
        # [row][slot]
        ("rt", dims.MAX_ROWS * int(RT_WORDS)),
    )


@gluon.constexpr_function
def take_rows(rows):
    """Rows of a unit in ``take_smem`` (:func:`read_table`)."""
    return 8 if int(rows) <= 8 else 16


@gluon.constexpr_function
def _mfma(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )


@gluon.jit
def first_column(task):
    """First column of router task ``task``'s slice."""
    return task // (EXPERTS // TILE) * SLICE


@gluon.jit
def issue_router(task, live, gate, H: gl.constexpr):
    """Issue the gate's loads of router task ``task``, where ``live``."""
    NW: gl.constexpr = gl.num_warps()
    KW: gl.constexpr = SLICE // NW
    bl: gl.constexpr = gl.DotOperandLayout(1, _mfma(NW), 8)
    p = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    k = gl.arange(0, KW, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    n = gl.arange(0, TILE, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    first = (task % (EXPERTS // TILE)) * TILE
    k0 = first_column(task)
    return cdna4.buffer_load(
        gate,
        ((first + n) * H + k0)[None, None, :]
        + (p * KW)[:, None, None]
        + k[None, :, None],
        mask=live & (n >= 0)[None, None, :],
        cache=".cg",
    )


@gluon.jit
def router_stage(task, b, piece, wbuf, LG, R: gl.constexpr):
    """Router task ``task``: ``b`` from :func:`issue_router`, ``piece`` the
    un-normed rows' slice (``ffn_input.issue_columns``). ``LG``: first word of
    this launch's copy of ``lg``."""
    NW: gl.constexpr = gl.num_warps()
    KW: gl.constexpr = SLICE // NW
    RP: gl.constexpr = ffn_input.padded_rows(R)
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RP, NW, KW], mx._padded_rows([RP, NW, KW], NW * KW, 16)
    )
    PARTS: gl.constexpr = ffn_input.row_parts(R)
    for i in gl.static_range(len(PARTS)):
        x = ffn_input.weighted(piece[i]).to(gl.bfloat16)
        x_smem.slice(PARTS[i][0], PARTS[i][1]).store(
            gl.reshape(x, [PARTS[i][1], NW, KW])
        )
    mfma: gl.constexpr = _mfma(NW)
    a = mx._a_tile(x_smem, 0, 0, RP, NW, gl.DotOperandLayout(0, mfma, 8))
    acc = cdna4.mfma(a, b, gl.zeros([NW, 16, TILE], gl.float32, mfma))
    # Sum the waves in a lane: each lane reads every wave's partial.
    part_smem = gl.allocate_shared_memory(
        gl.float32, [NW, 16, TILE], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    part_smem.store(acc)
    gl.barrier()  # wave 0 reads the stores through wave_lds
    if wave_lds.wave_index() == 0:
        # Lanes in the order of the words, 8 rows a store.
        SL: gl.constexpr = gl.BlockedLayout(
            [NW, 1, 2], [1, 8, 8], [NW, 1, 1], [2, 1, 0]
        )
        p = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
        m = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, SL)))
        n = gl.arange(0, TILE, gl.SliceLayout(0, gl.SliceLayout(1, SL)))
        at = (p[:, None, None] * 16 + m[None, :, None]) * TILE + n[None, None, :]
        part = gl.sum(
            wave_lds.load_f32(part_smem, at, (m < R)[None, :, None] & (at >= 0)), axis=0
        )
        bits = gl.reshape(part, [16, TILE // 2, 2]).to(gl.int32, bitcast=True)
        word = _join_words(bits)
        wl: gl.constexpr = word.type.layout
        r = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        w = gl.arange(0, TILE // 2, gl.SliceLayout(0, wl))[None, :]
        at = task * TASK_WORDS + r * ROW_WORDS + w
        words.store(wbuf + LG + at, word, r < R, "gpu")


@gluon.jit
def _join_words(bits):
    """int32 ``[..., 2]`` (both in a lane) as int64 words, element 0 low."""
    i = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, bits.type.layout)))
    wide = (bits.to(gl.int64) & 0xFFFFFFFF) << (32 * i)[None, None, :].to(gl.int64)
    return gl.sum(wide, axis=2)


@gluon.jit
def _swap(values, entries, i: gl.constexpr):
    """Order the elements ``i`` and ``i + 1`` of a lane, the larger first."""
    a, b = values[i], values[i + 1]
    ea, eb = entries[i], entries[i + 1]
    late = b > a
    new = (gl.where(late, b, a), gl.where(late, a, b))
    new_e = (gl.where(late, eb, ea), gl.where(late, ea, eb))
    return (
        values[:i] + new + values[i + 2 :],
        entries[:i] + new_e + entries[i + 2 :],
    )


@gluon.jit
def _select(values, entries, sel_smem):
    """The top 8 of a wave's 256 ``values``, largest first, ties to the lower
    index: ``values`` and ``entries`` are 4 tensors ``[waves, 64]``, element
    ``i`` of lane ``l`` index ``4 l + i``. Winner ``k``'s entry goes to
    ``sel_smem[k]``.

    A lane keeps its elements in order, so a round compares one value a lane,
    and the winner's lane moves its next one up. The winners store
    themselves: nothing is broadcast."""
    # A stable sorting network: only neighbours swap, and only if out of order.
    values, entries = _swap(values, entries, 0)
    values, entries = _swap(values, entries, 2)
    values, entries = _swap(values, entries, 1)
    values, entries = _swap(values, entries, 0)
    values, entries = _swap(values, entries, 2)
    values, entries = _swap(values, entries, 1)
    v0, v1, v2, v3 = values
    e0, e1, e2, e3 = entries
    for k in gl.static_range(TOP_K):
        top = v0 == gl.max(v0, axis=1)[:, None]
        won = top & (wave_mbcnt(wave_ballot_i64(top.to(gl.int32))) == 0)
        wave_lds.store_i32(sel_smem, e0 * 0 + k, e0, won)
        v0 = gl.where(won, v1, v0)
        v1 = gl.where(won, v2, v1)
        v2 = gl.where(won, v3, v2)
        v3 = gl.where(won, -float("inf"), v3)
        e0 = gl.where(won, e1, e0)
        e1 = gl.where(won, e2, e1)
        e2 = gl.where(won, e3, e2)


@gluon.jit
def pick_stage(
    mb,
    row,
    scale,
    bias,
    wbuf,
    LG,
    RT,
    H: gl.constexpr,
    STAGE: gl.constexpr,
):
    """The pick task of ``row``, on wave 0. ``scale``: the row's ``rsqrt(mean
    square + eps)`` (``ffn_input.row_stage``); ``LG`` and ``RT``: first words
    of this launch's copies of ``lg`` and ``rt``."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    SLICES: gl.constexpr = H // SLICE
    LL: gl.constexpr = mailbox.lane_layout(NW)
    sel_smem = gl.allocate_shared_memory(
        gl.int32, [TOP_K], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    gl.barrier()  # the winners can take the LDS that every wave read before
    if wave_lds.wave_index() == 0:
        lane = gl.arange(0, 64 * NW, LL)
        biases = ()
        for i in gl.static_range(4):
            biases += (cdna4.buffer_load(bias, lane * 4 + i),)
        index = ()
        for s in gl.static_range(SLICES):
            for i in gl.static_range(2):
                w = lane * 2 + i
                at = (s * (EXPERTS // TILE) + w // ROW_WORDS) * TASK_WORDS
                index += (LG + at + row * ROW_WORDS + w % ROW_WORDS,)
        got = words.poll(mb, wbuf, index, words.everyone(), "gpu")
        mb.stamp(STAGE, trace.READY)
        logits = _pair(got[0]) + _pair(got[1])
        for s in gl.static_range(1, SLICES):
            part = _pair(got[2 * s]) + _pair(got[2 * s + 1])
            logits = _add4(logits, part)
        values = ()
        entries = ()
        for i in gl.static_range(4):
            x = (logits[i] * scale).to(gl.bfloat16).to(gl.float32)
            score = hw_rcp(1.0 + gl.exp(-x)).to(gl.bfloat16)
            bits = score.to(gl.uint16, bitcast=True).to(gl.int32) << 16
            value = score.to(gl.float32) + biases[i].to(gl.float32)
            # A row can hold any bits. NaN would never win, and an expert
            # could then fill two of the row's picks: the experts' stages
            # need 8 distinct ones. No comparison with NaN holds.
            value = gl.where(value > LOWEST, value, LOWEST)
            values += (gl.reshape(value, [NW, 64]),)
            entries += (gl.reshape(bits | (lane * 4 + i), [NW, 64]),)
        _select(values, entries, sel_smem)
        # The regular weights: over the row's sum of scores, then scaled, with
        # a BF16 rounding each.
        total = _score(wave_lds.load_i32(sel_smem, lane * 0, lane >= 0))
        for k in gl.static_range(1, TOP_K):
            total += _score(wave_lds.load_i32(sel_smem, lane * 0 + k, lane >= 0))
        total = total.to(gl.bfloat16).to(gl.float32)
        pick = wave_lds.load_i32(sel_smem, lane % TOP_K, lane < RT_WORDS)
        weight = gl.fdiv(_score(pick), total).to(gl.bfloat16)
        weight = (weight.to(gl.float32) * ROUTED_SCALE).to(gl.bfloat16)
        # Bits 24 to 63 stay 0, so no word is all ones.
        word = weight.to(gl.uint16, bitcast=True).to(gl.int64)
        word |= (pick & 0xFF).to(gl.int64) << 16
        mb.stamp(STAGE, trace.COMPUTED)
        words.store(wbuf + RT + row * RT_WORDS + lane, word, lane < RT_WORDS, "gpu")
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _add4(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]


@gluon.jit
def _score(pick):
    """The BF16 score of a pick entry, as FP32."""
    return (pick & -65536).to(gl.float32, bitcast=True)


@gluon.jit
def _pair(word):
    """An int64 word as its two FP32 values, the low one first."""
    lo = word.to(gl.int32).to(gl.float32, bitcast=True)
    return lo, (word >> 32).to(gl.int32).to(gl.float32, bitcast=True)


@gluon.jit
def _bits(expert, live):
    """The lane masks of the 8 bits of ``expert``, then the mask of ``live``."""
    out = ()
    for b in gl.static_range(8):
        out += (wave_ballot_i64(((expert >> b) & 1) & live.to(gl.int32)),)
    return out + (wave_ballot_i64(live.to(gl.int32)),)


@gluon.jit
def _same(expert, bits):
    """The lanes of ``bits`` (:func:`_bits`) with this lane's ``expert``."""
    same = bits[8]
    for b in gl.static_range(8):
        # All ones where this lane's bit is set.
        own = ((expert << (31 - b)) >> 31).to(gl.int64)
        same = same & ~(bits[b] ^ own)
    return same


@gluon.jit
def _below_first(mask):
    """The lanes below ``mask``'s first one."""
    return (mask - 1) & ~mask


@gluon.jit
def _before(lead, same):
    """How many picks of ``lead`` come before the first pick of the expert.
    Both hold a lane mask for each 64 picks."""
    count = wave_popcount_i64(lead[0] & _below_first(same[0]))
    if len(lead) == 2:
        later = wave_popcount_i64(lead[0]) + wave_popcount_i64(
            lead[1] & _below_first(same[1])
        )
        count = gl.where(same[0] == 0, later, count)
    return count


@gluon.jit
def read_table(mb, wbuf, RT, R: gl.constexpr):
    """Wait for the pick words, group the picks by expert and keep the table
    in LDS. Wave 0 does the work. The caller's barrier has run when this
    returns.

    Returns:
        ``(unit_smem, take_smem)``, int32. ``unit_smem [128]``: unit ``u``'s
        expert, and the unit count (the shared expert's unit 0 included) at 0.
        ``take_smem``: for unit ``u`` and row ``r``, at ``u take_rows + r``,
        ``BF16 weight << 16 | 0x80 | slot`` where the row picked the unit,
        else 0. Unit 0 is every row's slot 8, with weight 1.
    """
    NW: gl.constexpr = gl.num_warps()
    P: gl.constexpr = R * TOP_K
    RS: gl.constexpr = take_rows(R)
    TAKES: gl.constexpr = triton.next_power_of_2((P + 1) * RS)
    line: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    unit_smem = gl.allocate_shared_memory(gl.int32, [128], line)
    take_smem = gl.allocate_shared_memory(gl.int32, [TAKES], line)
    # The table can take the LDS that other waves still read.
    gl.barrier()
    take_smem.store(gl.zeros([TAKES], gl.int32, gl.BlockedLayout([4], [64], [NW], [0])))
    gl.barrier()  # wave 0 stores the table through wave_lds
    if wave_lds.wave_index() == 0:
        lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        wave_lds.store_i32(
            take_smem, lane, lane * 0 + (0x3F800000 | 0x80 | TOP_K), lane < R
        )
        index = ()
        for h in gl.static_range((P + 63) // 64):
            p = gl.minimum(lane + 64 * h, P - 1)
            index += (RT + p // TOP_K * RT_WORDS + p % TOP_K,)
        got = words.poll(mb, wbuf, index, words.everyone(), "gpu")
        experts = ()
        bits = ()
        for h in gl.static_range(len(got)):
            expert = (got[h] >> 16).to(gl.int32) & 0xFF
            experts += (expert,)
            bits += (_bits(expert, lane + 64 * h < P),)
        same = ()
        firsts = ()
        lead = ()
        for h in gl.static_range(len(got)):
            row_same = (_same(experts[h], bits[0]),)
            if len(got) == 2:
                row_same += (_same(experts[h], bits[1]),)
            rank = wave_mbcnt(row_same[h])
            if h == 1:
                rank += wave_popcount_i64(row_same[0])
            first = (rank == 0) & (lane + 64 * h < P)
            same += (row_same,)
            firsts += (first,)
            lead += (wave_ballot_i64(first.to(gl.int32)),)
        for h in gl.static_range(len(got)):
            p = lane + 64 * h
            unit = 1 + _before(lead, same[h])
            weight = (got[h].to(gl.int32) & 0xFFFF) << 16
            wave_lds.store_i32(
                take_smem,
                unit * RS + p // TOP_K,
                weight | 0x80 | (p % TOP_K),
                p < P,
            )
            wave_lds.store_i32(unit_smem, unit, experts[h], firsts[h])
        units = 1 + wave_popcount_i64(lead[0])
        if len(got) == 2:
            units += wave_popcount_i64(lead[1])
        wave_lds.store_i32(unit_smem, lane * 0, units, lane == 0)
    gl.barrier()  # every wave reads the table that wave 0 stored
    return unit_smem, take_smem


@gluon.jit
def scalar(smem, index):
    """Element ``index`` of a rank-1 int32 LDS buffer, in an SGPR."""
    one: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    at = gl.full([1], 0, gl.int32, one) + index
    return wave_uniform_i32(gl.sum(smem.gather(at, 0), axis=0))


__all__ = [
    "SLICE",
    "first_column",
    "issue_router",
    "pick_stage",
    "read_table",
    "regions",
    "router_stage",
    "router_tasks",
    "scalar",
    "take_rows",
]
