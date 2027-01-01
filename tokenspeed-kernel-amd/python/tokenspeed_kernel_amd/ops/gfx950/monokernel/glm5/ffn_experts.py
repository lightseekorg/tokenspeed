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
"""The experts of a GLM-5.3 FFN launch: gate, up and down projections.

The stages read the regular A4W4 path's weights in place: the routed experts'
N16 banks (W13's 16-row groups alternate gate and up) and the shared expert's
dense MFMA-tile weights (gate rows over up rows) with its N16 scale banks. A
launch reads each distinct expert (a unit, :mod:`ffn_route`) once, whatever
the number of rows that picked it.

* up: a unit is :func:`unit_tasks` tasks of ``COLUMNS`` gate and as many up
  columns over the whole K, split over the waves. Every row takes part in the
  MFMAs; the rows that picked the unit publish their BF16 intermediate as words
  (``h``). The shared expert's tasks run before the routes are known, on CTAs
  without a router task. The routed tasks are dealt round by round, ``GRID`` a
  round: 8 units at TP8, 4 at TP4.
* down: CTA ``t`` computes the output columns ``T t .. T t + T - 1`` of every
  unit (``T = hidden / GRID``, 24), so one CTA folds a row's routes and reduces
  them over the ranks with no hand-off in between. A chunk is ``CHUNK`` units,
  one a wave. The wave quantizes the unit's intermediates to MXFP4 in the
  MFMA's own lane order, a block of 32 values a lane, multiplies, and adds
  ``weight x result`` to a running FP32 sum of its own. So a chunk needs no LDS
  and no other wave, and the chunks of finished up rounds run while later
  weights stream.

:func:`schedule` orders the launch's loads and tasks.

The arithmetic follows the regular stages: gate, up, SiLU and the product
rounded to BF16, MXFP4 with the "even" exponent rule, the down chain over K in
order. The sum over a row's routes and the shared expert stays in FP32 up to
one BF16 rounding.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import _silu_and_mul
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_impl,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    dims,
    ffn_input,
    ffn_route,
    wave_lds,
    words,
)

cdna4 = gl.amd.cdna4

GRID = gl.constexpr(dims.GRID)
EXPERTS = gl.constexpr(dims.EXPERTS)
TOP_K = gl.constexpr(dims.TOP_K)
PICKS = gl.constexpr(dims.TOP_K + 1)  # a row's routes, then the shared expert
COLUMNS = gl.constexpr(8)  # gate (and up) columns of an up task
SPLIT = gl.constexpr(8)  # its K-split waves
CHUNK = gl.constexpr(8)  # units of a down chunk
WINDOW = gl.constexpr(32)  # the two 16-column blocks that hold a CTA's columns

# Kinds of the steps of a schedule.
ISSUE_UP = gl.constexpr(0)
RUN_UP = gl.constexpr(1)
ISSUE_DOWN = gl.constexpr(2)
ISSUE_H = gl.constexpr(3)
RUN_DOWN = gl.constexpr(4)


def regions(inter: int) -> tuple[tuple[str, int], ...]:
    # [row][route, shared last][inter / 4]
    return (("h", dims.MAX_ROWS * int(PICKS) * inter // 4),)


@aggregate
class ExpertOps:
    w13: gl.tensor  # uint8 N16 bank [256, 2 inter, H / 2]
    w13_scale: gl.tensor  # uint8 N16 scale bank
    w2: gl.tensor  # uint8 N16 bank [256, H, inter / 2]
    w2_scale: gl.tensor  # uint8 N16 scale bank
    sw13: gl.tensor  # uint8 [2 inter, H / 2]: the shared expert's MFMA tiles
    sw13_scale: gl.tensor  # uint8 its single-expert N16 scale bank
    sw2: gl.tensor  # uint8 [H, inter / 2]
    sw2_scale: gl.tensor  # uint8 its single-expert N16 scale bank


@gluon.constexpr_function
def unit_tasks(inter):
    """Up tasks of a unit."""
    return int(inter) // int(COLUMNS)


@gluon.constexpr_function
def chunk_rounds(inter):
    """Up rounds that make the intermediates of a down chunk."""
    return int(CHUNK) * unit_tasks(inter) // int(GRID)


@gluon.constexpr_function
def chunk_choices(rows):
    """The down chunks that a launch's code holds, fewest first; the most are
    a launch's whose routes are all distinct. A round without tasks still
    costs its loads' address work, and rows of one text share experts: most
    launches need about two thirds of the most."""
    most = int(rows) * int(TOP_K) // int(CHUNK)
    return tuple(sorted({(2 * most + 2) // 3, (5 * most + 5) // 6, most}))


@gluon.constexpr_function
def schedule(chunks, inter):
    """The order of a CTA's loads and tasks for ``chunks`` down chunks and
    their up rounds: ``(kind, index)`` steps. The index is an up round or a
    down chunk; chunk -1 is the shared expert.

    Two up rounds are in flight. A chunk runs two rounds after the last up
    round that writes its intermediates, so that the slower CTAs have written
    theirs too. Its loads go out a round before it runs and ahead of that
    step's up loads: a wave's loads end in order, so what is issued behind
    them does not hold them up. So the registers in flight do not grow with
    the rows. Once the up loads are out, the down weights go a chunk further
    ahead."""
    ahead, lag = 2, 2
    each = chunk_rounds(inter)
    n = each * chunks

    def chunk_of(step):
        done = step - lag + 1  # up rounds that are old enough
        return done // each - 1 if done > 0 and done % each == 0 else None

    shared = max(n - 3, 0)
    steps = [(int(ISSUE_UP), j) for j in range(min(ahead, n))]
    weights = 0
    for j in range(n + lag):
        if j < n:
            steps.append((int(RUN_UP), j))
        if j == shared + 1:
            steps.append((int(RUN_DOWN), -1))
        if chunk_of(j) is not None:
            steps.append((int(RUN_DOWN), chunk_of(j)))
        if j == shared:
            steps += [(int(ISSUE_DOWN), -1), (int(ISSUE_H), -1)]
        chunk = chunk_of(j + 1)
        if chunk is not None and chunk < chunks:
            if weights == chunk:
                steps.append((int(ISSUE_DOWN), weights))
                weights += 1
            steps.append((int(ISSUE_H), chunk))
        if j + ahead < n:
            steps.append((int(ISSUE_UP), j + ahead))
        elif j + 1 >= lag and weights < chunks:
            steps.append((int(ISSUE_DOWN), weights))
            weights += 1
    return tuple(steps)


@gluon.constexpr_function
def issued(steps, kind, index):
    """The place of step ``(kind, index)`` among the steps of its kind."""
    return [i for k, i in steps if k == int(kind)].index(index)


@gluon.jit
def _word_ptr(scales):
    return scales.to(gl.pointer_type(gl.uint32), bitcast=True)


@gluon.jit
def issue_up(
    bank, scale_bank, expert, index, gap, live, H: gl.constexpr, INTER: gl.constexpr
):
    """Issue the W13 loads of up task ``index`` of ``expert``: its columns
    from ``COLUMNS x index`` on.

    Args:
        bank, scale_bank: A routed bank, or the shared expert's (``expert``
            0).
        gap: Blocks of 16 rows from a gate block to its up block: 1 in a
            routed bank (gate block ``2 b``), ``INTER / 16`` in the shared
            expert's (gate block ``b``).
        live: False: the loads read no memory.

    Returns:
        ``(tiles, exponent words)`` of a wave's chain steps.
    """
    C: gl.constexpr = COLUMNS
    N: gl.constexpr = 2 * C
    bl: gl.constexpr = mx.b_layout(SPLIT, 1)
    s = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    k = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    n = gl.arange(0, N, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    STRIDE: gl.constexpr = INTER * H  # bytes of an expert's W13
    row = index * C + n % C
    block = gl.where(gap == 1, row // 16 * 2, row // 16) + n // C * gap
    at = (
        expert * STRIDE
        + (block * (16 * (H // 2)) + row % 16 * 16)[None, None, :]
        + (s * 2048)[:, None, None]
        + (k // 16 * 256 + k % 16)[None, :, None]
    )
    sl: gl.constexpr = mx.scale_layout(SPLIT, 1, 1)
    ss = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, sl)))
    sn = gl.arange(0, N, gl.SliceLayout(0, gl.SliceLayout(2, sl)))
    sg = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, sl)))
    # A word holds the exponents of a gate and up row over two k-iterations:
    # the scale banks pair the blocks of both weights alike.
    row = index * C + sn % C
    word_at = (
        expert * (STRIDE // 64)
        + (row // 16 * (H // 256 * 64) + row % 16)[None, :, None]
        + (ss * 64)[:, None, None]
        + (sg * 16)[None, None, :]
    )
    on = live & (at >= 0)
    word_on = live & (word_at >= 0)
    tiles = ()
    exponents = ()
    for i in gl.static_range(H // 128 // SPLIT):
        kit = (i // 2) * (2 * SPLIT) + i % 2
        tiles += (cdna4.buffer_load(bank, at + kit * 1024, mask=on, cache=".cg"),)
        if i % 2 == 0:
            word = cdna4.buffer_load(
                _word_ptr(scale_bank),
                word_at + (i // 2) * (SPLIT * 64),
                mask=word_on,
                cache=".cg",
            )
            exponents += (word, word)
    return tiles, exponents


@gluon.jit
def allocate_up():
    """Two LDS buffers of an up task's partial sums: a task's epilogue reads
    one while the next task fills the other. Then the epilogue's scratch."""
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    SHAPE: gl.constexpr = [SPLIT, 16, 2 * COLUMNS]
    return (
        gl.allocate_shared_memory(gl.float32, SHAPE, flat),
        gl.allocate_shared_memory(gl.float32, SHAPE, flat),
        gl.allocate_shared_memory(
            gl.int32, [64], gl.SwizzledSharedLayout(1, 1, 1, [0])
        ),
    )


@gluon.jit
def up_task(
    mb,
    lds,
    partials,
    BUFFER: gl.constexpr,
    w,
    unit,
    index,
    take_smem,
    wbuf,
    HR,
    SHARED: gl.constexpr,
    R: gl.constexpr,
    INTER: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Up task ``index`` of ``unit``: the MFMAs over the rows of ``lds``
    (:mod:`ffn_input`) with the weights ``w`` of :func:`issue_up`, SwiGLU, and
    the words of the rows that picked the unit. ``partials``:
    :func:`allocate_up`, of which the task takes ``BUFFER``. ``HR``: first word
    of this launch's copy of ``h``."""
    tiles, exponents = w
    C: gl.constexpr = COLUMNS
    RP: gl.constexpr = ffn_input.padded_rows(R)
    al: gl.constexpr = mx.a_layout(SPLIT, 1)
    sal: gl.constexpr = mx.scale_layout(SPLIT, 1, 0)
    acc = mx.gemv_zero(SPLIT, 1)
    for i in gl.static_range(len(tiles)):
        a = mx._a_tile(lds[0][i * SPLIT // 16], (i * SPLIT) % 16, 0, RP, SPLIT, al)
        a_s = mx._a_tile(lds[1][i * SPLIT // 16], (i * SPLIT) % 16, 0, RP, SPLIT, sal)
        n = gl.arange(
            0,
            2 * C,
            gl.SliceLayout(0, gl.SliceLayout(2, exponents[i].type.layout)),
        )
        shift = 16 * (i % 2) + 8 * (n // C)
        b_s = ((exponents[i] >> shift[None, :, None]) & 0xFF).to(gl.uint8)
        acc = cdna4.mfma_scaled(a, a_s, "e2m1", tiles[i], b_s, "e2m1", acc)
    mb.stamp(STAGE, trace.READY)
    partials[BUFFER].store(acc)
    # Wave 0 reads the stores through wave_lds. With two buffers this barrier
    # also ends its reads of the last task's before the next task stores.
    gl.barrier()
    # One wave holds the whole epilogue: 16 rows by 4 lanes of C / 4 columns.
    if wave_lds.wave_index() == 0:
        V: gl.constexpr = C // 4
        L: gl.constexpr = gl.BlockedLayout(
            [SPLIT, 1, V // 2], [1, 16, 4], [1, gl.num_warps(), 1], [2, 1, 0]
        )
        s = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, L)))
        m = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, L)))
        p = gl.arange(0, C // 2, gl.SliceLayout(0, gl.SliceLayout(1, L)))
        # LDS elements of 8 bytes: two adjacent columns.
        at = (s[:, None, None] * 16 + m[None, :, None]) * C + p[None, None, :]
        live = (m < R)[None, :, None] & (at >= 0)
        gate = _pairs(wave_lds.load_i64(partials[BUFFER], at, live))
        up = _pairs(wave_lds.load_i64(partials[BUFFER], at + C // 2, live))
        act = _silu_and_mul(
            gate, up, unit * 0 + (EXPERTS if SHARED else 0), EXPERTS, SHARED, 0.0
        ).to(gl.bfloat16)
        # A word's four columns sit on two lanes: swap through LDS.
        half = _pack2(act)
        hl: gl.constexpr = half.type.layout
        hm = gl.arange(0, 16, gl.SliceLayout(1, hl))[:, None]
        hp = gl.arange(0, C // 2, gl.SliceLayout(0, hl))[None, :]
        wave_lds.store_i32(partials[2], hm * (C // 2) + hp, half, hm < R)
        WL: gl.constexpr = gl.BlockedLayout(
            [1, 1], [16, 4], [1, gl.num_warps()], [1, 0]
        )
        r = gl.arange(0, 16, gl.SliceLayout(1, WL))[:, None]
        c = gl.arange(0, 4, gl.SliceLayout(0, WL))[None, :]
        word = wave_lds.load_i64(partials[2], r * (C // 4) + c, (r < R) & (c < C // 4))
        if SHARED:
            slot = r * 0 + TOP_K
            mine = r < R
        else:
            entry = wave_lds.load_i32(
                take_smem, unit * ffn_route.take_rows(R) + r, r < R
            )
            slot = entry & 0xF
            mine = (entry & 0x80) != 0
        at = (r * PICKS + slot) * (INTER // 4) + index * (C // 4) + c
        words.store(wbuf + HR + at, word, mine & (c < C // 4), "gpu")
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _pairs(got):
    """int64 ``[SPLIT, M, N]`` LDS elements, the splits in a lane, as the FP32
    values ``[M, 2 N]`` summed over the splits."""
    lo = gl.sum(got.to(gl.int32).to(gl.float32, bitcast=True), axis=0)
    hi = gl.sum((got >> 32).to(gl.int32).to(gl.float32, bitcast=True), axis=0)
    return gl.reshape(gl.join(lo, hi), [got.shape[1], 2 * got.shape[2]])


@gluon.jit
def _pack2(v):
    """BF16 ``[M, 2 N]``, 2 adjacent columns a lane, as int32 ``[M, N]``."""
    x = gl.reshape(v.to(gl.int16, bitcast=True), [v.shape[0], v.shape[1] // 2, 2])
    q = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, x.type.layout)))
    return gl.sum((x.to(gl.int32) & 0xFFFF) << (16 * q)[None, None, :], axis=2)


@gluon.jit
def _issue_down(bank, scale_bank, expert_n, expert_s, live_n, live_s, H: gl.constexpr, INTER: gl.constexpr,):  # fmt: skip
    """Issue the W2 loads of a unit a wave: the CTA's output columns.

    ``expert_n [128]`` and ``live_n`` follow the N axis of the MFMA's B
    operand (16 columns a wave), ``expert_s`` and ``live_s`` that of its
    exponents."""
    bl: gl.constexpr = mx.b_layout(1, 8)
    k = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, bl)))[None, :, None]
    n = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, bl)))[None, None, :]
    sl: gl.constexpr = mx.scale_layout(1, 8, 1)
    sn = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(2, sl)))[None, :, None]
    sg = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, sl)))[None, None, :]
    T: gl.constexpr = H // GRID
    first = gl.program_id(0) * T
    block0 = _block0(H)
    KITS: gl.constexpr = INTER // 128
    # W2's exponents pad K to cells of 2 k-iterations.
    CELLS: gl.constexpr = (KITS + 1) // 2
    out = ()
    for half in gl.static_range(2):
        block = block0 + half
        col = block * 16 + n % 16 - first
        on = live_n[None, None, :] & (col >= 0) & (col < T) & (k >= 0)
        at = (
            expert_n[None, None, :] * (H * (INTER // 2))
            + block * (16 * (INTER // 2))
            + (k // 16) * 256
            + (n % 16) * 16
            + k % 16
        )
        word_at = (
            expert_s[None, :, None] * (H * CELLS * 2)
            + (block // 2) * (CELLS * 64)
            + sg * 16
            + sn % 16
        )
        col_s = block * 16 + sn % 16 - first
        on_s = live_s[None, :, None] & (col_s >= 0) & (col_s < T) & (sg >= 0)
        tiles = ()
        for kit in gl.static_range(KITS):
            tiles += (cdna4.buffer_load(bank, at + kit * 1024, mask=on, cache=".cg"),)
        exponents = ()
        for c in gl.static_range(CELLS):
            exponents += (
                cdna4.buffer_load(
                    _word_ptr(scale_bank),
                    word_at + c * 64,
                    mask=on_s,
                    cache=".cg",
                ),
            )
        out += ((tiles, exponents),)
    return out


@gluon.jit
def issue_down_shared(ops, H: gl.constexpr, INTER: gl.constexpr):
    """The shared expert's W2 loads, on wave 7."""
    bl: gl.constexpr = mx.b_layout(1, 8)
    sl: gl.constexpr = mx.scale_layout(1, 8, 1)
    n = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    s = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(2, sl)))
    return _issue_down(
        ops.sw2, ops.sw2_scale, n * 0, s * 0, n // 16 == 7, s // 16 == 7, H, INTER
    )


@gluon.jit
def issue_down(ops, unit_smem, units, first, H: gl.constexpr, INTER: gl.constexpr):
    """The W2 loads of routed unit ``first + p`` on wave ``p``, if there is
    one: ``first`` can lie below 1."""
    bl: gl.constexpr = mx.b_layout(1, 8)
    sl: gl.constexpr = mx.scale_layout(1, 8, 1)
    n = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    s = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(2, sl)))
    un = first + n // 16
    us = first + s // 16
    en = unit_smem.gather(gl.maximum(un, 0), 0) & 0xFF
    es = unit_smem.gather(gl.maximum(us, 0), 0) & 0xFF
    on = (un >= 1) & (un < units)
    on_s = (us >= 1) & (us < units)
    return _issue_down(ops.w2, ops.w2_scale, en, es, on, on_s, H, INTER)


@gluon.constexpr_function
def _spread(rows):
    """K-iterations that a chunk's MFMA A tile holds. Up to 8 rows leave the
    tile's rows 8 to 15 idle: they take the same rows' next k-iteration."""
    return 2 if int(rows) <= 8 else 1


@gluon.constexpr_function
def _h_layout(num_warps):
    """``[MFMA row, words]`` of a chunk's A tile: lane ``l`` holds MFMA row
    ``l % 16`` and the 8 words of K block ``l // 16``, as the MFMA's A operand
    does. Every wave has its own unit's."""
    return gl.BlockedLayout([1, 8], [16, 4], [1, num_warps], [0, 1])


@gluon.jit
def _h_index(take_smem, unit, HR, R: gl.constexpr, INTER: gl.constexpr):
    """``(index of the first word, live)`` of each MFMA row of a unit's A
    tiles, both ``[16]``. ``unit`` can differ between waves. A row that did
    not pick the unit names the words of its shared expert: they always
    arrive."""
    ROWS: gl.constexpr = 16 // _spread(R)
    m = gl.arange(0, 16, gl.SliceLayout(1, _h_layout(gl.num_warps())))
    r = m % ROWS
    row = gl.minimum(r, R - 1)
    entry = take_smem.gather(unit * ffn_route.take_rows(R) + row, 0)
    live = ((entry & 0x80) != 0) & (r < R)
    slot = gl.where(live, entry & 0xF, TOP_K)
    return HR + (row * PICKS + slot) * (INTER // 4) + m // ROWS * 32, live


@gluon.jit
def issue_h(wbuf, HR, take_smem, unit, on, R: gl.constexpr, INTER: gl.constexpr):
    """Read the intermediates of ``unit`` (one a wave), wherever they are:
    raw words of each A tile, 0 where one has not arrived. Nothing waits
    here."""
    first, live = _h_index(take_smem, unit, HR, R, INTER)
    w = gl.arange(0, 32, gl.SliceLayout(0, _h_layout(gl.num_warps())))
    at = first[:, None] + w[None, :]
    on = (live & on)[:, None] & (at >= 0)
    SPREAD: gl.constexpr = _spread(R)
    out = ()
    for tile in gl.static_range(INTER // 128 // SPREAD):
        # A cached read. It cannot hold a word of an earlier launch: the L1 is
        # invalidated at each dispatch, and the zeros that the launch before
        # stored are visible to this one, as every kernel's results are to the
        # next. A word that was not there yet reads as 0, and down_unit reads
        # it again past the caches. Every CTA reads these words, so the caches
        # have to merge the reads: unlike the weights' loads, these must not
        # stream past them (".cg").
        out += (cdna4.buffer_load(wbuf, at + tile * SPREAD * 32, mask=on),)
    return out


@gluon.jit
def zero_sums():
    """A wave's running sums ``weight x result``: FP32 in the MFMA's
    accumulator layout, for each of the CTA's two column blocks. Up to 8 rows,
    MFMA row ``m + 8`` holds a second partial sum of row ``m``."""
    return mx.gemv_zero(1, 8), mx.gemv_zero(1, 8)


@gluon.jit
def down_unit(
    mb,
    sums,
    w,
    raw,
    wbuf,
    HR,
    take_smem,
    unit,
    R: gl.constexpr,
    H: gl.constexpr,
    INTER: gl.constexpr,
):
    """Add ``unit``'s routes to a wave's running sums: ``w`` from
    :func:`_issue_down`, ``raw`` from :func:`issue_h`. Runs on some waves
    only: no barrier in here."""
    KITS: gl.constexpr = INTER // 128
    SPREAD: gl.constexpr = _spread(R)
    ROWS: gl.constexpr = 16 // SPREAD
    NW: gl.constexpr = gl.num_warps()
    first, live = _h_index(take_smem, unit, HR, R, INTER)
    word = gl.arange(0, 32, gl.SliceLayout(0, raw[0].type.layout))
    late = gl.zeros([16, 4, 8], gl.int32, gl.BlockedLayout([1, 1, 8], [16, 4, 1], [1, NW, 1], [0, 1, 2]))  # fmt: skip
    for kit in gl.static_range(KITS // SPREAD):
        zero = ((raw[kit] == 0) & live[:, None]).to(gl.int32)
        late |= gl.convert_layout(gl.reshape(zero, [16, 4, 8]), late.type.layout, assert_trivial=True)  # fmt: skip
    got = ()
    index = ()
    for tile in gl.static_range(KITS // SPREAD):
        got += (raw[tile] ^ -1,)
        index += (first[:, None] + word[None, :] + tile * SPREAD * 32,)
    # Read too early: wait for the words.
    if wave_lds.any_lane(gl.max(late, axis=2)) != 0:
        got = words.poll(
            mb,
            wbuf,
            index,
            words.everyone(),
            "gpu",
        )
    al: gl.constexpr = mx.a_layout(1, 8)
    sal: gl.constexpr = mx.scale_layout(1, 8, 0)
    a = ()
    a_s = ()
    for tile in gl.static_range(KITS // SPREAD):
        packed, exponent = _mxfp4_quantize_tile_impl(words.unpack4(got[tile]))
        # Exponent 0 keeps a dead row's garbage finite: its weight is 0.
        own = gl.convert_layout(
            live, gl.SliceLayout(1, exponent.type.layout), assert_trivial=True
        )
        exponent = gl.where(own[:, None], exponent, 0).to(gl.uint8)
        a += (
            gl.convert_layout(gl.reshape(packed, [1, 16, 64]), al, assert_trivial=True),
        )
        a_s += (
            gl.convert_layout(
                gl.reshape(exponent, [1, 16, 4]), sal, assert_trivial=True
            ),
        )
    ml: gl.constexpr = mx.mfma_layout(1, 8)
    m = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, ml)))
    r = m % ROWS
    entry = take_smem.gather(unit * ffn_route.take_rows(R) + gl.minimum(r, R - 1), 0)
    weight = gl.where(r < R, entry & -65536, 0)
    weight = weight.to(gl.float32, bitcast=True)[None, :, None]
    out = ()
    for half in gl.static_range(2):
        tiles, exponents = w[half]
        acc = mx.gemv_zero(1, 8)
        odd = mx.gemv_zero(1, 8)
        for kit in gl.static_range(KITS):
            shift = 16 * (kit % 2) + 8 * ((_block0(H) + half) % 2)
            b_s = ((exponents[kit // 2] >> shift) & 0xFF).to(gl.uint8)
            # Every row of an A tile meets every weight tile; a row's result
            # counts where both are of one k-iteration.
            if kit % SPREAD == 0:
                acc = cdna4.mfma_scaled(
                    a[kit // SPREAD], a_s[kit // SPREAD], "e2m1", tiles[kit], b_s, "e2m1", acc
                )  # fmt: skip
            else:
                odd = cdna4.mfma_scaled(
                    a[kit // SPREAD], a_s[kit // SPREAD], "e2m1", tiles[kit], b_s, "e2m1", odd
                )  # fmt: skip
        if SPREAD == 2:
            acc = gl.where(m[None, :, None] < ROWS, acc, odd)
        out += (gl.fma(acc, weight, sums[half]),)
    return out


@gluon.jit
def _block0(H: gl.constexpr):
    """The first of the two 16-column W2 blocks that hold the CTA's columns."""
    return gl.program_id(0) * (H // GRID) // 16


@gluon.jit
def fold(sums, L: gl.constexpr, R: gl.constexpr, H: gl.constexpr):
    """The CTA's columns of this rank's MoE partial: the waves' sums, summed.
    int64 ``[RP, WINDOW / 4]`` words of four BF16 values, in layout ``L``; the
    words past the CTA's columns are undefined."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = ffn_input.padded_rows(R)
    T: gl.constexpr = H // GRID
    SPREAD: gl.constexpr = _spread(R)
    ROWS: gl.constexpr = 16 // SPREAD
    # Padded: the rows that a wave stores together would share LDS banks.
    ROW: gl.constexpr = 16 * NW
    PAD: gl.constexpr = 4
    parts = gl.allocate_shared_memory(
        gl.float32,
        [2, 16, ROW],
        gl.PaddedSharedLayout.with_identity_for([[ROW, PAD]], [2, 16, ROW], [2, 1, 0]),
    )
    out = gl.allocate_shared_memory(
        gl.int64, [RP, WINDOW // 4], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    gl.barrier()  # the sums can take LDS that a wave still reads
    for half in gl.static_range(2):
        parts.slice(half, 1, dim=0).store(sums[half])
    gl.barrier()  # wave_lds reads them
    # Every wave needs the result, but few add it up: four rows a wave, two
    # columns a lane. The other waves would load the same sums again.
    COPIES: gl.constexpr = 4 * NW // RP
    if wave_lds.wave_index() % COPIES == 0:
        SL: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [RP // 4, COPIES], [1, 0])
        r = gl.arange(0, RP, gl.SliceLayout(1, SL))[:, None]
        pair = gl.arange(0, WINDOW // 2, gl.SliceLayout(0, SL))[None, :]
        live = (pair < T // 2) & (r >= 0)
        column = 2 * pair + gl.program_id(0) * T - _block0(H) * 16
        first = (column // 16 * 16 + r) * ((ROW + PAD) // 2) + column % 16 // 2
        lo = gl.zeros([RP, WINDOW // 2], gl.float32, SL)
        hi = gl.zeros([RP, WINDOW // 2], gl.float32, SL)
        for p in gl.static_range(NW):
            for k in gl.static_range(SPREAD):
                at = first + k * ROWS * ((ROW + PAD) // 2) + p * 8
                got = wave_lds.load_i64(parts, at, live)
                lo += got.to(gl.int32).to(gl.float32, bitcast=True)
                hi += (got >> 32).to(gl.int32).to(gl.float32, bitcast=True)
        lo = lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32)
        hi = hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32)
        both = (lo & 0xFFFF) | (hi << 16)
        wave_lds.store_i32(out, r * (WINDOW // 2) + pair, both, live)
    gl.barrier()  # wave_lds stored them
    return out.load(L)


__all__ = [
    "CHUNK",
    "COLUMNS",
    "ExpertOps",
    "ISSUE_DOWN",
    "ISSUE_H",
    "ISSUE_UP",
    "RUN_DOWN",
    "RUN_UP",
    "SPLIT",
    "allocate_up",
    "chunk_choices",
    "chunk_rounds",
    "down_unit",
    "fold",
    "issue_down",
    "issue_down_shared",
    "issue_h",
    "issue_up",
    "issued",
    "regions",
    "schedule",
    "unit_tasks",
    "up_task",
    "zero_sums",
]
