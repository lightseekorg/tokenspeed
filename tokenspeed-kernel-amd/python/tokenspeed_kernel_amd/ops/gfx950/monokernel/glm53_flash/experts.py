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

"""The MXFP4 experts of a GLM-5.3-Flash FFN launch: bit for bit TokenSpeed's
gfx950 A4W4 MoE with the fused MXFP4 shared expert
(``gluon_mxfp4_a4w4_moe_apply_gfx950``'s decode stages and combine).

Every rank holds its ``inter`` of each expert's intermediate columns (MoE TP,
EP 1). The stages read the regular path's N16 banks (and the shared expert's
dense MFMA-tile weights) in place, through the regular decode stages' own
tile helpers, so every route row equals the regular path's.

A row has ``PICKS`` picks: its 8 routes, then the shared expert (expert
``288``, which every row takes once more, as the regular launch runs it). The
launch groups the picks into units of up to 16 picks of one expert
(:func:`pick_table`, once a CTA), so each expert's weights stream once a
launch. The up and down tasks are tickets of a counter
(:func:`expert_tasks`):

* up, units x ``inter / 128`` tasks: 128 intermediate columns (16 a wave) of
  a unit's picks: the decode stage 1 chain (``_stage1_step`` over the 256-K
  steps of W13), ``_silu_and_mul`` (clamped SwiGLU; the shared expert rounds
  as the dense path) and the MXFP4 requantization, to the intermediate
  workspace (a row a pick), written through, under a flag a pick.
* down, units x ``H / 1024`` tasks: four tiles of 256 output columns of a
  unit's picks: the decode stage 2 chain over the intermediate, BF16 route
  rows to the route workspace, written through, under a flag a pick.
* cmb, rows x ``H / 256`` tasks: the combine of a row's 256 columns: the 8
  routes' rows times their weights summed with one FMA each in slot order,
  rounded to BF16, plus the shared expert's row, rounded again; this rank's
  MoE partial to the joins (``seam.py``'s exchange).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import (
    _join_halves,
    _mfma_layouts,
    _silu_and_mul,
    _stage1_load_b,
    _stage1_step,
    _stage1_weights,
    _stage2_b_offsets,
    _stage2_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_impl,
    scaled_downcast_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import (
    dims,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

EXPERTS = gl.constexpr(dims.EXPERTS)
TOP_K = gl.constexpr(dims.TOP_K)
PICKS = gl.constexpr(dims.PICKS)
LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)
UNIT = gl.constexpr(16)  # picks of a unit: the MFMA rows of an up/down task
UP_N = gl.constexpr(128)  # intermediate columns of an up task (16 a wave)
DOWN_N = seam.MOE_N  # output columns of a down MFMA tile and of a cmb task
# A down task: DOWN_SUB tiles of DOWN_N columns over one staging of its picks'
# intermediates.
DOWN_SUB = gl.constexpr(4)
# Prefetched 256-K steps of an up task's W13 (each 17 VGPRs a lane).
UP_DEPTH = gl.constexpr(8)


def up_blocks(inter: int) -> int:
    return inter // int(UP_N)


def down_blocks(hidden: int) -> int:
    """Down tasks a unit (and flags a pick)."""
    return hidden // (int(DOWN_N) * int(DOWN_SUB))


def cmb_blocks(hidden: int) -> int:
    return hidden // int(DOWN_N)


def regions(hidden: int, inter: int) -> tuple[tuple[str, int], ...]:
    return (
        ("hflag", dims.PICKS * up_blocks(inter)),  # [pick slot][up block] a row
        ("dflag", dims.PICKS * down_blocks(hidden)),  # [pick slot][down block]
    )


def stages(
    bases: dict[str, int], rows: int, hidden: int, inter: int
) -> tuple[Stage, ...]:
    up, down, cmb = placement(bases, ("up", "down", "cmb"))
    picks = rows * dims.PICKS
    return (
        Stage(
            "up",
            picks * up_blocks(inter),
            up,
            reads=("rt", "xflag"),
            writes=("hflag",),
        ),
        Stage(
            "down",
            picks * down_blocks(hidden),
            down,
            reads=("rt", "hflag"),
            writes=("dflag",),
        ),
        Stage(
            "cmb",
            rows * cmb_blocks(hidden),
            cmb,
            reads=("rt", "dflag"),
            writes=("mpart",) if rows <= int(seam.PAIR_ROWS) else ("mpz",),
        ),
    )


@aggregate
class ExpertOps:
    w13: gl.tensor  # uint8 N16 bank [288, 2 inter, H / 2]
    w13_scale: gl.tensor  # uint8 N16 scale bank
    w2: gl.tensor  # uint8 N16 bank [288, H, inter / 2]
    w2_scale: gl.tensor  # uint8 N16 scale bank
    sw13: gl.tensor  # uint8 [2 inter, H / 2] the shared expert's MFMA-tile weight
    sw13_scale: gl.tensor  # uint8 its single-expert N16 scale bank
    sw2: gl.tensor  # uint8 [H, inter / 2]
    sw2_scale: gl.tensor
    iq: gl.tensor  # uint8 [R * PICKS, inter / 2] intermediates (workspace)
    is_: gl.tensor  # uint8 [R * PICKS, inter / 32] their scales (workspace)
    out: gl.tensor  # BF16 [R * PICKS, H] route rows (workspace)
    # int32 [1] the up and down tasks' ticket counter: 0 between launches
    # (the CTA drawing the last ticket of a launch resets it)
    queue: gl.tensor


@gluon.jit
def expert_tasks(mb, eops, xq, xs, H: gl.constexpr, INTER: gl.constexpr, table):
    """Every up task, then every down task, as tickets in that order: a CTA
    starts with ticket ``program_id`` and draws the next from a counter when
    it finishes a task, so the CTAs stay busy to the end whatever the unit
    count (static rounds left most CTAs idle behind the last round's few).
    A down task waits only on up tasks of earlier tickets, which CTAs that
    never wait on it run."""
    NBU: gl.constexpr = INTER // UP_N
    NBD: gl.constexpr = H // (DOWN_N * DOWN_SUB)
    G = gl.num_programs(0)
    ups = table[2] * NBU
    total = ups + table[2] * NBD
    # A CTA's first ticket is its index (no draw to wait for); the counter
    # hands out the tickets past the grid.
    t = gl.program_id(0)
    while t < total:
        if t < ups:
            up_stage(mb, t, eops, xq, xs, H, INTER, table, "up")
        else:
            down_stage(mb, t - ups, eops, H, INTER, table, "down")
        t = G + gl.atomic_add(eops.queue, 1, sem="relaxed", scope="gpu")
    # Draws: the tickets past the grid, and one past the tasks a CTA that
    # had a task. The last draw resets the counter for the next launch.
    draws = gl.maximum(total - G, 0) + gl.minimum(total, G)
    if t == G + draws - 1:
        gl.store(eops.queue, 0)


PICK_BLOCK = gl.constexpr(64)  # picks of a pick table block


@gluon.jit
def pick_table(mb):
    """Build the launch's units of picks once a CTA.

    The shared expert's units come first: unit ``u < S = ceil(R / UNIT)``
    holds rows ``UNIT u ..``. A routed pick ``q`` is ``(row q // TOP_K, slot
    q % TOP_K)``; the routed units follow in leading-pick order (an expert
    with more than ``UNIT`` picks has a unit for each ``UNIT`` of them in
    pick order). Routed pick ``q``'s code is ``UNIT u + j``: place ``j`` of
    unit ``u``.

    Returns:
        ``(code_smem, ids_smem, units)``: the routed picks' codes and
        experts (-1 past the picks) and the unit count.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = UNIT
    P: gl.constexpr = R * TOP_K
    B: gl.constexpr = PICK_BLOCK
    NB: gl.constexpr = (P + B - 1) // B
    PP: gl.constexpr = max(B, triton.next_power_of_2(P))
    S: gl.constexpr = (R + M - 1) // M
    NW: gl.constexpr = gl.num_warps()
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    l1: gl.constexpr = gl.BlockedLayout([max(1, PP // (64 * NW))], [64], [NW], [0])
    q = gl.arange(0, PP, l1)
    # The routes' tagged pairs (topk's). Wave 0 spins on a pair a row first:
    # the CTAs without router tasks reach this poll at the launch's start,
    # and every wave of 256 CTAs polling floods the L2.
    lanes1 = gl.arange(0, 64 * NW, lanes)
    mb.pre_poll("rt", mb.row_offset(gl.minimum(lanes1, R - 1)) + 2 * TOP_K - 1)
    ids = mb.poll("rt", mb.row_offset(gl.minimum(q // TOP_K, R - 1)) + q % TOP_K)
    ids = gl.where(q < P, ids, -1 - q)
    ids_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    ids_smem.store(ids)
    gl.barrier()
    # [B, B] tiles of (pick, earlier pick): a pick's rank among its expert's
    # picks. Picks of one row differ, so only blocks up to the pick's count.
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.SliceLayout(1, l2)
    ql: gl.constexpr = gl.SliceLayout(0, l2)
    rank_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    for pb in gl.static_range(NB):
        pp = pb * B + gl.arange(0, B, pl)
        ep = ids_smem.slice(pb * B, B).load(pl)
        rank = gl.zeros([B], gl.int32, pl)
        for qb in gl.static_range(pb + 1):
            qq = qb * B + gl.arange(0, B, ql)
            eq = ids_smem.slice(qb * B, B).load(ql)
            same = (ep[:, None] == eq[None, :]) & (qq[None, :] < pp[:, None])
            rank += gl.sum(same.to(gl.int32), axis=1)
        rank_smem.slice(pb * B, B).store(rank)
    gl.barrier()
    # A unit's lead has rank M i; units number the leads in pick order.
    rank1 = rank_smem.load(l1)
    lead = ((rank1 % M == 0) & (q < P)).to(gl.int32)
    first_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    first_smem.store(gl.where(lead > 0, gl.cumsum(lead, axis=0) - lead, -1))
    gl.barrier()
    # A pick's unit: its lead's (an earlier or the same pick of its expert).
    code_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    for pb in gl.static_range(NB):
        pp = pb * B + gl.arange(0, B, pl)
        ep = ids_smem.slice(pb * B, B).load(pl)
        rank = rank_smem.slice(pb * B, B).load(pl)
        unit = gl.zeros([B], gl.int32, pl)
        for qb in gl.static_range(pb + 1):
            eq = ids_smem.slice(qb * B, B).load(ql)
            rq = rank_smem.slice(qb * B, B).load(ql)
            fq = first_smem.slice(qb * B, B).load(ql)
            mine = (
                (ep[:, None] == eq[None, :])
                & (fq[None, :] >= 0)
                & (rq[None, :] == (rank - rank % M)[:, None])
            )
            unit += gl.sum(gl.where(mine, fq[None, :], 0), axis=1)
        code = gl.where(pp < P, (S + unit) * M + rank % M, -1)
        code_smem.slice(pb * B, B).store(code)
    if NB * B < PP:
        code_smem.slice(NB * B, PP - NB * B).store(
            gl.full([PP - NB * B], -1, gl.int32, l1)
        )
    gl.barrier()
    return code_smem, ids_smem, S + gl.sum(lead, axis=0)


@gluon.jit
def _unit_picks(mb, table, u):
    """Unit ``u`` of :func:`pick_table`: ``(active, expert, rows, slots,
    live)``, the last three ``[UNIT]``."""
    code_smem, ids_smem, units = table
    R: gl.constexpr = schedule.rows(mb.plan)
    PP: gl.constexpr = code_smem.shape[0]
    S: gl.constexpr = (R + UNIT - 1) // UNIT
    NW: gl.constexpr = gl.num_warps()
    # [UNIT, PP]: the picks along a wave's lanes, so the sums stay in it.
    lm: gl.constexpr = gl.BlockedLayout(
        [UNIT // NW, PP // 64], [1, 64], [NW, 1], [1, 0]
    )
    cl: gl.constexpr = gl.SliceLayout(0, lm)
    code = code_smem.load(cl)
    j = gl.arange(0, UNIT, gl.SliceLayout(1, lm))
    pm = gl.arange(0, PP, cl)
    sel = code[None, :] == u * UNIT + j[:, None]
    rows = gl.sum(gl.where(sel, pm[None, :] // TOP_K, 0), axis=1)
    slots = gl.sum(gl.where(sel, pm[None, :] % TOP_K, 0), axis=1)
    live = gl.sum(sel.to(gl.int32), axis=1) > 0
    expert = gl.max(gl.where(code == u * UNIT, ids_smem.load(cl), 0), axis=0)
    # The shared expert's units: its picks are the rows in order.
    shared = u < S
    k = u * UNIT + j
    rows = gl.where(shared, gl.minimum(k, R - 1), rows)
    slots = gl.where(shared, TOP_K, slots)
    live = gl.where(shared, k < R, live)
    expert = gl.where(shared, EXPERTS, expert)
    return u < units, wave_uniform_i32(expert), rows, slots, live


@gluon.jit
def _raise_pick_flags(
    mb, region: gl.constexpr, rows, slots, live, NB: gl.constexpr, nb
):
    """A flag a live pick of a unit: ``region`` at the pick's row, ``slot *
    NB + nb``."""
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    flag = gl.convert_layout(mb.row_offset(rows) + slots * NB + nb, fl)
    flive = gl.convert_layout(live, fl)
    jj = gl.arange(0, UNIT, fl)
    indices = ()
    masks = ()
    for i in gl.static_range(UNIT):
        indices += (gl.sum(gl.where(jj == i, flag, 0), axis=0),)
        masks += (gl.sum(gl.where((jj == i) & flive, 1, 0), axis=0) > 0,)
    mb.raise_flags(region, indices, masks)


@gluon.jit
def up_stage(
    mb,
    task,
    ops,
    xq,
    xs,
    H: gl.constexpr,
    INTER: gl.constexpr,
    table,
    STAGE: gl.constexpr,
):
    """Task ``task`` of up: unit ``task // NB``'s block ``task % NB`` of
    ``UP_N`` intermediate columns; no work past the last unit."""
    mb.stamp(STAGE, trace.START)
    NB: gl.constexpr = INTER // UP_N
    u = task // NB
    nb = task % NB
    active, expert, rows, slots, live = _unit_picks(mb, table, u)
    if active:
        NW: gl.constexpr = gl.num_warps()
        gl.static_assert(UP_N == 16 * NW, "an up task's waves take 16 columns each")
        layouts: gl.constexpr = _mfma_layouts(1, NW, 16, UP_N)
        mfma: gl.constexpr = layouts[0]
        dot_a: gl.constexpr = layouts[1]
        dot_b: gl.constexpr = layouts[2]
        a_scale_l: gl.constexpr = layouts[3]
        b_scale_l: gl.constexpr = layouts[4]
        w_expert, ws_expert, b_off, bs_off, up_off = _stage1_weights(
            ops.w13,
            ops.w13_scale,
            ops.sw13,
            ops.sw13_scale,
            expert,
            nb * UP_N,
            EXPERTS,
            H,
            INTER,
            UP_N,
            dot_b,
            b_scale_l,
            True,
        )
        # The unit's rows' MoE inputs (the entry's flags; a dead pick polls
        # the unit's first row's).
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        frow = gl.convert_layout(rows, fl)
        flive = gl.convert_layout(live, fl)
        fj = gl.arange(0, UNIT, fl)
        frow = gl.where(flive, frow, gl.sum(gl.where(fj == 0, frow, 0), axis=0))
        mb.poll_flags("xflag", frow)
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        NUM_K: gl.constexpr = H // 256
        # The unit's rows of the MoE input (``_decode_stage1_load_a`` past the
        # caches: xq wrote them in this launch); dead picks load nothing.
        a_l: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, NW], [1, 0])
        tok_a = gl.convert_layout(rows, gl.SliceLayout(1, a_l))
        live_a = gl.convert_layout(live, gl.SliceLayout(1, a_l))
        a_off = (tok_a * (H // 2))[:, None] + gl.arange(0, 256, gl.SliceLayout(0, a_l))[
            None, :
        ]
        a = ()
        for j in gl.static_range(NUM_K // 2):
            a += (
                gl.amd.cdna4.buffer_load(
                    xq, a_off + j * 256, mask=live_a[:, None], other=0, cache=".cv"
                ),
            )
        H_SC: gl.constexpr = H // 32
        tok_s = gl.convert_layout(gl.where(live, rows, 0), gl.SliceLayout(1, a_scale_l))
        xs_words = xs.to(gl.pointer_type(gl.uint32))
        as_off = (tok_s * (H_SC // 4))[:, None] + gl.arange(
            0, 4, gl.SliceLayout(0, a_scale_l)
        )[None, :] * (H_SC // 16)
        words = ()
        for j in gl.static_range(NUM_K // 2):
            words += (gl.amd.cdna4.buffer_load(xs_words, as_off + j, cache=".cv"),)
        # The activations issue first: vmcnt retires in issue order, so
        # staging them waits for none of the weights.
        DEPTH: gl.constexpr = UP_DEPTH
        # The MoE inputs' poll comes before the weights issue: the poll waits
        # for every load in flight (vmcnt), so weights issued before it would
        # stream in two halves. The entries raised the flags long before.
        w = ()
        for kt in gl.static_range(DEPTH):
            w += (
                _stage1_load_b(kt, w_expert, ws_expert, b_off, bs_off, up_off, ".cg"),
            )
        a_smem = gl.allocate_shared_memory(
            gl.uint8,
            [triton.next_power_of_2(NUM_K // 2), 16, 256],
            gl.SwizzledSharedLayout(16, 1, 8, [1, 0]),
        )
        for j in gl.static_range(NUM_K // 2):
            a_smem.index(j).store(a[j])
        gl.barrier()
        gate = gl.zeros((16, UP_N), gl.float32, mfma)
        up = gl.zeros((16, UP_N), gl.float32, mfma)
        for kt in gl.static_range(NUM_K):
            if kt + DEPTH < NUM_K:
                w += (
                    _stage1_load_b(
                        kt + DEPTH, w_expert, ws_expert, b_off, bs_off, up_off, ".cg"
                    ),
                )
            stage = a_smem.index(kt // 2)
            a0 = stage.slice(kt % 2 * 128, 64, 1).load(dot_a)
            a1 = stage.slice(kt % 2 * 128 + 64, 64, 1).load(dot_a)
            gate, up = _stage1_step(gate, up, a0, a1, words[kt // 2], w[kt], kt)
        mb.stamp(STAGE, trace.COMPUTED)
        act = _silu_and_mul(gate, up, expert, EXPERTS, True, LIMIT)
        act = gl.convert_layout(act, scaled_downcast_layout(16, UP_N, NW))
        packed, scale = _mxfp4_quantize_tile_impl(act)
        q_l: gl.constexpr = packed.type.layout
        qr = gl.convert_layout(rows * PICKS + slots, gl.SliceLayout(1, q_l))
        qlv = gl.convert_layout(live, gl.SliceLayout(1, q_l))
        qc = nb * (UP_N // 2) + gl.arange(0, UP_N // 2, gl.SliceLayout(0, q_l))
        gl.amd.cdna4.buffer_store(
            packed,
            ops.iq,
            (qr * (INTER // 2))[:, None] + qc[None, :],
            mask=qlv[:, None],
            cache=".wt",
        )
        s_l: gl.constexpr = scale.type.layout
        sr = gl.convert_layout(rows * PICKS + slots, gl.SliceLayout(1, s_l))
        slv = gl.convert_layout(live, gl.SliceLayout(1, s_l))
        sc = nb * (UP_N // 32) + gl.arange(0, UP_N // 32, gl.SliceLayout(0, s_l))
        gl.amd.cdna4.buffer_store(
            scale,
            ops.is_,
            (sr * (INTER // 32))[:, None] + sc[None, :],
            mask=slv[:, None],
            cache=".wt",
        )
        _raise_pick_flags(mb, "hflag", rows, slots, live, NB, nb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def down_stage(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """Task ``task`` of down: unit ``task // NB``'s block ``task % NB`` of
    ``DOWN_SUB`` tiles of ``DOWN_N`` output columns over one staging of the
    unit's intermediates; no work past the last unit."""
    mb.stamp(STAGE, trace.START)
    NB: gl.constexpr = H // (DOWN_N * DOWN_SUB)
    NBU: gl.constexpr = INTER // UP_N
    u = task // NB
    nb = task % NB
    active, expert, rows, slots, live = _unit_picks(mb, table, u)
    if active:
        NW: gl.constexpr = gl.num_warps()
        BN_HALF: gl.constexpr = DOWN_N // 2
        gl.static_assert(
            BN_HALF == 16 * NW, "a down task's waves take 16 columns a half"
        )
        layouts: gl.constexpr = _mfma_layouts(1, NW, 16, BN_HALF)
        mfma: gl.constexpr = layouts[0]
        dot_a: gl.constexpr = layouts[1]
        dot_b: gl.constexpr = layouts[2]
        a_scale_l: gl.constexpr = layouts[3]
        b_scale_l: gl.constexpr = layouts[4]
        I_PK: gl.constexpr = INTER // 2
        I_SC: gl.constexpr = INTER // 32
        KT: gl.constexpr = (INTER + 127) // 128
        w_expert, ws_words = _stage2_weights(
            ops.w2,
            ops.w2_scale,
            ops.sw2,
            ops.sw2_scale,
            expert,
            EXPERTS,
            H,
            INTER,
            True,
        )
        # The first two tiles' W2 fragments over the whole K issue first (the
        # expert's W2 is read once), the next tile's while a tile computes.
        w = ()
        for c in gl.static_range(2):
            w += (
                _down_weights(
                    w_expert, ws_words, nb * DOWN_SUB + c, INTER, dot_b, b_scale_l
                ),
            )
        # The unit's picks' up flags (a dead pick polls its unit's first's).
        fl2: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [NW, 1], [1, 0])
        frow = gl.convert_layout(rows, gl.SliceLayout(1, fl2))
        fslot = gl.convert_layout(slots, gl.SliceLayout(1, fl2))
        flive = gl.convert_layout(live, gl.SliceLayout(1, fl2))
        jj = gl.arange(0, UNIT, gl.SliceLayout(1, fl2))
        frow = gl.where(flive, frow, gl.sum(gl.where(jj == 0, frow, 0), axis=0))
        fslot = gl.where(flive, fslot, gl.sum(gl.where(jj == 0, fslot, 0), axis=0))
        fj = gl.arange(0, triton.next_power_of_2(NBU), gl.SliceLayout(0, fl2))
        # Wave 0 holds every flag and spins alone (down tasks wait through up).
        lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        mb.poll_waves(
            "hflag",
            (mb.row_offset(frow) + fslot * NBU)[:, None]
            + gl.minimum(fj, NBU - 1)[None, :],
            seam.spin_waves(gl.arange(0, 64 * NW, lanes), 1),
        )
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        ra = gl.convert_layout(rows * PICKS + slots, gl.SliceLayout(1, dot_a))
        la = gl.convert_layout(live, gl.SliceLayout(1, dot_a))
        ak = gl.arange(0, 64, gl.SliceLayout(0, dot_a))
        a_off = (ra * I_PK)[:, None] + ak[None, :]
        rsc = gl.convert_layout(rows * PICKS + slots, gl.SliceLayout(1, a_scale_l))
        lsc = gl.convert_layout(live, gl.SliceLayout(1, a_scale_l))
        ask = gl.arange(0, 4, gl.SliceLayout(0, a_scale_l))
        as_off = (rsc * I_SC)[:, None] + ask[None, :]
        a_bufs = ()
        for kt in gl.static_range(KT):
            a = gl.amd.cdna4.buffer_load(
                ops.iq,
                a_off + kt * 64,
                mask=la[:, None] & (ak + kt * 64 < I_PK)[None, :],
                other=0,
                cache=".cv",
            )
            a_s = gl.amd.cdna4.buffer_load(
                ops.is_,
                as_off + kt * 4,
                mask=lsc[:, None] & (ask + kt * 4 < I_SC)[None, :],
                other=127,
                cache=".cv",
            )
            a_bufs += ((a, a_s),)
        cm = gl.convert_layout(rows * PICKS + slots, gl.SliceLayout(1, mfma))
        clv = gl.convert_layout(live, gl.SliceLayout(1, mfma))
        for c in gl.static_range(DOWN_SUB):
            if c + 2 < DOWN_SUB:
                w += (
                    _down_weights(
                        w_expert,
                        ws_words,
                        nb * DOWN_SUB + c + 2,
                        INTER,
                        dot_b,
                        b_scale_l,
                    ),
                )
            acc0 = gl.zeros((16, BN_HALF), gl.float32, mfma)
            acc1 = gl.zeros((16, BN_HALF), gl.float32, mfma)
            for kt in gl.static_range(KT):
                a, a_s = a_bufs[kt]
                b0, b1, words = w[c][kt]
                acc0 = gl.amd.cdna4.mfma_scaled(
                    a,
                    a_s,
                    "e2m1",
                    b0,
                    (words >> (kt % 2 * 16)).to(gl.uint8),
                    "e2m1",
                    acc0,
                )
                acc1 = gl.amd.cdna4.mfma_scaled(
                    a,
                    a_s,
                    "e2m1",
                    b1,
                    (words >> (kt % 2 * 16 + 8)).to(gl.uint8),
                    "e2m1",
                    acc1,
                )
            acc = _join_halves(acc0, acc1, 16, DOWN_N)
            out = gl.convert_layout(acc.to(gl.bfloat16), mfma)
            cn = (nb * DOWN_SUB + c) * DOWN_N + gl.arange(
                0, DOWN_N, gl.SliceLayout(0, mfma)
            )
            gl.amd.cdna4.buffer_store(
                out,
                ops.out,
                (cm * H)[:, None] + cn[None, :],
                mask=clv[:, None],
                cache=".wt",
            )
        _raise_pick_flags(mb, "dflag", rows, slots, live, NB, nb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _down_weights(w_expert, ws_words, tile, INTER: gl.constexpr, dot_b, b_scale_l):
    """W2 fragments and scale words of output tile ``tile`` (``DOWN_N``
    columns) over the whole K (``gluon_mxfp4_a4w4_moe_apply_decode_stage2``'s
    loads)."""
    BN_HALF: gl.constexpr = DOWN_N // 2
    I_PK: gl.constexpr = INTER // 2
    KT: gl.constexpr = (INTER + 127) // 128
    bk, b_off, bs_off = _stage2_b_offsets(
        tile * DOWN_N, INTER, BN_HALF, dot_b, b_scale_l
    )
    w = ()
    for kt in gl.static_range(KT):
        b_mask = (bk + kt * 64 < I_PK)[:, None]
        b0 = gl.amd.cdna4.buffer_load(
            w_expert, b_off + kt * 1024, mask=b_mask, other=0, cache=".cg"
        )
        b1 = gl.amd.cdna4.buffer_load(
            w_expert,
            b_off + (16 * I_PK + kt * 1024),
            mask=b_mask,
            other=0,
            cache=".cg",
        )
        if kt % 2 == 0:
            words = gl.amd.cdna4.buffer_load(ws_words, bs_off + kt // 2 * 64)
        w += ((b0, b1, words),)
    return w


@gluon.jit
def cmb_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of cmb: row ``task // NB``'s block ``task % NB`` of
    ``DOWN_N`` columns (the A4W4 combine's arithmetic): this rank's MoE
    partial: up to ``PAIR_ROWS`` rows as tagged pairs into every rank's
    ``mpart``, past them as zero-sentinel words into every rank's ``mpz``."""
    mb.stamp(STAGE, trace.START)
    NB: gl.constexpr = H // DOWN_N
    R: gl.constexpr = schedule.rows(mb.plan)
    W: gl.constexpr = schedule.world(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    r = task // NB
    nb = task % NB
    mbr = mb.row(r)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    k = gl.arange(0, 16, lanes)
    # The row's routes' weights and its picks' down flags in one round trip,
    # after wave 0 spun on the flags alone.
    dflags = gl.minimum(k, PICKS - 1) * (H // (DOWN_N * DOWN_SUB)) + nb // DOWN_SUB
    mbr.pre_poll(
        "dflag",
        gl.minimum(gl.arange(0, 64 * NW, lanes) % 16, PICKS - 1)
        * (H // (DOWN_N * DOWN_SUB))
        + nb // DOWN_SUB,
    )
    wts, _ = mbr.poll_many(("rt", "dflag"), (TOP_K + gl.minimum(k, TOP_K - 1), dflags))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wts = wts.to(gl.float32, bitcast=True)
    cl: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [1, NW], [1, 0])
    cols = nb * DOWN_N + gl.arange(0, DOWN_N, gl.SliceLayout(0, cl))[None, :]
    acc = gl.zeros([1, DOWN_N], gl.float32, cl)
    for slot in gl.static_range(TOP_K):
        weight = gl.sum(gl.where(k == slot, wts, 0.0), axis=0)
        vals = gl.amd.cdna4.buffer_load(
            ops.out, (r * PICKS + slot) * H + cols, cache=".cv"
        )
        acc = gl.fma(vals.to(gl.float32), weight, acc)
    result = acc.to(gl.bfloat16)
    shared = gl.amd.cdna4.buffer_load(
        ops.out, (r * PICKS + TOP_K) * H + cols, cache=".cv"
    )
    result = (result.to(gl.float32) + shared.to(gl.float32)).to(gl.bfloat16)
    pairs: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 64, 1], [1, NW, 1], [2, 1, 0])
    v = gl.convert_layout(gl.reshape(result, [1, DOWN_N // 2, 2]), pairs)
    lo, hi = gl.split(v)
    word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    wj = gl.arange(0, DOWN_N // 2, gl.SliceLayout(0, word.type.layout))[None, :]
    if R <= seam.PAIR_ROWS:
        at = mb.row_offset(r) + RANK * (H // 2) + nb * (DOWN_N // 2) + wj
        for p in gl.static_range(W):
            mb.put_peer("mpart", p, at, word)
    else:
        # Every rank's one copy of mpz may take this launch's words: the
        # task waited (through the seam's apart, its routes and down flags)
        # for every rank's part of this launch, which starts after that
        # rank's join zeroed the last launch's (README "Zero-sentinel words",
        # rule 4).
        at = seam.mpz_word(RANK, r, nb * (DOWN_N // 2) + wj, H)
        for p in gl.static_range(W):
            mb.store_zs_peer("mpz", p, at, word)
    mb.stamp(STAGE, trace.END)
