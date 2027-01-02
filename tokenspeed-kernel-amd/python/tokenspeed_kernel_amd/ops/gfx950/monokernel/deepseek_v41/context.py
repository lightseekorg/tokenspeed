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

"""The DSpark draft's context KV write in one launch.

Per row of the target's captured taps ``x`` ([rows, taps x hidden] BF16), as
``DeepseekV41DSpark.write_context_kv`` computes it::

    m = main_norm(main_proj(x))            # MXFP8 GEMM, BF16 out; RMSNorm
    kv = context_wkv(m)                    # MXFP8 GEMM, BF16 out
    stage s's SWA record of kv[:, 512 s ..] at the row's slot of window s

Stages, every CTA of the grid running its tasks of each in order:

1. ``tq``: a (row, K slice): the slice of the row's taps as group-32 E4M3
   codes and UE8M0 exponents (the GEMM's input quantization).
2. ``mp``: a (32 columns, K slice) of main_proj: every row's FP32 partial;
   past one rank, of the rank's columns (main_proj split by output columns).
3. ``mr``: 32 columns: the slices' partials summed in order, rounded to
   BF16, and each row's sum of squares of them; past one rank put to every
   rank under a flag a column block.
4. ``mq``: a (row, 1024 columns): main_norm of them, as group-32 E4M3.
5. ``wk``: a (32 columns, 1024-value K slice) of context_wkv: every row's
   FP32 partial.
6. ``kr``: a (row, stage): the slices summed and rounded to BF16, then the
   stage's kv_norm, RoPE and E4M3 record into its window (``kv_stage``).

A device counter makes the tags, and the last CTA to finish advances it;
past one rank the mailbox is on the symmetric heap, its peer copy the tag's
parity.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    front,
    moe_input,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

cdna4 = gl.amd.cdna4

GRID = 256
NUM_WARPS = 8
MAX_ROWS = 48
# Columns of an mp / wk task; K slices of main_proj (mp, tq) and context_wkv
# (wk; a slice is an mq task's columns).
COLUMNS = gl.constexpr(32)
WK_K = gl.constexpr(1024)
STAGES = gl.constexpr(3)


def mp_splits(world: int) -> int:
    """K slices of main_proj: 8 (whole rounds of mp) on one rank, else one
    round of 240 tasks over the rank's columns."""
    return 8 if world == 1 else 3 * world // 2


@functools.cache
def context_plan(rows: int, hidden: int, taps: int, world: int = 1) -> Plan:
    """The launch's plan for ``rows`` rows."""
    k1 = taps * hidden
    blocks = hidden // COLUMNS.value
    local = blocks // world
    kv_cols = STAGES.value * front.KV_DIM.value
    wk_tasks = kv_cols // COLUMNS.value * (hidden // WK_K.value)
    splits = mp_splits(world)
    regions = (
        ("tx", (k1 + k1 // 32) // 8),  # bytes: codes, then exponents
        ("tf", splits),  # a flag a K slice
        ("mpp", splits * hidden // world // 2),  # words: [slice][column] FP32
        ("mx", hidden // 2),  # words: FP32 of BF16 values
        ("mss", blocks // 2),  # words: a sum of squares a column block
        ("mx8", (hidden + hidden // 32) // 8),  # bytes: codes, then exponents
        ("mqf", hidden // WK_K.value),  # a flag a 1024 columns
        ("wkp", (hidden // WK_K.value) * kv_cols // 2),  # words: [slice][column]
        # Row 0's copies: a flag a task.
        ("mpf", blocks * splits),
        ("mrf", blocks),
        ("wkf", wk_tasks),
    )
    stages = (
        Stage("tq", rows * splits, 0, writes=("tx", "tf")),
        Stage("mp", local * splits, 0, reads=("tx", "tf"), writes=("mpp", "mpf")),
        Stage("mr", local, 64, reads=("mpp", "mpf"), writes=("mx", "mss", "mrf")),
        Stage(
            "mq",
            rows * (hidden // WK_K.value),
            0,
            reads=("mx", "mss", "mrf"),
            writes=("mx8", "mqf"),
        ),
        Stage("wk", wk_tasks, 0, reads=("mx8", "mqf"), writes=("wkp", "wkf")),
        Stage("kr", rows * STAGES.value, 0, reads=("wkp", "wkf")),
    )
    peers = ("mx", "mss", "mrf") if world > 1 else ()
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=1,
        world=world,
        peers=peers,
        flags=("mrf",) if world > 1 else (),
    )


def context_pairs(rows: int, hidden: int, taps: int, world: int = 1) -> int:
    """Mailbox pairs of a launch of ``rows`` rows."""
    return context_plan(rows, hidden, taps, world).scratch_pairs


@gluon.jit
def _bytes(mb, region: gl.constexpr):
    return mb._words(region).to(gl.pointer_type(gl.uint8), bitcast=True)


@gluon.jit
def tq_stage(
    mb,
    task,
    taps,
    taps_stride,
    K1: gl.constexpr,
    KS: gl.constexpr,
    SPLITS: gl.constexpr,
):
    """Task ``task`` of tq: K slice ``task % SPLITS`` of row ``task //
    SPLITS``."""
    row = task // SPLITS
    s = task % SPLITS
    G: gl.constexpr = KS // 32
    GP: gl.constexpr = triton.next_power_of_2(G)
    gq: gl.constexpr = moe_input._group_layout(gl.num_warps())
    g = gl.arange(0, GP, gl.SliceLayout(1, gq))
    j = gl.arange(0, 32, gl.SliceLayout(0, gq))[None, :]
    col = s * KS + g[:, None] * 32 + j
    x = gl.load(
        taps + row.to(gl.int64) * taps_stride + col,
        mask=(g < G)[:, None],
        other=0.0,
    )
    codes, e = seam.quantize_e4m3(x.to(gl.float32))
    tx = _bytes(mb, "tx")
    at = 8 * mb.row_offset(row)
    cdna4.buffer_store(
        codes.to(gl.uint8, bitcast=True),
        tx,
        at + col,
        mask=(g < G)[:, None],
        cache=".wt",
    )
    cdna4.buffer_store(e.to(gl.uint8), tx, at + K1 + s * G + g, mask=g < G, cache=".wt")
    mb.raise_flag("tf", mb.row_offset(row) + s)


@gluon.jit
def _poll_rows(mb, region: gl.constexpr, index, R: gl.constexpr):
    """Wait for flag ``index`` of every row's copy of ``region``."""
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    r = gl.arange(0, triton.next_power_of_2(R), lanes)
    mb.poll_flags(region, mb.row_offset(gl.minimum(r, R - 1)) + index)
    gl.barrier()


@gluon.jit
def _gemv_rows(
    mb,
    wts,
    src: gl.constexpr,
    code0,
    scale0,
    GROUPS: gl.constexpr,
    dst: gl.constexpr,
    out0,
    R: gl.constexpr,
):
    """Every row's ``COLUMNS`` outputs of ``wts`` (:func:`shared._issue_groups`)
    times their E4M3 rows in region ``src`` (codes from byte ``code0`` of a
    row's copy, exponents from ``scale0``), as FP32 words at word ``out0`` of
    each row's copy of ``dst``."""
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))[None, :]
    rows_b = _bytes(mb, src)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + sam
        rb = 8 * mb.row_offset(rows)
        a_smem, s_smem = shared.stage_steps(
            rows_b, rb + code0, rows_b, rb + scale0, rows < R, 1, GROUPS, ".cv"
        )
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, COLUMNS], gl.float32, mfma)
        )
        out_rows = t * 16 + cm
        mb.store_words(
            dst, 2 * mb.row_offset(out_rows) + out0 + cn, acc, mask=out_rows < R
        )
        # The next tile's staging reuses the LDS.
        gl.barrier()


@gluon.jit
def mp_weights(task, w, ws, K1: gl.constexpr, SPLITS: gl.constexpr):
    """Issue the loads of mp task ``task``'s weights (for :func:`mp_stage`;
    ``w`` / ``ws`` the rank's columns)."""
    KS: gl.constexpr = K1 // SPLITS
    c = task // SPLITS
    s = task % SPLITS
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sbn = c * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    return shared._issue_groups(
        w, sbn * K1 + s * KS, ws, sbn * (K1 // 32) + s * (KS // 32), COLUMNS, KS // 32
    )


@gluon.jit
def mp_stage(
    mb,
    task,
    wts,
    HL: gl.constexpr,
    K1: gl.constexpr,
    R: gl.constexpr,
    SPLITS: gl.constexpr,
):
    """Task ``task`` of mp: K slice ``task % SPLITS`` of the rank's columns
    ``32 (task // SPLITS) ..`` (``HL`` of them) of main_proj, its weights
    ``wts`` (:func:`mp_weights`)."""
    KS: gl.constexpr = K1 // SPLITS
    c = task // SPLITS
    s = task % SPLITS
    _poll_rows(mb, "tf", s, R)
    _gemv_rows(
        mb,
        wts,
        "tx",
        s * KS,
        K1 + s * (KS // 32),
        KS // 32,
        "mpp",
        s * HL + c * COLUMNS,
        R,
    )
    mb.raise_flag("mpf", task)


@gluon.jit
def mr_stage(
    mb,
    c,
    HL: gl.constexpr,
    R: gl.constexpr,
    SPLITS: gl.constexpr,
    RANK: gl.constexpr,
    W: gl.constexpr,
):
    """Task ``c`` of mr: the rank's columns ``32 c ..`` (``HL`` of them) of
    main_proj's output, to every rank past one."""
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    f = gl.minimum(gl.arange(0, triton.next_power_of_2(SPLITS), lanes), SPLITS - 1)
    mb.poll_flags("mpf", c * SPLITS + f)
    gl.barrier()
    RP: gl.constexpr = triton.next_power_of_2(R)
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [gl.num_warps(), 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, rl))
    j = gl.arange(0, COLUMNS, gl.SliceLayout(0, rl))[None, :]
    at = 2 * mb.row_offset(r)[:, None] + c * COLUMNS + j
    total = gl.zeros([RP, COLUMNS], gl.float32, rl)
    for s in gl.static_range(SPLITS):
        total += mb.load_words("mpp", at + s * HL).to(gl.float32, bitcast=True)
    y = total.to(gl.bfloat16).to(gl.float32)
    live = r < R
    # The block's columns and sums of squares in the row's every column.
    b = RANK * (HL // COLUMNS) + c
    out = 2 * mb.row_offset(r)[:, None] + b * COLUMNS + j
    ss = gl.sum(y * y, axis=1)
    if W == 1:
        mb.store_words("mx", out, y, mask=live[:, None])
        mb.store_words("mss", 2 * mb.row_offset(r) + b, ss, mask=live)
        mb.raise_flag("mrf", b)
    else:
        for p in gl.static_range(W):
            mb.store_words_peer("mx", p, out, y, mask=live[:, None])
            mb.store_words_peer("mss", p, 2 * mb.row_offset(r) + b, ss, mask=live)
        mb.raise_flag_peers("mrf", b)


@gluon.jit
def mq_stage(mb, task, norm_w, EPS: gl.constexpr, H: gl.constexpr):
    """Task ``task`` of mq: main_norm of columns ``1024 (task % Q) ..`` of row
    ``task // Q`` (``Q`` = H / 1024), as group-32 E4M3."""
    Q: gl.constexpr = H // WK_K
    B: gl.constexpr = H // COLUMNS
    row = task // Q
    q = task % Q
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    f = gl.arange(0, triton.next_power_of_2(B), lanes)
    fb = gl.minimum(f, B - 1)
    gq: gl.constexpr = moe_input._group_layout(gl.num_warps())
    g = gl.arange(0, WK_K // 32, gl.SliceLayout(1, gq))[:, None]
    j = gl.arange(0, 32, gl.SliceLayout(0, gq))[None, :]
    col = q * WK_K + g * 32 + j
    w = gl.load(norm_w + col).to(gl.float32)
    mb.poll_flags("mrf", fb)
    gl.barrier()
    sums = mb.load_words("mss", 2 * mb.row_offset(row) + fb).to(
        gl.float32, bitcast=True
    )
    total = gl.sum(gl.where(f < B, sums, 0.0), axis=0)
    rstd = gl.rsqrt(total / H + EPS)
    x = mb.load_words("mx", 2 * mb.row_offset(row) + col).to(gl.float32, bitcast=True)
    y = (w * (x * rstd)).to(gl.bfloat16).to(gl.float32)
    codes, e = seam.quantize_e4m3(y)
    mx8 = _bytes(mb, "mx8")
    at = 8 * mb.row_offset(row)
    cdna4.buffer_store(codes.to(gl.uint8, bitcast=True), mx8, at + col, cache=".wt")
    eg = gl.arange(0, WK_K // 32, gl.SliceLayout(1, gq))
    cdna4.buffer_store(e.to(gl.uint8), mx8, at + H + q * (WK_K // 32) + eg, cache=".wt")
    mb.raise_flag("mqf", mb.row_offset(row) + q)


@gluon.jit
def wk_stage(mb, task, w, ws, H: gl.constexpr, R: gl.constexpr):
    """Task ``task`` of wk: K slice ``task % Q`` (1024 values) of columns
    ``32 (task // Q) ..`` of context_wkv."""
    Q: gl.constexpr = H // WK_K
    KV: gl.constexpr = STAGES * front.KV_DIM
    c = task // Q
    s = task % Q
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sbn = c * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    wts = shared._issue_groups(
        w,
        sbn * H + s * WK_K,
        ws,
        sbn * (H // 32) + s * (WK_K // 32),
        COLUMNS,
        WK_K // 32,
    )
    _poll_rows(mb, "mqf", s, R)
    _gemv_rows(
        mb,
        wts,
        "mx8",
        s * WK_K,
        H + s * (WK_K // 32),
        WK_K // 32,
        "wkp",
        s * KV + c * COLUMNS,
        R,
    )
    mb.raise_flag("wkf", task)


@gluon.jit
def _kv_record(
    mb,
    row,
    st: gl.constexpr,
    kv_norm,
    cos_sin,
    swa,
    page_stride,
    pages,
    positions,
    slots,
    EPS: gl.constexpr,
    H: gl.constexpr,
):
    """Row ``row``'s SWA record of stage ``st``'s 512 kv columns
    (``front.kv_stage``'s, from the wk partials)."""
    Q: gl.constexpr = H // WK_K
    KV: gl.constexpr = STAGES * front.KV_DIM
    KVD: gl.constexpr = front.KV_DIM
    G: gl.constexpr = KVD // 32
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    g = gl.arange(0, G, gl.SliceLayout(1, gl_))[:, None]
    j = gl.arange(0, 32, gl.SliceLayout(0, gl_))[None, :]
    d = g * 32 + j
    w = gl.load(kv_norm + d).to(gl.float32)
    pd = gl.split(gl.reshape(d, [G, 16, 2]))[0]
    rope = pd >= front.HEAD_DIM - front.ROPE_DIM
    position = gl.maximum(gl.load(positions + row), 0)
    table = front._rope_table(
        cos_sin + position * front.ROPE_DIM,
        (pd - (front.HEAD_DIM - front.ROPE_DIM)) // 2,
        rope,
    )
    slot = gl.load(slots + row).to(gl.int64)
    # Columns 32 c .. of the stage: wk tasks c Q .. (c Q + Q - 1).
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    NF: gl.constexpr = KVD // COLUMNS * Q
    f = gl.arange(0, triton.next_power_of_2(NF), lanes)
    mb.poll_flags("wkf", st * NF + gl.minimum(f, NF - 1))
    gl.barrier()
    at = 2 * mb.row_offset(row) + st * KVD + d
    x = gl.zeros([G, 32], gl.float32, gl_)
    for s in gl.static_range(Q):
        x += mb.load_words("wkp", at + s * KV).to(gl.float32, bitcast=True)
    x = x.to(gl.bfloat16).to(gl.float32)
    rstd = gl.rsqrt(gl.sum(gl.sum(x * x, axis=1), axis=0) / KVD + EPS)
    normalized = (x * rstd * w).to(gl.bfloat16).to(gl.float32)
    even, odd = gl.split(gl.reshape(normalized, [G, 16, 2]))
    lo, hi = front._rope_apply(even, odd, table, rope)
    rotated = gl.convert_layout(
        gl.reshape(gl.join(lo, hi), [G, 32]).to(gl.bfloat16).to(gl.float32), gl_
    )
    codes, exponent = seam.quantize_e4m3(rotated)
    P: gl.constexpr = 64
    live = (slot >= P) & (slot < pages.to(gl.int64) * P)
    page = gl.maximum(slot, 0) // P
    at_row = gl.maximum(slot, 0) % P
    base = swa + page * page_stride.to(gl.int64)
    gl.store(base + at_row * KVD + d, codes.to(gl.uint8, bitcast=True), mask=live)
    gl.store(
        base
        + P * KVD
        + at_row * front.SWA_SCALE_BYTES
        + gl.arange(0, G, gl.SliceLayout(1, gl_)),
        exponent.to(gl.uint8),
        mask=live,
    )


@gluon.jit(do_not_specialize=["taps_stride", "page_stride", "pages"])
def gluon_dspark_context_gfx950(
    scratch,
    counter,
    taps,
    taps_stride,
    mp_w,
    mp_s,
    norm_w,
    wk_w,
    wk_s,
    positions,
    slots,
    kv_norm0,
    kv_norm1,
    kv_norm2,
    cos_sin0,
    cos_sin1,
    cos_sin2,
    swa0,
    swa1,
    swa2,
    page_stride,
    pages,
    bases,
    PLAN: gl.constexpr,
    H: gl.constexpr,
    K1: gl.constexpr,
    MAIN_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    SPLITS: gl.constexpr,
    RANK: gl.constexpr,
):
    R: gl.constexpr = schedule.rows(PLAN)
    G: gl.constexpr = schedule.grid(PLAN)
    W: gl.constexpr = schedule.world(PLAN)
    HL: gl.constexpr = H // W
    one_l: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    one = gl.arange(0, 1, one_l)
    tag = gl.max(gl.load(counter + one), axis=0) + 1
    if W == 1:
        mb = mailbox.Mailbox(scratch, tag, PLAN, None)
    else:
        mb = mailbox.Mailbox(
            scratch, tag, PLAN, None, mailbox.load_peers(bases, RANK, tag & 1, W)
        )
    task, rounds = schedule.stage_rounds(PLAN, "tq")
    for i in range(rounds):
        tq_stage(mb, task + i * G, taps, taps_stride, K1, K1 // SPLITS, SPLITS)
    gl.amd.hint.sched_barrier()
    NMP: gl.constexpr = schedule.stage_tasks(PLAN, "mp")
    if NMP <= G:
        task, active = schedule.stage_task(PLAN, "mp")
        if active:
            wts = mp_weights(task, mp_w, mp_s, K1, SPLITS)
            mp_stage(mb, task, wts, HL, K1, R, SPLITS)
    else:
        # A CTA's mp tasks unrolled: the next task's weights issue before the
        # task runs.
        MPR: gl.constexpr = NMP // G
        gl.static_assert(NMP % G == 0, "mp: whole rounds")
        task, rounds = schedule.stage_rounds(PLAN, "mp")
        wts = mp_weights(task, mp_w, mp_s, K1, SPLITS)
        for i in gl.static_range(MPR):
            if i + 1 < MPR:
                nxt = mp_weights(task + (i + 1) * G, mp_w, mp_s, K1, SPLITS)
            mp_stage(mb, task + i * G, wts, HL, K1, R, SPLITS)
            if i + 1 < MPR:
                wts = nxt
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "mr")
    if active:
        mr_stage(mb, task, HL, R, SPLITS, RANK, W)
    gl.amd.hint.sched_barrier()
    task, rounds = schedule.stage_rounds(PLAN, "mq")
    for i in range(rounds):
        mq_stage(mb, task + i * G, norm_w, MAIN_EPS, H)
    gl.amd.hint.sched_barrier()
    task, rounds = schedule.stage_rounds(PLAN, "wk")
    for i in range(rounds):
        wk_stage(mb, task + i * G, wk_w, wk_s, H, R)
    gl.amd.hint.sched_barrier()
    task, rounds = schedule.stage_rounds(PLAN, "kr")
    for i in range(rounds):
        t = task + i * G
        row = t // STAGES
        st = t % STAGES
        if st == 0:
            _kv_record(
                mb, row, 0, kv_norm0, cos_sin0, swa0, page_stride, pages,
                positions, slots, KV_EPS, H,
            )  # fmt: skip
        elif st == 1:
            _kv_record(
                mb, row, 1, kv_norm1, cos_sin1, swa1, page_stride, pages,
                positions, slots, KV_EPS, H,
            )  # fmt: skip
        else:
            _kv_record(
                mb, row, 2, kv_norm2, cos_sin2, swa2, page_stride, pages,
                positions, slots, KV_EPS, H,
            )  # fmt: skip
    # The last CTA to finish advances the tag (every CTA read it first); a
    # relaxed count (an acquire-release wrote back and invalidated each
    # finished CTA's L2).
    gl.barrier()
    done = gl.atomic_add(
        counter + 1 + one,
        gl.full([1], 1, gl.int32, one_l),
        sem="relaxed",
        scope="gpu",
    )
    if gl.max(done, axis=0) == G - 1:
        gl.store(counter + 1 + one, gl.zeros([1], gl.int32, one_l))
        gl.store(counter + one, gl.zeros([1], gl.int32, one_l) + tag)


def launch_dspark_context_gfx950(
    scratch: torch.Tensor,
    counter: torch.Tensor,
    taps: torch.Tensor,
    main_proj: tuple[torch.Tensor, torch.Tensor],
    main_norm: tuple[torch.Tensor, float],
    context_wkv: tuple[torch.Tensor, torch.Tensor],
    positions: torch.Tensor,
    slots: torch.Tensor,
    kv_norms: tuple[torch.Tensor, ...],
    kv_eps: float,
    cos_sins: tuple[torch.Tensor, ...],
    windows: tuple[torch.Tensor, ...],
    warmup: bool = False,
    bases: torch.Tensor | None = None,
    rank: int = 0,
    world: int = 1,
) -> None:
    """Write every stage's SWA record of the rows of ``taps`` (with
    ``warmup``, compile and load the launch only).

    Args:
        scratch: int64 mailbox pairs (:func:`context_pairs`); past one rank
            on the group's symmetric heap.
        counter: int32 ``[2]`` device tag counter and finished CTAs, zeroed
            once.
        taps: ``[rows, taps x hidden]`` BF16, unit column stride.
        main_proj: E4M3 ``[hidden, taps x hidden]`` and UE8M0 ``[hidden,
            taps x hidden / 32]``; past one rank the rank's rows of them
            (``hidden / world`` from ``rank * hidden / world``).
        main_norm: The weight ``[hidden]`` and epsilon.
        context_wkv: E4M3 ``[3 x 512, hidden]`` and UE8M0 ``[3 x 512, hidden
            / 32]``.
        positions: ``[rows]`` positions.
        slots: ``[rows]`` SWA slots (a slot in the null page or past the
            window's pages writes nothing).
        kv_norms: Each stage's kv_norm weight ``[512]``.
        kv_eps: kv_norm's epsilon.
        cos_sins: Each stage's FP32 RoPE table ``[positions, 64]``.
        windows: Each stage's uint8 ``[pages, 64, 528]`` SWA-record view,
            all with one page stride.
        bases: Past one rank, the int64 ``[world]`` heap bases of the group.
        rank: This rank in the group.
        world: The group's ranks.
    """
    rows = taps.shape[0]
    hidden = main_norm[0].shape[0]
    k1 = taps.shape[1]
    plan = context_plan(rows, hidden, k1 // hidden, world)
    args = (
        scratch,
        counter,
        taps,
        taps.stride(0),
        main_proj[0],
        main_proj[1],
        main_norm[0],
        context_wkv[0],
        context_wkv[1],
        positions,
        slots,
        *kv_norms,
        *cos_sins,
        *windows,
        windows[0].stride(0),
        windows[0].shape[0],
        counter if bases is None else bases,
        plan.key,
        hidden,
        k1,
        float(main_norm[1]),
        float(kv_eps),
        mp_splits(world),
        rank,
    )
    if warmup:
        compile_ahead(
            gluon_dspark_context_gfx950,
            *args,
            num_warps=NUM_WARPS,
            **extern_compile_options(),
        )
        return
    gluon_dspark_context_gfx950[(plan.grid,)](
        *args, num_warps=NUM_WARPS, **extern_compile_options()
    )
