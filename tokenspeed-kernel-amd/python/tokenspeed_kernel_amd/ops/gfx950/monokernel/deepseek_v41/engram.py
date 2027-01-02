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

"""The next layer's Engram write at the tail of an FFN launch.

The next layer's Engram write at the tail of an FFN launch, between the
join (``seam.py``: the streams after the FFN post) and the next layer's
attention entry (``entry.py``), as TokenSpeed's gfx950 decode path computes
it (``DeepseekV41Engram``: the TP-sharded MXFP8 table's gather and
all-reduce, ``wkv`` and ``normalized_dot_gate``):

* egt, ``rows x 24`` tasks: a row's hash column: its table row from this
  rank's shard (the rank that owns it), dequantized to BF16 and quantized
  to group-32 E4M3 as ``wkv``'s input, to every rank's ``egv`` under the
  column's flag.
* ewk, ``5 H / 32 / world`` tasks: this rank's share of ``wkv``: 32 of
  its columns (the key of each stream, then the value) for every row
  (``shared.py``'s scaled E4M3 chain), rounded to BF16, to every rank's
  ``ekv`` (token parallel: a row's owner's) under the task's flag.
* egg, a task a (row, stream): the stream's normalized-dot gate and the
  gated value added to it, the streams the next layer's entry starts from.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    moe_input,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = gl.constexpr(4)
COLS = gl.constexpr(24)  # hash columns a row ((max n-gram - 1) x heads)
DIM = gl.constexpr(256)  # a table row's values
K = gl.constexpr(6144)  # wkv's input: COLS x DIM
CODE_WORDS = gl.constexpr(1536)  # a row's E4M3 codes as words, then 48 exponent words
COLUMNS = gl.constexpr(32)  # wkv columns of an ewk task


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        ("egv", (int(CODE_WORDS) + int(K) // 128) // 2),  # words a row (peer)
        ("egf", int(COLS)),  # a flag a hash column of the row (peer)
        ("ekv", 5 * hidden // 4),  # wkv's BF16 output as words a row (peer)
        ("ekf", 5 * hidden // int(COLUMNS)),  # row 0: a flag a wkv task (peer)
        ("egr", int(HC)),  # a flag a (row, stream) egg task
    )


PEERS = ("egv", "egf", "ekv", "ekf")
FLAGS = ("egf", "ekf")


def stages(
    bases: dict[str, int], rows: int, hidden: int, world: int, own: int = 0
) -> tuple[Stage, ...]:
    """The Engram write's stages; with ``own`` (token parallel) egg runs on
    the rank's own rows (egt gathers every row's hash columns: a rank holds a
    shard of the table, not of the rows)."""
    egt, ewk, egg = placement(bases, ("egt", "ewk", "egg"))
    return (
        Stage("egt", rows * int(COLS), egt, writes=("egv", "egf")),
        Stage(
            "ewk",
            5 * hidden // int(COLUMNS) // world,
            ewk,
            reads=("egv", "egf"),
            writes=("ekv", "ekf"),
        ),
        Stage(
            "egg",
            (own or rows) * int(HC),
            egg,
            reads=("ekv", "ekf", "yflag2"),
            writes=("egr",),
        ),
    )


@gluon.constexpr_function
def _inv_sqrt(n):
    return float(n) ** -0.5


@aggregate
class EngramOps:
    hashes: gl.tensor  # int64 [R, 24] the rows' hash ids of the layer's table
    hash_stride: gl.tensor | gl.constexpr
    mask: gl.tensor  # uint8 [R] rows the Engram writes (else passed through)
    table: gl.tensor  # uint8 [part, 256] this rank's rows of the table (E4M3)
    table_s: gl.tensor  # uint8 [part, 8] their UE8M0 exponents
    table_stride: gl.tensor | gl.constexpr
    scale_stride: gl.tensor | gl.constexpr
    start: gl.tensor | gl.constexpr  # this rank's rows: start .. end
    end: gl.tensor | gl.constexpr
    total: gl.tensor | gl.constexpr  # the table's rows
    wkv: gl.tensor  # E4M3 [5 H, 6144]
    wkv_s: gl.tensor  # UE8M0 [5 H, 192]
    qw: gl.tensor  # BF16 [4, H]
    kw: gl.tensor  # BF16 [4, H]
    res: gl.tensor  # BF16 [R, 4, H] the streams: the join's, then the Engram's
    EPS: gl.constexpr


@gluon.jit
def egt_stage(mb, task, ops, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of egt: gather a row's hash column.

    Task ``task`` of egt: hash column ``task % 24`` of row ``task // 24``,
    when this rank owns its table row (rank 0 for an id past the table:
    zeros).
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    W: gl.constexpr = schedule.world(mb.plan)
    row = task // COLS
    col = task % COLS
    hid = gl.load(ops.hashes + row * ops.hash_stride + col)
    in_range = (hid >= 0) & (hid < ops.total)
    local = in_range & (hid >= ops.start) & (hid < ops.end)
    owner = local
    if RANK == 0:
        owner = owner | (~in_range)
    if owner:
        mb.stamp(STAGE, trace.READY)
        gl_: gl.constexpr = moe_input._group_layout(NW)
        g = gl.arange(0, DIM // 32, gl.SliceLayout(1, gl_))
        j = gl.arange(0, 32, gl.SliceLayout(0, gl_))
        at = gl.where(local, hid - ops.start, 0)
        code = (
            gl.load(
                ops.table + at * ops.table_stride + g[:, None] * 32 + j[None, :],
                mask=local,
                other=0,
            )
            .to(gl.float8e4nv, bitcast=True)
            .to(gl.float32)
        )
        e = gl.load(ops.table_s + at * ops.scale_stride + g, mask=local, other=127).to(
            gl.int32
        )
        # mxfp8_embedding's dequantization to BF16.
        scale = gl.where(e == 0, 2.0**-127, (e << 23).to(gl.float32, bitcast=True))
        scale = gl.where(e == 255, float("nan"), scale)
        value = gl.where(local, code * scale[:, None], 0.0).to(gl.bfloat16)
        # wkv's input quantization of the BF16 rows.
        codes, exponent = moe_input._quantize_e4m3(value.to(gl.float32))
        words = mx.pack_bytes(codes)  # [8, 8]
        wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [NW, 1], [1, 0])
        words = gl.convert_layout(words, wl)
        wg = gl.arange(0, DIM // 32, gl.SliceLayout(1, wl))[:, None]
        wj = gl.arange(0, 8, gl.SliceLayout(0, wl))[None, :]
        rw = 2 * mb.row_offset(row)
        el: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        ew = gl.convert_layout(moe_input._pack_exponents(exponent, 2), el)
        ei = gl.arange(0, 2, el)
        for p in gl.static_range(W):
            mb.store_words_peer("egv", p, rw + col * (DIM // 4) + wg * 8 + wj, words)
            mb.store_words_peer("egv", p, rw + CODE_WORDS + col * 2 + ei, ew)
        mb.raise_flag_peers("egf", mb.row_offset(row) + col)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ewk_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of ewk: 32 of wkv's columns.

    Task ``task`` of ewk: wkv's columns ``32 t ..`` of every row, ``t``
    the task's index in this rank's share.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    t = RANK * ((HC + 1) * H // COLUMNS // W) + task
    mfma: gl.constexpr = shared._mfma_layout(NW)
    sbn = t * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    # K in halves: one half's weights in registers at a time (the first
    # half's load before the polls).
    GH: gl.constexpr = K // 64
    wts = shared._issue_groups(
        ops.wkv, sbn * K, ops.wkv_s, sbn * (K // 32), COLUMNS, GH
    )
    # Every row's hash columns, from their owners.
    fl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [NW, 1], [1, 0])
    fr = gl.minimum(gl.arange(0, RP, gl.SliceLayout(1, fl)), R - 1)[:, None]
    fc = gl.minimum(gl.arange(0, 32, gl.SliceLayout(0, fl)), COLS - 1)[None, :]
    mb.poll_flags("egf", mb.row_offset(fr) + fc)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    ev = mb._words("egv").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    # A 16-row tile an accumulator.
    NT: gl.constexpr = (R + 15) // 16
    accs = ()
    for i in gl.static_range(NT):
        accs += (gl.zeros([16, COLUMNS], gl.float32, mfma),)
    for h in gl.static_range(2):
        if h == 1:
            wts = shared._issue_groups(
                ops.wkv,
                sbn * K + GH * 32,
                ops.wkv_s,
                sbn * (K // 32) + GH,
                COLUMNS,
                GH,
            )
        # The rows are read through L2: a launch writes them once before
        # any read, and a launch starts with L2 invalidated.
        chained = ()
        for i in gl.static_range(NT):
            word = 2 * mb.row_offset(gl.minimum(16 * i + sam, R - 1))
            a_smem, s_smem = shared._stage_groups(
                ev,
                4 * word,
                h * GH * 32,
                4 * (word + CODE_WORDS) + h * GH,
                16 * i + sam < R,
                1,
                GH,
                "",
            )
            chained += (shared._group_chain(a_smem, s_smem, wts, accs[i]),)
        accs = chained
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [NW, 1], [1, 0])
    wl2: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [NW, 1], [1, 0])
    for i in gl.static_range(NT):
        acc = accs[i]
        half = gl.convert_layout(
            acc.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF, wl2
        )
        b = gl.reshape(half, [16, COLUMNS // 2, 2])
        shift = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, b.type.layout)))
        packed = gl.convert_layout(gl.sum(b << (shift * 16)[None, None, :], axis=2), wl)
        wr = i * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        wc = gl.arange(0, COLUMNS // 2, gl.SliceLayout(0, wl))[None, :]
        at = 2 * mb.row_offset(gl.minimum(wr, R - 1)) + t * (COLUMNS // 2) + wc
        for p in gl.static_range(W):
            if schedule.token_parallel(mb.plan):
                # egg runs on a row's owner only: the row goes there.
                live = (wr < R) & (wr // schedule.owner_rows(mb.plan) == p)
            else:
                live = wr < R
            mb.store_words_peer("ekv", p, at, packed, mask=live)
    mb.raise_flag_peers("ekf", t)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def egg_stage(mb, mk, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of egg: a stream's normalized-dot gate.

    Task ``task`` of egg: stream ``task % 4`` of row ``task // 4``:
    ``normalized_dot_gate``. ``mk`` is the launch's mailbox of every row,
    whose row 0 holds ewk's flags (``mb`` a rank's own rows' view when token
    parallel).
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    row = task // HC
    s = task % HC
    T: gl.constexpr = (HC + 1) * H // COLUMNS
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    tt = gl.arange(0, triton.next_power_of_2(T), lanes)
    mk.poll_flags("ekf", gl.minimum(tt, T - 1))
    # The join's streams (written through before its flags).
    J: gl.constexpr = H // 32
    jt = gl.arange(0, triton.next_power_of_2(J), lanes)
    mb.poll_flags("yflag2", gl.minimum(jt, J - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    dl: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    D2: gl.constexpr = triton.next_power_of_2(H)
    d = gl.arange(0, D2, dl)
    live = d < H
    kv = mb._words("ekv").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    base = 4 * mb.row_offset(row)
    value = cdna4.buffer_load(
        kv, base + HC * H + d, mask=live, other=0.0, cache=".cv"
    ).to(gl.float32)
    key = cdna4.buffer_load(kv, base + s * H + d, mask=live, other=0.0, cache=".cv").to(
        gl.float32
    )
    h = cdna4.buffer_load(
        ops.res, (row * HC + s) * H + d, mask=live, other=0.0, cache=".cv"
    ).to(gl.float32)
    qw = gl.load(ops.qw + s * H + d, mask=live, other=0.0).to(gl.float32)
    kw = gl.load(ops.kw + s * H + d, mask=live, other=0.0).to(gl.float32)
    weight = qw * kw
    rstd = gl.rsqrt(gl.sum(h * h, axis=0) / H + ops.EPS) * gl.rsqrt(
        gl.sum(key * key, axis=0) / H + ops.EPS
    )
    dot = gl.sum(h * weight * key, axis=0) * rstd * _inv_sqrt(H)
    magnitude = gl.sqrt(gl.maximum(gl.abs(dot), 1e-6))
    signed = gl.where(dot.to(gl.int32, bitcast=True) < 0, -magnitude, magnitude)
    keep = gl.load(ops.mask + row) != 0
    gate = gl.where(keep, 1.0 / (1.0 + gl.exp(-signed)), 0.0)
    cdna4.buffer_store(
        (h + gate * value).to(gl.bfloat16),
        ops.res,
        (row * HC + s) * H + d,
        mask=live,
        cache=".wt",
    )
    mb.raise_flag("egr", mb.row_offset(row) + s)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wait_streams(mb, R: gl.constexpr):
    """Wait until every row's egg task has written its streams."""
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    i = gl.minimum(gl.arange(0, 64 * gl.num_warps(), lanes), R * HC - 1)
    mb.poll_flags("egr", mb.row_offset(i // HC) + i % HC)
    gl.barrier()
