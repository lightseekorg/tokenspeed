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

"""The hyper-connection seams of a GLM-5.3-Flash FFN launch: the attention
output's all-reduce and the attention sublayer's post at the launch's start,
the FFN output's all-reduce and the FFN sublayer's post at its end.

GLM-5.3-Flash's mHC is not shifted: a sublayer's pre mix comes from the same
streams it collapses (``mhc_pre``), so the collapse waits for the row's 24
mixes, a reduction over all ``4 H`` stream values. The seams compute the
streams and the mixes' partial sums; a task a row (``entry.py``) then forms
the mixes and the sublayer's input. A row's attention output ``a`` is the TP
ranks' partials of ``o_proj``. With ``A = sum_rank a`` (FP32 in rank order,
rounded once to BF16: the Iris all-reduce's fold):

* seam, ``H / 32`` tasks of 32 columns (every row):
  ``res'[o] = bf16(post[o] A + sum_i comb[i, o] res[i])`` (``post * x``,
  then one FMA a stream in stream order: ``gluon_mhc_post_gfx950``, which
  the Iris all-reduce's post follows), written through to ``res_mid``, and
  once those stores land the task's partial sums of the 24 mixes
  ``fn . flat(res')`` and of ``res'^2`` (``sp``).
* join, ``H / 32`` tasks on the seam tasks' CTAs: the ranks' MoE partials
  (a dense layer's: their dense MLP partials) folded in rank order,
  ``res'' = bf16(post' M + sum_i comb'[i, o] res'[i])`` with the FFN mixes
  (``fmx``), the launch's output streams; with a tail, once they land, the
  partial sums of the next layer's attention mixes and ``res''^2``
  (``sp2``).

Up to ``PAIR_ROWS`` rows a rank's partials travel as tagged pairs that the
producer puts into every rank's copy (no flag, no wait). Past them the
attention partials go as words into the producer's own copy, which it waits
for before it puts a flag into every rank's copy; a consumer polls its local
flags and then loads each rank's words remotely. (A flag after words written
into the peers' copies would make the producer wait for the peers'
acknowledgements, tens of microseconds while the peers stream weights;
remote polls of the producers' own flags are slower still.) The FFN partials
(a MoE layer's combine's, a dense layer's ddn's) past ``PAIR_ROWS`` rows go
as zero-sentinel words into every rank's ``mpz`` (``README.md`` of the
monokernel package, "Zero-sentinel words"): the producer stores them and
moves on, with no wait and no flag, and a join task polls its words in its
own copy and zeroes them, their one reader. The attention partials cannot:
the launch's first stage would store into a rank's one copy before it
waited for anything of that rank's launch (rule 4). The mixes' projections add in another order than the regular kernels
(FP32 products summed a 32-column task at a time, then over tasks), within
FP32 rounding.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.seam import (
    _cols_layout,
    _mix_layout,
    _words_layout,
    _words_to_cols,
    load_fn,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = gl.constexpr(dims.HC)
MIXES = gl.constexpr(dims.MIXES)

COLUMNS = gl.constexpr(32)  # columns of a seam or join task
# Partial sums a seam (or join) task puts a row: 0 (unused), the 24 mixes,
# then res'^2 (the layout of V4.1's ``sp``, which ``load_fn`` follows).
SP = gl.constexpr(2 + MIXES)
# Source ranks the peer regions hold.
MAX_WORLD = gl.constexpr(4)
# Up to PAIR_ROWS rows the partials travel as tagged pairs; past them as
# words the consumers pull (measured faster from 6 rows: 77.7 against 82.5 us
# a launch at 6 rows, 61.7 against 57.9 at one row, MI350X).
PAIR_ROWS = gl.constexpr(2)
# Pulled words sit task-major in chunks of CHUNK_ROWS rows (chunk g in row
# 8 g's copy of the region): a pull task reads 512 contiguous bytes a chunk
# and rank. Reads of the rows' 64-byte pieces took twice as long over the
# links (3.3 against 7.4 us for 24 rows from 3 peers, MI350X).
CHUNK_ROWS = gl.constexpr(8)
# Output columns of a combine task.
MOE_N = gl.constexpr(256)
# Rows of the FFN partials' zero-sentinel words (``mpz``): a launch's rows at
# most (``layer.MAX_ROWS``). The fixed region sits at one offset for every
# row count, so it holds the widest launch's rows.
MPZ_ROWS = gl.constexpr(48)


def tasks(hidden: int) -> int:
    """Seam (join) tasks of a hidden row."""
    return hidden // int(COLUMNS)


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    t = tasks(hidden)
    # A chunk's words (CHUNK_ROWS rows of H / 2) fit one row's apart / mpart.
    assert int(CHUNK_ROWS) <= 2 * int(MAX_WORLD)
    return (
        # [source rank][H / 2] the attention partials' words a row, a tagged
        # pair each; past PAIR_ROWS this rank's words in chunks
        # (chunk_word), which the peers pull
        ("apart", int(MAX_WORLD) * hidden // 2),
        ("aflag", int(MAX_WORLD) * t),  # row 0: rank r's task t at r * t + t
        ("sp", t * int(SP)),  # [task][SP] FP32 partial sums a row
        # [source rank][H / 2] the FFN partials' (MoE or dense) tagged pairs
        # a row (up to PAIR_ROWS rows; past them mpz)
        ("mpart", int(MAX_WORLD) * hidden // 2),
        ("sp2", t * int(SP)),  # the join's partial sums
    )


def fixed(hidden: int) -> tuple[tuple[str, int], ...]:
    """The fixed regions (``Plan.fixed``): ``mpz``, the FFN partials (a MoE
    layer's or a dense layer's) past ``PAIR_ROWS`` rows as zero-sentinel
    words, ``[source rank][MPZ_ROWS][H / 2]`` (:func:`mpz_word`), one copy a
    rank."""
    return (("mpz", int(MAX_WORLD) * int(MPZ_ROWS) * hidden // 4),)


PEERS = ("apart", "aflag", "mpart", "mpz")
FLAGS = ("aflag",)


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    aput, seam = placement(bases, ("aput", "seam"))
    t = tasks(hidden)
    return (
        Stage("aput", t, aput, writes=("apart", "aflag")),
        Stage("seam", t, seam, reads=("apart", "aflag"), writes=("sp",)),
    )


def join_stages(
    bases: dict[str, int], rows: int, hidden: int, tail: bool
) -> tuple[Stage, ...]:
    """The join (a MoE layer's and a dense layer's alike); with ``tail`` it
    also writes the next mixes' partials. Past ``PAIR_ROWS`` rows it reads
    the FFN partials' zero-sentinel words and zeroes them (each word has one
    join task)."""
    (join,) = placement(bases, ("join",))
    zs = rows > int(PAIR_ROWS)
    return (
        Stage(
            "join",
            tasks(hidden),
            join,
            reads=("mpz" if zs else "mpart", "fmx"),
            writes=("sp2",) if tail else (),
            clears=("mpz",) if zs else (),
        ),
    )


@aggregate
class SeamOps:
    """The seam's operands (global memory)."""

    attn_part: gl.tensor  # int32 words of this rank's BF16 partial [R, H / 2]
    res: gl.tensor  # BF16 [R, 4, H] the streams entering the layer
    post: gl.tensor  # FP32 [R, 4] the attention sublayer's post
    comb: gl.tensor  # FP32 [R, 4, 4] its comb, [input stream, output stream]
    fn: gl.tensor  # FP32 [24, 4 H] the FFN mixes' projection
    res_mid: gl.tensor  # BF16 [R, 4, H] res' (the FFN entry and join read it)


@aggregate
class JoinOps:
    """The join's operands."""

    res_out: gl.tensor  # BF16 [R, 4, H] res'', the layer's output streams
    fn: gl.tensor  # FP32 [24, 4 H] the next layer's attention mixes' projection


@gluon.jit
def _streams(res, r, c, live, H: gl.constexpr, CACHE: gl.constexpr):
    """The four streams of columns ``c`` of rows ``r`` as FP32 ``[RP, 32]``."""
    out = ()
    for s in gl.static_range(HC):
        out += (
            cdna4.buffer_load(
                res,
                (r * (HC * H) + s * H)[:, None] + c[None, :],
                mask=live,
                cache=CACHE,
            ).to(gl.float32),
        )
    return out


@gluon.jit
def _post(a, res, post, comb):
    """``bf16(post[o] a + sum_i comb[i, o] res[i])`` of every output stream:
    ``post * x`` first, then one FMA a stream in stream order
    (``gluon_mhc_post_gfx950``'s arithmetic, which the Iris all-reduce's
    ``_mhc_post_words`` follows)."""
    outs = ()
    for o in gl.static_range(HC):
        v = post[o] * a
        for i in gl.static_range(HC):
            v = gl.fma(comb[i * HC + o], res[i], v)
        outs += (v.to(gl.bfloat16).to(gl.float32),)
    return outs


@gluon.jit
def _publish_sums(mb, task, outs, fn, SPR: gl.constexpr):
    """Put a seam (join) task's partial sums of the 24 mixes (``fn``, from
    ``load_fn``) and of the streams' squares (``SPR``; slot 0 unused)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    cl: gl.constexpr = _cols_layout(gl.num_warps())
    ml: gl.constexpr = _mix_layout(gl.num_warps())
    sums = gl.zeros([RP, 32], gl.float32, gl.SliceLayout(2, ml))
    for s in gl.static_range(HC):
        o3 = gl.convert_layout(outs[s], gl.SliceLayout(1, ml))
        sums += gl.sum(o3[:, None, :] * fn[s][None, :, :], axis=2)
    pk = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, ml)))[None, :]
    sq = gl.zeros([RP], gl.float32, gl.SliceLayout(1, cl))
    for s in gl.static_range(HC):
        sq += gl.sum(outs[s] * outs[s], axis=1)
    sq = gl.convert_layout(sq, gl.SliceLayout(1, gl.SliceLayout(2, ml)))
    sums = gl.where(pk == 0, 0.0, sums)
    sums = gl.where(pk == SP - 1, sq[:, None], sums)
    pr = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, ml)))[:, None]
    mb.put(SPR, mb.row_offset(pr) + task * SP + pk, sums, mask=(pr < R) & (pk < SP))


@gluon.jit
def chunk_word(mb, r, task, c):
    """Word index of word ``c`` (of 16) of pull task ``task``'s columns in
    row ``r``: ``CHUNK_ROWS`` rows a chunk, task-major in the chunk."""
    return (
        2 * mb.row_offset(r // CHUNK_ROWS * CHUNK_ROWS)
        + (task * CHUNK_ROWS + r % CHUNK_ROWS) * 16
        + c
    )


@gluon.jit
def mpz_word(source, r, c, H: gl.constexpr):
    """Word index of word ``c`` of row ``r``'s FFN partial from rank
    ``source`` in ``mpz`` (:func:`fixed`)."""
    return (source * MPZ_ROWS + r) * (H // 2) + c


@gluon.jit
def spin_waves(lanes, n):
    """Spin flags of the waves holding lanes ``0 .. n - 1`` (``lanes`` in
    ``mailbox.lane_layout``): one wave spins on a CTA's flags, not eight."""
    return ((lanes // 64) * 64 < n).to(gl.int32)


@gluon.jit
def load_rank_words(mb, region: gl.constexpr, rank, index):
    """The 32-bit words at ``index`` of rank ``rank``'s copy of peer region
    ``region`` (after the rank's flag), streamed with ``.cg`` as the Iris
    all-reduce reads a peer's payload on gfx950: ``.cv`` loads over the
    fabric run an order of magnitude slower."""
    base = mb.peers.translate(mb._words(region), rank)
    return cdna4.buffer_load(base, index, cache=".cg")


@gluon.jit
def _pair_parts(mb, task, PART: gl.constexpr, wr, H: gl.constexpr):
    """Every rank's tagged pairs ``16 task ..`` of every row (up to
    ``PAIR_ROWS`` rows) that the ranks put into this rank's ``PART``. A tuple
    ``[RP, 16]`` a rank."""
    W: gl.constexpr = schedule.world(mb.plan)
    wl: gl.constexpr = _words_layout(gl.num_warps())
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    indices = ()
    for p in gl.static_range(W):
        indices += (
            (mb.row_offset(wr) + p * (H // 2))[:, None] + (task * 16 + wc)[None, :],
        )
    return mb.poll_many((PART,) * W, indices)


@gluon.jit
def _attention_parts(mb, task, wr, H: gl.constexpr):
    """Every rank's attention partial words ``16 task ..`` of every row: up
    to ``PAIR_ROWS`` rows the tagged pairs the ranks put here; past them,
    after the ranks' flags ``rank * tasks + task`` here, the words in the
    ranks' own copies. A tuple ``[RP, 16]`` a rank."""
    R: gl.constexpr = schedule.rows(mb.plan)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    parts = ()
    if R <= PAIR_ROWS:
        parts = _pair_parts(mb, task, "apart", wr, H)
    else:
        # Only the waves holding distinct flags spin (system-scope polls of
        # every wave of 128 CTAs flood the memory the peers' flags land in),
        # then the CTA meets them at a barrier.
        lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        f = gl.minimum(lanes, W - 1)
        mb.poll_waves("aflag", f * T + task, spin_waves(lanes, 1))
        gl.barrier()
        wl: gl.constexpr = _words_layout(gl.num_warps())
        wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
        at = chunk_word(mb, wr[:, None], task, wc[None, :])
        for p in gl.static_range(W):
            parts += (load_rank_words(mb, "apart", p, at),)
    return parts


@gluon.jit
def _ffn_parts(mb, task, wr, H: gl.constexpr):
    """Every rank's FFN partial words ``16 task ..`` of every row: up to
    ``PAIR_ROWS`` rows the tagged pairs the ranks put into ``mpart``; past
    them the zero-sentinel words the ranks stored into this rank's ``mpz``,
    which the task then zeroes for the next launch (it is their one reader).
    A tuple ``[RP, 16]`` a rank."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    parts = ()
    if R <= PAIR_ROWS:
        parts = _pair_parts(mb, task, "mpart", wr, H)
    else:
        # One poll of every rank's words, [rank, row] by lane (no wave polls
        # another's words while there are as many as lanes); padding rows
        # poll the last row's.
        pl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
        k = gl.arange(0, W * RP, gl.SliceLayout(1, pl))
        c = gl.arange(0, 16, gl.SliceLayout(0, pl))
        at = (
            mpz_word(k // RP, gl.minimum(k % RP, R - 1), task * 16, H)[:, None]
            + c[None, :]
        )
        (got,) = mb.poll_mixed(("mpz",), (at,))
        sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        smem = gl.allocate_shared_memory(gl.int32, [W * RP, 16], sl)
        smem.store(got)
        # Every wave has its words (a padding row's are another lane's too)
        # before any is zeroed.
        gl.barrier()
        mb.rearm_zs("mpz", at)
        wl: gl.constexpr = _words_layout(NW)
        for p in gl.static_range(W):
            parts += (smem.slice(p * RP, RP, 0).load(wl),)
    return parts


@gluon.jit
def aput_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of aput: words ``16 task ..`` (32 columns) of every
    row's partial: up to ``PAIR_ROWS`` rows as tagged pairs into every rank's
    ``apart`` (source ``RANK``), past them as words into this rank's copy
    under flag ``RANK * tasks + task`` in every rank's ``aflag``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    layout: gl.constexpr = _words_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, layout))
    c = gl.arange(0, 16, gl.SliceLayout(0, layout))
    live = (r < R)[:, None]
    words = cdna4.buffer_load(
        ops.attn_part, (r * (H // 2))[:, None] + (task * 16 + c)[None, :], mask=live
    )
    if R <= PAIR_ROWS:
        at = (mb.row_offset(r) + RANK * (H // 2))[:, None] + (task * 16 + c)[None, :]
        for p in gl.static_range(W):
            mb.put_peer("apart", p, at, words, mask=live)
    else:
        at = chunk_word(mb, r[:, None], task, c[None, :])
        mb.store_words_peer("apart", RANK, at, words, mask=live)
        mb.raise_flag_peers("aflag", RANK * T + task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def seam_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of seam: columns ``32 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    cl: gl.constexpr = _cols_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    # The inputs of global memory load first.
    res = _streams(ops.res, r, c, live, H, "")
    rc = gl.minimum(r, R - 1)
    post = ()
    comb = ()
    for s in gl.static_range(HC):
        post += (gl.load(ops.post + rc * HC + s)[:, None],)
    for j in gl.static_range(HC * HC):
        comb += (gl.load(ops.comb + rc * (HC * HC) + j)[:, None],)
    fn = load_fn(ops.fn, task, H)
    wl: gl.constexpr = _words_layout(gl.num_warps())
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    parts = _attention_parts(mb, task, wr, H)
    mb.stamp(STAGE, trace.READY)
    total = gl.zeros([RP, COLUMNS], gl.float32, cl)
    for p in gl.static_range(W):
        got = _words_to_cols(parts[p])
        # Rank order 0, 1, .. from +0.0, as the regular fold.
        total += got
    a = total.to(gl.bfloat16).to(gl.float32)
    outs = _post(a, res, post, comb)
    # Written through: the FFN entry (other CTAs) and the join read res'
    # back past the caches. Every wave's stores land before the CTA puts the
    # partial sums, which the entry polls before it reads res'.
    for o in gl.static_range(HC):
        cdna4.buffer_store(
            outs[o].to(gl.bfloat16),
            ops.res_mid,
            (r * (HC * H) + o * H)[:, None] + c[None, :],
            mask=live,
            cache=".wt",
        )
    _extern.release_wait_vmem()
    gl.barrier()
    _publish_sums(mb, task, outs, fn, "sp")
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _mixes(mb, rc, FMX: gl.constexpr):
    """Poll rows ``rc``'s post and comb mixes (``FMX``: pre at 0, post at 4,
    comb at 8): tuples of ``[RP, 1]`` FP32 columns."""
    cl: gl.constexpr = _cols_layout(gl.num_warps())
    k = gl.arange(0, 32, gl.SliceLayout(0, cl))[None, :]
    got = mb.poll(FMX, mb.row_offset(rc)[:, None] + gl.minimum(k, MIXES - 1)).to(
        gl.float32, bitcast=True
    )
    post = ()
    comb = ()
    for s in gl.static_range(HC):
        post += (gl.sum(gl.where(k == HC + s, got, 0.0), axis=1)[:, None],)
    for j in gl.static_range(HC * HC):
        comb += (gl.sum(gl.where(k == 2 * HC + j, got, 0.0), axis=1)[:, None],)
    return post, comb


@gluon.jit
def join_stage(
    mb,
    task,
    ops,
    jops,
    H: gl.constexpr,
    STAGE: gl.constexpr,
    TAIL: gl.constexpr,
):
    """Task ``task`` of join: columns ``32 task ..`` of every row: the
    ranks' FFN partials (a MoE layer's or a dense layer's) folded, the FFN
    sublayer's post on res' (``ops``' ``res_mid``) into ``jops.res_out``;
    with ``TAIL`` the partial sums of the next layer's attention mixes, once
    those streams land."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    cl: gl.constexpr = _cols_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    # This CTA's seam task stored res' and waited for the stores to land.
    res = _streams(ops.res_mid, r, c, live, H, ".cv")
    if TAIL:
        fn = load_fn(jops.fn, task, H)
    post, comb = _mixes(mb, gl.minimum(r, R - 1), "fmx")
    wl: gl.constexpr = _words_layout(gl.num_warps())
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    parts = _ffn_parts(mb, task, wr, H)
    mb.stamp(STAGE, trace.READY)
    total = gl.zeros([RP, COLUMNS], gl.float32, cl)
    for p in gl.static_range(W):
        total += _words_to_cols(parts[p])
    m = total.to(gl.bfloat16).to(gl.float32)
    outs = _post(m, res, post, comb)
    for o in gl.static_range(HC):
        cdna4.buffer_store(
            outs[o].to(gl.bfloat16),
            jops.res_out,
            (r * (HC * H) + o * H)[:, None] + c[None, :],
            mask=live,
            cache=".wt",
        )
    if TAIL:
        _extern.release_wait_vmem()
        gl.barrier()
        _publish_sums(mb, task, outs, fn, "sp2")
    mb.stamp(STAGE, trace.END)
