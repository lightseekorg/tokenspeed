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

"""The FFN seam of a DeepSeek V4.1 layer: the attention output's all-reduce,
the attention sublayer's hyper-connection post, the FFN sublayer's mixes and
its input collapse (TokenSpeed ``_v41_hc_post_pre`` on gfx950).

A row's attention output ``a`` is the TP ranks' partials of ``wo_b``. With
``A = sum_rank a`` (FP32 in rank order 0, 1, .., rounded once to BF16, the
regular all-reduce's fold) the stages compute:

* ``res'[o] = bf16(post[o] A + sum_i comb[i, o] res[i])``: ``mhc_post``'s
  ``post * x`` and then one FMA a input stream in stream order;
* ``y = bf16(sum_s pre[s] res'[s])``, the FFN input before its norm
  (``mhc_apply_pre``, which rounds the collapse to BF16 before the norm);
* the 24 mixes ``fn . flat(res')`` and ``sum flat(res')^2``, for the FFN
  sublayer's pre / post / comb (``mhc_mixes``: the same sigmoid, softmax
  and Sinkhorn steps, the hardware reciprocal in the Sinkhorn divisions).

Stages:

* aput, 160 tasks (32 columns each, every row): this rank's partial of its
  columns to every rank's copy of ``apart``: up to ``PAIR_ROWS`` (8) rows as
  tagged pairs (no flag round trip), past them as plain words under one
  flag a task (half the bytes).
* seam, 160 tasks (32 columns, every row): takes the ranks' partials of its
  columns (up to 8 rows by polling the tagged pairs themselves, past them
  by polling the ranks' flags and then loading the words), folds them,
  applies the post, stores ``res'`` (an output of the launch), publishes
  ``y`` as words under one flag (up to ``YP_ROWS`` rows also as tagged
  pairs, the router's), and puts its partial sums of ``y^2``, the 24 mixes
  and ``res'^2`` (``sp``). A launch from the attention output takes the
  partials of ``wob`` (``head.py``) in place of aput's.
* mix, a task a row: sums the 160 partials in task order and writes the
  FFN sublayer's pre / post / comb mixes (outputs of the launch, read by the
  next layer only).

The MoE input's norm (``rsqrt(mean(y^2) + eps)``) is the partials' sum in
task order; each consumer of ``y`` (``moe_input.py``) sums them itself.

A launch with the next layer's boundary (``tail``) ends with the same steps
on the MoE output instead of the attention output, so the next layer's
attention starts from its input:

* join, 160 tasks (32 columns, every row): the ranks' MoE partials folded,
  ``res'' = bf16(post' x + sum_i comb'[i, o] res'[i])`` with the FFN
  sublayer's mixes (which mix publishes in ``fmx``), the attention input's
  collapse ``y2`` with the FFN pre, and the partial sums of ``y2^2``, the
  next layer's 24 attention mixes and ``res''^2`` (``sp2``). A join task
  runs on its seam task's CTA and reads back that task's ``res'``.
* fmx (the next layer's front), a task a row: that layer's attention mixes
  from the join's partial sums, which the join also stores to global memory.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import arithmetic_fence, shared_store_i32_masked
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = gl.constexpr(dims.HC)
MIXES = gl.constexpr(dims.MIXES)

COLUMNS = gl.constexpr(32)  # columns of a seam task
# Partial sums a seam task puts a row: y^2, the 24 mixes, then res'^2.
SP = gl.constexpr(2 + MIXES)
SINKHORN_ITERS = gl.constexpr(20)
# Source ranks the peer regions hold (``layer.ffn_plan`` serves no larger
# group) and 16-row tiles of a launch at most (48 rows).
MAX_WORLD = gl.constexpr(4)
MAX_TILES = gl.constexpr(3)


def tasks(hidden: int) -> int:
    """Seam (and aput) tasks of a hidden row."""
    return hidden // int(COLUMNS)


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    t = tasks(hidden)
    return (
        # [source rank][H / 2] BF16 partial words a row, a tagged pair each
        ("apart", int(MAX_WORLD) * hidden // 2),
        # row 0: flag of rank r's task t at r * tasks + t (a launch from the
        # attention output: of 16-row tile i at i * MAX_WORLD * tasks + ..)
        ("aflag", int(MAX_WORLD) * t * int(MAX_TILES)),
        ("yw", hidden // 4),  # y as BF16 words a row
        ("yflag", t),  # row 0: a flag a seam task
        ("yp", hidden // 2),  # y as BF16 words a row, a tagged pair each (the router's)
        ("sp", t * int(SP)),  # [task][SP] FP32 partial sums a row
        # The FFN sublayer's mixes a row (pre, post, comb), for the join.
        ("fmx", int(MIXES)),
        ("yw2", hidden // 4),  # the join's y2 as BF16 words a row
        ("yflag2", t),  # row 0: a flag a join task
        ("sp2", t * int(SP)),  # the join's partial sums
        # A token-parallel exit's flags of a rows' owner (its first row): its
        # join, mix and xa tasks' (exit_layout).
        ("xdn", 256),
    )


PEERS = ("apart", "aflag")
FLAGS = ("aflag",)
# Up to PAIR_ROWS rows the attention partials travel as tagged pairs (no
# flag round trip); past them as words under a flag a task (half the bytes).
PAIR_ROWS = gl.constexpr(24)


@gluon.constexpr_function
def shared_local(rows, token_parallel=False):
    """Whether shd keeps the shared expert's partial on the rank (``sloc``)
    for the row-major down tasks (the expert-major down's dcb tasks) to add
    before they push theirs: the join and red receive mpart alone. Up to 8
    rows (not token parallel; ``rows`` a launch's or, token parallel, its
    owners') shd pushes it to every rank (``spart``) and the join adds it:
    the down tasks do not wait for shd, which runs past them."""
    return bool(token_parallel) or int(rows) > 8


# Up to YP_ROWS rows (``router.SPLIT_ROWS``) the seam also puts y as tagged
# pairs for the router.
YP_ROWS = gl.constexpr(16)


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    aput, seam, mix = placement(bases, ("aput", "seam", "mix"))
    t = tasks(hidden)
    return (
        Stage("aput", t, aput, writes=("apart", "aflag")),
        Stage(
            "seam",
            t,
            seam,
            reads=("apart", "aflag"),
            writes=("yw", "yflag", "sp", "yp"),
        ),
        Stage("mix", rows, mix, reads=("sp",), writes=("fmx",)),
    )


def tail_stages(
    bases: dict[str, int], rows: int, hidden: int, token_parallel: bool = False
) -> tuple[Stage, ...]:
    """Return the join stage of a launch with the next boundary.

    The join stage of a launch with the next layer's boundary (the next
    layer's front computes the mixes from its partials: :class:`MixOps`).
    """
    (join,) = placement(bases, ("join",))
    return (
        Stage(
            "join",
            tasks(hidden),
            join,
            reads=("mpart", "mflag")
            + (() if shared_local(rows, token_parallel) else ("spart", "sflag"))
            + ("fmx",),
            writes=("yw2", "yflag2", "sp2"),
        ),
    )


@aggregate
class MixOps:
    """The operands of a front's mix task (fmx).

    A front's mix task (fmx): the layer's attention mixes from the
    previous launch's join partials. The field names follow :class:`TailOps`.
    """

    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    pre_out: gl.tensor  # FP32 [R, 4]
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]
    mix_part: gl.tensor  # FP32 [R, H / 32, SP]


@aggregate
class SeamOps:
    """The seam's operands (global memory)."""

    attn_part: gl.tensor  # int32 words of this rank's BF16 partial [R, H / 2]
    res: gl.tensor  # BF16 residual [R, 4, H]
    post: gl.tensor  # FP32 [R, 4] the attention sublayer's post
    comb: gl.tensor  # FP32 [R, 4, 4] its comb, [input stream, output stream]
    pre: gl.tensor  # FP32 [R, 4] its pre (the FFN input's collapse)
    fn: gl.tensor  # FP32 [24, 4 H] the FFN mixes' projection
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    res_out: gl.tensor  # BF16 [R, 4, H] res'
    pre_out: gl.tensor  # FP32 [R, 4]
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]


@aggregate
class TailOps:
    """The join's operands: the next layer's attention boundary. The field
    names follow :class:`SeamOps` where the stages read them alike."""

    res: gl.tensor  # BF16 [R, 4, H] res' (the seam's res_out)
    fn: gl.tensor  # FP32 [24, 4 H] the next layer's attention mixes' projection
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    norm_w: gl.tensor  # BF16 [H] the next layer's attention norm
    res_out: gl.tensor  # BF16 [R, 4, H] res''
    pre_out: gl.tensor  # FP32 [R, 4] the next layer's attention mixes
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]
    x_out: gl.tensor  # BF16 [R, H] the next layer's attention input
    x8_out: gl.tensor  # E4M3 [R, H] its group-32 codes
    x8s_out: gl.tensor  # uint8 [R, H / 32] their UE8M0 exponents
    tap_out: gl.tensor  # BF16 [R, H] the joined streams' mean (a DSpark tap)
    # FP32 [R, H / 32, SP] the join's partial sums: the next front's mixes
    mix_part: gl.tensor


# Copy tasks a source rank of a token-parallel launch's exit (xex / xet):
# three peers' take 255 of the 256 CTAs.
EXIT_CHUNKS = gl.constexpr(85)


def _raises(p, name) -> bool:
    """Whether stage ``name``'s tasks raise ``xdn`` flags in plan ``p``: every
    boundary stage's with ``xex``, the join's with ``xet`` (the tap), xa's
    with ``xey`` (the input alone)."""
    if not p.has_stage(name):
        return False
    if p.has_stage("xex"):
        return True
    return (name == "join" and p.has_stage("xet")) or (
        name == "xa" and p.has_stage("xey")
    )


def exit_layout(p) -> tuple[int, int, int, int]:
    """``(join, mix, xa, per)`` of plan ``p`` with an exit (xex / xet / xey):
    the first ``xdn`` flag of each stage's tasks a row's owner raises (-1:
    none), and the flags an owner raises (on its first row)."""
    own = p.with_rows(p.rows // p.world)
    n = 0
    out = []
    for name in ("join", "mix", "xa"):
        if _raises(p, name):
            out.append(n)
            n += own.stage(name).tasks
        else:
            out.append(-1)
    return (out[0], out[1], out[2], n)


@gluon.constexpr_function
def exit_slots(plan):
    """:func:`exit_layout` of ``plan`` (the JIT scanner refuses a call to a
    plain helper)."""
    p = plan.plan
    own = p.with_rows(p.rows // p.world)
    n = 0
    out = []
    for name in ("join", "mix", "xa"):
        raises = p.has_stage(name) and (
            p.has_stage("xex")
            or (name == "join" and p.has_stage("xet"))
            or (name == "xa" and p.has_stage("xey"))
        )
        if raises:
            out.append(n)
            n += own.stage(name).tasks
        else:
            out.append(-1)
    return (out[0], out[1], out[2], n)


@gluon.constexpr_function
def _exit_slot(plan, stage):
    """``stage``'s first ``xdn`` flag (-1: its tasks raise none); ``plan``
    is the owner's (its per-row stages' tasks)."""
    own = plan.plan
    if not (own.has_stage("xex") or own.has_stage("xet") or own.has_stage("xey")):
        return -1
    p = own
    n = 0
    for name in ("join", "mix", "xa"):
        raises = p.has_stage(name) and (
            p.has_stage("xex")
            or (name == "join" and p.has_stage("xet"))
            or (name == "xa" and p.has_stage("xey"))
        )
        if raises:
            if name == stage:
                return n
            n += own.stage(name).tasks
    return -1


@gluon.constexpr_function
def out_cache(plan, cache=""):
    """The boundary stores' cache modifier: written through with an exit
    (its copies read the owner's memory past the caches), else ``cache``."""
    p = plan.plan
    exits = p.has_stage("xex") or p.has_stage("xet") or p.has_stage("xey")
    return ".wt" if exits else cache


@gluon.jit
def exit_flag(mb, STAGE: gl.constexpr, task, back=0):
    """With an exit in the plan, raise task ``task``'s ``xdn`` flag of its
    rows' owner on every rank, once its stores are in (``raise_flag_peers``
    waits for them): ``mb`` is ``back`` pairs past the owner's first row."""
    SLOT: gl.constexpr = _exit_slot(mb.plan, STAGE)
    if SLOT >= 0:
        mb.raise_flag_peers("xdn", SLOT + task - back)


@gluon.jit
def _chunk_load(mb, t, RB: gl.constexpr, p, c, RANK: gl.constexpr, CH: gl.constexpr):
    """Issue the loads of chunk ``c`` of ``CH`` of rank ``p``'s rows of the
    per-row tensor ``t`` (``RB`` bytes a row; ``t`` points at this rank's
    first row) from ``p``'s copy, past the caches: ``(words, local base,
    word index, mask)`` for :func:`_chunk_store`."""
    O: gl.constexpr = schedule.owner_rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    L: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    STEP: gl.constexpr = 4 * 64 * NW
    NWORD: gl.constexpr = O * RB // 4
    S: gl.constexpr = (NWORD + CH - 1) // CH
    gl.static_assert(S <= STEP, "an exit chunk is one load a lane")
    dst = t.to(gl.pointer_type(gl.uint8), bitcast=True) + (p - RANK) * (O * RB)
    src = mb.peers.translate(dst, p)
    w0 = c * S
    i = w0 + gl.arange(0, STEP, L)
    live = (i < w0 + S) & (i < NWORD)
    v = cdna4.buffer_load(
        src.to(gl.pointer_type(gl.int32), bitcast=True),
        i,
        mask=live,
        other=0,
        cache=".cv",
    )
    return v, dst.to(gl.pointer_type(gl.int32), bitcast=True), i, live


@gluon.jit
def _chunk_store(got):
    v, d32, i, live = got
    cdna4.buffer_store(v, d32, i, mask=live)


@gluon.jit
def xex_stage(mb, task, tops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of a token-parallel exit: once a peer's rows' stages
    raised their ``xdn`` flags, copy a chunk of its rows of the boundary's
    tensors (``xex``: every one; ``xet``: the tap) into this rank's, so the
    launch ends with every row's (``tops`` points at this rank's first
    row). Every tensor's loads issue before the stores: one round trip."""
    mb.stamp(STAGE, trace.START)
    O: gl.constexpr = schedule.owner_rows(mb.plan)
    CH: gl.constexpr = EXIT_CHUNKS
    k = task // CH
    c = task % CH
    p = k + (k >= RANK).to(gl.int32)
    SLOTS: gl.constexpr = exit_slots(mb.plan)
    PER: gl.constexpr = SLOTS[3]
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    f = gl.arange(0, triton.next_power_of_2(PER), lanes)
    mb.poll_flags("xdn", mb.row_offset(p * O) + gl.minimum(f, PER - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if STAGE == "xey":
        # The last launch's final norm output alone (the LM head's input).
        x = _chunk_load(mb, tops.x_out, 2 * H, p, c, RANK, CH)
        _chunk_store(x)
    else:
        tap = _chunk_load(mb, tops.tap_out, 2 * H, p, c, RANK, CH)
        _chunk_store(tap)
    if STAGE == "xex":
        res = _chunk_load(mb, tops.res_out, 8 * H, p, c, RANK, CH)
        pre = _chunk_load(mb, tops.pre_out, 16, p, c, RANK, CH)
        post = _chunk_load(mb, tops.post_out, 16, p, c, RANK, CH)
        comb = _chunk_load(mb, tops.comb_out, 64, p, c, RANK, CH)
        x8 = _chunk_load(mb, tops.x8_out, H, p, c, RANK, CH)
        x8s = _chunk_load(mb, tops.x8s_out, H // 32, p, c, RANK, CH)
        mix = _chunk_load(mb, tops.mix_part, (H // COLUMNS) * SP * 4, p, c, RANK, CH)
        if schedule.has_stage(mb.plan, "xa"):
            x = _chunk_load(mb, tops.x_out, 2 * H, p, c, RANK, CH)
            _chunk_store(x)
        _chunk_store(res)
        _chunk_store(pre)
        _chunk_store(post)
        _chunk_store(comb)
        _chunk_store(x8)
        _chunk_store(x8s)
        _chunk_store(mix)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _cols_layout(num_warps, rp=64):
    """``[RP, 32]``: 8 consecutive columns a lane, 4 lanes a row; up to 32
    rows 2 columns a lane, 16 lanes a row (a wave 4 rows: the wider layout
    spans 128 rows, so every wave held and computed each row 4 to 32 times
    over)."""
    if int(rp) <= 32:
        return gl.BlockedLayout([1, 2], [4, 16], [num_warps, 1], [1, 0])
    return gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _mix_layout(num_warps):
    """``[RP, 32 partials, 32 columns]`` for the mixes' broadcast products."""
    return gl.BlockedLayout([1, 1, 8], [1, 16, 4], [num_warps, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _words_layout(num_warps, rp=64):
    """``[RP, 16]`` words: 4 consecutive words (8 columns) a lane; up to 32
    rows a word a lane (:func:`_cols_layout`'s columns)."""
    if int(rp) <= 32:
        return gl.BlockedLayout([1, 1], [4, 16], [num_warps, 1], [1, 0])
    return gl.BlockedLayout([1, 4], [16, 4], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _pairs_layout(num_warps, rp=64):
    """``[RP, 16, 2]`` column pairs, a pair a lane (:func:`_words_layout`'s
    lanes)."""
    if int(rp) <= 32:
        return gl.BlockedLayout([1, 1, 2], [4, 16, 1], [num_warps, 1, 1], [2, 1, 0])
    return gl.BlockedLayout([1, 1, 2], [16, 4, 1], [num_warps, 1, 1], [2, 1, 0])


@gluon.jit
def _words_to_cols(words, LAYOUT_ROWS: gl.constexpr = 64):
    """BF16 pair words ``[RP, 16]`` as FP32 ``[RP, 32]`` in column order (in
    the layout of ``LAYOUT_ROWS`` rows)."""
    lo = (words << 16).to(gl.float32, bitcast=True)
    hi = (words & -65536).to(gl.float32, bitcast=True)
    RP: gl.constexpr = words.shape[0]
    cols = gl.reshape(gl.join(lo, hi), [RP, 32])
    return gl.convert_layout(cols, _cols_layout(gl.num_warps(), LAYOUT_ROWS))


@gluon.jit
def _cols_to_words(values, LAYOUT_ROWS: gl.constexpr = 0):
    """FP32 ``[RP, 32]`` rounded to BF16, as pair words ``[RP, 16]`` (in the
    layouts of ``LAYOUT_ROWS`` rows if given, else of ``RP``)."""
    RP: gl.constexpr = values.shape[0]
    LR: gl.constexpr = LAYOUT_ROWS if LAYOUT_ROWS else RP
    pairs: gl.constexpr = _pairs_layout(gl.num_warps(), LR)
    v = gl.convert_layout(gl.reshape(values.to(gl.bfloat16), [RP, 16, 2]), pairs)
    lo, hi = gl.split(v)
    word = lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    word = word | (hi.to(gl.int16, bitcast=True).to(gl.int32) << 16)
    return gl.convert_layout(word, _words_layout(gl.num_warps(), LR))


@gluon.jit
def aput_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of aput: 32 columns of this rank's partial.

    Words ``16 task ..`` of every row's partial go to every rank's ``apart``
    (source ``RANK``): up to ``PAIR_ROWS`` rows as tagged pairs, which the
    seam polls themselves (no flag); past them as plain words, then flag
    ``RANK * tasks + task`` of ``aflag`` on every rank.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    layout: gl.constexpr = _words_layout(gl.num_warps(), RP)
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
        at = (2 * mb.row_offset(r) + RANK * (H // 2))[:, None] + (task * 16 + c)[
            None, :
        ]
        for p in gl.static_range(W):
            mb.store_words_peer("apart", p, at, words, mask=live)
        mb.raise_flag_peers("aflag", RANK * T + task)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _mix_source(join, region):
    """The region a seam task polls its mixes from ("" for none)."""
    return "fmx" if join else region


@gluon.jit
def seam_inputs(
    mb, task, ops, H: gl.constexpr, JOIN: gl.constexpr, MIX_REGION: gl.constexpr
):
    """The loads of :func:`seam_stage` that wait for nothing of the stage's
    inputs: the residual streams, the mixes and the mix weights of task
    ``task``'s columns. A CTA can issue them before its earlier tasks."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    cl: gl.constexpr = _cols_layout(gl.num_warps(), RP)
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    # The inputs of global memory load first: the residual streams, the
    # mixes and the FFN mixes' weights of these columns.
    res = ()
    for s in gl.static_range(HC):
        # The join reads back its seam task's res' (this CTA's stores) past L1.
        res += (
            cdna4.buffer_load(
                ops.res,
                (r * (HC * H) + s * H)[:, None] + c[None, :],
                mask=live,
                cache=".cv" if JOIN else "",
            ).to(gl.float32),
        )
    rc = gl.minimum(r, R - 1)
    post = ()
    pre = ()
    comb = ()
    MX: gl.constexpr = _mix_source(JOIN, MIX_REGION)
    if MX != "":
        # The mixes a row: pre, post, then comb ([input stream, output stream]).
        k = gl.arange(0, 32, gl.SliceLayout(0, cl))[None, :]
        got = mb.poll(MX, mb.row_offset(rc)[:, None] + gl.minimum(k, MIXES - 1)).to(
            gl.float32, bitcast=True
        )
        for s in gl.static_range(HC):
            pre += (gl.sum(gl.where(k == s, got, 0.0), axis=1)[:, None],)
            post += (gl.sum(gl.where(k == HC + s, got, 0.0), axis=1)[:, None],)
        for j in gl.static_range(HC * HC):
            comb += (gl.sum(gl.where(k == 2 * HC + j, got, 0.0), axis=1)[:, None],)
    else:
        for s in gl.static_range(HC):
            post += (gl.load(ops.post + rc * HC + s)[:, None],)
            pre += (gl.load(ops.pre + rc * HC + s)[:, None],)
        for j in gl.static_range(HC * HC):
            comb += (gl.load(ops.comb + rc * (HC * HC) + j)[:, None],)
    fn = load_fn(ops.fn, task, H)
    return res, post, pre, comb, fn


@gluon.jit
def _lds_address(descriptor):
    """The LDS address of a shared-memory allocation (an empty asm: Gluon
    exposes none; the allocation stays an operand, which keeps it alive)."""
    return gl.inline_asm("", "=s,0", (descriptor,), gl.int32, is_pure=False)


@gluon.jit
def join_stash(mb):
    """LDS for a join task's inputs that wait for nothing past the seam: its
    streams (``[HC RP, 32]``), the mixes' weights (``[HC 32, 32]``) and the
    norm weight (``[32]``) of its columns. :func:`stash_store` fills it
    from :func:`stash_load`'s loads before the CTA's down task puts its
    partials: a load past those puts would wait for them (gfx950 counts
    stores in vmcnt), and the join then loads none."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    sl2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    sl1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    return (
        gl.allocate_shared_memory(gl.float32, [HC * RP, COLUMNS], sl2),
        gl.allocate_shared_memory(gl.float32, [HC * 32, COLUMNS], sl2),
        gl.allocate_shared_memory(gl.float32, [COLUMNS], sl1),
    )


@gluon.jit
def stash_load(mb, task, ops, H: gl.constexpr, live):
    """Issue the loads of :func:`join_stash`'s inputs of join task ``task``
    (none waits here), a few values a thread."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    T: gl.constexpr = H // COLUMNS
    t = gl.minimum(task, T - 1)
    xl: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [gl.num_warps(), 1], [1, 0])
    i = gl.arange(0, HC * RP, gl.SliceLayout(1, xl))[:, None]
    c = t * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, xl))[None, :]
    r = i % RP
    res = cdna4.buffer_load(
        ops.res, r * (HC * H) + i // RP * H + c, mask=(r < R) & live, cache=".cv"
    )
    j = gl.arange(0, HC * 32, gl.SliceLayout(1, xl))[:, None]
    fj = j % 32
    fn = gl.load(
        ops.fn
        + gl.minimum(gl.maximum(fj - 1, 0), MIXES - 1) * (HC * H)
        + j // 32 * H
        + c,
        mask=(fj >= 1) & (fj <= MIXES) & live,
        other=0.0,
    )
    nl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    nw = gl.load(ops.norm_w + t * COLUMNS + gl.arange(0, COLUMNS, nl))
    return res, fn, nw


@gluon.jit
def stash_store(stash, loaded):
    """:func:`stash_load`'s values into :func:`join_stash`'s LDS."""
    res, fn, nw = loaded
    stash[0].store(res.to(gl.float32))
    stash[1].store(fn.to(gl.float32))
    stash[2].store(nw.to(gl.float32))


@gluon.jit
def seam_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    STAGE: gl.constexpr,
    JOIN: gl.constexpr,
    RES_CACHE: gl.constexpr,
    MIX_REGION: gl.constexpr,
    inputs=None,
    stash=None,
):
    """Task ``task`` of seam: columns ``32 task ..`` of every row. With
    ``JOIN`` (``ops`` a :class:`TailOps`), the task of join: the MoE
    partials, the FFN sublayer's mixes and the join's regions. ``RES_CACHE``
    is the streams' store policy (``.wt`` when the launch reads them back:
    an Engram write in its tail). A seam polls the attention mixes from
    region ``MIX_REGION`` (the launch's front computes them), or with ""
    loads them from ``ops``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    cl: gl.constexpr = _cols_layout(gl.num_warps(), RP)
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    # fold_plan's launch: a join, but no xa (an Engram tail, whose exa writes
    # the next input, is not one; an entry's exa is the launch's own input).
    FOLD: gl.constexpr = (
        JOIN
        and not schedule.has_stage(mb.plan, "xa")
        and not schedule.has_stage(mb.plan, "egg")
    )
    # A join with a stash (join_stash) loads nothing past the CTA's down
    # task's puts: its inputs from LDS, its mixes with the partials.
    STASH: gl.constexpr = stash is not None
    # (a [n, ., .] view indexes by its first dim: the layout of a [., .])
    sl3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    if STASH:
        gl.static_assert(JOIN, "a stash is the join's")
        gl.barrier()
        norm_w = stash[2].load(gl.SliceLayout(0, cl))
        res3 = stash[0].reinterpret(gl.float32, [HC, RP, COLUMNS], sl3)
        fn3 = stash[1].reinterpret(gl.float32, [HC, 32, COLUMNS], sl3)
        ml0: gl.constexpr = _mix_layout(gl.num_warps())
        res = ()
        fn = ()
        for s in gl.static_range(HC):
            res += (res3.index(s).load(cl),)
            fn += (fn3.index(s).load(gl.SliceLayout(0, ml0)),)
    else:
        if FOLD:
            norm_w = gl.load(ops.norm_w + c).to(gl.float32)
        if inputs is None:
            res, post, pre, comb, fn = seam_inputs(mb, task, ops, H, JOIN, MIX_REGION)
        else:
            res, post, pre, comb, fn = inputs
        fn = load_fn(ops.fn, task, H)
    PART: gl.constexpr = "mpart" if JOIN else "apart"
    YW: gl.constexpr = "yw2" if JOIN else "yw"
    YFLAG: gl.constexpr = "yflag2" if JOIN else "yflag"
    SPR: gl.constexpr = "sp2" if JOIN else "sp"
    if JOIN and R > PAIR_ROWS:
        # A flag covers 64 columns (experts.DOWN_N) of one row; a down task
        # raises one for each 64 of its columns.
        jl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [16, 4], [gl.num_warps(), 1], [1, 0]
        )
        fr = gl.arange(0, RP, gl.SliceLayout(1, jl))[:, None]
        fs = gl.arange(0, W, gl.SliceLayout(0, jl))[None, :]
        mb.poll_flags("mflag", mb.row_offset(fr) + fs * (H // 64) + task // 2)
        if not shared_local(R, schedule.token_parallel(mb.plan)):
            # A flag a shd task (64 columns).
            mb.poll_flags("sflag", fs * (H // 64) + task // 2 + fr * 0)
    elif R > PAIR_ROWS:
        # Every rank's flag (of every 16-row tile: wob's tasks take a tile).
        TL: gl.constexpr = (R + 15) // 16 if schedule.has_stage(mb.plan, "wob") else 1
        TP: gl.constexpr = triton.next_power_of_2(TL * W)
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        f = gl.minimum(gl.arange(0, TP, fl), TL * W - 1)
        mb.poll_flags("aflag", f // W * (MAX_WORLD * T) + f % W * T + task)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wl: gl.constexpr = _words_layout(gl.num_warps(), RP)
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    total = gl.zeros([RP, COLUMNS], gl.float32, cl)
    if R <= PAIR_ROWS:
        # The ranks' partials as tagged pairs (the join's: the routed and the
        # shared expert's): the poll returns them. One pair a thread ([W,
        # RP, 16] flat; the words layout would hold each 16 times, every lane
        # spinning on the peers' lines), then through LDS into the words
        # layout.
        N: gl.constexpr = W * RP * 16
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        f = gl.arange(0, N, fl)
        SPARTS: gl.constexpr = JOIN and not shared_local(
            R, schedule.token_parallel(mb.plan)
        )
        sl2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        parts_smem = gl.allocate_shared_memory(gl.int32, [W * RP, 16], sl2)
        if SPARTS:
            sparts_smem = gl.allocate_shared_memory(gl.int32, [W * RP, 16], sl2)
        if STASH:
            gl.static_assert(W * 16 == 64, "a wave a row of every rank's pairs")
            # A wave a row, wave w row (w + R) % RP: past R rows the first
            # waves hold padding and poll nothing, so wave 0 (which put the
            # CTA's down partials) waits for none of its puts. The mixes
            # come in the same round trip.
            prow = (f // 64 + R) % RP
            pw = f // 16 % W
            pc = f % 16
            spin = (prow < R).to(gl.int32)
            # The mixes a pair a thread, every pair on two threads (one of
            # them on a polling wave).
            gl.static_assert(2 * RP * 32 == N, "the mixes twice over the threads")
            m = f % (RP * 32)
            pat = (
                mb.row_offset(gl.minimum(prow, R - 1)) + pw * (H // 2) + task * 16 + pc
            )
            mat = mb.row_offset(gl.minimum(m // 32, R - 1)) + gl.minimum(
                m % 32, MIXES - 1
            )
            if SPARTS:
                # The shared expert's partials in the same round trip.
                flat, sflat, mflat = mb.poll_many_waves(
                    (PART, "spart", "fmx"), (pat, pat, mat), spin
                )
                shared_store_i32_masked(
                    _lds_address(sparts_smem), (pw * RP + prow) * 16 + pc, sflat, spin
                )
            else:
                flat, mflat = mb.poll_many_waves((PART, "fmx"), (pat, mat), spin)
            shared_store_i32_masked(
                _lds_address(parts_smem), (pw * RP + prow) * 16 + pc, flat, spin
            )
            mix_smem = gl.allocate_shared_memory(gl.int32, [RP, 32], sl2)
            shared_store_i32_masked(_lds_address(mix_smem), m, mflat, spin)
        else:
            at = (
                mb.row_offset(f // 16 % RP)
                + f // (RP * 16) * (H // 2)
                + task * 16
                + f % 16
            )
            if SPARTS:
                flat, sflat = mb.poll_many(("mpart", "spart"), (at, at))
                sparts_smem.store(gl.reshape(sflat, [W * RP, 16]))
            else:
                flat = mb.poll(PART, at)
            parts_smem.store(gl.reshape(flat, [W * RP, 16]))
        parts_smem = parts_smem.reinterpret(gl.int32, [W, RP, 16], sl2)
        if SPARTS:
            sparts_smem = sparts_smem.reinterpret(gl.int32, [W, RP, 16], sl2)
        gl.barrier()
        if STASH:
            got = mix_smem.load(cl).to(gl.float32, bitcast=True)
            k = gl.arange(0, 32, gl.SliceLayout(0, cl))[None, :]
            pre = ()
            post = ()
            comb = ()
            for s in gl.static_range(HC):
                pre += (gl.sum(gl.where(k == s, got, 0.0), axis=1)[:, None],)
                post += (gl.sum(gl.where(k == HC + s, got, 0.0), axis=1)[:, None],)
            for j in gl.static_range(HC * HC):
                comb += (gl.sum(gl.where(k == 2 * HC + j, got, 0.0), axis=1)[:, None],)
        parts = ()
        sparts = ()
        for p in gl.static_range(W):
            parts += (parts_smem.index(p).load(wl),)
            if SPARTS:
                sparts += (sparts_smem.index(p).load(wl),)
        mb.stamp(STAGE, trace.COMPUTED)
    for p in gl.static_range(W):
        if R > PAIR_ROWS:
            at = (2 * mb.row_offset(wr) + p * (H // 2))[:, None] + (task * 16 + wc)[
                None, :
            ]
            got = _words_to_cols(mb.load_words(PART, at), RP)
        else:
            got = _words_to_cols(parts[p], RP)
        if JOIN and not shared_local(R, schedule.token_parallel(mb.plan)):
            # The rank's routed and shared partials added and rounded.
            if R > PAIR_ROWS:
                shared_got = _words_to_cols(mb.load_words("spart", at), RP)
            else:
                shared_got = _words_to_cols(sparts[p], RP)
            got = (got + shared_got).to(gl.bfloat16).to(gl.float32)
        # Rank order 0, 1, .. from +0.0, as the regular path's fold.
        total += got
    a = total.to(gl.bfloat16).to(gl.float32)
    # res'[o] = post[o] * a, then an FMA a input stream (mhc_post).
    outs = ()
    for o in gl.static_range(HC):
        v = post[o] * a
        for i in gl.static_range(HC):
            v = gl.fma(comb[i * HC + o], res[i], v)
        outs += (v.to(gl.bfloat16).to(gl.float32),)
    # A seam's y as tagged pairs first: the router polls them (the streams'
    # stores and the sums follow).
    YP_EARLY: gl.constexpr = (not JOIN) and (R <= YP_ROWS)
    y = None
    if YP_EARLY:
        y = _collapse(outs, pre)
        wl0: gl.constexpr = _words_layout(gl.num_warps(), RP)
        wr0 = gl.arange(0, RP, gl.SliceLayout(1, wl0))
        wc0 = gl.arange(0, 16, gl.SliceLayout(0, wl0))
        mb.put(
            "yp",
            mb.row_offset(wr0)[:, None] + (task * 16 + wc0)[None, :],
            _cols_to_words(y),
            mask=(wr0 < R)[:, None],
        )
    for o in gl.static_range(HC):
        cdna4.buffer_store(
            outs[o].to(gl.bfloat16),
            ops.res_out,
            (r * (HC * H) + o * H)[:, None] + c[None, :],
            mask=live,
            cache=out_cache(mb.plan, RES_CACHE) if JOIN else RES_CACHE,
        )
    if JOIN:
        # The next layer's input tap: the streams' mean (FP32 sum, rounded).
        tap = (((outs[0] + outs[1]) + outs[2]) + outs[3]) * 0.25
        cdna4.buffer_store(
            tap.to(gl.bfloat16),
            ops.tap_out,
            (r * H)[:, None] + c[None, :],
            mask=live,
            cache=out_cache(mb.plan),
        )
    # A fold_plan join's y, flag and sums have no reader in the launch (no
    # xa; an Engram tail's egg waits on the flag).
    MAILBOX: gl.constexpr = not FOLD or schedule.has_stage(mb.plan, "egg")
    y = publish(
        mb,
        task,
        outs,
        pre,
        fn,
        YW,
        YFLAG,
        SPR,
        ops.mix_part if JOIN else None,
        MAILBOX,
        y,
    )
    if FOLD:
        # No xa (fold_plan): the next layer's input codes of y w and y w
        # itself (an indexer's head weights and a compressor read it), its
        # rows' rsqrt applied by that layer's qkv, iqw and cpj (fmx's rsx); a
        # task's columns are a group of 32.
        xv = (y * norm_w[None, :]).to(gl.bfloat16)
        codes, exponent = quantize_e4m3(xv.to(gl.float32))
        cdna4.buffer_store(
            xv,
            ops.x_out,
            (r * H)[:, None] + c[None, :],
            mask=live,
            cache=out_cache(mb.plan),
        )
        cdna4.buffer_store(
            codes,
            ops.x8_out,
            (r * H)[:, None] + c[None, :],
            mask=live,
            cache=out_cache(mb.plan),
        )
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            ops.x8s_out,
            r * (H // 32) + task,
            mask=r < R,
            cache=out_cache(mb.plan),
        )
        if schedule.token_parallel(mb.plan):
            # The rows' owner: the codes to every rank's xg (this launch's
            # copy) for the next launch's qkv; no flag (that launch's start
            # flags follow this launch's end).
            xg = (mb.scratch + mb._base("xg")).to(
                gl.pointer_type(gl.uint8), bitcast=True
            )
            for p in gl.static_range(schedule.world(mb.plan)):
                xp = mb.peers.translate(xg, p)
                cdna4.buffer_store(
                    codes.to(gl.uint8, bitcast=True),
                    xp,
                    (8 * mb.row_offset(r))[:, None] + c[None, :],
                    mask=live,
                )
                cdna4.buffer_store(
                    exponent.to(gl.uint8),
                    xp,
                    8 * mb.row_offset(r) + H + task,
                    mask=r < R,
                )
                cdna4.buffer_store(
                    xv,
                    xp.to(gl.pointer_type(gl.bfloat16), bitcast=True),
                    ((8 * mb.row_offset(r) + H + H // 32) // 2)[:, None] + c[None, :],
                    mask=live,
                )
    if JOIN:
        exit_flag(mb, STAGE, task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def load_fn(fn_ptr, task, H: gl.constexpr):
    """Load the mixes' weights of a seam task's columns.

    The mixes' weights of seam task ``task``'s columns, a ``[partial,
    column]`` tile a stream: partial ``1 + j`` is mix ``j`` (0 and ``SP - 1``
    are the squares).
    """
    ml: gl.constexpr = _mix_layout(gl.num_warps())
    wj = gl.arange(0, 32, gl.SliceLayout(1, gl.SliceLayout(0, ml)))
    wc = task * COLUMNS + gl.arange(
        0, COLUMNS, gl.SliceLayout(0, gl.SliceLayout(0, ml))
    )
    wmix = (wj >= 1) & (wj <= MIXES)
    fn = ()
    for s in gl.static_range(HC):
        fn += (
            gl.load(
                fn_ptr
                + (gl.minimum(gl.maximum(wj - 1, 0), MIXES - 1) * (HC * H) + s * H)[
                    :, None
                ]
                + wc[None, :],
                mask=wmix[:, None],
                other=0.0,
            ),
        )
    return fn


@gluon.jit
def _collapse(outs, pre):
    """y = bf16(sum_s pre[s] res'[s]) (mhc_apply_pre's accumulation)."""
    acc = gl.zeros(outs[0].shape, gl.float32, outs[0].type.layout)
    for s in gl.static_range(HC):
        # mhc_apply_pre rounds each product before it adds it.
        acc += arithmetic_fence(pre[s] * outs[s])
    return acc.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def publish(
    mb,
    task,
    outs,
    pre,
    fn,
    YW: gl.constexpr,
    YFLAG: gl.constexpr,
    SPR: gl.constexpr,
    part_out,
    MAILBOX: gl.constexpr = True,
    y_given=None,
    WIDE: gl.constexpr = False,
):
    """Publish a seam task's collapse and partial sums.

    Seam task ``task``'s collapse of the streams ``outs`` (``[RP, 32]``
    each in :func:`_cols_layout`) with the mixes ``pre``: ``y`` as words
    under the task's flag (``YW``, ``YFLAG``), and the partial sums of
    ``y^2``, the 24 mixes (``fn``, from :func:`load_fn`) and the streams'
    squares (``SPR``), with ``part_out`` also to FP32 ``[R, T, SP]`` in
    global memory (the next launch's mixes).
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    # WIDE: the widest layouts whatever the rows (the entry's streams).
    LR: gl.constexpr = 64 if WIDE else RP
    cl: gl.constexpr = _cols_layout(gl.num_warps(), LR)
    ml: gl.constexpr = _mix_layout(gl.num_warps())
    wl: gl.constexpr = _words_layout(gl.num_warps(), LR)
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    if y_given is None:
        y = _collapse(outs, pre)
    else:
        y = y_given
    if (YW == "yw") & (R <= YP_ROWS) & (y_given is None):
        # y as tagged pairs too: the router polls them (first: the
        # router is on the layer's path, the sums' norm is not).
        mb.put(
            "yp",
            mb.row_offset(wr)[:, None] + (task * 16 + wc)[None, :],
            _cols_to_words(y, LR),
            mask=(wr < R)[:, None],
        )
    # Partial sums: y^2, the 24 mixes and res'^2, one [RP, 32] tile
    # (partial k of row r). y^2 (the norm's input) and y under its flag go
    # first: the router and xq wait on them, not on the mixes' products.
    pk = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, ml)))[None, :]
    yy = gl.convert_layout(
        gl.sum(y * y, axis=1), gl.SliceLayout(1, gl.SliceLayout(2, ml))
    )
    pr = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, ml)))[:, None]
    if MAILBOX:
        p1 = gl.arange(0, RP, yy.type.layout)
        mb.put(SPR, mb.row_offset(p1) + task * SP, yy, mask=p1 < R)
        mb.store_words(
            YW,
            (2 * mb.row_offset(wr))[:, None] + (task * 16 + wc)[None, :],
            _cols_to_words(y, LR),
            mask=(wr < R)[:, None],
        )
        mb.raise_flag(YFLAG, task)
    # The streams and their squares into the mixes' layouts in one LDS pass
    # (one barrier, not two a tensor).
    sq = gl.zeros([RP], gl.float32, gl.SliceLayout(1, cl))
    for s in gl.static_range(HC):
        sq += gl.sum(outs[s] * outs[s], axis=1)
    # (a [n, ., .] buffer indexes by its first dim: the layout of a [., .])
    sl2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    o_smem = gl.allocate_shared_memory(gl.float32, [HC, RP, 32], sl2)
    v_smem = gl.allocate_shared_memory(
        gl.float32, [RP], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    for s in gl.static_range(HC):
        o_smem.index(s).store(outs[s])
    v_smem.store(sq)
    gl.barrier()
    sums = gl.zeros([RP, 32], gl.float32, gl.SliceLayout(2, ml))
    for s in gl.static_range(HC):
        o3 = o_smem.index(s).load(gl.SliceLayout(1, ml))
        sums += gl.sum(o3[:, None, :] * fn[s][None, :, :], axis=2)
    sq = v_smem.load(gl.SliceLayout(1, gl.SliceLayout(2, ml)))
    sums = gl.where(pk == 0, yy[:, None], sums)
    sums = gl.where(pk == SP - 1, sq[:, None], sums)
    if MAILBOX:
        mb.put(
            SPR,
            mb.row_offset(pr) + task * SP + pk,
            sums,
            mask=(pr < R) & (pk >= 1) & (pk < SP),
        )
    if part_out is not None:
        T: gl.constexpr = schedule.dims(mb.plan).hidden // COLUMNS
        gl.store(
            part_out + (pr * T + task) * SP + pk,
            sums,
            mask=(pr < R) & (pk < SP),
            cache_modifier=out_cache(mb.plan),
        )
    return y


@gluon.jit
def quantize_e4m3(x):
    """Group-32 E4M3 codes and UE8M0 exponents of FP32 ``x [G, 32]``
    (BF16 values), rounded as ``gluon_quantize_fp8_group32_ue8m0_gfx950``."""
    amax = gl.maximum(gl.max(gl.abs(x), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    return (x * inverse[:, None]).to(gl.float8e4nv), exponent


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def mix_stage(
    mb,
    row,
    ops,
    H: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    STAGE: gl.constexpr,
    SPR: gl.constexpr,
    PUBLISH: gl.constexpr,
    GLOBAL: gl.constexpr,
):
    """The mix task of row ``row`` (``mb`` is the row's view): the FFN
    sublayer's pre / post / comb mixes of ``res'`` (also in region
    ``PUBLISH`` unless "": ``fmx`` for the join, ``amx`` for the seam of a
    launch with the front). With ``GLOBAL`` (a front's fmx, :class:`MixOps`)
    it reads the join's partial sums from global memory: the layer's
    attention mixes of ``res''``."""
    mb.stamp(STAGE, trace.START)
    T: gl.constexpr = H // COLUMNS
    # [T, 32]: a task's partials a row of the tile, SP of 32 used.
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [gl.num_warps(), 1], [1, 0])
    TP: gl.constexpr = triton.next_power_of_2(T)
    # Every thread holds the 32 sums (the extraction stays in registers); a
    # lane holds one entry of the 4x4 tiles, so an element-wise step is one
    # instruction a wave and the Sinkhorn steps' sums are lane reductions.
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [gl.num_warps(), 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([32], [64], [gl.num_warps()], [0])
    rr = gl.arange(0, 4, gl.SliceLayout(1, ml))[:, None]
    cc = gl.arange(0, 4, gl.SliceLayout(0, ml))[None, :]
    one = rr * 4 + cc
    # The weights load before the poll.
    scale0 = gl.load(ops.hc_scale)
    scale1 = gl.load(ops.hc_scale + 1)
    scale2 = gl.load(ops.hc_scale + 2)
    head_base = gl.load(ops.hc_base + one, mask=rr < 2, other=0.0)
    comb_base = gl.load(ops.hc_base + 8 + one)
    t = gl.arange(0, TP, gl.SliceLayout(1, pl))
    k = gl.arange(0, 32, gl.SliceLayout(0, pl))
    kk = gl.minimum(k, SP - 1)
    tt = gl.minimum(t, T - 1)
    if GLOBAL:
        # The previous launch's join wrote them (``ops.mix_part``).
        got = gl.load(ops.mix_part + (row * T + tt[:, None]) * SP + kk[None, :])
    else:
        got = mb.poll(SPR, tt[:, None] * SP + kk[None, :]).to(gl.float32, bitcast=True)
    got = gl.where((t < T)[:, None], got, 0.0)
    mb.stamp(STAGE, trace.READY)
    # Task order sums (the plan's partials are summed over tasks).
    sums = gl.sum(got, axis=0)  # [32]
    sums = gl.convert_layout(sums, rl)
    i = gl.arange(0, 32, rl)
    if schedule.writes(mb.plan, STAGE, "rsx"):
        # The row's rsqrt mean square of y2 (partial 0) for qkv: the join
        # left the input unnormalized (fold_plan).
        y2 = gl.sum(gl.where(i == 0, sums, 0.0), axis=0)
        rsx = gl.zeros([32], gl.float32, rl) + gl.rsqrt(y2 / H + RMS_EPS)
        if schedule.token_parallel(mb.plan):
            # The row's owner: to every rank's qkv.
            for p in gl.static_range(schedule.world(mb.plan)):
                mb.put_peer("rsxp", p, i * 0, rsx, mask=i == 0)
        else:
            mb.put("rsx", i * 0, rsx, mask=i == 0)
    sq = gl.sum(gl.where(i == SP - 1, sums, 0.0), axis=0)
    inv = gl.rsqrt(sq / (HC * H) + RMS_EPS)
    # The 4x4 tile: head rows 0 (pre) and 1 (post); comb rows 0 .. 3.
    head = gl.zeros([4, 4], gl.float32, ml)
    comb = gl.zeros([4, 4], gl.float32, ml)
    for j in gl.static_range(MIXES):
        mj = gl.sum(gl.where(i == j + 1, sums, 0.0), axis=0)
        head = gl.where(one == j, mj, head)
        comb = gl.where(one == j - 8, mj, comb)
    head_scale = gl.where(rr == 0, scale0, scale1)
    head = 1.0 / (1.0 + gl.exp(-(head * inv * head_scale + head_base)))
    OC: gl.constexpr = out_cache(mb.plan)
    gl.store(
        ops.pre_out + row * HC + one, head + HC_EPS, mask=rr == 0, cache_modifier=OC
    )
    gl.store(
        ops.post_out + row * HC + one - 4, head * 2.0, mask=rr == 1, cache_modifier=OC
    )
    if PUBLISH != "":
        # pre at 0 .., post at 4 .. (the head tile's first two rows).
        mb.put(PUBLISH, one, gl.where(rr == 0, head + HC_EPS, head * 2.0), mask=rr < 2)
    comb = comb * inv * scale2 + comb_base
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb * _rcp(row_sum)[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb * _rcp(row_sum + HC_EPS)[:, None]
        col_sum = gl.sum(comb, axis=0)
        comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    gl.store(ops.comb_out + row * (HC * HC) + one, comb, cache_modifier=OC)
    if PUBLISH != "":
        mb.put(PUBLISH, 2 * HC + one, comb)
    # ``mb`` is row ``row``'s view: the owner's first row is ``row`` rows back.
    exit_flag(mb, STAGE, row, row * schedule.row_pairs(mb.plan))
    mb.stamp(STAGE, trace.END)
