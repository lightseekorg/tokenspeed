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

"""The head launch of a GLM-5.3 decode step on gfx950: from the last decoder
layer's complete rows to each row's greedy token, on every rank of the
tensor-parallel group.

* ``logits``: a CTA for every ``outputs`` rows of the rank's vocabulary shard.
  It normalizes the token rows itself, multiplies them with its vocabulary rows
  over the whole K, and puts each token row's best logit to ``best``. The
  weights stream once through the CTAs that are resident, more of them than a
  launch of one CTA a CU could hold in flight.
* ``merge1`` and ``merge2``: one CTA, the last of the grid. It stores the normed
  rows while the others run, takes the best of ``best`` and puts it to every
  rank's ``all``; then it takes the best of the ranks.

The merge CTA waits for every other CTA of its rank. It is dispatched after
them, so all of them are resident or done when it starts, and none of them
waits for anything: the launch needs no residency of the whole grid.

The arithmetic is the regular path's: ``x = bf16(a * rsqrt(mean(a^2) + eps) *
norm)``, FP32 sums of ``x * w``, logits rounded to BF16, and the lowest token
among equal logits. Only the order of the FP32 sums differs. A row whose
logits are all NaN gives token -1.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel_amd._extern import (
    arithmetic_fence,
    convergent_marker,
    extern_compile_options,
)
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims, tag
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

cdna4 = gl.amd.cdna4

EPS = gl.constexpr(dims.RMS_EPS)
# A key's low half: the shard row, so a shard has at most 2^16 rows.
LOW = gl.constexpr(0xFFFF)
# The token rows of a launch. A lane holds all of them, so their number is a
# power of two; more of them take more math than the weights take to load.
ROWS = (1, 2, 4)


@dataclass(frozen=True)
class HeadDims:
    """One rank's vocabulary shard and how the launch cuts it.

    Args:
        hidden: Columns of the LM head.
        shard: Vocabulary rows of a rank, all of them tokens.
        world: Ranks of the tensor-parallel group.
        outputs: Vocabulary rows of a CTA.
        waves: Waves of a CTA; they split the columns.
        pairs: Consecutive pairs of columns that a lane loads at once.
    """

    hidden: int
    shard: int
    world: int
    outputs: int
    waves: int
    pairs: int

    def __post_init__(self) -> None:
        if (
            self.hidden % (2 * self.step)
            or self.shard % self.outputs
            or not 0 < self.shard <= 1 << 16
            # A CTA addresses the shard with int32 byte offsets.
            or 2 * self.shard * self.hidden >= 2**31
        ):
            raise ValueError(f"unsupported GLM-5.3 head {self}")

    @property
    def step(self) -> int:
        """Pairs of columns that a CTA loads of a row at once."""
        return 64 * self.waves * self.pairs

    @property
    def tasks(self) -> int:
        return self.shard // self.outputs


@functools.lru_cache(maxsize=None)
def head_plan(d: HeadDims, rows: int) -> Plan:
    """The plan of ``rows`` token rows."""
    if rows not in ROWS:
        raise ValueError(f"a head launch serves {ROWS} rows, got {rows}")
    return Plan(
        grid=d.tasks + 1,
        stages=(
            Stage("logits", d.tasks, 0, writes=("best",)),
            Stage("merge1", 1, d.tasks, reads=("best",), writes=("all",)),
            Stage("merge2", 1, d.tasks, reads=("all",)),
        ),
        regions=(("best", d.tasks), ("all", d.world)),
        rows=rows,
        chain=1,
        world=d.world,
        peers=("all",),
        words=(),
        dims=d,
    )


@gluon.constexpr_function
def _layout(rows, outputs, pairs, num_warps):
    """``[token row, vocabulary row, pair of columns]``: a lane holds every row
    and its own columns."""
    return gl.BlockedLayout(
        [int(rows), int(outputs), int(pairs)], [1, 1, 64], [1, 1, num_warps], [2, 1, 0]
    )


@gluon.jit
def _halves(pairs):
    """int32 pairs of BF16 values as two FP32 tensors: even, odd columns."""
    MASK: gl.constexpr = -65536
    return (
        (pairs << 16).to(gl.float32, bitcast=True),
        (pairs & MASK).to(gl.float32, bitcast=True),
    )


@gluon.jit
def _issue_rows(a, norm, L: gl.constexpr, R: gl.constexpr, D: gl.constexpr):
    """Issue the loads of the token rows and of the norm's weight: for each
    step of the columns, both as pairs."""
    P: gl.constexpr = D.step
    STEPS: gl.constexpr = D.hidden // (2 * P)
    XL: gl.constexpr = gl.SliceLayout(1, L)
    a_pairs = a.to(gl.pointer_type(gl.int32), bitcast=True)
    norm_pairs = norm.to(gl.pointer_type(gl.int32), bitcast=True)
    r = gl.arange(0, R, gl.SliceLayout(1, XL))[:, None]
    c = gl.arange(0, P, gl.SliceLayout(0, XL))
    rows = ()
    for s in gl.static_range(STEPS):
        rows += (
            (
                cdna4.buffer_load(a_pairs, r * (D.hidden // 2) + s * P + c[None, :]),
                cdna4.buffer_load(norm_pairs, s * P + c),
            ),
        )
    return rows


@gluon.jit
def _scale(rows, D: gl.constexpr):
    """``rsqrt(mean square + eps)`` of :func:`_issue_rows`' rows, FP32 ``[R]``."""
    even, odd = _halves(rows[0][0])
    squares = even * even + odd * odd
    for s in gl.static_range(1, len(rows)):
        even, odd = _halves(rows[s][0])
        squares = gl.fma(even, even, squares)
        squares = gl.fma(odd, odd, squares)
    return gl.rsqrt(gl.sum(squares, axis=1) / D.hidden + EPS)


@gluon.jit
def _normed(step, scale):
    """A step's normed columns, rounded to BF16: even, odd as FP32."""
    even, odd = _halves(step[0])
    w_even, w_odd = _halves(step[1])
    even = (even * scale[:, None] * w_even[None, :]).to(gl.bfloat16)
    odd = (odd * scale[:, None] * w_odd[None, :]).to(gl.bfloat16)
    return even.to(gl.float32), odd.to(gl.float32)


@gluon.jit
def _key(y, row):
    """An int32 key of BF16 logits ``y`` of shard rows ``row``: the largest
    key is the largest logit's, the lowest row's among equal ones. A NaN's key
    is below every number's."""
    bits = y.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    value = y.to(gl.float32)
    bits = gl.where(value == 0.0, 0, bits)
    ordered = gl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits | 0x8000)
    ordered = gl.where(value != value, 0, ordered)
    return ((ordered - 0x8000) << 16) | (LOW - row)


@gluon.jit
def logits_stage(mb, task, a, norm, w, R: gl.constexpr, D: gl.constexpr):
    """Each token row's best logit of the shard rows ``outputs task ..``."""
    OUT: gl.constexpr = D.outputs
    P: gl.constexpr = D.step
    STEPS: gl.constexpr = D.hidden // (2 * P)
    L: gl.constexpr = _layout(R, OUT, D.pairs, gl.num_warps())
    WL: gl.constexpr = gl.SliceLayout(0, L)
    rows = _issue_rows(a, norm, L, R, D)
    w_pairs = w.to(gl.pointer_type(gl.int32), bitcast=True)
    first = task * OUT
    o = (first + gl.arange(0, OUT, gl.SliceLayout(1, WL)))[:, None]
    c = gl.arange(0, P, gl.SliceLayout(0, WL))[None, :]
    weights = ()
    for s in gl.static_range(STEPS):
        at = o * (D.hidden // 2) + s * P + c
        weights += (cdna4.buffer_load(w_pairs, at, cache=".cg"),)
    scale = _scale(rows, D)
    acc = gl.zeros([R, OUT, P], gl.float32, L)
    for s in gl.static_range(len(rows)):
        even, odd = _normed(rows[s], scale)
        w_even, w_odd = _halves(weights[s])
        acc = gl.fma(even[:, None, :], w_even[None, :, :], acc)
        acc = gl.fma(odd[:, None, :], w_odd[None, :, :], acc)
        # Keep a step's math in its step: moved together behind the last load,
        # the converted weights of all steps would be live at once.
        acc = arithmetic_fence(acc)
        gl.amd.hint.sched_barrier()
    y = gl.sum(acc, axis=2).to(gl.bfloat16)
    row = first + gl.arange(0, OUT, gl.SliceLayout(0, y.type.layout))
    best = gl.max(_key(y, row[None, :]), axis=1)
    r = gl.arange(0, R, best.type.layout)
    mb.put("best", mb.row_offset(r) + task, best)


@gluon.jit
def _store_normed(a, norm, out, R: gl.constexpr, D: gl.constexpr):
    """Store the normed token rows to ``out``."""
    P: gl.constexpr = D.step
    L: gl.constexpr = _layout(R, 1, D.pairs, gl.num_warps())
    XL: gl.constexpr = gl.SliceLayout(1, L)
    rows = _issue_rows(a, norm, L, R, D)
    scale = _scale(rows, D)
    r = gl.arange(0, R, gl.SliceLayout(1, XL))[:, None]
    c = gl.arange(0, P, gl.SliceLayout(0, XL))[None, :]
    out_pairs = out.to(gl.pointer_type(gl.int32), bitcast=True)
    for s in gl.static_range(len(rows)):
        even, odd = _normed(rows[s], scale)
        low = (even.to(gl.int32, bitcast=True) >> 16) & 0xFFFF
        cdna4.buffer_store(
            low | odd.to(gl.int32, bitcast=True),
            out_pairs,
            r * (D.hidden // 2) + s * P + c,
        )


@gluon.constexpr_function
def _polled_keys(tasks, lanes):
    """Every key, and at least one a lane."""
    return max(int(lanes), triton.next_power_of_2(int(tasks)))


@gluon.jit
def merge_stage(mb, tokens, R: gl.constexpr, D: gl.constexpr, RANK: gl.constexpr):
    """The best key of every token row over the rank's CTAs, then over the
    ranks. Stores the tokens (int64 ``[R]``)."""
    NW: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * NW
    WORLD: gl.constexpr = D.world
    # Entries past the last CTA poll its key again.
    N: gl.constexpr = _polled_keys(D.tasks, LANES)
    TL: gl.constexpr = gl.BlockedLayout([N // LANES], [64], [NW], [0])
    i = gl.minimum(gl.arange(0, N, TL), D.tasks - 1)
    # A key that this CTA's first lane puts is one that all of its lanes wait
    # for, hence the markers.
    for row in gl.static_range(R):
        convergent_marker()
        (got,) = mb.row(row).poll_many(("best",), (i,))
        best = gl.max(got, axis=0)
        for p in gl.static_range(WORLD):
            mb.row(row).put_peer("all", p, RANK, best)
    p = gl.arange(0, WORLD, gl.BlockedLayout([WORLD], [64], [NW], [0]))
    for row in gl.static_range(R):
        convergent_marker()
        (got,) = mb.row(row).poll_many(("all",), (p,))
        token = p * D.shard + (LOW - (got & LOW))
        ordered = ((got >> 16) + 0x8000).to(gl.int64)
        best = gl.max((ordered << 32) | (0x7FFFFFFF - token).to(gl.int64), axis=0)
        token = 0x7FFFFFFF - (best & 0xFFFFFFFF)
        gl.store(tokens + row, gl.where((best >> 32) == 0, -1, token))


def _launch_metadata(grid, kernel, args):
    plan = args["PLAN"].plan
    d, rows = plan.dims, plan.rows
    shard = d.shard * d.hidden
    return {
        "name": kernel.name,
        "flops": 2 * rows * shard,
        "bytes": 2 * shard + 2 * rows * d.hidden,
    }


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_glm5_head_gfx950(
    wbuf,
    counts,
    bases,
    a,
    norm,
    w,
    normed,
    tokens,
    stuck_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    """One rank's head launch.

    Args:
        wbuf: int64 mailbox pairs on the group's symmetric heap, zero when made.
        counts: int32 ``[1]`` the launch counter, zero when made.
        bases: int64 ``[world]`` symmetric heap bases of the group.
        a: BF16 ``[R, hidden]`` complete rows, not normed.
        norm: BF16 ``[hidden]`` the final norm's weight.
        w: BF16 ``[shard, hidden]`` the rank's LM head.
        normed: BF16 ``[R, hidden]`` the normed rows (output).
        tokens: int64 ``[R]`` the greedy tokens (output).
        stuck_buf: None, or the stuck-poll record.
        PLAN: The plan's key (:func:`head_plan`).
        RANK: The rank in the group.
    """
    D: gl.constexpr = schedule.dims(PLAN)
    R: gl.constexpr = schedule.rows(PLAN)
    task = gl.program_id(0)
    if task < D.tasks:
        # The last CTA counts the launch after every other has put its keys.
        count = gl.atomic_load(counts, sem="relaxed", scope="gpu").to(gl.uint32)
        mb = mailbox.Mailbox(wbuf, tag.tag_of(count), PLAN, None, None, stuck_buf)
        logits_stage(mb, task, a, norm, w, R, D)
    else:
        count = gl.atomic_load(counts, sem="relaxed", scope="gpu").to(gl.uint32)
        peers = mailbox.load_peers(bases, RANK, tag.copy_of(count), D.world)
        merge = mailbox.Mailbox(wbuf, tag.tag_of(count), PLAN, None, peers, stuck_buf)
        _store_normed(a, norm, normed, R, D)
        merge_stage(merge, tokens, R, D, RANK)
        gl.barrier()
        following = tag.next_of(count).to(gl.int32)
        gl.atomic_store(counts, following, sem="relaxed", scope="gpu")


def _kernel_call(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    norm: torch.Tensor,
    w: torch.Tensor,
    normed: torch.Tensor,
    tokens: torch.Tensor,
    stuck_buf: torch.Tensor | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Check a launch's tensors; the kernel's arguments and options."""
    d: HeadDims = plan.dims
    pairs = head_pairs(d)
    for name, tensor, dtype, shape in (
        ("rows", a, torch.bfloat16, (plan.rows, d.hidden)),
        ("normed rows", normed, torch.bfloat16, (plan.rows, d.hidden)),
        ("norm", norm, torch.bfloat16, (d.hidden,)),
        ("LM head", w, torch.bfloat16, (d.shard, d.hidden)),
        ("tokens", tokens, torch.int64, (plan.rows,)),
    ):
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"head {name}: {tensor.dtype} {tuple(tensor.shape)}, needs "
                f"contiguous {dtype} {shape}"
            )
    if wbuf.dtype != torch.int64 or wbuf.numel() < pairs:
        raise ValueError(f"the head launch needs {pairs} int64 pairs")
    if a.data_ptr() == normed.data_ptr():
        raise ValueError("the head's normed rows need a buffer of their own")
    args = (wbuf, counts, bases, a, norm, w, normed, tokens, stuck_buf, plan.key, rank)
    return args, {"num_warps": d.waves, **extern_compile_options()}


def head_pairs(d: HeadDims) -> int:
    """int64 pairs of the mailbox buffer, for every row count."""
    return max(ROWS) * head_plan(d, 1).row_pairs


def launch_gluon_glm5_head_gfx950(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    norm: torch.Tensor,
    w: torch.Tensor,
    normed: torch.Tensor,
    tokens: torch.Tensor,
    stuck_buf: torch.Tensor | None,
) -> None:
    """Run one head launch of ``plan`` (:func:`head_plan`) on this rank. The
    arguments are the kernel's."""
    args, options = _kernel_call(
        plan, wbuf, counts, bases, rank, a, norm, w, normed, tokens, stuck_buf
    )
    gluon_glm5_head_gfx950[(plan.grid,)](*args, **options)


def compile_gluon_glm5_head_gfx950(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    norm: torch.Tensor,
    w: torch.Tensor,
    normed: torch.Tensor,
    tokens: torch.Tensor,
    stuck_buf: torch.Tensor | None,
) -> None:
    """Compile and load what :func:`launch_gluon_glm5_head_gfx950` launches for
    the same arguments, without launching it. Every rank compiles before the
    first launch, which waits for the other ranks."""
    args, options = _kernel_call(
        plan, wbuf, counts, bases, rank, a, norm, w, normed, tokens, stuck_buf
    )
    compile_ahead(gluon_glm5_head_gfx950, *args, **options)


__all__ = [
    "ROWS",
    "HeadDims",
    "compile_gluon_glm5_head_gfx950",
    "gluon_glm5_head_gfx950",
    "head_pairs",
    "head_plan",
    "launch_gluon_glm5_head_gfx950",
]
