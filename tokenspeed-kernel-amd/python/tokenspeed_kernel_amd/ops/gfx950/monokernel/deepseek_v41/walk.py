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

"""The DSpark draft's greedy block walk in one launch.

Per request ``b`` and block position ``j`` (``x_{-1}``: the request's anchor)::

    x_j = argmax_v ( logits[b, j, v] + E[x_{j-1}] . P[v] )

over every rank's vocabulary shard, as ``dspark_block_greedy_step`` and the
candidate all-gathers compute it: ``logits`` the rank's FP32 base logits of
its shard, ``E`` the replicated BF16 bigram table ``[V, r]``, ``P`` the
rank's BF16 projection shard ``[n, r]``. A candidate packs the ordered FP32
bits above the negated token id, so an integer max picks the largest value
and, on ties, the lowest id.

A CTA scores a tile of ``VT`` ids for every request: its ``P`` rows stay in
registers over the block, a position's bias is one MFMA of the requests'
``E`` rows against them. Per position, a CTA puts its tile's best to region
``wt``; CTA ``b`` reduces request ``b``'s tiles and puts the rank's best to
every rank's region ``wr``; every CTA reduces the ranks' bests to the
position's ids. The mailbox lies past the draft layers' pairs, and a launch
counter of its own makes the tags (CTA 0 advances it as it ends).
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

cdna4 = gl.amd.cdna4

# Ids a CTA scores; requests of a launch (the MFMA's M).
VT = gl.constexpr(256)
MAX_REQUESTS = gl.constexpr(16)
NUM_WARPS = 8
# Up to this many requests every CTA reads every rank's tile bests (one
# exchange a position); past it CTA b reduces request b's first.
DIRECT_REQUESTS = gl.constexpr(2)


@functools.cache
def walk_plan(requests: int, tiles: int, block: int, world: int) -> Plan:
    """The walk's plan: per position, the tiles' bests (``wt``) and the
    ranks' bests (``wr``, a peer region)."""
    stages, regions, reads, peers = [], [], (), []
    for j in range(block):
        if requests <= DIRECT_REQUESTS.value and world > 1:
            regions += [(f"wa{j}", 2 * world * tiles)]
            stages += [Stage(f"score{j}", tiles, 0, reads=reads, writes=(f"wa{j}",))]
            reads = (f"wa{j}",)
            peers.append(f"wa{j}")
            continue
        regions += [(f"wt{j}", 2 * tiles), (f"wr{j}", 2 * world)]
        stages += [
            Stage(f"score{j}", tiles, 0, reads=reads, writes=(f"wt{j}",)),
            Stage(f"rank{j}", requests, 0, reads=(f"wt{j}",), writes=(f"wr{j}",)),
        ]
        reads = (f"wr{j}",)
        peers.append(f"wr{j}")
    return Plan(
        grid=tiles,
        stages=tuple(stages),
        regions=tuple(regions),
        rows=requests,
        chain=1,
        world=world,
        peers=tuple(peers) if world > 1 else (),
    )


def walk_pairs(requests: int, local_vocab: int, block: int, world: int) -> int:
    """Mailbox pairs of a walk of ``requests`` requests."""
    return walk_plan(requests, -(-local_vocab // VT.value), block, world).scratch_pairs


@gluon.constexpr_function
def _wt(j):
    return gl.constexpr(f"wt{j}")


@gluon.constexpr_function
def _wr(j):
    return gl.constexpr(f"wr{j}")


@gluon.constexpr_function
def _wa(j):
    return gl.constexpr(f"wa{j}")


@gluon.constexpr_function
def _pow2(n):
    return gl.constexpr(1 << (int(n) - 1).bit_length())


@gluon.jit
def _key(hi, lo):
    """The packed candidate of a pair of payloads (ordered value, id rank)."""
    return (hi.to(gl.int64) << 32) | (lo.to(gl.int64) & 0xFFFFFFFF)


@gluon.jit(
    do_not_specialize=[
        "parity",
        "logit_stride",
        "anchors",
        "anchor_stride",
        "out",
        "out_stride",
    ]
)
def gluon_dspark_walk_gfx950(
    scratch,
    counter,
    bases,
    parity,
    logits,
    logit_stride,
    anchors,
    anchor_stride,
    embedding,
    projection,
    out,
    out_stride,
    vocab_start,
    num_valid,
    vocab_size,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    BLOCK: gl.constexpr,
    LOCAL_VOCAB: gl.constexpr,
    R_DIM: gl.constexpr,
):
    R: gl.constexpr = schedule.rows(PLAN)
    W: gl.constexpr = schedule.world(PLAN)
    NW: gl.constexpr = gl.num_warps()
    TILES: gl.constexpr = schedule.grid(PLAN)
    TILES2: gl.constexpr = _pow2(TILES)
    tag = gl.load(counter) + 1
    if W > 1:
        mb = mailbox.Mailbox(
            scratch, tag, PLAN, None, mailbox.load_peers(bases, RANK, parity, W)
        )
    else:
        mb = mailbox.Mailbox(scratch, tag, PLAN, None)
    t = gl.program_id(0)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, NW]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    # The tile's projection rows, the B operand of every position.
    bk = gl.arange(0, R_DIM, gl.SliceLayout(1, dot_b))[:, None]
    bn = t * VT + gl.arange(0, VT, gl.SliceLayout(0, dot_b))[None, :]
    p_tile = cdna4.buffer_load(
        projection, bn * R_DIM + bk, mask=(bn < num_valid) & (bk < R_DIM), other=0.0
    )
    rows_a: gl.constexpr = gl.SliceLayout(1, dot_a)
    am = gl.arange(0, MAX_REQUESTS, rows_a)
    ak = gl.arange(0, R_DIM, gl.SliceLayout(0, dot_a))[None, :]
    cm = gl.arange(0, MAX_REQUESTS, gl.SliceLayout(1, mfma))
    cn = t * VT + gl.arange(0, VT, gl.SliceLayout(0, mfma))[None, :]
    live = (cm[:, None] < R) & (cn < num_valid)
    id_rank = 0xFFFFFFFF - (vocab_start + cn).to(gl.int64)
    # A rank stage's poll: the tiles' pairs of its request.
    ql: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [NW, 1], [1, 0])
    qi = gl.arange(0, TILES2, gl.SliceLayout(1, ql))[:, None]
    qc = gl.arange(0, 2, gl.SliceLayout(0, ql))[None, :]
    ql1: gl.constexpr = gl.BlockedLayout([2], [64], [NW], [0])
    two = gl.arange(0, 2, ql1)
    # Every CTA's poll: the ranks' pairs of every request.
    wl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2], [64 // W, W, 1], [NW, 1, 1], [2, 1, 0]
    )
    wb = gl.arange(0, MAX_REQUESTS, gl.SliceLayout(1, gl.SliceLayout(2, wl)))
    wp = gl.arange(0, W, gl.SliceLayout(0, gl.SliceLayout(2, wl)))[None, :, None]
    wc = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, wl)))[None, None, :]
    # The base logits of every position load first: they do not wait on ids.
    bases_ = ()
    for j in gl.static_range(BLOCK):
        bases_ += (
            cdna4.buffer_load(
                logits,
                cm[:, None] * logit_stride + j * LOCAL_VOCAB + cn,
                mask=live,
                other=float("-inf"),
            ),
        )
    DIRECT: gl.constexpr = R <= DIRECT_REQUESTS and W > 1
    # A direct poll: every rank's tile pairs of a request.
    dl: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [NW, 1], [1, 0])
    di = gl.arange(0, _pow2(W * TILES), gl.SliceLayout(1, dl))[:, None]
    dc = gl.arange(0, 2, gl.SliceLayout(0, dl))[None, :]
    di_rank = gl.minimum(di // TILES, W - 1)
    di_tile = gl.where(di // TILES < W, di % TILES, TILES - 1)
    prev = gl.load(anchors + gl.minimum(am, R - 1) * anchor_stride).to(gl.int32)
    for j in gl.static_range(BLOCK):
        prev = gl.minimum(gl.maximum(prev, 0), vocab_size - 1)
        e_rows = cdna4.buffer_load(
            embedding,
            prev[:, None] * R_DIM + ak,
            mask=(am[:, None] < R) & (ak < R_DIM),
            other=0.0,
        )
        bias = cdna4.mfma(
            e_rows, p_tile, gl.zeros([MAX_REQUESTS, VT], gl.float32, mfma)
        )
        bits = (bases_[j] + bias).to(gl.int32, bitcast=True)
        ordered = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        key = gl.where(live, (ordered.to(gl.int64) << 32) | id_rank, -(2**63))
        best = gl.max(key, axis=1)
        if DIRECT:
            at = mb.row_offset(cm) + 2 * (RANK * TILES + t)
            for p in gl.static_range(W):
                mb.put_peer(_wa(j), p, at, (best >> 32).to(gl.int32), mask=cm < R)
                mb.put_peer(
                    _wa(j), p, at + 1, (best & 0xFFFFFFFF).to(gl.int32), mask=cm < R
                )
            ids_ = ()
            for b in gl.static_range(R):
                every = mb.poll(
                    _wa(j), mb.row_offset(b) + (di_rank * TILES + di_tile) * 2 + dc
                )
                d_hi, d_lo = gl.split(every)
                d_best = gl.max(_key(d_hi, d_lo), axis=0)
                ids_ += ((0xFFFFFFFF - (d_best & 0xFFFFFFFF)).to(gl.int32),)
            ids = gl.zeros(
                [MAX_REQUESTS], gl.int32, gl.SliceLayout(1, gl.SliceLayout(2, wl))
            )
            for b in gl.static_range(R):
                ids = gl.where(wb == b, ids_[b], ids)
        else:
            ids = _two_level(
                mb, j, t, cm, best, qi, qc, two, wb, wp, wc, R, W, RANK, TILES
            )
        if t == 0:
            gl.store(out + wb * out_stride + j, ids, mask=wb < R)
        prev = gl.convert_layout(ids, rows_a)
    if t == 0:
        # Every CTA read the tag before its first put, which CTA 0's polls
        # waited for.
        gl.store(counter, tag)


@gluon.jit
def _two_level(
    mb,
    j: gl.constexpr,
    t,
    cm,
    best,
    qi,
    qc,
    two,
    wb,
    wp,
    wc,
    R: gl.constexpr,
    W: gl.constexpr,
    RANK: gl.constexpr,
    TILES: gl.constexpr,
):
    """Position j's ids past ``DIRECT_REQUESTS``: the tiles' bests to region
    ``wt``, CTA b's reduction of request b's to every rank's ``wr``, then
    the ranks' bests."""
    at = mb.row_offset(cm) + 2 * t
    mb.put(_wt(j), at, (best >> 32).to(gl.int32), mask=cm < R)
    mb.put(_wt(j), at + 1, (best & 0xFFFFFFFF).to(gl.int32), mask=cm < R)
    if t < R:
        pairs = mb.poll(_wt(j), mb.row_offset(t) + gl.minimum(qi, TILES - 1) * 2 + qc)
        tile_hi, tile_lo = gl.split(pairs)
        rank_best = gl.max(_key(tile_hi, tile_lo), axis=0)
        payload = gl.where(
            two == 0,
            (rank_best >> 32).to(gl.int32),
            (rank_best & 0xFFFFFFFF).to(gl.int32),
        )
        if W > 1:
            for p in gl.static_range(W):
                mb.put_peer(_wr(j), p, mb.row_offset(t) + 2 * RANK + two, payload)
        else:
            mb.put(_wr(j), mb.row_offset(t) + two, payload)
    bests = mb.poll(_wr(j), mb.row_offset(wb)[:, None, None] + 2 * wp + wc)
    rank_hi, rank_lo = gl.split(bests)
    win = gl.max(_key(rank_hi, rank_lo), axis=1)
    return (0xFFFFFFFF - (win & 0xFFFFFFFF)).to(gl.int32)


def launch_dspark_walk_gfx950(
    scratch: torch.Tensor,
    counter: torch.Tensor,
    bases: torch.Tensor | None,
    rank: int,
    world: int,
    logits: torch.Tensor,
    anchors: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    vocab_start: int,
    num_valid: int,
    out: torch.Tensor,
    warmup: bool = False,
) -> None:
    """Run one walk on this rank (with ``warmup``, compile and load it only).

    Args:
        scratch: int64 mailbox pairs (``walk_pairs``), on the group's
            symmetric heap at ``world`` > 1, at the same offset on every rank.
        counter: int32 ``[1]`` device walk counter (the tags).
        bases: int64 ``[world]`` symmetric heap bases; None at world 1.
        rank: This rank in the group.
        world: Ranks of the group.
        logits: ``[requests, block, local_vocab]`` FP32 base logits.
        anchors: ``[requests]`` int32 / int64 tokens before position 0.
        embedding: ``[vocab, r]`` BF16 bigram table.
        projection: ``[>= num_valid, r]`` BF16 projection shard.
        vocab_start: First id of this rank's shard.
        num_valid: Shard columns that are real ids.
        out: ``[requests, block]`` int32 ids, unit column stride.
    """
    requests, block, local_vocab = logits.shape
    plan = walk_plan(requests, -(-local_vocab // VT.value), block, world)
    args = (
        scratch,
        counter,
        bases if bases is not None else counter,
        # Walks are a step apart: one copy of the peer regions serves.
        0,
        logits,
        logits.stride(0),
        anchors,
        anchors.stride(0),
        embedding,
        projection,
        out,
        out.stride(0),
        vocab_start,
        num_valid,
        embedding.shape[0],
        plan.key,
        rank,
        block,
        local_vocab,
        embedding.shape[1],
    )
    if warmup:
        compile_ahead(
            gluon_dspark_walk_gfx950,
            *args,
            num_warps=NUM_WARPS,
            **extern_compile_options(),
        )
        return
    gluon_dspark_walk_gfx950[(plan.grid,)](
        *args, num_warps=NUM_WARPS, **extern_compile_options()
    )
