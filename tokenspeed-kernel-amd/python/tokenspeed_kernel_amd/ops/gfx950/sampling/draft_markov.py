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

"""Greedy steps of a DSpark Markov walk over a vocabulary shard, for gfx950.

A step continues from the previous step's tokens (an anchor column, or the
keys every shard emitted), adds each row's Markov bias ``embedding[token] @
projection.T`` to the step's base logits of this rank's shard and emits one
packed key per row: the ordered bits of the row's largest biased logit above
the negated global id, top bit flipped, so the largest int64 key over every
shard (an all-reduce MAX) is the greedy token. The bias GEMV is a batched MFMA
whose batch dimension is the wave (waves split the rank), as in the decode
GEMV's MFMA tile; programs take ``BLOCK_N`` shard columns each, raise the
rows' keys in a workspace and the last program to arrive publishes and
re-arms them.

The whole-walk kernel takes every step of a walk of up to ``WALK_MAX_ROWS``
rows in one launch, with the same keys bit for bit: its programs stay
resident, post their keys to slots that program 0 reduces and stores on every
rank's board, and read every rank's keys of a step from their own board.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    realtime_clock,
    sleep_one,
    stop_on_fault,
    wait_vmem,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "MAX_ROWS",
    "WALK_MAX_ROWS",
    "gluon_draft_markov_shard_keys_gfx950",
    "gluon_draft_markov_walk_gfx950",
    "launch_gluon_draft_markov_shard_keys_gfx950",
    "launch_gluon_draft_markov_walk_gfx950",
    "supports_gluon_draft_markov_shard_keys_gfx950",
    "supports_gluon_draft_markov_walk_gfx950",
    "walk_board_shape",
    "walk_slot_words",
]

cdna4 = gl.amd.cdna4

# Rows a launch takes: one MFMA row tile of at most 64 rows; larger batches
# launch once per 64 rows.
MAX_ROWS = 64
_INT32_MAX = gl.constexpr(2**31 - 1)
_LOW32 = gl.constexpr(0xFFFFFFFF)
_SIGN32 = gl.constexpr(0x80000000)
_SIGN64 = gl.constexpr(0x8000000000000000)
# Projection columns per program: 64 (320 programs over a 20480-column shard)
# beat 32 and 128 on MI355X, balancing weight bytes in flight against key
# raises.
_BLOCK_N = 64
# Byte offsets of the 32-bit buffer instructions.
_MAX_BUFFER_BYTES = 1 << 31


def _launch_metadata(grid, kernel, args):
    """Report projection, logits, embedding-row and key bytes to Proton."""
    rows, columns, rank = args["rows"], args["V"], args["RANK"]
    elem = args["projection_ptr"].element_size()
    return {
        "name": kernel.name,
        "bytes": (args["PROJ_ROWS"] * rank + rows * columns + rows * rank) * elem
        + rows * 16,
        "flops": 2 * rows * args["PROJ_ROWS"] * rank,
    }


@gluon.constexpr_function
def _mfma_layout(num_warps: int):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )


@gluon.constexpr_function
def _weight_layout(block_k: int, num_warps: int):
    # [waves, BLOCK_K, BLOCK_N]: a lane loads 16 B (8 elements) of one
    # projection row; 16 lanes read 256 contiguous bytes.
    lanes_k = min(block_k // 8, 64)
    return gl.BlockedLayout(
        [1, 8, 1], [1, lanes_k, 64 // lanes_k], [num_warps, 1, 1], [1, 2, 0]
    )


@gluon.jit
def _previous_tokens(prev_ptr, prev_stride, rows, row_ok, SHARDS: gl.constexpr):
    """The tokens each row continues from, and the ones the walk records.

    ``SHARDS == 0``: ``prev`` is the anchor column; a negative padding id
    records as 0. Otherwise ``prev`` holds ``SHARDS`` rows of keys
    ``prev_stride`` apart, and a row's token is its largest (int64) key's (0
    for a row no shard had a non-NaN logit for).
    """
    if SHARDS == 0:
        token = gl.load(prev_ptr + rows * prev_stride, mask=row_ok, other=0).to(
            gl.int32
        )
        recorded = gl.maximum(token, 0)
    else:
        best = gl.load(prev_ptr + rows, mask=row_ok, other=0)
        for shard in gl.static_range(1, SHARDS):
            best = gl.maximum(
                best,
                gl.load(prev_ptr + shard * prev_stride + rows, mask=row_ok, other=0),
            )
        token = _INT32_MAX - (best & _LOW32).to(gl.int32)
        token = gl.where(token == _INT32_MAX, 0, token)
        recorded = token
    return token, recorded


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "logits_row_stride",
        "prev_stride",
        "token_stride",
        "rows",
        "vocab_start",
    ),
    # The walk records each step into the next column of its token table.
    do_not_specialize_on_alignment=("prev_ptr", "token_out_ptr"),
)
def gluon_draft_markov_shard_keys_gfx950(
    logits_ptr,
    projection_ptr,
    embedding_ptr,
    prev_ptr,
    token_out_ptr,
    keys_ws_ptr,
    counter_ptr,
    keys_out_ptr,
    logits_row_stride,
    prev_stride,
    token_stride,
    rows,
    vocab_start,
    V: gl.constexpr,
    PROJ_ROWS: gl.constexpr,
    VOCAB: gl.constexpr,
    RANK: gl.constexpr,
    SHARDS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Shard columns ``[pid * BLOCK_N, (pid + 1) * BLOCK_N)`` of every row.

    ``logits`` is the step's ``[rows, V]`` base logits (row stride
    ``logits_row_stride``), ``projection`` the shard's first ``PROJ_ROWS``
    columns' ``[PROJ_ROWS, RANK]`` rows (later columns take no bias),
    ``embedding`` the ``[VOCAB, RANK]`` table. Program 0 records the previous
    tokens at ``token_out`` (stride ``token_stride``). ``keys_ws`` (one word a
    row) and ``counter`` start and end at zero; the last program to arrive
    writes the rows' keys to ``keys_out``, which may alias ``prev``: every
    program reads ``prev`` before it arrives.
    """
    KS: gl.constexpr = gl.num_warps()
    KITER: gl.constexpr = KS * BLOCK_K
    ITERS: gl.constexpr = RANK // KITER
    gl.static_assert(RANK % KITER == 0, "the waves' K steps must tile the rank")
    NUM_PROGRAMS: gl.constexpr = (V + BLOCK_N - 1) // BLOCK_N
    tile = gl.program_id(0)

    mfma: gl.constexpr = _mfma_layout(KS)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    w_l: gl.constexpr = _weight_layout(BLOCK_K, KS)

    # Every load is issued before the first wait: the previous keys (the one
    # dependent round trip: they pick the embedding rows), the step's logits,
    # then the projection rows, iteration 0 first.
    a_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, a_l)))
    a_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, a_l)))
    a_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, a_l)))
    a_ok = a_m < rows
    token, recorded = _previous_tokens(prev_ptr, prev_stride, a_m, a_ok, SHARDS)

    out_l: gl.constexpr = gl.SliceLayout(0, mfma)
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = tile * BLOCK_N + o_n
    row_ok = o_m < rows
    mask = row_ok[:, None] & (col < V)[None, :]
    base = cdna4.buffer_load(
        logits_ptr,
        o_m[:, None] * logits_row_stride + col[None, :],
        mask=mask,
        other=0.0,
    )

    # Columns past the projection read its last row; the epilogue drops
    # their bias.
    w_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, w_l)))
    w_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(2, w_l)))
    w_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, w_l)))
    w_row = gl.minimum(tile * BLOCK_N + w_n, PROJ_ROWS - 1)
    w_offs = (w_s[:, None, None] * BLOCK_K + w_k[None, :, None]) + w_row[
        None, None, :
    ] * RANK
    w = cdna4.buffer_load(projection_ptr, w_offs, cache=".cg")

    if tile == 0:
        gl.store(token_out_ptr + a_m * token_stride, recorded, mask=a_ok)
    lookup = gl.minimum(gl.maximum(token, 0), VOCAB - 1)
    a_offs = (a_s[:, None, None] * BLOCK_K + a_k[None, None, :]) + lookup[
        None, :, None
    ] * RANK
    a_mask = a_ok[None, :, None] & (a_k < BLOCK_K)[None, None, :]
    a = cdna4.buffer_load(embedding_ptr, a_offs, mask=a_mask, other=0.0)

    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        if it + 1 < ITERS:
            next_w = cdna4.buffer_load(
                projection_ptr, w_offs + (it + 1) * KITER, cache=".cg"
            )
            next_a = cdna4.buffer_load(
                embedding_ptr, a_offs + (it + 1) * KITER, mask=a_mask, other=0.0
            )
        acc = cdna4.mfma(gl.convert_layout(a, a_l), gl.convert_layout(w, b_l), acc)
        if it + 1 < ITERS:
            w = next_w
            a = next_a
    # The waves' K partials, summed through LDS.
    bias = gl.sum(acc, axis=0)
    bias = gl.where((col < PROJ_ROWS)[None, :], bias, 0.0)

    # The unfused walk's rounding: the GEMM's output in the projection's
    # dtype, then its sum with the logits in theirs.
    correction = bias.to(projection_ptr.dtype.element_ty).to(gl.float32)
    value = (base.to(gl.float32) + correction).to(base.dtype).to(gl.float32)
    eligible = mask & (value == value)
    # Signed zeros tie, as a float compare has them.
    value = gl.where(value == 0.0, 0.0, value)
    bits = value.to(gl.uint32, bitcast=True)
    ordered = gl.where((bits & _SIGN32) != 0, bits ^ _LOW32, bits | _SIGN32)
    ids = (_INT32_MAX - (vocab_start + col)).to(gl.uint64)
    key = (ordered.to(gl.uint64) << 32) | ids[None, :]
    key = gl.where(eligible, key, 0)
    row_key = gl.max(key, axis=1)

    # Raise the rows' keys, then arrive once every wave's raise has landed.
    # Device-scope atomics are performed at the memory side, so relaxed ones
    # suffice: the last arriver's exchange is issued after every raise was
    # acknowledged. An acq_rel arrival would write back and invalidate the L2
    # of every program.
    gl.atomic_max(keys_ws_ptr + o_m, row_key, mask=row_ok, sem="relaxed", scope="gpu")
    wait_vmem()
    gl.barrier()
    arrived = gl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")
    if arrived == NUM_PROGRAMS - 1:
        best = gl.atomic_xchg(
            keys_ws_ptr + o_m, 0, mask=row_ok, sem="relaxed", scope="gpu"
        )
        # Flip the top bit: int64 MAX (an all-reduce MAX) then orders the
        # keys as uint64 MAX does.
        gl.store(
            keys_out_ptr + o_m, (best ^ _SIGN64).to(gl.int64, bitcast=True), mask=row_ok
        )
        gl.store(counter_ptr, 0)


def _num_warps(rank: int) -> int:
    """Waves splitting the rank: each takes a multiple of one MFMA's 32."""
    return next(warps for warps in (4, 2, 1) if rank % (32 * warps) == 0)


def supports_gluon_draft_markov_shard_keys_gfx950(columns: int, rank: int) -> bool:
    """Whether the kernel serves a ``columns``-wide shard of a rank-``rank``
    Markov head (any row count)."""
    return columns > 0 and rank > 0 and rank % 32 == 0


def _config(rows: int, rank: int) -> tuple[int, int, int]:
    """``(BLOCK_M, BLOCK_K, num_warps)`` of a launch of ``rows`` rows."""
    block_m = max(16, triton.next_power_of_2(rows))
    num_warps = _num_warps(rank)
    # A wave's embedding tile stays within 128 B a lane (32 VGPRs); the
    # weights take as many.
    block_k = min(rank // num_warps, 128, 4096 // block_m)
    while (rank // num_warps) % block_k:
        block_k //= 2
    return block_m, block_k, num_warps


def launch_gluon_draft_markov_shard_keys_gfx950(
    logits: torch.Tensor,
    prev: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    vocab_start: int,
    keys_ws: torch.Tensor,
    counter: torch.Tensor,
    tokens_out: torch.Tensor,
    keys_out: torch.Tensor,
) -> torch.Tensor:
    """Run one Markov walk step over this rank's shard.

    Args:
        logits: BF16 ``[B, V]`` base logits of the step, unit column stride.
        prev: The anchor ids, int32/int64 ``[B]`` in any stride, or int64
            ``[R, B]`` keys of every shard (rows contiguous).
        embedding: BF16 contiguous ``[VOCAB, RANK]`` Markov table.
        projection: BF16 contiguous ``[P, RANK]`` projection rows of the
            shard's first ``P <= V`` columns; later columns take no bias.
        vocab_start: Global id of the shard's column 0.
        keys_ws: Zeroed uint64 ``[>= min(B, MAX_ROWS)]`` keys (left zeroed).
        counter: Zeroed int32 arrival counter (left zeroed).
        tokens_out: ``[B]`` int32/int64 destination of the previous tokens.
        keys_out: Contiguous int64 ``[B]`` destination of this shard's keys;
            may alias ``prev``.

    Returns:
        ``keys_out``.
    """
    rows, columns = logits.shape
    vocab, rank = embedding.shape
    shards = 0 if prev.ndim == 1 else prev.shape[0]
    if not supports_gluon_draft_markov_shard_keys_gfx950(columns, rank):
        raise ValueError(f"Markov shard keys do not support V={columns}, rank={rank}")
    if logits.dtype != torch.bfloat16 or logits.stride(1) != 1:
        raise ValueError("Markov walk logits must be BF16 with unit column stride")
    for name, table in (("embedding", embedding), ("projection", projection)):
        if table.dtype != torch.bfloat16 or not table.is_contiguous():
            raise ValueError(f"Markov {name} must be contiguous BF16")
        # Model-sized tables: their 32-bit buffer offsets are checked once here.
        if table.numel() * table.element_size() >= _MAX_BUFFER_BYTES:
            raise ValueError(f"Markov {name} exceeds 32-bit buffer offsets")
    if projection.ndim != 2 or projection.shape[1] != rank:
        raise ValueError(f"projection must be [P, {rank}]")
    proj_rows = projection.shape[0]
    if not 0 < proj_rows <= columns:
        raise ValueError(f"projection rows {proj_rows} must lie in (0, {columns}]")
    if rows and (rows - 1) * logits.stride(0) + columns > _MAX_BUFFER_BYTES // 2:
        raise ValueError("Markov walk logits rows exceed 32-bit buffer offsets")
    if shards and (
        prev.dtype != torch.int64 or prev.shape[1] != rows or prev.stride(1) != 1
    ):
        raise ValueError(f"previous keys must be int64 [R, {rows}] rows")
    if not shards and (
        prev.shape != (rows,) or prev.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"anchors must be int32/int64 [{rows}]")
    if (
        keys_out.shape != (rows,)
        or keys_out.dtype != torch.int64
        or not keys_out.is_contiguous()
    ):
        raise ValueError(f"keys_out must be contiguous int64 [{rows}]")
    if (
        keys_ws.dtype != torch.uint64
        or keys_ws.numel() < min(rows, MAX_ROWS)
        or counter.dtype != torch.int32
        or counter.numel() < 1
    ):
        raise ValueError("Markov walk workspace does not cover a launch")
    if tokens_out.shape != (rows,):
        raise ValueError(f"tokens_out must be [{rows}]")
    if not 0 <= vocab_start <= 2**31 - 1 - columns:
        raise ValueError("Markov walk ids must fit in int32")
    grid = (triton.cdiv(columns, _BLOCK_N),)
    for start in range(0, rows, MAX_ROWS):
        count = min(MAX_ROWS, rows - start)
        block_m, block_k, num_warps = _config(count, rank)
        gluon_draft_markov_shard_keys_gfx950[grid](
            logits[start:],
            projection,
            embedding,
            prev[start:] if not shards else prev[:, start:],
            tokens_out[start:],
            keys_ws,
            counter,
            keys_out[start:],
            logits.stride(0),
            prev.stride(0),
            tokens_out.stride(0),
            count,
            vocab_start,
            V=columns,
            PROJ_ROWS=proj_rows,
            VOCAB=vocab,
            RANK=rank,
            SHARDS=shards,
            BLOCK_M=block_m,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=block_k,
            num_warps=num_warps,
            **extern_compile_options(),
        )
    return keys_out


# Rows of a whole-walk launch: a program's per-row keys reach program 0
# through one slot a row, which it polls in one tile of every program's.
WALK_MAX_ROWS = 16
_WALK_ROWS = gl.constexpr(WALK_MAX_ROWS)
# Projection columns per program of a whole walk. A program holds its rows in
# registers (128 KB of BF16 at rank 512) and the walk waits on every program,
# so all must be resident at once: one a compute unit, 160 over a
# 20480-column shard on MI355X's 256.
_WALK_BLOCK_N = 128
_LOW32_I64 = gl.constexpr(0xFFFFFFFF)
# Nanoseconds per tick of the 100 MHz clock that bounds a walk's waits.
_TICK_NS = 10


def _walk_launch_metadata(grid, kernel, args):
    """Report the projection once, then each step's logits, embedding rows,
    slots and board words, to Proton."""
    rows, steps, columns, rank = args["rows"], args["steps"], args["V"], args["RANK"]
    elem = args["projection_ptr"].element_size()
    world = len(args["heaps"])
    return {
        "name": kernel.name,
        "bytes": (args["PROJ_ROWS"] * rank + steps * rows * (columns + rank)) * elem
        + steps * rows * (2 * grid[0] + 4 * world) * 8,
        "flops": 2 * steps * rows * args["PROJ_ROWS"] * rank,
    }


@gluon.jit
def _any_lane(flags):
    """Whether any lane of this wave holds a nonzero int32 flag (one a lane).

    One v_cmp per wave; the memory clobber keeps polling loads in the loop.
    The result is uniform per wave, not per program: a loop on it must not
    hold a barrier.
    """
    mask = gl.inline_asm(
        "v_cmp_ne_u32_e64 $0, 0, $1",
        "=s,v,~{memory}",
        [flags],
        gl.int64,
        is_pure=False,
    )
    return mask != 0


@gluon.jit
def _check_deadline(polls, start, timeout_ticks):
    """Bound a poll loop: every 64th poll reads the 100 MHz clock (the first
    read starts the wait) and a wait of ``timeout_ticks`` stops the launch
    with a store to the null page. The ROCm runtime then aborts the process
    ("Memory access fault ... on address (nil)") or, with GPU core dumps
    off, fails its next runtime call with an illegal memory access, so a
    program or a peer that never posts stops the rank instead of hanging it,
    and no step past the wait hands out tokens. Returns the wait's start."""
    if polls % 64 == 0:
        now = realtime_clock()
        start = gl.where(start == 0, now, start)
        if now - start > timeout_ticks:
            stop_on_fault()
    return start


@gluon.jit
def _butterfly_sum(partials):
    """Sum ``partials`` as a cross-wave ``gl.sum`` of them does: lane ``i``
    adds lane ``i ^ n`` for ``n`` from half the count down to 1, and lane 0's
    sum is the result."""
    count: gl.constexpr = len(partials)
    gl.static_assert(count & (count - 1) == 0, "a butterfly takes 2**n partials")
    if count == 1:
        total = partials[0]
    elif count == 2:
        total = partials[0] + partials[1]
    else:
        gl.static_assert(count == 4, "the walk splits the rank 1, 2 or 4 ways")
        total = (partials[0] + partials[2]) + (partials[1] + partials[3])
    return total


@gluon.jit
def _rank_keys(
    slots_ptr, rows, timeout_ticks, PROGRAMS: gl.constexpr, BLOCK_M: gl.constexpr
):
    """Wait for every program's slot of every row and return the rows'
    largest keys (``[BLOCK_M]`` uint64), with the slots' offsets and mask.

    A slot holds a program's key plus one, so zero means not yet posted. A
    lane polls a run of one row's programs; each wave polls its rows on its
    own, and a row's lanes share a wave, so the rows' maxima need no LDS.
    """
    KS: gl.constexpr = gl.num_warps()
    ROWS_PER_WAVE: gl.constexpr = BLOCK_M // KS
    LANES_PER_ROW: gl.constexpr = 64 // ROWS_PER_WAVE
    RUN: gl.constexpr = triton.next_power_of_2(
        (PROGRAMS + LANES_PER_ROW - 1) // LANES_PER_ROW
    )
    gl.static_assert(BLOCK_M % KS == 0, "the waves split the rows")
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, RUN], [ROWS_PER_WAVE, LANES_PER_ROW, 1], [KS, 1, 1], [2, 1, 0]
    )
    m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    lane = gl.arange(0, LANES_PER_ROW, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    run = gl.arange(0, RUN, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    program = lane[None, :, None] * RUN + run[None, None, :]
    offsets = m[:, None, None] * PROGRAMS + program
    live = (m < rows)[:, None, None] & (program < PROGRAMS)
    got = gl.zeros([BLOCK_M, LANES_PER_ROW, RUN], gl.uint64, layout)
    waiting = True
    polls, start = 0, gl.full((), 0, gl.int64)
    while waiting:
        got = cdna4.buffer_load(slots_ptr, offsets, mask=live, other=1, cache=".cv")
        waiting = _any_lane(gl.max((got == 0).to(gl.int32), axis=2))
        if waiting:
            sleep_one()
            polls += 1
            start = _check_deadline(polls, start, timeout_ticks)
    return gl.max(gl.max(got, axis=2), axis=1) - 1, offsets, live


@gluon.jit
def _board_keys(
    board_ptr,
    stage,
    tag,
    rows,
    keys,
    timeout_ticks,
    WORLD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    out_layout: gl.constexpr,
):
    """Wait for every rank's keys of a step on this rank's board and return
    the rows' greedy draws (int32 ``[BLOCK_M]`` in ``out_layout``).

    The board holds, a stage, every rank's two tagged halves of each row's
    key; a lane polls one rank's row. Waves spin on their own lanes, then
    hand the keys over through ``keys`` (int64 LDS, a lane each).
    """
    KS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * KS
    gl.static_assert(WORLD * BLOCK_M <= LANES, "a lane polls one rank's row")
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [KS, 1], [1, 0])
    lane = gl.arange(0, LANES, gl.SliceLayout(1, layout))
    half = gl.arange(0, 2, gl.SliceLayout(0, layout))
    row = lane % BLOCK_M
    live = ((lane < WORLD * BLOCK_M) & (row < rows))[:, None] & (half < 2)[None, :]
    offsets = (stage * (WORLD * BLOCK_M) + lane)[:, None] * 2 + half[None, :]
    pairs = gl.zeros([LANES, 2], gl.int64, layout)
    waiting = True
    polls, start = 0, gl.full((), 0, gl.int64)
    while waiting:
        pairs = cdna4.buffer_load(board_ptr, offsets, mask=live, other=0, cache=".cv")
        late = live & ((pairs >> 32).to(gl.int32) != tag)
        waiting = _any_lane(gl.max(late.to(gl.int32), axis=1))
        if waiting:
            sleep_one()
            polls += 1
            start = _check_deadline(polls, start, timeout_ticks)
    shift = (32 - 32 * half).to(gl.int64)[None, :]
    keys.store(gl.sum((pairs & _LOW32_I64) << shift, axis=1))
    gl.barrier()
    best = keys.slice(0, BLOCK_M).load(out_layout).to(gl.uint64, bitcast=True)
    for source in gl.static_range(1, WORLD):
        best = gl.maximum(
            best,
            keys.slice(source * BLOCK_M, BLOCK_M)
            .load(out_layout)
            .to(gl.uint64, bitcast=True),
        )
    gl.barrier()
    drawn = _INT32_MAX - (best & _LOW32).to(gl.int32)
    return gl.where(drawn == _INT32_MAX, 0, drawn)


@gluon.jit
def _post_board(
    board_ptr,
    heaps,
    stage,
    tag,
    rows,
    keys,
    best,
    GROUP_RANK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SIGNAL_STORE: gl.constexpr,
):
    """Store this rank's rows' keys (``best``, uint64 ``[BLOCK_M]``), as two
    tagged halves each, on every rank's board."""
    KS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * KS
    WORLD: gl.constexpr = len(heaps)
    keys.slice(0, BLOCK_M).store(best.to(gl.int64, bitcast=True))
    gl.barrier()
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [KS, 1], [1, 0])
    lane = gl.arange(0, LANES, gl.SliceLayout(1, layout))
    half = gl.arange(0, 2, gl.SliceLayout(0, layout))
    key = keys.load(gl.SliceLayout(1, layout))
    gl.barrier()
    shift = (32 - 32 * half).to(gl.int64)[None, :]
    pairs = (tag.to(gl.int64) << 32) | ((key[:, None] >> shift) & _LOW32_I64)
    live = (lane < rows)[:, None] & (half < 2)[None, :]
    offsets = ((stage * WORLD + GROUP_RANK) * BLOCK_M + lane)[:, None] * 2 + half[
        None, :
    ]
    offset = board_ptr.to(gl.uint64) - heaps[GROUP_RANK]
    for peer in gl.static_range(WORLD):
        peer_board = gl.multiple_of((heaps[peer] + offset).to(board_ptr.dtype), 16)
        cdna4.buffer_store(pairs, peer_board, offsets, mask=live, cache=SIGNAL_STORE)


@gluon.jit(
    launch_metadata=_walk_launch_metadata,
    do_not_specialize=(
        "logits_step_stride",
        "logits_row_stride",
        "anchor_stride",
        "token_row_stride",
        "token_col_stride",
        "rows",
        "steps",
        "vocab_start",
        "timeout_ticks",
    ),
    do_not_specialize_on_alignment=("anchors_ptr", "tokens_ptr"),
)
def gluon_draft_markov_walk_gfx950(
    logits_ptr,
    projection_ptr,
    embedding_ptr,
    anchors_ptr,
    tokens_ptr,
    slots_ptr,
    board_ptr,
    calls_ptr,
    heaps,
    logits_step_stride,
    logits_row_stride,
    anchor_stride,
    token_row_stride,
    token_col_stride,
    rows,
    steps,
    vocab_start,
    timeout_ticks,
    V: gl.constexpr,
    PROJ_ROWS: gl.constexpr,
    VOCAB: gl.constexpr,
    RANK: gl.constexpr,
    GROUP_RANK: gl.constexpr,
    SIGNAL_STORE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Every greedy step of a Markov walk over this rank's shard, in one launch.

    Each program keeps its ``BLOCK_N`` projection rows in registers for the
    whole walk and computes its columns' keys of each step
    (:func:`gluon_draft_markov_shard_keys_gfx950`'s, bit for bit). It posts
    its rows' best to ``slots``; program 0 takes the rows' best over every
    program and stores it on every rank's ``board``, and each program reads
    every rank's keys of the step from its own board, draws the tokens and
    takes the next step. Every program must be resident at once: the grid is
    one program per ``BLOCK_N`` columns, at most one a compute unit.

    ``logits`` holds ``steps`` steps of ``[rows, V]`` base logits,
    ``logits_step_stride`` apart; ``tokens`` gets the anchors (a negative
    padding id records as 0) in column 0 and step ``k``'s tokens in column
    ``k + 1``. ``slots`` (uint64 ``[2, BLOCK_M, programs]``, a bank by step
    parity) start and end at zero. ``board`` (int64 ``[2, R, BLOCK_M, 2]``
    in the symmetric heaps ``heaps``) holds pairs tagged by ``calls``, the
    walks' int32 count of steps, which the walk advances. A wait for a
    program or a peer that takes ``timeout_ticks`` of the 100 MHz clock stops
    the launch with a memory fault, which fails the process
    (``_check_deadline``).
    """
    KS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * KS
    KITER: gl.constexpr = KS * BLOCK_K
    ITERS: gl.constexpr = RANK // KITER
    WORLD: gl.constexpr = len(heaps)
    gl.static_assert(RANK % KITER == 0, "the waves' K steps must tile the rank")
    gl.static_assert(BLOCK_M == _WALK_ROWS, "slots and boards hold WALK_MAX_ROWS")
    PROGRAMS: gl.constexpr = (V + BLOCK_N - 1) // BLOCK_N
    tile = gl.program_id(0)

    # Waves split the columns, each over the whole rank. The rank's chunks of
    # BLOCK_K are the step kernel's waves' K slices: chunk c accumulates
    # into partial c % KS, and the partials combine in that kernel's
    # cross-wave reduction order, so the bias matches it bit for bit.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, KS]
    )
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    lane_l: gl.constexpr = gl.BlockedLayout([1], [64], [KS], [0])
    lanes = gl.arange(0, LANES, lane_l)
    # Per-row values change layout through LDS, so each row has one lane.
    keys = gl.allocate_shared_memory(
        gl.int64, [LANES], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    w_k = gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_l))
    w_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_l))
    w_offs = (
        w_k[:, None] + gl.minimum(tile * BLOCK_N + w_n, PROJ_ROWS - 1)[None, :] * RANK
    )
    weights = ()
    for chunk in gl.static_range(KS * ITERS):
        weights += (
            cdna4.buffer_load(projection_ptr, w_offs + chunk * BLOCK_K, cache=".cg"),
        )

    tok_l: gl.constexpr = gl.SliceLayout(1, a_l)
    a_m = gl.arange(0, BLOCK_M, tok_l)
    a_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_l))
    a_ok = a_m < rows
    a_mask = a_ok[:, None] & (a_k < BLOCK_K)[None, :]
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    col = tile * BLOCK_N + o_n
    mask = (o_m < rows)[:, None] & (col < V)[None, :]
    ids = (_INT32_MAX - (vocab_start + col)).to(gl.uint64)

    # Anchor and token rows, and token steps, lie a runtime stride apart:
    # their offsets are 64-bit products.
    a_row = a_m.to(gl.int64)
    token = gl.load(anchors_ptr + a_row * anchor_stride, mask=a_ok, other=0).to(
        gl.int32
    )
    token_rows = tokens_ptr + a_row * token_row_stride
    if tile == 0:
        gl.store(token_rows, gl.maximum(token, 0), mask=a_ok)
    calls = gl.load(calls_ptr)
    for k in range(steps):
        # A step's base advances in int64; its rows stay 32-bit offsets.
        base = cdna4.buffer_load(
            logits_ptr + k.to(gl.int64) * logits_step_stride,
            o_m[:, None] * logits_row_stride + col[None, :],
            mask=mask,
            other=0.0,
        )
        if k > 0:
            # Tags are odd, so a zeroed board never matches.
            token = _board_keys(
                board_ptr,
                (calls + k - 1) & 1,
                ((calls + k - 1) << 1) | 1,
                rows,
                keys,
                timeout_ticks,
                WORLD,
                BLOCK_M,
                tok_l,
            )
            if tile == 0:
                gl.store(
                    token_rows + k.to(gl.int64) * token_col_stride,
                    token,
                    mask=a_ok,
                )
        lookup = gl.minimum(gl.maximum(token, 0), VOCAB - 1)
        a_offs = a_k[None, :] + lookup[:, None] * RANK
        rows_in = ()
        for chunk in gl.static_range(KS * ITERS):
            rows_in += (
                cdna4.buffer_load(
                    embedding_ptr, a_offs + chunk * BLOCK_K, mask=a_mask, other=0.0
                ),
            )
        partials = ()
        for wave in gl.static_range(KS):
            acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
            for it in gl.static_range(ITERS):
                acc = cdna4.mfma(rows_in[it * KS + wave], weights[it * KS + wave], acc)
            partials += (acc,)
        bias = _butterfly_sum(partials)
        bias = gl.where((col < PROJ_ROWS)[None, :], bias, 0.0)
        correction = bias.to(projection_ptr.dtype.element_ty).to(gl.float32)
        value = (base.to(gl.float32) + correction).to(base.dtype).to(gl.float32)
        eligible = mask & (value == value)
        value = gl.where(value == 0.0, 0.0, value)
        bits = value.to(gl.uint32, bitcast=True)
        ordered = gl.where((bits & _SIGN32) != 0, bits ^ _LOW32, bits | _SIGN32)
        key = (ordered.to(gl.uint64) << 32) | ids[None, :]
        key = gl.where(eligible, key, 0)
        row_key = gl.max(key, axis=1)

        # Post this program's keys plus one (zero is "not yet"), a lane a row.
        bank = slots_ptr + (k & 1) * (BLOCK_M * PROGRAMS)
        keys.slice(0, BLOCK_M).store((row_key + 1).to(gl.int64, bitcast=True))
        gl.barrier()
        posted = keys.load(lane_l)
        gl.barrier()
        gl.atomic_store(
            bank + lanes * PROGRAMS + tile,
            posted.to(gl.uint64, bitcast=True),
            mask=lanes < rows,
            sem="relaxed",
            scope="gpu",
        )
        if tile == 0:
            best, offsets, live = _rank_keys(
                bank, rows, timeout_ticks, PROGRAMS, BLOCK_M
            )
            # The other bank's re-arm, a step ago, lands before any program
            # can see this step's keys and post the next step into it.
            wait_vmem()
            gl.barrier()
            _post_board(
                board_ptr,
                heaps,
                (calls + k) & 1,
                ((calls + k) << 1) | 1,
                rows,
                keys,
                best,
                GROUP_RANK,
                BLOCK_M,
                SIGNAL_STORE,
            )
            cdna4.buffer_store(
                gl.zeros_like(offsets).to(gl.uint64),
                bank,
                offsets,
                mask=live,
                cache=".wt",
            )
    if tile == 0:
        if steps > 0:
            drawn = _board_keys(
                board_ptr,
                (calls + steps - 1) & 1,
                ((calls + steps - 1) << 1) | 1,
                rows,
                keys,
                timeout_ticks,
                WORLD,
                BLOCK_M,
                tok_l,
            )
            gl.store(
                token_rows + steps.to(gl.int64) * token_col_stride,
                drawn,
                mask=a_ok,
            )
            gl.store(calls_ptr, calls + steps)


def supports_gluon_draft_markov_walk_gfx950(
    rows: int, columns: int, rank: int, world_size: int
) -> bool:
    """Whether one launch serves a whole walk of ``rows`` rows over a
    ``columns``-wide shard of a rank-``rank`` Markov head, exchanging keys
    over ``world_size`` ranks.

    Every program must be resident at once: one per 128 columns, at most one
    a compute unit. Four waves split the rank in power-of-two K blocks of the
    step kernel's, and a program's projection rows stay in registers for the
    whole walk (128 VGPRs a lane at rank 512), so the rank is 128, 256 or
    512. The rows fit one slot tile, and a board poll takes a lane per
    rank's row.
    """
    programs = triton.cdiv(columns, _WALK_BLOCK_N)
    return (
        columns > 0
        and rank in (128, 256, 512)
        and 0 < rows <= WALK_MAX_ROWS
        and 1 <= world_size <= 8
        and programs <= torch.cuda.get_device_properties().multi_processor_count
    )


def walk_slot_words(columns: int) -> int:
    """uint64 slot words of a walk over a ``columns``-wide shard."""
    return 2 * WALK_MAX_ROWS * triton.cdiv(columns, _WALK_BLOCK_N)


def walk_board_shape(world_size: int) -> tuple[int, int, int, int]:
    """int64 board of a walk over ``world_size`` ranks, on the symmetric heap."""
    return (2, world_size, WALK_MAX_ROWS, 2)


def launch_gluon_draft_markov_walk_gfx950(
    block_logits: torch.Tensor,
    anchors: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    vocab_start: int,
    slots: torch.Tensor,
    tokens_out: torch.Tensor,
    *,
    board: torch.Tensor,
    calls: torch.Tensor,
    heaps: tuple[int, ...],
    rank: int,
    signal_store: str,
    timeout_ns: int,
) -> torch.Tensor:
    """Run every greedy step of a Markov walk over this rank's shard.

    Every rank of ``heaps`` calls with the same rows and steps, in one stream
    order.

    Args:
        block_logits: BF16 ``[S, B, V]`` base logits of the ``S`` steps, unit
            column stride.
        anchors: int32/int64 ``[B]`` ids the walk starts from, any stride.
        embedding: BF16 contiguous ``[VOCAB, RANK]`` Markov table.
        projection: BF16 contiguous ``[P, RANK]`` projection rows of the
            shard's first ``P <= V`` columns; later columns take no bias.
        vocab_start: Global id of the shard's column 0.
        slots: Zeroed uint64 ``[>= walk_slot_words(V)]`` (left zeroed).
        tokens_out: int32/int64 ``[B, S + 1]``: the anchors (negative padding
            ids as 0), then each step's tokens.
        board: This rank's zeroed int64 ``walk_board_shape(R)`` board in the
            symmetric heap at ``heaps[rank]``.
        calls: The board's int32 count of steps; advanced by ``S``.
        heaps: Every rank's symmetric heap base.
        rank: This rank's index in ``heaps``.
        signal_store: Cache modifier of a store into a peer's board.
        timeout_ns: Longest wait for a program or a peer; a longer one stops
            the launch with a memory fault, which fails the process.

    Returns:
        ``tokens_out``.
    """
    steps, rows, columns = block_logits.shape
    vocab, latent = embedding.shape
    if not supports_gluon_draft_markov_walk_gfx950(rows, columns, latent, len(heaps)):
        raise ValueError(
            f"Markov walk does not support B={rows}, V={columns}, rank={latent}, "
            f"world={len(heaps)}"
        )
    if block_logits.dtype != torch.bfloat16 or block_logits.stride(2) != 1:
        raise ValueError("Markov walk logits must be BF16 with unit column stride")
    for name, table in (("embedding", embedding), ("projection", projection)):
        if table.dtype != torch.bfloat16 or not table.is_contiguous():
            raise ValueError(f"Markov {name} must be contiguous BF16")
        if table.numel() * table.element_size() >= _MAX_BUFFER_BYTES:
            raise ValueError(f"Markov {name} exceeds 32-bit buffer offsets")
    if projection.ndim != 2 or projection.shape[1] != latent:
        raise ValueError(f"projection must be [P, {latent}]")
    proj_rows = projection.shape[0]
    if not 0 < proj_rows <= columns:
        raise ValueError(f"projection rows {proj_rows} must lie in (0, {columns}]")
    # A step's slice is read through 32-bit offsets from its own base.
    if (rows - 1) * block_logits.stride(1) + columns > _MAX_BUFFER_BYTES // 2:
        raise ValueError("Markov walk logits rows exceed 32-bit buffer offsets")
    if anchors.shape != (rows,) or anchors.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"anchors must be int32/int64 [{rows}]")
    if tokens_out.shape != (rows, steps + 1) or tokens_out.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"tokens_out must be int32/int64 [{rows}, {steps + 1}]")
    if slots.dtype != torch.uint64 or slots.numel() < walk_slot_words(columns):
        raise ValueError("Markov walk slots do not cover the walk")
    if (
        board.dtype != torch.int64
        or tuple(board.shape) != walk_board_shape(len(heaps))
        or calls.dtype != torch.int32
    ):
        raise ValueError("Markov walk board does not cover the group")
    if not 0 <= vocab_start <= 2**31 - 1 - columns:
        raise ValueError("Markov walk ids must fit in int32")
    block_m, block_k, num_warps = _config(rows, latent)
    gluon_draft_markov_walk_gfx950[(triton.cdiv(columns, _WALK_BLOCK_N),)](
        block_logits,
        projection,
        embedding,
        anchors,
        tokens_out,
        slots,
        board,
        calls,
        heaps,
        block_logits.stride(0),
        block_logits.stride(1),
        anchors.stride(0),
        tokens_out.stride(0),
        tokens_out.stride(1),
        rows,
        steps,
        vocab_start,
        max(1, timeout_ns // _TICK_NS),
        V=columns,
        PROJ_ROWS=proj_rows,
        VOCAB=vocab,
        RANK=latent,
        GROUP_RANK=rank,
        SIGNAL_STORE=signal_store,
        BLOCK_M=block_m,
        BLOCK_N=_WALK_BLOCK_N,
        BLOCK_K=block_k,
        num_warps=num_warps,
        **extern_compile_options(),
    )
    return tokens_out
