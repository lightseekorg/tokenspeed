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

"""A vocabulary-parallel LM head and its greedy token in one launch (gfx950).

Each rank holds a shard of the BF16 LM head. The launch runs the decode
GEMV's tiles (``gemm/fp16/gemv.py``: its FP32 sums, at this launch's tile
heights) over the shard, rounds every logit to BF16 as the GEMV's output
does, and reduces the
logits to the argmax key of ``vocab_parallel_argmax.argmax_key``: the largest
BF16 value, ties toward the lowest global token id; NaN logits never win (the
local argmax's sanitized form). Each program keeps its rows' best key and
merges it into one of the workspace's buckets with an atomic MAX, then
arrives at its bucket's count; the program completing a bucket arrives at the
launch's count of complete buckets. The program completing the last bucket
takes the merged keys (resetting the workspace for the next launch) and, in a
tensor-parallel group, runs the Lamport all-reduce MAX of
those words over the group's prepared mailbox (the protocol and mailbox of
``iris_lamport_word_max``, whose call counter it advances), then writes each
row's token id. A row whose logits are all NaN reports -1.

The last program waits for every rank's words while the other programs of
its launch have finished, so a peer that starts its launch later only delays
it.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import gemv

cdna4 = gl.amd.cdna4

__all__ = [
    "MAX_ROWS",
    "launch_gluon_lm_head_argmax_gfx950",
    "lm_head_argmax_workspace_gfx950",
    "supports_gluon_lm_head_argmax_gfx950",
]

# Rows of one launch: the decode GEMV's tiles.
MAX_ROWS = gemv.MAX_M
# (N, K) -> {row bucket (1, 2-4, 5-8, 9-16 rows as 1, 4, 8, 16): output rows
# a program} measured faster for this launch than the decode GEMV's own
# tiling in cold-weight graph replay on MI355X: its programs carry an
# epilogue, and a tile height that is not a power of 2 keeps the programs'
# weight streams off the same memory channels.
ROWS_PER_PROGRAM: dict[tuple[int, int], dict[int, int]] = {
    # GLM-5.3-Flash's LM head at TP4: 26 rows (1490 programs) against the
    # GEMV's 64 at one row (53.1 vs 62.5 us), 16 at 2-4 rows (52.7 vs 54.2)
    # and 32 from 5 rows (53.2-55.8 vs 64.6-65.3).
    (38720, 4096): {1: 26, 4: 26, 8: 26, 16: 26},
}


def _row_bucket(m: int) -> int:
    return 1 if m == 1 else 4 if m <= 4 else 8 if m <= 8 else MAX_ROWS


def _tiling(m: int, n: int, k: int, cus: int) -> tuple[int, int, int, int, int, int]:
    return gemv.gemv_a16w16_tiling_gfx950(
        m, n, k, cus, ROWS_PER_PROGRAM.get((n, k), {}).get(_row_bucket(m))
    )


KEY_MIN = -(1 << 63)
_KEY_MIN = gl.constexpr(KEY_MIN)
# The workspace (int64): the count of complete buckets, then from _KEYS the
# BUCKETS sets of MAX_ROWS keys, then from _ARRIVALS each bucket's count of
# arrived programs, ARRIVAL_STRIDE words (256 bytes) apart. Program p merges
# its keys into bucket p % BUCKETS with atomic MAXes and arrives at that
# bucket's count: few programs share an address (device-scope atomics on one
# address serialize, and a launch has up to thousands of programs), and the
# last program reads every bucket's keys in one round of loads.
BUCKETS = 64
_BUCKETS = gl.constexpr(BUCKETS)
_SLOT = gl.constexpr(MAX_ROWS)
ARRIVAL_STRIDE = 32
_ARRIVAL_STRIDE = gl.constexpr(ARRIVAL_STRIDE)
_KEYS = gl.constexpr(ARRIVAL_STRIDE)
_ARRIVALS = gl.constexpr(ARRIVAL_STRIDE + BUCKETS * MAX_ROWS)
WORKSPACE_WORDS = ARRIVAL_STRIDE + BUCKETS * MAX_ROWS + BUCKETS * ARRIVAL_STRIDE
_EMPTY = gl.constexpr(0x80000000)
_WORLD_SIZES = (1, 2, 4, 8)


@gluon.jit
def _argmax_key(value, index):
    """``vocab_parallel_argmax.argmax_key`` of FP32 ``value`` at int64
    ``index``: an int64 whose MAX picks the largest value, ties to the lowest
    index. NaN maps to the minimum key (an invalid candidate)."""
    bits = value.to(gl.int32, bitcast=True)
    bits = gl.where(value == 0.0, 0, bits)
    ordered = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(gl.int64)
    key = (ordered << 32) | (0xFFFFFFFF - index)
    return gl.where(value != value, _KEY_MIN, key)


@gluon.jit
def _lamport_max(
    words,
    lane,
    rows,
    mailbox,
    calls_ptr,
    heaps,
    RANK: gl.constexpr,
    SLOT_ROWS: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
):
    """``iris_lamport_word_max`` of the int64 ``words`` held one a lane
    (lane ``lane`` < ``rows``): every rank pushes its words as four 16-bit
    pieces into its slot of every rank's mailbox stage (by the parity of the
    group's call counter), waits for every rank's slot, restores the empty
    markers and keeps the largest. Returns the reduced words."""
    W: gl.constexpr = len(heaps)
    NW: gl.constexpr = gl.num_warps()
    SLOT: gl.constexpr = SLOT_ROWS * 4
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [NW, 1], [1, 0])
    piece = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
    shift = (16 * piece).to(gl.int64)[None, :]
    lane2 = gl.convert_layout(lane, gl.SliceLayout(1, layout))
    words = gl.convert_layout(words, gl.SliceLayout(1, layout))
    in_rows = (lane2 < rows)[:, None]
    calls = gl.load(calls_ptr)
    # The int32 count wraps negative; & keeps the parity where % would not.
    stage = (calls & 1) * (W * SLOT)
    pieces = ((words[:, None] >> shift) & 0xFFFF).to(gl.uint32)
    offsets = stage + RANK * SLOT + lane2[:, None] * 4 + piece[None, :]
    base = mailbox.to(gl.uint64) - heaps[RANK]
    for peer in gl.static_range(W):
        ptr = (heaps[peer] + base).to(mailbox.dtype)
        cdna4.buffer_store(pieces, ptr, offsets, mask=in_rows, cache=PEER_STORE_CACHE)
    own = stage + lane2[:, None] * 4 + piece[None, :]
    received = ()
    for _ in gl.static_range(W):
        received += (gl.zeros(pieces.shape, gl.uint32, layout),)
    waiting = True
    while waiting:
        # Every source's read first; arrived words stay until restored.
        missing = gl.zeros(lane2.shape, gl.int32, gl.SliceLayout(1, layout))
        loaded = ()
        for source in gl.static_range(W):
            arrived = cdna4.buffer_load(
                mailbox, source * SLOT + own, mask=in_rows, other=0, cache=".cv"
            )
            loaded += (arrived,)
            missing |= gl.max((arrived == _EMPTY).to(gl.int32), 1)
        received = loaded
        waiting = gl.max(missing, axis=0) != 0
    best = gl.sum(received[0].to(gl.int64) << shift, 1)
    for source in gl.static_range(1, W):
        best = gl.maximum(best, gl.sum(received[source].to(gl.int64) << shift, 1))
    for source in gl.static_range(W):
        cdna4.buffer_store(
            gl.full(pieces.shape, _EMPTY, gl.uint32, layout),
            mailbox,
            source * SLOT + own,
            mask=in_rows,
            cache=".wt",
        )
    gl.store(calls_ptr, calls + 1)
    return gl.convert_layout(best, lane.type.layout)


@gluon.jit
def _finish(
    ws_ptr,
    ids_ptr,
    M,
    mailbox,
    calls_ptr,
    heaps,
    RANK: gl.constexpr,
    SLOT_ROWS: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
):
    """The last program's part: the merged keys a row (the workspace reset
    for the next launch), the group's word MAX of them and the token ids."""
    NW: gl.constexpr = gl.num_warps()
    # Every bucket's keys in one round of loads, reduced over the buckets;
    # the buckets back to the minimum key and the counts to 0 for the next
    # launch.
    bl: gl.constexpr = gl.BlockedLayout([1, _SLOT], [64, 1], [NW, 1], [1, 0])
    b = gl.arange(0, _BUCKETS, gl.SliceLayout(1, bl))
    r = gl.arange(0, _SLOT, gl.SliceLayout(0, bl))
    at = _KEYS + b[:, None] * _SLOT + r[None, :]
    keys = cdna4.buffer_load(ws_ptr, at, cache=".cv")
    merged = gl.max(keys, axis=0)
    gl.store(ws_ptr + at, gl.full(keys.shape, _KEY_MIN, gl.int64, bl))
    gl.store(
        ws_ptr + _ARRIVALS + b * _ARRIVAL_STRIDE,
        gl.full(b.shape, 0, gl.int64, gl.SliceLayout(1, bl)),
    )
    gl.store(ws_ptr, 0)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    lane = gl.arange(0, 64 * NW, lanes)
    live = lane < M
    words = gl.full(lane.shape, _KEY_MIN, gl.int64, lanes)
    for row in gl.static_range(_SLOT):
        words = gl.where(
            lane == row, gl.max(gl.where(r == row, merged, _KEY_MIN), axis=0), words
        )
    if len(heaps) > 1:
        words = _lamport_max(
            words,
            lane,
            M,
            mailbox,
            calls_ptr,
            heaps,
            RANK,
            SLOT_ROWS,
            PEER_STORE_CACHE,
        )
    ids = gl.where(words == _KEY_MIN, -1, 0xFFFFFFFF - (words & 0xFFFFFFFF))
    gl.store(ids_ptr + lane, ids, mask=live)


@gluon.jit(do_not_specialize=("M", "vocab_offset"))
def gluon_lm_head_argmax_gfx950(
    x_ptr,
    w_ptr,
    logits_ptr,
    ids_ptr,
    ws_ptr,
    mailbox,
    calls_ptr,
    heaps,
    M,
    N,
    rows,
    stride_xm,
    stride_lm,
    vocab_offset,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    RANK: gl.constexpr,
    SLOT_ROWS: gl.constexpr,
    WITH_LOGITS: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
):
    """Output columns ``[pid * rows, (pid + 1) * rows)`` of every row (the
    decode GEMV's program), their BF16 logits (to ``logits_ptr`` with
    ``WITH_LOGITS``) and their best key a row into the workspace; the last
    program also the group's reduction and the token ids."""
    tile = gl.program_id(0)
    NW: gl.constexpr = gl.num_warps()
    if BLOCK_M == 1:
        if STAGES > 0:
            out, rn, col = gemv.staged_tile_values(
                tile, x_ptr, w_ptr, N, rows, K, BLOCK_N, STAGES
            )
        else:
            out, rn, col = gemv.fma_tile_values(
                tile, x_ptr, w_ptr, N, rows, K, BLOCK_N, BLOCK_K
            )
        ok = (rn < rows) & (col < N)
        logit = out.to(gl.bfloat16)
        if WITH_LOGITS:
            cdna4.buffer_store(logit, logits_ptr, col, mask=ok)
        key = _argmax_key(logit.to(gl.float32), (col + vocab_offset).to(gl.int64))
        best = gl.max(gl.where(ok, key, _KEY_MIN), axis=0)
        gl.atomic_max(
            ws_ptr + _KEYS + (tile % _BUCKETS) * _SLOT,
            best,
            sem="relaxed",
            scope="gpu",
        )
    else:
        out, o_m, col, col_ok = gemv.mfma_tile_values(
            tile,
            x_ptr,
            w_ptr,
            w_ptr,
            M,
            N,
            rows,
            stride_xm,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            False,
        )
        logit = out.to(gl.bfloat16)
        ok = (o_m < M)[:, None] & col_ok[None, :]
        if WITH_LOGITS:
            cdna4.buffer_store(
                logit, logits_ptr, o_m[:, None] * stride_lm + col[None, :], mask=ok
            )
        key = _argmax_key(
            logit.to(gl.float32), (col + vocab_offset).to(gl.int64)[None, :]
        )
        best = gl.max(gl.where(ok, key, _KEY_MIN), axis=1)
        gl.atomic_max(
            ws_ptr + _KEYS + (tile % _BUCKETS) * _SLOT + o_m,
            best,
            mask=o_m < M,
            sem="relaxed",
            scope="gpu",
        )
    # Every wave's MAXes complete before the program arrives. Relaxed: the
    # wait makes them land at the L2 (where atomics are performed), which the
    # last program reads past its caches; an acq_rel atomic adds cache
    # maintenance to every program.
    _extern.release_wait_vmem()
    gl.barrier()
    programs = gl.num_programs(0)
    bucket = tile % _BUCKETS
    members = (programs - bucket + _BUCKETS - 1) // _BUCKETS
    joined = gl.atomic_add(
        ws_ptr + _ARRIVALS + bucket * _ARRIVAL_STRIDE, 1, sem="relaxed", scope="gpu"
    )
    if joined == members - 1:
        # This program completes its bucket: the bucket's other programs
        # arrived after their MAXes landed, so the bucket's keys are final.
        complete = gl.atomic_add(ws_ptr, 1, sem="relaxed", scope="gpu")
        if complete == gl.minimum(programs, _BUCKETS) - 1:
            _finish(
                ws_ptr,
                ids_ptr,
                M,
                mailbox,
                calls_ptr,
                heaps,
                RANK,
                SLOT_ROWS,
                PEER_STORE_CACHE,
            )


def supports_gluon_lm_head_argmax_gfx950(m: int, n: int, k: int, world: int) -> bool:
    """Whether the launch serves ``m`` rows of an ``[n, k]`` BF16 shard in a
    group of ``world`` ranks."""
    return (
        1 <= m <= MAX_ROWS
        and world in _WORLD_SIZES
        and gemv.supports_gluon_gemv_a16w16_gfx950(m, n, k)
        and n * (world + 1) < 1 << 32
    )


def lm_head_argmax_workspace_gfx950(device: torch.device) -> torch.Tensor:
    """A launch's workspace: int64 ``[WORKSPACE_WORDS]``, its counts 0 and its
    keys the minimum key between launches (the layout at ``BUCKETS``). Every
    launch leaves it so."""
    ws = torch.zeros(WORKSPACE_WORDS, dtype=torch.int64, device=device)
    ws[_KEYS.value : _ARRIVALS.value] = KEY_MIN
    return ws


def launch_gluon_lm_head_argmax_gfx950(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_offset: int,
    workspace: torch.Tensor,
    out: torch.Tensor,
    logits: torch.Tensor | None,
    mailbox: torch.Tensor | None,
    calls: torch.Tensor | None,
    heaps: tuple[int, ...],
    rank: int,
    slot_rows: int,
    peer_store_cache: str,
) -> torch.Tensor:
    """Run the LM head shard and the group's greedy token ids in one launch.

    Args:
        hidden: ``[M, K]`` BF16 rows with unit inner stride, ``M <= 16``.
        weight: Contiguous ``[N, K]`` BF16 LM head shard; row ``i`` is token
            ``vocab_offset + i``.
        vocab_offset: This rank's first token id.
        workspace: From :func:`lm_head_argmax_workspace_gfx950`; one launch at
            a time uses it.
        out: int64 ``[M]``: the rows' token ids (the same on every rank).
        logits: Optional BF16 ``[M, N]`` with unit inner stride: this rank's
            logits; None skips the store.
        mailbox, calls: The group's prepared Lamport word-MAX mailbox
            (uint32 ``[2, world, slot_rows, 4]`` on the symmetric heap) and
            its int32 call counter, which the launch advances; None for one
            rank.
        heaps: The group's symmetric heap bases in rank order (one entry for
            one rank).
        rank: This rank in the group.
        slot_rows: The mailbox's rows a rank slot (``M`` at most).
        peer_store_cache: The cache modifier of the stores into peers'
            mailboxes (``IrisArchPolicy.peer_signal_store``).

    Returns:
        ``out``.
    """
    m, k = hidden.shape
    n = weight.shape[0]
    world = len(heaps)
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("the LM head argmax takes BF16 hidden rows and weights")
    if hidden.stride(1) != 1 or not weight.is_contiguous() or weight.shape[1] != k:
        raise ValueError("hidden rows need a unit inner stride, the weight [N, K] rows")
    if not supports_gluon_lm_head_argmax_gfx950(m, n, k, world):
        raise ValueError(
            f"no LM head argmax launch for M={m}, N={n}, K={k}, world={world}"
        )
    if out.shape != (m,) or out.dtype != torch.int64:
        raise ValueError("out must be int64 [M]")
    if workspace.shape != (WORKSPACE_WORDS,) or workspace.dtype != torch.int64:
        raise ValueError("workspace must come from lm_head_argmax_workspace_gfx950")
    cus = torch.cuda.get_device_properties(hidden.device).multi_processor_count
    if logits is not None and (
        logits.shape != (m, n)
        or logits.dtype != torch.bfloat16
        or logits.stride(1) != 1
    ):
        raise ValueError("logits must be BF16 [M, N] with a unit inner stride")
    if world > 1 and (mailbox is None or calls is None or m > slot_rows):
        raise ValueError("a group launch needs its prepared mailbox for M rows")
    rows, block_m, block_n, block_k, stages, num_warps = _tiling(m, n, k, cus)
    placeholder = workspace
    gluon_lm_head_argmax_gfx950[(triton.cdiv(n, rows),)](
        hidden,
        weight,
        placeholder if logits is None else logits,
        out,
        workspace,
        placeholder if mailbox is None else mailbox,
        placeholder if calls is None else calls,
        tuple(heaps),
        m,
        n,
        rows,
        hidden.stride(0),
        0 if logits is None else logits.stride(0),
        vocab_offset,
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        STAGES=stages,
        RANK=rank,
        SLOT_ROWS=slot_rows,
        WITH_LOGITS=logits is not None,
        PEER_STORE_CACHE=peer_store_cache,
        num_warps=num_warps,
        **extern_compile_options(),
    )
    return out
