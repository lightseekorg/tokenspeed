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

"""One greedy step of a DSpark Markov walk over a vocabulary shard, for gfx950.

A step continues from the previous step's tokens (an anchor column, or the
keys every shard emitted), adds each row's Markov bias ``embedding[token] @
projection.T`` to the step's base logits of this rank's shard and emits one
packed key per row: the ordered bits of the row's largest biased logit above
the negated global id, top bit flipped, so the largest int64 key over every
shard (an all-reduce MAX) is the greedy token. The bias GEMV is a batched MFMA whose batch dimension is the wave
(waves split the rank), as in the decode GEMV's MFMA tile; programs take
``BLOCK_N`` shard columns each, raise the rows' keys in a workspace and the
last program to arrive publishes and re-arms them.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "MAX_ROWS",
    "gluon_draft_markov_shard_keys_gfx950",
    "launch_gluon_draft_markov_shard_keys_gfx950",
    "supports_gluon_draft_markov_shard_keys_gfx950",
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
    # gl.arange takes power-of-two extents: start from the largest that fits.
    block_k = 1 << (block_k.bit_length() - 1)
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
