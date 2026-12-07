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

"""Weight-streaming dense16 GEMM on gfx950 for wide weights and few rows.

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous. One
persistent program per CU and row tile (up to 64 rows at K = 2048) streams a
contiguous range of 16-column weight slabs from HBM once. The activation stays in
registers for the whole launch: the four waves split K, each holding its
quarter of ``A`` as MFMA operands, and the weight streams through registers
in row-contiguous 16-byte loads, one slab ahead of the MFMAs. The waves' K
partials meet in one cross-wave sum per slab, and the BF16 results collect in
LDS until the program writes them out together. See the kernel's README entry
for the measurements behind each choice.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16._launch import (
    check_alignment,
    check_bf16_operands,
    num_cus,
)

cdna4 = gl.amd.cdna4

# Waves per program; each owns a slice of every K iteration. A weight too big
# for the last-level cache is read once from HBM by 4 waves a program; a
# smaller one is re-read by several row tiles from the cache, so its row tiles
# are 16 rows and the 8 waves each keep an eighth of the activation.
_K_SLICES_BIG_WEIGHT = 4
_K_SLICES_SMALL_WEIGHT = 8
# Weights up to this size stay in the 256 MB last-level cache (MALL) after the
# first row tile reads them.
_CACHED_WEIGHT_BYTES = 64 * 1024 * 1024
# Weight columns of one slab: one MFMA N tile.
_BLOCK_N = 16
# The activation slice a wave keeps is BLOCK_M x K / K_SLICES BF16 values; at
# most 1 KB a lane (256 VGPRs), so 64 rows at K = 2048 with 4 waves. Larger M takes several
# row tiles, each streaming the weight again.
_MAX_A_BYTES_PER_LANE = 1024
# LDS that collects a program's outputs before they are written out; the
# compiler's operand and cross-wave scratch take the rest of the 160 KB.
_STAGING_BYTES = 128 * 1024
# Where the activation is loaded in row-contiguous lanes (see
# ``_a_row_loads``): from this row tile of a big weight and from this many K
# iterations of a cached one.
_A_ROW_LOADS_MIN_BIG_TILE = 32
_A_ROW_LOADS_MIN_CACHED_K_ITERS = 2
# Base-address alignment the loads and stores assume (the launcher checks).
_ALIGN = gl.constexpr(16)


def _stream_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    row_tiles = triton.cdiv(m, args["BLOCK_M"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # The weight once a row tile, the activation once a program, the
        # output once.
        "bytes": 2 * (row_tiles * n * k + args["NUM_PROGRAMS"] * m * k + m * n),
    }


@gluon.jit
def _weight_iter(
    b_ptr,
    slab,
    it,
    offs,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    K_ITER: gl.constexpr,
):
    # One K iteration of one slab: the slab base advances in int64 (slab *
    # 16 * K reaches N * K), the in-slab offsets stay int32.
    base = gl.multiple_of(
        b_ptr + (slab.to(gl.int64) * (BLOCK_N * K) + it * K_ITER), _ALIGN
    )
    return cdna4.buffer_load(ptr=base, offsets=offs, cache=".cg")


@gluon.jit
def _slab_offsets(
    w_offs, w_k, wn, slab, N: gl.constexpr, K: gl.constexpr, BLOCK_N: gl.constexpr
):
    # Columns past N (only in a partial last slab) clamp onto the last weight
    # row; the output store drops them.
    if N % BLOCK_N == 0:
        return w_offs
    else:
        return w_k + gl.minimum(wn, N - 1 - slab * BLOCK_N)[None, None, :] * K


@gluon.jit(
    launch_metadata=_stream_launch_metadata,
    do_not_specialize=("M", "a_ptr", "b_ptr", "c_ptr"),
)
def gluon_mm_a16w16_stream_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_PROGRAMS: gl.constexpr,
    STAGED_SLABS: gl.constexpr,
    A_ROW_LOADS: gl.constexpr,
):
    """Program ``p`` computes slabs ``[q * S // P, (q + 1) * S // P)`` of
    row tile ``p // P``, ``q = p % P``.

    ``S = cdiv(N, 16)`` slabs of 16 output columns, ``P = NUM_PROGRAMS``.
    Wave ``w`` covers ``K[i * 4 * BLOCK_K + w * BLOCK_K :][:BLOCK_K]`` of
    every K iteration ``i``; ``STAGED_SLABS`` is the LDS output buffer's
    capacity in slabs. ``A_ROW_LOADS`` loads the activation in
    row-contiguous lanes and moves it to the operand registers through LDS
    (``_config`` says when that pays).
    """
    KS: gl.constexpr = gl.num_warps()
    BLOCK_N: gl.constexpr = 16
    K_ITER: gl.constexpr = KS * BLOCK_K
    gl.static_assert(K % K_ITER == 0, "K must be a whole number of K iterations")
    ITERS: gl.constexpr = K // K_ITER
    SLABS: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    p = gl.program_id(0)
    q = p % NUM_PROGRAMS
    row0 = (p // NUM_PROGRAMS) * BLOCK_M
    slab0 = q * SLABS // NUM_PROGRAMS
    slab1 = (q + 1) * SLABS // NUM_PROGRAMS
    # The kernel does not specialize its pointers (a binary per weight shape
    # and row tile); it states their 16-byte alignment, which the launcher
    # checks. Row-tile bases advance in int64.
    a_base = gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _ALIGN)
    c_base = c_ptr + row0.to(gl.int64) * N
    rows = M - row0

    # [K slices (= waves), rows, K]: the K slice is the MFMA batch dimension,
    # so each wave runs its own MFMA chain over its own part of K.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[KS, 1, 1]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    # Weight loads [K slices, BLOCK_K, BLOCK_N]: a lane reads 16 bytes of one
    # weight row, consecutive lanes continue the row (256 contiguous bytes at
    # BLOCK_K = 128), which streams faster than loading the MFMA operand
    # layout directly (16 rows x 64 bytes an instruction).
    LANES_K: gl.constexpr = BLOCK_K // 8 if BLOCK_K // 8 < 64 else 64
    w_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8, 1], [1, LANES_K, 64 // LANES_K], [KS, 1, 1], [1, 2, 0]
    )
    ws = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, w_layout)))
    wk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(2, w_layout)))
    wn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, w_layout)))
    w_k = ws[:, None, None] * BLOCK_K + wk[None, :, None]
    w_offs = w_k + wn[None, None, :] * K

    # The activation, once; rows past M clamp onto the last row (their
    # outputs are not stored). In the operand layout the four lanes that
    # share a 64-byte line of a row are 16 lanes apart, which measured as
    # slow as a request per lane (see the README); row-contiguous
    # lanes (the weight's layout) fetch each line once and reach the operand
    # registers through LDS.
    a_rows: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 64 // LANES_K, LANES_K], [KS, 1, 1], [2, 1, 0]
    )
    a_load: gl.constexpr = a_rows if A_ROW_LOADS else dot_a
    a_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, a_load)))
    a_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, a_load)))
    a_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, a_load)))
    a_offs = gl.minimum(a_m, rows - 1)[None, :, None] * K + (
        a_s[:, None, None] * BLOCK_K + a_k[None, None, :]
    )
    a_regs = ()
    for it in gl.static_range(ITERS):
        a_it = cdna4.buffer_load(ptr=a_base, offsets=a_offs + it * K_ITER)
        a_regs = a_regs + (gl.convert_layout(a_it, dot_a),)

    w_regs = ()
    for it in gl.static_range(ITERS):
        w_regs = w_regs + (
            _weight_iter(
                b_ptr,
                slab0,
                it,
                _slab_offsets(w_offs, w_k, wn, slab0, N, K, BLOCK_N),
                K,
                BLOCK_N,
                K_ITER,
            ),
        )

    staged = gl.allocate_shared_memory(
        c_ptr.dtype.element_ty,
        [STAGED_SLABS, BLOCK_M, BLOCK_N],
        gl.SwizzledSharedLayout(1, 1, 1, [1, 0]),
    )
    # Output rows of 8 contiguous columns, 16 bytes a lane.
    st_layout: gl.constexpr = gl.BlockedLayout([1, 8], [32, 2], [KS, 1], [1, 0])
    st_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, st_layout))
    st_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, st_layout))
    st_offs = st_m[:, None] * N + st_n[None, :]

    for slab in range(slab0, slab1):
        # Loading slab + 1 while slab's MFMAs run keeps one slab (64 KB at
        # K = 2048 per CU) in flight; the last slab reloads itself.
        nxt = gl.minimum(slab + 1, slab1 - 1)
        nxt_offs = _slab_offsets(w_offs, w_k, wn, nxt, N, K, BLOCK_N)
        acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
        for it in gl.static_range(ITERS):
            acc = cdna4.mfma(a_regs[it], gl.convert_layout(w_regs[it], dot_b), acc)
            w_regs = (
                w_regs[:it]
                + (_weight_iter(b_ptr, nxt, it, nxt_offs, K, BLOCK_N, K_ITER),)
                + w_regs[it + 1 :]
            )
        # Sum the waves' K partials; every slab's output waits in LDS: a
        # global store here would make every later weight wait drain all
        # outstanding loads (gfx9 counts stores and loads in one vmcnt).
        idx = (slab - slab0) % STAGED_SLABS
        staged.index(idx).store(gl.sum(acc, axis=0).to(c_ptr.dtype.element_ty))
        if (idx == STAGED_SLABS - 1) | (slab == slab1 - 1):
            gl.barrier()
            first = slab - idx
            for j in gl.static_range(STAGED_SLABS):
                col = (first + j) * BLOCK_N + st_n
                cdna4.buffer_store(
                    ptr=gl.multiple_of(c_base + (first + j) * BLOCK_N, _ALIGN),
                    offsets=st_offs,
                    stored_value=staged.index(j).load(st_layout),
                    mask=(st_m < rows)[:, None] & ((col < N) & (j <= idx))[None, :],
                )
            gl.barrier()


class _StreamConfig(NamedTuple):
    waves: int
    block_m: int
    block_k: int
    num_programs: int
    staged_slabs: int
    a_row_loads: bool


def _waves(N: int, K: int) -> int:
    """Waves a program runs: one K slice each."""
    if N * K * 2 <= _CACHED_WEIGHT_BYTES:
        return _K_SLICES_SMALL_WEIGHT
    return _K_SLICES_BIG_WEIGHT


def _max_row_tile(N: int, K: int) -> int:
    # Largest power-of-2 row tile whose activation slice fits a lane's budget.
    rows = _MAX_A_BYTES_PER_LANE * 64 * _waves(N, K) // (2 * K)
    return 1 << (rows.bit_length() - 1) if rows else 0


def _row_tile(M: int, N: int, K: int) -> int:
    if _waves(N, K) == _K_SLICES_SMALL_WEIGHT:
        return 16
    return min(max(16, triton.next_power_of_2(M)), _max_row_tile(N, K))


def _a_row_loads(waves: int, block_m: int, k_iters: int) -> bool:
    """Whether the activation is loaded in row-contiguous lanes.

    In the operand layout the four lanes that share a 64-byte line are 16
    lanes apart, which loads slower than neighbouring lanes (README);
    row-contiguous lanes avoid that and pay an LDS pass to reach the operand
    registers. Cold-cache and warm graph replay on MI350X: a cached weight's
    eight-wave programs gain 5-24% of the launch at 17-64 rows from two K
    iterations (K >= 2048) and tie with one (K 512 and 1024, launches at the
    launch floor); a big weight's four-wave programs gain 1-2% with 32- and
    64-row tiles (LM head) and lose up to 2% with a 16-row tile, whose
    activation is too small to repay the LDS pass.
    """
    if waves == _K_SLICES_SMALL_WEIGHT:
        return k_iters >= _A_ROW_LOADS_MIN_CACHED_K_ITERS
    return block_m >= _A_ROW_LOADS_MIN_BIG_TILE


def _config(M: int, N: int, K: int, cus: int) -> _StreamConfig:
    waves = _waves(N, K)
    block_m = _row_tile(M, N, K)
    # 128-element K slices (256 contiguous bytes a weight row) when K holds
    # whole iterations of them, else 64.
    block_k = 128 if K % (waves * 128) == 0 else 64
    slabs = triton.cdiv(N, _BLOCK_N)
    # A cached weight's row tiles share the CUs, a program streaming its slabs
    # for one row tile; the row tiles count in powers of two, so that the
    # binary (it takes the program count) serves a range of row counts. A big
    # weight's programs each take every row tile in turn.
    if waves == _K_SLICES_SMALL_WEIGHT:
        row_tiles = triton.next_power_of_2(triton.cdiv(M, block_m))
        programs = min(slabs, max(1, cus // row_tiles))
    else:
        programs = min(cus, slabs)
    per_program = triton.cdiv(slabs, programs)
    capacity = _STAGING_BYTES // (block_m * _BLOCK_N * 2)
    staged = min(triton.next_power_of_2(per_program), 1 << (capacity.bit_length() - 1))
    a_row_loads = _a_row_loads(waves, block_m, K // (waves * block_k))
    return _StreamConfig(waves, block_m, block_k, programs, staged, a_row_loads)


def supports_gluon_mm_a16w16_stream_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the weight-streaming GEMM takes this problem.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when N is a multiple of 8, K holds whole K iterations of the
        weight's waves and a 16-row tile fits the register budget (each wave
        keeps ``row_tile * K / waves`` activation values, at most 1 KB a
        lane). Rows beyond the largest fitting tile take further row tiles.
    """
    # N % 8 keeps every output row 16-byte aligned.
    return (
        M >= 1
        and N >= _BLOCK_N
        and N % 8 == 0
        and K % (_waves(N, K) * 64) == 0
        and _max_row_tile(N, K) >= 16
    )


# By (N, K): row ranges where the weight-streaming GEMM beat hipBLASLt
# (torch.mm) and the other gemm.mv solutions in cold-cache graph replay on
# MI350X at every row count timed inside the range.
#
# A later re-timing with cold weights (no cache-clear writes) confirmed the
# o_proj, MTP fc and shared-expert rows; the LM head's 5-64 rows are a 2-7%
# win to a tie rather than the 3-9% quoted below, and the indexer's 68-73
# rows are 1.05x hipBLASLt.
_STREAM_ROWS: dict[tuple[int, int], tuple[int, int]] = {
    # Qwen4-35B-A3B LM head (248320-entry vocabulary): 0.93-0.97x hipBLASLt
    # at 28-64 rows over four weight placements each; 0.91-0.96x at 5-27 rows
    # (three placements at 5, 6, 7, 8, 10, 12, 14, 16, 20, 24 and 27).
    (248320, 2048): (5, 64),
    # GDN out_proj and attention o_proj (2048 x 4096) have no rows here: the
    # decode GEMM's measured config is faster at 17-32 rows (7.3-7.5 us
    # against 9.1-9.5 us).
    # MTP fc, 8 MB weight: 0.67-0.69x at 17-32 rows.
    (2048, 2048): (17, 32),
    # QSA indexer projection, 2.6 MB weight: 0.79-0.91x the decode GEMM at
    # 17-64 rows (4.7-5.1 us against 5.2-5.6 us for its measured config);
    # 0.94-0.99x hipBLASLt at 65-73 rows (four placements at every row;
    # hipBLASLt is faster from 80, and from 74 the stream GEMM is up to 8%
    # slower while the direct-to-LDS GEMM ties hipBLASLt).
    (640, 2048): (17, 73),
    # MTP draft layer's shared expert (BF16 checkpoint): gate|up, 4 MB weight,
    # 0.66-0.85x hipBLASLt at 17-64 rows; down, 2 MB weight, 0.65-0.67x.
    (1024, 2048): (17, 64),
    (2048, 512): (17, 64),
}


def prefers_gluon_mm_a16w16_stream_gfx950(M: int, N: int, K: int) -> bool:
    """Whether automatic selection should take the weight-streaming GEMM.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when ``(N, K)`` has a measured row range holding ``M``.
    """
    rows = _STREAM_ROWS.get((N, K))
    return rows is not None and rows[0] <= M <= rows[1]


def measured_rows_gluon_mm_a16w16_stream_gfx950(
    N: int, K: int, device_index: int
) -> tuple[int, ...]:
    """One row count of each binary inside the measured range of a weight.

    Args:
        N: Weight rows.
        K: Inner dimension.
        device_index: GPU whose CU count shapes the launch.

    Returns:
        Row counts whose binaries cover every measured row count; empty
        when the weight has no measured rows.
    """
    rows = _STREAM_ROWS.get((N, K))
    if rows is None:
        return ()
    cus = num_cus(device_index)
    binaries = {}
    for m in range(rows[0], rows[1] + 1):
        binaries.setdefault(_config(m, N, K, cus), m)
    return tuple(sorted(binaries.values()))


def _options(M: int, N: int, K: int, device_index: int) -> dict[str, int]:
    config = _config(M, N, K, num_cus(device_index))
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_K=config.block_k,
        NUM_PROGRAMS=config.num_programs,
        STAGED_SLABS=config.staged_slabs,
        A_ROW_LOADS=config.a_row_loads,
        num_warps=config.waves,
    )


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    check_bf16_operands("stream GEMM", A, B, out)
    check_alignment("stream GEMM", _ALIGN.value, activation=A, weight=B, output=out)
    M, K = A.shape
    N = B.shape[0]
    if not supports_gluon_mm_a16w16_stream_gfx950(M, N, K):
        raise ValueError(f"stream GEMM does not take M={M}, N={N}, K={K}")
    # Output offsets are int32 from a row tile's base: row-tile rows x N.
    if _row_tile(M, N, K) * N >= 2**31:
        raise ValueError(f"stream GEMM output offsets overflow int32 at N={N}")


def compile_gluon_mm_a16w16_stream_gfx950(B: torch.Tensor, M: int) -> None:
    """Compile, without launching, the binary that serves ``M`` rows.

    One binary serves each row tile (16, 32 or 64 rows) of a weight shape:
    M is a runtime argument.

    Args:
        B: Contiguous ``[N, K]`` BF16 weight on a GPU.
        M: A row count of the tile to compile.
    """
    N, K = B.shape
    A = torch.empty((M, K), dtype=B.dtype, device=B.device)
    out = torch.empty((M, N), dtype=B.dtype, device=B.device)
    _check_operands(A, B, out)
    compile_ahead(
        gluon_mm_a16w16_stream_gfx950,
        A,
        B,
        out,
        M,
        **_options(M, N, K, B.device.index),
    )


def launch_gluon_mm_a16w16_stream_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` streaming the weight once over persistent programs.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device, 16-byte
            aligned; ``supports_gluon_mm_a16w16_stream_gfx950(M, N, K)``
            must hold.
        out: Contiguous ``[M, N]`` BF16 destination, 16-byte aligned, or None
            to allocate one.

    Returns:
        ``[M, N]`` BF16 product. A row's bits depend only on that row and
        the weight: every row tile runs the same per-output MFMA chain.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"stream GEMM expects 2-D operands, got {A.shape} {B.shape}")
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    options = _options(M, N, K, A.device.index)
    row_tiles = triton.cdiv(M, options["BLOCK_M"])
    gluon_mm_a16w16_stream_gfx950[(options["NUM_PROGRAMS"] * row_tiles,)](
        A, B, out, M, **options
    )
    return out
