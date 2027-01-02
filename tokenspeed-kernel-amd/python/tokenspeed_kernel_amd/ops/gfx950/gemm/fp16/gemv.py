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

"""Dense16 decode GEMV ``y = x @ w.T`` (M <= 64) for gfx950.

One program computes ``rows`` consecutive output columns over the full K, so
a launch has one program per CU (``rows = cdiv(N, CUs)``) or several: the
measured tile height in ``_ROWS_PER_PROGRAM``, rows capped at
``_MAX_ROWS_PER_PROGRAM`` for an unmeasured output wider than that a CU at
M = 1, or 16- or 32-column programs for an unmeasured output wider than
``_MFMA_MAX_BLOCK_N`` a CU at M > 1. Every program issues its whole weight
share without split-K or cross-CU reductions:

* M = 1, ``BLOCK_M == 1``: FMA tile. Waves split the rows, lanes split each
  K chunk with 16-byte loads (one load instruction reads a 1 KB contiguous
  row segment); per-lane FP32 partial sums, one cross-lane reduction. With
  few rows per wave (``STAGES > 0``) the share streams its 512-wide chunks
  through a ring of ``STAGES`` LDS buffers instead.
* M = 2..16, ``BLOCK_M == 16``: MFMA tile. The waves split every K
  iteration (a batched MFMA whose batch dimension is the wave) and reduce
  through LDS once. Weights load in a K-contiguous layout and reach the MFMA
  operand layout through LDS.
* M = 17..64, ``BLOCK_M`` 32 or 64: the same MFMA tile over every row
  (``_tall_config``). Every program reads all M activation rows, so selection
  takes it only on measured shapes: a short-K projection whose row-strided
  input no other kernel takes as it is.

``gluon_gemv_a16w8_gfx950`` runs the MFMA tile on weight-only FP8 weights:
E4M3 rows with one FP32 scale each, read at half the bytes, upcast exactly to
the activations' dtype after the LDS layout change, and scaled once on the
FP32 sums. Its ``BLOCK_M`` covers up to 128 rows (the K step shrinks to keep
the activation tile in registers); it measured faster than the 16-bit GEMVs
at 8-32 rows on the draft's MLP and LM-head shapes, so selection takes it
there, and through 128 rows on shapes with wide tiles, where it beats 32-row
chunks and several programs can split the rows of one weight slice.

``gluon_gated_norm_gemv_a16w16_gfx950`` runs the 16-bit MFMA tile on
``rmsnorm_gated_sigmoid``'s output computed in its prologue: with heads as
wide as the per-wave K step, each wave normalizes and gates its own head,
which saves the separate norm launch ahead of a decode output projection.

``gluon_gate_gemv_gated_norm_gfx950`` runs the MFMA tile the other way
round: a gate projection's GEMV (a KDA output gate's up-projection) whose
128 columns of a head feed that head's ``rmsnorm_gated_sigmoid`` in the same
program, which saves the separate GEMV launch ahead of the gated norm.

``gluon_rmsnorm_gemv_a16w16_gfx950`` runs it on a plain RMSNorm over the
whole row instead (an MLA query latent ahead of its up-projection), returns
the normalized rows, and can normalize a second set of rows in place from one
extra program (the KV latent the same norm launch covered).

The summation order depends only on the constexprs, never on the row
blocking, so any ``rows`` gives the same bits. Weights load with ``.cg``
(``sc0 nt``: streamed, read once). The first K chunk of the weights is issued
before the activations are loaded.

The K loops are unrolled: a loop-carried register copy of a pending load
waits for that load, which serialized the chunks (2x slower).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

cdna4 = gl.amd.cdna4

__all__ = [
    "NUM_WARPS",
    "gluon_gated_norm_gemv_a16w16_gfx950",
    "gluon_gated_norm_gemv_a16w16_tiling_gfx950",
    "gluon_gated_norm_gemv_tile_gfx950",
    "gluon_gate_gemv_gated_norm_gfx950",
    "gluon_gemv_a16w16_gfx950",
    "gluon_gemv_a16w8_gfx950",
    "gluon_rmsnorm_gemv_a16w16_gfx950",
    "has_wide_gemv_a16w8_gfx950",
    "launch_gluon_gate_gemv_gated_norm_gfx950",
    "launch_gluon_gated_norm_gemv_a16w16_gfx950",
    "launch_gluon_gemv_a16w16_gfx950",
    "launch_gluon_gemv_a16w8_gfx950",
    "launch_gluon_rmsnorm_gemv_a16w16_gfx950",
    "prefers_gluon_gemv_a16w16_gfx950",
    "prefers_gluon_gemv_a16w8_gfx950",
    "prefers_gluon_rmsnorm_gemv_a16w16_gfx950",
    "supports_gluon_gate_gemv_gated_norm_gfx950",
    "supports_gluon_gated_norm_gemv_a16w16_gfx950",
    "supports_gluon_gemv_a16w16_gfx950",
    "supports_gluon_gemv_a16w8_gfx950",
    "supports_gluon_rmsnorm_gemv_a16w16_gfx950",
    "warm_gluon_gemv_a16w16_gfx950",
    "warm_gluon_gemv_a16w8_gfx950",
]

NUM_WARPS = 4
MAX_M = 16
# The furthest activation element a launch may read (32-bit byte offsets).
_X_MAX_ELEMENTS = 1 << 30
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_WAVE = 64
# FMA tile: a lane loads 16 bytes (8 elements) of every 512-element chunk.
_FMA_MIN_CHUNK = 512
_STAGED_CHUNK = gl.constexpr(_FMA_MIN_CHUNK)
# Weight bytes per lane of one in-flight K chunk (two chunks are in flight).
_CHUNK_BYTES_PER_LANE = 128
# LDS and chunk count the staged M = 1 tile's weight ring may take; deeper
# rings measured no faster on MI350X, and two-chunk rings slower than the
# register tile.
_STAGED_LDS_BYTES = 64 * 1024
_STAGED_MIN_STAGES = 4
_STAGED_MAX_STAGES = 8
# The staged tile beat the register tile at up to this many rows per wave and
# lost by 1-8% above it in MI350X sweeps (N = 512-16384, K = 1024-32768).
_STAGED_MAX_ROWS_PER_WAVE = 4
# LDS per workgroup on gfx950, shared by the weight ring and the activation row.
_LDS_BYTES = 160 * 1024
# MFMA tile: weight rows per tile are a multiple of the 16-wide instruction.
_MFMA_BLOCK_M = 16
# Most rows of a launch. Past MAX_M rows a launch takes a tall MFMA tile of
# the next power of two rows (_tall_config).
TALL_MAX_M = 64
# Narrowest per-wave K step: one 16x16x32 MFMA.
_MFMA_MIN_BLOCK_K = 32
_MFMA_MIN_BLOCK_N = 16
_MFMA_LONG_K = 8192
_MFMA_LONG_K_WARPS = 8
# Most output rows a one-row program takes by default. A wider tile's weight
# registers spill: one program per CU over the 248320-wide LM head (970
# rows, a 1024-row block) ran 10x slower than 64-row programs on MI350X.
# Wider weights launch several 64-row programs per CU instead. Several-row
# launches have their own rule (_MFMA_MAX_BLOCK_N).
_MAX_ROWS_PER_PROGRAM = 64
# (N, K) -> {row bucket (_row_bucket): output rows per program} where a
# measured tile height beat one program per CU (``rows = cdiv(N, CUs)``) in
# cold-cache sweeps on MI350X. Shorter tiles launch several programs per CU,
# which keeps more weight bytes in flight on a CU and trims the power-of-2
# padding of BLOCK_N: Qwen3.8-Flash-Next's 16480-wide in_proj takes 65 rows a
# CU, a 128-row block half masked; 16-row programs avoid the masked half.
_ROWS_PER_PROGRAM: dict[tuple[int, int], dict[int, int]] = {
    # Kimi K3 TP8: two 16-row programs per CU beat one 28-row program.
    (7168, 768): {4: 16, 8: 16, 16: 16},
    (7168, 1536): {4: 16},
    (7168, 3584): {4: 16, 8: 16},
    # Qwen3.8-Flash-Next TP1 GDN in_proj (q, k, v, z, b, a).
    (16480, 2560): {1: 8, 4: 16, 8: 16, 16: 32},
    # Qwen3.8-Flash-Next TP1 attention q (with the output gate), k, v.
    (13312, 2560): {1: 8, 4: 32, 8: 32, 16: 64},
    # Qwen4-35B-A3B TP1 at 5-16 rows: 8-11% faster than the narrow programs.
    (9216, 2048): {8: 24, 16: 48},  # attention QKV with the output gate
    (10240, 2048): {8: 24, 16: 64},  # PLE projection
    # Qwen4-35B-A3B TP1 GDN in_proj: whole 64-row blocks (193 programs) beat
    # 49 rows a CU in a half-masked block by 9-10% at 5-16 rows.
    (12352, 2048): {8: 64, 16: 64},
    # GLM-5.3-Flash's MTP eh_proj on one rank at one row: 20-row programs
    # 13.2 us against 16.6 us for 16 rows on MI355X (even on MI350X).
    (4096, 8192): {1: 20},
}
# Outputs wider than _MFMA_MAX_BLOCK_N columns a CU (N above 8192 on 256 CUs)
# with no measured tile height in _ROWS_PER_PROGRAM split into 32-column
# programs, or 16-column eight-wave programs at up to _MFMA_NARROW_MAX_M rows.
# At N = 14336-34816, K = 5120 on MI355X one 64-256 column tile a CU ran up to
# 5x slower than hipBLASLt; the narrow programs ran 3-20% faster than
# hipBLASLt at 3-12 rows.
_MFMA_MAX_BLOCK_N = 32
_MFMA_NARROW_MAX_M = 4
# Gated GEMV: every K iteration's weights are in registers at once, and past 8
# rows the norm each program repeats outlasts the weight stream.
_GATED_MAX_ITERS = 3
_GATED_MAX_M = 8
# RMSNorm GEMV: the rows and every K iteration's weights are in registers at once.
_RMSNORM_MAX_ITERS = 3
# FP8-weight tile: rows up to 128 in one MFMA tile (BLOCK_M 16 to 128), and
# at most 32 output columns a program, so wide outputs (an LM head) launch
# several programs a CU instead of one tile too large for its registers.
A16W8_MAX_M = 128
_A16W8_MAX_BLOCK_N = 32
# Outputs at least this many columns per CU (a whole-vocabulary LM head) take
# 64 columns a program instead: every program re-reads all M activation rows
# from L2, and with hundreds of columns per CU the halved re-reads outweigh
# the coarser balance. Measured 2-17% faster at 1-32 rows on the 248320 x
# 2560 Qwen3.8 head (MI350X, cold-weight graph replay).
_A16W8_WIDE_COLUMNS_PER_CU = 256
_A16W8_WIDE_BLOCK_N = 64
# Per wave and K iteration, the activation tile (BLOCK_M x BLOCK_K 16-bit)
# and the weight tile (BLOCK_N x BLOCK_K bytes) each stay within 128 B a
# lane (32 VGPRs; the next iteration's copies double that).
_A16W8_TILE_BYTES_PER_LANE = 128
# (N, K) -> {row bucket (_a16w8_row_bucket): (output columns a program,
# BLOCK_K)} measured faster than the rule of _a16w8_config in cold-weight
# graph-replay sweeps on MI355X (rows 8-64, BLOCK_K 64-512, 4 or 8 waves;
# the Qwen3.8-27B entries on MI350X).
# A 128-wide K step keeps two iterations in flight with registers to spare,
# and 16-64 columns a program spread the weight over 1-4 programs a CU.
_A16W8_TILES: dict[tuple[int, int], dict[int, tuple[int, int]]] = {
    # Qwen3.8-27B DFlash2 TP1 gate/up, down and attention output: 6-14%
    # faster than the rule at 5-16 rows on MI350X, gate/up also 7-21% at
    # 17-32.
    (16384, 5120): {8: (32, 128), 16: (64, 128), 32: (64, 128)},
    (5120, 8192): {8: (20, 128), 16: (20, 128)},
    (5120, 5120): {8: (20, 128), 16: (20, 128)},
    # Qwen3.8-Flash-Next TP1 GDN in_proj (q, k, v, z, b, a); faster than the
    # rule at decode rows.
    (16480, 2560): {
        1: (16, 128),
        4: (16, 128),
        8: (32, 128),
        16: (32, 128),
        32: (64, 128),
    },
    # GDN out_proj and attention o_proj.
    (2560, 6144): {
        1: (16, 256),
        4: (16, 256),
        8: (16, 128),
        16: (16, 128),
        32: (16, 128),
    },
    # Attention q (with the output gate), k, v.
    (13312, 2560): {
        1: (32, 128),
        4: (32, 128),
        8: (32, 128),
        16: (64, 128),
        32: (64, 128),
    },
    # QSA indexer q/k.
    (640, 2560): {
        1: (16, 256),
        4: (16, 256),
        8: (16, 128),
        16: (16, 128),
        32: (16, 128),
    },
}
# Rows the measured tiles cover (the largest bucket of _A16W8_TILES).
_A16W8_TILES_MAX_M = 32

# For 33-64 / 65-128 rows these (BLOCK_M, BLOCK_N, BLOCK_K) tiles beat
# separate 32-row launches in cold-weight graph replay on MI350X, though some
# take twice the activation bytes a lane of the rule above. At 5120 outputs a
# full 128-row tile leaves too few programs to fill the device. Every entry
# covers both buckets with a power-of-2 BLOCK_N of at least 16, and BLOCK_M is
# the bucket or at most half of it, so all row counts of a bucket share one
# binary.
_A16W8_WIDE_TILES: dict[tuple[int, int], dict[int, tuple[int, int, int]]] = {
    (16384, 5120): {64: (64, 64, 128), 128: (128, 64, 64)},
    (5120, 8192): {64: (64, 32, 128), 128: (32, 32, 128)},
    (5120, 5120): {64: (64, 32, 128), 128: (32, 32, 128)},
}

# (N, K) -> most rows at which this GEMV (16-bit activations) measured faster
# than the per-token FP8 W8A8 GEMM it stands in for under ``mm(quant="fp8")``
# (the token quantizer plus the skinny FP8 GEMM where it has a config, else
# the Triton row-wise GEMM), MI355X graph replay.
_A16W8_PREFERRED_MAX_M: dict[tuple[int, int], int] = {
    (16480, 2560): 16,  # the W8A8 GEMM is faster from 32 rows
    (2560, 6144): 16,  # the W8A8 GEMM is faster from 32 rows
    (13312, 2560): 32,
    (640, 2560): 32,
}


def _gemv_launch_metadata(grid, kernel, args):
    """Report weight, activation and output bytes to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["w_ptr"].element_size()
    return {
        "name": kernel.name,
        "bytes": (n * k + m * k + m * n) * elem,
        "flops": 2 * m * n * k,
    }


# ---------------------------------------------------------------------------
# FMA tile (M = 1)
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _fma_layout(chunk: int, num_warps: int):
    # [rows, chunk / 8, 8]: lane l holds 8 * (chunk // 512) consecutive
    # elements of each row; waves own interleaved rows.
    return gl.BlockedLayout(
        [1, chunk // _FMA_MIN_CHUNK, 8], [1, _WAVE, 1], [num_warps, 1, 1], [2, 1, 0]
    )


@gluon.jit
def _fma_weight_offsets(
    tile,
    N,
    rows,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    KC: gl.constexpr,
):
    """Offsets and mask of chunk 0 of the tile's weight rows."""
    L3: gl.constexpr = _fma_layout(KC, gl.num_warps())
    LW: gl.constexpr = gl.SliceLayout(2, L3)
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, LW))
    rc = gl.arange(0, KC // 8, gl.SliceLayout(0, LW))
    re = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, L3)))
    col = tile * rows + rn
    row_ok = (rn < rows) & (col < N)
    wrow = gl.minimum(col, N - 1)
    k = rc[None, :, None] * 8 + re[None, None, :]
    offs = wrow[:, None, None] * K + k
    mask = row_ok[:, None, None] & (k < K)
    return offs, mask, k


@gluon.jit
def _fma_load_chunk(w_ptr, offs, mask, k, chunk, K: gl.constexpr, KC: gl.constexpr):
    # Masked lanes read out of bounds, which the hardware fills with zeros;
    # an explicit `other` selects on the load right after it is issued, and
    # loads retire in order, so that wait drained every load ahead of it.
    return cdna4.buffer_load(
        w_ptr,
        offs + chunk * KC,
        mask=mask & (k + chunk * KC < K),
        cache=".cg",
    )


@gluon.jit
def _fma_tile(
    tile,
    x_ptr,
    w_ptr,
    y_ptr,
    N,
    rows,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    KC: gl.constexpr,
):
    L3: gl.constexpr = _fma_layout(KC, gl.num_warps())
    LW: gl.constexpr = gl.SliceLayout(2, L3)
    LX: gl.constexpr = gl.SliceLayout(0, L3)
    CHUNKS: gl.constexpr = (K + KC - 1) // KC
    offs, mask, k = _fma_weight_offsets(tile, N, rows, K, BLOCK_N, KC)
    w = _fma_load_chunk(w_ptr, offs, mask, k, 0, K, KC)
    xk = (
        gl.arange(0, KC // 8, gl.SliceLayout(1, LX))[:, None] * 8
        + gl.arange(0, 8, gl.SliceLayout(0, LX))[None, :]
    )
    x = cdna4.buffer_load(x_ptr, xk, mask=xk < K)
    acc = gl.zeros((BLOCK_N, KC // 8), gl.float32, LW)
    # Unrolled, so values flow between chunks without loop-carried copies
    # (copying a pending load waits for it). Chunk c + 1 is in flight while
    # chunk c is summed; loads return in order, so it is issued first.
    for c in gl.static_range(CHUNKS):
        if c + 1 < CHUNKS:
            next_w = _fma_load_chunk(w_ptr, offs, mask, k, c + 1, K, KC)
            next_x = cdna4.buffer_load(
                x_ptr, xk + (c + 1) * KC, mask=xk + (c + 1) * KC < K
            )
        # Keep the scheduler from sinking those loads below the FMAs.
        gl.amd.hint.sched_barrier()
        acc += gl.sum(w.to(gl.float32) * x.to(gl.float32)[None, :, :], axis=2)
        if c + 1 < CHUNKS:
            w = next_w
            x = next_x
    out = gl.sum(acc, axis=1)
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, LW))
    col = tile * rows + rn
    cdna4.buffer_store(
        out.to(y_ptr.dtype.element_ty), y_ptr, col, mask=(rn < rows) & (col < N)
    )


@gluon.constexpr_function
def _next_power_of_2(n: int):
    return triton.next_power_of_2(n)


@gluon.constexpr_function
def _younger_refills(chunk: int, chunks: int, stages: int):
    # Refills of chunks after ``chunk`` issued by the time it is read.
    return min(chunk - 1, chunks - stages - 1) - (chunk - stages)


@gluon.constexpr_function
def _staged_shared_layout(rank: int):
    # Unswizzled: each wave's 64 x 16-byte copy fills one contiguous 1 KB row
    # segment, and every lane later reads back exactly the bytes it copied.
    return gl.SwizzledSharedLayout(1, 1, 1, list(range(rank - 1, -1, -1)))


@gluon.jit
def _staged_tile(
    tile,
    x_ptr,
    w_ptr,
    y_ptr,
    N,
    rows,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    STAGES: gl.constexpr,
):
    """M = 1 FMA tile whose weights stream through an LDS ring of ``STAGES``
    512-wide chunks filled by direct-to-LDS copies, which keeps more of a
    long share in flight than registers can. Same summation order as the
    register FMA tile at chunk 512."""
    CHUNK: gl.constexpr = _STAGED_CHUNK
    CHUNKS: gl.constexpr = (K + CHUNK - 1) // CHUNK
    XCHUNKS: gl.constexpr = _next_power_of_2(CHUNKS)
    L3: gl.constexpr = _fma_layout(CHUNK, gl.num_warps())
    LW: gl.constexpr = gl.SliceLayout(2, L3)
    LX: gl.constexpr = gl.SliceLayout(0, L3)
    # The first STAGES chunks of the weight rows, one commit group each.
    # Masked lanes read out of bounds, which the hardware fills with zeros;
    # an explicit `other` branched around every copy and kept each chunk's
    # registers live until the end of the unrolled loop, which spilled.
    smem = gl.allocate_shared_memory(
        w_ptr.dtype.element_ty,
        [STAGES, BLOCK_N, CHUNK // 8, 8],
        _staged_shared_layout(3),
    )
    offs, mask, k = _fma_weight_offsets(tile, N, rows, K, BLOCK_N, CHUNK)
    for s in gl.static_range(STAGES):
        cdna4.async_copy.buffer_load_to_shared(
            smem.index(s),
            w_ptr,
            offs + s * CHUNK,
            mask=mask & (k + s * CHUNK < K),
            cache_modifier=".cg",
        )
        cdna4.async_copy.commit_group()
    # The activation row as one more group. Every wave copies every chunk
    # and later reads back what it copied, so no workgroup barrier is needed.
    xsmem = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty, [XCHUNKS, CHUNK // 8, 8], _staged_shared_layout(2)
    )
    xk = (
        gl.arange(0, CHUNK // 8, gl.SliceLayout(1, LX))[:, None] * 8
        + gl.arange(0, 8, gl.SliceLayout(0, LX))[None, :]
    )
    for c in gl.static_range(CHUNKS):
        cdna4.async_copy.buffer_load_to_shared(
            xsmem.index(c), x_ptr, xk + c * CHUNK, mask=xk + c * CHUNK < K
        )
    cdna4.async_copy.commit_group()
    acc = gl.zeros((BLOCK_N, CHUNK // 8), gl.float32, LW)
    cdna4.async_copy.wait_group(0)
    for c in gl.static_range(CHUNKS):
        if c >= STAGES:
            # Chunk c was the refill issued at iteration c - STAGES; refills
            # issued after it may stay in flight.
            cdna4.async_copy.wait_group(_younger_refills(c, CHUNKS, STAGES))
        w = cdna4.async_copy.load_shared_relaxed(smem.index(c % STAGES), L3)
        x = xsmem.index(c).load(LX)
        acc += gl.sum(w.to(gl.float32) * x.to(gl.float32)[None, :, :], axis=2)
        if c + STAGES < CHUNKS:
            # Each lane overwrites only the bytes it just read, after its
            # FMAs consumed them.
            gl.amd.hint.sched_barrier()
            cdna4.async_copy.buffer_load_to_shared(
                smem.index(c % STAGES),
                w_ptr,
                offs + (c + STAGES) * CHUNK,
                mask=mask & (k + (c + STAGES) * CHUNK < K),
                cache_modifier=".cg",
            )
            cdna4.async_copy.commit_group()
    out = gl.sum(acc, axis=1)
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, LW))
    col = tile * rows + rn
    cdna4.buffer_store(
        out.to(y_ptr.dtype.element_ty), y_ptr, col, mask=(rn < rows) & (col < N)
    )


# ---------------------------------------------------------------------------
# MFMA tile (M = 2..16)
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _mfma_layout(num_warps: int):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )


@gluon.constexpr_function
def _mfma_weight_layout(block_k: int, num_warps: int, vec: int):
    # [waves, BLOCK_K, BLOCK_N]: a lane loads 16 B (``vec`` elements) of one
    # weight row; with 16-bit weights 8 lanes cover 128 contiguous bytes.
    tk = min(block_k // vec, _WAVE)
    return gl.BlockedLayout(
        [1, vec, 1], [1, tk, _WAVE // tk], [num_warps, 1, 1], [1, 2, 0]
    )


@gluon.jit
def _mfma_weight_offsets(
    tile,
    N,
    rows,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    VEC: gl.constexpr,
):
    """Offsets and mask of iteration 0 of the tile's weight rows; wave ``s``
    takes ``BLOCK_K`` elements at ``s * BLOCK_K`` of an iteration."""
    WL: gl.constexpr = _mfma_weight_layout(BLOCK_K, gl.num_warps(), VEC)
    s = gl.arange(0, gl.num_warps(), gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    kk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    col = tile * rows + rn
    row_ok = (rn < rows) & (col < N)
    wrow = gl.minimum(col, N - 1)
    k = s[:, None, None] * BLOCK_K + kk[None, :, None]
    offs = k + wrow[None, None, :] * K
    mask = row_ok[None, None, :] & (k < K)
    return offs, mask, k


@gluon.jit
def _mfma_load_iter(w_ptr, offs, mask, k, it, K: gl.constexpr, KITER: gl.constexpr):
    # Zero-filled out of bounds, without an `other` (see _fma_load_chunk).
    return cdna4.buffer_load(
        w_ptr,
        offs + it * KITER,
        mask=mask & (k + it * KITER < K),
        cache=".cg",
    )


@gluon.jit
def _mfma_tile_sums(
    tile,
    x_ptr,
    w_ptr,
    M,
    N,
    rows,
    stride_xm,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    W_FP8: gl.constexpr,
):
    """The FP32 sums of :func:`_mfma_tile`'s output columns ``[tile * rows,
    tile * rows + rows)``: ``[BLOCK_M, BLOCK_N]`` in ``SliceLayout(0,
    _mfma_layout(num_warps))``, before any column scale. Their order depends
    only on ``K``, ``BLOCK_K``, the warps and ``W_FP8``."""
    KS: gl.constexpr = gl.num_warps()
    # A lane loads 16 B of a weight row: 8 16-bit or 16 FP8 elements.
    VEC: gl.constexpr = 16 if W_FP8 else 8
    KITER: gl.constexpr = KS * BLOCK_K
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    mfma: gl.constexpr = _mfma_layout(KS)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    w_offs, w_mask, k = _mfma_weight_offsets(tile, N, rows, K, BLOCK_N, BLOCK_K, VEC)
    w = _mfma_load_iter(w_ptr, w_offs, w_mask, k, 0, K, KITER)
    # Activations [waves, BLOCK_M, BLOCK_K], loaded in the operand layout.
    a_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, a_l)))
    a_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, a_l)))
    a_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, a_l)))
    ak = a_s[:, None, None] * BLOCK_K + a_k[None, None, :]
    # A rebased FP8 launch bounds only live rows. Masked lanes still
    # compute their offsets, so keep their stride products in range too.
    a_row = gl.where(a_m < M, a_m, 0) if W_FP8 else a_m
    a_offs = a_row[None, :, None] * stride_xm + ak
    a_mask = (a_m < M)[None, :, None] & (ak < K)
    a = cdna4.buffer_load(x_ptr, a_offs, mask=a_mask)
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    # Unrolled, one K iteration in flight ahead of the MFMAs (see _fma_tile).
    for it in gl.static_range(ITERS):
        if it + 1 < ITERS:
            next_w = _mfma_load_iter(w_ptr, w_offs, w_mask, k, it + 1, K, KITER)
            next_a = cdna4.buffer_load(
                x_ptr,
                a_offs + (it + 1) * KITER,
                mask=a_mask & (ak + (it + 1) * KITER < K),
            )
        b = gl.convert_layout(w, b_l)
        if W_FP8:
            # Exact: every E4M3 value is a 16-bit float.
            b = b.to(x_ptr.dtype.element_ty)
        acc = cdna4.mfma(gl.convert_layout(a, a_l), b, acc)
        if it + 1 < ITERS:
            w = next_w
            a = next_a
    # The waves' K partials, summed through LDS.
    return gl.sum(acc, axis=0)


@gluon.jit
def _mfma_tile(
    tile,
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    rows,
    stride_xm,
    stride_ym,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    W_FP8: gl.constexpr,
):
    """``W_FP8``: the weights are E4M3 with one FP32 scale per output column
    at ``s_ptr`` (unused otherwise). Each weight upcasts exactly to ``x``'s
    dtype for the 16-bit MFMA, and the column scale multiplies the FP32 sum
    once before the output rounding."""
    out = _mfma_tile_sums(
        tile, x_ptr, w_ptr, M, N, rows, stride_xm, K, BLOCK_M, BLOCK_N, BLOCK_K, W_FP8
    )
    out_l: gl.constexpr = gl.SliceLayout(0, _mfma_layout(gl.num_warps()))
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = tile * rows + o_n
    col_ok = (o_n < rows) & (col < N)
    if W_FP8:
        scale = cdna4.buffer_load(s_ptr, col, mask=col_ok, other=0.0)
        out = out * scale[None, :]
    o_row = gl.where(o_m < M, o_m, 0) if W_FP8 else o_m
    cdna4.buffer_store(
        out.to(y_ptr.dtype.element_ty),
        y_ptr,
        o_row[:, None] * stride_ym + col[None, :],
        mask=(o_m < M)[:, None] & col_ok[None, :],
    )


# ---------------------------------------------------------------------------
# Kernel and launcher
# ---------------------------------------------------------------------------


@gluon.jit(launch_metadata=_gemv_launch_metadata, do_not_specialize=("M",))
def gluon_gemv_a16w16_gfx950(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    rows,
    stride_xm,
    stride_ym,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
):
    """Output columns ``[pid * rows, (pid + 1) * rows)`` of every row.

    ``x`` is ``[M, K]`` (row stride ``stride_xm``), ``w`` is ``[N, K]`` and
    ``y`` is ``[M, N]`` (row stride ``stride_ym``). ``BLOCK_N >= rows`` is
    the padded row block; ``BLOCK_K`` is the FMA chunk (``BLOCK_M == 1``) or
    the per-wave MFMA K step; ``STAGES > 0`` selects the LDS-staged M = 1
    tile.
    """
    tile = gl.program_id(0)
    if BLOCK_M == 1 and STAGES > 0:
        _staged_tile(tile, x_ptr, w_ptr, y_ptr, N, rows, K, BLOCK_N, STAGES)
    elif BLOCK_M == 1:
        _fma_tile(tile, x_ptr, w_ptr, y_ptr, N, rows, K, BLOCK_N, BLOCK_K)
    else:
        _mfma_tile(
            tile,
            x_ptr,
            w_ptr,
            w_ptr,
            y_ptr,
            M,
            N,
            rows,
            stride_xm,
            stride_ym,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            False,
        )


@gluon.jit(launch_metadata=_gemv_launch_metadata, do_not_specialize=("M",))
def gluon_gemv_a16w8_gfx950(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    rows,
    stride_xm,
    stride_ym,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    TILED_M: gl.constexpr = False,
):
    """An MFMA tile of ``y = (x @ w.T) * s`` with E4M3 weights ``w`` ``[N, K]``
    and one FP32 scale per output column in ``s``. Program ``j`` computes
    output columns ``[j * rows, (j + 1) * rows)`` of every row of ``x``.
    With ``TILED_M`` the grid is (row tiles, column tiles): program
    ``(i, j)`` computes rows ``[i * BLOCK_M, (i + 1) * BLOCK_M)`` of column
    tile ``j``."""
    tile = gl.program_id(0)
    if TILED_M:
        # Adjacent programs consume the same weight columns. Advance the
        # row bases, leaving the last tile's mask to the common MFMA loop.
        first = tile * BLOCK_M
        x_ptr = x_ptr + first.to(gl.int64) * stride_xm
        y_ptr = y_ptr + first.to(gl.int64) * stride_ym
        M = M - first
        tile = gl.program_id(1)
    _mfma_tile(
        tile,
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        rows,
        stride_xm,
        stride_ym,
        K,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        True,
    )


@gluon.constexpr_function
def _gated_norm_layout(num_warps: int):
    # [heads, rows, head_dim], one head a wave: along head_dim, the lanes and
    # per-lane values of rmsnorm_gated_sigmoid's tile (8 values a lane, 16
    # lanes a head), so every per-head sum runs in that kernel's order.
    return gl.BlockedLayout([1, 1, 8], [1, 4, 16], [num_warps, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _gated_shared_layout(heads: int, rows: int, head_dim: int):
    # Each K iteration's [head, row, head_dim] buffer. 16 bytes of padding per
    # row put the MFMA operand reads of 16 rows at one K offset in distinct
    # banks, and unlike a swizzle let the norm store a slice of the rows.
    return gl.PaddedSharedLayout.with_identity_for(
        [[head_dim, 8]], [heads, rows, head_dim], [2, 1, 0]
    )


@gluon.constexpr_function
def _pow2_at_least(n: int) -> int:
    return triton.next_power_of_2(n)


@gluon.constexpr_function
def _norm_rows_layout(block: int, num_warps: int):
    # [rows, block]: each row spread as rmsnorm_fused_parallel's one-row
    # program spreads it (Triton's 1-D layout: up to 8 values a lane, then the
    # lanes, then the warps), so every sum of squares runs in its order.
    per_lane = max(1, min(8, block // (_WAVE * num_warps)))
    return gl.BlockedLayout([1, per_lane], [1, _WAVE], [1, num_warps], [1, 0])


@gluon.jit
def gluon_gated_norm_gemv_tile_gfx950(
    x_ptr,
    gate_ptr,
    norm_w_ptr,
    w_ptr,
    tile,
    M,
    N,
    rows,
    stride_xm,
    stride_gm,
    eps,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NORM_M: gl.constexpr,
):
    """FP32 output tile ``tile`` of :func:`gluon_gated_norm_gemv_a16w16_gfx950`:
    ``[BLOCK_M, BLOCK_N]`` in ``SliceLayout(0, _mfma_layout(num_warps))``,
    rows past ``M`` and columns past the tile's ``rows`` unused."""
    KS: gl.constexpr = gl.num_warps()
    KITER: gl.constexpr = KS * BLOCK_K
    ITERS: gl.constexpr = K // KITER
    mfma: gl.constexpr = _mfma_layout(KS)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    h_l: gl.constexpr = _gated_norm_layout(KS)
    h_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, h_l)))
    h_m = gl.arange(0, NORM_M, gl.SliceLayout(0, gl.SliceLayout(2, h_l)))
    h_d = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, h_l)))
    hk = h_s[:, None, None] * BLOCK_K + h_d[None, None, :]
    # Rows past M repeat row M - 1 and weight rows past N repeat row N - 1
    # (whole K iterations need no K mask): no load is masked, so no select
    # consumes a weight load before the MFMA does. Those rows only reach
    # outputs that are never stored.
    h_row = gl.minimum(h_m, M - 1)
    x_offs = h_row[None, :, None] * stride_xm + hk
    gate_offs = h_row[None, :, None] * stride_gm + hk
    # Buffer loads retire in order: the heads go out ahead of the weights so
    # that the norm waits on them alone and runs under the weight stream.
    xs = ()
    gates = ()
    for it in gl.static_range(ITERS):
        xs += (cdna4.buffer_load(x_ptr, x_offs + it * KITER),)
        gates += (cdna4.buffer_load(gate_ptr, gate_offs + it * KITER),)
    norm_w = cdna4.buffer_load(norm_w_ptr, h_d).to(gl.float32)
    w_offs, _, _ = _mfma_weight_offsets(tile, N, rows, K, BLOCK_N, BLOCK_K, 8)
    # Scheduling barriers pin that issue order and keep the weight loads
    # from sinking below the norm.
    gl.amd.hint.sched_barrier()
    ws = ()
    for it in gl.static_range(ITERS):
        ws += (cdna4.buffer_load(w_ptr, w_offs + it * KITER, cache=".cg"),)
    gl.amd.hint.sched_barrier()
    heads = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty,
        [_pow2_at_least(ITERS), KS, BLOCK_M, BLOCK_K],
        _gated_shared_layout(KS, BLOCK_M, BLOCK_K),
    )
    for it in gl.static_range(ITERS):
        values = xs[it].to(gl.float32)
        variance = gl.sum(values * values, axis=2) / BLOCK_K
        gated = (
            values
            * gl.rsqrt(variance[:, :, None] + eps)
            * norm_w[None, None, :]
            * (1 / (1 + gl.exp(-gates[it].to(gl.float32))))
        )
        heads.index(it).slice(0, NORM_M, 1).store(gated.to(x_ptr.dtype.element_ty))
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        a = heads.index(it).load(a_l)
        acc = cdna4.mfma(a, gl.convert_layout(ws[it], b_l), acc)
    return gl.sum(acc, axis=0)


@gluon.jit(launch_metadata=_gemv_launch_metadata, do_not_specialize=("M",))
def gluon_gated_norm_gemv_a16w16_gfx950(
    x_ptr,
    gate_ptr,
    norm_w_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    rows,
    stride_xm,
    stride_gm,
    stride_ym,
    eps,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NORM_M: gl.constexpr,
):
    """The MFMA tile of ``gluon_gemv_a16w16_gfx950`` on the gated norm of ``x``.

    The activations are ``rmsnorm_gated_sigmoid(x, gate, norm_w)`` with
    ``BLOCK_K``-wide heads: wave ``s`` of every K iteration owns one head and
    normalizes and gates its first ``NORM_M`` rows as that Triton kernel
    rounds them into LDS, while every weight iteration is already in flight.
    LDS rows from ``NORM_M`` on stay unwritten; they only feed output rows
    that are never stored.
    """
    tile = gl.program_id(0)
    out = gluon_gated_norm_gemv_tile_gfx950(
        x_ptr,
        gate_ptr,
        norm_w_ptr,
        w_ptr,
        tile,
        M,
        N,
        rows,
        stride_xm,
        stride_gm,
        eps,
        K,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        NORM_M,
    )
    out_l: gl.constexpr = gl.SliceLayout(0, _mfma_layout(gl.num_warps()))
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = tile * rows + o_n
    col_ok = (o_n < rows) & (col < N)
    cdna4.buffer_store(
        out.to(y_ptr.dtype.element_ty),
        y_ptr,
        o_m[:, None] * stride_ym + col[None, :],
        mask=(o_m < M)[:, None] & col_ok[None, :],
    )


@gluon.constexpr_function
def _gate_norm_rows_layout(num_warps: int):
    # [rows, head_dim]: each head row spread as rmsnorm_gated_sigmoid's tile
    # spreads it (8 values a lane, 16 lanes a row, as _gated_norm_layout), so
    # every per-head sum runs in that kernel's order.
    return gl.BlockedLayout([1, 8], [4, 16], [num_warps, 1], [1, 0])


@gluon.jit(launch_metadata=_gemv_launch_metadata, do_not_specialize=("M",))
def gluon_gate_gemv_gated_norm_gfx950(
    x_ptr,
    a_ptr,
    w_ptr,
    norm_w_ptr,
    y_ptr,
    M,
    N,
    rows,
    stride_xm,
    stride_am,
    stride_ym,
    eps,
    K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """``rmsnorm_gated_sigmoid(x, a @ w.T, norm_w)`` on output columns
    ``[tile * rows, tile * rows + rows)``, which lie in one head.

    The columns' gate is the MFMA tile of ``gluon_gemv_a16w16_gfx950`` over
    ``a``'s rows (that GEMV's ``rows``, ``BLOCK_K`` and warps for these
    rows, so the same sums), rounded to ``y``'s dtype as that GEMV stores
    it. Each head row's inverse RMS comes from all of its ``HEAD_DIM``
    values of ``x``, summed as ``rmsnorm_gated_sigmoid`` sums them, and
    scales the columns' values with that kernel's products. Rows past ``M``
    repeat row ``M - 1`` and are never stored.
    """
    tile = gl.program_id(0)
    head = (tile * rows) // HEAD_DIM
    norm_l: gl.constexpr = _gate_norm_rows_layout(gl.num_warps())
    out_l: gl.constexpr = gl.SliceLayout(0, _mfma_layout(gl.num_warps()))
    h_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, norm_l))
    h_d = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, norm_l))
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = tile * rows + o_n
    col_ok = (o_n < rows) & (col < N)
    o_col = gl.minimum(col, N - 1)
    # The head's rows (a few KB, L2-resident across the head's programs) and
    # the columns' own values go out ahead of the gate's weights: buffer
    # loads retire in order, and the norm needs them all.
    h_row = gl.minimum(h_m, M - 1)
    head_x = cdna4.buffer_load(
        x_ptr, h_row[:, None] * stride_xm + (head * HEAD_DIM + h_d)[None, :]
    )
    o_row = gl.minimum(o_m, M - 1)
    x = cdna4.buffer_load(x_ptr, o_row[:, None] * stride_xm + o_col[None, :])
    norm_w = cdna4.buffer_load(norm_w_ptr, o_col - head * HEAD_DIM).to(gl.float32)
    gl.amd.hint.sched_barrier()
    sums = _mfma_tile_sums(
        tile,
        a_ptr,
        w_ptr,
        M,
        N,
        rows,
        stride_am,
        K,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        False,
    )
    head_values = head_x.to(gl.float32)
    variance = gl.sum(head_values * head_values, axis=1) / HEAD_DIM
    rsig = gl.convert_layout(gl.rsqrt(variance + eps), gl.SliceLayout(1, out_l))
    gate = sums.to(y_ptr.dtype.element_ty).to(gl.float32)
    gated = (
        x.to(gl.float32) * rsig[:, None] * norm_w[None, :] * (1 / (1 + gl.exp(-gate)))
    )
    cdna4.buffer_store(
        gated.to(y_ptr.dtype.element_ty),
        y_ptr,
        o_m[:, None] * stride_ym + col[None, :],
        mask=(o_m < M)[:, None] & col_ok[None, :],
    )


@gluon.jit
def _rmsnorm_rows_in_place(
    ptr,
    norm_w_ptr,
    M,
    stride_m,
    eps,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
    NORM_M: gl.constexpr,
):
    """RMS-normalize the ``[M, WIDTH]`` rows at ``ptr`` in place as
    ``rmsnorm_fused_parallel`` does, bit for bit."""
    layout: gl.constexpr = _norm_rows_layout(BLOCK, gl.num_warps())
    m = gl.arange(0, NORM_M, gl.SliceLayout(1, layout))
    d = gl.arange(0, BLOCK, gl.SliceLayout(0, layout))
    mask = (m < M)[:, None] & (d < WIDTH)[None, :]
    offs = m[:, None] * stride_m + d[None, :]
    values = cdna4.buffer_load(ptr, offs, mask=mask, other=0.0).to(gl.float32)
    inverse_rms = gl.rsqrt(gl.sum(values * values, axis=1) / WIDTH + eps)
    norm_w = cdna4.buffer_load(norm_w_ptr, d, mask=d < WIDTH, other=0.0)
    normed = values * inverse_rms[:, None] * norm_w.to(gl.float32)[None, :]
    cdna4.buffer_store(normed.to(ptr.dtype.element_ty), ptr, offs, mask=mask)


@gluon.jit(launch_metadata=_gemv_launch_metadata, do_not_specialize=("M",))
def gluon_rmsnorm_gemv_a16w16_gfx950(
    x_ptr,
    norm_w_ptr,
    w_ptr,
    y_ptr,
    x_norm_ptr,
    kv_ptr,
    kv_norm_w_ptr,
    M,
    N,
    rows,
    tiles,
    stride_xm,
    stride_ym,
    stride_nm,
    stride_kvm,
    eps,
    K: gl.constexpr,
    KV: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NORM_M: gl.constexpr,
    BLOCK_KV: gl.constexpr,
    KV_SPLIT: gl.constexpr,
):
    """The MFMA tile of ``gluon_gemv_a16w16_gfx950`` on ``rmsnorm(x, norm_w)``.

    Every program loads the first ``NORM_M`` rows of ``x`` ahead of its
    weights and normalizes them as ``rmsnorm_fused_parallel`` does, bit for
    bit; all programs compute the same rows, and program 0 also stores them
    to ``x_norm``. With ``KV > 0`` the ``[M, KV]`` rows of ``kv`` are
    normalized in place with ``kv_norm_w``: row ``t`` by tile ``t`` beside
    its weights with ``KV_SPLIT`` (every row a tile), else all of them by an
    extra program ``tiles``. A row sums in the same order either way.
    """
    tile = gl.program_id(0)
    if KV > 0 and not KV_SPLIT:
        if tile == tiles:
            _rmsnorm_rows_in_place(
                kv_ptr, kv_norm_w_ptr, M, stride_kvm, eps, KV, BLOCK_KV, NORM_M
            )
            return
    KS: gl.constexpr = gl.num_warps()
    KITER: gl.constexpr = KS * BLOCK_K
    ITERS: gl.constexpr = K // KITER
    # The norm's power-of-two row block: whole K iterations, the last padded.
    BLOCK_X: gl.constexpr = _pow2_at_least(ITERS) * KITER
    mfma: gl.constexpr = _mfma_layout(KS)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    x_l: gl.constexpr = _norm_rows_layout(BLOCK_X, KS)
    x_m = gl.arange(0, NORM_M, gl.SliceLayout(1, x_l))
    x_k = gl.arange(0, BLOCK_X, gl.SliceLayout(0, x_l))
    k_ok = x_k < K
    # Rows past M repeat row M - 1 (see gluon_gated_norm_gemv_a16w16_gfx950).
    # They go out ahead of the weights, so the norm waits on them alone and
    # runs under the weight stream.
    x = cdna4.buffer_load(
        x_ptr,
        gl.minimum(x_m, M - 1)[:, None] * stride_xm + x_k[None, :],
        mask=k_ok[None, :],
        other=0.0,
    )
    norm_w = cdna4.buffer_load(norm_w_ptr, x_k, mask=k_ok, other=0.0)
    if KV > 0 and KV_SPLIT:
        # The tile's kv row also goes out ahead of the weights.
        kv_l: gl.constexpr = _norm_rows_layout(BLOCK_KV, KS)
        kv_m = gl.arange(0, 1, gl.SliceLayout(1, kv_l))
        kv_d = gl.arange(0, BLOCK_KV, gl.SliceLayout(0, kv_l))
        kv_mask = (kv_m < 1)[:, None] & (kv_d < KV)[None, :] & (tile < M)
        kv_offs = (kv_m[:, None] + tile) * stride_kvm + kv_d[None, :]
        kv_row = cdna4.buffer_load(kv_ptr, kv_offs, mask=kv_mask, other=0.0)
        kv_w = cdna4.buffer_load(kv_norm_w_ptr, kv_d, mask=kv_d < KV, other=0.0)
    # Weight rows past the tile's are masked: they would only feed the
    # columns it never stores.
    w_offs, w_mask, _ = _mfma_weight_offsets(tile, N, rows, K, BLOCK_N, BLOCK_K, 8)
    gl.amd.hint.sched_barrier()
    ws = ()
    for it in gl.static_range(ITERS):
        ws += (cdna4.buffer_load(w_ptr, w_offs + it * KITER, mask=w_mask, cache=".cg"),)
    gl.amd.hint.sched_barrier()
    values = x.to(gl.float32)
    inverse_rms = gl.rsqrt(gl.sum(values * values, axis=1) / K + eps)
    normed = (values * inverse_rms[:, None] * norm_w.to(gl.float32)[None, :]).to(
        x_ptr.dtype.element_ty
    )
    if tile == 0:
        cdna4.buffer_store(
            normed,
            x_norm_ptr,
            x_m[:, None] * stride_nm + x_k[None, :],
            mask=(x_m < M)[:, None] & k_ok[None, :],
        )
    if KV > 0 and KV_SPLIT:
        if tile < M:
            kv_values = kv_row.to(gl.float32)
            kv_inverse_rms = gl.rsqrt(gl.sum(kv_values * kv_values, axis=1) / KV + eps)
            kv_normed = (
                kv_values * kv_inverse_rms[:, None] * kv_w.to(gl.float32)[None, :]
            )
            cdna4.buffer_store(
                kv_normed.to(kv_ptr.dtype.element_ty), kv_ptr, kv_offs, mask=kv_mask
            )
    # [K iteration * wave, row, BLOCK_K]: a K iteration's slice is the MFMA
    # tile's A operand, one BLOCK_K block of columns per wave.
    blocks: gl.constexpr = BLOCK_X // BLOCK_K
    normed_rows = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty,
        [blocks, BLOCK_M, BLOCK_K],
        _gated_shared_layout(blocks, BLOCK_M, BLOCK_K),
    )
    normed_rows.slice(0, NORM_M, 1).store(
        gl.permute(gl.reshape(normed, [NORM_M, blocks, BLOCK_K]), (1, 0, 2))
    )
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        a = normed_rows.slice(it * KS, KS).load(a_l)
        acc = cdna4.mfma(a, gl.convert_layout(ws[it], b_l), acc)
    out = gl.sum(acc, axis=0)
    out_l: gl.constexpr = gl.SliceLayout(0, mfma)
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = tile * rows + o_n
    col_ok = (o_n < rows) & (col < N)
    cdna4.buffer_store(
        out.to(y_ptr.dtype.element_ty),
        y_ptr,
        o_m[:, None] * stride_ym + col[None, :],
        mask=(o_m < M)[:, None] & col_ok[None, :],
    )


def _mfma_k_step(k: int, num_warps: int | None = None) -> tuple[int, int]:
    """``(BLOCK_K, num_warps)`` of the MFMA tile over a K-long row."""
    # Long K splits over eight waves, doubling the weight bytes in flight per CU.
    if num_warps is None:
        num_warps = _MFMA_LONG_K_WARPS if k >= _MFMA_LONG_K else NUM_WARPS
    return (128 if k >= 128 * num_warps else 64), num_warps


def _tall_config(
    m: int, n: int, k: int, cus: int
) -> tuple[int, int, int, int, int, int]:
    """``_config`` past ``MAX_M`` rows: the MFMA tile over ``BLOCK_M`` 32 or
    64 rows.

    Every program reads all ``m`` activation rows, so a program takes at
    least one MFMA width of columns (16; at most ``_MFMA_MAX_BLOCK_N``): a
    half-empty 16-column block would double the activation reads, and 8
    columns a program measured slower than 16 on the 2048-wide KDA gate at
    17-64 rows (MI350X). The per-wave K step keeps the wave's activation
    tile within ``_A16W8_TILE_BYTES_PER_LANE`` a lane, as in the FP8-weight
    GEMV, and no wave steps past K: a 128-long K over four waves takes 32 a
    wave, where the 16-row tile's 64 leaves two waves idle and measured
    slower.
    """
    block_m = triton.next_power_of_2(m)
    rows = min(max(triton.cdiv(n, cus), _MFMA_MIN_BLOCK_N), _MFMA_MAX_BLOCK_N)
    block_n = triton.next_power_of_2(rows)
    block_k, num_warps = _mfma_k_step(k)
    block_k = max(
        _MFMA_MIN_BLOCK_K,
        min(
            block_k,
            _A16W8_TILE_BYTES_PER_LANE * _WAVE // (2 * block_m),
            triton.next_power_of_2(triton.cdiv(k, num_warps)),
        ),
    )
    return rows, block_m, block_n, block_k, 0, num_warps


def _row_bucket(m: int) -> int:
    """Row bucket of ``_ROWS_PER_PROGRAM``: 1, 2-4, 5-8 or 9-16 rows."""
    return 1 if m == 1 else 4 if m <= 4 else 8 if m <= 8 else MAX_M


def _config(m: int, n: int, k: int, cus: int) -> tuple[int, int, int, int, int, int]:
    """``(rows, BLOCK_M, BLOCK_N, BLOCK_K, STAGES, num_warps)`` of a GEMV
    with ``n`` outputs on ``cus`` CUs."""
    measured = _ROWS_PER_PROGRAM.get((n, k), {}).get(_row_bucket(m))
    rows = triton.cdiv(n, cus) if measured is None else measured
    if m == 1:
        if measured is None:
            rows = min(rows, _MAX_ROWS_PER_PROGRAM)
        block_n = max(triton.next_power_of_2(rows), NUM_WARPS)
        rows_per_wave = block_n // NUM_WARPS
        # Largest chunk of at most _CHUNK_BYTES_PER_LANE weight bytes per lane.
        chunk = _CHUNK_BYTES_PER_LANE * _WAVE // (2 * rows_per_wave)
        chunk = max(min(triton.next_power_of_2(k), chunk), _FMA_MIN_CHUNK)
        chunks = triton.cdiv(k, _FMA_MIN_CHUNK)
        stage_bytes = block_n * _FMA_MIN_CHUNK * 2
        # The staged tile also holds the whole activation row in LDS, padded
        # to a power-of-2 chunk count; the ring gets what that leaves.
        x_bytes = triton.next_power_of_2(chunks) * _FMA_MIN_CHUNK * 2
        ring_bytes = min(_STAGED_LDS_BYTES, max(_LDS_BYTES - x_bytes, 0))
        stages = min(chunks, ring_bytes // stage_bytes, _STAGED_MAX_STAGES)
        stages = 1 << (stages.bit_length() - 1) if stages > 0 else 0  # power of 2
        staged = rows_per_wave <= _STAGED_MAX_ROWS_PER_WAVE
        if staged and stages >= _STAGED_MIN_STAGES:
            # Stream the share through an LDS ring of `stages` chunks; this
            # also beats one register chunk that covers all of K.
            return rows, 1, block_n, _FMA_MIN_CHUNK, stages, NUM_WARPS
        return rows, 1, block_n, chunk, 0, NUM_WARPS
    if m > MAX_M:
        return _tall_config(m, n, k, cus)
    block_k, num_warps = _mfma_k_step(k)
    if measured is None and rows > _MFMA_MAX_BLOCK_N:
        # Wide outputs: several narrow programs a CU instead of one tile of
        # more than _MFMA_MAX_BLOCK_N columns.
        if m <= _MFMA_NARROW_MAX_M:
            rows = _MFMA_MIN_BLOCK_N
            block_k, num_warps = _mfma_k_step(k, _MFMA_LONG_K_WARPS)
        else:
            rows = _MFMA_MAX_BLOCK_N
    block_n = max(triton.next_power_of_2(rows), _MFMA_MIN_BLOCK_N)
    return rows, _MFMA_BLOCK_M, block_n, block_k, 0, num_warps


def _a16w8_row_bucket(m: int) -> int:
    """Row bucket of ``_A16W8_TILES``: 1, 2-4, 5-8, 9-16 or 17-32 rows."""
    return 1 if m == 1 else triton.next_power_of_2(max(m, 4))


def _a16w8_config(m: int, n: int, k: int, cus: int) -> tuple[int, int, int, int, int]:
    """``(rows, BLOCK_M, BLOCK_N, BLOCK_K, num_warps)`` of the FP8-weight
    GEMV with ``m`` rows and ``n`` outputs on ``cus`` CUs."""
    block_m = max(triton.next_power_of_2(m), _MFMA_BLOCK_M)
    if m > _A16W8_TILES_MAX_M and (n, k) in _A16W8_WIDE_TILES:
        block_m, block_n, block_k = _A16W8_WIDE_TILES[n, k][block_m]
        return block_n, block_m, block_n, block_k, NUM_WARPS
    num_warps = _MFMA_LONG_K_WARPS if k >= _MFMA_LONG_K else NUM_WARPS
    tile = (
        _A16W8_TILES.get((n, k), {}).get(_a16w8_row_bucket(m))
        if m <= _A16W8_TILES_MAX_M
        else None
    )
    if tile is not None:
        rows, block_k = tile
        block_n = max(triton.next_power_of_2(rows), _MFMA_MIN_BLOCK_N)
        return rows, block_m, block_n, block_k, NUM_WARPS
    per_cu = triton.cdiv(n, cus)
    max_block_n = (
        _A16W8_WIDE_BLOCK_N
        if per_cu >= _A16W8_WIDE_COLUMNS_PER_CU
        else _A16W8_MAX_BLOCK_N
    )
    rows = min(per_cu, max_block_n)
    block_n = max(triton.next_power_of_2(rows), _MFMA_MIN_BLOCK_N)
    lane_bytes = _A16W8_TILE_BYTES_PER_LANE * _WAVE
    block_k = min(lane_bytes // (2 * block_m), lane_bytes // block_n)
    return rows, block_m, block_n, block_k, num_warps


def has_wide_gemv_a16w8_gfx950(n: int, k: int) -> bool:
    """Whether an ``[n, k]`` FP8 weight has measured tiles beyond 32 rows."""
    return (n, k) in _A16W8_WIDE_TILES


def prefers_gluon_gemv_a16w8_gfx950(m: int, n: int, k: int) -> bool:
    """Whether this GEMV measured faster than the per-token FP8 GEMM that
    ``mm(quant="fp8")`` would otherwise run for ``m`` rows of an ``[n, k]``
    weight (``_A16W8_PREFERRED_MAX_M``)."""
    return 1 <= m <= _A16W8_PREFERRED_MAX_M.get((n, k), 0)


def supports_gluon_gemv_a16w8_gfx950(m: int, n: int, k: int) -> bool:
    """Shapes the FP8-weight GEMV handles: ``1 <= M <= 128`` and K a multiple
    of 16 (whole 16-byte weight loads)."""
    return 1 <= m <= A16W8_MAX_M and n >= 1 and k % 16 == 0 and k >= 64


def supports_gluon_gemv_a16w16_gfx950(m: int, n: int, k: int) -> bool:
    """Shapes the GEMV handles: ``1 <= M <= 64`` and K a multiple of 16."""
    return 1 <= m <= TALL_MAX_M and n >= 1 and k % 16 == 0 and k >= 64


# Decode shapes (N, K) and the M buckets (1, 2-4, 5-16, 17-32, 33-64) where
# this GEMV beat the default selection of ``gemm.mm`` (Torch's skinny GEMM at
# one row, the decode GEMM or hipBLASLt above) in cold-cache standalone sweeps
# on MI350X.
_PREFERRED_BUCKETS: dict[tuple[int, int], frozenset[int]] = {
    # Qwen3.8-Flash-Next, TP2 unless noted.
    (1280, 2560): frozenset({1, 4, 16}),  # shared-expert gate-up (TP1)
    (2560, 640): frozenset({1, 4, 16}),  # shared-expert down (TP1)
    (2560, 2560): frozenset({4, 16}),
    (2560, 3072): frozenset({4, 16}),  # GDN out_proj, attention o_proj
    (6144, 2560): frozenset({4}),
    (6656, 2560): frozenset({4, 16}),  # attention QKV with the output gate
    (512, 2560): frozenset({1, 4}),  # MoE router gate
    (640, 2560): frozenset({1, 4}),  # shared-expert gate-up, QSA indexer
    # Kimi K3 TP8.
    (1536, 1536): frozenset({4, 16}),
    (2304, 1536): frozenset({4, 16}),
    (6400, 1536): frozenset({4, 16}),  # K3.1 stacked [q_b; wq_b]
    (3648, 7168): frozenset({4}),
    (6288, 7168): frozenset({4, 16}),
    (7168, 768): frozenset({4, 16}),
    (7168, 1536): frozenset({4, 16}),
    (7168, 3584): frozenset({4, 16}),
    (7168, 4224): frozenset({4, 16}),
    # GLM 5.3 Flash attention TP4.
    # The DSA indexer's merged wk | weights_proj (2-16 rows) and the KPool
    # compression gate (also the MTP layer's; 1-16 rows). MI350X, against
    # hipBLASLt: 3.3 vs 6.3 us at 1 row, 4.4-5.0 vs 6.2-6.5 at 2-4 rows,
    # 5.2-7.1 vs 8.4-9.0 at 6-16 rows.
    (160, 4096): frozenset({4, 16}),
    (128, 4096): frozenset({1, 4, 16}),
    # GLM-5.3-Flash's MTP eh_proj on one rank (its TP shards are 4096x2048):
    # 29%, 35% and 31% faster than hipBLASLt at 1, 2-4 and 8 rows on MI355X.
    (4096, 8192): frozenset({1, 4, 16}),
    (288, 4096): frozenset({4, 16}),  # MoE router gate
    (4096, 1536): frozenset({4, 16}),
    # KDA o_proj, fused q|k|v|beta|f_a|g_a projection and output-gate up
    # projection: 13-41%, 13-27% and 29-38% faster than the default at 1-16
    # rows in cold-weight graph replay on MI350X (the o_proj ties it at 5-16).
    (4096, 2048): frozenset({1, 4, 16}),
    (6416, 4096): frozenset({1, 4, 16}),
    # The gate's input is a column slice of the fused projection's rows, which
    # only this GEMV takes as it is: at 17-64 rows its tall tiles measured
    # faster than hipBLASLt on that slice in graph replay.
    (2048, 128): frozenset({1, 4, 16, 32, 64}),
    # DeepSeek V4.1 Flash TP4.
    (32, 5120): frozenset({1, 4, 16}),
    # Attention QKV with the output gate, 8192-wide hidden.
    (2304, 8192): frozenset({4, 16}),
    # 8192-hidden MLP at TP8 (gate/up and down): beat hipBLASLt at 8 and 16
    # rows in cold-weight graph replay on MI355X.
    (7168, 8192): frozenset({16}),
    (8192, 3584): frozenset({16}),
    # Qwen3.8-27B TP1 and its EAGLE-4 draft layer. Two rows of the shapes in
    # decode_gemv's _ROWS_CONFIGS take the row-CTA GEMV's measured tile.
    (5120, 5120): frozenset({4, 16}),  # draft attention o_proj
    (5120, 6144): frozenset({4, 16}),  # GDN out_proj, attention o_proj
    (5120, 15360): frozenset({1, 4, 16}),  # draft fc
    (5120, 16384): frozenset({4, 16}),  # draft MLP down
    (5120, 17408): frozenset({1, 4, 16}),  # MLP down
    (14336, 5120): frozenset({4, 16}),  # attention QKV with the output gate
    (16480, 5120): frozenset({4, 16}),  # GDN in_proj_qkvzba
    (34816, 5120): frozenset({4, 16}),  # MLP gate-up
    (15360, 10240): frozenset({4}),  # draft attention QKV
    (32768, 5120): frozenset({4}),  # draft MLP gate-up
    # Qwen3.8-Flash-Next TP1 (tile heights in _ROWS_PER_PROGRAM).
    (16480, 2560): frozenset({1, 4, 16}),  # GDN in_proj
    (13312, 2560): frozenset({1, 4, 16}),  # attention QKV with the output gate
    (2560, 6144): frozenset({1, 4, 16}),  # GDN out_proj, attention o_proj
    # Qwen4-35B-A3B TP1 and its MTP draft layer: 2-49% faster than hipBLASLt
    # at 2-16 rows. Single rows of the other shapes take the row-CTA GEMV.
    (256, 2048): frozenset({4, 16}),  # MoE router gate
    (640, 2048): frozenset({4, 16}),  # QSA indexer
    (2048, 2048): frozenset({4, 16}),  # draft fc
    (2048, 4096): frozenset({4, 16}),  # GDN out_proj, attention o_proj
    (9216, 2048): frozenset({4, 16}),  # attention QKV with the output gate
    (10240, 2048): frozenset({4, 16}),  # PLE projection
    (12352, 2048): frozenset({4, 16}),  # GDN in_proj
    # LM head: 19% faster than Torch's skinny GEMM at 4 rows; hipBLASLt is
    # faster at 8 and 16 rows.
    (248320, 2048): frozenset({4}),
    # Qwen4-35B-A3B MTP draft layer's shared expert (BF16 checkpoint), gate|up
    # and down: 0.64-0.85x of hipBLASLt (Torch's skinny GEMM at 1-4 rows) at 1,
    # 2-4 and 5-16 rows for the gate|up; 1.0x at 1-4 rows of the down (both at
    # the 3.7 us launch floor) and 0.65-0.67x at 5-16.
    (1024, 2048): frozenset({1, 4, 16}),
    (2048, 512): frozenset({1, 4, 16}),
    # GLM-5.3 NextN eh_proj, row-parallel over attention TP 8 / 4 / 1: beat
    # hipBLASLt at 1-16 rows in cold-weight graph replay.
    (6144, 1536): frozenset({1, 4, 16}),
    (6144, 3072): frozenset({1, 4, 16}),
    (6144, 12288): frozenset({1, 4, 16}),
}


# (N, K) -> last row count of the 5-16 bucket where this GEMV still beat the
# default; past it the default is faster.
_PREFERRED_LAST_M: dict[tuple[int, int], int] = {
    # Qwen3.8-Flash-Next TP1 in_proj: 21-34% faster than hipBLASLt at 9-13
    # rows, 2-6% slower at 14-16.
    (16480, 2560): 13,
}


# (N, K) -> first row count of the 5-16 bucket from which the default is
# faster than this GEMV when it replays a tuned BLAS solution (TunableOp) for
# the GEMM, as the ROCm 7.2 section of _hipblaslt/configs/gcn_arch=gfx950.csv
# lists. Without one (another software stack's section, or no file loaded)
# the GEMV keeps these rows: it beat the untuned default there. Qwen3.8-27B
# TP1, MI355X, cold-weight graph replay against the tuned solutions.
_TUNED_DEFAULT_FIRST_M: dict[tuple[int, int], int] = {
    # GDN in_proj_qkvzba: the tuned default is 8-15% faster at 5-16 rows.
    (16480, 5120): 5,
    # MLP gate-up: within 3% at 5-10 rows, 1-7% slower at 11-16.
    (34816, 5120): 11,
    # MLP down: 2-8% faster at 5-10 rows, even at 11, 2-9% slower at 12-16.
    (5120, 17408): 12,
    # Attention QKV with the output gate: 2-3% faster at 5-10 rows, within
    # 1% at 11-12 (no tuned solution there), 6-10% slower at 13-16.
    (14336, 5120): 13,
}


def prefers_gluon_gemv_a16w16_gfx950(
    m: int,
    n: int,
    k: int,
    default_is_tuned: Callable[[int, int, int], bool] | None = None,
) -> bool:
    """Whether this GEMV measured faster than the default selection here.

    Args:
        m: Rows of the activation.
        n: Rows of the weight (output features).
        k: Shared dimension.
        default_is_tuned: ``(m, n, k) -> bool``, whether the default runs a
            tuned BLAS solution for this GEMM in this process. Asked only on
            the rows where a tuned default measured faster than this GEMV;
            None counts as untuned.
    """
    bucket = (
        None
        if not 1 <= m <= TALL_MAX_M
        else 1 if m == 1 else 4 if m <= 4 else max(triton.next_power_of_2(m), 16)
    )
    if bucket not in _PREFERRED_BUCKETS.get(
        (n, k), frozenset()
    ) or m > _PREFERRED_LAST_M.get((n, k), TALL_MAX_M):
        return False
    first = _TUNED_DEFAULT_FIRST_M.get((n, k))
    return (
        first is None
        or m < first
        or default_is_tuned is None
        or not default_is_tuned(m, n, k)
    )


def launch_gluon_gemv_a16w16_gfx950(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Run the decode GEMV ``out = x @ weight.T``.

    Args:
        x: ``[M, K]`` fp16/bf16 activations with unit inner stride (rows any
            number of elements apart, up to 2^30 elements in all),
            ``1 <= M <= 64`` and ``K`` a multiple of 16.
        weight: Contiguous ``[N, K]`` weight in ``x``'s dtype.
        out: ``[M, N]`` destination in ``x``'s dtype with unit inner stride.

    Returns:
        ``out``.
    """
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2:
        raise ValueError("decode GEMV expects 2D x, weight and out")
    if x.dtype not in _SUPPORTED_DTYPES or not x.is_cuda:
        raise ValueError("decode GEMV expects fp16/bf16 GPU activations")
    for name, tensor in (("weight", weight), ("out", out)):
        if tensor.dtype != x.dtype or tensor.device != x.device:
            raise ValueError(f"{name} must match x's dtype and device")
    m, k = x.shape
    n, k_w = weight.shape
    if k_w != k or not weight.is_contiguous():
        raise ValueError(f"weight must be a contiguous [N, {k}] matrix")
    if tuple(out.shape) != (m, n) or out.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError(f"out must be [{m}, {n}] and x and out row-major")
    if not supports_gluon_gemv_a16w16_gfx950(m, n, k):
        raise ValueError(f"decode GEMV does not support M={m}, N={n}, K={k}")
    # The tile's activation offsets (row x stride_xm + k) are 32-bit buffer
    # offsets in elements, and a byte offset must stay below 2^31: rows that
    # far apart would wrap.
    if (m - 1) * x.stride(0) + k > _X_MAX_ELEMENTS:
        raise ValueError(f"decode GEMV rows {x.stride(0)} elements apart overflow")
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows, block_m, block_n, block_k, stages, num_warps = _config(m, n, k, cus)
    gluon_gemv_a16w16_gfx950[(triton.cdiv(n, rows),)](
        x,
        weight,
        out,
        m,
        n,
        rows,
        x.stride(0),
        out.stride(0),
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        STAGES=stages,
        num_warps=num_warps,
    )
    return out


def launch_gluon_gemv_a16w8_gfx950(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Run the FP8-weight decode GEMV ``out = (x @ weight.T) * weight_scale``.

    The weights upcast exactly to ``x``'s dtype and the sums run in FP32, so
    the only rounding past the weight quantization is the output's.

    Args:
        x: ``[M, K]`` fp16/bf16 activations with unit inner stride,
            ``1 <= M <= 128`` and ``K`` a multiple of 16.
        weight: Contiguous ``[N, K]`` ``float8_e4m3fn`` weight.
        weight_scale: Contiguous FP32 ``[N]`` (or ``[N, 1]``) scale of each
            weight row.
        out: ``[M, N]`` destination in ``x``'s dtype or FP32 with unit inner
            stride.

    Returns:
        ``out``.
    """
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2:
        raise ValueError("decode GEMV expects 2D x, weight and out")
    if x.dtype not in _SUPPORTED_DTYPES or not x.is_cuda:
        raise ValueError("decode GEMV expects fp16/bf16 GPU activations")
    if weight.dtype != torch.float8_e4m3fn or weight.device != x.device:
        raise ValueError("weight must be float8_e4m3fn on x's device")
    if out.dtype not in (x.dtype, torch.float32) or out.device != x.device:
        raise ValueError("out must be in x's dtype or FP32 on x's device")
    m, k = x.shape
    n, k_w = weight.shape
    if k_w != k or not weight.is_contiguous():
        raise ValueError(f"weight must be a contiguous [N, {k}] matrix")
    if (
        weight_scale.dtype != torch.float32
        or weight_scale.numel() != n
        or not weight_scale.is_contiguous()
        or weight_scale.device != x.device
    ):
        raise ValueError(f"weight_scale must be a contiguous FP32 tensor of {n}")
    if tuple(out.shape) != (m, n) or out.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError(f"out must be [{m}, {n}] and x and out row-major")
    if not supports_gluon_gemv_a16w8_gfx950(m, n, k):
        raise ValueError(f"FP8-weight GEMV does not support M={m}, N={n}, K={k}")
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows, block_m, block_n, block_k, num_warps = _a16w8_config(m, n, k, cus)
    # Raw-buffer accesses must span less than 2 GiB from each program's
    # base. Row tiles already rebase in the kernel. If even one tile spans
    # too far, rebase between launches without changing its reduction order.
    x_limit = (2**31 - 1) // x.element_size()
    y_limit = (2**31 - 1) // out.element_size()
    if k > x_limit or n > y_limit:
        raise ValueError("FP8-weight GEMV needs input and output rows below 2 GiB")
    stride_xm, stride_ym = x.stride(0), out.stride(0)
    buffer_rows = 1 + min(
        (x_limit - k) // max(stride_xm, 1), (y_limit - n) // max(stride_ym, 1)
    )
    launch_rows = m if buffer_rows >= block_m else min(m, buffer_rows)
    # A stride beyond the buffer permits only one live row. Its unused
    # stride may not even fit the kernel's int32 offset arithmetic.
    if stride_xm > x_limit:
        stride_xm = k
    if stride_ym > y_limit:
        stride_ym = n
    grid = (triton.cdiv(n, rows),)
    if m > block_m:
        grid = (triton.cdiv(launch_rows, block_m), *grid)
    for start in range(0, m, launch_rows):
        count = min(m - start, launch_rows)
        gluon_gemv_a16w8_gfx950[grid](
            x[start:] if start else x,
            weight,
            weight_scale,
            out[start:] if start else out,
            count,
            n,
            rows,
            stride_xm,
            stride_ym,
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            TILED_M=m > block_m,
            num_warps=num_warps,
        )
    return out


_a16w16_warmed: set[tuple[int, int, tuple[int, ...], torch.dtype, torch.device]] = set()


def warm_gluon_gemv_a16w16_gfx950(
    n: int,
    k: int,
    row_counts: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Compile, without launching, the GEMV of every row count in
    ``row_counts`` for an ``[n, k]`` weight, once per shape: each row bucket
    takes its own tile, so no row count a caller sends here compiles in a
    graph capture or while serving.

    Args:
        n: Output columns of the weight.
        k: Reduction width of the weight.
        row_counts: Row counts ``1 <= m <= TALL_MAX_M`` the caller launches.
        dtype: Activation and weight dtype (BF16 or FP16).
        device: The GPU the kernel runs on.
    """
    key = (n, k, row_counts, dtype, device)
    if key in _a16w16_warmed:
        return
    if not all(supports_gluon_gemv_a16w16_gfx950(m, n, k) for m in row_counts):
        raise ValueError(
            f"decode GEMV does not support rows {row_counts}, N={n}, K={k}"
        )
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    rows_max = max(row_counts)
    x = torch.empty((rows_max, k), dtype=dtype, device=device)
    weight = torch.empty((n, k), dtype=dtype, device=device)
    out = torch.empty((rows_max, n), dtype=dtype, device=device)
    configs = {_config(m, n, k, cus): m for m in row_counts}
    for (rows, block_m, block_n, block_k, stages, num_warps), m in configs.items():
        compile_ahead(
            gluon_gemv_a16w16_gfx950,
            x,
            weight,
            out,
            m,
            n,
            rows,
            x.stride(0),
            out.stride(0),
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            STAGES=stages,
            num_warps=num_warps,
        )
    _a16w16_warmed.add(key)


_a16w8_warmed: set[tuple[int, int, int, torch.dtype, torch.device]] = set()


def warm_gluon_gemv_a16w8_gfx950(
    n: int, k: int, max_m: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Compile the FP8-weight GEMV for every row bucket up to ``max_m`` rows of
    an ``[n, k]`` weight, once per shape, so no row count compiles in a graph
    capture or while serving. Each bucket's tile is a different binary when
    the shape has measured tiles (``_A16W8_TILES``, ``_A16W8_WIDE_TILES``).

    Args:
        n: Output columns of the weight.
        k: Reduction width of the weight.
        max_m: Most rows a launch takes, at most ``A16W8_MAX_M``.
        dtype: Activation dtype (BF16 or FP16).
        device: The GPU the kernel runs on.
    """
    key = (n, k, max_m, dtype, device)
    if key in _a16w8_warmed:
        return
    if not supports_gluon_gemv_a16w8_gfx950(max_m, n, k):
        raise ValueError(f"FP8-weight GEMV does not support M={max_m}, N={n}, K={k}")
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    x = torch.empty((max_m, k), dtype=dtype, device=device)
    weight = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
    scale = torch.empty((n,), dtype=torch.float32, device=device)
    out = torch.empty((max_m, n), dtype=dtype, device=device)
    # One row count of every bucket (1, 2-4, 5-8, ... rows), the last one
    # clipped to max_m.
    for bucket_m in (1, 4, 8, 16, 32, 64, A16W8_MAX_M):
        m = min(bucket_m, max_m)
        rows, block_m, block_n, block_k, num_warps = _a16w8_config(m, n, k, cus)
        compile_ahead(
            gluon_gemv_a16w8_gfx950,
            x,
            weight,
            scale,
            out,
            m,
            n,
            rows,
            x.stride(0),
            out.stride(0),
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            TILED_M=m > block_m,
            num_warps=num_warps,
        )
        if m == max_m:
            break
    _a16w8_warmed.add(key)


def supports_gluon_gated_norm_gemv_a16w16_gfx950(
    m: int, n: int, k: int, num_heads: int, head_dim: int
) -> bool:
    """Whether the gated GEMV runs ``m`` rows of ``num_heads`` heads into ``n``.

    It is the MFMA tile (2 to ``_GATED_MAX_M`` rows) whose per-wave K step is
    one head, over at most ``_GATED_MAX_ITERS`` K iterations of whole heads.
    """
    if not (
        2 <= m <= _GATED_MAX_M
        and supports_gluon_gemv_a16w16_gfx950(m, n, k)
        and num_heads * head_dim == k
    ):
        return False
    block_k, num_warps = _mfma_k_step(k)
    k_iter = num_warps * block_k
    return (
        num_warps == NUM_WARPS
        and block_k == head_dim
        and k % k_iter == 0
        and k <= _GATED_MAX_ITERS * k_iter
    )


def launch_gluon_gated_norm_gemv_a16w16_gfx950(
    x: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Run ``out = rmsnorm_gated_sigmoid(x, gate, norm_weight) @ weight.T``.

    Every program recomputes all gated heads from ``x`` and ``gate``, keeping
    both the Triton gated norm's rounding and the MFMA tile's K reduction, so
    ``out`` is bitwise ``rmsnorm_gated_sigmoid`` followed by
    ``launch_gluon_gemv_a16w16_gfx950``. Programs always take whole tiles:
    each one repeats the norm, which outweighs what half tiles gain on small
    ``M``.

    Args:
        x: Contiguous BF16 attention output ``[M, num_heads * head_dim]``.
        gate: BF16 gate logits with ``x``'s shape and a unit inner stride.
        norm_weight: ``[head_dim]`` weight of the per-head RMSNorm.
        weight: Contiguous BF16 projection weight ``[N, K]``.
        out: ``[M, N]`` BF16 destination with unit inner stride.
        eps: Epsilon added to each per-head variance.

    Returns:
        ``out``.
    """
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2 or norm_weight.ndim != 1:
        raise ValueError("gated GEMV expects 2D x, weight and out and a 1D norm")
    m, k = x.shape
    n = weight.shape[0]
    head_dim = norm_weight.numel()
    if (
        x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or gate.shape != x.shape
        or gate.dtype != x.dtype
        or gate.stride(1) != 1
        or weight.dtype != x.dtype
        or not weight.is_contiguous()
        or weight.shape[1] != k
        or not norm_weight.is_contiguous()
        or tuple(out.shape) != (m, n)
        or out.dtype != x.dtype
        or out.stride(1) != 1
        or len({x.device, gate.device, norm_weight.device, weight.device, out.device})
        != 1
    ):
        raise ValueError(
            "expected contiguous BF16 rows, their gate, a [head_dim] norm, "
            "[N, K] and a row-major [M, N]"
        )
    if head_dim == 0 or not supports_gluon_gated_norm_gemv_a16w16_gfx950(
        m, n, k, k // head_dim, head_dim
    ):
        raise ValueError(
            f"gated GEMV does not support M={m}, N={n}, K={k}, head_dim={head_dim}"
        )
    rows, num_warps, tiling = gluon_gated_norm_gemv_a16w16_tiling_gfx950(
        m, n, k, x.device
    )
    gluon_gated_norm_gemv_a16w16_gfx950[(triton.cdiv(n, rows),)](
        x,
        gate,
        norm_weight,
        weight,
        out,
        m,
        n,
        rows,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        eps,
        **tiling,
        num_warps=num_warps,
    )
    return out


def gluon_gated_norm_gemv_a16w16_tiling_gfx950(
    m: int, n: int, k: int, device: torch.device
) -> tuple[int, int, dict[str, int]]:
    """The gated GEMV's tiling of ``m`` rows into ``n`` outputs over ``k``.

    Returns:
        ``(rows, num_warps, constexprs)``: each program's output columns (one
        program a CU), its warps, and the ``K``, ``BLOCK_M``, ``BLOCK_N``,
        ``BLOCK_K`` and ``NORM_M`` that :func:`gluon_gated_norm_gemv_tile_gfx950`
        takes.
    """
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    rows = triton.cdiv(n, cus)
    block_k, num_warps = _mfma_k_step(k)
    return (
        rows,
        num_warps,
        dict(
            K=k,
            BLOCK_M=_MFMA_BLOCK_M,
            BLOCK_N=max(triton.next_power_of_2(rows), _MFMA_MIN_BLOCK_N),
            BLOCK_K=block_k,
            NORM_M=max(triton.next_power_of_2(m), 4),
        ),
    )


def supports_gluon_gate_gemv_gated_norm_gfx950(
    m: int, n: int, k: int, head_dim: int, cus: int
) -> bool:
    """Whether one launch runs ``rmsnorm_gated_sigmoid`` on ``m`` rows of
    ``n // head_dim`` heads whose gate is the decode GEMV over ``k``.

    Each program takes the GEMV's own MFMA tile for these rows (2 to 16 rows;
    ``cus`` sets its tiling), whose columns must lie in one head, with the
    four waves that spread a 128-wide head as the Triton gated norm does.
    """
    if not (
        2 <= m <= MAX_M
        and supports_gluon_gemv_a16w16_gfx950(m, n, k)
        and head_dim == 128
        and n % head_dim == 0
    ):
        return False
    rows, block_m, _, _, _, num_warps = _config(m, n, k, cus)
    return block_m == _MFMA_BLOCK_M and num_warps == NUM_WARPS and head_dim % rows == 0


def launch_gluon_gate_gemv_gated_norm_gfx950(
    x: torch.Tensor,
    gate_input: torch.Tensor,
    gate_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Run ``out = rmsnorm_gated_sigmoid(x, gate_input @ gate_weight.T,
    norm_weight)`` in one launch, with the decode GEMV's tiling.

    Bitwise ``launch_gluon_gemv_a16w16_gfx950`` on ``gate_input`` followed by
    ``rmsnorm_gated_sigmoid``: the gate takes that GEMV's MFMA tile and
    rounding, the norm that Triton kernel's per-head order.

    Args:
        x: BF16 rows ``[M, N]`` to normalize (``N // head_dim`` heads) with
            unit inner stride.
        gate_input: BF16 ``[M, K]`` input of the gate projection with unit
            inner stride (rows any multiple of 16 elements apart).
        gate_weight: Contiguous BF16 gate projection weight ``[N, K]``.
        norm_weight: ``[head_dim]`` weight of the per-head RMSNorm.
        out: ``[M, N]`` BF16 destination with unit inner stride.
        eps: Epsilon added to each per-head variance.

    Returns:
        ``out``.
    """
    if (
        x.ndim != 2
        or gate_input.ndim != 2
        or gate_weight.ndim != 2
        or out.ndim != 2
        or norm_weight.ndim != 1
    ):
        raise ValueError("gate-projected gated norm expects 2D rows and a 1D norm")
    m, n = x.shape
    k = gate_input.shape[1]
    head_dim = norm_weight.numel()
    if (
        x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(1) != 1
        or gate_input.shape[0] != m
        or gate_input.dtype != x.dtype
        or gate_input.stride(1) != 1
        or gate_weight.dtype != x.dtype
        or not gate_weight.is_contiguous()
        or tuple(gate_weight.shape) != (n, k)
        or not norm_weight.is_contiguous()
        or tuple(out.shape) != (m, n)
        or out.dtype != x.dtype
        or out.stride(1) != 1
        or len(
            {
                x.device,
                gate_input.device,
                gate_weight.device,
                norm_weight.device,
                out.device,
            }
        )
        != 1
    ):
        raise ValueError(
            "expected BF16 [M, N] rows, a row-major [M, K] gate input, its "
            "contiguous [N, K] weight, a [head_dim] norm and a row-major [M, N] out"
        )
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    if not supports_gluon_gate_gemv_gated_norm_gfx950(m, n, k, head_dim, cus):
        raise ValueError(
            f"gate-projected gated norm does not support M={m}, N={n}, K={k}, "
            f"head_dim={head_dim}"
        )
    # Every offset is a 32-bit buffer offset in elements (bytes below 2^31).
    if (
        max(
            (m - 1) * x.stride(0) + n,
            (m - 1) * out.stride(0) + n,
            (m - 1) * gate_input.stride(0) + k,
        )
        > _X_MAX_ELEMENTS
    ):
        raise ValueError("gate-projected gated norm rows overflow 32-bit offsets")
    rows, _, block_n, block_k, _, num_warps = _config(m, n, k, cus)
    gluon_gate_gemv_gated_norm_gfx950[(triton.cdiv(n, rows),)](
        x,
        gate_input,
        gate_weight,
        norm_weight,
        out,
        m,
        n,
        rows,
        x.stride(0),
        gate_input.stride(0),
        out.stride(0),
        eps,
        K=k,
        HEAD_DIM=head_dim,
        BLOCK_M=_MFMA_BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return out


def supports_gluon_rmsnorm_gemv_a16w16_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the RMSNorm GEMV runs ``m`` rows of width ``k`` into ``n``.

    It is the MFMA tile (2 to 16 rows) over at most ``_RMSNORM_MAX_ITERS``
    whole K iterations, on the four waves of ``rmsnorm_fused_parallel``'s
    Triton launch (its row layout depends on them).
    """
    if not (2 <= m <= MAX_M and supports_gluon_gemv_a16w16_gfx950(m, n, k)):
        return False
    block_k, num_warps = _mfma_k_step(k)
    k_iter = num_warps * block_k
    return (
        num_warps == NUM_WARPS and k % k_iter == 0 and k <= _RMSNORM_MAX_ITERS * k_iter
    )


# Decode shapes (N, K) and the most rows at which the RMSNorm GEMV beat
# rmsnorm_fused_parallel followed by this GEMV, in MALL-cold graph replay on
# MI355X. Every program normalizes all rows ahead of its MFMAs, so the win
# turns into a loss as rows grow; shapes not listed keep the two launches.
_RMSNORM_PREFERRED_MAX_M: dict[tuple[int, int], int] = {
    (6400, 1536): 8,  # K3.1 stacked [q_b; wq_b]
}


def prefers_gluon_rmsnorm_gemv_a16w16_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the RMSNorm GEMV measured faster than its two launches here."""
    return m <= _RMSNORM_PREFERRED_MAX_M.get((n, k), 0)


def launch_gluon_rmsnorm_gemv_a16w16_gfx950(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    x_norm: torch.Tensor,
    eps: float,
    kv: torch.Tensor | None = None,
    kv_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ``x_norm = rmsnorm(x, norm_weight)`` and ``out = x_norm @ weight.T``.

    ``x_norm`` (and ``kv``, normalized in place with ``kv_norm_weight`` when
    given) are bitwise ``rmsnorm_fused_parallel``'s outputs with the same
    ``eps`` where its rows are 16-byte aligned (its Triton launch then loads
    them in 16-byte vectors), and ``out`` is bitwise
    ``launch_gluon_gemv_a16w16_gfx950(x_norm, weight)``.

    Args:
        x: BF16 ``[M, K]`` rows with unit inner stride, ``2 <= M <= 16``.
        norm_weight: Contiguous ``[K]`` RMSNorm weight.
        weight: Contiguous BF16 projection weight ``[N, K]``.
        out: ``[M, N]`` BF16 destination with unit inner stride.
        x_norm: ``[M, K]`` BF16 destination of the normalized rows with unit
            inner stride.
        eps: Epsilon added to each row's variance.
        kv: Optional BF16 ``[M, KV]`` rows with unit inner stride, normalized
            in place.
        kv_norm_weight: Contiguous ``[KV]`` RMSNorm weight of ``kv``.

    Returns:
        ``out``.
    """
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2 or norm_weight.ndim != 1:
        raise ValueError("RMSNorm GEMV expects 2D x, weight and out and a 1D norm")
    if (kv is None) != (kv_norm_weight is None):
        raise ValueError("kv and kv_norm_weight go together")
    m, k = x.shape
    n = weight.shape[0]
    tensors = [x, norm_weight, weight, out, x_norm]
    if kv is not None:
        tensors += [kv, kv_norm_weight]
        if (
            kv.ndim != 2
            or kv.shape[0] != m
            or kv.stride(1) != 1
            or tuple(kv_norm_weight.shape) != (kv.shape[1],)
            or not kv_norm_weight.is_contiguous()
        ):
            raise ValueError(f"kv must be [{m}, KV] row-major with a [KV] norm")
    if (
        not x.is_cuda
        or any(tensor.dtype != torch.bfloat16 for tensor in tensors)
        or len({tensor.device for tensor in tensors}) != 1
        or x.stride(1) != 1
        or tuple(norm_weight.shape) != (k,)
        or not norm_weight.is_contiguous()
        or weight.shape[1] != k
        or not weight.is_contiguous()
        or tuple(out.shape) != (m, n)
        or out.stride(1) != 1
        or tuple(x_norm.shape) != (m, k)
        or x_norm.stride(1) != 1
    ):
        raise ValueError(
            "expected BF16 row-major [M, K] rows and x_norm, a [K] norm, "
            "a contiguous [N, K] weight and a row-major [M, N] out"
        )
    if not supports_gluon_rmsnorm_gemv_a16w16_gfx950(m, n, k):
        raise ValueError(f"RMSNorm GEMV does not support M={m}, N={n}, K={k}")
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows = triton.cdiv(n, cus)
    block_n = max(triton.next_power_of_2(rows), _MFMA_MIN_BLOCK_N)
    block_k, num_warps = _mfma_k_step(k)
    tiles = triton.cdiv(n, rows)
    kv_width = 0 if kv is None else kv.shape[1]
    kv_split = tiles >= m
    gluon_rmsnorm_gemv_a16w16_gfx950[(tiles + (kv is not None and not kv_split),)](
        x,
        norm_weight,
        weight,
        out,
        x_norm,
        x if kv is None else kv,
        norm_weight if kv is None else kv_norm_weight,
        m,
        n,
        rows,
        tiles,
        x.stride(0),
        out.stride(0),
        x_norm.stride(0),
        0 if kv is None else kv.stride(0),
        eps,
        K=k,
        KV=kv_width,
        BLOCK_M=_MFMA_BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NORM_M=max(triton.next_power_of_2(m), 4),
        BLOCK_KV=triton.next_power_of_2(max(kv_width, 1)),
        KV_SPLIT=kv_split,
        num_warps=num_warps,
    )
    return out
