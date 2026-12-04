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

"""4-wave quadrant dense16 GEMM on gfx950 (AGPR accumulators).

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16. The schedule is the 4-wave
quadrant GEMM of the gfx950 Gluon tutorial (``intra_wave/a16w16`` v8/v9): a
``BLOCK_M x BLOCK_N`` output tile (128 or 256 each way) split into four
quadrants, each operand half in its own double-buffered LDS allocation,
filled by direct-to-LDS buffer loads two K steps ahead; FP32 accumulators
pinned to AGPRs (``cd_regclass="a"``), the MFMA scheduler interleaving LDS
reads, copies and MFMAs. One wave per SIMD, one tile per program.

It serves two regimes, both chosen by ``_config`` from the rows, the weight
and the CU count:

* a weight far wider than the GPU has CUs and far larger than the last-level
  cache (an LM head), one row tile of 128 or 256 rows: the weight streams
  once, non-temporal, in many rounds of ``BLOCK_M x 256`` tiles;
* a few hundred rows of a wide projection where half tiles (128 x 256 or
  256 x 128) fill one round of the CUs: at least 3/4 of them busy, every row
  tile more than 2/3 full.

Why it is built this way, measured on MI350X (the part runs MFMA-dense code
power-capped at 1.2-1.6 GHz, so energy per FLOP sets the time once the tile
is MFMA heavy):

* one wave per SIMD reads half the LDS operand bytes per FLOP of the 8-wave
  ping-pong (two waves of 128 x 64 per quadrant pair instead of four of
  64 x 32): its clock runs ~10% higher under the same load;
* activation rows past M are zero-filled by masked loads instead of clamped
  copies of the last row: MFMAs over zero operands cost less energy, which
  is worth 4-7% at 160-192 rows of a 256-row tile.

A row's bits depend only on that row and the weight: every output element
accumulates the same K order in the same MFMA chain whatever the tile.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.direct import _direct_load_layout

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

__all__ = [
    "compile_gluon_mm_a16w16_quad_gfx950",
    "gluon_mm_a16w16_quad_gfx950",
    "launch_gluon_mm_a16w16_quad_gfx950",
    "measured_rows_gluon_mm_a16w16_quad_gfx950",
    "prefers_gluon_mm_a16w16_quad_gfx950",
    "supports_gluon_mm_a16w16_quad_gfx950",
]

_ALIGN = 16
_BLOCK_K = gl.constexpr(64)
_NUM_WARPS = gl.constexpr(4)
_TILE_SIDES = (128, 256)

# Wide-weight regime: weights, as (N, K), whose row tiles measured at or
# under hipBLASLt (cold weights, graph replay, a 50% duty spin as in decode):
# the Qwen4 LM head, 0.97-0.99x at 100-128 rows, 0.94-1.00x at 148-256 and
# 0.98-1.04x at 73-96, 1.04-1.05x at 132-144 rows (a 256-row tile half
# empty), hence a tile more than 9/16 full. The Qwen3.8-Flash-Next LM head
# (248320 x 2560) measured mixed (0.95-1.04x, one placement 1.22x at 128
# rows) and keeps hipBLASLt.
_WIDE_SHAPES = frozenset({(248320, 2048)})
# One-round regime: projections whose rows under the rule measured at or
# under hipBLASLt (two placements; scratch/gemm7 midF2): Qwen4 GDN in_proj
# 0.85-0.98x at 352-576 rows (1.02-1.05x at 608-640), attention QKV
# 0.83-0.99x at 544-896 (1.00-1.01x at 704 and 896), PLE KV 0.79-0.98x at
# 544-768.
_ROUND_SHAPES = frozenset({(12352, 2048), (9216, 2048), (10240, 2048)})
# One round: at least this share of the CUs busy, every row tile more than
# this full (rows past M still cost MFMA cycles).
_ROUND_MIN_CU_SHARE = (3, 4)
_ROUND_MIN_ROW_FILL = (2, 3)


class _QuadConfig(NamedTuple):
    block_m: int
    block_n: int
    weight_nt: bool


def _quad_launch_metadata(grid, kernel, args):
    """Report logical GEMM work and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["a_ptr"].element_size()
    column_tiles = triton.cdiv(n, args["BLOCK_N"])
    row_tiles = triton.cdiv(m, args["BLOCK_M"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # The weight once a row tile, the activation once a column tile
        # (the re-reads from L2), the output once.
        "bytes": (row_tiles * n * k + column_tiles * m * k + m * n) * elem,
    }


@gluon.constexpr_function
def _quadrant_shared_layout(rows: int, k_rows: bool, num_warps: int):
    """Padded LDS layout of one operand half (``rows`` x 64 along K).

    Offset order, fastest first: the 64 K elements of a row, the rows a
    wave's 64 lanes cover, the rows of the waves, then the rows of a lane's
    further loads. A wave's direct-to-LDS load thus fills one contiguous
    512-element span (``_direct_load_layout``), and 16 elements of padding
    every 512 keep the MFMA operand reads free of bank conflicts.
    """
    log_rows = rows.bit_length() - 1
    warp_bits = num_warps.bit_length() - 1
    lane_row_bits = 3  # 64 lanes = 8 along K (16 bytes each) x 8 rows
    reg_row_bits = log_rows - warp_bits - lane_row_bits

    def basis(row, k):
        return [k, row] if k_rows else [row, k]

    order = (
        [basis(0, 1 << i) for i in range(6)]
        + [basis(1 << i, 0) for i in range(warp_bits + reg_row_bits, log_rows)]
        + [basis(1 << i, 0) for i in range(warp_bits)]
        + [basis(1 << i, 0) for i in range(warp_bits, warp_bits + reg_row_bits)]
    )
    shape = [64, rows] if k_rows else [rows, 64]
    return gl.PaddedSharedLayout([[512, 16]], order, [], shape)


@gluon.jit(launch_metadata=_quad_launch_metadata, do_not_specialize=("M", "GRID"))
def gluon_mm_a16w16_quad_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    GRID,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WEIGHT_NT: gl.constexpr,
):
    """One ``BLOCK_M x BLOCK_N`` output tile per program; see the module
    docstring. Programs walk the column tiles of one row tile after another,
    the consecutive ones landing on different XCDs.
    """
    BLOCK_K: gl.constexpr = _BLOCK_K
    gl.static_assert(K % (2 * BLOCK_K) == 0 and K >= 4 * BLOCK_K)
    gl.static_assert(N % 8 == 0)
    # Tile-local offsets are int32: a 256-column weight tile and a 256-row
    # activation tile (the launcher bounds M x N for the output).
    gl.static_assert(BLOCK_N * K < 2**31)
    B_CACHE: gl.constexpr = ".cg" if WEIGHT_NT else ""
    TILES_N: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N

    pid = gl.program_id(axis=0)
    # Spread consecutive tiles over the 8 XCDs' L2s: program p runs on XCD
    # p % 8, so give XCD x the tiles x * GRID / 8 onwards.
    per_xcd = (GRID + 7) // 8
    tall = GRID % 8
    tall = 8 if tall == 0 else tall
    xcd = pid % 8
    local = pid // 8
    if xcd < tall:
        tile = xcd * per_xcd + local
    else:
        tile = tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local
    row_base = (tile // TILES_N) * BLOCK_M
    col_base = (tile % TILES_N) * BLOCK_N

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = _quadrant_shared_layout(BLOCK_M // 2, False, _NUM_WARPS)
    shared_b: gl.constexpr = _quadrant_shared_layout(BLOCK_N // 2, True, _NUM_WARPS)
    load_a: gl.constexpr = _direct_load_layout(shared_a, _NUM_WARPS)
    load_b: gl.constexpr = _direct_load_layout(shared_b, _NUM_WARPS)

    elem: gl.constexpr = a_ptr.dtype.element_ty
    a_top_s = gl.allocate_shared_memory(elem, [2, BLOCK_M // 2, BLOCK_K], shared_a)
    a_bot_s = gl.allocate_shared_memory(elem, [2, BLOCK_M // 2, BLOCK_K], shared_a)
    b_left_s = gl.allocate_shared_memory(elem, [2, BLOCK_K, BLOCK_N // 2], shared_b)
    b_right_s = gl.allocate_shared_memory(elem, [2, BLOCK_K, BLOCK_N // 2], shared_b)

    offs_am = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    # Rows past M and columns past N read zeros: masked copies fetch nothing,
    # and MFMAs over zeros draw less power than over clamped real rows.
    a_top_mask = (offs_am < M - row_base)[:, None] & (offs_ak < BLOCK_K)[None, :]
    a_bot_mask = (offs_am < M - row_base - BLOCK_M // 2)[:, None] & (offs_ak < BLOCK_K)[
        None, :
    ]
    b_left_mask = (offs_bk < BLOCK_K)[:, None] & (offs_bn < N - col_base)[None, :]
    b_right_mask = (offs_bk < BLOCK_K)[:, None] & (
        offs_bn < N - col_base - BLOCK_N // 2
    )[None, :]
    a_top_offs = offs_am[:, None] * K + offs_ak[None, :]
    a_bot_offs = a_top_offs + (BLOCK_M // 2) * K
    b_left_offs = offs_bk[:, None] + offs_bn[None, :] * K
    b_right_offs = b_left_offs + (BLOCK_N // 2) * K
    a_top_offs_odd = a_top_offs + BLOCK_K
    a_bot_offs_odd = a_bot_offs + BLOCK_K
    b_left_offs_odd = b_left_offs + BLOCK_K
    b_right_offs_odd = b_right_offs + BLOCK_K
    # 64-bit tile bases; the per-step K advance below stays 32-bit.
    a_base = a_ptr + row_base.to(gl.int64) * K
    b_base = b_ptr + col_base.to(gl.int64) * K

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfma)

    # Prologue: K steps 0 and 1 into buffers 0 and 1, one commit group per
    # operand half.
    async_copy.buffer_load_to_shared(
        b_left_s.index(0), b_base, b_left_offs, b_left_mask, cache_modifier=B_CACHE
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(a_top_s.index(0), a_base, a_top_offs, a_top_mask)
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(a_bot_s.index(0), a_base, a_bot_offs, a_bot_mask)
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        b_right_s.index(0), b_base, b_right_offs, b_right_mask, cache_modifier=B_CACHE
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        b_left_s.index(1), b_base, b_left_offs_odd, b_left_mask, cache_modifier=B_CACHE
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        a_top_s.index(1), a_base, a_top_offs_odd, a_top_mask
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        a_bot_s.index(1), a_base, a_bot_offs_odd, a_bot_mask
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        b_right_s.index(1),
        b_base,
        b_right_offs_odd,
        b_right_mask,
        cache_modifier=B_CACHE,
    )
    async_copy.commit_group()
    k_next = 2 * BLOCK_K

    async_copy.wait_group(6)
    b_left = b_left_s.index(0).load(dot_b)
    a_top = a_top_s.index(0).load(dot_a)

    # Two K steps an iteration (buffers 0 and 1), each four quadrant regions:
    # the MFMAs of one quadrant, then the LDS read of the next region's
    # operand and the refill of the buffer half just read, two K steps
    # ahead. wait_group(5) leaves the five newest copy groups in flight.
    for _ in tl.range(0, K // BLOCK_K - 2, 2):
        a_k = a_base + k_next
        b_k = b_base + k_next
        acc_tl = cdna4.mfma(a_top, b_left, acc_tl, cd_regclass="a")
        async_copy.wait_group(5)
        a_bot = a_bot_s.index(0).load(dot_a)
        async_copy.buffer_load_to_shared(
            b_left_s.index(0), b_k, b_left_offs, b_left_mask, cache_modifier=B_CACHE
        )
        async_copy.commit_group()

        acc_bl = cdna4.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
        async_copy.wait_group(5)
        b_right = b_right_s.index(0).load(dot_b)
        async_copy.buffer_load_to_shared(a_top_s.index(0), a_k, a_top_offs, a_top_mask)
        async_copy.commit_group()

        acc_tr = cdna4.mfma(a_top, b_right, acc_tr, cd_regclass="a")
        async_copy.wait_group(5)
        b_left = b_left_s.index(1).load(dot_b)
        async_copy.buffer_load_to_shared(a_bot_s.index(0), a_k, a_bot_offs, a_bot_mask)
        async_copy.commit_group()

        acc_br = cdna4.mfma(a_bot, b_right, acc_br, cd_regclass="a")
        async_copy.wait_group(5)
        a_top = a_top_s.index(1).load(dot_a)
        async_copy.buffer_load_to_shared(
            b_right_s.index(0), b_k, b_right_offs, b_right_mask, cache_modifier=B_CACHE
        )
        async_copy.commit_group()

        acc_tl = cdna4.mfma(a_top, b_left, acc_tl, cd_regclass="a")
        async_copy.wait_group(5)
        a_bot = a_bot_s.index(1).load(dot_a)
        async_copy.buffer_load_to_shared(
            b_left_s.index(1),
            b_k,
            b_left_offs_odd,
            b_left_mask,
            cache_modifier=B_CACHE,
        )
        async_copy.commit_group()

        acc_bl = cdna4.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
        async_copy.wait_group(5)
        b_right = b_right_s.index(1).load(dot_b)
        async_copy.buffer_load_to_shared(
            a_top_s.index(1), a_k, a_top_offs_odd, a_top_mask
        )
        async_copy.commit_group()

        acc_tr = cdna4.mfma(a_top, b_right, acc_tr, cd_regclass="a")
        async_copy.wait_group(5)
        b_left = b_left_s.index(0).load(dot_b)
        async_copy.buffer_load_to_shared(
            a_bot_s.index(1), a_k, a_bot_offs_odd, a_bot_mask
        )
        async_copy.commit_group()

        acc_br = cdna4.mfma(a_bot, b_right, acc_br, cd_regclass="a")
        async_copy.wait_group(5)
        a_top = a_top_s.index(0).load(dot_a)
        async_copy.buffer_load_to_shared(
            b_right_s.index(1),
            b_k,
            b_right_offs_odd,
            b_right_mask,
            cache_modifier=B_CACHE,
        )
        async_copy.commit_group()
        k_next += 2 * BLOCK_K

    # Last two K steps: no refills, the waits count down to zero.
    acc_tl = cdna4.mfma(a_top, b_left, acc_tl, cd_regclass="a")
    async_copy.wait_group(5)
    a_bot = a_bot_s.index(0).load(dot_a)
    acc_bl = cdna4.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
    async_copy.wait_group(4)
    b_right = b_right_s.index(0).load(dot_b)
    acc_tr = cdna4.mfma(a_top, b_right, acc_tr, cd_regclass="a")
    async_copy.wait_group(3)
    b_left = b_left_s.index(1).load(dot_b)
    acc_br = cdna4.mfma(a_bot, b_right, acc_br, cd_regclass="a")
    async_copy.wait_group(2)
    a_top = a_top_s.index(1).load(dot_a)
    acc_tl = cdna4.mfma(a_top, b_left, acc_tl, cd_regclass="a")
    async_copy.wait_group(1)
    a_bot = a_bot_s.index(1).load(dot_a)
    acc_bl = cdna4.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
    async_copy.wait_group(0)
    b_right = b_right_s.index(1).load(dot_b)
    acc_tr = cdna4.mfma(a_top, b_right, acc_tr, cd_regclass="a")
    acc_br = cdna4.mfma(a_bot, b_right, acc_br, cd_regclass="a")

    # Rows of 8 contiguous outputs, 16 bytes a lane.
    store_lanes_n: gl.constexpr = BLOCK_N // 16
    store: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // store_lanes_n, store_lanes_n], [_NUM_WARPS, 1], [1, 0]
    )
    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, store))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, store))
    c_offs = offs_cm[:, None] * N + offs_cn[None, :]
    c_base = c_ptr + row_base.to(gl.int64) * N + col_base
    top = (offs_cm < M - row_base)[:, None]
    bot = (offs_cm < M - row_base - BLOCK_M // 2)[:, None]
    left = (offs_cn < N - col_base)[None, :]
    right = (offs_cn < N - col_base - BLOCK_N // 2)[None, :]
    out_ty: gl.constexpr = c_ptr.dtype.element_ty
    cdna4.buffer_store(
        stored_value=gl.convert_layout(acc_tl.to(out_ty), store),
        ptr=c_base,
        offsets=c_offs,
        mask=top & left,
    )
    cdna4.buffer_store(
        stored_value=gl.convert_layout(acc_tr.to(out_ty), store),
        ptr=c_base + BLOCK_N // 2,
        offsets=c_offs,
        mask=top & right,
    )
    cdna4.buffer_store(
        stored_value=gl.convert_layout(acc_bl.to(out_ty), store),
        ptr=c_base + (BLOCK_M // 2) * N,
        offsets=c_offs,
        mask=bot & left,
    )
    cdna4.buffer_store(
        stored_value=gl.convert_layout(acc_br.to(out_ty), store),
        ptr=c_base + (BLOCK_M // 2) * N + BLOCK_N // 2,
        offsets=c_offs,
        mask=bot & right,
    )


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _wide_config(M: int) -> _QuadConfig:
    block_m = _TILE_SIDES[0] if M <= _TILE_SIDES[0] else _TILE_SIDES[1]
    return _QuadConfig(block_m, 256, True)


def _round_config(M: int, N: int, cus: int) -> _QuadConfig | None:
    """The half tile that fills one round best, or None if none qualifies."""
    best = None
    for block_m, block_n in ((128, 256), (256, 128)):
        row_tiles = triton.cdiv(M, block_m)
        tiles = row_tiles * triton.cdiv(N, block_n)
        share_num, share_den = _ROUND_MIN_CU_SHARE
        fill_num, fill_den = _ROUND_MIN_ROW_FILL
        if not (share_den * tiles >= share_num * cus and tiles <= cus):
            continue
        if fill_den * M <= fill_num * row_tiles * block_m:
            continue
        # More busy CUs first; on a tie the wider tile (fewer activation
        # re-reads).
        if best is None or tiles > best[0]:
            best = (tiles, _QuadConfig(block_m, block_n, False))
    return None if best is None else best[1]


def _config(M: int, N: int, K: int, cus: int) -> _QuadConfig | None:
    """The tile serving this problem, or None where the kernel is not preferred."""
    if (N, K) in _WIDE_SHAPES and M <= _TILE_SIDES[-1]:
        config = _wide_config(M)
        return config if 16 * M > 9 * config.block_m else None
    if (N, K) in _ROUND_SHAPES:
        return _round_config(M, N, cus)
    return None


def supports_gluon_mm_a16w16_quad_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the quadrant GEMM can run this problem.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True for N a multiple of 8 (16-byte output rows) and K a multiple of
        128 of at least 256, with the tile-local byte offsets inside int32.
    """
    return (
        M >= 1
        and N >= 8
        and N % 8 == 0
        and K % (2 * _BLOCK_K.value) == 0
        and K >= 4 * _BLOCK_K.value
        # Tile-local offsets are int32: a 256-column weight tile (bytes) and
        # a half row tile of the output (elements).
        and 256 * K * 2 < 2**31
        and 128 * N < 2**31
    )


def prefers_gluon_mm_a16w16_quad_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the quadrant GEMM is the measured best for this problem.

    The rule (``_config``): a measured wide weight (``_WIDE_SHAPES``) in one
    row tile more than 9/16 full, or a measured projection
    (``_ROUND_SHAPES``) whose 128 x 256 or 256 x 128 tiles keep at least 3/4
    of the CUs busy in one round, every row tile more than 2/3 full.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when the rule picks a tile and the kernel supports the problem.
    """
    if not supports_gluon_mm_a16w16_quad_gfx950(M, N, K):
        return False
    cus = _num_cus(torch.cuda.current_device())
    return _config(M, N, K, cus) is not None


def measured_rows_gluon_mm_a16w16_quad_gfx950(
    N: int, K: int, device_index: int
) -> tuple[int, ...]:
    """One row count of each binary the preferred rows of a weight use.

    Args:
        N: Weight rows.
        K: Inner dimension.
        device_index: GPU whose CU count shapes the tiles.

    Returns:
        Row counts whose binaries cover every preferred row count; empty
        when the weight has none.
    """
    cus = _num_cus(device_index)
    rows = {}
    # The one-round rule stops at CUs x 128 rows (one row of tiles each).
    for m in range(1, cus * _TILE_SIDES[0] + 1):
        config = _config(m, N, K, cus)
        if config is not None:
            rows.setdefault(config, m)
    return tuple(sorted(rows.values()))


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    if A.ndim != 2 or B.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"quadrant GEMM expects 2-D operands, got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"quadrant GEMM expects [M, K] x [N, K] -> [M, N], got "
            f"{tuple(A.shape)} {tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"quadrant GEMM expects BF16 tensors, got {A.dtype} {B.dtype} {out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError("quadrant GEMM expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError("quadrant GEMM expects contiguous tensors")
    for name, tensor in (("activation", A), ("weight", B), ("output", out)):
        if tensor.data_ptr() % _ALIGN:
            raise ValueError(f"quadrant GEMM needs a {_ALIGN}-byte aligned {name}")
    if not supports_gluon_mm_a16w16_quad_gfx950(M, N, K):
        raise ValueError(f"quadrant GEMM does not take M={M}, N={N}, K={K}")


def _launch_config(M: int, N: int, K: int, device_index: int) -> _QuadConfig:
    """The rule's tile, or for a problem outside it (direct calls) the
    wide-weight tile up to 256 rows and the 128 x 256 tile above."""
    config = _config(M, N, K, _num_cus(device_index))
    if config is not None:
        return config
    if M <= _TILE_SIDES[-1]:
        return _wide_config(M)._replace(weight_nt=False)
    return _QuadConfig(128, 256, False)


def _options(config: _QuadConfig, N: int, K: int) -> dict:
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        WEIGHT_NT=config.weight_nt,
        num_warps=_NUM_WARPS.value,
        schedule_hint="mfma-schedule",
    )


def _grid(M: int, N: int, config: _QuadConfig) -> int:
    return triton.cdiv(M, config.block_m) * triton.cdiv(N, config.block_n)


def compile_gluon_mm_a16w16_quad_gfx950(B: torch.Tensor, M: int) -> None:
    """Compile, without launching, the binary that serves ``M`` rows.

    One binary serves each tile config of a weight shape: M and the grid are
    runtime arguments.

    Args:
        B: Contiguous ``[N, K]`` BF16 weight on a GPU.
        M: A row count the binary serves.
    """
    N, K = B.shape
    A = torch.empty((M, K), dtype=B.dtype, device=B.device)
    out = torch.empty((M, N), dtype=B.dtype, device=B.device)
    _check_operands(A, B, out)
    config = _launch_config(M, N, K, B.device.index)
    compile_ahead(
        gluon_mm_a16w16_quad_gfx950,
        A,
        B,
        out,
        M,
        GRID=_grid(M, N, config),
        **_options(config, N, K),
    )


def launch_gluon_mm_a16w16_quad_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` with 4-wave AGPR quadrant tiles.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device, 16-byte
            aligned; ``supports_gluon_mm_a16w16_quad_gfx950(M, N, K)`` must
            hold.
        out: Contiguous ``[M, N]`` BF16 destination, 16-byte aligned, or None
            to allocate one.

    Returns:
        ``[M, N]`` BF16 product. A row's bits depend only on that row and the
        weight.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"quadrant GEMM expects 2-D operands, got {A.shape} {B.shape}")
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    config = _launch_config(M, N, K, A.device.index)
    grid = _grid(M, N, config)
    gluon_mm_a16w16_quad_gfx950[(grid,)](
        A, B, out, M, GRID=grid, **_options(config, N, K)
    )
    return out
