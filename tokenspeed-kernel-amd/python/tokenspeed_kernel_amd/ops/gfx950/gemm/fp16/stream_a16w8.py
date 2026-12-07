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

"""Weight-streaming GEMM with weight-only FP8 weights on gfx950.

``C[M, N] = (A[M, K] @ W[N, K].T) * s[N]`` with 16-bit activations, an E4M3
weight and one FP32 scale per weight row: a wide weight (an LM head) read
once by up to 64 rows. One persistent program per CU owns a contiguous range
of 16-column weight slabs:

* the activation is loaded once into registers in the MFMA operand layout;
  the four waves split every 512-wide K iteration into 128-wide slices, each
  wave keeping its slice of every row and running its own MFMA chain;
* the weight slabs go global -> LDS through non-temporal buffer copies in a
  two-slab ring, are read back in the operand layout and upcast exactly to
  the activation dtype;
* the waves' K partials meet through LDS once per slab in ``gl.sum``'s order,
  the row scale multiplies the FP32 sum and the BF16 result waits in LDS; the
  program writes its outputs in as few flushes as LDS allows (one up to 32
  rows at K = 2048).

Every output's sum runs in the order of ``gluon_gemv_a16w8_gfx950`` with a
128-wide K step and four waves, whatever the row count.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16._launch import num_cus

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy
buffer = cdna4.buffer

__all__ = [
    "compile_gluon_mm_a16w8_stream_gfx950",
    "gluon_mm_a16w8_stream_gfx950",
    "launch_gluon_mm_a16w8_stream_gfx950",
    "measured_rows_gluon_mm_a16w8_stream_gfx950",
    "prefers_gluon_mm_a16w8_stream_gfx950",
    "supports_gluon_mm_a16w8_stream_gfx950",
]

# Waves a program runs, one 128-wide K slice of every K iteration each: the
# K split (and so the summation order) of the FP8-weight GEMV's 128-wide K
# step at four waves.
_WAVES = 4
_BLOCK_K = gl.constexpr(128)
# Weight columns of one slab: one MFMA N tile.
_BLOCK_N = gl.constexpr(16)
# Slabs in the LDS ring: one copied while one is read. Deeper rings measured
# no faster (136.7 / 139.5 / 140.8 us at 2 / 3 / 4 slabs, 64 rows).
_STAGES = gl.constexpr(2)
_WAVE = gl.constexpr(64)
# The activation slice a wave keeps, BLOCK_M x K / 4 16-bit values, stays
# within 1 KB a lane (256 VGPRs): 64 rows at K = 2048.
_MAX_A_BYTES_PER_LANE = 1024
# LDS per workgroup on gfx950 and what the ring, the scale ring, the
# cross-wave sums and the compiler's scratch take besides the output staging.
_LDS_BYTES = 160 * 1024
_LDS_SCRATCH_BYTES = 4 * 1024
# Smallest row tile whose activation is loaded in row-contiguous lanes (see
# ``_a_row_loads``).
_A_ROW_LOADS_MIN_TILE = 32
# Base-address alignment the copies and stores assume (the launcher checks).
_ALIGN = gl.constexpr(16)


def _stream_a16w8_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    row_tiles = triton.cdiv(m, args["BLOCK_M"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # The E4M3 weight and its scales once a row tile, the activation once
        # a program, the 16-bit output once.
        "bytes": row_tiles * n * (k + 4) + 2 * (args["NUM_PROGRAMS"] * m * k + m * n),
    }


@gluon.constexpr_function
def _weight_bases(waves: int, block_k: int, block_n: int):
    """Offset bases of a ``[waves, BLOCK_K, BLOCK_N]`` E4M3 tile in LDS.

    Each wave's slice is ``BLOCK_N`` rows of ``BLOCK_K`` contiguous bytes; the
    16-byte units of row ``n`` are XOR-swizzled by ``n // 2``, so the operand
    reads (8 bytes of 16 rows at one K offset a quarter wave) hit distinct
    banks while every copy still writes 16 contiguous bytes a lane.
    """
    bases = [[0, 1 << i, 0] for i in range(4)]
    units = (block_k // 16).bit_length() - 1
    bases += [[0, 16 << i, 0] for i in range(units)]
    for i in range(block_n.bit_length() - 1):
        if 1 <= i <= units:
            bases.append([0, 16 << (i - 1), 1 << i])
        else:
            bases.append([0, 0, 1 << i])
    bases += [[1 << i, 0, 0] for i in range(waves.bit_length() - 1)]
    return bases


@gluon.constexpr_function
def _weight_shared_layout(waves: int, block_k: int, block_n: int):
    return gl.SharedLinearLayout(offset_bases=_weight_bases(waves, block_k, block_n))


@gluon.constexpr_function
def _weight_copy_layout(waves: int, block_k: int, block_n: int):
    """Register layout of the copies: lane ``l`` of a wave writes bytes
    ``[16 l, 16 l + 16)`` of the wave's next 1 KB of LDS."""
    bases = _weight_bases(waves, block_k, block_n)
    per_wave = len(bases) - (waves.bit_length() - 1)
    return gl.DistributedLinearLayout(
        reg_bases=bases[0:4] + bases[10:per_wave],
        lane_bases=bases[4:10],
        warp_bases=bases[per_wave:],
        block_bases=[],
        shape=[waves, block_k, block_n],
    )


@gluon.jit
def _copy_slab(smem_w, smem_s, w_desc, s_desc, w_offs, s_offs, s_mask, buf, slab, K):
    """Request slab ``slab`` (relative to the program's first) and its scales
    into ring buffer ``buf`` as one commit group."""
    K_ITER: gl.constexpr = gl.num_warps() * _BLOCK_K
    for it in gl.static_range(K // K_ITER):
        buffer.load_to_shared(
            smem_w.index(buf * (K // K_ITER) + it),
            w_desc,
            w_offs,
            soffset=slab * (_BLOCK_N * K) + it * K_ITER,
            cache_policy=cdna4.CachePolicy(nontemporal=True),
        )
    buffer.load_to_shared(
        smem_s.index(buf), s_desc, s_offs, mask=s_mask, soffset=slab * _BLOCK_N
    )
    async_copy.commit_group()


@gluon.jit(
    launch_metadata=_stream_a16w8_launch_metadata,
    do_not_specialize=("M", "a_ptr", "w_ptr", "s_ptr", "c_ptr"),
)
def gluon_mm_a16w8_stream_gfx950(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    NUM_PROGRAMS: gl.constexpr,
    STAGED_SLABS: gl.constexpr,
    A_ROW_LOADS: gl.constexpr,
):
    """Program ``p`` computes slabs ``[q * S // P, (q + 1) * S // P)`` of row
    tile ``p // P``, ``q = p % P``.

    ``S = cdiv(N, 16)`` slabs of 16 output columns, ``P = NUM_PROGRAMS``.
    Wave ``w`` covers ``K[i * 512 + w * 128 :][:128]`` of every K iteration
    ``i``. ``STAGED_SLABS`` slabs of output wait in LDS between flushes.
    ``A_ROW_LOADS`` loads the activation in row-contiguous lanes and moves
    it to the operand registers through LDS (``_a_row_loads``).

    Args:
        a_ptr: Contiguous ``[M, K]`` BF16 or FP16 activation, 16-byte
            aligned.
        w_ptr: Contiguous ``[N, K]`` E4M3 weight, 16-byte aligned.
        s_ptr: ``N`` FP32 per-output-channel weight scales.
        c_ptr: Contiguous ``[M, N]`` output in the activation's dtype,
            16-byte aligned; rows past ``M`` are not stored.
        M: Activation rows (runtime, not specialized).
        N: Weight rows (output columns), a multiple of 8 and more than 16.
        K: Inner dimension, a multiple of 512 (one K iteration of four
            128-wide wave slices).
        BLOCK_M: Rows of one row tile (16 or more, a power of 2); the grid
            has ``cdiv(M, BLOCK_M) * NUM_PROGRAMS`` programs.
        NUM_PROGRAMS: Programs that split each row tile's slabs.
        STAGED_SLABS: Output slabs staged in LDS before each flush.
    """
    KS: gl.constexpr = gl.num_warps()
    gl.static_assert(KS == 4, "four waves: the FP8-weight GEMV's K split")
    K_ITER: gl.constexpr = KS * _BLOCK_K
    gl.static_assert(K % K_ITER == 0, "K must be a whole number of K iterations")
    ITERS: gl.constexpr = K // K_ITER
    SLABS: gl.constexpr = (N + _BLOCK_N - 1) // _BLOCK_N
    p = gl.program_id(0)
    q = p % NUM_PROGRAMS
    row0 = (p // NUM_PROGRAMS) * BLOCK_M
    slab0 = q * SLABS // NUM_PROGRAMS
    slab1 = (q + 1) * SLABS // NUM_PROGRAMS
    nslabs = slab1 - slab0
    rows = M - row0

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[KS, 1, 1]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    w_shared: gl.constexpr = _weight_shared_layout(KS, _BLOCK_K, _BLOCK_N)
    w_copy: gl.constexpr = _weight_copy_layout(KS, _BLOCK_K, _BLOCK_N)
    smem_w = gl.allocate_shared_memory(
        w_ptr.dtype.element_ty, [_STAGES * ITERS, KS, _BLOCK_K, _BLOCK_N], w_shared
    )
    # The scales of a slab ride in its commit group: one masked copy of a
    # wave-wide vector, the first BLOCK_N lanes real.
    S_COPY: gl.constexpr = KS * 64
    s_copy: gl.constexpr = gl.BlockedLayout([1], [64], [KS], [0])
    smem_s = gl.allocate_shared_memory(
        gl.float32, [_STAGES, S_COPY], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    # Descriptors over the program's slabs; the bases advance once per
    # program in int64, offsets inside stay int32 bytes (the launcher checks
    # a program's slabs span less than 2 GB). Columns past N read zero.
    w_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(w_ptr + slab0.to(gl.int64) * (_BLOCK_N * K), _ALIGN),
        gl.minimum(N - slab0 * _BLOCK_N, nslabs * _BLOCK_N) * K,
    )
    s_desc = buffer.make_buffer_descriptor(
        s_ptr + slab0 * _BLOCK_N, (N - slab0 * _BLOCK_N) * 4
    )
    ws = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, w_copy)))
    wk = gl.arange(0, _BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(2, w_copy)))
    wn = gl.arange(0, _BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, w_copy)))
    w_offs = ws[:, None, None] * _BLOCK_K + wk[None, :, None] + wn[None, None, :] * K
    s_offs = gl.arange(0, S_COPY, s_copy)
    s_mask = s_offs < _BLOCK_N
    _copy_slab(smem_w, smem_s, w_desc, s_desc, w_offs, s_offs, s_mask, 0, 0, K)

    # The activation, once; rows past M clamp onto the last row (their
    # outputs are not stored). In the operand layout the four lanes that
    # share a 64-byte line of a row are 16 lanes apart, which measured as
    # slow as a request per lane (see the README); row-contiguous
    # lanes (16 lanes a row's 256 bytes) fetch each line once and reach the
    # operand registers through LDS.
    a_base = gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _ALIGN)
    LANES_K: gl.constexpr = _BLOCK_K // 8
    a_rows: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, _WAVE // LANES_K, LANES_K], [KS, 1, 1], [2, 1, 0]
    )
    a_load: gl.constexpr = a_rows if A_ROW_LOADS else dot_a
    a_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, a_load)))
    a_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, a_load)))
    a_k = gl.arange(0, _BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, a_load)))
    a_offs = gl.minimum(a_m, rows - 1)[None, :, None] * K + (
        a_s[:, None, None] * _BLOCK_K + a_k[None, None, :]
    )
    a_regs = ()
    for it in gl.static_range(ITERS):
        a_it = cdna4.buffer_load(ptr=a_base, offsets=a_offs + it * K_ITER)
        a_regs = a_regs + (gl.convert_layout(a_it, dot_a),)

    # Cross-wave sums: each wave's FP32 partials, read back with the four
    # partials of an output in one lane.
    VEC: gl.constexpr = min(8, BLOCK_M * _BLOCK_N // (_WAVE * KS))
    LANES_N: gl.constexpr = _BLOCK_N // VEC
    sum_layout: gl.constexpr = gl.BlockedLayout(
        [KS, 1, VEC], [1, _WAVE // LANES_N, LANES_N], [1, KS, 1], [0, 2, 1]
    )
    out_layout: gl.constexpr = gl.SliceLayout(0, sum_layout)
    smem_sum = gl.allocate_shared_memory(
        gl.float32, [KS, BLOCK_M, _BLOCK_N], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    staged = gl.allocate_shared_memory(
        c_ptr.dtype.element_ty,
        [STAGED_SLABS, BLOCK_M, _BLOCK_N],
        gl.SwizzledSharedLayout(1, 1, 1, [1, 0]),
    )
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    o_n = gl.arange(0, _BLOCK_N, gl.SliceLayout(0, out_layout))
    o_offs = o_m[:, None] * N + o_n[None, :]
    # Output rows start 16-byte aligned (N % 8 == 0, checked by the launcher).
    c_base = c_ptr + row0.to(gl.int64) * N

    for i in range(nslabs):
        # Slab i has landed for every wave (the compiler's barrier follows the
        # wait); slab i + 1 refills the buffer slab i - 1 left. The last
        # iteration repeats the last slab into a buffer nothing reads again.
        async_copy.wait_group(0)
        _copy_slab(
            smem_w,
            smem_s,
            w_desc,
            s_desc,
            w_offs,
            s_offs,
            s_mask,
            (i + 1) % _STAGES,
            gl.minimum(i + 1, nslabs - 1),
            K,
        )
        buf = i % _STAGES
        acc = gl.zeros((KS, BLOCK_M, _BLOCK_N), gl.float32, mfma)
        for it in gl.static_range(ITERS):
            b = smem_w.index(buf * ITERS + it).load(dot_b).to(a_ptr.dtype.element_ty)
            acc = cdna4.mfma(a_regs[it], b, acc)
        smem_sum.store(acc)
        # gl.sum over the four waves adds (w0 + w2) + (w1 + w3); the GEMV
        # reduces its waves that way, so the bits match it.
        parts = gl.reshape(
            gl.permute(smem_sum.load(sum_layout), [1, 2, 0]), [BLOCK_M, _BLOCK_N, 2, 2]
        )
        parts_02, parts_13 = gl.split(parts)
        p0, p2 = gl.split(parts_02)
        p1, p3 = gl.split(parts_13)
        total = gl.convert_layout((p0 + p2) + (p1 + p3), out_layout)
        scale = smem_s.index(buf).slice(0, _BLOCK_N).load(gl.SliceLayout(0, out_layout))
        # Outputs wait in LDS: stores between the weight copies cost about
        # 30 us over the 64-row LM head, a flush in mid-stream about 5 us.
        idx = i % STAGED_SLABS
        staged.index(idx).store((total * scale[None, :]).to(c_ptr.dtype.element_ty))
        if (idx == STAGED_SLABS - 1) | (i == nslabs - 1):
            first = slab0 + i - idx
            for j in gl.static_range(STAGED_SLABS):
                col = (first + j) * _BLOCK_N + o_n
                cdna4.buffer_store(
                    ptr=gl.multiple_of(c_base + (first + j) * _BLOCK_N, _ALIGN),
                    offsets=o_offs,
                    stored_value=staged.index(j).load(out_layout),
                    mask=(o_m < rows)[:, None] & ((col < N) & (j <= idx))[None, :],
                )
    async_copy.wait_group(0)


class _StreamA16W8Config(NamedTuple):
    block_m: int
    num_programs: int
    staged_slabs: int
    a_row_loads: bool


def _max_row_tile(K: int) -> int:
    # Largest power-of-2 row tile whose activation slice fits a lane's budget.
    rows = _MAX_A_BYTES_PER_LANE * _WAVE.value * _WAVES // (2 * K)
    return 1 << (rows.bit_length() - 1) if rows else 0


def _a_row_loads(block_m: int) -> bool:
    """Whether the activation is loaded in row-contiguous lanes.

    In the operand layout the four lanes that share a 64-byte line are 16
    lanes apart, which loads slower than neighbouring lanes (README);
    row-contiguous lanes avoid that and pay an LDS
    pass to reach the operand registers. On the draft LM head (cold-cache
    graph replay) that is 1-3% of the launch at 32 and 64 rows and a 1-2%
    loss with a 16-row tile, whose activation is too small to repay the pass.
    """
    return block_m >= _A_ROW_LOADS_MIN_TILE


def _config(M: int, N: int, K: int, cus: int) -> _StreamA16W8Config:
    block_m = min(max(16, triton.next_power_of_2(M)), _max_row_tile(K))
    slabs = triton.cdiv(N, _BLOCK_N.value)
    programs = min(cus, slabs)
    per_program = triton.cdiv(slabs, programs)
    # Output staging takes the LDS the rings and the cross-wave sums leave;
    # the flushes split a program's slabs evenly.
    used = (
        _STAGES.value * _BLOCK_N.value * K
        + _STAGES.value * _WAVES * _WAVE.value * 4
        + _WAVES * block_m * _BLOCK_N.value * 4
        + _LDS_SCRATCH_BYTES
    )
    capacity = (_LDS_BYTES - used) // (block_m * _BLOCK_N.value * 2)
    flushes = triton.cdiv(per_program, capacity)
    return _StreamA16W8Config(
        block_m,
        programs,
        triton.cdiv(per_program, flushes),
        _a_row_loads(block_m),
    )


def supports_gluon_mm_a16w8_stream_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the FP8-weight streaming GEMM takes this problem.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when N is a multiple of 8 and more than 16 (a single-slab
        weight folds the copy offsets into a form the direct-to-LDS lowering
        rejects; such a weight is no streaming case), K a multiple of 512,
        and a 16-row tile's activation slice fits the register budget (at
        most 1 KB a lane) with room for the two-slab ring and one staged
        slab in LDS. Rows beyond the largest fitting tile take further row
        tiles, each streaming the weight again.
    """
    if not (M >= 1 and N > _BLOCK_N.value and N % 8 == 0 and K % 512 == 0):
        return False
    if _max_row_tile(K) < 16:
        return False
    block_m = min(max(16, triton.next_power_of_2(M)), _max_row_tile(K))
    used = (
        _STAGES.value * _BLOCK_N.value * K
        + _STAGES.value * _WAVES * _WAVE.value * 4
        + _WAVES * block_m * _BLOCK_N.value * 4
        + _LDS_SCRATCH_BYTES
    )
    return _LDS_BYTES - used >= block_m * _BLOCK_N.value * 2


# By (N, K): row ranges where this GEMM beat the FP8-weight GEMV (one launch
# per 32 rows) in cold-cache graph replay on MI350X at every row count timed
# inside the range.
_STREAM_A16W8_ROWS: dict[tuple[int, int], tuple[int, int]] = {
    # Qwen4-35B-A3B draft LM head (248320-entry vocabulary).
    (248320, 2048): (17, 64),
}


def prefers_gluon_mm_a16w8_stream_gfx950(M: int, N: int, K: int) -> bool:
    """Whether automatic selection should take this GEMM.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when ``(N, K)`` has a measured row range holding ``M``.
    """
    rows = _STREAM_A16W8_ROWS.get((N, K))
    return rows is not None and rows[0] <= M <= rows[1]


def measured_rows_gluon_mm_a16w8_stream_gfx950(
    N: int, K: int, device_index: int
) -> tuple[int, ...]:
    """One row count of each binary inside the measured range of a weight.

    Args:
        N: Weight rows.
        K: Inner dimension.
        device_index: GPU whose CU count shapes the launch.

    Returns:
        Row counts whose binaries cover every measured row count; empty when
        the weight has no measured rows.
    """
    rows = _STREAM_A16W8_ROWS.get((N, K))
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
        NUM_PROGRAMS=config.num_programs,
        STAGED_SLABS=config.staged_slabs,
        A_ROW_LOADS=config.a_row_loads,
        num_warps=_WAVES,
    )


def _check_operands(
    A: torch.Tensor, W: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    if A.ndim != 2 or W.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"FP8-weight stream GEMM expects 2-D operands, got {tuple(A.shape)} "
            f"{tuple(W.shape)} -> {tuple(out.shape)}"
        )
    M, K = A.shape
    N = W.shape[0]
    if W.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"FP8-weight stream GEMM expects [M, K] x [N, K] -> [M, N], got "
            f"{tuple(A.shape)} {tuple(W.shape)} -> {tuple(out.shape)}"
        )
    if A.dtype not in (torch.bfloat16, torch.float16) or out.dtype != A.dtype:
        raise TypeError(
            f"FP8-weight stream GEMM expects 16-bit activations and output of "
            f"one dtype, got {A.dtype} -> {out.dtype}"
        )
    if W.dtype != torch.float8_e4m3fn:
        raise TypeError(f"FP8-weight stream GEMM expects an E4M3 weight, got {W.dtype}")
    if scale.dtype != torch.float32 or scale.numel() != N:
        raise ValueError(f"weight_scale must hold {N} FP32 values")
    tensors = (("activation", A), ("weight", W), ("scale", scale), ("output", out))
    for name, tensor in tensors:
        if not tensor.is_cuda or tensor.device != A.device:
            raise ValueError("FP8-weight stream GEMM expects all tensors on one GPU")
        if not tensor.is_contiguous():
            raise ValueError(f"FP8-weight stream GEMM expects a contiguous {name}")
        if tensor.data_ptr() % _ALIGN.value:
            raise ValueError(
                f"FP8-weight stream GEMM needs a {_ALIGN.value}-byte aligned {name}"
            )
    if not supports_gluon_mm_a16w8_stream_gfx950(M, N, K):
        raise ValueError(f"FP8-weight stream GEMM does not take M={M}, N={N}, K={K}")
    config = _config(M, N, K, num_cus(A.device.index))
    # In-program offsets are int32 bytes: a program's weight slabs (1-byte
    # elements) from its descriptor base, a row tile's 16-bit outputs from its
    # row base. The activation tile stays within a lane's register budget.
    per_program = triton.cdiv(triton.cdiv(N, _BLOCK_N.value), config.num_programs)
    if (
        per_program * _BLOCK_N.value * K >= 2**31
        or config.block_m * N * out.element_size() >= 2**31
    ):
        raise ValueError(
            f"FP8-weight stream GEMM offsets overflow int32 at N={N}, K={K}"
        )


def compile_gluon_mm_a16w8_stream_gfx950(
    W: torch.Tensor, M: int, dtype: torch.dtype
) -> None:
    """Compile, without launching, the binary that serves ``M`` rows.

    One binary serves each row tile (16, 32 or 64 rows) of a weight shape:
    M is a runtime argument.

    Args:
        W: Contiguous ``[N, K]`` E4M3 weight on a GPU.
        M: A row count of the tile to compile.
        dtype: Activation dtype (BF16 or FP16).
    """
    N, K = W.shape
    A = torch.empty((M, K), dtype=dtype, device=W.device)
    scale = torch.empty((N,), dtype=torch.float32, device=W.device)
    out = torch.empty((M, N), dtype=dtype, device=W.device)
    _check_operands(A, W, scale, out)
    compile_ahead(
        gluon_mm_a16w8_stream_gfx950,
        A,
        W,
        scale,
        out,
        M,
        **_options(M, N, K, W.device.index),
    )


def launch_gluon_mm_a16w8_stream_gfx950(
    A: torch.Tensor, W: torch.Tensor, weight_scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Compute ``(A @ W.T) * weight_scale`` streaming the E4M3 weight once.

    Args:
        A: Contiguous ``[M, K]`` BF16 or FP16 activation, 16-byte aligned.
        W: Contiguous ``[N, K]`` ``float8_e4m3fn`` weight on ``A``'s device,
            16-byte aligned; ``supports_gluon_mm_a16w8_stream_gfx950(M, N,
            K)`` must hold.
        weight_scale: Contiguous FP32 scale of each weight row, ``N`` values.
        out: Contiguous ``[M, N]`` destination in ``A``'s dtype, 16-byte
            aligned.

    Returns:
        ``out``. Each E4M3 value upcasts exactly, products sum in FP32 in a
        fixed order that depends on neither ``M`` nor the other rows, the
        scale multiplies the sum once and the output rounds once.
    """
    _check_operands(A, W, weight_scale, out)
    M, K = A.shape
    N = W.shape[0]
    options = _options(M, N, K, A.device.index)
    row_tiles = triton.cdiv(M, options["BLOCK_M"])
    gluon_mm_a16w8_stream_gfx950[(options["NUM_PROGRAMS"] * row_tiles,)](
        A, W, weight_scale, out, M, **options
    )
    return out
