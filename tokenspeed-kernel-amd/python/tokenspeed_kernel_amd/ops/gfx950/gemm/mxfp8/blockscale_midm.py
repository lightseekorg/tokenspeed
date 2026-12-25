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

"""Moderate-M FP8 block-scale GEMM for gfx950 (M up to 2048 rows).

Computes ``C = A @ B.T`` in BF16 for E4M3 activations ``A [M, K]`` with one
FP32 scale per row and 128-column group and an E4M3 weight ``B [N, K]`` with
one FP32 scale per 128x128 block. See the ops README for the contract and
the design.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    gluon_mm_mxfp8_decode_partial_scratch_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.splitk import check_splitk_counters

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

# K extent of one MFMA, one K step and one activation/weight scale block.
GROUP_K = 128
_GROUP = gl.constexpr(GROUP_K)
# MI350X/MI355X dispatch workgroups round-robin over 8 XCDs, each with its
# own L2. Only placement depends on it, never correctness.
_NUM_XCDS = 8
_LDS_BYTES = 160 << 10
# Row buckets: a launch compiles the configuration of the smallest bucket
# covering M, so M stays a runtime argument within a bucket.
M_BUCKETS = (32, 64, 128, 256, 512, 1024, 1536, 2048)


def _launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    splits = args["SPLIT_K"]
    m_tiles = triton.cdiv(m, args["BLOCK_M"])
    n_tiles = triton.cdiv(n, args["BLOCK_N"])
    groups = k // GROUP_K
    # Every column tile reads the activations and every row tile the weight;
    # split-K partials are written once and read back once.
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}, SPLIT_K={splits}]",
        "flops8": 2 * m * n * k,
        "bytes": n_tiles * m * (k + 4 * groups)
        + m_tiles * (n * k + 4 * triton.cdiv(n, 128) * groups)
        + 2 * m * n
        + (8 * splits * m * n if splits > 1 else 0),
    }


@gluon.jit
def _xcd_local_pid(pid, num_programs, NUM_XCDS: gl.constexpr):
    """Renumber programs so consecutive ids run on one XCD and share its L2:
    XCD ``x`` runs ids ``[x * per_xcd, (x + 1) * per_xcd)``."""
    per_xcd = gl.cdiv(num_programs, NUM_XCDS)
    tall_xcds = num_programs % NUM_XCDS
    tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
    xcd = pid % NUM_XCDS
    local = pid // NUM_XCDS
    if xcd < tall_xcds:
        pid = xcd * per_xcd + local
    else:
        pid = tall_xcds * per_xcd + (xcd - tall_xcds) * (per_xcd - 1) + local
    return pid


@gluon.jit
def _copy_step(a_ptr, b_ptr, a_offsets, a_mask, b_offsets, slot_a, slot_b, step):
    """Start the direct-to-LDS copies of K step ``step`` of both operands."""
    async_copy.buffer_load_to_shared(
        slot_a, a_ptr + step * _GROUP, a_offsets, mask=a_mask
    )
    async_copy.buffer_load_to_shared(slot_b, b_ptr + step * _GROUP, b_offsets)
    async_copy.commit_group()


@gluon.jit
def _read_step(
    slot_a,
    slot_b,
    slot_scale,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
):
    """Read one K step's operands and per-row scale factors from LDS."""
    return (
        slot_a.load(dot_a),
        slot_b.permute([1, 0]).load(dot_b),
        slot_scale.load(gl.SliceLayout(1, mfma)),
    )


@gluon.jit
def _mma_step(operands, acc, mfma: gl.constexpr):
    """Add one K step's FP8 product, times each row's combined scale factor,
    to the accumulator: one FMA per output."""
    a, b, scale = operands
    partial = cdna4.mfma_scaled(
        a, None, "e4m3", b, None, "e4m3", gl.zeros(acc.shape, gl.float32, mfma)
    )
    return gl.fma(partial, scale[:, None], acc)


# M follows the batch; without do_not_specialize its value-1 and
# divisible-by-16 classes would each compile another binary.
@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_mm_fp8_blockscale_midm_gfx950(
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    c_ptr,
    M,
    N,
    K: gl.constexpr,
    stride_am,
    stride_bn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    stride_cm,
    partial_ptr,
    counter_ptr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    STAGES: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Block-scale FP8 GEMM for moderate ``M``.

    A workgroup owns one ``BLOCK_M x BLOCK_N`` output tile and one of
    ``SPLIT_K`` K slices; its ``WARPS_M x WARPS_N`` waves split the tile.
    Both operands of each 128-deep K step go through a ring of ``STAGES`` LDS
    slots with direct-to-LDS loads in which eight lanes read one 128-byte row,
    so every load instruction costs the vector L1 16 tag lookups per KiB.
    (Loading a weight tile straight into the MFMA operand layout, as the
    decode kernel does, costs 64, which limits a CU's load rate.) While the
    MFMAs of step ``i`` run, step ``i + 1``'s operands are read from LDS into
    registers and steps up to ``i + STAGES`` are being copied. One barrier per
    step both publishes step ``i + 1``'s copy and frees slot ``i``, whose
    operands are already in registers, for the copy of step ``i + STAGES``.

    The step's unscaled FP8 ``16x16x128`` MFMA partial is multiplied by the
    combined factor ``a_scale[row] * b_scale`` and added to the accumulator,
    one FMA per output. (Applying the two scales one after the other, like
    the other FP32 kernels, measured slower; the product differs only
    when it leaves the FP32 normal range, see the ops README.) The factors of
    the whole K slice are computed once into LDS, so the loop issues no
    per-row scale loads, which would cost one L1 lookup per lane.

    With ``SPLIT_K > 1`` the last arriving split sums the partials in split
    order (deterministic) and writes C, keeping its own partial in registers
    (the protocol of ``splitk.py``).

    Program ids enumerate (n tile, split, m tile) with the m tile fastest,
    renumbered so neighbouring ids share an XCD: the row tiles that read the
    same weight tile then find it in one L2.
    """
    gl.static_assert(K % (SPLIT_K * _GROUP) == 0)
    STEPS: gl.constexpr = K // (SPLIT_K * _GROUP)
    gl.static_assert(STAGES >= 2 and STAGES <= STEPS)
    # A tile stays inside one 128-row weight scale block.
    gl.static_assert(128 % BLOCK_N == 0)
    WAVES: gl.constexpr = WARPS_M * WARPS_N
    # Each wave copies whole 8-row groups of both tiles.
    gl.static_assert(BLOCK_M % (8 * WAVES) == 0 and BLOCK_N % (8 * WAVES) == 0)

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid = _xcd_local_pid(pid, num_pid_m * num_pid_n * SPLIT_K, NUM_XCDS)
    pid_m = pid % num_pid_m
    rest = pid // num_pid_m
    split = rest % SPLIT_K
    pid_n = rest // SPLIT_K
    k_begin = split * (K // SPLIT_K)
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    # A lane copies 16 bytes; eight lanes cover a 128-byte K step of one row.
    copy_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 8], [WAVES, 1], [1, 0])

    # Copy offsets are 32-bit, from the operands' own base pointers: the
    # launcher checks that A and B each span less than 2 GiB.
    r_copy = gl.arange(0, BLOCK_M, gl.SliceLayout(1, copy_layout))
    k_copy = gl.arange(0, _GROUP, gl.SliceLayout(0, copy_layout))
    a_rows = row0 + r_copy
    a_offsets = a_rows[:, None] * stride_am + k_begin + k_copy[None, :]
    a_offsets = gl.max_contiguous(gl.multiple_of(a_offsets, [1, 16]), [1, 16])
    # Rows past M copy nothing; an MFMA output row depends only on its own A
    # row, and the store drops those rows.
    a_mask = (a_rows < M)[:, None] & (k_copy < _GROUP)[None, :]
    # Rows past N clamp to the last row; the store drops their columns.
    n_copy = gl.arange(0, BLOCK_N, gl.SliceLayout(1, copy_layout))
    b_rows = gl.minimum(col0 + n_copy, N - 1)
    b_offsets = b_rows[:, None] * stride_bn + k_begin + k_copy[None, :]
    b_offsets = gl.max_contiguous(gl.multiple_of(b_offsets, [1, 16]), [1, 16])

    # The combined scale factors a_scale[row, g] * b_scale[g] of the slice's
    # groups, [groups, BLOCK_M] in LDS, computed before the first copies go
    # out. Each lane loads up to four adjacent groups of one row; the group
    # axis is padded to a power of two.
    GROUPS: gl.constexpr = triton.next_power_of_2(STEPS)
    PER_LANE: gl.constexpr = min(4, GROUPS)
    LANES_G: gl.constexpr = min(GROUPS // PER_LANE, 64)
    scale_layout: gl.constexpr = gl.BlockedLayout(
        [1, PER_LANE], [64 // LANES_G, LANES_G], [WAVES, 1], [1, 0]
    )
    r_scale = gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_layout))
    g_scale = gl.arange(0, GROUPS, gl.SliceLayout(0, scale_layout))
    in_slice = g_scale < STEPS
    k_group = k_begin // _GROUP + g_scale
    a_scales = gl.load(
        a_scales_ptr
        + gl.minimum(row0 + r_scale, M - 1)[:, None] * stride_asm
        + k_group[None, :] * stride_ask,
        mask=in_slice[None, :],
        other=0.0,
    )
    b_scales = gl.load(
        b_scales_ptr + (col0 // 128) * stride_bsn + k_group * stride_bsk,
        mask=in_slice,
        other=0.0,
    )
    smem_scale = gl.allocate_shared_memory(
        gl.float32, [GROUPS, BLOCK_M], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )
    smem_scale.store(gl.permute(a_scales * b_scales[None, :], (1, 0)))
    # The same bytes viewed as GROUPS rows, indexable by a runtime step.
    scale_rows = smem_scale.reinterpret(
        gl.float32, [GROUPS, BLOCK_M], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )

    shared: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 8, order=[1, 0])
    smem_a = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_M, _GROUP], shared)
    smem_b = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, _GROUP], shared)
    for s in gl.static_range(STAGES):
        _copy_step(
            a_ptr,
            b_ptr,
            a_offsets,
            a_mask,
            b_offsets,
            smem_a.index(s),
            smem_b.index(s),
            s,
        )
    async_copy.wait_group(STAGES - 1)
    gl.barrier()
    operands = _read_step(
        smem_a.index(0),
        smem_b.index(0),
        scale_rows.index(0),
        dot_a,
        dot_b,
        mfma,
    )
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    # Runtime rounds of STAGES steps keep every slot index static.
    ROUNDS: gl.constexpr = (STEPS - STAGES) // STAGES
    for r in range(ROUNDS):
        for j in gl.static_range(STAGES):
            step = r * STAGES + j
            # Copies of steps step + 1 .. step + STAGES - 1 are in flight.
            async_copy.wait_group(STAGES - 2)
            gl.barrier()
            _copy_step(
                a_ptr,
                b_ptr,
                a_offsets,
                a_mask,
                b_offsets,
                smem_a.index(j),
                smem_b.index(j),
                step + STAGES,
            )
            following = _read_step(
                smem_a.index((j + 1) % STAGES),
                smem_b.index((j + 1) % STAGES),
                scale_rows.index(step + 1),
                dot_a,
                dot_b,
                mfma,
            )
            acc = _mma_step(operands, acc, mfma)
            operands = following
    for t in gl.static_range(ROUNDS * STAGES, STEPS - 1):
        # Copies of steps t + 1 .. min(STEPS - 1, t + STAGES - 1) are in flight.
        async_copy.wait_group(min(STEPS - 1, t + STAGES - 1) - (t + 1))
        gl.barrier()
        if t + STAGES < STEPS:
            _copy_step(
                a_ptr,
                b_ptr,
                a_offsets,
                a_mask,
                b_offsets,
                smem_a.index(t % STAGES),
                smem_b.index(t % STAGES),
                t + STAGES,
            )
        following = _read_step(
            smem_a.index((t + 1) % STAGES),
            smem_b.index((t + 1) % STAGES),
            scale_rows.index(t + 1),
            dot_a,
            dot_b,
            mfma,
        )
        acc = _mma_step(operands, acc, mfma)
        operands = following
    acc = _mma_step(operands, acc, mfma)

    out = acc
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    if SPLIT_K > 1:
        tile = pid_n * num_pid_m + pid_m
        num_tiles = num_pid_m * num_pid_n
        TILE_ELEMS: gl.constexpr = BLOCK_M * BLOCK_N
        partial_offsets = offs_cm[:, None] * BLOCK_N + offs_cn[None, :]
        # The partial base is in int64: tile counts follow M and N.
        cdna4.buffer_store(
            ptr=partial_ptr + (split * num_tiles + tile).to(gl.int64) * TILE_ELEMS,
            offsets=partial_offsets,
            stored_value=out,
            cache=".wt",
        )
        # Publish without an acq_rel atomic: ".wt" writes through, every wave
        # waits for its stores, and the barrier orders them before the bump.
        wait_vmem()
        gl.barrier()
        old = gl.atomic_add(counter_ptr + tile, 1, sem="relaxed", scope="gpu")
        if old != SPLIT_K - 1:
            return
        # Sum in split order, not arrival order; this split's own partial is
        # still in registers. ".cv" reads past the caches so partials from
        # other XCDs are not stale.
        own = out
        for k_split in gl.static_range(SPLIT_K):
            if k_split == split:
                term = own
            else:
                term = cdna4.buffer_load(
                    ptr=partial_ptr
                    + (k_split * num_tiles + tile).to(gl.int64) * TILE_ELEMS,
                    offsets=partial_offsets,
                    cache=".cv",
                )
            if k_split == 0:
                out = term
            else:
                out += term
        gl.store(counter_ptr + tile, 0)
    c_base = c_ptr + row0.to(gl.int64) * stride_cm + col0
    cdna4.buffer_store(
        out.to(c_ptr.dtype.element_ty),
        c_base,
        offs_cm[:, None] * stride_cm + offs_cn[None, :],
        mask=(row0 + offs_cm < M)[:, None] & (col0 + offs_cn < N)[None, :],
    )


class _Config(NamedTuple):
    block_m: int
    block_n: int
    # Waves splitting the tile's rows and columns.
    warps_m: int
    warps_n: int
    # LDS slots of the copy ring; STAGES - 1 K steps are in flight.
    stages: int
    split_k: int


_C = _Config
# Measured on MI355X under HIP graph replay with cold weights (a rotation of
# copies larger than the last-level cache), keyed by (N, K) and then by M
# bucket: the GLM-5.3 attention projections fused q_a/kv_a (2688 x 6144,
# replicated), q_b (2048 or 4096 x 2048 at TP8/TP4), o_proj (6144 x 2048 or
# 4096) and the indexer wq_b (4096 x 2048). Entries are
# (BLOCK_M, BLOCK_N, WARPS_M, WARPS_N, STAGES, SPLIT_K). A bucket missing from
# a tuned shape measured faster on the other block-scale GEMMs.
_TUNED: dict[tuple[int, int], dict[int, _Config]] = {
    (2688, 6144): {
        32: _C(32, 32, 2, 2, 5, 3),
        64: _C(32, 64, 2, 2, 4, 3),
        128: _C(64, 64, 2, 2, 4, 3),
        256: _C(64, 128, 2, 4, 4, 3),
        512: _C(128, 128, 2, 4, 3, 3),
        1024: _C(128, 128, 2, 4, 3, 1),
        # Up to 1536 rows the 128x128 tiles fit one wave of workgroups.
        1536: _C(128, 128, 2, 4, 3, 1),
    },
    (2048, 2048): {
        64: _C(32, 32, 2, 2, 5, 1),
        128: _C(32, 32, 2, 2, 4, 1),
        256: _C(64, 32, 4, 1, 4, 1),
        512: _C(64, 64, 2, 2, 4, 1),
        1024: _C(128, 64, 4, 2, 3, 1),
    },
    (4096, 2048): {
        64: _C(32, 32, 2, 2, 4, 1),
        128: _C(64, 32, 2, 2, 5, 1),
        256: _C(64, 64, 2, 2, 6, 1),
        512: _C(64, 128, 2, 2, 4, 1),
        1024: _C(128, 128, 2, 4, 3, 1),
        1536: _C(128, 128, 2, 4, 3, 1),
        2048: _C(128, 128, 2, 4, 3, 1),
    },
    (6144, 2048): {
        32: _C(32, 32, 2, 2, 5, 1),
        64: _C(64, 32, 4, 1, 5, 1),
        128: _C(64, 64, 2, 2, 4, 1),
        256: _C(128, 64, 4, 2, 4, 1),
        512: _C(128, 128, 2, 4, 3, 1),
        1024: _C(128, 64, 4, 1, 3, 1),
    },
    (6144, 4096): {
        32: _C(32, 32, 2, 2, 5, 1),
        64: _C(64, 64, 2, 2, 4, 2),
        128: _C(64, 64, 2, 2, 4, 1),
        256: _C(128, 64, 4, 2, 4, 1),
        512: _C(128, 128, 2, 4, 3, 1),
        1024: _C(128, 64, 4, 2, 3, 1),
    },
}


def _bucket(m: int) -> int:
    return next(bound for bound in M_BUCKETS if m <= bound)


def _lds_bytes(config: _Config, k: int) -> int:
    groups = triton.next_power_of_2(k // (config.split_k * GROUP_K))
    ring = config.stages * (config.block_m + config.block_n) * GROUP_K
    # Plus the table of combined scale factors.
    return ring + 4 * groups * config.block_m


def _fits(config: _Config, k: int) -> bool:
    steps, remainder = divmod(k, config.split_k * GROUP_K)
    return (
        remainder == 0
        and 2 <= config.stages <= steps
        and (_lds_bytes(config, k) <= _LDS_BYTES)
    )


def _choose_config(m: int, n: int, k: int) -> _Config | None:
    if k % GROUP_K or not 0 < m <= M_BUCKETS[-1]:
        return None
    bucket = _bucket(m)
    config = _TUNED.get((n, k), {}).get(bucket)
    if config is None:
        # Untuned shapes: one 64-row (128-row above 128) tile, 64 columns,
        # four waves, no K split.
        config = _C(64 if bucket <= 128 else 128, 64, 2, 2, min(4, k // GROUP_K), 1)
    return config if _fits(config, k) else None


def supports_gluon_mm_fp8_blockscale_midm_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the kernel covers an ``[m, k] x [n, k]`` problem."""
    return n > 0 and _choose_config(m, n, k) is not None


def prefers_gluon_mm_fp8_blockscale_midm_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the kernel measured fastest for the shape: a tuned
    ``(N, K)`` and M bucket. Other problems keep the existing block-scale
    GEMM selection."""
    return (
        0 < m <= M_BUCKETS[-1]
        and _bucket(m) in _TUNED.get((n, k), {})
        and supports_gluon_mm_fp8_blockscale_midm_gfx950(m, n, k)
    )


def gluon_mm_fp8_blockscale_midm_num_counters_gfx950(m: int, n: int, k: int) -> int:
    """Split-K arrival counters a launch needs: one per output tile when the
    selected configuration splits K, else 0."""
    config = _choose_config(m, n, k)
    if config is None or config.split_k == 1:
        return 0
    return triton.cdiv(m, config.block_m) * triton.cdiv(n, config.block_n)


def launch_gluon_mm_fp8_blockscale_midm_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    counters: torch.Tensor,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute a moderate-M FP8 block-scale ``A @ B.T``.

    Args:
        A: E4M3 ``[M, K]`` activations with unit inner stride and 16-byte
            aligned rows, ``M <= 2048``.
        B: E4M3 weight ``[N, K]`` with unit inner stride and 16-byte aligned
            rows; ``K`` is a multiple of 128, at least 256.
        A_scales: FP32 ``[M, K/128]`` with any strides.
        B_scales: FP32 ``[ceil(N/128), K/128]`` with any strides.
        out_dtype: BF16.
        alpha: Optional output multiplier applied after the GEMM.
        counters: Zeroed int32 split-K arrival counters, at least
            ``gluon_mm_fp8_blockscale_midm_num_counters_gfx950`` of them (any
            tensor when that is 0); the launch leaves them zeroed.
        out: Optional ``[M, N]`` BF16 output with unit inner stride.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 FP8 moderate-M GEMM requires rank-2 A and B")
    M, K = A.shape
    N, b_k = B.shape
    if (
        A.dtype != torch.float8_e4m3fn
        or B.dtype != torch.float8_e4m3fn
        or out_dtype != torch.bfloat16
    ):
        raise TypeError(
            "gfx950 FP8 moderate-M GEMM requires E4M3 A and B and BF16 out, got "
            f"{A.dtype}, {B.dtype} and {out_dtype}"
        )
    if b_k != K or not supports_gluon_mm_fp8_blockscale_midm_gfx950(M, N, K):
        raise ValueError(f"gfx950 FP8 moderate-M GEMM does not cover M={M} N={N} K={K}")
    if (
        not A.is_cuda
        or B.device != A.device
        or A_scales.device != A.device
        or B_scales.device != A.device
    ):
        raise ValueError("gfx950 FP8 moderate-M GEMM requires colocated GPU tensors")
    for name, tensor in (("A", A), ("B", B)):
        if tensor.stride(1) != 1 or tensor.stride(0) % 16 or tensor.data_ptr() % 16:
            raise ValueError(
                f"gfx950 FP8 moderate-M GEMM requires {name} with unit inner "
                "stride and 16-byte aligned rows"
            )
    groups = K // GROUP_K
    if A_scales.dtype != torch.float32 or tuple(A_scales.shape) != (M, groups):
        raise ValueError(
            f"A_scales must be FP32 {(M, groups)}, got "
            f"{A_scales.dtype} {tuple(A_scales.shape)}"
        )
    if B_scales.dtype != torch.float32 or tuple(B_scales.shape) != (
        triton.cdiv(N, 128),
        groups,
    ):
        raise ValueError(
            f"B_scales must be FP32 {(triton.cdiv(N, 128), groups)}, got "
            f"{B_scales.dtype} {tuple(B_scales.shape)}"
        )
    if out is None:
        out = torch.empty((M, N), device=A.device, dtype=out_dtype)
    elif (
        tuple(out.shape) != (M, N)
        or out.dtype != out_dtype
        or out.device != A.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            "gfx950 FP8 moderate-M GEMM out must be a BF16 [M, N] with unit "
            "inner stride"
        )
    config = _choose_config(M, N, K)
    # The kernel's load offsets are 32-bit from the operands' base pointers.
    if (M - 1) * A.stride(0) + K >= 2**31 or (N - 1) * B.stride(0) + K >= 2**31:
        raise ValueError(
            "gfx950 FP8 moderate-M GEMM needs A and B to span less than 2 GiB"
        )
    num_tiles = triton.cdiv(M, config.block_m) * triton.cdiv(N, config.block_n)
    if config.split_k > 1:
        check_splitk_counters(
            counters, num_tiles, A.device, "gfx950 FP8 moderate-M GEMM"
        )
        partial = gluon_mm_mxfp8_decode_partial_scratch_gfx950(
            A.device, config.split_k * num_tiles * config.block_m * config.block_n
        )
    else:
        # Neither is read without split-K.
        partial = counters = out
    gluon_mm_fp8_blockscale_midm_gfx950[(num_tiles * config.split_k,)](
        A,
        B,
        A_scales,
        B_scales,
        out,
        M,
        N,
        K,
        A.stride(0),
        B.stride(0),
        A_scales.stride(0),
        A_scales.stride(1),
        B_scales.stride(0),
        B_scales.stride(1),
        out.stride(0),
        partial,
        counters,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        WARPS_M=config.warps_m,
        WARPS_N=config.warps_n,
        STAGES=config.stages,
        SPLIT_K=config.split_k,
        NUM_XCDS=_NUM_XCDS,
        num_warps=config.warps_m * config.warps_n,
        **extern_compile_options(),
    )
    if alpha is not None:
        out.mul_(alpha.to(device=out.device, dtype=out.dtype))
    return out


__all__ = [
    "M_BUCKETS",
    "gluon_mm_fp8_blockscale_midm_num_counters_gfx950",
    "launch_gluon_mm_fp8_blockscale_midm_gfx950",
    "prefers_gluon_mm_fp8_blockscale_midm_gfx950",
    "supports_gluon_mm_fp8_blockscale_midm_gfx950",
]
