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

"""Decode-sized FP8 block-scale GEMM for gfx950, optionally quantizing A.

Computes ``C = A @ B.T`` in BF16 for an E4M3 weight ``B [N, K]`` with one
FP32 scale per 128x128 block, and activations ``A [M, K]`` that are either
E4M3 codes with one FP32 scale per row and 128-column group, or BF16 that the
kernel quantizes itself to exactly those codes and scales, which saves the
standalone quantization launch. A third form takes a gated MLP's BF16
``[gate | up]`` rows ``[M, 2K]`` and computes the SwiGLU activation
``silu(gate) * up`` (optionally clamped) before quantizing it, bitwise the
standalone ``silu_and_mul`` followed by the BF16 form, which saves that
launch too. See the ops README for the contract.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    gluon_mm_mxfp8_decode_partial_scratch_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.splitk import check_splitk_counters

cdna4 = gl.amd.cdna4

# K extent of one MFMA and of one weight/activation scale block.
GROUP_K = 128
_GROUP = gl.constexpr(GROUP_K)
# Largest E4M3 magnitude; quantized activations span [-448, 448].
_FP8_MAX = gl.constexpr(448.0)
# Floor of a group's absolute maximum, as the standalone quantizer uses.
_AMAX_EPS = gl.constexpr(1e-10)
# Activation sources: BF16 quantized in the prologue, E4M3 codes and scales,
# or BF16 [gate | up] rows whose SwiGLU the prologue computes and quantizes.
_A_BF16 = gl.constexpr(1)
_A_FP8 = gl.constexpr(2)
_A_SWIGLU = gl.constexpr(3)
# LDS the staged activation rows (codes and scales) may take.
_MAX_STAGED_BYTES = 144 << 10
# Row buckets: a launch compiles the configuration of the smallest bucket
# covering M, so M stays a runtime argument within a bucket.
M_BUCKETS = (4, 8, 16, 32, 64, 128, 256, 512)


def _launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    splits = args["SPLIT_K"]
    fp8_a = args["A_MODE"] == _A_FP8.value
    # BF16 activations, twice as many for [gate | up] rows.
    a_bytes = 1 if fp8_a else 4 if args["A_MODE"] == _A_SWIGLU.value else 2
    # Every row tile reads the weight and every column tile the activations;
    # split-K partials are written once and read back once.
    m_tiles = triton.cdiv(m, args["BLOCK_M"])
    n_tiles = triton.cdiv(n, args["BLOCK_N"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}, SPLIT_K={splits}]",
        "flops8": 2 * m * n * k,
        "bytes": n_tiles * m * k * a_bytes
        + (n_tiles * 4 * m * (k // GROUP_K) if fp8_a else 0)
        + m_tiles * (n * k + 4 * triton.cdiv(n, 128) * (k // GROUP_K))
        + 2 * m * n
        + (8 * splits * m * n if splits > 1 else 0),
    }


@gluon.constexpr_function
def _stage_layout(warps, warps_n, values_per_lane):
    # The waves of K slice w stage K group i * WARPS + w of step i: each lane
    # moves 16 bytes of one row, lanes span the group's 128 columns and then
    # rows, the slice's WARPS_N waves split the rows, and further rows repeat
    # in registers.
    lanes_k = GROUP_K // values_per_lane
    return gl.BlockedLayout(
        size_per_thread=[1, 1, values_per_lane],
        threads_per_warp=[1, 64 // lanes_k, lanes_k],
        warps_per_cta=[warps, warps_n, 1],
        order=[2, 1, 0],
    )


@gluon.jit
def _load_rows(
    a_ptr,
    a_scales_ptr,
    row0,
    k_begin,
    M,
    stride_am,
    stride_asm,
    stride_ask,
    up_offset,
    STEPS: gl.constexpr,
    WARPS: gl.constexpr,
    WARPS_N: gl.constexpr,
    STAGE_ROWS: gl.constexpr,
    A_MODE: gl.constexpr,
):
    """Issue the loads of activation rows ``[row0, row0 + STAGE_ROWS)`` over
    the workgroup's K slice, which starts at ``k_begin``.

    Returns per step the BF16 values, the E4M3 codes and their scales, or
    the BF16 gate values and the up values ``up_offset`` columns after them.
    Rows past ``M`` load as zeros; the GEMM never stores their outputs.
    """
    VALUES_PER_LANE: gl.constexpr = 16 if A_MODE == _A_FP8 else 8
    layout: gl.constexpr = _stage_layout(WARPS, WARPS_N, VALUES_PER_LANE)
    g = gl.arange(0, WARPS, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    r = gl.arange(0, STAGE_ROWS, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    c = gl.arange(0, _GROUP, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    rows = row0 + r
    offsets = (
        rows[None, :, None] * stride_am
        + (k_begin + g * _GROUP)[:, None, None]
        + c[None, None, :]
    )
    offsets = gl.max_contiguous(
        gl.multiple_of(offsets, [1, 1, VALUES_PER_LANE]), [1, 1, VALUES_PER_LANE]
    )
    mask = (rows < M)[None, :, None]
    scale_offsets = (
        gl.minimum(rows, M - 1)[None, :] * stride_asm
        + (k_begin // _GROUP + g)[:, None] * stride_ask
    )
    loads = ()
    for i in gl.static_range(STEPS):
        values = cdna4.buffer_load(
            a_ptr + i * (WARPS * _GROUP), offsets, mask=mask, other=0.0
        )
        if A_MODE == _A_BF16:
            loads = loads + ((values,),)
        elif A_MODE == _A_SWIGLU:
            up = cdna4.buffer_load(
                a_ptr + up_offset + i * (WARPS * _GROUP), offsets, mask=mask, other=0.0
            )
            loads = loads + ((values, up),)
        else:
            scales = cdna4.buffer_load(
                a_scales_ptr + i * WARPS * stride_ask, scale_offsets
            )
            loads = loads + ((values, scales),)
    return loads


@gluon.jit
def _stage_rows(
    loads,
    smem_a,
    smem_as,
    STEPS: gl.constexpr,
    STAGE_ROWS: gl.constexpr,
    A_MODE: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """Write the loaded activation rows into LDS as E4M3 codes and scales.

    BF16 rows are quantized per 128-column group: the scale is
    ``max(amax, 1e-10) / 448`` and the codes ``clamp(x * (1 / scale))``,
    bit-identical to the standalone token-group quantizer's reciprocal form.
    ``[gate | up]`` rows first take ``silu_and_mul``'s arithmetic: FP32
    ``gate * sigmoid(gate) * up`` (gate at most ``SWIGLU_LIMIT`` and up
    within it when the limit is positive) rounded once to BF16.
    """
    for i in gl.static_range(STEPS):
        if A_MODE == _A_BF16 or A_MODE == _A_SWIGLU:
            if A_MODE == _A_SWIGLU:
                gate = loads[i][0].to(gl.float32)
                up = loads[i][1].to(gl.float32)
                if SWIGLU_LIMIT > 0:
                    gate = gl.minimum(gate, SWIGLU_LIMIT)
                    up = gl.minimum(gl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
                activated = gate * (1.0 / (1.0 + gl.exp(-gate))) * up
                x = activated.to(gl.bfloat16).to(gl.float32)
            else:
                x = loads[i][0].to(gl.float32)
            amax = gl.max(gl.abs(x), axis=2)
            scale = gl.maximum(amax, _AMAX_EPS) / _FP8_MAX
            inverse = 1.0 / scale
            q = gl.minimum(gl.maximum(x * inverse[:, :, None], -_FP8_MAX), _FP8_MAX)
            smem_a.index(i).slice(0, STAGE_ROWS, dim=1).store(q.to(gl.float8e4nv))
            smem_as.index(i).slice(0, STAGE_ROWS, dim=1).store(scale)
        else:
            smem_a.index(i).slice(0, STAGE_ROWS, dim=1).store(loads[i][0])
            smem_as.index(i).slice(0, STAGE_ROWS, dim=1).store(loads[i][1])


@gluon.jit
def _issue_weight_step(
    b_ptr, b_scales_ptr, b_offsets, bs_offsets, step, WARPS: gl.constexpr, stride_bsk
):
    """Start loading the weight codes and block scales of step ``step``."""
    b = cdna4.buffer_load(b_ptr + step * (WARPS * _GROUP), b_offsets)
    b_s = cdna4.buffer_load(b_scales_ptr + step * WARPS * stride_bsk, bs_offsets)
    return b, b_s


# M follows the batch; without do_not_specialize its value-1 and
# divisible-by-16 classes would each compile another binary.
@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_mm_fp8_blockscale_decode_gfx950(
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
    up_offset,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS: gl.constexpr,
    WARPS_N: gl.constexpr,
    DEPTH: gl.constexpr,
    A_MODE: gl.constexpr,
    STAGE_ROWS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """Block-scale FP8 GEMM for decode-sized and moderate ``M``.

    A workgroup owns ``BLOCK_N`` output columns of one ``BLOCK_M`` row tile
    and one of ``SPLIT_K`` K slices. Its ``WARPS x WARPS_N`` waves split the
    slice and the columns: in step ``i`` the ``WARPS_N`` waves of K slice
    ``w`` take the 128-column K tile ``i * WARPS + w``, each for its own
    ``BLOCK_N / WARPS_N`` columns. Weight tiles load from global
    memory straight into the MFMA operand registers ``DEPTH`` steps ahead of
    their use, with no LDS round trip or barrier on the weight path. The
    activation rows are staged in LDS once by a prologue that runs while the
    first weight tiles are in flight (quantizing BF16 rows on the way).

    Each K tile is one FP8 ``16x16x128`` MFMA per 16x16 output tile; its
    unscaled FP32 partial is multiplied by the row's activation scale and then
    the weight block scale before joining the wave's accumulator. A batched
    MFMA layout with the waves on the batch axis keeps the waves' sums apart;
    one cross-wave sum in a fixed order produces the output, so results are
    deterministic and independent of the other rows of the batch.

    With ``SPLIT_K > 1`` each split stores its FP32 partial tile and bumps the
    tile's arrival counter; the last arriving split sums all partials in
    split order (deterministic), writes C and resets the counter (the
    protocol of ``splitk.py``).

    Program ids enumerate (n tile, split, m tile) with the m tile fastest.
    """
    gl.static_assert(K % (SPLIT_K * WARPS * _GROUP) == 0)
    STEPS: gl.constexpr = K // (SPLIT_K * WARPS * _GROUP)
    gl.static_assert(DEPTH >= 1 and DEPTH <= STEPS)
    # A tile stays inside one 128-row weight scale block.
    gl.static_assert(BLOCK_N % (16 * WARPS_N) == 0 and 128 % BLOCK_N == 0)
    gl.static_assert(STAGE_ROWS <= BLOCK_M)

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    rest = pid // num_pid_m
    split = rest % SPLIT_K
    pid_n = rest // SPLIT_K
    k_begin = split * (K // SPLIT_K)

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WARPS, 1, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    a_scale_layout: gl.constexpr = gl.SliceLayout(2, mfma)
    b_scale_layout: gl.constexpr = gl.SliceLayout(1, mfma)

    # The weight tile [WARPS, 128, BLOCK_N] of a step: the waves of K slice w
    # read K tile step * WARPS + w of the block's rows. Rows past N clamp to
    # the last row; the store mask drops their columns.
    w_b = gl.arange(0, WARPS, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k_b = gl.arange(0, _GROUP, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n_b = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    b_rows = gl.minimum(pid_n * BLOCK_N + n_b, N - 1)
    b_offsets = (
        b_rows[None, None, :] * stride_bn
        + (k_begin + w_b * _GROUP)[:, None, None]
        + k_b[None, :, None]
    )
    b_offsets = gl.max_contiguous(gl.multiple_of(b_offsets, [1, 16, 1]), [1, 16, 1])
    # The tile's columns share one weight block scale: one value per wave.
    w_bs = gl.arange(0, WARPS, gl.SliceLayout(1, b_scale_layout))
    one = gl.arange(0, 1, gl.SliceLayout(0, b_scale_layout))
    bs_block = (pid_n * BLOCK_N) // 128 + one
    bs_offsets = (
        bs_block[None, :] * stride_bsn
        + (k_begin // _GROUP + w_bs)[:, None] * stride_bsk
    )

    # Activation loads go first: loads retire in issue order, so the prologue
    # can stage them while the weight tiles are still in flight.
    staged = _load_rows(
        a_ptr,
        a_scales_ptr,
        pid_m * BLOCK_M,
        k_begin,
        M,
        stride_am,
        stride_asm,
        stride_ask,
        up_offset,
        STEPS,
        WARPS,
        WARPS_N,
        STAGE_ROWS,
        A_MODE,
    )
    ring = ()
    for d in gl.static_range(DEPTH):
        ring = ring + (
            _issue_weight_step(
                b_ptr, b_scales_ptr, b_offsets, bs_offsets, d, WARPS, stride_bsk
            ),
        )
    smem_a = gl.allocate_shared_memory(
        gl.float8e4nv,
        [STEPS, WARPS, BLOCK_M, _GROUP],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    smem_as = gl.allocate_shared_memory(
        gl.float32,
        [STEPS, WARPS, BLOCK_M],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    # Rows [STAGE_ROWS, BLOCK_M) of the staging buffers stay unwritten: an
    # MFMA output row depends only on its own A row, and those rows are past
    # M, so the store mask drops whatever they compute.
    _stage_rows(staged, smem_a, smem_as, STEPS, STAGE_ROWS, A_MODE, SWIGLU_LIMIT)
    gl.barrier()

    acc = gl.zeros((WARPS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    for i in gl.static_range(STEPS):
        b, b_s = ring[0]
        ring = ring[1:]
        if i + DEPTH < STEPS:
            ring = ring + (
                _issue_weight_step(
                    b_ptr,
                    b_scales_ptr,
                    b_offsets,
                    bs_offsets,
                    i + DEPTH,
                    WARPS,
                    stride_bsk,
                ),
            )
        a = smem_a.index(i).load(dot_a)
        a_s = smem_as.index(i).load(a_scale_layout)
        partial = cdna4.mfma_scaled(
            a,
            None,
            "e4m3",
            b,
            None,
            "e4m3",
            gl.zeros((WARPS, BLOCK_M, BLOCK_N), gl.float32, mfma),
        )
        acc = gl.fma(partial * a_s[:, :, None], b_s[:, None, :], acc)

    out = gl.sum(acc, axis=0)
    out_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_layout))
    if SPLIT_K > 1:
        tile = pid_n * num_pid_m + pid_m
        num_tiles = num_pid_m * gl.cdiv(N, BLOCK_N)
        TILE_ELEMS: gl.constexpr = BLOCK_M * BLOCK_N
        partial_offsets = offs_cm[:, None] * BLOCK_N + offs_cn[None, :]
        # The partial base is in int64: tile counts follow M and N.
        tile_base = (split * num_tiles + tile).to(gl.int64) * TILE_ELEMS
        cdna4.buffer_store(
            ptr=partial_ptr + tile_base,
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
        # Sum in split order, not arrival order; ".cv" reads past the caches
        # so partials from other XCDs are not stale.
        out = cdna4.buffer_load(
            ptr=partial_ptr + tile.to(gl.int64) * TILE_ELEMS,
            offsets=partial_offsets,
            cache=".cv",
        )
        for k_split in gl.static_range(1, SPLIT_K):
            out += cdna4.buffer_load(
                ptr=partial_ptr
                + (k_split * num_tiles + tile).to(gl.int64) * TILE_ELEMS,
                offsets=partial_offsets,
                cache=".cv",
            )
        gl.store(counter_ptr + tile, 0)
    cm = pid_m * BLOCK_M + offs_cm
    cn = pid_n * BLOCK_N + offs_cn
    cdna4.buffer_store(
        out.to(c_ptr.dtype.element_ty),
        c_ptr,
        cm[:, None] * stride_cm + cn[None, :],
        mask=(cm < M)[:, None] & (cn < N)[None, :],
    )


class SwiGLU(NamedTuple):
    """The SwiGLU activation the decode GEMM applies to ``[gate | up]``
    activation rows before quantizing them (``silu_and_mul``'s arithmetic).

    Attributes:
        limit: The clamp of a clamped SwiGLU (gate at most ``limit``, up
            within ``[-limit, limit]``), or None for none.
    """

    limit: float | None


class _Config(NamedTuple):
    block_m: int
    block_n: int
    # Waves splitting the workgroup's K slice, and waves splitting its columns.
    warps: int
    warps_n: int
    depth: int
    split_k: int


class _Tuned(NamedTuple):
    # Config for BF16 activations quantized in the kernel, or None when the
    # bucket measured faster quantizing first.
    fused: _Config | None
    # Config for E4M3 activations.
    fp8: _Config


_C = _Config
# Measured on MI355X under HIP graph replay with cold weights (a rotation of
# copies larger than the last-level cache), keyed by (N, K) and then by M
# bucket: the GLM-5.3 attention projections fused q_a/kv_a (2688 x 6144,
# replicated), q_b (2048 or 4096 x 2048 at TP8/TP4), o_proj (6144 x 2048 or
# 4096) and the indexer wq_b (4096 x 2048). Entries are
# (BLOCK_M, BLOCK_N, WARPS, WARPS_N, DEPTH, SPLIT_K). A bucket missing from a
# tuned shape measured faster on the other block-scale GEMMs.
_TUNED: dict[tuple[int, int], dict[int, _Tuned]] = {
    (2688, 6144): {
        4: _Tuned(_C(16, 16, 8, 1, 4, 1), _C(16, 16, 4, 1, 4, 1)),
        8: _Tuned(_C(16, 16, 8, 1, 6, 1), _C(16, 16, 4, 1, 4, 1)),
        16: _Tuned(None, _C(16, 16, 4, 1, 6, 1)),
    },
    (2048, 2048): {
        4: _Tuned(_C(16, 16, 4, 1, 4, 1), _C(16, 16, 4, 1, 4, 1)),
        8: _Tuned(_C(16, 16, 4, 1, 4, 1), _C(16, 16, 4, 1, 4, 1)),
        16: _Tuned(_C(16, 16, 8, 1, 2, 1), _C(16, 16, 4, 1, 4, 1)),
        32: _Tuned(None, _C(32, 16, 4, 1, 4, 1)),
    },
    (4096, 2048): {
        4: _Tuned(_C(16, 16, 4, 1, 4, 1), _C(16, 16, 4, 1, 4, 1)),
        8: _Tuned(_C(16, 16, 4, 1, 4, 1), _C(16, 16, 2, 1, 4, 1)),
        16: _Tuned(_C(16, 16, 8, 1, 2, 1), _C(16, 16, 4, 1, 4, 1)),
        32: _Tuned(None, _C(32, 16, 4, 1, 2, 1)),
    },
    (6144, 2048): {
        4: _Tuned(_C(16, 32, 4, 1, 4, 1), _C(16, 32, 4, 1, 4, 1)),
        8: _Tuned(_C(16, 32, 4, 1, 4, 1), _C(16, 32, 4, 1, 4, 1)),
        16: _Tuned(_C(16, 32, 8, 1, 2, 1), _C(16, 32, 4, 1, 4, 1)),
    },
    (6144, 4096): {
        4: _Tuned(_C(16, 32, 4, 1, 6, 1), _C(16, 16, 2, 1, 4, 1)),
        8: _Tuned(_C(16, 32, 8, 1, 4, 1), _C(16, 16, 2, 1, 4, 1)),
        16: _Tuned(None, _C(16, 32, 4, 1, 2, 1)),
    },
}


def _bucket(m: int) -> int:
    return next(bound for bound in M_BUCKETS if m <= bound)


def _staged_row_count(bucket: int, block_m: int) -> int:
    # Small buckets stage only their rows; larger ones the whole row tile.
    return min(block_m, max(4, bucket))


def _staged_bytes(block_m: int, k_slice: int) -> int:
    # E4M3 codes plus FP32 scales of one row tile's K slice.
    return block_m * (k_slice + 4 * (k_slice // GROUP_K))


def _fits(config: _Config, k: int) -> bool:
    k_slice = k // config.split_k
    return (
        k % config.split_k == 0
        and k_slice % (config.warps * GROUP_K) == 0
        and 1 <= config.depth <= k_slice // (config.warps * GROUP_K)
        and _staged_bytes(config.block_m, k_slice) <= _MAX_STAGED_BYTES
    )


def _heuristic_config(m: int, n: int, k: int) -> _Config | None:
    bucket = _bucket(m)
    if bucket > 64:
        return None
    block_m = max(16, bucket)
    # Fill the 256 CUs with 16-column tiles; wide weights take 32 columns,
    # halving how often the activation rows are staged.
    block_n = 32 if triton.cdiv(n, 32) * triton.cdiv(m, block_m) >= 192 else 16
    groups = k // GROUP_K
    warps = next(w for w in (8, 4, 2, 1) if groups % w == 0 and (w <= 4 or k > 4096))
    # The fewest K slices whose activation rows fit the staging budget.
    for split_k in range(1, groups + 1):
        steps = groups // split_k // warps
        config = _Config(block_m, block_n, warps, 1, min(4, max(steps, 1)), split_k)
        if _fits(config, k):
            return config
    return None


def supports_gluon_mm_fp8_blockscale_decode_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the decode GEMM covers an ``[m, k] x [n, k]`` problem."""
    return (
        1 <= m <= M_BUCKETS[-1]
        and n >= 1
        and k >= GROUP_K
        and k % GROUP_K == 0
        # Buffer offsets are 32-bit.
        and n * k < 2**31
        and _choose_config(m, n, k, False) is not None
    )


def prefers_gluon_mm_fp8_blockscale_decode_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the decode GEMM should run an E4M3 ``[m, k] x [n, k]`` problem
    rather than the other FP32 block-scale GEMMs."""
    if not supports_gluon_mm_fp8_blockscale_decode_gfx950(m, n, k):
        return False
    tuned = _TUNED.get((n, k))
    if tuned is not None:
        return _bucket(m) in tuned
    # Up to 32 rows the activation rows staged per workgroup stay small next
    # to its weight columns.
    return m <= 32


def gluon_mm_fp8_blockscale_decode_quantizes_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the decode GEMM should take a problem's BF16 activations and
    quantize them itself; otherwise the caller quantizes them first."""
    if not prefers_gluon_mm_fp8_blockscale_decode_gfx950(m, n, k):
        return False
    tuned = _TUNED.get((n, k))
    if tuned is not None:
        return tuned[_bucket(m)].fused is not None
    # Every workgroup quantizes the rows again; that beats a separate
    # quantization launch while the rows times K stay small.
    return (m <= 8 or (m <= 16 and k <= 2048)) and _choose_config(
        m, n, k, True
    ) is not None


def _choose_config(m: int, n: int, k: int, quantize: bool) -> _Config | None:
    tuned = _TUNED.get((n, k), {}).get(_bucket(m))
    config = None if tuned is None else (tuned.fused if quantize else tuned.fp8)
    if config is None:
        config = _heuristic_config(m, n, k)
    if quantize and config is not None and config.split_k != 1:
        # The in-kernel quantization covers whole rows of one workgroup.
        return None
    return config if config is not None and _fits(config, k) else None


def gluon_mm_fp8_blockscale_decode_num_counters_gfx950(
    m: int, n: int, k: int, *, quantize: bool
) -> int:
    """Split-K arrival counters a launch needs (0 without split-K).

    ``quantize`` is whether the launch takes BF16 activations (and quantizes
    them) rather than E4M3 codes and scales; each form has its own configs.
    """
    config = _choose_config(m, n, k, quantize)
    if config is None or config.split_k == 1:
        return 0
    return triton.cdiv(m, config.block_m) * triton.cdiv(n, config.block_n)


def _issue(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
    counters: torch.Tensor,
    config: _Config,
    bucket: int,
    *,
    activation: SwiGLU | None,
    compile_only: bool,
) -> None:
    """Launch ``config`` for rows of ``bucket``, or with ``compile_only``
    only compile it. With ``activation``, ``A`` holds ``[gate | up]`` rows."""
    M = A.shape[0]
    N, K = B.shape
    quantize = A_scales is None
    block_m, block_n, warps, warps_n, depth, split_k = config
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n) * split_k,)
    # Without activation scales the kernel never reads that pointer.
    a_scales = B_scales if quantize else A_scales
    args = (
        A,
        B,
        a_scales,
        B_scales,
        out,
        M,
        N,
        K,
        A.stride(0),
        B.stride(0),
        a_scales.stride(0),
        a_scales.stride(1),
        B_scales.stride(0),
        B_scales.stride(1),
        out.stride(0),
        partial,
        counters,
        # The up half's columns follow the gate's (unread otherwise).
        K,
    )
    if activation is not None:
        a_mode = _A_SWIGLU
    else:
        a_mode = _A_BF16 if quantize else _A_FP8
    options = dict(
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        WARPS=warps,
        WARPS_N=warps_n,
        DEPTH=depth,
        A_MODE=a_mode.value,
        STAGE_ROWS=_staged_row_count(bucket, block_m),
        SPLIT_K=split_k,
        SWIGLU_LIMIT=(
            0.0
            if activation is None or activation.limit is None
            else float(activation.limit)
        ),
        num_warps=warps * warps_n,
        **extern_compile_options(),
    )
    if compile_only:
        compile_ahead(gluon_mm_fp8_blockscale_decode_gfx950, *args, **options)
        return
    gluon_mm_fp8_blockscale_decode_gfx950[grid](*args, **options)


def warm_gluon_mm_fp8_blockscale_decode_gfx950(
    B: torch.Tensor, B_scales: torch.Tensor
) -> None:
    """Compile, without launching, every binary the block-scale dispatch can
    launch on this kernel for weight ``B``: each row bucket's configuration,
    with E4M3 codes and scales where the caller quantizes first and BF16
    rows where this kernel quantizes.

    A bucket's rows share one binary, but a mixed batch, a short extend or
    a draft step reaches buckets the startup's forwards and captured graphs
    do not. The binaries are compiled for new contiguous activation and
    output rows, the layout serving passes: rows 16-byte aligned, as every
    launch requires.

    Args:
        B: E4M3 weight ``[N, K]`` with unit inner stride and 16-byte aligned
            rows; ``K`` is a multiple of 128.
        B_scales: Its FP32 ``[ceil(N/128), K/128]`` block scales.
    """
    N, K = B.shape
    device = B.device
    out = torch.empty((1, N), dtype=torch.bfloat16, device=device)
    activations = {
        # The caller's token-group quantization: codes and one scale per
        # row and 128-column group.
        False: (
            torch.empty((1, K), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((1, K // GROUP_K), dtype=torch.float32, device=device),
        ),
        True: (torch.empty((1, K), dtype=torch.bfloat16, device=device), None),
    }
    for bucket in M_BUCKETS:
        if not prefers_gluon_mm_fp8_blockscale_decode_gfx950(bucket, N, K):
            continue
        forms = [False]
        if gluon_mm_fp8_blockscale_decode_quantizes_gfx950(bucket, N, K):
            forms.append(True)
        for quantize in forms:
            config = _choose_config(bucket, N, K, quantize)
            if config.split_k > 1:
                partial = torch.empty(1, dtype=torch.float32, device=device)
                counters = torch.empty(1, dtype=torch.int32, device=device)
            else:
                partial = counters = out
            a, a_scales = activations[quantize]
            _issue(
                a,
                B,
                a_scales,
                B_scales,
                out,
                partial,
                counters,
                config,
                bucket,
                activation=None,
                compile_only=True,
            )


def launch_gluon_mm_fp8_blockscale_decode_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    counters: torch.Tensor,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute a decode-sized or moderate-M FP8 block-scale ``A @ B.T``.

    Args:
        A: ``[M, K]`` activations with unit inner stride and 16-byte aligned
            rows: E4M3 codes with ``A_scales``, or BF16 (``A_scales`` None)
            that the kernel quantizes per row and 128-column group exactly as
            ``quantize_fp8(granularity="token_group", group_size=128)``'s
            reciprocal form does.
        B: E4M3 weight ``[N, K]`` with unit inner stride and 16-byte aligned
            rows; ``K`` is a multiple of 128.
        A_scales: FP32 ``[M, K/128]`` with any strides, or None for BF16 A.
        B_scales: FP32 ``[ceil(N/128), K/128]`` with any strides.
        out_dtype: BF16.
        alpha: Optional output multiplier applied after the GEMM.
        counters: Zeroed int32 split-K arrival counters, at least
            ``gluon_mm_fp8_blockscale_decode_num_counters_gfx950`` of them
            (any tensor when that is 0); the launch leaves them zeroed.
        out: Optional ``[M, N]`` BF16 output with unit inner stride.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 FP8 decode GEMM requires rank-2 A and B")
    M, K = A.shape
    N, b_k = B.shape
    quantize = A_scales is None
    expected_a = torch.bfloat16 if quantize else torch.float8_e4m3fn
    if A.dtype != expected_a:
        raise TypeError(
            "gfx950 FP8 decode GEMM takes E4M3 A with FP32 scales or BF16 A "
            f"without them, got {A.dtype} with{'out' if quantize else ''} scales"
        )
    if B.dtype != torch.float8_e4m3fn or out_dtype != torch.bfloat16:
        raise TypeError("gfx950 FP8 decode GEMM requires an E4M3 weight and BF16 out")
    if b_k != K or not supports_gluon_mm_fp8_blockscale_decode_gfx950(M, N, K):
        raise ValueError(f"gfx950 FP8 decode GEMM does not cover M={M} N={N} K={K}")
    if not A.is_cuda or B.device != A.device or B_scales.device != A.device:
        raise ValueError("gfx950 FP8 decode GEMM requires colocated GPU tensors")
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.stride(1) != 1
            or tensor.stride(0) * tensor.element_size() % 16
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"gfx950 FP8 decode GEMM requires {name} with unit inner stride "
                "and 16-byte aligned rows"
            )
    groups = K // GROUP_K
    if B_scales.dtype != torch.float32 or tuple(B_scales.shape) != (
        triton.cdiv(N, 128),
        groups,
    ):
        raise ValueError(
            f"B_scales must be FP32 {(triton.cdiv(N, 128), groups)}, got "
            f"{B_scales.dtype} {tuple(B_scales.shape)}"
        )
    if not quantize and (
        A_scales.dtype != torch.float32
        or tuple(A_scales.shape) != (M, groups)
        or A_scales.device != A.device
    ):
        raise ValueError(
            f"A_scales must be FP32 {(M, groups)} on A's device, got "
            f"{A_scales.dtype} {tuple(A_scales.shape)}"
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
            "gfx950 FP8 decode GEMM out must be a BF16 [M, N] with unit inner stride"
        )
    config = _choose_config(M, N, K, quantize)
    num_tiles = triton.cdiv(M, config.block_m) * triton.cdiv(N, config.block_n)
    if config.split_k > 1:
        check_splitk_counters(
            counters, num_tiles, A.device, "gfx950 FP8 block-scale decode GEMM"
        )
        partial = gluon_mm_mxfp8_decode_partial_scratch_gfx950(
            A.device, config.split_k * num_tiles * config.block_m * config.block_n
        )
    else:
        # Neither is read without split-K.
        partial = counters = out
    _issue(
        A,
        B,
        A_scales,
        B_scales,
        out,
        partial,
        counters,
        config,
        _bucket(M),
        activation=None,
        compile_only=False,
    )
    if alpha is not None:
        out.mul_(alpha.to(device=out.device, dtype=out.dtype))
    return out


def supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950(
    m: int, n: int, k: int
) -> bool:
    """Whether the decode GEMM takes ``m`` BF16 ``[gate | up]`` rows of
    ``2k`` columns for an ``[n, k]`` weight: exactly where it quantizes
    ``m`` BF16 rows of ``k`` columns itself (a launch with one form serves
    the other's rows from the same configurations)."""
    return gluon_mm_fp8_blockscale_decode_quantizes_gfx950(m, n, k)


def _check_swiglu_operands(
    gate_up: torch.Tensor, B: torch.Tensor, B_scales: torch.Tensor
) -> tuple[int, int, int]:
    if gate_up.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 SwiGLU decode GEMM requires rank-2 rows and weight")
    m, two_k = gate_up.shape
    n, k = B.shape
    if two_k != 2 * k:
        raise ValueError(
            f"gfx950 SwiGLU decode GEMM takes [M, 2K] rows for a [N, K] weight, got "
            f"{tuple(gate_up.shape)} and {tuple(B.shape)}"
        )
    if gate_up.dtype != torch.bfloat16 or B.dtype != torch.float8_e4m3fn:
        raise TypeError("gfx950 SwiGLU decode GEMM takes BF16 rows and an E4M3 weight")
    if B_scales.dtype != torch.float32 or tuple(B_scales.shape) != (
        triton.cdiv(n, 128),
        k // GROUP_K,
    ):
        raise ValueError(
            f"B_scales must be FP32 {(triton.cdiv(n, 128), k // GROUP_K)}, got "
            f"{B_scales.dtype} {tuple(B_scales.shape)}"
        )
    for name, tensor in (("gate_up", gate_up), ("B", B)):
        if (
            tensor.stride(1) != 1
            or tensor.stride(0) * tensor.element_size() % 16
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"gfx950 SwiGLU decode GEMM requires {name} with unit inner stride "
                "and 16-byte aligned rows"
            )
    return m, n, k


def launch_gluon_swiglu_mm_fp8_blockscale_decode_gfx950(
    gate_up: torch.Tensor,
    B: torch.Tensor,
    B_scales: torch.Tensor,
    *,
    activation: SwiGLU,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """``silu_and_mul(gate_up) @ B.T`` with the activation quantized in the
    GEMM's prologue: bitwise ``silu_and_mul`` (BF16 output) followed by this
    GEMM taking those BF16 rows (``launch_gluon_mm_fp8_blockscale_decode_gfx950``
    without ``A_scales``), one launch less.

    Args:
        gate_up: ``[M, 2K]`` BF16 rows, the gate's K columns then the up's,
            unit inner stride and 16-byte aligned rows.
        B: E4M3 weight ``[N, K]`` with unit inner stride and 16-byte aligned
            rows; ``K`` is a multiple of 128.
        B_scales: Its FP32 ``[ceil(N/128), K/128]`` block scales.
        activation: The SwiGLU (its clamp limit, or None).
        out: Optional ``[M, N]`` BF16 output with unit inner stride.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    m, n, k = _check_swiglu_operands(gate_up, B, B_scales)
    if not supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950(m, n, k):
        raise ValueError(f"gfx950 SwiGLU decode GEMM does not cover M={m} N={n} K={k}")
    if out is None:
        out = torch.empty((m, n), device=gate_up.device, dtype=torch.bfloat16)
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != torch.bfloat16
        or out.device != gate_up.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            "gfx950 SwiGLU decode GEMM out must be a BF16 [M, N] with unit inner stride"
        )
    config = _choose_config(m, n, k, True)
    # The quantizing form never splits K, so no counters or partials.
    _issue(
        gate_up,
        B,
        None,
        B_scales,
        out,
        out,
        out,
        config,
        _bucket(m),
        activation=activation,
        compile_only=False,
    )
    return out


def warm_gluon_swiglu_mm_fp8_blockscale_decode_gfx950(
    B: torch.Tensor, B_scales: torch.Tensor, activation: SwiGLU
) -> None:
    """Compile, without launching, every row bucket's SwiGLU binary for
    weight ``B`` (``launch_gluon_swiglu_mm_fp8_blockscale_decode_gfx950``),
    as ``warm_gluon_mm_fp8_blockscale_decode_gfx950`` does for the other
    forms."""
    N, K = B.shape
    gate_up = torch.empty((1, 2 * K), dtype=torch.bfloat16, device=B.device)
    out = torch.empty((1, N), dtype=torch.bfloat16, device=B.device)
    for bucket in M_BUCKETS:
        if not supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950(bucket, N, K):
            continue
        _issue(
            gate_up,
            B,
            None,
            B_scales,
            out,
            out,
            out,
            _choose_config(bucket, N, K, True),
            bucket,
            activation=activation,
            compile_only=True,
        )


__all__ = [
    "M_BUCKETS",
    "SwiGLU",
    "supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950",
    "launch_gluon_swiglu_mm_fp8_blockscale_decode_gfx950",
    "warm_gluon_swiglu_mm_fp8_blockscale_decode_gfx950",
    "warm_gluon_mm_fp8_blockscale_decode_gfx950",
    "gluon_mm_fp8_blockscale_decode_num_counters_gfx950",
    "gluon_mm_fp8_blockscale_decode_quantizes_gfx950",
    "launch_gluon_mm_fp8_blockscale_decode_gfx950",
    "prefers_gluon_mm_fp8_blockscale_decode_gfx950",
    "supports_gluon_mm_fp8_blockscale_decode_gfx950",
]
