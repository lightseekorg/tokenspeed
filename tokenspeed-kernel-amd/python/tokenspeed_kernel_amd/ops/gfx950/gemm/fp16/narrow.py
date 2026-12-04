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

"""Split-K dense16 GEMM on gfx950 for narrow weights with a long K.

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous, for a weight
of a few hundred rows and a long reduction (the hyper-connection down
projection, ``264 x 8192``), where the activation is the traffic. A program
holds every output column of its rows, so each activation element is read
once, and the reduction splits into ``SPLIT_K`` chunks so that row tiles
times chunks fill the CUs.

* Program ``pid`` computes rows ``[r * BLOCK_M, (r + 1) * BLOCK_M)`` of K
  chunk ``s`` (``r = pid // SPLIT_K``, ``s = pid % SPLIT_K``) over all N
  columns, held as a power-of-two ``N_MAIN`` part and a ``N_TAIL`` part (264
  columns run as 256 + 32, the last 24 reading zero weight rows), both fed
  from one activation tile, and writes FP32 partial sums. Both operands go
  global -> LDS through buffer descriptors: the activation from HBM
  ``A_STAGES`` K tiles ahead, the weight chunk (which every row tile of the
  split reads, from L2) ``B_STAGES`` ahead.
* A second launch adds the ``SPLIT_K`` partials of each output in split
  order and rounds once to BF16.

``SPLIT_K`` and the K order inside a chunk are fixed per weight shape, so a
row's bits depend only on that row and the weight.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.direct import _direct_load_layout

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy
buffer = cdna4.buffer

__all__ = [
    "compile_gluon_mm_a16w16_narrow_gfx950",
    "gluon_mm_a16w16_narrow_gfx950",
    "gluon_mm_a16w16_narrow_reduce_gfx950",
    "launch_gluon_mm_a16w16_narrow_gfx950",
    "measured_rows_gluon_mm_a16w16_narrow_gfx950",
    "prefers_gluon_mm_a16w16_narrow_gfx950",
    "supports_gluon_mm_a16w16_narrow_gfx950",
]

_ALIGN = gl.constexpr(16)
# K depth of one MFMA (v_mfma_f32_16x16x32_bf16): the local-prefetch step.
_K_STEP = gl.constexpr(32)
_NUM_WARPS = 4


def _narrow_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # The activation once, the weight once a row tile (from L2), the FP32
        # partials once.
        "bytes": 2 * m * k
        + 2 * triton.cdiv(m, args["BLOCK_M"]) * n * k
        + 4 * args["SPLIT_K"] * m * (args["N_MAIN"] + args["N_TAIL"]),
    }


def _narrow_reduce_launch_metadata(grid, kernel, args):
    m, n = args["M"], args["N"]
    return {
        "name": f"{kernel.name} [M={m}, N={n}]",
        "bytes": 4 * args["SPLIT_K"] * m * args["NP"] + 2 * m * n,
    }


@gluon.jit
def _load_a_tile(smem_a, a_desc, a_offs, slot, k0):
    buffer.load_to_shared(smem_a.index(slot), a_desc, a_offs, soffset=k0)
    async_copy.commit_group()


@gluon.jit
def _load_b_tile(
    smem_b, smem_t, b_desc, t_desc, b_offs, t_offs, slot, k0, HAS_TAIL: gl.constexpr
):
    buffer.load_to_shared(smem_b.index(slot), b_desc, b_offs, soffset=k0)
    if HAS_TAIL:
        buffer.load_to_shared(smem_t.index(slot), t_desc, t_offs, soffset=k0)
    async_copy.commit_group()


@gluon.jit(
    launch_metadata=_narrow_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_mm_a16w16_narrow_gfx950(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    N_MAIN: gl.constexpr,
    N_TAIL: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    A_STAGES: gl.constexpr,
    B_STAGES: gl.constexpr,
):
    """FP32 partials ``P[s, m, :N_MAIN + N_TAIL]`` of K chunk ``s``; see the
    module docstring."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    HAS_TAIL: gl.constexpr = N_TAIL > 0
    NP: gl.constexpr = N_MAIN + N_TAIL
    K_CHUNK: gl.constexpr = K // SPLIT_K
    gl.static_assert(K_CHUNK % BLOCK_K == 0, "whole K tiles per split")
    K_TILES: gl.constexpr = K_CHUNK // BLOCK_K
    K_STEPS: gl.constexpr = BLOCK_K // _K_STEP
    gl.static_assert(K_STEPS >= 2 and K_TILES > A_STAGES and A_STAGES >= B_STAGES)
    ELEM_BYTES: gl.constexpr = a_ptr.dtype.element_ty.primitive_bitwidth // 8
    gl.static_assert(
        BLOCK_M * K * ELEM_BYTES < 2**31 and NP * K * ELEM_BYTES < 2**31,
        "tile byte offsets must fit int32",
    )

    pid = gl.program_id(axis=0)
    split = pid % SPLIT_K
    row0 = (pid // SPLIT_K) * BLOCK_M
    k_lo = split * K_CHUNK

    # Each wave owns BLOCK_M / 4 rows of every column.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, is_k_contig=True
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b, [BLOCK_K, N_MAIN], b_ptr.dtype.element_ty, is_k_contig=True
    )
    load_a: gl.constexpr = _direct_load_layout(shared_a, NUM_WARPS)
    load_b: gl.constexpr = _direct_load_layout(shared_b, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [A_STAGES, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [B_STAGES, BLOCK_K, N_MAIN], shared_b
    )
    # Rows past M and weight rows past N fall outside the descriptors and
    # read zero. The row tile's base advances in int64.
    a_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _ALIGN),
        gl.minimum(M - row0, BLOCK_M) * (K * ELEM_BYTES),
    )
    b_desc = buffer.make_buffer_descriptor(
        b_ptr, gl.minimum(N, N_MAIN) * (K * ELEM_BYTES)
    )
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, N_MAIN, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    a_offs = offs_am[:, None] * K + offs_ak[None, :]
    b_offs = offs_bn[None, :] * K + offs_bk[:, None]
    if HAS_TAIL:
        shared_t: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
            dot_b, [BLOCK_K, N_TAIL], b_ptr.dtype.element_ty, is_k_contig=True
        )
        load_t: gl.constexpr = _direct_load_layout(shared_t, NUM_WARPS)
        smem_t = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [B_STAGES, BLOCK_K, N_TAIL], shared_t
        )
        t_desc = buffer.make_buffer_descriptor(
            b_ptr + N_MAIN * K, (N - N_MAIN) * (K * ELEM_BYTES)
        )
        offs_tn = gl.arange(0, N_TAIL, gl.SliceLayout(0, load_t))
        offs_tk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_t))
        t_offs = offs_tn[None, :] * K + offs_tk[:, None]
    else:
        smem_t = smem_b
        t_desc = b_desc
        t_offs = b_offs

    # One commit group per operand per K tile, issued in the steady-state
    # order (activation tile t + A_STAGES, then weight tile t + B_STAGES), so
    # that waiting for weight tile t + 1 with the 2 * B_STAGES - 2 groups
    # issued after it outstanding also covers activation tile t + 1, which
    # was issued no later, and nothing after it.
    for s in gl.static_range(A_STAGES - B_STAGES):
        _load_a_tile(smem_a, a_desc, a_offs, s, k_lo + s * BLOCK_K)
    for s in gl.static_range(B_STAGES):
        _load_a_tile(
            smem_a,
            a_desc,
            a_offs,
            A_STAGES - B_STAGES + s,
            k_lo + (A_STAGES - B_STAGES + s) * BLOCK_K,
        )
        _load_b_tile(
            smem_b,
            smem_t,
            b_desc,
            t_desc,
            b_offs,
            t_offs,
            s,
            k_lo + s * BLOCK_K,
            HAS_TAIL,
        )
    async_copy.wait_group(2 * B_STAGES - 2)
    gl.barrier()
    a = smem_a.index(0).slice(0, _K_STEP, dim=1).load(dot_a)
    b = smem_b.index(0).slice(0, _K_STEP, dim=0).load(dot_b)
    acc = gl.zeros((BLOCK_M, N_MAIN), gl.float32, mfma)
    if HAS_TAIL:
        bt = smem_t.index(0).slice(0, _K_STEP, dim=0).load(dot_b)
        acc_t = gl.zeros((BLOCK_M, N_TAIL), gl.float32, mfma)
    for t in range(K_TILES):
        slot_a = t % A_STAGES
        slot_b = t % B_STAGES
        for j in gl.static_range(K_STEPS - 1):
            a_next = (
                smem_a.index(slot_a)
                .slice((j + 1) * _K_STEP, _K_STEP, dim=1)
                .load(dot_a)
            )
            b_next = (
                smem_b.index(slot_b)
                .slice((j + 1) * _K_STEP, _K_STEP, dim=0)
                .load(dot_b)
            )
            acc = cdna4.mfma(a, b, acc)
            if HAS_TAIL:
                bt_next = (
                    smem_t.index(slot_b)
                    .slice((j + 1) * _K_STEP, _K_STEP, dim=0)
                    .load(dot_b)
                )
                acc_t = cdna4.mfma(a, bt, acc_t)
                bt = bt_next
            a = a_next
            b = b_next
        # Every wave holds the last K step of tile t: its buffers take the
        # tiles A_STAGES and B_STAGES ahead (past the end the loads repeat
        # the last tile into buffers nothing reads again).
        gl.barrier()
        _load_a_tile(
            smem_a,
            a_desc,
            a_offs,
            slot_a,
            k_lo + gl.minimum(t + A_STAGES, K_TILES - 1) * BLOCK_K,
        )
        _load_b_tile(
            smem_b,
            smem_t,
            b_desc,
            t_desc,
            b_offs,
            t_offs,
            slot_b,
            k_lo + gl.minimum(t + B_STAGES, K_TILES - 1) * BLOCK_K,
            HAS_TAIL,
        )
        async_copy.wait_group(2 * B_STAGES - 2)
        gl.barrier()
        slot_a = (t + 1) % A_STAGES
        slot_b = (t + 1) % B_STAGES
        a_next = smem_a.index(slot_a).slice(0, _K_STEP, dim=1).load(dot_a)
        b_next = smem_b.index(slot_b).slice(0, _K_STEP, dim=0).load(dot_b)
        acc = cdna4.mfma(a, b, acc)
        if HAS_TAIL:
            bt_next = smem_t.index(slot_b).slice(0, _K_STEP, dim=0).load(dot_b)
            acc_t = cdna4.mfma(a, bt, acc_t)
            bt = bt_next
        a = a_next
        b = b_next
    async_copy.wait_group(0)

    # Partials [SPLIT_K, M, NP]; rows past M are not stored. The split's row
    # block starts at an int64 base; offsets inside stay int32.
    p_base = p_ptr + (split.to(gl.int64) * M + row0) * NP
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, N_MAIN, gl.SliceLayout(0, mfma))
    rows_ok = (offs_cm < M - row0)[:, None]
    cdna4.buffer_store(
        ptr=p_base,
        offsets=offs_cm[:, None] * NP + offs_cn[None, :],
        stored_value=acc,
        mask=rows_ok & (offs_cn < N_MAIN)[None, :],
    )
    if HAS_TAIL:
        offs_tc = gl.arange(0, N_TAIL, gl.SliceLayout(0, mfma))
        cdna4.buffer_store(
            ptr=p_base + N_MAIN,
            offsets=offs_cm[:, None] * NP + offs_tc[None, :],
            stored_value=acc_t,
            mask=rows_ok & (offs_tc < N_TAIL)[None, :],
        )


@gluon.jit(
    launch_metadata=_narrow_reduce_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_mm_a16w16_narrow_reduce_gfx950(
    p_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    NP: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BLOCK_R: gl.constexpr,
    BLOCK_C: gl.constexpr,
):
    """``C[m, n] = sum_s P[s, m, n]`` in split order, rounded once; program
    ``pid`` takes rows ``[pid * BLOCK_R, (pid + 1) * BLOCK_R)``."""
    LANES_C: gl.constexpr = BLOCK_C // 4
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [64 // LANES_C, LANES_C], [gl.num_warps(), 1], [1, 0]
    )
    row0 = gl.program_id(axis=0) * BLOCK_R
    rows = gl.arange(0, BLOCK_R, gl.SliceLayout(1, layout))
    cols = gl.arange(0, BLOCK_C, gl.SliceLayout(0, layout))
    for c0 in gl.static_range(0, N, BLOCK_C):
        mask = (rows < M - row0)[:, None] & ((c0 + cols) < N)[None, :]
        offs = rows[:, None] * NP + (c0 + cols)[None, :]
        total = gl.zeros((BLOCK_R, BLOCK_C), gl.float32, layout)
        for s in gl.static_range(SPLIT_K):
            base = p_ptr + (s * M.to(gl.int64) + row0) * NP
            total += cdna4.buffer_load(
                ptr=base, offsets=offs, mask=mask, other=0.0, cache=".cg"
            )
        cdna4.buffer_store(
            ptr=c_ptr + row0.to(gl.int64) * N,
            offsets=rows[:, None] * N + (c0 + cols)[None, :],
            stored_value=total.to(c_ptr.dtype.element_ty),
            mask=mask,
        )


class _NarrowConfig(NamedTuple):
    block_m: int
    n_main: int
    n_tail: int
    block_k: int
    split_k: int
    a_stages: int
    b_stages: int


# Measured best for the 264 x 8192 hyper-connection projection at 8192 rows
# (MI350X): 128-row tiles, 64-deep K tiles, the activation three tiles ahead
# and the weight two (a single shared ring of two stages measured 74 us,
# separate 3 / 2 rings 72 us, deeper activation rings no faster).
_BLOCK_M = 128
_BLOCK_K = 64
_A_STAGES = 3
_B_STAGES = 2
# Rows of a reduction program; the columns are covered 256 at a time.
_REDUCE_ROWS = 8
_REDUCE_COLS = 256


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _split_n(N: int) -> tuple[int, int]:
    # The padded LDS layout of an MFMA operand needs tiles of 32 columns or
    # more, so a remainder of fewer runs as 32.
    n_main = 1 << (N.bit_length() - 1)
    rest = N - n_main
    return n_main, (max(32, triton.next_power_of_2(rest)) if rest else 0)


def _config(N: int, K: int) -> _NarrowConfig:
    n_main, n_tail = _split_n(N)
    # Four K chunks of 2048 for K = 8192: the split, and so the summation
    # order, is fixed per weight shape.
    split_k = max(1, K // 2048)
    return _NarrowConfig(
        _BLOCK_M, n_main, n_tail, _BLOCK_K, split_k, _A_STAGES, _B_STAGES
    )


def supports_gluon_mm_a16w16_narrow_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the narrow split-K GEMM can run this problem.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True for N from 32 to 288 columns with N a multiple of 8 (one power
        of two plus a tail of at most 32), and K a multiple of 2048 of at
        least 4096 (K chunks of whole 64-deep tiles, more of them than LDS
        stages).
    """
    if not (M >= 1 and 32 <= N and N % 8 == 0 and K % 2048 == 0 and K >= 4096):
        return False
    n_main, n_tail = _split_n(N)
    return n_tail <= 32 and n_main <= 256


# By (N, K): row ranges measured faster than hipBLASLt (torch.mm, default and
# TunableOp-tuned) in cold-cache graph replay on MI350X at every row count
# timed inside the range (two weight placements).
_NARROW_ROWS: dict[tuple[int, int], tuple[int, int]] = {
    # Qwen4-35B-A3B hyper-connection down|inject projection: 0.91 / 0.92 /
    # 0.92x hipBLASLt at 6144 / 7168 / 8192 rows (71.6 / 75.3 / 82.8 us
    # against 78.8 / 82.2 / 90.2, both counting their split-K reductions;
    # in the server 80.0 against 93.7 us at 8192 rows);
    # the row tiles times the four K chunks then fill the CUs in one round.
    # Below 6144 rows (fewer programs than CUs) and from 9216 (a second
    # partial round) hipBLASLt is faster.
    (264, 8192): (6144, 8192),
}


def prefers_gluon_mm_a16w16_narrow_gfx950(M: int, N: int, K: int) -> bool:
    """Whether automatic selection should take the narrow split-K GEMM.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True when ``(N, K)`` has a measured row range holding ``M``.
    """
    rows = _NARROW_ROWS.get((N, K))
    return rows is not None and rows[0] <= M <= rows[1]


def measured_rows_gluon_mm_a16w16_narrow_gfx950(N: int, K: int) -> tuple[int, ...]:
    """One row count inside the measured range of a weight (one binary pair
    serves every row count).

    Args:
        N: Weight rows.
        K: Inner dimension.

    Returns:
        A row count to compile for; empty when the weight has none.
    """
    rows = _NARROW_ROWS.get((N, K))
    return () if rows is None else (rows[0],)


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    if A.ndim != 2 or B.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"narrow GEMM expects 2-D operands, got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"narrow GEMM expects [M, K] x [N, K] -> [M, N], got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"narrow GEMM expects BF16 tensors, got {A.dtype} {B.dtype} {out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError("narrow GEMM expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError("narrow GEMM expects contiguous tensors")
    if A.data_ptr() % _ALIGN.value:
        raise ValueError(f"narrow GEMM needs a {_ALIGN.value}-byte aligned activation")
    if not supports_gluon_mm_a16w16_narrow_gfx950(M, N, K):
        raise ValueError(f"narrow GEMM does not take M={M}, N={N}, K={K}")


def compile_gluon_mm_a16w16_narrow_gfx950(B: torch.Tensor, M: int) -> None:
    """Compile, without launching, the two binaries that serve ``B``.

    M is a runtime argument of both; one pair serves every row count.

    Args:
        B: Contiguous ``[N, K]`` BF16 weight on a GPU.
        M: A row count to compile with.
    """
    N, K = B.shape
    A = torch.empty((M, K), dtype=B.dtype, device=B.device)
    out = torch.empty((M, N), dtype=B.dtype, device=B.device)
    _check_operands(A, B, out)
    config = _config(N, K)
    part = torch.empty(
        (config.split_k, M, config.n_main + config.n_tail),
        dtype=torch.float32,
        device=B.device,
    )
    compile_ahead(
        gluon_mm_a16w16_narrow_gfx950, A, B, part, M, **_options(config, N, K)
    )
    compile_ahead(
        gluon_mm_a16w16_narrow_reduce_gfx950,
        part,
        out,
        M,
        **_reduce_options(config, N),
    )


def _options(config: _NarrowConfig, N: int, K: int) -> dict:
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        N_MAIN=config.n_main,
        N_TAIL=config.n_tail,
        BLOCK_K=config.block_k,
        SPLIT_K=config.split_k,
        A_STAGES=config.a_stages,
        B_STAGES=config.b_stages,
        num_warps=_NUM_WARPS,
        schedule_hint="mfma-schedule",
    )


def _reduce_options(config: _NarrowConfig, N: int) -> dict:
    return dict(
        N=N,
        NP=config.n_main + config.n_tail,
        SPLIT_K=config.split_k,
        BLOCK_R=_REDUCE_ROWS,
        BLOCK_C=_REDUCE_COLS,
        num_warps=_NUM_WARPS,
    )


def launch_gluon_mm_a16w16_narrow_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` for a narrow weight with a split-K pair of launches.

    The FP32 partial sums, ``SPLIT_K x M x (N_MAIN + N_TAIL)``, live in a
    tensor allocated for the call (the caching allocator's, or a captured
    graph's pool).

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device;
            ``supports_gluon_mm_a16w16_narrow_gfx950(M, N, K)`` must hold.
        out: Contiguous ``[M, N]`` BF16 destination, or None to allocate
            one.

    Returns:
        ``[M, N]`` BF16 product; every output adds its K chunks' FP32 sums in
        chunk order and rounds once, so a row's bits depend only on that row
        and the weight.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"narrow GEMM expects 2-D operands, got {A.shape} {B.shape}")
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    config = _config(N, K)
    part = torch.empty(
        (config.split_k, M, config.n_main + config.n_tail),
        dtype=torch.float32,
        device=A.device,
    )
    grid = triton.cdiv(M, config.block_m) * config.split_k
    gluon_mm_a16w16_narrow_gfx950[(grid,)](A, B, part, M, **_options(config, N, K))
    gluon_mm_a16w16_narrow_reduce_gfx950[(triton.cdiv(M, _REDUCE_ROWS),)](
        part, out, M, **_reduce_options(config, N)
    )
    return out
