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

"""Persistent direct-to-LDS dense16 GEMM on gfx950 for wide weights.

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous, for a weight
much wider than the GPU has CUs (an LM head) and one row tile of activations
(at most ``BLOCK_M`` rows). One program per CU owns a balanced, contiguous
range of weight rows (output columns, split in 16-column units) and walks it
in ``BLOCK_M x BLOCK_N`` tiles over all of K:

* both operands go global -> LDS through buffer descriptors, the weight
  non-temporal (it is read once); the K tiles of all the program's column
  tiles form one sequence through a ring of ``NUM_STAGES`` LDS buffers, so
  the next tile's loads are in flight while the current one finishes and
  the launch pays its prologue once; a partial last tile reads only its real
  columns (the rest fall outside the weight descriptor);
* program ``p`` starts its K order at K tile ``p mod K_TILES`` and wraps, so
  that the programs do not all read one K slice of the shared activation at
  once;
* the first tile's output stays in registers until the program's weight
  stream ends: an output store issued while the CU still streams the weight
  costs far more than its bytes (measured on MI350X: 15-35 us per mid-stream
  tile store of a 128-row LM head, 6 us at the end).

A program's K order depends only on the program, which the weight shape and
the CU count fix, so a row's bits depend only on that row and the weight.

The package does not register it for automatic selection: on the Qwen4 LM
head (248320 x 2048) it is 3-6% faster than hipBLASLt at 65-128 rows in the
cold-cache harness that clears the caches with a 512 MB memset, but 3-5%
slower with a read-only flush and 7-12% slower in the server (224-254 us
against 200-235), where the caches hold clean lines. The ops README records
the measurements.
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
    "compile_gluon_mm_a16w16_persistent_gfx950",
    "gluon_mm_a16w16_persistent_gfx950",
    "launch_gluon_mm_a16w16_persistent_gfx950",
    "supports_gluon_mm_a16w16_persistent_gfx950",
]

_ALIGN = gl.constexpr(16)
# K depth of one MFMA (v_mfma_f32_16x16x32_bf16): the local-prefetch step.
_K_STEP = gl.constexpr(32)
# Output columns of the balanced split: one MFMA N tile.
_UNIT = gl.constexpr(16)


def _persistent_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["a_ptr"].element_size()
    programs = args["NUM_PROGRAMS"]
    units = triton.cdiv(n, _UNIT.value)
    tiles = programs * triton.cdiv(
        triton.cdiv(units, programs) * _UNIT.value, args["BLOCK_N"]
    )
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # The weight once, the activation once a column tile (from L2), the
        # output once.
        "bytes": (tiles * m * k + n * k + m * n) * elem,
    }


@gluon.jit
def _load_step(
    smem_a,
    smem_b,
    a_desc,
    b_desc,
    a_offs,
    b_offs,
    slot,
    step,
    k_first,
    K_TILES: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K: gl.constexpr,
):
    """Request K step ``step`` of the program's sequence (column tile
    ``step // K_TILES``) into LDS buffer ``slot`` as one commit group."""
    tile = step // K_TILES
    k0 = ((step % K_TILES + k_first) % K_TILES) * BLOCK_K
    buffer.load_to_shared(smem_a.index(slot), a_desc, a_offs, soffset=k0)
    buffer.load_to_shared(
        smem_b.index(slot),
        b_desc,
        b_offs,
        soffset=tile * (BLOCK_N * K) + k0,
        cache_policy=cdna4.CachePolicy(nontemporal=True),
    )
    async_copy.commit_group()


@gluon.jit
def _store_tile(c_ptr, out, col, ncols, M, N: gl.constexpr, mfma: gl.constexpr):
    """Store one ``BLOCK_M x BLOCK_N`` BF16 tile at output column ``col``,
    masking rows past M and the tile's columns from ``ncols`` on."""
    BLOCK_M: gl.constexpr = out.shape[0]
    BLOCK_N: gl.constexpr = out.shape[1]
    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    cdna4.buffer_store(
        ptr=gl.multiple_of(c_ptr + col, _ALIGN),
        offsets=offs_m[:, None] * N + offs_n[None, :],
        stored_value=out,
        mask=(offs_m < M)[:, None] & (offs_n < ncols)[None, :],
    )


@gluon.jit(
    launch_metadata=_persistent_launch_metadata,
    # The activation pointer stays specialized: its 16-byte alignment (the
    # launcher checks it) is what lets its copies be direct-to-LDS.
    do_not_specialize=("M", "b_ptr", "c_ptr"),
)
def gluon_mm_a16w16_persistent_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_PROGRAMS: gl.constexpr,
):
    """Program ``p`` computes output columns ``[c0, c1)`` for all M rows,
    ``c0 = (p * U // P) * 16``, ``U = cdiv(N, 16)``, ``P = NUM_PROGRAMS``;
    see the module docstring."""
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(K % BLOCK_K == 0, "whole K tiles")
    K_TILES: gl.constexpr = K // BLOCK_K
    K_STEPS: gl.constexpr = BLOCK_K // _K_STEP
    gl.static_assert(K_STEPS >= 2 and K_TILES > NUM_STAGES)
    ELEM_BYTES: gl.constexpr = a_ptr.dtype.element_ty.primitive_bitwidth // 8
    UNITS: gl.constexpr = (N + _UNIT - 1) // _UNIT

    pid = gl.program_id(axis=0)
    col0 = (pid * UNITS // NUM_PROGRAMS) * _UNIT
    ncols = gl.minimum(((pid + 1) * UNITS // NUM_PROGRAMS) * _UNIT, N) - col0
    tiles = gl.cdiv(ncols, BLOCK_N)
    last_step = tiles * K_TILES - 1
    k_first = pid % K_TILES

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, is_k_contig=True
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b, [BLOCK_K, BLOCK_N], b_ptr.dtype.element_ty, is_k_contig=True
    )
    load_a: gl.constexpr = _direct_load_layout(shared_a, NUM_WARPS)
    load_b: gl.constexpr = _direct_load_layout(shared_b, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BLOCK_N], shared_b
    )

    # Rows past M and columns past the program's range fall outside the
    # descriptors and read zero. The weight base advances once per program in
    # int64; offsets inside a program's range stay int32 (the launcher
    # checks that the range's bytes fit).
    a_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(a_ptr, _ALIGN), gl.minimum(M, BLOCK_M) * (K * ELEM_BYTES)
    )
    b_desc = buffer.make_buffer_descriptor(
        gl.multiple_of(b_ptr + col0.to(gl.int64) * K, _ALIGN),
        ncols * (K * ELEM_BYTES),
    )
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    a_offs = offs_am[:, None] * K + offs_ak[None, :]
    b_offs = offs_bn[None, :] * K + offs_bk[:, None]

    for s in gl.static_range(NUM_STAGES):
        _load_step(
            smem_a,
            smem_b,
            a_desc,
            b_desc,
            a_offs,
            b_offs,
            s,
            gl.minimum(s, last_step),
            k_first,
            K_TILES,
            BLOCK_N,
            BLOCK_K,
            K,
        )
    async_copy.wait_group(NUM_STAGES - 1)
    gl.barrier()
    a = smem_a.index(0).slice(0, _K_STEP, dim=1).load(dot_a)
    b = smem_b.index(0).slice(0, _K_STEP, dim=0).load(dot_b)

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    first = gl.zeros((BLOCK_M, BLOCK_N), c_ptr.dtype.element_ty, mfma)
    for j in range(tiles):
        for t in range(K_TILES):
            step = j * K_TILES + t
            slot = step % NUM_STAGES
            # K steps 0..K_STEPS-2 of this K tile, each reading the next
            # step's operands.
            for jj in gl.static_range(K_STEPS - 1):
                a_next = smem_a.index(slot).slice((jj + 1) * _K_STEP, _K_STEP, dim=1)
                b_next = smem_b.index(slot).slice((jj + 1) * _K_STEP, _K_STEP, dim=0)
                a_next = a_next.load(dot_a)
                b_next = b_next.load(dot_b)
                acc = cdna4.mfma(a, b, acc)
                a = a_next
                b = b_next
            # Every wave holds the last K step of this K tile: its buffer
            # takes the step NUM_STAGES ahead, which may belong to the next
            # column tile. Past the program's last step the loads repeat it
            # into a buffer nothing reads again.
            gl.barrier()
            _load_step(
                smem_a,
                smem_b,
                a_desc,
                b_desc,
                a_offs,
                b_offs,
                slot,
                gl.minimum(step + NUM_STAGES, last_step),
                k_first,
                K_TILES,
                BLOCK_N,
                BLOCK_K,
                K,
            )
            async_copy.wait_group(NUM_STAGES - 1)
            gl.barrier()
            slot_next = (step + 1) % NUM_STAGES
            a_next = smem_a.index(slot_next).slice(0, _K_STEP, dim=1).load(dot_a)
            b_next = smem_b.index(slot_next).slice(0, _K_STEP, dim=0).load(dot_b)
            acc = cdna4.mfma(a, b, acc)
            a = a_next
            b = b_next
        out = acc.to(c_ptr.dtype.element_ty)
        if j == 0:
            first = out
        else:
            _store_tile(c_ptr, out, col0 + j * BLOCK_N, ncols - j * BLOCK_N, M, N, mfma)
        acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    async_copy.wait_group(0)
    _store_tile(c_ptr, first, col0, ncols, M, N, mfma)


class _PersistentConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_programs: int


# Output columns of a column tile and K depth of an LDS stage: the measured
# best for a 128-row LM head (128 x 256 x 64, three stages); 256-wide tiles
# halve the activation re-reads of 128-wide ones, 32-deep K tiles pay the
# per-tile barriers twice as often (1.4x slower).
_BLOCK_N = 256
_BLOCK_K = 64
# Row tiles the kernel takes: the activation rows of one program.
_MIN_BLOCK_M = 64
_MAX_BLOCK_M = 128
# LDS a program may stage operands in, of the 160 KB per CU.
_STAGED_BYTES = 152 * 1024


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _config(M: int, N: int, K: int, cus: int) -> _PersistentConfig:
    block_m = min(max(_MIN_BLOCK_M, triton.next_power_of_2(M)), _MAX_BLOCK_M)
    # Padded LDS rows: 16 elements every 512.
    stage = (block_m + _BLOCK_N) * _BLOCK_K * 2 * 33 // 32
    num_stages = min(3, _STAGED_BYTES // stage, K // _BLOCK_K - 1)
    programs = min(cus, triton.cdiv(N, _UNIT.value))
    return _PersistentConfig(block_m, _BLOCK_N, _BLOCK_K, num_stages, programs)


def supports_gluon_mm_a16w16_persistent_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the persistent wide-weight GEMM can run this problem.

    Args:
        M: Activation rows.
        N: Weight rows (output columns).
        K: Inner dimension.

    Returns:
        True for 1 to 128 rows (one row tile), N a multiple of 8 (16-byte
        aligned output rows) and K a multiple of 64 with more 64-deep K
        tiles than LDS stages.
    """
    return (
        1 <= M <= _MAX_BLOCK_M
        and N >= _UNIT.value
        and N % 8 == 0
        and K % _BLOCK_K == 0
        and K // _BLOCK_K > 3
    )


def _options(M: int, N: int, K: int, device_index: int) -> dict:
    config = _config(M, N, K, _num_cus(device_index))
    return dict(
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        WARPS_M=2,
        WARPS_N=2,
        NUM_STAGES=config.num_stages,
        NUM_PROGRAMS=config.num_programs,
        num_warps=4,
        schedule_hint="mfma-schedule",
    )


def _check_operands(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    if A.ndim != 2 or B.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"persistent GEMM expects 2-D operands, got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"persistent GEMM expects [M, K] x [N, K] -> [M, N], got "
            f"{tuple(A.shape)} {tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"persistent GEMM expects BF16 tensors, got {A.dtype} {B.dtype} {out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError("persistent GEMM expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError("persistent GEMM expects contiguous tensors")
    for name, tensor in (("activation", A), ("weight", B), ("output", out)):
        if tensor.data_ptr() % _ALIGN.value:
            raise ValueError(
                f"persistent GEMM needs a {_ALIGN.value}-byte aligned {name}"
            )
    if not supports_gluon_mm_a16w16_persistent_gfx950(M, N, K):
        raise ValueError(f"persistent GEMM does not take M={M}, N={N}, K={K}")
    # In-program offsets are int32 bytes: a program's weight range from its
    # int64 base, and the output from the tile's column (M x N elements).
    config = _config(M, N, K, _num_cus(A.device.index))
    per_program = triton.cdiv(triton.cdiv(N, _UNIT.value), config.num_programs)
    if per_program * _UNIT.value * K * 2 >= 2**31 or M * N * 2 >= 2**31:
        raise ValueError(f"persistent GEMM offsets overflow int32 at N={N}, K={K}")


def compile_gluon_mm_a16w16_persistent_gfx950(B: torch.Tensor, M: int) -> None:
    """Compile, without launching, the binary that serves ``M`` rows.

    One binary serves each row tile (64 or 128 rows) of a weight shape: M is
    a runtime argument.

    Args:
        B: Contiguous ``[N, K]`` BF16 weight on a GPU.
        M: A row count the binary serves.
    """
    N, K = B.shape
    A = torch.empty((M, K), dtype=B.dtype, device=B.device)
    out = torch.empty((M, N), dtype=B.dtype, device=B.device)
    _check_operands(A, B, out)
    compile_ahead(
        gluon_mm_a16w16_persistent_gfx950,
        A,
        B,
        out,
        M,
        **_options(M, N, K, B.device.index),
    )


def launch_gluon_mm_a16w16_persistent_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` with one persistent program per CU.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation, 16-byte aligned, at most
            128 rows.
        B: Contiguous ``[N, K]`` BF16 weight on ``A``'s device, 16-byte
            aligned; ``supports_gluon_mm_a16w16_persistent_gfx950(M, N, K)``
            must hold.
        out: Contiguous ``[M, N]`` BF16 destination, 16-byte aligned, or None
            to allocate one.

    Returns:
        ``[M, N]`` BF16 product. A row's bits depend only on that row and the
        weight.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"persistent GEMM expects 2-D operands, got {A.shape} {B.shape}"
        )
    M, K = A.shape
    N = B.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    _check_operands(A, B, out)
    options = _options(M, N, K, A.device.index)
    gluon_mm_a16w16_persistent_gfx950[(options["NUM_PROGRAMS"],)](
        A, B, out, M, **options
    )
    return out
