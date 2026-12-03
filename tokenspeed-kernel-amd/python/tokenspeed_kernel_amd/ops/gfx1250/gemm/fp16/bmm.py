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

"""Batched 128-deep BF16 GEMM for gfx1250: the absorbed MLA query projection."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

from .mm import _WARP_BASES_4, _WARP_BASES_N4

# The whole reduction is one 128-deep tile: four 32-deep WMMA steps.
_K = 128


@gluon.jit
def _load_b_operand(
    b_tile, k: gl.constexpr, B_K_CONTIGUOUS: gl.constexpr, layout: gl.constexpr
):
    if B_K_CONTIGUOUS:
        operand = b_tile.slice(k, 32, 1).permute([1, 0]).load(layout=layout)
    else:
        operand = b_tile.slice(k, 32, 0).load(layout=layout)
    return operand


def _bmm_k128_launch_metadata(grid, kernel, args):
    """Report the WMMA work and one read of A and B, one write of out."""
    m, n, k = args["M"], args["N"], args["K"]
    batch = grid[1] // args["N_SPLITS"]
    return {
        "name": kernel.name,
        "flops16": 2 * batch * m * n * k,
        "bytes": batch * (m * k + n * k + m * n) * args["a_ptr"].element_size(),
    }


@gluon.jit(launch_metadata=_bmm_k128_launch_metadata, do_not_specialize=["M"])
def _bmm_k128_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bn,
    stride_bk,
    stride_ob,
    stride_om,
    K: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    N_SPLITS: gl.constexpr,
    B_K_CONTIGUOUS: gl.constexpr,
    WARP_BASES: gl.constexpr,
):
    """``out[b] = A[b] @ B[b].T`` for one batch entry's BLOCK_M rows and one
    of its N_SPLITS column ranges.

    The A tile loads once and its operands stay in registers while the
    range's BLOCK_N-row blocks of B stream through two LDS buffers. Each
    output block is staged in LDS and written by one TDM store: the rows of a
    strided output are short, and per-lane stores of WMMA tiles split them
    into many small writes. Rows past M load as zero and the stores clip them.
    """
    gl.static_assert(K == 128, "one 128-deep K tile")
    off_m = gl.program_id(0) * BLOCK_M
    batch = (gl.program_id(1) // N_SPLITS).to(gl.int64)
    NUM_BLOCKS: gl.constexpr = N // BLOCK_N // N_SPLITS
    first_n = (gl.program_id(1) % N_SPLITS) * (NUM_BLOCKS * BLOCK_N)

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BLOCK_M, K], [1, 0]
    )
    shared_out: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_N, 8]], [BLOCK_M, BLOCK_N], [1, 0]
    )
    a_smem = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, K], shared_a)
    out_smem = gl.allocate_shared_memory(
        out_ptr.dtype.element_ty, [2, BLOCK_M, BLOCK_N], shared_out
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + batch * stride_ab + off_m.to(gl.int64) * stride_am,
        shape=(M - off_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, K),
        layout=shared_a,
    )
    if B_K_CONTIGUOUS:
        shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[K, 8]], [BLOCK_N, K], [1, 0]
        )
        b_smem = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [2, BLOCK_N, K], shared_b
        )
        b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=b_ptr + batch * stride_bb + first_n * stride_bn,
            shape=(NUM_BLOCKS * BLOCK_N, K),
            strides=(stride_bn, 1),
            block_shape=(BLOCK_N, K),
            layout=shared_b,
        )
    else:
        # ds_load_tr reads WMMA B operands straight from N-contiguous rows.
        shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[BLOCK_N, 8]], [K, BLOCK_N], [1, 0]
        )
        b_smem = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [2, K, BLOCK_N], shared_b
        )
        b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=b_ptr + batch * stride_bb + first_n,
            shape=(K, NUM_BLOCKS * BLOCK_N),
            strides=(stride_bk, 1),
            block_shape=(K, BLOCK_N),
            layout=shared_b,
        )
    out_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=out_ptr + batch * stride_ob + off_m.to(gl.int64) * stride_om + first_n,
        shape=(M - off_m, NUM_BLOCKS * BLOCK_N),
        strides=(stride_om, 1),
        block_shape=(BLOCK_M, BLOCK_N),
        layout=shared_out,
    )

    gl.amd.cdna5.tdm.async_load(a_desc, [0, 0], a_smem)
    gl.amd.cdna5.tdm.async_load(b_desc, [0, 0], b_smem.index(0))
    gl.amd.cdna5.tdm.async_wait(0)
    a0 = a_smem.slice(0, 32, 1).load(layout=dot_a)
    a1 = a_smem.slice(32, 32, 1).load(layout=dot_a)
    a2 = a_smem.slice(64, 32, 1).load(layout=dot_a)
    a3 = a_smem.slice(96, 32, 1).load(layout=dot_a)
    for block in gl.static_range(NUM_BLOCKS):
        if block > 0:
            # Tensor ops retire in order, so block's B load landing also means
            # the store issued before it (block - 2's) has left its buffer.
            gl.amd.cdna5.tdm.async_wait(1)
            gl.barrier()
        if block + 1 < NUM_BLOCKS:
            next_n = (block + 1) * BLOCK_N
            if B_K_CONTIGUOUS:
                next_offsets = [next_n, 0]
            else:
                next_offsets = [0, next_n]
            gl.amd.cdna5.tdm.async_load(
                b_desc, next_offsets, b_smem.index((block + 1) % 2)
            )
        b_tile = b_smem.index(block % 2)
        acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
        acc = gl.amd.cdna5.wmma(
            a0, _load_b_operand(b_tile, 0, B_K_CONTIGUOUS, dot_b), acc
        )
        acc = gl.amd.cdna5.wmma(
            a1, _load_b_operand(b_tile, 32, B_K_CONTIGUOUS, dot_b), acc
        )
        acc = gl.amd.cdna5.wmma(
            a2, _load_b_operand(b_tile, 64, B_K_CONTIGUOUS, dot_b), acc
        )
        acc = gl.amd.cdna5.wmma(
            a3, _load_b_operand(b_tile, 96, B_K_CONTIGUOUS, dot_b), acc
        )
        out_tile = out_smem.index(block % 2)
        out_tile.store(acc.to(out_ptr.dtype.element_ty))
        gl.barrier()
        gl.amd.cdna5.tdm.async_store(out_desc, [0, block * BLOCK_N], out_tile)
    gl.amd.cdna5.tdm.async_wait(0)


def _bmm_k128_tiles(
    m: int,
) -> tuple[int, int, tuple[tuple[int, int], ...], int]:
    """Return ``(block_m, block_n, warp_bases, n_splits)`` for ``m`` rows of a
    512-column output.

    Up to 768 rows, each program takes one or two 64-column blocks, so every
    batch entry spreads over four to eight programs. Longer prefills take
    128-row blocks, split into two column ranges until about 6144 rows, where
    one range per row block already fills the CUs.
    """
    if m <= 64:
        return 16, 64, _WARP_BASES_N4, 8
    if m <= 128:
        return 64, 64, _WARP_BASES_4, 8
    if m <= 768:
        return 32, 64, _WARP_BASES_4, 4
    if m < 2048:
        return 128, 128, _WARP_BASES_4, 2
    return 128, 64, _WARP_BASES_4, 2 if m < 6144 else 1


def supports_gluon_bmm_a16w16_k128_gfx1250(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor | None
) -> bool:
    """Return whether ``gluon_bmm_a16w16_k128_gfx1250`` takes these operands.

    A is BF16 ``[batch, M, 128]`` with a unit inner stride, B is BF16
    ``[batch, 512, 128]`` with a unit stride along either dim, and ``out``,
    when given, is BF16 ``[batch, M, 512]`` with a unit inner stride. The TDM
    descriptors need 16-byte aligned bases and strides.
    """

    def tdm_ready(t: torch.Tensor, unit_dim: int) -> bool:
        return (
            t.is_cuda
            and t.device == A.device
            and t.stride(unit_dim) == 1
            and t.data_ptr() % 16 == 0
            and all(t.stride(d) % 8 == 0 for d in range(3) if d != unit_dim)
        )

    if A.ndim != 3 or B.ndim != 3 or A.dtype != torch.bfloat16 or B.dtype != A.dtype:
        return False
    batch, m, k = A.shape
    if k != _K or tuple(B.shape) != (batch, 512, _K):
        return False
    if out is not None and (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (batch, m, 512)
        or not tdm_ready(out, 2)
    ):
        return False
    return tdm_ready(A, 2) and (tdm_ready(B, 2) or tdm_ready(B, 1))


def _launch_bmm_k128(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    block_m: int,
    block_n: int,
    warp_bases: tuple[tuple[int, int], ...],
    n_splits: int,
) -> None:
    batch, m, k = A.shape
    n = B.shape[1]
    _bmm_k128_kernel[(triton.cdiv(m, block_m), batch * n_splits)](
        A,
        B,
        out,
        m,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        K=k,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        N_SPLITS=n_splits,
        B_K_CONTIGUOUS=B.stride(2) == 1,
        WARP_BASES=warp_bases,
        num_warps=1 << len(warp_bases),
        num_stages=1,
        waves_per_eu=0,
    )


def gluon_bmm_a16w16_k128_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``out[b] = A[b] @ B[b].T`` for 128-deep BF16 products.

    It serves the absorbed MLA query projection: ``A`` is ``q_nope`` viewed
    head-major, ``B`` the transposed ``w_kc`` in either storage order and
    ``out`` the latent columns of the absorbed query. The operands keep their
    strides; see ``supports_gluon_bmm_a16w16_k128_gfx1250``.

    Returns:
        The BF16 ``[batch, M, 512]`` product, in ``out`` when supplied.
    """
    if not supports_gluon_bmm_a16w16_k128_gfx1250(A, B, out):
        raise ValueError(
            "the K=128 BMM takes BF16 A [batch, M, 128] with a unit inner "
            "stride, B [batch, 512, 128] with a unit stride and a BF16 "
            "[batch, M, 512] out with a unit inner stride, 16-byte aligned"
        )
    batch, m, _ = A.shape
    if out is None:
        out = A.new_empty((batch, m, B.shape[1]))
    if m:
        _launch_bmm_k128(A, B, out, *_bmm_k128_tiles(m))
    return out


__all__ = [
    "gluon_bmm_a16w16_k128_gfx1250",
    "supports_gluon_bmm_a16w16_k128_gfx1250",
]
