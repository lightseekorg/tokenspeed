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

"""The absorbing MLA prologue's one-launch Triton write: the query
absorption ``bmm(q_nope, w_kc)`` tiles, then
``apply_rope_mla_set_kv_buffer_triton``'s per-token programs (the query's RoPE
part and the latent row), for decode-sized rows on gfx950."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.embedding.triton import (
    MLARopeSetKVBufferLaunch,
    _mla_rope_set_kv_buffer_lanes,
    _mla_rope_set_kv_buffer_token,
)
from tokenspeed_kernel.warmup import kernel_launcher

# Absorption tiles of the absorbing MLA prologue and the rows it takes: 32x64
# tiles beat 16x16 ones, and the standalone bmm then prologue up to 1024 rows,
# with the same bytes; at 2048 the bmm is faster.
ABSORB_PROLOGUE_BLOCK_M = 32
ABSORB_PROLOGUE_BLOCK_N = 64
ABSORB_PROLOGUE_MAX_TOKENS = 1024


@triton.jit
def _absorb_query_rows(
    A,
    W,
    O,
    tile,
    num_tokens,
    A0: tl.constexpr,
    A1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    HEADS: tl.constexpr,
    K_LO: tl.constexpr,
    K_HI: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Output tile ``tile`` of ``O[t, h] = A[t, h] @ W[h]`` for ``W`` of any
    strides (``W1`` along N, ``W2`` along K): one MFMA chain over K in order,
    the leading power of two ``K_LO`` then the rest ``K_HI`` (192 = 128 + 64),
    rounded to ``A``'s dtype before ``O``'s store converts it."""
    blocks: tl.constexpr = N // BLOCK_N
    m = tile // (HEADS * blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
    h = tile // blocks % HEADS
    n = tile % blocks * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = m[:, None] < num_tokens
    a_row = A + m[:, None].to(tl.int64) * A0 + h * A1
    w_col = W + h * W0 + n[None, :] * W1
    k = tl.arange(0, K_LO)
    a = tl.load(a_row + k[None, :], mask=rows, other=0.0)
    acc = tl.dot(a, tl.load(w_col + k[:, None] * W2))
    if K_HI > 0:
        k_hi = K_LO + tl.arange(0, K_HI)
        a_hi = tl.load(a_row + k_hi[None, :], mask=rows, other=0.0)
        acc = tl.dot(a_hi, tl.load(w_col + k_hi[:, None] * W2), acc)
    tl.store(
        O + m[:, None].to(tl.int64) * O0 + h * O1 + n[None, :],
        acc.to(A.dtype.element_ty),
        mask=rows,
    )


def _mla_absorb_rope_launch_metadata(grid, kernel, args):
    """The absorption's rows and weight, the query's RoPE part, and the
    latent rows read and written once each."""
    tokens, heads = args["num_tokens"], args["num_q_heads"]
    k = args["ABSORB_K_LO"] + args["ABSORB_K_HI"]
    n, rope = args["ABSORB_N"], args["rope_dim"]
    a_size = args["A"].element_size()
    out_size = args["O"].element_size()
    latent = args["nope_dim"] + rope
    return {
        "name": kernel.name,
        "flops": 2 * tokens * heads * k * n,
        "bytes": tokens * heads * k * a_size
        + heads * k * n * args["W"].element_size()
        + tokens * heads * (n + rope) * out_size
        + tokens * heads * rope * a_size
        + tokens * latent * (a_size + args["kv_buffer_ptr"].element_size()),
    }


@triton.jit(
    launch_metadata=_mla_absorb_rope_launch_metadata,
    do_not_specialize=["num_tokens"],
    do_not_specialize_on_alignment=["positions_ptr"],
)
def _mla_absorb_rope_set_kv_buffer_kernel(
    q_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    q_out_rope_ptr,
    kv_buffer_ptr,
    loc_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_nope_ptr,
    num_tokens,
    write_mask_ptr,
    loc_stride: tl.constexpr,
    q_rope_stride_t: tl.constexpr,
    q_rope_stride_h: tl.constexpr,
    k_nope_stride_t: tl.constexpr,
    k_rope_stride_t: tl.constexpr,
    q_out_rope_stride_t: tl.constexpr,
    q_out_rope_stride_h: tl.constexpr,
    kv_buffer_stride_t,
    kv_buffer_stride_p,
    PAGE_SIZE: tl.constexpr,
    cos_sin_stride_p: tl.constexpr,
    q_nope_stride_t: tl.constexpr,
    q_nope_stride_h: tl.constexpr,
    num_q_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    A,
    W,
    O,
    A0: tl.constexpr,
    A1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    IS_NEOX: tl.constexpr,
    ASSEMBLE_FULL_QUERY: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    INDEX_INT64: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
    ABSORB_K_LO: tl.constexpr,
    ABSORB_K_HI: tl.constexpr,
    ABSORB_N: tl.constexpr,
    ABSORB_BLOCK_M: tl.constexpr,
    ABSORB_BLOCK_N: tl.constexpr,
):
    """One program each: first the absorbed query's tiles
    (:func:`_absorb_query_rows`), then a token's
    ``_mla_rope_set_kv_buffer_kernel`` query head (its RoPE part) or latent
    row."""
    pid = tl.program_id(0)
    tiles = (
        tl.cdiv(num_tokens, ABSORB_BLOCK_M) * num_q_heads * (ABSORB_N // ABSORB_BLOCK_N)
    )
    if pid < tiles:
        _absorb_query_rows(
            A,
            W,
            O,
            pid,
            num_tokens,
            A0,
            A1,
            W0,
            W1,
            W2,
            O0,
            O1,
            num_q_heads,
            ABSORB_K_LO,
            ABSORB_K_HI,
            ABSORB_N,
            ABSORB_BLOCK_M,
            ABSORB_BLOCK_N,
        )
        return
    pid -= tiles
    token_idx = pid // (num_q_heads + 1)
    if INDEX_INT64:
        token_idx = token_idx.to(tl.int64)
    _mla_rope_set_kv_buffer_token(
        token_idx,
        (pid % (num_q_heads + 1)).to(tl.int64),
        _mla_rope_set_kv_buffer_lanes(
            nope_dim, rope_dim, NOPE_BLOCK, HALF_BLOCK, IS_NEOX
        ),
        q_rope_ptr,
        k_nope_ptr,
        k_rope_ptr,
        q_out_rope_ptr,
        kv_buffer_ptr,
        loc_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        q_nope_ptr,
        write_mask_ptr,
        loc_stride,
        q_rope_stride_t,
        q_rope_stride_h,
        k_nope_stride_t,
        k_rope_stride_t,
        q_out_rope_stride_t,
        q_out_rope_stride_h,
        kv_buffer_stride_t,
        kv_buffer_stride_p,
        PAGE_SIZE,
        cos_sin_stride_p,
        q_nope_stride_t,
        q_nope_stride_h,
        num_q_heads,
        nope_dim,
        rope_dim,
        IS_NEOX,
        ASSEMBLE_FULL_QUERY,
        APPLY_ROPE,
        SANITIZE,
        MAX_FINITE,
    )


def launch_triton_mla_absorb_prologue(
    launch: MLARopeSetKVBufferLaunch,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Run the absorption and ``launch``'s write in one launch: absorption
    tiles first (:func:`_absorb_query_rows`, ``w_kc`` of any strides), then
    the write's per-token programs under
    ``apply_rope_mla_set_kv_buffer_triton``'s compile options, so the RoPE
    part and the latent rows are its bytes.

    Args:
        launch: A checked ``mla_rope_set_kv_buffer_args`` write that
            assembles no NoPE part.
        q_nope: ``[tokens, heads, K]`` BF16 rows with unit inner stride, K
            of 64, 128, 192 or 256.
        w_kc: ``[heads, K, N]`` BF16 weight, N in whole
            ``ABSORB_PROLOGUE_BLOCK_N`` tiles.
        out: ``[tokens, heads, N]`` absorbed part of the query, unit inner
            stride.
    """
    tokens, heads, k = q_nope.shape
    n = w_kc.shape[2]
    tiles = (
        triton.cdiv(tokens, ABSORB_PROLOGUE_BLOCK_M)
        * heads
        * (n // ABSORB_PROLOGUE_BLOCK_N)
    )
    kernel_launcher(
        _mla_absorb_rope_set_kv_buffer_kernel, (tiles + tokens * (heads + 1),)
    )(
        *launch.args,
        q_nope,
        w_kc,
        out,
        q_nope.stride(0),
        q_nope.stride(1),
        w_kc.stride(0),
        w_kc.stride(2),
        w_kc.stride(1),
        out.stride(0),
        out.stride(1),
        **launch.constexprs,
        # K as its leading power of two and the rest (192 = 128 + 64).
        ABSORB_K_LO=1 << (k.bit_length() - 1),
        ABSORB_K_HI=k - (1 << (k.bit_length() - 1)),
        ABSORB_N=n,
        ABSORB_BLOCK_M=ABSORB_PROLOGUE_BLOCK_M,
        ABSORB_BLOCK_N=ABSORB_PROLOGUE_BLOCK_N,
        matrix_instr_nonkdim=16,
        num_warps=4,
        # The RoPE rows compile as apply_rope_mla_set_kv_buffer_triton's do:
        # scalar rotations, each FMA folded with its store conversion.
        llvm_cl_opts="vectorize-slp=false",
    )
