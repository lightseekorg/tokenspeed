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

"""KVP decode combine of received DCP records and the absorbed MLA value
projection in one gfx1250 launch."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _WARP_BASES_N4,
    _WARP_BASES_N8,
)

_BLOCK_M = 16
# Tokens a program merges and projects, one per warp: half the WMMA row tile,
# so twice the programs stream the records (MI455X, gated, 48/64/72/96/288
# rows: 6.21/5.37/4.85/6.33/9.58 us as two launches -> 3.65/5.25/4.49/4.93/
# 7.09 us), and a quarter up to _FEW_ROWS_MAX_TOKENS tokens, where the
# programs' extra weight reads cost less than the streams they add (cold, 48/
# 64/72 rows: 3.76/3.84/3.88 -> 3.36/3.58/3.56 us; 96 rows 3.99 -> 4.41).
_ROWS = 8
_FEW_ROWS = 4
_FEW_ROWS_MAX_TOKENS = 72
_BLOCK_K = 128
_NUM_BUFFERS = 4
_LATENT = 512
_VALUE = 128


@gluon.jit
def _dcp_combine_project_kernel(
    records,
    weight,
    gate,
    out,
    tokens,
    stride_gate_m,
    DEGREE: gl.constexpr,
    SHARDS: gl.constexpr,
    HEADS: gl.constexpr,
    LATENT: gl.constexpr,
    VALUE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
    HAS_GATE: gl.constexpr,
    MIN_NORMAL: gl.constexpr,
    ROWS: gl.constexpr,
):
    """Program ``(m, head)`` merges ``ROWS`` tokens' records of ``head``
    into BF16 latent rows as ``_combine_dcp_attention_partials`` does, then
    projects them as ``launch_gluon_grouped_mla_project_value_gfx1250`` does:
    the dense kernel's K loop and gate epilogue, with A read from the merged
    rows in LDS (as ``_rmsnorm_dense_kernel`` reads its normalized rows). The
    WMMA row tile's ``BLOCK_M - ROWS`` other rows are neither merged nor
    stored; a row's K order does not depend on them. Each warp merges one
    row, lane ``l`` its record words ``l``, ``l + 32``, ...: a record is only
    4-byte aligned, and each load instruction reads 128 contiguous bytes."""
    pid_m = gl.program_id(0)
    head = gl.program_id(1)
    NUM_WARPS: gl.constexpr = gl.num_warps()
    WORDS: gl.constexpr = LATENT // 2
    num_k_tiles: gl.constexpr = LATENT // BLOCK_K
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LATENT, 8]], [BLOCK_M, LATENT], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [VALUE, BLOCK_K], [1, 0]
    )
    a_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, LATENT], shared_layout_a)
    b_smem = gl.allocate_shared_memory(
        weight.dtype.element_ty, [NUM_BUFFERS, VALUE, BLOCK_K], shared_layout_b
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=weight + head * VALUE * LATENT,
        shape=(VALUE, LATENT),
        strides=(LATENT, 1),
        block_shape=(VALUE, BLOCK_K),
        layout=shared_layout_b,
    )
    prefetched: gl.constexpr = min(NUM_BUFFERS - 1, num_k_tiles)
    for tile in gl.static_range(prefetched):
        gl.amd.cdna5.tdm.async_load(b_desc, [0, tile * BLOCK_K], b_smem.index(tile))

    # A row's sources sit on SHARDS lanes, as the combine's [SHARDS] vector
    # does, so their LSE sum reduces in the same order.
    lse_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // SHARDS, SHARDS], [NUM_WARPS, 1], [1, 0]
    )
    lse_local = gl.arange(0, ROWS, layout=gl.SliceLayout(1, lse_layout))
    lse_rows = pid_m * ROWS + lse_local
    shards = gl.arange(0, SHARDS, layout=gl.SliceLayout(0, lse_layout))
    lse_ok = (lse_rows[:, None] < tokens) & (shards[None, :] < DEGREE)
    lse = gl.load(
        records
        + ((shards[None, :] * tokens + lse_rows[:, None].to(gl.int64)) * HEADS + head)
        * (WORDS + 1)
        + WORDS,
        mask=lse_ok,
        other=0,
    ).to(gl.float32, bitcast=True)
    lse = gl.where(lse_ok & (lse != float("inf")), lse, -float("inf"))
    maximum = gl.max(lse, axis=1)
    has_nan = gl.sum((lse != lse).to(gl.int32), axis=1) > 0
    safe_max = gl.where(maximum == -float("inf"), 0.0, maximum)
    denominator = gl.sum(gl.exp(lse - safe_max[:, None]), axis=1)

    word_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, word_layout)
    local_rows = gl.arange(0, ROWS, layout=row_layout)
    rows = pid_m * ROWS + local_rows
    row_ok = rows < tokens
    words = gl.arange(0, WORDS, layout=gl.SliceLayout(0, word_layout))
    safe_max = gl.convert_layout(safe_max, row_layout)
    scale = gl.maximum(gl.convert_layout(denominator, row_layout), MIN_NORMAL)
    has_nan = gl.convert_layout(has_nan, row_layout)
    acc_lo = gl.zeros([ROWS, WORDS], gl.float32, word_layout)
    acc_hi = gl.zeros([ROWS, WORDS], gl.float32, word_layout)
    for source in gl.static_range(DEGREE):
        base = ((source * tokens + rows.to(gl.int64)) * HEADS + head) * (WORDS + 1)
        local_lse = gl.load(records + base + WORDS, mask=row_ok, other=0).to(
            gl.float32, bitcast=True
        )
        local_lse = gl.where(local_lse == float("inf"), -float("inf"), local_lse)
        local_weight = gl.exp(local_lse - safe_max) / scale
        local_weight = gl.where(has_nan, float("nan"), local_weight)
        bits = gl.amd.cdna5.buffer_load(
            records,
            (base[:, None] + words[None, :]).to(gl.int32),
            mask=row_ok[:, None],
            other=0,
        ).to(gl.uint32, bitcast=True)
        lo = (bits & 0xFFFF).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        hi = (bits >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        # Empty partials may hold NaN; a finite LSE's NaN still propagates.
        empty = (local_lse == -float("inf"))[:, None]
        acc_lo = (
            acc_lo + gl.where(empty, 0.0, lo.to(gl.float32)) * local_weight[:, None]
        )
        acc_hi = (
            acc_hi + gl.where(empty, 0.0, hi.to(gl.float32)) * local_weight[:, None]
        )
    latent = gl.join(acc_lo.to(gl.bfloat16), acc_hi.to(gl.bfloat16))
    a_smem.slice(0, ROWS, 0).store(gl.reshape(latent, [ROWS, LATENT]))
    gl.barrier()

    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, VALUE), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, VALUE), gl.float32, wmma_layout)
    gl.amd.cdna5.tdm.async_wait(prefetched - 1)
    a_lo = a_smem.slice(0, half_k, 1).load(layout=dot_layout_a)
    b_lo = b_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    a_hi = a_smem.slice(half_k, half_k, 1).load(layout=dot_layout_a)
    b_hi = (
        b_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )
    for tile in gl.static_range(num_k_tiles):
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held tile - 1, which is already in registers.
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                b_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
            )
        if tile + 1 < num_k_tiles:
            gl.amd.cdna5.tdm.async_wait(
                min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = a_smem.slice((tile + 1) * BLOCK_K, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_a_hi = a_smem.slice((tile + 1) * BLOCK_K + half_k, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_hi = (
                b_smem.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
        acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
        acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    acc = acc + acc_hi
    gl.amd.cdna5.tdm.async_wait(0)

    tile_local = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    tile_m = pid_m * ROWS + tile_local
    tile_n = gl.arange(0, VALUE, gl.SliceLayout(0, wmma_layout))
    mask = (tile_m[:, None] < tokens) & (tile_local[:, None] < ROWS)
    result = acc.to(out.dtype.element_ty)
    if HAS_GATE:
        gate_values = gl.amd.cdna5.buffer_load(
            gate,
            (tile_m[:, None] * stride_gate_m + head * VALUE + tile_n[None, :]).to(
                gl.int32
            ),
            mask=mask,
        ).to(gl.float32)
        result = (result.to(gl.float32) * (1.0 / (1.0 + gl.exp(-gate_values)))).to(
            out.dtype.element_ty
        )
    gl.amd.cdna5.buffer_store(
        result,
        out,
        (tile_m[:, None] * (HEADS * VALUE) + head * VALUE + tile_n[None, :]).to(
            gl.int32
        ),
        mask=mask,
    )


def gluon_dcp_combine_project_supported_gfx1250(
    records: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> bool:
    """Whether :func:`launch_gluon_dcp_combine_project_gfx1250` takes these
    operands: contiguous int32 BF16 records of 512-wide latents from up to 8
    sources, a k-major BF16 ``[heads, 512, 128]`` weight, contiguous BF16
    output rows and a gate with a contiguous inner dimension. Host values
    only."""
    if records.ndim != 4 or weight.ndim != 3:
        return False
    degree, tokens, heads, words = records.shape
    return (
        records.dtype == torch.int32
        and records.is_contiguous()
        and 0 < degree <= 8
        and words == _LATENT // 2 + 1
        and tuple(weight.shape) == (heads, _LATENT, _VALUE)
        and weight.dtype == torch.bfloat16
        and weight.transpose(1, 2).is_contiguous()
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and tuple(out.shape) == (tokens, heads * _VALUE)
        and (
            gate is None
            or (
                gate.dtype == torch.bfloat16
                and tuple(gate.shape) == (tokens, heads * _VALUE)
                and gate.stride(1) == 1
            )
        )
        and records.numel() < 1 << 31
        and (gate is None or (tokens - 1) * gate.stride(0) + heads * _VALUE < 1 << 31)
    )


def launch_gluon_dcp_combine_project_gfx1250(
    records: torch.Tensor,
    weight: torch.Tensor,
    *,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """``mla_project_value(combine_dcp_attention_partials(records,
    head_dim=512, partial_dtype=bf16, output_dtype=bf16, sink=None), weight,
    gate=gate, out=out)`` on the grouped projection, in one launch.

    Args:
        records: Contiguous int32 ``[sources, tokens, heads, 257]`` received
            BF16 records (``dispatch_dcp_attention_partials``).
        weight: K-major BF16 ``[heads, 512, 128]`` value projection.
        gate: Optional BF16 ``[tokens, heads * 128]`` raw sigmoid gate with a
            contiguous inner dimension.
        out: Contiguous BF16 ``[tokens, heads * 128]`` output.

    Returns:
        ``out``.
    """
    if not gluon_dcp_combine_project_supported_gfx1250(records, weight, gate, out):
        raise ValueError(
            "the gfx1250 DCP combine and projection takes BF16 records of "
            "512-wide latents from at most 8 sources, a k-major BF16 "
            "[heads, 512, 128] weight and contiguous BF16 output rows"
        )
    degree, tokens, heads, _ = records.shape
    if tokens == 0:
        return out
    rows = _FEW_ROWS if tokens <= _FEW_ROWS_MAX_TOKENS else _ROWS
    _dcp_combine_project_kernel[(triton.cdiv(tokens, rows), heads)](
        records,
        weight,
        out if gate is None else gate,
        out,
        tokens,
        0 if gate is None else gate.stride(0),
        DEGREE=degree,
        SHARDS=triton.next_power_of_2(degree),
        HEADS=heads,
        LATENT=_LATENT,
        VALUE=_VALUE,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        NUM_BUFFERS=_NUM_BUFFERS,
        WARP_BASES=_WARP_BASES_N4 if rows == _FEW_ROWS else _WARP_BASES_N8,
        HAS_GATE=gate is not None,
        MIN_NORMAL=torch.finfo(torch.float32).tiny,
        ROWS=rows,
        num_warps=rows,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "gluon_dcp_combine_project_supported_gfx1250",
    "launch_gluon_dcp_combine_project_gfx1250",
]
