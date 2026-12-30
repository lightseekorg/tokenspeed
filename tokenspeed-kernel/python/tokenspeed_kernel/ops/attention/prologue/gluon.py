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

"""FP8 projection and GQA prologue of decode rows in two launches.

The separate kernels run the skinny FP8 GEMM, its split-K sum, which scales and
rounds the ``[rows, Q | K | V | gate]`` projection to BF16, and the GQA prologue.
Here the prologue sums the GEMM's FP32 parts itself, so the sum costs no launch.
The sum's order and rounding, then the prologue's, keep the separate kernels'
bits.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import gl, gluon, tl, triton
from tokenspeed_kernel.ops.attention.prologue.checks import check_gqa_request
from tokenspeed_kernel.ops.attention.prologue.types import (
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.warmup import (
    compile_registered_variants,
    kernel_launcher,
    register_triton_warmup,
)

if current_platform().is_cdna4:
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8 import skinny

    cdna4 = gl.amd.cdna4


@gluon.constexpr_function
def _layout(block_t):
    # The Triton prologue's load layout: it fixes the order of the head-norm sum.
    n = block_t // 4  # consecutive columns a lane, and rows a wave
    return gl.BlockedLayout([1, n], [n, 64 // n], [4, 1], [1, 0])


@gluon.constexpr_function
def _pair_layout(block_t):
    n = block_t // 4
    return gl.BlockedLayout([1, n // 2], [n, 64 // n], [4, 1], [1, 0])


@gluon.jit
def _projected(
    part_ptr,
    a_scale_ptr,
    b_scale_ptr,
    row,
    column,
    M,
    N: gl.constexpr,
    PARTIAL_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BLOCK_T: gl.constexpr,
):
    """``BLOCK_T`` rows of 64 projected columns, rounded to BF16.

    The parts are summed in split order, then scaled.
    """
    layout: gl.constexpr = _layout(BLOCK_T)
    offs_m = gl.arange(0, BLOCK_T, gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, 64, gl.SliceLayout(0, layout))
    row_mask = (row + offs_m) < M
    offsets = offs_m[:, None] * N + offs_n[None, :]
    base = gl.multiple_of(part_ptr + row * N + column, 16)
    total = cdna4.buffer_load(
        ptr=base, offsets=offsets, mask=row_mask[:, None], other=0.0
    )
    for s in gl.static_range(1, SPLIT_K):
        total += cdna4.buffer_load(
            ptr=gl.multiple_of(base + s * (PARTIAL_M * N), 16),
            offsets=offsets,
            mask=row_mask[:, None],
            other=0.0,
        )
    a_scale = cdna4.buffer_load(
        ptr=gl.multiple_of(a_scale_ptr + row, 16),
        offsets=offs_m,
        mask=row_mask,
        other=0.0,
    )
    b_scale = cdna4.buffer_load(
        ptr=gl.multiple_of(b_scale_ptr + column, 16), offsets=offs_n
    )
    return (total * a_scale[:, None] * b_scale[None, :]).to(gl.bfloat16)


@gluon.jit
def _norm_rotate(
    rows,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    row,
    M,
    COS_SIN_STRIDE: gl.constexpr,
    EPS: gl.constexpr,
    ROPE: gl.constexpr,
    BLOCK_T: gl.constexpr,
):
    """RMSNorm of each head row, its scale, and the interleaved rotation.

    The order of the operations is the Triton prologue's.
    """
    layout: gl.constexpr = _layout(BLOCK_T)
    rows = rows.to(gl.float32)
    inv_rms = gl.rsqrt(gl.sum(rows * rows, axis=1) / 64 + EPS)
    w = cdna4.buffer_load(
        ptr=weight_ptr, offsets=gl.arange(0, 64, gl.SliceLayout(0, layout))
    ).to(gl.float32)
    rows = rows * inv_rms[:, None]
    rows = rows * w[None, :]
    if ROPE:
        pair: gl.constexpr = _pair_layout(BLOCK_T)
        offs_t = gl.arange(0, BLOCK_T, gl.SliceLayout(1, pair))
        half = gl.arange(0, 32, gl.SliceLayout(0, pair))
        mask = (row + offs_t) < M
        position = cdna4.buffer_load(
            ptr=positions_ptr + row, offsets=offs_t, mask=mask, other=0
        )
        at = position.to(gl.int32)[:, None] * COS_SIN_STRIDE + half[None, :]
        cos = cdna4.buffer_load(
            ptr=cos_sin_ptr, offsets=at, mask=mask[:, None], other=0.0
        )
        sin = cdna4.buffer_load(
            ptr=cos_sin_ptr + 32, offsets=at, mask=mask[:, None], other=0.0
        )
        x1, x2 = gl.split(rows.reshape((BLOCK_T, 32, 2)))
        x1 = gl.convert_layout(x1, pair)
        x2 = gl.convert_layout(x2, pair)
        o1 = tl.fma(x1, cos, -x2 * sin)
        o2 = tl.fma(x2, cos, x1 * sin)
        rows = gl.convert_layout(gl.join(o1, o2).reshape((BLOCK_T, 64)), layout)
    return rows


@gluon.jit
def _store_cache(
    cache_ptr,
    rows,
    slot,
    head,
    row,
    page_size,
    stride_p,
    stride_s,
    stride_h,
    num_slots,
    BLOCK_T: gl.constexpr,
):
    layout: gl.constexpr = _layout(BLOCK_T)
    offs_m = gl.arange(0, BLOCK_T, gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, 64, gl.SliceLayout(0, layout))
    dst = gl.multiple_of(
        cache_ptr
        + (slot // page_size) * stride_p
        + (slot % page_size) * stride_s
        + head * stride_h,
        16,
    )
    gl.store(
        dst[:, None] + offs_n[None, :],
        rows.to(cache_ptr.dtype.element_ty),
        mask=((row + offs_m) < num_slots)[:, None],
    )


@gluon.jit(
    do_not_specialize=[
        "num_tokens",
        "num_slots",
        "part_ptr",
        "a_scale_ptr",
        "b_scale_ptr",
        "k_cache_ptr",
        "v_cache_ptr",
    ],
    do_not_specialize_on_alignment=["positions_ptr", "slots_ptr"],
)
def fp8_parts_prologue(
    part_ptr,
    a_scale_ptr,
    b_scale_ptr,
    q_out_ptr,
    gate_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    num_tokens,
    num_slots,
    page_size,
    stride_p,
    stride_s,
    stride_h,
    gate_stride,
    COS_SIN_STRIDE: gl.constexpr,
    N: gl.constexpr,
    PARTIAL_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    Q_HEADS: gl.constexpr,
    KV_HEADS: gl.constexpr,
    EPS: gl.constexpr,
    ROPE: gl.constexpr,
    BLOCK_T: gl.constexpr,
):
    """Sum the projection's parts and run the GQA prologue on them.

    Program ``(t, h)`` takes rows ``[t * BLOCK_T, (t + 1) * BLOCK_T)`` of query
    head ``h``, then of a K and V head, then of 64 gate columns.
    """
    layout: gl.constexpr = _layout(BLOCK_T)
    row = gl.program_id(0) * BLOCK_T
    h = gl.program_id(1)
    offs_m = gl.arange(0, BLOCK_T, gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, 64, gl.SliceLayout(0, layout))
    mask = ((row + offs_m) < num_tokens)[:, None]
    if h < Q_HEADS:
        q = _projected(
            part_ptr,
            a_scale_ptr,
            b_scale_ptr,
            row,
            h * 64,
            num_tokens,
            N,
            PARTIAL_M,
            SPLIT_K,
            BLOCK_T,
        )
        q = _norm_rotate(
            q,
            q_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            row,
            num_tokens,
            COS_SIN_STRIDE,
            EPS,
            ROPE,
            BLOCK_T,
        )
        cdna4.buffer_store(
            ptr=q_out_ptr + row * (Q_HEADS * 64) + h * 64,
            offsets=offs_m[:, None] * (Q_HEADS * 64) + offs_n[None, :],
            stored_value=q.to(q_out_ptr.dtype.element_ty),
            mask=mask,
        )
    elif h < Q_HEADS + KV_HEADS:
        head = h - Q_HEADS
        column = (Q_HEADS + head) * 64
        k = _projected(
            part_ptr,
            a_scale_ptr,
            b_scale_ptr,
            row,
            column,
            num_tokens,
            N,
            PARTIAL_M,
            SPLIT_K,
            BLOCK_T,
        )
        v = _projected(
            part_ptr,
            a_scale_ptr,
            b_scale_ptr,
            row,
            column + KV_HEADS * 64,
            num_tokens,
            N,
            PARTIAL_M,
            SPLIT_K,
            BLOCK_T,
        )
        slot = cdna4.buffer_load(
            ptr=slots_ptr + row,
            offsets=offs_m,
            mask=(row + offs_m) < num_slots,
            other=0,
        ).to(gl.int64)
        _store_cache(
            v_cache_ptr,
            v,
            slot,
            head,
            row,
            page_size,
            stride_p,
            stride_s,
            stride_h,
            num_slots,
            BLOCK_T,
        )
        k = _norm_rotate(
            k,
            k_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            row,
            num_tokens,
            COS_SIN_STRIDE,
            EPS,
            ROPE,
            BLOCK_T,
        )
        _store_cache(
            k_cache_ptr,
            k,
            slot,
            head,
            row,
            page_size,
            stride_p,
            stride_s,
            stride_h,
            num_slots,
            BLOCK_T,
        )
    else:
        g = h - (Q_HEADS + KV_HEADS)
        gate = _projected(
            part_ptr,
            a_scale_ptr,
            b_scale_ptr,
            row,
            (Q_HEADS + 2 * KV_HEADS + g) * 64,
            num_tokens,
            N,
            PARTIAL_M,
            SPLIT_K,
            BLOCK_T,
        )
        cdna4.buffer_store(
            ptr=gate_ptr + row * gate_stride + g * 64,
            offsets=offs_m[:, None] * gate_stride + offs_n[None, :],
            stored_value=gate,
            mask=mask,
        )


def _projects_skinny(num_tokens: int, num_columns: int, hidden_size: int) -> bool:
    return skinny.supports_gluon_mm_fp8_skinny_gfx950(
        num_tokens, num_columns, hidden_size
    )


@register_kernel(
    "attention",
    "fp8_projection_prologue",
    name="gluon_fp8_projection_prologue_gfx950",
    solution="gluon",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    ),
    signatures=frozenset(
        {
            format_signature(
                rows=dense_tensor_format(torch.float8_e4m3fn),
                weight=dense_tensor_format(torch.float8_e4m3fn),
            )
        }
    ),
    priority=Priority.SPECIALIZED,
    traits={
        "head_dim": frozenset({64}),
        "has_norm": frozenset({True}),
        "norm_weight_offset": frozenset({0.0}),
        "round_before_rope": frozenset({False}),
        "batch_invariant": frozenset({False}),
        "kv_format": frozenset({KVCacheFormat.FP8.value}),
        "same_kv_strides": frozenset({True}),
        "query_dtype": frozenset({torch.float8_e4m3fn}),
        "mrope": frozenset({False}),
        "partial_rotary": frozenset({False}),
        "rope_style": frozenset({"none", RopeStyle.GPTJ.value}),
        # A buffer load takes 32-bit byte offsets into the RoPE table.
        "rope_table_below_2gb": frozenset({True}),
        "problem_filter": frozenset(
            {
                traits_problem_filter(
                    _projects_skinny, "num_tokens", "num_columns", "hidden_size"
                )
            }
        ),
    },
)
def gluon_fp8_projection_prologue_gfx950(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    norm: HeadNorm,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = codes.shape
    columns = weight.shape[0]
    kv_heads = cache.k_cache.shape[-2]
    q_heads = (columns // 64 - 2 * kv_heads) // 2
    query = torch.empty((rows, q_heads * 64), dtype=query_dtype, device=codes.device)
    gate = torch.empty((rows, q_heads * 64), dtype=torch.bfloat16, device=codes.device)
    # The prologue reads the parts, not BF16 Q, K and V rows. The checks read
    # metadata only, so the gate's storage stands in for all three.
    kv = gate[:, : kv_heads * 64]
    check_gqa_request(gate, kv, kv, norm, rotary, cache)
    if compile_only:
        skinny.warm_gluon_mm_fp8_skinny_gfx950(columns, hidden, codes.device)
        # Nothing runs. The parts pointer is not specialized: any FP32 tensor.
        parts = torch.empty(1, dtype=torch.float32, device=codes.device)
        split_k = skinny.gluon_mm_fp8_skinny_split_k_gfx950(columns, hidden)
    else:
        # Checks the GEMM operands as the standalone skinny GEMM does.
        parts, split_k = skinny.launch_gluon_mm_fp8_skinny_parts_gfx950(
            codes, scales, weight, weight_scales
        )
    # A NoPE layer reads neither table nor positions.
    table = norm.q_weight if rotary is None else rotary.cos_sin_cache
    # The Triton prologue's rows a program: they fix the head norm's sum order.
    block_t = 8 if rows <= 64 else 16
    args = (
        parts.view(-1),
        scales,
        weight_scales,
        query,
        gate,
        norm.q_weight,
        norm.k_weight,
        table,
        cache.slots if rotary is None else rotary.positions,
        cache.k_cache,
        cache.v_cache,
        cache.slots,
        rows,
        cache.slots.numel(),
        cache.k_cache.shape[1] if cache.k_cache.ndim == 4 else 1,
        cache.k_cache.stride(0),
        cache.k_cache.stride(-3),
        cache.k_cache.stride(-2),
        gate.stride(0),
    )
    options = dict(
        COS_SIN_STRIDE=0 if rotary is None else table.stride(0),
        N=columns,
        PARTIAL_M=skinny.SKINNY_FP8_PARTIAL_M,
        SPLIT_K=split_k,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        EPS=norm.eps,
        ROPE=rotary is not None,
        BLOCK_T=block_t,
        num_warps=4,
    )
    if compile_only:
        compile_registered_variants(fp8_parts_prologue, *args, **options)
    else:
        grid = (triton.cdiv(rows, block_t), 2 * q_heads + kv_heads)
        kernel_launcher(fp8_parts_prologue, grid)(*args, **options)
    return query, gate


# Both row tiles: decode capture or the startup decode may reach only one.
register_triton_warmup(fp8_parts_prologue, variants=({"BLOCK_T": (8, 16)},))
