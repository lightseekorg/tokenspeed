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

"""Gluon bf16 MoE stage 2: down GEMM + routed-weight scale + reduce (gfx950).

For each routed slot::

    out_partial[token, slot, :] = moe_weight[slot] * (inter_slot @ w2_e.T)

then a second kernel reduces over the ``topk`` slot dim::

    out[token, :] = sum_slot out_partial[token, slot, :]

Unquantized bf16 stage-2 (down GEMM + routed-weight scale). The
``[num_tokens, topk, D]`` scratch + fp32-accumulate reduce (rather than
atomics) avoids the ``topk``-way atomic contention on overlapping output
rows -- same reduce-mode design as the mxfp4 sibling package.

GEMM idiom is the same a16w16 MFMA setup as stage 1 (``AMDMFMALayout(
version=4, instr_shape=[16,16,32], k_width=8)`` + ``gl.amd.cdna3.mfma``),
but the hot loop is deliberately **single-buffered** here: stage 2's K-loop
is short (``K = I = 256`` -> 4 tiles at ``BLOCK_K=64``) and the kernel is
bound by the wide ``[num_tokens, topk, D]`` partials write, so the v4/v9
double-buffered prefetch pipeline (which wins on stage 1's long ``K = D``
loop) measured *slower* here -- the prologue/epilogue and extra LDS don't
amortize over 4 iterations. XCD PID remap likewise gave no stage-2 benefit,
so stage 2 uses the plain ``pid`` mapping. See ``perf_report.md``.

Layout contract:
  inter (A)   (num_tokens * topk, I)   bf16   inter_row = token*topk + slot
  w2 (B)      (E, D, I)                bf16   element [k, n] = w2[e][n, k]
  partials    (num_tokens, topk, D)    bf16   scratch (written here)
  out         (num_tokens, D)          bf16   final (written by reduce)
  sorted_token_ids  (EM,)  int32  packed (slot<<24 | token)
  sorted_expert_ids (EM//BLOCK_M,) int32
  sorted_weights    (EM,)  float32  router weight per sorted slot
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16._grid import n16k32_offsets


@gluon.jit
def gluon_bf16_moe_stage2_kernel(
    a_ptr,  # inter    (num_tokens*topk, I)   bf16
    b_ptr,  # w2       (E, D, I)              bf16
    b_scale_ptr,
    a_scale_ptr,
    c_ptr,  # partials (num_tokens, topk, D)  bf16
    sorted_token_ids_ptr,
    sorted_expert_ids_ptr,
    sorted_weights_ptr,
    num_valid_ids_ptr,
    N,  # = D
    K,  # = I
    EM,
    num_tokens,
    top_k,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_pt,  # partials token stride  (= topk * D)
    stride_ps,  # partials slot  stride  (= D)
    stride_pn,  # partials n     stride  (= 1)
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    # Weight-only FP8: dequantize 128x128 weight blocks before the BF16 dot.
    WEIGHT_FP8: gl.constexpr,
    # Per-channel FP8 weights and per-row FP8 activations: widen raw codes,
    # apply both scales after the dot, and leave route weighting to the combine.
    CHANNEL_FP8: gl.constexpr,
    # Block-FP8 weights packed into N16/K32 tiles instead of row-major.
    PACKED_N16K32: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    num_valid = gl.load(num_valid_ids_ptr)
    if pid_m * BLOCK_M >= num_valid:
        return

    off_experts = gl.load(sorted_expert_ids_ptr + pid_m)
    if off_experts == -1:
        return

    # A 16-row sparse tile owns exactly one MFMA row. Keep all four waves on
    # N instead of allocating a second, empty MFMA row as the dense tile does.
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=([1, NUM_WARPS] if BLOCK_M == 16 else [2, NUM_WARPS // 2]),
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )

    gload_a: gl.constexpr = gl.BlockedLayout(
        [1, 8], [512 // BLOCK_K, BLOCK_K // 8], [NUM_WARPS, 1], [1, 0]
    )
    gload_b: gl.constexpr = gl.BlockedLayout(
        [8, 1], [BLOCK_K // 8, 512 // BLOCK_K], [1, NUM_WARPS], [0, 1]
    )
    shared_a: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 8, order=[1, 0])
    shared_b: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 8, order=[0, 1])

    smem_a = gl.allocate_shared_memory(
        gl.bfloat16 if CHANNEL_FP8 else a_ptr.dtype.element_ty,
        [1, BLOCK_M, BLOCK_K],
        shared_a,
    )
    smem_b = gl.allocate_shared_memory(gl.bfloat16, [1, BLOCK_K, BLOCK_N], shared_b)

    # ---- Per-slot A-row gather: inter_row = token * topk + slot --------
    am_layout: gl.constexpr = gl.SliceLayout(1, gload_a)
    ak_layout: gl.constexpr = gl.SliceLayout(0, gload_a)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=am_layout)
    packed = gl.load(sorted_token_ids_ptr + offs_m, mask=offs_m < EM, other=num_tokens)
    token_a = packed & 0xFFFFFF
    slot_a = packed >> 24
    inter_row = token_a * top_k + slot_a
    token_mask = token_a < num_tokens
    offs_ak = gl.arange(0, BLOCK_K, layout=ak_layout)
    a_offsets = (inter_row[:, None] * stride_am + offs_ak[None, :] * stride_ak).to(
        gl.int32
    )

    # ---- B offsets: element [k, n] = w2[e][n, k] -----------------------
    bk_layout: gl.constexpr = gl.SliceLayout(1, gload_b)
    bn_layout: gl.constexpr = gl.SliceLayout(0, gload_b)
    offs_bk = gl.arange(0, BLOCK_K, layout=bk_layout)
    offs_bn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=bn_layout)
    b_off = (offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn).to(gl.int32)

    a_base = a_ptr
    b_base = b_ptr + off_experts.to(gl.int64) * stride_be

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma_layout)
    A_K_STEP = BLOCK_K * stride_ak
    B_K_STEP = BLOCK_K * stride_bk
    if PACKED_N16K32:
        b_off = n16k32_offsets(offs_bk, offs_bn, K).to(gl.int32)
        B_K_STEP = (BLOCK_K // 32) * 512

    # ---- Single-buffered K-loop (short K; memory-bound epilogue) -------
    num_k = gl.cdiv(K, BLOCK_K)
    for k in range(num_k):
        if CHANNEL_FP8:
            # Register widening preserves raw codes and the BF16 shared layout;
            # it does not attempt an unsupported eight-byte async vector.
            a_codes = gl.load(
                a_base + a_offsets + k * A_K_STEP, mask=token_mask[:, None], other=0.0
            )
            smem_a.index(0).store(a_codes.to(gl.bfloat16))
            smem_b.index(0).store(
                gl.load(b_base + b_off + k * B_K_STEP).to(gl.bfloat16)
            )
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smem_a.index(0),
                a_base,
                a_offsets + k * A_K_STEP,
                mask=token_mask[:, None],
            )
        if CHANNEL_FP8:
            pass
        elif WEIGHT_FP8:
            if BLOCK_N <= 128 and 128 % BLOCK_N == 0 and 128 % BLOCK_K == 0:
                scale_offset = (
                    off_experts * stride_bse
                    + (pid_n * BLOCK_N // 128) * stride_bsn
                    + (k * BLOCK_K // 128) * stride_bsk
                )
                scale = gl.load(b_scale_ptr + scale_offset)
            else:
                scale_offsets = (
                    off_experts * stride_bse
                    + (offs_bn[None, :] // 128) * stride_bsn
                    + ((k * BLOCK_K + offs_bk[:, None]) // 128) * stride_bsk
                )
                scale = gl.load(b_scale_ptr + scale_offsets)
            b_fp8 = gl.load(b_base + b_off + k * B_K_STEP).to(
                gl.float8e4nv, bitcast=True
            )
            smem_b.index(0).store((b_fp8.to(gl.float32) * scale).to(gl.bfloat16))
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smem_b.index(0), b_base, b_off + k * B_K_STEP
            )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)
        a = smem_a.index(0).load(dot_a_layout)
        b = smem_b.index(0).load(dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    # ---- Routed-weight scale + scatter to partials[token, slot, n] -----
    cm_layout: gl.constexpr = gl.SliceLayout(1, mfma_layout)
    cn_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    offs_cm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=cm_layout)
    offs_cn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=cn_layout)
    moe_weight = gl.load(sorted_weights_ptr + offs_cm, mask=offs_cm < EM, other=0.0)
    packed_c = gl.load(
        sorted_token_ids_ptr + offs_cm, mask=offs_cm < EM, other=num_tokens
    )
    token_c = packed_c & 0xFFFFFF
    slot_c = packed_c >> 24

    if CHANNEL_FP8:
        route_scale = gl.load(
            a_scale_ptr + token_c * top_k + slot_c, mask=token_c < num_tokens, other=0
        )
        channel_scale = gl.load(
            b_scale_ptr + off_experts * N + offs_cn, mask=offs_cn < N, other=0
        )
        # Round the UNWEIGHTED down result before the separate FP32 FMA combine.
        c_val = ((acc * route_scale[:, None]) * channel_scale[None, :]).to(
            c_ptr.type.element_ty
        )
    else:
        c_val = (acc * moe_weight[:, None]).to(c_ptr.type.element_ty)
    c_ptrs = (
        c_ptr
        + token_c[:, None].to(gl.int64) * stride_pt
        + slot_c[:, None].to(gl.int64) * stride_ps
        + offs_cn[None, :].to(gl.int64) * stride_pn
    )
    c_mask = (token_c[:, None] < num_tokens) & (offs_cn[None, :] < N)
    gl.store(c_ptrs, c_val, mask=c_mask)


@gluon.jit
def gluon_bf16_moe_reduce_kernel(
    partials_ptr,  # (num_tokens, topk, D) bf16
    out_ptr,  # (num_tokens, D)       bf16
    route_ids_ptr,  # (num_tokens, topk)    int32, read with MASK_ROUTES
    num_tokens,
    N,
    expert_start,
    num_experts,
    stride_pt,
    stride_ps,
    stride_pn,
    stride_ot,
    stride_on,
    TOP_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    MASK_ROUTES: gl.constexpr,
):
    """Sum the per-(token, slot) partials over the topk dim (fp32 accumulate).

    With ``MASK_ROUTES``, a slot whose expert ID in ``route_ids_ptr`` is outside
    ``[expert_start, expert_start + num_experts)`` adds zero: stage 2 wrote no
    partial for it.
    """
    pid = gl.program_id(axis=0)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    blk: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [1, 4], [1, 0])
    rm_layout: gl.constexpr = gl.SliceLayout(1, blk)
    cn_layout: gl.constexpr = gl.SliceLayout(0, blk)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=rm_layout)
    offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=cn_layout)
    mask = (offs_m[:, None] < num_tokens) & (offs_n[None, :] < N)

    acc = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=blk)
    base = (
        partials_ptr
        + offs_m[:, None].to(gl.int64) * stride_pt
        + offs_n[None, :].to(gl.int64) * stride_pn
    )
    for s in gl.static_range(0, TOP_K):
        v = gl.load(base + s * stride_ps, mask=mask, other=0.0)
        if MASK_ROUTES:
            # Select after loading: the two loads then share one round trip.
            expert = (
                gl.load(
                    route_ids_ptr + offs_m * TOP_K + s,
                    mask=offs_m < num_tokens,
                    other=-1,
                )
                - expert_start
            )
            routed = (expert >= 0) & (expert < num_experts)
            v = gl.where(routed[:, None], v, 0.0)
        acc += v.to(gl.float32)

    out_ptrs = (
        out_ptr
        + offs_m[:, None].to(gl.int64) * stride_ot
        + offs_n[None, :].to(gl.int64) * stride_on
    )
    gl.store(out_ptrs, acc.to(out_ptr.type.element_ty), mask=mask)


def _select_reduce_schedule(num_tokens: int) -> tuple[int, int]:
    """Select the top-k reduction tile for graph decode or the general path."""
    if num_tokens <= 64:
        return 16, 128
    return 64, 256


def invoke_stage2(
    inter_states: torch.Tensor,  # (num_tokens*topk, I) bf16
    w2: torch.Tensor,  # (E, D, I)            bf16
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    num_valid_ids: torch.Tensor,
    out: torch.Tensor,  # (num_tokens, D)      bf16
    topk: int,
    BLOCK_M: int = 64,
    BLOCK_N: int = 256,
    BLOCK_K: int = 64,
    num_warps: int = 4,
    atomic: bool | None = None,
    expert_parallel: bool = False,
    w2_scale: torch.Tensor | None = None,
    *,
    packed_n16k32: bool,
    route_ids: torch.Tensor | None,
    expert_start: int,
):
    """Launch bf16 MoE stage 2 (down GEMM + routed weight) then reduce over topk.

    ``atomic`` selects the decode atomic-accumulate path (``stage2_decode_kernel``),
    which drops the partials scratch + reduce by ``buffer_atomic_add``-ing each
    slot straight into the output. ``None`` (default) -> auto: on at
    ``num_tokens <= 1`` with BF16 weights (a ~1.22x stage-2 win at M=1; beyond
    M=1 the topk-way atomic contention on shared output rows makes it slower).
    The atomic path takes BF16 weights only.

    ``packed_n16k32`` reads FP8 ``w2`` packed into N16/K32 tiles
    (``pack_fp8_weight_n16k32``) instead of row-major.

    ``route_ids`` is the contiguous int32 ``[num_tokens, topk]`` expert IDs the
    routes were aligned from, or None when every one of them is an expert of
    this rank (``expert_start`` is its first). With it, the reduction skips
    the slots of other experts and of IDs that name none, which the aligner
    dropped; without it and without ``expert_parallel``, such a slot's partial
    is uninitialized.
    """
    assert inter_states.dtype == torch.bfloat16
    weight_fp8 = w2_scale is not None
    if weight_fp8:
        assert w2.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        assert w2_scale.dtype == torch.float32
    else:
        assert w2.dtype == torch.bfloat16
    assert out.dtype == torch.bfloat16
    assert sorted_weights.dtype == torch.float32

    _, D, I_r = w2.shape
    num_tokens = out.shape[0]
    assert out.shape == (num_tokens, D)

    if atomic is None:
        atomic = num_tokens <= 1 and not weight_fp8
    assert not (atomic and weight_fp8), "the atomic stage 2 takes BF16 weights only"
    if packed_n16k32:
        assert weight_fp8 and BLOCK_K % 32 == 0 and BLOCK_N % 16 == 0
    mask_routes = route_ids is not None
    if mask_routes:
        assert not atomic, "the atomic stage 2 has no route mask"
        assert route_ids.dtype == torch.int32 and route_ids.is_contiguous()
        assert route_ids.shape == (num_tokens, topk)
    if atomic:
        from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.stage2_decode_kernel import (
            invoke_stage2_decode,
        )

        return invoke_stage2_decode(
            inter_states,
            w2,
            sorted_token_ids,
            sorted_expert_ids,
            sorted_weights,
            num_valid_ids,
            out,
            topk,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
        )

    assert inter_states.shape == (
        num_tokens * topk,
        I_r,
    ), f"inter {tuple(inter_states.shape)} != {(num_tokens * topk, I_r)}"
    EM = sorted_token_ids.shape[0]
    assert I_r % BLOCK_K == 0, f"I ({I_r}) must be a multiple of BLOCK_K ({BLOCK_K})"
    assert D % BLOCK_N == 0, f"D ({D}) must be a multiple of BLOCK_N ({BLOCK_N})"

    # Non-EP routing writes every (token, slot) pair of a local expert exactly
    # once. EP filters remote routes, so those partial rows must start at zero
    # before reduction, unless the reduction skips them by ``route_ids``.
    partials_factory = (
        torch.zeros if expert_parallel and not mask_routes else torch.empty
    )
    partials = partials_factory(
        (num_tokens, topk, D), dtype=torch.bfloat16, device=out.device
    )

    grid_mn = triton.cdiv(EM, BLOCK_M) * triton.cdiv(D, BLOCK_N)
    scale = w2 if w2_scale is None else w2_scale
    scale_strides = (0, 0, 0) if w2_scale is None else w2_scale.stride()
    weight = w2.view(torch.uint8) if weight_fp8 else w2
    gluon_bf16_moe_stage2_kernel[(grid_mn,)](
        inter_states,
        weight,
        scale,
        inter_states,
        partials,
        sorted_token_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        D,
        I_r,
        EM,
        num_tokens,
        topk,
        inter_states.stride(0),
        inter_states.stride(1),
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        scale_strides[0],
        scale_strides[1],
        scale_strides[2],
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_WARPS=num_warps,
        WEIGHT_FP8=weight_fp8,
        CHANNEL_FP8=False,
        PACKED_N16K32=packed_n16k32,
        num_warps=num_warps,
    )

    R_BLOCK_M, R_BLOCK_N = _select_reduce_schedule(num_tokens)
    rgrid = (triton.cdiv(num_tokens, R_BLOCK_M) * triton.cdiv(D, R_BLOCK_N),)
    gluon_bf16_moe_reduce_kernel[rgrid](
        partials,
        out,
        route_ids if mask_routes else sorted_token_ids,
        num_tokens,
        D,
        expert_start,
        w2.shape[0],
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        out.stride(0),
        out.stride(1),
        TOP_K=topk,
        BLOCK_M=R_BLOCK_M,
        BLOCK_N=R_BLOCK_N,
        MASK_ROUTES=mask_routes,
        num_warps=4,
    )
    return out


def launch_gluon_fp8_channel_stage2_gfx950(
    route_codes,
    w2,
    route_scales,
    channel_scales,
    sorted_token_ids,
    sorted_expert_ids,
    sorted_weights,
    num_valid_ids,
    partials,
    *,
    block_m,
):
    """Return unweighted BF16 partials; never select atomic output or reduction."""
    assert route_codes.dtype == w2.dtype == torch.float8_e4m3fn
    assert route_scales.dtype == channel_scales.dtype == torch.float32
    num_tokens, topk, hidden = partials.shape
    experts, weight_hidden, intermediate = w2.shape
    assert weight_hidden == hidden and partials.dtype == torch.bfloat16
    assert route_codes.shape == (num_tokens * topk, intermediate)
    assert route_scales.shape == (num_tokens * topk, 1)
    assert channel_scales.shape == (experts, hidden)
    block_n = 64 if block_m == 16 else 128
    block_k = 64
    assert intermediate % block_k == hidden % block_n == 0
    em = sorted_token_ids.numel()
    grid = triton.cdiv(em, block_m) * triton.cdiv(hidden, block_n)
    return gluon_bf16_moe_stage2_kernel[(grid,)](
        route_codes,
        w2,
        channel_scales,
        route_scales,
        partials,
        sorted_token_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        hidden,
        intermediate,
        em,
        num_tokens,
        topk,
        *route_codes.stride(),
        *w2.stride(),
        0,
        0,
        0,
        *partials.stride(),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_WARPS=4,
        WEIGHT_FP8=False,
        CHANNEL_FP8=True,
        PACKED_N16K32=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
