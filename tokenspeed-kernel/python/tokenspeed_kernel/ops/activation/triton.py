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

"""Triton activation helper kernels."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.ops._triton_l2 import prefetch_l2
from tokenspeed_kernel.ops._triton_ptx import mul_rn_f32
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

_RELU2_FP8_MAX = tl.constexpr(448.0)

# Fewest 1024-column programs per row before a finalize row takes one program.
_FINALIZE_ROW_PROGRAM_MIN_COLUMNS = 3
# Fewest column-grid programs per SM before a finalize row takes one program.
_FINALIZE_ROW_PROGRAM_MIN_PROGRAMS_PER_SM = 6

__all__ = [
    "add3",
    "clamped_relu2",
    "fused_gate_sigmoid_mul_add",
    "fused_swiglu_fp8_ue8m0",
    "fused_swiglu_fp8_ue8m0_masked_packed",
    "moe_finalize_add_shared",
    "moe_finalize_deferred",
    "moe_finalize_gate_add",
    "relu2",
    "sigmoid_mul",
    "silu_and_mul",
    "situ_and_mul",
    "swiglu_oai",
    "tanh_softcap",
    "tanh_softcap_rejection",
]


@triton.jit
def _fused_gate_sigmoid_mul_add_kernel(
    hidden_states_ptr,
    gate_weight_ptr,
    shared_output_ptr,
    final_ptr,
    hidden_dim: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    row_offset = token_id * hidden_dim

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    # Phase 1: gate = dot(hidden_states[token_id], gate_weight)
    # BLOCK >= hidden_dim so this loop is single-iteration (unrolled away).
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k_offset in range(0, hidden_dim, BLOCK):
        cols = k_offset + tl.arange(0, BLOCK)
        mask = cols < hidden_dim
        h = tl.load(hidden_states_ptr + row_offset + cols, mask=mask, other=0.0)
        w = tl.load(gate_weight_ptr + cols, mask=mask, other=0.0)
        acc += h.to(tl.float32) * w.to(tl.float32)
    gate_val = tl.sigmoid(tl.sum(acc, axis=0))

    # Phase 2: final[token_id] += gate_val * shared_output[token_id]
    for n_offset in range(0, hidden_dim, BLOCK):
        cols = n_offset + tl.arange(0, BLOCK)
        mask = cols < hidden_dim
        s = tl.load(shared_output_ptr + row_offset + cols, mask=mask)
        f = tl.load(final_ptr + row_offset + cols, mask=mask)
        out = f.to(tl.float32) + gate_val * s.to(tl.float32)
        tl.store(final_ptr + row_offset + cols, out.to(f.dtype), mask=mask)


def fused_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Fused ``final_hidden_states += sigmoid(hidden_states @ gate_weight) * shared_output``.

    Computes the gate dot-product (reduction over hidden_dim), applies sigmoid,
    multiplies by ``shared_output``, and adds to ``final_hidden_states`` in-place.

    Args:
        hidden_states: ``[num_tokens, hidden_dim]`` contiguous input.
        gate_weight: ``[hidden_dim]`` contiguous 1-D weight vector.
        shared_output: ``[num_tokens, hidden_dim]`` contiguous shared expert output.
        final_hidden_states: ``[num_tokens, hidden_dim]`` contiguous MoE output,
            modified in-place.

    Returns:
        ``final_hidden_states`` (same storage, mutated in-place).
    """
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D, got {hidden_states.ndim}D")
    if not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous")
    if gate_weight.ndim != 1:
        raise ValueError(f"gate_weight must be 1D, got {gate_weight.ndim}D")
    if not gate_weight.is_contiguous():
        raise ValueError("gate_weight must be contiguous")
    if not shared_output.is_contiguous():
        raise ValueError("shared_output must be contiguous")
    if not final_hidden_states.is_contiguous():
        raise ValueError("final_hidden_states must be contiguous")

    num_tokens, hidden_dim = hidden_states.shape
    if gate_weight.shape[0] != hidden_dim:
        raise ValueError(
            f"gate_weight dim mismatch: expected {hidden_dim}, got {gate_weight.shape[0]}"
        )
    if shared_output.shape != (num_tokens, hidden_dim):
        raise ValueError(
            f"shared_output shape mismatch: expected {(num_tokens, hidden_dim)}, "
            f"got {shared_output.shape}"
        )
    if final_hidden_states.shape != (num_tokens, hidden_dim):
        raise ValueError(
            f"final_hidden_states shape mismatch: expected {(num_tokens, hidden_dim)}, "
            f"got {final_hidden_states.shape}"
        )

    if num_tokens == 0:
        return final_hidden_states

    BLOCK = triton.next_power_of_2(hidden_dim)
    num_warps = 4 if BLOCK <= 2048 else (8 if BLOCK <= 4096 else 16)
    grid = (num_tokens,)
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _fused_gate_sigmoid_mul_add_kernel[grid](
        hidden_states,
        gate_weight,
        shared_output,
        final_hidden_states,
        hidden_dim=hidden_dim,
        BLOCK=BLOCK,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        **pdl_kwargs,
    )
    return final_hidden_states


@triton.jit
def moe_finalize_gate_add_columns(
    gemm2_out,
    permuted_idx,
    expert_weights,
    hidden_states_ptr,
    gate_weight_ptr,
    shared_output_ptr,
    token_id,
    ccols,
    hidden_dim: tl.constexpr,
    gemm2_row_stride: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_ORDER: tl.constexpr,
    GATED: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Return one token's finalized BF16 values at columns ``ccols``.

    The arithmetic of ``moe_finalize_gate_add``. Kernels that fuse the
    finalize with a consumer call this to reproduce it bit for bit.

    Args:
        gemm2_out: Pointer to the BF16 ``[routes, >= hidden_dim]`` per-route
            expert outputs, with unit column stride.
        permuted_idx: Pointer to the INT32 ``[tokens * TOPK]`` route row map.
            Entry ``token * TOPK + k`` holds the ``gemm2_out`` row of route
            ``k``, or -1 when the route is not local. Not read when
            ``TOKEN_ORDER`` is set.
        expert_weights: Pointer to the contiguous FP32 or BF16
            ``[tokens, TOPK]`` route weights.
        hidden_states_ptr: Pointer to the contiguous BF16
            ``[tokens, hidden_dim]`` MoE input, the gate's input. Read only
            when ``GATED`` is set.
        gate_weight_ptr: Pointer to the BF16 ``[hidden_dim]`` shared-expert
            gate weight. Read only when ``GATED`` is set.
        shared_output_ptr: Pointer to the contiguous BF16
            ``[tokens, hidden_dim]`` shared-expert output. Read only when
            ``HAS_SHARED`` is set.
        token_id: The int64 scalar token index.
        ccols: The int32 vector of output column indices to compute. Columns
            at or past ``hidden_dim`` are masked.
        hidden_dim: Output width in elements.
        gemm2_row_stride: Row stride of ``gemm2_out`` in elements.
        TOPK: Routes per token.
        BLOCK: ``hidden_dim`` rounded up to a power of two, the width of the
            gate dot product.
        TOKEN_ORDER: Whether row ``token * TOPK + k`` holds route ``k`` and
            every row is defined, in place of ``permuted_idx``.
        GATED: Whether to scale the shared output by
            ``sigmoid(hidden_states . gate_weight)``.
        HAS_SHARED: Whether to add the shared output.

    Returns:
        A BF16 vector shaped like ``ccols``. Values at masked columns are
        undefined.
    """
    row_offset = token_id * hidden_dim
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_dim

    if GATED:
        # Same code as _fused_gate_sigmoid_mul_add_kernel, so the same
        # reduction and rounding. Every program of a token recomputes this
        # 1-row dot.
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        h = tl.load(hidden_states_ptr + row_offset + cols, mask=mask, other=0.0)
        w = tl.load(gate_weight_ptr + cols, mask=mask, other=0.0)
        acc += h.to(tl.float32) * w.to(tl.float32)
        gate_val = tl.sigmoid(tl.sum(acc, axis=0))

    # The TRT-LLM finalize's arithmetic: fp32 sum over k in order, one bf16
    # rounding; every gather of a chunk of columns is issued at once.
    cmask = ccols < hidden_dim
    routed = tl.zeros(ccols.shape, dtype=tl.float32)
    for k in tl.static_range(TOPK):
        if TOKEN_ORDER:
            # Every route row is defined, at token * TOPK + k.
            row = token_id * TOPK + k
        else:
            row = tl.load(permuted_idx + token_id * TOPK + k).to(tl.int64)
        scale = tl.load(expert_weights + token_id * TOPK + k).to(tl.float32)
        valid = row >= 0
        x = tl.load(
            gemm2_out + tl.maximum(row, 0) * gemm2_row_stride + ccols,
            mask=cmask & valid,
            other=0.0,
        ).to(tl.float32)
        # An explicit FMA: contraction left to the compiler varied between
        # code layouts on gfx950, and kernels that finalize themselves
        # (gfx950 A4W4) issue the same FMA to match this one bit for bit.
        routed = tl.where(valid, tl.fma(scale, x, routed), routed)
    routed = routed.to(tl.bfloat16)
    if HAS_SHARED:
        s = tl.load(shared_output_ptr + row_offset + ccols, mask=cmask)
        if GATED:
            result = routed.to(tl.float32) + gate_val * s.to(tl.float32)
        else:
            result = routed.to(tl.float32) + s.to(tl.float32)
        return result.to(tl.bfloat16)
    return routed


@triton.jit
def _moe_finalize_gate_add_kernel(
    gemm2_out,
    permuted_idx,
    expert_weights,
    hidden_states_ptr,
    gate_weight_ptr,
    shared_output_ptr,
    out_ptr,
    hidden_dim: tl.constexpr,
    gemm2_row_stride: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    TOKEN_ORDER: tl.constexpr,
    GATED: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    ccols = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    out = moe_finalize_gate_add_columns(
        gemm2_out,
        permuted_idx,
        expert_weights,
        hidden_states_ptr,
        gate_weight_ptr,
        shared_output_ptr,
        token_id,
        ccols,
        hidden_dim,
        gemm2_row_stride,
        TOPK,
        BLOCK,
        TOKEN_ORDER,
        GATED,
        HAS_SHARED,
    )
    tl.store(out_ptr + token_id * hidden_dim + ccols, out, mask=ccols < hidden_dim)


def moe_finalize_num_warps(hidden_dim: int) -> int:
    """Return the finalize warp count, which fixes the gate reduction order.

    The gate dot's bits depend on that order.
    """
    block = triton.next_power_of_2(hidden_dim)
    return 4 if block <= 2048 else (8 if block <= 4096 else 16)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def moe_finalize_gate_add(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor | None,
    expert_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
) -> torch.Tensor:
    """MoE finalize fused with ``fused_gate_sigmoid_mul_add``.

    ``out[t] = bf16(bf16(sum_k w[t, k] * gemm2_out[perm[t, k]]) +
    sigmoid(hidden_states[t] . gate_weight) * shared_output[t])``, bitwise equal
    to the TRT-LLM finalize followed by ``fused_gate_sigmoid_mul_add``.

    Args:
        gemm2_out: ``[permuted_rows, hidden_padded]`` bf16 expert outputs from a
            ``do_finalize=False`` MoE call.
        expanded_idx_to_permuted_idx: ``[tokens * top_k]`` int32 row map (-1: not
            local), or None when row ``token * top_k + k`` holds route ``k`` of
            ``token`` and every row is defined (``MoELayer``'s token-order
            deferred output).
        expert_weights: ``[tokens, top_k]`` routing weights.
        hidden_states: ``[tokens, hidden]`` MoE input (the gate's input).
        gate_weight: ``[hidden]`` shared-expert gate weight.
        shared_output: ``[tokens, hidden]`` shared-expert output.

    Returns:
        A new ``[tokens, hidden]`` bf16 tensor.
    """
    if hidden_states.ndim != 2 or not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be a contiguous 2D tensor")
    num_tokens, hidden_dim = hidden_states.shape
    if hidden_states.dtype != torch.bfloat16 or gemm2_out.dtype != torch.bfloat16:
        raise ValueError("moe_finalize_gate_add expects bf16 activations")
    if gate_weight.shape != (hidden_dim,) or not gate_weight.is_contiguous():
        raise ValueError("gate_weight must be a contiguous [hidden] vector")
    return _moe_finalize(
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        num_tokens,
        hidden_dim,
        shared_output,
        hidden_states=hidden_states,
        gate_weight=gate_weight,
    )


def moe_finalize_deferred(moe_output: DeferredMoEOutput) -> torch.Tensor:
    """Finalize a deferred MoE block output.

    ``moe_finalize_gate_add`` of the operands that ``moe_output`` holds. That
    function checks them, so its errors use its parameter names. The fields
    of ``DeferredMoEOutput`` are in the order of those parameters.

    Args:
        moe_output: The deferred MoE block output. ``DeferredMoEOutput``
            gives the shape and dtype of each operand.

    Returns:
        A new ``[tokens, hidden]`` bf16 tensor, the MoE block output.
    """
    return moe_finalize_gate_add(
        gemm2_out=moe_output.route_outputs,
        expanded_idx_to_permuted_idx=moe_output.route_rows,
        expert_weights=moe_output.route_weights,
        hidden_states=moe_output.moe_input,
        gate_weight=moe_output.shared_gate_weight,
        shared_output=moe_output.shared_output,
    )


def moe_finalize_add_shared(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor | None,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor | None,
    hidden_dim: int,
) -> torch.Tensor:
    """MoE finalize plus an ungated shared-expert output.

    ``out[t] = bf16(bf16(sum_k w[t, k] * gemm2_out[perm[t, k]]) +
    shared_output[t])``, the arithmetic of ``moe_finalize_gate_add`` with a
    unit gate: the FP32 top-k slot-order sum of a kernel declaring
    ``deferred_finalize_is_slot_sum``, one FMA per route, rounded to BF16,
    then the separate ``routed + shared`` addition. Without
    ``shared_output`` the rounded routed sum alone.

    Args:
        gemm2_out: ``[permuted_rows, >= hidden]`` bf16 expert outputs from a
            ``do_finalize=False`` MoE call.
        expanded_idx_to_permuted_idx: ``[tokens * top_k]`` int32 row map (-1: not
            local), or None for ``MoELayer``'s token-order deferred output
            with every row defined.
        expert_weights: ``[tokens, top_k]`` routing weights.
        shared_output: ``[tokens, hidden]`` bf16 shared-expert output, or None.
        hidden_dim: Output width.

    Returns:
        A new ``[tokens, hidden]`` bf16 tensor.
    """
    return _moe_finalize(
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        int(expert_weights.shape[0]),
        hidden_dim,
        shared_output,
        hidden_states=None,
        gate_weight=None,
    )


def _moe_finalize(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor | None,
    expert_weights: torch.Tensor,
    num_tokens: int,
    hidden_dim: int,
    shared_output: torch.Tensor | None,
    *,
    hidden_states: torch.Tensor | None,
    gate_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Launch ``_moe_finalize_gate_add_kernel``; the shared output is gated
    by ``sigmoid(hidden_states . gate_weight)`` when both are given."""
    if gemm2_out.dtype != torch.bfloat16:
        raise ValueError("the MoE finalize expects bf16 activations")
    if shared_output is not None:
        if shared_output.shape != (num_tokens, hidden_dim):
            raise ValueError(
                f"shared_output shape mismatch: expected {(num_tokens, hidden_dim)}, "
                f"got {tuple(shared_output.shape)}"
            )
        if not shared_output.is_contiguous():
            raise ValueError("shared_output must be contiguous")
    if (
        gemm2_out.ndim != 2
        or gemm2_out.stride(1) != 1
        or gemm2_out.shape[1] < hidden_dim
    ):
        raise ValueError("gemm2_out must be [rows, >= hidden] with unit column stride")
    out = torch.empty(
        (num_tokens, hidden_dim), dtype=torch.bfloat16, device=gemm2_out.device
    )
    if num_tokens == 0:
        return out
    top_k = expert_weights.shape[-1]
    if expert_weights.ndim != 2 or expert_weights.shape[0] < num_tokens:
        raise ValueError("expert_weights must be [tokens, top_k]")
    token_order = expanded_idx_to_permuted_idx is None
    if token_order:
        if gemm2_out.shape[0] < num_tokens * top_k:
            raise ValueError("token-order gemm2_out must hold tokens * top_k rows")
        # The kernel takes no row map; any int32 tensor fills the argument.
        expanded_idx_to_permuted_idx = gemm2_out.new_empty((1,), dtype=torch.int32)
    elif expanded_idx_to_permuted_idx.numel() < num_tokens * top_k:
        raise ValueError("expanded_idx_to_permuted_idx must hold tokens * top_k rows")
    # Only the first tokens' rows are read, densely in [token, k] order.
    expert_weights = expert_weights[:num_tokens].contiguous()
    expanded_idx_to_permuted_idx = expanded_idx_to_permuted_idx.reshape(-1).contiguous()
    BLOCK = triton.next_power_of_2(hidden_dim)
    num_warps = moe_finalize_num_warps(hidden_dim)
    columns = triton.cdiv(hidden_dim, 1024)
    floor = _FINALIZE_ROW_PROGRAM_MIN_PROGRAMS_PER_SM * _sm_count(
        gemm2_out.device.index
    )
    if columns >= _FINALIZE_ROW_PROGRAM_MIN_COLUMNS and num_tokens * columns >= floor:
        chunk = BLOCK
    else:
        chunk = min(BLOCK, 1024)
    gated = gate_weight is not None
    enable_pdl = pdl_enabled()
    # Without a gate or a shared output the kernel reads neither: any bf16
    # tensor fills those arguments.
    kernel_launcher(
        _moe_finalize_gate_add_kernel, (num_tokens, triton.cdiv(hidden_dim, chunk))
    )(
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        hidden_states if gated else out,
        gate_weight if gated else out,
        shared_output if shared_output is not None else out,
        out,
        hidden_dim=hidden_dim,
        gemm2_row_stride=gemm2_out.stride(0),
        TOPK=top_k,
        BLOCK=BLOCK,
        CHUNK=chunk,
        TOKEN_ORDER=token_order,
        GATED=gated,
        HAS_SHARED=shared_output is not None,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return out


def _finalize_warmup_variants(
    args: Mapping[str, Any],
) -> tuple[dict[str, tuple[int, ...]], ...]:
    # Either layout's launch prepares both the column and the row programs.
    return ({"CHUNK": tuple(sorted({min(args["BLOCK"], 1024), args["BLOCK"]}))},)


register_triton_warmup(
    _moe_finalize_gate_add_kernel, variants=_finalize_warmup_variants
)


# Gate strides follow the caller's packed projection layout; keep them runtime
# and unspecialized so views with different row or head pitches share a binary.
@triton.jit(do_not_specialize=["gate_row_stride", "gate_head_stride"])
def _sigmoid_mul_kernel(
    x_ptr,
    gate_ptr,
    bias_ptr,
    hidden_dim: tl.constexpr,
    head_dim: tl.constexpr,
    gate_row_stride,
    gate_head_stride,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """One program per row and BLOCK_SIZE columns of it."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < hidden_dim
    head = col // head_dim
    gate_addrs = (
        gate_ptr + row * gate_row_stride + head * gate_head_stride + col % head_dim
    )
    x_addrs = x_ptr + row * hidden_dim + col

    if ENABLE_PDL:
        # Release dependents before waiting: they wait for this grid's stores.
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_addrs, mask=mask).to(tl.float32)
    g = tl.load(gate_addrs, mask=mask).to(tl.float32)
    if bias_ptr is not None:
        # The eager FP32 sigmoid: libdevice exp and an IEEE-rounded division.
        z = g + tl.load(bias_ptr + head, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.div_rn(1.0, 1.0 + libdevice.exp(-z))
    else:
        out = x * tl.sigmoid(g)
    tl.store(x_addrs, out, mask=mask)


def sigmoid_mul(
    x: torch.Tensor, gate: torch.Tensor, head_bias: torch.Tensor | None = None
) -> torch.Tensor:
    """In-place ``x *= sigmoid(gate)``, or ``x *= sigmoid(gate + head_bias)``.

    ``x`` must be contiguous 2D ``[num_tokens, hidden_dim]`` and is mutated.
    ``gate`` may be either

    - 2D contiguous ``[num_tokens, hidden_dim]``, or
    - 3D ``[num_tokens, num_heads, head_dim]`` with ``stride(-1) == 1`` —
      the strided view that ``torch.chunk(q_gate, 2, dim=-1)`` produces from
      a packed ``[num_tokens, num_heads, 2 * head_dim]`` tensor.

    The strided form lets callers skip the ``.reshape(-1)`` copy after the
    chunk; both layouts share the same kernel via the explicit gate strides.

    ``head_bias`` is an optional contiguous 1D BF16, FP16 or FP32 tensor with
    one value per gate head, added to the gate before the sigmoid. A 3D gate
    must have ``head_bias.numel()`` heads; a 2D gate is split into that many
    equal heads. With it, the kernel computes
    ``x * (1 / (1 + exp(-(gate + bias))))`` in FP32 with libdevice ``exp`` and
    an IEEE-rounded division, rounding once on the store. Without it the
    kernel is unchanged and uses ``tl.sigmoid``.

    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.ndim}D")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if gate.stride(-1) != 1:
        raise ValueError(f"gate must have stride(-1) == 1, got {gate.stride()}")
    if x.dtype != gate.dtype:
        raise ValueError(f"dtype mismatch: x={x.dtype} gate={gate.dtype}")

    num_tokens, hidden_dim = x.shape

    if gate.ndim == 2:
        if gate.shape != x.shape:
            raise ValueError(f"shape mismatch: x={x.shape} gate={gate.shape}")
        head_dim = hidden_dim
        gate_row_stride = gate.stride(0)
        gate_head_stride = hidden_dim
    elif gate.ndim == 3:
        gate_tokens, num_heads, head_dim = gate.shape
        if gate_tokens != num_tokens:
            raise ValueError(f"num_tokens mismatch: x={num_tokens} gate={gate_tokens}")
        if num_heads * head_dim != hidden_dim:
            raise ValueError(
                f"hidden_dim mismatch: x={hidden_dim} gate={num_heads}*{head_dim}"
            )
        gate_row_stride = gate.stride(0)
        gate_head_stride = gate.stride(1)
    else:
        raise ValueError(f"gate must be 2D or 3D, got {gate.ndim}D")

    if head_bias is not None:
        if head_bias.ndim != 1 or not head_bias.is_contiguous():
            raise ValueError(
                f"head_bias must be contiguous 1D, got shape {tuple(head_bias.shape)} "
                f"stride {head_bias.stride()}"
            )
        if head_bias.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"head_bias must be bf16, fp16 or fp32, got {head_bias.dtype}"
            )
        bias_heads = head_bias.numel()
        if gate.ndim == 3:
            if bias_heads != gate.shape[1]:
                raise ValueError(
                    f"num_heads mismatch: gate={gate.shape[1]} head_bias={bias_heads}"
                )
        elif bias_heads == 0 or hidden_dim % bias_heads != 0:
            raise ValueError(
                f"hidden_dim mismatch: x={hidden_dim} is not a multiple of "
                f"head_bias={bias_heads}"
            )
        else:
            head_dim = gate_head_stride = hidden_dim // bias_heads

    if x.numel() == 0:
        return x

    # Row tiles avoid a 64-bit division per element; prefill sizes take wider tiles.
    BLOCK_SIZE = min(
        2048 if num_tokens >= 512 else 512, triton.next_power_of_2(hidden_dim)
    )
    grid = (num_tokens, triton.cdiv(hidden_dim, BLOCK_SIZE))
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    kernel_launcher(_sigmoid_mul_kernel, grid)(
        x,
        gate,
        head_bias,
        hidden_dim=hidden_dim,
        head_dim=head_dim,
        gate_row_stride=gate_row_stride,
        gate_head_stride=gate_head_stride,
        BLOCK_SIZE=BLOCK_SIZE,
        ENABLE_PDL=enable_pdl,
        **pdl_kwargs,
    )
    return x


def _sigmoid_mul_warmup_variants(
    args: Mapping[str, Any],
) -> tuple[dict[str, tuple[int, ...]], ...]:
    # Decode (< 512 tokens) takes 512-column tiles; prefill takes 2048-column
    # tiles.
    width_pow2 = triton.next_power_of_2(args["hidden_dim"])
    return (
        {"BLOCK_SIZE": tuple(sorted({min(512, width_pow2), min(2048, width_pow2)}))},
    )


register_triton_warmup(_sigmoid_mul_kernel, variants=_sigmoid_mul_warmup_variants)


@triton.jit
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    hidden_dim: tl.constexpr,
    input_stride_row: tl.constexpr,
    out_stride_row: tl.constexpr,
    limit: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    row = offsets // hidden_dim
    col = offsets % hidden_dim
    gate_addrs = x_ptr + row * input_stride_row + col
    up_addrs = gate_addrs + hidden_dim

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    gate = tl.load(gate_addrs, mask=mask).to(tl.float32)
    up = tl.load(up_addrs, mask=mask).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.clamp(up, -limit, limit)
    out = gate * tl.sigmoid(gate) * up
    tl.store(out_ptr + row * out_stride_row + col, out, mask=mask)


def silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    limit: float | None = None,
) -> torch.Tensor:
    """Fused ``SiLU(x[..., :D]) * x[..., D:]``.

    ``x`` is interpreted as ``[..., 2 * D]`` with gate values in the first half
    and up values in the second half. The output has shape ``[..., D]``.

    """
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"last dimension must be even, got {x.shape[-1]}")
    if x.stride(-1) != 1:
        x = x.contiguous()

    hidden_dim = x.shape[-1] // 2
    output_shape = (*x.shape[:-1], hidden_dim)
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif tuple(out.shape) != output_shape:
        raise ValueError(f"out shape must be {output_shape}, got {tuple(out.shape)}")

    if out.stride(-1) != 1:
        raise ValueError("out must have stride(-1) == 1")

    flat_x = x.reshape(-1, x.shape[-1])
    flat_out = out.reshape(-1, hidden_dim)
    n = flat_out.numel()
    if n == 0:
        return out

    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _silu_and_mul_kernel[grid](
        flat_x,
        flat_out,
        n,
        hidden_dim=hidden_dim,
        input_stride_row=flat_x.stride(0),
        out_stride_row=flat_out.stride(0),
        limit=0.0 if limit is None else limit,
        HAS_LIMIT=limit is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        ENABLE_PDL=enable_pdl,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _swiglu_oai_kernel(
    gate_up_ptr,
    out_ptr,
    n_elements,
    hidden_dim: tl.constexpr,
    input_stride_row: tl.constexpr,
    out_stride_row: tl.constexpr,
    alpha: tl.constexpr,
    limit: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    row = offset // hidden_dim
    col = offset % hidden_dim
    gate_ptr = gate_up_ptr + row * input_stride_row + col
    up_ptr = gate_ptr + hidden_dim

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    gate = tl.load(gate_ptr, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr, mask=mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, limit)
    up = tl.clamp(up, -limit, limit)
    out = gate * tl.sigmoid(alpha * gate) * (up + 1.0)
    tl.store(out_ptr + row * out_stride_row + col, out, mask=mask)


def swiglu_oai(
    gate_up: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Fused ``gate * sigmoid(alpha * gate) * (up + 1)``.

    ``gate_up`` is interpreted as ``[..., 2 * D]`` with gate values in the first
    half and up values in the second half. The gate is upper-clamped to ``limit``
    and up is clamped to ``[-limit, limit]``. The output has shape ``[..., D]``.

    """
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"last dimension must be even, got {gate_up.shape[-1]}")
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if gate_up.stride(-1) != 1:
        gate_up = gate_up.contiguous()

    hidden_dim = gate_up.shape[-1] // 2
    out = torch.empty(
        (*gate_up.shape[:-1], hidden_dim),
        dtype=gate_up.dtype,
        device=gate_up.device,
    )
    flat_input = gate_up.reshape(-1, gate_up.shape[-1])
    flat_out = out.reshape(-1, hidden_dim)
    n_elements = flat_out.numel()
    if n_elements == 0:
        return out

    block_size = 1024
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _swiglu_oai_kernel[((n_elements + block_size - 1) // block_size,)](
        flat_input,
        flat_out,
        n_elements,
        hidden_dim=hidden_dim,
        input_stride_row=flat_input.stride(0),
        out_stride_row=flat_out.stride(0),
        alpha=alpha,
        limit=limit,
        BLOCK_SIZE=block_size,
        ENABLE_PDL=enable_pdl,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _situ_and_mul_values(gate, up, beta, linear_beta, HAS_LINEAR_BETA: tl.constexpr):
    """Shared FP32 SiTU math for dense and device-counted row layouts."""
    gate = beta * libdevice.tanh(gate / beta) * tl.sigmoid(gate)
    if HAS_LINEAR_BETA:
        up = linear_beta * libdevice.tanh(up / linear_beta)
    return gate * up


@triton.jit
def _situ_and_mul_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    beta,
    linear_beta,
    hidden_dim: tl.constexpr,
    input_stride_row: tl.constexpr,
    out_stride_row: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    row = offsets // hidden_dim
    col = offsets % hidden_dim
    gate_addrs = x_ptr + row * input_stride_row + col
    up_addrs = gate_addrs + hidden_dim

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    gate = tl.load(gate_addrs, mask=mask).to(tl.float32)
    up = tl.load(up_addrs, mask=mask).to(tl.float32)
    out = _situ_and_mul_values(
        gate, up, beta, linear_beta, HAS_LINEAR_BETA=HAS_LINEAR_BETA
    )
    tl.store(out_ptr + row * out_stride_row + col, out, mask=mask)


def situ_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    beta: float = 1.0,
    linear_beta: float | None = None,
) -> torch.Tensor:
    """Apply SiTU to a concatenated ``[gate, up]`` tensor.

    SiTU computes ``beta * tanh(gate / beta) * sigmoid(gate) * up``.
    When ``linear_beta`` is provided, it first soft-clips the up branch as
    ``linear_beta * tanh(up / linear_beta)``. The nonlinear math is evaluated
    in FP32 and the result is stored in the input/output dtype.

    Args:
        x: Tensor shaped ``[..., 2 * D]`` with a contiguous final dimension.
        out: Optional output tensor shaped ``[..., D]``.
        beta: Positive gate soft-clipping scale.
        linear_beta: Optional positive up-branch soft-clipping scale.

    Returns:
        Tensor shaped ``[..., D]`` in the same dtype and device as ``x``.
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"last dimension must be even, got {x.shape[-1]}")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if linear_beta is not None and linear_beta <= 0.0:
        raise ValueError(f"linear_beta must be positive, got {linear_beta}")
    if x.stride(-1) != 1:
        x = x.contiguous()

    hidden_dim = x.shape[-1] // 2
    output_shape = (*x.shape[:-1], hidden_dim)
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif tuple(out.shape) != output_shape:
        raise ValueError(f"out shape must be {output_shape}, got {tuple(out.shape)}")
    if out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have the same dtype and device as x")
    if out.stride(-1) != 1:
        raise ValueError("out must have stride(-1) == 1")

    flat_x = x.reshape(-1, x.shape[-1])
    # A tensor can have stride(-1) == 1 while its outer dimensions are
    # non-contiguous. In that case reshape() allocates storage, so launching
    # directly into the reshaped tensor would leave the caller's ``out``
    # unchanged. Compute into a contiguous temporary and copy it back.
    kernel_out = (
        out
        if out.is_contiguous()
        else torch.empty_like(out, memory_format=torch.contiguous_format)
    )
    flat_out = kernel_out.reshape(-1, hidden_dim)
    n = flat_out.numel()
    if n == 0:
        return out

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _situ_and_mul_kernel[grid](
        flat_x,
        flat_out,
        n,
        float(beta),
        1.0 if linear_beta is None else float(linear_beta),
        hidden_dim=hidden_dim,
        input_stride_row=flat_x.stride(0),
        out_stride_row=flat_out.stride(0),
        HAS_LINEAR_BETA=linear_beta is not None,
        BLOCK_SIZE=block_size,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    if kernel_out is not out:
        out.copy_(kernel_out)
    return out


# ---------------------------------------------------------------------------
# Fused SwiGLU + FP8 UE8M0 quantization
# ---------------------------------------------------------------------------


@triton.jit
def _fused_swiglu_fp8_ue8m0_kernel(
    gate_up_ptr,
    out_ptr,
    scale_ptr,
    M,
    N: tl.constexpr,
    gate_up_stride_row,
    out_stride_row,
    scale_col_stride,
    swiglu_limit,
    swiglu_alpha,
    swiglu_beta,
    eps,
    bit8_min,
    bit8_max,
    GROUP_SIZE: tl.constexpr,
    PACK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    # Each program covers PACK=4 adjacent scale groups of one row: the four
    # UE8M0 exponents that share one packed int32 are produced together, so
    # the scale write is a plain store instead of four atomic_or's racing on
    # the same word.
    pid = tl.program_id(0)
    groups_per_row: tl.constexpr = N // GROUP_SIZE
    packs_per_row: tl.constexpr = (groups_per_row + PACK - 1) // PACK
    row = pid // packs_per_row
    pack_col = pid % packs_per_row

    BLOCK: tl.constexpr = GROUP_SIZE * PACK
    col0 = pack_col * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    col_mask = cols < N

    if ENABLE_PDL:
        # ``gate_up`` is produced by the first DeepGEMM. Do not read it until
        # that PDL producer has made its stores visible.
        tl.extra.cuda.gdc_wait()

    gate_base = row.to(tl.int64) * gate_up_stride_row
    gate = tl.load(gate_up_ptr + gate_base + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(gate_up_ptr + gate_base + N + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )

    if swiglu_limit > 0.0:
        gate = tl.minimum(gate, swiglu_limit)
        up = tl.clamp(up, -swiglu_limit, swiglu_limit)

    silu_gate = gate * tl.sigmoid(swiglu_alpha * gate)
    y = tl.reshape(silu_gate * (up + swiglu_beta), (PACK, GROUP_SIZE))

    _absmax = tl.max(tl.abs(y), axis=1)
    scale_raw = tl.maximum(_absmax / bit8_max, eps)
    exponent = tl.ceil(tl.log2(scale_raw))
    y_s = tl.exp2(exponent)
    y_q = tl.clamp(y / y_s[:, None], bit8_min, bit8_max).to(out_ptr.dtype.element_ty)

    out_base = row.to(tl.int64) * out_stride_row
    tl.store(out_ptr + out_base + cols, tl.reshape(y_q, (BLOCK,)), mask=col_mask)

    group_ids = pack_col * PACK + tl.arange(0, PACK)
    group_mask = group_ids < groups_per_row
    exponent_biased = tl.where(
        group_mask, tl.clamp(exponent + 127.0, 0.0, 255.0), 0.0
    ).to(tl.uint32)
    packed_scale = tl.sum(exponent_biased << (tl.arange(0, PACK) * 8))
    scale_ptr_offset = pack_col.to(tl.int64) * scale_col_stride + row.to(tl.int64)
    tl.store(scale_ptr + scale_ptr_offset, packed_scale)

    if ENABLE_PDL:
        # Both activation values and packed scales are ready for DeepGEMM 2.
        tl.extra.cuda.gdc_launch_dependents()


def fused_swiglu_fp8_ue8m0(
    gate_up: torch.Tensor,
    swiglu_limit: float = 0.0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    *,
    enable_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU activation + FP8 UE8M0 block-scale quantization.

    Reads a ``[M, 2*N]`` gate_up tensor (gate in the first half, up in the
    second half), applies ``clamp + SiLU(gate) * up``, and quantizes the
    result to FP8 E4M3 with UE8M0 packed block scales in one kernel pass.

    Args:
        gate_up: ``[M, 2*N]`` tensor (BF16 or FP8; cast to float32 internally).
        swiglu_limit: Clamp bound. 0 or negative disables clamping.
        swiglu_alpha: Sigmoid multiplier applied to the gate.
        swiglu_beta: Value added to the up projection before multiplication.
        enable_pdl: Join an SM90+ Programmatic Dependent Launch chain, defaulting
            to the platform setting. The kernel waits for the preceding producer
            before reading ``gate_up`` and releases the following dependent after
            writing both outputs.

    Returns:
        ``(fp8_out, scale)``: ``fp8_out`` is ``[M, N]`` float8_e4m3fn,
        ``scale`` is UE8M0 packed int32 column-major TMA-aligned.
    """
    assert gate_up.ndim == 2, f"Expected 2D input, got {gate_up.ndim}D"
    M, two_N = gate_up.shape
    assert two_N % 2 == 0
    N = two_N // 2
    assert N % 128 == 0, f"N={N} must be multiple of 128 for UE8M0 group_size=128"

    GROUP_SIZE = 128
    dtype = torch.float8_e4m3fn
    info = torch.finfo(dtype)

    out = torch.empty((M, N), device=gate_up.device, dtype=dtype)
    # Every packed word, including tail bytes, is overwritten by the fused
    # kernel. Allocate directly so a zero-fill kernel does not break the
    # DeepGEMM 1 -> SwiGLU PDL chain.
    groups_per_row = N // GROUP_SIZE
    aligned_m = (M + 3) // 4 * 4
    packed_groups = (groups_per_row + 3) // 4
    scale_base = torch.empty(
        (packed_groups, aligned_m), device=gate_up.device, dtype=torch.int32
    )
    scale = scale_base.transpose(0, 1)[:M, :]

    PACK = 4
    packs_per_row = (groups_per_row + PACK - 1) // PACK
    num_programs = M * packs_per_row
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _fused_swiglu_fp8_ue8m0_kernel[(num_programs,)](
        gate_up,
        out,
        scale,
        M,
        N,
        gate_up.stride(0),
        out.stride(0),
        scale.stride(-1),
        swiglu_limit if swiglu_limit is not None and swiglu_limit > 0 else 0.0,
        swiglu_alpha,
        swiglu_beta,
        1e-10,
        bit8_min=info.min,
        bit8_max=info.max,
        GROUP_SIZE=GROUP_SIZE,
        PACK=PACK,
        ENABLE_PDL=enable_pdl,
        num_warps=2,
        num_stages=1,
        **pdl_kwargs,
    )

    return out, scale


@triton.jit
def _fused_swiglu_fp8_ue8m0_masked_packed_row(
    gate_up_ptr,
    out_ptr,
    scale_ptr,
    expert,
    row,
    pack_col,
    N: tl.constexpr,
    gate_up_stride_e,
    gate_up_stride_m,
    out_stride_e,
    out_stride_m,
    scale_stride_e,
    scale_stride_m,
    scale_stride_p,
    eps,
    bit8_min,
    bit8_max,
    GROUP_SIZE: tl.constexpr,
    PACK: tl.constexpr,
):
    """Process one expert row and one four-scale pack."""
    groups_per_row: tl.constexpr = N // GROUP_SIZE
    BLOCK: tl.constexpr = GROUP_SIZE * PACK
    col0 = pack_col * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    col_mask = cols < N
    gate_base = (
        expert.to(tl.int64) * gate_up_stride_e + row.to(tl.int64) * gate_up_stride_m
    )
    gate = tl.load(gate_up_ptr + gate_base + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(gate_up_ptr + gate_base + N + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )

    y = tl.reshape(gate * tl.sigmoid(gate) * up, (PACK, GROUP_SIZE))
    _absmax = tl.max(tl.abs(y), axis=1)
    scale_raw = tl.maximum(_absmax / bit8_max, eps)
    exponent = tl.ceil(tl.log2(scale_raw))
    y_s = tl.exp2(exponent)
    y_q = tl.clamp(y / y_s[:, None], bit8_min, bit8_max).to(out_ptr.dtype.element_ty)

    out_base = expert.to(tl.int64) * out_stride_e + row.to(tl.int64) * out_stride_m
    tl.store(
        out_ptr + out_base + cols,
        tl.reshape(y_q, (BLOCK,)),
        mask=col_mask,
    )

    group_ids = pack_col * PACK + tl.arange(0, PACK)
    group_mask = group_ids < groups_per_row
    exponent_biased = tl.where(
        group_mask, tl.clamp(exponent + 127.0, 0.0, 255.0), 0.0
    ).to(tl.uint32)
    packed_scale = tl.sum(exponent_biased << (tl.arange(0, PACK) * 8))
    scale_offset = (
        expert.to(tl.int64) * scale_stride_e
        + row.to(tl.int64) * scale_stride_m
        + pack_col.to(tl.int64) * scale_stride_p
    )
    tl.store(scale_ptr + scale_offset, packed_scale)


@triton.jit
def _fused_swiglu_fp8_ue8m0_masked_packed_kernel(
    gate_up_ptr,
    out_ptr,
    scale_ptr,
    masked_m_ptr,
    N: tl.constexpr,
    gate_up_stride_e,
    gate_up_stride_m,
    out_stride_e,
    out_stride_m,
    scale_stride_e,
    scale_stride_m,
    scale_stride_p,
    eps,
    bit8_min,
    bit8_max,
    GROUP_SIZE: tl.constexpr,
    PACK: tl.constexpr,
    ROW_SPLITS: tl.constexpr,
    USE_ROW_LOOP: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Masked SwiGLU quantization writing DeepGEMM's packed scale layout."""
    pid = tl.program_id(0)
    expert = tl.program_id(1)
    groups_per_row: tl.constexpr = N // GROUP_SIZE
    packs_per_row: tl.constexpr = (groups_per_row + PACK - 1) // PACK

    if ENABLE_PDL:
        # The first masked DeepGEMM owns ``gate_up``. The row-count tensor is
        # already available, but waiting here keeps every source load behind
        # the producer's completion point.
        tl.extra.cuda.gdc_wait()

    valid_rows = tl.load(masked_m_ptr + expert)

    if USE_ROW_LOOP:
        # Sparse decode: launch a bounded number of row splits per expert and
        # let each CTA walk only valid rows. This avoids scheduling one CTA for
        # every row in DeepEP's heavily over-provisioned capacity buffer.
        pack_col = pid // ROW_SPLITS
        row = pid % ROW_SPLITS
        while row < valid_rows:
            _fused_swiglu_fp8_ue8m0_masked_packed_row(
                gate_up_ptr,
                out_ptr,
                scale_ptr,
                expert,
                row,
                pack_col,
                N,
                gate_up_stride_e,
                gate_up_stride_m,
                out_stride_e,
                out_stride_m,
                scale_stride_e,
                scale_stride_m,
                scale_stride_p,
                eps,
                bit8_min,
                bit8_max,
                GROUP_SIZE,
                PACK,
            )
            row += ROW_SPLITS
    else:
        # Dense/full-capacity fallback: retain one CTA per row and pack so full
        # loads keep the original parallelism and do not serialize row work.
        row = pid // packs_per_row
        pack_col = pid % packs_per_row
        if row >= valid_rows:
            # Block termination implicitly signals PDL completion, so invalid
            # capacity rows retain the fast early-exit path.
            return
        _fused_swiglu_fp8_ue8m0_masked_packed_row(
            gate_up_ptr,
            out_ptr,
            scale_ptr,
            expert,
            row,
            pack_col,
            N,
            gate_up_stride_e,
            gate_up_stride_m,
            out_stride_e,
            out_stride_m,
            scale_stride_e,
            scale_stride_m,
            scale_stride_p,
            eps,
            bit8_min,
            bit8_max,
            GROUP_SIZE,
            PACK,
        )

    if ENABLE_PDL:
        # Release the second masked DeepGEMM only after every active row has
        # stored both its FP8 values and its packed UE8M0 scales.
        tl.extra.cuda.gdc_launch_dependents()


def _masked_swiglu_row_splits(capacity: int, expected_m: int | None) -> int:
    """Choose bounded row parallelism without reading device-side masks."""
    if expected_m is None:
        return capacity
    expected_m = int(expected_m)
    if expected_m <= 0:
        raise ValueError(f"expected_m must be positive, got {expected_m}")

    # Two-way over-provisioning absorbs ordinary router imbalance. A minimum of
    # 16 splits protects a hot expert while still shrinking Qwen3.5 EP4's
    # sparse grid from 65,536 CTAs to 1,024 CTAs.
    target = max(16, min(expected_m, capacity) * 2)
    power_of_two = 1 << (target - 1).bit_length()
    return min(capacity, power_of_two)


def fused_swiglu_fp8_ue8m0_masked_packed(
    gate_up: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int | None = None,
    *,
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused masked SwiGLU and FP8 quantization with packed UE8M0 scales.

    This is the decode-oriented counterpart of
    :func:`fused_swiglu_fp8_ue8m0`. It writes the packed int32, MN-major,
    TMA-aligned scale tensor consumed directly by DeepGEMM, avoiding a scale
    clear followed by separate transpose and pack kernels. Rows beyond each
    expert's ``masked_m`` are left uninitialized because masked grouped GEMM
    never reads them.

    Args:
        gate_up: ``[experts, capacity, 2*N]`` BF16 gate/up activations.
        masked_m: ``[experts]`` int32 valid-row counts.
        expected_m: Host-side estimate of valid rows per expert. Sparse launches
            use it only to choose row parallelism; ``masked_m`` remains the
            correctness bound. ``None`` retains one CTA per capacity row.
        enable_pdl: Join an SM90+ Programmatic Dependent Launch chain. The
            kernel waits for the preceding masked GEMM before reading
            ``gate_up`` and releases the following GEMM after its stores.

    Returns:
        A pair ``(out, scales)``. ``out`` has shape
        ``[experts, capacity, N]`` and FP8 E4M3 dtype. ``scales`` is an int32
        view of shape ``[experts, capacity, ceil((N / 128) / 4)]`` with
        MN-major, four-exponents-per-word UE8M0 packing.
    """
    assert gate_up.ndim == 3, f"Expected 3D input, got {gate_up.ndim}D"
    num_experts, capacity, two_N = gate_up.shape
    assert two_N % 2 == 0
    N = two_N // 2
    GROUP_SIZE = 128
    PACK = 4
    assert N % GROUP_SIZE == 0, f"N={N} must be a multiple of {GROUP_SIZE}"
    assert masked_m.shape == (num_experts,)
    assert masked_m.dtype == torch.int32

    out = torch.empty(
        (num_experts, capacity, N),
        dtype=torch.float8_e4m3fn,
        device=gate_up.device,
    )
    groups_per_row = N // GROUP_SIZE
    packs_per_row = (groups_per_row + PACK - 1) // PACK
    aligned_capacity = (capacity + 3) // 4 * 4
    scale_base = torch.empty(
        (num_experts, packs_per_row, aligned_capacity),
        dtype=torch.int32,
        device=gate_up.device,
    )
    scales = scale_base.transpose(1, 2)[:, :capacity, :]

    row_splits = _masked_swiglu_row_splits(capacity, expected_m)
    use_row_loop = row_splits < capacity
    grid_rows = row_splits if use_row_loop else capacity
    info = torch.finfo(out.dtype)
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _fused_swiglu_fp8_ue8m0_masked_packed_kernel[
        (grid_rows * packs_per_row, num_experts)
    ](
        gate_up,
        out,
        scales,
        masked_m,
        N,
        gate_up.stride(0),
        gate_up.stride(1),
        out.stride(0),
        out.stride(1),
        scales.stride(0),
        scales.stride(1),
        scales.stride(2),
        1e-10,
        bit8_min=info.min,
        bit8_max=info.max,
        GROUP_SIZE=GROUP_SIZE,
        PACK=PACK,
        ROW_SPLITS=row_splits,
        USE_ROW_LOOP=use_row_loop,
        ENABLE_PDL=enable_pdl,
        num_warps=2,
        num_stages=1,
        **pdl_kwargs,
    )
    return out, scales


@triton.jit
def _rmsnorm_gated_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    eps,
    gate_stride,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, head_dim)
    mask_h = offs_h < num_heads
    idx = offs_h[:, None] * head_dim + offs_d[None, :]
    x_row = x_ptr + token * (num_heads * head_dim)
    out_row = out_ptr + token * (num_heads * head_dim)
    gate_row = gate_ptr + token * gate_stride
    w = tl.load(weight_ptr + offs_d).to(tl.float32)
    g = tl.load(gate_row + idx, mask=mask_h[:, None], other=0.0).to(tl.float32)
    if ENABLE_PDL:
        # Release the next kernel at once; its own wait orders it after this one.
        tl.extra.cuda.gdc_launch_dependents()
        # Gate and norm weight are independent of the KDA primary. Delay only
        # the attention-output read until every primary CTA has completed.
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_row + idx, mask=mask_h[:, None], other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / head_dim
    rsig = tl.math.rsqrt(var + eps)
    y = x * rsig[:, None] * w[None, :] * tl.sigmoid(g)
    tl.store(out_row + idx, y.to(out_ptr.dtype.element_ty), mask=mask_h[:, None])


@triton.jit(do_not_specialize=["total_rows"])
def _rmsnorm_gated_rows_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    eps,
    gate_stride,
    total_rows,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """``_rmsnorm_gated_kernel`` over ``BLOCK_R`` (token, head) rows per program.

    Heads are not padded to a power of two. One wave over ``BLOCK_R`` rows,
    the per-token kernel's per-wave share of its padded heads, lays a head's
    values on lanes as that kernel does, so the sums of squares (and every
    output bit) match it.
    """
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = rows < total_rows
    rows = rows.to(tl.int64)
    offs_d = tl.arange(0, head_dim)
    gate_rows = (rows // num_heads) * gate_stride + (rows % num_heads) * head_dim
    idx = rows[:, None] * head_dim + offs_d[None, :]
    w = tl.load(weight_ptr + offs_d).to(tl.float32)
    g = tl.load(
        gate_ptr + gate_rows[:, None] + offs_d[None, :], mask=mask[:, None], other=0.0
    ).to(tl.float32)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + idx, mask=mask[:, None], other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / head_dim
    rsig = tl.math.rsqrt(var + eps)
    y = x * rsig[:, None] * w[None, :] * tl.sigmoid(g)
    tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask[:, None])


def rmsnorm_gated_sigmoid(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Per-head RMSNorm fused with a sigmoid output gate: ``rmsnorm(x)*w*sigmoid(g)``.

    Args:
        x: ``[num_tokens, num_heads*head_dim]`` bf16 input (contiguous).
        gate: same shape as ``x`` with unit inner stride; raw gate logits.
        weight: ``[head_dim]`` RMSNorm weight.
        eps: RMSNorm epsilon.
        num_heads / head_dim: per-head norm geometry.
        enable_pdl: Whether to release the next kernel at entry and prefetch
            gate/weight before waiting for the immediately preceding
            programmatic-launch primary.

    Returns:
        ``[num_tokens, num_heads*head_dim]`` tensor of ``x``'s dtype.
    """
    assert x.is_contiguous() and gate.shape == x.shape and gate.stride(-1) == 1
    out = torch.empty_like(x)
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    block_h = triton.next_power_of_2(num_heads)
    # Below four padded heads the per-token kernel splits a head across waves.
    if current_platform().is_amd and block_h >= 4:
        total_rows = x.shape[0] * num_heads
        _rmsnorm_gated_rows_kernel[(triton.cdiv(total_rows, block_h // 4),)](
            x,
            gate,
            weight,
            out,
            eps,
            gate.stride(0),
            total_rows,
            num_heads=num_heads,
            head_dim=head_dim,
            BLOCK_R=block_h // 4,
            ENABLE_PDL=enable_pdl,
            num_warps=1,
            **pdl_kwargs,
        )
        return out
    _rmsnorm_gated_kernel[(x.shape[0],)](
        x,
        gate,
        weight,
        out,
        eps,
        gate.stride(0),
        num_heads=num_heads,
        head_dim=head_dim,
        BLOCK_H=block_h,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _add3_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    n_cols,
    stride_a,
    stride_b,
    stride_c,
    stride_o,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < n_cols

    if ENABLE_PDL:
        # Wait for the predecessor's stores; release dependents immediately.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    a = tl.load(a_ptr + row * stride_a + col, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + row * stride_b + col, mask=mask).to(tl.float32)
    c = tl.load(c_ptr + row * stride_c + col, mask=mask).to(tl.float32)
    tl.store(
        out_ptr + row * stride_o + col,
        (a + b + c).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def add3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Elementwise ``a + b + c`` in one kernel (fp32 accumulate, a's dtype out).

    Args:
        a/b/c: same-shape contiguous CUDA tensors.

    Returns:
        New tensor of ``a``'s dtype.
    """
    assert a.shape == b.shape == c.shape and a.dim() == 2
    # Row-strided views welcome (e.g. column slices); inner dim must be dense.
    assert a.stride(1) == b.stride(1) == c.stride(1) == 1
    if a.numel() == 0 or not a.is_cuda:
        return a + b + c
    rows, cols = a.shape
    out = torch.empty_like(a, memory_format=torch.contiguous_format)
    BLOCK = 1024
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _add3_kernel[(rows, (cols + BLOCK - 1) // BLOCK)](
        a,
        b,
        c,
        out,
        cols,
        a.stride(0),
        b.stride(0),
        c.stride(0),
        out.stride(0),
        BLOCK=BLOCK,
        ENABLE_PDL=enable_pdl,
        **pdl_kwargs,
    )
    return out


@triton.jit(do_not_specialize=["n_tokens"])
def _attnres_partial_kernel(
    blocks_ptr,  # [KB, T, H]
    wp_ptr,  # [Q, H] precomputed rms_w * res_w per query
    m_ptr,  # [Q, T]
    s_ptr,  # [Q, T]
    acc_ptr,  # [Q, T, H] fp32
    n_blocks,
    n_tokens,
    n_cols: tl.constexpr,
    stride_bk,
    stride_bt,
    eps,
    NORMALIZE_VALUES: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Online-softmax partial over the static block candidates (aux stream).

    Score weights and the running accumulator stay in registers; each block
    row is read from global memory exactly once. Program axis 1 selects the
    query. ``NORMALIZE_VALUES`` accumulates the RMS-normalized blocks instead
    of the raw ones.
    """
    t = tl.program_id(0)
    q = tl.program_id(1)
    wp_ptr += q * n_cols
    m_ptr += q * n_tokens
    s_ptr += q * n_tokens
    acc_ptr += q.to(tl.int64) * n_tokens * n_cols
    offs = tl.arange(0, BLOCK)
    n_iters: tl.constexpr = (n_cols + BLOCK - 1) // BLOCK
    tl.static_assert(n_iters == 2)

    col0 = offs
    col1 = BLOCK + offs
    mask0 = col0 < n_cols
    mask1 = col1 < n_cols

    if ENABLE_PDL:
        # The successor waits before reading our scratch; release it now so
        # it can prefetch ready weights while this partial is running.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    wp0 = tl.load(wp_ptr + col0, mask=mask0, other=0.0).to(tl.float32)
    wp1 = tl.load(wp_ptr + col1, mask=mask1, other=0.0).to(tl.float32)

    acc0 = tl.zeros([BLOCK], tl.float32)
    acc1 = tl.zeros([BLOCK], tl.float32)
    m_run = -float("inf")
    s_run = 0.0
    # Load the next block row before reducing this one, so loads overlap reductions.
    base = blocks_ptr + t * stride_bt
    next0 = tl.load(base + col0, mask=mask0 & (n_blocks > 0), other=0.0)
    next1 = tl.load(base + col1, mask=mask1 & (n_blocks > 0), other=0.0)
    b = 0
    while b < n_blocks:
        v0 = next0.to(tl.float32)
        v1 = next1.to(tl.float32)
        base = blocks_ptr + (b + 1) * stride_bk + t * stride_bt
        next0 = tl.load(base + col0, mask=mask0 & (b + 1 < n_blocks), other=0.0)
        next1 = tl.load(base + col1, mask=mask1 & (b + 1 < n_blocks), other=0.0)
        sq = tl.sum(v0 * v0) + tl.sum(v1 * v1)
        dot = tl.sum(v0 * wp0) + tl.sum(v1 * wp1)
        rsig = tl.math.rsqrt(sq / n_cols + eps)
        logit = dot * rsig
        m_new = tl.maximum(m_run, logit)
        corr = tl.exp(m_run - m_new)
        wgt = tl.exp(logit - m_new)
        if NORMALIZE_VALUES:
            v0 = v0 * rsig
            v1 = v1 * rsig
        acc0 = acc0 * corr + wgt * v0
        acc1 = acc1 * corr + wgt * v1
        s_run = s_run * corr + wgt
        m_run = m_new
        b += 1
    tl.store(acc_ptr + t * n_cols + col0, acc0, mask=mask0)
    tl.store(acc_ptr + t * n_cols + col1, acc1, mask=mask1)
    tl.store(m_ptr + t, m_run)
    tl.store(s_ptr + t, s_run)


@triton.jit
def _attnres_partial_dual_kernel(
    blocks_ptr,  # [KB, T, H]
    wp_a_ptr,  # [H] precomputed side-A rms_w * res_w
    wp_b_ptr,  # [H] side-B product
    m_a_ptr,
    s_a_ptr,
    acc_a_ptr,
    m_b_ptr,
    s_b_ptr,
    acc_b_ptr,
    n_blocks,
    n_cols: tl.constexpr,
    stride_bk,
    stride_bt,
    eps,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Two online-softmax partials over the same block sweep (aux stream).

    Side A is this layer's mlp-side mix, side B the next layer's attn-side
    mix. Both consume the identical block-snapshot set, so one kernel pays
    the global reads and the single-CTA latency once for both.
    """
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    n_iters: tl.constexpr = (n_cols + BLOCK - 1) // BLOCK
    tl.static_assert(n_iters == 2)

    col0 = offs
    col1 = BLOCK + offs
    mask0 = col0 < n_cols
    mask1 = col1 < n_cols

    if ENABLE_PDL:
        # The successor waits before reading our scratch; release it now so
        # it can prefetch ready weights while this partial is running.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    wa0 = tl.load(wp_a_ptr + col0, mask=mask0, other=0.0).to(tl.float32)
    wa1 = tl.load(wp_a_ptr + col1, mask=mask1, other=0.0).to(tl.float32)
    wb0 = tl.load(wp_b_ptr + col0, mask=mask0, other=0.0).to(tl.float32)
    wb1 = tl.load(wp_b_ptr + col1, mask=mask1, other=0.0).to(tl.float32)

    acc_a0 = tl.zeros([BLOCK], tl.float32)
    acc_a1 = tl.zeros([BLOCK], tl.float32)
    acc_b0 = tl.zeros([BLOCK], tl.float32)
    acc_b1 = tl.zeros([BLOCK], tl.float32)
    m_a = -float("inf")
    s_a = 0.0
    m_b = -float("inf")
    s_b = 0.0
    b = 0
    while b < n_blocks:
        base = blocks_ptr + b * stride_bk + t * stride_bt
        v0 = tl.load(base + col0, mask=mask0, other=0.0).to(tl.float32)
        v1 = tl.load(base + col1, mask=mask1, other=0.0).to(tl.float32)
        sq = tl.sum(v0 * v0) + tl.sum(v1 * v1)
        rsig = tl.math.rsqrt(sq / n_cols + eps)
        dot_a = tl.sum(v0 * wa0) + tl.sum(v1 * wa1)
        logit_a = dot_a * rsig
        m_an = tl.maximum(m_a, logit_a)
        corr_a = tl.exp(m_a - m_an)
        wgt_a = tl.exp(logit_a - m_an)
        acc_a0 = acc_a0 * corr_a + wgt_a * v0
        acc_a1 = acc_a1 * corr_a + wgt_a * v1
        s_a = s_a * corr_a + wgt_a
        m_a = m_an
        dot_b = tl.sum(v0 * wb0) + tl.sum(v1 * wb1)
        logit_b = dot_b * rsig
        m_bn = tl.maximum(m_b, logit_b)
        corr_b = tl.exp(m_b - m_bn)
        wgt_b = tl.exp(logit_b - m_bn)
        acc_b0 = acc_b0 * corr_b + wgt_b * v0
        acc_b1 = acc_b1 * corr_b + wgt_b * v1
        s_b = s_b * corr_b + wgt_b
        m_b = m_bn
        b += 1
    tl.store(acc_a_ptr + t * n_cols + col0, acc_a0, mask=mask0)
    tl.store(acc_a_ptr + t * n_cols + col1, acc_a1, mask=mask1)
    tl.store(m_a_ptr + t, m_a)
    tl.store(s_a_ptr + t, s_a)
    tl.store(acc_b_ptr + t * n_cols + col0, acc_b0, mask=mask0)
    tl.store(acc_b_ptr + t * n_cols + col1, acc_b1, mask=mask1)
    tl.store(m_b_ptr + t, m_b)
    tl.store(s_b_ptr + t, s_b)


@triton.jit
def _attnres_partial_pair_kernel(
    blocks_ptr,  # [KB, T, H]
    wp_ptr,  # [H] precomputed rms_w * res_w
    m_ptr,  # [T]
    s_ptr,  # [T]
    acc_ptr,  # [T, H] fp32
    n_blocks,
    n_cols: tl.constexpr,
    stride_bk,
    stride_bt,
    eps,
    BLOCK: tl.constexpr,
):
    """``_attnres_partial_kernel`` with both column halves in one [2, BLOCK] tile.

    Each half keeps its own 1-D summation tree, so results are bitwise equal on
    64-lane waves, but a block pays one cross-wave reduction per quantity
    instead of two.
    """
    t = tl.program_id(0)
    n_iters: tl.constexpr = (n_cols + BLOCK - 1) // BLOCK
    tl.static_assert(n_iters == 2)
    cols = tl.arange(0, 2)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = cols < n_cols
    wp = tl.load(wp_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([2, BLOCK], tl.float32)
    m_run = -float("inf")
    s_run = 0.0
    b = 0
    while b < n_blocks:
        base = blocks_ptr + b * stride_bk + t * stride_bt
        v = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        sq = tl.sum(tl.sum(v * v, axis=1), axis=0)
        dot = tl.sum(tl.sum(v * wp, axis=1), axis=0)
        rsig = tl.math.rsqrt(sq / n_cols + eps)
        logit = dot * rsig
        m_new = tl.maximum(m_run, logit)
        corr = tl.exp(m_run - m_new)
        wgt = tl.exp(logit - m_new)
        acc = acc * corr + wgt * v
        s_run = s_run * corr + wgt
        m_run = m_new
        b += 1
    tl.store(acc_ptr + t * n_cols + cols, acc, mask=mask)
    tl.store(m_ptr + t, m_run)
    tl.store(s_ptr + t, s_run)


@triton.jit
def _attnres_partial_dual_pair_kernel(
    blocks_ptr,  # [KB, T, H]
    wp_a_ptr,  # [H] precomputed side-A rms_w * res_w
    wp_b_ptr,  # [H] side-B product
    m_a_ptr,
    s_a_ptr,
    acc_a_ptr,
    m_b_ptr,
    s_b_ptr,
    acc_b_ptr,
    n_blocks,
    n_cols: tl.constexpr,
    stride_bk,
    stride_bt,
    eps,
    BLOCK: tl.constexpr,
):
    """``_attnres_partial_dual_kernel`` with both column halves in one [2, BLOCK] tile.

    Bitwise equal on 64-lane waves; see ``_attnres_partial_pair_kernel``.
    """
    t = tl.program_id(0)
    n_iters: tl.constexpr = (n_cols + BLOCK - 1) // BLOCK
    tl.static_assert(n_iters == 2)
    cols = tl.arange(0, 2)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = cols < n_cols
    wa = tl.load(wp_a_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wb = tl.load(wp_b_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    acc_a = tl.zeros([2, BLOCK], tl.float32)
    acc_b = tl.zeros([2, BLOCK], tl.float32)
    m_a = -float("inf")
    s_a = 0.0
    m_b = -float("inf")
    s_b = 0.0
    b = 0
    while b < n_blocks:
        base = blocks_ptr + b * stride_bk + t * stride_bt
        v = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        sq = tl.sum(tl.sum(v * v, axis=1), axis=0)
        rsig = tl.math.rsqrt(sq / n_cols + eps)
        dot_a = tl.sum(tl.sum(v * wa, axis=1), axis=0)
        logit_a = dot_a * rsig
        m_an = tl.maximum(m_a, logit_a)
        corr_a = tl.exp(m_a - m_an)
        wgt_a = tl.exp(logit_a - m_an)
        acc_a = acc_a * corr_a + wgt_a * v
        s_a = s_a * corr_a + wgt_a
        m_a = m_an
        dot_b = tl.sum(tl.sum(v * wb, axis=1), axis=0)
        logit_b = dot_b * rsig
        m_bn = tl.maximum(m_b, logit_b)
        corr_b = tl.exp(m_b - m_bn)
        wgt_b = tl.exp(logit_b - m_bn)
        acc_b = acc_b * corr_b + wgt_b * v
        s_b = s_b * corr_b + wgt_b
        m_b = m_bn
        b += 1
    tl.store(acc_a_ptr + t * n_cols + cols, acc_a, mask=mask)
    tl.store(m_a_ptr + t, m_a)
    tl.store(s_a_ptr + t, s_a)
    tl.store(acc_b_ptr + t * n_cols + cols, acc_b, mask=mask)
    tl.store(m_b_ptr + t, m_b)
    tl.store(s_b_ptr + t, s_b)


@triton.jit(do_not_specialize=["n_tokens"])
def _attnres_combine_kernel(
    prefix_ptr,  # [T, H] first candidate term
    term1_ptr,  # [T, H] second candidate term or dummy
    term2_ptr,  # [T, H] third candidate term or dummy
    cand_ptr,  # [T, H] rounded candidate destination or dummy
    wp_ptr,  # [Q, H] precomputed rms_w * res_w per query
    outw_ptr,  # [Q, H] out-norm weight or dummy
    m_ptr,  # [Q, T]
    s_ptr,  # [Q, T]
    acc_ptr,  # [Q, T, H] fp32
    out_ptr,  # [Q, T, H]; rows of one query are stride_o apart
    n_tokens,
    n_cols: tl.constexpr,
    stride_p,
    stride_o,
    eps,
    out_eps,
    NUM_TERMS: tl.constexpr,
    STORE_CANDIDATE: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    ROUND_MIX: tl.constexpr,
    HAS_OUTNORM: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    TRIGGER_FIRST: tl.constexpr,
):
    """Fold the prefix candidate into the block partial; optional out-norm.

    All operands are read once and stay register-resident. Under PDL the
    weights are prefetched before ``gdc_wait``; scratch and terms are read
    afterward, their rows hinted into L2 first. The caller must ensure the
    weights are already ready.

    The candidate is the FP32 sum of ``NUM_TERMS`` rows. ``STORE_CANDIDATE``
    sums from zero, rounds the sum once to ``cand_ptr``'s dtype, stores it
    and mixes the rounded value. Program axis 1 selects the query.
    ``ROUND_MIX`` rounds the mix to BF16 before the out-norm and store.
    """
    t = tl.program_id(0)
    q = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    n_iters: tl.constexpr = (n_cols + BLOCK - 1) // BLOCK
    tl.static_assert(n_iters == 2)
    tl.static_assert(NUM_TERMS >= 1 and NUM_TERMS <= 3)

    col0 = offs
    col1 = BLOCK + offs
    mask0 = col0 < n_cols
    mask1 = col1 < n_cols
    wp_ptr += q * n_cols
    m_ptr += q * n_tokens
    s_ptr += q * n_tokens
    acc_ptr += q.to(tl.int64) * n_tokens * n_cols
    out_ptr += q.to(tl.int64) * n_tokens * stride_o

    wp0 = tl.load(wp_ptr + col0, mask=mask0, other=0.0).to(tl.float32)
    wp1 = tl.load(wp_ptr + col1, mask=mask1, other=0.0).to(tl.float32)
    if HAS_OUTNORM:
        outw_ptr += q * n_cols
        ow0 = tl.load(outw_ptr + col0, mask=mask0, other=0.0).to(tl.float32)
        ow1 = tl.load(outw_ptr + col1, mask=mask1, other=0.0).to(tl.float32)

    # The scratch row and the earlier terms are usually older than the chain
    # and evicted from L2 by then: hint them (32 FP32 or 64 16-bit values per
    # 128-byte line) so the loads after the wait find them there. A hint
    # reads nothing into registers; one of a row the predecessor is still
    # writing only warms L2.
    line = tl.arange(0, triton.next_power_of_2(tl.cdiv(n_cols, 32)))
    prefetch_l2(acc_ptr + t * n_cols + line * 32, line * 32 < n_cols)
    row = tl.arange(0, triton.next_power_of_2(tl.cdiv(n_cols, 64))) * 64
    prefetch_l2(prefix_ptr + t * stride_p + row, row < n_cols)
    if NUM_TERMS >= 2:
        prefetch_l2(term1_ptr + t * stride_p + row, row < n_cols)
    if NUM_TERMS == 3:
        prefetch_l2(term2_ptr + t * stride_p + row, row < n_cols)
    if ENABLE_PDL:
        # The predecessor may still be writing scratch and prefix.
        if TRIGGER_FIRST:
            # Only for successors that read nothing but constants before waiting.
            tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
        if not TRIGGER_FIRST:
            tl.extra.cuda.gdc_launch_dependents()

    m_b = tl.load(m_ptr + t)
    s_b = tl.load(s_ptr + t)
    a0 = tl.load(acc_ptr + t * n_cols + col0, mask=mask0, other=0.0)
    a1 = tl.load(acc_ptr + t * n_cols + col1, mask=mask1, other=0.0)
    v0 = tl.load(prefix_ptr + t * stride_p + col0, mask=mask0, other=0.0).to(tl.float32)
    v1 = tl.load(prefix_ptr + t * stride_p + col1, mask=mask1, other=0.0).to(tl.float32)
    if STORE_CANDIDATE:
        v0 = 0.0 + v0
        v1 = 0.0 + v1
    if NUM_TERMS >= 2:
        v0 += tl.load(term1_ptr + t * stride_p + col0, mask=mask0, other=0.0).to(
            tl.float32
        )
        v1 += tl.load(term1_ptr + t * stride_p + col1, mask=mask1, other=0.0).to(
            tl.float32
        )
    if NUM_TERMS == 3:
        v0 += tl.load(term2_ptr + t * stride_p + col0, mask=mask0, other=0.0).to(
            tl.float32
        )
        v1 += tl.load(term2_ptr + t * stride_p + col1, mask=mask1, other=0.0).to(
            tl.float32
        )
    if STORE_CANDIDATE:
        c0 = v0.to(cand_ptr.dtype.element_ty)
        c1 = v1.to(cand_ptr.dtype.element_ty)
        tl.store(cand_ptr + t * stride_p + col0, c0, mask=mask0 & (q == 0))
        tl.store(cand_ptr + t * stride_p + col1, c1, mask=mask1 & (q == 0))
        v0 = c0.to(tl.float32)
        v1 = c1.to(tl.float32)
    sq = tl.sum(v0 * v0) + tl.sum(v1 * v1)
    dot = tl.sum(v0 * wp0) + tl.sum(v1 * wp1)
    rsig = tl.math.rsqrt(sq / n_cols + eps)
    logit_p = dot * rsig
    m = tl.maximum(m_b, logit_p)
    corr = tl.exp(m_b - m)
    w_p = tl.exp(logit_p - m)
    inv_s = 1.0 / (s_b * corr + w_p)
    if NORMALIZE_VALUES:
        v0 = v0 * rsig
        v1 = v1 * rsig
    mix0 = (a0 * corr + w_p * v0) * inv_s
    mix1 = (a1 * corr + w_p * v1) * inv_s
    if ROUND_MIX:
        mix0 = mix0.to(tl.bfloat16).to(tl.float32)
        mix1 = mix1.to(tl.bfloat16).to(tl.float32)

    if HAS_OUTNORM:
        mix_sq = tl.sum(mix0 * mix0) + tl.sum(mix1 * mix1)
        rsig_mix = tl.math.rsqrt(tl.div_rn(mix_sq, n_cols) + out_eps)
        tl.store(
            out_ptr + t * stride_o + col0,
            (mix0 * rsig_mix * ow0).to(out_ptr.dtype.element_ty),
            mask=mask0,
        )
        tl.store(
            out_ptr + t * stride_o + col1,
            (mix1 * rsig_mix * ow1).to(out_ptr.dtype.element_ty),
            mask=mask1,
        )
    else:
        tl.store(
            out_ptr + t * stride_o + col0,
            mix0.to(out_ptr.dtype.element_ty),
            mask=mask0,
        )
        tl.store(
            out_ptr + t * stride_o + col1,
            mix1.to(out_ptr.dtype.element_ty),
            mask=mask1,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def attnres_partial(blocks, wp, eps, scratch):
    """Blocks-side online-softmax partial. scratch = (m [T], s [T], acc [T,H] fp32)."""
    KB, T, H = blocks.shape
    m, s_, acc = scratch
    if current_platform().is_amd:
        _attnres_partial_pair_kernel[(T,)](
            blocks,
            wp,
            m,
            s_,
            acc,
            KB,
            n_cols=H,
            stride_bk=blocks.stride(0),
            stride_bt=blocks.stride(1),
            eps=eps,
            BLOCK=4096,
            num_warps=8,
        )
        return
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _attnres_partial_kernel[(T,)](
        blocks,
        wp,
        m,
        s_,
        acc,
        KB,
        T,
        n_cols=H,
        stride_bk=blocks.stride(0),
        stride_bt=blocks.stride(1),
        eps=eps,
        NORMALIZE_VALUES=False,
        BLOCK=4096,
        ENABLE_PDL=enable_pdl,
        num_warps=8,
        **pdl_kwargs,
    )


def attnres_partial_dual(blocks, wp_a, wp_b, eps, scratch_a, scratch_b):
    """Both mix partials (mlp-side A, next-layer attn-side B) in one sweep.

    Args:
        blocks: ``[KB, T, H]`` block snapshots shared by both sides.
        wp_a/wp_b: precomputed ``rms_w * res_w`` products per side (``[H]``).
        eps: shared RMS epsilon.
        scratch_a/scratch_b: (m [T], s [T], acc [T, H] fp32) per side.
    """
    KB, T, H = blocks.shape
    m_a, s_a, acc_a = scratch_a
    m_b, s_b, acc_b = scratch_b
    if current_platform().is_amd:
        _attnres_partial_dual_pair_kernel[(T,)](
            blocks,
            wp_a,
            wp_b,
            m_a,
            s_a,
            acc_a,
            m_b,
            s_b,
            acc_b,
            KB,
            n_cols=H,
            stride_bk=blocks.stride(0),
            stride_bt=blocks.stride(1),
            eps=eps,
            BLOCK=4096,
            num_warps=8,
        )
        return
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _attnres_partial_dual_kernel[(T,)](
        blocks,
        wp_a,
        wp_b,
        m_a,
        s_a,
        acc_a,
        m_b,
        s_b,
        acc_b,
        KB,
        n_cols=H,
        stride_bk=blocks.stride(0),
        stride_bt=blocks.stride(1),
        eps=eps,
        BLOCK=4096,
        ENABLE_PDL=enable_pdl,
        num_warps=8,
        **pdl_kwargs,
    )


def attnres_combine(prefix, wp, out_norm_w, eps, scratch, out):
    """Merge the prefix candidate into the partial; optional fused out-norm.

    Args:
        prefix: ``[T, H]`` residual stream.
        scratch: (m, s, acc) from :func:`attnres_partial`.
        out: ``[T, H]`` mixed (and out-normed) hidden destination.

    Returns:
        ``out``.
    """
    T, H = prefix.shape
    m, s_, acc = scratch
    enable_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _attnres_combine_kernel[(T,)](
        prefix,
        prefix,
        prefix,
        prefix,
        wp,
        out_norm_w if out_norm_w is not None else wp,
        m,
        s_,
        acc,
        out,
        T,
        n_cols=H,
        stride_p=prefix.stride(0),
        stride_o=out.stride(0),
        eps=eps,
        out_eps=eps,
        NUM_TERMS=1,
        STORE_CANDIDATE=False,
        NORMALIZE_VALUES=False,
        ROUND_MIX=True,
        HAS_OUTNORM=out_norm_w is not None,
        BLOCK=4096,
        num_warps=8,
        ENABLE_PDL=enable_pdl,
        TRIGGER_FIRST=False,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _relu2_kernel(
    x_ptr,
    out_ptr,
    fp8_scale_ptr,
    stride_x,
    stride_out,
    n_cols,
    BLOCK: tl.constexpr,
    HAS_FP8: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    if HAS_FP8:
        inv_scale = 1.0 / tl.load(fp8_scale_ptr).to(tl.float32)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    y = tl.maximum(x, 0.0)
    y = y * y
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if HAS_FP8:
        # Quantize the activation-dtype square, as the consumer would.
        y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        y = tl.clamp(y * inv_scale, -_RELU2_FP8_MAX, _RELU2_FP8_MAX)
    tl.store(
        out_ptr + row * stride_out + cols, y.to(out_ptr.dtype.element_ty), mask=mask
    )


def relu2(
    x: torch.Tensor, out: torch.Tensor, *, fp8_scale: torch.Tensor | None
) -> torch.Tensor:
    """Squared ReLU, ``relu(x) ** 2`` in FP32, optionally quantized to static FP8.

    Args:
        x: ``[M, N]`` input, rows may be strided but columns dense.
        out: ``[M, N]`` output; FP8 exactly when ``fp8_scale`` is given.
        fp8_scale: One-element FP32 dequant scale of the consuming linear.

    Returns:
        ``out``.
    """
    if x.dim() != 2 or out.shape != x.shape or x.stride(1) != 1 or out.stride(1) != 1:
        raise ValueError("relu2 operands must be [M, N] with dense columns")
    if (fp8_scale is not None) != (out.dtype == torch.float8_e4m3fn):
        raise ValueError("relu2 writes FP8 exactly when fp8_scale is given")
    rows, cols = x.shape
    if rows == 0:
        return out
    block = 1024
    enable_pdl = pdl_enabled()
    _relu2_kernel[(rows, triton.cdiv(cols, block))](
        x,
        out,
        x if fp8_scale is None else fp8_scale,
        x.stride(0),
        out.stride(0),
        cols,
        BLOCK=block,
        HAS_FP8=fp8_scale is not None,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return out


@triton.jit(do_not_specialize=["stride_x", "stride_out", "n_cols"])
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    stride_x,
    stride_out,
    n_cols,
    clamp_scale,
    inv_clamp_scale,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Apply ``relu(clamp_scale * tanh(x / clamp_scale)) ** 2`` in FP32.

    Matches the NemoChonk dense/shared MLP rounding point: keeps FP32 through ``tanh``, ``relu``, and the square, rounding once on the
    store to ``out_ptr``'s dtype.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    # Propagate NaNs: ``NaN < 0.0`` is False so NaNs survive to the square.
    positive = tl.where(clamped < 0.0, 0.0, clamped)
    y = positive * positive
    tl.store(
        out_ptr + row * stride_out + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def clamped_relu2(
    x: torch.Tensor,
    *,
    clamp_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tanh-clamped squared ReLU: ``relu(L * tanh(x / L)) ** 2``.

    Evaluates ``tanh``, ``relu``, and the square in FP32 and rounds once on
    store, matching the NemoChonk dense and shared-expert MLPs.

    Args:
        x: Floating-point GPU tensor with a contiguous last dimension.
        clamp_scale: Positive tanh soft-clamp scale ``L`` (e.g. ``16.0``).
        out: Optional output tensor matching ``x``'s shape, dtype, and device
            with a contiguous last dimension.

    Returns:
        Output tensor of ``x``'s shape and dtype (``out`` when supplied).
    """
    if isinstance(clamp_scale, bool) or clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
    if not x.is_cuda:
        raise ValueError("clamped_relu2 requires a GPU tensor")
    if x.ndim == 0 or x.stride(-1) != 1:
        raise ValueError("clamped_relu2 requires >= 1D input with stride(-1) == 1")
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out must match x's shape, dtype, and device")
        if out.stride(-1) != 1:
            raise ValueError("out must have stride(-1) == 1")
    if x.numel() == 0:
        return out
    cols = x.shape[-1]
    if x.ndim == 2:
        flat_x = x
    else:
        flat_x = x.contiguous().reshape(-1, cols)
    kernel_out = (
        out
        if out.ndim == 2 or out.is_contiguous()
        else torch.empty_like(out, memory_format=torch.contiguous_format)
    )
    flat_out = kernel_out if kernel_out.ndim == 2 else kernel_out.reshape(-1, cols)
    rows = flat_x.shape[0]
    block = 1024
    enable_pdl = pdl_enabled()
    inv_cap, cap32 = tanh_softcap_scalars(float(clamp_scale))
    _clamped_relu2_kernel[(rows, triton.cdiv(cols, block))](
        flat_x,
        flat_out,
        flat_x.stride(0),
        flat_out.stride(0),
        cols,
        cap32,
        inv_cap,
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    if kernel_out is not out:
        out.copy_(kernel_out)
    return out


# Launch options of the softcap pass: FP contraction off and libdevice's non-FTZ
# path, as Torch's CUDA kernels compute (no fast math, denormals kept).
_TANH_SOFTCAP_BLOCK = 2048
_IS_HIP = tl.constexpr(torch.version.hip is not None)
_TANH_SOFTCAP_LAUNCH_OPTIONS = dict(
    num_warps=4,
    enable_fp_fusion=False,
    **({} if torch.version.hip else {"enable_reflect_ftz": False}),
)


@triton.jit
def _mul_rn_f32(left, right):
    """One correctly rounded FP32 multiply (``mul.rn.f32``, non-FTZ) that the
    compiler cannot fuse."""
    if _IS_HIP:
        # HIP launches disable FP contraction; use the portable FP32 multiply.
        return left * right
    return mul_rn_f32(left, right)


@triton.jit
def tanh_softcap_value(x, inv_cap, cap):
    """:func:`tanh_softcap` of FP32 ``x`` in registers, the kernel's steps:
    ``inv_cap`` and ``cap`` are :func:`tanh_softcap_scalars`."""
    # Torch's three FP32 kernels in their order: ``x / cap`` is ``x * fl32(1 /
    # cap)`` (a CPU-scalar divisor), then ``tanhf``, then ``* cap``.
    y = _mul_rn_f32(x, inv_cap)
    y = libdevice.tanh(y)
    return _mul_rn_f32(y, cap)


@triton.jit
def _tanh_softcap_kernel(
    x_ptr,
    out_ptr,
    stride_x,
    n_cols,
    inv_cap,
    cap,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask).to(tl.float32)
    y = tanh_softcap_value(x, inv_cap, cap)
    tl.store(out_ptr + row * n_cols + cols, y, mask=mask)


@functools.lru_cache(maxsize=16)
def tanh_softcap_scalars(cap: float) -> tuple[float, float]:
    """``(fl32(1 / fl32(cap)), fl32(cap))``: the FP32 operands Torch multiplies by
    in ``x / cap`` and ``* cap`` when ``cap`` is a Python scalar.

    Torch divides an FP32 tensor by a CPU scalar as a multiply by the scalar's FP32
    reciprocal, computed on the host in FP32 (``div_true_kernel_cuda``); the
    multiply takes the scalar rounded to FP32.
    """
    cap32 = torch.tensor(cap, dtype=torch.float32)
    return (torch.ones((), dtype=torch.float32) / cap32).item(), cap32.item()


def tanh_softcap_cap_normal(cap: object) -> bool:
    """Whether ``cap`` is a real number whose FP32 rounding and FP32 reciprocal
    are positive normal numbers (the kernel takes both as FP32 operands)."""
    if isinstance(cap, bool) or not isinstance(cap, (int, float)):
        return False
    inv_cap, cap32 = tanh_softcap_scalars(cap)
    normal = 2.0**-126
    return normal <= cap32 < float("inf") and normal <= inv_cap < float("inf")


def tanh_softcap_rejection(x: torch.Tensor, cap: float) -> str:
    """Why :func:`tanh_softcap` cannot serve this call; empty when admitted.

    Metadata only: ``cap`` as :func:`tanh_softcap_cap_normal` admits it, ``x`` a
    2-D BF16, FP16 or FP32 CUDA tensor with dense columns.
    """
    if not tanh_softcap_cap_normal(cap):
        return (
            "cap must be a real number that rounds to a positive normal FP32 "
            f"with a normal reciprocal, got {cap!r}"
        )
    if x.dim() != 2:
        return f"x must be 2-D, got {x.dim()}-D"
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"x must be BF16, FP16 or FP32, got {x.dtype}"
    if x.stride(1) != 1:
        return f"x must have dense columns, got strides {tuple(x.stride())}"
    if not x.is_cuda:
        return f"x must be a CUDA tensor, got device {x.device}"
    return ""


def tanh_softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """``(x.float() / cap).tanh() * cap`` in one pass, byte for byte.

    The FP32 statement is three elementwise kernels after the cast; this kernel
    reads ``x`` once and writes the FP32 result once, with the same operations in
    the same order: ``x * fl32(1 / cap)`` and ``* cap`` as single ``mul.rn.f32``
    and libdevice ``tanhf`` (non-FTZ), the function Torch's CUDA ``tanh`` calls.

    Args:
        x: ``[rows, cols]`` BF16, FP16 or FP32 CUDA logits with dense columns
            (rows may be strided).
        cap: The soft cap (see :func:`tanh_softcap_rejection`).

    Returns:
        A fresh contiguous FP32 ``[rows, cols]`` tensor.

    Raises:
        ValueError: :func:`tanh_softcap_rejection` rejects the call.
    """
    rejection = tanh_softcap_rejection(x, cap)
    if rejection:
        raise ValueError(f"tanh_softcap cannot serve this call: {rejection}")
    inv_cap, cap32 = tanh_softcap_scalars(cap)
    rows, cols = x.shape
    out = torch.empty((rows, cols), dtype=torch.float32, device=x.device)
    if out.numel() == 0:
        return out
    _tanh_softcap_kernel[(rows, triton.cdiv(cols, _TANH_SOFTCAP_BLOCK))](
        x,
        out,
        x.stride(0),
        cols,
        inv_cap,
        cap32,
        BLOCK=_TANH_SOFTCAP_BLOCK,
        **_TANH_SOFTCAP_LAUNCH_OPTIONS,
    )
    return out
