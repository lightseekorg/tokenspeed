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

"""Absorbed MLA value projection and optional output gate for gfx1250."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _WARP_BASES_4,
    _WARP_BASES_8,
    _WARP_BASES_N4,
    _launch_wmma_tdm_dense_tiles,
)

_LANES = gl.constexpr(32)
_BLOCK_N = 32
_NUM_WARPS = 4

_GROUPED_VALUE = 128
_GROUPED_BLOCK_K = 128
_GROUPED_NUM_BUFFERS = 4
# MI455X: the smallest row tile wins until its grid passes ~192 programs, and
# 64-row tiles take 8 warps once theirs passes ~1024.
_GROUPED_MAX_PROGRAMS = 192
_GROUPED_WIDE_PROGRAMS = 1024


@gluon.jit
def gluon_mla_project_value_gfx1250(
    attention_ptr,
    weight_ptr,
    gate_ptr,
    output_ptr,
    HEADS: gl.constexpr,
    LATENT: gl.constexpr,
    VALUE: gl.constexpr,
    GATE_STRIDE_B: gl.constexpr,
    GATE_STRIDE_N: gl.constexpr,
    HAS_GATE: gl.constexpr,
    BATCHED: gl.constexpr,
    WEIGHT_K_MAJOR: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    pid = gl.program_id(0)
    num_pid_n: gl.constexpr = VALUE // BLOCK_N
    batch_head = pid // num_pid_n
    if BATCHED:
        batch = batch_head // HEADS
        head = batch_head % HEADS
    else:
        batch = 0
        head = batch_head
    pid_n = pid % num_pid_n
    layout: gl.constexpr = gl.BlockedLayout(
        [(BLOCK_N + NUM_WARPS - 1) // NUM_WARPS, LATENT // _LANES],
        [1, _LANES],
        [NUM_WARPS, 1],
        [1, 0],
    )
    n_layout: gl.constexpr = gl.SliceLayout(1, layout)
    k_layout: gl.constexpr = gl.SliceLayout(0, layout)
    offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=n_layout)
    offs_k = gl.arange(0, LATENT, layout=k_layout)
    attention = gl.amd.cdna5.buffer_load(
        attention_ptr,
        (batch_head * LATENT + offs_k).to(gl.int32),
    ).to(gl.float32)
    # Each lane holds LATENT // 32 consecutive k of its rows: k-major weights
    # load them as 128-bit vectors, [latent, value] ones one element at a time.
    weight_n = offs_n[:, None].to(gl.int64)
    weight_k = offs_k[None, :].to(gl.int64)
    if WEIGHT_K_MAJOR:
        weight_offsets = weight_n * LATENT + weight_k
    else:
        weight_offsets = weight_k * VALUE + weight_n
    weight = gl.amd.cdna5.buffer_load(
        weight_ptr,
        (head * LATENT * VALUE + weight_offsets).to(gl.int32),
    )
    attention = gl.convert_layout(attention[None, :], layout)
    projected = gl.sum(weight.to(gl.float32) * attention, axis=1)
    projected = projected.to(gl.bfloat16).to(gl.float32)
    if HAS_GATE:
        gate = gl.load(
            gate_ptr + batch * GATE_STRIDE_B + (head * VALUE + offs_n) * GATE_STRIDE_N
        ).to(gl.float32)
        projected *= 1.0 / (1.0 + gl.exp(-gate))
    gl.store(
        output_ptr + batch_head * VALUE + offs_n,
        projected.to(output_ptr.dtype.element_ty),
    )


def launch_gluon_mla_project_value_gfx1250(
    attention: torch.Tensor,
    weight: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project BF16 latent rows per head and optionally apply a sigmoid gate.

    Args:
        attention: Contiguous BF16 latent values shaped ``[batch, heads, latent]``.
        weight: BF16 projection weights shaped ``[heads, latent, value]``,
            contiguous or k-major (a transposed contiguous
            ``[heads, value, latent]``).
        gate: Optional BF16 sigmoid gate shaped ``[batch, heads * value]``
            with a contiguous inner dimension.
        out: Optional contiguous BF16 output shaped ``[batch, heads * value]``.

    Returns:
        The projected values in ``out`` when supplied, otherwise a new tensor.
    """

    heads, latent, value = weight.shape
    batch = attention.shape[0]
    expected_attention = (batch, heads, latent)
    expected_output = (batch, heads * value)
    weight_k_major = weight.transpose(1, 2).is_contiguous()
    for tensor, shape, contiguous, name in (
        (attention, expected_attention, attention.is_contiguous(), "attention"),
        (
            weight,
            (heads, latent, value),
            weight_k_major or weight.is_contiguous(),
            "weight",
        ),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(f"MLA value projection requires {name} {shape}")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"MLA value projection requires BF16 {name}")
        if not tensor.is_cuda or not contiguous or tensor.device != attention.device:
            raise ValueError(
                f"MLA value projection requires contiguous colocated {name}"
            )
    if gate is not None:
        if gate.shape != expected_output or gate.dtype != torch.bfloat16:
            raise ValueError(
                f"MLA value projection requires BF16 gate {expected_output}"
            )
        if not gate.is_cuda or gate.device != attention.device or gate.stride(1) != 1:
            raise ValueError(
                "MLA value projection requires a colocated gate with "
                "contiguous inner dimension"
            )
    if out is None:
        out = attention.new_empty(expected_output)
    elif (
        tuple(out.shape) != expected_output
        or out.dtype != torch.bfloat16
        or out.device != attention.device
        or not out.is_contiguous()
    ):
        raise ValueError("MLA value projection out must be contiguous BF16")

    gate_tensor = attention if gate is None else gate
    gluon_mla_project_value_gfx1250[(batch * heads * value // _BLOCK_N,)](
        attention,
        weight,
        gate_tensor,
        out,
        HEADS=heads,
        LATENT=latent,
        VALUE=value,
        GATE_STRIDE_B=0 if gate is None else gate.stride(0),
        GATE_STRIDE_N=0 if gate is None else gate.stride(1),
        HAS_GATE=gate is not None,
        BATCHED=batch > 1,
        WEIGHT_K_MAJOR=weight_k_major,
        BLOCK_N=_BLOCK_N,
        NUM_WARPS=_NUM_WARPS,
        num_warps=_NUM_WARPS,
        num_stages=1,
        waves_per_eu=0,
    )
    return out


def _grouped_tile(batch: int, heads: int) -> tuple[int, tuple]:
    """The (block_m, warp_bases) of the grouped projection for this grid."""
    if heads * triton.cdiv(batch, 16) <= _GROUPED_MAX_PROGRAMS:
        return 16, _WARP_BASES_N4
    if heads * triton.cdiv(batch, 32) <= _GROUPED_MAX_PROGRAMS:
        return 32, _WARP_BASES_4
    if heads * triton.cdiv(batch, 64) <= _GROUPED_WIDE_PROGRAMS:
        return 64, _WARP_BASES_4
    return 64, _WARP_BASES_8


def launch_gluon_grouped_mla_project_value_gfx1250(
    attention: torch.Tensor,
    weight: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project every head's latent rows with one grouped WMMA launch.

    Args:
        attention: BF16 latent values shaped ``[batch, heads, latent]``, made
            contiguous first unless the TDM can read them in place (unit
            latent stride, 16-byte aligned rows and base).
        weight: K-major BF16 projection weights shaped ``[heads, latent,
            value]`` (a transposed contiguous ``[heads, value, latent]``).
        gate: Optional BF16 sigmoid gate shaped ``[batch, heads * value]``
            with a contiguous inner dimension.
        out: Optional contiguous BF16 output shaped ``[batch, heads * value]``.

    Returns:
        The projected values in ``out`` when supplied, otherwise a new tensor.
        Each value is rounded to BF16 before the FP32 gate, as in the
        per-row kernel.
    """

    heads, latent, value = weight.shape
    batch = attention.shape[0]
    expected_output = (batch, heads * value)
    if (
        tuple(attention.shape) != (batch, heads, latent)
        or attention.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not weight.transpose(1, 2).is_contiguous()
        or latent % _GROUPED_BLOCK_K != 0
        or value != _GROUPED_VALUE
    ):
        raise ValueError(
            "grouped MLA value projection requires BF16 attention "
            f"{(batch, heads, latent)} and k-major BF16 weights with latent a "
            f"multiple of {_GROUPED_BLOCK_K} and value {_GROUPED_VALUE}"
        )
    if (
        attention.stride(2) != 1
        or attention.stride(0) % 8
        or attention.stride(1) % 8
        or attention.data_ptr() % 16
    ):
        attention = attention.contiguous()
    if gate is not None and (
        gate.shape != expected_output
        or gate.dtype != torch.bfloat16
        or gate.stride(1) != 1
        or gate.device != attention.device
    ):
        raise ValueError(
            f"MLA value projection requires a BF16 gate {expected_output} "
            "with contiguous inner dimension"
        )
    if out is None:
        out = attention.new_empty(expected_output)
    elif (
        tuple(out.shape) != expected_output
        or out.dtype != torch.bfloat16
        or out.device != attention.device
        or not out.is_contiguous()
    ):
        raise ValueError("MLA value projection out must be contiguous BF16")
    if batch == 0:
        return out

    block_m, warp_bases = _grouped_tile(batch, heads)
    _launch_wmma_tdm_dense_tiles(
        attention,
        weight.transpose(1, 2),
        out.view(batch, heads, value),
        block_n=_GROUPED_VALUE,
        block_k=_GROUPED_BLOCK_K,
        split_k=1,
        num_buffers=_GROUPED_NUM_BUFFERS,
        block_m=block_m,
        warp_bases=warp_bases,
        gate=gate,
    )
    return out


__all__ = [
    "launch_gluon_grouped_mla_project_value_gfx1250",
    "launch_gluon_mla_project_value_gfx1250",
]
