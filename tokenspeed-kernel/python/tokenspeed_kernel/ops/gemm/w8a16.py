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

"""Weight-only block FP8 GEMM with BF16 activations and dequantization rounding."""

import torch
from tokenspeed_kernel.ops.gemm import mm, plan_dense_gemm
from tokenspeed_kernel.ops.quantization import dequantize_fp8_block
from tokenspeed_kernel.selection import (
    KernelPlan,
    NoKernelFoundError,
    resolve_kernel_override,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


def _signature():
    return format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.float8_e4m3fn),
        scales=dense_tensor_format(torch.float32),
    )


def plan_w8a16_fp8_block_mm(
    *, input_size: int, output_size: int, batch_invariant: bool
) -> KernelPlan:
    """Bind a fused weight-only leaf when its hardware and geometry are supported.

    Without such a leaf, retain the existing dequantize + planned BF16 GEMM
    contract. This choice is made once, never from a serving batch's row count.
    An explicit kernel override must resolve; it cannot select the composite.

    Args:
        input_size: Weight/input channel count K.
        output_size: Weight/output channel count N.
        batch_invariant: Whether the numerical envelope requires row invariance.

    Returns:
        A plan for the fused operation, or the existing composite's BF16 GEMM.
    """
    try:
        return KernelPlan.select(
            "gemm",
            "w8a16_fp8_block_mm",
            _signature(),
            features=frozenset({"batch_invariant"}) if batch_invariant else frozenset(),
            static_traits={
                "n": output_size,
                "k": input_size,
                "operands_aligned_16": True,
                "scales_aligned_16": True,
                "out_aligned_16": True,
            },
            variable_traits=frozenset({"m"}),
            declared_traits=frozenset(),
            solution=None,
            ignore_layout=False,
        )
    except NoKernelFoundError:
        if resolve_kernel_override("gemm", "w8a16_fp8_block_mm", None) is not None:
            raise
        return plan_dense_gemm(
            mode="mm",
            input_size=input_size,
            output_size=output_size,
            dtype=torch.bfloat16,
            batch_size=None,
            batch_invariant=batch_invariant,
        )


def validate_w8a16_fused_weight_alignment(
    codes: torch.Tensor, scales: torch.Tensor
) -> None:
    """Reject unaligned canonical weights without copying or modifying storage.

    Shared by weight loading and fused dispatch. This checks base-pointer
    alignment only; the composite BF16 GEMM path does not require it.
    """
    for name, tensor in (("codes", codes), ("scales", scales)):
        if tensor.data_ptr() % 16:
            raise ValueError(
                f"W8A16 fused projection requires a 16-byte-aligned {name} base pointer"
            )


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    # contiguous() alone preserves a contiguous view's unaligned storage offset.
    if tensor.data_ptr() % 16:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def w8a16_fp8_block_mm(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    plan: KernelPlan,
) -> torch.Tensor:
    """Compute x @ BF16(FP32(codes) * block_scale).T using a fixed GEMM plan.

    The weight codes and FP32 scales remain canonical and are read every call,
    including after a weight update. For a fused plan, codes and scales must
    have 16-byte-aligned base pointers; unaligned weights are rejected rather
    than copied on every forward. Only x is normalized to aligned contiguous
    storage. Per-row alignment is not guaranteed: providers requiring
    it must constrain the static n/k traits, including the scale-row byte width.
    Fused leaves must not requantize x or materialize a full BF16 weight matrix.
    A leaf is called positionally as
    ``leaf(x_contiguous, codes, scales, out)`` and writes ``out`` in place;
    its return value is ignored. It is never called for M == 0. Bias is added
    in place by this wrapper after the leaf, not passed to it. Fused providers
    preserve their numerical envelope, not bitwise equality with a different
    GEMM leaf.

    Args:
        x: BF16 input rows [M, K]; strided rows are accepted.
        codes: Contiguous E4M3 weight codes [N, K].
        scales: Contiguous FP32 scales [ceil(N/128), ceil(K/128)].
        bias: Optional BF16 output-channel bias [N].
        plan: Plan bound for these weight dimensions and numerical envelope.

    Returns:
        BF16 output rows [M, N], including an empty output when M is zero.
    """
    if (
        x.ndim != 2
        or codes.ndim != 2
        or x.shape[1] != codes.shape[1]
        or x.dtype is not torch.bfloat16
        or codes.dtype is not torch.float8_e4m3fn
        or scales.dtype is not torch.float32
        or x.device != codes.device
        or scales.device != codes.device
        or not codes.is_contiguous()
        or not scales.is_contiguous()
        or tuple(scales.shape)
        != ((codes.shape[0] + 127) // 128, (codes.shape[1] + 127) // 128)
    ):
        raise ValueError(
            "W8A16 requires BF16 rows, contiguous E4M3 weights and matching FP32 128x128 scales"
        )
    if bias is not None and (
        bias.shape != (codes.shape[0],)
        or bias.device != x.device
        or bias.dtype != x.dtype
    ):
        raise ValueError(
            "W8A16 bias must be a BF16 vector matching the output channels"
        )
    if plan.mode == "mm":
        return mm(x, dequantize_fp8_block(codes, scales), bias=bias, plan=plan)
    validate_w8a16_fused_weight_alignment(codes, scales)
    x = _aligned_contiguous(x)
    output = x.new_empty((x.shape[0], codes.shape[0]))
    plan.validate(
        "gemm",
        "w8a16_fp8_block_mm",
        _signature(),
        {
            "m": x.shape[0],
            "n": codes.shape[0],
            "k": codes.shape[1],
            "operands_aligned_16": x.data_ptr() % 16 == 0
            and codes.data_ptr() % 16 == 0,
            "scales_aligned_16": scales.data_ptr() % 16 == 0,
            "out_aligned_16": output.data_ptr() % 16 == 0,
        },
        None,
        None,
        None,
    )
    if x.shape[0]:
        plan.kernel(x, codes, scales, output)
    if bias is not None:
        output.add_(bias)
    return output
