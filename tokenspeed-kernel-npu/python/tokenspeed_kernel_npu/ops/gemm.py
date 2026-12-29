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

from __future__ import annotations

import os

import torch
import torch_npu

_M128_WNZ_GEMM_ENV = "TOKENSPEED_NPU_M128_WNZ_GEMM"
M128_WNZ_GEMM_NAME = "npu_m128_wnz_shufflek_gemm"
# Mirror of the compiled tiling allowlist `Supported(k, n)` in the companion
# `m128_wnz_shufflek_gemm` AscendC extension (the op exposes no runtime shape
# query API). If the extension gains a shape not listed here, dispatch falls
# back to `torch_mm`; if the extension drops a shape listed here, the native op
# raises during shape validation.
_M128_WNZ_GEMM_SHAPES = frozenset(
    {
        (4096, 4352),
        (1024, 4096),
        (2048, 2304),
        (512, 2048),
        (2048, 16640),
        (4096, 33024),
        (4096, 2048),
        (8192, 4096),
        (4096, 6144),
        (4096, 4096),
        (16384, 4096),
        (4096, 12288),
        (4096, 20480),
        (4096, 2560),
        (1280, 4096),
        (4096, 3072),
        (1536, 4096),
    }
)
# Verified cold-L2 M <= 256 win envelopes on Ascend 910B2C (mirrors
# `SupportedLargeM(k, n)` capped at the measured crossover M <= 256 vs aclnn).
_M256_WNZ_GEMM_SHAPES = frozenset(
    {
        (4096, 20480),
        (4096, 2560),
        (1280, 4096),
        (4096, 3072),
        (1536, 4096),
    }
)
_M128WnzGemmOps = tuple[torch._ops.OpOverload, torch._ops.OpOverload | None]
_m128_wnz_gemm_ops: _M128WnzGemmOps | None = None


def m128_wnz_supported_shapes() -> frozenset[tuple[int, int]]:
    """Return the supported (K, N) dimension pairs for the Weight-NZ GEMM."""
    return _M128_WNZ_GEMM_SHAPES


def _has_npu_and_meta_kernel(op: torch._ops.OpOverload) -> bool:
    return all(
        torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), key)
        for key in ("PrivateUse1", "Meta")
    )


def _resolve_m128_wnz_gemm_ops() -> _M128WnzGemmOps | None:
    global _m128_wnz_gemm_ops
    if _m128_wnz_gemm_ops is not None:
        return _m128_wnz_gemm_ops

    # flash_ops may register the optional kernel after TokenSpeed is loaded.
    packet = getattr(torch.ops.custom, M128_WNZ_GEMM_NAME, None)
    default_op = getattr(packet, "default", None)
    if default_op is None or not _has_npu_and_meta_kernel(default_op):
        return None
    # The extension registers both overloads together when it supports out.
    out_op = getattr(packet, "out", None)
    if out_op is not None and not _has_npu_and_meta_kernel(out_op):
        out_op = None
    _m128_wnz_gemm_ops = (default_op, out_op)
    return _m128_wnz_gemm_ops


def resolve_npu_m128_wnz_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
) -> _M128WnzGemmOps | None:
    """Return ``(default_op, out_op)`` when ``(A, B)`` is eligible for WNZ GEMM, else ``None``."""
    enabled = os.environ.get(_M128_WNZ_GEMM_ENV) or "1"
    if enabled == "0":
        return None
    if enabled != "1":
        raise ValueError(f"{_M128_WNZ_GEMM_ENV} must be '0' or '1', got {enabled!r}")

    if (
        A.device.type != "npu"
        or B.device != A.device
        or A.ndim != 2
        or B.ndim != 2
        or A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or A.requires_grad
        or B.requires_grad
    ):
        return None
    M, K = A.shape
    N, weight_k = B.shape
    max_m = 256 if (K, N) in _M256_WNZ_GEMM_SHAPES else 128
    if (
        not 1 <= M <= max_m
        or weight_k != K
        or (K, N) not in _M128_WNZ_GEMM_SHAPES
        or not A.is_contiguous()
        or not B.is_contiguous()
        or A.data_ptr() % 32 != 0
    ):
        return None

    ops = _resolve_m128_wnz_gemm_ops()
    if (
        ops is None
        or torch_npu.get_npu_format(A) != 2
        or torch_npu.get_npu_format(B) != 29
    ):
        return None
    return ops


def run_npu_m128_wnz_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    ops: _M128WnzGemmOps,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute a pre-validated NPU WNZ GEMM pair ``(default_op, out_op)``."""
    default_op, out_op = ops
    if (
        out is not None
        and out_op is not None
        and out.is_contiguous()
        and not out.requires_grad
        and torch_npu.get_npu_format(out) == 2
        and out.untyped_storage().data_ptr()
        not in (A.untyped_storage().data_ptr(), B.untyped_storage().data_ptr())
    ):
        result = out_op(A, B, True, out)
    else:
        result = default_op(A, B, True)
        if out is not None:
            out.copy_(result)
            result = out

    if bias is not None:
        bias = bias.to(dtype=result.dtype)
        if out is not None:
            result.add_(bias)
        else:
            result = result + bias
    return result


def try_npu_m128_wnz_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Multiply BF16 ND activations [M, K] by Weight-NZ weights [N, K].

    Optional bias is added after GEMM. An optional validated [M, N] buffer
    receives the result. Return None when this kernel cannot handle the inputs.
    """
    ops = resolve_npu_m128_wnz_gemm(A, B)
    if ops is None:
        return None
    return run_npu_m128_wnz_gemm(A, B, ops, bias=bias, out=out)


def prepare_weight_nz(weight: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
    if weight.device.type != "npu" or weight.ndim != 2:
        raise ValueError("Weight-NZ preparation requires a two-dimensional NPU tensor.")
    if transpose:
        weight = weight.transpose(0, 1).contiguous()

    config = torch.npu.config
    previous = getattr(config, "allow_internal_format", None)
    try:
        config.allow_internal_format = True
        prepared = torch_npu.npu_format_cast(weight, 29)
        actual_format = torch_npu.get_npu_format(prepared)
        if actual_format != 29:
            raise RuntimeError(
                f"Weight-NZ preparation requested format 29, got {actual_format}."
            )
        return prepared
    finally:
        config.allow_internal_format = previous


class PreparedInt8Linear(torch.nn.Module):
    """Post-load NZ weights for dynamic-token INT8 dense matmul."""

    def __init__(self, weight, weight_scale, *, output_dtype):
        super().__init__()
        if weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError("INT8 linear requires [N,K] INT8 weights")
        if weight_scale.numel() != weight.shape[0]:
            raise ValueError("INT8 linear requires one scale per output channel")
        if output_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("INT8 linear output must be BF16 or FP16")
        self.output_dtype = output_dtype
        self.register_buffer(
            "weight", prepare_weight_nz(weight, transpose=True), persistent=False
        )
        self.register_buffer(
            "weight_scale", weight_scale.flatten().float(), persistent=False
        )

    def forward(self, x, *, bias=None, defer_dequant=False):
        if defer_dequant and bias is not None:
            raise ValueError("Deferred INT8 dequantization requires a bias-free linear")
        if isinstance(x, tuple):
            values, scales = x
            if values.dtype != torch.int8 or scales.dtype != torch.float32:
                raise ValueError(
                    "Prequantized input requires INT8 values and FP32 scales"
                )
        else:
            if x.numel() == 0:
                values = x.to(torch.int8)
                scales = x.new_empty(x.shape[:-1], dtype=torch.float32)
            else:
                values, scales = torch_npu.npu_dynamic_quant(x)
        output_shape = values.shape[:-1] + (self.weight.shape[1],)
        if values.numel() == 0:
            result = values.new_empty(
                output_shape,
                dtype=torch.int32 if defer_dequant else self.output_dtype,
            )
        else:
            result = torch_npu.npu_quant_matmul(
                values.reshape(-1, values.shape[-1]),
                self.weight,
                self.weight_scale,
                pertoken_scale=None if defer_dequant else scales.reshape(-1),
                bias=bias,
                output_dtype=torch.int32 if defer_dequant else self.output_dtype,
            ).reshape(output_shape)
        return (result, scales) if defer_dequant else result
