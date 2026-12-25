# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

"""Fused operators for activation layers."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.activation import clamped_relu2, silu_and_mul

# SwiGLU-OAI has only the portable Triton solution.
from tokenspeed_kernel.ops.activation.triton import swiglu_oai
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.utils import (
    get_colorful_logger,
)
from tokenspeed.runtime.utils.triton import tl, triton

_is_amd = current_platform().is_amd

logger = get_colorful_logger(__name__)


class _GELUActivation(torch.nn.Module):
    def __init__(self, *, use_python: bool = False) -> None:
        super().__init__()
        self.use_python = use_python

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_python:
            return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
        return torch.nn.functional.gelu(x)


class _TanhGELUActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            0.5
            * x
            * (
                1.0
                + torch.tanh(
                    math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
                )
            )
        )


class _PytorchGELUTanh(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(x, approximate="tanh")


class _FastGELUActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))


class _ClippedGELUActivation(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float) -> None:
        super().__init__()
        if min_value > max_value:
            raise ValueError(
                f"min should be < max (got min: {min_value}, max: {max_value})"
            )
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clip(torch.nn.functional.gelu(x), self.min_value, self.max_value)


class _QuickGELUActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class _ReluSquaredActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.square(torch.nn.functional.relu(x))


class _SqrtSoftplusActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(x).sqrt()


class _LaplaceActivation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (x - 0.707107) / (0.282095 * math.sqrt(2.0))
        return 0.5 * (1.0 + torch.erf(normalized))


_ACTIVATION_FACTORIES: dict[str, Callable[[], torch.nn.Module]] = {
    "gelu": _GELUActivation,
    "gelu_10": lambda: _ClippedGELUActivation(-10, 10),
    "gelu_fast": _FastGELUActivation,
    "gelu_new": _TanhGELUActivation,
    "gelu_python": lambda: _GELUActivation(use_python=True),
    "gelu_pytorch_tanh": _PytorchGELUTanh,
    "gelu_python_tanh": _TanhGELUActivation,
    "gelu_accurate": _TanhGELUActivation,
    "hardswish": torch.nn.Hardswish,
    "laplace": _LaplaceActivation,
    "leaky_relu": torch.nn.LeakyReLU,
    "linear": torch.nn.Identity,
    "mish": torch.nn.Mish,
    "quick_gelu": _QuickGELUActivation,
    "relu": torch.nn.ReLU,
    "relu2": _ReluSquaredActivation,
    "relu6": torch.nn.ReLU6,
    "sigmoid": torch.nn.Sigmoid,
    "silu": torch.nn.SiLU,
    "sqrtsoftplus": _SqrtSoftplusActivation,
    "swish": torch.nn.SiLU,
    "tanh": torch.nn.Tanh,
    "prelu": torch.nn.PReLU,
}


def get_activation(name: str) -> torch.nn.Module:
    """Instantiate an activation module by its config name."""
    factory = _ACTIVATION_FACTORIES.get(name)
    if factory is None:
        raise KeyError(
            f"function {name} not found in activation mapping "
            f"{sorted(_ACTIVATION_FACTORIES)}"
        )
    return factory()


class SiluAndMul(torch.nn.Module):
    def __init__(self, swiglu_limit: float | None = None) -> None:
        super().__init__()
        self.swiglu_limit = (
            float(swiglu_limit)
            if swiglu_limit is not None and swiglu_limit > 0
            else None
        )

    def forward(self, x: torch.Tensor, fp8_out: bool = False) -> torch.Tensor:
        if x.shape[-1] % 2 != 0:
            raise ValueError(
                f"SwiGLU expects an even [gate, up] width, got {x.shape[-1]}"
            )
        if not x.is_cuda:
            if fp8_out:
                raise NotImplementedError("CPU fp8_out silu_and_mul is not implemented")
            if x.device.type == "npu" and self.swiglu_limit is None:
                return silu_and_mul(x)
            return self.forward_native(x)

        if not _is_amd:

            def get_tma_aligned_scale(x):
                aligned_size = (x.shape[-2] + 3) // 4 * 4
                x_s = torch.empty(
                    x.shape[:-2] + (x.shape[-1] // 128, aligned_size),
                    device=x.device,
                    dtype=torch.float32,
                ).permute(-1, -2)[: x.shape[-2], :]
                return x_s

            d = x.shape[-1] // 2
            output_shape = x.shape[:-1] + (d,)
            if fp8_out:
                if self.swiglu_limit is not None:
                    raise NotImplementedError(
                        "clamped fp8_out silu_and_mul is not implemented"
                    )
                out = torch.empty(
                    output_shape, dtype=torch.float8_e4m3fn, device=x.device
                )
                scale = get_tma_aligned_scale(out)
                from tokenspeed_kernel.ops.activation.cuda import (
                    silu_and_mul_fuse_block_quant,
                )

                out, scale = silu_and_mul_fuse_block_quant(x, scale, out)
                return out, scale
            out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
            return silu_and_mul(
                x,
                out,
                limit=self.swiglu_limit,
            )

        if fp8_out:
            raise NotImplementedError("AMD fp8_out silu_and_mul is not implemented")
        d = x.shape[-1] // 2
        out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
        return silu_and_mul(
            x,
            out,
            limit=self.swiglu_limit,
        )

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        gate = x[..., :d].float()
        up = x[..., d:].float()
        if self.swiglu_limit is not None:
            gate = gate.clamp_max(self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        return (torch.nn.functional.silu(gate) * up).to(x.dtype)


class SituAndMul(torch.nn.Module):
    """SiTU / SituGLU gated activation used by Kimi models (e.g. Kimi-K3).

    Over the fused ``[..., gate | up]`` input, computes::

        gate = beta * tanh(gate / beta) * sigmoid(gate)
        up   = linear_beta * tanh(up / linear_beta)   # only if linear_beta set
        out  = gate * up

    Args:
        beta: Softplus-like temperature applied to the gate branch.
        linear_beta: If set, softly clips the up branch; disabled when ``None``.

    CUDA inputs run the fused Triton kernel (one launch instead of the ~10
    sliced elementwise kernels of the native path, ULP-identical fp32 math);
    other devices keep the native reference implementation.
    """

    def __init__(self, beta: float = 1.0, linear_beta: float | None = None) -> None:
        super().__init__()
        if beta <= 0.0:
            raise ValueError(f"SiTU beta must be positive, got {beta}")
        if linear_beta is not None and linear_beta <= 0.0:
            raise ValueError(f"SiTU linear_beta must be positive, got {linear_beta}")
        self.beta = float(beta)
        self.linear_beta = None if linear_beta is None else float(linear_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2 != 0:
            raise ValueError(
                f"SiTU expects an even [gate, up] width, got {x.shape[-1]}"
            )
        if x.is_cuda:
            from tokenspeed_kernel.ops.activation import situ_and_mul

            return situ_and_mul(
                x,
                beta=self.beta,
                linear_beta=self.linear_beta,
            )
        return self.forward_native(x)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        gate = x[..., :d].float()
        up = x[..., d:].float()
        gate = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta is not None:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return (gate * up).to(x.dtype)


class SwigluOAI(torch.nn.Module):
    """SwiGLU-OAI gated activation: ``gate * sigmoid(alpha * gate) * (up + 1)``.

    The gate is upper-clamped to ``limit`` and up is clamped to
    ``[-limit, limit]``.
    """

    def __init__(self, alpha: float, limit: float) -> None:
        super().__init__()
        self.alpha = alpha
        self.limit = limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_oai(x, alpha=self.alpha, limit=self.limit)


class ClampedRelu2(torch.nn.Module):
    """Non-gated tanh-clamped squared ReLU: ``relu(L * tanh(x / L)) ** 2``.

    Keeps FP32 through ``tanh``, ``relu``, and the square, rounding once on
    store, as the NemoChonk dense and shared-expert MLPs do.
    """

    def __init__(self, *, clamp_scale: float) -> None:
        super().__init__()
        if isinstance(clamp_scale, bool) or clamp_scale <= 0.0:
            raise ValueError(
                f"ClampedRelu2 clamp_scale must be positive, got {clamp_scale!r}"
            )
        self.clamp_scale = float(clamp_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return clamped_relu2(x, clamp_scale=self.clamp_scale)


@triton.jit
def clip(x, limit, clip_lower: tl.constexpr):
    res = tl.minimum(x, limit)
    if clip_lower:
        res = tl.maximum(-limit, res)
    return res


@triton.jit
def compute_swiglu(gelu, linear, scale, alpha, limit):
    gelu = gelu.to(tl.float32) * scale
    if limit is not None:
        gelu = clip(gelu, limit, clip_lower=False)
    linear = linear.to(tl.float32) * scale
    if limit is not None:
        linear = clip(linear, limit, clip_lower=True)

    s = gelu / (1 + tl.exp(-alpha * gelu))

    return tl.fma(s, linear, s)  # (s * (linear + 1))


@triton.jit(repr=lambda _: "_swiglu")
def swiglu_fn(input, alpha, limit, exclusive_sum, local_num_experts):
    begin = exclusive_sum[0]
    end = exclusive_sum[local_num_experts]
    input = input[begin:end]

    gelu, linear = tl.split(tl.reshape(input, (input.shape[0], input.shape[1] // 2, 2)))
    return compute_swiglu(gelu, linear, 1.0, alpha, limit)


@dataclass
class SwigluArg:
    alpha: float
    limit: float
