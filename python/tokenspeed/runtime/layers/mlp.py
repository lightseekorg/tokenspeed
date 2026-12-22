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

"""Gated MLP shared by dense layers and shared experts."""

from __future__ import annotations

import enum
from collections.abc import Sequence

import torch
from tokenspeed_kernel.ops.gemm._cute_dsl.nvfp4_gemm_swiglu import (
    nvfp4_gemm_swiglu_nvfp4_quant,
)
from tokenspeed_kernel.ops.quantization.flashinfer import fp4_quantize
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.distributed.mapping import Group
from tokenspeed.runtime.layers.activation import ClampedRelu2, SiluAndMul
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows, apply_on_rows
from tokenspeed.runtime.layers.dense.mxfp4 import Mxfp4LinearMethod
from tokenspeed.runtime.layers.dense.nvfp4 import Nvfp4LinearMethod
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import envs

_is_blackwell = current_platform().is_blackwell


class GatedMLPFusion(enum.Enum):
    """A kernel that applies SwiGLU inside the gate/up GEMM, or ``NONE``."""

    NONE = "none"
    # NVFP4 GEMM whose epilogue also quantizes for an NVFP4 down_proj.
    NVFP4_GEMM_SWIGLU_QUANT = "nvfp4_gemm_swiglu_quant"
    MXFP4_GEMM_SWIGLU = "mxfp4_gemm_swiglu"

    @property
    def is_nvfp4_gemm_swiglu_quant(self) -> bool:
        return self is GatedMLPFusion.NVFP4_GEMM_SWIGLU_QUANT

    @property
    def is_mxfp4_gemm_swiglu(self) -> bool:
        return self is GatedMLPFusion.MXFP4_GEMM_SWIGLU


def _supports(
    fusion: GatedMLPFusion, gate_up_proj: LinearBase, down_proj: LinearBase
) -> bool:
    """Whether both projections' quantization can run ``fusion``."""
    gate_up_method = gate_up_proj.quant_method
    down_method = down_proj.quant_method
    if fusion.is_nvfp4_gemm_swiglu_quant:
        return (
            envs.TOKENSPEED_NVFP4_GEMM_SWIGLU_NVFP4_QUANT.get()
            and _is_blackwell
            and isinstance(gate_up_method, Nvfp4LinearMethod)
            and isinstance(down_method, Nvfp4LinearMethod)
        )
    if fusion.is_mxfp4_gemm_swiglu:
        return isinstance(gate_up_method, Mxfp4LinearMethod) and isinstance(
            down_method, Mxfp4LinearMethod
        )
    raise ValueError(f"Not a fused gated MLP kernel: {fusion}")


def gated_activation(hidden_act: str, swiglu_limit: float | None) -> nn.Module:
    """The gated activation for a checkpoint's ``hidden_act`` and SwiGLU clamp."""
    if hidden_act != "silu":
        raise ValueError(f"Unsupported gated MLP activation: {hidden_act}")
    return SiluAndMul(swiglu_limit)


class GatedMLP(nn.Module):
    """``down_proj(activation(gate_up_proj(x)))`` with gate and up stacked.

    The caller builds the projections, which fixes their parallel layout and
    quantization; ``tensor_parallel`` builds the usual pair. Construction
    picks the first of ``fusions`` that both projections support, else runs
    the gate/up GEMM and then ``down_proj.forward_with_activation``, whose
    quantization method may fuse the activation into its input quantization.
    ``fusions`` lists the fused kernels validated for the model, since each
    rounds differently from the separate kernels.
    """

    def __init__(
        self,
        gate_up_proj: LinearBase,
        down_proj: LinearBase,
        activation: nn.Module,
        fusions: Sequence[GatedMLPFusion],
    ) -> None:
        super().__init__()
        if fusions and not (
            isinstance(activation, SiluAndMul) and activation.swiglu_limit is None
        ):
            raise ValueError(
                f"Fused gated MLP kernels compute SwiGLU, not {activation}"
            )
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.act_fn = activation
        self.fusion = next(
            (f for f in fusions if _supports(f, gate_up_proj, down_proj)),
            GatedMLPFusion.NONE,
        )
        # Both fused GEMMs need their weight layout chosen before loading.
        gate_up_proj.interleave_linear_and_gate = self.fusion.is_nvfp4_gemm_swiglu_quant
        if self.fusion.is_mxfp4_gemm_swiglu:
            gate_up_proj.quant_method.enable_swiglu(gate_up_proj)

    @classmethod
    def tensor_parallel(
        cls,
        hidden_size: int,
        intermediate_size: int,
        activation: nn.Module,
        tp_rank: int,
        tp_size: int,
        tp_group: Group | None,
        reduce_results: bool,
        fusions: Sequence[GatedMLPFusion],
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> GatedMLP:
        """Column-parallel gate/up and row-parallel down over one TP group."""
        gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("down_proj", prefix),
        )
        return cls(gate_up_proj, down_proj, activation, fusions)

    def nvfp4_global_scale(self) -> torch.Tensor | None:
        """The global scale gate_up_proj quantizes its input to NVFP4 with, if it does."""
        return self.gate_up_proj.quant_method.nvfp4_global_scale(self.gate_up_proj)

    def forward(
        self,
        x: torch.Tensor,
        x_nvfp4: tuple[torch.Tensor, torch.Tensor] | None = None,
        x_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """Run the MLP; ``x_nvfp4`` or ``x_fp8`` is gate_up_proj's input when
        its producer quantized ``x`` (NVFP4, or block-FP8 rows that
        ``takes_group_fp8_rows`` selected)."""
        if x.shape[0] == 0:
            return x
        if x_fp8 is not None and (
            x_nvfp4 is not None or self.fusion != GatedMLPFusion.NONE
        ):
            raise ValueError(
                "block-FP8 input rows feed only the unfused gate/up projection"
            )
        if self.fusion.is_nvfp4_gemm_swiglu_quant:
            if x_nvfp4 is None:
                x_nvfp4 = fp4_quantize(x, self.gate_up_proj.input_scale_inv)
            activated = nvfp4_gemm_swiglu_nvfp4_quant(
                *x_nvfp4,
                self.gate_up_proj.weight_swiglu_interleaved,
                self.gate_up_proj.weight_scale_swiglu_interleaved,
                self.gate_up_proj.alpha,
                self.down_proj.input_scale_inv,
            )
            output, _ = self.down_proj(activated)
        elif self.fusion.is_mxfp4_gemm_swiglu:
            activated = self.gate_up_proj.quant_method.apply_swiglu(
                self.gate_up_proj, x
            )
            output, _ = self.down_proj(activated)
        else:
            gate_up = (
                self.gate_up_proj(x_nvfp4)[0]
                if x_nvfp4 is not None
                else apply_on_rows(self.gate_up_proj, x, x_fp8)
            )
            output, _ = self.down_proj.forward_with_activation(gate_up, self.act_fn)
        return output


class ClampedRelu2MLP(nn.Module):
    """Non-gated dense MLP with tanh-clamped squared-ReLU activation.

    Computes ``w2(clamped_relu2(w1(x), clamp_scale))`` where
    ``clamped_relu2(z) = relu(clamp_scale * tanh(z / clamp_scale)) ** 2``,
    keeping FP32 through the square before rounding to the input dtype.

    Checkpoint tensor mapping (dense ``-`` sublayers ``layers.<N>.ffn.ffn.*``
    and MoE shared experts ``layers.<N>.shared_experts.*``):
      - ``<ckpt_prefix>.w1.weight`` -> ``w1.weight``
      - ``<ckpt_prefix>.w1.qscale_weight`` -> ``w1.weight_scale_inv`` (Nano MXFP8,
        converted via :func:`preprocess_mxfp8_mxfp4_weights`)
      - ``<ckpt_prefix>.w2.weight`` -> ``w2.weight``
      - ``<ckpt_prefix>.w2.qscale_weight`` -> ``w2.weight_scale_inv`` (Nano MXFP8)

    Args:
        hidden_size: Model hidden dimension.
        intermediate_size: Full (unsharded) MLP intermediate dimension.
        clamp_scale: Positive tanh soft-clamp scale (e.g. ``16.0``).
        tp_rank: Tensor-parallel rank.
        tp_size: Tensor-parallel world size.
        tp_group: Process group for tensor-parallel reduction (``None`` when
            ``tp_size == 1``).
        reduce_results: Whether ``w2`` all-reduces its TP partial output.
        quant_config: Quantization config (e.g. :class:`Mxfp8Mxfp4Config` or
            ``None``).
        prefix: Module prefix used for quantization exclusion and logging.
        params_dtype: Optional parameter dtype override.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        tp_rank: int,
        tp_size: int,
        tp_group: Group | None,
        reduce_results: bool,
        quant_config: QuantizationConfig | None,
        prefix: str,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.clamp_scale = float(clamp_scale)
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("w1", prefix),
        )
        self.act_fn = ClampedRelu2(clamp_scale=clamp_scale)
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            params_dtype=params_dtype,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("w2", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        x, _ = self.w1(hidden_states)
        output, _ = self.w2.forward_with_activation(x, self.act_fn)
        return output
