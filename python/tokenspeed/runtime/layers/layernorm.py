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

"""Fused operators for normalization layers."""

from collections.abc import Callable
from typing import ClassVar

import torch
import torch.nn as nn
from tokenspeed_kernel.ops.communication import (
    allreduce_residual_rmsnorm as iris_allreduce_residual_rmsnorm,
)
from tokenspeed_kernel.ops.communication import (
    allreduce_sandwich_rmsnorm,
    moe_combine_allreduce_residual_rmsnorm,
    quantized_allreduce_residual_rmsnorm,
    quantized_moe_combine_allreduce_residual_rmsnorm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    allreduce_residual_rmsnorm as trtllm_allreduce_residual_rmsnorm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    reducescatter_residual_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm import (
    add_rmsnorm,
    gemma_rmsnorm,
    nvfp4_copy_supported,
    rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import rmsnorm as triton_rmsnorm
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_ops import (
    QUANTIZED_ALL_REDUCE_GROUP_SIZE,
    all_reduce,
    quantized_allreduce_selected,
)
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.utils import (
    get_colorful_logger,
)
from tokenspeed.runtime.utils.env import global_server_args_dict

_platform = current_platform()
_is_amd = _platform.is_amd


def _torch_allreduce_residual_rmsnorm(
    *,
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    group,
    eps: float,
    **_,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    torch.distributed.all_reduce(input_tensor, group=group)
    output, updated_residual = rmsnorm(
        input_tensor,
        weight,
        eps,
        residual=residual,
    )
    return output, updated_residual, None


if _is_amd:
    from tokenspeed_kernel.ops.layernorm.triton import (
        rmsnorm_fused_parallel as triton_rmsnorm_fused_parallel,
    )

    _allreduce_residual_rmsnorm = iris_allreduce_residual_rmsnorm
elif _platform.is_nvidia:
    from tokenspeed_kernel.ops.layernorm.cuda import rmsnorm_fused_parallel
    from tokenspeed_kernel.ops.layernorm.flashinfer import layernorm

    _allreduce_residual_rmsnorm = trtllm_allreduce_residual_rmsnorm
else:
    _allreduce_residual_rmsnorm = _torch_allreduce_residual_rmsnorm


logger = get_colorful_logger(__name__)


def _get_process_group(group: tuple[int, ...]):
    return pg_manager.get_device_process_group(group)


def _group_fp8_buffers(
    rows: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 codes for ``rows [T, H]`` and their scales: FP32 per 128 columns
    or UE8M0 bytes per 32."""
    return (
        torch.empty(rows.shape, dtype=torch.float8_e4m3fn, device=rows.device),
        torch.empty(
            (rows.shape[0], rows.shape[1] // group_size),
            dtype=torch.uint8 if group_size == 32 else torch.float32,
            device=rows.device,
        ),
    )


def quantize_norm_group_fp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 codes and FP32 scales for each 128-column group of BF16 rows."""
    from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into

    codes, scales = _group_fp8_buffers(rows, 128)
    fp8_group_quantize_into(rows, codes, scales)
    return codes, scales


class LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # There might be no tokens here (e.g. idle/padded graph rows).
        if x.shape[0] == 0:
            return x
        if _platform.is_nvidia:
            return layernorm(x, self.weight, self.bias, self.variance_epsilon)
        return nn.functional.layer_norm(
            x.float(),
            (x.shape[-1],),
            self.weight,
            self.bias,
            self.variance_epsilon,
        ).to(x.dtype)


class RMSNorm(torch.nn.Module):
    weight_offset: ClassVar[float] = 0.0

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        kernel: Callable | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.kernel = rmsnorm if kernel is None else kernel

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # There might be no tokens here
        if x.shape[0] == 0:
            if residual is not None:
                return x, residual
            else:
                return x

        return self.kernel(
            x,
            self.weight.data,
            self.variance_epsilon,
            residual=residual,
            out=out,
        )

    def forward_with_allreduce_fusion(
        self,
        rank: int,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        fuse_block_quant_fp8: bool = False,
        residual_reduce_scattered: bool = False,
        max_sm_to_use: int | None = None,
        trigger_completion_at_end: bool = False,
        has_partial_norm_out: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward method with allreduce fusion, prioritizing flashinfer fused operations
        """
        if self.kernel is not rmsnorm:
            raise ValueError("A selected RMSNorm kernel cannot use all-reduce fusion")

        if residual is not None:

            if len(group) > 1 and quantized_allreduce_selected(x.shape[0]):
                if (
                    fuse_block_quant_fp8
                    or residual_reduce_scattered
                    or max_sm_to_use is not None
                    or trigger_completion_at_end
                    or has_partial_norm_out
                ):
                    raise ValueError(
                        "the quantized fused all-reduce has no block-FP8 output, "
                        "scattered residual, SM limit, completion trigger or "
                        "partial norm output"
                    )
                return (*self._quantized_allreduce_fusion(group, x, residual), None)
            if len(group) > 1:
                fused_result = _allreduce_residual_rmsnorm(
                    input_tensor=x,
                    residual=residual,
                    weight=self.weight,
                    rank=rank,
                    group=_get_process_group(group),
                    eps=self.variance_epsilon,
                    max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                    block_quant_fp8=fuse_block_quant_fp8,
                    residual_reduce_scattered=residual_reduce_scattered,
                    max_sm_to_use=max_sm_to_use,
                    trigger_completion_at_end=trigger_completion_at_end,
                    has_partial_norm_out=has_partial_norm_out,
                )
                if fused_result[0] is not None:
                    return fused_result

        result = self.forward(x, residual)
        if isinstance(result, tuple):
            return result[0], result[1], None
        return result, None, None

    def forward_with_allreduce_fusion_group_fp8(
        self,
        rank: int,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """``forward_with_allreduce_fusion`` whose fused kernel also writes the
        normalized rows quantized per ``group_size`` (128 or 32) columns for a
        block-FP8 projection: E4M3 codes and scales, bit for bit the
        token-group quantizer's (``GroupFp8Rows``). AMD only.

        Returns ``(normed, residual_out, (codes, scales))``, or
        ``(normed, residual_out, None)`` where no fused kernel serves the
        call; the projection then quantizes the BF16 rows itself.
        """
        if self.kernel is not rmsnorm:
            raise ValueError("A selected RMSNorm kernel cannot use all-reduce fusion")
        if not _is_amd:
            raise ValueError("fused group-FP8 norm outputs are implemented on AMD")
        if len(group) > 1 and quantized_allreduce_selected(x.shape[0]):
            codes, scales = _group_fp8_buffers(x, group_size)
            normed, residual_out = self._quantized_allreduce_fusion(
                group, x, residual, codes, scales
            )
            return normed, residual_out, (codes, scales)
        if len(group) > 1:
            codes, scales = _group_fp8_buffers(x, group_size)
            fused_result = _allreduce_residual_rmsnorm(
                input_tensor=x,
                residual=residual,
                weight=self.weight,
                rank=rank,
                group=_get_process_group(group),
                eps=self.variance_epsilon,
                max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                fp8_out=codes,
                fp8_scales_out=scales,
            )
            if fused_result[0] is not None:
                return fused_result[0], fused_result[1], (codes, scales)
        normed, residual_out = self.forward(x, residual)
        return normed, residual_out, None

    def _quantized_allreduce_fusion(
        self,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The fused all-reduce + residual + RMSNorm of rows that
        ``quantized_allreduce_selected`` gives to the quantized payloads,
        with the optional column-group FP8 norm output."""
        return quantized_allreduce_residual_rmsnorm(
            x,
            residual,
            self.weight,
            _get_process_group(group),
            self.variance_epsilon,
            quantization=global_server_args_dict["allreduce_quantization"],
            group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
            fp8_out=fp8_out,
            fp8_scales_out=fp8_scales_out,
        )

    def _quantized_moe_combine_allreduce_fusion(
        self,
        group: tuple[int, ...],
        route_outputs: torch.Tensor,
        route_weights: torch.Tensor,
        shared_outputs: torch.Tensor | None,
        residual: torch.Tensor,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_quantized_allreduce_fusion`` on the finalize of a MoE layer's
        deferred routes, which the quantized kernel computes as it reads the
        partial (bitwise the separate finalize, one launch less)."""
        return quantized_moe_combine_allreduce_residual_rmsnorm(
            route_outputs,
            route_weights,
            shared_outputs,
            residual,
            self.weight,
            _get_process_group(group),
            self.variance_epsilon,
            quantization=global_server_args_dict["allreduce_quantization"],
            group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
            fp8_out=fp8_out,
            fp8_scales_out=fp8_scales_out,
        )

    def forward_with_moe_combine_allreduce_fusion_group_fp8(
        self,
        rank: int,
        group: tuple[int, ...],
        route_outputs: torch.Tensor,
        route_weights: torch.Tensor,
        shared_outputs: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | None:
        """``forward_with_moe_combine_allreduce_fusion`` that also returns the
        normalized rows quantized per 128 columns, as
        ``forward_with_allreduce_fusion_group_fp8`` does. Returns None when no
        such kernel serves the group. AMD only."""
        if self.kernel is not rmsnorm:
            raise ValueError("A selected RMSNorm kernel cannot use all-reduce fusion")
        if not _is_amd:
            raise ValueError("fused group-FP8 norm outputs are implemented on AMD")
        if len(group) <= 1:
            return None
        codes, scales = _group_fp8_buffers(residual, 128)
        if quantized_allreduce_selected(residual.shape[0]):
            normed, residual_out = self._quantized_moe_combine_allreduce_fusion(
                group,
                route_outputs,
                route_weights,
                shared_outputs,
                residual,
                codes,
                scales,
            )
            return normed, residual_out, (codes, scales)
        fused = moe_combine_allreduce_residual_rmsnorm(
            route_outputs,
            route_weights,
            shared_outputs,
            residual,
            self.weight,
            rank,
            _get_process_group(group),
            self.variance_epsilon,
            global_server_args_dict["comm_fusion_max_num_tokens"],
            fp8_out=codes,
            fp8_scales_out=scales,
        )
        if fused is None:
            return None
        return fused[0], fused[1], (codes, scales)

    def forward_with_moe_combine_allreduce_fusion(
        self,
        rank: int,
        group: tuple[int, ...],
        route_outputs: torch.Tensor,
        route_weights: torch.Tensor,
        shared_outputs: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``forward_with_allreduce_fusion`` on the finalize of a MoE layer's
        deferred routes (``MoELayer`` token-order routes whose finalize is the
        slot-order sum, and the optional shared-expert rows of the routed
        launch; see ``DeferredMoECombine``).

        One kernel finalizes this rank's routes, all-reduces them and adds
        the residual before the norm; rows that ``quantized_allreduce_selected``
        gives to the quantized payloads take the quantized kernel's MoE
        combine. Returns ``(normed, residual_out)``, or None when no such
        kernel serves the group: the caller then finalizes and calls
        ``forward_with_allreduce_fusion``.
        """
        if self.kernel is not rmsnorm:
            raise ValueError("A selected RMSNorm kernel cannot use all-reduce fusion")
        if len(group) <= 1:
            return None
        if quantized_allreduce_selected(residual.shape[0]):
            return self._quantized_moe_combine_allreduce_fusion(
                group, route_outputs, route_weights, shared_outputs, residual
            )
        return moe_combine_allreduce_residual_rmsnorm(
            route_outputs,
            route_weights,
            shared_outputs,
            residual,
            self.weight,
            rank,
            _get_process_group(group),
            self.variance_epsilon,
            global_server_args_dict["comm_fusion_max_num_tokens"],
        )

    def forward_with_reducescatter_fusion(
        self,
        rank: int,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        fuse_block_quant_fp8: bool = False,
        add_in: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward method with reducescatter fusion, prioritizing flashinfer fused operations
        """
        if self.kernel is not rmsnorm:
            raise ValueError(
                "A selected RMSNorm kernel cannot use reduce-scatter fusion"
            )

        if residual is not None:

            if len(group) > 1:
                fused_result = reducescatter_residual_rmsnorm(
                    input_tensor=x,
                    residual=residual,
                    weight=self.weight,
                    rank=rank,
                    group=_get_process_group(group),
                    eps=self.variance_epsilon,
                    max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                    use_oneshot=True,
                    block_quant_fp8=fuse_block_quant_fp8,
                    add_in=add_in,
                )
                if fused_result[0] is not None:
                    return fused_result

        result = self.forward(x, residual)
        if isinstance(result, tuple):
            return result[0], result[1], None
        return result, None, None


class GemmaRMSNorm(torch.nn.Module):
    # The multiplier is 1 + weight.
    weight_offset: ClassVar[float] = 1.0

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.register_buffer("gemma_weight", self.weight.data + 1.0, persistent=False)
        # (Chen-0210) Gemma weight = standard_weight + 1. Precompute once.
        self.weight.weight_loader = self._weight_loader
        self._nvfp4_copy_supported = nvfp4_copy_supported(hidden_size)

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        if param.size() != loaded_weight.size():
            raise ValueError(
                f"Shape mismatch: {param.size()} != {loaded_weight.size()}."
            )
        param.data.copy_(loaded_weight)
        self.gemma_weight = param.data + 1.0

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.shape[0] == 0:
            if residual is not None:
                return x, residual
            else:
                return x

        return gemma_rmsnorm(x, self.weight.data, self.variance_epsilon, residual)

    def add_norm_with_fp8(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        fp8_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """``forward(x, residual)``, plus the normed rows in static FP8 when ``fp8_scale`` is given.

        Returns the normed rows, their FP8 copy or ``None`` where it is not
        made (AMD), and the updated residual.
        """
        x, x_fp8, _, residual = self._add_norm(
            x, residual, fp8_scale=fp8_scale, fp4_scale=None
        )
        return x, x_fp8, residual

    def add_norm_with_fp4(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        fp4_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
        """``forward(x, residual)``, plus ``fp4_quantize(rows, fp4_scale)`` when ``fp4_scale`` is given.

        Returns the normed rows, their NVFP4 ``(values, scales)`` or ``None``
        where the copy cannot equal ``fp4_quantize``'s (see
        ``nvfp4_copy_supported``) or rows are not BF16, and the updated residual.
        """
        x, _, x_fp4, residual = self._add_norm(
            x, residual, fp8_scale=None, fp4_scale=fp4_scale
        )
        return x, x_fp4, residual

    def _add_norm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        fp8_scale: torch.Tensor | None,
        fp4_scale: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor,
    ]:
        if _is_amd:
            x, residual = self(x, residual)
            return x, None, None, residual
        # The NVFP4 linear's prequantized path returns BF16 whatever the model dtype.
        if not (self._nvfp4_copy_supported and x.dtype == torch.bfloat16):
            fp4_scale = None
        rows, cols = x.shape
        x_fp8 = (
            None
            if fp8_scale is None
            else torch.empty_like(x, dtype=torch.float8_e4m3fn)
        )
        x_fp4 = None
        if fp4_scale is not None:
            x_fp4 = (
                torch.empty(rows, cols // 2, dtype=torch.uint8, device=x.device),
                torch.empty(
                    (rows + 127) // 128 * 128,
                    cols // 16,
                    dtype=torch.uint8,
                    device=x.device,
                ),
            )
        add_rmsnorm(
            x,
            residual,
            self.weight.data,
            self.variance_epsilon,
            x2=None,
            out=x,
            out_fp8=x_fp8,
            fp8_scale=fp8_scale,
            out_fp4=x_fp4,
            fp4_scale=fp4_scale,
            gemma=True,
        )
        return x, x_fp8, x_fp4, residual

    def forward_with_allreduce_fusion(
        self,
        rank: int,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        fuse_block_quant_fp8: bool = False,
        residual_reduce_scattered: bool = False,
        max_sm_to_use: int | None = None,
        trigger_completion_at_end: bool = False,
        has_partial_norm_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Forward method with allreduce fusion for GemmaRMSNorm.
        Uses gemma_weight (= weight + 1.0) as gamma so that the standard
        fused kernel computes x * (1 + weight) matching GemmaRMSNorm semantics.
        """

        if residual is not None:

            if len(group) > 1:
                fused_result = _allreduce_residual_rmsnorm(
                    input_tensor=x,
                    residual=residual,
                    weight=self.gemma_weight,
                    rank=rank,
                    group=_get_process_group(group),
                    eps=self.variance_epsilon,
                    max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                    block_quant_fp8=fuse_block_quant_fp8,
                    residual_reduce_scattered=residual_reduce_scattered,
                    max_sm_to_use=max_sm_to_use,
                    trigger_completion_at_end=trigger_completion_at_end,
                    has_partial_norm_out=has_partial_norm_out,
                )
                if fused_result[0] is not None:
                    return fused_result

        result = self.forward(x, residual)
        if isinstance(result, tuple):
            return result[0], result[1], None
        return result, None, None

    def forward_with_reducescatter_fusion(
        self,
        rank: int,
        group: tuple[int, ...],
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        fuse_block_quant_fp8: bool = False,
        add_in: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward method with reducescatter fusion for GemmaRMSNorm.
        Uses gemma_weight (= weight + 1.0) as gamma so that the standard
        fused kernel computes x * (1 + weight) matching GemmaRMSNorm semantics.
        """

        if residual is not None:

            if len(group) > 1:
                fused_result = reducescatter_residual_rmsnorm(
                    input_tensor=x,
                    residual=residual,
                    weight=self.gemma_weight,
                    rank=rank,
                    group=_get_process_group(group),
                    eps=self.variance_epsilon,
                    max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
                    use_oneshot=True,
                    block_quant_fp8=fuse_block_quant_fp8,
                    add_in=add_in,
                )
                if fused_result[0] is not None:
                    return fused_result

        result = self.forward(x, residual)
        if isinstance(result, tuple):
            return result[0], result[1], None
        return result, None, None


class FusedRMSNorm(nn.Module):
    """Fused RMSNorm layer for normalizing two tensors simultaneously.

    This layer wraps two independent RMSNorm layers (q_a and kv_a) and performs
    fused normalization during forward pass. The RMSNorm layers are passed in as
    parameters, allowing reuse of existing normalization layers.
    """

    def __init__(
        self,
        q_a_norm: RMSNorm,
        kv_a_norm: RMSNorm,
    ) -> None:
        super().__init__()
        self.q_a_norm = q_a_norm
        self.kv_a_norm = kv_a_norm

    @property
    def weight_q_a(self) -> nn.Parameter:
        """Expose weight_q_a from q_a_norm for backward compatibility."""
        return self.q_a_norm.weight

    @property
    def weight_kv_a(self) -> nn.Parameter:
        """Expose weight_kv_a from kv_a_norm for backward compatibility."""
        return self.kv_a_norm.weight

    def supports(self, input_q_a: torch.Tensor) -> bool:
        """Return whether the fused implementation supports this input."""
        return input_q_a.device.type != "cpu"

    def forward(
        self,
        input_q_a: torch.Tensor,
        input_kv_a: torch.Tensor,
        output_q_a: torch.Tensor | None = None,
        output_kv_a: torch.Tensor | None = None,
        group_fp8_out_q_a: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Normalize two tensors in parallel using fused computation.

        Args:
            input_q_a: Q tensor to normalize
            input_kv_a: KV tensor to normalize
            group_fp8_out_q_a: Optional E4M3 codes and scales the normalized
                Q rows are also written to, quantized per 128 or 32 columns
                (``GroupFp8Rows``); AMD only.

        Returns:
            Tuple of (normalized_q_a, normalized_kv_a)
        """
        if group_fp8_out_q_a is not None and not _is_amd:
            raise ValueError("group_fp8_out_q_a is implemented on AMD only")
        if _platform.is_npu:
            # Ascend uses the registered RMSNorm leaves. Preserve the dual
            # norm contract: omitted outputs overwrite their input buffers.
            self.q_a_norm(
                input_q_a, out=input_q_a if output_q_a is None else output_q_a
            )
            self.kv_a_norm(
                input_kv_a, out=input_kv_a if output_kv_a is None else output_kv_a
            )
        elif _is_amd:
            triton_rmsnorm_fused_parallel(
                input1=input_q_a,
                weight1=self.weight_q_a,
                output1=output_q_a if output_q_a is not None else input_q_a,
                input2=input_kv_a,
                weight2=self.weight_kv_a,
                output2=output_kv_a if output_kv_a is not None else input_kv_a,
                eps=self.q_a_norm.variance_epsilon,
                group_fp8_out1=group_fp8_out_q_a,
            )
        else:
            rmsnorm_fused_parallel(
                input1=input_q_a,
                weight1=self.weight_q_a,
                output1=output_q_a if output_q_a is not None else input_q_a,
                input2=input_kv_a,
                weight2=self.weight_kv_a,
                output2=output_kv_a if output_kv_a is not None else input_kv_a,
                eps=self.q_a_norm.variance_epsilon,
            )
        return input_q_a, input_kv_a


def _check_plain_gamma(*norms: RMSNorm) -> None:
    """The boundary scales by ``weight`` itself: refuse a norm whose
    multiplier is ``weight + weight_offset`` (``GemmaRMSNorm``)."""
    for norm in norms:
        offset = getattr(norm, "weight_offset", 0.0)
        if offset != 0.0:
            raise ValueError(
                f"{type(norm).__name__} scales by weight + {offset}; the "
                "sandwich norm boundary takes norms that scale by weight"
            )


def sandwich_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_norm: RMSNorm,
    norm: RMSNorm,
    *,
    x_scale: float | None = None,
    residual_scale: float | None = None,
    token_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A pre/post ("sandwich") norm boundary on a reduced sublayer output.

    ``a = post_norm(x)``, then ``residual_out = RN(RN(x_scale * a) +
    RN(residual_scale * residual))`` (each RN a BF16 rounding; without a scale
    pair the plain BF16 sum) and ``out = norm(residual_out)``. Both norms run
    ``ops/layernorm/triton.py``'s ``rmsnorm`` with the modules' weights and
    epsilons: the arithmetic the fused all-reduce epilogue
    (``allreduce_sandwich_rmsnorm``) reproduces.

    Args:
        x: BF16 ``[T, H]`` all-reduced sublayer output.
        residual: BF16 ``[T, H]`` residual stream.
        post_norm: The norm of the sublayer output (applied before the add).
        norm: The norm of the new residual stream (the next pre-norm).
        x_scale, residual_scale: Optional multipliers of the two addends
            (a missing one is 1.0; NVIDIA only, as ``rmsnorm``'s).
        token_fp8_out: Optional ``(codes, scales)`` buffers (contiguous FP8
            E4M3 ``[T, H]``, FP32 ``[T, 1]``): the second norm also writes
            ``out`` quantized per token, as ``rmsnorm``'s ``token_fp8_out``.

    Returns:
        ``(out, residual_out)``.

    Raises:
        ValueError: A norm scales by ``weight + weight_offset`` with a nonzero
            offset (``GemmaRMSNorm``); both norms must scale by ``weight``.
    """
    _check_plain_gamma(post_norm, norm)
    a = triton_rmsnorm(
        x, post_norm.weight.data, post_norm.variance_epsilon, enable_pdl=None
    )
    return triton_rmsnorm(
        a,
        norm.weight.data,
        norm.variance_epsilon,
        residual=residual,
        enable_pdl=None,
        round_residual_sum_bf16=True,
        x_scale=x_scale,
        residual_scale=residual_scale,
        **({} if token_fp8_out is None else {"token_fp8_out": token_fp8_out}),
    )


def _sandwich_fusion_applies(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_norm: RMSNorm,
    norm: RMSNorm,
    group: tuple[int, ...],
) -> bool:
    """Whether to try the fused launch: ``--enable-allreduce-fusion``, a
    group of two or more ranks, at least one token, BF16 tensors and weights
    and one epsilon for both norms (the fused kernel's contract)."""
    return (
        global_server_args_dict.get("enable_allreduce_fusion", False)
        and len(group) > 1
        and post_norm.variance_epsilon == norm.variance_epsilon
        and x.shape[0] >= 1
        and all(
            t.dtype == torch.bfloat16
            for t in (x, residual, post_norm.weight, norm.weight)
        )
    )


def sandwich_rmsnorm_with_allreduce(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_norm: RMSNorm,
    norm: RMSNorm,
    *,
    rank: int,
    group: tuple[int, ...],
    x_scale: float | None = None,
    residual_scale: float | None = None,
    token_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-reduce a sublayer partial and run the sandwich boundary on the sum.

    The helper a model calls where a tensor-parallel sublayer output meets
    its own output norm, the residual add and the next pre-norm. Under
    ``--enable-allreduce-fusion`` a call runs as one MNNVL launch per slice of
    rows the group's workspace holds when that workspace serves it
    (``allreduce_sandwich_rmsnorm``); every other
    call all-reduces ``x`` through the runtime backend and runs
    :func:`sandwich_rmsnorm`. The two paths perform the same operations with
    the same BF16 rounding points. The fused launch sums the partials as the
    plain MNNVL all-reduce does; where the runtime backend takes that path
    too, only the order of the sum-of-squares reductions differs, and where
    it takes another (IPC, NCCL) the order of the sum may differ as well.
    Every rank of ``group`` takes the same path: the choice depends only on
    the launch options, the shapes and the group's shared workspace.

    Args:
        x: This rank's BF16 ``[T, H]`` sublayer partial (not yet reduced).
        residual: BF16 ``[T, H]`` residual stream, replicated across ``group``.
        post_norm: The norm of the reduced sublayer output.
        norm: The norm of the new residual stream.
        rank: This rank's index in ``group``.
        group: Global ranks of the all-reduce.
        x_scale, residual_scale: Optional multipliers of the two addends.
        token_fp8_out: Optional ``(codes, scales)`` buffers (contiguous FP8
            E4M3 ``[T, H]``, FP32 ``[T, 1]``) that both paths fill with
            ``out`` quantized per token (``fp8_quantize_per_token``'s codes
            and scales of ``out``): the fused launch in its epilogue, the
            unfused chain in its second norm.

    Returns:
        ``(out, residual_out)`` as :func:`sandwich_rmsnorm` of the reduced
        ``x``.

    Raises:
        ValueError: As :func:`sandwich_rmsnorm`, before any collective.
    """
    _check_plain_gamma(post_norm, norm)
    fp8_kwargs = {} if token_fp8_out is None else {"token_fp8_out": token_fp8_out}
    if _sandwich_fusion_applies(x, residual, post_norm, norm, group):
        fused = allreduce_sandwich_rmsnorm(
            x.contiguous(),
            residual.contiguous(),
            post_norm.weight.data,
            norm.weight.data,
            rank,
            _get_process_group(group),
            eps=norm.variance_epsilon,
            x_scale=x_scale,
            residual_scale=residual_scale,
            max_token_num=global_server_args_dict["comm_fusion_max_num_tokens"],
            **fp8_kwargs,
        )
        if fused is not None:
            return fused
    if len(group) > 1:
        x = all_reduce(x, group)
    return sandwich_rmsnorm(
        x,
        residual,
        post_norm,
        norm,
        x_scale=x_scale,
        residual_scale=residual_scale,
        **fp8_kwargs,
    )
