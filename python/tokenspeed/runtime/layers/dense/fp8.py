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


from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.gemm import (
    has_swiglu_mm_fp8_blockscale,
    mm,
    mm_activation_scale_layout,
    mxfp8_decode_warmup,
    mxfp8_decode_warmup_rows,
    prepare_mxfp8_decode_weight,
    prepare_mxfp8_weight_scales,
    prepare_shuffled_mxfp8_weight_scales,
    swiglu_mm_fp8_blockscale,
)
from tokenspeed_kernel.ops.gemm.deepgemm import prepare_deepgemm_fp8_weight
from tokenspeed_kernel.ops.quantization import (
    quantize_fp8,
    silu_and_mul_quantize_fp8_group32,
    silu_and_mul_quantize_fp8_group128,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from torch.nn.parameter import Parameter

from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from tokenspeed.runtime.layers.quantization.base_config import LinearMethodBase
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.utils import convert_to_channelwise
from tokenspeed.runtime.utils.env import global_server_args_dict


class Fp8LinearMethod(LinearMethodBase):
    """Load FP8 weights and execute linear layers through quantize_fp8 and mm."""

    def __init__(self, quant_config: Fp8Config):
        self.quant_config = quant_config
        self.block_quant = self.quant_config.weight_block_size is not None
        self.block_solution: str | None = None
        # 1x32 weight scales in the native GEMM's layout, or None for the
        # original path. see prepare_weight_scales.
        self.prepared_weight_scales: torch.Tensor | None = None
        # The canonical 1x32 weight scales shuffled for the native gfx950
        # GEMM, passed next to them; see prepare_weight_scales.
        self.shuffled_weight_scales: torch.Tensor | None = None
        self.decode_weight: torch.Tensor | None = None
        # DeepGEMM's E4M3 projection scales, when it serves this layer. They
        # and the prepacked scales above are exclusive: a subclass that prepares
        # both lets the activation's scale layout pick the GEMM.
        self.projection_weight_scales: torch.Tensor | None = None

    def _get_block_solution(self) -> str | None:
        if self.block_solution is not None:
            return self.block_solution
        backend = global_server_args_dict["dense_gemm_backend"]
        if backend in ("trtllm_cutedsl", "deepgemm") and tuple(
            self.quant_config.weight_block_size
        ) == (128, 128):
            return backend
        return None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        if self.block_quant and self.quant_config.is_checkpoint_fp8_serialized:
            block_n, block_k = (
                self.quant_config.weight_block_size[0],
                self.quant_config.weight_block_size[1],
            )
            # Required by row parallel
            if input_size > input_size_per_partition:
                if input_size_per_partition % block_k != 0:
                    raise ValueError(
                        f"Weight input_size_per_partition = "
                        f"{input_size_per_partition} is not divisible by "
                        f"weight quantization block_k = {block_k}."
                    )
            # Required by column parallel or enabling merged weights
            if (
                output_size > output_size_per_partition
                or len(output_partition_sizes) > 1
            ):
                for output_partition_size in output_partition_sizes:
                    if output_partition_size % block_n != 0:
                        raise ValueError(
                            f"Weight output_partition_size = "
                            f"{output_partition_size} is not divisible by "
                            f"weight quantization block_n = {block_n}."
                        )

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        # WEIGHT
        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # If checkpoint is serialized fp8, load them.
        # Otherwise, wait until process_weights_after_loading.
        if self.quant_config.is_checkpoint_fp8_serialized:
            # WEIGHT SCALE
            if self.block_quant:
                if hasattr(self.quant_config, "activation_scheme"):
                    if self.quant_config.activation_scheme != "dynamic":
                        raise ValueError(
                            "Block FP8 requires dynamic activation quantization."
                        )
                elif hasattr(self.quant_config, "linear_activation_scheme"):
                    if self.quant_config.linear_activation_scheme != "dynamic":
                        raise ValueError(
                            "Block FP8 requires dynamic linear activation quantization."
                        )
                scale_dtype = self.quant_config.weight_scale_dtype
                scale = BlockQuantScaleParameter(
                    data=torch.empty(
                        (output_size_per_partition + block_n - 1) // block_n,
                        (input_size_per_partition + block_k - 1) // block_k,
                        dtype=scale_dtype,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                )
                if scale_dtype == torch.uint8:
                    scale.zero_()
                else:
                    scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale_inv", scale)
            else:
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )
                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale", scale)

            # INPUT ACTIVATION SCALE
            if (
                hasattr(self.quant_config, "activation_scheme")
                and self.quant_config.activation_scheme == "static"
            ) or (
                hasattr(self.quant_config, "linear_activation_scheme")
                and self.quant_config.linear_activation_scheme == "static"
            ):
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )

                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("input_scale", scale)
            else:
                layer.register_parameter("input_scale", None)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.block_quant:
            if not self.quant_config.is_checkpoint_fp8_serialized:
                qweight, weight_scale = quantize_fp8(
                    layer.weight.data,
                    granularity="block",
                    block_size=self.quant_config.weight_block_size,
                )
                layer.weight = Parameter(qweight, requires_grad=False)
                layer.register_parameter(
                    "weight_scale_inv", Parameter(weight_scale, requires_grad=False)
                )
                layer.input_scale = None
            if self._get_block_solution() == "deepgemm":
                weight, scales = prepare_deepgemm_fp8_weight(
                    layer.weight, layer.weight_scale_inv
                )
                if weight is not layer.weight or scales is not layer.weight_scale_inv:
                    layer.weight = Parameter(weight, requires_grad=False)
                    layer.weight_scale_inv = Parameter(scales, requires_grad=False)
                    self.block_solution = "deepgemm"
        else:
            layer.weight = Parameter(layer.weight.data, requires_grad=False)

            # If checkpoint not serialized fp8, quantize the weights.
            if not self.quant_config.is_checkpoint_fp8_serialized:
                # apply per-channel quantization default as
                qweight, weight_scale = quantize_fp8(
                    layer.weight,
                    granularity="token",
                )
                weight_scale = weight_scale.t().contiguous()

                # Update the layer with the new values.
                layer.weight = Parameter(qweight.t(), requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                layer.input_scale = None

            # If checkpoint is fp8, handle that there are N scales for N
            # shards in a fused module
            else:
                layer.weight_scale = Parameter(
                    layer.weight_scale.data, requires_grad=False
                )
                if (
                    hasattr(self.quant_config, "activation_scheme")
                    and self.quant_config.activation_scheme == "static"
                ) or (
                    hasattr(self.quant_config, "linear_activation_scheme")
                    and self.quant_config.linear_activation_scheme == "static"
                ):
                    layer.input_scale = Parameter(
                        layer.input_scale.data, requires_grad=False
                    )

                weight = layer.weight
                weight_scale = convert_to_channelwise(
                    layer.weight_scale, layer.logical_widths
                )

                # Update layer with new values.
                layer.weight = Parameter(weight.t(), requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                if (
                    hasattr(self.quant_config, "activation_scheme")
                    and self.quant_config.activation_scheme == "static"
                ) or (
                    hasattr(self.quant_config, "linear_activation_scheme")
                    and self.quant_config.linear_activation_scheme == "static"
                ):
                    layer.input_scale = Parameter(
                        layer.input_scale.max(), requires_grad=False
                    )
                    # Shards sharing one scale stay per-tensor, which cuBLASLt FP8 GEMMs take.
                    if bool((weight_scale == weight_scale[0]).all()):
                        layer.weight_scale = Parameter(
                            weight_scale[0].clone(), requires_grad=False
                        )

    @torch.no_grad()
    def prepare_weight_scales(self, layer: torch.nn.Module) -> None:
        """Derive prepacked and shuffled 1x32 scales from the loaded weights.

        The original path swizzles the weight scales inside every forward,
        preparing them once removes that. The shuffled copy lets the native
        gfx950 GEMM read the weight scales one dword per row. A model opts in
        by calling this once its loaded weights are final
        (``post_load_weights`` and ``post_quant_warmup``), which also covers
        live weight updates: the first call keeps each result, and later calls
        copy into that buffer, so captured CUDA graphs keep reading the same
        address. The loader makes the first call inside the weights memory
        region (weights_region around load_model), so both buffers follow the
        weights' release and resume policy.
        """
        if (
            not self.block_quant
            or list(self.quant_config.weight_block_size) != [1, 32]
            or layer.weight.dtype != torch.float8_e4m3fn
            or layer.weight_scale_inv.dtype != torch.uint8
        ):
            return
        self.prepared_weight_scales = _refresh_weight_scales(
            self.prepared_weight_scales,
            prepare_mxfp8_weight_scales(layer.weight, layer.weight_scale_inv),
        )
        self.shuffled_weight_scales = _refresh_weight_scales(
            self.shuffled_weight_scales,
            prepare_shuffled_mxfp8_weight_scales(layer.weight, layer.weight_scale_inv),
        )
        self.decode_weight = _refresh_weight_scales(
            self.decode_weight,
            prepare_mxfp8_decode_weight(layer.weight, layer.weight_scale_inv),
        )

    def apply_into(self, layer, x, bias, block_scale, output_dtype, out):
        if not self.block_quant:
            return super().apply_into(layer, x, bias, block_scale, output_dtype, out)
        if (
            out.shape != (*x.shape[:-1], layer.weight.shape[0])
            or out.dtype != output_dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            raise ValueError("Incompatible block-FP8 output destination")
        return self._apply_block(layer, x, bias, block_scale, output_dtype, out)

    def _apply_block(self, layer, x, bias, block_scale, output_dtype, out):
        input_2d = x.view(-1, x.shape[-1])
        output_shape = [*x.shape[:-1], layer.weight.shape[0]]
        output_dtype = output_dtype or x.dtype
        out_2d = out.view(-1, layer.weight.shape[0]) if out is not None else None
        if self.prepared_weight_scales is not None and (
            block_scale is not None or x.dtype in (torch.bfloat16, torch.float16)
        ):
            # Quantizes 16-bit activations straight into the native GEMM's
            # scale layout. E4M3 codes keep their original scales.
            output = mm(
                input_2d,
                layer.weight,
                A_scales=block_scale,
                B_scales=self.prepared_weight_scales,
                bias=bias,
                out_dtype=output_dtype,
                quant="mxfp8",
                block_size=[1, 32],
                prepacked_scales=True,
                out=out.view(-1, layer.weight.shape[0]) if out is not None else None,
            )
            return out if out is not None else output.view(*output_shape)
        # Prequantized scales must match the layout mm_activation_scale_layout
        # reports; a GEMM that quantizes BF16 activations itself takes them as is.
        if block_scale is None:
            solution = self._get_block_solution()
            scale_encoding = (
                "packed_ue8m0"
                if layer.weight_scale_inv.dtype == torch.int32
                else (
                    "ue8m0"
                    if layer.weight_scale_inv.dtype == torch.uint8
                    else "float32"
                )
            )
            layout = (
                mm_activation_scale_layout(
                    input_2d,
                    layer.weight,
                    B_scales=layer.weight_scale_inv,
                    block_size=self.quant_config.weight_block_size,
                    out=out_2d,
                    out_dtype=output_dtype,
                    solution=solution,
                )
                if scale_encoding == "float32" and input_2d.dtype == torch.bfloat16
                else "k_major"
            )
            if layout != "online":
                if layout == "mn_major_tma":
                    quant_override = "trtllm_quantize_fp8_mn_major_tma"
                elif layout == "mn_major":
                    quant_override = "trtllm_quantize_fp8_mn_major"
                else:
                    quant_override = None
                input_2d, block_scale = quantize_fp8(
                    input_2d.contiguous() if quant_override is not None else input_2d,
                    granularity="token_group",
                    group_size=self.quant_config.weight_block_size[1],
                    scale_encoding=scale_encoding,
                    enable_pdl=pdl_enabled() and quant_override is None,
                    override=quant_override,
                )
        output = mm(
            input_2d,
            layer.weight,
            A_scales=block_scale,
            B_scales=layer.weight_scale_inv,
            bias=bias,
            out_dtype=output_dtype,
            quant="mxfp8",
            block_size=self.quant_config.weight_block_size,
            solution=self._get_block_solution(),
            out=out_2d,
            shuffled_B_scales=self.shuffled_weight_scales,
            decode_B=self.decode_weight,
        )
        return (
            out
            if out is not None
            else output.to(dtype=output_dtype).view(*output_shape)
        )

    def apply_with_activation(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        activation: torch.nn.Module,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SwiGLU before this linear, with the bits of the separate kernels.

        Where a [128, 128] FP32 block-scale GEMM quantizes the BF16 rows
        itself (``has_swiglu_mm_fp8_blockscale``), it applies the SwiGLU to
        them too, one kernel in all. Otherwise, where the layer takes
        producer-quantized rows (``takes_group_fp8_rows`` or
        ``takes_group32_fp8_rows``), one kernel computes the activation and
        its codes."""
        if (
            isinstance(activation, SiluAndMul)
            and bias is None
            and x.dtype == torch.bfloat16
            and _has_fp32_block_scales(layer)
            and has_swiglu_mm_fp8_blockscale(x, layer.weight)
        ):
            return swiglu_mm_fp8_blockscale(
                x, layer.weight, layer.weight_scale_inv, activation.swiglu_limit
            )
        if (
            isinstance(activation, SiluAndMul)
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.stride(-1) == 1
        ):
            quantize = None
            if takes_group_fp8_rows(layer, x.shape[0]):
                quantize = silu_and_mul_quantize_fp8_group128
            elif takes_group32_fp8_rows(layer):
                quantize = silu_and_mul_quantize_fp8_group32
            if quantize is not None:
                codes, scales = quantize(x, activation.swiglu_limit)
                return self._apply_block(layer, codes, bias, scales, x.dtype, None)
        return self.apply(layer, activation(x), bias)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        block_scale: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self.block_quant:
            return self._apply_block(layer, x, bias, block_scale, output_dtype, None)
        else:
            input = x
            weight = layer.weight
            weight_scale = layer.weight_scale
            input_scale = layer.input_scale

            # View input as 2D matrix for fp8 methods
            input_2d = input.view(-1, input.shape[-1])
            output_shape = [*input.shape[:-1], weight.shape[1]]

            if input_scale is not None:
                if input_scale.numel() != 1:
                    raise ValueError(
                        f"input_scale must contain exactly one value, got {input_scale.numel()}."
                    )
                if input_2d.dtype == torch.float8_e4m3fn:
                    # Its producer already quantized it with this layer's scale.
                    qinput, x_scale = input_2d, input_scale
                else:
                    qinput, x_scale = quantize_fp8(input_2d, scale=input_scale)
            else:
                qinput, x_scale = quantize_fp8(input_2d, granularity="token")

            qinput = qinput.view(-1, qinput.shape[-1])

            output = mm(
                qinput,
                weight,
                A_scales=x_scale,
                B_scales=weight_scale,
                out_dtype=(
                    layer.orig_dtype
                    if input.dtype == torch.float8_e4m3fn
                    else input.dtype
                ),
                quant="fp8",
            )
            if bias is not None:
                output = output + bias
            return output.view(*output_shape)

    def static_fp8_input_scale(self, layer: torch.nn.Module) -> torch.Tensor | None:
        # Block and dynamic activation scales are found per call, so no producer can apply them.
        return None if self.block_quant else layer.input_scale

    def activation_scale_layouts(self) -> frozenset[str]:
        """Return group-32 activation scale layouts this method reads as given.

        Canonical is always among them: every path takes it, and it is the
        only one a caller can select rows of. Prepared weight scales add the
        prepacked GEMM's swizzled layout. A subclass whose GEMM reads another
        layout adds it.
        """
        if self.prepared_weight_scales is None:
            return frozenset({"canonical"})
        return frozenset({"canonical", "swizzled"})


def fp8_activation_scale_layouts(layer: torch.nn.Module) -> frozenset[str]:
    """The group-32 activation scale layouts ``layer``'s GEMMs read as given.

    A producer that quantizes ``layer``'s input picks one of them, so the
    GEMM needs no scale repack. Layers without an FP8 method read canonical.
    """
    method = layer.quant_method
    if not isinstance(method, Fp8LinearMethod):
        return frozenset({"canonical"})
    return method.activation_scale_layouts()


def prepare_fp8_linear_weight_scales(model: torch.nn.Module) -> None:
    """Prepare or refresh the prepacked weight scales of a model's FP8 linears.

    For a model's ``post_load_weights`` and ``post_quant_warmup``; see
    ``Fp8LinearMethod.prepare_weight_scales``.
    """
    for module in model.modules():
        # Linear and embedding layers hold a quant_method; the startup loader's
        # post-load step finds them the same way.
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, Fp8LinearMethod):
            quant_method.prepare_weight_scales(module)


@torch.inference_mode()
def warmup_mxfp8_linear_decode(model: torch.nn.Module) -> None:
    """Warm the decode variants for the model's loaded MXFP8 linears."""
    seen = set()
    with mxfp8_decode_warmup():
        for layer in model.modules():
            method = getattr(layer, "quant_method", None)
            if (
                not isinstance(method, Fp8LinearMethod)
                or not method.block_quant
                or tuple(method.quant_config.weight_block_size) != (1, 32)
                or method.prepared_weight_scales is not None
            ):
                continue
            weight, scales = layer.weight, layer.weight_scale_inv
            if (
                weight.dtype != torch.float8_e4m3fn
                or scales.dtype != torch.uint8
                or scales.stride(1) != 1
            ):
                continue
            key = (
                weight.device,
                weight.shape,
                weight.stride(),
                weight.data_ptr() % 16,
                scales.stride(),
                scales.data_ptr() % 16,
            )
            if key in seen:
                continue
            seen.add(key)
            rows = mxfp8_decode_warmup_rows(weight)
            if not rows:
                continue
            k = weight.shape[1]
            # A producer can pass a contiguous row slice with an unaligned
            # scale pointer if the scale row is not a multiple of 16 bytes.
            warm_offset_scales = (k // 32) % 16 != 0
            input_rows = rows[-1] + int(warm_offset_scales)
            for dtype in (torch.bfloat16, torch.float16):
                inputs = torch.ones((input_rows, k), device=weight.device, dtype=dtype)
                for m in rows:
                    method._apply_block(layer, inputs[:m], None, None, dtype, None)
                if warm_offset_scales:
                    codes, block_scales = quantize_fp8(
                        inputs,
                        granularity="token_group",
                        group_size=32,
                        scale_encoding="ue8m0",
                        enable_pdl=pdl_enabled(),
                    )
                    for m in rows:
                        method._apply_block(
                            layer,
                            codes[1 : m + 1],
                            None,
                            block_scales[1 : m + 1],
                            dtype,
                            None,
                        )


@dataclass(frozen=True)
class GroupFp8Rows:
    """Activation rows a producer quantized for a block-FP8 linear.

    E4M3 ``codes [rows, K]`` and K-major scales, bit for bit what
    ``quantize_fp8(granularity="token_group")`` writes for the producer's BF16
    rows: FP32 ``[rows, K / 128]`` (``group_size=128``, the reciprocal form)
    for a [128, 128] weight, or UE8M0 bytes ``[rows, K / 32]``
    (``group_size=32``) for a [1, 32] weight. A producer that writes them
    saves the GEMM's separate quantization launch.
    """

    codes: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def empty(cls, rows: int, cols: int, device: torch.device) -> GroupFp8Rows:
        return cls(
            torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, cols // 128), dtype=torch.float32, device=device),
        )

    @classmethod
    def for_layer(cls, layer: torch.nn.Module, rows: int) -> GroupFp8Rows | None:
        """Buffers for ``layer``'s ``rows``-row input in the groups its GEMM
        reads, or None where its producer should not quantize them."""
        group32 = takes_group32_fp8_rows(layer)
        if not group32 and not takes_group_fp8_rows(layer, rows):
            return None
        cols, device = layer.weight.shape[1], layer.weight.device
        if group32:
            return cls(
                torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device),
                torch.empty((rows, cols // 32), dtype=torch.uint8, device=device),
            )
        return cls.empty(rows, cols, device)

    def feeds(self, layer: torch.nn.Module) -> bool:
        """Whether ``layer``'s GEMM reads these rows' groups."""
        if self.scales.dtype == torch.uint8:
            return takes_group32_fp8_rows(layer)
        return takes_group_fp8_rows(layer, self.codes.shape[0])

    def head(self, rows: int) -> GroupFp8Rows:
        """The leading ``rows`` rows."""
        return GroupFp8Rows(self.codes[:rows], self.scales[:rows])


# Below this many rows the gfx950 decode GEMMs quantize BF16 rows in their
# prologue for (nearly) free, and the producers' quantizing epilogues cost
# more than they save; from this many rows on, the producer rows measured
# faster per GLM-5.3 layer.
_PRODUCER_FP8_MIN_ROWS = 8


def _refresh_weight_scales(
    cached: torch.Tensor | None, prepared: torch.Tensor | None
) -> torch.Tensor | None:
    # The first result is kept; later ones copy into it, so captured graphs
    # keep reading one address.
    if cached is None:
        return prepared
    if prepared is None or prepared.shape != cached.shape:
        raise ValueError("prepared MXFP8 weight scales changed layout")
    cached.copy_(prepared)
    return cached


def _has_fp32_block_scales(layer: torch.nn.Module) -> bool:
    """Whether ``layer`` is a [128, 128] block-FP8 linear with FP32 weight
    scales, as the group-128 activation paths require."""
    method = layer.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and list(method.quant_config.weight_block_size) == [128, 128]
        and layer.weight_scale_inv.dtype == torch.float32
    )


def takes_group_fp8_rows(layer: torch.nn.Module, rows: int) -> bool:
    """Whether ``layer``'s producer should quantize its ``rows``-row input
    (``GroupFp8Rows``).

    The one selection point for producer-side quantization: a [128, 128]
    block-FP8 linear with FP32 weight scales on gfx950, whose block-scale
    GEMMs read E4M3 rows with K-major FP32 group scales, from 8 rows on
    (``_PRODUCER_FP8_MIN_ROWS``).
    """
    return (
        rows >= _PRODUCER_FP8_MIN_ROWS
        and _has_fp32_block_scales(layer)
        and current_platform().is_cdna4
    )


def takes_group32_fp8_rows(layer: torch.nn.Module) -> bool:
    """Whether ``layer`` reads E4M3 rows with canonical group-32 UE8M0 scales:
    a [1, 32] block-FP8 linear on gfx950 without prepacked weight scales."""
    method = layer.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and method.prepared_weight_scales is None
        and list(method.quant_config.weight_block_size) == [1, 32]
        and layer.weight_scale_inv.dtype == torch.uint8
        and current_platform().is_cdna4
    )


def apply_on_rows(
    layer: torch.nn.Module, rows: torch.Tensor, fp8_rows: GroupFp8Rows | None
) -> torch.Tensor:
    """``layer(rows)[0]``, from the producer's quantized rows when given.

    ``layer`` is a replicated or column-parallel linear, whose forward takes
    ``(x, block_scale, output_dtype)``."""
    if fp8_rows is None:
        return layer(rows)[0]
    return layer(fp8_rows.codes, fp8_rows.scales, rows.dtype)[0]
