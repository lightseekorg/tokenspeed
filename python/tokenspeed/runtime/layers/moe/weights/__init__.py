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

import torch

from tokenspeed.runtime.layers.moe.weights.fp8 import create_fp8_block_scale_inverses
from tokenspeed.runtime.layers.moe.weights.fp8_channel import (
    create_fp8_channel_weight_pair,
)
from tokenspeed.runtime.layers.moe.weights.int4 import create_int4_weight_pair
from tokenspeed.runtime.layers.moe.weights.int8 import create_int8_weight_pair
from tokenspeed.runtime.layers.moe.weights.mxfp4 import (
    create_mxfp4_fp8_input_scales,
    create_mxfp4_weight_pair,
)
from tokenspeed.runtime.layers.moe.weights.mxint4 import create_mxint4_weight_pair
from tokenspeed.runtime.layers.moe.weights.nvfp4 import create_nvfp4_weight_pair
from tokenspeed.runtime.layers.moe.weights.unquant import create_dense_weight_pair
from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import (
    initialize_w8a16_dummy_codes,
    initialize_w8a16_dummy_scales,
)
from tokenspeed.runtime.utils import set_weight_attrs


def create_layer_weights(
    spec,
    layer,
    quant_kind: str,
    quant_config,
    *,
    with_bias: bool = False,
    solution: str | None = None,
) -> None:
    if not spec.gated and quant_kind not in ("nvfp4", "mxfp4", "unquant"):
        raise NotImplementedError(
            f"{spec.activation} experts are supported with NVFP4, MXFP4, or "
            f"unquantized weights only, got {quant_kind}"
        )
    if quant_kind == "unquant":
        create_dense_weight_pair(
            spec,
            layer,
            params_dtype=torch.get_default_dtype(),
            with_bias=with_bias,
        )
        return

    if quant_kind in ("fp8", "mxfp8", "w8a16_fp8_block"):
        # Dummy values cover the allocated storage. Restore neutral padding
        # when a checkpoint only writes the actual intermediate channels.
        # Encoded scale formats retain their existing initialization policy.
        fp32_scales = quant_config.weight_scale_dtype == torch.float32
        ispp = create_dense_weight_pair(
            spec,
            layer,
            params_dtype=torch.float8_e4m3fn,
            with_bias=with_bias,
            padding_value=0.0 if fp32_scales else None,
        )
        create_fp8_block_scale_inverses(
            spec,
            layer,
            intermediate_size_per_partition=ispp,
            block_shape=quant_config.weight_block_size,
            padding_value=1.0 if fp32_scales else None,
        )
        if quant_kind == "w8a16_fp8_block":
            for weight in (layer.w13_weight, layer.w2_weight):
                set_weight_attrs(
                    weight, {"dummy_initializer": initialize_w8a16_dummy_codes}
                )
            for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
                set_weight_attrs(
                    scale, {"dummy_initializer": initialize_w8a16_dummy_scales}
                )
        elif quant_kind == "mxfp8" and quant_config.weight_scale_dtype == torch.uint8:
            from tokenspeed_kernel_npu.ops.mxfp8 import (
                initialize_mxfp8_dummy_codes,
                initialize_mxfp8_dummy_scales,
            )

            for weight in (layer.w13_weight, layer.w2_weight):
                set_weight_attrs(
                    weight, {"dummy_initializer": initialize_mxfp8_dummy_codes}
                )
            for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
                set_weight_attrs(
                    scale, {"dummy_initializer": initialize_mxfp8_dummy_scales}
                )
        return

    if quant_kind == "fp8_channel":
        create_fp8_channel_weight_pair(spec, layer)
        return

    if quant_kind == "int4":
        if with_bias:
            raise ValueError("FlatQuant W4A4 does not support expert bias")
        options = quant_config.config or {}
        if options.get(
            "moe_enable_smooth_quant", options.get("enable_smooth_quant", False)
        ):
            raise ValueError(
                "FlatQuant W4A4 cannot silently reuse SmoothQuant settings"
            )
        scheme = quant_config.target_scheme_map.get(
            "Moe", quant_config.target_scheme_map.get("Linear")
        )
        create_int4_weight_pair(
            spec,
            layer,
            transposed=options.get("w4a4_gmm_is_transposed", False),
            scale_strategy=scheme["weights"].strategy,
        )
        return

    if quant_kind == "int8":
        int8_config = getattr(quant_config, "config", None) or {}
        create_int8_weight_pair(
            spec,
            layer,
            smooth_quant=bool(
                int8_config.get(
                    "moe_enable_smooth_quant",
                    int8_config.get("enable_smooth_quant", False),
                )
            ),
        )
        return

    if quant_kind == "nvfp4":
        create_nvfp4_weight_pair(
            spec,
            layer,
            group_size=quant_config.group_size,
        )
        return

    if quant_kind == "mxfp4":
        create_mxfp4_weight_pair(spec, layer, with_bias=with_bias, solution=solution)
        if quant_config.is_w4a8_fp8:
            create_mxfp4_fp8_input_scales(layer, spec.num_local_experts)
        return

    if quant_kind == "mxint4":
        weight_quant = quant_config.target_scheme_map["Linear"]["weights"]
        create_mxint4_weight_pair(
            spec,
            layer,
            group_size=weight_quant.group_size,
        )
        return

    raise RuntimeError(f"Unsupported MoE quant kind: {quant_kind}")


__all__ = [
    "create_layer_weights",
]
