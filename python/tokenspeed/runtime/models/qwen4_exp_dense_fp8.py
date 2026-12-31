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

"""Load-time FP8 conversion for dense projections in Qwen4 MXFP4 checkpoints."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config

_DENSE_PROJECTIONS = (
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)


def _target_quant_config(
    config: Qwen4ExpTextConfig, quant_config: QuantizationConfig | None
) -> tuple[QuantizationConfig | None, frozenset[str]]:
    if not config.quantize_dense_fp8:
        return quant_config, frozenset()
    if (
        not isinstance(quant_config, Mxfp4Config)
        or quant_config.quant_method != "mxfp4"
    ):
        raise ValueError("quantize_dense_fp8 requires an MXFP4 checkpoint")
    dense = frozenset(
        name
        for name in quant_config.ignored_layers
        if name.startswith(("model.layers.", "model.language_model.layers."))
        and name.endswith(_DENSE_PROJECTIONS)
    )
    if not dense or quant_config.fp8_layer_patterns:
        raise ValueError("quantize_dense_fp8 requires unquantized dense projections")
    # Config and checkpoint keys need not use the same text-model prefix.
    aliases = {
        root + name.split(".layers.", 1)[1]
        for name in dense
        for root in ("model.layers.", "model.language_model.layers.")
    }
    mixed = Mxfp4Config(
        quant_method=quant_config.quant_method,
        is_checkpoint_mxfp4_serialized=quant_config.is_checkpoint_mxfp4_serialized,
        use_dynamic_mxfp4_activations=quant_config.use_dynamic_mxfp4_activations,
        activation_scale_calculation_mode=quant_config.activation_scale_calculation_mode,
        ignored_layers=[
            name for name in quant_config.ignored_layers if name not in dense
        ],
        fp8_layer_patterns=sorted(aliases),
    )
    return mixed, frozenset(f"{name}.weight" for name in aliases)


def qwen4_dense_weights(
    weights: Iterable[tuple[str, torch.Tensor]], online_fp8: frozenset[str]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Quantize full output rows before TP sharding."""
    if not online_fp8:
        yield from weights
        return
    for name, weight in weights:
        if name not in online_fp8:
            yield name, weight
            continue
        rows = weight.float()
        # Match the exporter's FP32 rounding at E4M3 half-way points.
        scale = rows.abs().amax(dim=1, keepdim=True) * (1.0 / 448.0)
        scale.masked_fill_(scale == 0, 1.0)
        yield name, (rows / scale).to(torch.float8_e4m3fn)
        yield f"{name}_scale", scale
