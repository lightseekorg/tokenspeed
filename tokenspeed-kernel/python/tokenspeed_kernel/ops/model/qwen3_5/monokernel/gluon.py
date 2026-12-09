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

"""Shims that register the AMD Gluon Qwen3.5 monokernels."""

from __future__ import annotations

from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

try:
    from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import (
        layer as _qwen3_5_layer,
    )
except ImportError:
    _qwen3_5_layer = None


if _qwen3_5_layer is not None:
    _GFX120X = CapabilityRequirement(
        min_arch_version=ArchVersion(12, 0),
        max_arch_version=ArchVersion(12, 0),
        vendors=frozenset({"amd"}),
    )
    _SIGNATURES = format_signatures("h", "dense", {torch.bfloat16})
    _TRAITS = {"rows": frozenset(range(1, _qwen3_5_layer.MAX_ROWS + 1))}

    def _gemv(pair: tuple[torch.Tensor, torch.Tensor]):
        weight, scale = pair
        return weight.view(torch.int32), scale

    _L = _qwen3_5_layer
    # [N, K] of each MXFP4 projection: the kernels are compiled for these.
    _GEMV_SHAPES = {
        "in_proj_qkvzba": (int(_L.gdn.PROJ), int(_L.HIDDEN)),
        "qkv_proj": (int(_L.attention.PROJ), int(_L.HIDDEN)),
        "out_proj": (int(_L.HIDDEN), int(_L.VALUE)),
        "o_proj": (int(_L.HIDDEN), int(_L.VALUE)),
        "gate_up_proj": (2 * int(_L.INTERMEDIATE), int(_L.HIDDEN)),
        "down_proj": (int(_L.HIDDEN), int(_L.INTERMEDIATE)),
    }

    def _pack(t: dict[str, Any], gemvs: tuple[str, ...], extras: tuple[str, ...]):
        """Pack a layer's weights for its launcher.

        Args:
            t: The layer's tensors by role (``prepare_qwen3_5_*_layer``).
            gemvs: The roles of its four MXFP4 projections, in stage order.
            extras: The roles the launcher takes as they are.

        Returns:
            The launcher's weights, the scratch pairs, the workspace bytes
            and the first GEMV's weight, or None when a projection does not
            have the shape the kernels are compiled for.
        """
        for name in gemvs:
            n, k = _GEMV_SHAPES[name]
            if t[name][0].shape != (n, k // 2):
                return None
        weights = {
            "gemvs": tuple(_gemv(t[name]) for name in gemvs),
            "norms": (t["input_norm"], t["post_attention_norm"]),
            **{name: t[name] for name in extras},
        }
        return (
            weights,
            _qwen3_5_layer.scratch_pairs(),
            _qwen3_5_layer.WORKSPACE_BYTES,
            weights["gemvs"][0][0],
        )

    @register_kernel(
        "monokernel",
        "qwen3_5_delta_layer_prepare",
        name="gluon_qwen3_5_delta_layer_prepare_gfx120x",
        solution="gluon",
        capability=_GFX120X,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_qwen3_5_delta_layer_prepare_gfx120x(*, tensors: dict[str, Any]):
        """:func:`_pack` of ``prepare_qwen3_5_delta_layer``'s ``tensors``."""
        return _pack(
            tensors,
            ("in_proj_qkvzba", "out_proj", "gate_up_proj", "down_proj"),
            ("conv_w", "a_log", "dt_bias", "norm_w"),
        )

    @register_kernel(
        "monokernel",
        "qwen3_5_delta_layer_decode",
        name="gluon_qwen3_5_delta_layer_gfx120x",
        solution="gluon",
        capability=_GFX120X,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_qwen3_5_delta_layer_gfx120x(*args, **kwargs) -> None:
        """One decode step: ``launch_gluon_qwen3_5_delta_layer_gfx120x``'s
        arguments, which it writes ``out`` and ``residual_out`` from."""
        _qwen3_5_layer.launch_gluon_qwen3_5_delta_layer_gfx120x(*args, **kwargs)

    @register_kernel(
        "monokernel",
        "qwen3_5_attention_layer_prepare",
        name="gluon_qwen3_5_attention_layer_prepare_gfx120x",
        solution="gluon",
        capability=_GFX120X,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_qwen3_5_attention_layer_prepare_gfx120x(*, tensors: dict[str, Any]):
        """:func:`_pack` of ``prepare_qwen3_5_attention_layer``'s ``tensors``."""
        return _pack(
            tensors,
            ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"),
            ("q_norm", "k_norm", "cos_sin"),
        )

    @register_kernel(
        "monokernel",
        "qwen3_5_attention_layer_decode",
        name="gluon_qwen3_5_attention_layer_gfx120x",
        solution="gluon",
        capability=_GFX120X,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_qwen3_5_attention_layer_gfx120x(*args, **kwargs) -> None:
        """One decode step: ``launch_gluon_qwen3_5_attention_layer_gfx120x``'s
        arguments, which it writes ``out`` and ``residual_out`` from."""
        _qwen3_5_layer.launch_gluon_qwen3_5_attention_layer_gfx120x(*args, **kwargs)
