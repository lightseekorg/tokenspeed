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

"""Optional AITER MXFP8 bridge for canonical NVFP4 checkpoint experts.

The load and SwiGLU contracts follow vLLM's AiterMxfp8Experts integration.
AITER is imported only when this provider is explicitly selected.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AiterMxfp8Weights:
    # Keep AITER's layout tags on the shuffled Tensor objects. nn.Parameter
    # wrappers share their storage but do not preserve third-party attributes.
    w13: torch.Tensor
    w2: torch.Tensor
    s13: torch.Tensor
    s2: torch.Tensor
    swiglu_limit: float


def prepare_mxfp8_weights(
    packed13: torch.Tensor,
    scales13: torch.Tensor,
    globals13: torch.Tensor,
    packed2: torch.Tensor,
    scales2: torch.Tensor,
    globals2: torch.Tensor,
    *,
    swiglu_limit: float,
) -> AiterMxfp8Weights:
    """Return AITER-interleaved MXFP8 weights, preserving per-shard decode scales."""
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight
    from tokenspeed_kernel.ops.quantization import nvfp4_to_mxfp8

    experts = packed13.shape[0]
    q13, s13 = nvfp4_to_mxfp8(packed13, scales13, globals13, solution="triton")
    q2, s2 = nvfp4_to_mxfp8(
        packed2, scales2, globals2.reshape(experts, 1), solution="triton"
    )
    return AiterMxfp8Weights(
        w13=shuffle_weight(q13, is_guinterleave=True, gate_up=True),
        w2=shuffle_weight(q2, is_guinterleave=True, gate_up=False),
        s13=shuffle_scale(
            s13.reshape(-1, s13.shape[-1]),
            experts,
            is_guinterleave=True,
            gate_up=True,
        ),
        # Down-projection scales use AITER's ordinary scale shuffle, not the
        # gate/up-interleaved shuffle used for the first projection.
        s2=shuffle_scale(s2.reshape(-1, s2.shape[-1])),
        swiglu_limit=swiglu_limit,
    )


def apply_mxfp8_experts(
    x: torch.Tensor,
    weights: AiterMxfp8Weights,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply TP-local experts with generalized SwiGLU and final route weighting."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    return fused_moe(
        x,
        weights.w13,
        weights.w2,
        route_weights.to(torch.float32),
        route_ids.to(torch.int32),
        expert_mask=None,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        doweight_stage1=False,
        w1_scale=weights.s13,
        w2_scale=weights.s2,
        a1_scale=None,
        a2_scale=None,
        dtype=torch.bfloat16,
        gate_mode=GateMode.INTERLEAVE.value,
        swiglu_limit=weights.swiglu_limit,
    )
